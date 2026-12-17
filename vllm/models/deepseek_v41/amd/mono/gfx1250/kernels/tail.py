# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Ported from ROCm/ATOM e136fee24 (pull request 4540): atom/models/deepseek_v41/mono/gfx1250/kernels/tail.py
# ruff: noqa
# fmt: off
"""The step tail as two callable blocks of the step kernel:

    for Ly in range(NL):            layer_body(Ly)        # the target loop stays tail-free (instruction cache)
    tail.target(tp, t, b, sm, cnt_tail, recv, rank)   # head -> 4-rank top-p sampling -> verify
    for Ly in range(NL, NL + 3):    layer_body(Ly)        # draft layers (second copy of the layer code)
    tail.draft(tp, t, b, sm, cnt_tail, recv, rank)    # draft head -> 4-rank Markov block sampling

Pointers come from a device table `tp` (TPTRS order, 8 B each), read wave-uniform like the layer table (kernel args
push SGPRs into spills). `recv` = the 4 ranks' fine-grained receive buffers; the tail uses offsets SOFF (sampling, 1.18 MB)
and SOFF2 (Markov, 2.5 KB) after the TP regions -> allocate >= 16*40960*16 + 2 MB. `cnt_tail` = 512 B of zeroed counters
(reset every step).
Inputs/outputs (all per rank): xh [48][5120] bf16 final-normed target hidden; hw [32320 tiles packed][5120] bf16 head shard
(head v3 layout); logits [48][32320] f32; s0..s3 sampling records; sids [48] i32; dids [8][5] i32 previous drafts;
outtok [8][6], verdict [3][8], anc [8]; dh [48][5120] bf16 draft hidden (rows req*5+k); dlog [48][32320] f32;
mw1 [129280][256], mw2 shard [32320][256] bf16; mids [8][5] (i32; mids64 the same as i64), memb [8][5][256]; mbest [40] i64 (= INT64_MIN each step)."""
from __future__ import annotations


import flydsl.expr as fx
from flydsl.compiler.ast_rewriter import ASTRewriter

from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import device as hx
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import dims as D
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels.rows import TPTG, SOFF2_REL
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import layout as LY
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import head as HF
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import sample_common as SF
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import sample as SPF
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import markov as MPF
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import draft_ctx as CX
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels.attention import handoff

TPTRS = ['xh', 'hw', 'logits', 's0', 's1', 's2', 's3', 'sids', 'dids', 'outtok', 'verdict', 'anc', 'dh', 'dlog', 'mw1',
         'mw2', 'mids', 'memb', 'mbest', 'sparam', 'qlog', 'prow', 'qids', 'mids64', 'tcom', 'outsl', 'outh']
from vllm.models.deepseek_v41.amd.mono.gfx1250.plan import width_plan as _WP_rks
if bool(_WP_rks.PROC.rks_alloc):   # (router-union e) the spread router's K-half partials buffer: appended only when its width gate can be on (the default table unchanged)
    TPTRS = TPTRS + ['rks']
# sparam [48][8] (32 B a row, host-filled a step; sample.SPW): invT, topp, seed, greedy | invTd, hasq, qsrc, seed_acc.
# T > 0 rows use the recipe's prob drafting + block verification (markov / sample; ATOM dspark_prob_sample
# PROB_DRAFT + BLOCK_VERIFY), greedy rows the argmax match. qlog [8][5][32320] f32: this rank's draft logits of the step
# (read by the next step's verification), qids [8][5] i32 the drafts it was kept for (both persistent across steps);
# prow [48][8] f32 scratch.
SOFF_C1 = D.RECV_SLOTS * D.TP_TG * 16   # (TR <= 16: the TP area at the c1 slot size; rows.TPTG grows past it)


def soff():
    """(c16) bytes into a receive half of the sampling slots: past the TP area (D.RECV_SLOTS slots of rows.TPTG() words)."""
    return D.RECV_SLOTS * TPTG() * 16


def soff2():
    return soff() + SOFF2_REL()


SOFF2_C1 = SOFF_C1 + 4 * D.TP * 48 * SF.UNITS * 16
# (ctx TP) draft_ctx's main_proj exchange slots: past the sampling slots actually used (4 passes x TP sources x ROWS rows x
# UNITS units), before the Markov words
assert CX.CX_OFF_C1 >= SOFF_C1 + 4 * D.TP * SF.ROWS * SF.UNITS * 16 and CX.CX_OFF_C1 + CX.TPR * CX.CX_SRC <= SOFF2_C1
CX_TAG_LAYER = hx.LAYER_SLOTS - 1   # (ctx TP) the exchange's tag slot: past every layer's (target + draft + entries)
HEAD_LDS = max(HF.LDS8, 2 * 2 * 32 * 32 * 4)   # (h8) LDS the MXFP8 head needs at <= 16 rows (launch smem >= this)


def head_lds(rows):
    """(c4) The head's LDS for `rows` x rows (past 16: a second x-row group). NOT monotone in rows: past 48 rows (MTH >= 4) the head
    runs K-phased (head_once_r8p) and needs far less (TR48 323840 B, TR54 138240 B) -- bound a step by heads_lds, never head_lds(max)."""
    return max(HF.head_geom(rows)[3], 2 * 2 * 32 * 32 * 4)


def head_rows(T):
    """The rows the head of a T-row segment runs on (target(): SF.geom(T)[0]; draft(): SF.geom(TRD)[0])."""
    return SF.geom(T)[0]


def heads_lds(TR, TRD, ndr):
    """(tr54-fault) The LDS of the step's heads at the rows they really run on: the target head (always) and, with draft layers, the
    draft head. Each is sized on its own: head_lds is not monotone in rows, so head_lds(max(TR, TRD)) under-sized TR 54, whose
    draft head (QR 45, one phase: 323840 B) ran 7936 B past HWOFF 315904 -- over the helpers' words and pfdefer's parked-failure
    word at HWOFF + 16, which pf_flush then took for a failure (wild expiry-word stores: the TR54 first-launch page faults)."""
    return max(head_lds(head_rows(TR)), head_lds(head_rows(TRD)) if ndr else 0)


def i64(x):
    return fx.Int64(x)


def _ufl(x):
    return fx.Int32(hx.intrin(hx.i32(), "llvm.amdgcn.readfirstlane.i32", [fx.Int32(x)]))


def tptr(tp, name):
    v = hx.gload(tp + i64(TPTRS.index(name) * 8), fx.Int32, 2)
    return (fx.Int64(_ufl(v[1])) << 32) | (fx.Int64(_ufl(v[0])) & fx.Int64(0xFFFFFFFF))


# the target tail's code (head, sampling + verification, the draft context stages) -> L2 at its start (device.
# code_prefetch_near, bounded by the launch's recorded end; one CTA in 16: a cluster shares the L2): it runs once a step,
# after the layer loop's weight stream (ktrace gapS, 133K: the sampling passes' computation before each exchange 7-14 us)
TAIL_L2_KB = 96
TAIL_L2_ONE_IN = 16


@ASTRewriter.transform
def target(tp, t, b, sm, tc, recv, rank, head_d=4, ctx=None, T=None, kv_fp4=False, codeend=None, done=True, tep=None, smpv=False, smpn=False, smpd=False, ctxks=False, kv_rec=False):
    P = {k: tptr(tp, k) for k in ('xh', 'hw', 'logits', 's0', 's1', 's2', 's3', 'sids', 'dids', 'outtok', 'verdict', 'anc')}
    if fx.const_expr(codeend is not None):   # the head's and the sampling's code -> L2 (see TAIL_L2_KB)
        pc0 = hx.getpc()
        if b % TAIL_L2_ONE_IN == 0:
            hx.code_prefetch_near(t, b, codeend, TAIL_L2_KB, pc=pc0)
    handoff(tc, t, False)   # LY.HEAD (offset 0)
    ROWS_, CPR_ = SF.geom(T)   # (c2) sampling rows / CTAs a row of this step (T = 6: 6 x 32)
    (HF.head_once_r8p if HF.head_nph(ROWS_) > 1 else HF.head_once_r8)(P['xh'], P['hw'], P['logits'], t, t % 32, t // 32, sm, b, 2, 2, ROWS_)   # (h8) MXFP8 head: D = 2 (2 x 2 KB a wave in flight, as the bf16 head's 4 x 1 KB)
    handoff(tc + i64(LY.HEAD_DONE), t, False)
    # sampling + verification (outtok / verdict / anc written by CTA 0 after its last handoff) on the ROWS x CPR sampling
    # CTAs; the draft context KV on the others meanwhile (it sat inside the sampling's exchanges, on its critical path:
    # ctx0 12.1 + wkv 4.6 us, ktrace gapS; on 64 CTAs it takes ~29-36 us, fixture ctx64.py)
    # (brswap) the draft-context CTAs' branch first: the sampling CTAs' code placed after the ctx split's
    if b >= ROWS_ * CPR_:
        if fx.const_expr(ctx is not None):
            # (ctx TP, with the step epoch) main_proj split over the ranks, its columns exchanged in the receive halves
            CX.ctx_split(ctx, t, b, T, tc + i64(LY.CTX_SPLIT), ROWS_ * CPR_, CX.CTAS - ROWS_ * CPR_, kv_fp4, kv_rec=kv_rec,
                         **({} if tep is None else dict(recv=recv, rank=rank, tag=hx.epoch32(tep, fx.Int32(CX_TAG_LAYER), 0))), ks=ctxks)
        # (dpre3) D's pre-verdict part on the first draft-context CTA after its ctx_split (it finishes ~10 us before the
        # sampling's last handoff): P4's handoff count -> the global buffer (rec2) + a count CTA 0's D waits on
        if fx.const_expr(not smpd):   # (sample-tail s4: with smpd the sampling runs it)
            if b == ROWS_ * CPR_:
                SPF.dpre_global(tc + i64(LY.SAMPLE), t, tptr(tp, 'sparam'), P['dids'], tptr(tp, 'qids'), tptr(tp, 'prow'),
                                P['sids'], P['s2'], TR=T)
    else:
        SPF.sample_once_p(P['logits'], P['s0'], P['s1'], P['s2'], P['s3'], P['sids'], tc + i64(LY.SAMPLE), t, b, sm, HF.VR,
                          [r + i64(soff()) for r in recv], rank, (1 if tep is None else hx.epoch32(tep, fx.Int32(hx.LAYER_SLOTS - 2), 0)), tptr(tp, 'sparam'), tptr(tp, 'qlog'), P['dids'],
                          tptr(tp, 'prow'), P['outtok'], P['verdict'], P['anc'], tptr(tp, 'qids'), com=tptr(tp, 'tcom'),
                          outsl=tptr(tp, 'outsl'), outh=tptr(tp, 'outh'), dpg=P['s2'], TR=T, vload=smpv, nucl_only=smpn, dpre_in=smpd)
    # done: the verify's outputs reach the rest of this launch (one launch: the draft entry reads them); a launch that
    # ends here leaves them to stream order (the draft launch, the host's copies after its end event)
    if fx.const_expr(done):
        handoff(tc + i64(LY.VERIFY_DONE), t, False)


@ASTRewriter.transform
def draft(tp, t, b, sm, tc, recv, rank, head_d=4, tep=None, TRD=5):
    P = {k: tptr(tp, k) for k in ('hw', 'anc', 'dh', 'dlog', 'mw1', 'mw2', 'mids', 'memb', 'mbest')}
    (HF.head_once_r8p(P['dh'], P['hw'], P['dlog'], t, t % 32, t // 32, sm, b, 2, 2, SF.geom(TRD)[0]) if HF.head_nph(SF.geom(TRD)[0]) > 1
     else HF.head_once_r8(P['dh'], P['hw'], P['dlog'], t, t % 32, t // 32, sm, b, 2, 2, SF.geom(TRD)[0], HF.TPC_T))   # (h8) MXFP8 head: D = 2 (2 x 2 KB a wave in flight, as the bf16 head's 4 x 1 KB); (c16) rows past one 16-row group: the multi-pass head
    MPF.head_local(t)   # (no DRAFT_HEAD_DONE all-CTA handoff: Markov CTA b reads only head CTA b's tiles)
    MPF.markov_once(P['dlog'], P['anc'], P['mw1'], P['mw2'], P['mids'], P['memb'], P['mbest'], tc + i64(LY.MARKOV),
                    [r + i64(soff2()) for r in recv], rank, (101 if tep is None else hx.epoch32(tep, fx.Int32(hx.LAYER_SLOTS - 3), 0)), t, b, sm, tptr(tp, 'sparam'), tptr(tp, 'qlog'), tptr(tp, 'qids'),
                    ids64=tptr(tp, 'mids64'), TPC=HF.TPC_T, nreq=min(MPF.NREQ, -(-TRD // D.DSPARK_W)))   # (mtp-accept mk16) the step's requests: B rows past 8 staged on the wide steps
