# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Ported from ROCm/ATOM e136fee24 (pull request 4540): atom/models/deepseek_v41/mono/gfx1250/kernels/step.py
# ruff: noqa
# fmt: off
"""The whole decode step as one persistent FlyDSL kernel (4-GPU TP, one build per rank and target width).

  target entry   the input ids' embedding -> block state (R = 4 copies, pre (1,0,0,0)) -> layer 0's attention front
  40 target layers  attention body (attention: A, kv, C, [indexer: iq / iw / compressor GEMM, iquant / compressor rows,
                 scorer + top-512 selection], D, E, F + wo_b cluster), TP1 all-reduce -> y1; then the two fronts with one
                 copy of the code (front.front_any: FFN front -> router ids -> routed + shared MoE (moe) -> combine
                 -> TP2 -> y2; attention front of the next layer); the draft context taps on the tap layers
  target tail    head -> 4-rank sampling -> verify (tail); the draft context KV (draft_ctx) inside the sampling
                 exchanges
  draft entry    the draft block's metadata from the verify, block state (anchor embedding / noise rows) -> draft stage
                 0's attention front
  3 draft layers the same layer code traced with the draft shape (TRD rows, 128-expert top-3 router, kmeta_d / kvw_d /
                 rpos_d metadata)
  draft tail     draft head -> Markov block drafts; the step epoch's end

Pointers: kernel args (attention), the device table `fp` (FPTRS, then ATAB, then the per-layer rows LKEYS) and the
step-tail table `tp`. Handoffs are fence-free with device-scope exchange stores. The receive buffers are double-buffered
by step parity (tp_epoch_begin / tp_epoch_end). Every handoff counter, the fixed LDS regions and the layer-table
rows are named in layout.py; the indexer's and the MoE's per-step arithmetic is in index_plan.py / moe_plan.py.
"""
from __future__ import annotations

from typing import NamedTuple


import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.typing import Int64

from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import device as hx
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels.rows import RECV_HALF_FOR, SAMP_BYTES, SERVE_MAX_ROWS, TPTG
import os
import sys
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import dims as D
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import layout as LY
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import front as FS
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import moe as MS
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import lds_map as LM
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import cta_map as CM
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import tail as ST
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import attention as AS
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import index_query as IS
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import compressor as CS
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import draft_ctx as CX
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import index_score as SC
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import topk as TK
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import engram as ES
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels.rows import PAYB, MRW, PASSES, TGx
from vllm.models.deepseek_v41.amd.mono.gfx1250.plan import width_plan as WP   # (cN width plan P1: build-time assertion only)
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels.attention import (CL, CTAS, KWOA, NWOA, QL, THREADS, handoff, i64, pf_rows, smem_layout, stage_A,
                         stage_C, stage_D, stage_E, stage_F_cluster, stage_kv, tp_allreduce)

DRAFT_NE, DRAFT_TOPK = D.DRAFT_EXPERTS, D.DRAFT_TOPK
DSPARK_W = D.DSPARK_W          # the DSpark block width: a build's draft requests = its draft rows // 5
TENTRY_ROW = LY.TARGET_ENTRY_ROW       # the layer-table row of the target entry's attention front (tables.StepTables: after 40 + 3 layers and the draft entry)

FRONT_LDS_OFF = LY.FRONT_LDS                # keep the TP payload ([TR][20] f32 at LDS 0) intact
FPTRS = ['R', 'y', 'pre', 'post', 'comb', 'fnh', 'fnl', 'hsc', 'hbs', 'nw', 'gate', 'gbias', 'Rout', 'xn', 'fx8', 'fxs', 'part', 'plog', 'cand', 'cands', 'npre', 'npost', 'ncomb', 'ids', 'wts', 'mout', 'mid8', 'midc', 'afnh', 'afnl', 'ahsc', 'ahbs', 'anw', 'aRout', 'axn', 'anpre', 'anpost', 'ancomb', 'tp2out', 'cyc', 'y1', 'y2', 'shplane', 'kmeta', 'knsel', 'ksel', 'kvw', 'rpos', 'iq', 'iwp', 'iq_out', 'iqs_out', 'iw_out', 'xh', 'cpart', 'ilvl', 'aux8', 'auxs', 'tpep', 'kmeta_d', 'kvw_d', 'rpos_d', 'dR', 'dy', 'dpre', 'dpost', 'dcomb', 'emb', 'noise', 'x8', 'xs', 'ctxtab', 'dgeom', 'tids', 'eng8', 'engs', 'engkv', 'engpart', 'mroute', 'mchist', 'englook']   # the step's pointers, in a device table (kernel arg `fp`):
# as ~30 more kernel args they pushed SGPRs into spills and a 64-bit VGPR spill whose ~45 scratch reloads each waited,
# by the in-order loadcnt, for every outstanding load of the stage they sat in
ATAB = ("x8 xs wqkv wqkv_s qnw kvnw wqb wqb_s kv sel sink rcos rsin woa woa_s wob wob_s qkv_part qkv ss qr8 qrs kvn q "
        "apart aml o8 os_ y8 ys ypart out opart tpout").split() + [f"recv{o}" for o in range(D.TP)]   # attention pointers (after FPTRS in fp); recv0..: the TP ranks' receive buffers
LKEYS = ("wqkv wqkv_s wqb wqb_s woa woa_s wob wob_s qnw kvnw sink fnh fnl hsc hbs nw gate gbias "
         "afnh afnl ahsc ahbs anw mw13 ms13 mw2 ms2 rcos rsin shplane ksel knsel kring lflags iqw iqws iww cwkv cnw cape cwk cknw cplan wplan ccap wcap cmain crpp cprow cplane ckv cscore cstate btab bstride slots ibat ibound iplane irpp ilog ilw isel irow imain ibmax icand engw engws enggw engemb iscale kwd kws kmd kms gatef wkv wstr wbt wbts mkv mstr msh istr").split()   # ksel/knsel: the layer's topk owner's selection; kring: ring start row   # rcos/rsin: this layer's RoPE row table (window or global, by the layer's ratio)   # a*: the attention front at the END of layer Ly = layer Ly+1's weights (host fills)
BLOCK = 2 * THREADS   # (16-wave CTA) the step body's launch: waves 0..7 the step, 8..15 the helpers (target_layer)
WAVES_PER_EU = 4      # the step body's occupancy hint (FlyDSL rocdl.waves_per_eu): caps its VGPRs at 256
RECV_HALF = RECV_HALF_FOR()   # bytes a parity half of a receive buffer (TP regions of TPTG() words + tail): rows.py's single source of SERVE_MAX_ROWS
STOP_OFF = 2 * RECV_HALF   # a receive buffer's STOP word, past the two halves (never zeroed a step; runner: stop_off(rows))
IXR_OFF = STOP_OFF + hx.WMAP_OFF + hx.WMAP_BYTES   # (idx-dedup rank split) the selections' exchange area [rows][512] LL words, past the STOP area, pfdefer's first-failure records and the waitmap (runner IXR_BYTES)
assert IXR_OFF >= STOP_OFF + hx.WMAP_OFF + hx.WMAP_BYTES and hx.WMAP_OFF >= hx.FFS_OFF + 16 * CTAS, (IXR_OFF, STOP_OFF)   # (idx-dedup) past the first-failure records and the waitmap
IXR_BYTES = (SERVE_MAX_ROWS + 24) * 512 * 8   # the selections' exchange area (runner.IXR_BYTES)
LITE_OFF = IXR_OFF + IXR_BYTES   # (rot, kt-lite) a rotating build's target launch: each CTA's start stamp, [CTA 256] x 4 B by hardware index, past every area a peer writes
LITE_BYTES = 4 * CTAS
MFWIN_S = 4.0    # (idx-dedup mfwin) select_mf's anchor window half width when the gate (YF_MFWIN_MIN) is on (MA_S 2.0 otherwise)
MFP2_U = 4       # (idx-dedup mfp2) select_mf's second pass: keys a thread in flight a round when the gate (YF_MFP2_MIN) is on


def stop_off(rows=None):
    return STOP_OFF


assert ES.look_off() >= ST.soff2() + 4096 and ES.look_end() == RECV_HALF   # (englook) its words past the tail's
# (build-time receive-half map check, TP4 / TP8: the offsets inside one parity half, in address order, must not overlap and must
# fit the half; each is derived from TP and SERVE_MAX_ROWS, so either moves them)
assert ST.soff() == D.RECV_SLOTS * TPTG() * 16, "recv: sampling area not past the TP regions"
assert CX.cx_off() >= ST.soff() + SAMP_BYTES() and CX.cx_off() + CX.TPR * CX.CX_SRC <= ST.soff2(), "recv: draft-context slots outside [sampling end, SOFF2)"
assert ST.soff2() + 4096 <= ES.look_off(), "recv: Markov words overlap the Engram look block"
assert ES.look_end() == RECV_HALF and RECV_HALF % 16 == 0 and STOP_OFF == 2 * RECV_HALF, "recv: half end / STOP word"
for _tr in (6, 12, SERVE_MAX_ROWS):   # the served widths: the Engram look block and the Engram kv words (inside a TP slot, past tp3's words) fit
    assert ES.look_ok(_tr), ("recv: Engram look block too large", _tr)
    assert ES.eng_eoff(_tr) + ((_tr + 7) // 8) * ES.ENT * 32 <= TPTG(), ("recv: Engram kv words outside the slot", _tr)
RKOFF = LY.RKEEP        # LDS: the residual streams kept between the fronts
# (build-time LDS map check, TP4 and TP8: the MoE's fixed absolute LDS regions, in address order, must not overlap; every one
# of them only shrinks with TP, its start fixed)
assert FRONT_LDS_OFF + MS.MOE_LDS <= MS.SHDL, "LDS: MoE area past the shared down slice"
assert MS.SHDL + 8 * MS.DNU * MS.UNIT8 <= MS.SHAL, "LDS: shared down slice past SHAL"
assert MS.SHAL + MS.MROW + MS.KCODES <= MS.PAL, "LDS: shared MID row past PAL"
assert MS.DFL + 8 * 32 <= MS.X8LO, "LDS: pick-wave MID rows / DFL past X8LO"
assert MS.X8LS + 6 * 160 + 1024 <= MS.DRED, "LDS: x8 codes past DRED"
assert MS.DRED + 7 * 512 + 64 * 4 <= RKOFF, "LDS: down partials past the residual streams"
assert ST.SPF.ZOFF == ST.SF.HB_END, "LDS: sampling z chunk not at the end of the histogram records"
LCB = LY.LAYER_BYTES             # (+ 128..255: the TP1 / TP2 column-group counters, gpub / gwait)  # bytes of handoff counters a layer (16: the indexer layers' extra phases use 4, 44.., 60)
IDX_LEVELS = 3        # selection-tree capacity (the index capacity buffers.ILW); actual passes depend on the current bound
MC_SLOTS = D.LAYERS + 4          # mchist slots of TK.MC_LAYER: a layer each, the l20 block / ordered-count slots, select_mc's per-CTA tie counts


def _mc_layout(rows):
    """mchist's layout for `rows` row slots (the topk row-slot formulas at MC_ROWS = rows; one function so the c1 layout (rows 8)
    and the wide builds' layouts come from the same arithmetic): [MC_SLOTS] x TK.MC_LAYER(rows) i32, then select_ma's histograms
    (TK.MA_SLOTS x [rows][256]), select_mf's (TK.MF_SLOTS x [rows][256]) -- zeroed at the step's entry (up to MC_ZERO) -- then the
    kept slots (the anchors; select_mf's bin lists), then select_ma's transient bin lists (one area). Returns
    (ma_off, mf_off, mc_zero, ma_kb, mf_kb, mal_off, total)."""
    layer = 4 * rows * 256 * 4 + TK.mc_ctr_bytes(rows)   # topk.MC_LAYER = MC_HIST + MC_CTR at MC_ROWS = rows (atomsplit: the returning atomics' words on their own lines)
    hist = MC_SLOTS * layer
    ma_off = hist
    mf_off = ma_off + TK.MA_SLOTS * (rows * 256 * 4)
    mc_zero = mf_off + TK.MF_SLOTS * (rows * 256 * 4)
    ma_kb = mc_zero
    mf_kb = ma_kb + TK.MA_SLOTS * TK.anc_bytes(rows)   # the anchors [rows] f32 of a slot (64 B at least)
    mal_off = mf_kb + TK.MF_SLOTS * (TK.anc_bytes(rows) + rows * TK.MF_CAP * 8)
    return ma_off, mf_off, mc_zero, ma_kb, mf_kb, mal_off, mal_off + rows * 256 * 8


MC_BYTES1 = _mc_layout(8)[6]      # the c1 layout (rows <= 8): at the start of mchist, so its addresses are those of c1
MC_BYTES = MC_BYTES1 + _mc_layout(max(16, TK.mc_rows(SERVE_MAX_ROWS)))[6]   # (buffers.py) mchist's size: c1's layout, then the widest serve build's layout past it
MCBASE = 0
MA_OFF, MF_OFF, MC_ZERO, MA_KB, MF_KB, MAL_OFF, _ = _mc_layout(8)


def configure_mc(TR):
    """(c2) The selection's scratch for a TR-row build: the row slots topk.mc_rows(TR); 8 rows use mchist from byte 0 (c1's
    layout, unchanged), wider builds their own layout past it (the kept anchors of the two layouts never alias)."""
    global MCBASE, MA_OFF, MF_OFF, MC_ZERO, MA_KB, MF_KB, MAL_OFF
    TK.configure(TR)
    hx.set_wide_step(TR > 8)   # (the cold poll back-off applies to wide steps only: TR <= 8 keeps the head's hot polls)
    rows = TK.mc_rows(TR)
    MCBASE = 0 if rows == 8 else MC_BYTES1
    MA_OFF, MF_OFF, MC_ZERO, MA_KB, MF_KB, MAL_OFF, _ = _mc_layout(rows)
    assert rows == 8 or MC_BYTES1 + _mc_layout(rows)[6] <= MC_BYTES, (rows, MC_BYTES)   # (c16) the build's layout must fit mchist as buffers.py allocates it


def assert_trace_state(TR):
    """(trace-time tripwire) the module globals the traced code reads (hx.WIDE_STEP, topk's row-slot constants, this module's MC layout) must be the ones of the width being traced; they are set by configure_mc(TR) and
    re-derived at the start of every trace, so a mismatch means something changed a global between that and here (another build, a stray set_wide_step)."""
    rows = TK.mc_rows(TR)
    exp = _mc_layout(rows)
    bad = []
    if hx.WIDE_STEP != (TR > 8):
        bad.append("WIDE_STEP %r for TR %d" % (hx.WIDE_STEP, TR))
    if (TK.MC_CTR, TK.CTR_RET, TK.MC_LAYER) != (TK.mc_ctr_bytes(rows), TK.ctr_ret_off(rows), 4 * rows * 256 * 4 + TK.mc_ctr_bytes(rows)):
        bad.append("topk counter block (MC_CTR %d, CTR_RET %d, MC_LAYER %d) not of %d rows" % (TK.MC_CTR, TK.CTR_RET, TK.MC_LAYER, rows))
    if TK.MC_ROWS != rows:
        bad.append("topk.MC_ROWS %d != %d" % (TK.MC_ROWS, rows))
    if TK.MF_KLIST != TK.anc_bytes(rows) or TK.MA_KEEP != TK.anc_bytes(rows):
        bad.append("topk anchor slots (MF_KLIST %d, MA_KEEP %d) != anc_bytes(%d) %d" % (TK.MF_KLIST, TK.MA_KEEP, rows, TK.anc_bytes(rows)))
    if MCBASE != (0 if rows == 8 else MC_BYTES1):
        bad.append("MCBASE %d" % MCBASE)
    if (MA_OFF, MF_OFF, MC_ZERO, MA_KB, MF_KB, MAL_OFF) != tuple(exp[:6]):
        bad.append("MC layout %r != %r" % ((MA_OFF, MF_OFF, MC_ZERO, MA_KB, MF_KB, MAL_OFF), tuple(exp[:6])))
    if bad:
        raise AssertionError("trace state of the wrong width (tracing TR %d): %s" % (TR, "; ".join(bad)))


def mchist(fp):
    """The build's selection scratch base (mchist + its layout's base)."""
    return fptr(fp, "mchist") + i64(MCBASE) if MCBASE else fptr(fp, "mchist")
IPF_KB = 32           # instruction prefetch (KB) before the fronts / the MoE
FPF_SPLIT = True      # (front prefetch layout; the step build does not prefetch the front weights)



def _m24c(v):   # (m24) an i32 constant operand for llvm.amdgcn.s.setreg
    from flydsl.expr import arith as _ar
    from flydsl.expr.typing import T as _T
    return _ar.unwrap(_ar.constant(v, type=_T.i32))

def fptr(fp, name):
    """Pointer `name` from the table (wave-uniform: a scalar load, scalar cache). (sgpr-budget SGB_ATAB) off an opaque fp: fp + 8 i is the
    s_load's immediate at this use, never a hoisted / shared fp + C held live."""
    return hx.sload64((hx.opaque_s64(fp) if hx.sgb(hx.SGB_ATAB) else fp) + i64(FPTRS.index(name) * 8))


@ASTRewriter.transform
def tp_epoch_begin(recv, fp, rank, zero=None):
    """(this step's receive bases, its epoch). Step e uses half e & 1 of every rank's receive buffer; this rank zeroes its
    own other half (the next step's) now: a peer writes there only in step e + 1, which it reaches after this rank's step-e
    pushes (issued after these stores drained at the first handoff; in the draft launch, which has no entry handoff since
    dfront, at the last layer's LAYER_END handoff before the draft head / Markov pushes), and every step-e word for this
    rank lands before this rank leaves step e (it polls them all)."""
    # (nsg) a device-scope relaxed load, not a plain one: LLVM scalarizes a plain uniform global load (s_load, the only one in the
    # step), and that single scalar load decides which of two whole-body compile states (register allocation / hazard nops) the step
    # comes out as: with it the slower one (target 40195 instr, vgpr_spill 0), without it the faster (40152, spill 5; 43% of the
    # instructions differ), -30..-47 us a step in the loopback ab2 (loopback KT0, 6 arms of two kinds of code). The word is
    # written only by tp_epoch_end (CTA 0, after the last handoff), so the scalar and the atomic load read the same value
    ep = hx.gload(fptr(fp, "tpep"), fx.Int32, scope="agent")
    half = i64(ep & 1) * RECV_HALF
    other = recv[rank] + i64((ep + 1) & 1) * RECV_HALF
    t = hx.opaque_v(fx.thread_idx.x)
    b = hx.opaque_s(hx.rot_bid())
    zv = fx.Vector.from_elements([fx.Int32(0)] * 4, fx.Int32)
    n16 = RECV_HALF_FOR() // 16
    if zero is None:   # (S3 epz, S1 939c) every handoff tag carries the epoch: each half cleared every 2^20 epochs only
        zero = (ep & fx.Int32((1 << 20) - 1)) <= fx.Int32(1)
    if zero & (t < THREADS):   # (the 16-wave CTA's helpers: none)
        for k in range_constexpr((n16 + CTAS * THREADS - 1) // (CTAS * THREADS)):   # (the last pass clamped: repeated zeros)
            hx.gstore_b128_sys(other + i64(fx.min(b * THREADS + t + k * (CTAS * THREADS), fx.Int32(n16 - 1))) * 16, zv)   # (cN rxsys) SCOPE_SYS, not nt: an nt line left dirty in this GPU's cache could be written back over a peer's later SYS push
        hx.wait_storecnt0()
    return [r + half for r in recv], ep


@ASTRewriter.transform
def tp_epoch_end(fp, ep, fin=None):
    """The next step's epoch (CTA 0 thread 0, after the last handoff: every CTA read this step's at its start)."""
    t = hx.opaque_v(fx.thread_idx.x)
    b = hx.opaque_s(hx.rot_bid())
    if fin is None:
        fin = fx.Int32(1) != fx.Int32(0)
    if (b == 0) & (t == 0) & fin:
        hx.gstore(fptr(fp, "tpep"), ep + 1)


class LazyC(dict):
    """Stage context whose pointer entries are emitted at each access: key -> thunk (a scalar table load, + offset)."""
    def __init__(self, thunks, **kw):
        super().__init__(**kw)
        self._th = dict(thunks)
        for k in thunks:
            dict.__setitem__(self, k, None)

    def __getitem__(self, k):
        if k in self._th:
            return self._th[k]()
        return dict.__getitem__(self, k)

    def get(self, k, d=None):
        return self[k] if k in self else d

    def with_(self, **kw):
        n = LazyC({k: v for k, v in self._th.items() if k not in kw},
                  **{k: dict.__getitem__(self, k) for k in self if k not in self._th and k not in kw})
        n.update(kw)
        return n


def cwith(c, **kw):
    return c.with_(**kw) if isinstance(c, LazyC) else dict(c, **kw)


def entry_front(fp, sm, b, row, ne, topk, last=False, TR=0):
    """A segment entry's attention front (front CTAs): the block state (dR / dy / dpre / dpost / dcomb) through the
    attention front of layer-table row `row` (its a* weights) -> axn / x8 / xs / the gates; R kept in LDS (first)."""
    nof = fx.Int32(0) != fx.Int32(0)
    tq = hx.opaque_v(fx.thread_idx.x)
    cu = dict(t=tq, b=b, w=tq // 32, l=tq % 32, sm=sm + FRONT_LDS_OFF, rms_eps=D.RMS_EPS, hc_eps=1e-6, norm_eps=D.RMS_EPS,
              R=fptr(fp, "dR"), y=fptr(fp, "dy"), pre=fptr(fp, "dpre"), post=fptr(fp, "dpost"), comb=fptr(fp, "dcomb"),
              fnh=ltab(fp, row, "afnh")(), fnl=ltab(fp, row, "afnl")(), hsc=ltab(fp, row, "ahsc")(),
              hbs=ltab(fp, row, "ahbs")(), nw=ltab(fp, row, "anw")(), gate=ltab(fp, row, "gate")(),
              gbias=ltab(fp, row, "gbias")(), Rout=fptr(fp, "aRout"), xn=fptr(fp, "axn"), x8=fptr(fp, "x8"),
              xs=fptr(fp, "xs"), part=fptr(fp, "part"), plog=fptr(fp, "plog"), cand=fptr(fp, "cand"),
              cands=fptr(fp, "cands"), npre=fptr(fp, "anpre"), npost=fptr(fp, "anpost"), ncomb=fptr(fp, "ancomb"),
              ids=fptr(fp, "ids"), wts=fptr(fp, "wts"), isffn=nof, xs32=fx.Int32(1) != fx.Int32(0), merge=nof,
              rk=sm + RKOFF, first=fx.Int32(1) != fx.Int32(0), last=(fx.Int32(1) != fx.Int32(0)) if last else nof, hdev=True, ne=ne, topk=topk)
    FS.front_any(cu)
    for ps_ in range_constexpr(1, -(-TR // (FS.NG * FS.TG))):   # (c16) the c1 front covers NG x TG = 48 tokens a pass: TR > 48 rows 48.. were never fronted (zero R / x8 / pre / post / comb for them: rows >= 48 of the whole step came out zero)
        AS.cluster_sync()   # (s96bisect sync) the pass reuses the cluster's part / plog slots: every CTA of the cluster past the previous pass's front_E2 reads first
        FS.front_any(dict(cu, tok0=ps_ * FS.NG * FS.TG))


@ASTRewriter.transform
def gpub(base, b, t):
    """A TP CTA's y (device-scope stores) is out: count it in its column group b // 16 (16 CTAs a group)."""
    hx.wait_storecnt0()
    hx.bar()
    if t == 0:
        hx.atomic_add(base + i64(b // 16) * 4, 1)




def dent_ap(fp, tep, lend):
    """(pointer, tag) of the draft entry's owner flags (site F_AP): layer slot lend + 1 (NL + NDR + 1), which no layer
    uses (the layers' F_AP writers post slots Ly + 1 <= NL + NDR) -- not slot NL, the target's last layer posts F_AP
    NL for its head input (xh_out) -- so draft stage 0 waits for the entry's owners only."""
    assert lend + 1 < hx.LAYER_SLOTS
    return (fptr(fp, "plog") + i64(V3F0 + F_AP[0]) + i64(((lend + 1) % 2) * 4096),
            hx.epoch32(tep, fx.Int32(lend + 1), F_AP[1]))


def _ctxtab(fp, ndr):   # (plain python) the draft context table when the step has draft layers
    return fptr(fp, "ctxtab") if ndr else None


def _lrow(fp, Ly):
    """(sgpr-budget SGB_LTAB) layer Ly's row base fp + 8 Ly NK from an opaque fp and an opaque Ly, formed at this use: the key's offset
    (8 (NT + idx)) is the s_load immediate -- not one fp + 8 (NT + idx) per key hoisted out of the layer loop (build-gate / sgpr-budget:
    &ltab:lflags / kring / ahsc / mw13 / mw2 held across the whole loop, 2 SGPRs each) nor a held 64-bit Ly product."""
    return hx.opaque_s64(fp) + i64(hx.opaque_s(fx.Int32(Ly))) * (len(LKEYS) * 8)


def ltab(fp, Ly, name):
    """Thunk: per-layer pointer `name` of layer Ly (row Ly of the layer table)."""
    def f():
        if hx.sgb(hx.SGB_LTAB):
            return hx.sload64(_lrow(fp, Ly) + i64((len(FPTRS) + len(ATAB) + LKEYS.index(name)) * 8))
        return hx.sload64(fp + (i64(len(FPTRS) + len(ATAB)) + i64(Ly) * len(LKEYS) + i64(LKEYS.index(name))) * 8)
    return f


def lsel(fp, Ly, isf, n0, n1):
    """Per-layer pointer n0 (isf) or n1, one scalar load."""
    ix = isf.select(fx.Int32(LKEYS.index(n0)), fx.Int32(LKEYS.index(n1)))
    if hx.sgb(hx.SGB_LTAB):
        return hx.sload64(_lrow(fp, Ly) + (i64(len(FPTRS) + len(ATAB)) + i64(ix)) * 8)
    return hx.sload64(fp + (i64(len(FPTRS) + len(ATAB)) + i64(Ly) * len(LKEYS) + i64(ix)) * 8)


def atab(fp, name, off=None):
    """Thunk: pointer `name` of the attention table (after FPTRS in fp) [+ off]."""
    def f():
        v = hx.sload64((hx.opaque_s64(fp) if hx.sgb(hx.SGB_ATAB) else fp) + i64((len(FPTRS) + ATAB.index(name)) * 8))   # (sgpr-budget SGB_ATAB: see fptr)
        return v if off is None else v + off
    return f


def iprefetch(kb, kb0=0, nl=31):
    """Instruction prefetch of the next `kb` KB of code (from `kb0` KB on; s_prefetch_inst_pc_rel, 4 KB a request),
    issued before a handoff so the stage after it starts warm (the layer loop is larger than the instruction cache)."""
    for off in range(kb0 * 1024, kb * 1024, 4096):
        llvm.inline_asm(None, [], f"s_prefetch_inst_pc_rel {off}, null, {nl}", "", has_side_effects=True)


# (engentry) lflags of the rows before the Engram layers (kept with 128: the layer's kv / gate conditions unchanged):
# ENG_ENTRY the target entry ran their sharded kv (slot s of engkv: the s-th such row, ENG_ROWS), the row's own kv is off
ENG_ENTRY = 512
# (cN sw) the layer table's lflags bits, defined HERE and asserted disjoint: the existing bits (tables.py / compressor.py / engram.py: 1 index, 2 compressor, 4 ratio 1, 8 index layer, 16 ctx tap, 32, 64 reindex, 128 engram-next,
# 512 ENG_ENTRY) and the same-code A/B switch bits (a layer-table bit + an env var read at table build; both paths of the switched change are compiled in, so A / B differ in function, not in code layout)
LFLAG_BITS_USED = (1, 2, 4, 8, 16, 32, 64, 128, 512)
SGSW_BIT = 1 << 40   # sgspread: the new shared-UG path (YF_SGSW=0: the original)
DNUSW_BIT = 1 << 41   # dnu: the union down (YF_DNUSW=0: the per-row dn_row)
AHSW_BIT = 1 << 42   # ahelp: stage A's helper-wave chains (YF_AHSW=0: the 2-round main-wave loop)
# (1 << 43 is perf96's s96 P1, 1 << 44 the MTW 4 switch: both reserved, defined in their own branches)
STRIPESW_BIT = 1 << 45   # stripe: the routed UG's group -> CTA map striped i + s 240 (the single-c16 wide schedule) at TR > 48 (YF_STRIPESW=0: the contiguous blocks)
E4MSW_BIT = 1 << 46   # e4m: stage_E4's M groups (TR > 16) on one operand ring across the group boundary (YF_E4MSW=0: one ring a group, as before)
DMIDSW_BIT = 1 << 52   # dmid: the MID arrival counters for the DRAFT layers (YF_DMIDSW=0: the tag poll as before); set on the draft rows of the layer table (registry: handover/lflags_bits_c16.md)
DNUDSW_BIT = 1 << 48   # dnudraft: the union down for the DRAFT layers (top-3, TRD rows; YF_DNUDSW=0: the per-row dn_row); set on the draft rows of the layer table
POSTPFSW_BIT = 1 << 47   # postpf: ffn_post_owner's passes software-pipelined (pass p + 1's TP-independent loads before pass p; YF_POSTPFSW=0: loads in the body, as before)
DRFLAG_BIT = 1 << 49   # (borrow drflag) the draft layers' push arrival flags (the target's cN rflag: push_done + recv_owner's flag wait, one read an item) at TRD > 8 (YF_DRFLAG=0: the draft's per-item polls, as before); draft rows only
MTSASW_BIT = 1 << 51   # (borrow mts, stage A) stage A's (wqkv_a) M tiles w % 3, w % 3 + 3 on one K chain sharing the B loads at MT 4..6 (YF_MTSASW=0: one chain a round, as before; cN's ahelp shelved)
SGGC3SW_BIT = 1 << 55   # sggc3: the shared UG's token groups three a weight pass at TR > 32 (YF_SGGC3=0: two a pass, as before)
SGDRFSW_BIT = 1 << 59   # sgdrf: the DRAFT layers' shared UG by _shared_ug_one (sgspread's pass, 3 token groups a weight pass; YF_SGDRF=0: _shared_ug_pass, a pass a token group, as before); set on the draft rows
WTPSW_BIT = 1 << 38   # wtp: the routed SGS workers' shared tile BEFORE the top-k take (in the wait for the picks; x8 is ready ~20 us earlier) instead of after the union UG (the layer's last ~12-20 us); compiled where SegPlan.wtp; with wtp_lfl both placements and this bit picks (YF_WTPSW=0: after the union, as before); target rows
CB1RSW_BIT = 1 << 20   # cb1r's same-ELF A/B: the union down's combine + push in one round (moe.dn_combine_push1) vs the per-pass dn_combine_sum + push_row; read only where SegPlan.cb1r and cb1r_lfl (both forms compiled); YF_CB1RSW=0: the per-pass form; every row
DNQSW_BIT = 1 << 21    # dnq's same-ELF A/B: the routed down's units from the layer's queue (moe.dn_union_q) vs dn_union's static ranges; read only where SegPlan.dnq and dnq_lfl; YF_DNQSW=0: dn_union; target rows
UETSW_BIT = 1 << 17   # uet: one union entry table a layer (moe._uet_build at the UG's entry, read by ug_union / dn_union / dn_union_q; the helpers' streaming find), compiled in where the width plan's uet holds; YF_UETSW=0: the per-lookup derivation, as before; set on the target rows
UGCSW_BIT = 1 << 60   # ugc: the routed UG's group-slot cache (moe.ug_union, ug-round-impl), compiled in where the width plan's ugc (rows >= ugc_min) holds; YF_UGCSW=0: the per-round derivation, as before; set on the target rows
IQMSW_BIT = 1 << 58   # iqmts: stage_iq / stage_iw / the compressor GEMM's M tiles w, w + 3 on ONE K chain sharing the B loads at MT 4..6 (YF_IQMSW=0: one chain a round, as before)
RPFSW_BIT = 1 << 29   # (router-union rpf) router_v3's square-sum prologue with its row loads RPF_D rows ahead (bit-identical), compiled in where SegPlan.rpf (build parameter rpf_min); BOTH prologues, the bit picks (YF_RPFSW=0: a row at a time); every row
PSFSW_BIT = 1 << 61   # (d2b) the FFN post split onto the owner helpers, compiled in where the width plan's postsplitf (psf_split, target TR >= 66) holds; BOTH paths in the ELF, the bit picks (YF_PSFSW=0: the main waves run every pass, as before); set on the target rows
MTSSW_BIT = 1 << 50   # (borrow mts) stage C's (wq_b) M tiles w % 3, w % 3 + 3 on one K chain sharing the B loads at MT 4..6 (TR > 48; YF_MTSSW=0: one chain a round, as before)
D1WSW_BIT = 1 << 10   # (attn-d-onepass / band-mid d1w) D's softmax max in one wave: compiled in where SegPlan.d1w (build parameter d1w), BOTH paths, the bit picks (YF_D1WSW=0: the b6 form)
APCNTSW_BIT = 1 << 56   # (cN starve (b)) the apflag arrival counters, compiled in where the width plan's apcnt (apcnt_w) holds; BOTH paths in the ELF, the bit picks (YF_APCNTSW=0: no counter arrivals, the waiters poll the flags as before); every row
L1V4SW_BIT = 1 << 62   # (band-mid l1v4) mix_l1's b128 value-group sums (bit-identical): compiled in where SegPlan.l1v4 (build parameter l1v4), BOTH forms, the bit picks (YF_L1V4SW=0: the 4 B form); every row
B6SW_BIT = 1 << 30   # (band-mid B6 lfl, A/B only) with b6_lfl both worker-tile placements are compiled in where SegPlan.b6 and the bit picks: set = early on the shared CTAs (B6), clear = late on the routed workers; without b6_lfl (delivery) only B6's path, the bit unread; every row
D1PSW_BIT = 1 << 11   # (attn-d-onepass d1p) a CTA's two D blocks on one row cluster: compiled in where SegPlan.d1p (d1p_min / d1p_rows), BOTH paths, the bit picks (YF_D1PSW=0: the A+ passes)
E4ASW_BIT = 1 << 14   # (e4f3-impl e4a) stage_E4's K-eighth form: compiled in where SegPlan.e4a (build parameter e4a_min), BOTH forms, the bit picks (YF_E4ASW=0: the K-quarter form); every row
E4PFSW_BIT = 1 << 19   # (e4f3-impl e4a) the E4 CTAs' wo_a L2 prefetch before D (only where SegPlan.e4a; the bit picks: YF_E4PFSW=0 no prefetch); every row
E4QPSW_BIT = 1 << 18   # (e4f3-impl e4a) the K-eighth form's quantize passes pipelined + dword stores (only where SegPlan.e4a; YF_E4QPSW=0: a branch a pass, byte stores = e4a v1); every row
F3ASW_BIT = 1 << 15   # (e4f3-impl f3a) stage_F3's M-parity form: compiled in where SegPlan.f3a (build parameter f3a_min), BOTH forms, the bit picks (YF_F3ASW=0: the K-quarter form); every row
ABSTSW_BIT = 1 << 24   # (stagea-tail abst) stage_A's B operands from an LDS stash filled during the fan-in: compiled in where SegPlan.abst (build parameter abst), BOTH GEMM forms, the bit picks (YF_ABSTSW=0: B from wqkv as before); every row
D1ESW_BIT = 1 << 32   # (attn-d-onepass d1e) the two-pass hardware clusters' pass-0 merge before pass 1 (pass 1's keys under it): compiled in where SegPlan.d1e, BOTH paths, the bit picks (YF_D1ESW=0: after pass 1)
D1MSW_BIT = 1 << 31   # (attn-d-onepass d1m) pass 0's two-pass row clusters merged by the pass-1-idle CTAs: compiled in where SegPlan.d1m, BOTH paths, the bit picks (YF_D1MSW=0: their own CTAs after pass 1)
KVFSW_BIT = 1 << 28   # (attn-d-onepass kvf) the kv CTAs' helpers: this layer's kv rows before wave 8's hpp2 C-flag poll; compiled in where SegPlan.kvf, BOTH orders, the bit picks (YF_KVFSW=0: the old order)
_SW_BITS = (D1WSW_BIT, D1PSW_BIT, B6SW_BIT, L1V4SW_BIT, E4ASW_BIT, F3ASW_BIT, E4PFSW_BIT, E4QPSW_BIT, APCNTSW_BIT, SGSW_BIT, DNUSW_BIT, AHSW_BIT, STRIPESW_BIT, E4MSW_BIT, POSTPFSW_BIT, DNUDSW_BIT, DMIDSW_BIT, DRFLAG_BIT, MTSSW_BIT, MTSASW_BIT, SGGC3SW_BIT, SGDRFSW_BIT, IQMSW_BIT, PSFSW_BIT, UGCSW_BIT, KVFSW_BIT, D1MSW_BIT, D1ESW_BIT, UETSW_BIT, WTPSW_BIT, CB1RSW_BIT, DNQSW_BIT, ABSTSW_BIT, RPFSW_BIT)
CNC_BITS = (SGSW_BIT, DNUSW_BIT, STRIPESW_BIT, E4MSW_BIT, POSTPFSW_BIT, DNUDSW_BIT, DMIDSW_BIT, DRFLAG_BIT, MTSSW_BIT, MTSASW_BIT, SGGC3SW_BIT, SGDRFSW_BIT, IQMSW_BIT)   # (cN cnconst) the switches YF_CN_CONST=1 makes constants (all ON)
assert len(set(LFLAG_BITS_USED + _SW_BITS)) == len(LFLAG_BITS_USED) + len(_SW_BITS) and all(b_ & (b_ - 1) == 0 for b_ in LFLAG_BITS_USED + _SW_BITS), "lflags bits overlap"
assert all(sw_ > max(LFLAG_BITS_USED) for sw_ in _SW_BITS)
# (cN registry, handover/lflags_bits_c16.md) the switch bits other branches / agents own, listed here so a clash with ours is a build-time failure: bit -> (name, owner)
OTHER_SW_BITS = {43: "P1 (perf96 s96)", 44: "MTW4SW (cn-stagea)",}
assert not (set(OTHER_SW_BITS) & {b_.bit_length() - 1 for b_ in _SW_BITS}), "lflags switch bit clash with another owner's: %r" % sorted(set(OTHER_SW_BITS) & {b_.bit_length() - 1 for b_ in _SW_BITS})
assert len({b_.bit_length() - 1 for b_ in _SW_BITS}) == len(_SW_BITS) and max(b_.bit_length() - 1 for b_ in _SW_BITS) <= 62, "lflags switch bits: duplicate or past bit 62"
# (cN lflags banks, main 12-08) lflags is a SIGNED int64 row word: bit 63 is never a switch (1 << 63 overflows the int64 table write and
# fx.Int64). Switch bits live in two banks: 10..39 (opened 12-08; new switches allocate upward from 10: d1w 10, d1p 11) and 40..62.
# Bit 8 and bits 0..7 / 9 are the functional bits' range. Bits pending reclaim (their branches not closed) are not allocated anew.
LFLAG_SW_BANKS = ((10, 39), (40, 62))
LFLAG_NO_ALLOC = {43: "P1 (perf96) pending reclaim", 44: "MTW4SW (cn-stagea) pending reclaim", 53: "U4SW (borrow) pending reclaim", 54: "hpp2flow (diag) pending reclaim"}
assert all(any(lo_ <= b_.bit_length() - 1 <= hi_ for lo_, hi_ in LFLAG_SW_BANKS) for b_ in _SW_BITS), "lflags switch bit outside the banks 10..39 / 40..62"
assert not ({b_.bit_length() - 1 for b_ in _SW_BITS} & set(LFLAG_NO_ALLOC)), "lflags switch bit on a bit pending reclaim: %r" % sorted({b_.bit_length() - 1 for b_ in _SW_BITS} & set(LFLAG_NO_ALLOC))


# (width plan P2) the named width predicates live in the plan (plan/width_plan.py: its rules use them); re-exported here for callers
wg_stripe, wg_sgdrf, wg_mx0all, wg_postsplit, wg_cblds, wg_dnud = WP.wg_stripe, WP.wg_sgdrf, WP.wg_mx0all, WP.wg_postsplit, WP.wg_cblds, WP.wg_dnud


def x8c_plan_check(sp, mcnt, mcstr, DRS, TR):
    """(band-mid x8cw, build time) x8cw needs the MID-counter slot (mcnt != 0: TR > 8, udir) and the segment the plan resolved; then
    the exactly-once count (x8c_count_check)."""
    assert mcnt != 0 and mcstr > 0, ("x8cw needs the MID-counter slot", TR)
    assert sp.seg == ("draft" if DRS else "target"), ("x8cw: plan segment", sp.seg, DRS)
    assert (mcstr // 8 - 8 + MS.X8C_WORD) * 8 < mcstr, "x8cw: the counter word past its slot"
    x8c_count_check(TR)


def x8c_count_check(TR):
    """(band-mid x8cw, build time, plain python) the x8 arrival counter's target is TR: every row 0..TR-1 must be counted exactly ONCE by its
    publishers, with layer_part's own predicates -- the routed row CTAs (rslot: row rr_, slice ss_; rr_ < TR, ss_ == 0, b < RCTA0: x8_pub) and the
    shared CTAs (jsh: row jsh where (jsh, 0)'s CTA is a router CTA -- x8_pub / x8_flag -- then rows jsh + 16 (TR > 16) and jsh + 16 q,
    q = 2 .. ceil(TR / 16) - 1). Too few: the wait times out (STOP at SITE_X8C); too many: B is read before the last row -- asserted here."""
    cnt = [0] * TR
    for b in range(FS.CTAS):
        if MS.SC0 <= b < MS.SC0 + MS.NSC:
            continue
        i = b if b < MS.SC0 else b - MS.NSC
        rr_, ss_ = i // MS.NRC, i % MS.NRC
        if rr_ < TR and ss_ == 0 and b < FS.RCTA0:
            cnt[rr_] += 1
    for jsh in range(MS.NSC):
        ip = jsh * MS.NRC
        if jsh < TR and (ip if ip < MS.SC0 else ip + MS.NSC) >= FS.RCTA0:
            cnt[jsh] += 1
        if TR > 16 and jsh + 16 < TR:
            cnt[jsh + 16] += 1
        for q_ in range(2, (TR + 15) // 16):
            if jsh + 16 * q_ < TR:
                cnt[jsh + 16 * q_] += 1
    bad = [(r, n) for r, n in enumerate(cnt) if n != 1]
    assert not bad, ("x8cw: x8 rows not counted exactly once (row, count)", TR, bad)


def b6_k():
    """(band-mid B6, plain python) each shared CTA jsh's early worker tiles: NSC + jsh + NSC k, k < b6_k() (tile < SHT); every worker tile
    NSC .. SHT - 1 exactly once (asserted), so the routed CTAs' late worker path is not traced with b6."""
    nw = MS.SHT - MS.NSC
    K = -(-nw // MS.NSC)
    cov = sorted(MS.NSC + j + MS.NSC * k for j in range(MS.NSC) for k in range(K) if MS.NSC + j + MS.NSC * k < MS.SHT)
    assert cov == list(range(MS.NSC, MS.SHT)), ("B6: the early tiles do not cover the worker tiles exactly once", cov)
    return K


def _seg_of(DRS):
    return "draft" if DRS else "target"


def _wtp_early_cond(E, lfl, wk):
    """(plain python, wtp compiled) the early worker tile's condition: wk & sgsw; in wtp's A/B form (wtp_lfl) also while WTPSW is set."""
    if E["P"].wtp_lfl:
        return wk & lfl(SGSW_BIT) & lfl(WTPSW_BIT)
    return wk & lfl(SGSW_BIT)


def _wtp_on(SP):
    """(plain python) wtp compiled into this segment (SegPlan.wtp, with sgspread, without B6)."""
    return SP.wtp and SP.sgs and not SP.b6


def _wtp_late_on(E, SP):
    """(plain python, wtp) the SGS worker's late call (after the union) is compiled: always without wtp; with wtp only in the A/B form (wtp_lfl)."""
    return (not _wtp_on(SP)) or bool(E["P"].wtp_lfl)


def _sgs_late_cond(E, SP, lfl, lfl_off, wk):
    """(plain python) the late worker tile's condition: wk & sgsw -- exactly the pre-wtp expression where wtp is not compiled (no extra term:
    the default ELF unchanged; B6 A/B builds (b6_lfl): sgsw and lflags 30 clear, via _b6_late); in wtp's A/B form also while WTPSW is clear."""
    if _wtp_on(SP):
        return wk & _b6_late(SP, lfl, lfl_off) & lfl_off(WTPSW_BIT)
    return wk & _b6_late(SP, lfl, lfl_off)


def wg_stripe_E(E, TR, DRS):
    """(plain python: no IfExp / E.get inside the AST-rewritten layer body, d3fb909d7) the segment's resolved stripe (width plan: wg_stripe)."""
    return E["SP"].stripe


def wg_mx0all_E(E, TR, DRS):
    """(plain python, as wg_stripe_E) the segment's resolved mx0all (width plan: wg_mx0all)."""
    return E["SP"].mx0all


def wg_sgdrf_E(E, TR, DRS):
    """(plain python, as wg_stripe_E) the segment's resolved sgdrf (width plan: wg_sgdrf, and ids / udir)."""
    return E["SP"].sgdrf
SEG_TARGET, SEG_DRAFT = "target", "draft"   # (width gates, transition rule 12-07: named predicates until the WidthPlan table, handover/width_plan_design_1207.md)


def seg_of(DRS):
    """(plain python) the layer segment a build's width gate is asked about: the draft segment or the target."""
    return SEG_DRAFT if DRS else SEG_TARGET


def _ps_on(E, TR, DRS):
    """(band-wide d2 postsplit; plain python, not AST-rewritten) the segment's resolved postsplit (width plan: wg_postsplit and ids)."""
    return E["SP"].postsplit   # (width plan: wg_postsplit and ids)


def _b6_early(SP, lfl, lfl_off):
    """(band-mid B6; plain python) the run-time guard of B6's early worker tiles on the shared CTAs (SP.b6 compiled): the sgsw bit, and with
    b6_lfl (A/B builds) also lflags 30 set."""
    return (lfl(SGSW_BIT) & lfl(B6SW_BIT)) if SP.b6lfl else lfl(SGSW_BIT)


def _b6_late(SP, lfl, lfl_off):
    """(band-mid B6; plain python) the run-time guard of the routed workers' late worker tiles (traced where SGS and not b6, or b6 with
    b6_lfl): the sgsw bit, and with b6_lfl also lflags 30 clear."""
    return (lfl(SGSW_BIT) & lfl_off(B6SW_BIT)) if (SP.b6 and SP.b6lfl) else lfl(SGSW_BIT)


def _ps_kw(E, TR, DRS, lfl, lfl_off):
    """(band-wide d2 postsplit; plain python) ffn_post_owner's split keys on the main waves, or none (no IfExp inside the rewritten layer_part)."""
    if not _ps_on(E, TR, DRS):
        return {}
    return dict(psplit=1, pson=lfl_off(128), psoff=lfl(128))


def _engfp_kw(E):
    """(cN fixc3 C3b; plain python) the attention post's key for the Engram layers' one-exchange form (front._eng_pub), or none (no IfExp inside the rewritten layer_part)."""
    if not E["SP"].engfp:
        return {}
    return dict(engfp=1)


def _mixw_kw(E, att=False):
    """(cN mixw / mixskip; plain python) mix_owner_g's keys: mixw (the WMMA form), mixskip (DIAGNOSTIC, the attention-side call only: no logits), or none (no IfExp inside the rewritten layer_part)."""
    kw = {}
    if E["SP"].mixw:
        kw["mixw"] = 1
    if att and E["SP"].mixskip:
        kw["mixskip"] = 1
    return kw


def _psf_on(E, TR, DRS):
    """(d2b postsplit of the FFN post; plain python, not AST-rewritten) the segment's resolved postsplitf (width plan: wg_postsplitf)."""
    return E["SP"].postsplitf


def _psf_kw(E, TR, DRS, lfl, lfl_off):
    """(d2b; plain python) the FFN post's split keys on the main waves (psfon / psfoff: the lflags switch PSFSW's two arms), or none (no IfExp
    inside the rewritten layer_part)."""
    if not _psf_on(E, TR, DRS):
        return {}
    return dict(psf=1, psfon=_psf_bit(E, lfl), psfoff=_psf_bit_off(E, lfl_off))


def _psf_bit(E, lfl):
    """(d2b; plain python) the switch PSFSW's on arm: psf_split 2 = compiled in as the ONLY path (a constant true: the compiler folds the off
    path away, no second copy -- the delivery form once a width's value is chosen); psf_split 1 = both paths, the layer table's bit 61 picks."""
    if E["P"].psf_split >= 2:
        return fx.Int32(1) != fx.Int32(0)
    return lfl(PSFSW_BIT)


def _psf_bit_off(E, lfl_off):
    """(d2b; plain python) the switch's off arm: a constant false under psf_split 2 (see _psf_bit)."""
    if E["P"].psf_split >= 2:
        return fx.Int32(0) != fx.Int32(0)
    return lfl_off(PSFSW_BIT)


def _psf_check(E, TR, flo):
    """(d2b; plain python, build time) the split's LDS tag words below the helper-word area; the helpers' row scratch [6144, 8192) at or below
    y1 (tp3_sum's LDS copy, read by every pass)."""
    assert flo + FS.PS_TAGF(TR) + 64 <= E["HWOFF"], ("postsplitf tag words past HWOFF", TR, flo + FS.PS_TAGF(TR), E["HWOFF"])
    assert 4096 + 512 * 8 <= Y2LF(TR, True), ("postsplitf: the helpers' scratch overlaps y1", TR, Y2LF(TR, True))   # (S1: the split's y1 sits at Y2LF(TR, True), 8192 from TR 33)
    assert FS.PS_TAGF(TR) >= FS.RQO + FS.BQ(TR) + TR * 4 * FS.OC * 2, ("postsplitf tag words inside the R'' / bf16 tiles", TR)


def _ps_check(E, TR, flo):
    """(band-wide d2 postsplit; plain python, build time) the split's LDS tag words stay below the helper-word area."""
    assert flo + FS.PS_TAG(TR) + 64 <= E["HWOFF"], ("postsplit tag words past HWOFF", TR, flo + FS.PS_TAG(TR), E["HWOFF"])
    assert Y2LF(TR) >= 8192, ("postsplit: the helpers' LDS scratch (to 8192) runs into y2", TR, Y2LF(TR))   # (draft-owner: the draft's rows too)




ENG_ROWS = (0, 13)
L20_BLK_SLOT, L20_OC_SLOT = D.LAYERS + 1, D.LAYERS + 2   # (l20) mchist slots: the block selection's radix bins, the ordered counts
MC_OC_SLOT = D.LAYERS + 3      # mchist slot select_mc's exact tie placement keeps its per-CTA counts in (layers run in order)
assert max(L20_BLK_SLOT, L20_OC_SLOT, MC_OC_SLOT) < MC_SLOTS, "mchist: a slot past the allocation"
assert 2 * TK.OC_BYTES <= TK.MC_LAYER and TK.MC_ROWS * 64 * 4 <= TK.MC_LAYER, "mchist: a slot's ordered / tie counts do not fit its layer"
assert TK.MC_ROWS * 32 + TK.MC_ROWS * 4 <= TK.MC_CTR, "mchist: a layer's per-row counters (+ the group's tie count) past MC_CTR"
assert MC_BYTES >= MC_SLOTS * TK.MC_LAYER and MC_ZERO <= MC_BYTES, "mchist: the layout is larger than its allocation"
CODE_END_OFF = 131024   # cyc scratch: the target / draft launches' end PCs (hx.code_end)
L0_MID_KB, L0_MID_ONE_IN = 96, 16   # layer 0's mid-layer L2 code prefetch (target_layer): E4 .. the layer's end (86.5 KB)
CODE_PF_KB = 160   # the target entry's L2 code prefetch: the layer loop's hot code (layout checked: inside .text)


DNUD_MIN_DEFAULT = WP.KNOB["dnud_min"].default   # (draft-regress 12-07, now the plan's default) > every served TR: the draft's union down is off at every width

def _l1v4_kw(SP, lfl, lfl_off):
    """(band-mid l1v4; plain python) mix_l1's run-time switch (lflags 62) where the width plan compiles l1v4 in; nothing elsewhere."""
    return dict(l1on=lfl(L1V4SW_BIT), l1off=lfl_off(L1V4SW_BIT)) if SP.l1v4 else {}


def _kvf_bit(E, Ly, on):
    """(attn-d-onepass kvf; plain python) the kv rows' place on the kv CTAs' helpers: where SegPlan.kvf compiles both orders in, the layer row's
    lflags 28 (YF_KVFSW, default set) -- on = "kv rows before hpp2" (True when the bit is set), off = after (True when clear); without kvf the old
    place only (on: never, off: always)."""
    assert E["SP"].kvf, "_kvf_bit: kvf not compiled in"
    if KVFSW_BIT in E["cnc"]:
        return fx.Int32(0) == fx.Int32(0) if on else fx.Int32(0) != fx.Int32(0)
    fp = E["fp"]
    w_ = hx.gload(fp + (i64(len(FPTRS) + len(ATAB)) + i64(Ly) * len(LKEYS) + i64(LKEYS.index("lflags"))) * 8, fx.Int64) & fx.Int64(KVFSW_BIT)
    return (w_ != fx.Int64(0)) if on else (w_ == fx.Int64(0))


def _d1_kw(SP, lfl, lfl_off, d1mfl=None):
    """(attn-d-onepass; plain python) D's run-time switch values where the width plan compiles d1w / d1p in: d1won / d1woff (lflags 10),
    d1pon / d1poff (lflags 11); none elsewhere (no IfExp inside the rewritten layer code)."""
    kw = {}
    if SP.d1w:
        kw.update(d1won=lfl(D1WSW_BIT), d1woff=lfl_off(D1WSW_BIT))
    if SP.d1p:
        kw.update(d1pon=lfl(D1PSW_BIT), d1poff=lfl_off(D1PSW_BIT))
    if SP.d1e:
        kw.update(d1eon=lfl(D1ESW_BIT), d1eoff=lfl_off(D1ESW_BIT))
    if SP.d1m:
        kw.update(d1mon=lfl(D1MSW_BIT), d1moff=lfl_off(D1MSW_BIT), d1mflag=d1mfl)
    return kw


def _wp_assert(plan, keyed, TR, TRD, NL, ndr, part, moe_ids):
    """(cN width plan, plain python at build time, no device code) the tripwire between the plan and the kernel modules: the
    constants and switch bits the plan replicates, the keyed tuple carrying the plan's key, and the plan's gates against the
    GEOMETRY the kernel modules derive (udir, the counter regions, MT, PASSES, D's rows a cluster) -- a drift in either fails
    the build before any trace. The gates' rules themselves are the plan's (the kernel reads E["SP"])."""
    kd = dict(keyed)
    for k, v in plan.key():
        assert kd.get(k) == v, ("width plan: keyed %s %r != plan %r" % (k, kd.get(k), v))
    assert (WP.TOPK, WP.DRAFT_TOPK, WP.NPCAP, WP.RPG, WP.DNU_TR_MAX, WP.SERVE_MAX_ROWS, WP.RPC3_1P_MAX) == (FS.TOPK, DRAFT_TOPK, MS.UDIR_NP_MAX, MS.RPG, MS.DNU_TR_MAX, SERVE_MAX_ROWS, AS.RPC3_1P_MAX), "width plan: replicated constants"
    assert tuple(1 << b for b in WP.CNC) == CNC_BITS, "width plan: CNC bits"
    assert {1 << b for b, v in WP.SWITCHES.items()} == set(_SW_BITS) and set(WP.OTHER_BITS) == set(OTHER_SW_BITS) and WP.LOW_BITS == LFLAG_BITS_USED, "width plan: switch bits"
    assert (WP.D_CL, WP.D_DCL, WP.D_CTAS) == (AS.CL, AS.DCL, AS.CTAS), "width plan: D's cluster constants"
    assert plan.wide_step == (TR > 8) and plan.TR == TR and plan.trd == TRD
    PM = plog_map(TR, plan.dg)
    for s in plan.segs:
        DRS = s.seg == WP.DRAFT
        R, RTOPK, mids = (TRD, DRAFT_TOPK, "ids") if DRS else (TR, FS.TOPK, moe_ids)
        ud = mids == "ids" and MS.udir_ok(R, R * RTOPK)
        MT = smem_layout(R, plan.dg)["MT"]
        geo = dict(shcnt=ud and PM.mcnt != 0 and not DRS and R > 16 and RTOPK == FS.TOPK,
                   sgs=R > 16 and RTOPK == FS.TOPK and mids == "ids" and MS.udir_ok(R, R * RTOPK),
                   mts_a=MT > 3, mts_c=MT > 3, iqmts=MT > 3, e4m=(R + 15) // 16 > 1,
                   drflag=PM.rcnt != 0 and DRS and R > 8,
                   dmid=ud and PM.mcnt != 0 and DRS,
                   rpc=AS._rpc(R, plan.dg), d1p=AS.d_geom(R, plan.dg)["D1P"], d1m=AS.d_geom(R, plan.dg)["D1M"], d1e=AS.d_geom(R, plan.dg)["D1E"])   # (d1w: read from SP by stage_D, no kernel-side rule)
        got = {f: getattr(s, f) for f in geo}
        assert s.rows == R and got == geo, ("width plan: TR %d %s gates differ from the kernel geometry: %r" % (TR, s.seg, {f: (got[f], geo[f]) for f in geo if got[f] != geo[f]}))
        assert not s.dnu or (MS.dnu_on(R, RTOPK) and ud), ("width plan: dnu outside the union down's geometry", TR, s.seg)
        assert not s.stripe or PM.mcnt != 0, ("width plan: stripe without the counter region (cdn takes it only with mcnt)", TR)
        assert not s.postpf or PASSES(R) > 1, ("width plan: postpf with one pass", TR)
        assert not (s.sgdrf or s.sgs) or ud, ("width plan: sgs / sgdrf without udir", TR, s.seg)

def hwoff_of(TR, TRD, ndr, dg):
    """(hbsw) The helpers' wake word's LDS offset = the body's dynamic LDS: past every stage's LDS, each region at the rows it runs on --
    the target's and (with draft layers) the draft's D (smem_layout is not monotone in rows: RPC), both heads (tail.heads_lds: head_lds
    is not monotone either -- tr54-fault), the fronts / MoE, RKEEP. lds_map.check asserts every listed region ends <= it; the launch's
    smem is HWOFF + 16 (the helpers' words) + hx.PFW_BYTES (pfdefer's parked-failure words)."""
    return -(-max(smem_layout(TR, dg)["LDS"], smem_layout(TRD, dg)["LDS"] if ndr else 0, ST.heads_lds(TR, TRD, ndr),
                  FRONT_LDS_OFF + max(FS.FRONT_LDS, MS.MOE_LDS), RKOFF + FS.RK_BYTES) // 16) * 16


def lds_audit(TR, TRD, ndr, dg, dnl, mx0w=(), x8g_min=15, y2hi=False):
    """The build's static LDS / CTA-role audit (plain python, no device code): HWOFF (hwoff_of), lds_map.check (every listed region
    ends <= HWOFF, the phase overlaps, the lifetimes) and cta_map.check for the target width and, with draft layers, the draft's;
    returns HWOFF. step.build calls it for its own (TR, TRD); plan/check.py --geom for every served width x both D geometries."""
    HWOFF = hwoff_of(TR, TRD, ndr, dg)
    LM.check(TR, HWOFF, RKOFF, FRONT_LDS_OFF, FS.RK_BYTES, other=[("ffn_post_owner.RQO", FRONT_LDS_OFF + FS.RQO, FRONT_LDS_OFF + FS.RQO + TR * 4 * FS.OC * 4), ("router.XN", FRONT_LDS_OFF + FS.XN_OFF, FRONT_LDS_OFF + FS.XN_OFF + min(TR, 16 if TR > FS.XN_ROWS_MAX else TR) * FS.GL_STR), ("ffn_post_owner.BQ", FRONT_LDS_OFF + FS.RQO + FS.BQ(TR), FRONT_LDS_OFF + FS.RQO + FS.BQ(TR) + TR * 4 * FS.OC * 2)], trd=TRD if ndr else None, ylds=(FRONT_LDS_OFF + Y2LF(TR, y2hi), FRONT_LDS_OFF + Y2LF(TR, y2hi) + 64 * TR), dg=dg, dnl=dnl, x8g_min=x8g_min)   # (build-time LDS audit: no device code; ylds: y2's TR rows x 16 f32, the cN ldslife rows)
    CM.check(TR, mx0all=wg_mx0all(TR, "target", mx0w), dg=dg)   # (band-mid: the mix CTAs of wg_mx0all)
    for _tr in ((TR, TRD) if ndr else (TR,)):   # y2 must start past the Engram value row (FLO + 6144 + 16 x the token group): Y2LF's contract
        assert Y2LF(_tr) >= 6144 + 16 * max(_tr, TGx(_tr)), (_tr, Y2LF(_tr))
    if ndr:
        CM.check(TRD, dg=dg)
    return HWOFF


def build(TR, rank, NL=D.LAYERS, ndr=D.DRAFT_LAYERS, trd=None, part="all", sources="", moe_ids="ids", split=False,
          index_fp4=False, kv_fp4=False, cn_const=None, awsplit=None, postpf_max=None, lazy_min=None, dnu_min=None, dnud_min=None, sgdrf_max=None, stripe_min=None, mx0w=None, cb_lds=None, kv_rec=False,
          rotate=False):
    """The step kernel for TR target rows (TR // 6 requests) and trd draft rows (5 a request); NL target layers (NL < 40
    and ndr 0: a bring-up / shadow build of the first layers only). part: "all" (one launch), or the step as two launches
    on one stream: "target" (entry, target layers, head, sampling, verification) then "draft" (draft context, metadata,
    draft layers, draft head, Markov) -- the host reads the verdict after the first while the second runs.
    sources: the kernel sources' digest (the runner's atom.mono.plan.build_key.source_digest of this directory). Every
    parameter is in `keyed`, which the kernel and the launcher reference: all of them reach FlyDSL's JIT cache key (an edit to a helper
    the cache walk does not reach still rebuilds).
    rotate: the launch's `rot` argument shifts the role index by whole clusters (`device.rot_bid`) and the target launch stamps each
    CTA's start at LITE_OFF (the runner's rotation vote); without it `rot` is unread and the code is the hardware index's."""
    assert part in ("all", "target", "draft")
    configure_mc(TR)   # (c2) the selection scratch's row slots for this build
    assert ES.look_ok(TR), TR   # (englook) the entry's Engram row pushes fit the receive half (every served width)
    kv_rec = {False: False, True: "fp8", "fp8": "fp8", "fp4": "fp4"}[kv_rec]   # vLLM's caches: fp8_ds_mla, or nvfp4_ds_mla
    assert not (kv_rec and kv_fp4), "kv_rec and kv_fp4 are two KV formats"
    keyed = (("TR", TR), ("rank", rank), ("NL", NL), ("ndr", ndr), ("trd", trd), ("part", part), ("sources", sources), ("moe_ids", moe_ids), ("split", split), ("index_fp4", index_fp4), ("kv_fp4", kv_fp4), ("kv_rec", kv_rec))
    rotate = bool(rotate)
    if rotate:
        assert CTAS == 16 * CL == 256, "rot_bid: 16 clusters of 16 CTAs"
        keyed = keyed + (("rotate", True),)
    # (cN width plan P2) every width-dependent build value from the plan (plan/width_plan.py, the reviewed table plan/WIDTH_PLAN.md):
    # DEFAULT -> the env's explicit A/B overrides (WP.over_from_env: the plan's only environment read) -> this call's explicit
    # arguments -> the rules -> SCHEDULE. The keyed entries are the plan's key(): the pre-P2 tuple entry for entry (plan/check.py
    # --legacy compares it with the pre-P2 code over every width x part x the A/B envs); a newer knob enters only off its default.
    # The traced code reads the resolved plan only (E["P"] / E["SP"], WP.PROC): no os.environ here or below.
    plan = WP.resolve(TR, trd, part=part, ndr=ndr, moe_ids=moe_ids, cn_const=cn_const, awsplit=awsplit, postpf_max=postpf_max,
                      lazy_min=lazy_min, dnu_min=dnu_min, dnud_min=dnud_min, sgdrf_max=sgdrf_max, stripe_min=stripe_min, mx0w=mx0w, cb_lds=cb_lds)
    keyed = keyed + plan.key()
    idxx = bool(plan.idxrs_xonly)   # (idx-dedup DIAGNOSTIC xonly, width plan knob YF_IDXRS_XONLY, keyed by the plan; never for delivery) every row selected locally, the split's exchange kept
    cn_const = plan.cnc_bits()   # (cN cnconst) the constant-ON switches as lflags bit values (layer_part's lfl / lfl_off and the body's tripwire)
    _wp_assert(plan, keyed, TR, TR if trd is None else trd, NL, ndr, part, moe_ids)   # (build-time assertion only, no device code)
    _ctxks = any(s_.ctxks for s_ in plan.segs if s_.seg == WP.TARGET)   # (draft-owner) ctx_split's main_proj last-round K split (target segment's gate)
    _smpv = any(s_.smpv for s_ in plan.segs if s_.seg == WP.TARGET)
    _smpn = any(s_.smpn for s_ in plan.segs if s_.seg == WP.TARGET)   # (sample-tail s2) nucleus-only P3 / P5
    _smpd = any(s_.smpd for s_ in plan.segs if s_.seg == WP.TARGET)   # (sample-tail s4) dpre in the sampling   # (sample-tail s1) the tail sampling's entry form (target segment's gate)
    _apc_on = plan.segs[0].apcnt if plan.segs else False   # (cN starve (b)) the apflag counters: by the step's TR, the same in both segments
    assert all(s_.apcnt == _apc_on for s_ in plan.segs), ("apcnt: a flag page's producers and waiters must agree across segments", TR, plan.segs)
    L = smem_layout(TR, plan.dg)
    TPG = TR * 10 // 3
    stx = hx.stx_dev
    SEGS = ([(0, NL, 1)] if part != "draft" else []) + ([(NL, NL + ndr, 4)] if ndr and part != "target" else [])
    NDR = ndr
    TRD = TR if trd is None else trd
    LD = smem_layout(TRD, plan.dg)
    # (hbsw) the helpers' wake word: 16 B past the body's dynamic LDS (the launch's smem: HWOFF + 16)
    HWOFF = lds_audit(TR, TRD, ndr, plan.dg, plan.dnloop, plan.mx0w, x8g_min=plan.x8g_min, y2hi=(part != "draft" and plan.seg(WP.TARGET).postsplitf))   # (build-time LDS / CTA-role audit: no device code; plan/check.py --geom runs it over every served width)
    ENGAW = (part != "draft") and plan.seg(WP.TARGET).engaw   # (cN fixc3 C3a, YF_ENGAW_MIN; plain python bool, default False) the target entry's Engram A quantized once over the kv CTAs
    if ENGAW:
        assert ES.KS_ENT == 1 and not plan.enga and (TR + 15) // 16 > 1, ("engaw: needs the kv's K parts KS = 1 (TP4), MT > 1", ES.KS_ENT, TR)

    @flyc.kernel(known_block_size=[BLOCK, 1, 1])
    def body(recv0: Int64, recv1: Int64, recv2: Int64, recv3: Int64, cnt: Int64, scale: fx.Float32, fp: Int64,
             tp: Int64, lo: fx.Int32, hi: fx.Int32, rot: fx.Int32):
        # (16-wave CTA) waves 0..7 run the step as the 8-wave CTA did; the helpers 8..15 join only the layers' routed
        # down (target_layer). Every CTA barrier traced here is the main waves' named barrier (hx.bar, hx.NB16).
        hx.ROT[0] = fx.Int32(rot) if rotate else None   # (rot) every role index below: hx.rot_bid
        configure_mc(TR)   # (the body is traced inside launch: the same re-derivation, kept here too for any other trace path)
        assert_trace_state(TR)   # (the tripwire: nothing may change those globals between the launch's re-derivation and the body)
        assert cn_const == dict(keyed).get("cn_const", ()), "cn_const: the build parameter is not the keyed one"   # (cN cnconst tripwire: read from the closure / key, never a module global)
        hx.NB16 = True
        hx.SGB = plan.sgb if hx.WIDE_STEP else 0   # (sgpr-budget) set here, at the trace's start (as NB16), cleared at its end: never a build-time global
        fpo = (lambda: hx.opaque_s64(fp)) if hx.sgb(hx.SGB_ONCE) else (lambda: fp)   # (sgpr-budget SGB_ONCE) the one-time pointers' second loads: no entry-to-tail value
        hx.IPF_FLAGS_KB = hx.IPF_FLAGS_KB_DRAFT if part == "draft" else hx.IPF_FLAGS_KB_TARGET   # (ipw20) this launch's wait_flags window
        # (failure closure) a poll timing out in this launch stops every rank's later polls; the host fails the run
        stops = [(lambda o_=o_: atab(fp, f"recv{o_}")() + i64(STOP_OFF)) for o_ in range(D.TP)]   # (re-read in the slow path only)
        wv = hx.nb_enter(HWOFF, stopa=stops[rank] if hx.sgb(hx.SGB_COLD) else None)   # (sgpr-budget SGB_COLD: the STOP address stash before nb_enter's barrier)
        recv = [recv0, recv1, recv2, recv3] + [atab(fp, f"recv{o}")() for o in range(4, D.TP)]   # (past 4 ranks: from the table, not kernel arguments)
        if fx.const_expr(rotate and part != "draft"):   # (rot, kt-lite) this CTA's start stamp, by hardware CTA index (not the rotated role)
            hx.lite_put(recv[rank] + i64(LITE_OFF) + i64(hx.opaque_s(fx.block_idx.x)) * 4)
        recv, tep = tp_epoch_begin(recv, fp, rank, (lo == fx.Int32(0)) if split else None)
        gen_ = (lambda: hx.opaque_s(tep) | fx.Int32(-2147483648)) if hx.sgb(hx.SGB_COLD) else tep | fx.Int32(-2147483648)   # (sgpr-budget SGB_COLD) formed in each cold block
        hx.fail_ctx(stops[rank], stops, gen_, rank, stopcold=plan.stopcold, hangsite=plan.hangsite, barstamp=plan.barstamp, waitmap=plan.waitmap)
        hx.stop_addr_stash()   # (cN stopcold) the STOP address into LDS once: the cold STOP reads load it there   # (cN stopcold) width plan build parameter
        hx.tmo_ctx(lambda: ST.tptr(tp, "outh") + i64(8 << 20), tep)   # (poll unification v2) expiry words: pinned outh + 8 MB
        for si in range_constexpr(len(SEGS)):   # layer segments, each its own loop and body (kind 1: target, 4: draft)
            seg_lo, seg_hi, seg_kind = SEGS[si]
            DRS = (seg_kind & 4) != 0
            hx.IPF_FLAGS_KB = hx.IPF_FLAGS_KB_DRAFT if DRS else hx.IPF_FLAGS_KB_TARGET   # (ipw20) the draft segment of a single launch takes the draft window
            if fx.const_expr(DRS):   # (mdr) MODE[24] = 1 at the draft segment's entry only; the target never sets it
                llvm.call_intrinsic(None, "llvm.amdgcn.s.setreg", [_m24c(1537), _m24c(1)], [], [])   # (m24)
            FIRST_LY = -1
            if fx.const_expr(si == 0 and part != "draft"):
                if (lo == 0) & (wv < 8):   # (split: only the launch that starts the step)
                    # the target entry: SinglePassHCState.from_embeddings (R = 4 copies of the token's embedding, pre = (1, 0, 0, 0),
                    # y = 0, post = 0, comb = I: stage_block_state with W = 1), then layer 0's attention front (its a*: layer-table
                    # row TENTRY_ROW): x8 / xs / the attention gates, R kept in LDS (layer 0's FFN front: first = 0)
                    t = hx.opaque_v(fx.thread_idx.x)
                    b = hx.opaque_s(hx.rot_bid())
                    sm = hx.lds_base()
                    TCNT = cnt + i64((NL + NDR) * LCB)
                    if (b == 0) & (t == 0):   # the target launch's start stamp (sample.COM_T0: the product's preparation launch writes it; vLLM's host fills the step's inputs)
                        hx.gstore(ST.tptr(tp, "tcom") + i64(ST.SPF.COM_T0 * 8), hx.clock())
                    # the hot code -> every XCD's L2 before layer 0 (its first pass otherwise fetched it from HBM: layer 0
                    # ran ~25 us longer, in its stages' cold code)
                    hx.code_prefetch_all(t, fptr(fp, "cyc") + i64(CODE_END_OFF), CODE_PF_KB)
                    mz = mchist(fp)   # the multi-CTA selection's histograms / position counters: zeroed a step
                    for zz in range_constexpr((MC_ZERO // 16 + 65535) // 65536):
                        u = b * 256 + t + zz * 65536
                        if u < MC_ZERO // 16:
                            hx.gstore(mz + i64(u) * 16, fx.Vector.filled(4, 0, fx.Int32))
                    CX.stage_block_state(dict(t=t, b=b, aid=fptr(fp, "tids"), emb=fptr(fp, "emb"), noise=fptr(fp, "noise"),
                                              R=fptr(fp, "dR"), y=fptr(fp, "dy"), pre=fptr(fp, "dpre"), post=fptr(fp, "dpost"),
                                              comb=fptr(fp, "dcomb")), TR, 1)
                    handoff(TCNT + i64(LY.TARGET_STATE), t, False, wait=lambda: b < FS.FRONT_CTAS)   # (eks) only the front CTAs wait
                    if b < FS.FRONT_CTAS:
                        entry_front(fp, sm, b, TENTRY_ROW, FS.NE, FS.TOPK, last=True, TR=TR)   # (v2) R -> aRout for layer 0's column owners
                    # (engentry) the Engram layers' sharded kv (rows ENG_ROWS with ENG_ENTRY) on the CTAs past the front
                    # ones (idle through it): inputs the rows the entry looks up itself, readers those rows' attention posts
                    if hx.unlikely(((ltab(fp, ENG_ROWS[0], "lflags")() & fx.Int64(ENG_ENTRY)) != fx.Int64(0)) & (b >= FS.FRONT_CTAS)):
                        te = hx.opaque_v(fx.thread_idx.x)
                        def SL(sl):   # slot sl's row (ENG_ROWS[sl]) pointers, receive words and tag
                            Lk = (sl == fx.Int32(1)).select(fx.Int32(ENG_ROWS[1]), fx.Int32(ENG_ROWS[0]))
                            eo = (i64(Lk % 2) * i64(2 * D.TP * TPTG()) + i64(ES.eng_eoff(TR))) * i64(16)
                            rv_ = [atab(fp, f"recv{o}")() + i64(tep & 1) * RECV_HALF + eo for o in range(D.TP)]
                            # (englook) the rows' pushes: the TP ranks' look bases in this step's receive half
                            lb = [atab(fp, f"recv{o}")() + i64(tep & 1) * RECV_HALF + i64(ES.look_off()) for o in range(D.TP)]
                            return dict(engw=ltab(fp, Lk, "engw")(), engws=ltab(fp, Lk, "engws")(), erecv=rv_,
                                        etag=hx.epoch32(tep, Lk, 3), lrecv=lb, lmine=lb[rank], ltag=hx.epoch32(tep, Lk, 4),
                                        englook=fptr(fp, "englook") + i64(sl * (ES.LW * 8)))
                        ckv = dict(t=te, b=b, w=te // 32, l=te % 32, sm=sm, MT=(TR + 15) // 16, TR=TR, rank=rank, stx=hx.stx_dev,
                                   engkv=fptr(fp, "engkv"), eng8=fptr(fp, "eng8"), engs=fptr(fp, "engs"),
                                   enga_cnt=TCNT + i64(LY.ENG_A))
                        # (englook) the rows' hash + host lookup on the wave tasks past the kv's CTA-tasks
                        ES.stage_englook(ckv, FS.FRONT_CTAS + ES.KV_CTAS,
                                         CTAS - FS.FRONT_CTAS - ES.KV_CTAS, SL)
                        if fx.const_expr(plan.enga):   # (width plan: TR <= 16) (enga) the rows' A quantized once, on the englook CTAs past their lookups
                            ES.stage_enga(ckv, FS.FRONT_CTAS + ES.KV_CTAS, SL)
                        ES.stage_engkv_ent(ckv, FS.FRONT_CTAS, CTAS - FS.FRONT_CTAS, ES.ed_ent((TR + 15) // 16, HWOFF), SL,
                                           ES.kc_ent((TR + 15) // 16, HWOFF), wide=ENGAW)
                        hx.wait_storecnt0()
                    handoff(TCNT + i64(LY.TARGET_FRONT), t, False)
            TRx = TRD if DRS else TR
            Lx = LD if DRS else L
            DSUF = "_d" if DRS else ""
            RNE, RTOPK = (DRAFT_NE, DRAFT_TOPK) if DRS else (FS.NE, FS.TOPK)   # the segment's router shape
            if fx.const_expr(DRS):
                if wv < 8:   # (the helpers: the layers' routed downs only)
                    t = hx.opaque_v(fx.thread_idx.x)
                    b = hx.opaque_s(hx.rot_bid())
                    sm = hx.lds_base()
                    TCNT = cnt + i64((NL + NDR) * LCB)
                    # the draft loop's code -> L2 (its first pass fetched it from HBM: draft layer 0 ran ~12 us slower)
                    hx.code_prefetch(t, b, fptr(fp, "cyc") + i64(CODE_END_OFF + 8), 1024)
                    if fx.const_expr(part == "all"):
                        ST.target(tp, t, b, sm, TCNT, recv, rank, head_d=4, ctx=fptr(fp, "ctxtab"), T=TR, kv_fp4=kv_fp4, kv_rec=kv_rec, smpv=_smpv, smpn=_smpn, smpd=_smpd, ctxks=_ctxks)
                    # the draft context KV (main_proj .. ring) from the target loop's taps
                    # (the draft context KV runs inside the target sampling's exchanges: ST.target(ctx=...))
                    # the draft entry: the draft block's metadata from this step's verify, then draft stage 0's attention post
                    # in the 160 column owners (as a layer's post for the next layer: FS.ffn_post_owner, the block state built
                    # from the anchors, the a* weights of layer-table row NL + NDR) -> aRout / x1 / x8 / xs / the row square
                    # sums and the owners' LL flags (site F_AP, layer slot NL + NDR + 1: dent_ap); draft stage 0 then runs as
                    # its later layers do (newA: its mix / Sinkhorn in its D window)
                    if b == 0:
                        CX.draft_meta(dict(t=t, verdict=ST.tptr(tp, "verdict"), rpos=fptr(fp, "rpos"), dgeom=fptr(fp, "dgeom"),
                                           kvw=fptr(fp, "kvw"), kmeta=fptr(fp, "kmeta"), kvrec=kv_rec,
                                           kmeta_d=fptr(fp, "kmeta_d"), kvw_d=fptr(fp, "kvw_d"), rpos_d=fptr(fp, "rpos_d")),
                                      TRD // DSPARK_W, DSPARK_W)
                        # (dfront) the draft metadata released on the (step-zeroed) DRAFT_FRONT counter: the draft segment waits
                        # for it alone, not for a device-wide handoff -- L40's readers of the owners' post (aRout / x1 / x8 / xs /
                        # the row square sums) wait for their LL flags (dent_ap), as every later layer's readers do
                        if fx.const_expr(part != "all"):   # (one launch keeps the 256-way handoff below: no extra count)
                            hx.wait_storecnt0()
                            hx.bar()
                            if t == 0:
                                hx.atomic_add(TCNT + i64(LY.DRAFT_FRONT), 1)
                    if b < FS.NOWN:
                        to = hx.opaque_v(fx.thread_idx.x)
                        dfl, dtg = dent_ap(fp, tep, NL + NDR)
                        FS.ffn_post_owner(dict(t=to, b=b, w=to // 32, l=to % 32, sm=sm + FRONT_LDS_OFF, demb=DSPARK_W,
                                               aid=ST.tptr(tp, "anc"), emb=fptr(fp, "emb"), noise=fptr(fp, "noise"),
                                               Rout=fptr(fp, "aRout"), x1g=fptr(fp, "plog") + i64(plog_map(TR, plan.dg).x1a),
                                               part2=fptr(fp, "plog") + i64(plog_map(TR, plan.dg).p2a), pflag=dfl, ptag=dtg, **(dict(apcnt=1, apcon=(ltab(fp, NL + NDR, "lflags")() & fx.Int64(APCNTSW_BIT)) != fx.Int64(0)) if _apc_on else {}),
                                               anw=ltab(fp, NL + NDR, "anw")(), x8a=atab(fp, "x8")(), xsa=atab(fp, "xs")()), TRD)
                    if fx.const_expr(part == "all"):   # (dfront) one launch: the step's ST.target above wrote the ctx KV / verdict
                        handoff(TCNT + i64(LY.DRAFT_FRONT), t, False)   # that L40 reads -- keep the device-wide handoff
                    else:
                        # (mdripD) draft layer 0's code -> I$ while the metadata count waits (MODE[24] is set at the draft
                        # segment's entry)
                        iprefetch(32)
                        hx.wait_storecnt0()   # (dfront) this CTA's stores out (as handoff's release), then the metadata's count only
                        hx.bar()
                        if t == 0:
                            hx.wait_count(TCNT + i64(LY.DRAFT_FRONT), 1, 5)
                        hx.bar()
            for Ly in range((lo if split and not DRS else seg_lo), (hi if split and not DRS else seg_hi)):
                # (fx-v3) every layer, target and draft: the contract-v3 body (layer_v3); the draft segment with its
                # shape (TRD rows, 128 experts top-3, the draft metadata) and its head input dh
                target_layer(dict(S=sys.modules[__name__], fp=fp, cnt=cnt, scale=scale, tep=tep, rank=rank, ifp4=index_fp4, kvfp4=kv_fp4, kvrec=kv_rec,
                                     TR=TRD if DRS else TR, TRB=TR, NL=NL, L0=seg_lo, LEND=seg_hi, DRS=DRS,
                                     moe_ids="ids" if DRS else moe_ids, dh=ST.tptr(tp, "dh") if DRS else None, HWOFF=HWOFF, cnc=cn_const, P=plan, SP=plan.seg(WP.DRAFT if DRS else WP.TARGET), **({"rks": (lambda tp_=tp: ST.tptr(tp_, "rks"))} if WP.PROC.rks_alloc else {}), idxx=idxx), Ly)   # (cN cnconst) the build's parameter rides in E (target_layer / layer_part are module level)
        if fx.const_expr(part == "target"):   # the step's first launch ends with the head, sampling and verification
            if wv < 8:
                t = hx.opaque_v(fx.thread_idx.x)
                b = hx.opaque_s(hx.rot_bid())
                sm = hx.lds_base()
                rv_t = [atab(fpo(), f"recv{o}")() + i64(tep & 1) * RECV_HALF for o in range(D.TP)] if hx.sgb(hx.SGB_ONCE) else recv   # (sgpr-budget SGB_ONCE: re-loaded, not held from the entry)
                ST.target(tp, t, b, sm, cnt + i64((NL + NDR) * LCB), rv_t, rank, head_d=4,
                         ctx=_ctxtab(fp, NDR), T=TR, kv_fp4=kv_fp4, kv_rec=kv_rec, codeend=fptr(fpo(), "cyc") + i64(CODE_END_OFF), done=False,
                         tep=tep, smpv=_smpv, smpn=_smpn, smpd=_smpd, ctxks=_ctxks)
                if t == 0:   # this CTA's exit stamp (sample.COM_EXIT: the host's poll-timeout check, ``runner.launch``)
                    hx.gstore(ST.tptr(tp, "tcom") + i64((ST.SPF.COM_EXIT + b) * 8), hx.clock())
        if fx.const_expr(NDR > 0 and part != "target"):
            if wv < 8:
                t = hx.opaque_v(fx.thread_idx.x)
                b = hx.opaque_s(hx.rot_bid())
                sm = hx.lds_base()
                rv_d = [atab(fpo(), f"recv{o}")() + i64(tep & 1) * RECV_HALF for o in range(D.TP)] if hx.sgb(hx.SGB_ONCE) else recv   # (sgpr-budget SGB_ONCE)
                ST.draft(tp, t, b, sm, cnt + i64((NL + NDR) * LCB), rv_d, rank, head_d=4, tep=tep, TRD=TRD)   # (S3 epz)
        tp_epoch_end(fpo(), tep, (hi == fx.Int32(NL)) if split else None)
        hx.code_end(hx.opaque_v(fx.thread_idx.x), hx.opaque_s(hx.rot_bid()),
                    fptr(fpo(), "cyc") + i64(CODE_END_OFF + (8 if part == "draft" else 0)))
        if fx.const_expr(hx.PFDEFER):   # (band-narrow pfdefer) a failure parked in LDS past the last layer (head / sampling / draft tail)
            if hx.wave_s() == 0:
                hx.pf_flush()
        hx.fail_ctx()
        hx.tmo_ctx()
        hx.NB16 = False
        hx.SGB = 0
        hx.ROT[0] = None
        _ = keyed

    # the launch's dynamic LDS bytes (what ``config.admission_refusal`` asks the runtime to fit CTAs with)
    SMEM = max(L["LDS"], ST.HEAD_LDS if ndr else 0, FRONT_LDS_OFF + max(FS.FRONT_LDS, MS.MOE_LDS), RKOFF + FS.RK_BYTES)

    @flyc.jit
    def launch(recv0: Int64, recv1: Int64, recv2: Int64, recv3: Int64, cnt: Int64, scale: fx.Float32, fp: Int64,
               tp: Int64, lo: fx.Int32, hi: fx.Int32, rot: fx.Int32, stream: fx.Stream = fx.Stream(None)):
        """recv0..3: the first 4 ranks' receive buffers (the others': the pointer table, ATAB recv4..); cnt: the step's zeroed handoff counters; scale: the
        attention softmax scale; fp: the pointer table (FPTRS, ATAB, layer rows); tp: the step tail's table; rot: the cluster
        rotation 0..3 (a rotating build's; unread otherwise)."""
        _ = keyed
        configure_mc(TR)   # (trace-time state: the selection's row slots, the MC layout and the wide-step flag are module globals the traced code reads; a re-trace of this launcher after another width's build (flyc.compile at a width's first launch) must see THIS width's values, not the last build's)
        assert_trace_state(TR)
        body(recv0, recv1, recv2, recv3, cnt, scale, fp, tp, lo, hi, rot).launch(
            grid=(CTAS,), block=(BLOCK,), smem=HWOFF + 16 + hx.PFW_BYTES, cluster=(CL, 1, 1), stream=stream)

    # (13:00 four-arm A/B, e15) at most 4 waves a SIMD's worth of VGPRs (256) with the routed down's 2 tiles in flight
    # (moe.DNPD): the body's register peak is past the down too (index, UG); either alone was flat or slower
    # (upin, 11-28) LLVM's unroll-threshold pinned to 300 (the value the loopback / measurement trees are tuned with): it is a
    # process-global cl::opt, and in the serving process aiter's gemm_a16w16 FlyDSL kernel sets it to 0 and leaves it explicitly 0
    # after FlyDSL's scoped restore -- the step then came out as other code (e13-02 serving JIT r0 target = the threshold-0 build,
    # 17cde2c04aa6, ~2.7 KB smaller); an explicit 300 here is unaffected by that leftover (CPU check, block F 11-28)
    launch.compile_hints = {**launch.compile_hints, "waves_per_eu": WAVES_PER_EU,
                            "llvm_options": {**launch.compile_hints.get("llvm_options", {}), "unroll-threshold": 300}}
    # (dalu) no s_delay_alu: each costs ~1 ns (~2 cycles) on a one-wave serial chain (block F fixture, dn_row K loop:
    # -13.3 ns / iteration; outputs bit-identical), and the step's critical chain is mostly one-wave serial work
    launch.compile_hints["llvm_options"] = {**launch.compile_hints.get("llvm_options", {}), "amdgpu-enable-delay-alu": False}
    # (novopd) no VOPD pairing (v_dual_*): the step comes out ~16-20 us a step faster (loopback KT0 multi-arm ab2, 6 runs on 2 hosts,
    # B-A -20.3 +- 1.5 raw / ~-16.5 net of the package-position bias; additive on the old compile state too). Pinned per launch like the
    # two options above (FlyDSL sets the cl::opt for this compile only and restores it), so it neither leaks into other kernels nor
    # depends on what an earlier component left set
    launch.compile_hints["llvm_options"] = {**launch.compile_hints["llvm_options"], "amdgpu-enable-vopd": False}
    return launch, dict(L, TPG=TPG, SMEM=HWOFF + 16 + hx.PFW_BYTES, BLOCK=BLOCK)   # (the launch's dynamic LDS: admission)


# ==============================================================================================================
# (merged from layer_v3.py)
# (fx-v3) The target layer body, contract v3 (design 6.3 / 6.7), one path, no switches.
# 
# The draft segment keeps the old body (step.py); every target layer (0 .. NL - 1) is this function. The special target
# layers (indexer, compressor, Engram, tap layers, the last layer) are runtime-gated sub-stages of the same chain.
# 
# Chain of one layer Ly (every data edge an LL tile flag unless named a handoff):
#   A      (newA: x8 from the TP2 owners, its K half's 80 apflags; no rstd) wqkv -> q latent / kv latent        [indexer / Engram-next: + ATTN_A]
#   kv, C  on A2 flags -> kv rows / q -> o-ready flags (kvflag, cflag)               [indexer / Engram-next: + KV_C]
#   (idx)  iq / iw / compressor / iquant / scorer / selection (handoffs: indexer layers only)
#   D      attention, on cflag / kvflag -> dflag;   D-idle CTAs: the attention mix partials + Sinkhorn of this layer
#   E4     wo_a on CTAs 192..255 (out tile, full K, head sum in the CTA), weights before the wait on dflag -> eflag
#   F3     wo_b (160 owners x 32 cols, full K), weights before the wait on eflag;  TP3 (TP1) -> y1
#   post   FFN mHC post in the 160 owners -> pflag (x1, R')       mix partials -> MIX_POST / L1 / Sinkhorn (idle CTAs)
#   router 128 CTAs (gate rows before the wait on pflag) -> LL scores;  shared UG (x8 self, on pflag)
#   top-k  every CTA (own copy, LDS);  MoE UG -> down (LL per expert) -> combine (DN_BLK) -> TP3 (TP2) -> y2
#   post   attention mHC post of layer Ly + 1 in the 160 owners -> x8 / xs (bf(x1 anw), no rstd) + apflag (next
#          layer's A; indexer layers: + stage_Apub's normed axn)   [last: xh]
#   end    LAYER_END handoff only after the last layer and the tap layers

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa
# fmt: off


# plog regions (bytes from plog)
V3F0 = 917504            # the v3 LL flags: + site offset + (Ly % 2) * 4096
P2A, X1A, P3A = 524288, 786432, 851968   # attention side: mix partials, x1, level-1 sums
P2F, X1F, P3F = 65536, 327680, 458752    # FFN side
# the gaps between the regions (bytes each region may take where c1 has it): attention side P2A..X1A, X1A..P3A, P3A..V3F0; FFN side
P2A_GAP, X1A_GAP, P3A_GAP = X1A - P2A, P3A - X1A, V3F0 - P3A
P2F_GAP, X1F_GAP, P3F_GAP = X1F - P2F, P3F - X1F, P2A - P3F
UGF = 40960              # MoE UG -> down flags
ENGP = 1081344           # Engram gate partials
DNF = 999424             # the MoE's LL flags (UG groups -> down) + the shared act words (moe.SHACT): [parity] x 40 KB
# the v3 flag sites: (plog offset from V3F0, epoch32 site)
F_D, F_E, F_A2, F_C, F_KV, F_P, F_X, F_AP, F_W, F_ENG = ((0, 4), (8192, 5), (16384, 6), (24576, 7), (32768, 8),
                                                         (40960, 9), (49152, 10), (57344, 11), (65536, 12), (73728, 13))
Y2L = 7168               # (seam) LDS past FLO: the owner's y2 [TR][32] bf16, recv_owner -> the owner's attention post


def Y2LF(TR, hi=False):   # (c16) TR > 32: past the gate words / the Engram value row (front: 16 max(TR, TGx) + 512 from FLO + 6144), else the old 7168
    # (cN-stk11-s1) hi: the d2b split is on (SegPlan.postsplitf): y1 / y2 start at >= 8192, past the helpers' row scratch [6144, 8192) (TR > 32 only: the d2b floor is 33)
    from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels.rows import TGx as _TGx
    y = 7168 if TR <= 32 else -(-(6144 + 16 * max(TR, _TGx(TR)) + 512) // 512) * 512
    if hi:
        assert TR > 32 or 9 <= TR <= 12, ("Y2LF hi: the d2b split needs TR > 32 (or the cN-tr12ffn rows 9..12, psf12)", TR)
        y = max(y, 8192)
    return y


def _y2lf(E, TR, DRS):
    """(cN-stk11-s1; plain python, not AST-rewritten) y1 / y2's LDS offset past FLO of the segment: Y2LF, raised to 8192 where its d2b split is on."""
    return Y2LF(TR, _psf_on(E, TR, DRS))

                         # (and y1 [TR][32] bf16, tp3 -> the owner's FFN post: read at the post's start, long before y2;
                         # F3's partials at LDS 8192.. are done, a barrier before tp3)
# (free then: the post's sums end at 6144 + 128; the MoE's LDS of the CTA is dead after its push_row)
# layer counters (bytes from the layer's counter base)
ATT_POST, AMIX_POST, AMIX_L1, ASINK = 440, 444, 448, 452
CRF_OFF = 1177600        # (B) plog: the compressor rows' new-key flags [parity][T] (past the router flags; site 2)


PLOG_C1 = 1179648   # bytes of the c1 plog (buffers.py: G * NE * 4)


class PMap(NamedTuple):
    dstr: int      # bytes a parity of the MoE block (DNF)
    pubf: int      # its stage_Apub flags' offset in the block
    engp: int      # Engram gate partials
    rfl: int       # router flags
    crf: int       # compressor rows' new-key flags
    tkg: int       # the top-k CTA's pick copies [parity][8 copies]
    tkcs: int      # bytes a copy (NP picks x 16 B)
    score_max: int  # end of the router score words [TR][RNE] x 8 B (from scr)
    p2a: int       # attention side: mix partials, x1, level-1 sums (c1: P2A, X1A, P3A)
    x1a: int
    p3a: int
    p2f: int       # FFN side (c1: P2F, X1F, P3F)
    x1f: int
    p3f: int
    end: int       # plog bytes this TR needs
    scr: int = 0   # (c4) the router score words' offset: 0 (c1) while TR x NE x 8 B fit below P2F / the pick copies, else a region past the plog's end
    engfl: int = 0   # (c16) the Engram gate flags' region past the plog's end when the F_ENG site's 4096 B a parity do not hold PASSES(TR) x NOWN flags (TR >= 25), else 0 (the site)
    engstr: int = 0  # its bytes a parity
    shact: int = 16384  # (c16) the MoE block's shared act words' offset (moe.shact(TR): past the LL flags of NP * NUG entries)
    dfl: int = 0     # (c16) D's flag region past the plog's end when the F_D site's 4096 B a parity do not hold ncl x CL flags (TR > 64: 768 at TR 96), else 0 (the site)
    dfstr: int = 0   # its bytes a parity
    mcnt: int = 0    # (cN midcnt) the MID arrival counters' region past the plog's end: LAYER_SLOTS layers x mcstr bytes (8 B epoch-tagged words, one a union entry), wide steps only (TR > 8), else 0
    mcstr: int = 0   # its bytes a layer
    d1mfl: int = 0   # (attn-d-onepass d1m) the pass-0 partial flags [parity][16 row clusters x CL] x 8 B (4096 B a parity) past the push counters in a d1m build, else 0
    rcnt: int = 0    # (cN rflag) the push arrival counters (local, per rank): 40 slices x 8 B a layer slot (RCSTR bytes), epoch-tagged words past the MID counters


def _plog_map0(TR, dg):
    """(c2) The plog regions that depend on the build's rows TR, one formula for every TR (it returns the c1 offsets at TR = 6):
    the per-parity MoE block (DNF: LL flags [0, 16384), the shared act words SHACT [TR][SHW] x 8 B, the stage_Apub flags at
    pubf = max(36864, past the act words)), the regions after it (ENGP, RFL_OFF, CRF_OFF), which move up by the two parities'
    growth, and the top-k CTA's pick copies (tkg: 8 copies x tkcs B a parity). The copies stay where c1 has them (plog 26624, in
    the free gap below UGF 40960, so a c1 build keeps its addresses) while two parities of them fit that gap; past that they go
    past the (shifted) CRF region, and the gap below UGF becomes the score words' room. TR <= 18 (the MoE flags nuni <= 6 TR
    [18] x 8 B stay in their 16384 B)."""
    assert TR <= D.T_MAX
    pubf = max(36864, -(-(MS.shact(TR) + TR * MS.SHW * 8) // 4096) * 4096)
    dstr = pubf + 4096
    sh = 2 * (dstr - 40960)
    tkcs = max(640, (-(-(TR * D.TOPK) // 8) * 8) * 16)
    inplace = 16 * tkcs <= 40960 - 26624
    tkg = 26624 if inplace else PLOG_C1 + sh
    end = PLOG_C1 + sh + (0 if inplace else 16 * tkcs)
    mrw = MRW(TR)
    need = dict(p2=FS.NOWN * mrw * 128, x1=TR * D.HID * 2, p3=FS.NL1 * mrw * 128)   # the mix partials / x1 / level-1 sums of a side
    gap = dict(p2a=P2A_GAP, x1a=X1A_GAP, p3a=P3A_GAP, p2f=P2F_GAP, x1f=X1F_GAP, p3f=P3F_GAP)
    base = dict(p2a=P2A, x1a=X1A, p3a=P3A, p2f=P2F, x1f=X1F, p3f=P3F)
    at = {}
    for k in ("p2a", "x1a", "p3a", "p2f", "x1f", "p3f"):   # a region stays where c1 has it while it fits its gap, else it goes past the plog's end
        if need[k[:2]] <= gap[k]:
            at[k] = base[k]
        else:
            at[k] = end
            end += -(-need[k[:2]] // 4096) * 4096
    engp = ENGP + sh   # the Engram gate partials [NOWN][MRW][16] x 4 B: in place while they fit below the router flags, else past the end
    if FS.NOWN * mrw * 64 > FS.RFL_OFF - ENGP:
        engp = end
        end += -(-(FS.NOWN * mrw * 64) // 4096) * 4096
    scr, smax = 0, FS.TKP_OFF if inplace else 40960
    if TR * D.EXPERTS * 8 > smax and not inplace:   # (c4) TR > 13: the score words [TR][384] x 8 B (TR 24: 72 KB) no longer fit below the pick copies / P2F
        scr, smax = end, -(-(TR * D.EXPERTS * 8) // 4096) * 4096
        end += smax
    engfl, engstr = 0, 0
    if PASSES(TR) * FS.NOWN * 8 > 4096:   # (c16) a flag set a pass (front.py: engflag + NOWN * 8 * p): TR 25.. need more than the site's parity (TR 48: 7680 B), and the next site / DNF follow it
        engstr = -(-(PASSES(TR) * FS.NOWN * 8) // 4096) * 4096
        engfl = end
        end += 2 * engstr
    dfl, dfstr = 0, 0
    if AS.d_geom(TR, dg)["ncl"] * AS.CL * 8 > 4096:   # (c16) D's flags a (cluster, segment): TR > 64 need more than the F_D site's parity (TR 96: 768 x 8 B)
        dfstr = -(-(AS.d_geom(TR, dg)["ncl"] * AS.CL * 8) // 4096) * 4096
        dfl = end
        end += 2 * dfstr
    return PMap(dstr, pubf, engp, FS.RFL_OFF + sh, CRF_OFF + sh, tkg, tkcs, smax,
                at["p2a"], at["x1a"], at["p3a"], at["p2f"], at["x1f"], at["p3f"], end, scr, engfl, engstr, MS.shact(TR), dfl, dfstr)


def mcnt_region():
    """(cN midcnt) (base, bytes a layer slot, bytes in all) of the MID arrival counters: ONE fixed region for every width, past the widest build's plog (a width-dependent offset would let another width's data -- flags, floats -- sit
    where this width's counters live, and a stale word >= the epoch would satisfy a wait early). 8 B per union entry (<= T_MAX x TOPK entries), LAYER_SLOTS layer slots; zero at allocation, never cleared (each word carries its step epoch)."""
    stride = -(-(D.T_MAX * D.TOPK * 8) // 4096) * 4096
    base = -(-max(_plog_map0(D.T_MAX, r_).end for r_ in WP.DGEOM_ALL) // 4096) * 4096   # (width-independent and rpc3_1p-independent: the widest plog either way)
    return base, stride, hx.LAYER_SLOTS * stride


RCSTR = 512   # (cN rflag) bytes a layer slot of the push arrival counters (MS.NRC = 40 slices x 8 B, padded)
assert MS.NRC * 8 <= MS.DNQ_OFF and MS.DNQ_OFF % 128 == 0 and MS.DNQ_OFF + 8 <= RCSTR, "dn-queue C: the queue word must sit past the slice counters, on its own line, inside the layer slot"


def rcnt_base():
    """(cN rflag) the push arrival counters' region: right past the MID counters, fixed for every width."""
    base, stride, total = mcnt_region()
    return base + total


def plog_map(TR, dg):
    """_plog_map0 plus the fixed counter region (its offset and stride for the widths that use it: TR > 8 with the union-direct MoE)."""
    pm = _plog_map0(TR, dg)   # (dg: the build's WP.DGeom, required)
    base, stride, total = mcnt_region()
    assert pm.end <= base, ("plog_map: the width's regions run into the fixed counter region", TR, pm.end, base)   # (d1m: its flags past this width's end, below the T_MAX base)
    if TR > 8 and MS.udir_ok(TR, TR * D.TOPK):
        pm = pm._replace(mcnt=base, mcstr=stride, rcnt=rcnt_base())
    if dg.d1m:   # (attn-d-onepass d1m) the idle CTAs' merge flags (16 row clusters x CL x 8 B, a 4096 B parity) at ONE fixed offset past the push
        # counters for every width of a d1m build -- the draft segment (its own rows' D1M) uses the target's layout; the default build has none
        d1_ = rcnt_base() + hx.LAYER_SLOTS * RCSTR
        pm = pm._replace(d1mfl=d1_, end=max(pm.end, d1_ + 2 * 4096))
    return pm._replace(end=max(pm.end, rcnt_base() + hx.LAYER_SLOTS * RCSTR)) if TR == D.T_MAX else pm


def plog_extra(T):
    """(c2) Bytes the plog grows past its c1 size for a T-row step (buffers.py: allocated once at T_MAX; the widest build 18)."""
    return max(plog_map(min(T, D.T_MAX), r_).end for r_ in WP.DGEOM_ALL) - PLOG_C1   # (host allocation: covers either rpc3_1p build)




def _cdn_check(cdn, TR, DRS, RTOPK, mcnt_on, stripe_on=None):
    """(plain python, build time, cN) the routed CTA's helper-wave dict cdn must agree with the main waves' crr on the wide target path: ug_union (crr) takes the striped group map at TR > 48 (c["stripe"]) and ug_union_help
    (cdn) must too, or the helpers' round-1 groups are not the ones the main waves skipped (the group's MID arrival counter never reaches NUG: dn_union waits ~30 minutes, 12-07 GSM hang of cand cb31cf7c9: the dmid commit
    had pushed these two keys under the draft's block); the shared act's consumers (cdn) wait the shared producers' counters only with shcnt (TR > 16)."""
    if DRS or not mcnt_on or RTOPK != FS.TOPK:
        return
    if stripe_on is None:
        stripe_on = TR > 48
    assert (not stripe_on) or "stripe" in cdn, ("cdn lost stripe at TR %d: ug_union_help would take the contiguous group map while ug_union takes the striped one" % TR)
    assert TR <= 16 or "shcnt" in cdn, ("cdn lost shcnt at TR %d: the shared act consumers would not wait the shared producers' counters" % TR)


def _dnu_wide(E, TR, DRS):
    """(cN dnu_min) python-level width gate of the union down: target TR >= dnu_min; the draft (TRD = 5/6 TR rows) the same request count."""
    return E["SP"].dnu   # (width plan: dnu_on, udir, target TR >= dnu_min / the draft's same request count and wg_dnud)


@ASTRewriter.transform
def _hpp2_cnt(E, Ly, tep, lh, ctg):
    """(cN c1s1 S2, YF_HPPCNT) helper wave 8 of a D CTA: lane 0 waits the layer's C arrival counter to (epoch << 32) | CTAS (every C CTA's q tiles
    stored and its flag put: attention.stage_C counts after the put; agent 64-bit load, s_sleep 1, poll_bound, stop_cold at SITE_HPP2), then
    every lane reads its 8 flags once (every 8 B tag checked); a flag not in yet is re-read by ONE lane (the lowest missing; the others once
    after it got its flags) with poll_backoff's cold sleeps, the same bound / STOP / record; then the hpp word as before. Was: 32 lanes x 8
    flags re-peeked every round, no back-off (§56.10: ~79 helper waves x 256 SYS reads a round)."""
    TR = E["TR"]
    fp = E["fp"]
    PM = plog_map(E.get("TRB", TR), E["P"].dg)
    cnt_a = E["S"].fptr(fp, "plog") + i64(PM.mcnt) + i64(Ly) * PM.mcstr + i64(MS.CCNT_OFF)
    st_ = fx.Int32(0)
    if lh == 0:
        sb = fx.Int64(-(1 << 63))
        tgt = ((fx.Int64(tep + 1) & fx.Int64(0xFFFFFFFF)) << fx.Int64(32)) + fx.Int64(D.CTAS)
        tgt = hx.hang_cnt(tgt, hx.SITE_HPP2, w64=True)
        hn0 = fx.Int32(0)
        v = hx.gload(cnt_a, fx.Int64, scope="agent")
        while ((v ^ sb) < (tgt ^ sb)) & (hn0 < fx.Int32(hx.poll_bound())) & (st_ == fx.Int32(0)):
            hx.s_sleep(1)
            hn0 = hn0 + 1
            st_ = hx.stop_cold(st_, hn0, hx.SITE_HPP2)
            v = hx.gload(cnt_a, fx.Int64, scope="agent")
        hx.poll_fail_w((hn0 >= fx.Int32(hx.poll_bound())) & (st_ == fx.Int32(0)), hx.SITE_HPP2, fx.Int32(0xC0 << 24) | (fx.Int32(v & fx.Int64(0xFFFFFF))))
    cb = E["S"].fptr(fp, "plog") + i64(V3F0 + F_C[0]) + i64(Ly % 2) * 4096
    ad = [cb + i64(lh + 32 * kk) * 8 for kk in range(D.CTAS // 32)]
    pg = [hx.peek(a_) for a_ in ad]
    bad = fx.Int32(0)
    for kk in range_constexpr(D.CTAS // 32):
        bad = bad | (pg[kk][1] != ctg).select(fx.Int32(1), fx.Int32(0))
    m = MS.ballot(bad != fx.Int32(0))
    hn = fx.Int32(0)
    sw = fx.Int32(0)
    while (m != fx.Int32(0)) & (hn < fx.Int32(hx.BACKOFF_POLL_ITERS)) & (st_ == fx.Int32(0)):
        hx.s_sleep(1)
        hn = hx.poll_backoff(hn)
        st_ = hx.stop_cold(st_, hn, hx.SITE_HPP2)
        lead = MS._lowest_lane(m)
        me = (bad != fx.Int32(0)) & ((lh == lead) | (sw != fx.Int32(0)))
        pg = [MS._peek_if(me & (pg[kk][1] != ctg), ad[kk], pg[kk][0], pg[kk][1]) for kk in range(D.CTAS // 32)]
        bad = fx.Int32(0)
        for kk in range_constexpr(D.CTAS // 32):
            bad = bad | (pg[kk][1] != ctg).select(fx.Int32(1), fx.Int32(0))
        m2 = MS.ballot(bad != fx.Int32(0))
        sw = (((m2 >> lead) & fx.Int32(1)) == fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
        m = m2
    hx.poll_fail_w((bad != 0) & (st_ == fx.Int32(0)), hx.SITE_HPP2)
    hx.fence_release("workgroup")
    if lh == 0:
        hx.lstore(hx.lds_base() + AS.hpp_word(TR, E["P"].dg), ctg, scope="workgroup")


@ASTRewriter.transform
def target_layer(E, Ly):
    """One target layer in the 16-wave CTA (hx.NB16): waves 0..7 run it as the 8-wave CTA did (layer_part 0: A .. the UG,
    2: the push .. the layer's end; their CTA barriers named barrier MB); the helpers (waves 8..15) wait in HB through it
    and join its routed down (layer_part 1, dn_row: tiles 4..7 of every pick and of the shared expert), woken by wave 0
    past part 0 (a CTA without a down: they go back to HB at the next layer). (udir) A routed CTA wakes them at its
    UG's entry instead: they run the UG's second round (a CTA of > 2 groups: ug_union_help, part 1) alongside the main
    waves' first, which keeps its code where it was (right past the UG's entry, part 0)."""
    wv = hx.wave_s()
    TR, DRS = E["TR"], E.get("DRS", False)
    UD = E["moe_ids"] == "ids" and MS.udir_ok(TR, TR * (D.DRAFT_TOPK if DRS else FS.TOPK))
    if wv < 8:
        layer_part(E, Ly, 0)
        if fx.const_expr(UD):   # (udir: a routed CTA woke them at its UG's entry, in part 0)
            b = hx.opaque_s(hx.rot_bid())
            if (wv == 0) & (b >= MS.SC0) & (b < MS.SC0 + MS.NSC):
                hx.nb_wake(E["HWOFF"], Ly - E["L0"] + 1)
        else:
            if wv == 0:
                hx.nb_wake(E["HWOFF"], Ly - E["L0"] + 1)
    else:
        if fx.const_expr(not DRS and E["SP"].kvf):   # (attn-d-onepass kvf, lflags 28) the kv CTAs' helpers run this layer's kv rows FIRST, then wave 8's
            # hpp2 C-flag poll: off (the bit clear) keeps the old order below (wave 8 polled C until C's end, so the kv flag -- D's first wait --
            # came after C's end + the kv rows; the kv rows need only A2's flags)
            bkf_ = hx.opaque_s(hx.rot_bid())
            if (bkf_ >= AS.KV_CTA0) & ((bkf_ - AS.KV_CTA0) * 4 < TR) & _kvf_bit(E, Ly, True):
                layer_part(E, Ly, 3)
        if fx.const_expr(not DRS):   # (hpp2) helper wave 8 of a D CTA, a plain layer: C's flags for D's wave 0 (cold block)
            bh = hx.opaque_s(hx.rot_bid())
            if hx.unlikely((wv == 8) & (bh < AS.d_geom(TR, E["P"].dg)["DCTA"])):
                fp, tep = E["fp"], E["tep"]
                if (hx.gload(fp + (i64(len(FPTRS) + len(ATAB)) + i64(Ly) * len(LKEYS) + i64(LKEYS.index("lflags"))) * 8,
                             fx.Int64) & fx.Int64(8)) == fx.Int64(0):
                    lh = hx.opaque_v(fx.thread_idx.x) % 32
                    ctg = hx.epoch32(tep, Ly, F_C[1])
                    if fx.const_expr(E["SP"].hppcnt):   # (cN c1s1 S2) ONE lane waits the layer's C counter, then the flags read once (tags checked), a miss re-read by one lane
                        _hpp2_cnt(E, Ly, tep, lh, ctg)
                    else:
                        # (no clock read on the helper path: block G's hbsw faults with LDS / s_sleep / clock polls on the
                        # helpers) the 256 flags, 8 a lane, peeked together and re-polled, bounded by rounds (~20 s)
                        cb = fptr(fp, "plog") + i64(V3F0 + F_C[0]) + i64(Ly % 2) * 4096
                        ad = [cb + i64(lh + 32 * kk) * 8 for kk in range(D.CTAS // 32)]
                        pg = [hx.peek(a_) for a_ in ad]
                        bad = fx.Int32(0)
                        for kk in range_constexpr(D.CTAS // 32):
                            bad = bad | (pg[kk][1] != ctg).select(fx.Int32(1), fx.Int32(0))
                        hn = fx.Int32(0)
                        st_ = fx.Int32(0)   # (cN stopcold)
                        while (bad != 0) & (hn < fx.Int32(hx.poll_bound())) & (st_ == fx.Int32(0)):
                            hx.s_sleep(1)
                            hn = hn + 1
                            st_ = hx.stop_cold(st_, hn, hx.SITE_HPP2)
                            pg = [hx.peek(a_) for a_ in ad]
                            bad = fx.Int32(0)
                            for kk in range_constexpr(D.CTAS // 32):
                                bad = bad | (pg[kk][1] != ctg).select(fx.Int32(1), fx.Int32(0))
                        hx.poll_fail_w((bad != 0) & (st_ == fx.Int32(0)), hx.SITE_HPP2)
                        hx.fence_release("workgroup")
                        if lh == 0:
                            hx.lstore(hx.lds_base() + AS.hpp_word(TR, E["P"].dg), ctg, scope="workgroup")
        if fx.const_expr(not DRS):   # (kvh) the kv CTAs' helpers: this layer's kv rows before they park
            kv0_ = AS.KV_CTA0
            bk_ = hx.opaque_s(hx.rot_bid())
            if fx.const_expr(E["SP"].kvf):   # (kvf compiled in: here only where the bit is clear)
                if (bk_ >= kv0_) & ((bk_ - kv0_) * 4 < TR) & _kvf_bit(E, Ly, False):
                    layer_part(E, Ly, 3)
            else:
                if (bk_ >= kv0_) & ((bk_ - kv0_) * 4 < TR):
                    layer_part(E, Ly, 3)
        if fx.const_expr(_psf_on(E, TR, DRS)):   # (d2b) an owner CTA's helpers: the FFN post's odd passes (tp3_sum -> pflag) before they park for the UG
            layer_part(E, Ly, 5)
        hx.nb_park(E["HWOFF"], Ly - E["L0"] + 1)
    layer_part(E, Ly, 1)
    if wv < 8:
        layer_part(E, Ly, 2)
    if fx.const_expr(_ps_on(E, TR, DRS)):   # (band-wide d2 postsplit) the helpers: the owner post's odd passes
        if wv >= 8:
            layer_part(E, Ly, 4)


def _idx_gates(E, TR, rank):
    """(idx-dedup, plain python, compile time) the indexer chain's width gates of this build: (RS, its first row RS0, its row count
    TRI, GRPMR, MFRX). RS: the rank split (index_plan.rs_rows) from E["idxrs"] up; off -> rows 0 .. TR."""
    SP = E["SP"]   # (width plan) the segment's resolved gates: idxrs / grpmr / mfrx / mfp2 / mfwin
    rs = SP.idxrs
    r0, n = (0, TR)
    if rs:
        r0, n = SC.IP.rs_rows(TR, rank, D.TP, D.ROWS_PER_REQ)
    assert n > 0, (TR, rank)
    grpmr = SP.grpmr and n > D.ROWS_PER_REQ and n % D.ROWS_PER_REQ == 0   # (the rank's rows hold several requests)
    mfrx = SP.mfrx
    p2u = 1
    if SP.mfp2:   # (idx-dedup mfp2) select_mf's second pass: keys a thread in flight a round
        p2u = MFP2_U
    mas = None
    if SP.mfwin:   # (idx-dedup mfwin) select_mf's anchor window half width
        mas = MFWIN_S
    return rs, r0, n, grpmr, mfrx, p2u, mas


def _ixr_ctx(cs_, fp, Ly, tep, rank, TR, RS0, TRI, ifp4):
    """(idx-dedup rank split, plain python) the scorer / selection context of this rank's rows: every per-row pointer from row
    RS0, TR = TRI; the exchange's words (topk.ixr_push / ixr_recv): the ranks' exchange areas, the layer's tag, the full irow.
    Every pointer here is a LazyC thunk (a table load + the row offset at each use), not a value held from the layer's index
    entry to the selection's emits: as values they took SGPRs across the whole index chain (build-gate: with the exchange's
    bases as values TR48 r0 sgpr_spill 553 -> 756, thunks 566; the per-row offsets as values TR90 r0 216 -> 568)."""
    rsb = SC.HEADS * SC.DIM
    if ifp4:
        rsb = SC.HEADS * SC.DIM // 2   # (index_score.stage_q_slots: a row's query bytes)
    n = cwith(cs_, TR=TRI, ixr_row0=RS0, ixr_TRF=TR, ixr_TR=TR, ixr_n=TRI)
    th = dict(
        ibat=lambda: ltab(fp, Ly, "ibat")() + i64(RS0 * 4), ibound=lambda: ltab(fp, Ly, "ibound")() + i64(RS0 * 4),
        ilog=lambda: ltab(fp, Ly, "ilog")() + i64(RS0) * i64(fx.Int32(ltab(fp, Ly, "ilw")())) * 4,
        ibmax=lambda: ltab(fp, Ly, "ibmax")() + i64(RS0) * i64(fx.Int32(ltab(fp, Ly, "ilw")()) // 8) * 4,
        isel=lambda: ltab(fp, Ly, "isel")() + i64(RS0 * TK.KSEL * 4), irow=lambda: ltab(fp, Ly, "irow")() + i64(RS0 * TK.KSEL * 4),
        icand=lambda: ltab(fp, Ly, "icand")() + i64(RS0 * TK.NCAND * 4), iq_out=lambda: fptr(fp, "iq_out") + i64(RS0 * rsb),
        iqs_out=lambda: fptr(fp, "iqs_out") + i64(RS0 * SC.HEADS * 4), iw_out=lambda: fptr(fp, "iw_out") + i64(RS0 * SC.HEADS * 4),
        ixr=lambda: [atab(fp, "recv%d" % o)() + i64(IXR_OFF) for o in range(D.TP)],
        ixr_mine=lambda: atab(fp, "recv%d" % rank)() + i64(IXR_OFF),
        ixr_tag=lambda: hx.epoch32(tep, Ly, 0), ixr_irow=lambda: ltab(fp, Ly, "irow")())
    n._th.update(th)
    for k_ in th:   # (the keys present: `"ixr" in c` gates the pushes)
        dict.__setitem__(n, k_, None)
    return n


def _mc_x0(mfrx, ma_ok, isrx):
    """(plain python) select_mc's first row-group CTA: select_ma's MA_X0 on its fallback; under mfrx select_mf's groups (b // G) too."""
    if mfrx:
        return ma_ok.select(fx.Int32(TK.MA_X0), fx.Int32(0))
    return isrx.select(fx.Int32(TK.MA_X0), fx.Int32(0))


@ASTRewriter.transform
def _b6_shared(cs, jsh, TR):
    """(band-mid B6) shared CTA jsh's early worker tiles NSC + jsh + NSC k (k < b6_k(), < SHT), a runtime loop (one inlined tile body); its
    x8 rows were all waited before its own tile (x8split), each tile releases its shcnt counters as the late workers' did (mcnt / shc0 in cs)."""
    K_ = b6_k()
    for k_ in range(hx.opaque_s(fx.Int32(K_))):
        tile_ = jsh + fx.Int32(MS.NSC) + k_ * fx.Int32(MS.NSC)
        if tile_ < fx.Int32(MS.SHT):
            MS.shared_ug(cs, tile_, TR)


@ASTRewriter.transform
def layer_part(E, Ly, part):
    """Part `part` of one target layer (target_layer). E: S (the step module: fptr ltab atab LazyC cwith iprefetch
    FRONT_LDS_OFF LCB RECV_HALF), fp cnt scale tep rank TR NL moe_ids."""
    S = E["S"]
    SP = E["SP"]   # (width plan P2) this segment's resolved gates (plan/width_plan.py SegPlan): the layer reads these, not inline width predicates
    fp, cnt, tep, rank, TR, NL = E["fp"], E["cnt"], E["tep"], E["rank"], E["TR"], E["NL"]
    PM = plog_map(E.get("TRB", TR), E["P"].dg)   # (c2) the plog regions of this build's rows (the c1 offsets at TR = 6); the draft segment uses the target's layout
    fptr, ltab, cwith = S.fptr, S.ltab, S.cwith
    moe_ids = E["moe_ids"]
    DRS = E.get("DRS", False)            # (the draft segment: TRD rows, 128 experts top-3, the draft metadata)
    RNE, RTOPK, DSUF = D.EXPERTS, FS.TOPK, ""
    if fx.const_expr(DRS):
        RNE, RTOPK, DSUF = D.DRAFT_EXPERTS, D.DRAFT_TOPK, "_d"
    L0, LEND = E.get("L0", 0), E.get("LEND", NL)   # the segment's layer range (target 0 .. NL, draft NL .. NL + NDR)
    FLO = S.FRONT_LDS_OFF
    IDXL = S.IDX_LEVELS
    t = hx.opaque_v(fx.thread_idx.x)
    b = hx.opaque_s(hx.rot_bid())
    w = t // 32
    l = t % 32
    sm = hx.lds_base()
    lc = cnt + i64(Ly) * S.LCB
    par = Ly % 2
    Lp = fx.max(Ly - 1, fx.Int32(0))
    XHP = fptr(fp, "xh")           # the segment's head input (target: xh, draft: the draft head's dh)
    if fx.const_expr(DRS):
        XHP = E["dh"]
    newA = Ly >= L0 + 1            # a segment's first layer: x from its entry front
    if fx.const_expr(DRS):   # the draft entry posts as a layer would (dent_ap): every draft layer's x from owners
        newA = fx.Int32(1) != fx.Int32(0)
        Lp = (Ly == fx.Int32(L0)).select(fx.Int32(LEND), Ly - 1)   # (stage 0: the a* weights of the entry row NL + NDR)
    lastL = Ly >= LEND - 1

    def plog(off):
        return fptr(fp, "plog") + i64(off)

    def flag(site, Lf):            # (pointer, tag) of a v3 flag site for layer Lf
        return plog(V3F0 + site[0]) + i64(Lf % 2) * 4096, hx.epoch32(tep, Lf, site[1])

    def lfl(bit):                  # lflags bit test (re-read at each use: not live across the layer)
        if bit in E["cnc"]:   # (cN cnconst, a build parameter in the JIT key, not a module global) the switch is ON as a constant: the compiler folds the old path away
            return fx.Int32(1) != fx.Int32(0)
        return (ltab(fp, Ly, "lflags")() & fx.Int64(bit)) != fx.Int64(0)

    def lfl_off(bit):              # the same bit's complement (a switch's OFF-arm guard)
        if bit in E["cnc"]:
            return fx.Int32(0) != fx.Int32(0)
        return (ltab(fp, Ly, "lflags")() & fx.Int64(bit)) == fx.Int64(0)

    def apc_kw():                  # (cN starve (b)) the apflag counters where SegPlan.apcnt: key apcnt (trace time) + apcon (lflags APCNTSW, every row: producers and waiters agree)
        return dict(apcnt=1, apcon=lfl(APCNTSW_BIT)) if SP.apcnt else {}

    sg3kw = dict(sg3=lfl(SGGC3SW_BIT), sg3_off=lfl_off(SGGC3SW_BIT)) if SP.sggc3 else {}   # (width plan: target, TR > 32) (the target only: the draft's _shared_ug_one keeps 2 groups a pass, 3 doubled the TRD80 draft's hot lane ops)   # (cN sggc3) the shared UG's 3 groups a weight pass (MS >= 3 builds only read it)

    dfl, dtg = flag(F_D, Ly)
    efl, etg = flag(F_E, Ly)
    a2fl, a2tg = flag(F_A2, Ly)
    cfl, ctg = flag(F_C, Ly)
    kvfl, kvtg = flag(F_KV, Ly)
    pfl, ptg = flag(F_P, Ly)
    apfl, aptg = flag(F_AP, Ly)
    if fx.const_expr(DRS):   # (stage 0: the entry owners' flags, dent_ap)
        apfl, aptg = flag(F_AP, (Ly == fx.Int32(L0)).select(fx.Int32(LEND + 1), Ly))
    apnfl, apntg = flag(F_AP, Ly + 1)
    wfl, wtg = flag(F_W, Ly)
    engfl, engtg = flag(F_ENG, Ly)
    if fx.const_expr(PM.dfl != 0):   # (c16) TR > 64: D's flags' own region (two parities of PM.dfstr)
        dfl = plog(PM.dfl) + i64(Ly % 2) * PM.dfstr
    if fx.const_expr(PM.engfl != 0):   # (c16) TR >= 25: the gate flags' own region (two parities of PM.engstr)
        engfl = plog(PM.engfl) + i64(Ly % 2) * PM.engstr

    def engtp(rv, own=None):       # (engtp) the Engram kv shards' receive words: region par * 2 past tp3's
        eo = i64((par * 2 * D.TP * TPTG() + ES.eng_eoff(TR)) * 16)
        d = dict(etag=hx.epoch32(tep, Ly, 3), rank=rank)
        if own is None:
            d["erecv"] = [r_ + eo for r_ in rv]
        else:
            d["erecv"] = rv[own] + eo
        return d
    fpf = dict(pflag=pfl, ptag=ptg)                     # FFN post (owners) -> x8_self / router / shared UG
    v3a = dict(a2flag=a2fl, a2tag=a2tg, cflag=cfl, ctag=ctg, kvflag=kvfl, kvtag=kvtg)
    if fx.const_expr(SP.hppcnt):   # (cN c1s1 S2, YF_HPPCNT) the C CTAs count their flag on the layer's C counter (the MID-counter slot + CCNT_OFF)
        assert PM.mcnt != 0, ("hppcnt: the C counter needs the MID-counter slot", TR)
        v3a = dict(v3a, ccnt=plog(PM.mcnt) + i64(Ly) * PM.mcstr + i64(MS.CCNT_OFF), cep=tep + 1)
    v3f = dict(dflag=dfl, dtag=dtg, eflag=efl, etag=etg)

    # the attention context: pointers re-read from the tables at each use
    lz = {k: S.atab(fp, k) for k in ("tpout x8 xs kv sel qkv_part qkv qr8 qrs kvn q apart aml o8 y8 ys ypart out "
                                     "opart").split()}
    lz.update(os=S.atab(fp, "os_"), ss=S.atab(fp, "ss", i64(Ly) * (AS.SS_LAYER_F32 * 4)),
              recv=(lambda: [S.atab(fp, f"recv{o}")() + i64(tep & 1) * RECV_HALF for o in range(D.TP)]))
    lz.update({k: ltab(fp, Ly, k) for k in "wqkv wqkv_s wqb wqb_s woa woa_s wob wob_s qnw kvnw sink rcos rsin".split()})
    Lx = smem_layout(TR, E["P"].dg)   # (carries dg into c: the attention stages' geometry)
    c = S.LazyC(lz, **dict(Lx, t=t, b=b, w=w, l=l, sm=sm, scale=E["scale"], stx=hx.stx_dev, rank=rank, xcpol=0, ifp4=E["ifp4"],
                                kvfp4=E.get("kvfp4", False), kvrec=E.get("kvrec", False), **(dict(tp8p=SP.tp8p) if SP.tp8p else {})))
    c["rpos"] = fptr(fp, "rpos" + DSUF)
    c._th.update(kmeta=lambda: fptr(fp, "kmeta" + DSUF), kvw=lambda: fptr(fp, "kvw" + DSUF),
                 ksel=ltab(fp, Ly, "ksel"), knsel=ltab(fp, Ly, "knsel"))
    for k_ in ("kmeta", "knsel", "ksel", "kvw"):
        dict.__setitem__(c, k_, None)
    if fx.const_expr(c["kvrec"]):   # vLLM's caches: the layer's sliding-window cache, its block table, its kv source's cache
        # (and its RoPE table, vLLM's cos_sin_cache: LKEYS rcos its base, the sin half after a position's 32 cos)
        c._th.update(rsin=lambda: ltab(fp, Ly, "rcos")() + i64(D.RCS // 2 * 4))
        c._th.update(wkv=ltab(fp, Ly, "wkv"), wstr=ltab(fp, Ly, "wstr"), wbt=ltab(fp, Ly, "wbt"),
                     wbts=lambda: fx.Int32(ltab(fp, Ly, "wbts")()), mkv=ltab(fp, Ly, "mkv"), mstr=ltab(fp, Ly, "mstr"),
                     msh=lambda: fx.Int32(ltab(fp, Ly, "msh")()))
        for k_ in ("wkv", "wstr", "wbt", "wbts", "mkv", "mstr", "msh"):
            dict.__setitem__(c, k_, None)
    else:
        c["kring_off"] = fx.Int32(ltab(fp, Ly, "kring")())
    if fx.const_expr(c["kvfp4"]):   # FP4 KV: the layer's window ring planes and its kv owner's main pool planes
        c._th.update(kwd=ltab(fp, Ly, "kwd"), kws=ltab(fp, Ly, "kws"), kmd=ltab(fp, Ly, "kmd"), kms=ltab(fp, Ly, "kms"))
        for k_ in ("kwd", "kws", "kmd", "kms"):
            dict.__setitem__(c, k_, None)
    if fx.const_expr(part == 5):   # (d2b postsplit of the FFN post) an owner CTA's helper waves: the FFN post's odd passes (the main waves post their 'y1 ready' tag past tp3_sum)
        th5 = hx.opaque_v(fx.thread_idx.x)
        _psf_check(E, TR, FLO)
        pk5 = {}
        FS._psf_bar_mark(pk5)   # (build-time) no barrier of any kind (bar_all above all: the one that needs the helpers) traced in the helpers' part 5, up to the return to nb_park
        if (b < FS.NOWN) & _psf_bit(E, lfl):   # (the switch PSFSW: the same layer-table bit the main waves read)
            FS.ffn_post_help_f(dict(t=th5, toff=256, b=b, w=th5 // 32, l=th5 % 32, sm=sm + FLO, ylds=sm + FLO + _y2lf(E, TR, DRS),
                                    R=fptr(fp, "aRout"), Rout=fptr(fp, "Rout"), x1g=plog(PM.x1f),
                                    pre=fptr(fp, "pre"), post=fptr(fp, "post"), comb=fptr(fp, "comb"),
                                    part2=plog(PM.p2f), cnt=lc + i64(LY.FFN_POST), ptag=ptg), TR)
        FS._psf_bar_none(pk5, "helper part 5")
        return
    if fx.const_expr(part == 4):   # (band-wide d2 postsplit) an owner CTA's helper waves: ffn_post_owner's odd passes (the main waves' part 2 posts their 'y2 ready' tag)
        th4 = hx.opaque_v(fx.thread_idx.x)
        _ps_check(E, TR, FLO)
        if b < FS.NOWN:
            FS.ffn_post_help(dict(t=th4, toff=256, b=b, w=th4 // 32, l=th4 % 32, sm=sm + FLO, y=fptr(fp, "y2"), ylds=sm + FLO + _y2lf(E, TR, DRS),
                                  R=fptr(fp, "Rout"), Rout=fptr(fp, "aRout"), x1g=plog(PM.x1a),
                                  pre=fptr(fp, "npre"), post=fptr(fp, "npost"), comb=fptr(fp, "ncomb"),
                                  part2=plog(PM.p2a), cnt=lc + i64(S.LCB + ATT_POST), pflag=apnfl, ptag=apntg,
                                  anw=ltab(fp, Ly, "anw")(), x8a=c["x8"], xsa=c["xs"],
                                  engkv=fptr(fp, "engkv") + (lfl(S.ENG_ENTRY) & (Ly != fx.Int32(S.ENG_ROWS[0]))).select(
                                      fx.Int64(ES.T * ES.EN * 2), fx.Int64(0)), enggw=ltab(fp, Ly, "enggw")(), eng=lfl(128),
                                  engp=plog(PM.engp), engflag=engfl, engtag=engtg, **engtp(c["recv"], rank),
                                  psplit=1, pson=lfl_off(128), psoff=lfl(128)), TR)
        return
    if fx.const_expr(part == 3):   # (kvh) the kv CTAs' helper waves 8..15: this layer's kv rows (stage_kv's work)
        th_ = hx.opaque_v(fx.thread_idx.x)
        AS.stage_kv_h(cwith(c, t=th_ - 256, **v3a), hx.wave_s() - 8, th_ % 32, E["HWOFF"], Ly - L0 + 1)
        return
    RPC = Lx["RPC"]
    DCT = ((TR + RPC - 1) // RPC) * CL       # the D CTAs (row x key segment)
    if fx.const_expr(part != 0):   # (16-wave CTA) part 1: the routed down, every wave; part 2: its push .. the layer's end
        mfl = plog(DNF) + i64(par) * PM.dstr
        shc, rr_, ss_ = MS.rslot(b)
        cdn = dict(t=t, b=b, w=w, l=l, sm=sm + FLO, rank=rank, recv=c["recv"], row=fx.min(rr_, fx.Int32(TR - 1)), mflag=mfl,
                   mtag=hx.epoch32(tep, Ly, 14), shact=mfl + i64(PM.shact), ids_lds=moe_ids == "ids",
                   ids=fptr(fp, moe_ids), ktop=RTOPK, w2=ltab(fp, Ly, "mw2")(), s2=ltab(fp, Ly, "ms2")(),
                   mid8=fptr(fp, "mid8"), midc=fptr(fp, "midc"), NP=TR * RTOPK, topk=RTOPK, h16=1, midl=SP.midlean, dnpdw=E["P"].dnpd_wide, dnl=E["P"].dnloop, shaop=E["P"].shaop, **(dict(dbg=fptr(fp, "aRout") + i64(3276800)) if MS.RDIAG else {}))
        if fx.const_expr(moe_ids == "ids" and MS.udir_ok(TR, TR * RTOPK)):
            cdn = dict(cdn, udir=1, rne=RNE)
            if fx.const_expr(PM.mcnt != 0 and not DRS):   # (cN midcnt) the MID arrival counters (wide steps, the target layers)
                cdn = dict(cdn, mcnt=plog(PM.mcnt) + i64(Ly) * PM.mcstr, mep=tep + 1, shc0=PM.mcstr // 8 - 8)
                if fx.const_expr(SP.shcnt):   # (width plan: target, TR > 16, udir, mcnt) (cN shcnt) the sgspread producers release the shared act per token group: the shared wave waits that counter
                    cdn = dict(cdn, shcnt=1)
                if fx.const_expr(wg_stripe_E(E, TR, DRS)):   # (cN stripe; band-mid: wg_stripe, TR >= stripe_min) runtime: the layer table's bit (YF_STRIPESW=0 clears it) picks the striped routed UG group -> CTA map (both maps are in the ELF)
                    cdn = dict(cdn, stripe=lfl(STRIPESW_BIT))
            if fx.const_expr(SP.dmid):   # (width plan: draft, udir, mcnt) (cN dmid) the draft layers too: the same counters (layer slot Ly), the producers' release / the consumers' wait / mid_ll's one-shot read ride the runtime bit dm (DMIDSW, lflags 1 << 52)
                cdn = dict(cdn, mcnt=plog(PM.mcnt) + i64(Ly) * PM.mcstr, mep=tep + 1, dm=lfl(DMIDSW_BIT))
            _cdn_check(cdn, TR, DRS, RTOPK, PM.mcnt != 0, wg_stripe_E(E, TR, DRS))   # (cN, after dmid 12-07) the target's cdn must carry stripe / shcnt where the main waves' crr does: build-time assertion
        if fx.const_expr(SP.dycnt and "udir" in cdn):   # (cN c1s1 S1, YF_DYCNT) the union down's DY arrival counters: the layer's MID-counter slot + DYC_OFF, this segment's epoch (target and draft)
            assert PM.mcnt != 0 and MS.dyc_slot_ok(PM.mcstr), ("dycnt: the DY counters need the MID-counter slot", TR, PM.mcnt, PM.mcstr)
            cdn = dict(cdn, dyc=plog(PM.mcnt) + i64(Ly) * PM.mcstr + i64(MS.DYC_OFF), dyep=tep + 1, dycm=E["P"].dycnt)
        if fx.const_expr(SP.midlane and "udir" in cdn):   # (cN c1s1 S1b, YF_MIDLANE) the MID rows: one counter wait a staging + LDS broadcast, then one read (1) / the one-lane fallback poll (2)
            cdn = dict(cdn, midlane=E["P"].midlane)
        if fx.const_expr(SP.dnt):   # (down-chain dnt, width plan dnt_min: target, dnu) the routed union down's weights by TDM through the UG rings
            cdn = dict(cdn, dnt=1)
        if fx.const_expr(part == 1):
            if fx.const_expr("udir" in cdn):
                if ((b < MS.SC0) | (b >= MS.SC0 + MS.NSC)) & (hx.wave_s() >= 8):   # (udir) the helpers: the UG's second round
                    cdn_h = dict(cdn, w13=ltab(fp, Ly, "mw13")(), s13=ltab(fp, Ly, "ms13")(), x8=fptr(fp, "fx8"), xs=fptr(fp, "fxs"))
                    if fx.const_expr(SP.uet):   # (uet) the helpers' streaming find (they run beside the table's build)
                        if fx.const_expr(E["P"].uet_lfl):   # (uet_lfl: the same-ELF A/B form; default the table path only)
                            if lfl(UETSW_BIT):
                                MS.ug_union_help(dict(cdn_h, uet=1), rr_ * MS.NRC + ss_, TR)
                            else:
                                MS.ug_union_help(cdn_h, rr_ * MS.NRC + ss_, TR)
                        else:
                            if fx.const_expr(SP.ugq):   # (cN C1 ugq) the helper quads take slots 2 / 3 of the striped prefix (the main quads 0 / 1, the queue past 4 x 240)
                                MS.ug_union_help(dict(cdn_h, uet=1, ugq=1), rr_ * MS.NRC + ss_, TR)
                            else:
                                MS.ug_union_help(dict(cdn_h, uet=1), rr_ * MS.NRC + ss_, TR)
                    else:
                        MS.ug_union_help(cdn_h, rr_ * MS.NRC + ss_, TR)
            if fx.const_expr(MS.dnu_on(TR, RTOPK) and _dnu_wide(E, TR, DRS) and "udir" in cdn):   # (c16) the routed down by union entry (moe.dn_union): main waves the routed units, helpers the rows' shared down
                if lfl(DNUDSW_BIT if DRS else DNUSW_BIT):   # (cN dnusw / dnudraft) runtime: the layer table's bit (YF_DNUSW=0 / YF_DNUDSW=0 clears it): off = the per-row dn_row below; the code of BOTH is in the ELF
                    if (b < MS.SC0) | (b >= MS.SC0 + MS.NSC):
                        if hx.wave_s() < 8:
                            if fx.const_expr("dyc" in cdn):   # (cN c1s1 S1) wave 0 alone fills and reads the main waves' histogram: zeroed here, in its own LDS order
                                if hx.wave_s() == 0:
                                    MS.dyc_zero(cdn, MS.DYC_L)
                            if fx.const_expr(SP.dnq and E["P"].dnq_lfl):   # (dn-queue C's same-ELF A/B form) both placements compiled, lflags 21 (YF_DNQSW) picks
                                if lfl(DNQSW_BIT):
                                    cdq = dict(cdn, dy=fptr(fp, "mout"), lazy=SP.lazy, dnq=plog(PM.rcnt) + i64(Ly) * RCSTR + i64(MS.DNQ_OFF), **({"dnqchk": 1} if SP.dnq_chk else {}), **({"dnqmf": 1} if SP.dnq_mf else {}))
                                    if fx.const_expr(SP.uet):   # (uet) the UG's table: read only
                                        if fx.const_expr(E["P"].uet_lfl):   # (uet_lfl: the same-ELF A/B form; default the table path only)
                                            if lfl(UETSW_BIT):
                                                MS.dn_union_q(dict(cdq, uet=1, **({"uetchk": 1} if E["P"].uet_chk else {})), TR)
                                            else:
                                                MS.dn_union_q(cdq, TR)
                                        else:
                                            MS.dn_union_q(dict(cdq, uet=1, **({"uetchk": 1} if E["P"].uet_chk else {})), TR)
                                    else:
                                        MS.dn_union_q(cdq, TR)
                                else:
                                    cdu = dict(cdn, dy=fptr(fp, "mout"), lazy=SP.lazy)
                                    if fx.const_expr(SP.uet):   # (uet) the UG's table: read only
                                        if fx.const_expr(E["P"].uet_lfl):   # (uet_lfl: the same-ELF A/B form; default the table path only)
                                            if lfl(UETSW_BIT):
                                                MS.dn_union(dict(cdu, uet=1, **({"uetchk": 1} if E["P"].uet_chk else {})), rr_ * MS.NRC + ss_, TR)
                                            else:
                                                MS.dn_union(cdu, rr_ * MS.NRC + ss_, TR)
                                        else:
                                            MS.dn_union(dict(cdu, uet=1, **({"uetchk": 1} if E["P"].uet_chk else {})), rr_ * MS.NRC + ss_, TR)
                                    else:
                                        MS.dn_union(cdu, rr_ * MS.NRC + ss_, TR)
                            elif fx.const_expr(SP.dnq):   # (dn-queue C, width plan dnq_min) the routed units from the layer's queue word (rcnt's layer slot + DNQ_OFF), in arrival order
                                cdq = dict(cdn, dy=fptr(fp, "mout"), lazy=SP.lazy, dnq=plog(PM.rcnt) + i64(Ly) * RCSTR + i64(MS.DNQ_OFF), **({"dnqchk": 1} if SP.dnq_chk else {}), **({"dnqmf": 1} if SP.dnq_mf else {}))
                                if fx.const_expr(SP.uet):   # (uet) the UG's table: read only
                                    if fx.const_expr(E["P"].uet_lfl):   # (uet_lfl: the same-ELF A/B form; default the table path only)
                                        if lfl(UETSW_BIT):
                                            MS.dn_union_q(dict(cdq, uet=1, **({"uetchk": 1} if E["P"].uet_chk else {})), TR)
                                        else:
                                            MS.dn_union_q(cdq, TR)
                                    else:
                                        MS.dn_union_q(dict(cdq, uet=1, **({"uetchk": 1} if E["P"].uet_chk else {})), TR)
                                else:
                                    MS.dn_union_q(cdq, TR)
                            else:
                                cdu = dict(cdn, dy=fptr(fp, "mout"), lazy=SP.lazy)
                                if fx.const_expr(SP.uet):   # (uet) the UG's table: read only
                                    if fx.const_expr(E["P"].uet_lfl):   # (uet_lfl: the same-ELF A/B form; default the table path only)
                                        if lfl(UETSW_BIT):
                                            MS.dn_union(dict(cdu, uet=1, **({"uetchk": 1} if E["P"].uet_chk else {})), rr_ * MS.NRC + ss_, TR)
                                        else:
                                            MS.dn_union(cdu, rr_ * MS.NRC + ss_, TR)
                                    else:
                                        MS.dn_union(dict(cdu, uet=1, **({"uetchk": 1} if E["P"].uet_chk else {})), rr_ * MS.NRC + ss_, TR)
                                else:
                                    MS.dn_union(cdu, rr_ * MS.NRC + ss_, TR)
                        else:
                            MS.dn_union_shared(cdn, rr_, TR)
                            if fx.const_expr(SP.dn16 and "dyc" in cdn):   # (cN c1s1 S1) the team's wave 8 alone fills the team's histogram (dn_union_qh may not run: lflags 21)
                                if hx.wave_s() == 8:
                                    MS.dyc_zero(cdn, MS.DYC_H)
                            if fx.const_expr(SP.dn16):   # (down-chain dn16, width plan dn16: dnq + uet) past the shared down the helpers take routed units from the same queue
                                assert SP.uet and not E["P"].uet_lfl, "dn16: the helpers read the UG's entry table (uet, table path only); dn_union_q's own table would sit over their barrier words"
                                cdqh = dict(cdn, dy=fptr(fp, "mout"), lazy=SP.lazy, dnq=plog(PM.rcnt) + i64(Ly) * RCSTR + i64(MS.DNQ_OFF), uet=1, **({"dnqmf": 1} if SP.dnq_mf else {}))
                                if fx.const_expr(E["P"].dnq_lfl):   # (dnq's same-ELF A/B form: only where the main waves run the queue)
                                    if lfl(DNQSW_BIT):
                                        MS.dn_union_qh(cdqh, TR)
                                else:
                                    MS.dn_union_qh(cdqh, TR)
                        if fx.const_expr("dyc" in cdn):   # (cN c1s1 S1) every wave's DY stores acknowledged before the barrier wave 0's counts follow
                            hx.wait_storecnt0()
                        hx.bar_all(hx.epoch32(tep, Ly, 1) if E["P"].barstamp else None)   # (cN barstamp, diagnostic: every wave's epoch / layer before and after)
                        if fx.const_expr("dyc" in cdn):   # (cN c1s1 S1) wave 0: the CTA's tile-picks (+ the dn16 team's) onto the consumers' DY counters
                            if ((b < MS.SC0) | (b >= MS.SC0 + MS.NSC)) & (hx.wave_s() == 0):
                                MS.dyc_flush(cdn, SP.dn16)
                        if fx.const_expr(SP.cb1r and E["P"].cb1r_lfl):   # (dn-queue A's same-ELF A/B form) lflags 20 (YF_CB1RSW) picks; cleared = part 2's per-pass combine
                            if lfl(CB1RSW_BIT):
                                MS.dn_combine_push1(dict(cdn, dy=fptr(fp, "mout"), rr=rr_), ss_, par * 2 + 1, hx.epoch32(tep, Ly, 0), TR)
                        elif fx.const_expr(SP.cb1r):   # (dn-queue A, width plan cb1r_min) every pass's combine + push in one round of the 16 waves (ends at the drain + bar_all); part 2 keeps push_done only
                            MS.dn_combine_push1(dict(cdn, dy=fptr(fp, "mout"), rr=rr_), ss_, par * 2 + 1, hx.epoch32(tep, Ly, 0), TR)
                else:
                    DLM = MS.dn_loop_mode(TR, E["P"].dnloop)
                    if fx.const_expr(DLM in (0, 3)):   # (3: unrolled, compact DRED layout: the control of the loop modes)
                        for p_ in range_constexpr(MS.dn_passes(TR)):   # (c2) a CTA's down covers rows rr_, rr_ + 6, ..: pass p_
                            rowp = rr_ if p_ == 0 else rr_ + MS.RPG * p_
                            if ((b < MS.SC0) | (b >= MS.SC0 + MS.NSC)) & (rowp < TR):
                                MS.dn_row(MS.dn_pass_c(cdn, p_, TR) if p_ == 0 else dict(MS.dn_pass_c(cdn, p_, TR), row=fx.min(rowp, fx.Int32(TR - 1))), ss_)
                    elif fx.const_expr(DLM == 1):   # (c16 proto A) every pass a runtime loop iteration (one copy of the pass's code)
                        for p_ in range(MS.dn_passes(TR)):
                            rowp = rr_ + MS.RPG * p_
                            if ((b < MS.SC0) | (b >= MS.SC0 + MS.NSC)) & (rowp < TR):
                                MS.dn_row(dict(MS.dn_pass_c(cdn, p_, TR), row=fx.min(rowp, fx.Int32(TR - 1))), ss_)
                    else:   # (c16 proto B) pairs of passes: an outer runtime loop, two unrolled inside
                        for q_ in range((MS.dn_passes(TR) + 1) // 2):
                            for j_ in range_constexpr(2):
                                p_ = 2 * q_ + j_
                                rowp = rr_ + MS.RPG * p_
                                if ((b < MS.SC0) | (b >= MS.SC0 + MS.NSC)) & (rowp < TR):
                                    MS.dn_row(dict(MS.dn_pass_c(cdn, p_, TR), row=fx.min(rowp, fx.Int32(TR - 1))), ss_)
                return
            DLM = MS.dn_loop_mode(TR, E["P"].dnloop)
            if fx.const_expr(DLM in (0, 3)):   # (3: unrolled, compact DRED layout: the control of the loop modes)
                for p_ in range_constexpr(MS.dn_passes(TR)):   # (c2) a CTA's down covers rows rr_, rr_ + 6, ..: pass p_
                    rowp = rr_ if p_ == 0 else rr_ + MS.RPG * p_
                    if ((b < MS.SC0) | (b >= MS.SC0 + MS.NSC)) & (rowp < TR):
                        MS.dn_row(MS.dn_pass_c(cdn, p_, TR) if p_ == 0 else dict(MS.dn_pass_c(cdn, p_, TR), row=fx.min(rowp, fx.Int32(TR - 1))), ss_)
            elif fx.const_expr(DLM == 1):   # (c16 proto A) every pass a runtime loop iteration (one copy of the pass's code)
                for p_ in range(MS.dn_passes(TR)):
                    rowp = rr_ + MS.RPG * p_
                    if ((b < MS.SC0) | (b >= MS.SC0 + MS.NSC)) & (rowp < TR):
                        MS.dn_row(dict(MS.dn_pass_c(cdn, p_, TR), row=fx.min(rowp, fx.Int32(TR - 1))), ss_)
            else:   # (c16 proto B) pairs of passes: an outer runtime loop, two unrolled inside
                for q_ in range((MS.dn_passes(TR) + 1) // 2):
                    for j_ in range_constexpr(2):
                        p_ = 2 * q_ + j_
                        rowp = rr_ + MS.RPG * p_
                        if ((b < MS.SC0) | (b >= MS.SC0 + MS.NSC)) & (rowp < TR):
                            MS.dn_row(dict(MS.dn_pass_c(cdn, p_, TR), row=fx.min(rowp, fx.Int32(TR - 1))), ss_)
            return
        DLM2 = MS.dn_loop_mode(TR, E["P"].dnloop)
        if fx.const_expr(MS.dnu_on(TR, RTOPK) and _dnu_wide(E, TR, DRS) and "udir" in cdn):   # (c16) union down: per pass, the row's packed partial from the DY words (dn_combine), then push_row
            if lfl(DNUDSW_BIT if DRS else DNUSW_BIT):   # (cN dnusw / dnudraft) runtime switch, see part 1: both paths in the ELF
                if fx.const_expr(SP.cb1r and E["P"].cb1r_lfl):   # (dn-queue A's same-ELF A/B form) lflags 20 cleared: this per-pass combine + push (part 1 skipped dn_combine_push1)
                    if lfl_off(CB1RSW_BIT):
                            NPSU_ = MS.dn_passes(TR)   # (cN dnu) a one-deep pipeline over the passes: the next pass's DY peeks are issued before this pass's sum / pack / push (no value that grows with the rows stays live: two passes' 6 peeks)
                            cdy_ = dict(cdn, dy=fptr(fp, "mout"), **({"cblds": 1} if SP.cblds else {}))   # (band-wide W6a) the per-pass barrier LDS-only
                            if fx.const_expr("dyc" in cdy_):   # (cN c1s1 S1) the CTA's DY counter (one lane, LDS broadcast) before the first peek
                                cdy_ = dict(cdy_, dycok=MS.dyc_wait(cdy_, rr_, ss_, TR, (b < MS.SC0) | (b >= MS.SC0 + MS.NSC), False))
                            nxt_ = MS.dn_combine_peek(MS.dnu_pass_c(cdy_, 0, rr_, TR), ss_)
                            for p_ in range_constexpr(NPSU_):
                                cur_ = nxt_
                                if fx.const_expr(p_ + 1 < NPSU_):
                                    nxt_ = MS.dn_combine_peek(MS.dnu_pass_c(cdy_, p_ + 1, rr_ + MS.RPG * (p_ + 1), TR), ss_)
                                rowp = rr_ + MS.RPG * p_
                                if ((b < MS.SC0) | (b >= MS.SC0 + MS.NSC)) & (rowp < TR):
                                    cp_ = MS.dnu_pass_c(cdy_, p_, rowp, TR)
                                    MS.dn_combine_sum(cp_, ss_, cur_[0], cur_[1])
                                    MS.push_row(cp_, ss_, par * 2 + 1, hx.epoch32(tep, Ly, 0))
                elif fx.const_expr(not SP.cb1r):   # (dn-queue A) with cb1r part 1 did every pass's combine + push (dn_combine_push1)
                    NPSU_ = MS.dn_passes(TR)   # (cN dnu) a one-deep pipeline over the passes: the next pass's DY peeks are issued before this pass's sum / pack / push (no value that grows with the rows stays live: two passes' 6 peeks)
                    cdy_ = dict(cdn, dy=fptr(fp, "mout"), **({"cblds": 1} if SP.cblds else {}))   # (band-wide W6a) the per-pass barrier LDS-only
                    if fx.const_expr("dyc" in cdy_):   # (cN c1s1 S1) the CTA's DY counter (one lane, LDS broadcast) before the first peek
                        cdy_ = dict(cdy_, dycok=MS.dyc_wait(cdy_, rr_, ss_, TR, (b < MS.SC0) | (b >= MS.SC0 + MS.NSC), False))
                    nxt_ = MS.dn_combine_peek(MS.dnu_pass_c(cdy_, 0, rr_, TR), ss_)
                    for p_ in range_constexpr(NPSU_):
                        cur_ = nxt_
                        if fx.const_expr(p_ + 1 < NPSU_):
                            nxt_ = MS.dn_combine_peek(MS.dnu_pass_c(cdy_, p_ + 1, rr_ + MS.RPG * (p_ + 1), TR), ss_)
                        rowp = rr_ + MS.RPG * p_
                        if ((b < MS.SC0) | (b >= MS.SC0 + MS.NSC)) & (rowp < TR):
                            cp_ = MS.dnu_pass_c(cdy_, p_, rowp, TR)
                            MS.dn_combine_sum(cp_, ss_, cur_[0], cur_[1])
                            MS.push_row(cp_, ss_, par * 2 + 1, hx.epoch32(tep, Ly, 0))
            else:
                if fx.const_expr(DLM2 in (0, 3)):
                    for p_ in range_constexpr(MS.dn_passes(TR)):   # (c2) the passes' 128-col partials to the ranks' regions [r][s]
                        rowp = rr_ if p_ == 0 else rr_ + MS.RPG * p_
                        if ((b < MS.SC0) | (b >= MS.SC0 + MS.NSC)) & (rowp < TR):
                            MS.push_row(MS.dn_pass_c(cdn, p_, TR) if p_ == 0 else dict(MS.dn_pass_c(cdn, p_, TR), row=fx.min(rowp, fx.Int32(TR - 1))), ss_, par * 2 + 1, hx.epoch32(tep, Ly, 0))   # (S3 epz)
                else:   # (c16 proto A / B) the push passes as a runtime loop (B: pairs unrolled inside)
                    for p_ in range(MS.dn_passes(TR)):
                        rowp = rr_ + MS.RPG * p_
                        if ((b < MS.SC0) | (b >= MS.SC0 + MS.NSC)) & (rowp < TR):
                            MS.push_row(dict(MS.dn_pass_c(cdn, p_, TR), row=fx.min(rowp, fx.Int32(TR - 1))), ss_, par * 2 + 1, hx.epoch32(tep, Ly, 0))
        elif fx.const_expr(DLM2 in (0, 3)):
            for p_ in range_constexpr(MS.dn_passes(TR)):   # (c2) the passes' 128-col partials to the ranks' regions [r][s]
                rowp = rr_ if p_ == 0 else rr_ + MS.RPG * p_
                if ((b < MS.SC0) | (b >= MS.SC0 + MS.NSC)) & (rowp < TR):
                    MS.push_row(MS.dn_pass_c(cdn, p_, TR) if p_ == 0 else dict(MS.dn_pass_c(cdn, p_, TR), row=fx.min(rowp, fx.Int32(TR - 1))), ss_, par * 2 + 1, hx.epoch32(tep, Ly, 0))   # (S3 epz)
        else:   # (c16 proto A / B) the push passes as a runtime loop (B: pairs unrolled inside)
            for p_ in range(MS.dn_passes(TR)):
                rowp = rr_ + MS.RPG * p_
                if ((b < MS.SC0) | (b >= MS.SC0 + MS.NSC)) & (rowp < TR):
                    MS.push_row(dict(MS.dn_pass_c(cdn, p_, TR), row=fx.min(rowp, fx.Int32(TR - 1))), ss_, par * 2 + 1, hx.epoch32(tep, Ly, 0))
        if fx.const_expr(PM.rcnt != 0 and not DRS):   # (cN rflag) this CTA's pushes are done: drain, count (local, epoch-tagged), and the slice's 6th CTA sends one arrival flag to every rank
            if (b < MS.SC0) | (b >= MS.SC0 + MS.NSC):
                MS.push_done(dict(cdn, rcnt=plog(PM.rcnt) + i64(Ly) * RCSTR, mep=tep + 1), ss_, par * 2 + 1, hx.epoch32(tep, Ly, 0))
        if fx.const_expr(SP.drflag):   # (width plan: draft, rcnt, TRD > 8) (borrow drflag) the draft layers (TRD > 8: push_row's wide words), runtime: the draft row's lflags bit 49 (YF_DRFLAG=0 clears it); the counters' layer slot Ly (NL ..) is in the fixed region (LAYER_SLOTS)
            if lfl(DRFLAG_BIT) & ((b < MS.SC0) | (b >= MS.SC0 + MS.NSC)):
                MS.push_done(dict(cdn, rcnt=plog(PM.rcnt) + i64(Ly) * RCSTR, mep=tep + 1), ss_, par * 2 + 1, hx.epoch32(tep, Ly, 0))
        # (tpov2) while the peers' rows are in flight: the FFN mix's Sinkhorn count, then the attention post's TP-independent
        # loads (R, pre, post, comb) issued; the post past the poll starts from them (was: all after the sum)
        tq5 = hx.opaque_v(fx.thread_idx.x)
        if b < FS.NOWN:
            if tq5 == 0:
                hx.wait_count(lc + i64(LY.SINK_DONE), PASSES(TR), 15)   # (one count a Sinkhorn pass)
            hx.bar_lds()   # (nsw5) t0's count ends with acquire_se; no storecnt drain here (push_row's puts' acknowledgements)
        pld5 = FS.post_loads(dict(t=tq5, b=b, R=fptr(fp, "Rout"), pre=fptr(fp, "npre"), post=fptr(fp, "npost"),
                                  comb=fptr(fp, "ncomb")), TR)
        STREAM_POST = TR * 32 <= 256   # (streaming) recv_owner_s: lane t is the (row t // 32, column t % 32) item, 256 lanes: up to 8 rows; wider steps keep recv_owner's rounds
        xs_ = fx.Float32(0.0)
        if b < FS.NOWN:   # (J) the owner's 32 cols of y2 from the 4 ranks' row partials
            if Ly + 1 < LEND:   # (afpf) TP2 in flight: the next layer's FFN mix weights of this owner's cols -> L2
                pf_rows(ltab(fp, Ly + 1, "fnh")() + i64((b // 2) * 128), D.HID * 2, FS.NMIX * 4, 128, t)
                pf_rows(ltab(fp, Ly + 1, "fnl")() + i64((b // 2) * 128), D.HID * 2, FS.NMIX * 4, 128, t)
            if fx.const_expr(STREAM_POST):   # (streaming, TP8 7b8673d23) one lane a (row, column): the post's y2 comes straight from the polling lanes' registers
                xs_ = MS.recv_owner_s(dict(t=t, b=b, rank=rank, recv=c["recv"]), par * 2 + 1, hx.epoch32(tep, Ly, 0), TR)
            elif fx.const_expr(PM.rcnt != 0 and DRS):   # (borrow drflag) the draft layers: both forms in the ELF, the draft row's bit 49 picks (the same as push_done's above: every rank reads the same table)
                if lfl(DRFLAG_BIT):
                    MS.recv_owner(dict(t=t, b=b, rank=rank, recv=c["recv"], **({"rxl": 1} if SP.rxlane else {}), **({"apr": 1} if SP.aprime else {"apr_off": 1}), **({"aprd": 1} if E["P"].aprdiag else {}), ytgt=fptr(fp, "y2"), ylds=sm + FLO + _y2lf(E, TR, DRS), rflag=1, **(dict(dbg=fptr(fp, "aRout") + i64(3276800)) if MS.RDIAG else {})), par * 2 + 1, hx.epoch32(tep, Ly, 0), TR)
                else:
                    MS.recv_owner(dict(t=t, b=b, rank=rank, recv=c["recv"], **({"rxl": 1} if SP.rxlane else {}), **({"apr": 1} if SP.aprime else {"apr_off": 1}), **({"aprd": 1} if E["P"].aprdiag else {}), ytgt=fptr(fp, "y2"), ylds=sm + FLO + _y2lf(E, TR, DRS), **(dict(dbg=fptr(fp, "aRout") + i64(3276800)) if MS.RDIAG else {})), par * 2 + 1, hx.epoch32(tep, Ly, 0), TR)
            else:   # (c16) a step of more than 8 rows has more (row, column) items than 256 lanes: recv_owner's rounds, y2 through LDS
                MS.recv_owner(dict(t=t, b=b, rank=rank, recv=c["recv"], **({"rxl": 1} if SP.rxlane else {}), **({"apr": 1} if SP.aprime else {"apr_off": 1}), **({"aprd": 1} if E["P"].aprdiag else {}), ytgt=fptr(fp, "y2"), ylds=sm + FLO + _y2lf(E, TR, DRS), **({"rflag": 1} if (PM.rcnt != 0 and not DRS) else {}), **(dict(dbg=fptr(fp, "aRout") + i64(3276800)) if MS.RDIAG else {})), par * 2 + 1, hx.epoch32(tep, Ly, 0), TR)   # (S3 epz)
        if (not STREAM_POST) or b >= FS.NOWN:
            hx.bar_lds()   # (nsw) LDS only: push_row's puts need no local drain (the next publish drains them)
        if fx.const_expr(_ps_on(E, TR, DRS)):   # (band-wide d2 postsplit) y2 is in LDS: tell the helpers (their odd passes read it)
            if (b < FS.NOWN) & (w == 0):
                FS.ps_put(sm + FLO + FS.PS_TAG(TR), apntg, l)

        # ---- the attention mHC post of layer Ly + 1 in the 160 owners (-> apflag of Ly + 1); the last layer: xh
        if b < FS.NOWN:
            FS.ffn_post_owner(dict(t=tq5, b=b, w=tq5 // 32, l=tq5 % 32, sm=sm + FLO, y=fptr(fp, "y2"), **(dict(xv=xs_) if STREAM_POST else dict(ylds=sm + FLO + _y2lf(E, TR, DRS))),
                                   R=fptr(fp, "Rout"), Rout=fptr(fp, "aRout"), x1g=plog(PM.x1a),
                                   pre=fptr(fp, "npre"), post=fptr(fp, "npost"), comb=fptr(fp, "ncomb"), pld=pld5,
                                   part2=plog(PM.p2a), cnt=lc + i64(S.LCB + ATT_POST), pflag=apnfl, ptag=apntg, **apc_kw(),
                                   anw=ltab(fp, Ly, "anw")(), x8a=c["x8"], xsa=c["xs"],
                                   engkv=fptr(fp, "engkv") + (lfl(S.ENG_ENTRY) & (Ly != fx.Int32(S.ENG_ROWS[0]))).select(
                                       fx.Int64(ES.T * ES.EN * 2), fx.Int64(0)), enggw=ltab(fp, Ly, "enggw")(), eng=lfl(128),
                                   engp=plog(PM.engp), engflag=engfl, engtag=engtg, **engtp(c["recv"], rank),
                                   **_ps_kw(E, TR, DRS, lfl, lfl_off), **_engfp_kw(E)), TR)
            if hx.unlikely(lastL & (b < 16)):   # (c1 code size: the last layer only, off the hot path)
                FS.xh_out(dict(t=tq5, b=b, w=tq5 // 32, l=tq5 % 32, sm=sm + FLO, x1g=plog(PM.x1a), part2=plog(PM.p2a),
                               nw=ltab(fp, Ly, "anw")(), norm_eps=D.RMS_EPS, xh=XHP, pflag=apnfl, ptag=apntg), TR, xhb=(FS.XHB_CHUNK if SP.xhb else 0), xhe=bool(SP.xhe))   # (cN-stk11-draft / xht) the tail's xh_out (either segment): the loads in chunks (xhe: chunk 0 before the part2 phase)
        # the next layer's stage-A weights (wqkv tile) and norm weight -> L2
        if (b < 224) & (Ly + 1 < LEND):
            pf_rows(ltab(fp, Ly + 1, "wqkv")() + i64((b // 2) * 16) * D.HID + i64((b % 2) * 2560), D.HID, 16, 2560, t)
        if b < D.HID * 2 // 128:
            pf_rows(ltab(fp, Ly, "anw")() + i64(b) * 128, 128, 1, 128, t)

        # ---- end: a device handoff only before the head and around the tap layers
        # (tapd) a device handoff only after the last layer: the draft context taps run in the next layer (part 0)
        if lastL:
            handoff(lc + i64(LY.LAYER_END), t, True)
        return


    # ---- A: x from the TP2 owners (apflag), wqkv -> latents (A2 flags)
    keepA = lfl(8 | 128)   # indexer / Engram-next layers: the KV_C handoff (iq / iw partials -> iquant: index-internal, contract 6.4)
    # (fx-v3) the attention input x8 made once: CTAs 224..255 publish it (global + 32 LL flags), A reads it from global
    pub = dict(pubflag=plog(DNF) + i64(par) * PM.dstr + i64(PM.pubf), pubtag=hx.epoch32(tep, Ly, 15))
    # (seam) stage A's x8 comes from the TP2 owners (un-normalized, ffn_post_owner): the publishers run only on the
    # indexer layers, for the normed axn of iw / the compressor GEMM (their pubflag)
    if fx.const_expr(not DRS):   # (c1 code size) no index publishers in the draft launch (lflags 0)
        if hx.unlikely(newA & lfl(8)):
            AS.stage_Apub(cwith(c, x1a=plog(PM.x1a), part2=plog(PM.p2a), anw=ltab(fp, Lp, "anw")(), apflag=apfl, aptag=aptg,
                                axn=fptr(fp, "axn"), norm_eps=D.RMS_EPS, axn_only=True, **pub, **apc_kw()))
    AWS = SP.aws   # (width plan: awsplit, target, TR >= 60) (cN awsplit, diagnostic) the stage-A split stamps of this layer, target TR >= 60 builds with YF_AWSPLIT=1 only
    AWP = hx.aws_addr(Ly, b) if fx.const_expr(AWS) else None
    if fx.const_expr(AWS):
        hx.aws_stamp(AWP, 0)   # slot 0: stage A entry
    stage_A(cwith(c, newA=newA, **(dict(bst=lfl(ABSTSW_BIT), bst_off=lfl_off(ABSTSW_BIT), newA0=(Ly < L0 + 1) if not DRS else (fx.Int32(1) == fx.Int32(0))) if SP.abst else {}), **(dict(mtsa=lfl(MTSASW_BIT), mtsa_off=lfl_off(MTSASW_BIT)) if SP.mts_a else {}), **pub, **v3a, **(dict(aws=AWP) if AWS else {}), apflag=apfl, aptag=aptg, **apc_kw(), attpost=lc + i64(ATT_POST), part2=plog(PM.p2a),
                  x1a=plog(PM.x1a), anw=ltab(fp, Lp, "anw")(), norm_eps=D.RMS_EPS, axn=fptr(fp, "axn")))
    pf_rows(c["wqb"] + i64(b) * (16 * QL), QL, 16, QL, t)
    if fx.const_expr(AS.NJ == 2):   # (TP8: one wq_b N tile a CTA; the second tile's rows are past the plane)
        pf_rows(c["wqb"] + i64(b + CTAS) * (16 * QL), QL, 16, QL, t)
    if fx.const_expr(not DRS):   # (c1 code size) no index chain in the draft launch (lflags 0)
        if hx.unlikely(lfl(8)):   # (index layers) stage_iq's weight tile + its scale row, and the iw CTAs' weights_proj
            # slice -> L2 now, ~8 us before the idx chain reads them (hi's idx.wq_b: its weights in flight before its input)
            pf_rows(ltab(fp, Ly, "iqw")() + i64(b) * (16 * QL), QL, 16, QL, t)
            pf_rows(ltab(fp, Ly, "iqws")() + i64(b // 2) * (QL // 32 * 4), QL // 32 * 4, 1, 256, t)
            if b < IS.IW_SLICES:
                pf_rows(ltab(fp, Ly, "iww")() + i64(b) * (IS.IW_K * 2), D.HID * 2, IS.HEADS, 384, t)
    if fx.const_expr(not DRS):   # (c1 code size) no Engram kv in the draft launch (lflags 0)
        if hx.unlikely(lfl(128)):   # the next layer's Engram kv
            if (ltab(fp, Ly, "lflags")() & fx.Int64(S.ENG_ENTRY)) == fx.Int64(0):
                # (engq-in-CTA) the kv quantizes its A rows from the bf16 embeddings itself: no stage_engq, no ATTN_A handoff
                ES.stage_engkv(cwith(c, engemb=ltab(fp, Ly, "engemb")(), engw=ltab(fp, Ly, "engw")(),
                                     engws=ltab(fp, Ly, "engws")(), engkv=fptr(fp, "engkv"), **engtp(c["recv"])))
            # (engentry) the entry ran this row's kv: slot s of engkv (s: the row's place in ENG_ROWS), read in place by the
            # row's gate (ffn_post_owner's engkv) -- no copy of slot 1 to slot 0 and no KV_C handoff for it

    # ---- kv, C (on A2 flags) -> kvflag / cflag
    preC = AS.stage_C_pre(cwith(c, **v3a))   # (C's weights / RoPE in flight during the kv CTAs' kv rows too)
    if fx.const_expr(DRS):   # (kvh) target: the kv rows run on the kv CTAs' helper waves (layer_part part 3)
        stage_kv(cwith(c, **v3a))
    stage_C(cwith(c, **v3a, preC=preC, **(dict(mts=lfl(MTSSW_BIT), mts_off=lfl_off(MTSSW_BIT)) if SP.mts_c else {})))   # (borrow mts: MT 4..6 runtime switch)
    if fx.const_expr(AWS):
        hx.aws_stamp(AWP, 3)   # slot 3: stage C done (the CTA's thread 0)

    # ---- indexer layers: iq / iw / compressor GEMM, iquant / compressor rows, scorer + selection
    if fx.const_expr(not DRS):   # (c1 code size) the draft rows' lflags are 0: no index chain / KV_C handoff in the draft launch
        isidx = lfl(8)
        # (c2) the TP payload [TR][20] f32 at LDS 0 is 80 TR B: past 512 B for TR > 6, so the index chain's stages (their LDS from
        # the stage base on: iq / iw / the compressor GEMM / iquant / the compressor rows / the scorer / the selection) start
        # at sm + PAYX; PAYX = 0 (the same IR, cxi is c, smx is sm) for TR <= 6
        PAYX = PAYB(TR) - 512
        cxi = cwith(c, sm=sm + PAYX) if PAYX else c
        smx = (sm + PAYX) if PAYX else sm
        # (idx-dedup rank split, compile time) the scorer / selection rows of this rank: rows RS0 .. RS0 + TRI of the step's
        # (index_plan.rs_rows: whole requests); the other ranks' picks arrive as LL words (topk.ixr_recv). Off: RS0 0, TRI TR
        # (grpmr: several requests' rows -> grouped scoring by request; mfrx: REINDEX rows too long for select_ma -> select_mf rx)
        RS, RS0, TRI, GRPMR, MFRX, MFP2U, MFMAS = _idx_gates(E, TR, rank)
        RSW0, RSWN = RS0, TRI   # (DIAGNOSTIC xonly) the receive window stays the split's; the computation covers every row
        if E.get("idxx", False) and RS:
            RS0, TRI = 0, TR
        IXFP4 = E["ifp4"]   # (python bool: E itself is never read inside the traced index branch)
        # (cold) the index chain and the Engram stages: unlikely, so block placement moves them past the layer loop's
        # hot path (the plain layers' C runs straight into D instead of jumping over ~8.7K instructions)
        if hx.unlikely(isidx):
            pci = hx.getpc()   # the index chain's entry PC (its code -> L2 from every layer's MoE: see below)
            if (b == 0) & (t == 0):
                hx.gstore(fptr(fp, "cyc") + i64(CODE_END_OFF + 24), pci)
            # (contract 6.4) iq reads A2's q blocks + ss (the 40 q-block flags), iw / the compressor GEMM read axn (the 32
            # publishers' flags; layer 0: the entry front's, before the loop): LL waits, not the ATTN_A handoff
            lfl0 = ltab(fp, Ly, "lflags")()
            if (lfl0 & fx.Int64(2)) != fx.Int64(0):   # (the compressor GEMM's weight tile -> L2 over the flag waits)
                CS.cgemm_prefetch(dict(t=t, b=b, cwkv=ltab(fp, Ly, "cwkv")()), (lfl0 & fx.Int64(4)) != fx.Int64(0))
            ll_w = hx.opaque_v(fx.thread_idx.x) // 32
            ll_l = hx.opaque_v(fx.thread_idx.x) % 32
            if fx.const_expr(SP.tp8p & 32):   # (tp8port acd) the q blocks' 256 B regions' tags (no q-block flags are put)
                hx.wait_tags_r(c["qr8"] + i64(AS.A2_BASE), *AS.a2_wait_args(), a2tg, ll_w, ll_l, 8)
            if fx.const_expr(not (SP.tp8p & 32)):
                hx.wait_flags(a2fl, AS.QL // 32, a2tg, ll_w, ll_l, 8)
            if newA:
                hx.wait_flags(pub["pubflag"], 32, pub["pubtag"], ll_w, ll_l, 9)
            hx.bar()
            iqmkw = dict(iqm=lfl(IQMSW_BIT), iqm_off=lfl_off(IQMSW_BIT)) if SP.iqmts else {}   # (cN iqmts) MT 4..6 builds only read it
            ci = cwith(cxi, iqw=ltab(fp, Ly, "iqw")(), iqws=ltab(fp, Ly, "iqws")(), iww=ltab(fp, Ly, "iww")(),
                       iq=fptr(fp, "iq"), iwp=fptr(fp, "iwp"), axn=fptr(fp, "axn"), **iqmkw)
            # (P2) a REINDEX layer: waves 6 / 7 (idle through iq / iw) put the scorer's first page batch in LDS now
            if fx.const_expr(TR <= 32 and not RS):   # (c8+) rx_prefill keeps a row a lane (TR <= 32): past it the scorer builds its first batch itself (no rxpre; nor under the rank split: its tasks are the rank's rows')
              if ((ltab(fp, Ly, "lflags")() & fx.Int64(64)) != fx.Int64(0)) & (w >= 6):
                SC.rx_prefill(cwith(cxi, ibound=ltab(fp, Ly, "ibound")(), ibat=ltab(fp, Ly, "ibat")(), icand=ltab(fp, Ly, "icand")(),
                                    btab=ltab(fp, Ly, "btab")(), bstride=fx.Int32(ltab(fp, Ly, "bstride")()),
                                    irpp=fx.Int32(ltab(fp, Ly, "irpp")())))
            IS.stage_iq(ci)
            IS.stage_iw(ci)
            lfl1 = ltab(fp, Ly, "lflags")()
            hascomp = (lfl1 & fx.Int64(2)) != fx.Int64(0)
            r1 = (lfl1 & fx.Int64(4)) != fx.Int64(0)
            if hascomp:
                if fx.const_expr(Lx["MT"] == 1):   # (cgk) c1: the K slice over waves 4..7, the 4 partials summed in K order in LDS
                    CS.stage_cgemm_split(cwith(cxi, cwkv=ltab(fp, Ly, "cwkv")(), axn=fptr(fp, "axn"), cpart=fptr(fp, "cpart")), r1,
                                         hx.epoch32(tep, Ly, 6))
                else:
                    CS.stage_cgemm(cwith(cxi, cwkv=ltab(fp, Ly, "cwkv")(), axn=fptr(fp, "axn"), cpart=fptr(fp, "cpart"), **iqmkw), r1)
                if fx.const_expr(Lx["MT"] == 1):   # (c1) the GEMM's wave counts itself (KV_CG): only the compressor rows wait
                    if w == CS.CG_WAVE:
                        hx.wait_storecnt0()
                        if l == 0:
                            hx.atomic_add(lc + i64(LY.KV_CG), 1)
        # (R4) indexer layers: iq / iw / the compressor GEMM's partials are counted (KV_C), waited for only by their readers
        # (the iquant CTAs, the compressor rows' CTAs); the Engram-next layers keep the KV_C handoff for the engkv their A
        # stage writes (stage_engkv) -- except the engentry rows: their kv is the entry's slot s, written before the
        # TARGET_FRONT handoff, read in place, and their A stage writes no engkv
        IQW = IS.iq_waves(Lx["MT"])       # iquant's waves a CTA (6 at c1: waves 6 / 7 prefill the REINDEX scorer's pages)
        NIQC = (TR * IS.HEADS + IQW - 1) // IQW   # the iquant CTAs (a (token, head) row a wave)
        NIQC = min(NIQC, CTAS)   # (yf_iqfix) TR > 64: the iquant CTAs do several rounds; the IQ_DONE target is the CTA count (was TR x 4 = 264 at TR 66 > 256: never reached)
        IQ_LCNT = 504                     # (c1 REINDEX) LDS: the CTA's iquant waves done (see below)
        engent = (ltab(fp, Ly, "lflags")() & fx.Int64(S.ENG_ENTRY)) != fx.Int64(0)   # (every engentry row: its kv the entry's)
        if hx.unlikely(keepA & (isidx == (fx.Int32(0) != fx.Int32(0))) & (engent == (fx.Int32(0) != fx.Int32(0)))):
            handoff(lc + i64(LY.KV_C), t, True)
        if hx.unlikely(isidx):
            if fx.const_expr(Lx["MT"] == 1 and not DRS):   # (the draft launch: no index layers -- the CTA count, as before)
                # c1 REINDEX (and, C3, FULL): KV_C counts the waves that wrote iq / iw (wave 0 of every CTA, waves 1 / 2
                # of the iw CTAs: CTAS + 2 x IW_SLICES), each past its own s_wait_storecnt 0 -- no CTA barrier, which waited
                # for waves 6 / 7's rx_prefill (2.0-2.6 us past the stores' drain, ktrace L24); other layers as before
                # (compile-time: c1's one M tile -> stage_iq on wave 0 of all CTAS CTAs, stage_iw on waves 1 / 2 of the IW_SLICES
                # iw CTAs, whatever the context length)
                # (C3) the FULL layers (compressor GEMM) count the same waves: the GEMM (wave CS.CG_WAVE, not an iquant wave)
                # counts KV_CG for the compressor rows alone -- before, every CTA counted KV_C past a CTA barrier behind its
                # GEMM (wave 3, ~10 us at ratio 2, ktrace L2 / L8 / L14), and the iquant CTAs waited for all 256
                KVC_WAVES = CTAS + 2 * IS.IW_SLICES
                if (w == 0) | ((b < IS.IW_SLICES) & ((w == 1) | (w == 2))):
                    hx.wait_storecnt0()   # (this wave's iq / iw stores: device-scope exchange stores, complete before its count)
                    if l == 0:
                        hx.atomic_add(lc + i64(LY.KV_C), 1)
                # c1 REINDEX: no CTA barrier around iquant (it waited for waves 6 / 7's page prefill, ktrace L24). Wave 3 (idle
                # through iq / iw) polls KV_C for the CTA, acquires (the CTA's one acquire, as before its barrier), zeroes the
                # CTA's iquant count (LDS IQ_LCNT) and posts the layer's tag (LDS IQ_LFLAG; both in the scorer's unused first
                # 512 B, past the TP payload); each iquant wave waits for the tag, and past its stores counts itself in LDS:
                # the CTA's last one counts the CTA (IQ_DONE). One device poller and one IQ_DONE atomic a CTA: a KV_C poller a
                # wave (192) starved the iq / iw waves' memory requests (~0.8 s, ktrace L24); 192 IQ_DONE atomics and an
                # acquire a wave were +0.8 / +0.7 us at the scorer (ktrace L24-36). (C3) FULL the same
                if b < NIQC:
                    IQ_LFLAG = 508
                    assert TR * 20 * 4 <= IQ_LCNT + PAYX   # (c2) the counters sit just below sm + PAYB; payload 80 TR B
                    iqtag = hx.epoch32(tep, Ly, 2)
                    if (w == 3) & (l == 0):
                        hx.wait_count(lc + i64(LY.KV_C), fx.Int32(KVC_WAVES), 4)
                        hx.lstore(smx + IQ_LCNT, fx.Int32(0), scope="workgroup")
                        hx.lstore(smx + IQ_LFLAG, iqtag, scope="workgroup")
                    if (w < IQW) & (b * IQW + w < TR * IS.HEADS):
                        if l == 0:
                            hx.wait_lds_tag(smx + IQ_LFLAG, iqtag)
            else:
                hx.wait_storecnt0()
                hx.bar()
                if t == 0:
                    hx.atomic_add(lc + i64(LY.KV_C), 1)
                if b < NIQC:
                    if t == 0:
                        hx.wait_count(lc + i64(LY.KV_C), CTAS, 4)
                    hx.bar()
            IS.stage_iquant(cwith(cxi, iq=fptr(fp, "iq"), iwp=fptr(fp, "iwp"), iq_out=fptr(fp, "iq_out"),
                                  iqs_out=fptr(fp, "iqs_out"), iw_out=fptr(fp, "iw_out")))
            if fx.const_expr(Lx["MT"] == 1 and not DRS):   # (c1) the CTA's last iquant wave counts the CTA
                if (w < IQW) & (b * IQW + w < TR * IS.HEADS):
                    hx.wait_storecnt0()
                    if l == 0:
                        if hx.latomic_add_i32_rtn(smx + IQ_LCNT, 1) == fx.min(fx.Int32(IQW), fx.Int32(TR * IS.HEADS) - b * IQW) - 1:
                            hx.atomic_add(lc + i64(LY.IQ_DONE), 1)
            else:
                if b < NIQC:   # (R4) this CTA's query rows out: counted (IQ_DONE)
                    hx.wait_storecnt0()
                    hx.bar()
                    if t == 0:
                        hx.atomic_add(lc + i64(LY.IQ_DONE), 1)
            lfl2 = ltab(fp, Ly, "lflags")()
            # (B) a c1 compressor layer whose scorer takes the grouped path: the INDEX_QUANT handoff right after iquant (the
            # query), not after the compressor rows; the rows' CTAs (stage_crow) skip the scorer and flag their new keys
            # (CRF_OFF), which only the score tasks covering the context's last columns wait for (SC.stage_score_grouped)
            early = fx.Int32(0) != fx.Int32(0)
            if fx.const_expr(TR <= D.ROWS_PER_REQ):   # (grouped scoring: one request's rows share the key tiles; per-request tasks for more requests: not yet)
                lge = hx.opaque_v(fx.thread_idx.x) % 32
                bme = TK.wave_max((lge < TR).select(hx.gload(ltab(fp, Ly, "ibound")() + i64(fx.min(lge, fx.Int32(TR - 1))) * 4, fx.Int32), fx.Int32(0)))
                early = (((lfl2 & fx.Int64(2)) != fx.Int64(0)) & ((lfl2 & fx.Int64(64)) == fx.Int64(0))
                         & (ltab(fp, Ly, "ibat")() != fx.Int64(0)) & (bme > fx.Int32(SC.GROUPED_MIN_BOUND)))
            crf = plog(PM.crf) + i64(par) * 512
            crtag = hx.epoch32(tep, Ly, 2)
            # (R4) the scorer waits for the iquant CTAs alone (IQ_DONE) when no compressor row of this step is on its way to
            # it: the grouped path (`early`, its last-column tasks wait for the rows' flags) or no compressor; else the
            # INDEX_QUANT handoff after the compressor rows, as before
            iqonly = early | ((lfl2 & fx.Int64(2)) == fx.Int64(0))
            if (lfl2 & fx.Int64(2)) != fx.Int64(0):
                r1b = (lfl2 & fx.Int64(4)) != fx.Int64(0)
                cc = cwith(cxi, cpart=fptr(fp, "cpart"), cnw=ltab(fp, Ly, "cnw")(), cape=ltab(fp, Ly, "cape")(),
                           cwk=ltab(fp, Ly, "cwk")(), cknw=ltab(fp, Ly, "cknw")(), cplan=ltab(fp, Ly, "cplan")(),
                           wplan=ltab(fp, Ly, "wplan")(), ccap=fx.Int32(ltab(fp, Ly, "ccap")()), wcap=fx.Int32(ltab(fp, Ly, "wcap")()),
                           cmain=fx.Int32(ltab(fp, Ly, "cmain")()), crpp=fx.Int32(ltab(fp, Ly, "crpp")()),
                           cprow=fx.Int32(ltab(fp, Ly, "cprow")()), cplane=ltab(fp, Ly, "cplane")(), cscale=ltab(fp, Ly, "iscale")(), istr=ltab(fp, Ly, "istr")(), ckv=ltab(fp, Ly, "ckv")(),
                           cscore=ltab(fp, Ly, "cscore")(), cstate=ltab(fp, Ly, "cstate")(), btab=ltab(fp, Ly, "btab")(),
                           bstride=fx.Int32(ltab(fp, Ly, "bstride")()), slots=ltab(fp, Ly, "slots")(), crflag=crf, crtag=crtag)
                if b >= CS.CROW0:   # (the compressor rows read the GEMM's partials; the CTAs before CROW0 have no row)
                    CS.crow_wk_prefetch(dict(t=t, b=b, cwk=ltab(fp, Ly, "cwk")(), cplan=ltab(fp, Ly, "cplan")(),
                                             ccap=fx.Int32(ltab(fp, Ly, "ccap")())))   # (wk -> L2 over the wait)
                    # (crpre) the rows' loads that need nothing of the GEMM: in flight over the wait (a 3-deep chain after it)
                    ccp = cwith(cc, crpre=CS.crow_pre(cc, r1b))
                    if t == 0:   # (c1, C3) the GEMM's own count, not the iq / iw waves'
                        hx.wait_count(lc + i64(LY.KV_CG if (Lx["MT"] == 1 and not DRS) else LY.KV_C), CTAS, 4)
                    hx.bar()
                    CS.stage_crow(ccp, r1b)
                    CS.crow_flag(cc)
                    CS.stage_cring(cc, r1b)
            if ltab(fp, Ly, "ibat")() == fx.Int64(0):   # (no scorer: the INDEX_QUANT handoff here; else inside the scorer)
                handoff(lc + i64(LY.INDEX_QUANT), t, True)
            if ltab(fp, Ly, "ibat")() != fx.Int64(0):
                cs_ = cwith(cxi, ibat=ltab(fp, Ly, "ibat")(), ibound=ltab(fp, Ly, "ibound")(), iplane=ltab(fp, Ly, "iplane")(),
                            irpp=fx.Int32(ltab(fp, Ly, "irpp")()), btab=ltab(fp, Ly, "btab")(), bstride=fx.Int32(ltab(fp, Ly, "bstride")()),
                            ilog=ltab(fp, Ly, "ilog")(), ilw=fx.Int32(ltab(fp, Ly, "ilw")()), isel=ltab(fp, Ly, "isel")(),
                            irow=ltab(fp, Ly, "irow")(), cprow=fx.Int32(ltab(fp, Ly, "cprow")()), imain=fx.Int32(ltab(fp, Ly, "imain")()),
                            iq_out=fptr(fp, "iq_out"), iqs_out=fptr(fp, "iqs_out"), iw_out=fptr(fp, "iw_out"),
                            iscale=ltab(fp, Ly, "iscale")(), istr=ltab(fp, Ly, "istr")(),
                            prewait=lambda: SC.iq_wait(lc + i64(LY.IQ_DONE), lc + i64(LY.INDEX_QUANT), hx.opaque_v(fx.thread_idx.x), iqonly, NIQC),
                            early=early, crflag=crf, crtag=crtag, codeend=fptr(fp, "cyc") + i64(CODE_END_OFF), niq=NIQC)
                lfl3 = ltab(fp, Ly, "lflags")()
                isrx = (lfl3 & fx.Int64(64)) != fx.Int64(0)
                cs_ = cwith(cs_, ibmax=ltab(fp, Ly, "ibmax")(), icand=ltab(fp, Ly, "icand")(), lvl=fptr(fp, "ilvl"),
                            iprod=(lfl3 & fx.Int64(32)) != fx.Int64(0), ts=None, **({"rxpre": isrx} if TR <= 32 and not RS else {}))   # (P2: rx_prefill ran on REINDEX; c8+: not run)
                if fx.const_expr(RS):   # (idx-dedup rank split) this rank's rows: every per-row pointer from row RS0, TR = TRI (the
                    # selection's scratch, anchors and LDS stay rank-local: row r of the rank); every pick also to the other ranks
                    cs_ = _ixr_ctx(cs_, fp, Ly, tep, rank, TR, RS0, TRI, IXFP4)
                    cs_ = cwith(cs_, ixr_rrow0=RSW0, ixr_rn=RSWN)   # (DIAGNOSTIC xonly: the receive window; = row0 / n otherwise)
                if fx.const_expr(TRI <= TK.MC_ROWS):   # c1 REINDEX: select_ma's score-independent part before the scorer (the iquant
                    if isrx:                    # CTAs' wait) -> LDS
                        lnp = hx.opaque_v(fx.thread_idx.x) % 32
                        if fx.const_expr(TRI <= 32):   # (one lane a row: the code before the wide-row fix, unchanged; TRI = the rank's rows under the rank split, <= 24)
                            rnp = fx.min(lnp, fx.Int32(TRI - 1))
                            nmp = TK.wave_max((lnp < TRI).select(TK.rx_context(cs_, rnp, hx.gload(cs_["ibound"] + i64(rnp) * 4, fx.Int32)), fx.Int32(0)))
                        else:   # (idxchain nmaxfix, wide-row coverage) TRI > 32: rows lane + 32 g, every group (as topk.selection_levels) --
                            # one lane a row covered rows 0..31 only: the gate below and select_ma's G then ignored rows 32.., so a long row
                            # there ran select_ma past its 512 G keys (keys never checked: wrong picks, the ea386135b defect on rows >= 32)
                            nmp = fx.Int32(0)
                            for gq_ in range_constexpr((TRI + 31) // 32):
                                rnp = fx.min(lnp + gq_ * 32, fx.Int32(TRI - 1))
                                nmp = fx.max(nmp, (lnp + gq_ * 32 < TRI).select(TK.rx_context(cs_, rnp, hx.gload(cs_["ibound"] + i64(rnp) * 4, fx.Int32)), fx.Int32(0)))
                            nmp = TK.wave_max(nmp)
                        TK.select_ma_prep(cs_, (nmp > fx.Int32(TK.MC_G_MIN_N)).select(fx.Int32(TK.mc_g(TRI)), fx.Int32(TK.mc_g_short(TRI))),
                                          mchist(fp) + i64(MA_KB) + i64((Ly >> 2) & 3) * TK.MA_KEEP)
                # (segsel) the candidate layer on the grouped scorer: every score task counts its 8192-column segment (the
                # layer's select_mc histogram slot, zeroed a step: layer 20 runs no select_mc), the tree's level-0 tasks wait
                # for their own segments' counts -- no SCORE handoff: a segment's selection starts as its scores land
                grp = fx.Int32(0) != fx.Int32(0)
                nchk = fx.Int32(0)
                # (no reader: the scorer gets no segcnt -- no store wait + barrier + atomic a task on layer 20)
                if fx.const_expr(TRI > TK.MC_ROWS):
                    cs_ = cwith(cs_, segcnt=fptr(fp, "mchist") + i64(Ly) * TK.MC_LAYER)
                if fx.const_expr(TRI <= D.ROWS_PER_REQ):   # (c1: one request) long FULL contexts score each key tile once for every row
                    lg = hx.opaque_v(fx.thread_idx.x) % 32   # (short contexts keep the per-row tasks: more CTAs in parallel)
                    bmx = TK.wave_max((lg < TRI).select(hx.gload(cs_["ibound"] + i64(fx.min(lg, fx.Int32(TRI - 1))) * 4, fx.Int32), fx.Int32(0)))
                    grp = (isrx == (fx.Int32(0) != fx.Int32(0))) & (bmx > fx.Int32(SC.GROUPED_MIN_BOUND))
                    nchk = SC.IP.score_tasks(fx.max(bmx, fx.Int32(0)), fx.Int32(SC.CHUNK))
                    if isrx | (bmx <= fx.Int32(SC.GROUPED_MIN_BOUND)):
                        SC.stage_score_any(cs_, isrx)
                    else:
                        SC.stage_score_grouped(cs_)
                else:
                    if fx.const_expr(GRPMR):   # (idx-dedup grpmr) several requests: long FULL contexts score each key tile once a request
                        lgm = hx.opaque_v(fx.thread_idx.x) % 32
                        bmm = fx.Int32(0)
                        for gq_ in range_constexpr((TRI + 31) // 32):
                            bmm = fx.max(bmm, hx.gload(cs_["ibound"] + i64(fx.min(lgm + 32 * gq_, fx.Int32(TRI - 1))) * 4, fx.Int32))
                        bmm = TK.wave_max(bmm)
                        if isrx | (bmm <= fx.Int32(SC.GROUPED_MIN_BOUND)):
                            SC.stage_score_any(cs_, isrx)
                        else:
                            SC.stage_score_grouped_mr(cs_)
                    else:
                        SC.stage_score_any(cs_, isrx)
                segw = cs_["iprod"] & grp
                if fx.const_expr(TRI <= TK.MC_ROWS):   # (the selection tree below: traced, never run)
                    cs_ = cwith(cs_, segcnt=fptr(fp, "mchist") + i64(Ly) * TK.MC_LAYER)
                if fx.const_expr(TRI <= TK.MC_ROWS):   # (l20) the ordered multi-CTA selection reads whole rows: SCORE
                    segw = fx.Int32(0) != fx.Int32(0)
                # the selecting CTAs (select_mc: b < TRI x MC_G, long FULL rows TRI x mc_g_long; layer 20's select_ord: up to
                # TRI x (GS + GB); c1 REINDEX select_ma: from CTA MA_X0): the selection's code -> the I-cache over the SCORE wait (it runs cold: once in
                # 4+ layers); select_ma / select_mc / select_ord follow in the cold index section, inside the 24 KB from here
                bpf = b
                if fx.const_expr(TRI <= TK.MC_ROWS):
                    bpf = isrx.select((b - fx.Int32(TK.MA_X0) + fx.Int32(TK.MA_CTAS)) % fx.Int32(TK.MA_CTAS), b)
                if (bpf < isrx.select(fx.Int32(TRI * TK.mc_g(TRI)), fx.Int32(TRI * TK.mc_g_long(TRI)))) | cs_["iprod"]:
                    iprefetch(24)
                    if fx.const_expr(TRI <= TK.MC_ROWS):   # (c1 FULL / layer 20: select_mf ahead, the selection past 24 KB)
                        if isrx == (fx.Int32(0) != fx.Int32(0)):
                            iprefetch(32, 24)
                if segw == (fx.Int32(0) != fx.Int32(0)):
                    handoff(lc + i64(LY.SCORE), t, True)
                # (the selection tree's levels past the first only when a row has more than one level-0 list: every row's
                # input count n <= SEG -> level 0 already writes the final picks; its empty level-1 pass + handoff skipped)
                lnr = hx.opaque_v(fx.thread_idx.x) % 32
                if fx.const_expr(TRI <= 32):   # (one lane a row: the code before the wide-row fix, unchanged; TRI = the rank's rows under the rank split, <= 24)
                    bdr = hx.gload(cs_["ibound"] + i64(fx.min(lnr, fx.Int32(TRI - 1))) * 4, fx.Int32)
                    nrow = fx.max(bdr, fx.Int32(0))
                    if isrx:
                        nrow = TK.rx_context(cs_, fx.min(lnr, fx.Int32(TRI - 1)), bdr)
                    nmax = TK.wave_max((lnr < TRI).select(nrow, fx.Int32(0)))
                else:   # (idxchain nmaxfix) TRI > 32: every row (lane + 32 g), as select_ma_prep's nmp above -- the same G on both sides;
                    # the longest row decides lsel (the tree's levels), gsel (G) and the select_ma gate ma_ok (exactness) below
                    nmax = fx.Int32(0)
                    for gq_ in range_constexpr((TRI + 31) // 32):
                        rnr = fx.min(lnr + gq_ * 32, fx.Int32(TRI - 1))
                        bdr = hx.gload(cs_["ibound"] + i64(rnr) * 4, fx.Int32)
                        nrow = fx.max(bdr, fx.Int32(0))
                        if isrx:
                            nrow = TK.rx_context(cs_, rnr, bdr)
                        nmax = fx.max(nmax, (lnr + gq_ * 32 < TRI).select(nrow, fx.Int32(0)))
                    nmax = TK.wave_max(nmax)
                sel_levels, blk_levels = TK.selection_levels(cs_, isrx)   # (2, or 3 past 8192 x 16 index rows)
                lsel = (nmax > fx.Int32(TK.SEG)).select(sel_levels, fx.Int32(1))
                npass = isrx.select(lsel, cs_["iprod"].select(sel_levels + blk_levels, lsel))
                # (c1) select_mf, one instance for the FULL rows (gsel CTAs a row) and layer 20's top-512 (GS a row, its
                # select_ord groups): the anchored first round; 0 -> select_mc / select_ord below
                nfl = fx.Int32(0) != fx.Int32(0)
                mfdone = fx.Int32(0)
                # (MC_G CTAs a row once some row's n > MC_G_MIN_N: a radix round's keys over 4x the CTAs -- 83K -68,
                # 30K -45 us a step; short rows keep MC_G_SHORT, where the round's group count over 32 CTAs costs
                # more than their keys -- 2K +56 us with 32 CTAs always)
                gsel = (nmax > fx.Int32(TK.MC_G_MIN_N)).select(fx.Int32(TK.mc_g(TRI)), fx.Int32(TK.mc_g_short(TRI)))
                # (FULL rows past MC_G_LONG_N keys: every CTA in a row group, topk.mc_g_long -- REINDEX keeps MC_G)
                gsel = ((isrx == nfl) & (nmax > fx.Int32(TK.MC_G_LONG_N))).select(fx.Int32(TK.mc_g_long(TRI)), gsel)
                if fx.const_expr(TRI <= TK.MC_ROWS):
                    GS0 = max(1, min(TK.mc_g(TRI), (CTAS * 3 // 4) // TRI))
                    if (isrx == nfl) & ((cs_["iprod"] == nfl) | (b < TRI * GS0)):
                        mhm = mchist(fp)   # (a slot Ly // 6: FULL 0..2, layer 20 3, see tables)
                        mfdone = TK.select_mf(cwith(cs_, ts=None), mhm + i64(Ly) * TK.MC_LAYER + i64(TK.MC_HIST),
                                              cs_["iprod"].select(fx.Int32(GS0), gsel),
                                              mhm + i64(MF_OFF) + i64(Ly // 6) * TK.MF_LAYER,
                                              mhm + i64(MF_KB) + i64(Ly // 6) * TK.MF_KEEP, p2u=MFP2U, mas=MFMAS)
                if fx.const_expr(TRI <= TK.MC_ROWS):
                    if cs_["iprod"]:   # (l20) the candidate layer: both selections in one pass, one handoff
                        # (topk.select_ord, by row groups of CTAs: the top-512 of the scores on TRI x GS CTAs, the top-2048
                        # blocks of the block maxima (ascending: rx_context's last kept block) on the next TRI x GB)
                        GS = max(1, min(TK.mc_g(TRI), (CTAS * 3 // 4) // TRI))
                        GB = max(1, (CTAS - TRI * GS) // TRI)
                        mh = mchist(fp)
                        sl = b < TRI * GS
                        bl = (b >= TRI * GS) & (b < TRI * (GS + GB))
                        if sl | bl:
                            bb2 = sl.select(b, b - TRI * GS)
                            gg = sl.select(fx.Int32(GS), fx.Int32(GB))
                            r2 = fx.min(bb2 // gg, fx.Int32(TRI - 1))
                            g2 = bb2 % gg
                            bd2 = fx.max(hx.gload(cs_["ibound"] + i64(r2) * 4, fx.Int32), fx.Int32(0))
                            q2 = fx.max(hx.gload(cs_["ibat"] + i64(r2) * 4, fx.Int32), fx.Int32(0))
                            if sl:
                                if mfdone == fx.Int32(0):   # (c1: select_mf's fallback, the anchor written)
                                    anc20 = (mh + i64(MF_KB + TK.MF_KANC) + i64(Ly // 6) * TK.MF_KEEP)
                                    TK.select_ord(cwith(cs_, ts=None), mh + i64(Ly) * TK.MC_LAYER,
                                                  mh + i64(Ly) * TK.MC_LAYER + i64(TK.MC_HIST),
                                                  mh + i64(L20_OC_SLOT) * TK.MC_LAYER, r2, g2, GS, bd2, TK.KSEL, cs_["ilog"],
                                                  cs_["ilw"], TK.MODE_SEL, q2, ordered=False, anc=anc20)
                            else:
                                TK.select_ord(cwith(cs_, ts=None), mh + i64(L20_BLK_SLOT) * TK.MC_LAYER,
                                              mh + i64(L20_BLK_SLOT) * TK.MC_LAYER + i64(TK.MC_HIST),
                                              mh + i64(L20_OC_SLOT) * TK.MC_LAYER + i64(TK.OC_BYTES), r2, g2, GB,
                                              (bd2 + 7) // 8, TK.KBLK, cs_["ibmax"], cs_["ilw"] // 8, TK.MODE_BLK, q2)
                        if fx.const_expr(RS):   # (idx-dedup) the other ranks' rows' picks -> irow, before the handoff D waits for
                            TK.ixr_recv(cs_, t, b)
                        handoff(lc + i64(LY.SELECT0), t, True)
                if fx.const_expr(TRI <= TK.MC_ROWS):
                    iprod_tree = fx.Int32(0) != fx.Int32(0)
                else:
                    iprod_tree = cs_["iprod"]
                if iprod_tree:   # the candidate-block layer (its top-512 and top-2048 blocks): the selection tree
                    # The top-512 tree (ilog) and the top-2048 block tree (ibmax) are independent: pass pi runs level pi of
                    # both, the block tasks from the last CTA down and their lists in the second half of lvl (topk.BLK_LVL):
                    # max(sel, blk) passes and handoffs, not sel + blk (133K: 5 -> 3, <= 131072 keys: 4 -> 2)
                    # (one instance of the selection code, a runtime loop over the two trees: code size is the step's cost)
                    boff = TK.blk_lvl_off(cs_)
                    for pi in range(fx.max(sel_levels, blk_levels)):
                        for q in range(hx.opaque_s(fx.Int32(2))):
                            isb = q == fx.Int32(1)
                            nl = isb.select(blk_levels, sel_levels)
                            if pi < nl:
                                TK.stage_select_any(cwith(cs_, ts=None, lvl=cs_["lvl"] + isb.select(boff, i64(0)), rev=isb, segw=segw,
                                                          segn=nchk), pi, nl,
                                                    isb.select(fx.Int32(TK.MODE_BLK), fx.Int32(TK.MODE_SEL)))
                            hx.bar()   # (both share the CTA's LDS task counts)
                        handoff(lc + i64(LY.SELECT0) + i64(pi) * 4, t, True)
                if cs_["iprod"] == (fx.Int32(0) != fx.Int32(0)):   # FULL / REINDEX: every row's top-512 by 8 or 32 CTAs a row (4 radix rounds, a group count each), one handoff
                    mh = mchist(fp)
                    if fx.const_expr(TRI <= TK.MC_ROWS):   # c1: REINDEX select_ma, FULL select_mf (anchored); 0 -> select_mc
                        mdone = fx.Int32(0)
                        mfk = mh + i64(MF_KB) + i64(Ly // 6) * TK.MF_KEEP   # (a FULL layer's slot: Ly // 6, see tables)
                        ma_ok = isrx
                        if fx.const_expr(TK.mc_g(TRI) * 512 < TK.NCAND * 8):   # (cN marestrict) select_ma takes 512 keys a CTA (2 a thread): exact only while the longest row's n <= 512 G (TRI <= 8: G 32 covers every n <= 16384); a longer row -> select_mc (exact), as when select_ma returns 0
                            ma_ok = isrx & (nmax <= gsel * fx.Int32(512))
                        if ma_ok:
                            mdone = TK.select_ma(cwith(cs_, ts=None), mh + i64(Ly) * TK.MC_LAYER,
                                                 mh + i64(Ly) * TK.MC_LAYER + i64(TK.MC_HIST), gsel,
                                                 mh + i64(MA_OFF) + i64((Ly >> 2) & 3) * TK.MA_LAYER,
                                                 mh + i64(MA_KB) + i64((Ly >> 2) & 3) * TK.MA_KEEP,
                                                 mh + i64(MAL_OFF))
                        else:
                            mdone = mfdone
                            if fx.const_expr(MFRX):   # (idx-dedup mfrx) a REINDEX row past select_ma's 2 keys a thread: select_mf's
                                if isrx:              # anchored round over the compacted columns (2 group hops, not select_mc's 4 + 1)
                                    mdone = TK.select_mf(cwith(cs_, ts=None), mh + i64(Ly) * TK.MC_LAYER + i64(TK.MC_HIST), gsel,
                                                         mh + i64(MA_OFF) + i64((Ly >> 2) & 3) * TK.MA_LAYER,
                                                         mh + i64(MA_KB) + i64((Ly >> 2) & 3) * TK.MA_KEEP, rx=True,
                                                         lst0=mh + i64(MAL_OFF), p2u=MFP2U, mas=MFMAS)
                        if mdone == fx.Int32(0):
                            TK.select_mc(cwith(cs_, ts=None), mh + i64(Ly) * TK.MC_LAYER,
                                         mh + i64(Ly) * TK.MC_LAYER + i64(TK.MC_HIST), isrx, gsel,
                                         anc=isrx.select(mh + i64(MA_KB + TK.MA_KANC) + i64((Ly >> 2) & 3) * TK.MA_KEEP,
                                                         mfk + i64(TK.MF_KANC)),
                                         x0=_mc_x0(MFRX, ma_ok, isrx),   # (mfrx: select_mf's row groups b // G, not select_ma's from MA_X0 -- its fallback the same)
                                         oc=mh + i64(MC_OC_SLOT) * TK.MC_LAYER)
                    else:
                        TK.select_mc(cwith(cs_, ts=None), mh + i64(Ly) * TK.MC_LAYER,
                                     mh + i64(Ly) * TK.MC_LAYER + i64(TK.MC_HIST), isrx, gsel,
                                     oc=mh + i64(MC_OC_SLOT) * TK.MC_LAYER)
                    if fx.const_expr(RS):   # (idx-dedup) the other ranks' rows' picks -> irow, before the handoff D waits for
                        TK.ixr_recv(cs_, t, b)
                    handoff(lc + i64(LY.SELECT0), t, False)

    # ---- D (on cflag / kvflag) -> dflag;  D-idle CTAs: this layer's attention mix partials + Sinkhorn
    # (design 8 A/B, 11-12: TileRT's separate A2 merge CTAs +2.1 us; the merge stays in the hardware cluster)
    if fx.const_expr(SP.e4a and SP.e4pf):   # (e4f3 e4a, width plan e4pf_w: TR66 only -- e4pf1) the E4 CTAs' wo_a tile -> L2 before D (no registers, no wait): their weight loads start only past whatever they run before E4 -- D's last pass (TR60 / 90 / 96), the attention-side mix (MX0 <= 192: TR36 / 66 ...) -- 6-8 us exposed (loopback sp e4sp1)
        if (b >= AS.E4_CTA0) & lfl(E4ASW_BIT) & lfl(E4PFSW_BIT):
            AS.e4_l2_prefetch(c, b, hx.opaque_v(fx.thread_idx.x))
    if fx.const_expr(not DRS):   # (anchor D) the code past here on a 256-byte boundary
        llvm.inline_asm(None, [], ".p2align 8", "", has_side_effects=True)
    if fx.const_expr(DRS):   # (the draft rows run no index chain: D always polls its kv / C flags)
        stage_D(cwith(c, **v3f, **v3a, d1w=SP.d1w, sdtail=SP.sdtail, **(dict(tp8p=SP.tp8p) if SP.tp8p else {}), d1pd=(E["P"].d1p_nopf, E["P"].d1p_nohoist), **_d1_kw(SP, lfl, lfl_off, (plog(PM.d1mfl) + i64(Ly % 2) * 4096) if PM.d1mfl else None)))   # (width plan: d1w by segment; d1p diagnostics; the lflags switches 10 / 11)
    else:   # the indexer layers (lflags bit 8): the all-CTA handoff before D -- INDEX_QUANT (no scorer) or SELECT0 (every
        # selection path above) -- follows every C CTA's stored-out q tiles, so D's q copies skip the cflag poll (dwait)
        cD = cwith(c, **v3f, **v3a, d1w=SP.d1w, sdtail=SP.sdtail, **(dict(tp8p=SP.tp8p) if SP.tp8p else {}), d1pd=(E["P"].d1p_nopf, E["P"].d1p_nohoist), **_d1_kw(SP, lfl, lfl_off, (plog(PM.d1mfl) + i64(Ly % 2) * 4096) if PM.d1mfl else None))   # (width plan: d1w by segment; d1p diagnostics; the lflags switches 10 / 11)
        # (a vector load of the layer's lflags word: a scalar one kept live across the layer added an SGPR spill)
        cD._th["dwait"] = lambda: (hx.gload(fp + (i64(len(FPTRS) + len(ATAB)) + i64(Ly) * len(LKEYS) + i64(LKEYS.index("lflags"))) * 8,
                                            fx.Int64) & fx.Int64(8)) == fx.Int64(0)
        dict.__setitem__(cD, "dwait", None)
        stage_D(cD)
    MX0 = AS.d_geom(TR, E["P"].dg)["MX0"]   # (c16) the CTAs past the last pass's D clusters (TR <= 30: DCT)
    if wg_mx0all_E(E, TR, DRS):   # (band-mid mx0all: these target widths' mix after D on every CTA, off the E4 CTAs)
        MX0 = 0
    if (MX0 >= FS.CTAS) | (2 * (FS.CTAS - MX0) < FS.NOWN) | ((FS.CTAS - MX0 < FS.NOWN) & (TR > 32)):   # (A16) the last pass fills every CTA: the attention-side mix runs after D, on every CTA (owners b < NOWN); (mixall2) also for >= 3 D-idle rounds, or >= 2 at TR > 32
        MX0 = 0
    ASK0_ = max(FS.ASK0, MX0)
    NID = CTAS - MX0
    if newA & (b >= MX0):
        tqa = hx.opaque_v(fx.thread_idx.x)
        for kk in range_constexpr((FS.NOWN + NID - 1) // NID):
            ob = (b - MX0) + kk * NID
            if ob < FS.NOWN:
                FS.mix_owner_g(dict(t=tqa, b=ob, fnh=ltab(fp, Lp, "afnh")(), fnl=ltab(fp, Lp, "afnl")(), Rq=fptr(fp, "aRout"),
                                    part2=plog(PM.p2a), cnt2=lc + i64(AMIX_POST), **_mixw_kw(E, True)), TR)
        if (b >= ASK0_) & (b < ASK0_ + FS.NL1):
            FS.mix_l1(dict(t=tqa, part2=plog(PM.p2a), part3=plog(PM.p3a), cnt2=lc + i64(AMIX_POST), cnt3=lc + i64(AMIX_L1), TR=TR, **_l1v4_kw(SP, lfl, lfl_off)), b - ASK0_)
            if fx.const_expr(PASSES(TR) == 1):   # (one pass: the c1 code, unchanged)
                if b == ASK0_ + FS.NL1 - 1:
                    FS.sinkhorn2(dict(t=tqa, w=tqa // 32, l=tqa % 32, sm=sm + FLO + 160000, part3=plog(PM.p3a),
                                      hsc=ltab(fp, Lp, "ahsc")(), hbs=ltab(fp, Lp, "ahbs")(), npre=fptr(fp, "anpre"),
                                      npost=fptr(fp, "anpost"), ncomb=fptr(fp, "ancomb"), rms_eps=D.RMS_EPS, hc_eps=1e-6,
                                      cnt3=lc + i64(AMIX_L1), done=lc + i64(ASINK), TR=TR))
        if fx.const_expr(PASSES(TR) > 1):
            SKR = ASK0_ + FS.NL1 - MX0   # the CTAs ASK0_ + NL1 - SKR .. ASK0_ + NL1 - 1 (all >= MX0: past the D clusters) take the passes
            assert SKR >= 1, (TR, ASK0_, MX0)
            for skp in range_constexpr(PASSES(TR)):   # the Sinkhorn by pass: pass skp (rows skp*8 ..) on CTA ASK0_ + NL1 - 1 - skp % SKR
                if b == ASK0_ + FS.NL1 - 1 - skp % SKR:   # (fewer CTAs than passes, e.g. TR 60 / 84 / 90 with RPC 3's MX0: a CTA runs passes skp, skp + SKR, ..)
                    FS.sinkhorn2(dict(t=tqa, w=tqa // 32, l=tqa % 32, sm=sm + FLO + 160000, part3=plog(PM.p3a),
                                      hsc=ltab(fp, Lp, "ahsc")(), hbs=ltab(fp, Lp, "ahbs")(), npre=fptr(fp, "anpre"),
                                      npost=fptr(fp, "anpost"), ncomb=fptr(fp, "ancomb"), rms_eps=D.RMS_EPS, hc_eps=1e-6,
                                      cnt3=lc + i64(AMIX_L1), done=lc + i64(ASINK), TR=TR, sk_pass=skp))

    # (tapd) the previous layer's draft context tap (its output aRout, read before this layer's attention post rewrites it)
    # on CTAs RCTA0 .. RCTA0 + ceil(TR 160 / 256) - 1 (4 at TR 6; router CTAs: idle from here to their router's gate rows), past its 160 owners' apflags
    if fx.const_expr(not DRS):
        if hx.unlikely(newA & ((ltab(fp, Lp, "lflags")() & fx.Int64(16)) != fx.Int64(0)) & (b >= FS.RCTA0) & (b < FS.RCTA0 + (TR * (D.HID // 32) + 255) // 256)):   # (c4) one lane a (row, 32-col group): ceil(TR 160 / 256) CTAs (4 at TR 6: c1 unchanged; TR 12 needs 8, TR 24 15)
            tqp = hx.opaque_v(fx.thread_idx.x)
            tfl, ttg = flag(F_AP, Ly)   # (re-made here: apfl / aptg kept live past A cost SGPR spills)
            hx.wait_flags(tfl, FS.NOWN, ttg, tqp // 32, tqp % 32, 9, cnts=hx.apcnt_cnts(apc_kw(), tfl))
            if tqp // 32 == 0:   # (tapd2) the acquire the original tap had from its LAYER_END handoff: aRout loads see this round
                hx.acquire_se()
            hx.bar()
            CX.stage_tap1(dict(t=tqp, b=b - FS.RCTA0, aux8=fptr(fp, "aux8"), auxs=fptr(fp, "auxs")), TR, Lp - (NL - 4),
                          fptr(fp, "aRout"))

    # ---- wo_a by head (dflag -> wflag), head fold (-> eflag), wo_b 160 x 32 (eflag), TP1 -> y1
    v3e = dict(wpart=c["ypart"], wflag=wfl, wtag=wtg, NDF=DCT)
    if fx.const_expr(not DRS):
        # layer 0 and the indexer layers: the layer's code from here (wo_a) to its end -> L2 again, one CTA a cluster
        # (device.code_prefetch_near). Without it, in most runs some CTA clusters of 1-2 ranks ran layer 0's router / MoE
        # UG +6..+10 us slower (the ranks' max at TP2); an L2 code prefetch here removed that, an I-cache one did not; on
        # the indexer layers (after the index chain's cold code) the router ran 5.4-8.0 us against 4.8 on plain layers
        # (step probe, 11-18)
        pc0 = hx.getpc()   # (here, on the hot path: the prefetch itself sits in a cold block)
        if hx.unlikely(((Ly == fx.Int32(0)) | lfl(8)) & (b % L0_MID_ONE_IN == 0)):
            hx.code_prefetch_near(hx.opaque_v(fx.thread_idx.x), b, fptr(fp, "cyc") + i64(S.CODE_END_OFF), L0_MID_KB, pc=pc0)
    else:
        # the draft launch's first layer: the same, bounded by the draft launch's own recorded end (CODE_END_OFF + 8).
        # Its first layer ran 78-89 us against 59-60 for the next two (the entry's CTA-split code_prefetch warms each
        # XCD's L2 with a part only); this prefetch: 71-74 us, the draft launch -8 us, the target unchanged (CT1 probe, 11-18)
        pc0 = hx.getpc()
        if hx.unlikely((Ly == fx.Int32(L0)) & (b % L0_MID_ONE_IN == 0)):
            hx.code_prefetch_near(hx.opaque_v(fx.thread_idx.x), b, fptr(fp, "cyc") + i64(S.CODE_END_OFF + 8), L0_MID_KB, pc=pc0)
    AS.stage_E4(cwith(c, **v3f, **v3e, **(dict(tp8p=SP.tp8p) if SP.tp8p else {}), **(dict(e4m=lfl(E4MSW_BIT), e4m_off=lfl_off(E4MSW_BIT)) if SP.e4m else {}),
                      **(dict(e4a=lfl(E4ASW_BIT), e4a_off=lfl_off(E4ASW_BIT)) if SP.e4a else {}),
                      **(dict(e4qp=lfl(E4QPSW_BIT), e4qp_off=lfl_off(E4QPSW_BIT)) if SP.e4a and SP.e4qp else {})))   # (wo_a with the head sum in the CTA: no fold hop) (cN e4m: TR > 16 runtime switch)
    AS.stage_F3(cwith(c, **v3f, NEF=AS.NWOA // 32, **(dict(f3a=lfl(F3ASW_BIT), f3a_off=lfl_off(F3ASW_BIT)) if SP.f3a else {})))
    own3 = AS.tp3_push(cwith(c, ylds=sm + FLO + _y2lf(E, TR, DRS)), par * 2, hx.epoch32(tep, Ly, 0))   # (S3 epz)
    # (tpov1) while the peers' partials are in flight: this layer's attention-side Sinkhorn count, then the FFN post's
    # TP-independent loads (R, pre, post, comb) issued; the post past the poll starts from them (was: all after the sum)
    tq6 = hx.opaque_v(fx.thread_idx.x)
    if newA:   # pre / post / comb from this layer's attention-side Sinkhorn
        if tq6 == 64:   # (S1 xa8c0) the ASINK count polled by wave 2's lane 0, not t0 (wave 0)
            hx.wait_count(lc + i64(ASINK), PASSES(TR), 15)   # (one count a Sinkhorn pass)
        hx.bar_lds()   # (nsw4) t0's count ends with acquire_se; no storecnt drain here (the tp3 puts' acknowledgements)
    if fx.const_expr(TR > 8):   # F3's partials (LDS 8192..) overlap y2: every wave's tp3_push reads done before any tp3_sum writes
        hx.bar_lds()
    pld = FS.post_loads(dict(t=tq6, b=b, R=fptr(fp, "aRout"), pre=fptr(fp, "pre"), post=fptr(fp, "post"),
                             comb=fptr(fp, "comb")), TR)
    AS.tp3_sum(cwith(c, ylds=sm + FLO + _y2lf(E, TR, DRS)), par * 2, hx.epoch32(tep, Ly, 0), own3)   # (S3 epz)   # (the sum -> the owner's FFN post through LDS)
    hx.bar_lds()   # (nsw) LDS only: the puts to the peers need no local drain (the next publish drains them)
    if fx.const_expr(_psf_on(E, TR, DRS)):   # (d2b) y1 is in LDS (every main wave past the bar_lds): tell the owner's helpers (their odd passes of the FFN post read it)
        if (b < FS.NOWN) & (w == 0) & _psf_bit(E, lfl):   # (the switch's on arm only: off, the helpers skip part 5's passes)
            FS.ps_put(sm + FLO + FS.PS_TAGF(TR), ptg, l)
    if fx.const_expr(not DRS):   # (anchor F) the code past here on a 256-byte boundary
        llvm.inline_asm(None, [], ".p2align 8", "", has_side_effects=True)

    # ---- FFN mHC post in the 160 owners (-> pflag); the router's gate rows issued first; mix partials
    if (b >= FS.RCTA0) & (not FS.router_v3_ok(TR, RNE)):   # (router_v2) the CTA's 4 experts' gate rows -> LDS while the owner post runs (router_v3 reads them from global)
        FS.router_gate_pre(dict(t=tq6, b=b, sm=sm + FLO, gate=ltab(fp, Ly, "gatef")(), ne=RNE, **(dict(tp8p=SP.tp8p) if SP.tp8p else {})))
    if b < FS.NOWN:
        FS.ffn_post_owner(dict(t=tq6, b=b, w=tq6 // 32, l=tq6 % 32, sm=sm + FLO, ylds=sm + FLO + _y2lf(E, TR, DRS),
                               R=fptr(fp, "aRout"), Rout=fptr(fp, "Rout"), x1g=plog(PM.x1f),
                               pre=fptr(fp, "pre"), post=fptr(fp, "post"), comb=fptr(fp, "comb"),
                               fnh=ltab(fp, Ly, "fnh")(), fnl=ltab(fp, Ly, "fnl")(),
                               part2=plog(PM.p2f), cnt=lc + i64(LY.FFN_POST), cnt2=lc + i64(LY.MIX_POST), pld=pld, **fpf, **_psf_kw(E, TR, DRS, lfl, lfl_off),
                               **(dict(ppf=lfl(POSTPFSW_BIT), ppf_off=lfl_off(POSTPFSW_BIT)) if SP.postpf else {})), TR)   # (cN postpf, wide target: runtime switch)
    # (router_v2: 96 CTAs x 4 experts x every row, the gate read once; A/B 11-12 vs TileRT's per-row router: scores 47.5 vs 51.2 us)
    # (rtk, c1 udir) one top-k CTA (FS.TKCTA) polls the score words themselves and publishes the picks: no router flags
    RTK = moe_ids == "ids" and MS.udir_ok(TR, TR * RTOPK) and FS.RFLAG
    RKS = SP.rks   # (router-union e) the router GEMM spread over the router CTAs and the free owners (front.router_v3s)
    if fx.const_expr(RKS):
        assert RTK and RNE == FS.NE and FS.rks_ok(TR) and len(FS.rks_ctas()) == WP.RKS_SLOTS and "rks" in E, ("rks gate outside its geometry, or no rks buffer: set YF_RKS_ALLOC=1 in the process wherever YF_RKS_MIN < 97", TR)
        FS.router_v3s(dict(t=tq6, b=b, w=tq6 // 32, l=tq6 % 32, sm=sm + FLO, gate=ltab(fp, Ly, "gatef")(), x1g=plog(PM.x1f),
                           norm_eps=D.RMS_EPS, scores=(fptr(fp, "plog") if PM.scr == 0 else plog(PM.scr)), tag=hx.epoch32(tep, Ly, 1),
                           rks=E["rks"](), **fpf), TR)   # (the buffer address read here, at the router: not held live across the layer)
    if fx.const_expr(not RKS):
        if b >= FS.RCTA0:
            (FS.router_v3 if FS.router_v3_ok(TR, RNE) else FS.router_v2)(dict(t=tq6, b=b, w=tq6 // 32, l=tq6 % 32, sm=sm + FLO, gate=ltab(fp, Ly, "gatef")(), xn=fptr(fp, "xn"),
                              x8pub=lc + i64(LY.X8_PUB), x8n=FS.CL, x1g=plog(PM.x1f), nw=ltab(fp, Ly, "nw")(),
                              postcnt=lc + i64(LY.FFN_POST), norm_eps=D.RMS_EPS, scores=(fptr(fp, "plog") if PM.scr == 0 else plog(PM.scr)),
                              tag=hx.epoch32(tep, Ly, 1), gate_pre=True, ne=RNE, **fpf, **(dict(tp8p=SP.tp8p) if SP.tp8p else {}),
                              **(dict(rflag=plog(PM.rfl) + i64(par) * 1024) if FS.RFLAG and not RTK else {}),
                          **(dict(rpf=1, rpfon=lfl(RPFSW_BIT)) if SP.rpf else {}),
                          **(dict(rtrs=1, part2=plog(PM.p2f)) if (SP.rtrs and FS.router_v3_ok(TR, RNE)) else {})), TR)   # (router-union rpf: router_v3's prologue loads pipelined, lflags RPFSW)
    S.iprefetch(28, nl=31)
    # (mixr2) the FFN mix partials (one call site): the owners but the x8 publishers (b % NRC == 0 below SC0) and the shared
    # CTAs (SC0 ..), and for those, router CTAs RCTA0 .. RCTA0 + MXP + NSC - 1 after their router -- all from the owners'
    # global Rout (mix_owner_g: the values ffn_post_owner kept in LDS; bit-identical); off the publishers' / shared UG's path
    MXP = (MS.SC0 + MS.NRC - 1) // MS.NRC   # the x8 publishers below SC0
    jm = b - FS.RCTA0
    mown = (b < MS.SC0) & (b % MS.NRC != 0)
    NTKA = PASSES(TR) * int(bool(SP.tkmix and RTK))   # (router-union f) the top-k CTAs' columns go elsewhere
    TKOWN = bool(E["P"].tkmix_own)                     # placement: owners TKO0 .. (a second call past their own) / router CTAs past the helpers
    NTKM = NTKA * int(not TKOWN)                       # the router-CTA helpers' extension (hmx below)
    if fx.const_expr(NTKA > 0):
        assert FS.TKCTA + NTKA <= MS.SC0 and all(b_ % MS.NRC != 0 for b_ in range(FS.TKCTA, FS.TKCTA + NTKA)) and MXP + MS.NSC + NTKA <= FS.NRC
        TKO0 = FS.TKCTA - 24   # (owner placement) owners 100 .. 111: not x8 publishers, past every rks owner slot in use (TR84 / 96: owners 1 .. 49), done with their own mix ~25 us before the take (tr96-owner)
        assert all(b_ % MS.NRC != 0 for b_ in range(TKO0, TKO0 + NTKA)) and TKO0 + NTKA <= FS.TKCTA
        mown = mown & ((b < FS.TKCTA) | (b >= FS.TKCTA + NTKA))
    if mown | ((b >= FS.RCTA0) & (jm < MXP + MS.NSC + NTKM)):
        tq7 = hx.opaque_v(fx.thread_idx.x)
        if mown:   # (its own Rout stores, drained before its pflag: past a WGP$ acquire)
            if tq7 < 32:
                hx.acquire_se()
            hx.bar()
        hcol = (jm < MXP).select(jm * MS.NRC, jm - MXP + MS.SC0)   # the helper's owner column
        if fx.const_expr(NTKM > 0):   # (router-union f, router-CTA placement)
            hcol = (jm < MXP + MS.NSC).select(hcol, jm - MXP - MS.NSC + FS.TKCTA)   # (router-union f) helpers MXP + NSC ..: the top-k CTAs' columns
        FS.mix_owner_g(dict(t=tq7, b=mown.select(b, hcol),
                            fnh=ltab(fp, Ly, "fnh")(), fnl=ltab(fp, Ly, "fnl")(), Rq=fptr(fp, "Rout"), part2=plog(PM.p2f),
                            cnt2=lc + i64(LY.MIX_POST), bs=b, **_mixw_kw(E)), TR)   # (S1 m2de: bs -> the helpers' count deferred)
        if fx.const_expr(NTKA > 0 and TKOWN):   # (router-union f, owner placement) owners TKO0 .. TKO0 + NTKA - 1: the top-k CTA TKCTA + b - TKO0's column, past their own (counted as an owner's)
            if (b >= TKO0) & (b < TKO0 + NTKA):
                FS.mix_owner_g(dict(t=tq7, b=b - TKO0 + FS.TKCTA, fnh=ltab(fp, Ly, "fnh")(), fnl=ltab(fp, Ly, "fnl")(), Rq=fptr(fp, "Rout"), part2=plog(PM.p2f),
                                    cnt2=lc + i64(LY.MIX_POST), bs=b, **_mixw_kw(E)), TR)

    # ---- (design 7) the FFN / MoE block per row (TileRT F0 / top-k wave 0 / H / I / G / G' / J)
    if fx.const_expr(not DRS):   # (anchor M) the code past here on a 256-byte boundary
        llvm.inline_asm(None, [], ".p2align 8", "", has_side_effects=True)
    if fx.const_expr(not DRS):
        # the index chain's code (its compressor .. its scoring waits: ~94 KB, laid out past the layer loop's hot path) -> L2
        # again, 96 KB from its recorded entry PC, one CTA in 16 (a cluster's L2): the weight stream evicts it every layer
        # and the index layers fetched it cold from HBM (single-GPU step, 909, 64 KB: sources / L20 -4.3, readers -3.0 us a
        # layer, plain layers 0; 96 KB against 64: sources -2.5, L20 -2.3, readers -0.8 more; no per-layer condition:
        # reading the next row's lflags on every CTA cost the plain layers +0.4)
        if hx.unlikely(b % 16 == 0):
            hx.code_prefetch_from(hx.opaque_v(fx.thread_idx.x), fptr(fp, "cyc") + i64(CODE_END_OFF + 24),
                                  fptr(fp, "cyc") + i64(CODE_END_OFF), 96)
    mfl = plog(DNF) + i64(par) * PM.dstr
    cr = dict(t=t, b=b, w=w, l=l, sm=sm + FLO, rank=rank, recv=c["recv"], mflag=mfl, mtag=hx.epoch32(tep, Ly, 14),
              shact=mfl + i64(PM.shact), ids_lds=moe_ids == "ids", ids=fptr(fp, moe_ids), ktop=RTOPK,
              w13=ltab(fp, Ly, "mw13")(), s13=ltab(fp, Ly, "ms13")(), w2=ltab(fp, Ly, "mw2")(), s2=ltab(fp, Ly, "ms2")(),
              shplane=ltab(fp, Ly, "shplane")(), mid8=fptr(fp, "mid8"), midc=fptr(fp, "midc"), nw=ltab(fp, Ly, "nw")(),
              x1g=plog(PM.x1f), part2=plog(PM.p2f), norm_eps=D.RMS_EPS, TR=TR,
              NP=TR * RTOPK, topk=RTOPK, midl=SP.midlean, dnpdw=E["P"].dnpd_wide, dnl=E["P"].dnloop, shaop=E["P"].shaop, wts=fptr(fp, "wts"), wts_lds=True, x8=fptr(fp, "fx8"), xs=fptr(fp, "fxs"),
              xflag=plog(V3F0 + F_X[0]) + i64(par) * 4096, xtag=hx.epoch32(tep, Ly, F_X[1]), **fpf)
    if fx.const_expr(PM.mcnt != 0 and not DRS):   # (cN shcnt) the shared CTAs' producers release the shared act with the same epoch-tagged counters
        cr = dict(cr, mcnt=plog(PM.mcnt) + i64(Ly) * PM.mcstr, mep=tep + 1, shc0=PM.mcstr // 8 - 8)
    if fx.const_expr(SP.x8cw):   # (band-mid x8cw) the x8 publishers count their rows on the layer's x8 word (x8_flag / x8_pub, routed rows via crr too); the x8 waits poll it with one lane.
        x8c_plan_check(SP, PM.mcnt, PM.mcstr, DRS, TR)   # (build time: the counter slot exists; every row counted exactly once)
        cr = dict(cr, x8ca=plog(PM.mcnt) + i64(Ly) * PM.mcstr + i64((PM.mcstr // 8 - 8 + MS.X8C_WORD) * 8), mep=tep + 1)   # (the target: word shc0 + 7; a draft layer: the same word of its own slot Ly)
    S.iprefetch(16, nl=31)
    shc, rr_, ss_ = MS.rslot(b)
    # (cN sgspread) the target past 16 rows: the shared UG's SHT = 72 tiles one a worker -- the 16 shared CTAs (tiles 0..15) and the routed CTAs past CTAS_R - (SHT - NSC) (tiles 16..71, after their union UG),
    # the draft's S5 layout; the udir path only (its routed CTAs always run the worker)
    SGS = SP.sgs   # (width plan: target, TR > 16, ids, udir)
    SGD = wg_sgdrf_E(E, TR, DRS) and moe_ids == "ids" and MS.udir_ok(TR, TR * RTOPK)   # (cN sgdrf) the draft layers' shared UG through _shared_ug_one (runtime bit SGDRFSW); (band-mid) wg_sgdrf: up to target width sgdrf_max
    if fx.const_expr(SP.x8g and TR <= 14):   # (band-narrow x8g, x8g_min < 15) x8split below 15 rows: the shared UG's B from the global x8 (moe._shared_ug_pass reads the key's presence; past 14 rows it does anyway, so a default build's dict is unchanged)
        cr = dict(cr, x8g=1)
    if shc:   # the shared expert's UG (all rows), then (6 of them) the FFN mix sums + Sinkhorn
        if fx.const_expr(SP.x8g):   # (x8split; width plan x8g: rows >= x8g_min, default 15 = TR > 14) this shared CTA's own rows jsh + 16 q only (the rows it flags)
            FS.x8_self_split(dict(t=t, w=w, l=l, sm=sm + FLO, x1g=plog(PM.x1f), part2=plog(PM.p2f), nw=ltab(fp, Ly, "nw")(),
                                  norm_eps=D.RMS_EPS, x8=fptr(fp, "fx8"), xs=fptr(fp, "fxs"), jsh=b - MS.SC0, **fpf), TR)
        else:
            FS.x8_self(dict(t=t, w=w, l=l, sm=sm + FLO, x1g=plog(PM.x1f), part2=plog(PM.p2f), nw=ltab(fp, Ly, "nw")(),
                            norm_eps=D.RMS_EPS, **({"x8": fptr(fp, "fx8"), "xs": fptr(fp, "fxs")} if TR > 14 else {}), **fpf), TR)
        jsh = b - MS.SC0
        ip = jsh * MS.NRC
        if (jsh < TR) & ((ip < MS.SC0).select(ip, ip + MS.NSC) >= FS.RCTA0):   # a row whose (r, 0) CTA routes: its x8 out
            if fx.const_expr(not SP.x8g):
                MS.x8_pub(cr, jsh, jsh)   # from here (x8_self: every row already in LDS)
            else:   # (c4) the rows are global already (x8_self): the flag only; rows 16.. are this CTA's too
                MS.x8_flag(cr, jsh)
        if fx.const_expr(TR > 16):
            if jsh + 16 < TR:
                MS.x8_flag(cr, jsh + 16)
        for q_ in range_constexpr(2, (TR + 15) // 16):   # (c16) TR > 32: rows 32.. are this CTA's too (the 16 shared CTAs, 16 rows apart), else their flags never come and the UG's flag wait times out
            if jsh + 16 * q_ < TR:
                MS.x8_flag(cr, jsh + 16 * q_)
        if fx.const_expr(SP.x8g):   # (x8split) the shared UG reads every row: all TR row flags (their own CTAs' x8), then the WGP$ dropped
            if fx.const_expr(SP.x8cw):   # (band-mid x8cw) ONE lane on the layer's x8 counter (= TR: every row published), its acquire; the barrier broadcasts
                MS.x8c_wait(cr, TR)
            else:
                hx.wait_flags(cr["xflag"], TR, cr["xtag"], w, l, 10, backoff=True)   # (wave 0 only, one peek a flag a lane, the owners' cold back-off)
                if t < 32:
                    hx.acquire_se()
            hx.bar()
        if fx.const_expr(SGS):   # (cN sgspread) this shared CTA's one tile (jsh), its token groups sharing a weight pass
            if lfl(SGSW_BIT):   # (cN sgsw) runtime: the layer table's bit (YF_SGSW=0 clears it): off = the original path, the code of BOTH paths is in the ELF
                MS.shared_ug(dict(cr, sg1=1, **sg3kw), b - MS.SC0, TR)
            else:
                MS.shared_ug(cr, b - MS.SC0, TR)
        else:
            if fx.const_expr(SGD):   # (cN sgdrf) the draft's shared CTAs: one tile each, the token groups through _shared_ug_one (3 a weight pass), not a pass a group
                if lfl(SGDRFSW_BIT):
                    MS.shared_ug(dict(cr, sg1=1, **sg3kw), b - MS.SC0, TR)
                else:
                    MS.shared_ug(cr, b - MS.SC0, TR)
            else:
                MS.shared_ug(cr, b - MS.SC0, TR)
        if (b >= MS.SC0 + 6) & (b < MS.SC0 + 6 + FS.NL1):
            FS.mix_l1(dict(t=t, part2=plog(PM.p2f), part3=plog(PM.p3f), cnt2=lc + i64(LY.MIX_POST), cnt3=lc + i64(LY.MIX_L1), TR=TR, **_l1v4_kw(SP, lfl, lfl_off)),
                      b - (MS.SC0 + 6))
            if fx.const_expr(PASSES(TR) == 1):   # (one pass: the c1 code, unchanged)
                if b == MS.SC0 + 6 + FS.NL1 - 1:
                    FS.sinkhorn2(dict(t=t, w=w, l=l, sm=sm + FLO + 160000, part3=plog(PM.p3f), hsc=ltab(fp, Ly, "hsc")(),
                                      hbs=ltab(fp, Ly, "hbs")(), npre=fptr(fp, "npre"), npost=fptr(fp, "npost"),
                                      ncomb=fptr(fp, "ncomb"), rms_eps=D.RMS_EPS, hc_eps=1e-6,
                                      cnt3=lc + i64(LY.MIX_L1), done=lc + i64(LY.SINK_DONE), TR=TR))
        if fx.const_expr(PASSES(TR) > 1):
            assert MS.SC0 + 6 + FS.NL1 - PASSES(TR) >= MS.SC0   # (the Sinkhorn passes' CTAs: shared CTAs)
            for skp in range_constexpr(PASSES(TR)):   # the Sinkhorn by pass: pass skp on CTA SC0 + 6 + NL1 - 1 - skp
                if b == MS.SC0 + 6 + FS.NL1 - 1 - skp:
                    FS.sinkhorn2(dict(t=t, w=w, l=l, sm=sm + FLO + 160000, part3=plog(PM.p3f), hsc=ltab(fp, Ly, "hsc")(),
                                      hbs=ltab(fp, Ly, "hbs")(), npre=fptr(fp, "npre"), npost=fptr(fp, "npost"),
                                      ncomb=fptr(fp, "ncomb"), rms_eps=D.RMS_EPS, hc_eps=1e-6,
                                      cnt3=lc + i64(LY.MIX_L1), done=lc + i64(LY.SINK_DONE), TR=TR, sk_pass=skp))
        if fx.const_expr(SP.b6):   # (band-mid B6) this shared CTA's share of the worker tiles, early (its x8 rows waited above): tiles NSC + jsh + NSC k
            if _b6_early(SP, lfl, lfl_off):   # (b6_lfl A/B builds: also lflags 30 set)
                _b6_shared(dict(cr, sg1=1, **sg3kw), b - MS.SC0, TR)
    else:
        crr = dict(cr, row=fx.min(rr_, fx.Int32(TR - 1)))
        if rr_ < TR:
            if (ss_ == 0) & (b < FS.RCTA0):   # the row's x8 to global for the union UG (one CTA a row: the LDS row is
                MS.f0_row(crr, rr_)          # read by nothing else; a router CTA's row: the shared CTA's)
                MS.x8_pub(crr, rr_)
            MS.shdn_prefetch(crr, ss_)
        # every row's top-k (wave r = row r) and the expert union (each (expert, group) of the UG once, its rows as N):
        # the union's lists initialized while the scores are on their way (the barrier: a router CTA's last reads of its
        # partials share the LDS), each pick counted by its top-k lane (no reload, no barrier between)
        UD = moe_ids == "ids" and MS.udir_ok(TR, TR * RTOPK)
        # (rtk, udir) one CTA (FS.TKCTA) runs the top-k on the score words as they land (scores_batch polls their tags:
        # no router flags) and publishes the picks; every other routed CTA takes them (FS.topk_take: one pick hop, no
        # score reads / selection of its own) -- the same picks, weights and counts (bit for bit). Single-GPU fixture
        # (CT_RTOPK 11-23, NOPSEP cold I$): the UG entry, latest CTA, -2.4 us a layer.
        if fx.const_expr(RTK):
            assert TR * RNE * 8 <= PM.score_max
            hx.bar()
            MS.union_init(crr)
            hx.bar()
            tkg = plog(PM.tkg) + i64(par) * (8 * PM.tkcs)   # (tkgrp) 8 copies x tkcs B (c1: 640) a parity (plog_map)
            if fx.const_expr(SP.wtp and SGS and not SP.b6):   # (wtp, ug-round-impl) a routed SGS worker (routed index CTAS_R - 56 ..) runs its shared tile here, in the wait for the picks: the x8 rows (every row flag / the x8 counter) are ready ~20 us before the take ends (elsp1 TR66..78); the same call, dict and tile as after the union UG below (bit for bit), so the layer no longer ends one tile past the union
                if _wtp_early_cond(E, lfl, rr_ * MS.NRC + ss_ >= MS.CTAS_R - (MS.SHT - MS.NSC)):
                    if fx.const_expr(SP.x8cw):   # (as the shared CTAs: one lane on the x8 counter, its acquire)
                        MS.x8c_wait(crr, TR)
                    else:
                        hx.wait_flags(crr["xflag"], TR, crr["xtag"], w, l, 10, backoff=True)
                    if t < 32:   # (the x8 rows are rewritten every layer at the same addresses: the WGP$ dropped before the tile's B reads)
                        hx.acquire_se()
                    hx.bar()
                    crw = dict(crr, udir=1, rne=RNE, **(dict(mcnt=plog(PM.mcnt) + i64(Ly) * PM.mcstr, mep=tep + 1, shc0=PM.mcstr // 8 - 8) if (PM.mcnt != 0 and not DRS) else {}))
                    MS.shared_ug(dict(crw, s5rw=1, sg1=1, **sg3kw), MS.NSC + (rr_ * MS.NRC + ss_ - (MS.CTAS_R - (MS.SHT - MS.NSC))), TR)
                    hx.bar()   # (the tile's LDS rings / partials done before the take writes the picks)
            if fx.const_expr(PASSES(TR) == 1):   # (one pass: the c1 code, unchanged)
                if b == FS.TKCTA:
                    tkb = [hx.gload(ltab(fp, Ly, "gbias")() + i64(l + 32 * i) * 4, fx.Float32) for i in range(RNE // 32)]
                    FS.topk_v3(dict(t=t, b=b, w=w, l=l, sm=sm + FLO, scores=(fptr(fp, "plog") if PM.scr == 0 else plog(PM.scr)), gbias=ltab(fp, Ly, "gbias")(),
                                    tag=hx.epoch32(tep, Ly, 1), ne=RNE, ktop=RTOPK, bias=tkb, ucnt=1),
                               TR, MS.O_PID, MS.O_WTS, True)
                    hx.bar()   # (tkgrp) every row wave's picks in LDS
                    tg_ = hx.epoch32(tep, Ly, 1)
                    NPK = TR * RTOPK
                    for i_ in range_constexpr((-(-NPK // 8) * 8 + 31) // 32):   # (tkgrp) wave w: copy w, lane i -> pick pair i, 8 lanes a line
                        pi_ = l + 32 * i_
                        if pi_ < -(-NPK // 8) * 8:
                            pc_ = fx.min(pi_, fx.Int32(NPK - 1))
                            pv_ = fx.Vector.from_elements([hx.lload(sm + FLO + MS.O_PID + pc_ * 4, fx.Int32), tg_,
                                                           hx.lload(sm + FLO + MS.O_WTS + pc_ * 4, fx.Int32), tg_], fx.Int32)
                            hx.gstore_b128_dev(tkg + i64(w * PM.tkcs) + i64(pi_) * 16, pv_)
                    if fx.const_expr(SP.tklane):   # (cN C1 tklane) copy w's stores drained, one arrival on its counter (count 1: one top-k CTA)
                        assert PM.mcnt != 0 and MS.c1_slot_ok(PM.mcstr), ("tklane: the top-k counters need the MID-counter slot", TR)
                        MS.tkc_publish(dict(l=l, tkc=plog(PM.mcnt) + i64(Ly) * PM.mcstr + i64(MS.TKC_OFF) + i64(w * 8), mep=tep + 1))
                else:
                    if fx.const_expr(SP.tklane):   # (cN C1 tklane) wave 0 lane 0 waits copy b % 8's counter, then one read of the picks
                        FS.topk_take(dict(w=w, l=l, sm=sm + FLO, tkpub=tkg + i64((b % 8) * PM.tkcs), tag=hx.epoch32(tep, Ly, 1), tkc=plog(PM.mcnt) + i64(Ly) * PM.mcstr + i64(MS.TKC_OFF) + i64((b % 8) * 8), mep=tep + 1, tkn=1,
                                          **({"tk8": 1} if SP.tk8 else {})), TR * RTOPK, MS.O_PID, MS.O_WTS)
                    else:
                        FS.topk_take(dict(w=w, l=l, sm=sm + FLO, tkpub=tkg + i64((b % 8) * PM.tkcs), tag=hx.epoch32(tep, Ly, 1), **({"tk8": 1} if SP.tk8 else {})), TR * RTOPK, MS.O_PID, MS.O_WTS)   # (tkgrp) copy b % 8
            else:
                NTK = PASSES(TR)   # the top-k by pass: pass p (rows 8p ..) on CTA TKCTA + p
                assert FS.TKCTA + NTK <= FS.RCTA0, (TR, NTK)
                NPK = TR * RTOPK
                tg_ = hx.epoch32(tep, Ly, 1)
                for tkp in range_constexpr(NTK):
                    if b == FS.TKCTA + tkp:
                        tkb = [hx.gload(ltab(fp, Ly, "gbias")() + i64(l + 32 * i) * 4, fx.Float32) for i in range(RNE // 32)]
                        FS.topk_v3(dict(t=t, b=b, w=w, l=l, sm=sm + FLO, scores=(fptr(fp, "plog") if PM.scr == 0 else plog(PM.scr)), gbias=ltab(fp, Ly, "gbias")(),
                                        tag=tg_, ne=RNE, ktop=RTOPK, bias=tkb, tk_pass=tkp),
                                   TR, MS.O_PID, MS.O_WTS, True)
                        hx.bar()   # (tkgrp) this pass's row waves' picks in LDS
                        P0 = tkp * 8 * RTOPK                                          # (a multiple of 8: 48 a pass at TOPK 6)
                        P1 = -(-NPK // 8) * 8 if tkp == NTK - 1 else (tkp + 1) * 8 * RTOPK   # (the last pass pads to 8 as before)
                        for i_ in range_constexpr((P1 - P0 + 31) // 32):   # (tkgrp) wave w: copy w, lane i -> pick pair P0 + i
                            pi_ = l + 32 * i_ + P0
                            if pi_ < P1:
                                pc_ = fx.min(pi_, fx.Int32(NPK - 1))
                                pv_ = fx.Vector.from_elements([hx.lload(sm + FLO + MS.O_PID + pc_ * 4, fx.Int32), tg_,
                                                               hx.lload(sm + FLO + MS.O_WTS + pc_ * 4, fx.Int32), tg_], fx.Int32)
                                hx.gstore_b128_dev(tkg + i64(w * PM.tkcs) + i64(pi_) * 16, pv_)
                        if fx.const_expr(SP.tklane):   # (cN C1 tklane) this pass's part of copy w drained, one arrival on its counter (NTK passes a copy)
                            assert PM.mcnt != 0 and MS.c1_slot_ok(PM.mcstr), ("tklane: the top-k counters need the MID-counter slot", TR)
                            MS.tkc_publish(dict(l=l, tkc=plog(PM.mcnt) + i64(Ly) * PM.mcstr + i64(MS.TKC_OFF) + i64(w * 8), mep=tep + 1))
                        hx.bar()   # (the LDS pick slots are re-written by the take below)
                # every routed CTA (the top-k CTAs too: their union needs every row's picks) takes the published picks
                if fx.const_expr(SP.tklane):   # (cN C1 tklane) wave 0 lane 0 waits copy b % 8's counter to NTK, then one read of the picks
                    FS.topk_take(dict(w=w, l=l, sm=sm + FLO, tkpub=tkg + i64((b % 8) * PM.tkcs), tag=hx.epoch32(tep, Ly, 1), tkc=plog(PM.mcnt) + i64(Ly) * PM.mcstr + i64(MS.TKC_OFF) + i64((b % 8) * 8), mep=tep + 1, tkn=NTK,
                                      **({"tk8": 1} if SP.tk8 else {})), TR * RTOPK, MS.O_PID, MS.O_WTS)
                else:
                    FS.topk_take(dict(w=w, l=l, sm=sm + FLO, tkpub=tkg + i64((b % 8) * PM.tkcs), tag=hx.epoch32(tep, Ly, 1), **({"tk8": 1} if SP.tk8 else {})), TR * RTOPK, MS.O_PID, MS.O_WTS)   # (tkgrp) copy b % 8
        else:
            tkb = [hx.gload(ltab(fp, Ly, "gbias")() + i64(l + 32 * i) * 4, fx.Float32) for i in range(RNE // 32)]   # (before the scores)
            if fx.const_expr(moe_ids == "ids"):
                hx.bar()
                MS.union_init(crr)
            if fx.const_expr(FS.RFLAG):   # every router CTA's scores landed (wave 0: the NRC flags)
                hx.wait_flags(plog(PM.rfl) + i64(par) * 1024, FS.NRC, hx.epoch32(tep, Ly, 1), w, l, 12, backoff=True)
            if fx.const_expr((moe_ids == "ids") or FS.RFLAG):
                hx.bar()
            FS.topk_v3(dict(t=t, b=b, w=w, l=l, sm=sm + FLO, scores=(fptr(fp, "plog") if PM.scr == 0 else plog(PM.scr)), gbias=ltab(fp, Ly, "gbias")(),
                            tag=hx.epoch32(tep, Ly, 1), ne=RNE, ktop=RTOPK, bias=tkb, **(dict(ucnt=1) if moe_ids == "ids" else {})),
                       TR, MS.O_PID, MS.O_WTS, moe_ids == "ids")
        if fx.const_expr(UD):   # (udir) the x8 row flags by wave 7 (idle in the top-k); the UG starts at this barrier
            if fx.const_expr(SP.x8cw):   # (band-mid x8cw) lane 0 of the same idle wave waits the layer's x8 counter (one word), its acquire; the UG's entry barrier broadcasts
                MS.x8c_wait(crr, TR, 32 * MS.udir_wait_wave(TR))
            else:
                hx.wait_flags(crr["xflag"], TR, crr["xtag"], w - MS.udir_wait_wave(TR), l, 10)
            crr = dict(crr, udir=1, rne=RNE)
            if fx.const_expr(PM.mcnt != 0 and not DRS):   # (cN midcnt) the MID arrival counters: the producers release a finished group after its puts are acknowledged
                crr = dict(crr, mcnt=plog(PM.mcnt) + i64(Ly) * PM.mcstr, mep=tep + 1, shc0=PM.mcstr // 8 - 8)
            if fx.const_expr(SP.dmid):   # (width plan: draft, udir, mcnt) (cN dmid) the draft's producers (ug_union, the helpers' ug_union_help) release too, behind the runtime bit
                crr = dict(crr, mcnt=plog(PM.mcnt) + i64(Ly) * PM.mcstr, mep=tep + 1, dm=lfl(DMIDSW_BIT))
        hmx = (b >= FS.RCTA0) & (b - FS.RCTA0 < (MS.SC0 + MS.NRC - 1) // MS.NRC + MS.NSC + NTKM)   # (S1 m2de) a helper mix's CTA (router-union f: + the top-k CTAs' columns)
        if hmx:
            hx.wait_storecnt0()
        hx.bar()
        if hmx & (t == 0):
            hx.atomic_add(lc + i64(LY.MIX_POST), 1)
        if fx.const_expr(not UD):
            MS.moe_union(crr, moe_ids == "ids")
            MS.ug_union(crr, rr_ * MS.NRC + ss_, TR)
        else:   # (udir) the helpers out for the UG's second round (ug_union_help, part 1); the first round here
            if hx.wave_s() == 0:
                hx.nb_wake(E["HWOFF"], Ly - E["L0"] + 1)
            crr_u = dict(crr, u16=1, lazy=SP.lazy, **(dict(stripe=lfl(STRIPESW_BIT)) if wg_stripe_E(E, TR, DRS) else {}), **(dict(ugc=lfl(UGCSW_BIT)) if SP.ugc else {}))
            if fx.const_expr(SP.uet):   # (uet, width plan: both paths, lflags 17 picks; the same bit in part 1's readers)
                if fx.const_expr(E["P"].uet_lfl):   # (uet_lfl: the same-ELF A/B form; default the table path only)
                    if lfl(UETSW_BIT):
                        MS.ug_union(dict(crr_u, uet=1, **({"uetchk": 1} if E["P"].uet_chk else {})), rr_ * MS.NRC + ss_, TR)
                    else:
                        MS.ug_union(crr_u, rr_ * MS.NRC + ss_, TR)
                else:
                    if fx.const_expr(SP.ugfix):   # (cN C1 ugfix / ugq) the quads as workers (no CTA barrier a round); ugq: past the striped prefix the groups from the layer's queue word
                        assert PM.mcnt != 0 and MS.c1_slot_ok(PM.mcstr) and "mcnt" in crr_u and not E["P"].uet_chk, ("ugfix: the target's mcnt + uet path", TR)
                        MS.ug_union_q(dict(crr_u, uet=1, **(dict(ugq=plog(PM.mcnt) + i64(Ly) * PM.mcstr + i64(MS.UGQ_OFF)) if SP.ugq else {})), rr_ * MS.NRC + ss_, TR)
                    else:
                        MS.ug_union(dict(crr_u, uet=1, **({"uetchk": 1} if E["P"].uet_chk else {})), rr_ * MS.NRC + ss_, TR)
            else:
                MS.ug_union(crr_u, rr_ * MS.NRC + ss_, TR)   # (cN stripe, wide target only; band-mid: wg_stripe) (ugc: width plan wg_ugc, the target's group-slot cache)
            if fx.const_expr(RTOPK != FS.TOPK):   # (S5 h24) draft: routed CTAs 184..239 each run one shared UG tile (the tiles past the shared CTAs': SHT - NSC of them, the last CTAS_R)
                if rr_ * MS.NRC + ss_ >= MS.CTAS_R - (MS.SHT - MS.NSC):
                    if fx.const_expr(SGD):   # (cN sgdrf) the draft's routed workers: the same, behind the runtime bit
                        if lfl(SGDRFSW_BIT):
                            MS.shared_ug(dict(crr, s5rw=1, sg1=1, **sg3kw), MS.NSC + (rr_ * MS.NRC + ss_ - (MS.CTAS_R - (MS.SHT - MS.NSC))), TR)
                        else:
                            MS.shared_ug(dict(crr, s5rw=1), MS.NSC + (rr_ * MS.NRC + ss_ - (MS.CTAS_R - (MS.SHT - MS.NSC))), TR)
                    else:
                        MS.shared_ug(dict(crr, s5rw=1), MS.NSC + (rr_ * MS.NRC + ss_ - (MS.CTAS_R - (MS.SHT - MS.NSC))), TR)
            if fx.const_expr(SGS and (not SP.b6 or SP.b6lfl) and _wtp_late_on(E, SP)):   # (wtp delivery form: the tile ran before the take, no late call compiled) (band-mid B6: with b6 every worker tile ran early on the shared CTAs) (cN sgspread) the target (not the draft: SGS needs RTOPK == TOPK): the same routed workers (tiles 16..71), after their union UG; B from the global x8 (every row flag waited at the UG's entry)
                if _sgs_late_cond(E, SP, lfl, lfl_off, rr_ * MS.NRC + ss_ >= MS.CTAS_R - (MS.SHT - MS.NSC)):   # (cN sgsw) the workers run only while the layer's switch bit is set (wtp's A/B form: and while WTPSW is clear); without wtp exactly the old condition
                    if t < 32:   # (the x8 rows are rewritten every layer at the same addresses: the WGP$ dropped before the tile's B reads, as the x8split shared CTAs do)
                        hx.acquire_se()
                    hx.bar()
                    MS.shared_ug(dict(crr, s5rw=1, sg1=1, **sg3kw), MS.NSC + (rr_ * MS.NRC + ss_ - (MS.CTAS_R - (MS.SHT - MS.NSC))), TR)
