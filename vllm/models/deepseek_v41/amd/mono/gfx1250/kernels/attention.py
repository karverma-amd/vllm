# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Ported from ROCm/ATOM e136fee24 (pull request 4540): atom/models/deepseek_v41/mono/gfx1250/kernels/attention.py
# ruff: noqa
# fmt: off
"""The attention stages of the step kernel as device functions (each AST-rewritten so runtime if / while lower to scf
ops): A (wqkv_a GEMV over the K halves, the cluster sum, q / kv quantization), kv (kv norm, RoPE, the window ring row),
C (wq_b, RoPE), D (sparse attention over the selected and window keys), E (wo_a), F (wo_b in a 4-CTA cluster) and the TP
all-reduce of its output (tp_allreduce). Handoffs: device.handoff (counters: layout).

`c` is a plain dict of traced values / trace-time constants:
  t b w l sm (Int32)  TR MT RPC QV o SMEM (python)  scale (Float32)
  pointers (Int64): x8 xs wqkv wqkv_s qnw kvnw wqb wqb_s kv sel sink rcos rsin woa woa_s wob wob_s qkv_part qkv ss qr8 qrs
                    kvn q apart aml o8 os y8 ys ypart out opart (layer-specific ones already offset by the caller)
  stx(addr, val): the exchange store (plain, or device-scope for fence-free handoffs)
"""
from __future__ import annotations


import os

import flydsl.expr as fx
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl._mlir.dialects import llvm
from flydsl.expr import gpu, range_constexpr
from flydsl.expr import math as fmath

from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import device as hx
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels.rows import MRW, PASSES, TPTG, rowoff
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import dims as D
from vllm.models.deepseek_v41.amd.mono.gfx1250.plan import width_plan as WP   # (width plan P3a: the process constants, read once by the plan)

T, HID, QL, KVD = D.T_MAX, D.HID, D.Q_RANK, D.KV_DIM
SS_LAYER_F32 = 2 * T   # per-layer ss region (f32 words): the q / kv sums of squares [2][T]
NQKV = QL + KVD
H, HD = D.HEADS, D.KV_DIM
HPAD = 16   # a query row's heads as WMMA M rows: H heads, the rest of the 16-row tile padding (ragged tile: TP8's 8 heads; the padded rows duplicate the last head's q, are never stored)
assert H <= HPAD and HPAD % H == 0 or H == HPAD
NQ = H * HD
NJ = NQ // (16 * D.CTAS)   # wq_b's 16-column N tiles a CTA (TP4: 2, TP8: 1: every wave's tile index clamped, the idle waves repeat tile 0)
assert NJ * 16 * D.CTAS == NQ and NJ in (1, 2)
G, OR = D.GROUPS, D.O_RANK   # wo_a groups a rank, each OR out rows
NWOA, KWOA = G * OR, 8 * HD   # (a group: 8 heads x HD)
KQB = NWOA // 4   # wo_b's K a quarter wave (TP4: 512)
NSB = KQB // 128   # its K128 steps (TP4: 4)
THREADS, CTAS = D.THREADS, D.CTAS
REQ, ROWS, KEYS, CL, POOL, KP = D.MAX_REQ, D.ROWS_PER_REQ, 640, D.CL, 2048, 64
KC = KEYS // CL
QKB = 4   # (qkb) the QK loop's LDS operand loads issued together a batch (HD // 32 = 16 steps)
assert (HD // 32) % QKB == 0
# the product's KV geometry (attention.py _keys / _key_row): a row's keys = its selected rows, then its window ring rows;
# per-token kv_len mask, absolute pool rows, the ring-row KV write
KG_TOPK = 512    # sel row stride (index_plan TOPK)
KG_RING = 133    # ring_slots (window 128 + 5): set by the build from the cache geometry (the runner checks it against the cache geometry)
KG_ROW = 512     # pool row stride in bf16 elements (geometry.row_bytes / 2)
# FP4 KV (geometry.packed: every source its own [rows, data] then [rows, scale] planes, cache.main_view / ring_view):
# a main pool row is E2M1 x 512 + an E4M3 a 16 dims, a window ring row MXFP8 (E4M3 x 512 + an E8M0 a 32 dims)
KG_MAIN_DATA, KG_MAIN_SCALE = 256, 32
KG_WIN_DATA, KG_WIN_SCALE = 512, 16
KG_MAIN_FP4_BYTES, KG_WIN_FP8_BYTES = KG_MAIN_DATA + KG_MAIN_SCALE, KG_WIN_DATA + KG_WIN_SCALE
KMETA = 4   # kmeta words a token: first, count, (table offset), base
# vLLM's KV (kv_rec builds): both key sources hold fp8_ds_mla records in blocks (rec_addr) -- a layer's own
# sliding-window cache, its window positions found through the cache group's block table, and its kv source's
# compressed cache, whose records the selection names by slot. kmeta is then a token's window: its first position, its
# length (0: a pad row), its request's block-table row, -.
REC, NOPE, WBLK_SH, REC_FLOOR = D.REC, D.NOPE, D.WBLK_SH, D.REC_FLOOR   # (the cache formats: dims)
KG_REC_SLOT = REC + 16   # a staged record in LDS: its data bytes, then its 8 scale bytes (16 B copied)
KG_STG = max(KG_WIN_FP8_BYTES, KG_REC_SLOT)   # LDS bytes a staged key row
KG_WIN = D.WINDOW + D.DSPARK_W   # the most window keys of a row (the draft's non-causal rows)
WG = CL + 4   # LDS row of the merge weights (16 + 1/den, padded to 16 B)
HP = HD + 8
F32, I32, BF16 = fx.Float32, fx.Int32, fx.BFloat16


NORM_EPS = D.RMS_EPS   # q_norm / kv_norm eps (config.rms_norm_eps)


def rope_ty(c):
    """The element type of the layer's RoPE table."""
    return F32 if kv_rec_of(c) else BF16


def rope_ld(c, which, p, fi, n=1):
    """n cos (which "rcos") or sin ("rsin") values of rotation pairs fi .. at position p (int64), a scalar or an
    n-vector of the table's element type (rope_ty; either converts with .to(F32)). The product's tables are bf16
    [positions][32], one each; vLLM's (kv_rec builds) is one f32 cos_sin_cache [positions][RCS]: a position's 32 cos,
    then its 32 sin, c["rcos"] its base and c["rsin"] its base past the cos."""
    if kv_rec_of(c):
        return hx.gload(c[which] + (p * D.RCS + i64(fi)) * 4, F32, n, align=4)
    return hx.gload(c[which] + (p * 32 + i64(fi)) * 2, BF16, n)


def rope_cs(c, r, fi):
    """cos / sin of rotation pair fi of row r: the product's bf16 cos_cache / sin_cache [pos][32] at the row's position
    rpos[r] (int64)."""
    p = hx.gload(c["rpos"] + i64(r) * 8, fx.Int64)
    return (rope_ld(c, "rcos", p, fi).to(F32),
            rope_ld(c, "rsin", p, fi).to(F32))


def rope_cs16(c, row, f0):
    """pairs f0..f0+15 of row: [4][4] f32 lists (cos, sin)."""
    p = hx.gload(c["rpos"] + i64(row) * 8, fx.Int64)
    cv = rope_ld(c, "rcos", p, f0, 16)
    sv = rope_ld(c, "rsin", p, f0, 16)
    return ([[cv[4 * k + e].to(F32) for e in range(4)] for k in range(4)],
            [[sv[4 * k + e].to(F32) for e in range(4)] for k in range(4)])


def i64(x):
    return fx.Int64(x)


def kv_fp4_of(c):
    """Whether the stage context's build reads its keys as packed rows staged in LDS and decoded there (FP4 KV, or
    vLLM's records: kv_rec_of), not as BF16 pool rows (trace-time; a plain call: a method call on `c` inside a runtime
    if makes the AST rewriter carry `c` as the if's state)."""
    return bool(c.get("kvfp4", False)) or kv_rec_of(c)


def kv_rec_of(c):
    """Whether the stage context's build reads and writes vLLM's caches (trace-time): c["kvrec"] "fp8" -- fp8_ds_mla
    records in both caches -- or "fp4" (kv_rec4_of)."""
    return bool(c.get("kvrec", False))


def kv_rec4_of(c):
    """Whether the build's caches are vLLM's nvfp4_ds_mla family (trace-time): the sliding-window cache holds V4.1
    records (D.REC_WIN_V41 bytes: 512 E4M3 dims with the RoPE dims, then a UE8M0 code a 32 dims) and the compressed
    cache NVFP4 records (D.REC_MAIN_FP4 bytes: 512 E2M1 dims, then an E4M3 scale a 16 dims) -- the encodings of the
    kernel's FP4 KV (a window row MXFP8, a main row FP4), a record's data and scales adjacent where FP4 KV keeps them
    in two planes, so a staged record is byte for byte FP4 KV's staged row."""
    return c.get("kvrec", False) == "fp4"


def row_addr(base, stride, shift, slot, rowb):
    """The byte address of record `slot` of a cache of `rowb`-byte records at `base`: its block slot >> shift starts at
    base + block * stride (bytes), its records adjacent (a V4.1 / NVFP4 record keeps its scales after its values)."""
    return base + i64(slot >> shift) * stride + i64((slot & ((I32(1) << shift) - 1)) * rowb)


def rec_addr(base, stride, shift, slot):
    """(data, scales) byte addresses of record `slot` of a packed fp8_ds_mla cache at `base`: its block slot >> shift
    starts at base + block * stride (bytes: the cache tensor's stride(0), a padded page); the block's 1 << shift records
    of REC bytes come first, then 8 scale bytes a record."""
    one = I32(1) << shift
    off = slot & (one - 1)
    page = base + i64(slot >> shift) * stride
    return page + i64(off * REC), page + i64(one * REC + off * 8)


def rec_code(amax):
    """The UE8M0 code of a record's 64-block of largest magnitude `amax`: the biased exponent of the smallest power of
    two >= max(amax, REC_FLOOR) / 448, the quotient rounded to nearest (r = RN(1 / 448), one fma residual: the IEEE
    division; records.code_of on the host)."""
    x = fx.max(amax, F32(REC_FLOOR))
    q = x * F32(1.0 / 448.0)
    q = F32(fmath.fma(F32(fmath.fma(F32(0.0) - q, F32(448.0), x)), F32(1.0 / 448.0), q))
    bits = q.bitcast(I32)
    return ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).select(I32(1), I32(0))


def rec_lane8(xr):
    """A window record's NoPE share of a lane: its 8 adjacent dims (f32 of BF16 values, 8 lanes a 64-dim block) -> (the
    block's UE8M0 code, 2 words of E4M3 bytes: clamp(x * 2^(127 - code), +-448), RNE)."""
    am = abs(xr[0])
    for e in range(1, 8):
        am = fx.max(am, abs(xr[e]))
    for o in range(3):
        am = fx.max(am, am.shuffle_xor(1 << o, 32))
    code = rec_code(am)
    inv = inv_pow2(code)
    cl = [fx.min(fx.max(xr[e] * inv, F32(-448.0)), F32(448.0)) for e in range(8)]
    return code, [hx.cvt_pk_fp8_w(hx.cvt_pk_fp8_w(0, cl[4 * h], cl[4 * h + 1], False), cl[4 * h + 2], cl[4 * h + 3], True)
                  for h in range(2)]


def win_slot(c, breq, pos):
    """The slot of position `pos` in the layer's sliding-window cache, through request row `breq` of its cache group's
    block table (int32 [requests][wbts], WBLK tokens a block)."""
    blk = hx.gload(c["wbt"] + i64(breq * c["wbts"] + (pos >> WBLK_SH)) * 4, I32)
    return (blk << WBLK_SH) + (pos & ((1 << WBLK_SH) - 1))


# (12-07: rpc3_1p is a build parameter, WidthPlan.rpc3_1p; every geometry call below takes D's geometry knobs explicitly as dg (WP.DGeom): no process constant)   # (width plan: YF_RPC3_1P read once by the plan at import) (band-mid rpc3_1p, default ON since 12-07: m42jmp 5/5, m42gsm GSM 197/200 needle 3/3 garbage 0, mdR ABBA TR36 -6.3 % / TR42 -4.8 %; YF_RPC3_1P=0 = off) read ONCE at import (a process constant, never set by a build): step.build puts it in the JIT key


RPC3_1P_MAX = 42   # (band-mid, mdR ABBA 12-07 ct4, 4 D / 4 R valid arms, g1 + gates ac88b7253, CONST=1) target TR36 -6.3 % (pairs -5.8 / -7.1 / -7.9 / -3.0), TR42 -4.8 % (-0.2 / -6.7 / -5.2 / -5.0), TR48 +2.7 % (+1.0 / -0.8 / +4.7 / +2.4): the one RPC 3 pass pays off where the second RPC 2 pass was nearly empty (2 / 5 live clusters), not at TR48 (8 live clusters); untouched widths within +-1.5 %


def wg_rpc3_1p(rows, seg, on):
    """(band-mid rpc3_1p, named width predicate) D in ONE pass with RPC 3 at 30 < rows <= RPC3_1P_MAX = 42 (ncl = ceil(rows / 3) = 11..14; 48 measured slower) instead of two passes with
    RPC 2 (ncl 16..24: TR36's second pass has 2 live clusters, TR42 5, TR48 8). BOTH segments by their own rows (D's geometry is the rows': the target's TR, the
    draft's TRD 35 / 40 at TR 42 / 48). ON by default since 12-07 (YF_RPC3_1P=0: off). 49..64 gain nothing (RPC 3 still needs two passes there)."""
    return WP.wg_rpc3_1p(rows, seg, on)   # (width plan: the predicate lives in the plan)


def wg_d1w(rows, seg, on):
    """(band-mid R6 d1w, named width predicate; the rule is the plan's WP.wg_d1w) D's softmax with a qv row's 5 threads inside ONE wave (6 rows a
    wave, lanes 30 / 31 idle): the row max by 5 lane gathers in the old order and no CTA barrier b6. Needs QV <= 48 (RPC <= 3). The kernel reads the
    segment's resolved value c["d1w"] (SegPlan.d1w; build parameter d1w, YF_D1W, default off)."""
    return WP.wg_d1w(rows, seg, on)


def wg_d1p(rows, seg, dg):
    """(attn-d-onepass d1p, named width predicate; the rule is the plan's WP.wg_d1p over dg = the build's WP.DGeom: d1p_min / d1p_rows / rpc3_1p)
    D's two blocks of a CTA on ONE row cluster: where D runs two passes in the A16 form (NG 2, every CTA a D CTA: ncl 17..32), hardware cluster h
    takes row clusters 2 h, 2 h + 1 (CTAs k < 8 / k >= 8 of it) and CTA k runs key segments 2 (k % 8), 2 (k % 8) + 1 of its row cluster as its two
    blocks -- instead of row clusters h, h + 16 with segment k. So the CTA's rows are the same in both blocks: one q copy, one ids chain (both
    blocks' pool rows at entry), and block 1's key rows are fetched (async, the raw stage) right after block 0's decode, under block 0's QK /
    softmax / PV. Partial slots (row cluster, segment), the merge, the D flags and E4 unchanged. Both segments by their own rows (d1p_rows: the
    target's TR = 6 n and the drafts' TRD = 5 n differ but at 30 / 60)."""
    return WP.wg_d1p(rows, seg, dg.d1p_min, dg.d1p_rows, dg.rpc3_1p)


def wg_d1m(rows, seg, dg):
    """(attn-d-onepass d1m; the rule is the plan's WP.wg_d1m over dg) the two-pass A16 D's pass-0 row clusters of the two-pass hardware clusters
    merged by the CTAs idle in pass 1 (tagged device flags, a one-lane wait), at most WP.D1M_CAP merges an idle CTA; not with d1p."""
    return WP.wg_d1m(rows, seg, dg.d1m, dg.rpc3_1p, wg_d1p(rows, seg, dg))


def wg_d1e(rows, seg, dg):
    """(attn-d-onepass d1e; the rule is the plan's WP.wg_d1e over dg) the two-pass A16 D with the pass-0 row clusters merged by their own CTAs
    BEFORE pass 1 (an extra cluster sync), pass 1's ids at pass 0's entry and its key rows fetched under that merge; not with d1p / d1m."""
    return WP.wg_d1e(rows, seg, dg.d1e, dg.rpc3_1p, wg_d1p(rows, seg, dg), wg_d1m(rows, seg, dg))


def _rpc(TR, dg):
    """Rows a D row cluster (TR = the build's row count: the target's, or the draft's TRD). 1 up to 8 rows (c1), 2 up to 64 (ncl <= 32: at most two passes of 16
    clusters: the validated structure), 3 past 64 (ncl 22..32, still two passes; QV 48 = 3 x HPAD; D's LDS 285,552 B, 9.4 KB under RKEEP: lds_map asserts it).
    The RPC 3 code is ADDITIVE (second RoPE / quantize round under const_expr): for TR <= 64 the traced code is the old code, op for op."""
    return WP.rpc(TR, dg.rpc3_1p)   # (width plan: rpc3_1p at 30 < rows <= 42, else 1 / 2 / 3 at <= 8 / <= 64 / past)


def smem_layout(TR, dg):
    """D's LDS layout at TR rows; dg = the build's WP.DGeom (required: carried as L["dg"] into the stages' c)."""
    RPC = _rpc(TR, dg)
    QV = RPC * HPAD
    o, off = {}, 0
    for name, nbytes in (("k", RPC * 48 * HP * 2), ("q", QV * HP * 2), ("s", QV * 48 * 4), ("p", QV * KP * 2),
                         ("m", QV * 4), ("l", QV * 4), ("red", QV * 5 * 4), ("red2", QV * 5 * 4),
                         ("wgt", QV * WG * 4), ("ids", RPC * KC * 4 * (2 if (wg_d1p(TR, "target", dg) or wg_d1e(TR, "target", dg)) else 1)), ("kvl", 16),   # (d1p: both blocks' pool rows; d1e: pass 1's past pass 0's)
                         ("stg", RPC * KC * KG_STG),   # (packed KV) the raw key rows, a KG_STG B slot a key
                         ("kvl1", 16 if wg_d1e(TR, "target", dg) else 0)):   # (d1e) pass 1's rows' kv_len, written in pass 0 (kvl is pass 0's until its softmax)
        o[name] = off
        off += nbytes
    return dict(TR=TR, MT=(TR + 15) // 16, RPC=RPC, QV=QV, o=o, SMEM=off, LDS=off + 512, dg=dg)


DCL = 16   # (c16) D clusters a pass when the rows need more than 15 (TR > 30): D on CTAs 0..DCL*CL-1, passes of DCL row clusters (A16: every CTA)


def d_geom(TR, dg):
    """(c16) D's row clusters and passes. ncl = ceil(TR / RPC) clusters of CL CTAs; ncl <= 15 (TR <= 30): one pass, D on
    CTAs 0 .. ncl*CL-1 (as c1 / c2 / c4). More rows: passes of DCL clusters (CTAs 0 .. DCL*CL-1), a CTA runs NG passes (cluster
    cl = b // CL + DCL * g); the CTAs past the last pass's `last` clusters are D-idle in it (the attention-side mix runs there)."""
    RPC = _rpc(TR, dg)   # (dg: the build's WP.DGeom, required)
    ncl = (TR + RPC - 1) // RPC
    ng = 1 if ncl <= 15 else (ncl + DCL - 1) // DCL
    first = ncl if ng == 1 else DCL
    # AP: the c16 "A+" form (the passes' partials, one cluster sync, _d_back's merges) -- every NG > 1 and RPC 3 at NG 1 (rpc3_1p: the c1 one-pass merge
    # preloads RoPE for QV <= 32 only); RPC <= 2 at NG 1 keeps the c1 code
    if wg_d1p(TR, "target", dg):   # (d1p, lflags switch 11) BOTH CTA maps compiled in, the layer row's bit picks at run time: the geometry
        # (passes, MX0 = the A+ passes' rule, flags, slots) is the A+ one either way, so the mix placement does not move with the bit
        assert ng == 2, (TR, ncl, ng)
        return dict(RPC=RPC, ncl=ncl, NG=ng, DCTA=first * CL, MX0=(ncl - first * (ng - 1)) * CL, AP=True, D1P=True, D1M=False, D1E=False)
    return dict(RPC=RPC, ncl=ncl, NG=ng, DCTA=first * CL, MX0=(ncl - first * (ng - 1)) * CL, AP=(ng > 1 or RPC >= 3), D1P=False,
                D1M=wg_d1m(TR, "target", dg), D1E=wg_d1e(TR, "target", dg))   # (d1m: the geometry is the A+ one; who merges pass 0's row clusters changes)


# ------------------------------------------------------------------ device math
def e8m0_of(amax):
    """code_ceil(max(amax, 1e-10) / 448) clamped to [1, 254] (product MXFP8 scale)."""
    v = fx.max(amax, F32(1e-10)) / F32(448.0)
    bits = v.bitcast(I32)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).select(I32(1), I32(0))
    return fx.max(fx.min(e, I32(254)), I32(1))


def inv_pow2(code):
    return ((I32(254) - code) << 23).bitcast(F32)


def to_e4m3(v):
    v = fx.min(fx.max(v, F32(-448.0)), F32(448.0))
    return hx.cvt_pk_fp8(v) & 0xFF


def bf(x):
    return F32(x).to(BF16)


def rsq(x):
    return F32(hx.intrin(F32.ir_type, "llvm.amdgcn.rsq.f32", [x]))


def expf(x):
    """raw v_exp_f32 (no denormal-range fixup: differs only for results < 2^-126)."""
    return F32(hx.intrin(F32.ir_type, "llvm.amdgcn.exp2.f32", [x * F32(1.4426950408889634)]))


def ld_op(row, kb, l, nt=False):
    p = row + i64(kb) + i64((l // 16) * 16)
    parts = [hx.gload(p + i64(c * 32), I32, 4, nt=nt) for c in range(4)]
    return fx.Vector.from_elements([parts[c][e] for c in range(4) for e in range(4)], I32)


def mx_loop_g(ng, n, fa, fb, D, emit):
    """(cN e4m) ng back-to-back groups of n K128 MXFP8 WMMA steps on ONE operand ring (plain python, unrolled): global step g n + s is group g's step s, its operands fa(g, s) / fb(s); the ring of D pairs is
    refilled across the group boundary, so a group's first loads are in flight while the previous group's last WMMAs run (mx_loop started a ring from empty each group: one load round trip a group). Each group's accumulator
    chain is the same K order 0..n - 1 from zero as mx_loop's (bit-identical); emit(g, acc) after the group's last WMMA. n % D == 0."""
    assert n % D == 0
    tot = ng * n
    A, SA, B, SB = [None] * D, [None] * D, [None] * D, [None] * D
    for i in range(min(D, tot)):
        B[i], SB[i] = fb(i % n)
        A[i], SA[i] = fa(i // n, i % n)
    _sbar()
    c = fx.Vector.filled(8, 0.0, F32)
    for ks in range(0, tot, D):
        for i in range(D):
            st = ks + i
            c = hx.wmma_mx(A[i], SA[i], B[i], SB[i], c)
            if st % n == n - 1:
                emit(st // n, c)
                c = fx.Vector.filled(8, 0.0, F32)
            if st + D < tot:
                A[i], SA[i] = fa((st + D) // n, (st + D) % n)
                B[i], SB[i] = fb((st + D) % n)
                _sbar()
    return c


def mx_loop_g2(ng, n, fa, fbs, D, emit):
    """(e4f3 e4a) mx_loop_g with ONE A ring shared by len(fbs) B operands: each A step feeds one WMMA a B (fbs[j](s): its operands,
    held in registers by the caller); the M groups back to back on the ring (group g's step s = global step g n + s). Each
    accumulator's chain is K order 0..n - 1 from zero; emit(g, [acc_j]) after the group's last step. n % D == 0."""
    assert n % D == 0
    tot = ng * n
    m = len(fbs)
    A, SA = [None] * D, [None] * D
    for i in range(min(D, tot)):
        A[i], SA[i] = fa(i // n, i % n)
    _sbar()
    cs = [fx.Vector.filled(8, 0.0, F32) for _ in range(m)]
    for ks in range(0, tot, D):
        for i in range(D):
            st = ks + i
            for j in range(m):
                Bv, SBv = fbs[j](st % n)
                cs[j] = hx.wmma_mx(A[i], SA[i], Bv, SBv, cs[j])
            if st % n == n - 1:
                emit(st // n, cs)
                cs = [fx.Vector.filled(8, 0.0, F32) for _ in range(m)]
            if st + D < tot:
                A[i], SA[i] = fa((st + D) // n, (st + D) % n)
                _sbar()
    return cs


# ------------------------------------------------------------------ (tp8port acd, TP8 9e916e7a0) the q blocks' publication: a 256 B region a block (one wave writes payload, then the tag)
# Region of q block j (0..39) at qr8 + A2_BASE + 256 j: [row * 32, +32) the MXFP8 q bytes (rows 0..5), [192, 216) the rows' sums of squares
# (6 x f32 share), [216, 222) the e8m0 codes, [248, 256) the tag (an LL word). The writer is one wave (t < TR * 4 <= 24): its data stores
# and the tag store sit in one 256 B region, back to back, no s_wait_storecnt, no CTA barrier (TP8_PRIM_1206 section 2). The readers poll the
# tags first and read the data after them (never one load of data + tag). TR <= 6 only (SegPlan.tp8p bit 32).
A2R, A2_BASE, A2_SSB, A2_CDB, A2_TAG = 256, 24576, 192, 216, 248
A2_NB = QL // 32   # the q blocks (40)


def _acd(c):
    """(cN-tp8port-1216, plain python at trace time) bit 32 of the segment's SegPlan.tp8p: the q blocks' regions + the fixed-order row sums of squares."""
    return bool(int(c["tp8p"]) & 32) if "tp8p" in c else False


def a2_wait_args():
    """(plain python) wait_tags_r's (stride, off, n) over the q blocks' region tags (one tag a block's region, 256 B apart)."""
    return (A2R, A2_TAG, A2_NB)


def a2_ld_op(c, row, kb, l):
    """the MXFP8 q A operand of K step kb: the 4 blocks of the step, this lane's row and 16-byte half."""
    p = c["qr8"] + i64(A2_BASE) + i64(kb // 32) * A2R + i64(row) * 32 + i64((l // 16) * 16)
    parts = [hx.gload(p + i64(cc * A2R), I32, 4) for cc in range(4)]
    return fx.Vector.from_elements([parts[cc][e] for cc in range(4) for e in range(4)], I32)


def a2_codes(c, row, kb):
    """the K step's 4 e8m0 codes packed (byte A2_CDB + row of the 4 blocks' regions), by aligned dword loads."""
    j0 = kb // 32
    out = []
    for cc in range(4):
        ad = c["qr8"] + i64(A2_BASE) + i64(j0 + cc) * A2R + i64(A2_CDB) + i64(row)
        w_ = hx.gload(ad & i64(-4), I32, align=4)
        out.append((w_ >> ((ad & i64(3)).to(I32) * 8)) & 255)
    return out[0] | (out[1] << 8) | (out[2] << 16) | (out[3] << 24)


def a2_codes_ld(c):
    """the 40 q blocks' e8m0 code words (2 dwords a block, rows 0..3 / 4..5): lane l loads block l and block 32 + min(l, 7), once."""
    l = c["l"]
    p0 = c["qr8"] + i64(A2_BASE) + i64(l) * A2R + i64(A2_CDB)
    p1 = c["qr8"] + i64(A2_BASE) + i64(I32(32) + fx.min(l, I32(7))) * A2R + i64(A2_CDB)
    return [hx.gload(p0, I32, align=4), hx.gload(p0 + i64(4), I32, align=4), hx.gload(p1, I32, align=4), hx.gload(p1 + i64(4), I32, align=4)]


def a2_codes_lg(cw, row, kb):
    """the K step's 4 codes packed, taken from the lanes that hold the 4 blocks' code words (ds_bpermute): no loads in the ring."""
    j0 = kb // 32
    out = []
    for cc in range(4):
        b_ = j0 + cc
        s_ = b_ if b_ < 32 else b_ - 32
        wa, wb = (cw[0], cw[1]) if b_ < 32 else (cw[2], cw[3])
        w_ = (row < 4).select(hx.lane_gather(wa, s_), hx.lane_gather(wb, s_))
        out.append((w_ >> ((row & 3) * 8)) & 255)
    return out[0] | (out[1] << 8) | (out[2] << 16) | (out[3] << 24)


def a2_ss_ld(c):
    """this lane's share loads of the 40 q blocks' row sums of squares (6 x f32 a block): block l and block 32 + min(l, 7)."""
    assert A2_NB == 40, "tp8p acd: 40 q blocks"
    l = c["l"]
    p0 = c["qr8"] + i64(A2_BASE) + i64(l) * A2R + i64(A2_SSB)
    p1 = c["qr8"] + i64(A2_BASE) + i64(I32(32) + fx.min(l, I32(7))) * A2R + i64(A2_SSB)
    return [hx.gload(p0, F32, 4), hx.gload(p0 + i64(16), F32, 2), hx.gload(p1, F32, 4), hx.gload(p1 + i64(16), F32, 2)]


def a2_ss_red(c, ld):
    """the 6 rows' sums over the 40 blocks: lane share a + (l < 8) b, then a butterfly xor tree over the 32 lanes (a fixed order, every lane
    the same: the old atomic_fadd's sum depended on the arrival order)."""
    l = c["l"]
    s = []
    for i in range_constexpr(6):
        a_ = ld[0][i] if i < 4 else ld[1][i - 4]
        b_ = ld[2][i] if i < 4 else ld[3][i - 4]
        s.append(a_ + (l < 8).select(b_, F32(0.0)))
    n_ = len(s)
    for k_ in (16, 8, 4, 2, 1):
        s = [s[i] + s[i].shuffle_xor(k_, 32) for i in range(n_)]
    return s


def _acd_a(c, ACD, arq, rowq_, kb, l):
    """(plain python at trace time) the q A operand of K step kb: the region form (ACD) or the qr8 row."""
    return a2_ld_op(c, rowq_, kb, l) if ACD else ld_op(arq, kb, l)


def _acd_s(c, ACD, rowq_, kb, l):
    """(plain python at trace time) the K step's 4 q scale codes packed: from the regions (ACD) or qrs."""
    return a2_codes(c, rowq_, kb) if ACD else hx.gload(c["qrs"] + i64((l % 16) * (QL // 32) + kb // 32), I32, align=4)


def a2_pick6(s6, idx):
    """s6[min(idx, n - 1)] for a runtime row index (a select chain; n = 6 rows)."""
    n_ = len(s6)
    v = s6[0]
    for q_ in range(1, n_):
        v = (idx == q_).select(s6[q_], v)
    return (idx > n_ - 1).select(s6[n_ - 1], v)


def mx_loop(n, fa, fb, D=4, mid=None):
    """n K128 MXFP8 WMMA steps, D operand pairs in flight. Sched barriers keep the D-deep load ring in flight (each refill
    issued right after the WMMA that freed its slot). mid: issued between the ring's first loads and its first WMMA."""
    A, SA, B, SB = [None] * D, [None] * D, [None] * D, [None] * D
    for i in range(min(D, n)):
        B[i], SB[i] = fb(i)
        A[i], SA[i] = fa(i)
    _sbar()
    if mid is not None:
        mid()
        _sbar()
    c = fx.Vector.filled(8, 0.0, F32)
    for ks in range(0, n, D):
        for i in range(D):
            if ks + i < n:
                c = hx.wmma_mx(A[i], SA[i], B[i], SB[i], c)
                if ks + i + D < n:
                    A[i], SA[i] = fa(ks + i + D)
                    B[i], SB[i] = fb(ks + i + D)
                    _sbar()
    return c


def _sbar():
    hx.intrin(None, "llvm.amdgcn.sched.barrier", [I32(0)])


MTS_D = 2   # (borrow mts) the shared-B ring depth for 2 M tiles: 2 x 2 A + 2 B operands in flight (~118 VGPR) vs mx_loop's 4 + 4 (~144)


def mx_loop_m(n, fas, fb, D=4, mid=None):
    """(borrow mts, single-c16 attention.mx_loop_m) mx_loop for several A operands (M tiles) sharing each B operand: one B load a K
    step, one WMMA a tile. Each tile's accumulator gets exactly mx_loop's sequence (the same K steps, operands and order), so its
    result is bit-identical to a mx_loop of that tile alone. fas: one fa a tile; returns one accumulator a tile."""
    if len(fas) == 1:
        return [mx_loop(n, fas[0], fb, D, mid=mid)]
    m = len(fas)
    A, B = [[None] * m for _ in range(D)], [None] * D
    for i in range(min(D, n)):
        B[i] = fb(i)
        A[i] = [fa(i) for fa in fas]
    _sbar()
    if mid is not None:   # (cN iqmts) issued between the ring's first loads and its first WMMA, as mx_loop's mid
        mid()
        _sbar()
    cs = [fx.Vector.filled(8, 0.0, F32) for _ in range(m)]
    for ks in range(0, n, D):
        for i in range(D):
            if ks + i < n:
                for j in range(m):
                    cs[j] = hx.wmma_mx(A[i][j][0], A[i][j][1], B[i][0], B[i][1], cs[j])
                if ks + i + D < n:
                    A[i] = [fa(ks + i + D) for fa in fas]
                    B[i] = fb(ks + i + D)
                    _sbar()
    return cs


def q8words(vals, inv):
    """MXFP8 words of vals * inv: same clamp / cvt as to_e4m3 + pack4 (bit-identical), 2 cvt_pk_fp8 a word."""
    n = len(vals)
    cl = [fx.min(fx.max(vals[e] * inv, F32(-448.0)), F32(448.0)) for e in range(n)]
    out = []
    for k in range(n // 4):
        lo = hx.cvt_pk_fp8_w(0, cl[4 * k], cl[4 * k + 1], False)
        out.append(hx.cvt_pk_fp8_w(lo, cl[4 * k + 2], cl[4 * k + 3], True))
    return out


def pack4(b):
    return b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24)


def cluster_sync():
    hx.mark(320)   # (wide steps: wave 0's progress word: in / past a cluster barrier)
    hx.fence_release("cluster")
    hx.cluster_barrier()
    hx.fence_acquire("cluster")
    hx.mark(321)


def _head_of(qv):
    """The head of query vector qv (HPAD a row; a padded row of a ragged tile: the last head, its sink weight in range)."""
    h = qv % HPAD
    return fx.min(h, I32(H - 1)) if H < HPAD else h


def WMERGE(QV):
    """(c1) D's merge a wave per 4 qv, no CTA barrier: the partials stored [qv / 4][dim][qv % 4] (_d_merge)."""
    return QV == 16 and THREADS >= 128


def _wave_sync():
    """LDS exchange between the lanes of one wave: no code motion across (the wave's LDS ops run in order)."""
    hx.fence_release("wavefront")
    hx.intrin(None, "llvm.amdgcn.wave.barrier", [])
    hx.fence_acquire("wavefront")


handoff = hx.handoff   # (device.handoff: every stage module imports it from here)



def pf_rows(base, stride, rows, nbytes, t):
    """global_prefetch of every 128-byte line of `rows` rows of `nbytes` (stride apart), strided over the CTA."""
    lines = nbytes // 128
    n = rows * lines
    for it in range_constexpr((n + THREADS - 1) // THREADS):
        i = t + it * THREADS
        ic = fx.min(i, I32(n - 1))
        hx.prefetch(base + i64(ic // lines) * stride + i64(ic % lines) * 128)


X8L = 16384   # (v2) LDS: stage A's x8 K half [TR][2560], then its block codes [TR][80] at X8C(TR)


def X8C(TR):
    """LDS offset of stage A's block codes: past the TR rows of x8 (c1: 16384 + 6 x 2560; a fixed 6-row offset overlapped the
    codes with x8 rows 6.. for TR > 6)."""
    return X8L + max(TR, 6) * 2560


# ------------------------------------------------------------------ A: wqkv_a + cluster sum / q quant / kv bf16
@ASTRewriter.transform
def stage_A(c):
    t, b, w, l, sm, MT, TR = c["t"], c["b"], c["w"], c["l"], c["sm"], c["MT"], c["TR"]
    if t == 0:   # the reduction's qnw line (a layer's cold weight) -> L2 now, not an HBM round trip after the cluster sync
        hx.prefetch(c["qnw"] + i64(fx.min((b // 4) * 32, I32(QL - 32))) * 4)
    if b < 224:
        nt = b // 2
        kh = b % 2
        n0 = nt * 16
        if fx.const_expr(MT == 1):
            # (v2) one 16-row tile: 5 waves x 4 K steps (all four operand pairs in flight), not 2 waves x 10 serial steps
            NEWA = "newA" in c
            # (contract 6.5) this wave's 4 wqkv K steps issued before any wait (waves 5..7 repeat wave 4's: L2 hits)
            kk0p = kh * 20 + fx.min(w, I32(4)) * 4
            browp = c["wqkv"] + i64(n0 + l % 16) * HID
            preB = [(ld_op(browp, (kk0p + i) * 128, l),
                     hx.gload(c["wqkv_s"] + i64(((n0 + l % 16) // 32) * (HID // 32) + (kk0p + i) * 4), I32)) for i in range(4)]
            PUB = "pubflag" in c   # (fx-v3) x8 made once by the 32 publisher CTAs (stage_Apub): wait for them, read it from global
            if fx.const_expr(NEWA and PUB):
                if c["newA"]:
                    # (seam) x8 / xs written by the TP2 owners themselves (ffn_post_owner, un-normalized): this K half's
                    # 80 owners' apflags, no publisher hop
                    hx.wait_flags(c["apflag"] + i64(kh * 80) * 8, 80, c["aptag"], w, l, 9, backoff=True, cnts=hx.apcnt_cnts(c, c["apflag"], kh))
                    hx.bar()
            if fx.const_expr(NEWA and not PUB):   # (v2) x1 from the TP2 column owners: wait for them, each row's rstd from 256 partials
                if c["newA"]:
                    # every load in one round: nw (weights) before the wait; after it the x1 blocks and the 256 partials
                    NB = (TR * 80 + 255) // 256
                    blks = [fx.min(t + it * 256, I32(TR * 80 - 1)) for it in range(NB)]
                    cols = [kh * 2560 + (blks[it] % 80) * 32 for it in range(NB)]
                    if fx.const_expr("apflag" in c):   # (v3 e1) the 256 TP2 owners' LL flags
                        hx.wait_flags(c["apflag"], 160, c["aptag"], w, l, 9, backoff=True, cnts=hx.apcnt_cnts(c, c["apflag"]))
                    else:
                        if t == 0:   # (the poll first: a load issued before it would hold the poll until it lands)
                            hx.wait_count(c["attpost"], 160, 9)
                    hx.bar()
                    nv2 = [[hx.gload(c["anw"] + i64(cols[it] + 8 * h) * 2, BF16, 8, align=16) for h in range(4)] for it in range(NB)]
                    xv2 = [[hx.gload(c["x1a"] + i64((blks[it] // 80) * HID + cols[it] + 8 * h) * 2, BF16, 8, align=16) for h in range(4)] for it in range(NB)]
                    for p_ in range_constexpr(PASSES(TR)):   # (c2) rows 8.. a second pass of the waves
                        wr = fx.min(rowoff(w, p_), I32(TR - 1))
                        pv = [hx.gload(c["part2"] + i64(((l + 32 * kq) * MRW(TR) + wr) * 32 + 25) * 4, F32) for kq in range(5)]   # (160 owners)
                        if rowoff(w, p_) < TR:
                            sq = F32(0.0)
                            for kq in range_constexpr(5):
                                sq = sq + pv[kq]
                            for o in range_constexpr(5):
                                sq = sq + sq.shuffle_xor(16 >> o, 32)
                            if l == 0:
                                hx.lstore(sm + 8192 + rowoff(w, p_) * 4, rsq(sq * F32(1.0 / HID) + F32(c["norm_eps"])))
                    hx.bar()
                    # this CTA's K half of x8 (TR rows x 80 blocks of 32) quantized once into LDS (front_C's arithmetic):
                    # few registers, then the GEMV reads its A operands from LDS
                    for it in range_constexpr(NB):
                        blk = t + it * 256
                        if blk < TR * 80:
                            rr = blk // 80
                            bc = blk % 80
                            col = kh * 2560 + bc * 32
                            rsr = hx.lload(sm + 8192 + rr * 4, F32)
                            nb = [bf((xv2[it][h][e].to(F32) * rsr) * nv2[it][h][e].to(F32)) for h in range(4) for e in range(8)]
                            vals = [nb[e].to(F32) for e in range(32)]
                            am = F32(0.0)
                            for e in range_constexpr(32):
                                am = fx.max(am, abs(vals[e]))
                            code = e8m0_of(am)
                            wds = q8words(vals, inv_pow2(code))
                            hx.lstore(sm + X8L + rr * 2560 + bc * 32, fx.Vector.from_elements(wds[:4], I32), align=16)
                            hx.lstore(sm + X8L + rr * 2560 + bc * 32 + 16, fx.Vector.from_elements(wds[4:], I32), align=16)
                            hx.lstore(sm + X8C(TR) + (rr * 80 + bc) * 4, code)
                            if fx.const_expr("axn" in c):   # the attention input normed (bf16) for the indexer / compressor
                                if b < 2:
                                    for h in range_constexpr(4):
                                        c["stx"](c["axn"] + i64(rr * HID + col + 8 * h) * 2,
                                                 fx.Vector.from_elements([nb[8 * h + e] for e in range(8)], BF16))
                    hx.bar()
            if w < 5:
                kk0 = kh * 20 + w * 4
                arow = c["x8"] + i64(fx.min(l % 16, I32(c["TR"] - 1))) * HID   # (rows past TR: the last row again, cached)
                brow = c["wqkv"] + i64(n0 + l % 16) * HID

                def fa(i):
                    kb = (kk0 + i) * 128
                    xv = hx.gload(c["xs"] + i64(fx.min(l % 16, I32(c["TR"] - 1)) * (HID // 32) + kb // 32) * 4, I32, 4)
                    return ld_op(arow, kb, l), (xv[0] & 255) | ((xv[1] & 255) << 8) | ((xv[2] & 255) << 16) | ((xv[3] & 255) << 24)

                def fb(i):
                    kb = (kk0 + i) * 128
                    return ld_op(brow, kb, l), hx.gload(c["wqkv_s"] + i64(((n0 + l % 16) // 32) * (HID // 32) + kb // 32), I32)

                if fx.const_expr(NEWA and not PUB):
                    acc = fx.Vector.filled(8, 0.0, F32)
                    if c["newA"]:
                        rowx = fx.min(l % 16, I32(TR - 1))

                        def fa2(i):   # the A operand from the LDS x8 (16-byte chunks c * 32 + (l // 16) * 16 of K step i)
                            kr = (w * 4 + i) * 128
                            pq = sm + X8L + rowx * 2560 + kr + (l // 16) * 16
                            parts = [hx.lload(pq + cc * 32, I32, 4, align=16) for cc in range(4)]
                            cq = [hx.lload(sm + X8C(TR) + (rowx * 80 + kr // 32 + cc) * 4, I32) for cc in range(4)]
                            return (fx.Vector.from_elements([parts[cc][e] for cc in range(4) for e in range(4)], I32),
                                    cq[0] | (cq[1] << 8) | (cq[2] << 16) | (cq[3] << 24))

                        acc = mx_loop(4, fa2, lambda i: preB[i])
                    else:
                        acc = mx_loop(4, fa, lambda i: preB[i])
                else:
                    acc = mx_loop(4, fa, lambda i: preB[i])
                hx.lstore(sm + ((w * 32 + l) * 8) * 4, acc)
            hx.bar()
            if w == 0:
                tot = hx.lload(sm + (l * 8) * 4, F32, 8)
                for ww in range_constexpr(1, 5):
                    rv = hx.lload(sm + ((ww * 32 + l) * 8) * 4, F32, 8)
                    tot = fx.Vector.from_elements([tot[i] + rv[i] for i in range(8)], F32)
                for i in range_constexpr(8):
                    hx.gstore(c["qkv_part"] + i64((kh * T + (l // 16) * 8 + i) * NQKV + n0 + l % 16) * 4, tot[i])
        else:
            if fx.const_expr("bst" in c):   # (stagea-tail abst) waves 1..7 stash the B tile while wave 0 waits the fan-in below
                assert "newA" in c and "pubflag" in c and MT > 1
                if c["bst"]:
                    if w >= 1:
                        _abst_fill(c, t, l, sm, n0, kh)
            if fx.const_expr("newA" in c and "pubflag" in c):   # (c4) as MT == 1: x8 / xs written by the TP2 owners (ffn_post_owner): this K half's 80 owners' apflags
                if c["newA"]:
                    hx.wait_flags(c["apflag"] + i64(kh * 80) * 8, 80, c["aptag"], w, l, 9, backoff=True, cnts=hx.apcnt_cnts(c, c["apflag"], kh))
                    hx.bar()
            if fx.const_expr("bst" in c):   # (abst) a segment's first layer has no fan-in barrier: the stash's own
                if c["bst"] & c["newA0"]:
                    hx.bar()
            if fx.const_expr("aws" in c):   # (cN awsplit) slot 1: the upstream (80 owners' flags) is in
                hx.aws_stamp(c["aws"], 1)
            if fx.const_expr("bst" in c):   # (stagea-tail abst) both GEMM forms in the ELF, lflags 24 picks
                if c["bst"]:
                    _a_gemm_mt(c, t, w, l, sm, MT, kh, n0, True)
                if c["bst_off"]:
                    _a_gemm_mt(c, t, w, l, sm, MT, kh, n0, False)
            else:
                MTSA_ = (-(-MT // 3)) > 1 and "mtsa" in c   # (borrow mts, stage A) MT 4..6: a runtime switch (lflags bit 51, c["mtsa"] / c["mtsa_off"]), both forms in the ELF
                if fx.const_expr(MTSA_):
                    if c["mtsa"]:   # ON: a wave's M tiles w % 3 and w % 3 + 3 on ONE wqkv K chain (its K group kk0_a) sharing every B load (single-c16 stage_A m_tiles / mx_loop_m); the partials of tile r in LDS slot r (8 KB a slot), one barrier, not one a round
                        if w < 6:
                            kk0_a = kh * 20 + (w // 3) * 10
                            brow_a = c["wqkv"] + i64(n0 + l % 16) * HID

                            def fb_a(i):
                                kb_a = (kk0_a + i) * 128
                                return ld_op(brow_a, kb_a, l), hx.gload(c["wqkv_s"] + i64(((n0 + l % 16) // 32) * (HID // 32) + kb_a // 32), I32)

                            def fa_of_a(r_):
                                mi_c_a = fx.min(w % 3 + 3 * r_, I32(MT - 1))   # (a tile past MT: the last tile's rows again -- computed, never stored)
                                arow_c_a = c["x8"] + i64(mi_c_a * 16 + l % 16) * HID

                                def fa(i):
                                    kb_a = (kk0_a + i) * 128
                                    xv_a = hx.gload(c["xs"] + i64((mi_c_a * 16 + l % 16) * (HID // 32) + kb_a // 32) * 4, I32, 4)
                                    return ld_op(arow_c_a, kb_a, l), (xv_a[0] & 255) | ((xv_a[1] & 255) << 8) | ((xv_a[2] & 255) << 16) | ((xv_a[3] & 255) << 24)
                                return fa

                            accs_a = mx_loop_m(10, [fa_of_a(r_) for r_ in range(-(-MT // 3))], fb_a, D=MTS_D)
                            for r_s in range_constexpr(-(-MT // 3)):
                                hx.lstore(sm + 8192 * r_s + ((w * 32 + l) * 8) * 4, accs_a[r_s])
                        hx.bar()
                        if w < 3:
                            for r_s in range_constexpr(-(-MT // 3)):
                                mi_a = w + 3 * r_s
                                if mi_a < MT:   # the two K groups' partials (waves w, w + 3) summed as the rounds did
                                    r0v_a = hx.lload(sm + 8192 * r_s + ((w * 32 + l) * 8) * 4, F32, 8)
                                    r1v_a = hx.lload(sm + 8192 * r_s + (((w + 3) * 32 + l) * 8) * 4, F32, 8)
                                    for i in range_constexpr(8):
                                        v_a = r0v_a[i] + r1v_a[i]
                                        hx.gstore(c["qkv_part"] + i64((kh * T + mi_a * 16 + (l // 16) * 8 + i) * NQKV + n0 + l % 16) * 4, v_a)
                    if c["mtsa_off"]:   # OFF: the original rounds
                        for r_mt in range_constexpr(-(-MT // 3)):   # (yf_mtround) M tiles 3.. (tokens >= 48) in further rounds
                            mi_r = w % 3 + 3 * r_mt
                            if (w < 6) & (mi_r < MT):
                                mi = mi_r
                                kk0 = kh * 20 + (w // 3) * 10
                                arow = c["x8"] + i64(mi * 16 + l % 16) * HID
                                brow = c["wqkv"] + i64(n0 + l % 16) * HID

                                def fa(i):
                                    kb = (kk0 + i) * 128
                                    xv = hx.gload(c["xs"] + i64((mi * 16 + l % 16) * (HID // 32) + kb // 32) * 4, I32, 4)
                                    return ld_op(arow, kb, l), (xv[0] & 255) | ((xv[1] & 255) << 8) | ((xv[2] & 255) << 16) | ((xv[3] & 255) << 24)

                                def fb(i):
                                    kb = (kk0 + i) * 128
                                    return ld_op(brow, kb, l), hx.gload(c["wqkv_s"] + i64(((n0 + l % 16) // 32) * (HID // 32) + kb // 32), I32)

                                acc = mx_loop(10, fa, fb)
                                hx.lstore(sm + ((w * 32 + l) * 8) * 4, acc)
                                hx.bar()
                                if (w < 3) & (mi_r < MT):
                                    r0v = hx.lload(sm + ((w * 32 + l) * 8) * 4, F32, 8)
                                    r1v = hx.lload(sm + (((w + 3) * 32 + l) * 8) * 4, F32, 8)
                                    for i in range_constexpr(8):
                                        v = r0v[i] + r1v[i]
                                        hx.gstore(c["qkv_part"] + i64((kh * T + mi * 16 + (l // 16) * 8 + i) * NQKV + n0 + l % 16) * 4, v)

                            else:
                                hx.bar()
                            if fx.const_expr(r_mt + 1 < -(-MT // 3)):   # (yf_mtround) the LDS partials' slot is reused by the next round
                                hx.bar()
                else:
                    for r_mt in range_constexpr(-(-MT // 3)):   # (yf_mtround) M tiles 3.. (tokens >= 48) in further rounds
                        mi_r = w % 3 + 3 * r_mt
                        if (w < 6) & (mi_r < MT):
                            mi = mi_r
                            kk0 = kh * 20 + (w // 3) * 10
                            arow = c["x8"] + i64(mi * 16 + l % 16) * HID
                            brow = c["wqkv"] + i64(n0 + l % 16) * HID

                            def fa(i):
                                kb = (kk0 + i) * 128
                                xv = hx.gload(c["xs"] + i64((mi * 16 + l % 16) * (HID // 32) + kb // 32) * 4, I32, 4)
                                return ld_op(arow, kb, l), (xv[0] & 255) | ((xv[1] & 255) << 8) | ((xv[2] & 255) << 16) | ((xv[3] & 255) << 24)

                            def fb(i):
                                kb = (kk0 + i) * 128
                                return ld_op(brow, kb, l), hx.gload(c["wqkv_s"] + i64(((n0 + l % 16) // 32) * (HID // 32) + kb // 32), I32)

                            acc = mx_loop(10, fa, fb)
                            hx.lstore(sm + ((w * 32 + l) * 8) * 4, acc)
                            hx.bar()
                            if (w < 3) & (mi_r < MT):
                                r0v = hx.lload(sm + ((w * 32 + l) * 8) * 4, F32, 8)
                                r1v = hx.lload(sm + (((w + 3) * 32 + l) * 8) * 4, F32, 8)
                                for i in range_constexpr(8):
                                    v = r0v[i] + r1v[i]
                                    hx.gstore(c["qkv_part"] + i64((kh * T + mi * 16 + (l // 16) * 8 + i) * NQKV + n0 + l % 16) * 4, v)

                        else:
                            hx.bar()
                        if fx.const_expr(r_mt + 1 < -(-MT // 3)):   # (yf_mtround) the LDS partials' slot is reused by the next round
                            hx.bar()
    cluster_sync()
    if (b < 224) & (b % 4 == 0):
        # (c16, perf96 a2rows) 4 threads a row: the 256 threads cover 64 rows a pass -- TR > 64 (rows 64..95) in further passes
        # (they had no reduction: qkv / qr8 / qrs / ss of rows 64.. never written, every row >= 64 of a 66..96-row step garbled)
        for rp_ in range_constexpr(-(-TR // 64)):
            # (a 32-col block's 4 threads a row are adjacent lanes of one wave: the row's sum of squares ((x0 + x1) + x2) + x3
            # in lane order -- the LDS f32 atomics' order -- and the block amax by lane shuffles; no LDS, no barrier)
            c0 = (b // 4) * 32
            if fx.const_expr(rp_ == 0):   # (the first pass: the code as it was, rows 0..63)
                r = fx.min(t // 4, I32(TR - 1))
                act = t < TR * 4
            else:
                r = fx.min(t // 4 + rp_ * 64, I32(TR - 1))
                act = t // 4 + rp_ * 64 < TR
            qq = t % 4
            cc = c0 + qq * 8
            p0 = hx.gload(c["qkv_part"] + i64(r * NQKV + cc) * 4, F32, 8)
            p1 = hx.gload(c["qkv_part"] + i64((T + r) * NQKV + cc) * 4, F32, 8)
            qnw8 = hx.gload(c["qnw"] + i64(fx.min(cc, I32(QL - 8))) * 4, F32, 8)   # (kv blocks: in bounds, unused)
            hb = [bf(p0[e] + p1[e]) for e in range(8)]
            xsq = F32(0.0)
            am = F32(0.0)
            vv = []
            for e in range_constexpr(8):
                x = hb[e].to(F32)
                xsq = xsq + x * x
                v = (c0 < QL).select(x * qnw8[e], x)
                vv.append(v)
                am = fx.max(am, abs(v))
            lb = (l // 4) * 4
            xs4 = [hx.lane_gather(xsq.bitcast(I32), lb + k).bitcast(F32) for k in range(4)]
            rsum = ((xs4[0] + xs4[1]) + xs4[2]) + xs4[3]
            am = fx.max(am, am.shuffle_xor(1, 32))
            am = fx.max(am, am.shuffle_xor(2, 32))
            if act & (c0 >= QL):   # (qdead) the bf16 copy: kv columns only (stage_kv's; the q columns' had no reader)
                c["stx"](c["qkv"] + i64(r * NQKV + cc) * 2, fx.Vector.from_elements(hb, BF16))
            ACD = _acd(c)   # (tp8port acd, bit 32) the q blocks' 256 B regions + shares; TR <= 6
            if fx.const_expr(ACD):
                if fx.const_expr(TR > 6 or "a2flag" not in c):
                    raise ValueError("tp8p acd: the q blocks' 256 B regions hold 6 rows: TR <= 6")
            if fx.const_expr(not ACD):
                if (c0 < QL) & act:
                    code = e8m0_of(am)
                    inv = inv_pow2(code)
                    bts = [to_e4m3(vv[e] * inv) for e in range(8)]
                    c["stx"](c["qr8"] + i64(r * QL + cc), fx.Vector.from_elements([pack4(bts[:4]), pack4(bts[4:])], I32))
                    if qq == 0:
                        c["stx"](c["qrs"] + i64(r * (QL // 32) + c0 // 32), code.to(fx.Int8))
                if act & (qq == 0):
                    hx.atomic_fadd(c["ss"] + i64((c0 < QL).select(I32(0), I32(T)) + r) * 4, rsum)
            if fx.const_expr(ACD):
                if (c0 < QL) & act:   # a q block: its 256 B region (payload, codes, row sums of squares), written by this wave only
                    code = e8m0_of(am)
                    inv = inv_pow2(code)
                    bts = [to_e4m3(vv[e] * inv) for e in range(8)]
                    rb_ = c["qr8"] + i64(A2_BASE) + i64(b // 4) * A2R
                    hx.stx_sys(rb_ + i64(r * 32 + qq * 8), fx.Vector.from_elements([pack4(bts[:4]), pack4(bts[4:])], I32))
                    if qq == 0:
                        hx.stx_sys(rb_ + i64(A2_CDB + r), code.to(fx.Int8))
                        hx.stx_sys(rb_ + i64(A2_SSB + r * 4), rsum)
                if act & (qq == 0) & (c0 >= QL):   # a kv block's sums of squares (the q blocks' travel in their regions)
                    hx.atomic_fadd(c["ss"] + i64(I32(T) + r) * 4, rsum)
        if fx.const_expr("a2flag" in c):   # (v3 e3) this 32-col block's q / kv (+ its ss share) out: one LL flag
            if fx.const_expr(_acd(c)):
                if (b // 4) * 32 < QL:   # the tag in the same wave, after the data, in the same 256 B region: no drain, no CTA barrier
                    hx.intrin(None, "llvm.amdgcn.sched.barrier", [I32(0)])
                    if t == 0:
                        hx.put(c["qr8"] + i64(A2_BASE) + i64(b // 4) * A2R + i64(A2_TAG), I32(0), c["a2tag"])
                else:   # a kv block: the LL flag after the drain
                    hx.wait_storecnt0()
                    hx.bar()
                    if t == 0:
                        hx.put(c["a2flag"] + i64(b // 4) * 8, I32(0), c["a2tag"])
            if fx.const_expr(not _acd(c)):
                hx.wait_storecnt0()
                hx.bar()
                if t == 0:
                    hx.put(c["a2flag"] + i64(b // 4) * 8, I32(0), c["a2tag"])
    if fx.const_expr("aws" in c):   # (cN awsplit) slot 2: stage A done on this CTA
        hx.aws_stamp(c["aws"], 2)


# ------------------------------------------------------------------ (stagea-tail abst) stage A's B operands from an LDS stash
# sta_sp1 (sp, layer 30): past the 80 owners' fan-in, a CTA's MT > 1 GEMM takes 4.1 (MT <= 3) / 7.7..8.3 us (MT 4..6), the same on
# every CTA: ~47..55 GB/s a CU of vector loads (A 120 / 240 KB + B 120 KB: each K group's B read by 3 waves) [inferred: per-CU bound].
# abst: waves 1..7 copy the CTA's wqkv tile (16 rows x its K half, 40 KB) + the half's 20 scale dwords into LDS while wave 0 waits the
# fan-in (the 160..223 CTAs wait 12..25 us there), the GEMM reads every B operand from LDS: the same values, the same WMMA sequence
# (bit-identical); past the fan-in the vector loads are A alone.
ABST_OFF = 16384                      # (MT > 1 only: X8L's bytes are the MT == 1 newA-without-pub path's; A.part ends <= 14336)
ABST_RS = 2560 + 16                   # a stash row's stride: +16 B puts the 16 lanes' rows (l % 16) on distinct banks
ABST_SC = ABST_OFF + 16 * ABST_RS     # the K half's 20 scale dwords (one a K step; the 16 rows share their 32-row scale block)
ABST_END = ABST_SC + 20 * 4           # 57680 (lds_map: LdsLife "A.bst", window A..A)
ABST_NIT = -(-(16 * 160) // 224)      # the fill: 2560 16-byte items over waves 1..7 (224 lanes), 12 a lane


@ASTRewriter.transform
def _abst_fill(c, t, l, sm, n0, kh):
    """(abst) waves 1..7: the CTA's B tile rows n0 .. n0 + 15, K bytes kh 2560 .. + 2559, -> LDS rows of ABST_RS; wave 1 lanes 0..19 the
    20 scale dwords. Every load issued before the first LDS store (one round trip); the caller's barrier publishes them."""
    tt = t - 32
    vs = []
    for it in range_constexpr(ABST_NIT):
        j = fx.min(tt + it * 224, I32(16 * 160 - 1))
        vs.append(hx.gload(c["wqkv"] + i64(n0 + j // 160) * HID + i64(kh * 2560 + (j % 160) * 16), I32, 4))
    sc = hx.gload(c["wqkv_s"] + i64((n0 // 32) * (HID // 32) + kh * 80 + fx.min(tt, I32(19)) * 4), I32)
    for it in range_constexpr(ABST_NIT):
        j = tt + it * 224
        if j < 16 * 160:
            hx.lstore(sm + ABST_OFF + (j // 160) * ABST_RS + (j % 160) * 16, vs[it], align=16)
    if tt < 20:
        hx.lstore(sm + ABST_SC + tt * 4, sc)


def _abst_fb_lds(c, sm, l, n0, kh, s):
    """(abst) K step s (0..19, of the half) of the B operand from the stash: ld_op's lanes / bytes (row l % 16, bytes 128 s + 16 (l // 16) +
    32 cc), its scale dword."""
    p = sm + ABST_OFF + (l % 16) * ABST_RS + s * 128 + (l // 16) * 16
    parts = [hx.lload(p + cc * 32, I32, 4, align=16) for cc in range(4)]
    return (fx.Vector.from_elements([parts[cc][e] for cc in range(4) for e in range(4)], I32), hx.lload(sm + ABST_SC + s * 4, I32))


def _abst_fb_glob(c, sm, l, n0, kh, s):
    """(abst off arm) the original B operand: ld_op from wqkv, the scale dword from wqkv_s (K step kh 20 + s)."""
    kb = (kh * 20 + s) * 128
    return ld_op(c["wqkv"] + i64(n0 + l % 16) * HID, kb, l), hx.gload(c["wqkv_s"] + i64(((n0 + l % 16) // 32) * (HID // 32) + kb // 32), I32)


_ABST_FB = {True: _abst_fb_lds, False: _abst_fb_glob}
_ABST_D = {True: MTS_D, False: MTS_D}   # (abst v3b) the mts ring depth 2 in both arms: sta_sp5 (v3: pack at the WMMA, depth 4) made the MT 4..6 GEMM 7-16 % SLOWER than the off arm (TR36/48 rounds -33 %): depth 4 x 2 tiles x (A + raw xs) presumed past the VGPR budget [unverified]


def _xs_pack(xv):
    """The A operand's E8M0 x4 scale word from its 4 xs dwords (the byte of each), as fa packed it."""
    return (xv[0] & 255) | ((xv[1] & 255) << 8) | ((xv[2] & 255) << 16) | ((xv[3] & 255) << 24)


def _xs_raw(xv):
    return xv


def mx_loop_mp(n, fas, fb, D=4, mid=None):
    """(abst v3) mx_loop_m with each A scale packed at its WMMA, not at its load (fa returns the raw xs dwords): sta_att72 (ATT, TR72) --
    packing at the load made every K step wait s_wait_loadcnt 0 (the xs load is the newest), draining the ring each step (92 % of the
    GEMM's cycles in loadcnt waits, ~10 full round trips); at the WMMA the step's xs is older than the ring's later loads. Same values,
    same WMMA sequence (bit-identical)."""
    m = len(fas)
    A, B = [[None] * m for _ in range(D)], [None] * D
    for i in range(min(D, n)):
        B[i] = fb(i)
        A[i] = [fa(i) for fa in fas]
    _sbar()
    if mid is not None:
        mid()
        _sbar()
    cs = [fx.Vector.filled(8, 0.0, F32) for _ in range(m)]
    for ks in range(0, n, D):
        for i in range(D):
            if ks + i < n:
                for j in range(m):
                    cs[j] = hx.wmma_mx(A[i][j][0], _xs_pack(A[i][j][1]), B[i][0], B[i][1], cs[j])
                if ks + i + D < n:
                    A[i] = [fa(ks + i + D) for fa in fas]
                    B[i] = fb(ks + i + D)
                    _sbar()
    return cs


_ABST_XS = {True: _xs_raw, False: _xs_pack}            # (abst v3) the stash arm packs at the WMMA (mx_loop_mp); the off arm as before
_ABST_LOOP = {True: mx_loop_mp, False: mx_loop_m}
_ABST_LOOP1 = {True: (lambda n, fa, fb: mx_loop_mp(n, [fa], fb)[0]), False: mx_loop}   # (the MT <= 3 rounds: mx_loop's ring depth 4 either way)


@ASTRewriter.transform
def _a_gemm_mt(c, t, w, l, sm, MT, kh, n0, lds):
    """(abst) stage_A's MT > 1 GEMM past the fan-in, verbatim but for the B operands: _ABST_FB[lds] (lds: the stash; else the global form).
    Compiled in only where the width plan's abst holds; elsewhere stage_A traces its own copy of this code."""
    MTSA_ = (-(-MT // 3)) > 1 and "mtsa" in c   # (borrow mts, stage A) MT 4..6: a runtime switch (lflags bit 51, c["mtsa"] / c["mtsa_off"]), both forms in the ELF
    if fx.const_expr(MTSA_):
        if c["mtsa"]:   # ON: a wave's M tiles w % 3 and w % 3 + 3 on ONE wqkv K chain (its K group kk0_a) sharing every B load (single-c16 stage_A m_tiles / mx_loop_m); the partials of tile r in LDS slot r (8 KB a slot), one barrier, not one a round
            if w < 6:
                kk0_a = kh * 20 + (w // 3) * 10
                brow_a = c["wqkv"] + i64(n0 + l % 16) * HID

                def fb_a(i):
                    return _ABST_FB[lds](c, sm, l, n0, kh, (w // 3) * 10 + i)

                def fa_of_a(r_):
                    mi_c_a = fx.min(w % 3 + 3 * r_, I32(MT - 1))   # (a tile past MT: the last tile's rows again -- computed, never stored)
                    arow_c_a = c["x8"] + i64(mi_c_a * 16 + l % 16) * HID

                    def fa(i):
                        kb_a = (kk0_a + i) * 128
                        xv_a = hx.gload(c["xs"] + i64((mi_c_a * 16 + l % 16) * (HID // 32) + kb_a // 32) * 4, I32, 4)
                        return ld_op(arow_c_a, kb_a, l), _ABST_XS[lds](xv_a)
                    return fa

                accs_a = _ABST_LOOP[lds](10, [fa_of_a(r_) for r_ in range(-(-MT // 3))], fb_a, D=_ABST_D[lds])   # (abst v2: the stash frees the B loads from VMEM; the A ring 4 deep -- sta_sp2: GEMM only -9..-18 % with B off VMEM, not per-CU-bandwidth bound)
                for r_s in range_constexpr(-(-MT // 3)):
                    hx.lstore(sm + 8192 * r_s + ((w * 32 + l) * 8) * 4, accs_a[r_s])
            hx.bar()
            if w < 3:
                for r_s in range_constexpr(-(-MT // 3)):
                    mi_a = w + 3 * r_s
                    if mi_a < MT:   # the two K groups' partials (waves w, w + 3) summed as the rounds did
                        r0v_a = hx.lload(sm + 8192 * r_s + ((w * 32 + l) * 8) * 4, F32, 8)
                        r1v_a = hx.lload(sm + 8192 * r_s + (((w + 3) * 32 + l) * 8) * 4, F32, 8)
                        for i in range_constexpr(8):
                            v_a = r0v_a[i] + r1v_a[i]
                            hx.gstore(c["qkv_part"] + i64((kh * T + mi_a * 16 + (l // 16) * 8 + i) * NQKV + n0 + l % 16) * 4, v_a)
        if c["mtsa_off"]:   # OFF: the original rounds
            for r_mt in range_constexpr(-(-MT // 3)):   # (yf_mtround) M tiles 3.. (tokens >= 48) in further rounds
                mi_r = w % 3 + 3 * r_mt
                if (w < 6) & (mi_r < MT):
                    mi = mi_r
                    kk0 = kh * 20 + (w // 3) * 10
                    arow = c["x8"] + i64(mi * 16 + l % 16) * HID
                    brow = c["wqkv"] + i64(n0 + l % 16) * HID

                    def fa(i):
                        kb = (kk0 + i) * 128
                        xv = hx.gload(c["xs"] + i64((mi * 16 + l % 16) * (HID // 32) + kb // 32) * 4, I32, 4)
                        return ld_op(arow, kb, l), _ABST_XS[lds](xv)

                    def fb(i):
                        return _ABST_FB[lds](c, sm, l, n0, kh, (w // 3) * 10 + i)

                    acc = _ABST_LOOP1[lds](10, fa, fb)
                    hx.lstore(sm + ((w * 32 + l) * 8) * 4, acc)
                    hx.bar()
                    if (w < 3) & (mi_r < MT):
                        r0v = hx.lload(sm + ((w * 32 + l) * 8) * 4, F32, 8)
                        r1v = hx.lload(sm + (((w + 3) * 32 + l) * 8) * 4, F32, 8)
                        for i in range_constexpr(8):
                            v = r0v[i] + r1v[i]
                            hx.gstore(c["qkv_part"] + i64((kh * T + mi * 16 + (l // 16) * 8 + i) * NQKV + n0 + l % 16) * 4, v)

                else:
                    hx.bar()
                if fx.const_expr(r_mt + 1 < -(-MT // 3)):   # (yf_mtround) the LDS partials' slot is reused by the next round
                    hx.bar()
    else:
        for r_mt in range_constexpr(-(-MT // 3)):   # (yf_mtround) M tiles 3.. (tokens >= 48) in further rounds
            mi_r = w % 3 + 3 * r_mt
            if (w < 6) & (mi_r < MT):
                mi = mi_r
                kk0 = kh * 20 + (w // 3) * 10
                arow = c["x8"] + i64(mi * 16 + l % 16) * HID
                brow = c["wqkv"] + i64(n0 + l % 16) * HID

                def fa(i):
                    kb = (kk0 + i) * 128
                    xv = hx.gload(c["xs"] + i64((mi * 16 + l % 16) * (HID // 32) + kb // 32) * 4, I32, 4)
                    return ld_op(arow, kb, l), _ABST_XS[lds](xv)

                def fb(i):
                    return _ABST_FB[lds](c, sm, l, n0, kh, (w // 3) * 10 + i)

                acc = _ABST_LOOP1[lds](10, fa, fb)
                hx.lstore(sm + ((w * 32 + l) * 8) * 4, acc)
                hx.bar()
                if (w < 3) & (mi_r < MT):
                    r0v = hx.lload(sm + ((w * 32 + l) * 8) * 4, F32, 8)
                    r1v = hx.lload(sm + (((w + 3) * 32 + l) * 8) * 4, F32, 8)
                    for i in range_constexpr(8):
                        v = r0v[i] + r1v[i]
                        hx.gstore(c["qkv_part"] + i64((kh * T + mi * 16 + (l // 16) * 8 + i) * NQKV + n0 + l % 16) * 4, v)

            else:
                hx.bar()
            if fx.const_expr(r_mt + 1 < -(-MT // 3)):   # (yf_mtround) the LDS partials' slot is reused by the next round
                hx.bar()


@ASTRewriter.transform
def stage_Apub(c):
    """(fx-v3) CTAs 224..255 (no A GEMV): publisher p = b - 224 makes the x8 / xs of cols 160 p .. + 159 for every row
    (stage A's arithmetic: rstd from the 160 owners' partials, bf(x1 rstd nw), the 32-col MXFP8 block) -> global, the
    attention input normed (axn), one LL flag. c: t b w l sm TR x1a part2 anw apflag aptag x8 xs axn norm_eps stx pubflag pubtag."""
    t, b, w, l, sm, TR = c["t"], c["b"], c["w"], c["l"], c["sm"], c["TR"]
    if b >= 224:
        p = b - 224
        rr = fx.min(t // 5, I32(TR - 1))
        bc = p * 5 + t % 5
        col = bc * 32
        nv = [hx.gload(c["anw"] + i64(col + 8 * h) * 2, BF16, 8, align=16) for h in range(4)]
        hx.wait_flags(c["apflag"], 160, c["aptag"], w, l, 9, backoff=True, cnts=hx.apcnt_cnts(c, c["apflag"]))
        hx.bar()
        xv = [hx.gload(c["x1a"] + i64(rr * HID + col + 8 * h) * 2, BF16, 8, align=16) for h in range(4)]
        for p_ in range_constexpr(PASSES(TR)):   # (c2) rows 8.. a second pass of the waves
            wr = fx.min(rowoff(w, p_), I32(TR - 1))
            pv = [hx.gload(c["part2"] + i64(((l + 32 * kq) * MRW(TR) + wr) * 32 + 25) * 4, F32) for kq in range(5)]
            if rowoff(w, p_) < TR:
                sq = F32(0.0)
                for kq in range_constexpr(5):
                    sq = sq + pv[kq]
                for o in range_constexpr(5):
                    sq = sq + sq.shuffle_xor(16 >> o, 32)
                if l == 0:
                    hx.lstore(sm + 8192 + rowoff(w, p_) * 4, rsq(sq * F32(1.0 / HID) + F32(c["norm_eps"])))
        hx.bar()
        for rnd_ in range_constexpr((TR * 5 + 255) // 256):   # (c16) TR > 51: TR x 5 (row, col block) items exceed the 256 threads: one round a 256 (rows 52.. were never published)
            tt_ = t
            rr_ = rr
            bc_ = bc
            col_ = col
            nv_ = nv
            xv_ = xv
            if fx.const_expr(rnd_ > 0):
                tt_ = t + 256 * rnd_
                rr_ = fx.min(tt_ // 5, I32(TR - 1))
                bc_ = p * 5 + tt_ % 5
                col_ = bc_ * 32
                nv_ = [hx.gload(c["anw"] + i64(col_ + 8 * h) * 2, BF16, 8, align=16) for h in range(4)]
                xv_ = [hx.gload(c["x1a"] + i64(rr_ * HID + col_ + 8 * h) * 2, BF16, 8, align=16) for h in range(4)]
            if tt_ < TR * 5:
                rsr = hx.lload(sm + 8192 + rr_ * 4, F32)
                nb = [bf((xv_[h][e].to(F32) * rsr) * nv_[h][e].to(F32)) for h in range(4) for e in range(8)]
                vals = [nb[e].to(F32) for e in range(32)]
                am = F32(0.0)
                for e in range_constexpr(32):
                    am = fx.max(am, abs(vals[e]))
                code = e8m0_of(am)
                wds = q8words(vals, inv_pow2(code))
                if fx.const_expr("axn_only" not in c):   # (seam: the owners write stage A's x8 / xs; this publishes axn)
                    c["stx"](c["x8"] + i64(rr_ * HID + col_), fx.Vector.from_elements(wds[:4], I32))
                    c["stx"](c["x8"] + i64(rr_ * HID + col_ + 16), fx.Vector.from_elements(wds[4:], I32))
                    c["stx"](c["xs"] + i64(rr_ * (HID // 32) + bc_) * 4, code)   # (i32 codes: stage A reads the attention x8 scales as words)
                for h in range_constexpr(4):
                    c["stx"](c["axn"] + i64(rr_ * HID + col_ + 8 * h) * 2, fx.Vector.from_elements([nb[8 * h + e] for e in range(8)], BF16))
        hx.wait_storecnt0()
        hx.bar()
        if t == 0:
            hx.put(c["pubflag"] + i64(p) * 8, I32(0), c["pubtag"])


# ------------------------------------------------------------------ kv RMSNorm + RoPE + window write
def kv_fp8_lane8(xr):
    """A window row's MXFP8 (rope_window: fp8_groups of the BF16 row): a lane's 8 adjacent dims (f32 of BF16 values, 4
    lanes a 32-dim group) -> (the group's E8M0 code, 2 words of E4M3 bytes: clamp(x * 2^(127 - code), +-448), RNE)."""
    am = abs(xr[0])
    for e in range(1, 8):
        am = fx.max(am, abs(xr[e]))
    am = fx.max(am, am.shuffle_xor(1, 32))
    am = fx.max(am, am.shuffle_xor(2, 32))
    code = e8m0_of(am)
    inv = inv_pow2(code)
    cl = [fx.min(fx.max(xr[e] * inv, F32(-448.0)), F32(448.0)) for e in range(8)]
    return code, [hx.cvt_pk_fp8_w(hx.cvt_pk_fp8_w(0, cl[4 * h], cl[4 * h + 1], False), cl[4 * h + 2], cl[4 * h + 3], True)
                  for h in range(2)]


def rope_cs4(c, ppos, fip):
    """(cos, sin) of rotation pairs fip .. fip + 3 at position ppos (int64): 4-vectors (rope_ld)."""
    return rope_ld(c, "rcos", ppos, fip, 4), rope_ld(c, "rsin", ppos, fip, 4)


@ASTRewriter.transform
def _kv_rec_store(c, kw, c8, is_r, rot):
    """(kv_rec) a lane's 8 dims c8 .. of a window row (bf16, rotated) -> its share of the fp8_ds_mla record at slot kw
    of the layer's sliding-window cache, as vLLM's writer encodes it
    (fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert): the 448 NoPE dims as E4M3 with a UE8M0 scale a 64-block (8
    lanes), the 64 RoPE dims as bf16; the lane of a block's first dims stores its scale byte, the RoPE block's the
    record's pad byte."""
    code, wds = rec_lane8([rot[e].to(F32) for e in range(8)])
    data, scales = rec_addr(c["wkv"], c["wstr"], I32(WBLK_SH), fx.max(kw, I32(0)))
    if kw >= 0:
        if is_r:
            c["stx"](data + i64(NOPE + (c8 - NOPE) * 2), fx.Vector.from_elements(rot, BF16))
        else:
            c["stx"](data + i64(c8), fx.Vector.from_elements(wds, I32))
        if c8 % 64 == 0:
            c["stx"](scales + i64(c8 // 64), is_r.select(I32(0), code).to(fx.Int8))


KV_CTA0 = 224   # the kv CTAs: the Apub publishers (no A GEMV), ceil(TR / 4) of them


@ASTRewriter.transform
def stage_kv(c):
    t, b, TR = c["t"], c["b"], c["TR"]
    kb = b - KV_CTA0   # (the kv CTAs are past the A GEMV's: on CTAs 0, 1 the kv rows put their C, then every D, ~2.5 us late)
    kvc = (kb >= 0) & (kb * 4 < TR)
    if fx.const_expr(4 * (KVD // 8) != THREADS):
        raise ValueError("kvpre: one chunk a thread")
    rp_ = fx.min(fx.max(kb, I32(0)) * 4 + t // (KVD // 8), I32(TR - 1))
    c8p = (t % (KVD // 8)) * 8
    nwv = fx.Vector.filled(8, 0.0, F32)
    ppos = fx.Int64(0)
    kw = I32(-1)
    cv4 = fx.Vector.filled(4, 0.0, rope_ty(c))
    sv4 = fx.Vector.filled(4, 0.0, rope_ty(c))
    if kvc:   # (kvpre) the A2-independent loads first: kvnw, the position -> cos / sin, the ring row
        nwv = hx.gload(c["kvnw"] + i64(c8p) * 4, F32, 8)
        ppos = hx.gload(c["rpos"] + i64(rp_) * 8, fx.Int64)
        fip = fx.max((c8p - (HD - 64)) // 2, I32(0))
        if fx.const_expr(kv_rec_of(c)):
            # the row's record slot in the layer's sliding-window cache (a pad row, window length 0: not written)
            kw = (hx.gload(c["kmeta"] + i64(rp_ * KMETA + 1) * 4, I32) > 0).select(
                win_slot(c, hx.gload(c["kmeta"] + i64(rp_ * KMETA + 2) * 4, I32), I32(ppos)), I32(-1))
        else:
            kw = hx.gload(c["kvw"] + i64(rp_) * 4, I32)
        cv4, sv4 = rope_cs4(c, ppos, fip)
    if fx.const_expr("a2flag" in c):   # (v3 e3) the kv blocks of A2 (and their ss share)
        if kvc & (t < 32):
            hx.get(c["a2flag"] + i64(QL // 32 + fx.min(t, I32(NQKV // 32 - QL // 32 - 1))) * 8, c["a2tag"], 8)
        hx.bar()
    if kvc:
        for it in range_constexpr((4 * (KVD // 8) + THREADS - 1) // THREADS):
            i = t + it * THREADS
            r = kb * 4 + i // (KVD // 8)
            c8 = (i % (KVD // 8)) * 8
            if (i < 4 * (KVD // 8)) & (r < TR):
                # (v2) every load issued first (one round trip, not a chain): ss, the row, kvnw x 8, rope cos / sin x 4, kvw
                ssv = hx.gload(c["ss"] + i64(T + r) * 4, F32)
                hv = hx.gload(c["qkv"] + i64(r * NQKV + QL + c8) * 2, BF16, 8)   # (kvpre: the rest issued before the get)
                rk = rsq(ssv / F32(KVD) + F32(NORM_EPS))
                o8v = [bf(hv[e].to(F32) * rk * nwv[e]) for e in range(8)]
                c["stx"](c["kvn"] + i64(r * KVD + c8) * 2, fx.Vector.from_elements(o8v, BF16))
                is_r = c8 >= HD - 64
                rot = []
                for e in range_constexpr(0, 8, 2):
                    cs = cv4[e // 2].to(F32)
                    sn = sv4[e // 2].to(F32)
                    x0 = o8v[e].to(F32)
                    x1 = o8v[e + 1].to(F32)
                    rot.append(is_r.select(x0 * cs - x1 * sn, x0).to(BF16))
                    rot.append(is_r.select(x0 * sn + x1 * cs, x1).to(BF16))
                if fx.const_expr(kv_rec_of(c) and not kv_rec4_of(c)):
                    _kv_rec_store(c, kw, c8, is_r, rot)
                # the product's window row: e4m3 QAT a 32-group (rope_window._quantized_row)
                code, wds = kv_fp8_lane8([rot[e].to(F32) for e in range(8)])
                stp = (code << 23).bitcast(F32)
                rot = []
                for h in range_constexpr(2):
                    wd = wds[h]
                    a0, a1 = hx.fp8x2_to_f32(wd, False)
                    a2, a3 = hx.fp8x2_to_f32(wd, True)
                    rot += [(a0 * stp).to(BF16), (a1 * stp).to(BF16), (a2 * stp).to(BF16), (a3 * stp).to(BF16)]
                if fx.const_expr(kv_rec4_of(c)):
                    # the V4.1 window record (vLLM's _rope_quant_insert_mxfp8 form): the row's E4M3 bytes, then the
                    # UE8M0 code a 32 dims, at its slot of the layer's sliding-window cache
                    wrec = row_addr(c["wkv"], c["wstr"], I32(WBLK_SH), fx.max(kw, I32(0)), D.REC_WIN_V41)
                    if kw >= 0:
                        c["stx"](wrec + i64(c8), fx.Vector.from_elements(wds, I32))
                    if (kw >= 0) & (c8 % 32 == 0):
                        c["stx"](wrec + i64(KG_WIN_DATA + c8 // 32), code.to(fx.Int8))
                elif fx.const_expr(kv_rec_of(c)):
                    pass   # (the record is out: _kv_rec_store)
                elif fx.const_expr(kv_fp4_of(c)):
                    # FP4 KV: the window ring holds the MXFP8 row itself (rope_quant_window's): E4M3 bytes in the layer's
                    # data plane (row kw: slot * ring_slots + pos % ring_slots), the E8M0 code a 32 dims in its scale plane
                    kr = i64(kw + c["kring_off"])
                    if kw >= 0:
                        c["stx"](c["kwd"] + kr * KG_WIN_DATA + i64(c8), fx.Vector.from_elements(wds, I32))
                    if (kw >= 0) & (c8 % 32 == 0):
                        c["stx"](c["kws"] + kr * KG_WIN_SCALE + i64(c8 // 32), code.to(fx.Int8))
                else:
                    if kw >= 0:
                        c["stx"](c["kv"] + (i64(kw + c["kring_off"]) * KG_ROW + i64(c8)) * 2, fx.Vector.from_elements(rot, BF16))
    if fx.const_expr("a2flag" in c):   # (v3 e4) this CTA's kv ring rows out
        if kvc:
            hx.wait_storecnt0()
            hx.bar()
            if t == 0:
                hx.put(c["kvflag"] + i64(kb) * 8, I32(0), c["kvtag"])



@ASTRewriter.transform
def stage_kv_h(c, wh, lh, hwoff, tok):
    """(kvh) stage_kv's work on the kv CTAs' helper waves 8..15 (wh = wave - 8, lh = lane, t = thread - 256)."""
    t, b, TR = c["t"], c["b"], c["TR"]
    kb = b - KV_CTA0   # (the kv CTAs are past the A GEMV's: on CTAs 0, 1 the kv rows put their C, then every D, ~2.5 us late)
    kvc = (kb >= 0) & (kb * 4 < TR)
    if fx.const_expr(4 * (KVD // 8) != THREADS):
        raise ValueError("kvpre: one chunk a thread")
    rp_ = fx.min(fx.max(kb, I32(0)) * 4 + t // (KVD // 8), I32(TR - 1))
    c8p = (t % (KVD // 8)) * 8
    nwv = fx.Vector.filled(8, 0.0, F32)
    ppos = fx.Int64(0)
    kw = I32(-1)
    cv4 = fx.Vector.filled(4, 0.0, rope_ty(c))
    sv4 = fx.Vector.filled(4, 0.0, rope_ty(c))
    if kvc:   # (kvpre) the A2-independent loads first: kvnw, the position -> cos / sin, the ring row
        nwv = hx.gload(c["kvnw"] + i64(c8p) * 4, F32, 8)
        ppos = hx.gload(c["rpos"] + i64(rp_) * 8, fx.Int64)
        fip = fx.max((c8p - (HD - 64)) // 2, I32(0))
        if fx.const_expr(kv_rec_of(c)):
            # the row's record slot in the layer's sliding-window cache (a pad row, window length 0: not written)
            kw = (hx.gload(c["kmeta"] + i64(rp_ * KMETA + 1) * 4, I32) > 0).select(
                win_slot(c, hx.gload(c["kmeta"] + i64(rp_ * KMETA + 2) * 4, I32), I32(ppos)), I32(-1))
        else:
            kw = hx.gload(c["kvw"] + i64(rp_) * 4, I32)
        cv4, sv4 = rope_cs4(c, ppos, fip)
    if fx.const_expr("a2flag" in c):   # (kvh) every helper wave polls the kv blocks' A2 flags itself (no CTA barrier, no clock)
        if kvc:
            ad_ = c["a2flag"] + i64(QL // 32 + fx.min(lh, I32(NQKV // 32 - QL // 32 - 1))) * 8
            hn_ = I32(0)
            pg_ = (I32(0), I32(0))   # (typed before the branches: the wide-step arm assigns it in one wave only)
            if fx.const_expr(TR <= 8):   # the c1 / TP8 widths (TR <= 8): every helper wave polls the flags itself, as the head has it
                pg_ = hx.peek(ad_)
                while (pg_[1] != c["a2tag"]) & (hn_ < I32(1 << 25)):
                    hx.s_sleep(1)
                    hn_ = hn_ + 1
                    pg_ = hx.peek(ad_)
            elif wh == 0:   # wide steps: ONE helper wave a kv CTA polls the kv blocks' 16 A2 flags (global, SYS); its 7 siblings poll an LDS word it sets: the poll traffic of this site grew with TR (11 kv CTAs x 8 waves x 16 lanes)
                pg_ = hx.peek(ad_)
                bo_n = fx.Int32(0)
                st_ = I32(0)   # (cN stopcold)
                while (pg_[1] != c["a2tag"]) & (hn_ < I32(hx.BACKOFF_POLL_ITERS)) & (st_ == I32(0)):   # (round bound with the cold back-off: 1 << 25 rounds x ~15 us was ~8 min of silence, no expiry)
                    hx.s_sleep(1)
                    hn_ = hn_ + 1
                    st_ = hx.stop_cold(st_, hn_, hx.SITE_KV_A2)
                    pg_ = hx.peek(ad_)
                    bo_n = hx.poll_backoff(bo_n)
                hx.poll_fail_w((pg_[1] != c["a2tag"]) & (st_ == I32(0)), hx.SITE_KV_A2)
                if lh == 0:
                    hx.lstore(hx.lds_base() + hwoff + 8, c["a2tag"], scope="workgroup")
            else:
                while (hx.lload(hx.lds_base() + hwoff + 8, I32, scope="workgroup") != c["a2tag"]) & (hn_ < I32(hx.park_iters())):   # (cN kvlds) the siblings' LDS wait outlives wave 0's own bounded waits (park_iters: ~24 s, as nb_park), not 1 << 25 (~4.7 s: it expired first on a first-launch rank skew and named itself, not the wait that was stuck)
                    hx.s_sleep(1)
                    hn_ = hn_ + 1
                hx.poll_fail_w(hn_ >= I32(hx.park_iters()), hx.SITE_KV_LDS)
        hx.fence_acquire("workgroup")
    if kvc:
        for it in range_constexpr((4 * (KVD // 8) + THREADS - 1) // THREADS):
            i = t + it * THREADS
            r = kb * 4 + i // (KVD // 8)
            c8 = (i % (KVD // 8)) * 8
            if (i < 4 * (KVD // 8)) & (r < TR):
                # (v2) every load issued first (one round trip, not a chain): ss, the row, kvnw x 8, rope cos / sin x 4, kvw
                ssv = hx.gload(c["ss"] + i64(T + r) * 4, F32)
                hv = hx.gload(c["qkv"] + i64(r * NQKV + QL + c8) * 2, BF16, 8)   # (kvpre: the rest issued before the get)
                rk = rsq(ssv / F32(KVD) + F32(NORM_EPS))
                o8v = [bf(hv[e].to(F32) * rk * nwv[e]) for e in range(8)]
                c["stx"](c["kvn"] + i64(r * KVD + c8) * 2, fx.Vector.from_elements(o8v, BF16))
                is_r = c8 >= HD - 64
                rot = []
                for e in range_constexpr(0, 8, 2):
                    cs = cv4[e // 2].to(F32)
                    sn = sv4[e // 2].to(F32)
                    x0 = o8v[e].to(F32)
                    x1 = o8v[e + 1].to(F32)
                    rot.append(is_r.select(x0 * cs - x1 * sn, x0).to(BF16))
                    rot.append(is_r.select(x0 * sn + x1 * cs, x1).to(BF16))
                if fx.const_expr(kv_rec_of(c) and not kv_rec4_of(c)):
                    _kv_rec_store(c, kw, c8, is_r, rot)
                # the product's window row: e4m3 QAT a 32-group (rope_window._quantized_row)
                code, wds = kv_fp8_lane8([rot[e].to(F32) for e in range(8)])
                stp = (code << 23).bitcast(F32)
                rot = []
                for h in range_constexpr(2):
                    wd = wds[h]
                    a0, a1 = hx.fp8x2_to_f32(wd, False)
                    a2, a3 = hx.fp8x2_to_f32(wd, True)
                    rot += [(a0 * stp).to(BF16), (a1 * stp).to(BF16), (a2 * stp).to(BF16), (a3 * stp).to(BF16)]
                if fx.const_expr(kv_rec4_of(c)):
                    # the V4.1 window record (vLLM's _rope_quant_insert_mxfp8 form): the row's E4M3 bytes, then the
                    # UE8M0 code a 32 dims, at its slot of the layer's sliding-window cache
                    wrec = row_addr(c["wkv"], c["wstr"], I32(WBLK_SH), fx.max(kw, I32(0)), D.REC_WIN_V41)
                    if kw >= 0:
                        c["stx"](wrec + i64(c8), fx.Vector.from_elements(wds, I32))
                    if (kw >= 0) & (c8 % 32 == 0):
                        c["stx"](wrec + i64(KG_WIN_DATA + c8 // 32), code.to(fx.Int8))
                elif fx.const_expr(kv_rec_of(c)):
                    pass   # (the record is out: _kv_rec_store)
                elif fx.const_expr(kv_fp4_of(c)):
                    # FP4 KV: the window ring holds the MXFP8 row itself (rope_quant_window's): E4M3 bytes in the layer's
                    # data plane (row kw: slot * ring_slots + pos % ring_slots), the E8M0 code a 32 dims in its scale plane
                    kr = i64(kw + c["kring_off"])
                    if kw >= 0:
                        c["stx"](c["kwd"] + kr * KG_WIN_DATA + i64(c8), fx.Vector.from_elements(wds, I32))
                    if (kw >= 0) & (c8 % 32 == 0):
                        c["stx"](c["kws"] + kr * KG_WIN_SCALE + i64(c8 // 32), code.to(fx.Int8))
                else:
                    if kw >= 0:
                        c["stx"](c["kv"] + (i64(kw + c["kring_off"]) * KG_ROW + i64(c8)) * 2, fx.Vector.from_elements(rot, BF16))
    if fx.const_expr("a2flag" in c):   # (v3 e4) this CTA's kv ring rows out
        if kvc:   # (kvh) every helper wave drains, counts itself; wave 8 lane 0 puts kvflag once all 8 have
            hx.wait_storecnt0()
            hx.fence_release("workgroup")
            if lh == 0:
                hx.latomic_add_i32(hx.lds_base() + hwoff + 4, 1)
            if (wh == 0) & (lh == 0):
                hn2 = I32(0)
                while (hx.lload(hx.lds_base() + hwoff + 4, I32, scope="workgroup") < tok * 8 - 0) & (hn2 < I32(hx.park_iters())):   # (cN kvlds) as the siblings' wait above: not 1 << 25 (~4.7 s)
                    hx.s_sleep(1)
                    hn2 = hn2 + 1
                hx.poll_fail_w(hn2 >= I32(hx.park_iters()), hx.SITE_KV_CNT)
                hx.fence_acquire("workgroup")
                hx.put(c["kvflag"] + i64(kb) * 8, I32(0), c["kvtag"])


# ------------------------------------------------------------------ C: wq_b (rstd after the GEMM, RoPE)
# (MT == 1) the q_b GEMM's NKQ K128 steps over the 4 K-quarter waves of a tile, interleaved: quarter kq takes steps
# kq, kq + 4, ..; CQ_STEPS = ceil(NKQ / 4) a wave, and only the last one can run past NKQ (QL 1280: 10 steps -> 3/3/2/2;
# a dead step re-reads the last valid K block and multiplies a zero A, so it adds nothing)
NKQ = QL // 128
CQ_STEPS = (NKQ + 3) // 4
assert QL % 128 == 0


def cq_step(kq, i):
    """K128 step i of quarter kq, clamped into [0, NKQ) (the clamped ones are zeroed in faq)."""
    if i < CQ_STEPS - 1 or NKQ % 4 == 0:
        return kq + 4 * i
    return fx.min(kq + 4 * i, I32(NKQ - 1))


def stage_C_pre(c):
    """stage C's loads that need no A2 (issued before its wait): this wave's wqb K steps (MT == 1) and the epilogue's
    RoPE cos / sin. Plain python (no control flow): its values go to stage_C as c["preC"]. The step issues it before
    stage_kv, so the kv CTAs' (224 ..) weights are in flight during their kv rows (issued after them, their C ended
    ~1 us after every other CTA's: the last cflag, which D waits for)."""
    t, b, w, l, MT = c["t"], c["b"], c["w"], c["l"], c["MT"]
    if fx.const_expr(C_EPI8(MT)):   # (c1) the 8-wave epilogue's rows' positions first: the wqb loads below do not hold
        # the cos / sin loads behind them (the in-order load counter)
        wv_ = hx.opaque_v(w)
        rp_ = [hx.gload(c["rpos"] + i64((l // 16) * 8 + 2 * (wv_ % 4) + i) * 8, fx.Int64) for i in range(2)]
    preQ = None
    if MT == 1:   # (contract 6.5) this wave's wqb K steps issued before the wait
        n0p = (b + _jtile(w // 4) * CTAS) * 16
        brp = c["wqb"] + i64(n0p + l % 16) * QL
        preQ = [(ld_op(brp, cq_step(w % 4, i) * 128, l),
                 hx.gload(c["wqb_s"] + i64(((n0p + l % 16) // 32) * (QL // 32) + cq_step(w % 4, i) * 4), I32, align=4))
                for i in range(CQ_STEPS)]
    # the epilogue's RoPE cos / sin (position -> table row: two dependent loads a row) before the wait: they do not
    # depend on A2, and after it they were the epilogue's critical path (two serial round trips behind the GEMV)
    if fx.const_expr(C_EPI8(MT)):   # (c1) the epilogue on 8 waves: wave w tile w // 4, rows 2 (w % 4), + 1 of its 8
        n0_p = (b + _jtile(wv_ // 4) * CTAS) * 16
        fi_p = fx.max((n0_p % HD + l % 16 - (HD - 64)) // 2, I32(0))
        rcs = [(rope_ld(c, "rcos", rp_[i], fi_p).to(F32),
                rope_ld(c, "rsin", rp_[i], fi_p).to(F32)) for i in range(2)]   # (rope_cs's loads)
        return preQ, rcs
    mi_p = fx.min(w % 3, I32(MT - 1))
    n0_p = (b + _jtile(w // 3) * CTAS) * 16
    fi_p = fx.max((n0_p % HD + l % 16 - (HD - 64)) // 2, I32(0))
    rcs = [rope_cs(c, mi_p * 16 + (l // 16) * 8 + i, fi_p) for i in range(8)]
    return preQ, rcs


C_PAD = 1280   # (layout) bytes: the code saved, skipped over (the 81bfed6ca addresses past stage C, within ~64 B)


def _jtile(j):
    """wq_b's N tile (of NJ a CTA) of a wave's slot j: TP8 has one tile a CTA, so the waves of the second slot repeat tile 0."""
    return j if NJ == 2 else I32(0)


def C_EPI8(MT):
    """(c1) stage C's epilogue (the 4 quarter partials' sum, the row rstd, RoPE, the q stores) on all 8 waves: wave w
    tile w // 4, rows 2 (w % 4), + 1 of the lane's 8 -- not waves 0 / 3 each 8 rows in series (the same arithmetic)."""
    return MT == 1 and THREADS == 256


@ASTRewriter.transform
def stage_C(c):
    t, b, w, l, MT = c["t"], c["b"], c["w"], c["l"], c["MT"]
    if fx.const_expr("preC" in c):
        preQ, rcs = c["preC"]
    else:
        preQ, rcs = stage_C_pre(c)
    mi_p = fx.min(w % 3, I32(MT - 1))
    ACD = _acd(c)   # (tp8port acd, bit 32) the q blocks' regions: tags, A operand, codes and the row sums from the regions
    if fx.const_expr(ACD):
        if fx.const_expr(MT != 1 or not C_EPI8(MT) or "a2flag" not in c):
            raise ValueError("tp8p acd: stage_C's MT == 1 form, TR <= 6")
        if fx.const_expr(c["TR"] > 6):
            raise ValueError("tp8p acd: TR <= 6")
    if fx.const_expr("a2flag" in c):   # (v3 e3) the q blocks of A2 (wave 0: 2 flags a lane)
        if fx.const_expr(ACD):
            hx.wait_tags_r(c["qr8"] + i64(A2_BASE), *a2_wait_args(), c["a2tag"], w, l, 8)
        if fx.const_expr(not ACD):
            hx.wait_flags(c["a2flag"], QL // 32, c["a2tag"], w, l, 8)
        hx.bar()
    # the rows' sums of squares (complete once every A2 flag is in): issued before the GEMV, used after it
    ssl_ = a2_ss_ld(c) if ACD else None   # (acd: the 40 blocks' shares of the 6 rows: summed in a fixed order after the GEMV; plain python at trace time)
    if fx.const_expr(not ACD):
        if fx.const_expr(C_EPI8(MT)):
            ssv = [hx.gload(c["ss"] + i64((l // 16) * 8 + 2 * (w % 4) + i) * 4, F32) for i in range(2)]
        else:
            ssv = [hx.gload(c["ss"] + i64(mi_p * 16 + (l // 16) * 8 + i) * 4, F32) for i in range(8)]
    llvm.inline_asm(None, [], ".p2align 8", "", has_side_effects=True)   # (p2al CS) upstream size changes absorbed
    if fx.const_expr(MT == 1):
        # (v2) the CTA's 2 tiles x 4 K quarters on the 8 waves (operands in flight), partials summed in LDS by waves 0 / 4
        jq = _jtile(w // 4)
        kq = w % 4
        n0q = (b + jq * CTAS) * 16
        arq = c["qr8"] + i64(fx.min(l % 16, I32(c["TR"] - 1))) * QL   # (rows past TR: the last row again, cached)
        rowq_ = fx.min(l % 16, I32(c["TR"] - 1))

        def faq(i):
            kb = cq_step(kq, i) * 128
            a = _acd_a(c, ACD, arq, rowq_, kb, l)
            if fx.const_expr(i == CQ_STEPS - 1 and NKQ % 4 != 0):   # the ragged last step: zero A on the quarters past NKQ
                live = kq < I32(NKQ - 4 * (CQ_STEPS - 1))
                a = fx.Vector.from_elements([live.select(a[e], I32(0)) for e in range(16)], I32)
            return a, _acd_s(c, ACD, rowq_, kb, l)

        if fx.const_expr(NJ == 2):
            accq = mx_loop(CQ_STEPS, faq, lambda i: preQ[i])
            hx.lstore(c["sm"] + ((w * 32 + l) * 8) * 4, accq)
        else:   # NJ == 1: waves 4..7 repeat waves 0..3's tile and K quarter; the epilogue reads only waves 0..3's partials
            if w < 4:
                hx.lstore(c["sm"] + ((w * 32 + l) * 8) * 4, mx_loop(CQ_STEPS, faq, lambda i: preQ[i]))
        hx.bar()
    if fx.const_expr(C_EPI8(MT)):
        wv = hx.opaque_v(w)   # (in a VGPR: the row / address arithmetic not in SGPRs)
        j = _jtile(wv // 4)
        n0 = (b + j * CTAS) * 16
        i0 = 2 * (wv % 4)
        is_rope = n0 % HD >= HD - 64
        odd = (l & 1) == 1
        if fx.const_expr(ACD):
            s6_ = a2_ss_red(c, ssl_)   # (the 6 rows' sums, every lane the same) -> this lane's rows (l // 16) * 8 + i0 + 0 / 1
            ssv = [a2_pick6(s6_, (l // 16) * 8 + i0 + kk_) for kk_ in range(2)]
        for k in range(hx.opaque_s(I32(2)) if NJ == 2 else (w < 4).select(hx.opaque_s(I32(2)), I32(0))):   # (a runtime loop: one row's code; rows i0, i0 + 1; NJ == 1: waves 4..7 repeat waves 0..3's rows)
            a_ = hx.lload(c["sm"] + (((4 * j) * 32 + l) * 8 + i0 + k) * 4, F32)
            for qq in range_constexpr(1, 4):
                a_ = a_ + hx.lload(c["sm"] + (((4 * j + qq) * 32 + l) * 8 + i0 + k) * 4, F32)
            ssk = (k == 0).select(ssv[0], ssv[1])
            csk = (k == 0).select(rcs[0][0], rcs[1][0])
            snk = (k == 0).select(rcs[0][1], rcs[1][1])
            cvk = a_ * rsq(ssk / F32(QL) + F32(NORM_EPS))
            x = cvk.to(BF16).to(F32)
            y = cvk.shuffle_xor(1, 32).to(BF16).to(F32)
            rv_ = is_rope.select(odd.select(y * snk + x * csk, x * csk - y * snk), cvk)
            c["stx"](c["q"] + i64(((l // 16) * 8 + i0 + k) * NQ + n0 + l % 16) * 2, rv_.to(BF16))
    else:   # (M tiles 3.. in further rounds: waves 0..5 cover the three 16-token M tiles of a round, mi = w % 3 + 3 r_mt)
        MTS_ = (-(-MT // 3)) > 1 and "mts" in c   # (borrow mts) MT 4..6: a runtime switch (lflags bit 50, c["mts"] / c["mts_off"]), both forms in the ELF
        if fx.const_expr(MTS_):
            if c["mts"]:   # ON: a wave's M tiles w % 3 and w % 3 + 3 on ONE wq_b K chain sharing every B load (single-c16 m_tiles / mx_loop_m), not one chain (and one weight stream) a round
                if w < 6:
                    j2_u = _jtile(w // 3)
                    n02_u = (b + j2_u * CTAS) * 16
                    brow_u = c["wqb"] + i64(n02_u + l % 16) * QL

                    def fb_u(i):
                        kb_u = i * 128
                        return ld_op(brow_u, kb_u, l), hx.gload(c["wqb_s"] + i64(((n02_u + l % 16) // 32) * (QL // 32) + kb_u // 32), I32, align=4)

                    def fa_of_u(r_):
                        mi_c_u = fx.min(w % 3 + 3 * r_, I32(MT - 1))   # (a tile past MT: the last tile's rows again -- computed, never stored)
                        arow_c_u = c["qr8"] + i64(mi_c_u * 16 + l % 16) * QL

                        def fa(i):
                            kb_u = i * 128
                            return ld_op(arow_c_u, kb_u, l), hx.gload(c["qrs"] + i64((mi_c_u * 16 + l % 16) * (QL // 32) + kb_u // 32), I32, align=4)
                        return fa

                    accs_u = mx_loop_m(QL // 128, [fa_of_u(r_) for r_ in range(-(-MT // 3))], fb_u, D=MTS_D)   # (MTS_D-deep ring: 2 tiles x_u MTS_D A + MTS_D B in flight, about the VGPRs of the 4-deep one-tile ring)
                    for r_mt in range_constexpr(-(-MT // 3)):
                        mi_u = w % 3 + 3 * r_mt
                        if mi_u < MT:
                            acc_u = accs_u[r_mt]
                            if fx.const_expr(r_mt > 0):   # the preloaded sums of squares / RoPE cos, sin are those of tile w % 3: this round's tile mi_u
                                ssv_m_u = [hx.gload(c["ss"] + i64(mi_u * 16 + (l // 16) * 8 + i) * 4, F32) for i in range(8)]
                                fi_m_u = fx.max((n02_u % HD + l % 16 - (HD - 64)) // 2, I32(0))
                                rcs_m_u = [rope_cs(c, mi_u * 16 + (l // 16) * 8 + i, fi_m_u) for i in range(8)]
                            else:
                                ssv_m_u = ssv
                                rcs_m_u = rcs
                            cv_u = [acc_u[i] * rsq(ssv_m_u[i] / F32(QL) + F32(NORM_EPS)) for i in range(8)]
                            is_rope2_u = n02_u % HD >= HD - 64
                            fi_u = fx.max((n02_u % HD + l % 16 - (HD - 64)) // 2, I32(0))
                            odd2_u = (l & 1) == 1
                            res_u = []
                            for i in range_constexpr(8):
                                r_u = mi_u * 16 + (l // 16) * 8 + i
                                x_u = cv_u[i].to(BF16).to(F32)
                                y_u = cv_u[i].shuffle_xor(1, 32).to(BF16).to(F32)
                                cs_u, sn_u = rcs_m_u[i]
                                res_u.append(is_rope2_u.select(odd2_u.select(y_u * sn_u + x_u * cs_u, x_u * cs_u - y_u * sn_u), cv_u[i]))
                            for i in range_constexpr(8):
                                c["stx"](c["q"] + i64((mi_u * 16 + (l // 16) * 8 + i) * NQ + n02_u + l % 16) * 2, res_u[i].to(BF16))
            if c["mts_off"]:   # OFF: the original rounds (as below)
                for r_mt in range_constexpr(-(-MT // 3)):
                    mi = w % 3 + 3 * r_mt
                    if (w < 6) & (mi < MT):
                        j2 = _jtile(w // 3)
                        n02 = (b + j2 * CTAS) * 16
                        arow = c["qr8"] + i64(mi * 16 + l % 16) * QL
                        brow = c["wqb"] + i64(n02 + l % 16) * QL

                        def fa(i):
                            kb = i * 128
                            return ld_op(arow, kb, l), hx.gload(c["qrs"] + i64((mi * 16 + l % 16) * (QL // 32) + kb // 32), I32, align=4)

                        def fb(i):
                            kb = i * 128
                            return ld_op(brow, kb, l), hx.gload(c["wqb_s"] + i64(((n02 + l % 16) // 32) * (QL // 32) + kb // 32), I32, align=4)

                        if fx.const_expr(MT == 1):   # tile j2's 4 quarter partials (waves 4 j2 .. 4 j2 + 3), in order
                            acc = hx.lload(c["sm"] + (((4 * j2) * 32 + l) * 8) * 4, F32, 8)
                            for qq in range_constexpr(1, 4):
                                rv = hx.lload(c["sm"] + (((4 * j2 + qq) * 32 + l) * 8) * 4, F32, 8)
                                acc = fx.Vector.from_elements([acc[i] + rv[i] for i in range(8)], F32)
                        else:
                            acc = mx_loop(QL // 128, fa, fb)
                        if fx.const_expr(r_mt > 0):   # the preloaded sums of squares / RoPE cos, sin are those of tile w % 3: this round's tile mi
                            ssv_m = [hx.gload(c["ss"] + i64(mi * 16 + (l // 16) * 8 + i) * 4, F32) for i in range(8)]
                            fi_m = fx.max((n02 % HD + l % 16 - (HD - 64)) // 2, I32(0))
                            rcs_m = [rope_cs(c, mi * 16 + (l // 16) * 8 + i, fi_m) for i in range(8)]
                        else:
                            ssv_m = ssv
                            rcs_m = rcs
                        cv = [acc[i] * rsq(ssv_m[i] / F32(QL) + F32(NORM_EPS)) for i in range(8)]
                        is_rope2 = n02 % HD >= HD - 64
                        fi = fx.max((n02 % HD + l % 16 - (HD - 64)) // 2, I32(0))
                        odd2 = (l & 1) == 1
                        res = []
                        for i in range_constexpr(8):
                            r = mi * 16 + (l // 16) * 8 + i
                            x = cv[i].to(BF16).to(F32)
                            y = cv[i].shuffle_xor(1, 32).to(BF16).to(F32)
                            cs, sn = rcs_m[i]
                            res.append(is_rope2.select(odd2.select(y * sn + x * cs, x * cs - y * sn), cv[i]))
                        for i in range_constexpr(8):
                            c["stx"](c["q"] + i64((mi * 16 + (l // 16) * 8 + i) * NQ + n02 + l % 16) * 2, res[i].to(BF16))
        else:
            for r_mt in range_constexpr(-(-MT // 3)):
                mi = w % 3 + 3 * r_mt
                if (w < 6) & (mi < MT):
                    j2 = _jtile(w // 3)
                    n02 = (b + j2 * CTAS) * 16
                    arow = c["qr8"] + i64(mi * 16 + l % 16) * QL
                    brow = c["wqb"] + i64(n02 + l % 16) * QL

                    def fa(i):
                        kb = i * 128
                        return ld_op(arow, kb, l), hx.gload(c["qrs"] + i64((mi * 16 + l % 16) * (QL // 32) + kb // 32), I32, align=4)

                    def fb(i):
                        kb = i * 128
                        return ld_op(brow, kb, l), hx.gload(c["wqb_s"] + i64(((n02 + l % 16) // 32) * (QL // 32) + kb // 32), I32, align=4)

                    if fx.const_expr(MT == 1):   # tile j2's 4 quarter partials (waves 4 j2 .. 4 j2 + 3), in order
                        acc = hx.lload(c["sm"] + (((4 * j2) * 32 + l) * 8) * 4, F32, 8)
                        for qq in range_constexpr(1, 4):
                            rv = hx.lload(c["sm"] + (((4 * j2 + qq) * 32 + l) * 8) * 4, F32, 8)
                            acc = fx.Vector.from_elements([acc[i] + rv[i] for i in range(8)], F32)
                    else:
                        acc = mx_loop(QL // 128, fa, fb)
                    if fx.const_expr(r_mt > 0):   # the preloaded sums of squares / RoPE cos, sin are those of tile w % 3: this round's tile mi
                        ssv_m = [hx.gload(c["ss"] + i64(mi * 16 + (l // 16) * 8 + i) * 4, F32) for i in range(8)]
                        fi_m = fx.max((n02 % HD + l % 16 - (HD - 64)) // 2, I32(0))
                        rcs_m = [rope_cs(c, mi * 16 + (l // 16) * 8 + i, fi_m) for i in range(8)]
                    else:
                        ssv_m = ssv
                        rcs_m = rcs
                    cv = [acc[i] * rsq(ssv_m[i] / F32(QL) + F32(NORM_EPS)) for i in range(8)]
                    is_rope2 = n02 % HD >= HD - 64
                    fi = fx.max((n02 % HD + l % 16 - (HD - 64)) // 2, I32(0))
                    odd2 = (l & 1) == 1
                    res = []
                    for i in range_constexpr(8):
                        r = mi * 16 + (l // 16) * 8 + i
                        x = cv[i].to(BF16).to(F32)
                        y = cv[i].shuffle_xor(1, 32).to(BF16).to(F32)
                        cs, sn = rcs_m[i]
                        res.append(is_rope2.select(odd2.select(y * sn + x * cs, x * cs - y * sn), cv[i]))
                    for i in range_constexpr(8):
                        c["stx"](c["q"] + i64((mi * 16 + (l // 16) * 8 + i) * NQ + n02 + l % 16) * 2, res[i].to(BF16))
    if fx.const_expr("a2flag" in c):   # (v3 e4) this CTA's two q tiles out
        hx.wait_storecnt0()
        hx.bar()
        if t == 0:
            hx.put(c["cflag"] + i64(b) * 8, I32(0), c["ctag"])
            if fx.const_expr("ccnt" in c):   # (cN c1s1 S2, YF_HPPCNT) one arrival on the layer's C counter (umax to the epoch, +1; no return): hpp2 waits it on one lane
                hx.atomic_umax64_nr(c["ccnt"], (fx.Int64(c["cep"]) & fx.Int64(0xFFFFFFFF)) << fx.Int64(32))
                hx.atomic_add64_nr(c["ccnt"], 1)
    if fx.const_expr(C_EPI8(MT) and C_PAD > 0):   # (layout) the code the 8-wave A sums / C epilogue saved, skipped over:
        # every later stage at its former address (a branch over it, never executed)
        llvm.inline_asm(None, [], f"s_branch {C_PAD // 4 - 1}\n" + "s_nop 0\n" * (C_PAD // 4 - 1), "", has_side_effects=True)


# ------------------------------------------------------------------ D: attention (gathered keys), o as MXFP8
@ASTRewriter.transform
def _kg_rows(c, t, r0, jj, sm, o, RPC, TR):
    """This CTA's KC keys of each of its RPC rows -> absolute pool rows in LDS ids (attention.py _key_row: the
    n_sel selected rows first, then the window rows oldest first base + ring_off + (first + key - n_sel) % ring_slots); keys
    past kv_len = n_sel + count clamp to the last valid key's row (masked in the softmax); kv_len -> LDS kvl."""
    if t < RPC * KC:
        rr = t // KC
        tok = r0 + rr
        if fx.const_expr(TR % RPC != 0):   # the last cluster's rows past TR: the last row's keys (their outputs are not stored)
            tok = fx.min(tok, I32(TR - 1))
        first = hx.gload(c["kmeta"] + i64(tok * KMETA) * 4, I32)
        count = hx.gload(c["kmeta"] + i64(tok * KMETA + 1) * 4, I32)
        if fx.const_expr(kv_rec_of(c)):
            count = fx.min(count, I32(KG_WIN))
        else:
            base = hx.gload(c["kmeta"] + i64(tok * KMETA + 3) * 4, I32)
        nsel = fx.min(fx.max(hx.gload(c["knsel"] + i64(tok) * 4, I32), I32(0)), I32(KG_TOPK))   # index_plan.selected = winners(bound, TOPK)
        kvl = nsel + count
        key = fx.min(jj * KC + t % KC, kvl - 1)
        picked = key < nsel
        selr = hx.gload(c["ksel"] + i64(tok * KG_TOPK + fx.min(key, I32(KG_TOPK - 1))) * 4, I32)
        if fx.const_expr(kv_rec_of(c)):
            # vLLM's caches: a key is a record of one of two caches, tagged: 2 s a record of the kv source's compressed
            # cache (the selection's slot), 2 s + 1 one of the layer's sliding-window cache (window position first +
            # key - n_sel through the block table); a row with no key (kv_len 0) reads window slot 0 (masked)
            win = win_slot(c, hx.gload(c["kmeta"] + i64(tok * KMETA + 2) * 4, I32), fx.max(first + key - nsel, I32(0)))
            tag = picked.select(fx.max(selr, I32(0)) * 2, win * 2 + 1)
            hx.lstore(sm + o["ids"] + t * 4, (kvl > I32(0)).select(tag, I32(1)))
        elif fx.const_expr(kv_fp4_of(c)):
            win = base + c["kring_off"] + (first + key - nsel) % KG_RING
            # FP4 KV: a key is a row of one of two sources, tagged (packed_rows' tagged rows): 2 r a main pool row (E2M1),
            # 2 r + 1 a window ring row (MXFP8); a row with no key (kv_len 0) reads ring row 0 (masked)
            tag = picked.select(selr * 2, win * 2 + 1)
            hx.lstore(sm + o["ids"] + t * 4, (kvl > I32(0)).select(tag, I32(1)))
        else:
            win = base + c["kring_off"] + (first + key - nsel) % KG_RING
            hx.lstore(sm + o["ids"] + t * 4, picked.select(selr, win))
        if t % KC == 0:
            hx.lstore(sm + o["kvl"] + rr * 4, kvl)


@ASTRewriter.transform
def _kg_rows2(c, t, r0, s0, sm, o, RPC, TR):
    """(d1p) _kg_rows for BOTH blocks of the CTA (key segments s0, s0 + 1 of its RPC rows): thread t < 2 RPC KC, block t // (RPC KC), its ids at
    LDS ids + 4 t (block 1's past block 0's RPC KC words); the same loads / integers as _kg_rows per key; kv_len -> LDS kvl by block 0's threads."""
    NB1 = RPC * KC
    assert 2 * NB1 <= THREADS, (RPC, KC)
    if t < 2 * NB1:
        bk = t // NB1
        tb = t % NB1
        rr = tb // KC
        tok = r0 + rr
        if fx.const_expr(TR % RPC != 0):
            tok = fx.min(tok, I32(TR - 1))
        first = hx.gload(c["kmeta"] + i64(tok * KMETA) * 4, I32)
        count = hx.gload(c["kmeta"] + i64(tok * KMETA + 1) * 4, I32)
        base = hx.gload(c["kmeta"] + i64(tok * KMETA + 3) * 4, I32)
        nsel = fx.min(fx.max(hx.gload(c["knsel"] + i64(tok) * 4, I32), I32(0)), I32(KG_TOPK))
        kvl = nsel + count
        key = fx.min((s0 + bk) * KC + tb % KC, kvl - 1)
        picked = key < nsel
        selr = hx.gload(c["ksel"] + i64(tok * KG_TOPK + fx.min(key, I32(KG_TOPK - 1))) * 4, I32)
        win = base + c["kring_off"] + (first + key - nsel) % KG_RING
        if fx.const_expr(kv_fp4_of(c)):
            tag = picked.select(selr * 2, win * 2 + 1)
            hx.lstore(sm + o["ids"] + t * 4, (kvl > I32(0)).select(tag, I32(1)))
        else:
            hx.lstore(sm + o["ids"] + t * 4, picked.select(selr, win))
        if t % KC == 0:
            if bk == 0:
                hx.lstore(sm + o["kvl"] + rr * 4, kvl)


KDQ_IT = KC * 32 // THREADS   # (FP4 KV) decode: a wave a key, a lane 16 dims -- the CTA's KC keys in KDQ_IT passes
def _kg_rows_wave(c, l, tok, jj, kg0, NIT, TR):
    """(e1w) _kg_rows' pool row of key kg0 + l (lane l < NIT; other lanes a clamped copy) of row tok, computed by the
    wave that gathers it (the same loads / arithmetic as _kg_rows: the same integers), so the gather needs no CTA
    barrier behind _kg_rows' LDS ids."""
    first = hx.gload(c["kmeta"] + i64(tok * KMETA) * 4, I32)
    count = hx.gload(c["kmeta"] + i64(tok * KMETA + 1) * 4, I32)
    base = hx.gload(c["kmeta"] + i64(tok * KMETA + 3) * 4, I32)
    nsel = fx.min(fx.max(hx.gload(c["knsel"] + i64(tok) * 4, I32), I32(0)), I32(KG_TOPK))
    kvl = nsel + count
    key = fx.min(jj * KC + kg0 + fx.min(l, I32(NIT - 1)), kvl - 1)
    picked = key < nsel
    selr = hx.gload(c["ksel"] + i64(tok * KG_TOPK + fx.min(key, I32(KG_TOPK - 1))) * 4, I32)
    win = base + c["kring_off"] + (first + key - nsel) % KG_RING
    return picked.select(selr, win)


assert KC * 32 % THREADS == 0


def _iprefetch(kb):
    """Instruction prefetch of the next kb KB of code (s_prefetch_inst_pc_rel, 4 KB a request; step.iprefetch's)."""
    for off in range(0, kb * 1024, 4096):
        llvm.inline_asm(None, [], f"s_prefetch_inst_pc_rel {off}, null, 31", "", has_side_effects=True)


@ASTRewriter.transform
def _kg_fetch(c, t, sm, o, rr):
    """(FP4 KV) row rr's KC keys (tagged rows in LDS ids, _kg_rows): each key row's raw bytes -> its 528 B LDS slot by
    async 16-byte copies, as the BF16 rows are fetched: a wave a key (its format wave-uniform), lane l chunk l -- a window
    row 32 data chunks + lane 0 its 16 B of E8M0 codes; a main row 16 data chunks (lanes 0..15) + its 32 B of E4M3 scales
    (lanes 16, 17)."""
    w = t // 32
    l = t % 32
    if fx.const_expr(kv_rec4_of(c)):
        # vLLM's nvfp4_ds_mla family: a record's bytes are FP4 KV's staged row (data, then scales) -- a V4.1 window
        # record 33 chunks (lane l chunk l, lane 0 also its 16 scale bytes), an NVFP4 compressed record 18 (lanes 0..17)
        for it in range(hx.opaque_s(I32(KDQ_IT))):
            key = w + it * (THREADS // 32)
            idv = hx.lload(sm + o["ids"] + (rr * KC + key) * 4, I32)
            slot = sm + o["stg"] + (rr * KC + key) * KG_STG
            if (idv & I32(1)) != I32(0):
                wrec = row_addr(c["wkv"], c["wstr"], I32(WBLK_SH), idv >> 1, D.REC_WIN_V41)
                hx.async_to_lds_b128(wrec + i64(l * 16), slot + l * 16, 0)
                if l == 0:
                    hx.async_to_lds_b128(wrec + i64(KG_WIN_DATA), slot + KG_WIN_DATA, 0)
            if ((idv & I32(1)) == I32(0)) & (l < 18):
                hx.async_to_lds_b128(row_addr(c["mkv"], c["mstr"], c["msh"], idv >> 1, D.REC_MAIN_FP4) + i64(l * 16),
                                     slot + l * 16, 0)
        return
    if fx.const_expr(kv_rec_of(c)):
        # vLLM's records: a wave a key (its cache wave-uniform), lane l the record's 16-byte chunk l, lanes 0..3 also
        # chunks 32..35 and lane 4 its scale bytes -> the LDS slot's bytes REC .. (the 8 past them: the next record's)
        for it in range(hx.opaque_s(I32(KDQ_IT))):
            key = w + it * (THREADS // 32)
            idv = hx.lload(sm + o["ids"] + (rr * KC + key) * 4, I32)
            isw = (idv & I32(1)) != I32(0)
            data, scales = rec_addr(isw.select(c["wkv"], c["mkv"]), isw.select(c["wstr"], c["mstr"]),
                                    isw.select(I32(WBLK_SH), c["msh"]), idv >> 1)
            slot = sm + o["stg"] + (rr * KC + key) * KG_STG
            hx.async_to_lds_b128(data + i64(l * 16), slot + l * 16, 0)
            if l < 5:
                hx.async_to_lds_b128((l < 4).select(data + i64((32 + l) * 16), scales), slot + (32 + l) * 16, 0)
        return
    kwd, kws, kmd, kms = c["kwd"], c["kws"], c["kmd"], c["kms"]
    for it in range(hx.opaque_s(I32(KDQ_IT))):   # (a runtime loop: the D code runs cold each layer -- I-cache)
        key = w + it * (THREADS // 32)
        idv = hx.lload(sm + o["ids"] + (rr * KC + key) * 4, I32)
        r = i64(idv >> 1)
        slot = sm + o["stg"] + (rr * KC + key) * KG_STG
        if (idv & I32(1)) != I32(0):
            hx.async_to_lds_b128(kwd + r * KG_WIN_DATA + i64(l * 16), slot + l * 16, 0)
            if l == 0:
                hx.async_to_lds_b128(kws + r * KG_WIN_SCALE, slot + KG_WIN_DATA, 0)
        if ((idv & I32(1)) == I32(0)) & (l < 18):
            src = (l < 16).select(kmd + r * KG_MAIN_DATA + i64(l * 16), kms + r * KG_MAIN_SCALE + i64((l - 16) * 16))
            hx.async_to_lds_b128(src, slot + l * 16, 0)


def _fp8_row16(dst, d0, d1, sw, l):
    """(FP4 KV) a window ring row's 16 dims 16 l .. (16 E4M3 bytes d0 / d1, the scale dword sw holding their E8M0 code)
    -> 16 BF16 at LDS dst: e4m3 * 2^(code - 127), exact (packed_rows._read_plane, FP8)."""
    stp = hx.e8m0_f32((sw >> (((l // 2) % 4) * 8)) & I32(255))
    for h, d in enumerate((d0, d1)):
        v = hx.fp8x8_f32((d[0], d[1]))
        hx.lstore(dst + 16 * h, fx.Vector.from_elements([(v[e] * stp).to(BF16) for e in range(8)], BF16))


def _fp4_row16(dst, d0, sw, l):
    """(FP4 KV) a main pool row's 16 dims 16 l .. (8 bytes of E2M1 nibbles d0, even dim low; the scale dword sw holding
    their group's E4M3) -> 16 BF16 at LDS dst: e2m1 * f32(e4m3), exact (packed_rows._read_plane, FP4)."""
    sc = hx.e4m3_f32(sw >> ((l % 4) * 8))
    for h in range(2):
        v = hx.fp4x8_f32(d0[h])
        hx.lstore(dst + 16 * h, fx.Vector.from_elements([(v[e] * sc).to(BF16) for e in range(8)], BF16))


def _kg_load(sm, o, rr, key, l):
    """(FP4 KV) a staged key row's bytes for lane l: (tag, data 8 + 8 B, scale dword) -- a window row's 16 bytes at 16 l,
    a main row's 8 at 8 l (the next 8 unused)."""
    idv = hx.lload(sm + o["ids"] + (rr * KC + key) * 4, I32)
    slot = sm + o["stg"] + (rr * KC + key) * KG_STG
    isw = (idv & I32(1)) != I32(0)
    da = slot + isw.select(l * 16, l * 8)
    sa = slot + isw.select(KG_WIN_DATA + (l // 8) * 4, KG_MAIN_DATA + (l // 4) * 4)
    return idv, hx.lload(da, I32, 2), hx.lload(da + 8, I32, 2), hx.lload(sa, I32)


@ASTRewriter.transform
def _kg_store(sm, o, rr, key, l, ld, live):
    """(FP4 KV) one staged key row's lane share -> 16 BF16 of LDS k (the format branch wave-uniform)."""
    idv, d0, d1, sw = ld
    dst = sm + o["k"] + ((rr * 48 + key) * HP + l * 16) * 2
    if live & ((idv & I32(1)) != I32(0)):
        _fp8_row16(dst, d0, d1, sw, l)
    if live & ((idv & I32(1)) == I32(0)):
        _fp4_row16(dst, d0, sw, l)


@ASTRewriter.transform
def _kg_store_rec(sm, o, rr, key, l, live):
    """(kv_rec) one staged record's lane share -> 16 BF16 of LDS k: lanes 0..27 its NoPE dims 16 l .. (E4M3 times the
    64-block's scale 2^(code - 127), exact in BF16; a code no writer stores, < 16: an unwritten record, zeros), lanes
    28..31 its 64 RoPE dims, BF16 as stored."""
    slot = sm + o["stg"] + (rr * KC + key) * KG_STG
    dst = sm + o["k"] + ((rr * 48 + key) * HP + l * 16) * 2
    if live & (l < NOPE // 16):
        d0 = hx.lload(slot + l * 16, I32, 2)
        d1 = hx.lload(slot + l * 16 + 8, I32, 2)
        code = (hx.lload(slot + REC + (l // 16) * 4, I32) >> (((l // 4) % 4) * 8)) & I32(255)
        stp = (code < I32(16)).select(F32(0.0), hx.e8m0_f32(code))
        for h, d in enumerate((d0, d1)):
            v = hx.fp8x8_f32((d[0], d[1]))
            hx.lstore(dst + 16 * h, fx.Vector.from_elements([(v[e] * stp).to(BF16) for e in range(8)], BF16))
    if live & (l >= NOPE // 16):
        src = slot + NOPE + (l - NOPE // 16) * 32
        hx.lstore(dst, hx.lload(src, I32, 4))
        hx.lstore(dst + 16, hx.lload(src + 16, I32, 4))


@ASTRewriter.transform
def _kg_decode(c, t, sm, o, rr):
    """(FP4 KV) row rr's staged key rows (landed, after a barrier) -> BF16 rows of LDS k, as the BF16 pool's rows land
    there: a wave a key (its format branch wave-uniform), a lane 16 dims, every wave busy. A runtime loop, one key an
    iteration: the D code runs cold each layer -- fully unrolled (~8 KB of instructions) the decode took ~1.5 us more in
    I-cache misses than in its loop latency, and two keys an iteration measured slower than one."""
    w = t // 32
    l = t % 32
    for it in range(hx.opaque_s(I32(KDQ_IT))):
        key = w + it * (THREADS // 32)
        if fx.const_expr(kv_rec_of(c) and not kv_rec4_of(c)):
            _kg_store_rec(sm, o, rr, key, l, key < I32(KC))
        else:
            _kg_store(sm, o, rr, key, l, _kg_load(sm, o, rr, key, l), key < I32(KC))


def _tp8p_a(c):
    """(cN-tp8port-1216, plain python at trace time) the TP8-c1 port bitmask of this segment (SegPlan.tp8p): 2 = dmg (_d_merge without the LDS round trip); 0 where the key is absent."""
    return int(c["tp8p"]) if "tp8p" in c else 0


def _won(c):
    """(cN-attnfront-1216, plain python at trace time) bit 128 of the segment's YF_TP8P (TP8 ad8890052, C2b): the wo_a / wo_b WEIGHT operand loads (E4 Bw, F3 Bw)
    non-temporal; the scale words and the activation operands keep the default policy. Cache policy only (class A, bit-identical); False where the key is absent."""
    return bool(int(c["tp8p"]) & 128) if "tp8p" in c else False


def _sdt(c):
    """(cN sdtail, plain python at trace time) D's tail with LDS-only barriers and base + immediate merge loads: c["sdtail"] (SegPlan.sdtail); False where the key is absent."""
    return bool(c["sdtail"]) if "sdtail" in c else False


def _mg_load(c, cl, jj):
    """(c16 A+, NG > 1: QV 32, the generic merge) the loads of pass cl's merge, issued ahead: this thread's 16 partial words, the
    sink / (m, l) of qv min(t, QV - 1) (every thread; only t < QV use them), the RoPE cos / sin of its lanes' pairs. cl is clamped
    by the caller to a valid cluster (the last pass's absent clusters read a valid slot)."""
    t = c["t"] & I32(THREADS - 1)
    TR, RPC, QV = c["TR"], c["RPC"], c["QV"]
    c0 = cl * CL
    QW = 4 if QV * 32 // 4 <= THREADS else 8
    NG8 = QV * 32 // QW
    QG = QV // QW
    g8 = fx.min(t, I32(NG8 - 1))
    dd8 = g8 // QG
    q08 = (g8 % QG) * QW
    tq = fx.min(t, I32(QV - 1))
    if fx.const_expr(_sdt(c)):   # (sdtail) one 64-bit base a stream, partial p at + p * stride (an immediate offset): the same addresses; (m, l) one b64 load
        pvb = c["apart"] + i64((c0 * HD + jj * 32 + dd8) * QV + q08) * 2
        pv8 = [hx.gload(pvb + i64(p * HD * QV * 2), BF16, QW) for p in range(CL)]
        snk = hx.gload(c["sink"] + i64(_head_of(tq)) * 4, F32)
        mlb = c["aml"] + i64(c0 * QV * 2 + tq * 2) * 4
        mlv = [hx.gload(mlb + i64(p * QV * 2 * 4), F32, 2) for p in range(CL)]
        mp = [mlv[p][0] for p in range(CL)]
        lp = [mlv[p][1] for p in range(CL)]
    else:
        pv8 = [hx.gload(c["apart"] + i64(((c0 + p) * HD + jj * 32 + dd8) * QV + q08) * 2, BF16, QW) for p in range(CL)]
        snk = hx.gload(c["sink"] + i64(_head_of(tq)) * 4, F32)
        mp = [hx.gload(c["aml"] + i64((c0 + p) * QV * 2 + tq * 2) * 4, F32) for p in range(CL)]
        lp = [hx.gload(c["aml"] + i64((c0 + p) * QV * 2 + tq * 2 + 1) * 4, F32) for p in range(CL)]
    rrow = cl * RPC + fx.min(t // 8, I32(QV - 1)) // HPAD
    rrow = fx.min(rrow, I32(TR - 1))
    rf0 = fx.max(jj * 32 - (HD - 64), I32(0)) // 2
    rpp = hx.gload(c["rpos"] + i64(rrow) * 8, fx.Int64)
    rcv = rope_ld(c, "rcos", rpp, rf0 + 2 * (t % 8), 2)
    rsv = rope_ld(c, "rsin", rpp, rf0 + 2 * (t % 8), 2)
    if fx.const_expr(QV * 8 > THREADS):   # (RPC 3: QV 48 = 384 lanes; round 1 = qv 32 + t // 8, its own row's cos / sin)
        assert QV * 8 <= 2 * THREADS
        rrow1 = fx.min(cl * RPC + fx.min(t // 8 + THREADS // 8, I32(QV - 1)) // HPAD, I32(TR - 1))
        rpp1 = hx.gload(c["rpos"] + i64(rrow1) * 8, fx.Int64)
        rcv = [rcv, rope_ld(c, "rcos", rpp1, rf0 + 2 * (t % 8), 2)]
        rsv = [rsv, rope_ld(c, "rsin", rpp1, rf0 + 2 * (t % 8), 2)]
    return pv8, snk, mp, lp, rcv, rsv


def _d_mcl(b, g, TR, dg, first=False, pon=None):
    """The row cluster CTA b merges in _d_back's round g: b // CL + DCL g (round 0's preload: b // CL, the expressions as before d1p);
    (d1p compiled in) the lflags switch's on value pon picks 2 (b // CL) + g (the row clusters its hardware cluster produced)."""
    old = b // CL if first else b // CL + g * DCL
    if d_geom(TR, dg)["D1P"] and pon is not None:
        return pon.select(2 * (b // CL) + g, old)
    return old


@ASTRewriter.transform
def _d1m_foreign(c, dmon, ncl):
    """(d1m on) a CTA idle in pass 1 (b >= 16 n2): merge units u = q, q + idle, .. (< 16 n2; q = b - 16 n2, idle = 256 - 16 n2) -- unit u = (row
    cluster u // CL, merge slice u % CL) of the two-pass hardware clusters' pass-0 rows: wait its 16 flags (one lane), then the same _mg_load /
    _d_merge (the same partial order: bit for bit) and its dflag."""
    b = c["b"]
    n2 = ncl - DCL
    units = n2 * CL
    idle = CTAS - units
    K = -(-units // idle)
    assert K <= WP.D1M_CAP, (ncl, K)
    q = b - units
    for k in range_constexpr(K):
        u = q + k * idle
        if dmon & (q >= 0) & (u < units):
            cl_t = u // CL
            jj_t = u % CL
            _d1m_wait(c, cl_t)
            ldt = _mg_load(c, cl_t, jj_t)
            _d_merge(c, cl_t, jj_t, ldt[4], ldt[5], None, ldt)
            hx.bar()


@ASTRewriter.transform
def _d_back(c):
    """(c16 A+, NG > 1: RPC 2, QV 32, no WMERGE) every pass's merge past the one cluster sync: row cluster cl = b // CL + DCL * g;
    pass g + 1's loads are issued before pass g's merge arithmetic (the merge is load-latency bound: ~1.6 of its ~3 us)."""
    b, jj = c["b"], c["b"] % CL
    TR, RPC = c["TR"], c["RPC"]
    NG = d_geom(TR, c["dg"])["NG"]
    ncl = (TR + RPC - 1) // RPC
    ld = [None] * NG
    pon = _d1p_sw(c)[0]   # (d1p: the lflags switch's on value, None where not compiled in)
    ld[0] = _mg_load(c, fx.min(_d_mcl(b, 0, TR, c["dg"], True, pon), I32(ncl - 1)), jj)
    dmon, dmoff = _d1m_sw(c)
    for g in range_constexpr(NG):
        cl = _d_mcl(b, g, TR, c["dg"], False, pon)   # (d1p: hardware cluster h merges its own row clusters 2 h, 2 h + 1; else b // CL + DCL g)
        if fx.const_expr(g + 1 < NG):
            ld[g + 1] = _mg_load(c, fx.min(_d_mcl(b, g + 1, TR, c["dg"], False, pon), I32(ncl - 1)), jj)
        if fx.const_expr(d_geom(TR, c["dg"])["D1M"] and g == 0):   # (d1m) round 0: on, a two-pass hardware cluster's pass-0 rows are merged by an idle CTA
            if (cl < ncl) & (dmoff | ((b // CL + DCL) >= ncl)):
                _d_merge(c, cl, jj, ld[g][4], ld[g][5], None, ld[g])
        elif fx.const_expr(d_geom(TR, c["dg"])["D1E"] and kv_fp4_of(c) and g == 0):   # (d1e) round 0: on, a two-pass hardware cluster merged its pass-0 rows before pass 1
            if (cl < ncl) & (_d1e_sw(c)[1] | ((b // CL + DCL) >= ncl)):
                _d_merge(c, cl, jj, ld[g][4], ld[g][5], None, ld[g])
        else:
            if cl < ncl:
                _d_merge(c, cl, jj, ld[g][4], ld[g][5], None, ld[g])
        if fx.const_expr(_sdt(c) and ("dflag" in c) and not d_geom(TR, c["dg"])["D1M"]):   # (sdtail) LDS only: the merge's o8 / os stores were drained by its own wait_storecnt0 before the dflag put
            hx.bar_lds()   # the merge's last reads of ob (the k region's first KB) vs the next merge's writes
        else:
            hx.bar()   # the merge's last reads of ob (the k region's first KB) vs the next merge's writes
    if fx.const_expr(d_geom(TR, c["dg"])["D1M"]):
        _d1m_foreign(c, dmon, ncl)


@ASTRewriter.transform
def stage_D(c):
    """D: one pass (NG == 1: TR <= 30, the code of c1 / c2 / c4) or NG passes over the row clusters (c16)."""
    NG = d_geom(c["TR"], c["dg"])["NG"]
    if fx.const_expr(not d_geom(c["TR"], c["dg"])["AP"]):   # (band-mid: NG == 1 with RPC <= 2; RPC 3 at NG 1 takes the A+ form below with one pass)
        _stage_D_pass(c)
    else:
        if fx.const_expr(DCL * CL >= CTAS):   # (A16) every CTA is a D CTA
            for g in range(hx.opaque_s(I32(NG))):   # (a runtime loop: the D code runs cold each layer -- I-cache)
                _stage_D_pass(c, g)
                if fx.const_expr(_sdt(c) and not (d_geom(c["TR"], c["dg"])["D1E"] and kv_fp4_of(c))):   # (sdtail) LDS only: the pass's partial stores are released by cluster_sync's per-wave cluster release
                    hx.bar_lds()   # the next pass's key copies into the k region vs this pass's PV reads of it
                else:
                    hx.bar()   # the next pass's key copies into the k region vs this pass's PV reads of it
                if fx.const_expr(d_geom(c["TR"], c["dg"])["D1E"] and kv_fp4_of(c)):   # (d1e on) the pass-0 merge before pass 1, pass 1's keys under it
                    _d1e_mid(c, g)
            cluster_sync()   # (c16 A+) one cluster sync for all the passes' partials (apart / aml slots cl * CL + jj), then the merges
            _d_back(c)
        else:
            if c["b"] // CL < DCL:   # the D CTAs: the first DCL hardware clusters (the others are D-idle: mix / wo_a / kv)
                for g in range(hx.opaque_s(I32(NG))):
                    _stage_D_pass(c, g)
                    hx.bar()
                cluster_sync()
                _d_back(c)


@ASTRewriter.transform
def _d_zero(c, t, kb, sm, RPC):
    """The key rows 40..47 of each row's 48 key slots to zero (the WMMA's pad keys): the gathers write keys 0..39 only, so a pass past the first need not redo it."""
    NZ = RPC * (48 - KC) * HD // 8
    if fx.const_expr(NZ % THREADS == 0 and NZ <= 2 * THREADS):   # (c1: 2 chunks a thread) straight-line, t's range
        # known: shifts / masks, not a runtime loop's signed-division sequences (D runs cold each layer -- I-cache)
        for it in range_constexpr(NZ // THREADS):
            i = t + it * THREADS
            bb = i // ((48 - KC) * HD // 8)
            rem = i % ((48 - KC) * HD // 8)
            hx.lstore(sm + kb + ((bb * 48 + KC + rem // (HD // 8)) * HP + (rem % (HD // 8)) * 8) * 2, fx.Vector.filled(4, 0, I32))
    else:
        for it in range(hx.opaque_s(I32((NZ + THREADS - 1) // THREADS))):
            i = t + it * THREADS
            if i < NZ:
                bb = i // ((48 - KC) * HD // 8)
                rem = i % ((48 - KC) * HD // 8)
                hx.lstore(sm + kb + ((bb * 48 + KC + rem // (HD // 8)) * HP + (rem % (HD // 8)) * 8) * 2, fx.Vector.filled(4, 0, I32))


@ASTRewriter.transform
def _d_cwait(c, dw, dwv, w, l, sm, TR):
    """Every C CTA's q tiles (cflag), or the helper wave's LDS word: awaited once, before the first pass's q copies."""
    if fx.const_expr("cflag" in c):   # every C CTA's q tiles: only the q copies wait for them (not where dwait is False)
        if fx.const_expr(not dw):
            hx.wait_flags(c["cflag"], CTAS, c["ctag"], w, l, 8)
            hx.bar()
        else:
            if hx.likely(dwv):
                # (hpp2) helper wave 8 polled C's flags from the layer's entry (step.target_layer): its LDS tag
                if w == 0:
                    h0 = fx.Int64(0)
                    while (hx.lload(sm + hpp_word(TR, c["dg"]), I32, scope="workgroup") != c["ctag"]) & (h0 < fx.Int64(hx.POLL_ITERS)):
                        h0 = h0 + fx.Int64(1)
                        hx.s_sleep(1)
                    hx.poll_fail_w(h0 >= fx.Int64(hx.POLL_ITERS), hx.SITE_DCWAIT)
                hx.bar()


@ASTRewriter.transform
def _d_soft_p(sm, o, sv, kval, m, sq, sg):
    """(band-mid R6 d1w) the softmax body past the row max (p bf16, the pad keys, m, the row's partial exp sum): the same ops as the inline body of
    the old path, called with the in-wave max."""
    pb = [expf(sv[e] - m).to(BF16) for e in range(8)]
    pb = [kval[e].select(pb[e], BF16(0.0)) for e in range(8)]   # keys >= kv_len: no weight
    ssum = F32(0.0)
    for e in range_constexpr(8):
        ssum = ssum + pb[e].to(F32)
    hx.lstore(sm + o["p"] + (sq * KP + sg * 8) * 2, fx.Vector.from_elements(pb, BF16))
    if sg == 0:
        z = fx.Vector.filled(4, 0, I32)
        hx.lstore(sm + o["p"] + (sq * KP + 40) * 2, z)
        hx.lstore(sm + o["p"] + (sq * KP + 48) * 2, z)
        hx.lstore(sm + o["p"] + (sq * KP + 56) * 2, z)
        hx.lstore(sm + o["m"] + sq * 4, m)
    hx.lstore(sm + o["red2"] + (sq * 5 + sg) * 4, ssum)


@ASTRewriter.transform
def _d_soft_red(sm, o, sv, kval, mloc, sq, sg, a5):
    """D's softmax past the 8-key partial max, the original form: the 5 partial maxes of a row through LDS `red` and the CTA barrier b6, then the body."""
    if a5:
        hx.lstore(sm + o["red"] + (sq * 5 + sg) * 4, mloc)
    hx.bar()
    if a5:
        m = hx.lload(sm + o["red"] + sq * 5 * 4, F32)
        for g in range_constexpr(1, 5):
            m = fx.max(m, hx.lload(sm + o["red"] + (sq * 5 + g) * 4, F32))
        _d_soft_p(sm, o, sv, kval, m, sq, sg)


@ASTRewriter.transform
def _d_soft_w(sm, o, sv, kval, mloc, sq, sg, a5, l):
    """(band-mid R6 d1w) the same with a row's 5 partial maxes inside one wave: 5 lane gathers in the order g = 0..4, no LDS, no barrier."""
    mi_ = mloc.bitcast(I32)
    g0_ = (l // 5) * 5
    mw = hx.lane_gather(mi_, g0_).bitcast(F32)
    for g in range_constexpr(1, 5):
        mw = fx.max(mw, hx.lane_gather(mi_, fx.min(g0_ + g, I32(31))).bitcast(F32))
    if a5:
        _d_soft_p(sm, o, sv, kval, mw, sq, sg)


@ASTRewriter.transform
def _d_qcopy(c, t, sm, o, r0, QV, RPC, TR):
    """(d1p) the q copies of _stage_D_pass (its rows' QV head rows -> LDS q), the same copies."""
    for it in range(QV * HD // 8 // THREADS):
        i = t + it * THREADS
        qv = i // (HD // 8)
        cc = i % (HD // 8)
        qrow = r0 + qv // HPAD
        qh = qv % HPAD
        if fx.const_expr(H < HPAD):   # (ragged tile) the padded rows copy the last head
            qh = fx.min(qh, I32(H - 1))
        if fx.const_expr(TR % RPC != 0):
            qrow = fx.min(qrow, I32(TR - 1))
        hx.async_to_lds_b128(c["q"] + i64((qrow * H + qh) * HD + cc * 8) * 2,
                             sm + o["q"] + (qv * HP + cc * 8) * 2, 0)


def _d1w_of(c):
    """(width plan) d1w compiled in for this segment: the caller's c["d1w"] (step: SegPlan.d1w); a D context without it fails the trace (as
    moe._midlean). Compiled in: both softmax forms in the ELF, c["d1won"] / c["d1woff"] (lflags switch 10) pick at run time."""
    assert "d1w" in c, "stage_D: c['d1w'] (SegPlan.d1w) missing"
    if c["d1w"]:
        assert "d1won" in c and "d1woff" in c, "stage_D: d1w compiled in without its lflags switch (d1won / d1woff)"
    return bool(c["d1w"])


def _d1p_sw(c):
    """(d1p, lflags switch 11) (on, off) run-time values where D1P is compiled in (step passes c["d1pon"] / c["d1poff"] when SegPlan.d1p);
    (None, None) elsewhere."""
    if not (d_geom(c["TR"], c["dg"])["D1P"] and kv_fp4_of(c)):   # (d1p's code path is the FP4 KV one)
        return None, None
    assert "d1pon" in c and "d1poff" in c, "stage_D: d1p compiled in without its lflags switch (d1pon / d1poff)"
    return c["d1pon"], c["d1poff"]


def _d1e_sw(c):
    """(d1e, lflags switch 32) (on, off) where D1E is compiled in (FP4 KV; step passes c["d1eon"] / c["d1eoff"] when SegPlan.d1e); (None, None) elsewhere."""
    if not (d_geom(c["TR"], c["dg"])["D1E"] and kv_fp4_of(c)):
        return None, None
    assert "d1eon" in c and "d1eoff" in c, "stage_D: d1e compiled in without its lflags switch (d1eon / d1eoff)"
    return c["d1eon"], c["d1eoff"]


@ASTRewriter.transform
def _kg_rows_p1(c, t, r1, jj, sm, o1, kvl1, RPC, TR):
    """(d1e) pass 1's ids by threads RPC KC .. 2 RPC KC - 1 in pass 0 (pass 0's own ids: threads < RPC KC, _kg_rows): rows r1 = (cl + DCL) RPC,
    the same segment jj; the same loads / integers as _kg_rows; the ids at o1 (pass 1's words), kv_len at LDS kvl1 (pass 0's kvl stays live)."""
    NB1 = RPC * KC
    assert 2 * NB1 <= THREADS, (RPC, KC)
    if (t >= NB1) & (t < 2 * NB1):
        tb = t - NB1
        rr = tb // KC
        tok = fx.min(r1 + rr, I32(TR - 1))   # (rows past TR in pass 1's cluster: the last row's keys, not stored)
        first = hx.gload(c["kmeta"] + i64(tok * KMETA) * 4, I32)
        count = hx.gload(c["kmeta"] + i64(tok * KMETA + 1) * 4, I32)
        base = hx.gload(c["kmeta"] + i64(tok * KMETA + 3) * 4, I32)
        nsel = fx.min(fx.max(hx.gload(c["knsel"] + i64(tok) * 4, I32), I32(0)), I32(KG_TOPK))
        kvl = nsel + count
        key = fx.min(jj * KC + tb % KC, kvl - 1)
        picked = key < nsel
        selr = hx.gload(c["ksel"] + i64(tok * KG_TOPK + fx.min(key, I32(KG_TOPK - 1))) * 4, I32)
        win = base + c["kring_off"] + (first + key - nsel) % KG_RING
        tag = picked.select(selr * 2, win * 2 + 1)
        hx.lstore(sm + o1["ids"] + tb * 4, (kvl > I32(0)).select(tag, I32(1)))
        if tb % KC == 0:
            hx.lstore(sm + kvl1 + rr * 4, kvl)


@ASTRewriter.transform
def _d1e_fetch(c, t, r0, r1, jj, sm, o, o2, RPC, TR, g, has1):
    """(d1e, the A+ pass's ids / fetch with the lflags switch 32) off, or pass 0: this pass's ids (_kg_rows) and key rows as before; on and pass 0:
    pass 1's ids too (threads RPC KC .., kv_len into kvl1) behind the same barrier (its key rows: in stage_D, under the early pass-0 merge); on and
    pass 1: nothing fetched here (the decode waits for the prefetched rows), kvl1 -> kvl for the softmax."""
    d1on, d1off = c["d1eon"], c["d1eoff"]
    if d1off | (g == 0):
        _kg_rows(c, t, r0, jj, sm, o, RPC, TR)
        if d1on & (g == 0) & has1:
            _kg_rows_p1(c, t, r1, jj, sm, o2, c["o"]["kvl1"], RPC, TR)
        hx.bar()
        for rr in range_constexpr(RPC):
            _kg_fetch(c, t, sm, o, rr)
    if d1on & (g != 0):
        if t < RPC:
            hx.lstore(sm + c["o"]["kvl"] + t * 4, hx.lload(sm + c["o"]["kvl1"] + t * 4, I32))


@ASTRewriter.transform
def _d1e_mid(c, g):
    """(d1e on, between pass 0 and pass 1 of a two-pass hardware cluster) pass 1's raw key rows -> the stage (free: pass 0's decode read it), then the
    cluster sync and the pass-0 row cluster's merge (the same _mg_load / _d_merge: bit for bit) -- the prefetch in flight under the sync and merge;
    pass 1's decode waits for it. Uniform over the hardware cluster (g, the bit, has1 are), so every CTA of it reaches the cluster sync."""
    t = c["t"] & I32(THREADS - 1)
    b, sm, o, TR, RPC = c["b"], c["sm"], c["o"], c["TR"], c["RPC"]
    ncl = (TR + RPC - 1) // RPC
    d1on = c["d1eon"]
    if d1on & (g == 0) & ((b // CL + DCL) < ncl):
        o2 = dict(o, ids=o["ids"] + RPC * KC * 4)
        for rr in range_constexpr(RPC):
            _kg_fetch(c, t, sm, o2, rr)
        cluster_sync()
        ld0 = _mg_load(c, b // CL, b % CL)
        _d_merge(c, b // CL, b % CL, ld0[4], ld0[5], None, ld0)
        hx.bar()


def _d1e_rows(cl, TR, RPC, on):
    """(d1e; plain python) (first row of pass 1's row cluster cl + DCL, does it exist) -- no IR where d1e is not compiled in."""
    if not on:
        return None, None
    return (cl + DCL) * RPC, (cl + DCL) < (TR + RPC - 1) // RPC


def _d1m_sw(c):
    """(d1m, lflags switch 31) (on, off) where D1M is compiled in (step passes c["d1mon"] / c["d1moff"] / c["d1mflag"] when SegPlan.d1m); (None, None)
    elsewhere."""
    if not d_geom(c["TR"], c["dg"])["D1M"]:
        return None, None
    assert "d1mon" in c and "d1moff" in c and "d1mflag" in c, "stage_D: d1m compiled in without its switch / flag region"
    return c["d1mon"], c["d1moff"]


@ASTRewriter.transform
def _d1m_wait(c, cl_t):
    """(d1m) an idle CTA's wait for the 16 pass-0 partial flags of row cluster cl_t: ONE lane (thread 0) peeks the 16 tagged words together and
    re-polls (cold back-off rounds read this rank's STOP: stop_cold), bounded (poll_bound), then the agent acquire and the CTA barrier."""
    t = c["t"] & I32(THREADS - 1)
    if t == 0:
        ad = [c["d1mflag"] + i64(cl_t * CL + k) * 8 for k in range(CL)]
        pg = [hx.peek(a_) for a_ in ad]
        bad = I32(0)
        for k in range_constexpr(CL):
            bad = bad | (pg[k][1] != c["dtag"]).select(I32(1), I32(0))
        hn = I32(0)
        st_ = I32(0)
        while (bad != 0) & (hn < I32(hx.poll_bound())) & (st_ == I32(0)):
            hx.s_sleep(1)
            hn = hn + 1
            st_ = hx.stop_cold(st_, hn, hx.SITE_D1M)
            pg = [hx.peek(a_) for a_ in ad]
            bad = I32(0)
            for k in range_constexpr(CL):
                bad = bad | (pg[k][1] != c["dtag"]).select(I32(1), I32(0))
        hx.poll_fail_w((bad != 0) & (st_ == I32(0)), hx.SITE_D1M)
        hx.acquire_se()
    hx.bar()


def _d1p_diag(c):
    """(width plan, d1p DIAGNOSTICS) the build's (d1p_nopf, d1p_nohoist) from c["d1pd"] (step: the plan's parameters); required."""
    assert "d1pd" in c, "stage_D: c['d1pd'] (d1p diagnostics) missing"
    return tuple(bool(x) for x in c["d1pd"])


def _d_slot(b, g, TR, dg, pon=None):
    """(row cluster cl, key segment jj, partial slot bq, d1p's first segment s0) of CTA b in pass / block g. c1 / NG 1: cl = b // CL, jj = b % CL,
    bq = b. A+ (NG > 1 or RPC 3): row cluster b // CL + DCL g, slot cl CL + jj. (d1p) CTA k of hardware cluster h: row cluster 2 h + k // 8, segment
    2 (k % 8) + g."""
    cl = b // CL
    jj = b % CL
    G_ = d_geom(TR, dg)
    if G_["D1P"] and pon is not None:   # (lflags switch 11) on: the d1p map; off: the A+ map
        s0 = 2 * (jj % (CL // 2))
        cl2 = 2 * cl + jj // (CL // 2)
        cla = cl + g * DCL
        cls = pon.select(cl2, cla)
        jjs = pon.select(s0 + g, jj)
        return cls, jjs, cls * CL + jjs, s0
    if G_["AP"]:
        cl2 = cl + g * DCL
        return cl2, jj, cl2 * CL + jj, 0
    return cl, jj, b, 0


def _d1p_ids_o(o, g, RPC, pon, d2a=None):
    """(d1p / d1e) the LDS map with `ids` at block / pass g's words (g a runtime value: the second RPC KC words) when a switch that stages them there is
    on (d1p's pon, d1e's on value); o itself where neither is compiled in."""
    if d2a is not None:
        pon = d2a if pon is None else (pon | d2a)
    if pon is None:
        return o
    if isinstance(g, int):
        return dict(o, ids=o["ids"] + g * (RPC * KC * 4))
    return dict(o, ids=o["ids"] + pon.select(g * (RPC * KC * 4), I32(0)))


@ASTRewriter.transform
def _stage_D_pass(c, g=0):
    t, b, w, l, sm, o = c["t"], c["b"], c["w"], c["l"], c["sm"], c["o"]
    TR, RPC, QV = c["TR"], c["RPC"], c["QV"]
    # (code size: D runs cold each layer -- I-cache) t's range known: its divisions / remainders by powers of two are
    # shifts / masks, not signed-division sequences (t is an opaque value)
    t = t & I32(THREADS - 1)
    w = t // 32
    l = t % 32
    D1P = d_geom(TR, c["dg"])["D1P"] and kv_fp4_of(c)   # (d1p compiled in: FP4 KV only; the lflags switch 11 picks at run time)
    pon, poff = _d1p_sw(c)
    dmon_, dmoff_ = _d1m_sw(c)
    D1E = d_geom(TR, c["dg"])["D1E"] and kv_fp4_of(c)   # (d1e compiled in: FP4 KV; the lflags switch 32 picks at run time)
    if fx.const_expr(kv_rec_of(c) and (D1P or D1E)):   # (their key ids are the product's pool rows: _kg_rows2 / _kg_rows_p1)
        raise ValueError("vLLM's caches: D's one-block key ids only (a step of up to 30 rows)")
    d1eon_, d1eoff_ = _d1e_sw(c)
    g0_ = g == 0   # (d1m) before the softmax's `for g in range_constexpr(5)` rebinds g
    D1P_NOPF, D1P_NOHOIST = _d1p_diag(c)   # (d1p diagnostics: the build's d1p_nopf / d1p_nohoist through c)
    cl, jj, bq, s0 = _d_slot(b, g, TR, c["dg"], pon)   # (a plain helper: no name assigned in both branches of a const_expr if)
    od = _d1p_ids_o(o, g, RPC, pon, d1eon_)   # (d1p / d1e) block / pass g's ids words (the second set past the first) when on; o itself elsewhere
    o2 = _d1p_ids_o(o, 1, RPC, None, d1eon_)   # (d1e) pass 1's ids words
    r1, has1 = _d1e_rows(cl, TR, RPC, D1E)   # (d1e, pass 0) pass 1's row cluster cl + DCL: its first row, whether this CTA has a pass 1
    o1 = _d1p_ids_o(o, 1, RPC, pon)   # (d1p) block 1's (its prefetch in block 0)
    r0 = cl * RPC
    kb = o["k"]
    if fx.const_expr(kv_fp4_of(c)):   # (FP4 KV) D's code -> the I-cache while the kv rows' flags are awaited
        _iprefetch(12)
    # every row: ceil(TR / RPC) clusters (a draft width 5 B need not be a multiple of RPC)
    # dwait (the caller's, a wave's vector load of the layer's lflags issued here, used only at the q copies below):
    # False on the indexer layers -- there every C CTA's q tiles are written and stored out (s_wait_storecnt 0) before
    # its flag and before the device-wide handoff of all CTAS CTAs that precedes D (SELECT0, or INDEX_QUANT with no
    # scorer: step.py), so the q copies need no cflag poll (a satisfied poll is a ~0.6-0.9 us round trip on D's path).
    # Absent (the draft launch): always poll.
    dw = "dwait" in c
    dwv = c["dwait"] if dw else None
    if cl < (TR + RPC - 1) // RPC:
        if fx.const_expr(not d_geom(TR, c["dg"])["AP"]):
            assert QV * 8 <= THREADS   # (cN audit 1207) this path preloads RoPE for round 0 only (RPC 3 / QV 48 always has NG > 1: _mg_load carries both rounds)
            # (p1a) the merge's RoPE cos / sin (last 64 dims; position -> table row: two dependent loads) and sink weight: step
            # tables / weights only (no C output, no selection) -- issued before the kv-ring flag wait, rpos's round trip under the poll
            rrow = r0 + fx.min(t // 8, I32(QV - 1)) // HPAD   # (the merge: 8 lanes a qv)
            if fx.const_expr(WMERGE(QV)):   # (m8w) RoPE lanes l < 16 of wave w: qv 2 w + l // 8
                rrow = r0 + fx.min(w * 2 + (l % 16) // 8, I32(QV - 1)) // HPAD
            if fx.const_expr(TR % RPC != 0):
                rrow = fx.min(rrow, I32(TR - 1))
            rf0 = fx.max(jj * 32 - (HD - 64), I32(0)) // 2
            rpp = hx.gload(c["rpos"] + i64(rrow) * 8, fx.Int64)
            msk = _d_merge_sink(c, w, l)   # (c1) the merge's sink weight too
            if fx.const_expr("cflag" in c):   # (v3 e4) the kv ring rows first: the key rows load while C still runs
                hx.wait_flags(c["kvflag"], (TR + 3) // 4, c["kvtag"], w, l, 8)
                hx.bar()
            rcv = rope_ld(c, "rcos", rpp, rf0 + 2 * (t % 8), 2)   # this lane's 2 pairs
            rsv = rope_ld(c, "rsin", rpp, rf0 + 2 * (t % 8), 2)   # this lane's 2 pairs
        else:   # (c16: NG > 1 merges after all the passes, _d_back loads its own RoPE / sink) the kv ring flags once, in pass 0
            if fx.const_expr(D1P and not D1P_NOHOIST):
                if pon & (g == 0):   # (d1p on) both blocks' pool rows BEFORE the kv ring flag wait: index arithmetic only (kmeta / knsel / the owner's
                    # selection are complete before D; the ring rows' data are read by the fetch below, after the wait): the ids chain's
                    # dependent loads under the poll; the wait's barrier orders the ids words before the fetch
                    _kg_rows2(c, t, r0, s0, sm, o, RPC, TR)
            if fx.const_expr("cflag" in c):
                if g == 0:   # (c16 A+) once
                    hx.wait_flags(c["kvflag"], (TR + 3) // 4, c["kvtag"], w, l, 8)
                    hx.bar()
        if fx.const_expr(D1P):
            if pon & (g == 0):   # (d1p on) block 0's key rows staged now (block 1's: past block 0's decode, below); the ids words above
                if fx.const_expr(D1P_NOHOIST):   # (diagnostic) the ids here, past the flag wait
                    _kg_rows2(c, t, r0, s0, sm, o, RPC, TR)
                if fx.const_expr("cflag" not in c or D1P_NOHOIST):   # (with the kv flag wait its barrier already ordered them)
                    hx.bar()
                for rr in range_constexpr(RPC):
                    _kg_fetch(c, t, sm, o, rr)
            if fx.const_expr(D1P_NOPF):
                if pon & (g != 0):   # (diagnostic) block 1's keys fetched here (its ids were written in block 0, many barriers ago)
                    for rr in range_constexpr(RPC):
                        _kg_fetch(c, t, sm, o1, rr)
            if poff:   # (d1p off: the A+ pass's ids and fetch, as without d1p)
                _kg_rows(c, t, r0, jj, sm, o, RPC, TR)
                hx.bar()
                for rr in range_constexpr(RPC):
                    _kg_fetch(c, t, sm, o, rr)
        elif fx.const_expr(D1E):   # (d1e compiled in, no d1p: pass 1's ids early, its keys under the early pass-0 merge)
            _d1e_fetch(c, t, r0, r1, jj, sm, o, o2, RPC, TR, g, has1)
        else:
            _kg_rows(c, t, r0, jj, sm, o, RPC, TR)
            if fx.const_expr(kv_fp4_of(c)):   # (e1w) only the FP4 fetch reads _kg_rows' LDS ids across waves
                hx.bar()
            if fx.const_expr(kv_fp4_of(c)):   # FP4 KV: the raw key rows staged by async copies (decoded below)
                for rr in range_constexpr(RPC):
                    _kg_fetch(c, t, sm, o, rr)
            else:
                # a thread's keys consecutive (its 16 B chunk cc of NIT key rows): their pool rows are NIT LDS words loaded
                # together, then NIT gathers back to back -- the runtime loop waited for each key's LDS load (s_wait_dscnt 0)
                # before its gather, NIT serial LDS round trips on D's entry (the same bytes to the same LDS slots)
                NIT = KC * HD // 8 // THREADS
                assert NIT * THREADS == KC * HD // 8
                kg0 = (t // (HD // 8)) * NIT
                cc = t % (HD // 8)
                for rr in range_constexpr(RPC):
                    # (e1w) the wave's NIT pool rows computed in the wave (lane j: key kg0 + j), broadcast by ds_bpermute
                    tok_ = r0 + rr
                    if fx.const_expr(TR % RPC != 0):
                        tok_ = fx.min(tok_, I32(TR - 1))
                    idw = _kg_rows_wave(c, l, tok_, jj, kg0, NIT, TR)
                    idl = [hx.lane_gather(idw, I32(j)) for j in range(NIT)]   # absolute pool rows
                    for j in range_constexpr(NIT):
                        hx.async_to_lds_b128(c["kv"] + (i64(idl[j]) * KG_ROW + i64(cc * 8)) * 2,
                                             sm + o["k"] + ((rr * 48 + kg0 + j) * HP + cc * 8) * 2, 0)
        if fx.const_expr(not d_geom(TR, c["dg"])["AP"]):
            _d_zero(c, t, o["k"], sm, RPC)
        else:
            if g == 0:   # (c16 A+) the pad keys stay zero across the passes
                _d_zero(c, t, o["k"], sm, RPC)
        if fx.const_expr(kv_fp4_of(c)):   # FP4 KV: the staged key rows -> BF16 key rows, while C still runs
            hx.wait_asynccnt0()
            hx.bar()
            for rr in range_constexpr(RPC):
                _kg_decode(c, t, sm, od, rr)   # (d1p: block g's ids; otherwise od is o)
        if fx.const_expr("cflag" in c):   # every C CTA's q tiles: only the q copies wait for them (not where dwait is False)
            if fx.const_expr(not d_geom(TR, c["dg"])["AP"]):
                _d_cwait(c, dw, dwv, w, l, sm, TR)
            else:
                if g == 0:   # (c16 A+) once: the flags stay satisfied
                    _d_cwait(c, dw, dwv, w, l, sm, TR)
        if fx.const_expr(D1P):
            if poff | (g == 0):   # (d1p on: the CTA's rows are the same in both blocks, q copied once -- the q region is not written again before the merge; off: every pass)
                _d_qcopy(c, t, sm, o, r0, QV, RPC, TR)
        else:
            for it in range(QV * HD // 8 // THREADS):
                i = t + it * THREADS
                qv = i // (HD // 8)
                cc = i % (HD // 8)
                qrow = r0 + qv // HPAD
                qh = qv % HPAD
                if fx.const_expr(H < HPAD):   # (ragged tile) the padded rows copy the last head
                    qh = fx.min(qh, I32(H - 1))
                if fx.const_expr(TR % RPC != 0):
                    qrow = fx.min(qrow, I32(TR - 1))
                hx.async_to_lds_b128(c["q"] + i64((qrow * H + qh) * HD + cc * 8) * 2,
                                     sm + o["q"] + (qv * HP + cc * 8) * 2, 0)
        pp = c["apart"] + i64(bq * QV * HD) * 2
        hx.wait_asynccnt0()
        hx.bar()
        if fx.const_expr(D1P and not D1P_NOPF):
            if pon & (g == 0):   # (d1p on) block 1's raw key rows -> the stage, free past this barrier (block 0's decode read it before): in flight under
                # block 0's QK / softmax / PV (no wait_asynccnt in them); block 1's decode waits for them
                for rr in range_constexpr(RPC):
                    _kg_fetch(c, t, sm, o1, rr)
        for tt in range(hx.opaque_s(I32(2))):   # (opaque trip count: kept a loop)
            tile = w + tt * 8
            if tile < RPC * 3:
                mi = tile // 3
                ni = tile % 3
                acc = fx.Vector.filled(8, 0.0, F32)
                # (qkb) QKB steps' q / key operands loaded together, then their WMMAs: the unbatched loop was compiled
                # with an s_wait_dscnt 0 before every WMMA (a serial LDS round trip a step) wherever the register
                # allocation allowed no earlier issue; the same WMMAs in the same order, the same accumulator
                for kg in range_constexpr(HD // 32 // QKB):
                    avs, bvs = [], []
                    for kj in range_constexpr(QKB):
                        d0 = (kg * QKB + kj) * 32 + (l // 16) * 16
                        avs.append(hx.lload(sm + o["q"] + ((mi * HPAD + l % 16) * HP + d0) * 2, BF16, 16))
                        bvs.append(hx.lload(sm + kb + ((mi * 48 + ni * 16 + l % 16) * HP + d0) * 2, BF16, 16))
                    for kj in range_constexpr(QKB):
                        acc = hx.wmma_bf16(avs[kj], bvs[kj], acc)
                for i in range_constexpr(8):
                    hx.lstore(sm + o["s"] + ((mi * HPAD + (l // 16) * 8 + i) * 48 + ni * 16 + l % 16) * 4, acc[i] * c["scale"])
        hx.bar()
        if fx.const_expr(_d1w_of(c)):   # (band-mid R6 d1w, lflags switch 10) on: a row's 5 threads in one wave (lanes 5 r .. 5 r + 4 of wave w hold row 6 w + r); off: t // 5
            assert QV <= 6 * (THREADS // 32), QV
            won = c["d1won"]
            sg = won.select(l % 5, t % 5)
            a5 = won.select((l < 30) & (w * 6 + l // 5 < QV), t < QV * 5)
            sq = won.select(fx.min(w * 6 + l // 5, I32(QV - 1)), fx.min(t // 5, I32(QV - 1)))
        else:
            sg = t % 5
            a5 = t < QV * 5
            sq = fx.min(t // 5, I32(QV - 1))
        svv = hx.lload(sm + o["s"] + (sq * 48 + sg * 8) * 4, F32, 8)
        sv = [svv[e] for e in range(8)]
        kvl = hx.lload(sm + o["kvl"] + (sq // HPAD) * 4, I32)   # keys >= this row's kv_len take no weight
        kval = [(jj * KC + sg * 8 + e) < kvl for e in range(8)]
        sv = [kval[e].select(sv[e], F32(-1e30)) for e in range(8)]
        mloc = sv[0]
        for e in range_constexpr(1, 8):
            mloc = fx.max(mloc, sv[e])
        if fx.const_expr(_d1w_of(c)):   # (d1w) on: the row max inside the wave, partials g = 0..4 in the old order (no LDS, no barrier b6); off: the b6 form (a uniform branch: the layer row's bit)
            if c["d1won"]:
                _d_soft_w(sm, o, sv, kval, mloc, sq, sg, a5, l)
            if c["d1woff"]:
                _d_soft_red(sm, o, sv, kval, mloc, sq, sg, a5)
        else:   # (the old path; in a helper so that the rewriter sees no name of this if assigned in both branches -- 'm' initialized as None broke the trace)
            _d_soft_red(sm, o, sv, kval, mloc, sq, sg, a5)
        hx.bar()
        if t < QV:
            s5 = F32(0.0)
            for g in range_constexpr(5):
                s5 = s5 + hx.lload(sm + o["red2"] + (t * 5 + g) * 4, F32)
            hx.lstore(sm + o["l"] + t * 4, s5)
            if fx.const_expr("a1flag" not in c):   # (dmo) this segment's m / l out now (m in LDS past the barrier above),
                # before the PV tiles: no CTA barrier after them only to read m / l back
                hx.gstore(c["aml"] + i64(bq * QV * 2 + t * 2) * 4, hx.lload(sm + o["m"] + t * 4, F32))
                hx.gstore(c["aml"] + i64(bq * QV * 2 + t * 2 + 1) * 4, s5)
        hh = l // 16
        for rr in range(hx.opaque_s(I32(RPC))):   # runtime loops over the rows and the 4 N tiles (code size; opaque trip
            # counts: LLVM would unroll constant ones back)
            av = []
            for ks in range_constexpr(2):
                p0 = hx.lload(sm + o["p"] + ((rr * HPAD + l % 16) * KP + ks * 32 + 8 * hh) * 2, BF16, 8)
                p1 = hx.lload(sm + o["p"] + ((rr * HPAD + l % 16) * KP + ks * 32 + 16 + 8 * hh) * 2, BF16, 8)
                av.append(fx.Vector.from_elements([p0[e] for e in range(8)] + [p1[e] for e in range(8)], BF16))
            vl = {}   # (qkb) every ds_load_tr16 of the 4 N tiles before their WMMAs (the loads were one round trip a tile)
            for n in range_constexpr(4):
                nd_ = w * 4 + n
                for ks in range_constexpr(2):
                    for blk in range_constexpr(2):
                        if fx.const_expr(ks * 32 + blk * 16 < 48):
                            vl[(n, ks, blk)] = hx.ds_load_tr16(sm + o["k"] + ((rr * 48 + ks * 32 + blk * 16 + 8 * hh + l % 8) * HP + nd_ * 16 + 8 * ((l // 8) % 2)) * 2)
            for n in range_constexpr(4):
                nd = w * 4 + n
                acc = fx.Vector.filled(8, 0.0, F32)
                for ks in range_constexpr(2):
                    parts = []
                    for blk in range_constexpr(2):
                        if fx.const_expr(ks * 32 + blk * 16 >= 48):
                            # keys 48..63 (p = 0) lie past this row's 48 key slots, in the next row's keys or the q
                            # region: zeros, not those values (0 x NaN there made a NaN row poison its neighbour --
                            # across requests in the draft's 3-row clusters)
                            parts += [BF16(0.0)] * 8
                        else:
                            v8 = vl[(n, ks, blk)]
                            parts += [v8[e] for e in range(8)]
                    acc = hx.wmma_bf16(av[ks], fx.Vector.from_elements(parts, BF16), acc)
                if fx.const_expr(WMERGE(QV)):   # [qv / 4][dim][qv % 4]: the merge's wave reads its 4 qv x 32 dims contiguous
                    qg = (rr * HPAD + (l // 16) * 8) // 4
                    for h2 in range_constexpr(2):
                        hx.gstore(pp + i64(((qg + h2) * HD + nd * 16 + l % 16) * 4) * 2,
                                  fx.Vector.from_elements([acc[4 * h2 + i].to(BF16) for i in range(4)], BF16))
                else:
                    hx.gstore(pp + i64((nd * 16 + l % 16) * QV + rr * HPAD + (l // 16) * 8) * 2,
                              fx.Vector.from_elements([acc[i].to(BF16) for i in range(8)], BF16))
        if fx.const_expr("a1flag" in c):   # (design 8: A1) the partials out: one LL flag; the merge runs on the A2 CTAs
            hx.bar()
            if t < QV:
                hx.gstore(c["aml"] + i64(bq * QV * 2 + t * 2) * 4, hx.lload(sm + o["m"] + t * 4, F32))
                hx.gstore(c["aml"] + i64(bq * QV * 2 + t * 2 + 1) * 4, hx.lload(sm + o["l"] + t * 4, F32))
            hx.wait_storecnt0()
            hx.bar()
            if t == 0:
                hx.put(c["a1flag"] + i64(cl * CL + jj) * 8, I32(0), c["a1tag"])
        else:
            if fx.const_expr(not d_geom(TR, c["dg"])["AP"]):
                mg = _d_merge_pre(c, cl, jj, w, l, msk)   # (c1) the merge's operand bases, before the cluster sync
                cluster_sync()
                _d_merge(c, cl, jj, rcv, rsv, mg)
            if fx.const_expr(d_geom(TR, c["dg"])["D1M"]):
                if dmon_ & g0_ & ((cl + DCL) < (TR + RPC - 1) // RPC):   # (d1m on) pass 0 of a two-pass hardware cluster: this segment's partial
                    # (apart, aml: stored above) out -> its tagged flag for the idle CTA that merges this row cluster (the dflag's writer pattern)
                    hx.wait_storecnt0()
                    hx.bar()
                    if t == 0:
                        hx.put(c["d1mflag"] + i64(cl * CL + jj) * 8, I32(0), c["dtag"])


def _d_merge_sink(c, w, l):
    """(c1, WMERGE) the merge's sink weight of lane l's qv 4 w + l // 8 (wave w < 4; others a clamped copy): loaded at D's
    entry with the RoPE rows (a load issued just before the cluster sync would hold its release fence)."""
    QV = c["QV"]
    if fx.const_expr(not WMERGE(QV)):
        return None
    return hx.gload(c["sink"] + i64(_head_of(fx.min(w * 2 + l // 16, I32(QV - 1)))) * 4, F32)   # (m8w) qv 2 w + l // 16


def _d_merge_pre(c, cl, jj, w, l, snk):
    """(c1, WMERGE) the merge's operand bases, before the cluster sync: lane l of wave w < 4 -- its partials' (dim l,
    qv 4 w ..; partial p at + p * QV * HD * 2 B, immediate offsets), its two (m, l) pairs' (qv 4 w + l // 8, segments
    2 (l % 8), + 1). The pointers are scalar table loads: issued here, not after the cluster barrier."""
    QV = c["QV"]
    if fx.const_expr(not WMERGE(QV)):
        return None
    c0 = cl * CL
    # (m8w) wave w: the dword of qv 2 w, 2 w + 1 (in [qv / 4][dim][qv % 4]); lane l: segment l % 16 of qv 2 w + l // 16
    pvb = c["apart"] + i64(c0 * QV * HD * 2) + i64((((w // 2) * HD + jj * 32 + l) * 4 + (w % 2) * 2) * 2)
    mlb = c["aml"] + i64(c0 * QV * 2 * 4) + i64(((l % 16) * QV * 2 + (w * 2 + l // 16) * 2) * 4)
    return pvb, mlb, snk


@ASTRewriter.transform
def _d_merge(c, cl, jj, rcv, rsv, mg=None, pre=None):
    """D's merge of row cluster cl, dims jj * 32 .. + 31 of every head: the CL key segments' partials (apart / aml)
    log-sum-exp merged with the sink, RoPE of the last 64 dims, MXFP8 -> o8 / os, the e6 flag."""
    t, w, l, sm, o = c["t"], c["w"], c["l"], c["sm"], c["o"]
    TR, RPC, QV = c["TR"], c["RPC"], c["QV"]
    t = t & I32(THREADS - 1)   # (code size: t's range known, as in stage_D)
    w = t // 32
    l = t % 32
    r0 = cl * RPC
    c0 = cl * CL
    ob = sm + o["k"]
    if fx.const_expr(WMERGE(QV)):
        # c1 (QV 16): wave w < 4 merges qv 4 w .. + 3 (lane l: dim l of this CTA's 32), the qv its RoPE / MXFP8 lanes below
        # read -- every exchange in the merge stays inside the wave (LDS in program order, a wave barrier against code
        # motion), no CTA barrier. The weights by all 32 lanes: lane l of qv 4 w + l // 8 its segments 2 (l % 8), + 1 (one
        # (m, l) load each); the max by xor shuffles (exact in any order); exp / the l * f products as before, the products
        # summed in segment order by lane l % 8 == 0 (the same values, the same order: bit-identical)
        assert THREADS == 256   # (m8w: 8 waves x 2 qv = QV 16)
        if w < 8:   # (m8w) every wave: qv 2 w, 2 w + 1
            pvb, mlb, snk = mg
            pv2 = [hx.gload(pvb + i64(p * QV * HD * 2), I32) for p in range(CL)]   # (the bf16 pair of qv 2 w, 2 w + 1)
            ml = hx.gload(mlb, F32, 2)
            qw = w * 2 + l // 16
            sg = l % 16
            prd = ob + 4096   # (the key LDS: free past the cluster sync's CTA barrier; ob uses its first 2 KB; dmg: unused)
            M = fx.max(snk, ml[0])
            for sh in range_constexpr(4):
                M = fx.max(M, M.shuffle_xor(1 << sh, 32))
            f0 = expf(ml[0] - M)
            if fx.const_expr(not (_tp8p_a(c) & 2)):
                hx.lstore(sm + o["wgt"] + (qw * WG + sg) * 4, f0)
                hx.lstore(prd + (qw * CL + sg) * 4, ml[1] * f0)
                _wave_sync()
                if l % 16 == 0:
                    den = expf(snk - M)
                    pr = [hx.lload(prd + (qw * CL + 4 * k) * 4, F32, 4) for k in range(CL // 4)]
                    for p in range_constexpr(CL):
                        den = den + pr[p // 4][p % 4]
                    hx.lstore(sm + o["wgt"] + (qw * WG + CL) * 4, F32(1.0) / den)
                _wave_sync()
                dw = [I32(pv2[p]) for p in range(CL)]
                for e2 in range_constexpr(2):
                    qv = w * 2 + e2
                    wq = [hx.lload(sm + o["wgt"] + (qv * WG + 4 * k) * 4, F32, 4) for k in range(CL // 4)]
                    num = F32(0.0)
                    for p in range_constexpr(CL):
                        x = I32((dw[p] << 16) if e2 == 0 else (dw[p] & I32(-65536))).bitcast(F32)
                        num = num + x * wq[p // 4][p % 4]
                    hx.lstore(ob + (qv * 32 + l) * 4, (num * hx.lload(sm + o["wgt"] + (qv * WG + CL) * 4, F32)).to(BF16).to(F32))
                _wave_sync()
            else:
                # (tp8port dmg, TP8 1a3544d3f) den / weights without the LDS round trip and the wave syncs; bit-identical (class A)
                sp = ml[1] * f0
                def _fmabf(a, b):   # (RM2xf) a * b rounded ONCE to bf16 by v_fma_mixlo_bf16 (as the LDS merge's lowering; two roundings pk_mul + cvt differ by 1 bf16 ulp in ~1e-5 of the outputs)
                    r = llvm.inline_asm(hx.i32(), [F32(a).ir_value(), F32(b).ir_value()], "v_fma_mixlo_bf16 $0, $1, $2, neg(0)", "=v,v,v", has_side_effects=False)
                    return (I32(r) << 16).bitcast(F32)
                def _rl(x, ln):
                    return I32(hx._rd.readlane(hx.i32(), hx._v(I32(x.bitcast(I32))), hx._v(I32(ln)))).bitcast(F32)
                den = expf(snk - M)
                for p in range_constexpr(CL):   # (e4cs RM2x) den in the head's segment order e, s0 .. s15 (bit-identical to the LDS merge): DPP row_share:p = lane p of the 16-lane row
                    den = den + I32(llvm.call_intrinsic(I32.ir_type, "llvm.amdgcn.update.dpp.i32",
                                                         [I32(sp.bitcast(I32)).ir_value(), I32(sp.bitcast(I32)).ir_value(), I32(0x150 + p).ir_value(),
                                                          I32(0xF).ir_value(), I32(0xF).ir_value(), (fx.Int32(0) != fx.Int32(0)).ir_value()], [], [])).bitcast(F32)
                inv = F32(1.0) / den
                fw = [[_rl(f0, e2 * 16 + p) for p in range(CL)] for e2 in range(2)]   # one exp a lane; the 16 weights of each qv broadcast by readlane
                iv = [_rl(inv, 0), _rl(inv, 16)]
                for e2 in range_constexpr(2):
                    qv = w * 2 + e2
                    num = F32(0.0)
                    for p in range_constexpr(CL):
                        x = I32((pv2[p] << 16) if e2 == 0 else (pv2[p] & I32(-65536))).bitcast(F32)
                        num = num + x * fw[e2][p]
                    hx.lstore(ob + (qv * 32 + l) * 4, _fmabf(num, iv[e2]))
                _wave_sync()
    else:
        # merge: thread g < QV*4 owns dim dd = g // (QV/8) of this CTA's 32 and 8 consecutive qv: one b128 load a partial
        QW = 4 if QV * 32 // 4 <= THREADS else 8   # qv a thread (all 256 threads busy at 2 rows a cluster)
        NG8 = QV * 32 // QW
        QG = QV // QW
        g8 = fx.min(t, I32(NG8 - 1))
        dd8 = g8 // QG
        q08 = (g8 % QG) * QW
        if fx.const_expr(pre is None):
            pv8 = [hx.gload(c["apart"] + i64(((c0 + p) * HD + jj * 32 + dd8) * QV + q08) * 2, BF16, QW) for p in range(CL)]
        else:   # (c16 A+) the loads were issued by _mg_load, a pass ahead
            pv8 = pre[0]
        if t < QV:
            if fx.const_expr(pre is None):
                snk = hx.gload(c["sink"] + i64(_head_of(t)) * 4, F32)
                mp = [hx.gload(c["aml"] + i64((c0 + p) * QV * 2 + t * 2) * 4, F32) for p in range(CL)]
                lp = [hx.gload(c["aml"] + i64((c0 + p) * QV * 2 + t * 2 + 1) * 4, F32) for p in range(CL)]
            else:
                snk, mp, lp = pre[1], pre[2], pre[3]
            M = snk
            for p in range_constexpr(CL):
                M = fx.max(M, mp[p])
            den = expf(snk - M)
            for p in range_constexpr(CL):
                f = expf(mp[p] - M)
                hx.lstore(sm + o["wgt"] + (t * WG + p) * 4, f)
                den = den + lp[p] * f
            hx.lstore(sm + o["wgt"] + (t * WG + CL) * 4, F32(1.0) / den)
        if fx.const_expr(_sdt(c)):   # (sdtail) wgt (LDS) only
            hx.bar_lds()
        else:
            hx.bar()
        if t < NG8:
            for e in range_constexpr(QW):
                qv = q08 + e
                wq = [hx.lload(sm + o["wgt"] + (qv * WG + 4 * k) * 4, F32, 4) for k in range(CL // 4)]
                num = F32(0.0)
                for p in range_constexpr(CL):
                    num = num + pv8[p][e].to(F32) * wq[p // 4][p % 4]
                hx.lstore(ob + (qv * 32 + dd8) * 4, (num * hx.lload(sm + o["wgt"] + (qv * WG + CL) * 4, F32)).to(BF16).to(F32))
        if fx.const_expr(_sdt(c)):   # (sdtail) ob (LDS) only
            hx.bar_lds()
        else:
            hx.bar()
    # RoPE (the last 64 dims) and MXFP8 of each qv's 32 dims in registers: 8 lanes a qv (4 dims = 2 RoPE pairs each; the
    # block amax over the 8 lanes by xor shuffles -- the same values / code / words as one thread's 32: bit-identical)
    assert QV * 8 <= 2 * THREADS
    if fx.const_expr(QV * 8 > THREADS):   # (RPC 3: round 0 = qv t // 8 below; round 1 = qv 32 + t // 8 after it)
        rcv1, rsv1 = rcv[1], rsv[1]
        rcv, rsv = rcv[0], rsv[0]
    qm = fx.min(t // 8, I32(QV - 1))
    pq = t % 8
    live_q = t < QV * 8
    if fx.const_expr(WMERGE(QV)):   # (m8w) lanes l < 16 of wave w: qv 2 w + l // 8 (the wave's own qv)
        qm = fx.min(w * 2 + (l % 16) // 8, I32(QV - 1))
        pq = l % 8
        live_q = l < 16
    if fx.const_expr(TR % RPC != 0):   # the last cluster's rows past TR: not stored
        live_q = live_q & (r0 + qm // HPAD < TR)
    if fx.const_expr(H < HPAD):   # (ragged tile) the padded heads are not stored
        live_q = live_q & (qm % HPAD < H)
    v4 = hx.lload(ob + (qm * 32 + pq * 4) * 4, F32, 4)
    x = [v4[e] for e in range(4)]
    rot = []
    for k in range_constexpr(2):
        cs = rcv[k].to(F32)
        sn = rsv[k].to(F32)
        rot.append((x[2 * k] * cs + x[2 * k + 1] * sn).to(BF16).to(F32))
        rot.append((F32(0.0) - x[2 * k] * sn + x[2 * k + 1] * cs).to(BF16).to(F32))
    is_rope = jj * 32 >= HD - 64
    vals = [is_rope.select(rot[e], x[e]) for e in range(4)]
    amax = fx.max(fx.max(abs(vals[0]), abs(vals[1])), fx.max(abs(vals[2]), abs(vals[3])))
    for sh in range_constexpr(3):
        amax = fx.max(amax, amax.shuffle_xor(1 << sh, 32))
    code = e8m0_of(amax)
    word = q8words(vals, inv_pow2(code))[0]
    if live_q:
        row = r0 + qm // HPAD
        if pq == 0:
            c["stx"](c["os"] + i64(row * (NQ // 32) + (qm % HPAD) * (HD // 32) + jj), code.to(fx.Int8))
        c["stx"](c["o8"] + i64(row * NQ + (qm % HPAD) * HD + jj * 32 + pq * 4), word)
    if fx.const_expr(QV * 8 > THREADS):   # (RPC 3 round 1: qv 32 .. 47, lanes t < 128)
        assert not WMERGE(QV)
        qm = fx.min(t // 8 + THREADS // 8, I32(QV - 1))
        pq = t % 8
        live_q = (t // 8 + THREADS // 8) < QV
        if fx.const_expr(TR % RPC != 0):
            live_q = live_q & (r0 + qm // HPAD < TR)
        if fx.const_expr(H < HPAD):
            live_q = live_q & (qm % HPAD < H)
        v4 = hx.lload(ob + (qm * 32 + pq * 4) * 4, F32, 4)
        x = [v4[e] for e in range(4)]
        rot = []
        for k in range_constexpr(2):
            cs = rcv1[k].to(F32)
            sn = rsv1[k].to(F32)
            rot.append((x[2 * k] * cs + x[2 * k + 1] * sn).to(BF16).to(F32))
            rot.append((F32(0.0) - x[2 * k] * sn + x[2 * k + 1] * cs).to(BF16).to(F32))
        vals = [is_rope.select(rot[e], x[e]) for e in range(4)]
        amax = fx.max(fx.max(abs(vals[0]), abs(vals[1])), fx.max(abs(vals[2]), abs(vals[3])))
        for sh in range_constexpr(3):
            amax = fx.max(amax, amax.shuffle_xor(1 << sh, 32))
        code = e8m0_of(amax)
        word = q8words(vals, inv_pow2(code))[0]
        if live_q:
            row = r0 + qm // HPAD
            if pq == 0:
                c["stx"](c["os"] + i64(row * (NQ // 32) + (qm % HPAD) * (HD // 32) + jj), code.to(fx.Int8))
            c["stx"](c["o8"] + i64(row * NQ + (qm % HPAD) * HD + jj * 32 + pq * 4), word)
    if fx.const_expr("dflag" in c):   # (v3 e6) this (row cluster, key segment)'s o8 / os out: one LL flag
        hx.wait_storecnt0()
        if fx.const_expr(_sdt(c)):   # (sdtail) every wave drained its own o8 / os stores just above: the barrier only joins the waves before wave 0's put
            hx.bar_lds()
        else:
            hx.bar()
        if t == 0:
            hx.put(c["dflag"] + i64(cl * CL + jj) * 8, I32(0), c["dtag"])



# ------------------------------------------------------------------ E: wo_a (K quarters, cluster sum, MXFP8 y)
@ASTRewriter.transform
def stage_E(c):
    t, b, w, l, sm, MT, TR = c["t"], c["b"], c["w"], c["l"], c["sm"], c["MT"], c["TR"]
    cgp = b // 4
    kq = b % 4
    g = cgp // 32
    nb = cgp * 32
    if fx.const_expr("dflag" in c):   # (v3 e6) every (row cluster, key segment) of D: wave 0, lanes poll 3 flags each
        NDF = ((TR + c["RPC"] - 1) // c["RPC"]) * CL
        hx.wait_flags(c["dflag"], NDF, c["dtag"], w, l, 8)
        hx.bar()
    for r_mt in range_constexpr(-(-MT // 3)):   # (yf_mtround) M tiles 3.. (tokens >= 48) in further rounds
        mi = w % 3 + 3 * r_mt
        if (w < 6) & (mi < MT):
            jt = w // 3
            n0 = nb + jt * 16
            arow = c["o8"] + i64((mi * 16 + l % 16) * NQ + g * KWOA + kq * 1024)
            brow = c["woa"] + i64((n0 + l % 16) * KWOA + kq * 1024)

            def fa(i):
                kb = i * 128
                return ld_op(arow, kb, l), hx.gload(c["os"] + i64((mi * 16 + l % 16) * (NQ // 32) + (g * KWOA + kq * 1024 + kb) // 32), I32, align=4)

            def fb(i):
                kb = i * 128
                return ld_op(brow, kb, l), hx.gload(c["woa_s"] + i64(((n0 + l % 16) // 32) * (KWOA // 32) + (kq * 1024 + kb) // 32), I32, align=4)

            acc = mx_loop(8, fa, fb)
            yp = c["ypart"] + i64(b * T * 32) * 4
            for i in range_constexpr(8):
                hx.gstore(yp + i64((mi * 16 + (l // 16) * 8 + i) * 32 + jt * 16 + l % 16) * 4, acc[i])
    cluster_sync()
    for rd_ in range_constexpr(-(-TR // 48)):   # (yf_mtround) rows 48.. (4 K quarters x 12 rows a round)
        if (t < 12 * 16) & (kq * 12 + t // 16 + 48 * rd_ < TR):
            r = kq * 12 + t // 16 + 48 * rd_
            cp = (t % 16) * 2
            v0 = F32(0.0)
            v1 = F32(0.0)
            for qq in range_constexpr(4):
                ypq = c["ypart"] + i64(((cgp * 4 + qq) * T + r) * 32 + cp) * 4
                v0 = v0 + hx.gload(ypq, F32)
                v1 = v1 + hx.gload(ypq + i64(4), F32)
            hx.lstore(sm + ((t // 16) * 32 + cp) * 4, v0.to(BF16).to(F32))
            hx.lstore(sm + ((t // 16) * 32 + cp + 1) * 4, v1.to(BF16).to(F32))
        hx.bar()
        if (t < 12) & (kq * 12 + t + 48 * rd_ < TR):
            r = kq * 12 + t + 48 * rd_
            vq = [hx.lload(sm + (t * 32 + 4 * k) * 4, F32, 4) for k in range(8)]
            vals = [vq[e // 4][e % 4] for e in range(32)]
            amax = F32(0.0)
            for e in range_constexpr(32):
                amax = fx.max(amax, abs(vals[e]))
            code = e8m0_of(amax)
            inv = inv_pow2(code)
            c["stx"](c["ys"] + i64(r * (NWOA // 32) + cgp), code.to(fx.Int8))
            words = q8words([vals[e] for e in range(32)], inv)
            yb = c["y8"] + i64(r * NWOA + nb)
            c["stx"](yb, fx.Vector.from_elements(words[:4], I32))
            c["stx"](yb + i64(16), fx.Vector.from_elements(words[4:], I32))
        if fx.const_expr(rd_ + 1 < -(-TR // 48)):   # the LDS rows are reused by the next round
            hx.bar()
    if fx.const_expr("eflag" in c):   # (v3 e7) this (col group, K quarter)'s y8 rows out: one LL flag
        hx.wait_storecnt0()
        hx.bar()
        if t == 0:
            hx.put(c["eflag"] + i64(b) * 8, I32(0), c["etag"])


# ------------------------------------------------------------------ F (4-GPU): 64 col groups (80 cols) x 4 K quarters, cluster sum
@ASTRewriter.transform
def stage_F_cluster(c):
    """CTA kq of group cg ends with its 20 cols x TR rows (fp32) in LDS [r][20] and in `out` (the TP partial)."""
    t, b, w, l, sm, MT, TR = c["t"], c["b"], c["w"], c["l"], c["sm"], c["MT"], c["TR"]
    cg = b // 4
    kq = b % 4
    cb = cg * 80
    op = c["opart"] + i64(b * T * 80) * 4
    if fx.const_expr("eflag" in c):   # (v3 e7) y8 cols 512 kq .. + 511: wo_a CTAs (cgp, q) with cgp in 16 kq .. 16 kq + 15
        hx.wait_flags(c["eflag"] + i64(kq * (KQB // 8)) * 8, KQB // 8, c["etag"], w, l, 8)   # (cgp, q) = 4 cgp + q: 64 consecutive flags
        hx.bar()
    for rm_ in range_constexpr(-(-MT // 3)):   # (yf_mtround) M tiles 3.. (tokens >= 48) in further rounds
        for pp_ in range_constexpr(2):
            pr = w + pp_ * 8
            nt = pr // 3
            mi = pr % 3 + 3 * rm_
            if (pr < 15) & (mi < MT):
                n0 = cb + nt * 16
                arow = c["y8"] + i64((mi * 16 + l % 16) * NWOA + kq * KQB)
                brow = c["wob"] + i64((n0 + l % 16) * NWOA + kq * KQB)

                def fa(i):
                    kb = i * 128
                    return ld_op(arow, kb, l), hx.gload(c["ys"] + i64((mi * 16 + l % 16) * (NWOA // 32) + (kq * KQB + kb) // 32), I32, align=4)

                def fb(i):
                    kb = i * 128
                    return ld_op(brow, kb, l), hx.gload(c["wob_s"] + i64(((n0 + l % 16) // 32) * (NWOA // 32) + (kq * KQB + kb) // 32), I32, align=4)

                acc = mx_loop(NSB, fa, fb)
                for i in range_constexpr(8):
                    hx.gstore(op + i64((mi * 16 + (l // 16) * 8 + i) * 80 + nt * 16 + l % 16) * 4, acc[i])
    cluster_sync()
    for it in range_constexpr((TR * 20 + THREADS - 1) // THREADS):
        i = t + it * THREADS
        if i < TR * 20:
            r = i // 20
            cc = kq * 20 + i % 20
            v = [hx.gload(c["opart"] + i64(((cg * 4 + q) * T + r) * 80 + cc) * 4, F32) for q in range(4)]
            s = (v[0] + v[1]) + (v[2] + v[3])
            hx.gstore(c["out"] + i64(r * HID + cb + cc) * 4, s)
            hx.lstore(sm + (r * 20 + (cc - kq * 20)) * 4, s)


# ------------------------------------------------------------------ TP push-then-reduce (LL words, all-reduce)
@ASTRewriter.transform
def tp_allreduce(c, region, tag):
    """This CTA's 20 cols x TR rows (fp32 in LDS [r][20]) -> bf16 pairs, 2 pairs a thread as one 16-byte LL pair
    {d0, tag, d1, tag} (hx.put2: two 8-byte SCOPE_SYS stores, each half self-tagged -- no reliance on an untorn 16-byte
    access, which no document guarantees) to every peer's receive region (region * D.TP + src); the TP - 1 peers' halves peeked
    together (8-byte SCOPE_SYS loads, each checked on its own tag) and summed -> tpout and (device scope) row-major bf16
    [row][5120] at ytgt (the next front's input y)."""
    t, b, TR = c["t"], c["b"], c["TR"]
    TP_TG = TPTG()
    TPG = (TR * 10 + 2) // 3   # (tpout's layout: TPG * 3 words a CTA)
    NWD = TR * 10
    TPG2 = (NWD + 1) // 2      # (LL words: 2 bf16-pair words a thread)
    assert TPG2 <= THREADS, "tp_allreduce: one thread per word pair, no round loop; TR*5 must be <= THREADS (TR <= 51)"   # (cN audit 1207) rows past 51 would be silently skipped
    rank = c["rank"]
    if t < TPG2:
        lo, hi, wv = [], [], []
        for k in range_constexpr(2):
            wi = fx.min(t * 2 + k, I32(NWD - 1))
            lo.append(hx.lload(c["sm"] + ((wi // 10) * 20 + 2 * (wi % 10)) * 4, F32))
            hi.append(hx.lload(c["sm"] + ((wi // 10) * 20 + 2 * (wi % 10) + 1) * 4, F32))
            wv.append(lo[k].to(BF16).bitcast(fx.Int16).to(I32) & 0xFFFF | (hi[k].to(BF16).bitcast(fx.Int16).to(I32) << 16))
        for o in range_constexpr(D.TP):
            if o != rank:
                hx.put2(c["recv"][o] + (i64((region * D.TP) * TP_TG) + i64(rank * TP_TG) + i64(b * TPG2 + t)) * 16, wv[0], wv[1], tag)
        sl = [lo[k].to(BF16).to(F32) for k in range(2)]
        sh = [hi[k].to(BF16).to(F32) for k in range(2)]
        gps = [c["recv"][rank] + (i64((region * D.TP) * TP_TG) + i64(o * TP_TG) + i64(b * TPG2 + t)) * 16 for o in range(D.TP) if o != rank]
        t0 = hx.clock()
        pg = [hx.peek(gp + i64(8 * h)) for gp in gps for h in range(2)]
        bad_ = I32(0)
        for k in range_constexpr(2 * (D.TP - 1)):
            bad_ = bad_ | (pg[k][1] != tag).select(I32(1), I32(0))
        st_ = I32(0)
        bo_n = fx.Int32(0)
        while (bad_ != 0) & (hx.clock() - t0 < fx.Int64(hx.POLL_TICKS)) & (st_ == fx.Int32(0)):
            hx.s_sleep(0)
            st_ = hx._stop_due(st_, t0, hx.SITE_TP_ALLRED)
            pg = [hx.peek(gp + i64(8 * h)) for gp in gps for h in range(2)]
            bad_ = I32(0)
            for k in range_constexpr(2 * (D.TP - 1)):
                bad_ = bad_ | (pg[k][1] != tag).select(I32(1), I32(0))
            bo_n = hx.poll_backoff(bo_n)
        hx._stop_mark((bad_ != 0) & (st_ == fx.Int32(0)))
        hx.poll_fail_w((bad_ != 0) & (st_ == fx.Int32(0)), hx.SITE_TP_ALLRED)   # (cN stopmark) the expiry word + the CTA's failure record, not only the STOP word
        for o in range_constexpr(D.TP - 1):
            for q in range_constexpr(2):
                sl[q] = sl[q] + (pg[o * 2 + q][0] << 16).bitcast(F32)
                sh[q] = sh[q] + (pg[o * 2 + q][0] & I32(-65536)).bitcast(F32)
        for q in range_constexpr(2):
            wq = sl[q].to(BF16).bitcast(fx.Int16).to(I32) & 0xFFFF | (sh[q].to(BF16).bitcast(fx.Int16).to(I32) << 16)
            wi = t * 2 + q
            col = (b // 4) * 80 + (b % 4) * 20 + 2 * (wi % 10)
            if fx.const_expr(NWD % 2 == 0 or q == 0):
                hx.gstore(c["tpout"] + i64(b * TPG * 3 + wi) * 4, wq)
                hx.stx_dev(c["ytgt"] + (i64(wi // 10) * HID + i64(col)) * 2, wq)
            else:
                if wi < NWD:   # the last thread's padding word: no row
                    hx.gstore(c["tpout"] + i64(b * TPG * 3 + wi) * 4, wq)
                    hx.stx_dev(c["ytgt"] + (i64(wi // 10) * HID + i64(col)) * 2, wq)


# ==============================================================================================================
# (merged from v3tail.py)
# (fx-v3) The attention tail as TileRT's mega_afm partitions it (design 6.7), c1 (one 16-row tile), TP4:
# 
# E4   wo_a: CTAs 192..255 = (group g, 32-row out tile) over the full K = 8 heads x 512 (the head sum in the CTA);
#      its weights read into VGPRs before the wait for D's flags; bf16, MXFP8 of the 32-col block -> y8 / ys, one LL
#      flag a tile.
# F3   wo_b: CTA b < NOWN = 160 owns hidden cols 32 b .. 32 b + 31 over the full K = 2048: wave w = (N tile, K quarter),
#      weights in VGPRs before the wait for the 32 fold flags; the quarters summed ((q0 + q1) + (q2 + q3)) -> f32 [r][32]
#      at LDS 0 (the TP payload) and `out`.
# TP3  the TP all-reduce of that [r][32] slice (LL pairs {d0, tag, d1, tag}, as attention.tp_allreduce, 16 words a row).

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa
# fmt: off


NOWN, OWC = 160, 32          # the column owners (wo_b / TP / mHC post): 160 CTAs x 32 hidden cols
GROUP_ROWS = OR              # wo_a out rows a group (1024)


@ASTRewriter.transform
def _f3_q4(c, NEF):
    """stage_F3's body (the K-quarter form, as before f3a): wave w = (16-col half w // 4, K quarter w % 4), every M group in turn."""
    t, b, w, l, sm, TR = c["t"], c["b"], c["w"], c["l"], c["sm"], c["TR"]
    nt = w // 4
    kq = w % 4
    n0 = b * OWC + nt * 16
    brow = c["wob"] + i64((n0 + l % 16) * NWOA + kq * KQB)
    WON = _won(c)   # (attnfront won)
    Bw = [ld_op(brow, s * 128, l, nt=WON) for s in range(NSB)]
    Bs = [hx.gload(c["wob_s"] + i64(((n0 + l % 16) // 32) * (NWOA // 32) + (kq * KQB + s * 128) // 32), I32, align=4)
          for s in range(NSB)]
    hx.wait_flags(c["eflag"], NEF, c["etag"], w, l, 8)
    hx.bar()
    if fx.const_expr(TR <= 16):
        lr = fx.min(l % 16, I32(TR - 1))   # (rows past TR: the last row again, cached)
        arow = c["y8"] + i64(lr * NWOA + kq * KQB)
        # (f3r) A: all NSB K steps of y8 in flight from the flag's exit (mx_loop's ring)
        acc = mx_loop(NSB, lambda s: (ld_op(arow, s * 128, l),
                                    hx.gload(c["ys"] + i64(lr * (NWOA // 32) + (kq * KQB + s * 128) // 32), I32, align=4)),
                      lambda s: (Bw[s], Bs[s]), D=NSB)
        # (S3 f3q) the wave's K-quarter partial of rows < TR (lanes 0..15 hold rows 0..7, lanes 16..31 rows 8..15) -> LDS
        # [w][16][TR] f32 at sm + F3Q_BASE(TR); tp3_push sums the 4 quarters itself (no reduce pass, one barrier).
        # (c2: the base is 0 up to 8 rows -- below FRONT_LDS -- and 8192, the F3 partials' scratch, past it: 512 TR B)
        PB = F3Q_BASE(TR)
        if l < 16:
            for i in range_constexpr(min(TR, 8)):
                hx.lstore(sm + PB + ((w * 16 + l) * TR + i) * 4, acc[i])
        if fx.const_expr(TR > 8):
            if l >= 16:
                for i in range_constexpr(TR - 8):
                    hx.lstore(sm + PB + ((w * 16 + (l - 16)) * TR + 8 + i) * 4, acc[i])

    else:   # (c4) TR > 16: a second 16-row M group (MT = 2): the wave's K-quarter partials of rows 16.. as well; the weights Bw / Bs are reused
        PB = F3Q_BASE(TR)
        for mi in range_constexpr((TR + 15) // 16):
            lr_m = fx.min(l % 16 + 16 * mi, I32(TR - 1))
            arow_m = c["y8"] + i64(lr_m * NWOA + kq * KQB)
            acc_m = mx_loop(NSB, lambda s, lr_m=lr_m, arow_m=arow_m: (ld_op(arow_m, s * 128, l),
                                              hx.gload(c["ys"] + i64(lr_m * (NWOA // 32) + (kq * KQB + s * 128) // 32), I32, align=4)),
                            lambda s: (Bw[s], Bs[s]), D=NSB)
            n_lo = min(8, TR - 16 * mi)   # rows 16 mi .. 16 mi + 7 sit in lanes 0..15
            if l < 16:
                for i in range_constexpr(n_lo):
                    hx.lstore(sm + PB + ((w * 16 + l) * TR + 16 * mi + i) * 4, acc_m[i])
            if fx.const_expr(TR - 16 * mi > 8):   # rows 16 mi + 8 .. in lanes 16..31
                if l >= 16:
                    for i in range_constexpr(min(8, TR - 16 * mi - 8)):
                        hx.lstore(sm + PB + ((w * 16 + (l - 16)) * TR + 16 * mi + 8 + i) * 4, acc_m[i])


@ASTRewriter.transform
def _f3_m2(c, NEF):
    """(e4f3 f3a) stage_F3's body, M-parity form (rows > 16): wave w = (K quarter w % 4, M-group parity w // 4) x BOTH 16-col halves:
    each y8 operand loaded once feeds 2 WMMAs, a wave runs the groups of its parity only (ceil(MT / 2) groups, was MT) on one 4-deep ring
    (mx_loop_g2). Weights 2 halves x 4 steps = 128 VGPRs (one scale word a step: both halves in one 32-row scale block). The partials go to
    the K-quarter form's LDS slots ([h * 4 + kq][16][TR] f32; every (slot, row) by exactly one wave: plain stores, the same sum order in
    tp3_push) -- tp3_push / tp3_sum unchanged. A quarter's chain per element is bit-identical to the K-quarter form's (same K order 0..3)."""
    t, b, w, l, sm, TR = c["t"], c["b"], c["w"], c["l"], c["sm"], c["TR"]
    kq = w % 4
    mp = w // 4
    n0 = b * OWC
    Bw = [[ld_op(c["wob"] + i64((n0 + 16 * h + l % 16) * NWOA + kq * KQB), s * 128, l) for s in range(NSB)] for h in range(2)]
    Bs = [hx.gload(c["wob_s"] + i64(((n0 + l % 16) // 32) * (NWOA // 32) + (kq * KQB + s * 128) // 32), I32, align=4) for s in range(NSB)]
    hx.wait_flags(c["eflag"], NEF, c["etag"], w, l, 8)
    hx.bar()
    PB = F3Q_BASE(TR)
    MTf = (TR + 15) // 16
    for par in range_constexpr(2):
        gl = list(range(par, MTf, 2))   # this parity's M groups (python constants: the loads / stores fold per group)
        if mp == par:
            def fa_g(gi, s, gl=gl):
                lr_m = fx.min(l % 16 + 16 * gl[gi], I32(TR - 1))   # (rows past TR: the last row again, cached)
                return (ld_op(c["y8"] + i64(lr_m * NWOA + kq * KQB), s * 128, l),
                        hx.gload(c["ys"] + i64(lr_m * (NWOA // 32) + (kq * KQB + s * 128) // 32), I32, align=4))

            def emit(gi, accs, gl=gl):
                mi = gl[gi]
                for h in range_constexpr(2):
                    wq = h * 4 + kq   # the K-quarter form's wave slot (half h, quarter kq)
                    if l < 16:
                        for i in range_constexpr(min(8, TR - 16 * mi)):   # rows 16 mi .. 16 mi + 7 sit in lanes 0..15
                            hx.lstore(sm + PB + ((wq * 16 + l) * TR + 16 * mi + i) * 4, accs[h][i])
                    if fx.const_expr(TR - 16 * mi > 8):   # rows 16 mi + 8 .. in lanes 16..31
                        if l >= 16:
                            for i in range_constexpr(min(8, TR - 16 * mi - 8)):
                                hx.lstore(sm + PB + ((wq * 16 + (l - 16)) * TR + 16 * mi + 8 + i) * 4, accs[h][i])

            mx_loop_g2(len(gl), NSB, fa_g, [lambda s, h=h: (Bw[h][s], Bs[s]) for h in range(2)], 4, emit)


@ASTRewriter.transform
def stage_F3(c):
    """wo_b of hidden cols 32 b .. + 31 (b < NOWN), full K: c: t b w l sm y8 ys wob wob_s eflag etag out TR.
    Ends with the f32 [r][32] slice at LDS sm + 0 (TP3's payload)."""
    t, b, w, l, sm, TR = c["t"], c["b"], c["w"], c["l"], c["sm"], c["TR"]
    NEF = c.get("NEF", NWOA // 64)
    if b < NOWN:
        if fx.const_expr("f3a" in c):   # (e4f3 f3a) compiled in where SegPlan.f3a: BOTH forms, the lflags switch F3ASW picks (uniform a layer)
            if c["f3a"]:
                _f3_m2(c, NEF)
            if c["f3a_off"]:
                _f3_q4(c, NEF)
        else:
            _f3_q4(c, NEF)
        hx.bar()


def F3Q_BASE(TR):
    """LDS offset of stage F3's per-wave partials [w][16][TR] f32 (512 TR bytes): 0 for TR <= 8 (4 KB, below FRONT_LDS), else
    8192 (the old reduce pass's scratch; the owner's y2 ends at Y2L + 64 TR < 8192)."""
    return 0 if TR <= 8 else 8192


def _tp3_geom(c):
    TR = c["TR"]
    WPR = OWC // 2
    NWD = TR * WPR
    return TPTG(), WPR, NWD, (NWD + 1) // 2   # TP_TG, words a row, words, LL threads (2 bf16-pair words a thread)


@ASTRewriter.transform
def tp3_push(c, region, tag):
    """(tpov1) tp3's first half: owner b < NOWN pushes its [r][32] partial (bf16 pairs, 2 a thread as one LL pair) to the
    3 peers; the poll and the sum are tp3_sum (the CTA may do independent work between the two)."""
    t, b = c["t"], c["b"]
    TP_TG, WPR, NWD, TPG2 = _tp3_geom(c)
    rank = c["rank"]
    TR = c["TR"]

    def f3v(r, cc):   # (S3 f3q) row r, col cc of the owner's slice: the 4 K quarters of tile cc // 16, summed as before
        nt = cc // 16
        p = [hx.lload(c["sm"] + F3Q_BASE(TR) + (((nt * 4 + qq) * 16 + cc % 16) * TR + r) * 4, F32) for qq in range(4)]
        return (p[0] + p[1]) + (p[2] + p[3])

    wvs = []
    for rnd in range_constexpr((TPG2 + THREADS - 1) // THREADS):   # (c16) TR > 32: TPG2 > 256 LL threads, one round per 256
        tt = t
        if fx.const_expr(rnd > 0):
            tt = t + THREADS * rnd
        wv = []
        for k in range_constexpr(2):
            wi = fx.min(tt * 2 + k, I32(NWD - 1))
            lo = f3v(wi // WPR, 2 * (wi % WPR))
            hi = f3v(wi // WPR, 2 * (wi % WPR) + 1)
            wv.append(lo.to(BF16).bitcast(fx.Int16).to(I32) & 0xFFFF | (hi.to(BF16).bitcast(fx.Int16).to(I32) << 16))
        if (b < NOWN) & (tt < TPG2):
            for o in range_constexpr(D.TP):
                if o != rank:
                    hx.gstore_b128_sys(c["recv"][o] + (i64((region * D.TP) * TP_TG) + i64(rank * TP_TG) + i64(b * TPG2 + tt)) * 16,
                                       fx.Vector.from_elements([wv[0], I32(tag), wv[1], I32(tag)], I32))   # (b128) {d0, tag, d1, tag}: one SCOPE_SYS 16 B store (was put2: two 8 B SYS stores)
        wvs.append(wv)
    res = wvs
    if fx.const_expr(len(wvs) == 1):
        res = wvs[0]
    return res


def _tp3_peek(gps):
    """(b128) each peer's 16 B {d0, tag, d1, tag} in one load (was: two 8 B SYS peeks) -> [(payload, tag)] x 2 a peer"""
    out = []
    for g4 in hx.ld16_sys_many(gps):   # (cN ld16 b128) every peer's b128 SCOPE_SYS load issued, one wait (its writer: put2_b128, SCOPE_SYS)
        out.append((g4[0], g4[1]))
        out.append((g4[2], g4[3]))
    return out


@ASTRewriter.transform
def tp3_sum(c, region, tag, own):
    """(tpov1) tp3's second half: the 3 peers' halves peeked (8-byte SCOPE_SYS loads, each on its own tag) and summed in
    rank order with this rank's own partial (re-read from LDS: the values tp3_push sent) -> LDS c["ylds"] ([TR][32] bf16,
    the owner's FFN post), and to global c["ytgt"] only if given."""
    t, b = c["t"], c["b"]
    TP_TG, WPR, NWD, TPG2 = _tp3_geom(c)
    rank = c["rank"]
    NR_ = (TPG2 + THREADS - 1) // THREADS   # (c16) TR > 32: more than 256 LL threads, own = one wv list per round
    for rnd in range_constexpr(NR_):
        tt = t
        if fx.const_expr(rnd > 0):
            tt = t + THREADS * rnd
        own_r = own
        if fx.const_expr(NR_ > 1):
            own_r = own[rnd]
        if (b < NOWN) & (tt < TPG2):
            # (S3 f3q) this rank's own bf16 values: tp3_push's words (bit for bit the former LDS re-read, rounded to bf16)
            sl = [(own_r[k] << 16).bitcast(F32) for k in range(2)]
            sh = [(own_r[k] & I32(-65536)).bitcast(F32) for k in range(2)]
            gps = [c["recv"][rank] + (i64((region * D.TP) * TP_TG) + i64(o * TP_TG) + i64(b * TPG2 + tt)) * 16 for o in range(D.TP) if o != rank]
            hx.mark(310, tag)   # (wide steps) wave 0 is in tp3_sum's peer poll of this layer
            t0 = hx.clock()
            pg = _tp3_peek(gps)
            bad_ = I32(0)
            for k in range_constexpr(2 * (D.TP - 1)):
                bad_ = bad_ | (pg[k][1] != tag).select(I32(1), I32(0))
            st_ = I32(0)
            bo_n = fx.Int32(0)
            while (bad_ != 0) & (hx.clock() - t0 < fx.Int64(hx.POLL_TICKS)) & (st_ == fx.Int32(0)):
                hx.s_sleep(0)
                st_ = hx._stop_due(st_, t0, hx.SITE_TP3_SUM)
                pg = _tp3_peek(gps)
                bad_ = I32(0)
                for k in range_constexpr(2 * (D.TP - 1)):
                    bad_ = bad_ | (pg[k][1] != tag).select(I32(1), I32(0))
                bo_n = hx.poll_backoff(bo_n)
            hx._stop_mark((bad_ != 0) & (st_ == fx.Int32(0)))
            hx.poll_fail_w((bad_ != 0) & (st_ == fx.Int32(0)), hx.SITE_TP3_SUM)   # (cN stopmark)
            hx.mark(311, tag)
            for o in range_constexpr(D.TP - 1):
                for q in range_constexpr(2):
                    sl[q] = sl[q] + (pg[o * 2 + q][0] << 16).bitcast(F32)
                    sh[q] = sh[q] + (pg[o * 2 + q][0] & I32(-65536)).bitcast(F32)
            for q in range_constexpr(2):
                wq = sl[q].to(BF16).bitcast(fx.Int16).to(I32) & 0xFFFF | (sh[q].to(BF16).bitcast(fx.Int16).to(I32) << 16)
                wi = tt * 2 + q
                col = b * OWC + 2 * (wi % WPR)
                if wi < NWD:
                    # the sum's only reader is this owner's FFN post (its 32 cols): an LDS [TR][32] bf16 copy, not a global
                    # y1 round trip (a device-scope store drained, then reloaded, on the layer's critical path)
                    hx.lstore(c["ylds"] + ((wi // WPR) * OWC + 2 * (wi % WPR)) * 2, wq)
                    if fx.const_expr("ytgt" in c):
                        hx.stx_dev(c["ytgt"] + (i64(wi // WPR) * HID + i64(col)) * 2, wq)


E4_CTA0 = 192   # wo_a CTAs 192..255 (D runs on 0..95)


def hpp_word(TR, dg):
    """(hpp2) the LDS word (D's layout, base 0) the helper posts C's flags seen to: kvl's slot + 8 (c1 uses its first word); RPC 3 uses kvl + 12 (its row 2's kv_len is at + 8)."""
    L = smem_layout(TR, dg)
    return L["o"]["kvl"] + (12 if L["RPC"] >= 3 else 8)   # (RPC 3: row 2's kv_len is stored at kvl + 8 (the loop `kvl + rr * 4`): the helper's posted C tag there was overwritten, D's _d_cwait never saw it (TR 66: every rank stopped in _d_cwait, site 9); RPC <= 2 keeps its word)


def MTe_of(TR):
    """(plain python) stage_E4's 16-row M groups at TR rows."""
    return (TR + 15) // 16


@ASTRewriter.transform
def _e4_q4(c, eb):
    """stage_E4's body (the K-quarter form, as before e4a): wave w = (16-col half w // 4, K quarter w % 4 = 8 K steps)."""
    t, b, w, l, sm, TR = c["t"], c["b"], c["w"], c["l"], c["sm"], c["TR"]
    g = eb // 32
    tt = eb % 32
    nt = w // 4
    kq = w % 4
    n0 = g * GROUP_ROWS + tt * 32 + nt * 16
    brow = c["woa"] + i64((n0 + l % 16) * KWOA + kq * 1024)
    WON = _won(c)   # (attnfront won)
    Bw = [ld_op(brow, s * 128, l, nt=WON) for s in range(8)]
    Bs = [hx.gload(c["woa_s"] + i64(((n0 + l % 16) // 32) * (KWOA // 32) + (kq * 1024 + s * 128) // 32), I32, align=4)
          for s in range(8)]
    if fx.const_expr(c["NDF"] % CL != 0):
        raise ValueError("e4c: NDF % CL")
    hx.wait_flags(c["dflag"] + i64(b % CL * (c["NDF"] // CL)) * 8, c["NDF"] // CL, c["dtag"], w, l, 8)   # (e4c)
    hx.cluster_barrier()   # (e4c) past it every CTA of the E4 cluster has all NDF D flags
    hx.fence_acquire("workgroup")   # (e4c) the acquire the production bar() gave past its wait
    lr = fx.min(l % 16, I32(TR - 1))   # (rows past TR: the last row again, cached)
    arow = c["o8"] + i64(lr * NQ + g * KWOA + kq * 1024)
    # (e4r) A through a 4-deep ring: 4 K steps of o8 in flight from the flag's exit (it ran ~1 step ahead: the A phase
    # 2.3 us in-step with the other wo_a CTAs, 1.0 for a CTA reading alone)
    MTe = (TR + 15) // 16
    if fx.const_expr(MTe > 1):   # (cN e4m) TR > 16: runtime switch (the layer table's bit, c["e4m"]): ON = the M groups on ONE operand ring (mx_loop_g), OFF = the original per-group mx_loop; both in the ELF
        if c["e4m"]:
            def fa_g(gm, s):
                lr_g = fx.min(l % 16 + 16 * gm, I32(TR - 1))
                return (ld_op(c["o8"] + i64(lr_g * NQ + g * KWOA + kq * 1024), s * 128, l),
                        hx.gload(c["os"] + i64(lr_g * (NQ // 32) + (g * KWOA + kq * 1024 + s * 128) // 32), I32, align=4))

            mx_loop_g(MTe, 8, fa_g, lambda s: (Bw[s], Bs[s]), 4,
                      lambda gm, a_: hx.lstore(sm + 8192 * gm + ((w * 32 + l) * 8) * 4, a_))
        if c["e4m_off"]:
            acc_o = mx_loop(8, lambda s: (ld_op(arow, s * 128, l),
                                        hx.gload(c["os"] + i64(lr * (NQ // 32) + (g * KWOA + kq * 1024 + s * 128) // 32), I32, align=4)),
                          lambda s: (Bw[s], Bs[s]), D=4)
            hx.lstore(sm + ((w * 32 + l) * 8) * 4, acc_o)
            for mi_ in range_constexpr(1, MTe):   # (c4) TR > 16: the second 16-row M group (rows 16 mi ..): the same weights (Bw / Bs), its partials in the next 8 KB of LDS
                lr_m_o = fx.min(l % 16 + 16 * mi_, I32(TR - 1))
                arow_m_o = c["o8"] + i64(lr_m_o * NQ + g * KWOA + kq * 1024)
                acc_m_o = mx_loop(8, lambda s, lr_m_o=lr_m_o, arow_m_o=arow_m_o: (ld_op(arow_m_o, s * 128, l),
                                            hx.gload(c["os"] + i64(lr_m_o * (NQ // 32) + (g * KWOA + kq * 1024 + s * 128) // 32), I32, align=4)),
                                lambda s: (Bw[s], Bs[s]), D=4)
                hx.lstore(sm + 8192 * mi_ + ((w * 32 + l) * 8) * 4, acc_m_o)
    if fx.const_expr(MTe == 1):   # (TR <= 16: the one group, the code as it was)
        acc = mx_loop(8, lambda s: (ld_op(arow, s * 128, l),
                                    hx.gload(c["os"] + i64(lr * (NQ // 32) + (g * KWOA + kq * 1024 + s * 128) // 32), I32, align=4)),
                      lambda s: (Bw[s], Bs[s]), D=4)
        hx.lstore(sm + ((w * 32 + l) * 8) * 4, acc)
    hx.bar()
    # (c2) TR > 8: a second pass for rows 8..TR-1 (wave w = row 8 + w; those rows' partials sit in lanes 16..31 of
    # each tile's accumulators); TR <= 8 keeps the one pass (same code as before)
    for rp_ in range_constexpr(PASSES(TR)):
      if (w + 8 * rp_) < TR:   # (e4q) wave r = row r, lane l = column l of the tile: sum + quantize in one pass
        from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels.front import _wmax
        ntc = l // 16
        smq = sm if rp_ < 2 else sm + 8192 * (rp_ // 2)   # (c4) rows 16 mi .. from the M group mi's partials
        qv = [hx.lload(smq + ((((ntc * 4 + qq) * 32 + 16 * (rp_ % 2) + l % 16) * 8) + w) * 4, F32) for qq in range(4)]
        s_ = ((qv[0] + qv[1]) + (qv[2] + qv[3])).to(BF16).to(F32)
        amax = _wmax(abs(s_).bitcast(I32)).bitcast(F32)
        code = e8m0_of(amax)
        cl = fx.min(fx.max(s_ * inv_pow2(code), F32(-448.0)), F32(448.0))
        byte = hx.cvt_pk_fp8_w(0, cl, cl, False) & 0xFF
        blk = g * (GROUP_ROWS // 32) + tt
        c["stx"](c["y8"] + i64((w + 8 * rp_) * NWOA + blk * 32 + l), byte.to(fx.Int8))
        if l == 0:
            c["stx"](c["ys"] + i64((w + 8 * rp_) * (NWOA // 32) + blk), code.to(fx.Int8))


@ASTRewriter.transform
def e4_l2_prefetch(c, b, t):
    """(e4a) the E4 CTA's 32 x 4096 B weight tile (contiguous rows n0 .. n0 + 31) and its scale row -> L2 (global_prefetch, a 128 B line a
    thread, 4 lines a thread); no registers held, no wait. Called before D on the E4 CTAs (step.py, where SegPlan.e4a and the switch is on)."""
    eb = b - E4_CTA0
    n0 = (eb // 32) * GROUP_ROWS + (eb % 32) * 32
    base = c["woa"] + i64(n0 * KWOA)
    for i in range_constexpr(32 * KWOA // (128 * THREADS)):
        hx.prefetch(base + i64((t + THREADS * i) * 128))
    if t == 0:
        hx.prefetch(c["woa_s"] + i64((n0 // 32) * (KWOA // 32)))


@ASTRewriter.transform
def _e4_k8(c, eb):
    """(e4f3 e4a) stage_E4's body, K-eighth form: wave w = K eighth w of the group's 4096 (512 = 4 K128 steps) x BOTH 16-col halves of the
    32-col out tile, so each A operand (o8, 16 rows x 128 B) is loaded once and feeds two WMMAs (the K-quarter form loaded it in both
    halves' waves), and a wave's chain a M group is 4 steps (was 8): the M groups' loads on one 4-deep ring (mx_loop_g2). The weights stay
    128 VGPRs (2 halves x 4 steps; one scale word a step: both halves are in the same 32-row scale block). Partials [g][half][w][lane][8] f32
    at sm + 16384 g (16 KB a M group, E4.part 16384 MT); the sum + quantize pass adds the 8 eighths ((0+1)+(2+3))+((4+5)+(6+7)): a different
    f32 order than the quarters' (not bit-identical; precision gate)."""
    t, b, w, l, sm, TR = c["t"], c["b"], c["w"], c["l"], c["sm"], c["TR"]
    g = eb // 32
    tt = eb % 32
    n0 = g * GROUP_ROWS + tt * 32
    kb0 = w * 512
    WON = _won(c)   # (attnfront won)
    Bw = [[ld_op(c["woa"] + i64((n0 + 16 * h + l % 16) * KWOA + kb0), s * 128, l, nt=WON) for s in range(4)] for h in range(2)]
    Bs = [hx.gload(c["woa_s"] + i64(((n0 + l % 16) // 32) * (KWOA // 32) + (kb0 + s * 128) // 32), I32, align=4) for s in range(4)]
    if fx.const_expr(c["NDF"] % CL != 0):
        raise ValueError("e4c: NDF % CL")
    hx.wait_flags(c["dflag"] + i64(b % CL * (c["NDF"] // CL)) * 8, c["NDF"] // CL, c["dtag"], w, l, 8)   # (e4c)
    hx.cluster_barrier()   # (e4c) past it every CTA of the E4 cluster has all NDF D flags
    hx.fence_acquire("workgroup")   # (e4c) the acquire the production bar() gave past its wait
    MTe = (TR + 15) // 16

    def fa_g(gm, s):
        lr_g = fx.min(l % 16 + 16 * gm, I32(TR - 1))   # (rows past TR: the last row again, cached)
        return (ld_op(c["o8"] + i64(lr_g * NQ + g * KWOA + kb0), s * 128, l),
                hx.gload(c["os"] + i64(lr_g * (NQ // 32) + (g * KWOA + kb0 + s * 128) // 32), I32, align=4))

    def emit(gm, accs):
        for h in range_constexpr(2):
            hx.lstore(sm + 16384 * gm + (((h * 8 + w) * 32 + l) * 8) * 4, accs[h])

    mx_loop_g2(MTe, 4, fa_g, [lambda s, h=h: (Bw[h][s], Bs[s]) for h in range(2)], 4, emit)
    hx.bar()
    # (e4a) the sum + quantize passes software-pipelined: every pass's 8 partials read from LDS first (the weights are dead here:
    # 8 PASSES VGPRs), then each pass's sum / amax / quantize / stores; only the last pass can hold rows >= TR (its reads stay inside
    # E4.part: rows < 16 MT), so only its stores are guarded (the K-quarter form branched on every pass: one pass's LDS round trip
    # after another, 2.0-7.2 us at TR36..96, loopback sp e4sp1)
    from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels.front import _wmax, xdpp
    ntc = l // 16
    blk = g * (GROUP_ROWS // 32) + tt
    NP_ = PASSES(TR)

    def st_row(rp_, byte, code):   # (e4a) the row's 32 code bytes as 8 dwords (lanes 4k gather k..k+3 by DPP xor 1 / 2 / 3): 9 device stores a row, not 33
        wd = byte | (xdpp(byte, 1) << 8) | (xdpp(byte, 2) << 16) | (xdpp(byte, 3) << 24)
        if l % 4 == 0:
            c["stx"](c["y8"] + i64((w + 8 * rp_) * NWOA + blk * 32 + l), wd)
        if l == 0:
            c["stx"](c["ys"] + i64((w + 8 * rp_) * (NWOA // 32) + blk), code.to(fx.Int8))

    def q8_of(rp_):   # the pass's 8 K-eighth partials of (row w + 8 rp_, col l) -> (code byte, e8m0 code)
        return [hx.lload(sm + 16384 * (rp_ // 2) + ((((ntc * 8 + q8) * 32 + 16 * (rp_ % 2) + l % 16) * 8) + w) * 4, F32) for q8 in range(8)]

    def quant(qv):
        s_ = (((qv[0] + qv[1]) + (qv[2] + qv[3])) + ((qv[4] + qv[5]) + (qv[6] + qv[7]))).to(BF16).to(F32)
        amax = _wmax(abs(s_).bitcast(I32)).bitcast(F32)
        code = e8m0_of(amax)
        cl = fx.min(fx.max(s_ * inv_pow2(code), F32(-448.0)), F32(448.0))
        return hx.cvt_pk_fp8_w(0, cl, cl, False) & 0xFF, code

    def passes_qp():   # (e4qp, switch 18 on) every pass's reads first, dword stores, only the last pass guarded
        qvs = [q8_of(rp_) for rp_ in range(NP_)]
        for rp_ in range_constexpr(NP_):
            byte, code = quant(qvs[rp_])
            if fx.const_expr(8 * rp_ + 8 <= TR):   # (every wave's row w + 8 rp_ < TR)
                st_row(rp_, byte, code)
            else:
                if (w + 8 * rp_) < TR:
                    st_row(rp_, byte, code)

    def passes_v1():   # (switch 18 off) the K-quarter form's pass loop (a branch a pass, byte stores) on the 8 eighths: e4a v1
        for rp_ in range_constexpr(NP_):
            if (w + 8 * rp_) < TR:
                byte, code = quant(q8_of(rp_))
                c["stx"](c["y8"] + i64((w + 8 * rp_) * NWOA + blk * 32 + l), byte.to(fx.Int8))
                if l == 0:
                    c["stx"](c["ys"] + i64((w + 8 * rp_) * (NWOA // 32) + blk), code.to(fx.Int8))

    if fx.const_expr("e4qp" in c):   # (width plan e4qp_w: both pass forms, switch 18 picks)
        if c["e4qp"]:
            passes_qp()
        if c["e4qp_off"]:
            passes_v1()
    else:   # (e4qp1: the pipelined passes gave nothing measurable -- v1's loop where not compiled in)
        passes_v1()


@ASTRewriter.transform
def stage_E4(c):
    """wo_a with the head sum inside the CTA: CTA eb = b - 192 < 64 = (group g = eb // 32, 32-row
    out tile tt = eb % 32) over the group's full K = 8 heads x 512; wave w = (16-row half w // 4, K quarter w % 4 of 1024 =
    8 K steps), its weights (128 VGPRs) read before the wait for D's flags; the quarters summed in order in LDS, bf16,
    the tile's MXFP8 block -> y8 / ys, one LL flag (g, tt). c: t b w l sm o8 os woa woa_s dflag dtag NDF eflag etag stx TR."""
    t, b, w, l, sm, TR = c["t"], c["b"], c["w"], c["l"], c["sm"], c["TR"]
    eb = b - E4_CTA0   # (CTAs past D's: their weights land while D runs)
    if (eb >= 0) & (eb < 32 * G):
        if fx.const_expr("e4a" in c):   # (e4f3 e4a) compiled in where SegPlan.e4a: BOTH forms, the lflags switch E4ASW picks (uniform a layer)
            if c["e4a"]:
                _e4_k8(c, eb)
            if c["e4a_off"]:
                _e4_q4(c, eb)
        else:
            _e4_q4(c, eb)
        hx.wait_storecnt0()
        hx.bar_lds()   # (e4q2) the waves' own storecnt 0 publishes y8 / ys (agent scope); no fence
        if t == 0:
            hx.put(c["eflag"] + i64(eb) * 8, I32(0), c["etag"])
