# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Ported from ROCm/ATOM e136fee24 (pull request 4540): atom/models/deepseek_v41/mono/gfx1250/kernels/moe.py
# ruff: noqa
# fmt: off
"""The routed MoE as device functions in the attention style: two device-wide phases over all 256 CTAs (faster than one
16-CTA cluster an expert).

  union  every CTA builds the step's expert union and each expert's pick list (LDS atomics for the slots, then a
         16-wide sorting network per expert so every CTA gets the same slot order); experts with > 16 picks get overflow
         chunks; the shared expert joins as ceil(rows / 16) pseudo-experts (last in the union).
  UG     routed work unit = (expert, 32-col group g of 18) = 4 tiles (8 gate + 8 up rows each, one MXFP8 block of MID) over
         the full K = 5120 (40 steps of 128), one wave, FP4 x MXFP8 WMMA, register rings in fixed slots. The FP8 shared
         expert's units run on the last (dedicated) CTAs, K split over the 8 waves. The wave finishes SwiGLU (clamp 10),
         bf16, MXFP8 (code_ceil) of its block and writes fp8 + code to MID scratch.
  --     device-wide handoff (MID scratch)
  DN     work unit = (expert, 16-col output tile of 320): 5 K steps (K 576 padded to 640); the CTA stages the MID of its
         (<= 3) experts in LDS; route weight applied; per (row, pick) fp32 partial to global. The shared expert's down:
         on the dedicated CTAs (< 3 token chunks) or on all CTAs after the routed down (>= 3).

Routed expert weights: the production tensors as loaded (MXFP4, aiter shuffle_weight (16, 16): [E][N/16][K/32][2][16 rows]
[16 B]; w13 rows gate / up interleaved (GUGU), its N = 2 x 768 (576 padded); w2 K = 768 padded; E8M0 scales n32k4:
[E][N/32][K/128][32 rows][4 codes]). An A operand (16 rows x 128 K, unit (tile t, K step k)) is two 512-byte blocks and
32 x 4 codes (``lda``). The shared expert: FP8 E4M3 (32x32-block E8M0 scales) in its own plane c["shplane"] (UNIT8-byte
units: 18 UG work units x 160, then 320 DN tiles x 5).

`c` keys: t b w l sm (traced); pointers (Int64): w13 s13 w2 s2 shplane x8 xs ids wts out mid8 midc shcnt; python ints: NP (picks
used = rows x 6), nexp_max. Exchange stores are device-scope (hx.stx_dev, the fence-free handoff).
"""
from __future__ import annotations


import os as _os
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import gpu, range_constexpr, rocdl

from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import device as hx
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import dims as D
from vllm.models.deepseek_v41.amd.mono.gfx1250.plan import width_plan as WP   # (width plan P3a: the process constants, read once by the plan)
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import moe_plan as MP
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels.attention import q8words, bf, e8m0_of, handoff, inv_pow2, rsq
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels.rows import MRW, PASSES, SERVE_MAX_ROWS, TPTG, X8LS as X8LS_FN

H, I, TOPK, NE, CTAS = D.HID, D.MOE_I, D.TOPK, D.EXPERTS, D.CTAS
UGU, NUG, DNU, NDN = 160, I // 32, D.MOE_IPAD // 128, H // 16   # UG groups (32 cols) a rank, the down's K units (128, padded), its 16-col output tiles
assert I % 32 == 0 and D.MOE_IPAD % 128 == 0 and H % 16 == 0
KCODES = 4 * DNU   # e8m0 codes a MID row (a 32-col block each; the blocks past NUG: the K pad)
SHW = I // 2   # bf16-pair words a row of the shared act (4 a 16-row tile: 4 SHT)
assert (SHW * 8) % 16 == 0 and ((H // 2) * 8) % 16 == 0   # (borrow b128) the shared act rows / DY rows keep their 16 B pairs 16-byte aligned (put2_b128)
# the production routed-expert tensors (bytes): a 16-row tile, a 32-row scale super-row, an expert
IP = D.MOE_IPAD                             # I = 576 padded, as the production MoE stores its experts
W13_TS, W13_KC, W13_E, S13_E = 16 * H // 2, H // 128 * 128, 2 * IP * H // 2, 2 * IP * H // 32
W2_TS, W2_KC, W2_E, S2_E = 16 * IP // 2, IP // 128 * 128, H * IP // 2, H * IP // 32
MAXTOK, MROW, CROW, KMID = 16, IP, 32, IP   # (the down's K, padded: a MID row's fp8 bytes)
assert KCODES <= CROW
DUG = 16                                   # A units in flight (UG)
MSLOT = 3                                  # experts a CTA stages for the down
F32, I32, I64, BF16 = fx.Float32, fx.Int32, fx.Int64, fx.BFloat16
# LDS layout (bytes)
NOV = 16                                   # overflow chunks (virtual experts V_OV0..) of the legacy union (moe_union): <= 2 a routed expert (<= 48 picks), <= 16 experts
NSHP = max(4, -(-SERVE_MAX_ROWS // MAXTOK))   # the shared expert as ceil(rows / 16) pseudo-experts of <= 16 tokens (ids NE .. NE + NSHP - 1), 6 at 96 rows (4 up to 64: the c1 value)
V_OV0 = NE + NSHP                          # the first overflow chunk's id: past every pseudo-expert id (it was NE + 4: a 5th / 6th pseudo-expert id of a 65..96 row step was an overflow chunk's)
NEX = V_OV0 + NOV                          # virtual experts: routed + pseudo + overflow chunks
LEGACY_NP_MAX = 288                        # picks the legacy union (moe_union / non-udir dn_row) holds: its overflow chunks cover <= 48 picks of <= 16 experts; the serving path (udir) has no such bound
O_CNT = 0                                  # int[NEX]
NPCAP = 288 if SERVE_MAX_ROWS <= 48 else 6 * SERVE_MAX_ROWS   # (c16) picks of the widest step (6 a row): 288 up to a 48-row serve config (every constant below is then the old number), else 6 SERVE_MAX_ROWS
O_PID = O_CNT + NEX * 4                    # int[NPCAP]
O_LST = O_PID + NPCAP * 4                  # int[NEX][16]
O_UNI = O_LST + NEX * MAXTOK * 4           # int[NEX]
O_NUNI = O_UNI + NEX * 4                   # int
O_MQ = O_NUNI + 16                         # fp8 [MSLOT][16][KMID]
O_MQS = O_MQ + MSLOT * MAXTOK * KMID       # int [MSLOT][16][5] (4 codes a K step)
O_WTS = O_MQS + MSLOT * MAXTOK * DNU * 4     # f32 [NPCAP + 48] route weights (then 1.0 for the shared pseudo-picks) (LDS: a global load in the down loop would
                                           # wait, by the in-order loadcnt, for the prefetched weights)
WTS_WORDS = NPCAP + max(48, -(-SERVE_MAX_ROWS // MAXTOK) * MAXTOK)   # route weights: NP picks then the shared pseudo-picks' 1.0 at NP + MAXTOK k + l for k < ceil(rows / MAXTOK) (16 ceil(TR / 16) words past NP: 96 at 96 rows; the c1 / narrow 48 while that is less)
O_VEXP = O_WTS + WTS_WORDS * 4            # int[NOV]: an overflow chunk's routed expert
O_VBASE = O_VEXP + 16 * 4                  # int[NE]: the expert's first overflow chunk
O_CNT2 = O_VBASE + NE * 4                  # int[NE]: overflow pick counters
O_OVP = O_CNT2 + NE * 4                    # int[NPCAP]: the picks past 16
O_OVN = O_OVP + NPCAP * 4                  # int: their count
O_RED8 = O_OVN + 16                       # f32 [8 waves][4 tiles][8][32 lanes]: the FP8 shared UG unit's K-split partials
MOE_LDS = O_RED8 + 8 * 4 * 8 * 32 * 4

UNIT8 = 2176
SHARED_SLOT = 95
WIDE_NCH = MP.WIDE_NCH   # the wide schedule (moe_plan): the shared expert's UG early in the front's idle CTAs, its MID
                         # in the fixed last slots SHS0..


sh_early, sh8_upc, sh8_dnov = MP.sh_early, MP.sh8_upc, MP.sh8_dnov


def pslot(e, sm):
    """routed expert of (virtual) expert id e (the shared pseudo-experts -> SHARED_SLOT, an overflow chunk -> its expert)."""
    r = (e >= NE).select(I32(SHARED_SLOT), e)
    ov = hx.lload(sm + O_VEXP + fx.max(e - V_OV0, I32(0)) * 4, I32)
    return (e >= V_OV0).select(ov, r)


def prow(pk, NP, topk):
    """token row of a pick (routed: pk // 6; shared pseudo-pick: pk - NP)."""
    return (pk >= NP).select(pk - NP, pk // topk)


def _stx(addr, val):
    hx.stx_dev(addr, val)


def i64(x):
    return fx.Int64(x)


def ufl(x):
    return I32(hx.intrin(hx.i32(), "llvm.amdgcn.readfirstlane.i32", [I32(x)]))


def ballot(p):
    return I32(hx.intrin(hx.i32(), "llvm.amdgcn.ballot.i32", [p]))


def mbcnt(m):
    return I32(hx.intrin(hx.i32(), "llvm.amdgcn.mbcnt.lo", [m, I32(0)]))


def popc(m):
    return I32(hx.intrin(hx.i32(), "llvm.ctpop.i32", [m]))


def latomic_add(off, val):
    return I32(llvm.AtomicRMWOp(llvm.AtomicBinOp.add, hx.lptr(off), hx._v(I32(val)), llvm.AtomicOrdering.monotonic,
                                syncscope="workgroup", alignment=4).result)


def sched_barrier():
    """__builtin_amdgcn_sched_barrier(0): the machine scheduler moves nothing across (keeps the register-ring loads
    issued where they are written; otherwise it sinks them next to their use and only ~1 unit stays in flight)."""
    hx.intrin(None, "llvm.amdgcn.sched.barrier", [I32(0)])


def wmma_fp4(a, sa, b, sb, c):
    """__builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(4, a, 0, b, 0, c, 0, 0, sa, 0, 0, sb): A FP4 (8 dwords used of
    16), B FP8."""
    r = rocdl.wmma_scale_f32_16x16x128_f8f6f4(hx.vty(8, F32.ir_type), hx._v(a), hx._v(b), hx._v(c), hx._v(I32(sa)),
                                              hx._v(I32(sb)), fmtA=4, fmtB=0)
    return fx.Vector(r, (8,), F32)


def wmma_fp8(a, sa, b, sb, c):
    """the scaled WMMA with A FP8 (all 16 dwords), B FP8."""
    r = rocdl.wmma_scale_f32_16x16x128_f8f6f4(hx.vty(8, F32.ir_type), hx._v(a), hx._v(b), hx._v(c), hx._v(I32(sa)),
                                              hx._v(I32(sb)), fmtA=0, fmtB=0)
    return fx.Vector(r, (8,), F32)


def lda8(u, l):
    """FP8 A operand of the UNIT8 unit at byte address u: lane l's 64 B + its 4 scale codes."""
    p = u + i64(l * 64)
    return (hx.gload(p, I32, 4, nt=True), hx.gload(p + i64(16), I32, 4, nt=True), hx.gload(p + i64(32), I32, 4, nt=True),
            hx.gload(p + i64(48), I32, 4, nt=True), hx.gload(u + i64(2048) + i64(l * 4), I32, nt=True))


def avec8(o):
    return fx.Vector.from_elements([o[k][e] for k in range(4) for e in range(4)], I32)


def lane_offs(l, gugu):
    """Lane l's byte offsets in an A operand: (weights, scale codes). Lane l reads tile row r' (UG: lanes 0..7 the gate
    rows 0..7 = even rows, lanes 8..15 the up rows = odd rows; DN: row l % 16), K half l // 16."""
    r = l % 16
    rp = ((r < 8).select(2 * r, 2 * r - 15)) if gugu else r
    return i64(((l // 16) * 16 + rp) * 16), i64(rp * 4)


def lda(w, s, lo):
    """A operand: lane lo's 32 B of the unit's two 512-byte blocks at w, w + 512 (each a load of 4 cache lines) + its 4
    scale codes at s."""
    return (hx.gload(w + lo[0], I32, 4, nt=True), hx.gload(w + i64(512) + lo[0], I32, 4, nt=True),
            hx.gload(s + lo[1], I32, nt=True))


def ug_refill2(ra, wb, sb, lo, k1, kk, KB):
    """Ring slots kk - 1, kk refilled with K steps k1 - 1, k1, issued tile-major: a tile's two K steps are 2 KB
    contiguous (the 4 tiles of a K step are 40 KB apart in the production layout; one K step at a time was ~0.8 us a
    layer slower)."""
    na = {}
    for tile in range(4):
        for d in (1, 0):
            na[(kk - d) * 4 + tile] = lda(*ug_unit(wb, sb, k1 - d, tile), lo)
    return [na.get(i, ra[i]) for i in range(4 * KB)]


def ug_unit(wb, sb, ks, tile):
    """(weights, scales) of UG unit (K step ks, tile of 4) of the group whose first tile is at wb / sb."""
    return wb + i64(tile * W13_TS) + i64(ks) * 1024, sb + i64((tile // 2) * W13_KC + (tile % 2) * 64) + i64(ks) * 128


def avec(o):
    z = I32(0)
    return fx.Vector.from_elements([o[0][e] for e in range(4)] + [o[1][e] for e in range(4)] + [z] * 8, I32)


def ldb_g(row, srow, ks, l):
    """B operand (fp8 tokens, lane l -> token l%16, 16-byte chunks 2c + l/16 of the K step) from a global row."""
    p = row + i64(ks * 128) + i64((l // 16) * 16)
    parts = [hx.gload(p + i64(c * 32), I32, 4) for c in range(4)]
    return (fx.Vector.from_elements([parts[c][e] for c in range(4) for e in range(4)], I32),
            hx.gload(srow + i64(ks * 4), I32))


X8LO, X8LS = 220000, 250720   # (fx-v3) = mhc_v2.X8LO / X8LS: the CTA's own x8 [TR][5120] + codes [TR][160] in LDS


def ldb_x(c, row, ks, l):
    """(fx-v3) B operand from this CTA's LDS x8 (mhc_v2.x8_self) when c["x8l"], else from the global x8 row."""
    if fx.const_expr(c.get("x8l", False)):
        p = c["sm"] + X8LO + row * H + ks * 128 + (l // 16) * 16
        parts = [hx.lload(p + cc * 32, I32, 4, align=16) for cc in range(4)]
        return (fx.Vector.from_elements([parts[cc][e] for cc in range(4) for e in range(4)], I32),
                hx.lload(c["sm"] + X8LS_FN(c.get("TR", 6)) + row * (H // 32) + ks * 4, I32))
    return ldb_g(c["x8"] + i64(row) * H, c["xs"] + i64(row) * (H // 32), ks, l)


def ldb_l(row, ks, l):
    """The same from an LDS row (byte offset)."""
    p = row + ks * 128 + (l // 16) * 16
    parts = [hx.lload(p + c * 32, I32, 4, align=16) for c in range(4)]
    return fx.Vector.from_elements([parts[c][e] for c in range(4) for e in range(4)], I32)


def silu_clamp(g, u):
    gc = fx.min(g, F32(10.0))
    uc = fx.max(fx.min(u, F32(10.0)), F32(-10.0))
    e2 = F32(hx.intrin(F32.ir_type, "llvm.amdgcn.exp2.f32", [gc * F32(-1.4426950408889634)]))
    sig = F32(hx.intrin(F32.ir_type, "llvm.amdgcn.rcp.f32", [F32(1.0) + e2]))
    return bf(gc * sig * uc).to(F32)


def _sort_pairs(n):
    """Batcher odd-even merge sort network (compare-exchange index pairs) for n = 16."""
    pairs = []
    p = 1
    while p < n:
        k = p
        while k >= 1:
            for j in range(k % p, n - k, 2 * k):
                for i in range(min(k, n - j - k)):
                    if (i + j) // (2 * p) == (i + j + k) // (2 * p):
                        pairs.append((i + j, i + j + k))
            k //= 2
        p *= 2
    return pairs


SORT16 = _sort_pairs(16)
SORT8 = _sort_pairs(8)


@ASTRewriter.transform
def union_init(c):
    """The union's zeroed counters and 'big'-filled pick lists (moe_union's first step; c: t sm)."""
    t, sm = c["t"], c["sm"]
    big = I32(0x7FFFFFFF)
    for k in range_constexpr(2):
        e = t + 256 * k
        if e < NEX:
            hx.lstore(sm + O_CNT + e * 4, I32(0))
            for q in range_constexpr(4):
                hx.lstore(sm + O_LST + (e * MAXTOK + 4 * q) * 4, fx.Vector.from_elements([big] * 4, I32), align=16)
        if e < NE:
            hx.lstore(sm + O_CNT2 + e * 4, I32(0))
    if t == 0:
        hx.lstore(sm + O_OVN, I32(0))


@ASTRewriter.transform
def union_count(sm, p, e):
    """Pick p (expert e) into its expert's list: the arrival slot by an LDS atomic (moe_union sorts the lists after)."""
    s = latomic_add(sm + O_CNT + e * 4, 1)
    if s < MAXTOK:
        hx.lstore(sm + O_LST + (e * MAXTOK + s) * 4, p)
    if s == MAXTOK:   # the 17th arrival: its expert overflows (listed once)
        hx.lstore(sm + O_OVP + latomic_add(sm + O_OVN, 1) * 4, e)


@ASTRewriter.transform
def moe_union(c, counted=False):
    """Expert union (S.uni, nuni) and each expert's pick list in pick order (S.lst), in this CTA's LDS. counted: the
    lists already initialized (union_init) and every pick counted (union_count, by the top-k), then a barrier."""
    t, w, l, sm, NP = c["t"], c["w"], c["l"], c["sm"], c["NP"]
    assert NP <= LEGACY_NP_MAX, ("the legacy union (overflow chunks <= 2 a expert, NOV experts) holds %d picks; udir_ok serves wider steps" % LEGACY_NP_MAX, NP)
    if fx.const_expr(not counted):
        union_init(c)
        ids_g = "ids_lds" not in c or not c["ids_lds"]   # (v2: topk_v2 wrote ids / weights into this LDS)
        wts_g = "wts_lds" not in c or not c["wts_lds"]
        idp = c["ids"]
        wtp = c["wts"]
        for k in range_constexpr((NP + 255) // 256):
            p = t + 256 * k
            if p < NP:
                if fx.const_expr(ids_g):
                    hx.lstore(sm + O_PID + p * 4, hx.gload(idp + i64(p) * 4, I32))
                if fx.const_expr(wts_g):
                    hx.lstore(sm + O_WTS + p * 4, hx.gload(wtp + i64(p) * 4, F32))
        hx.bar()
        for k in range_constexpr((NP + 255) // 256):
            p = t + 256 * k
            if p < NP:
                union_count(sm, p, hx.lload(sm + O_PID + p * 4, I32))
        hx.bar()
    # overflow chunks (hot experts: > 16 picks). The <= 16 overflowing experts (OVP[0 .. novf), arrival order) are put in
    # expert order by wave 0 (lane l holds one: its order = the listed experts with smaller ids; its chunks (1 or 2) and
    # chunk base = an exclusive prefix over them in that order). Then every overflowing expert's picks are re-placed by
    # their rank in pick order (the same in every CTA; the first 16 atomic arrivals differ by CTA): rank < 16 -> the
    # expert's list, else chunk rank // 16 - 1; the ranks from per-(round, wave, expert) ballot counts (O_OVP + 64).
    novf = hx.lload(sm + O_OVN, I32)
    if hx.unlikely(novf > 0):   # (c1 code size: never with <= MAXTOK rows, off the hot path)
        if w == 0:
            ok = l < novf
            e = ok.select(hx.lload(sm + O_OVP + fx.min(l, I32(15)) * 4, I32), I32(NE))
            cn = hx.lload(sm + O_CNT + fx.min(e, I32(NE - 1)) * 4, I32)
            nch = fx.min(fx.max(cn - 1, I32(0)) // MAXTOK, I32(2))
            r = I32(0)
            vb = I32(0)
            for q in range(novf):
                eq = hx.lload(sm + O_OVP + q * 4, I32)
                before = eq < e
                cq = hx.lload(sm + O_CNT + fx.min(eq, I32(NE - 1)) * 4, I32)
                r = r + before.select(I32(1), I32(0))
                vb = vb + before.select(fx.min(fx.max(cq - 1, I32(0)) // MAXTOK, I32(2)), I32(0))
            if ok:
                hx.lstore(sm + O_VBASE + e * 4, vb)
                hx.lstore(sm + O_CNT2 + e * 4, r)
                for j in range_constexpr(2):
                    if (j < nch) & (vb + j < NOV):
                        hx.lstore(sm + O_VEXP + (vb + j) * 4, e)
                        hx.lstore(sm + O_CNT + (V_OV0 + vb + j) * 4, fx.min(cn - MAXTOK * (j + 1), I32(MAXTOK)))
        hx.bar()
        NR = (NP + 255) // 256
        mine = []
        for k in range_constexpr(NR):
            p = t + 256 * k
            e = hx.lload(sm + O_PID + fx.min(p, I32(NP - 1)) * 4, I32)
            ov = (p < NP) & (hx.lload(sm + O_CNT + e * 4, I32) > MAXTOK)
            jj = ov.select(hx.lload(sm + O_CNT2 + e * 4, I32), I32(-1))
            rk = I32(0)
            for j in range(novf):
                m = ballot(jj == j)
                if l == 0:
                    hx.lstore(sm + O_OVP + 64 + ((k * 8 + w) * 16 + j) * 4, popc(m))
                rk = (jj == j).select(mbcnt(m), rk)
            mine.append((p, e, jj, rk))
        hx.bar()
        for k in range_constexpr(NR):
            p, e, jj, rk = mine[k]
            if jj >= 0:
                rank = rk
                for sl in range(k * 8 + w):   # the earlier (round, wave) slots
                    rank = rank + hx.lload(sm + O_OVP + 64 + (sl * 16 + jj) * 4, I32)
                inl = rank < MAXTOK
                vi = hx.lload(sm + O_VBASE + e * 4, I32) + rank // MAXTOK - 1
                dst = inl.select(e * MAXTOK + rank, (V_OV0 + vi) * MAXTOK + rank % MAXTOK)
                if inl | (vi < NOV):
                    hx.lstore(sm + O_LST + dst * 4, p)
        hx.bar()
    # the union (wave 0) first: it reads the counts only, not the sorted lists
    if w == 0:
        base = I32(0)
        cns = [hx.lload(sm + O_CNT + (cc * 32 + l) * 4, I32) for cc in range(NE // 32)]   # all issued first
        for cc in range_constexpr(NE // 32):
            e = cc * 32 + l
            has = cns[cc] > 0
            m = ballot(has)
            if has:
                hx.lstore(sm + O_UNI + (base + mbcnt(m)) * 4, e)
            base = base + popc(m)
        # overflow chunks (before the shared pseudo-experts: those stay last)
        ve = V_OV0 + (l % NOV)
        has = (l < NOV) & (hx.lload(sm + O_CNT + ve * 4, I32) > 0)
        m = ballot(has)
        if has:
            hx.lstore(sm + O_UNI + (base + mbcnt(m)) * 4, ve)
        base = base + popc(m)
        for k in range_constexpr((NP // c["topk"] + MAXTOK - 1) // MAXTOK):
            nk = min(MAXTOK, NP // c["topk"] - MAXTOK * k)
            if l == 0:
                hx.lstore(sm + O_UNI + (base + k) * 4, I32(NE + k))
                hx.lstore(sm + O_CNT + (NE + k) * 4, I32(nk))
            if l < nk:
                hx.lstore(sm + O_LST + ((NE + k) * MAXTOK + l) * 4, NP + MAXTOK * k + l)
                hx.lstore(sm + O_WTS + (NP + MAXTOK * k + l) * 4, F32(1.0))
        base = base + (NP // c["topk"] + MAXTOK - 1) // MAXTOK
        if l == 0:
            hx.lstore(sm + O_NUNI, base)
    SW = 32 if counted else 0   # (counted: wave 0 builds the union above, waves 1..7 sort the lists)
    for k in range_constexpr(2):
        e = t - SW + (256 - SW) * k
        # a wave's lists: no sort if every count <= 1, the 8-wide network if every count <= 8 (the slots past the
        # count hold the 'big' sentinel), else the 16-wide one
        ok = (t >= SW) & (e < NEX) & ((e < NE) | (e >= V_OV0))   # (the shared pseudo-experts' lists: wave 0, in order)
        ce = hx.lload(sm + O_CNT + fx.max(fx.min(e, I32(NEX - 1)), I32(0)) * 4, I32)
        m2 = ballot(ok & (ce > 1))
        m9 = ballot(ok & (ce > 8))
        if ok & (m2 != 0):
            if hx.unlikely(m9 != 0):   # (c1 code size: no list longer than 8 with <= 8 rows, off the hot path)
                vs = [hx.lload(sm + O_LST + (e * MAXTOK + 4 * q) * 4, I32, 4, align=16) for q in range(4)]
                v = [vs[q][j] for q in range(4) for j in range(4)]
                for (i0, i1) in SORT16:
                    lo = fx.min(v[i0], v[i1])
                    hi = fx.max(v[i0], v[i1])
                    v[i0] = lo
                    v[i1] = hi
                for q in range_constexpr(4):
                    hx.lstore(sm + O_LST + (e * MAXTOK + 4 * q) * 4, fx.Vector.from_elements(v[4 * q:4 * q + 4], I32),
                              align=16)
            else:
                vs = [hx.lload(sm + O_LST + (e * MAXTOK + 4 * q) * 4, I32, 4, align=16) for q in range(2)]
                v = [vs[q][j] for q in range(2) for j in range(4)]
                for (i0, i1) in SORT8:
                    lo = fx.min(v[i0], v[i1])
                    hi = fx.max(v[i0], v[i1])
                    v[i0] = lo
                    v[i1] = hi
                for q in range_constexpr(2):
                    hx.lstore(sm + O_LST + (e * MAXTOK + 4 * q) * 4, fx.Vector.from_elements(v[4 * q:4 * q + 4], I32),
                              align=16)
    hx.bar()


@ASTRewriter.transform
def moe_combine(c, TR, sm_out, v3=False):
    """After the DN -> TP2 handoff: this CTA's TP2 slice (cols (b//4)*80 + (b%4)*20 .. +20, rows 0..TR-1) of the MoE output =
    sum over the row's 6 picks of out[pick] (already route-weighted) + the shared expert's row, as f32 [r][20]
    at sm_out (the layout tp_allreduce reads). One thread = 4 cols of a row (16-byte loads, all issued before the adds)."""
    t, b = c["t"], c["b"]
    NP = TR * c["topk"]
    OW = 32 if v3 else 20   # (fx-v3) owner b < 160: cols 32 b .. + 31, [r][32]; else 256 x 20
    NQ4 = OW // 4
    for rnd in range_constexpr(-(-(TR * NQ4) // 256)):   # (c16) one thread an item: 256 threads cover 51 rows of NQ4 = 5, one round per 256 items
        tt = t if rnd == 0 else t + 256 * rnd
        if (tt < TR * NQ4) & ((b < 160) if v3 else (b >= 0)):
            row = tt // NQ4
            c4 = (tt % NQ4) * 4
            col = (b * 32 + c4) if v3 else ((b // 4) * 80 + (b % 4) * 20 + c4)
            vb = [hx.gload(c["out"] + (i64(row * c["topk"] + k) * H + i64(col)) * 2, fx.BFloat16, 4) for k in range(c["topk"])]
            vsh = hx.gload(c["out"] + (i64(NP + row) * H + i64(col)) * 4, F32, 4)   # the shared expert's row stays f32
            acc = [vb[0][j].to(F32) for j in range(4)]
            for k in range_constexpr(1, c["topk"]):
                acc = [acc[j] + vb[k][j].to(F32) for j in range(4)]
            acc = [acc[j] + vsh[j] for j in range(4)]
            hx.lstore(sm_out + (row * OW + c4) * 4, fx.Vector.from_elements(acc, F32), align=16)
    hx.bar()


def ug_ring_init(wb, sb, lo, xrow, srow, l, KB):
    """The UG register rings, issued in the loop's order (per K step: 4 A units then the B) so the rolled loop's
    waits stay partial."""
    ra, rb = [], []
    ra = [None] * (4 * KB)
    for k0 in range(0, KB, 2):   # a tile's two K steps back to back (2 KB contiguous; see ug_refill2)
        for tile in range(4):
            for kk in (k0, k0 + 1):
                ra[kk * 4 + tile] = lda(*ug_unit(wb, sb, kk, tile), lo)
        rb = rb + [ldb_g(xrow, srow, k0, l), ldb_g(xrow, srow, k0 + 1, l)]
        sched_barrier()
    return ra, rb


@ASTRewriter.transform
def moe_ug(c):
    """UG: routed units (wave w: u0 + w, + 8, ...) on the first CR CTAs; the FP8 shared expert's NCH * 18 units on the
    last NDC (dedicated) CTAs, sh8_upc(NCH) a CTA; one epilogue copy."""
    t, b, w, l, sm = c["t"], c["b"], c["w"], c["l"], c["sm"]
    tl = l % 16
    nuni = ufl(hx.lload(sm + O_NUNI, I32))
    NCH = (c["NP"] // c["topk"] + MAXTOK - 1) // MAXTOK   # shared pseudo-experts (python int)
    hx.poll_fail(nuni > I32(SHS0 * MROW // (NUG * 72)), hx.SITE_MID_CAP)   # (capacity sentinel, cold) routed entries past the LL region of mid8 (ug_ent_max bound; capacity_violations asserts it at build)
    SH8_UPC = sh8_upc(NCH)
    SH8_DNOV = sh8_dnov(NCH)
    NSHU = NCH * NUG   # FP8 shared units: the last NDC CTAs take SH8_UPC each (all 8 waves, K split)
    NDC = MP.dedicated_ctas(NCH, NUG)
    CR = CTAS - NDC
    U = (nuni - NCH) * NUG
    u0 = ufl(MP.block_lo(b, U, CR))
    u1 = ufl(MP.block_lo(b + 1, U, CR))
    u1 = (b < CR).select(u1, u0)
    wu = u0 + w
    ded = b >= CR
    if fx.const_expr(sh_early(NCH)):
        if b < NSHU:
            ug_shared_fin(c, b)
            if w == 0:
                hx.wait_storecnt0()
                if l == 0:
                    hx.put(c["ugflag"] + i64(shflag0(c["NP"]) + b) * 8, I32(0), c["ugtag"])
    STRIPE = MP.striped(NCH)
    nit = MP.unit_iters(STRIPE, U, CR, b, w, u1, wu)
    if fx.const_expr(not STRIPE):   # the routed units run in ug_routed_tile; the dedicated CTAs keep this loop
        ug_routed_tile(c, U)
        nit = I32(0)
    for it in range(ded.select(I32(SH8_UPC), fx.max(nit, I32(0)))):
        ui = I32(0)
        g = I32(0)
        n = I32(0)
        acc = [fx.Vector.filled(8, 0.0, F32) for _ in range(4)]
        if ded:
            su0 = (b - CR) * SH8_UPC + it
            su = fx.min(su0, I32(NSHU - 1))
            ui = nuni - NCH + su // NUG
            g = su % NUG
            acc, n = ug_shared8(c, ui, su // NUG, g)
            n = (su0 < NSHU).select(n, I32(0))   # a dedicated CTA's slot past the shared units: no MID written
        else:
            wv = MP.unit_of(STRIPE, it, CR, b, w, wu)
            ui = wv // NUG
            g = wv % NUG
            e = hx.lload(sm + O_UNI + ui * 4, I32)
            n = fx.min(hx.lload(sm + O_CNT + e * 4, I32), I32(MAXTOK))
            pk = hx.lload(sm + O_LST + (e * MAXTOK + (tl < n).select(tl, I32(0))) * 4, I32)
            ex = i64(pslot(e, sm))
            acc = ug_body(c, pk, c["w13"] + ex * W13_E + i64(g) * (4 * W13_TS), c["s13"] + ex * S13_E + i64(g) * (2 * W13_KC))
        ug_epilogue(c, ui, g, n, acc)
    if fx.const_expr(SH8_DNOV):
        # the dedicated CTAs: once all NSHU shared units' MID is out (a counter among them), the shared down
        if ded:
            hx.wait_storecnt0()
            hx.bar()
            if t == 0:
                hx.atomic_add(c["shcnt"], 1)
                hx.wait_count(c["shcnt"], NDC, 7)
            hx.bar()
            cd = {k: c[k] for k in c if k != "shcnt"}   # a plain dict (LazyC entries evaluated here)
            cd.update(dn8_bi=b - CR, dn8_nct=NDC)
            moe_dn_shared(cd)


UG1_KB = 8       # K steps in flight a wave (v2 tile UG)


@ASTRewriter.transform
def ug_body1(c, pk, wb, sb, tile):
    """One 16-row tile (8 gate + 8 up rows) of the group whose first tile is at wb / sb, all 40 K steps in this wave, a
    ring of UG1_KB K steps in flight (A: the tile's contiguous K stream; B: the picks' MXFP8 rows)."""
    l = c["l"]
    lo = lane_offs(l, True)
    row = prow(pk, c["NP"], c["topk"])
    xrow = c["x8"] + i64(row) * H
    srow = c["xs"] + i64(row) * (H // 32)
    KB = UG1_KB
    ra, rb = [], []
    for kk in range_constexpr(KB):
        ra.append(lda(*ug_unit(wb, sb, kk, tile), lo))
        rb.append(ldb_x(c, row, kk, l))
    sched_barrier()
    acc = fx.Vector.filled(8, 0.0, F32)
    nsteps = I32(40)
    for j in range(nsteps // KB - 1):
        for kk in range_constexpr(KB):
            ks = j * KB + kk
            acc = wmma_fp4(avec(ra[kk]), ra[kk][2], rb[kk][0], rb[kk][1], acc)
            ra = ra[:kk] + [lda(*ug_unit(wb, sb, ks + KB, tile), lo)] + ra[kk + 1:]
            rb = rb[:kk] + [ldb_x(c, row, ks + KB, l)] + rb[kk + 1:]
            sched_barrier()
    for kk in range_constexpr(KB):
        acc = wmma_fp4(avec(ra[kk]), ra[kk][2], rb[kk][0], rb[kk][1], acc)
    return acc


def _tdm_i32(v):
    v &= 0xFFFFFFFF
    return fx.Int32(v - (1 << 32) if v >= 1 << 31 else v)


def tdm_g1(dim0, dim1, stride=None):
    """TDM GROUP1 (aiter mega_moe tdm_prims, raw addresses): a dim1 x dim0 tile of dwords, rows `stride` dwords apart;
    the dim1 stride set (zero hangs the engine at dim1 == 1); OOB checks off (tensor dims = tile dims)."""
    stride = dim0 if stride is None else stride
    # (block G 11-27) every descriptor word through opaque_s: a plain constant here is loop-invariant, LLVM hoisted it to
    # the kernel's start and kept it in an SGPR across attention D, whose ds_load_b128 lead then fell from ~10 to 4
    # (Q_waitdist COLLAPSE base@0x9000; xtdm1 ISA probe: the words built at their use -> no collapse)
    k = hx.opaque_s
    return fx.Vector.from_elements(
        [k(_tdm_i32(2 << 16)), k(_tdm_i32((dim0 & 0xFFFF) << 16)), k(_tdm_i32(((dim0 >> 16) & 0xFFFF) | ((dim1 & 0xFFFF) << 16))),
         k(_tdm_i32(((dim1 >> 16) & 0xFFFF) | ((dim0 & 0xFFFF) << 16))), k(_tdm_i32(dim1 & 0xFFFF)), k(_tdm_i32(stride)),
         k(_tdm_i32((dim1 & 0xFFFF) << 16)), k(_tdm_i32(0))], I32).ir_value()


def tdm_ld(lds, gaddr, g1, cpol=1):
    """Async global -> LDS (tensor_load_to_lds; wave-uniform addresses, readfirstlane), counted by tensorcnt. cpol 1 =
    th:TH_LOAD_NT, as the VGPR stream's nt loads: the default policy (0) left each layer's ~72 MB of expert weights
    allocated in L2 and slowed every other stage (single-GPU step, the same code run or not: +60 us a step)."""
    from flydsl.expr.rocdl import readfirstlane, tdm_ops
    from flydsl.expr.typing import T as _T
    lo = fx.Int32(gaddr)
    hi = fx.Int32(fx.Uint64(gaddr) >> 32) | _tdm_i32(1 << 31)
    g0 = fx.Vector.from_elements([hx.opaque_s(_tdm_i32(1)), readfirstlane(_T.i32, fx.Int32(lds).ir_value()),
                                  readfirstlane(_T.i32, lo.ir_value()), readfirstlane(_T.i32, hi.ir_value())], I32).ir_value()
    tdm_ops.tensor_load_2d(tdm_ops.TDMDescriptor2D(g0, g1), cpol)


def tdm_wait(n):
    from flydsl.expr.rocdl import tdm_ops
    tdm_ops.tensor_wait(n)


# (ugt) the routed UG's A stream by TDM: a wave's ring of UGT_NB segments of UGT_S K steps of the tile's weights
# (UGT_S KB, contiguous) in LDS; the scale codes stay a b32 a step in the B ring. Measured cold, single GPU, the
# ug_union body alone (nr23 / 26, 240 CTAs; struct-S1 11-26): the per-wave A bytes in flight set the speed -- the VGPR
# ring's ~7 KB: 6.5-6.9 us a CTA; TDM 4 KB x 4: -0.86~-0.88 a CTA, the kernel -0.6~-0.8; TDM at the VGPR ring's
# in-flight bytes: no gain. The rings sit in LDS free in a routed CTA during the UG (past c["sm"]): waves 0..2 in
# [O_LST, O_WTS) (the udir path reads neither the lists nor O_MQ), 3..4 past the UG's own O_RED8 words (amax rounds,
# arrival counters, the helpers' tags) below SHDL, 5..7 past DFL over the dead X8LO row below DRED (the helpers may be
# in dn_row meanwhile: PAL / DFL / SHAL / DRED / SHDL untouched).
UGT_S, UGT_NB = 4, 4
UGT_SEG = UGT_S * 1024
UGT_WB = UGT_NB * UGT_SEG
UGT_R1 = -(-O_LST // 64) * 64              # (c16) the first ring set over the lists: 2816 at NPCAP 288 (the old constant), past O_PID when it grows
UGT_R2 = O_RED8 + 2176                     # (c16) past the UG's own O_RED8 words: 69760 at NPCAP 288
UGT_R3 = 203776
assert UGT_R1 + 3 * UGT_WB <= O_WTS, 'UG ring set 1 past the lists region'


def cbar():
    """(ugt) a compiler-only memory barrier: keeps the B ring's per-step b32 loads apart (the load-store vectorizer
    merged them into b128 / b64 loads, so a step's WMMA waited the whole ring: loadcnt 1 at the loop head)."""
    llvm.inline_asm(None, [], "", "~{memory}", has_side_effects=True)


def ugt_base(wv):
    """(ugt) wave wv's (0..7, scalar) ring in LDS past c["sm"]."""
    if UGT_N1 == 3:
        return (wv < 3).select(UGT_R1 + wv * UGT_WB, (wv < 5).select(UGT_R2 + (wv - 3) * UGT_WB, UGT_R3 + (wv - 5) * UGT_WB))
    return (wv < UGT_N1).select(UGT_R1 + wv * UGT_WB, (wv < 3).select(UGT_RX + (wv - UGT_N1) * UGT_WB, (wv < 5).select(UGT_R2 + (wv - 3) * UGT_WB, UGT_R3 + (wv - 5) * UGT_WB)))


@ASTRewriter.transform
def ug_body1t(c, pk, wb, sb, tile):
    """ug_body1 (one 16-row tile, all 40 K steps, B the picks' x8 rows UG1_KB steps ahead in VGPRs) with A's weights --
    the tile's 40 KB K stream -- moved by TDM into this wave's LDS ring (ugt_base), each lane's operand read back from
    LDS; A's scale codes a b32 each step in the B ring. The same WMMA operands, the same K order (bit for bit). As
    ug_body1: a runtime loop over 8 K steps (the ring slots static) while B is refilled, then the last 8 steps. A loop
    segment past the stream issues a dummy (64 B of scale codes, L2-hot, into the ring slot it frees) instead, so every
    wait in the loop is the same count."""
    l = c["l"]
    wv = hx.wave_s()
    lo = lane_offs(l, True)
    r = l % 16
    low = ((l // 16) * 16 + (r < 8).select(2 * r, 2 * r - 15)) * 16
    row = prow(pk, c["NP"], c["topk"])
    KB, S, NB, SEG = UG1_KB, UGT_S, UGT_NB, UGT_SEG
    NSEG = 40 // S
    U = KB // S                          # segments a loop pass (8 K steps)
    NL = NSEG - U                        # segments in the loop; the last U drain
    ND = max(0, NL + NB - NSEG)          # dummies (loop segments whose seg + NB is past the stream)
    assert NL + NB >= NSEG and NL % U == 0 and KB % S == 0
    base = c["sm"] + ugt_base(wv)
    wt = wb + i64(tile * W13_TS)
    stt = sb + i64((tile // 2) * W13_KC + (tile % 2) * 64)
    g1w = tdm_g1(S * 256, 1)
    g1d = tdm_g1(16, 1)

    def ldb(ks):
        return ldb_x(c, row, ks, l) + (hx.gload(stt + i64(ks * 128) + lo[1], I32, nt=True),)

    def step(bb, k, rb, acc, kk):
        pa = bb + k * 1024 + low
        a0 = hx.lload(pa, I32, 4, align=16)
        a1 = hx.lload(pa + 512, I32, 4, align=16)
        return wmma_fp4(avec((a0, a1)), rb[kk][2], rb[kk][0], rb[kk][1], acc)

    def lda_l(bb, k):
        pa = bb + k * 1024 + low
        return (hx.lload(pa, I32, 4, align=16), hx.lload(pa + 512, I32, 4, align=16))

    for q in range_constexpr(NB):
        tdm_ld(base + q * SEG, wt + i64(q * S * 1024), g1w)
    rb = []
    for kk in range_constexpr(KB):
        rb.append(ldb(kk))
        cbar()
    acc = fx.Vector.filled(8, 0.0, F32)
    for it in range(I32(NL // U)):
        for q in range_constexpr(U):
            seg = it * U + q
            buf = seg % NB
            bb = base + buf * SEG
            tdm_wait(NB - 1)
            pre = [lda_l(bb, 0)]
            for k in range_constexpr(S):
                kk = q * S + k
                if fx.const_expr(k + 1 < S):
                    pre.append(lda_l(bb, k + 1))
                    sched_barrier()
                acc = wmma_fp4(avec(pre[k]), rb[kk][2], rb[kk][0], rb[kk][1], acc)
                rb = rb[:kk] + [ldb(seg * S + k + KB)] + rb[kk + 1:]
                cbar()
                sched_barrier()
            llvm.inline_asm(None, [], "s_wait_dscnt 0x0", "~{memory}", has_side_effects=True)
            if seg + NB < NSEG:
                tdm_ld(bb, wt + i64(seg + NB) * (S * 1024), g1w)
            else:
                tdm_ld(bb, stt, g1d)
    for seg in range_constexpr(NL, NSEG):
        bb = base + (seg % NB) * SEG
        tdm_wait(NSEG - 1 - seg + ND)
        pre = [lda_l(bb, 0)]
        for k in range_constexpr(S):
            if fx.const_expr(k + 1 < S):
                pre.append(lda_l(bb, k + 1))
                sched_barrier()
            kk = (seg * S + k) % KB
            acc = wmma_fp4(avec(pre[k]), rb[kk][2], rb[kk][0], rb[kk][1], acc)
            sched_barrier()
    return acc


@ASTRewriter.transform
def ug_routed_tile(c, U):
    """(v2) Routed UG units = 32-col groups (expert, g) of 4 tiles; CTA b runs groups 2 b + w // 4 (+ 512 a round), wave
    w its tile w % 4 over the full K; the 4 tiles' accumulators meet in LDS and wave 0 / 4 of the group runs the
    epilogue (SwiGLU, the group's MXFP8 block, the MID row)."""
    b, w, l, sm = c["b"], c["w"], c["l"], c["sm"]
    tl = l % 16
    tile = w % 4
    for it in range((U + 2 * CTAS - 1) // (2 * CTAS)):
        G = it * (2 * CTAS) + b * 2 + w // 4
        live = G < U
        Gc = fx.min(G, U - 1)
        ui = Gc // NUG
        g = Gc % NUG
        e = hx.lload(sm + O_UNI + ui * 4, I32)
        n = fx.min(hx.lload(sm + O_CNT + e * 4, I32), I32(MAXTOK))
        pk = hx.lload(sm + O_LST + (e * MAXTOK + (tl < n).select(tl, I32(0))) * 4, I32)
        ex = i64(pslot(e, sm))
        acc1 = ug_body1(c, pk, c["w13"] + ex * W13_E + i64(g) * (4 * W13_TS), c["s13"] + ex * S13_E + i64(g) * (2 * W13_KC), tile)
        hx.bar()   # the previous round's epilogue has read the accumulators
        ow = sm + O_RED8 + (w * 32 + l) * 32
        hx.lstore(ow, fx.Vector.from_elements([acc1[i] for i in range(4)], F32), align=16)
        hx.lstore(ow + 16, fx.Vector.from_elements([acc1[i] for i in range(4, 8)], F32), align=16)
        hx.bar()
        if tile == 0:
            acc = []
            for q in range_constexpr(4):
                orr = sm + O_RED8 + ((w + q) * 32 + l) * 32
                lo_ = hx.lload(orr, F32, 4, align=16)
                hi_ = hx.lload(orr + 16, F32, 4, align=16)
                acc.append(fx.Vector.from_elements([lo_[i] for i in range(4)] + [hi_[i] for i in range(4)], F32))
            ug_epilogue(c, ui, g, live.select(n, I32(0)), acc)
            hx.wait_storecnt0()   # this group's MID cols are out: its LL flag (the down of expert ui waits for its NUG)
            if (l == 0) & live:
                hx.put(c["ugflag"] + i64(ui * NUG + g) * 8, I32(0), c["ugtag"])



def _pad_codes(crow):
    """The down's K pad codes (blocks NUG .. KCODES - 1) of a MID row's code bytes at crow: 1 (zero data). A plain helper."""
    if KCODES - NUG == 2:   # (TP4: blocks 18, 19 as one 16-bit store)
        _stx(crow + i64(NUG), I32(0x0101).to(fx.Int16))
    else:
        for k in range(NUG, KCODES):
            _stx(crow + i64(k), I32(1).to(fx.Int8))


@ASTRewriter.transform
def ug_epilogue(c, ui, g, n, acc):
    """UG unit epilogue: silu(gate) * up -> MXFP8 MID row (token l) of scratch slot ui, cols 32 g .. 32 g + 31."""
    l = c["l"]
    # epilogue: gate rows 0..7 in lanes 0..15 (token l), up rows in lanes 16..31 (token l - 16)
    v = []
    am = F32(0.0)
    for tile in range_constexpr(4):
        for i in range_constexpr(8):
            gv = acc[tile][i]
            uv = gv.shuffle_xor(16, 32)
            x = silu_clamp(gv, uv)
            v.append(x)
            am = fx.max(am, abs(x))
    if l < n:
        code = e8m0_of(am)
        inv = inv_pow2(code)
        words = q8words([v[j] for j in range(32)], inv)
        mrow = c["mid8"] + (i64(ui) * MAXTOK + i64(l)) * MROW
        _stx(mrow + i64(g * 32), fx.Vector.from_elements(words[:4], I32))
        _stx(mrow + i64(g * 32 + 16), fx.Vector.from_elements(words[4:], I32))
        crow = c["midc"] + (i64(ui) * MAXTOK + i64(l)) * CROW
        _stx(crow + i64(g), code.to(fx.Int8))
        if g == NUG - 1:   # the K pad of the down: cols 576..639 zero, codes 18, 19 = 1
            zv = fx.Vector.from_elements([I32(0)] * 4, I32)
            for k in range_constexpr((IP - I) // 16):
                _stx(mrow + i64(I + 16 * k), zv)
            _pad_codes(crow)


@ASTRewriter.transform
def ug_epi_w(c, ui, g, n, x, amx, q):
    """(ug_union) wave q of a group: token l's 8 cols 32 g + 8 q .. of MID row (ui, l) from its silu values x and the
    32-col block's amax -- ug_epilogue's code / cvt (bit for bit): one 8-byte word pair; wave 0 the code (+ the K pad)."""
    l = c["l"]
    if fx.const_expr("udir" in c):   # (udir) an MXFP8 mid channel as gfx950 hi's: the 2 words as LL words (mtag), wave 0 also the
        if l < n:                     # block's e8m0 code word -- no storecnt wait, no group flag; the down's pick wave polls
            code = e8m0_of(amx)       # the row (mid_ll)
            wd = q8words(x, inv_pow2(code))
            a = mid_row(c, ui, l) + i64(g * 72)
            hx.put(a + i64(q * 16), wd[0], c["mtag"])
            hx.put(a + i64(q * 16 + 8), wd[1], c["mtag"])
            if q == 0:
                hx.put(a + i64(64), code, c["mtag"])
    elif l < n:
        code = e8m0_of(amx)
        wd = q8words(x, inv_pow2(code))
        mrow = c["mid8"] + (i64(ui) * MAXTOK + i64(l)) * MROW
        _stx(mrow + i64(g * 32 + q * 8), fx.Vector.from_elements(wd, I32))
        if q == 0:
            crow = c["midc"] + (i64(ui) * MAXTOK + i64(l)) * CROW
            _stx(crow + i64(g), code.to(fx.Int8))
            if g == NUG - 1:   # the K pad of the down: cols 576..639 zero, codes 18, 19 = 1
                zv = fx.Vector.from_elements([I32(0)] * 4, I32)
                for k in range_constexpr((IP - I) // 16):
                    _stx(mrow + i64(I + 16 * k), zv)
                _pad_codes(crow)


@ASTRewriter.transform
def ug_shared8(c, ui, k, g):
    """FP8 shared UG unit g of token chunk k on this (dedicated) CTA: wave w does K steps 5w .. 5w + 4 of the 4 tiles,
    the 8 partials are summed in wave order through LDS, wave 0 runs the epilogue."""
    w, l, sm = c["w"], c["l"], c["sm"]
    tl = l % 16
    # the shared pseudo-expert's picks are NP + 16 k + 0 .. n - 1 by construction (moe_union), so computed here, not
    # read from the union's LDS list (a served 4-request draft layer once read stale 0x7FFFFFFF slots there -> a
    # fault; the writer of that LDS state is not found)
    rows_ = c["NP"] // c["topk"]
    n = fx.min(I32(rows_) - MAXTOK * k, I32(MAXTOK))
    pk = c["NP"] + MAXTOK * k + (tl < n).select(tl, I32(0))
    row = prow(pk, c["NP"], c["topk"])
    xrow = c["x8"] + i64(row) * H
    srow = c["xs"] + i64(row) * (H // 32)
    ab = c["shplane"] + i64(g * UGU) * UNIT8
    acc = [fx.Vector.filled(8, 0.0, F32) for _ in range(4)]
    ks0 = w * 5
    # a runtime loop over the wave's 5 K steps (layer-loop code size), the next step's A / B issued first
    ra = [lda8(ab + (i64(ks0) * 4 + tile) * UNIT8, l) for tile in range(4)]
    rb = ldb_g(xrow, srow, ks0, l)
    for kk in range(5):
        nk = ks0 + fx.min(kk + 1, I32(4))
        na = [lda8(ab + (i64(nk) * 4 + tile) * UNIT8, l) for tile in range(4)]
        nb = ldb_g(xrow, srow, nk, l)
        acc = [wmma_fp8(avec8(ra[tile]), ra[tile][4], rb[0], rb[1], acc[tile]) for tile in range(4)]
        ra = na
        rb = nb
    # partials [w][tile][lane][8] as 2 x 16 B; wave 0 sums them in wave order (a runtime loop over the waves)
    hx.bar()   # the previous unit's sum (wave 0) has read the partials
    for tile in range_constexpr(4):
        ow = sm + O_RED8 + ((w * 4 + tile) * 32 + l) * 32
        hx.lstore(ow, fx.Vector.from_elements([acc[tile][i] for i in range(4)], F32), align=16)
        hx.lstore(ow + 16, fx.Vector.from_elements([acc[tile][i] for i in range(4, 8)], F32), align=16)
    hx.bar()
    tot = [fx.Vector.filled(8, 0.0, F32) for _ in range(4)]
    for ww in range(8):
        for tile in range_constexpr(4):
            orr = sm + O_RED8 + ((ww * 4 + tile) * 32 + l) * 32
            lo = hx.lload(orr, F32, 4, align=16)
            hi = hx.lload(orr + 16, F32, 4, align=16)
            tot[tile] = fx.Vector.from_elements([tot[tile][i] + lo[i] for i in range(4)] + [tot[tile][i + 4] + hi[i] for i in range(4)], F32)
    return tot, (w == 0).select(n, I32(0))


def ug_ent_max(NP):
    """Upper bound of the routed union's entries of a step with NP picks: an expert with n picks is ceil(n / MAXTOK) entries (udir_layers). At most NP (one entry a pick) and at most
    NE + NP // MAXTOK (every expert used once, one more entry for each further MAXTOK picks: the exact bound NE + (NP - NE) // MAXTOK, rounded up). With NE = 384 experts:
    NP while NP <= 384 (TR 64), 420 at TR 96. Sizes everything indexed by the union entry ui: mid8 / midc, the LL flag words, the shared MID slots."""
    return min(NP, NE + NP // MAXTOK)


NENT_MAX = ug_ent_max(SERVE_MAX_ROWS * TOPK)   # routed union entries of the serve config's widest step
NCH_MAX = max(WIDE_NCH, -(-SERVE_MAX_ROWS // MAXTOK))   # shared MID chunks of that step
# mid8 holds two layouts that must not overlap: the routed udir entries as LL rows (entry ui: MAXTOK token rows of NUG x 72 B blocks, mid_row) from byte 0, and the shared expert's MID slots in the
# 640 B-row layout (slot SHS0 + k: MAXTOK rows of MROW B, codes in midc) from slot SHS0 = past the last routed entry. SHS0 = NE - WIDE_NCH (the c1 value) while the routed entries end below it.
SHS0 = max(NE - WIDE_NCH, -(-(NENT_MAX * NUG * 72) // MROW))
MID_SLOTS = SHS0 + NCH_MAX                  # slots of MAXTOK rows mid8 / midc hold
MID8_BYTES = MID_SLOTS * MAXTOK * MROW
MIDC_BYTES = MID_SLOTS * MAXTOK * CROW


def capacity_violations(TR, topk=None):
    """The capacity / slot claims of the MoE block at a TR-row step, as a list of violations (cta_map.check asserts it empty): picks fit NPCAP; the routed entries stay below the shared MID slots
    (SHS0 = NE - WIDE_NCH) when the shared chunks sit there (sh_early), else the routed entries plus the shared chunks fit the MID slots mid8 holds; the LL flags (routed ui * NUG + g, then the shared
    units from shflag0) fit shact(TR) bytes."""
    bad = []
    NP = TR * (topk or TOPK)
    NCH = (TR + MAXTOK - 1) // MAXTOK
    E = ug_ent_max(NP)
    if NP > NPCAP:
        bad.append("picks %d > NPCAP %d" % (NP, NPCAP))
    if NCH > NCH_MAX:
        bad.append("shared chunks %d > NCH_MAX %d" % (NCH, NCH_MAX))
    if not sh_early(NCH):
        bad.append("shared MID slots after the routed entries (ui = nuni - NCH + k) are 640 B-row slot numbers inside the routed LL area: only the early shared UG (SHS0 + k) is laid out")
    elif E * NUG * 72 > SHS0 * MROW:
        bad.append("routed union entries %d (%d B of LL rows) overrun the shared MID slots from SHS0 %d" % (E, E * MAXTOK * NUG * 72, SHS0))
    if (shflag0(NP) + NCH * NUG) * 8 > shact(TR):
        bad.append("LL flags %d B > shact %d" % ((shflag0(NP) + NCH * NUG) * 8, shact(TR)))
    return bad


def shflag0(NP):
    """First flag slot of the shared units: the routed flags take the slots ui * NUG + g of up to ug_ent_max(NP) entries, rounded up to 1024 (c1 / TR 6: 1024, unchanged; the former
    fixed 1024 let routed entries 57.. of a wider step share slots with the shared units' flags: a set flag of one answered the wait of the other)."""
    return max(1024, -(-(ug_ent_max(NP) * NUG) // 1024) * 1024)
SHE_CTAS = 6   # CTAs a shared UG unit in the front's idle window (K split: one CTA's 348 KB unit is too slow)



@ASTRewriter.transform
def ug_shared_fin(c, su):
    """The shared UG unit su's epilogue (wave 0): the SHE_CTAS K-slice partials (partials in c["out"])
    summed, silu * up -> MXFP8 MID slot SHS0 + chunk."""
    w, l = c["w"], c["l"]
    k = su // NUG
    g = su % NUG
    n = fx.min(I32(c["NP"] // c["topk"]) - MAXTOK * k, I32(MAXTOK))
    tot = [fx.Vector.filled(8, 0.0, F32) for _ in range(4)]
    for h in range_constexpr(SHE_CTAS):
        for tile in range_constexpr(4):
            po = c["out"] + i64(c["NP"] * H * 2) + i64(((((su * SHE_CTAS + h) * 4) + tile) * 32 + l) * 32)
            lo = hx.gload(po, F32, 4)
            hi = hx.gload(po + i64(16), F32, 4)
            tot[tile] = fx.Vector.from_elements([tot[tile][i] + lo[i] for i in range(4)] + [tot[tile][i + 4] + hi[i] for i in range(4)], F32)
    ug_epilogue(c, I32(SHS0) + k, g, (w == 0).select(n, I32(0)), tot)


@ASTRewriter.transform
def ug_body(c, pk, wb, sb, ks0=None, nst=None):
    """One UG work unit (32 MID cols: 4 tiles x 40 K steps) of the expert, its first tile's weights / scales at wb / sb,
    for the tokens of pick list pk (lane tl's pick); returns the 4 tiles' accumulators."""
    l = c["l"]
    lo = lane_offs(l, True)
    row = prow(pk, c["NP"], c["topk"])
    xrow = c["x8"] + i64(row) * H
    srow = c["xs"] + i64(row) * (H // 32)
    KB = DUG // 4
    nsteps = I32(40)
    if fx.const_expr(ks0 is not None):   # K steps ks0 .. ks0 + nst - 1 only: every base shifted by ks0
        wb = wb + i64(ks0) * 1024
        sb = sb + i64(ks0) * 128
        xrow = xrow + i64(ks0 * 128)
        srow = srow + i64(ks0 * 4)
        nsteps = nst
    ra, rb = ug_ring_init(wb, sb, lo, xrow, srow, l, KB)
    # rolled over the 40 K steps in blocks of KB, fixed ring slots (slot kk*4+tile / kk refilled with K step
    # ks + KB right after K step ks used it): ~1/10 of the unrolled code, and no ring shifting through
    # loop-carried registers (that made the compiler wait for every load at the loop top)
    acc = [fx.Vector.filled(8, 0.0, F32) for _ in range(4)]
    for j in range(nsteps // KB - 1):
        for kk in range_constexpr(KB):
            ks = j * KB + kk
            bq = rb[kk]
            acc = [wmma_fp4(avec(ra[kk * 4 + tile]), ra[kk * 4 + tile][2], bq[0], bq[1], acc[tile]) for tile in range(4)]
            if kk % 2 == 1:   # slots kk - 1, kk: K steps ks + KB - 1, ks + KB
                ra = ug_refill2(ra, wb, sb, lo, ks + KB, kk, KB)
                rb = rb[:kk - 1] + [ldb_g(xrow, srow, ks + KB - 1, l), ldb_g(xrow, srow, ks + KB, l)] + rb[kk + 1:]
            sched_barrier()
    for kk in range_constexpr(KB):
        bq = rb[kk]
        acc = [wmma_fp4(avec(ra[kk * 4 + tile]), ra[kk * 4 + tile][2], bq[0], bq[1], acc[tile]) for tile in range(4)]
    return acc


def dn_nuni(c, nuni):
    """Union entries in the routed down ranges (the shared pseudo-experts, last, go to moe_dn_shared)."""
    return nuni - (c["NP"] // c["topk"] + MAXTOK - 1) // MAXTOK


@ASTRewriter.transform
def moe_dn_stage(c):
    """Stage the MID (fp8 + codes) of this CTA's down experts (<= 3) in LDS: every load issued first (branch-free; the
    rows past an expert's pick count are zeroed by a mask)."""
    t, b, sm = c["t"], c["b"], c["sm"]
    nuni = ufl(hx.lload(sm + O_NUNI, I32))
    Ud = dn_nuni(c, nuni) * NDN
    d0 = ufl((b * Ud) // CTAS)
    x0 = d0 // NDN
    NCH = MAXTOK * KMID // 16   # 640 16-byte chunks a slot
    pend = []
    for sl in range_constexpr(MSLOT):
        ui = fx.min(x0 + sl, nuni - 1)
        e = hx.lload(sm + O_UNI + ui * 4, I32)
        n = fx.min(hx.lload(sm + O_CNT + e * 4, I32), I32(MAXTOK))
        for k in range_constexpr((NCH + 255) // 256):
            i = fx.min(t + 256 * k, I32(NCH - 1))
            tok = i // (KMID // 16)
            cc = i % (KMID // 16)
            v = hx.gload(c["mid8"] + (i64(ui) * MAXTOK + i64(tok)) * MROW + i64(cc * 16), I32, 4)
            m = (tok < n).select(I32(-1), I32(0))
            pend.append((sm + O_MQ + (sl * MAXTOK + tok) * KMID + cc * 16, v, m))
        tok = fx.min(t, I32(MAXTOK * DNU - 1)) // DNU
        cc = fx.min(t, I32(MAXTOK * DNU - 1)) % DNU
        cv = hx.gload(c["midc"] + (i64(ui) * MAXTOK + i64(tok)) * CROW + i64(cc * 4), I32)
        pend.append((sm + O_MQS + ((sl * MAXTOK + tok) * DNU + cc) * 4, cv, (tok < n)))
    for (dst, v, m) in pend:
        if fx.const_expr(isinstance(v, fx.Vector)):
            hx.lstore(dst, fx.Vector.from_elements([v[j] & m for j in range(4)], I32), align=16)
        else:
            hx.lstore(dst, m.select(v, I32(0x01010101)))
    hx.bar()


@ASTRewriter.transform
def moe_dn(c):
    """This wave's down tiles: a contiguous eighth [wt0, wt1) of the CTA's range (<= 2 experts), split at its (<= 1)
    expert boundary into segments. B (the MID of the segment's expert, 5 K steps) is held in registers: re-reading it
    from LDS for every tile made the down LDS-bandwidth bound; one B set a segment (85 VGPRs, not 2 + a
    16-dword select a K step), so more down tiles can be in flight (the down is in-flight bound). Per
    (row, pick) partials to out."""
    w, l, b, sm = c["w"], c["l"], c["b"], c["sm"]
    tl = l % 16
    lo = lane_offs(l, False)
    nuni = ufl(hx.lload(sm + O_NUNI, I32))
    Ud = dn_nuni(c, nuni) * NDN
    d0 = ufl((b * Ud) // CTAS)
    d1 = ufl(((b + 1) * Ud) // CTAS)
    x0 = d0 // NDN
    wt0 = d0 + (w * (d1 - d0)) // 8
    wt1 = d0 + ((w + 1) * (d1 - d0)) // 8
    last = fx.max(wt1 - 1, wt0)
    uiA = fx.min(wt0, d1 - 1) // NDN
    uiB = fx.min(last, d1 - 1) // NDN

    def bset(ui):
        sl = ui - x0
        mrow = sm + O_MQ + (sl * MAXTOK + tl) * KMID
        return [(ldb_l(mrow, ks, l), hx.lload(sm + O_MQS + ((sl * MAXTOK + tl) * DNU + ks) * 4, I32)) for ks in range(DNU)]

    def loads(inf):
        tile, ui, tt, e = inf
        ex = i64(pslot(e, sm))
        wb = c["w2"] + ex * W2_E + i64(tt) * W2_TS
        sb = c["s2"] + ex * S2_E + i64(tt // 2) * W2_KC + i64(tt % 2) * 64
        return [lda(wb + i64(ks * 1024), sb + i64(ks * 128), lo) for ks in range(DNU)]

    PD = DN_PD
    bnd = (uiA + 1) * NDN
    nseg = (uiB != uiA).select(I32(2), I32(1))
    for s in range(nseg):
        ts = (s == 0).select(wt0, fx.max(bnd, wt0))
        te = (s == 0).select(fx.min(wt1, bnd), wt1)
        B = bset((s == 0).select(uiA, uiB))

        def stinfo(j):
            tile = ts + j
            tc = fx.min(fx.min(tile, fx.max(te - 1, ts)), d1 - 1)
            ui = tc // NDN
            tt = tc % NDN
            e = hx.lload(sm + O_UNI + ui * 4, I32)
            return tile, ui, tt, e

        infos = []
        ops = []
        for k in range_constexpr(PD):
            infos.append(stinfo(I32(k)))
            ops.append(loads(infos[k]))
            sched_barrier()
        # PD fixed register slots (loop unrolled by PD): slot k computes tile j*PD + k, then is refilled with
        # tile (j+1)*PD + k -- no ring shift through loop-carried registers (that waited for the next tile too)
        for j in range((te - ts + PD - 1) // PD):
            for k in range_constexpr(PD):
                tile, ui, tt, e = infos[k]
                n = fx.min(hx.lload(sm + O_CNT + e * 4, I32), I32(MAXTOK))
                acc = fx.Vector.filled(8, 0.0, F32)
                for ks in range_constexpr(DNU):
                    bv, sb = B[ks]
                    aq = ops[k][ks]
                    acc = wmma_fp4(avec(aq), aq[2], bv, sb, acc)
                ni = stinfo(j * PD + k + PD)
                infos = infos[:k] + [ni] + infos[k + 1:]
                ops = ops[:k] + [loads(ni)] + ops[k + 1:]
                sched_barrier()
                if (tile < te) & (tl < n):
                    pk = hx.lload(sm + O_LST + (e * MAXTOK + tl) * 4, I32)
                    wt = hx.lload(sm + O_WTS + pk * 4, F32)
                    # routed partials as bf16 [NP][H] (half the stores: a hot expert's 16-pick tiles were store-bound)
                    op = c["out"] + (i64(pk) * H + i64(tt * 16 + (l // 16) * 8)) * 2
                    ov = [(acc[jj] * wt).to(fx.BFloat16) for jj in range(8)]
                    _stx(op, fx.Vector.from_elements(ov, fx.BFloat16))



@ASTRewriter.transform
def moe_dn_shared(c):
    """The FP8 shared expert's down: its NCH * 320 tiles split evenly over the CTAs (all of them, or the dedicated ones:
    c["dn8_bi"] / c["dn8_nct"]), one tile a wave (<= 8 a CTA); B (MID) straight from the global scratch (written before
    the UG -> DN handoff, or counted done among the dedicated CTAs)."""
    t, b, w, l, sm = c["t"], c["b"], c["w"], c["l"], c["sm"]
    tl = l % 16
    NP = c["NP"]
    NCH = (NP // c["topk"] + MAXTOK - 1) // MAXTOK
    Us = NCH * NDN
    hx.get(c["ugflag"] + i64(shflag0(NP) + fx.min(l, I32(NCH * NUG - 1))) * 8, c["ugtag"], 7)   # the shared MID flags (ug_shared_fin on CTAs < NSHU)
    nuni = ufl(hx.lload(sm + O_NUNI, I32))
    bi = c.get("dn8_bi", b)
    nct = c.get("dn8_nct", CTAS)
    d0 = (bi * Us) // nct
    d1 = ((bi + 1) * Us) // nct
    for it in range(fx.max((d1 - d0 - w + 7) // 8, I32(0))):
        tile = d0 + w + it * 8
        k = tile // NDN
        tt = tile % NDN
        ui = (I32(SHS0) + k) if sh_early(NCH) else nuni - NCH + k
        n = fx.min(I32(c["NP"] // c["topk"]) - MAXTOK * k, I32(MAXTOK))   # (as ug_shared8: not the LDS count)
        mrow = c["mid8"] + (i64(ui) * MAXTOK + i64(tl)) * MROW
        crow = c["midc"] + (i64(ui) * MAXTOK + i64(tl)) * CROW
        base = c["shplane"] + (i64(NUG * UGU) + i64(tt) * DNU) * UNIT8
        acc = fx.Vector.filled(8, 0.0, F32)
        ra = lda8(base, l)
        rb = ldb_g(mrow, crow, 0, l)
        for ks in range(DNU):   # a runtime loop (layer-loop code size), the next K step issued first
            nk = fx.min(ks + 1, I32(DNU - 1))
            na = lda8(base + i64(nk) * UNIT8, l)
            nb = ldb_g(mrow, crow, nk, l)
            acc = wmma_fp8(avec8(ra), ra[4], rb[0], rb[1], acc)
            ra = na
            rb = nb
        if tl < n:
            pk = NP + MAXTOK * k + tl
            op = c["out"] + (i64(pk) * H + i64(tt * 16 + (l // 16) * 8)) * 4
            _stx(op, fx.Vector.from_elements([acc[jj] for jj in range(4)], F32))
            _stx(op + i64(16), fx.Vector.from_elements([acc[jj] for jj in range(4, 8)], F32))
        hx.wait_storecnt0()   # this tile counted in its 128-col block (8 shared tiles a block, NCH chunks)
        if fx.const_expr("dnf" in c):   # the shared tile's LL flag: (block tt // 8, chunk k, tile tt % 8)
            if l == 0:
                hx.put(c["dnf"] + i64((tt // 8) * c["dnstr"] + c["dnmaxu"] + k * 8 + tt % 8) * 8, I32(0), c["dntag"])
        else:
            if l == 0:
                hx.atomic_add(c["dnblk"] + i64(tt // 8) * 4, 1)




def _rv_wmax(v):   # (the router's wave max: front imports moe, so a call-time import)
    from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels.front import _wmax
    return _wmax(v)


# ==============================================================================================================
# (merged from moe_v3.py)
# (fx-v3) The FFN / MoE block as TileRT's mega_afm organizes it (design 7: F0 / H / I / G / G' / J), TP4, c1.
# 
# Routed CTAs (240: b < 144 and b >= 160): i = b (< 144) or b - 16, row r = i // 40, slice s = i % 40 (rows >= TR idle).
#   F0   this row's x only: the 160 owners' flags, x1 row r + its 160 square-sum partials -> rstd -> MXFP8 in LDS (1 row)
#   top  wave 0: row r's 384 LL scores + bias -> its 6 picks (ids: the top-k or the fixed route table) + weights -> LDS
#   UG   row r's 108 groups (pick k, 32-col group g): CTA s groups [108 s / 40, 108 (s + 1) / 40), wave w the tile w % 4 of
#        group w // 4 (+ 2 a round), full K; the 4 tiles meet in LDS, SwiGLU + MXFP8 -> MID slot r * 6 + k, one LL flag
#   DN   hidden cols [128 s, 128 s + 128): wave k < 6 the row's pick k (8 tiles x 5 K steps, its first two tiles issued
#        before the wait for the pick's 18 group flags), wave 6 the shared expert (FP8) of row r (its 18 flags); x the
#        route weight, the 7 partials summed in fixed order in LDS -> 128 bf16
#   J    the 128-col partial pushed as tagged 16-byte words {w0, tag, w1, tag} to the TP ranks' receive regions [r][s]
# Shared CTAs 144..159: x8 of all TR rows (x8_self), the FP8 shared UG's 72 16-row tiles evenly (CTA j: tiles
#   [72 j / 16, 72 (j + 1) / 16), 4 or 5), K over the 8 waves, SwiGLU -> bf16 LL words of the rows' act (c["shact"]);
#   the down's shared wave quantizes the row (ug_epilogue's MXFP8, bit-identical).
# Owners b < 160 (recv_owner): their 32 cols of every row: the 4 ranks' words summed in rank order 0..3 -> y2.

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa
# fmt: off


NRC, NSC, SC0 = 40, 16, 144        # routed CTAs a row, shared CTAs, the first shared CTA
NG = TOPK * NUG                    # 108 UG groups a row
CTAS_R = 240                       # routed CTAs
DRED = 254000                      # LDS: the down's 7 x 128 f32 partials, then 64 packed words
SHDL = 110000                      # LDS: this CTA's shared-expert down slice (8 tiles x 5 K steps x UNIT8 = 87040 B)
NSHD = 8 * DNU * UNIT8 // 16       # its 16-byte chunks
# (12-07: shaop / dnpd_wide / dnloop are build parameters: the callers' c carries shaop / dnpdw / dnl from WidthPlan) (c16 proto) shared UG: copy addresses not hoisted (TR > 16)
DNPD = 3   # routed down tiles in flight a wave (TR <= 12; c1 / c2 values)
# (dnpd_wide: c["dnpdw"]) (c16 proto: env) the same for TR >= 18 (3 = unchanged)


def dnpd(TR, wide):
    return DNPD if TR <= 12 else wide   # (the old note: 2 with the body's waves_per_eu 4, step.WAVES_PER_EU)
DNPRE = 2                          # (dnpre, gradient) K units of the last in-flight tile issued before the MID wait (DNU: all), the rest after it
KB = 8                             # UG K steps in flight a wave
SHT, SHT_MAX = 4 * NUG, -(-4 * NUG // NSC)          # the shared UG's 72 16-row tiles (8 gate + 8 up rows = 8 MID cols); tiles a shared CTA (4, 5)
SHACT = 16384                      # the rows' shared act LL words [TR][288] (bf16 pairs) past the MoE flags (mflag + SHACT)


def shact(TR):
    """(c16) Offset of the shared act words past the MoE LL flags of one parity: one 8 B word a (union entry, UG group), index ui * NUG + g (put at mflag + (ui * NUG + g) * 8), the routed
    entries up to ug_ent_max(NP) (NP = TR * 6), then the shared units' flags from shflag0(NP) (NCH * NUG of them, NCH = ceil(TR / MAXTOK)). SHACT (16384 B) while those hold, else the
    bytes rounded up to 4096. (Before: SHACT up to 24 rows and NP * NUG * 8 past it: entries past 113 overwrote the act words from TR 30, and the shared flags overlapped routed
    entries 57.. at every width past 9 rows.)"""
    NP = TR * 6
    need = (shflag0(NP) + ((TR + MAXTOK - 1) // MAXTOK) * NUG) * 8
    return SHACT if need <= SHACT else -(-need // 4096) * 4096
SHA_R, SHA_NB, SHA_SL = 4096, 8, 2304   # (shA) the shared UG's async A rings past c["sm"]: 8 waves x SHA_NB slots
assert SHA_R + 8 * SHA_NB * SHA_SL <= 160000
SHAL = 198000                      # LDS (down CTA): the row's shared MID row (fp8 [640], then codes [20] at SHAL + 640)
# Waves 0..2's rings must sit below O_WTS (the route weights: a ring over it overwrote them, TP8: O_WTS = 49264 is below the 3rd
# ring's end 2816 + 3 * 16384; TP4: 61936 is not). N1 rings fit there; the others go past the shared-down slice SHDL (the TP8 slice
# is 3 K units, the TP4 one 5: the TP8 SHDL ends at 162224), below SHAL.
UGT_N1 = min(3, (O_WTS - UGT_R1) // UGT_WB)
UGT_RX = (SHDL + 8 * DNU * UNIT8 + 1023) // 1024 * 1024
assert UGT_N1 == 3 or UGT_RX + (3 - UGT_N1) * UGT_WB <= SHAL, (UGT_N1, UGT_RX)
assert UGT_R1 + UGT_N1 * UGT_WB <= O_WTS and UGT_R1 >= O_LST


RPG = 240 // NRC                   # rows the 240 routed CTAs cover at once (6): CTA i is (row i // 40, slice i % 40)
DNP_STRIDE = 4096                  # (c2) LDS bytes between two passes' down partials (DRED: 7 x 512 + 256 B each) / 32 B of tag words


def dn_passes(TR):
    """Rows a routed CTA's down covers: pass p is row rslot_row + RPG * p (< TR); one pass up to RPG = 6 rows (c1)."""
    return -(-TR // RPG)


DNP_COMPACT_PASSES = 8             # (c16) past this many passes (TR > 48) the partials' scratch is two shared partial blocks and only each pass's packed row (256 B) is kept


# (dnloop: c["dnl"] / the build parameter) (c16 proto) the down's passes as a runtime loop: 1 = every pass, 2 = pairs (outer runtime loop, inner two unrolled); 3 = unrolled with the compact DRED layout (control); 0 = all unrolled, the old layout


def dn_loop_mode(TR, dnl):
    """(c16 proto) 0 = the passes unrolled (default; TR 6 / 12: one / two passes, always); else DNL for dn_passes(TR) > 2 (TR >= 18)."""
    return dnl if dn_passes(TR) > 2 else 0


def dn_compact(TR, dnl):
    return dn_passes(TR) > DNP_COMPACT_PASSES or dn_loop_mode(TR, dnl) != 0


def dred_bytes(TR, dnl):
    """(c16) LDS bytes of the down's partial / packed-row area: a block per pass (DNP_STRIDE) up to DNP_COMPACT_PASSES passes, else one scratch block
    (two 8 x 512 B partial blocks, pass p uses p % 2: the helper waves leave a pass's last barrier early, so the next pass must not
    write the block the reduction of this one still reads) + 256 B a pass for the packed rows push_row sends."""
    nps = dn_passes(TR)
    legacy = nps * DNP_STRIDE if not dn_compact(TR, dnl) else 2 * DNP_STRIDE + nps * 256
    if dnu_on(TR, TOPK):   # (c16) the union down's area (DNU_SHP .. DNU_SHT): the target's; no per-pass partial blocks. (cN dnusw) the same-code switch compiles the per-row dn_row in too (YF_DNUSW=0 runs it): the area holds the larger of the two
        return max(DNU_BYTES, legacy)
    return legacy


def _dpk_base(c, sm):
    """(c16, plain python) LDS address of the pass's packed row: the compact layout's `dpk`, else DRED + 7 * 512 added in the original order (sm + DRED_ + 7 * 512: another add order changed one commutative operand of the ELF at TR 48)."""
    if "dpk" in c:
        return sm + c["dpk"]
    return sm + c.get("dred", DRED) + 7 * 512


def dn_pass_c(c, p, TR=None):
    """The down / push dict of pass p: its row's partials at DRED + p * DNP_STRIDE and tag words at DFL + 32 p (pass 0: c itself).
    (c16) TR past DNP_COMPACT_PASSES passes: the partials at DRED + (p % 2) DNP_STRIDE, the packed row at DRED + 2 DNP_STRIDE + 256 p (`dpk`)."""
    if TR is not None and dn_compact(TR, c["dnl"]):
        return dict(c, dred=DRED + (p % 2) * DNP_STRIDE, dpk=DRED + 2 * DNP_STRIDE + 256 * p, dfl_off=32 * p)
    if p == 0:
        return c
    return dict(c, dred=DRED + p * DNP_STRIDE, dfl_off=32 * p)


def rslot(b):
    """(row, slice) of routed CTA b (b in 144..159: the shared CTAs, row 99)."""
    i = (b < SC0).select(b, b - NSC)
    return (b >= SC0) & (b < SC0 + NSC), i // NRC, i % NRC


@ASTRewriter.transform
def f0_row(c, r):
    """This CTA's LDS x8 (row 0) = MXFP8 of bf(x1[r] rstd nw) (x8_self's arithmetic, one row)."""
    t, w, l, sm = c["t"], c["w"], c["l"], c["sm"]
    X8LS_ = X8LS_FN(c.get("TR", 6))   # (c2) the codes / rstd past TR rows of x8 (c1: 250720)
    MR_ = MRW(c.get("TR", 6))         # (c2) part2's row stride (c1: 8)
    NV = [hx.gload(c["nw"] + i64(fx.min(t, I32(159)) * 32 + 8 * h) * 2, BF16, 8, align=16) for h in range(4)]
    hx.wait_flags(c["pflag"], 160, c["ptag"], w, l, 13, backoff=True)
    hx.bar()
    if w == 0:
        pv = [hx.gload(c["part2"] + i64(((l + 32 * k) * MR_ + r) * 32 + 25) * 4, F32) for k in range(5)]
        s = F32(0.0)
        for k in range_constexpr(5):
            s = s + pv[k]
        for o in range_constexpr(5):
            s = s + s.shuffle_xor(16 >> o, 32)
        if l == 0:
            hx.lstore(sm + X8LS_ + 1024, rsq(s * F32(1.0 / H) + F32(c["norm_eps"])))
    hx.bar()
    if t < 160:
        rs = hx.lload(sm + X8LS_ + 1024, F32)
        xv = [hx.gload(c["x1g"] + i64(r * H + t * 32 + 8 * h) * 2, BF16, 8, align=16) for h in range(4)]
        vals = [bf((xv[h][e].to(F32) * rs) * NV[h][e].to(F32)).to(F32) for h in range(4) for e in range(8)]
        am = F32(0.0)
        for e in range_constexpr(32):
            am = fx.max(am, abs(vals[e]))
        code = e8m0_of(am)
        words = q8words(vals, inv_pow2(code))
        hx.lstore(sm + X8LO + t * 32, fx.Vector.from_elements(words[:4], I32), align=16)
        hx.lstore(sm + X8LO + t * 32 + 16, fx.Vector.from_elements(words[4:], I32), align=16)
        hx.lstore(sm + X8LS_ + t, code.to(fx.Int8))
    hx.bar()


@ASTRewriter.transform
def shdn_prefetch(c, s):
    """(TileRT H: waves 1..6 during the top-k) the shared expert's down slice of cols [128 s, + 128) (one contiguous
    87 KB span of the plane) -> LDS SHDL; every load issued, then the stores."""
    t, sm = c["t"], c["sm"]
    src = c["shplane"] + (i64(NUG * UGU) + i64(s * 8 * DNU)) * UNIT8
    NIT = (NSHD + 255) // 256
    for k in range_constexpr(NIT):   # (S2 oa2) async copies, waited in ug_union (round 0, before its epilogue barrier)
        if t + 256 * k < NSHD:
            hx.async_to_lds_b128(src + i64(t + 256 * k) * 16, sm + SHDL + (t + 256 * k) * 16, 1)


def lda8_l(u, l):
    """lda8 from an LDS unit at byte offset u."""
    p = u + l * 64
    return (hx.lload(p, I32, 4, align=16), hx.lload(p + 16, I32, 4, align=16), hx.lload(p + 32, I32, 4, align=16),
            hx.lload(p + 48, I32, 4, align=16), hx.lload(u + 2048 + l * 4, I32))


def pick_id(c, k):
    """Row r's pick k: the top-k's (LDS slot k) or the fixed route table's."""
    if fx.const_expr(c["ids_lds"]):
        return hx.lload(c["sm"] + O_PID + (c["row"] * c.get("ktop", TOPK) + k) * 4, I32)
    return hx.gload(c["ids"] + i64(c["row"] * c.get("ktop", TOPK) + k) * 4, I32)



@ASTRewriter.transform
def dn_row(c, s):
    """Row r's down of hidden cols [128 s, + 128): wave k < 6 pick k, wave 6 the shared expert; the 7 partials summed
    in order in LDS -> 64 packed bf16 words at DRED + 7 * 512. c["h16"] (the 16-wave CTA: every wave 0..15 here, the
    helpers woken by the caller): wave w and helper w + 8 the same pick / shared expert, tiles 0..3 / 4..7 (4 a wave,
    DNPD_ in flight: the pick's chain past its MID row half as long); the main wave polls the MID row / shared act into
    LDS as before and tags it, its helper waits the LDS tag (no second poller on the memory system). Every tile's WMMA
    chain, partial and slot as before (bit for bit)."""
    t, w, l, sm, r = c["t"], c["w"], c["l"], c["sm"], c["row"]
    DRED_ = c.get("dred", DRED)   # (c2) this pass's partials / packed row (a CTA runs TR / 6 rows in turn: dn_pass)
    DFL_ = DFL + c.get("dfl_off", 0)   # its LDS tag words
    KT = c.get("ktop", TOPK)   # (draft: top-3; wave KT = the shared expert)
    tl = l % 16
    H16 = "h16" in c
    NT = 8 - 4 * int(H16)   # tiles a wave
    wr = w                  # the wave's role (pick wr / the shared expert) and its first tile
    j0 = 0
    if fx.const_expr(H16):
        wr = w % 8
        j0 = (w // 8) * 4
    if fx.const_expr(H16):
        ws = hx.wave_s()
    if wr < KT:
        lo = lane_offs(l, False)
        p = r * KT + wr
        e = pick_id(c, wr)
        wt = hx.lload(sm + O_WTS + p * 4, F32)
        # (union UG) the pick's union entry ui (O_UNI[ui] == e) and its token slot pos (O_LST[e][pos] == p)
        if fx.const_expr("udir" in c):
            ui, pos = uni_pos(c, e, p)
            if fx.const_expr(hx.DIAG and hx.WIDE_STEP):
                _g1, _g2 = union_fp(dict(c, l=hx.opaque_v(fx.thread_idx.x) % 32))
                hx.diag_word(14336, _g1)   # (wide steps) the consumer's (dn_row wave 0) union fingerprints
                hx.diag_word(15360, _g2)
        else:
            nun = hx.lload(sm + O_NUNI, I32)
            ua = ((hx.lload(sm + O_UNI + l * 4, I32) == e) & (l < nun)).select(l, I32(-1))
            ub = ((hx.lload(sm + O_UNI + fx.min(l + 32, I32(NEX - 1)) * 4, I32) == e) & (l + 32 < nun)).select(l + 32, I32(-1))
            uh = fx.max(ua, ub)
            for cu_ in range_constexpr(2, (c["NP"] + NOV + 3 + 31) // 32):   # (c4) a union of more than 64 entries (TR > 16: NP 108..): one more lane chunk each
                uh = fx.max(uh, ((hx.lload(sm + O_UNI + fx.min(l + 32 * cu_, I32(NEX - 1)) * 4, I32) == e) & (l + 32 * cu_ < nun)).select(l + 32 * cu_, I32(-1)))
            ui = ufl(_rv_wmax(uh))
            ne_ = hx.lload(sm + O_CNT + e * 4, I32)
            pa = ((hx.lload(sm + O_LST + (e * MAXTOK + l % 16) * 4, I32) == p) & (l % 16 < ne_)).select(l % 16, I32(-1))
            pos = ufl(_rv_wmax(pa))

        DNPD_ = dnpd(c["NP"] // c["topk"], c["dnpdw"])   # (c16) tiles in flight: 3 up to TR 12, YF_DNPD (default 3) past it
        def tile_loads(j, k0=0, k1=DNU):
            tt = s * 8 + j0 + j
            wb = c["w2"] + i64(e) * W2_E + i64(tt) * W2_TS
            sb = c["s2"] + i64(e) * S2_E + i64(tt // 2) * W2_KC + i64(tt % 2) * 64
            return [lda(wb + i64(ks * 1024), sb + i64(ks * 128), lo) for ks in range(k0, k1)]

        ops = [tile_loads(j) for j in range(DNPD_ - 1)] + [tile_loads(DNPD_ - 1, 0, DNPRE)]   # (dnpre) the last tile part
        if fx.const_expr("udir" in c):   # the pick's MID row from its LL words -> this wave's LDS row
            pal = sm + PAL + wr * PALW
            if fx.const_expr(H16):   # (the pick's main wave polls it, its helper waits the row's LDS tag)
                if ws < 8:
                    if fx.const_expr("mcnt" in c):   # (cN midcnt) lane 0 of the pick wave waits the entry's arrival counter (one load a round a wave, not 18 lanes x 9 words)
                        _mcnt_wait(c, ui)
                    mid_ll(c, mid_row(c, ui, pos), l, pal, (ui | (pos << 9) | (wr << 16) | (r << 19)) if hx.WIDE_STEP else None)
                    lds_tag_put(sm + DFL_ + wr * 4, c["mtag"], l)
                else:
                    lds_tag_wait(sm + DFL_ + wr * 4, c["mtag"], 1)
            else:
                if fx.const_expr("mcnt" in c):
                    _mcnt_wait(c, ui)
                mid_ll(c, mid_row(c, ui, pos), l, pal, (ui | (pos << 9) | (wr << 16) | (r << 19)) if hx.WIDE_STEP else None)
            B = [(ldb_l(pal, ks, l), hx.lload(pal + MROW + ks * 4, I32)) for ks in range(DNU)]
        else:
            hx.get(c["mflag"] + i64(ui * NUG + fx.min(l, I32(NUG - 1))) * 8, c["mtag"], 7)
            mrow = c["mid8"] + i64(ui * MAXTOK + pos) * MROW
            crow = c["midc"] + i64(ui * MAXTOK + pos) * CROW
            B = [ldb_g(mrow, crow, ks, l) for ks in range(DNU)]
        if fx.const_expr(DNPRE < DNU):   # (dnpre) the last in-flight tile's other K units, after the MID wait
            ops = ops[:DNPD_ - 1] + [ops[DNPD_ - 1] + tile_loads(DNPD_ - 1, DNPRE, DNU)]
        sched_barrier()
        for j in range_constexpr(NT):
            aq = ops[j % DNPD_]
            acc = fx.Vector.filled(8, 0.0, F32)
            for ks in range_constexpr(DNU):
                acc = wmma_fp4(avec(aq[ks]), aq[ks][2], B[ks][0], B[ks][1], acc)
            if fx.const_expr(j + DNPD_ < NT):
                ops = ops[:j % DNPD_] + [tile_loads(j + DNPD_)] + ops[j % DNPD_ + 1:]
            sched_barrier()
            if tl == 0:   # token 0: cols j * 16 + (l // 16) * 8 + jj, the pick's weighted bf16 partial
                hx.lstore(sm + DRED_ + (wr * 128 + (j0 + j) * 16 + (l // 16) * 8) * 4,
                          fx.Vector.from_elements([(acc[jj] * wt).to(BF16).to(F32) for jj in range(8)], F32), align=16)
    if wr == KT:   # the shared expert (FP8) of row r: its MXFP8 MID row made here from the shared act (sh_act_q8)
        if fx.const_expr(H16):
            if ws < 8:
                if fx.const_expr("shcnt" in c):   # (cN shcnt) lane 0 waits the token group's shared-act counter
                    _shcnt_wait(c, r // 16)
                sh_act_q8(c, r, l, sm)
                lds_tag_put(sm + DFL_ + KT * 4, c["mtag"], l)
            else:
                lds_tag_wait(sm + DFL_ + KT * 4, c["mtag"], 2)
        else:
            if fx.const_expr("shcnt" in c):
                _shcnt_wait(c, r // 16)
            sh_act_q8(c, r, l, sm)
        B = [(ldb_l(sm + SHAL, ks, l), hx.lload(sm + SHAL + MROW + ks * 4, I32)) for ks in range(DNU)]
        for j in range(NT):
            ra = [lda8_l(sm + SHDL + ((j0 + j) * DNU + ks) * UNIT8, l) for ks in range(DNU)]
            acc = fx.Vector.filled(8, 0.0, F32)
            for ks in range_constexpr(DNU):
                acc = wmma_fp8(avec8(ra[ks]), ra[ks][4], B[ks][0], B[ks][1], acc)
            if tl == 0:
                hx.lstore(sm + DRED_ + (KT * 128 + (j0 + j) * 16 + (l // 16) * 8) * 4,
                          fx.Vector.from_elements([acc[jj] for jj in range(8)], F32), align=16)
    if fx.const_expr(H16):
        hx.bar_all()
    else:
        hx.bar()
    if t < 64:   # 2 cols a thread: the 6 picks in order, then the shared row -> bf16 pair
        lo2 = [hx.lload(sm + DRED_ + (k * 128 + 2 * t) * 4, F32, 2) for k in range(KT + 1)]
        a0 = lo2[0][0]
        a1 = lo2[0][1]
        for k in range_constexpr(1, KT + 1):
            a0 = a0 + lo2[k][0]
            a1 = a1 + lo2[k][1]
        wd = a0.to(BF16).bitcast(fx.Int16).to(I32) & 0xFFFF | (a1.to(BF16).bitcast(fx.Int16).to(I32) << 16)
        hx.lstore(_dpk_base(c, sm) + t * 4, wd)
    if fx.const_expr(H16):
        if ws < 8:   # (the helpers are done: back to their park)
            hx.bar()
    else:
        hx.bar()


RDIAG = WP.PROC.rdiag   # (width plan: YF_RDIAG) (c16 diag) push_row send records / recv_owner timeout records into c['dbg'] (a scratch tail); off in every normal build


@ASTRewriter.transform
def _rx16_if(need, gp, a, b_, c_, d):
    """(payload0, tag0, payload1, tag1) of the slot at gp: re-read (two system-scope loads) only where `need` (its words have not arrived), else the values as they are."""
    if need:
        a, b_ = hx.peek(gp)
        c_, d = hx.peek(gp + i64(8))
    return a, b_, c_, d


def _rx16(gp):
    """One 16 B recv slot as two system-scope 8-byte LL loads (hx.peek): [payload0, tag0, payload1, tag1] -- the reader of push_row's two self-tagged words."""
    p0, g0 = hx.peek(gp)
    p1, g1 = hx.peek(gp + i64(8))
    return [p0, g0, p1, g1]


@ASTRewriter.transform
def push_row(c, s, region, tag):
    """The row's 128-col partial (64 words) as 32 tagged 16-byte words to the TP ranks' region [r][s] (own rank too)."""
    t, sm, r, rank = c["t"], c["sm"], c["row"], c["rank"]
    act = t < 32
    if act:
        w0 = hx.lload(_dpk_base(c, sm) + (2 * t) * 4, I32)
        w1 = hx.lload(_dpk_base(c, sm) + (2 * t + 1) * 4, I32)
        slot = (r * NRC + s) * 32 + t
        if fx.const_expr(c["NP"] // c["topk"] > 8):   # wide steps: two self-tagged 8-byte LL words (the protocol of every other LL word of the step), not one 16 B non-temporal store -- (borrow b128-X) sent as ONE b128 SCOPE_SYS store (hx.put2_b128 = xstore16's form: system scope, as hx.LL_SCOPE), recv_owner's 8-byte system-scope peeks unchanged
            for o in range_constexpr(D.TP):
                hx.put2_b128(c["recv"][o] + (i64((region * D.TP) * TPTG()) + i64(rank * TPTG()) + i64(slot)) * 16, w0, w1, tag)
        else:   # the c1 / TP8 widths (TR <= 8): the head's one 16 B non-temporal store
            v = fx.Vector.from_elements([w0, I32(tag), w1, I32(tag)], I32)
            for o in range_constexpr(D.TP):   # (cN rxsys) SCOPE_SYS, not nt: a non-SYS store into a peer's buffer is not coherent across GPUs
                hx.gstore_b128_sys(c["recv"][o] + (i64((region * D.TP) * TPTG()) + i64(rank * TPTG()) + i64(slot)) * 16, v)
        if fx.const_expr(RDIAG and "dbg" in c):   # (c16 diag) the sender's record [rank][row][slice] = tag
            if t == 0:
                hx.gstore(c["dbg"] + i64(((rank * 128 + r) * 40 + s) * 4), I32(tag))


RFLAG_HINT_TICKS = 2000000   # (cN rfhint) 20 ms at 100 MHz: the arrival flags' wait, a hint (past it the items' own tag waits)
RF_SLOT = lambda s_: TPTG() - 64 + s_   # (cN rflag) the arrival flag of slice s_ in a source rank's block of a TP receive region: the 64 slots at the block's end (the data slots end at T_MAX x NRC x 32 << TPTG)


@ASTRewriter.transform
def push_done(c, s, region, tag):
    """(cN rflag) Called once by a routed CTA after ALL its push_row passes. Wave 0 (the pushers) waits its stores' acknowledgement (s_wait_storecnt 0: every word it sent to the 4 ranks is visible), then lane 0 adds this CTA's
    arrival to the slice's local counter (8 B word, hi = step epoch + 1: umax wipes a stale count first, then +1; the old value tells the arrival order); the 6th arrival (old count 5: the slice's 6 CTAs x all their
    rows are in) sends ONE LL flag word (payload 0, the layer's tag) to every rank's [region][source rank] block at slot RF_SLOT(s). Local atomics only; the cross-rank traffic stays system-scope 8 B stores as in push_row."""
    t, rank = c["t"], c["rank"]
    if t < 32:
        hx.wait_storecnt0()
        if t == 0:
            a = c["rcnt"] + i64(s) * 8
            hi = (fx.Int64(c["mep"]) & fx.Int64(0xFFFFFFFF)) << fx.Int64(32)
            hx.atomic_umax64(a, hi)
            old = hx.atomic_add64(a, 1)
            if (old & fx.Int64(0xFFFFFFFF)) == fx.Int64(RPG - 1):
                for o in range_constexpr(D.TP):
                    hx.put(c["recv"][o] + (i64((region * D.TP) * TPTG()) + i64(rank * TPTG()) + i64(RF_SLOT(s))) * 16, I32(0), tag)


def _aprime(c):
    """(cN starve (a'); plain python, trace time) recv_owner's arrival wait form at this width: the plan's resolved SegPlan.aprime
    (rows <= aprime_max), which step's recv_owner dicts carry by KEY PRESENCE: "apr" (on) or "apr_off" (off) -- a dict value read
    after a traced branch is a dynamic Boolean (build-gate: stk4 33721a551 trace 0/12), a key's presence is plain python. (a') needs
    the pfdefer LDS block (not in DIAG builds). Required: exactly one of the two keys (no silent default)."""
    assert ("apr" in c) != ("apr_off" in c), "recv_owner: the caller's dict lacks the width plan's apr / apr_off (SegPlan.aprime)"
    return bool(hx.PFDEFER) and ("apr" in c)


def recv_owner(c, region, tag, TR):
    """(plain python, cN c1s1 S3) recv_owner's form: _recv_owner_l where the caller's dict carries "rxl" (YF_RXLANE), else the original
    (_recv_owner0: unchanged, the default build traces exactly it)."""
    if "rxl" in c:
        return _recv_owner_l(c, region, tag, TR)
    return _recv_owner0(c, region, tag, TR)


@ASTRewriter.transform
def _recv_owner0(c, region, tag, TR):
    """Owner b < 160: its 32 cols of every row from the TP ranks' pushes, summed in rank order -> y2 (bf16)."""
    tag = hx.hang_tag(tag, hx.SITE_RECV_OWNER)   # (cN hangsite, diagnostic: a clock-bounded site class -- flags and items never match)
    t, b, rank = c["t"], c["b"], c["rank"]
    if fx.const_expr("rflag" in c):   # (cN rflag) ONE lane of the CTA (t 0) waits the owner's slice's 4 source-rank arrival flags; the other waves wait at the LDS barrier below (cN starve (a): was lane 0 of each of the 8 waves -- 8 x the polling of the very words the slice's 6th pusher is trying to complete, v3.16c c4v316ca)
        if t == 0:
            fgp = [c["recv"][rank] + (i64((region * D.TP) * TPTG()) + i64(o * TPTG()) + i64(RF_SLOT(b // 4))) * 16 for o in range(D.TP)]
            fg = [hx.peek(g_) for g_ in fgp]
            fbad = I32(0)
            for o in range_constexpr(D.TP):
                fbad = fbad | (fg[o][1] != tag).select(I32(1), I32(0))
            ft0 = hx.clock()
            fst = I32(0)
            # (cN rfhint) the flags are a hint only, their wait too: bounded by RFLAG_HINT_TICKS (20 ms), then the items' own
            # tag waits below (bounded POLL_TICKS, the failure path) take over -- no failure at SITE_RFLAG. Why: v3.15 on ct4
            # (c4v315a/wa/b, 3/3) stopped at site 73 with the flag never seen in ~20 s while the words' late waits all ended
            # (max 111 ms): a flag can go missing, not only late; the words' tags are the proof (norf: no flags, 5/5 clean)
            while (fbad != 0) & (hx.clock() - ft0 < fx.Int64(RFLAG_HINT_TICKS)) & (fst == fx.Int32(0)):
                hx.s_sleep(1)
                fst = hx._stop_due(fst, ft0, hx.SITE_RFLAG)
                fg = [_peek_if(fg[o][1] != tag, fgp[o], fg[o][0], fg[o][1]) for o in range(D.TP)]
                fbad = I32(0)
                for o in range_constexpr(D.TP):
                    fbad = fbad | (fg[o][1] != tag).select(I32(1), I32(0))
            hx.hint_miss((fbad != 0) & (fst == fx.Int32(0)))   # (cN rfhint) a flag not seen within the hint bound: counted (a dependency cycle broken by the timeout, or a lost flag)
            if fx.const_expr(_aprime(c)):   # (cN starve (a')) t 0's wait is over (flags in, or the hint bound): the tag into the LDS word (the pfdefer block's free 4th word)
                hx.lstore(hx.lds_base() + hx._HW + 28, tag, scope="workgroup")
        if fx.const_expr(_aprime(c)):   # (cN starve (a'), main 12-08) the other waves: lane 0 reads the 4 flags ONCE (no poll); all in -> no barrier, go on (the common path);
            # else the whole wave waits t 0's LDS word (no global traffic). Was: an LDS barrier every layer for every wave (loopback: (a) ~+2% at TR72)
            if (t // 32) != 0:
                fb_ = I32(0)
                if (t % 32) == 0:
                    fgp_ = [c["recv"][rank] + (i64((region * D.TP) * TPTG()) + i64(o * TPTG()) + i64(RF_SLOT(b // 4))) * 16 for o in range(D.TP)]
                    for o in range_constexpr(D.TP):
                        fb_ = fb_ | (hx.peek(fgp_[o])[1] != tag).select(I32(1), I32(0))
                fb_ = ufl(fb_)
                if fx.const_expr("aprd" in c):   # (cN aprdiag, diagnostic) word 13: waves that missed; word 14: checks (wave 1, one a CTA a layer)
                    hx.apr_count(13, ((t % 32) == 0) & (fb_ != 0))
                    hx.apr_count(14, t == 32)
                if fb_ != 0:
                    hx.wait_lds_tag(hx.lds_base() + hx._HW + 28, tag)
        else:
            hx.bar_lds()   # (cN starve (a)) the width plan's (a) form (SegPlan.aprime off), and DIAG builds (no pfdefer LDS block): the other waves wait here (no polling) for t 0's flag wait
    for rnd in range_constexpr((TR * 8 + 255) // 256):   # (c16) TR > 32: more than 256 (row, quarter) items, one round per 256
        tt = t
        if fx.const_expr(rnd > 0):
            tt = t + 256 * rnd
        if tt < TR * 8:
            r = tt // 8
            q = tt % 8
            slot = (r * NRC + b // 4) * 32 + 8 * (b % 4) + q
            gps = [c["recv"][rank] + (i64((region * D.TP) * TPTG()) + i64(o * TPTG()) + i64(slot)) * 16 for o in range(D.TP)]
            t0 = hx.clock()
            got = [_rx16(gp) for gp in gps]
            bad = I32(0)
            for o in range_constexpr(D.TP):
                bad = bad | ((got[o][1] != tag) | (got[o][3] != tag)).select(I32(1), I32(0))
            st = I32(0)
            bo_n = fx.Int32(0)
            # (cN rxtag) the source words carry the layer's tag: the arrival flags are only a hint (with rflag, a word read once
            # is nearly always in); a word whose tag is not yet there is polled on its own tag (bounded, back-off) -- across GPUs the
            # slice's flag, written by its 6th pusher, can arrive before another pusher's words (the c16 hang family's site 74)
            while (bad != 0) & (hx.clock() - t0 < fx.Int64(hx.POLL_TICKS)) & (st == fx.Int32(0)):
                hx.s_sleep(0)
                st = hx._stop_due(st, t0, hx.SITE_RECV_OWNER)
                for o in range_constexpr(D.TP):   # only the source ranks whose words have not arrived are polled again (a satisfied source costs no further system-scope loads)
                    got[o] = list(_rx16_if((got[o][1] != tag) | (got[o][3] != tag), gps[o], got[o][0], got[o][1], got[o][2], got[o][3]))
                bad = I32(0)
                for o in range_constexpr(D.TP):
                    bad = bad | ((got[o][1] != tag) | (got[o][3] != tag)).select(I32(1), I32(0))
                bo_n = hx.poll_backoff(bo_n)
            if fx.const_expr(RDIAG and "dbg" in c):   # (c16 diag) the timed-out lane: [owner b < 8][tt] = tt, tag, b/mask, the 4 sources' tag words
                if (bad != 0) & (st == fx.Int32(0)) & (b < 8):
                    msk = I32(0)
                    for o in range_constexpr(4):
                        msk = msk | ((got[o][1] != tag) | (got[o][3] != tag)).select(I32(1 << o), I32(0))
                    dv = fx.Vector.from_elements([I32(tt), I32(tag), (b << 8) | msk, got[0][1], got[1][1], got[2][1], got[3][1], got[0][3]], I32)
                    hx.gstore(c["dbg"] + i64(262144) + i64((b * TR * 8 + tt) * 32), dv)
            hx._stop_mark((bad != 0) & (st == fx.Int32(0)))
            hx.poll_fail_w((bad != 0) & (st == fx.Int32(0)), hx.SITE_RECV_OWNER, (b << 8) | (tt & I32(255)))   # (cN stopmark) the failure record: owner b, item tt
            for h in range_constexpr(2):
                sl = F32(0.0)
                sh = F32(0.0)
                for o in range_constexpr(D.TP):
                    wv = got[o][2 * h]
                    sl = sl + (wv << 16).bitcast(F32)
                    sh = sh + (wv & I32(-65536)).bitcast(F32)
                wq = sl.to(BF16).bitcast(fx.Int16).to(I32) & 0xFFFF | (sh.to(BF16).bitcast(fx.Int16).to(I32) << 16)
                if fx.const_expr("ylds" in c):   # (seam) the owner's own post reads it: LDS [TR][32] bf16, no global round trip
                    hx.lstore(c["ylds"] + (r * 32 + 4 * q + 2 * h) * 2, wq)
                else:
                    hx.stx_dev(c["ytgt"] + (i64(r) * H + i64(b * 32 + 4 * q + 2 * h)) * 2, wq)


@ASTRewriter.transform
def _recv_owner_l(c, region, tag, TR):
    """(cN c1s1 S3, YF_RXLANE) recv_owner with its items' tag waits by ONE lane a wave: every item's 4 source slots read once (as
    _recv_owner0); a slot whose tags are not in yet is re-read only by the wave's lowest missing lane (the others once, after it got its
    words), the same clock bound / s_sleep / poll_backoff / STOP / failure record -- no 32-lane poll past the arrival flags' hint. Same
    words, same rank-order sum, same y2 bytes."""
    tag = hx.hang_tag(tag, hx.SITE_RECV_OWNER)   # (cN hangsite, diagnostic: a clock-bounded site class -- flags and items never match)
    t, b, rank = c["t"], c["b"], c["rank"]
    if fx.const_expr("rflag" in c):   # (cN rflag) ONE lane of the CTA (t 0) waits the owner's slice's 4 source-rank arrival flags; the other waves wait at the LDS barrier below (cN starve (a): was lane 0 of each of the 8 waves -- 8 x the polling of the very words the slice's 6th pusher is trying to complete, v3.16c c4v316ca)
        if t == 0:
            fgp = [c["recv"][rank] + (i64((region * D.TP) * TPTG()) + i64(o * TPTG()) + i64(RF_SLOT(b // 4))) * 16 for o in range(D.TP)]
            fg = [hx.peek(g_) for g_ in fgp]
            fbad = I32(0)
            for o in range_constexpr(D.TP):
                fbad = fbad | (fg[o][1] != tag).select(I32(1), I32(0))
            ft0 = hx.clock()
            fst = I32(0)
            # (cN rfhint) the flags are a hint only, their wait too: bounded by RFLAG_HINT_TICKS (20 ms), then the items' own
            # tag waits below (bounded POLL_TICKS, the failure path) take over -- no failure at SITE_RFLAG. Why: v3.15 on ct4
            # (c4v315a/wa/b, 3/3) stopped at site 73 with the flag never seen in ~20 s while the words' late waits all ended
            # (max 111 ms): a flag can go missing, not only late; the words' tags are the proof (norf: no flags, 5/5 clean)
            while (fbad != 0) & (hx.clock() - ft0 < fx.Int64(RFLAG_HINT_TICKS)) & (fst == fx.Int32(0)):
                hx.s_sleep(1)
                fst = hx._stop_due(fst, ft0, hx.SITE_RFLAG)
                fg = [_peek_if(fg[o][1] != tag, fgp[o], fg[o][0], fg[o][1]) for o in range(D.TP)]
                fbad = I32(0)
                for o in range_constexpr(D.TP):
                    fbad = fbad | (fg[o][1] != tag).select(I32(1), I32(0))
            hx.hint_miss((fbad != 0) & (fst == fx.Int32(0)))   # (cN rfhint) a flag not seen within the hint bound: counted (a dependency cycle broken by the timeout, or a lost flag)
            if fx.const_expr(_aprime(c)):   # (cN starve (a')) t 0's wait is over (flags in, or the hint bound): the tag into the LDS word (the pfdefer block's free 4th word)
                hx.lstore(hx.lds_base() + hx._HW + 28, tag, scope="workgroup")
        if fx.const_expr(_aprime(c)):   # (cN starve (a'), main 12-08) the other waves: lane 0 reads the 4 flags ONCE (no poll); all in -> no barrier, go on (the common path);
            # else the whole wave waits t 0's LDS word (no global traffic). Was: an LDS barrier every layer for every wave (loopback: (a) ~+2% at TR72)
            if (t // 32) != 0:
                fb_ = I32(0)
                if (t % 32) == 0:
                    fgp_ = [c["recv"][rank] + (i64((region * D.TP) * TPTG()) + i64(o * TPTG()) + i64(RF_SLOT(b // 4))) * 16 for o in range(D.TP)]
                    for o in range_constexpr(D.TP):
                        fb_ = fb_ | (hx.peek(fgp_[o])[1] != tag).select(I32(1), I32(0))
                fb_ = ufl(fb_)
                if fx.const_expr("aprd" in c):   # (cN aprdiag, diagnostic) word 13: waves that missed; word 14: checks (wave 1, one a CTA a layer)
                    hx.apr_count(13, ((t % 32) == 0) & (fb_ != 0))
                    hx.apr_count(14, t == 32)
                if fb_ != 0:
                    hx.wait_lds_tag(hx.lds_base() + hx._HW + 28, tag)
        else:
            hx.bar_lds()   # (cN starve (a)) the width plan's (a) form (SegPlan.aprime off), and DIAG builds (no pfdefer LDS block): the other waves wait here (no polling) for t 0's flag wait
    for rnd in range_constexpr((TR * 8 + 255) // 256):   # (c16) TR > 32: more than 256 (row, quarter) items, one round per 256
        tt = t
        if fx.const_expr(rnd > 0):
            tt = t + 256 * rnd
        if tt < TR * 8:
            r = tt // 8
            q = tt % 8
            slot = (r * NRC + b // 4) * 32 + 8 * (b % 4) + q
            gps = [c["recv"][rank] + (i64((region * D.TP) * TPTG()) + i64(o * TPTG()) + i64(slot)) * 16 for o in range(D.TP)]
            t0 = hx.clock()
            got = [_rx16(gp) for gp in gps]
            bad = I32(0)
            for o in range_constexpr(D.TP):
                bad = bad | ((got[o][1] != tag) | (got[o][3] != tag)).select(I32(1), I32(0))
            st = I32(0)
            bo_n = fx.Int32(0)
            lw = t % 32
            sw = I32(0)
            m = ballot(bad != I32(0))   # (S3) the wave's missing items: only the lowest re-reads (a sweep after it got its words)
            while (m != I32(0)) & (hx.clock() - t0 < fx.Int64(hx.POLL_TICKS)) & (st == fx.Int32(0)):
                hx.s_sleep(0)
                st = hx._stop_due(st, t0, hx.SITE_RECV_OWNER)
                lead = _lowest_lane(m)
                me = (bad != I32(0)) & ((lw == lead) | (sw != I32(0)))
                for o in range_constexpr(D.TP):
                    got[o] = list(_rx16_if(me & ((got[o][1] != tag) | (got[o][3] != tag)), gps[o], got[o][0], got[o][1], got[o][2], got[o][3]))
                bad = I32(0)
                for o in range_constexpr(D.TP):
                    bad = bad | ((got[o][1] != tag) | (got[o][3] != tag)).select(I32(1), I32(0))
                m2 = ballot(bad != I32(0))
                sw = (((m2 >> lead) & I32(1)) == I32(0)).select(I32(1), I32(0))
                m = m2
                bo_n = hx.poll_backoff(bo_n)
            if fx.const_expr(RDIAG and "dbg" in c):   # (c16 diag) the timed-out lane: [owner b < 8][tt] = tt, tag, b/mask, the 4 sources' tag words
                if (bad != 0) & (st == fx.Int32(0)) & (b < 8):
                    msk = I32(0)
                    for o in range_constexpr(4):
                        msk = msk | ((got[o][1] != tag) | (got[o][3] != tag)).select(I32(1 << o), I32(0))
                    dv = fx.Vector.from_elements([I32(tt), I32(tag), (b << 8) | msk, got[0][1], got[1][1], got[2][1], got[3][1], got[0][3]], I32)
                    hx.gstore(c["dbg"] + i64(262144) + i64((b * TR * 8 + tt) * 32), dv)
            hx._stop_mark((bad != 0) & (st == fx.Int32(0)))
            hx.poll_fail_w((bad != 0) & (st == fx.Int32(0)), hx.SITE_RECV_OWNER, (b << 8) | (tt & I32(255)))   # (cN stopmark) the failure record: owner b, item tt
            for h in range_constexpr(2):
                sl = F32(0.0)
                sh = F32(0.0)
                for o in range_constexpr(D.TP):
                    wv = got[o][2 * h]
                    sl = sl + (wv << 16).bitcast(F32)
                    sh = sh + (wv & I32(-65536)).bitcast(F32)
                wq = sl.to(BF16).bitcast(fx.Int16).to(I32) & 0xFFFF | (sh.to(BF16).bitcast(fx.Int16).to(I32) << 16)
                if fx.const_expr("ylds" in c):   # (seam) the owner's own post reads it: LDS [TR][32] bf16, no global round trip
                    hx.lstore(c["ylds"] + (r * 32 + 4 * q + 2 * h) * 2, wq)
                else:
                    hx.stx_dev(c["ytgt"] + (i64(r) * H + i64(b * 32 + 4 * q + 2 * h)) * 2, wq)


@ASTRewriter.transform
def recv_owner_s(c, region, tag, TR):
    """(streaming) lane t of row wave r = t // 32 (column col = t % 32 of the owner's 32): polls the 8 ranks' words of its own column group, sums in rank order -> x (f32 of the bf16 y2), no LDS."""
    t, b, rank = c["t"], c["b"], c["rank"]
    x = F32(0.0)
    if t < TR * 32:
        r = t // 32
        col = t % 32
        q = col // 4
        e = col % 4
        slot = (r * NRC + b // 4) * 32 + 8 * (b % 4) + q
        gps = [c["recv"][rank] + (i64((region * D.TP) * TPTG()) + i64(o * TPTG()) + i64(slot)) * 16 for o in range(D.TP)]
        t0 = hx.clock()
        got = hx.ld16_sys_many(gps)
        bad = I32(0)
        for o in range_constexpr(D.TP):
            bad = bad | ((got[o][1] != tag) | (got[o][3] != tag)).select(I32(1), I32(0))
        st = I32(0)
        bo_n = fx.Int32(0)
        while (bad != 0) & (hx.clock() - t0 < fx.Int64(hx.POLL_TICKS)) & (st == fx.Int32(0)):
            hx.s_sleep(0)
            st = hx._stop_due(st, t0, hx.SITE_RECV_OWNER_S)
            got = hx.ld16_sys_many(gps)
            bad = I32(0)
            for o in range_constexpr(D.TP):
                bad = bad | ((got[o][1] != tag) | (got[o][3] != tag)).select(I32(1), I32(0))
            bo_n = hx.poll_backoff(bo_n)
        hx._stop_mark((bad != 0) & (st == fx.Int32(0)))
        hx.poll_fail_w((bad != 0) & (st == fx.Int32(0)), hx.SITE_RECV_OWNER_S)   # (cN stopmark)
        sm_ = F32(0.0)
        for o in range_constexpr(D.TP):
            wv = (e < 2).select(got[o][0], got[o][2])
            v = ((e % 2) == 0).select((wv << 16).bitcast(F32), (wv & I32(-65536)).bitcast(F32))
            sm_ = sm_ + v
        x = sm_.to(BF16).to(F32)
    return x


def _pk_bf2(a, b):
    """Two bf16-exact f32 (silu_clamp's outputs) as one bf16 pair word (a low)."""
    return a.to(BF16).bitcast(fx.Int16).to(I32) & 0xFFFF | (b.to(BF16).bitcast(fx.Int16).to(I32) << 16)


@ASTRewriter.transform
def _shared_ug_pass(c, j, TR, mi):
    """Shared CTA j: the FP8 shared UG's 16-row tiles [72 j / 16, 72 (j + 1) / 16) (4 or 5: the 72 tiles evenly; groups
    j, j + 16 put two groups on CTAs 144 / 145, ~5 us past the others, and every row's down waited for them) for the TR
    rows, K steps 5 w .. 5 w + 4 a wave (each tile's 5-WMMA chain as before), the 8 wave partials summed in wave order
    (LDS), wave q the epilogue of tile q: silu_clamp (bf16-rounded) of token l's 8 cols -> 4 bf16 pair LL words
    c["shact"] [l][4 tp ..] (lanes l < TR). The down's shared wave makes the MXFP8 MID row from them (sh_act_q8)."""
    # (c16) the shared act words [TR][SHW] x 8 B end below the stage_Apub flags of the same parity block: step.plog_map sizes pubf from
    # moe.shact(TR) + TR * SHW * 8 (it grows with TR; the old fixed 36864 bound held only up to 48 rows)
    w, l, sm = c["w"], c["l"], c["sm"]
    tl = l % 16
    rowx = fx.min(tl + 16 * mi, I32(TR - 1))   # (c4) mi: the 16-token group (TR > 16: a second pass, the shared tiles' weights re-streamed)
    D1 = c.get("ktop", TOPK) != TOPK   # (S5 h24) draft: 72 workers, one tile each (t0 = j)
    RW = "s5rw" in c                   # a routed worker (its ring in its UG slot, B from the global x8)
    SMX = 1 if D1 else SHT_MAX
    NBX = 7 if RW else SHA_NB
    if fx.const_expr(D1):
        t0 = j
        t1 = j + 1
    else:
        t0 = (SHT * j) // NSC
        t1 = (SHT * (j + 1)) // NSC
    tid = [fx.min(t0 + q, t1 - 1) for q in range(SMX)]   # (a 4-tile CTA's 5th: its last tile again, not stored)
    base = [c["shplane"] + i64((tid[q] // 4) * UGU) * UNIT8 for q in range(SMX)]
    acc = [fx.Vector.filled(8, 0.0, F32) for _ in range(SMX)]
    ks0 = w * 5
    ring = (sm + ugt_base(hx.wave_s())) if RW else (sm + SHA_R + w * (SHA_NB * SHA_SL))   # (shA) this wave's units, async_to_lds -> LDS, read back by lda8_l
    NU = 5 * SMX
    l7 = fx.min(l, I32(7))

    def sha_issue(iu):
        kq, qq = divmod(iu, SMX)
        u = base[qq] + (i64(ks0 + kq) * 4 + i64(tid[qq] % 4)) * UNIT8
        sl = ring + (iu % NBX) * SHA_SL
        lq, lq7 = l, l7
        if fx.const_expr(c["shaop"] and TR > 16):   # (c16 proto) the lane term of the copy addresses made at the issue (not hoisted: the 64-bit addresses of every unit's 5 copies were precomputed and spilled)
            lq = hx.opaque_v(l)
            lq7 = fx.min(lq, I32(7))
        for cq in range_constexpr(4):
            hx.async_to_lds_b128(u + i64(cq * 512) + i64(lq * 16), sl + cq * 512 + lq * 16, 1)
        hx.async_to_lds_b128(u + i64(2048) + i64(lq7 * 16), sl + 2048 + lq7 * 16, 1)

    for iu0 in range_constexpr(min(NBX, NU)):
        sha_issue(iu0)
    for kk in range_constexpr(5):
        isd = min(NU, NBX + SMX * kk)   # units issued before this K step's
        ra = []
        for q in range_constexpr(SMX):
            iu1 = kk * SMX + q
            rocdl.s_wait_asynccnt((isd - iu1 - 1) * 5)
            ra.append(lda8_l(ring + (iu1 % NBX) * SHA_SL, l))
        llvm.inline_asm(None, [], "s_wait_dscnt 0x0", "~{memory}", has_side_effects=True)
        for q in range_constexpr(SMX):
            iu2 = kk * SMX + q
            if fx.const_expr(iu2 + NBX < NU):
                sha_issue(iu2 + NBX)
        if fx.const_expr(RW or TR > 14 or "x8g" in c):   # (band-narrow x8g: c "x8g" = x8split below 15 rows, step SP.x8g) (S5 h24) the routed worker: B from the global x8 rows (X8LO is dead in its UG); (c4) TR > 14: every x8 row is global
            bq, bs = ldb_g(c["x8"] + i64(rowx) * H, c["xs"] + i64(rowx) * (H // 32), ks0 + kk, l)
        else:
            p = sm + X8LO + rowx * H + (ks0 + kk) * 128 + (l // 16) * 16
            parts = [hx.lload(p + cc * 32, I32, 4, align=16) for cc in range(4)]
            bq = fx.Vector.from_elements([parts[cc][e] for cc in range(4) for e in range(4)], I32)
            bs = hx.lload(sm + X8LS_FN(TR) + rowx * (H // 32) + (ks0 + kk) * 4, I32)
        acc = [wmma_fp8(avec8(ra[q]), ra[q][4], bq, bs, acc[q]) for q in range(SMX)]
    hx.bar()
    for q in range_constexpr(SMX):
        if fx.const_expr(RW and hx.WIDE_STEP):   # (cN 12-05 X1; wide steps only, a TR <= 8 draft keeps c1's O_RED8 partials) the routed worker: the partials in this wave's own (consumed) TDM ring, not O_RED8 (the UG helpers' amax / tags live there: ug_union_help's mtag words at O_RED8 + UGH_TAG)
            ow = sm + ugt_base(hx.wave_s()) + (q * 32 + l) * 32
        else:
            ow = sm + O_RED8 + ((w * SMX + q) * 32 + l) * 32
        hx.lstore(ow, fx.Vector.from_elements([acc[q][i] for i in range(4)], F32), align=16)
        hx.lstore(ow + 16, fx.Vector.from_elements([acc[q][i] for i in range(4, 8)], F32), align=16)
    hx.bar()
    if (w < SMX) & (t0 + w < t1):
        tot = fx.Vector.filled(8, 0.0, F32)
        for ww in range(8):
            if fx.const_expr(RW and hx.WIDE_STEP):
                orr = sm + ugt_base(ww) + (w * 32 + l) * 32
            else:
                orr = sm + O_RED8 + ((ww * SMX + w) * 32 + l) * 32
            lo = hx.lload(orr, F32, 4, align=16)
            hi = hx.lload(orr + 16, F32, 4, align=16)
            tot = fx.Vector.from_elements([tot[i] + lo[i] for i in range(4)] + [tot[i + 4] + hi[i] for i in range(4)], F32)
        x = []
        for i in range_constexpr(8):
            gv = tot[i]
            uv = gv.shuffle_xor(16, 32)
            x.append(silu_clamp(gv, uv))
        if fx.const_expr(TR <= 16):
            ok_ = l < TR
        else:   # (c4, TR > 16: lanes l < 16 hold the group's tokens; lanes 16.. the tokens' other M half)
            ok_ = (l < 16) & (l + 16 * mi < TR)
        if ok_:
            a = c["shact"] + i64((l + 16 * mi) * SHW + (t0 + w) * 4) * 8
            if fx.const_expr(hx.WIDE_STEP):   # (borrow b128) the wide steps: each 16 B pair one b128 SCOPE_SYS store (same bytes; sh_act_q8_to's 8-byte peeks unchanged); TR <= 8 keeps put2
                hx.put2_b128(a, _pk_bf2(x[0], x[1]), _pk_bf2(x[2], x[3]), c["mtag"])
                hx.put2_b128(a + i64(16), _pk_bf2(x[4], x[5]), _pk_bf2(x[6], x[7]), c["mtag"])
            else:
                hx.put2(a, _pk_bf2(x[0], x[1]), _pk_bf2(x[2], x[3]), c["mtag"])
                hx.put2(a + i64(16), _pk_bf2(x[4], x[5]), _pk_bf2(x[6], x[7]), c["mtag"])


PAL, PALW = 199168, MROW + CROW             # (udir) LDS: a pick wave's MXFP8 MID row (fp8 [640], codes [20] at + 640), between SHAL and X8LO
DFL = PAL + 6 * PALW                # (16-wave dn_row) LDS: a role's MID row in LDS, tagged (int [8])
LTW = 1 << 20                       # its wait's s_sleep rounds cap (the main wave's own poll is bounded: POLL_TICKS)



@ASTRewriter.transform
def _shared_ug_one(c, tile, TR, mis):
    """(cN sgspread, TR > 16, the target) ONE shared-UG tile `tile` (0 .. SHT - 1: 8 gate + 8 up rows of a 32-col group) for the 16-token groups `mis` over ONE pass of its weight
    units (5 K steps a wave, the 8 wave partials summed in wave order): per group its B row (the global x8) and ONE accumulator (8 VGPR), then the per-group epilogue
    (silu_clamp -> the tile's 4 bf16 pair words of every token, LL words of c["shact"]). The same unit addresses, WMMA operands, K order, wave-order sum and epilogue as
    _shared_ug_pass's one-tile (D1) path: the words are bit-identical, whichever CTA computes the tile. A shared CTA (tile = its jsh) or a routed worker (c["s5rw"]: its ring
    in its UG slot, its partials in its own ring -- never O_RED8, the UG helpers' amax / tags). Nothing that grows with the rows stays in registers: a group's accumulator
    is 8 VGPR and its B operand is loaded at its use (GC groups a pass)."""
    w, l, sm = c["w"], c["l"], c["sm"]
    tl = l % 16
    RW = "s5rw" in c
    NBX = 7 if RW else SHA_NB
    base = c["shplane"] + i64((tile // 4) * UGU) * UNIT8
    accs = [fx.Vector.filled(8, 0.0, F32) for _m in mis]   # a group's accumulator
    ks0 = w * 5
    ring = (sm + ugt_base(hx.wave_s())) if RW else (sm + SHA_R + w * (SHA_NB * SHA_SL))
    NU = 5
    l7 = fx.min(l, I32(7))

    def sha_issue(iu):
        u = base + (i64(ks0 + iu) * 4 + i64(tile % 4)) * UNIT8
        sl = ring + (iu % NBX) * SHA_SL
        for cq in range_constexpr(4):
            hx.async_to_lds_b128(u + i64(cq * 512) + i64(l * 16), sl + cq * 512 + l * 16, 1)
        hx.async_to_lds_b128(u + i64(2048) + i64(l7 * 16), sl + 2048 + l7 * 16, 1)

    for iu0 in range_constexpr(min(NBX, NU)):
        sha_issue(iu0)
    for kk in range_constexpr(5):
        isd = min(NU, NBX + kk)   # units issued before this K step's
        rocdl.s_wait_asynccnt((isd - kk - 1) * 5)
        ra = lda8_l(ring + (kk % NBX) * SHA_SL, l)
        llvm.inline_asm(None, [], "s_wait_dscnt 0x0", "~{memory}", has_side_effects=True)
        if fx.const_expr(kk + NBX < NU):
            sha_issue(kk + NBX)
        for im_ in range_constexpr(len(mis)):   # each group's B row against the same unit
            rowx = fx.min(tl + 16 * mis[im_], I32(TR - 1))
            bq, bs = ldb_g(c["x8"] + i64(rowx) * H, c["xs"] + i64(rowx) * (H // 32), ks0 + kk, l)
            accs[im_] = wmma_fp8(avec8(ra), ra[4], bq, bs, accs[im_])
    hx.bar()
    for im_ in range_constexpr(len(mis)):   # the original one-tile epilogue, group by group (the partials' area reused: a barrier between)
        mi = mis[im_]
        acc = accs[im_]
        if fx.const_expr(im_ > 0):
            hx.bar()
        if fx.const_expr(RW):
            ow = sm + ugt_base(hx.wave_s()) + l * 32
        else:
            ow = sm + O_RED8 + (w * 32 + l) * 32
        hx.lstore(ow, fx.Vector.from_elements([acc[i] for i in range(4)], F32), align=16)
        hx.lstore(ow + 16, fx.Vector.from_elements([acc[i] for i in range(4, 8)], F32), align=16)
        hx.bar()
        if w < 1:
            tot = fx.Vector.filled(8, 0.0, F32)
            for ww in range(8):
                if fx.const_expr(RW):
                    orr = sm + ugt_base(ww) + l * 32
                else:
                    orr = sm + O_RED8 + (ww * 32 + l) * 32
                lo = hx.lload(orr, F32, 4, align=16)
                hi = hx.lload(orr + 16, F32, 4, align=16)
                tot = fx.Vector.from_elements([tot[i] + lo[i] for i in range(4)] + [tot[i + 4] + hi[i] for i in range(4)], F32)
            x = []
            for i in range_constexpr(8):
                gv = tot[i]
                uv = gv.shuffle_xor(16, 32)
                x.append(silu_clamp(gv, uv))
            ok_ = (l < 16) & (l + 16 * mi < TR)   # (lanes l < 16 hold the group's tokens; lanes 16.. the tokens' other M half)
            if ok_:
                a = c["shact"] + i64((l + 16 * mi) * SHW + tile * 4) * 8
                hx.put2_b128(a, _pk_bf2(x[0], x[1]), _pk_bf2(x[2], x[3]), c["mtag"])   # (borrow b128) one b128 SCOPE_SYS store a 16 B pair (sgspread: TR > 16 only)
                hx.put2_b128(a + i64(16), _pk_bf2(x[4], x[5]), _pk_bf2(x[6], x[7]), c["mtag"])


def _sg_groups(ms, gc):
    """(plain python, not AST-rewritten) the shared UG's token groups of ms 16-row groups over the weight passes of at most gc groups each, spread evenly: a tuple of group tuples."""
    nps = -(-ms // gc)
    gs = -(-ms // nps)
    return tuple(tuple(range(g0, min(g0 + gs, ms))) for g0 in range(0, ms, gs))


@ASTRewriter.transform
def shared_ug(c, j, TR):
    """(c4) _shared_ug_pass per 16-token group: TR <= 16 one pass (the code as it was); past it one pass a group (the WMMA's N is 16
    tokens: rows 16.. of the shared expert's act were token 0..7's copies -- lanes 16..TR - 1 stored the other M half's values)."""
    MS_ = (TR + 15) // 16
    if fx.const_expr("sg1" in c):   # (cN sgspread, the target past 16 rows) j = one tile of SHT (the shared CTAs and the routed workers take one each): up to GC = 2 token groups a weight pass
        G2_ = _sg_groups(MS_, 2)   # weight passes; the groups spread evenly over them (TR96, 6 groups: 2 + 2 + 2)
        G3_ = _sg_groups(MS_, 3)
        if fx.const_expr("sg3" in c and G3_ != G2_):   # (cN sggc3) a runtime switch (lflags bit 55, c["sg3"] / c["sg3_off"]): up to GC = 3 groups a pass (TR96: 3 + 3, TR66: 3 + 2, was 2 + 2 + 2 / 2 + 2 + 1); both forms in the ELF
            if c["sg3"]:
                for i3_ in range_constexpr(len(G3_)):
                    _shared_ug_one(c, j, TR, G3_[i3_])
                    hx.bar()
            if c["sg3_off"]:
                for i2_ in range_constexpr(len(G2_)):
                    _shared_ug_one(c, j, TR, G2_[i2_])
                    hx.bar()
        else:
            for i2_ in range_constexpr(len(G2_)):
                _shared_ug_one(c, j, TR, G2_[i2_])
                hx.bar()
        if fx.const_expr("mcnt" in c and "shc0" in c):   # (cN shcnt; the draft carries mcnt without shc0: its consumers read the LL tags) every token group's act words of this tile are out: drain and release (wave 0, which put them)
            _shcnt_release(c, MS_)
    else:
        for mi in range_constexpr(MS_):
            _shared_ug_pass(c, j, TR, mi)
            if fx.const_expr(MS_ > 1):
                hx.bar()

@ASTRewriter.transform
def lds_tag_put(a, tag, l):
    """(16-wave dn_row, the main wave) its LDS MID row written (this wave's LDS stores in order): the tag word at a."""
    hx.fence_release("workgroup")
    if l == 0:
        hx.lstore(a, tag, scope="workgroup")


@ASTRewriter.transform
def lds_tag_wait(a, tag, who=0):
    """(16-wave dn_row, the helper) wait for the main wave's LDS tag at a (LDS reads + s_sleep, no clock; bounded)."""
    n = I64(0)
    LT_ITERS = hx.park_iters()   # (wide steps: outlives wave 0's own bounded waits, see device.nb_park)
    while (hx.lload(a, I32, scope="workgroup") != tag) & (n < I64(LT_ITERS)):   # (poll unification: was LTW = 1 << 20 rounds ~0.15 s, a SILENT fall-through)
        hx.s_sleep(1)
        n = n + I64(1)
    hx.poll_fail(n >= I64(LT_ITERS), hx.SITE_LDS_TAG_DN, (a & I32(0xFFFFFF)) | I32(who << 24))   # (the record: who waited (1 dn_row pick, 2 dn_row shared, 3 ug_union_help partner, 4 dn_union_shared) and the LDS tag word)
    hx.fence_acquire("workgroup")


def _mcnt_hi(c):
    """The counter words' epoch half: (the step epoch + 1) << 32 (unsigned 32-bit epoch + 1: never 0, so a fresh (zeroed) word is older than every step)."""
    return (fx.Int64(c["mep"]) & fx.Int64(0xFFFFFFFF)) << fx.Int64(32)


def _ug_G(c, u0, i, s):
    """(cN stripe, plain python) The routed UG group of CTA i's slot s (2 rd + wave half): contiguous block u0 + s (the original), or -- c["stripe"], the layer-table bit (lflags STRIPESW) -- striped
    i + s CTAS_R (moe_plan.striped, the single-c16 wide schedule: an expert's 18 groups land on 18 neighbouring CTAs, a hot expert's 16-pick units one a CU, not a CTA's whole block). Same groups, same body,
    same MID words: bit-identical; only the executing CTA changes. The draft keeps the block (no c["stripe"])."""
    if fx.const_expr("ugq" in c):   # (cN C1 ugq, YF_UGQ) the queue's static prefix: always the striped map (main quads slots 0 / 1, helper quads 2 / 3), whatever the stripe bit says
        return i + s * CTAS_R
    if "stripe" not in c:
        return u0 + s
    return c["stripe"].select(i + s * CTAS_R, u0 + s)


def _dm_and(c, cond):
    """(cN dmid; plain python, not AST-rewritten) cond, ANDed with the draft's runtime switch c["dm"] when the dict carries it."""
    return cond if "dm" not in c else (cond & c["dm"])


# (midlean / midlean_min / midlean_dmin: build parameters, resolved into c["midl"])   # (width plan: YF_MIDLEAN_MIN 24 target rows / YF_MIDLEAN_DMIN 18 the draft's step TR) (cN post2)


def _midlean(c):
    """(cN post2; plain python, trace time) mid_ll / sh_act_q8_to's lean retry at this width: the plan's resolved SegPlan.midlean, which
    step's cr / cdn carry as c["midl"] (target: rows >= midlean_min; draft: the step's TR >= midlean_dmin). Required: a caller dict
    without it fails the trace instead of guessing the segment."""
    assert "midl" in c, "mid_ll / sh_act_q8_to: the caller's dict lacks the width plan's midl (SegPlan.midlean)"
    return c["midl"]


# (midlean: build parameter)   # (width plan: YF_MIDLEAN) (cN post1) default ON (YF_MIDLEAN=0: the 1ee4d25d0 loops, for A/B)   # (cN rxmid2) mid_ll / sh_act_q8_to's lean retry loop (keyed via step's envk "midlean" when on)


def _mid_plim(c):
    """(cN dmid; plain python) mid_ll's poll round bound: 0 (one read) with the arrival counters, the runtime switch c["dm"] choosing it for the draft."""
    base = hx.BACKOFF_POLL_ITERS if hx.WIDE_STEP else hx.POLL_ITERS
    return I64(base)   # (cN rxmid) always the bounded tag poll: the counters are a hint (no one-shot read)


def _ug_cnt(c, u0, u1, i, U):
    """(cN ugloop, plain python) the number of routed UG groups of CTA i: the block's u1 - u0, or striped ceil((U - i) / CTAS_R) (every i + s CTAS_R < U)."""
    if "stripe" not in c:
        return u1 - u0
    return c["stripe"].select((U - i + (CTAS_R - 1)) // CTAS_R, u1 - u0)


def _ug_lim(c, u1, U):
    """(plain python) the group bound of _ug_G: u1 (block) or U (striped: every slot of the stride that is < U)."""
    if fx.const_expr("ugq" in c):   # (cN C1 ugq) the striped prefix: every slot < U
        return U
    if "stripe" not in c:
        return u1
    return c["stripe"].select(U, u1)


@ASTRewriter.transform
def _mcnt_release(c, u0, u1, rd, i=None, U=None):
    """(cN midcnt) The release of one UG round's groups (G = u0 + 2 rd + l, l < 2), by wave 0 lanes 0 / 1 after the CTA barrier that follows every wave's s_wait_storecnt 0 for that round's MID puts:
    the entry's 64-bit arrival word gets umax(epoch << 32) (wipes a stale count; no-op when current) then +1. Same-address atomics of one thread are ordered; another producer's umax cannot erase a count
    (the word is already >= epoch << 32 once anyone has set it)."""
    dmo = _dm_and(c, (c["w"] == 0) & (c["l"] < 2))   # (cN dmid) the draft's runtime switch
    if dmo:
        G = _ug_G(c, u0, i, rd * 2 + c["l"])
        if G < _ug_lim(c, u1, U):
            a = c["mcnt"] + i64(G // NUG) * 8
            hx.atomic_umax64(a, _mcnt_hi(c))
            hx.atomic_add64(a, 1)


@ASTRewriter.transform
def _mcnt_wait(c, ui):
    """(cN midcnt) One lane a pick wave waits for union entry ui's arrival counter to reach (epoch << 32) | NUG (all NUG groups' MID words stored and acknowledged), then one acquire for the CTA's
    WGP cache. The word is read as an agent-scope 64-bit atomic load; the comparison is unsigned (a bias on the sign bit). Bounded by park_iters; a wait that ran out is a failed step (site SITE_MIDCNT)."""
    dwl = _dm_and(c, c["l"] == 0)   # (cN dmid) the draft's runtime switch
    if dwl:
        a = c["mcnt"] + i64(ui) * 8
        sb = fx.Int64(-(1 << 63))
        tgt = _mcnt_hi(c) + fx.Int64(NUG)
        n = I32(0)
        st_ = I32(0)   # (cN stopcold)
        tgt = hx.hang_cnt(tgt, hx.SITE_MIDCNT, w64=True)   # (cN hangsite, diagnostic)
        v = hx.gload(a, fx.Int64, scope="agent")
        while ((v ^ sb) < (tgt ^ sb)) & (n < I32(hx.park_iters())) & (st_ == I32(0)):
            hx.s_sleep(1)
            n = n + 1
            st_ = hx.stop_cold(st_, n, hx.SITE_MIDCNT)
            v = hx.gload(a, fx.Int64, scope="agent")
        hx.poll_fail_w(n >= I32(hx.park_iters()), hx.SITE_MIDCNT)
        hx.acquire_se()


@ASTRewriter.transform
def _mcnt_wait_r(c, ui):
    """(cN c1s1 S1b) _mcnt_wait (one lane, the same bound / STOP / failure record / acquire), returning 1 where the counter was reached (0: no
    counter at run time -- the draft's dm bit clear --, ran out, or left on STOP)."""
    r = I32(0)
    dwl = _dm_and(c, c["l"] == 0)
    if dwl:
        a = c["mcnt"] + i64(ui) * 8
        sb = fx.Int64(-(1 << 63))
        tgt = _mcnt_hi(c) + fx.Int64(NUG)
        n = I32(0)
        st_ = I32(0)
        tgt = hx.hang_cnt(tgt, hx.SITE_MIDCNT, w64=True)
        v = hx.gload(a, fx.Int64, scope="agent")
        while ((v ^ sb) < (tgt ^ sb)) & (n < I32(hx.park_iters())) & (st_ == I32(0)):
            hx.s_sleep(1)
            n = n + 1
            st_ = hx.stop_cold(st_, n, hx.SITE_MIDCNT)
            v = hx.gload(a, fx.Int64, scope="agent")
        hx.poll_fail_w(n >= I32(hx.park_iters()), hx.SITE_MIDCNT)
        hx.acquire_se()
        r = ((v ^ sb) >= (tgt ^ sb)).select(I32(1), I32(0))
    return r


@ASTRewriter.transform
def _mid_cnt_bcast(c, ui, key, lead, word):
    """(cN c1s1 S1b) the entry's MID arrival counter waited ONCE for the CTA's fetching waves: the lead wave's lane 0 (_mcnt_wait_r; no counter
    in the build: not reached) stores {mtag, key << 1 | reached} into the LDS word (relaxed 64-bit), every lane of a fetching wave polls that
    LDS word (LDS only, s_sleep 1, park_iters; who 6) until it holds this layer's mtag and key; returns reached (I32 0 / 1). key: unique
    a staging within the layer (the entry / unit), so a previous staging's word never matches."""
    l, sm = c["l"], c["sm"]
    if lead:
        if l == 0:
            r = I32(0)
            if fx.const_expr("mcnt" in c):
                r = _mcnt_wait_r(c, ui)
            hx.fence_release("workgroup")
            hx.lstore(sm + word, hx._w64(c["mtag"], key * 2 + r), scope="workgroup")
    nn = I64(0)
    v = hx.lload(sm + word, fx.Int64, scope="workgroup")
    while ((I32(v) != c["mtag"]) | ((I32(v >> I64(32)) >> 1) != key)) & (nn < I64(hx.park_iters())):
        hx.s_sleep(1)
        nn = nn + I64(1)
        v = hx.lload(sm + word, fx.Int64, scope="workgroup")
    hx.poll_fail_w(nn >= I64(hx.park_iters()), hx.SITE_LDS_TAG_DN, (I32(word) & I32(0xFFFFFF)) | I32(6 << 24))   # (who 6: the S1b counter broadcast)
    hx.fence_acquire("workgroup")
    return I32(v >> I64(32)) & I32(1)


@ASTRewriter.transform
def _mid_stage(c, ui, key, n, wsl, l, d0, d1, word):
    """(cN c1s1 S1b, YF_MIDLANE) one entry's MID rows on the fetching waves wsl < n (slots wsl, wsl + 8): the entry's counter waited once for
    all of them (_mid_cnt_bcast: wave wsl 0 leads), then each row read once (mid_ll with midok); a word whose tag is not in yet is re-read by ONE
    lane of the wave (_mid_ll_lane: the old bound / lean or back-off sleeps / STOP; ran out: SITE_MID_VIS behind a reached counter, else
    SITE_MID_LL). Same rows, same LDS bytes, same failure extras."""
    if wsl < n:
        ok = _mid_cnt_bcast(c, ui, key, wsl == 0, word)
        mid_ll(dict(c, midok=ok), mid_row(c, ui, wsl), l, d0, ui | (wsl << 9) | (7 << 16))
        if wsl + 8 < n:
            mid_ll(dict(c, midok=ok), mid_row(c, ui, wsl + 8), l, d1, ui | ((wsl + 8) << 9) | (7 << 16))


@ASTRewriter.transform
def _shcnt_release(c, MS_):
    """(cN shcnt) The shared act producer's release (a shared CTA or a routed worker, after ALL its weight passes of tile T): only wave 0 puts the act words (the epilogue's `if w < 1`), so wave 0 alone drains its
    stores (s_wait_storecnt 0: acknowledged) and lanes l < MS_ (the token groups) each add one arrival to the group's counter word SHCNT[Ly][l] (umax to the epoch, then +1). SHT = 72 tiles each add once a group: the
    group's act is complete at SHT."""
    if c["w"] == 0:
        hx.wait_storecnt0()
        if c["l"] < MS_:
            a = c["mcnt"] + i64(c["shc0"] + c["l"]) * 8
            hx.atomic_umax64(a, _mcnt_hi(c))
            hx.atomic_add64(a, 1)


X8C_WORD = 7   # (band-mid x8cw) the x8 arrival counter: word shc0 + 7 (= the slot's last word) of the layer's MID-counter slot (the shared-act groups use shc0 .. shc0 + MS - 1, MS <= 6; the draft layers' slots: their MID entries <= T_MAX x TOPK words, far below)
assert -(-SERVE_MAX_ROWS // 16) < X8C_WORD, "the x8 counter word collides with the shared-act group counters"


def _x8c_arrive(c):
    """(band-mid x8cw, thread 0 of an x8 row's publisher, after the row's flag) one arrival on the layer's x8 counter word c["x8ca"] (umax to the
    step epoch, then +1; both NO-RETURN atomics: nothing waits on their result): the row's x8 / xs stores were acknowledged before the flag
    (the publisher's s_wait_storecnt 0 + barrier)."""
    a = c["x8ca"]
    hx.atomic_umax64_nr(a, _mcnt_hi(c))
    hx.atomic_add64_nr(a, 1)


@ASTRewriter.transform
def x8c_wait(c, TR, t0=0):
    """(band-mid x8cw) ONE lane (thread t0) waits the layer's x8 counter to reach (epoch << 32) | TR (every row's x8 published: step's
    x8c_count_check asserts each row is counted exactly once), then one acquire; the caller's CTA barrier is the broadcast. Replaces the
    TR row flags' 32-lane poll (site 10). Bounded by park_iters (SITE_X8C)."""
    if c["t"] == t0:
        a = c["x8ca"]
        sb = fx.Int64(-(1 << 63))
        tgt = _mcnt_hi(c) + fx.Int64(TR)
        n = I32(0)
        st_ = I32(0)   # (cN stopcold)
        tgt = hx.hang_cnt(tgt, hx.SITE_X8C, w64=True)   # (cN hangsite, diagnostic)
        v = hx.gload(a, fx.Int64, scope="agent")
        while ((v ^ sb) < (tgt ^ sb)) & (n < I32(hx.park_iters())) & (st_ == I32(0)):
            hx.s_sleep(1)
            n = n + 1
            st_ = hx.stop_cold(st_, n, hx.SITE_X8C)
            v = hx.gload(a, fx.Int64, scope="agent")
        hx.poll_fail_w(n >= I32(hx.park_iters()), hx.SITE_X8C)
        hx.acquire_se()


@ASTRewriter.transform
def _shcnt_wait(c, mi):
    """(cN shcnt) One lane of the down's shared wave waits token group mi's counter to reach (epoch << 32) | SHT (all 72 tiles' act words stored and acknowledged), then one acquire. Bounded by park_iters (site SITE_SHCNT)."""
    if c["l"] == 0:
        a = c["mcnt"] + i64(c["shc0"] + mi) * 8
        sb = fx.Int64(-(1 << 63))
        tgt = _mcnt_hi(c) + fx.Int64(SHT)
        n = I32(0)
        st_ = I32(0)   # (cN stopcold)
        tgt = hx.hang_cnt(tgt, hx.SITE_SHCNT, w64=True)   # (cN hangsite, diagnostic)
        v = hx.gload(a, fx.Int64, scope="agent")
        while ((v ^ sb) < (tgt ^ sb)) & (n < I32(hx.park_iters())) & (st_ == I32(0)):
            hx.s_sleep(1)
            n = n + 1
            st_ = hx.stop_cold(st_, n, hx.SITE_SHCNT)
            v = hx.gload(a, fx.Int64, scope="agent")
        hx.poll_fail_w(n >= I32(hx.park_iters()), hx.SITE_SHCNT)
        hx.acquire_se()


def mid_row(c, ui, p):
    """(udir) the LL MID row of union entry ui, token slot p (slots < TR): 18 blocks of 8 MXFP8 words + its code word, each
    an LL word (8 B, the layer's 32-bit mtag)."""
    return c["mid8"] + (i64(ui * min(c["NP"] // c["topk"], MAXTOK)) + i64(p)) * (NUG * 72)   # (c4) slots a entry: <= MAXTOK


@ASTRewriter.transform
def _peek_if(need, a, p, g):
    """One LL word (payload, tag) at a, re-read (a system-scope load) only where `need` (its tag has not arrived), else the values as they are."""
    if need:
        p, g = hx.peek(a)
    return p, g


@ASTRewriter.transform
def _repoll(pg, a, n, tag):
    """The next round's n LL words at a (+ 8 k): on wide steps only those whose tag has not arrived are read again, at TR <= 8 all of them (the c1 / TP8 loop)."""
    if fx.const_expr(hx.WIDE_STEP):
        return [_peek_if(pg[k][1] != tag, a + i64(8 * k), pg[k][0], pg[k][1]) for k in range(n)]
    return [hx.peek(a + i64(8 * k)) for k in range(n)]


def mid_ll(c, ad, l, dst, dg=None):
    """(plain python, cN c1s1 S1b) mid_ll's form: _mid_ll_lane where the caller's dict carries "midlane" (YF_MIDLANE, SegPlan.midlane; with
    "midok" from _mid_stage's one counter wait), else the original 18-lane poll (_mid_ll0: unchanged, the default build traces exactly it)."""
    if "midlane" in c:
        return _mid_ll_lane(c, ad, l, dst, dg)
    return _mid_ll0(c, ad, l, dst, dg)


@ASTRewriter.transform
def _mid_ll0(c, ad, l, dst, dg=None):
    """(udir) lane l < 18 polls block l of the LL MID row at ad (its 8 words + code word, tag c["mtag"]) -> LDS dst [32 l ..]
    and its e8m0 code -> dst + 640 + l; lanes 18, 19: the down's K pad (zeros, code 1) -- the bytes the global MID row /
    codes had."""
    mt_ = hx.hang_tag(c["mtag"], hx.SITE_MID_LL)   # (cN hangsite, diagnostic: the compared tag)
    hx.mark(330, c["mtag"])   # (wide steps, wave 0) in mid_ll of this layer
    if l < NUG:
        a = ad + i64(l * 72)
        t0 = I64(0)
        pg = [hx.peek(a + i64(8 * k)) for k in range(9)]
        bad = I32(0)
        for k in range_constexpr(9):
            bad = bad | (pg[k][1] != mt_).select(I32(1), I32(0))
        # (cN rxmid) the arrival counter (mcnt, the draft's dm) is only a hint: a word whose tag is not yet there is polled on
        # its own tag (bounded, below) instead of failing at once (SITE_MID_VIS) -- a counter reached does not make every word
        # visible (inF2 ct9: the delivery head + norf stopped at this one-shot, steady state, epoch 3028; the cross-GPU
        # recv_owner showed the same: words late by < 1 ms after their flag, v3.14)
        bo_n = fx.Int32(0)
        plim = _mid_plim(c)   # (cN dmid) the draft's runtime bound
        st_ = I32(0)   # (cN stopcold)
        while (bad != 0) & (t0 < plim) & (st_ == I32(0)):   # (the cold back-off makes a round ~15 us: POLL_ITERS rounds was ~37 min of silence; the back-off loops are bounded by BACKOFF_POLL_ITERS ~22 s)
            t0 = t0 + I64(1)
            hx.s_sleep(1)
            if fx.const_expr(_midlean(c)):   # (cN rxmid2) the lean retry: every word read again (no per-word branch), no back-off state -- the loop the counters now always compile in must not push the step past its SGPR budget (rxmid: TR96 target 216 -> 1072)
                for _ in range_constexpr(4):
                    hx.s_sleep(127)
                pg = [hx.peek(a + i64(8 * k)) for k in range(9)]
            else:
                pg = _repoll(pg, a, 9, c["mtag"])
            bad = I32(0)
            for k in range_constexpr(9):
                bad = bad | (pg[k][1] != mt_).select(I32(1), I32(0))
            if fx.const_expr(not _midlean(c)):
                bo_n = hx.poll_backoff(bo_n)
            st_ = hx.stop_cold64(st_, t0, hx.SITE_MID_LL)
        bad = bad & (st_ == I32(0)).select(I32(1), I32(0))   # (cN stopcold) a loop that left on STOP is not a new failure (the first failure's record stays the cause)
        if fx.const_expr(dg is not None):   # the failure record's extra: the row's (union entry ui, slot pos, wave role wr, token row r) + this lane's block l
            hx.poll_fail_w(bad != 0, hx.SITE_MID_LL, dg | (l << 26))
        else:
            hx.poll_fail_w(bad != 0, hx.SITE_MID_LL)
        hx.lstore(dst + l * 32, fx.Vector.from_elements([pg[k][0] for k in range(4)], I32), align=16)
        hx.lstore(dst + l * 32 + 16, fx.Vector.from_elements([pg[k][0] for k in range(4, 8)], I32), align=16)
        hx.lstore(dst + MROW + l, pg[8][0].to(fx.Int8))
    if (l >= NUG) & (l < KCODES):
        zv = fx.Vector.from_elements([I32(0)] * 4, I32)
        hx.lstore(dst + l * 32, zv, align=16)
        hx.lstore(dst + l * 32 + 16, zv, align=16)
        hx.lstore(dst + MROW + l, I32(1).to(fx.Int8))


def _lowest_lane(m):
    """(plain python) the lowest set lane of a non-zero wave mask m (I32): popc((m & -m) - 1)."""
    return popc((m & (I32(0) - m)) - I32(1))


@ASTRewriter.transform
def _mid_ll_lane(c, ad, l, dst, dg=None):
    """(cN c1s1 S1b, YF_MIDLANE) mid_ll with ONE polling lane: every lane reads its block's 9 LL words once (lanes >= NUG read lane NUG - 1's
    block again: the same lines, no divergent load), right after the entry's arrival counter where the build has it (_mcnt_wait: one lane,
    acquire). All tags in (the common case) -> the same LDS stores as _mid_ll0. A miss: the wave's miss mask (ballot: the wave's own
    broadcast, no LDS round) names the lowest missing lane, and only that lane re-reads its missing words a round; the round after it got
    them every lane still missing re-reads once (a sweep), then the next lowest leads. Polling traffic of a waiting wave: <= 9 SYS words a
    round from one lane (_mid_ll0: 18 lanes x their missing words). Same bound (_mid_plim), the same lean / back-off sleeps, the same STOP
    exit (stop_cold64) and failure record (SITE_MID_LL, dg | lane << 26) per lane still missing. The words, the tag compare and the LDS
    bytes are _mid_ll0's: the staged row is bit-identical."""
    mt_ = hx.hang_tag(c["mtag"], hx.SITE_MID_LL)
    hx.mark(330, c["mtag"])
    lc = fx.min(l, I32(NUG - 1))
    a = ad + i64(lc * 72)
    pg = [hx.peek(a + i64(8 * k)) for k in range(9)]
    bad = I32(0)
    for k in range_constexpr(9):
        bad = bad | (pg[k][1] != mt_).select(I32(1), I32(0))
    bad = (l < NUG).select(bad, I32(0))
    m = ballot(bad != I32(0))
    t0 = I64(0)
    sw = I32(0)   # 1: last round the leader got its words: every lane still missing re-reads once
    bo_n = fx.Int32(0)
    plim = _mid_plim(c)
    strict = "midok" in c   # (behind _mid_cnt_bcast) a miss past a reached counter is still re-read by one lane (§56.16: a word can trail its counter); ran out -> SITE_MID_VIS
    st_ = I32(0)
    while (m != I32(0)) & (t0 < plim) & (st_ == I32(0)):
        t0 = t0 + I64(1)
        hx.s_sleep(1)
        if fx.const_expr(_midlean(c)):
            for _ in range_constexpr(4):
                hx.s_sleep(127)
        lead = _lowest_lane(m)
        me = (bad != I32(0)) & ((l == lead) | (sw != I32(0)))
        if fx.const_expr(_midlean(c)):   # (as _mid_ll0's lean retry: all 9 words of a polling lane, one condition -- no per-word tag branch)
            pg = [_peek_if(me, a + i64(8 * k), pg[k][0], pg[k][1]) for k in range(9)]
        else:
            pg = [_peek_if(me & (pg[k][1] != mt_), a + i64(8 * k), pg[k][0], pg[k][1]) for k in range(9)]
        bad = I32(0)
        for k in range_constexpr(9):
            bad = bad | (pg[k][1] != mt_).select(I32(1), I32(0))
        bad = (l < NUG).select(bad, I32(0))
        m2 = ballot(bad != I32(0))
        sw = (((m2 >> lead) & I32(1)) == I32(0)).select(I32(1), I32(0))
        m = m2
        if fx.const_expr(not _midlean(c)):
            bo_n = hx.poll_backoff(bo_n)
        st_ = hx.stop_cold64(st_, t0, hx.SITE_MID_LL)
    bad = bad & (st_ == I32(0)).select(I32(1), I32(0))
    if fx.const_expr(strict):   # a miss behind a reached counter: the visibility failure (one read, no poll); else the poll's own
        dge = I32(0) if dg is None else dg
        hx.poll_fail_w((bad != 0) & (c["midok"] != I32(0)), hx.SITE_MID_VIS, dge | (l << 26))
        hx.poll_fail_w((bad != 0) & (c["midok"] == I32(0)), hx.SITE_MID_LL, dge | (l << 26))
    elif fx.const_expr(dg is not None):
        hx.poll_fail_w(bad != 0, hx.SITE_MID_LL, dg | (l << 26))
    else:
        hx.poll_fail_w(bad != 0, hx.SITE_MID_LL)
    if l < NUG:
        hx.lstore(dst + l * 32, fx.Vector.from_elements([pg[k][0] for k in range(4)], I32), align=16)
        hx.lstore(dst + l * 32 + 16, fx.Vector.from_elements([pg[k][0] for k in range(4, 8)], I32), align=16)
        hx.lstore(dst + MROW + l, pg[8][0].to(fx.Int8))
    if (l >= NUG) & (l < KCODES):
        zv = fx.Vector.from_elements([I32(0)] * 4, I32)
        hx.lstore(dst + l * 32, zv, align=16)
        hx.lstore(dst + l * 32 + 16, zv, align=16)
        hx.lstore(dst + MROW + l, I32(1).to(fx.Int8))


@ASTRewriter.transform
def sh_act_q8(c, r, l, sm):
    """(the down's shared wave) lane l < 18: block l of row r's shared act (16 LL words: tiles 4 l .. 4 l + 3) polled,
    then ug_epilogue's MXFP8 of the 32 values (same amax / e8m0 / cvt) -> LDS SHAL [32 l ..] + code SHAL + 640 + l;
    lanes 18, 19: the down's K pad (zeros, code 1)."""
    sh_act_q8_to(c, r, l, sm + SHAL)


@ASTRewriter.transform
def sh_act_q8_to(c, r, l, dst):
    """sh_act_q8 with the LDS row at dst (sh_act_q8: dst = sm + SHAL; the union down stages its rows' shared act elsewhere)."""
    mt_ = hx.hang_tag(c["mtag"], hx.SITE_SH_ACT)   # (cN hangsite, diagnostic: the compared tag)
    if l < NUG:
        ad = c["shact"] + i64(r * SHW + l * 16) * 8
        t0 = I64(0)
        pg = [hx.peek(ad + i64(8 * k)) for k in range(16)]
        bad = I32(0)
        for k in range_constexpr(16):
            bad = bad | (pg[k][1] != mt_).select(I32(1), I32(0))
        # (cN rxmid) the shared-act counter (shcnt) is only a hint: a word whose tag is not yet there is polled on its own tag
        # (bounded) instead of failing at once (SITE_SH_VIS)
        bo_n = fx.Int32(0)
        st_ = I32(0)   # (cN stopcold)
        while (bad != 0) & (t0 < I64(hx.BACKOFF_POLL_ITERS if hx.WIDE_STEP else hx.POLL_ITERS)) & (st_ == I32(0)):
            t0 = t0 + I64(1)
            hx.s_sleep(1)
            st_ = hx.stop_cold64(st_, t0, hx.SITE_SH_ACT)
            if fx.const_expr(_midlean(c)):   # (cN rxmid2) the lean retry, as mid_ll's
                for _ in range_constexpr(4):
                    hx.s_sleep(127)
                pg = [hx.peek(ad + i64(8 * k)) for k in range(16)]
            else:
                pg = _repoll(pg, ad, 16, c["mtag"])
            bad = I32(0)
            for k in range_constexpr(16):
                bad = bad | (pg[k][1] != mt_).select(I32(1), I32(0))
            if fx.const_expr(not _midlean(c)):
                bo_n = hx.poll_backoff(bo_n)
        hx.poll_fail_w((bad != 0) & (st_ == I32(0)), hx.SITE_SH_ACT)
        v = []
        for k in range_constexpr(16):
            wd = pg[k][0]
            v.append((wd << 16).bitcast(F32))
            v.append((wd & I32(-65536)).bitcast(F32))
        am = F32(0.0)
        for e in range_constexpr(32):
            am = fx.max(am, abs(v[e]))
        code = e8m0_of(am)
        words = q8words(v, inv_pow2(code))
        hx.lstore(dst + l * 32, fx.Vector.from_elements(words[:4], I32), align=16)
        hx.lstore(dst + l * 32 + 16, fx.Vector.from_elements(words[4:], I32), align=16)
        hx.lstore(dst + MROW + l, code.to(fx.Int8))
    if (l >= NUG) & (l < KCODES):
        zv = fx.Vector.from_elements([I32(0)] * 4, I32)
        hx.lstore(dst + l * 32, zv, align=16)
        hx.lstore(dst + l * 32 + 16, zv, align=16)
        hx.lstore(dst + MROW + l, I32(1).to(fx.Int8))


@ASTRewriter.transform
def x8_flag(c, r):
    """(c4, TR > 14) x8_self already wrote this CTA's rows to the global x8 / xs: the row's LL flag only (the union UG's B rows)."""
    t = c["t"]
    hx.wait_storecnt0()
    hx.bar()
    if t == 0:
        hx.put(c["xflag"] + i64(r) * 8, I32(0), c["xtag"])
        if fx.const_expr("x8ca" in c):   # (band-mid x8cw) as x8_pub
            _x8c_arrive(c)


@ASTRewriter.transform
def x8_pub(c, r, lr=0):
    """CTA (r, 0), or a shared CTA (x8_self: every row, LDS row lr = r): its LDS x8 row lr -> the global x8 row r
    (fx8 / fxs) + the row's LL flag (the union UG's B rows)."""
    t = c["t"]
    X8LS_ = X8LS_FN(c.get("TR", 6))   # (c2) the codes' LDS offset (c1: 250720)
    if t < 160:
        v0 = hx.lload(c["sm"] + X8LO + lr * H + t * 32, I32, 4, align=16)
        v1 = hx.lload(c["sm"] + X8LO + lr * H + t * 32 + 16, I32, 4, align=16)
        hx.stx_dev(c["x8"] + i64(r * H + t * 32), v0)
        hx.stx_dev(c["x8"] + i64(r * H + t * 32 + 16), v1)
    if t < 40:   # the 160 codes as 40 words
        hx.stx_dev(c["xs"] + i64(r * (H // 32) + t * 4), hx.lload(c["sm"] + X8LS_ + lr * (H // 32) + t * 4, I32))
    hx.wait_storecnt0()
    hx.bar()
    if t == 0:
        hx.put(c["xflag"] + i64(r) * 8, I32(0), c["xtag"])
        if fx.const_expr("x8ca" in c):   # (band-mid x8cw) the row's arrival on the layer's x8 counter word (the x8 waits poll ONE word)
            _x8c_arrive(c)


UDIR_NP_MAX = NPCAP  # (c16: NPCAP picks; 288 up to a 48-row serve config) (c4+) picks of the step (c1: 64, c2: 96, c4: 144, c8: 288 = O_PID): up to nine 32-lane pick chunks


def udir_layers(c):
    """(c4) Token chunks (layers) of an expert's union entries: an expert has up to TR picks, an entry (a WMMA N tile) holds
    MAXTOK = 16 of them, so TR > 16 gives a hot expert more entries -- entry k of an expert = its picks 16 k .. 16 k + 15.
    1 up to 16 rows (c1 / c2: one entry an expert, the code as it was)."""
    return max(1, -(-(c["NP"] // c["topk"]) // MAXTOK))


def udir_ok(TR, NP):
    """(c1) the union read straight from the top-k's counts / picks (no moe_union, no sorted lists): the picks fit the lane
    chunks (c2: three; c4: five). (c4) An expert with more than MAXTOK picks is several union entries (udir_layers), no
    overflow chunk. Up to 15 rows a wave is idle in the top-k (it waits the x8 row flags there; udir_wait_wave), else
    wave 0 waits them past the top-k."""
    return NP <= UDIR_NP_MAX


def udir_wait_wave(TR):
    """The wave that waits the x8 row flags of the UG's entry: wave 7 (idle in the top-k) while a wave is idle (c1 / c2), else 0."""
    return 7 if TR < 8 * PASSES(TR) else 0


def ug_rounds(NP):
    """(c2) Rounds of a routed CTA's UG groups: a CTA i takes the groups [U i / 240, U (i + 1) / 240) of U = 18 x (union entries
    <= NP) -- up to ceil(18 NP / 240) of them, 2 a round (c1, NP 36: 3 groups, 2 rounds)."""
    return max(2, -(-(-(-NUG * NP // CTAS_R)) // 2))


def ug_slot(rd):
    """The LDS slot of round rd's amax words (O_RED8 + 1024 slot; 2048.. holds the counters / the helpers' tags: skipped)."""
    return rd if rd < 2 else rd + 1


UGA2 = UGT_R2 + 2 * UGT_WB   # (c4; c16: 102528 at NPCAP 288, moves with R2) LDS: the amax words of the 16-wave CTA's rounds >= 2 (two slots of 1024 B, alternating): the TDM rings of waves 3 / 4
                # (ug_body1t: UGT_R2 = 69760, 16 KB each) cover [O_RED8 + 2176, UGA2), where ug_slot's slots 3.. of rounds >= 2 landed


def ug_amax(sm, rd, u16):
    """Byte address of round rd's amax words (a CTA barrier between rounds: two alternating slots are enough, a slot is read
    before the barrier of the round after it, and written again only past it)."""
    if u16 and rd >= 2:
        return sm + UGA2 + ((rd - 2) % 2) * 1024
    return sm + O_RED8 + ug_slot(rd) * 1024


def uni_masks(c):
    """(udir) the routed union as lane masks (wave-uniform): chunk cc = experts 32 cc + l with a pick (O_CNT > 0), every
    chunk's count issued first; their popcounts (the shared pseudo-experts / overflow chunks not in the union).
    (c4) With udir_layers > 1 the list goes on layer-major: layer k's chunk cc = the experts with more than 16 k picks."""
    sm, l = c["sm"], c["l"]
    cns = [hx.lload(sm + O_CNT + (cc * 32 + l) * 4, I32) for cc in range(c.get("rne", NE) // 32)]
    ms = [ballot(cn > 0) for cn in cns]
    for k in range(1, udir_layers(c)):
        ms += [ballot(cn > MAXTOK * k) for cn in cns]
    nr = I32(0)   # (cN pcsfly) the union's entry count: the masks' popcounts summed in list order; the popcounts themselves are NOT held (uni_find recomputes popc(ms[cc]): 12 x nl fewer live SGPRs)
    for m in ms:
        nr = nr + popc(m)
    return ms, nr


def uni_picks(c):
    """(udir) the top-k's pick ids (O_PID) in lane chunks: pick l + 32 k."""
    sm, l, NP = c["sm"], c["l"], c["NP"]
    return [hx.lload(sm + O_PID + fx.min(l + 32 * k, I32(NP - 1)) * 4, I32) for k in range((NP + 31) // 32)]


def union_fp(c):
    """(wide-step diagnostic) two wave-uniform fingerprints of this CTA's union state: the pick ids (O_PID) and the per-expert counts (O_CNT), weighted by index; the host compares them across CTAs / ranks and producer vs consumer."""
    sm, l, NP = c["sm"], c["l"], c["NP"]
    h1 = I32(0)
    for k in range_constexpr((NP + 31) // 32):
        h1 = h1 * 31 + hx.lload(sm + O_PID + fx.min(l + 32 * k, I32(NP - 1)) * 4, I32) * (l + 32 * k + 1)
    h2 = I32(0)
    for cc in range_constexpr(c.get("rne", NE) // 32):
        h2 = h2 * 17 + hx.lload(sm + O_CNT + (cc * 32 + l) * 4, I32) * (l + 32 * cc + 1)
    return _rv_wmax(h1 & I32(0x7FFFFFFF)), _rv_wmax(h2 & I32(0x7FFFFFFF))


def uni_find(ms, ui, l, nch=None):
    """(udir) union entry ui (uniform; experts in id order, as moe_union lists them) -> its expert: the chunk holding
    it by the scalar prefix counts, then its (ui - base)-th set lane (one ballot of the matching lane).
    (c4) nch = the chunks a layer (ms is layer-major): also returns the entry's layer (its picks 16 lay ..)."""
    base = I32(0)
    msel = I32(0)
    bsel = I32(0)
    csel = I32(0)
    lsel = I32(0)
    for cc in range_constexpr(len(ms)):
        pcc = popc(ms[cc])   # (cN pcsfly) the chunk's count, recomputed from its mask (the value uni_masks used to hold)
        inn = (ui >= base) & (ui < base + pcc)
        msel = inn.select(ms[cc], msel)
        bsel = inn.select(base, bsel)
        csel = inn.select(I32(32 * (cc if nch is None else cc % nch)), csel)
        if nch is not None:
            lsel = inn.select(I32(cc // nch), lsel)
        base = base + pcc
    hit = (((msel >> l) & 1) != 0) & (mbcnt(msel) == ui - bsel)
    e = csel + popc(ballot(hit) - 1)
    return e if nch is None else (e, lsel)


def _uni_rank(mm, cn, r):
    """The r-th (0-based, r < the picks) set pick over the chunks of ballots mm (popcounts cn): the chunk by prefix counts, then the bit by a popcount bisection (window [pos, pos + 2w): the low half's count c; r - base >= c -> the high half). (kfin8 yf_perf96_unipick)"""
    cum = I32(0)
    msel = I32(0)
    bsel = I32(0)
    csel = I32(0)
    for k in range_constexpr(len(mm)):
        inn = (r >= cum) & (r < cum + cn[k])
        msel = inn.select(mm[k], msel)
        bsel = inn.select(cum, bsel)
        csel = inn.select(I32(32 * k), csel)
        cum = cum + cn[k]
    s_ = r - bsel
    pos = I32(0)
    for w_ in (16, 8, 4, 2, 1):
        cw = popc((msel >> pos) & I32((1 << w_) - 1))
        hi = s_ >= cw
        s_ = hi.select(s_ - cw, s_)
        pos = hi.select(pos + w_, pos)
    return csel + pos


@ASTRewriter.transform
def uni_pick(c, e, pid, TR, lay=None):
    """(udir) expert e's picks (pick order = moe_union's sorted list): its count n and lane token slot tl's pick (the tl-th;
    slots tl >= n: the first, as the list's padding read), scalar. (upc) each matching lane writes its pick index at its
    rank among the matches (mbcnt of the ballot) into a per-wave LDS scratch (O_RED8 + 128 w, the UG's amax words, free
    until the K loop ends), and lane tl reads word tl: one LDS round trip instead of a lowest-set-bit loop.
    (c4) lay (layer, uniform; None: one layer): the entry holding the picks 16 lay .. 16 lay + 15 -- n is the entry's count,
    slot tl its (16 lay + tl)-th pick, the padding its first: the scatter keeps the matches of rank [16 lay, 16 lay + 16)
    (rank - 16 lay as the word), so an expert with more than 16 picks (TR > 16) is several entries as before."""
    l, NP = c["l"], c["NP"]
    tl = l % 16
    scr = c["sm"] + O_RED8 + c["w"] * 128   # (before the ballots, as the head orders it: the TR <= 8 code is the head's, op for op)
    mm = [ballot((pid[k] == e) & (l + 32 * k < NP)) for k in range(len(pid))]
    if fx.const_expr(NP // c["topk"] > 8):   # wide steps: a rank select (no LDS scratch). The scatter below parks its words in O_RED8 + 128 w = the UG's round-0 / helper amax slots: in the multi-round UG (TR > 8: rounds past the second on the main waves)
        cn = [popc(m) for m in mm]            # a fast wave's next-round scatter overwrote a quad-mate's amax word before it was read. TR <= 8 keeps the head's scatter (one round).
        n = I32(0)
        for x_ in cn:
            n = n + x_
        lb = I32(0) if lay is None else lay * MAXTOK
        p0 = _uni_rank(mm, cn, lb)
        pk = _uni_rank(mm, cn, lb + tl)
        n = n - lb
        return fx.min(n, I32(MAXTOK)), (tl < n).select(pk, p0)
    n = I32(0)
    for m in mm:
        n = n + popc(m)
    base = I32(0)
    lb = I32(0) if lay is None else lay * MAXTOK
    for k in range_constexpr(len(pid)):
        mt = (pid[k] == e) & (l + 32 * k < NP)
        rk = base + mbcnt(mm[k])
        if mt & (rk >= lb) & (rk < lb + I32(16)):
            hx.lstore(scr + (rk - lb) * 4, l + 32 * k)
        base = base + popc(mm[k])
    llvm.inline_asm(None, [], "s_wait_dscnt 0x0", "~{memory}", has_side_effects=True)
    n = n - lb
    p0 = (n > 0).select(hx.lload(scr, I32), I32(0))
    pk = hx.lload(scr + tl * 4, I32)
    pk = (tl < n).select(pk, p0)
    return fx.min(n, I32(MAXTOK)), pk


def uni_entry_lz(c, ms, ui, l, pid, TR):
    """(cN lazy; a plain python function, NOT AST-rewritten: the const_expr pair it replaces failed to trace inside a dynamic if -- 'cannot evaluate dynamic Boolean as Python bool') uni_entry with the masks either held (ms) or, c["lazy"], re-derived here from an
    opaque lane (so the compiler cannot share them with the caller's uni_masks). pid: the pick chunks, or None (then uni_picks of the lane-opaque dict, as dn_union reads them after the find)."""
    if c.get("lazy", False):
        cu = dict(c, l=hx.opaque_v(fx.thread_idx.x) % 32)
        ms1, _nr1 = uni_masks(cu)
        return uni_entry(cu, ms1, ui, cu["l"], (lambda: uni_picks(cu)) if pid is None else pid, TR)
    return uni_entry(c, ms, ui, l, (lambda: uni_picks(c)) if pid is None else pid, TR)


def uni_entry(c, ms, ui, l, pid, TR):
    """(udir) union entry ui (uniform) -> its expert e, its pick count n (<= MAXTOK) and lane token slot tl's pick pk
    (uni_find + uni_pick; c4: with the entry's layer when an expert has several entries). pid: the pick chunks, or a
    function reading them (after the find, where the c1 code reads them)."""
    nl = udir_layers(c)
    if nl == 1:
        e = uni_find(ms, ui, l)
        n, pk = uni_pick(c, e, pid() if callable(pid) else pid, TR)
    else:
        e, lay = uni_find(ms, ui, l, len(ms) // nl)
        n, pk = uni_pick(c, e, pid() if callable(pid) else pid, TR, lay)
    return e, n, pk


def uni_pos(c, e, p):
    """(udir) pick p (expert e): its union entry ui (the experts with a pick and a smaller id) and its token slot pos
    (the expert's picks before p) -- moe_union's O_UNI / O_LST positions. (l opaque: no address shared with the UG's
    union reads, live across its K loop)
    (c4) udir_layers > 1: the pick's entry is its expert's entry of layer (picks before p) // 16 (the entries of layer k are
    listed past the layers before it, as uni_masks), its slot the picks before p mod 16."""
    sm, NP = c["sm"], c["NP"]
    l = hx.opaque_v(fx.thread_idx.x) % 32
    c = dict(c, l=l)
    nl = udir_layers(c)
    if nl == 1:
        ui = I32(0)
        for cc in range_constexpr(c.get("rne", NE) // 32):
            ui = ui + popc(ballot((hx.lload(sm + O_CNT + (cc * 32 + l) * 4, I32) > 0) & (I32(32 * cc) + l < e)))
        pid = uni_picks(c)
        pos = I32(0)
        for k in range_constexpr(len(pid)):
            pos = pos + popc(ballot((pid[k] == e) & (l + 32 * k < p)))
        return ufl(ui), ufl(pos)
    pid = uni_picks(c)
    pos = I32(0)
    for k in range_constexpr(len(pid)):
        pos = pos + popc(ballot((pid[k] == e) & (l + 32 * k < p)))
    cns = [hx.lload(sm + O_CNT + (cc * 32 + l) * 4, I32) for cc in range(c.get("rne", NE) // 32)]
    pos = ufl(pos)
    lay = pos // MAXTOK
    ui = I32(0)
    base = I32(0)
    for k in range_constexpr(nl):
        less = I32(0)
        for cc in range_constexpr(len(cns)):
            less = less + popc(ballot((cns[cc] > MAXTOK * k) & (I32(32 * cc) + l < e)))
            nk = popc(ballot(cns[cc] > MAXTOK * k))
            tot = nk if cc == 0 else tot + nk
        ui = (lay == k).select(base + less, ui)
        base = base + tot
    return ufl(ui), pos - lay * MAXTOK


# ---- (ugc) the routed UG's group-slot cache (width plan wg_ugc; target, rows >= ugc_min) ------------------------------------------
# A main wave derived its group's union entry (uni_masks + uni_find + uni_pick: 2.2-2.7 us a loop round, 4.3-5.2 the first one; loopback ugst1)
# every round, and the 4 waves of a group derived the same one. Under the striped map (TR > 48) a CTA's groups i + 240 s sit in a different
# entry every round, so nothing repeats ACROSS rounds; the waste is the 4x within a round and the serial derivation in every round. The cache
# derives 8 group slots at once (one a main wave) in round 0 (this round's 2 + rounds 2..4's 6) and in rounds 5, 9, 13, .. (rounds rd .. rd + 3),
# each block followed by a main-wave barrier (bar_lds); a round reads its group's (e, n, pk) from LDS. Same calls, same LDS inputs (O_CNT /
# O_PID, constant through the UG): the same values bit for bit; no new wait (one more main-wave barrier a block), the MID protocol untouched.
# LDS: UGC_POS slots of UGC_STR bytes in O_CNT2 (the legacy moe_union's overflow counters: unused on the udir path; union_init's zeroing is
# before the UG). Slot s's position: s < 2 -> s (round 0), s >= 4 -> 2 + (s - 4) % 8 (a ring of 8: a block overwrites the previous block's
# positions only past the barrier that ends the previous block's last round). Word 0: e | n << 9, words 1..16: pk of token slot 0..15.
UGC_OFF, UGC_POS, UGC_STR = O_CNT2, 10, 72
assert UGC_POS * UGC_STR <= NE * 4 and NE <= 512 and MAXTOK < (1 << 23), ("ugc: the slot cache must fit O_CNT2; e in 9 bits", UGC_POS * UGC_STR, NE)


def _ugc_s0(c):
    """(ugc, plain python) main wave w's slot in the round-0 block: waves 0 / 4 -> slots 0 / 1 (this round's groups), waves 1..3 -> 4..6, 5..7 -> 7..9 (rounds 2..4)."""
    w = ufl(c["w"])
    q = w % 4
    return (q == 0).select(w // 4, I32(3) * (w // 4) + q + 3)


def _ugc_addr(c, s):
    """(ugc, plain python) LDS byte address of group slot s's cache position."""
    pos = (s < 2).select(s, I32(2) + ((s - 4) & I32(7)))
    return c["sm"] + UGC_OFF + pos * UGC_STR


def _ugc_put(c, s, e, n, pk):
    """(ugc, plain python) slot s <- (e, n, pk): ONE LDS store a lane -- lanes 0..15 their token slot's pick (word 1 + l), lanes 16..31 the
    scalar word e | n << 9 (word 0; 16 lanes, one value). No branch (a plain python helper: no dynamic if)."""
    a = _ugc_addr(c, s)
    lo = hx.opaque_v(fx.thread_idx.x) % 32
    lw = lo < 16
    hx.lstore(lw.select(a + I32(4) + lo * 4, a), lw.select(pk, e | (n << 9)))


def _ugc_get(c, s):
    """(ugc, plain python) slot s's (e, n, pk) (pk of this lane's token slot l % 16)."""
    a = _ugc_addr(c, s)
    en = ufl(hx.lload(a, I32))
    pk = hx.lload(a + I32(4) + (c["l"] % 16) * 4, I32)
    return en & I32(511), en >> 9, pk


# ---- (uet) one union entry table a layer (UNI_ENT, dn-queue's _dnq_ent_build), built by the 8 main waves at the UG's entry ------------------------
# Every consumer of the main waves (ug_union's rounds, ugc's blocks, dn_union / dn_union_q) reads entry ui's expert / layer from LDS and runs
# uni_pick only: no uni_masks / uni_find per lookup and no 12 x udir_layers masks (and their popcounts) held across the UG's setup (sgpr-budget:
# the masks + popc prefix = 35-70 live SGPRs at TR42/48). The helpers' round (alongside the main waves' round 0: the table is not ready)
# derive their one entry by a streaming find (uni_count_stream / uni_entry_stream: a chunk's mask made and dropped at once). Same entries,
# same picks, bit for bit (the table is uni_find's order; uni_pick unchanged).
def _uet_build(c):
    """(uet, plain python; the 8 main waves) the layer's entry table + count word (UNI_NW), then a main-wave barrier. Returns the count."""
    nr = _dnq_ent_build(c, UNI_ENT)
    hx.lstore(c["sm"] + UNI_NW, nr)   # (every lane of every main wave: one value)
    hx.bar_lds()
    return nr


def _uet_chk(c, ui, e, n, pk, TR):
    """(DIAGNOSTIC uet_chk) the table's entry against the per-lookup derivation (uni_masks + uni_entry, an opaque lane) and the count word
    against a streaming count: any lane differing -> STOP (site 15, extra 0xE7 << 24 | ui)."""
    cu = dict(c, l=hx.opaque_v(fx.thread_idx.x) % 32)
    ms2, nr2 = uni_masks(cu)
    e2, n2, pk2 = uni_entry(cu, ms2, ui, cu["l"], lambda: uni_picks(cu), TR)
    nw = ufl(hx.lload(c["sm"] + UNI_NW, I32))
    tl = cu["l"] % 16
    hx.poll_fail_w((e2 != e) | (n2 != n) | ((tl < n) & (pk2 != pk)) | (nw != nr2), hx.SITE_DN_DY, I32(0xE7 << 24) | ui)


def _uet_get(c, ui, TR):
    """(uet, plain python) entry ui from the table (+ uni_pick), checked against the derivation in a uet_chk build."""
    e, n, pk = _dnq_entry(c, ui, TR)
    if "uetchk" in c:
        _uet_chk(c, ui, e, n, pk, TR)
    return e, n, pk


def _ug_entry(c, ms, ui, l, pid, TR):
    """(plain python) union entry ui -> (e, n, pk): the table (uet) or uni_entry_lz (ms / pid as the caller holds them)."""
    if "uet" in c:
        return _uet_get(c, ui, TR)
    return uni_entry_lz(c, ms, ui, l, pid, TR)


def _ug_entry_re(c, ui, TR):
    """(plain python) union entry ui re-derived where nothing of the union is held (an opaque lane): the table (uet) or uni_masks + uni_entry."""
    if "uet" in c:
        return _uet_get(c, ui, TR)
    cu = dict(c, l=hx.opaque_v(fx.thread_idx.x) % 32)
    ms1, _nr1 = uni_masks(cu)
    return uni_entry(cu, ms1, ui, cu["l"], lambda: uni_picks(cu), TR)


def uni_count_stream(c):
    """(uet, the helpers) uni_masks' entry count with each chunk's mask made and dropped at once (an opaque lane: nothing shared with other union reads)."""
    sm = c["sm"]
    l = hx.opaque_v(fx.thread_idx.x) % 32
    nch = c.get("rne", NE) // 32
    cns = [hx.lload(sm + O_CNT + (cc * 32 + l) * 4, I32) for cc in range(nch)]
    nr = I32(0)
    for k in range_constexpr(udir_layers(c)):
        for cc in range_constexpr(nch):
            nr = nr + popc(ballot(cns[cc] > MAXTOK * k))
    return nr


def uni_entry_stream(c, ui, TR):
    """(uet, the helpers) uni_entry (uni_masks + uni_find + uni_pick) for one entry ui with the chunk masks made and dropped one at a time:
    the same running prefix / select as uni_find over the same layer-major chunk list -- the same e / layer, bit for bit."""
    sm = c["sm"]
    cu = dict(c, l=hx.opaque_v(fx.thread_idx.x) % 32)
    l = cu["l"]
    nl = udir_layers(c)
    nch = c.get("rne", NE) // 32
    cns = [hx.lload(sm + O_CNT + (cc * 32 + l) * 4, I32) for cc in range(nch)]
    base = I32(0)
    msel = I32(0)
    bsel = I32(0)
    csel = I32(0)
    lsel = I32(0)
    for k in range_constexpr(nl):
        for cc in range_constexpr(nch):
            m = ballot(cns[cc] > MAXTOK * k)
            pcc = popc(m)
            inn = (ui >= base) & (ui < base + pcc)
            msel = inn.select(m, msel)
            bsel = inn.select(base, bsel)
            csel = inn.select(I32(32 * cc), csel)
            lsel = inn.select(I32(k), lsel)
            base = base + pcc
    hit = (((msel >> l) & 1) != 0) & (mbcnt(msel) == ui - bsel)
    e = csel + popc(ballot(hit) - 1)
    if nl == 1:
        n, pk = uni_pick(cu, e, uni_picks(cu), TR)
    else:
        n, pk = uni_pick(cu, e, uni_picks(cu), TR, lsel)
    return e, n, pk


@ASTRewriter.transform
def ug_union(c, i, TR):
    """Routed CTA i (0..239): union groups [U i / 240, U (i + 1) / 240) (U = routed union entries x 18): 2 groups a
    round (waves 0..3 / 4..7, tile w % 4, full K), B = the expert's picks' x8 rows (global, after the TR row flags);
    the group epilogue -> MID slot ui (token slots = the expert's pick list), one LL flag (ui, g).
    c["udir"] (udir_ok): the top-k's barrier is the entry (the x8 row flags waited by an idle top-k wave before it), a
    wave's groups straight from the counts / picks (uni_find / uni_pick, scalar; no moe_union) -- the same ui / slots,
    bit for bit. c["u16"] (udir, the 16-wave CTA): the first round only -- a CTA's third / fourth group runs on the
    helpers alongside it (ug_union_help), not in a cold second round after it."""
    w, l, sm = c["w"], c["l"], c["sm"]
    tl = l % 16
    UD = "udir" in c
    U16 = "u16" in c
    assert UD or not U16
    if fx.const_expr(UD and "uet" in c):   # (uet) the layer's entry table, built here by the 8 main waves; no masks / pick chunks held
        nr = _uet_build(c)
        ms = None
        pid = None
        U = nr * NUG
    elif fx.const_expr(UD):
        ms, nr = uni_masks(c)   # (cN lazy, c["lazy"]: TR >= lazy_min) only the entry total is kept here; the masks are re-derived where the first round's entry needs them (an opaque lane: not shared with this call, so not held across the setup); below lazy_min the masks are held, as before
        pid = uni_picks(c)
        U = nr * NUG
    else:
        hx.wait_flags(c["xflag"], TR, c["xtag"], w, l, 10)
        hx.bar()
        nuni = ufl(hx.lload(sm + O_NUNI, I32))
        U = dn_nuni(c, nuni) * NUG
    if fx.const_expr(c.get("ktop", TOPK) != TOPK):   # (S5 h24) draft: U <= 240 -> CTA i does group i (packed)
        pkd = U <= I32(CTAS_R)
        u0 = pkd.select(fx.min(i, U), (U * i) // (CTAS_R))
        u1 = pkd.select(fx.min(i + 1, U), (U * (i + 1)) // (CTAS_R))
    else:
        u0 = (U * i) // (CTAS_R)
        u1 = (U * (i + 1)) // (CTAS_R)
    if fx.const_expr(UD):
        wq = ufl(w // 4)
        if fx.const_expr(hx.DIAG):
            hx.diag_word(6400, nr | (u0 << 9) | ((u1 - u0) << 20))
            _f1, _f2 = union_fp(c)
            hx.diag_word(12288, _f1)   # (wide steps) the producer's union fingerprints
            hx.diag_word(13312, _f2)   # (wide steps) the host's failure report: this CTA's union size, first group and group count
    NP_ = c.get("NP", TR * c.get("ktop", TOPK))
    UGR = ug_rounds(NP_)   # (c2) rounds a CTA's groups need (2 up to 53 union entries)
    RDL = [0] + list(range(2, UGR)) if U16 else list(range(UGR))   # (udir 16-wave: round 1 is the helpers')
    LOOPR = UD and U16 and TR > 12 and UGR > 2   # (cN ugloop) rounds >= 2 as ONE runtime loop (the fin1 TR96 ELF held ~20 unrolled copies of the round-2 union re-read, ~38k instructions and half of the SGPR lane spills)
    if LOOPR:
        RDL = [0]
    UGC = LOOPR and "ugc" in c   # (ugc, width plan wg_ugc: the target's group-slot cache, compiled in with both paths; c["ugc"] the lflags switch UGCSW; only the runtime-loop UG has rounds past the first two)
    for ri_ in range_constexpr(len(RDL)):
        rd = RDL[ri_]
        G = _ug_G(c, u0, i, rd * 2 + w // 4)
        lim = _ug_lim(c, u1, U)
        live = G < lim
        Gc = fx.max(fx.min(G, lim - 1), I32(0))
        ui = Gc // NUG
        g = Gc % NUG
        if fx.const_expr(UD and rd == 0 and UGC):   # (ugc; c["ugc"] = the runtime switch, lflags UGCSW: both paths in the ELF) the round-0 block: each main wave derives ONE group slot's entry
            e = I32(0)                               # (slot _ugc_s0(w)): this round's two groups (waves 0 / 4) and the loop rounds 2..4's six (waves 1..3 / 5..7) -- the same uni_entry_lz call,
            n = I32(0)                               # another ui; LDS slot cache, a main-wave barrier, then every wave reads its own group's (e, n, pk): the values the per-wave derivation
            pk = I32(0)                              # gave, bit for bit (4 waves derived the same entry before)
            if c["ugc"]:
                sw = _ugc_s0(c)
                Gw = _ug_G(c, u0, i, sw)
                if Gw < lim:
                    e_w, n_w, pk_w = _ug_entry(c, ms, fx.max(fx.min(Gw, lim - 1), I32(0)) // NUG, l, pid, TR)
                    _ugc_put(c, sw, e_w, n_w, pk_w)
                    hx.diag_entry(Gw // NUG, e_w | (n_w << 9))   # the pick count this producer used for union entry ui
                hx.bar_lds()
                if live:
                    e, n, pk = _ugc_get(c, wq)
            else:   # (switch off: the per-wave derivation, as below)
                e, n, pk = _ug_entry(c, ms, fx.max(fx.min(_ug_G(c, u0, i, wq), lim - 1), I32(0)) // NUG, l, pid, TR)
                if live:
                    hx.diag_entry(ui, e | (n << 9))
            ex = i64(e)
            hx.diag_word(7424, e | (n << 9))   # (wide steps) wave 0's first group: its expert and pick count
        elif fx.const_expr(UD and rd == 0):
            e, n, pk = _ug_entry(c, ms, fx.max(fx.min(_ug_G(c, u0, i, wq), lim - 1), I32(0)) // NUG, l, pid, TR)
            ex = i64(e)
            hx.diag_word(7424, e | (n << 9))   # (wide steps) wave 0's first group: its expert and pick count
            if live:
                hx.diag_entry(ui, e | (n << 9))   # the pick count this producer used for union entry ui
        elif fx.const_expr(UD):   # (the rare second round: the union re-read only if live, l opaque -- nothing of
            e = I32(0)            # the first round's union live across its UG)
            n = I32(0)
            pk = I32(0)
            if hx.unlikely(live):
                e, n, pk = _ug_entry_re(c, fx.max(fx.min(_ug_G(c, u0, i, 2 * rd + wq), lim - 1), I32(0)) // NUG, TR)
                hx.diag_entry(ui, e | (n << 9))
            ex = i64(e)
        else:
            e = hx.lload(sm + O_UNI + ui * 4, I32)
            n = fx.min(hx.lload(sm + O_CNT + e * 4, I32), I32(MAXTOK))
            pk = hx.lload(sm + O_LST + (e * MAXTOK + (tl < n).select(tl, I32(0))) * 4, I32)
            ex = i64(pslot(e, sm))
        acc1 = fx.Vector.filled(8, 0.0, F32)
        if (hx.unlikely(live) if rd >= 1 else live):   # (c1 code size: a second round is rare, off the hot path)
            if fx.const_expr(U16):   # (ugt) the main waves' A by TDM through their LDS rings
                acc1 = ug_body1t(c, pk, c["w13"] + ex * W13_E + i64(g) * (4 * W13_TS), c["s13"] + ex * S13_E + i64(g) * (2 * W13_KC), w % 4)
            else:
                acc1 = ug_body1(c, pk, c["w13"] + ex * W13_E + i64(g) * (4 * W13_TS), c["s13"] + ex * S13_E + i64(g) * (2 * W13_KC), w % 4)
        # the group's epilogue on its 4 waves, each its own tile's 8 cols (silu, bf16-exact) -- not on one wave over the
        # 4 tiles' sums: that ran its ~540 instructions (4 KB) once a round, I$-cold, 1.6-1.8 us (3 us the second round's
        # copy; 0.25 run again warm); the 32-col block's amax through LDS (one barrier), then ug_epi_w (bit for bit)
        x = []
        am = F32(0.0)
        for q in range_constexpr(8):
            xv = silu_clamp(acc1[q], acc1[q].shuffle_xor(16, 32))
            x.append(xv)
            am = fx.max(am, abs(xv))
        ab = ug_amax(sm, rd, U16 and TR > 12)   # (c4: rounds >= 2 past 12 rows; a 12-row build keeps ug_slot's slots, its c2 ELF unchanged -- the same overlap exists there when a CTA has > 4 groups, U > 960: 54+ union entries)
        hx.lstore(ab + (w * 32 + l) * 4, am)
        if fx.const_expr(rd == 0 and not UD):
            if c["t"] < 4:   # the groups' arrival counters (rounds 0 / 1)
                hx.lstore(sm + O_RED8 + 2048 + c["t"] * 4, I32(0))
        if fx.const_expr(rd == 0):   # (S2 oa2) this wave's shdn copies landed; the barrier: every main wave's
            hx.wait_asynccnt0()
        if fx.const_expr("mcnt" in c and ri_ > 0):   # (cN midcnt, A1) the PREVIOUS round's MID puts were issued before this round's weight stream (~4 us): drained here, nothing waits for them
            hx.wait_storecnt0()
        hx.bar()
        if fx.const_expr("mcnt" in c and ri_ > 0):   # ... and released (one arrival a finished group, after every wave's drain: the barrier above)
            _mcnt_release(c, u0, u1, RDL[ri_ - 1], i, U)
        if (hx.unlikely(live) if rd >= 1 else live):
            qq = w % 4
            b0 = w - qq
            amx = hx.lload(ab + (b0 * 32 + l) * 4, F32)
            for j in range_constexpr(1, 4):
                amx = fx.max(amx, hx.lload(ab + ((b0 + j) * 32 + l) * 4, F32))
            ug_epi_w(c, ui, g, n, x, amx, qq)
            if fx.const_expr(not UD):   # (udir: the MID words carry their own tags)
                hx.wait_storecnt0()
                if l == 0:   # the group's last wave past its stores puts its flag
                    if latomic_add(sm + O_RED8 + 2048 + (rd * 2 + w // 4) * 4, 1) == 3:
                        hx.put(c["mflag"] + i64(ui * NUG + g) * 8, I32(0), c["mtag"])
    if fx.const_expr(LOOPR):   # (cN ugloop) rounds 2 .. nlp - 1: the groups this CTA has past the first round and the helpers' (2 + 2 per round); the same body as the unrolled rounds >= 2, rd a runtime value
        nlp = fx.min((_ug_cnt(c, u0, u1, i, U) + 1) // 2, I32(UGR))
        for rd in range(2, nlp):
            G_l = _ug_G(c, u0, i, rd * 2 + w // 4)
            lim_l = _ug_lim(c, u1, U)
            live_l = G_l < lim_l
            Gc_l = fx.max(fx.min(G_l, lim_l - 1), I32(0))
            ui_l = Gc_l // NUG
            g_l = Gc_l % NUG
            e_l = I32(0)
            n_l = I32(0)
            pk_l = I32(0)
            if fx.const_expr(UGC):   # (ugc, switch c["ugc"]) rounds 5, 9, 13, ..: a block -- main wave w derives group slot 2 rd + w (rounds rd .. rd + 3), the slot cache, a main-wave barrier;
                if c["ugc"] & (rd >= 5) & ((rd - 1) % 4 == 0):   # every round reads its group's slot (written by the round-0 block for rounds 2..4, by its block past that)
                    s_b = 2 * rd + ufl(w)
                    G_b = _ug_G(c, u0, i, s_b)
                    if G_b < lim_l:   # (the union re-read, l opaque, as the per-round derivation below)
                        e_b, n_b, pk_b = _ug_entry_re(c, fx.max(fx.min(G_b, lim_l - 1), I32(0)) // NUG, TR)
                        _ugc_put(c, s_b, e_b, n_b, pk_b)
                        hx.diag_entry(G_b // NUG, e_b | (n_b << 9))
                    hx.bar_lds()
                if hx.unlikely(live_l):
                    if c["ugc"]:
                        e_l, n_l, pk_l = _ugc_get(c, 2 * rd + wq)
                    else:   # (switch off: the per-round derivation, as below)
                        e_l, n_l, pk_l = _ug_entry_re(c, fx.max(fx.min(_ug_G(c, u0, i, 2 * rd + wq), lim_l - 1), I32(0)) // NUG, TR)
                        hx.diag_entry(ui_l, e_l | (n_l << 9))
            else:
                if hx.unlikely(live_l):   # (the union re-read only if live_l, l opaque)
                    e_l, n_l, pk_l = _ug_entry_re(c, fx.max(fx.min(_ug_G(c, u0, i, 2 * rd + wq), lim_l - 1), I32(0)) // NUG, TR)
                    hx.diag_entry(ui_l, e_l | (n_l << 9))
            ex_l = i64(e_l)
            acc1_l = fx.Vector.filled(8, 0.0, F32)
            if hx.unlikely(live_l):
                acc1_l = ug_body1t(c, pk_l, c["w13"] + ex_l * W13_E + i64(g_l) * (4 * W13_TS), c["s13"] + ex_l * S13_E + i64(g_l) * (2 * W13_KC), w % 4)
            x_l = []
            am_l = F32(0.0)
            for q in range_constexpr(8):
                xv_l = silu_clamp(acc1_l[q], acc1_l[q].shuffle_xor(16, 32))
                x_l.append(xv_l)
                am_l = fx.max(am_l, abs(xv_l))
            ab_l = sm + UGA2 + (rd % 2) * 1024   # (rounds >= 2: the two alternating slots, parity of rd - 2 = parity of rd)
            hx.lstore(ab_l + (w * 32 + l) * 4, am_l)
            if fx.const_expr("mcnt" in c):
                hx.wait_storecnt0()
            hx.bar()
            if fx.const_expr("mcnt" in c):   # the previous round's release (round 0 before the first loop round)
                _mcnt_release(c, u0, u1, (rd == 2).select(I32(0), rd - 1), i, U)
            if hx.unlikely(live_l):
                qq_l = w % 4
                b0_l = w - qq_l
                amx_l = hx.lload(ab_l + (b0_l * 32 + l) * 4, F32)
                for j in range_constexpr(1, 4):
                    amx_l = fx.max(amx_l, hx.lload(ab_l + ((b0_l + j) * 32 + l) * 4, F32))
                ug_epi_w(c, ui_l, g_l, n_l, x_l, amx_l, qq_l)
    if fx.const_expr("mcnt" in c):   # (cN midcnt) the last round: drain, the barrier, the release
        hx.wait_storecnt0()
        hx.bar()
        if fx.const_expr(LOOPR):
            _mcnt_release(c, u0, u1, (nlp > 2).select(nlp - 1, I32(0)), i, U)
        else:
            _mcnt_release(c, u0, u1, RDL[len(RDL) - 1], i, U)


@ASTRewriter.transform
def ug_union_help(c, i, TR):
    """(udir, the 16-wave CTA: helpers 8..15, woken at the UG's entry) ug_union's second round on the helpers, alongside
    the main waves' first: groups u0 + 2 + (w - 8) // 4 (live only in a CTA of > 2 groups, U >= 28), tile w % 4 -- the
    same union reads, body, epilogue and MID words as that round (bit for bit). No CTA barrier: the group's 32-col amax
    through LDS (the second round's slots) and a tag word a wave (mtag), each wave waits its group's 3 tags (bounded,
    s_sleep, no clock)."""
    w, l, sm = c["w"], c["l"], c["sm"]
    hw = w - 8
    if fx.const_expr("uet" in c):   # (uet) the masks made and dropped a chunk at a time (the main waves' table is not ready yet)
        ms = None
        nr = uni_count_stream(c)
    else:
        ms, nr = uni_masks(c)
    U = nr * NUG
    if fx.const_expr(c.get("ktop", TOPK) != TOPK):   # (S5 h24) draft: U <= 240 -> CTA i does group i (packed)
        pkd = U <= I32(CTAS_R)
        u0 = pkd.select(fx.min(i, U), (U * i) // (CTAS_R))
        u1 = pkd.select(fx.min(i + 1, U), (U * (i + 1)) // (CTAS_R))
    else:
        u0 = (U * i) // (CTAS_R)
        u1 = (U * (i + 1)) // (CTAS_R)
    G = _ug_G(c, u0, i, 2 + hw // 4)
    if hx.unlikely(G < _ug_lim(c, u1, U)):
        ui = G // NUG
        g = G % NUG
        if fx.const_expr("uet" in c):
            e, n, pk = uni_entry_stream(c, ui, TR)
        else:
            e, n, pk = uni_entry(c, ms, ui, l, lambda: uni_picks(c), TR)
        ex = i64(e)
        hx.diag_entry(ui, e | (n << 9))
        acc1 = ug_body1(c, pk, c["w13"] + ex * W13_E + i64(g) * (4 * W13_TS), c["s13"] + ex * S13_E + i64(g) * (2 * W13_KC), w % 4)
        x = []
        am = F32(0.0)
        for q in range_constexpr(8):
            xv = silu_clamp(acc1[q], acc1[q].shuffle_xor(16, 32))
            x.append(xv)
            am = fx.max(am, abs(xv))
        ab = sm + O_RED8 + 1024
        hx.lstore(ab + (hw * 32 + l) * 4, am)
        tg = sm + O_RED8 + UGH_TAG
        lds_tag_put(tg + hw * 4, c["mtag"], l)
        qq = hw % 4
        b0 = hw - qq
        for j in range_constexpr(1, 4):
            lds_tag_wait(tg + ((b0 + (qq + j) % 4) * 4), c["mtag"], 3)
        amx = hx.lload(ab + (b0 * 32 + l) * 4, F32)
        for j in range_constexpr(1, 4):
            amx = fx.max(amx, hx.lload(ab + ((b0 + j) * 32 + l) * 4, F32))
        ug_epi_w(c, ui, g, n, x, amx, qq)
        if fx.const_expr("mcnt" in c):   # (cN midcnt) this group's release: every wave of the group drains its puts and posts a done tag (LDS, the second tag set past the amax tags); the group's first wave sums the 4 and adds the arrival
            hx.wait_storecnt0()
            lds_tag_put(tg + 32 + hw * 4, c["mtag"], l)
            if qq == 0:
                for j in range_constexpr(1, 4):
                    lds_tag_wait(tg + 32 + (b0 + j) * 4, c["mtag"], 3)
                dml = _dm_and(c, l == 0)   # (cN dmid) the draft's runtime switch
                if dml:
                    a_ = c["mcnt"] + i64(G // NUG) * 8
                    hx.atomic_umax64(a_, _mcnt_hi(c))
                    hx.atomic_add64(a_, 1)


UGH_TAG = 2048 + 64                 # (ug_union_help) past O_RED8: the helpers' amax tags (int [8]); MOE_LDS covers it



# ---- LDS map audit (build time): every absolute LDS offset of the routed MoE CTA, as [start, end) bytes ------------------------------
# The MoE's LDS offsets are constants, not an allocator, and several depend on the TP width (MID rows IP wide, the shared down
# slice DNU K units): TP8 moved O_WTS below the UG TDM rings (the rings overwrote the route weights). This table lists them all and
# asserts, at import, that (a) the regions live through the whole routed CTA are pairwise disjoint, (b) no UG TDM ring of any wave
# overlaps one of them, (c) the rings are disjoint from each other, (d) the arrays are big enough for TR rows. Intentional overlaps
# (the rings over the lists / union arrays / MQ rows the udir path does not use, over O_RED8 past the UG's own words, over the dead
# X8LO row) are the ones named in `_LDS_REUSED`.
def lds_regions():
    """(name -> (start, end)) of the regions live through the routed CTA's UG and down."""
    return {
        "O_PID": (O_PID, O_PID + NPCAP * 4),
        "O_WTS": (O_WTS, O_WTS + WTS_WORDS * 4),
        "O_VEXP": (O_VEXP, O_VEXP + 16 * 4),
        "O_VBASE": (O_VBASE, O_VBASE + NE * 4),
        "O_CNT2": (O_CNT2, O_CNT2 + NE * 4),                      # (legacy moe_union's overflow counters; udir: the UG's group-slot cache UGC_OFF, ugc)
        "O_OVP": (O_OVP, O_OVP + NPCAP * 4),
        "O_OVN": (O_OVN, O_OVN + 16),
        "O_RED8_own": (O_RED8, O_RED8 + UGH_TAG + 64),           # the UG's own words: amax rounds, arrival counters, helper tags
        "SHDL": (SHDL, SHDL + 8 * DNU * UNIT8),                   # the shared down slice
        "SHAL": (SHAL, SHAL + MROW + CROW),                       # the shared MID row + codes
        "PAL": (PAL, PAL + 6 * PALW),                             # the picks' MID rows
        "DFL": (DFL, DFL + 8 * 4),                                # the rows' LDS tags
        "DRED": (DRED, DRED + 7 * 512 + 256),                     # the down's partials + packed words
    }


def lds_rings():
    """(wave -> (start, end)) of the UG TDM rings (ugt_base)."""
    out = {}
    for wv in range(8):
        if UGT_N1 == 3:
            b = UGT_R1 + wv * UGT_WB if wv < 3 else (UGT_R2 + (wv - 3) * UGT_WB if wv < 5 else UGT_R3 + (wv - 5) * UGT_WB)
        else:
            b = (UGT_R1 + wv * UGT_WB if wv < UGT_N1 else (UGT_RX + (wv - UGT_N1) * UGT_WB if wv < 3 else
                 (UGT_R2 + (wv - 3) * UGT_WB if wv < 5 else UGT_R3 + (wv - 5) * UGT_WB)))
        out[wv] = (b, b + UGT_WB)
    return out


def _lds_audit():
    reg, rings = lds_regions(), lds_rings()
    names = sorted(reg, key=lambda n: reg[n][0])
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert reg[a][1] <= reg[b][0] or reg[b][1] <= reg[a][0], ("LDS regions overlap", a, reg[a], b, reg[b])
    for wv, (s, e) in rings.items():
        for n, (rs, re_) in reg.items():
            assert e <= rs or re_ <= s, ("UG ring of wave %d overlaps %s" % (wv, n), (s, e), (rs, re_))
    ws = sorted(rings)
    for i, a in enumerate(ws):
        for b in ws[i + 1:]:
            assert rings[a][1] <= rings[b][0] or rings[b][1] <= rings[a][0], ("UG rings overlap", a, rings[a], b, rings[b])
    assert max(e for _, e in rings.values()) <= 320 * 1024 and MOE_LDS <= SHDL, (MOE_LDS, SHDL)
    for tr in (6, 12, 16):   # the arrays are sized for TR rows of TOPK picks and the shared pseudo-picks (O_WTS / O_PID)
        assert tr * D.TOPK + 3 * MAXTOK <= 288 + 48 and tr * D.TOPK <= 288, ("O_PID / O_WTS too small for TR", tr)


_LDS_REUSED = ("O_LST", "O_UNI", "O_NUNI", "O_MQ", "O_MQS", "O_RED8 past its own words", "X8LO / X8LS (the dead x8 row)")
_lds_audit()


# ---- (c16) the routed down by union entry (dn_union / dn_union_shared / dn_combine) -------------------------------------------
# dn_row does a CTA's rows one pass each (row rr + RPG p, p < dn_passes(TR)): ceil(TR / 6) serial passes of 6 picks + the shared
# expert, each WMMA using 1 of its 16 token columns. The union down instead splits the step's union units (entry ui = an expert's
# <= 16 picks, x NDN 16-col output tiles) evenly over the 240 routed CTAs: main waves stage the entry's MID rows (mid_ll, as dn_row)
# and run the same 5-step WMMA chain for all its tokens at once; each (pick, col) partial goes as a bf16 to DY (`mout`, LL words
# with the layer's mtag); the helper waves do the CTA's rows' shared down in one WMMA chain a tile (the rows as tokens, f32 in
# LDS). Part 2 (dn_combine, per pass, before push_row): the 6 picks' DY words + the shared f32, summed in dn_row's order.
# Bit-identical to dn_row: a (row, pick, col) partial is the same A tile, the same B column (WMMA output column j reads only B
# column j), the same K order, the same wt; its bf16 is the single rounding of the exact product (_bf16_mul1, see there); the
# sum is dn_row's order (picks k = 0..5 in f32, then the shared f32) and dn_row's final pack.
DNU_PMAX = -(-SERVE_MAX_ROWS // RPG)       # passes the layout below holds: every width of the serve config (16 at 96 rows)
DNU_MEASURED_PASSES = DNU_PMAX             # passes up to which the union down is on: every width of the serve config (cN dnu: the layout holds DNU_PMAX passes; loopback TR 12 / 18 / 24 were measured by perf, TP4 TR 48..96 is the first measurement at the wide widths)
DNU_TR_MAX = min(SERVE_MAX_ROWS, RPG * min(DNU_MEASURED_PASSES, DNU_PMAX))   # the gate's upper width, from the serve config
DNU_EMAX = -(-NENT_MAX // CTAS_R) + 1      # union entries one CTA's unit range spans at most (3 at 96 rows: 420 entries)
DNU_STG0 = UGT_R1 + 3 * UGT_WB             # LDS: staged MID rows of tokens 0..7 [8][PALW] (the lists / O_MQ region past ring set R1: unused on the udir path)
DNU_STG1 = SHAL                            # LDS: tokens 8..15 [8][PALW] (dn_row's SHAL / PAL / DFL, unused by the union down; below ring set R3)
DNU_SHP = DRED                             # LDS: the rows' shared f32 partials [DNU_PMAX][128]
DNU_PK = DNU_SHP + DNU_PMAX * 512          # LDS: the passes' packed rows [DNU_PMAX][64 words] (push_row's source: "dpk")
DNU_SHS = DNU_PK + DNU_PMAX * 256          # LDS: the rows' staged shared act [DNU_PMAX][PALW]
DNU_SHT = DNU_SHS + DNU_PMAX * PALW        # LDS: their tags [DNU_PMAX]
DNU_BYTES = DNU_SHT + DNU_PMAX * 4 - DRED  # the union down's area from DRED (dred_bytes)
assert DNU_STG0 + 8 * PALW <= O_WTS, "union down: STG0 past the lists region"
assert SHDL + 8 * DNU * UNIT8 <= DNU_STG1 and DNU_STG1 + 8 * PALW <= UGT_R3, "union down: STG1 past ring set R3"
assert DNU_PMAX <= 16 and DNU_EMAX >= 2


def dnu_on(TR, ktop):
    """The union down for this target width: 2 .. DNU_MEASURED_PASSES passes (TR RPG + 1 .. DNU_TR_MAX), the target's top-k (the
    draft keeps dn_row); one pass (c1, TR <= 6) keeps dn_row and its ELF."""
    return RPG < TR <= DNU_TR_MAX and ktop in (TOPK, D.DRAFT_TOPK)   # (cN dnudraft) the draft's top-3 too: its layers pick the path by the layer-table bit DNUDSW (lflags 1 << 48), the target's by DNUSW


def dnu_pass_c(c, p, rowp, TR):
    """Pass p's dict for dn_combine / push_row: row rowp (clamped), its packed row at DNU_PK + 256 p (push_row reads `dpk`)."""
    return dict(c, row=fx.min(rowp, I32(TR - 1)), dpk=DNU_PK + 256 * p, dnu_p=p)


def _fma(a, b, d):
    return F32(hx.intrin(F32.ir_type, "llvm.fma.f32", [a, b, d]))


def _bf16_mul1(a, w):
    """The bf16 bits (low half) of a * w rounded once from the exact product, round to nearest even: the value of dn_row's
    (acc * wt).to(BF16), which the compiler folds into v_fma_mixlo_bf16 (one rounding). Written out in f32 (no inline asm):
    p = fl(a w) and its exact error e = fma(a, w, -p); p's bf16 RNE is the exact product's, except where p lies exactly on a bf16
    half point (low half 0x8000) and e != 0: then the exact product is past (round away from 0) or before it (truncate) by e's
    sign. (A plain (a * w).to(BF16) of a pair is a v_cvt_pk_bf16_f32 of the f32 product: two roundings, ~7e-6 of the values off.)"""
    p = a * w
    e = _fma(a, w, F32(0.0) - p)
    x = p.bitcast(I32)
    hi = x >> 16
    rne = (x + I32(0x7FFF) + (hi & I32(1))) >> 16
    away = ((e > F32(0.0)) & (x >= I32(0))) | ((e < F32(0.0)) & (x < I32(0)))
    tie = ((x & I32(0xFFFF)) == I32(0x8000)) & (e != F32(0.0))
    return tie.select(away.select(hi + I32(1), hi), rne) & I32(0xFFFF)


# ---- (cN c1s1 S1, YF_DYCNT) the DY words through ONE arrival counter a consumer CTA -------------------------------------------------
# Class 1 (readout_1210 §56.10-§56.13): a routed CTA's union down left some DY words unwritten (its main wave waiting a MID word) while ~200
# consumer CTAs x 2 waves polled their 6 picks' DY words on 64 lanes with no back-off (plus hpp2 / wait_flags / recv_owner): the polling
# never let the producer through; STOP (every poll ended) freed it in 7-9 ms. S1 replaces the consumers' word polls by one counter word a
# consumer: routed CTA i = (row group g = i // NRC, slice s = i % NRC) needs KT x 8 tile-picks a row of its group (rows g + RPG p < TR: the
# KT picks' 8 16-col tiles of slice s). Producer (every routed CTA, every variant: dn_union / _dnt_entry / dn_union_q / _dnt_unit /
# dn_union_qh): the wave that leads each entry / unit (wave 0; the dn16 team's wave 8) adds the tile-picks it covers to an LDS histogram
# [g][s] (entry: cg[g] x |[t_lo, t_hi) n [8 s, 8 s + 8)|; unit block bk: cg[g] x 8 on slices DNQ_TILES bk ..), cg[g] = the entry's picks
# of rows in group g (ballot over its 16 slot lanes). Part 1's end: every wave s_wait_storecnt 0 (its DY stores acknowledged), the CTA's
# bar_all, then wave 0 adds each non-zero cell to counter DYC[Ly][g NRC + s] (umax to the epoch, add: two NO-return atomics, as x8c).
# Consumer (dn_combine_sum's passes; dn_combine_push1): wave 0 lane 0 waits its counter to (epoch << 32) | KT x 8 x rows(g) (agent 64-bit
# load, s_sleep, park_iters, stop_cold; the count must be EXACT: more is an accounting fault, SITE_DY_VIS), acquire_se, one LDS word
# (DYC_BC: this layer's mtag, or 0 on a failed / stopped wait) and the barrier the waves already share (bar_lds in part 2, bar_all in
# push1). dycnt 1: the DY words are then read ONCE (the peeks / ld16 already issued), a tag that is not this layer's -> SITE_DY_VIS (no
# re-poll); dycnt 2: the old per-word poll stays behind the counter as the fallback. The words, their order and the sums are unchanged.
# The counters: 16 B apart (an 8 B word + pad) at DYC_OFF of the layer's MID-counter slot (step.plog_map's mcnt region: zero at
# allocation, never cleared -- the epoch half orders them; the slot's entry words end at NENT_MAX x 8 <= DYC_OFF, its last 64 B are the
# shared-act / x8 counters). LDS: the two histograms + the broadcast word past the widest DRED area (dn_row's 8 x 4096 at TR <= 48),
# below RKEEP (lds_map lists them, phase dn).
DYC_N = CTAS_R                             # counters a layer: one a consumer CTA (g NRC + s)
DYC_J = 8                                  # rounds of a wave's 32 lanes over the cells (256 >= DYC_N; cells 240..255 stay 0)
DYC_L = DRED + 8 * DNP_STRIDE              # LDS: the main waves' histogram [256] i32 (past dred_bytes' widest: 8 passes x 4096)
DYC_H = DYC_L + 4 * 32 * DYC_J             # LDS: the dn16 helper team's histogram [256] i32
DYC_BC = DYC_H + 4 * 32 * DYC_J            # LDS: the consumer's broadcast word (i32)
DYC_MW = DYC_BC + 16                       # LDS: (S1b, YF_MIDLANE) the main waves' MID-counter broadcast word {mtag, key << 1 | reached} (8 B)
DYC_MWH = DYC_MW + 8                       # LDS: the dn16 team's
DYC_END = DYC_MWH + 8
DYC_OFF = 4096                             # bytes into the layer's MID-counter slot
CCNT_OFF = 3584                            # (S2, YF_HPPCNT) the layer's C-flag arrival counter: bytes into the MID-counter slot (between the entry words and DYC_OFF)
DYC_STR = 16                               # bytes between two counters
assert DYC_N <= 32 * DYC_J and NENT_MAX * 8 <= DYC_OFF and NENT_MAX * 8 <= CCNT_OFF and CCNT_OFF + 8 <= DYC_OFF
assert all(dred_bytes(tr_, d_) <= DYC_L - DRED for tr_ in range(1, SERVE_MAX_ROWS + 1) for d_ in (0, 1, 2, 3)), "dycnt: the LDS cells must sit past every DRED area"


def dyc_slot_ok(mcstr):
    """(plain python, build time) the counters fit the layer's MID-counter slot below its last 8 words (shc0 .. + 7)."""
    return DYC_OFF + DYC_N * DYC_STR <= mcstr - 64


def _dyc_hi(c):
    """(plain python) the counters' epoch half: (the step epoch + 1) << 32 (c["dyep"] = tep + 1, as the MID counters' mep)."""
    return (fx.Int64(c["dyep"]) & fx.Int64(0xFFFFFFFF)) << fx.Int64(32)


def _dyc_cg(c, n, pk, TR):
    """(plain python) the entry's picks a row group: [popc(ballot(slot lane l < min(n, 16), pick pk < TR KT, row pk // KT in group g)), g < RPG]
    (scalars; lanes 16..31 hold the slots' copies and are left out)."""
    l = c["l"]
    KT = c.get("ktop", TOPK)
    ok = (l < 16) & (l < n) & (pk < I32(TR * KT))
    gl = (pk // KT) % RPG
    return [popc(ballot(ok & (gl == g_))) for g_ in range(RPG)]


def _dyc_sel(cg, g):
    """(plain python) cg[g] for a per-lane g < RPG."""
    v = cg[RPG - 1]
    for k in range(RPG - 2, -1, -1):
        v = (g == k).select(cg[k], v)
    return v


@ASTRewriter.transform
def dyc_zero(c, h):
    """(cN c1s1) the wave that alone adds to the histogram at h zeroes it (its own LDS ops stay in order: no barrier)."""
    l, sm = c["l"], c["sm"]
    for j in range_constexpr(DYC_J):
        hx.lstore(sm + h + (l + 32 * j) * 4, I32(0))


@ASTRewriter.transform
def _dyc_add_span(c, h, cg, t_lo, t_hi):
    """(cN c1s1, the static union down: one entry, its tiles [t_lo, t_hi) on this CTA) cell (g, s) += cg[g] x |[t_lo, t_hi) n [8 s, 8 s + 8)|."""
    l, sm = c["l"], c["sm"]
    for j in range_constexpr(DYC_J):
        idx = l + 32 * j
        g = idx // NRC
        s8 = (idx % NRC) * 8
        ov = fx.max(fx.min(t_hi, s8 + 8) - fx.max(t_lo, s8), I32(0))
        v = _dyc_sel(cg, g) * ov
        if (idx < DYC_N) & (v != I32(0)):
            hx.latomic_add_i32(sm + h + idx * 4, v)


@ASTRewriter.transform
def _dyc_add_unit(c, h, cg, bk):
    """(cN c1s1, a queue unit: entry block bk = tiles [8 DNQ_TILES bk, + 8 DNQ_TILES) = slices DNQ_TILES bk ..) cell (g, s) += cg[g] x 8."""
    l, sm = c["l"], c["sm"]
    g = l // DNQ_TILES
    s = bk * DNQ_TILES + l % DNQ_TILES
    v = _dyc_sel(cg, g) * 8
    if (l < RPG * DNQ_TILES) & (v != I32(0)):
        hx.latomic_add_i32(sm + h + (g * NRC + s) * 4, v)


@ASTRewriter.transform
def dyc_flush(c, two):
    """(cN c1s1) wave 0 of a routed CTA, past part 1's bar_all (every wave drained its DY stores before it): each non-zero cell (+ the helper
    team's with dn16) onto counter g NRC + s: umax to the epoch, then add (no-return atomics, one lane a cell, same-address order)."""
    l, sm = c["l"], c["sm"]
    hi = _dyc_hi(c)
    for j in range_constexpr(DYC_J):
        idx = l + 32 * j
        v = hx.lload(sm + DYC_L + idx * 4, I32)
        if fx.const_expr(two):
            v = v + hx.lload(sm + DYC_H + idx * 4, I32)
        if (idx < DYC_N) & (v != I32(0)):
            a = c["dyc"] + i64(idx * DYC_STR)
            hx.atomic_umax64_nr(a, hi)
            hx.atomic_add64_nr(a, fx.Int64(v))


def dyc_vis_extra(row, s, lane, msk, form):
    """(plain python) SITE_DY_VIS's failure record extra for a word miss: row (7 b) | slice << 7 (6 b) | lane t / push slot q << 13 (6 b) |
    missing pick mask << 19 (8 b) | form << 27 (1 dn_combine_sum, 2 dn_combine_push1) | 1 << 31."""
    return (row & I32(0x7F)) | ((s & I32(0x3F)) << 7) | ((lane & I32(0x3F)) << 13) | ((msk & I32(0xFF)) << 19) | I32(form << 27) | I32(-2147483648)


def dyc_cnt_extra(cnt, s, rr, form):
    """(plain python) the counter wait's failure record extra: the count seen (low 12 b) | slice << 12 (6 b) | row group << 18 (3 b) | form << 27
    (3: SITE_DY_VIS, the count overshot its target -- a producer accounting fault; 4: SITE_DN_DY, the wait ran out) | 1 << 31."""
    return (cnt & I32(0xFFF)) | ((s & I32(0x3F)) << 12) | ((rr & I32(0x7)) << 18) | I32(form << 27) | I32(-2147483648)


@ASTRewriter.transform
def dyc_wait(c, rr, s, TR, go, all16):
    """(cN c1s1) consumer CTA (row group rr, slice s), go: CTA-uniform (a routed CTA with rows): wave 0 lane 0 waits its DY counter to (epoch << 32)
    | KT x 8 x rows(rr) (an agent-scope 64-bit load a round, s_sleep 1, park_iters, stop_cold: _mcnt_wait's form), acquire_se, stores this
    layer's mtag (0: the wait failed / STOP) into DYC_BC; the CTA's barrier (bar_all: all 16 waves, push1; else the main waves' bar_lds);
    every lane reads the word. Returns 1 / 0 (I32: the counter was reached exactly)."""
    l, sm = c["l"], c["sm"]
    KT = c.get("ktop", TOPK)
    ok = I32(0)
    if go:
        if (hx.wave_s() == 0) & (l == 0):
            a = c["dyc"] + i64((rr * NRC + s) * DYC_STR)
            sb = fx.Int64(-(1 << 63))
            tgt = _dyc_hi(c) + fx.Int64((I32(TR + RPG - 1) - rr) // RPG * (KT * 8))
            tgt = hx.hang_cnt(tgt, hx.SITE_DN_DY, w64=True)   # (cN hangsite, diagnostic)
            n = I32(0)
            st_ = I32(0)
            v = hx.gload(a, fx.Int64, scope="agent")
            while ((v ^ sb) < (tgt ^ sb)) & (n < I32(hx.park_iters())) & (st_ == I32(0)):
                hx.s_sleep(1)
                n = n + 1
                st_ = hx.stop_cold(st_, n, hx.SITE_DN_DY)
                v = hx.gload(a, fx.Int64, scope="agent")
            lo = I32(v & fx.Int64(0xFFFFFFFF))
            hx.poll_fail_w((n >= I32(hx.park_iters())) & (st_ == I32(0)), hx.SITE_DN_DY, dyc_cnt_extra(lo, s, rr, 4))
            hx.poll_fail_w((v != tgt) & (n < I32(hx.park_iters())) & (st_ == I32(0)), hx.SITE_DY_VIS, dyc_cnt_extra(lo, s, rr, 3))
            hx.acquire_se()
            hx.lstore(sm + DYC_BC, (v == tgt).select(c["mtag"], I32(0)))
        if fx.const_expr(all16):
            hx.bar_all()
        else:
            hx.bar_lds()
        ok = (hx.lload(sm + DYC_BC, I32) == c["mtag"]).select(I32(1), I32(0))
    return ok


# ---- (cN C1, readout_1210 §58.3 / §59) the routed UG chain: top-k hand-off on one lane (tklane), the UG's quads as independent workers
# (ugfix: no CTA barrier a round) and its groups in arrival order from a per-layer queue (ugq) -- build knobs, default off ----------------
# tklane (YF_TKLANE): the top-k CTA(s)' wave w, past its copy w's b128 stores, drains them (s_wait_storecnt 0) and adds one arrival to
#   counter TKC[Ly][w] (umax to the epoch + add, NO-return atomics, as x8c); a taking CTA's wave 0 lane 0 waits counter b % 8 to reach
#   (epoch << 32) | NTK (the top-k passes publishing that copy) -- one agent load a round, s_sleep, park_iters, stop_cold -- and only then
#   issues the 2 K pick words a lane ONCE; the per-8 B tags are still checked and the old 32-lane poll stays behind it as the fallback
#   (normally never entered). Same picks, weights, counts (bit for bit): the words and their order are unchanged; only who polls changes.
# ugfix (YF_UGFIX): the main waves' UG rounds without the 8-wave CTA barrier: each quad (waves 4 q .. 4 q + 3: one group) is a worker.
#   A group's 4 waves exchange their amax through LDS (two parity slots: O_RED8 + 0 / UGA2) and ONE 64-bit arrival word a wave a parity
#   ({mtag, k}: LDS only, lanes 0..3 poll the quad's 4 words, s_sleep, park_iters, stop_cold); the previous group's MID puts are drained
#   (s_wait_storecnt 0) before the arrival, so past the meet the quad's lead releases the previous group's MID counter (the round's
#   release merged into the meet: static ug_union released after its next CTA barrier, the same lag). Same groups a CTA as ug_union
#   (static slots q, 4 + q, 6 + q, ..; the helpers keep 2 / 3), the same entry table / uni_pick, body, silu, amax, epilogue: bit for bit.
#   The ugc slot cache is not used (its blocks are CTA barriers); the per-wave lookup is the uet table + uni_pick.
# ugq (YF_UGQ, implies the ugfix loop): the groups past the static prefix (G < UGQ_NS = 4 x 240: main quads i + 240 q, helper quads
#   i + 240 (2 + h), the striped map whatever the stripe bit) from ONE queue word a layer (the MID-counter slot + UGQ_OFF, its own 128 B
#   line): the quad's lead lane takes the next group (umax epoch + returning add) at the START of the current one and hands it to its 3
#   partners in its arrival word (hi 16 bits), so the take costs no extra LDS meet. A group is an independent GEMM (its own K loop,
#   its own 32-col amax over its own 4 waves): which quad / CTA runs it, and when, changes no value.
TKC_OFF = 3840                               # bytes into the layer's MID-counter slot: the 8 copies' top-k arrival counters (8 B each, a 128 B line of their own)
UGQ_OFF = 3968                               # bytes into the layer's MID-counter slot: the UG queue word (its own 128 B line, past the entry words)
assert NENT_MAX * 8 <= TKC_OFF and CCNT_OFF // 128 != TKC_OFF // 128 and TKC_OFF % 128 == 0 and TKC_OFF + 64 <= UGQ_OFF and UGQ_OFF % 128 == 0 and UGQ_OFF + 128 <= DYC_OFF, \
    ("C1: the top-k counters / the UG queue word must sit on their own lines past the MID entry words", NENT_MAX)
UGQ_NS = 4 * CTAS_R                          # (ugq) groups of the static prefix (main quads 0 / 1, helper quads 2 / 3: one each a CTA)
UGQ_AW = DYC_END                             # LDS: (ugfix / ugq) the main waves' arrival words [2 parities][8 waves] x 8 B
UGQ_END = UGQ_AW + 128
assert UGQ_AW % 8 == 0 and NENT_MAX * NUG < (1 << 16), "ugq: the arrival words 8 B aligned; a group id fits the word's 16 bits"


def c1_slot_ok(mcstr):
    """(plain python, build time) the top-k counters and the queue word fit the layer's MID-counter slot (below DYC_OFF, which is below its last 64 B)."""
    return UGQ_OFF + 128 <= min(DYC_OFF, mcstr - 64)


@ASTRewriter.transform
def tkc_publish(c):
    """(cN C1 tklane) a top-k CTA's wave, past its copy's pick stores: drain them, then lane 0 adds one arrival to the copy's counter c["tkc"]
    (umax to (mep << 32), then + 1; NO-return atomics, same address, one lane: ordered)."""
    hx.wait_storecnt0()
    if c["l"] == 0:
        hx.atomic_umax64_nr(c["tkc"], _mcnt_hi(c))
        hx.atomic_add64_nr(c["tkc"], 1)


@ASTRewriter.transform
def tkc_wait(c):
    """(cN C1 tklane) lane 0 of the taking wave waits its copy's counter c["tkc"] to reach (mep << 32) | c["tkn"] (an agent-scope 64-bit load
    a round, s_sleep 1, park_iters, stop_cold; unsigned compare as _mcnt_wait). Ran out -> SITE_TOPK_TAKE, extra 0x7C << 24 | the count seen
    (the tag poll behind it then ends on the STOP). The other lanes wait at the reconvergence (no load)."""
    if c["l"] == 0:
        a = c["tkc"]
        sb = fx.Int64(-(1 << 63))
        tgt = _mcnt_hi(c) + fx.Int64(c["tkn"])
        tgt = hx.hang_cnt(tgt, hx.SITE_TOPK_TAKE, w64=True)   # (cN hangsite, diagnostic)
        n = I32(0)
        st_ = I32(0)
        v = hx.gload(a, fx.Int64, scope="agent")
        while ((v ^ sb) < (tgt ^ sb)) & (n < I32(hx.park_iters())) & (st_ == I32(0)):
            hx.s_sleep(1)
            n = n + 1
            st_ = hx.stop_cold(st_, n, hx.SITE_TOPK_TAKE)
            v = hx.gload(a, fx.Int64, scope="agent")
        hx.poll_fail_w((n >= I32(hx.park_iters())) & (st_ == I32(0)), hx.SITE_TOPK_TAKE, I32(0x7C << 24) | (I32(v & fx.Int64(0xFFFFFFFF)) & I32(0xFFFF)))


def _ugq_amax(c, k):
    """(ugfix, plain python) iteration k's amax slot (parity k & 1): O_RED8 + 0 (static round 0's) / UGA2 (static rounds >= 2's first slot). A
    quad's 4 waves read a slot before they arrive at the next iteration's meet; a wave rewrites it two iterations later, past that meet."""
    return ((k & I32(1)) == I32(0)).select(c["sm"] + O_RED8, c["sm"] + UGA2)


def _ugq_aw(c, k, wv):
    """(ugfix, plain python) LDS byte address of wave wv's arrival word for iteration k (parity k & 1)."""
    return c["sm"] + UGQ_AW + (k & I32(1)) * 64 + wv * 8


@ASTRewriter.transform
def _ugq_arrive(c, k, nx):
    """(ugfix) this wave's arrival for iteration k: its amax store (and its drained MID puts) released, lane 0 stores {mtag, k & 0xFFFF | nx << 16}
    (nx: the quad lead's next group with ugq, else 0)."""
    hx.fence_release("workgroup")
    if c["l"] == 0:
        hx.lstore(_ugq_aw(c, k, c["w"]), hx._w64(c["mtag"], (k & I32(0xFFFF)) | (nx << 16)), scope="workgroup")


@ASTRewriter.transform
def _ugq_meet(c, k):
    """(ugfix) the quad's meet of iteration k: lanes 0..3 poll the 4 arrival words (LDS only, relaxed 64-bit loads, s_sleep 1, park_iters,
    stop_cold64; who 7 in the failure record) until each holds {mtag, k}; then the workgroup acquire. Returns ONE I32 (no tuple through
    the caller's loop): the lead's hi 16 bits (its next group with ugq; >= 0), or -1 when the meet failed (ran out / STOP). A word is
    rewritten (iteration k + 2) only after every wave of the quad met at k + 1."""
    l = c["l"]
    b0 = (ufl(c["w"]) // 4) * 4
    a = _ugq_aw(c, k, b0 + fx.min(l, I32(3)))
    kw = k & I32(0xFFFF)
    v = hx.lload(a, fx.Int64, scope="workgroup")
    bad = ballot((l < 4) & ((I32(v) != c["mtag"]) | ((I32(v >> I64(32)) & I32(0xFFFF)) != kw)))
    n = I64(0)
    st_ = I32(0)
    while (bad != I32(0)) & (n < I64(hx.park_iters())) & (st_ == I32(0)):
        hx.s_sleep(1)
        n = n + I64(1)
        st_ = hx.stop_cold64(st_, n, hx.SITE_LDS_TAG_DN)
        v = hx.lload(a, fx.Int64, scope="workgroup")
        bad = ballot((l < 4) & ((I32(v) != c["mtag"]) | ((I32(v >> I64(32)) & I32(0xFFFF)) != kw)))
    hx.poll_fail_w((bad != I32(0)) & (st_ == I32(0)), hx.SITE_LDS_TAG_DN, (_ugq_aw(c, k, b0) & I32(0xFFFFFF)) | I32(7 << 24))   # (who 7: the ugfix quad meet)
    hx.fence_acquire("workgroup")
    hi = ufl(I32(hx.lload(_ugq_aw(c, k, b0), fx.Int64, scope="workgroup") >> I64(32)))
    return (bad == I32(0)).select((hi >> 16) & I32(0xFFFF), I32(-1))


@ASTRewriter.transform
def _ugq_take(c, U):
    """(ugq) lane 0 of a quad's lead wave: the next group = min(UGQ_NS + the queue's old count, U) (umax to the epoch, then a returning add 1:
    dn_union_q's take); no take while U <= UGQ_NS (the prefix holds every group). Other lanes: 0."""
    v = I32(0)
    if ((c["w"] % 4) == 0) & (c["l"] == 0):
        if U > I32(UGQ_NS):
            hx.atomic_umax64(c["ugq"], _mcnt_hi(c))
            old = hx.atomic_add64(c["ugq"], 1)
            v = fx.min(I32(old & fx.Int64(0xFFFFFFFF)) + I32(UGQ_NS), U)
        else:
            v = U
    return v


@ASTRewriter.transform
def _ugq_release(c, ok, uip):
    """(ugfix) the quad lead's lane 0, past a meet every wave of the quad entered after s_wait_storecnt 0: group uip's entry gets its arrival
    (_mcnt_release's umax + add). uip < 0: no previous group."""
    if (((c["w"] % 4) == 0) & (c["l"] == 0)) & (uip >= I32(0)) & (ok != I32(0)):
        a = c["mcnt"] + i64(uip) * 8
        hx.atomic_umax64(a, _mcnt_hi(c))
        hx.atomic_add64(a, 1)


@ASTRewriter.transform
def ug_union_q(c, i, TR):
    """(cN C1 ugfix / ugq) The main waves' routed UG (ug_union's u16 + uet + mcnt target path) with the quads as workers: quad q = waves
    4 q .. 4 q + 3, wave tile w % 4. Groups: ugfix -- ug_union's static slots (q, then 4 + q, 6 + q, ..: _ug_G, the stripe bit as before);
    ugq -- slot q of the striped prefix, then the queue (lead lane's take, handed over in its arrival word). Per group: the entry table +
    uni_pick, ug_body1t, silu, amax -> LDS, s_wait_asynccnt / storecnt 0, arrival, the quad's meet (the previous group released), the 32-col
    amax, ug_epi_w. Past the last group: drain, a last meet + release, the main waves' barrier (as ug_union ends)."""
    w, l = c["w"], c["l"]
    assert "udir" in c and "u16" in c and "uet" in c and "mcnt" in c and "dm" not in c and c.get("ktop", TOPK) == TOPK, "ug_union_q: the target's u16 / uet / mcnt path only"
    QU = "ugq" in c
    nr = _uet_build(c)
    U = nr * NUG
    u0 = (U * i) // (CTAS_R)
    u1 = (U * (i + 1)) // (CTAS_R)
    q = ufl(w // 4)
    qq = w % 4
    lim = _ug_lim(c, u1, U)
    G = _ug_G(c, u0, i, q)
    k = I32(0)
    uip = I32(-1)
    ok = I32(1)
    while (G < lim) & (ok != I32(0)):
        ui = G // NUG
        g = G % NUG
        nx = I32(0)
        if fx.const_expr(QU):
            nx = _ugq_take(c, U)   # (the returning add in flight through the group's K loop)
        e, n, pk = _uet_get(c, ui, TR)
        hx.diag_entry(ui, e | (n << 9))
        ex = i64(e)
        acc1 = ug_body1t(c, pk, c["w13"] + ex * W13_E + i64(g) * (4 * W13_TS), c["s13"] + ex * S13_E + i64(g) * (2 * W13_KC), qq)
        x = []
        am = F32(0.0)
        for qv in range_constexpr(8):
            xv = silu_clamp(acc1[qv], acc1[qv].shuffle_xor(16, 32))
            x.append(xv)
            am = fx.max(am, abs(xv))
        ab = _ugq_amax(c, k)
        hx.lstore(ab + (w * 32 + l) * 4, am)
        hx.wait_asynccnt0()   # (S2 oa2, as ug_union's round 0: this wave's shdn copies landed; a no-op past the first group)
        hx.wait_storecnt0()   # the previous group's MID puts (issued before this group's weight stream) acknowledged
        _ugq_arrive(c, k, nx)
        mr = _ugq_meet(c, k)
        ok = (mr >= I32(0)).select(I32(1), I32(0))
        _ugq_release(c, ok, uip)
        b0 = w - qq
        amx = hx.lload(ab + (b0 * 32 + l) * 4, F32)
        for j in range_constexpr(1, 4):
            amx = fx.max(amx, hx.lload(ab + ((b0 + j) * 32 + l) * 4, F32))
        ug_epi_w(c, ui, g, n, x, amx, qq)
        uip = ui
        if fx.const_expr(QU):
            G = (mr >= I32(0)).select(mr, U)
        else:
            G = _ug_G(c, u0, i, 2 * (k + 2) + q)
        k = k + 1
    hx.wait_asynccnt0()
    hx.wait_storecnt0()
    _ugq_arrive(c, k, I32(0))
    mf = _ugq_meet(c, k)
    _ugq_release(c, (mf >= I32(0)).select(ok, I32(0)), uip)
    hx.bar()   # (as ug_union's last barrier: every main wave past its UG before the layer goes on)


@ASTRewriter.transform
def dn_union(c, i, TR):
    """Main waves (0..7) of routed CTA i (0..239): its union units [i U / 240, (i + 1) U / 240) of U = nuni x NDN. Per entry ui
    (expert e, n <= 16 picks): waves w stage token w / w + 8's MID row (mid_ll) into DNU_STG0 / STG1; each wave then takes the
    entry's tiles t_lo + w + 8 k of its range: A = e's FP4 tile (the next tile's in flight), B = the 16 staged rows (lane token
    tl), dn_row's 5-step WMMA chain; lane (tl < n, half h) puts cols 16 tt + 8 h .. + 8 of pick pk as 4 LL words of bf16 pairs
    (_bf16_mul1 of acc x wt) at DY[pk][H / 2]."""
    l, sm = c["l"], c["sm"]
    ws = hx.wave_s()
    tl = l % 16
    if fx.const_expr("uet" in c):   # (uet) the UG's entry table and count (this layer, this CTA's main waves)
        ms = None
        nuni = ufl(hx.lload(sm + UNI_NW, I32))
    else:
        ms, nuni = uni_masks(c)   # (cN lazy, c["lazy"]) the total only; each entry re-derives the masks (opaque lane) instead of holding 12 x udir_layers masks across the entry loop and its barriers; below lazy_min they are held
    U = nuni * NDN
    u0 = (I32(i) * U) // CTAS_R
    u1 = ((I32(i) + 1) * U) // CTAS_R
    lo = lane_offs(l, False)
    for ke in range_constexpr(DNU_EMAX):
        ui = u0 // NDN + ke
        if (ui * NDN < u1) & (ui < nuni):
            e, n, pk = _ug_entry(c, ms, ui, l, None, TR)
            t_lo = fx.max(u0, ui * NDN) - ui * NDN
            t_hi = fx.min(u1, (ui + 1) * NDN) - ui * NDN
            ntw = fx.max((t_hi - t_lo - ws + 7) // 8, I32(0))   # this wave's tiles of the entry
            if fx.const_expr("dnt" in c):   # (down-chain dnt) the entry's weight stream by TDM through the wave's UG ring
                _dnt_entry(c, e, n, pk, ui, t_lo, ntw, l)
            else:
                def aload(it_):
                    tt_ = fx.min(t_lo + ws + it_ * 8, I32(NDN - 1))
                    wb_ = c["w2"] + i64(e) * W2_E + i64(tt_) * W2_TS
                    sb_ = c["s2"] + i64(e) * S2_E + i64(tt_ // 2) * W2_KC + i64(tt_ % 2) * 64
                    return [lda(wb_ + i64(ks * 1024), sb_ + i64(ks * 128), lo) for ks in range(DNU)]

                aq = aload(I32(0))   # the first tile's weights issued before the MID rows' wait
                sched_barrier()
                if fx.const_expr("midlane" in c):   # (cN c1s1 S1b) the entry's counter waited ONCE (wave 0 lane 0) and broadcast; the rows read once
                    _mid_stage(c, ui, ui, n, ws, l, sm + DNU_STG0 + ws * PALW, sm + DNU_STG1 + ws * PALW, DYC_MW)
                else:
                    if ws < n:
                        if fx.const_expr("mcnt" in c):   # (cN midfix) with the MID arrival counters mid_ll reads ONCE: wait the entry's counter first (as dn_row does)
                            _mcnt_wait(c, ui)
                        mid_ll(c, mid_row(c, ui, ws), l, sm + DNU_STG0 + ws * PALW, ui | (ws << 9) | (7 << 16))   # (failure record: entry, token slot, wave role 7 = the union down)
                    if ws + 8 < n:
                        if fx.const_expr("mcnt" in c):
                            _mcnt_wait(c, ui)
                        mid_ll(c, mid_row(c, ui, ws + 8), l, sm + DNU_STG1 + ws * PALW, ui | ((ws + 8) << 9) | (7 << 16))
                hx.bar()   # the main waves only (named barrier of waves 0..7: the helpers run the shared down meanwhile)
                wt = hx.lload(sm + O_WTS + pk * 4, F32)
                rowb = (tl < 8).select(sm + DNU_STG0 + tl * PALW, sm + DNU_STG1 + (tl - 8) * PALW)
                B = [(ldb_l(rowb, ks, l), hx.lload(rowb + 640 + ks * 4, I32)) for ks in range(DNU)]
                for it in range(ntw):
                    tt = t_lo + ws + it * 8
                    cur = aq
                    aq = aload(it + 1)   # the next tile's weights in flight during this tile's WMMAs
                    sched_barrier()
                    acc = fx.Vector.filled(8, 0.0, F32)
                    for ks in range_constexpr(DNU):
                        acc = wmma_fp4(avec(cur[ks]), cur[ks][2], B[ks][0], B[ks][1], acc)
                    if tl < n:
                        wb0 = i64(pk * (H // 2) + tt * 8 + (l // 16) * 4)
                        dwd = [_bf16_mul1(acc[2 * q], wt) | (_bf16_mul1(acc[2 * q + 1], wt) << 16) for q in range(4)]
                        for q2 in range_constexpr(2):   # (borrow b128) the 4 LL words (32 B, word wb0 a multiple of 4) as 2 b128 SCOPE_SYS stores, not 4 8-byte ones: same bytes / addresses; dn_combine_peek's 8-byte peeks unchanged
                            hx.put2_b128(c["dy"] + (wb0 + i64(2 * q2)) * 8, dwd[2 * q2], dwd[2 * q2 + 1], c["mtag"])
                hx.bar()   # the staging is the next entry's
            if fx.const_expr("dyc" in c):   # (cN c1s1 S1) wave 0: the entry's tile-picks on this CTA into the histogram (past the entry: off its MID wait / weights)
                if ws == 0:
                    _dyc_add_span(c, DYC_L, _dyc_cg(c, n, pk, TR), t_lo, t_hi)


# ---- (down-chain dnt) the routed down's weight stream by TDM ---------------------------------------------------------------------
# dn_union / dn_union_q keep a wave's A operand in VGPRs one tile ahead (lda: this tile's 5 K steps + the next tile's in flight,
# ~5.8-11.5 KB a wave). The UG's measurement on the same weights' layout (ugt, struct-S1 11-26: "the per-wave A bytes in flight set
# the speed") and the down's rate (dnqts1: a routed CTA's down loop 45 us for ~1 MB at TR 72, ~22 GB/s a CTA, the UG's ~40 with 16
# waves) say the down's stream is in-flight bound. dnt: a wave's tiles (5 K steps x 1024 B = W2_TS, contiguous) move by TDM into
# the wave's UG ring (ugt_base: dead in the down -- the main waves' UG is over, the helpers' second round runs ug_body1 in VGPRs and
# never touches the rings; lds_map lists the rings in the down phase), DNT_NB tiles a wave in flight; each lane reads its operand
# back from LDS (lane l: bytes 16 l .. of each 512 B half, as lda); the scale codes stay b32 global loads, issued with their tile's
# TDM (DNT_NB x DNU VGPRs instead of lda's next tile ~45). The same WMMA operands in the same K order, the same DY words / tags:
# bit for bit (class A). Tiles past a wave's range load a 64 B dummy (L2-hot scale codes) so every tensorcnt wait is the same count.
DNT_NB = UGT_WB // W2_TS                     # 3 tiles of 5 KB in a wave's 16 KB ring
assert DNT_NB >= 2 and DNT_NB * W2_TS <= UGT_WB


def _dnt_w(c, e, tt):
    """(dnt; plain python) expert e's down tile tt: its 5 K steps' weights (W2_TS bytes, contiguous)."""
    return c["w2"] + i64(e) * W2_E + i64(tt) * W2_TS


def _dnt_s(c, e, tt, lo1):
    """(dnt; plain python) lane's scale codes of tile tt's 5 K steps (lda's third load), issued now."""
    sb = c["s2"] + i64(e) * S2_E + i64(tt // 2) * W2_KC + i64(tt % 2) * 64
    return [hx.gload(sb + i64(ks * 128) + lo1, I32, nt=True) for ks in range(DNU)]


def _dnt_a(bb, ks, l):
    """(dnt; plain python) lane l's A operand of K step ks from the ring slot at bb (lda's two 16 B: lane_offs(l, False) = 16 l)."""
    pa = bb + ks * 1024 + l * 16
    return (hx.lload(pa, I32, 4, align=16), hx.lload(pa + 512, I32, 4, align=16))


def _dnt_issue(c, e, tt, bb, real, g1t, g1d):
    """(dnt; plain python, the caller's runtime branch picks) tile tt's weights into slot bb, or the 64 B dummy."""
    if real:
        tdm_ld(bb, _dnt_w(c, e, tt), g1t)
    else:
        tdm_ld(bb, c["s2"] + i64(e) * S2_E, g1d)


@ASTRewriter.transform
def _dnt_tile(c, bb, sck, B, n, pk, wt, tt, l):
    """(dnt) one tile of the union down from ring slot bb: dn_union's 5-step WMMA chain (A from LDS, the next step's read ahead) and
    its DY stores (lane tl < n: cols 16 tt + 8 (l // 16) of pick pk, _bf16_mul1, 2 b128 SYS stores)."""
    tl = l % 16
    pre = [_dnt_a(bb, 0, l)]
    acc = fx.Vector.filled(8, 0.0, F32)
    for ks in range_constexpr(DNU):
        if fx.const_expr(ks + 1 < DNU):
            pre.append(_dnt_a(bb, ks + 1, l))
            sched_barrier()
        acc = wmma_fp4(avec(pre[ks]), sck[ks], B[ks][0], B[ks][1], acc)
    if tl < n:
        wb0 = i64(pk * (H // 2) + tt * 8 + (l // 16) * 4)
        dwd = [_bf16_mul1(acc[2 * q], wt) | (_bf16_mul1(acc[2 * q + 1], wt) << 16) for q in range(4)]
        for q2 in range_constexpr(2):
            hx.put2_b128(c["dy"] + (wb0 + i64(2 * q2)) * 8, dwd[2 * q2], dwd[2 * q2 + 1], c["mtag"])


@ASTRewriter.transform
def _dnt_entry(c, e, n, pk, ui, t_lo, ntw, l):
    """(dnt) dn_union's entry ui (expert e, n picks, lane pick pk) on this main wave: its tiles t_lo + ws + 8 it (it < ntw) streamed
    DNT_NB deep through the wave's UG ring; the MID staging, barriers and DY words as dn_union's."""
    sm = c["sm"]
    ws = hx.wave_s()
    tl = l % 16
    NB = DNT_NB
    ring = sm + ugt_base(ws)
    g1t = tdm_g1(W2_TS // 4, 1)
    g1d = tdm_g1(16, 1)
    lo1 = i64((l % 16) * 4)
    sc = []
    for q in range_constexpr(NB):   # the first DNT_NB tiles issued before the MID rows' wait (dn_union: the first one)
        tq_ = fx.min(t_lo + ws + q * 8, I32(NDN - 1))
        if I32(q) < ntw:
            _dnt_issue(c, e, tq_, ring + q * W2_TS, True, g1t, g1d)
        else:
            _dnt_issue(c, e, tq_, ring + q * W2_TS, False, g1t, g1d)
        sc.append(_dnt_s(c, e, tq_, lo1))
    sched_barrier()
    if fx.const_expr("midlane" in c):   # (cN c1s1 S1b) as dn_union's
        _mid_stage(c, ui, ui, n, ws, l, sm + DNU_STG0 + ws * PALW, sm + DNU_STG1 + ws * PALW, DYC_MW)
    else:
        if ws < n:
            if fx.const_expr("mcnt" in c):
                _mcnt_wait(c, ui)
            mid_ll(c, mid_row(c, ui, ws), l, sm + DNU_STG0 + ws * PALW, ui | (ws << 9) | (7 << 16))
        if ws + 8 < n:
            if fx.const_expr("mcnt" in c):
                _mcnt_wait(c, ui)
            mid_ll(c, mid_row(c, ui, ws + 8), l, sm + DNU_STG1 + ws * PALW, ui | ((ws + 8) << 9) | (7 << 16))
    hx.bar()   # the main waves only
    wt = hx.lload(sm + O_WTS + pk * 4, F32)
    rowb = (tl < 8).select(sm + DNU_STG0 + tl * PALW, sm + DNU_STG1 + (tl - 8) * PALW)
    B = [(ldb_l(rowb, ks, l), hx.lload(rowb + 640 + ks * 4, I32)) for ks in range(DNU)]
    for it3 in range((ntw + (NB - 1)) // NB):   # NB tiles a trip: every ring slot static (slot q = tile it3 NB + q)
        for q in range_constexpr(NB):
            it = it3 * NB + q
            tdm_wait(NB - 1)   # NB in flight: the oldest (slot q) has landed
            bb = ring + q * W2_TS
            if it < ntw:
                _dnt_tile(c, bb, sc[q], B, n, pk, wt, t_lo + ws + it * 8, l)
            llvm.inline_asm(None, [], "s_wait_dscnt 0x0", "~{memory}", has_side_effects=True)   # slot q's LDS reads done before the TDM rewrites it
            tn_ = fx.min(t_lo + ws + (it + NB) * 8, I32(NDN - 1))
            if it + NB < ntw:
                _dnt_issue(c, e, tn_, bb, True, g1t, g1d)
            else:
                _dnt_issue(c, e, tn_, bb, False, g1t, g1d)
            sc = sc[:q] + [_dnt_s(c, e, tn_, lo1)] + sc[q + 1:]
    tdm_wait(0)   # the trailing dummies: the ring is clean for the next entry
    hx.bar()   # the staging is the next entry's


@ASTRewriter.transform
def _dnt_unit(c, e, n, pk, ui, t0_, l):
    """(dnt) dn_union_q's unit (entry ui, wave tiles t0_ + 8 it, it < DNQ_TILES) streamed through the wave's UG ring: the first
    DNT_NB tiles before the MID rows (dnq_mf's fast path or the counter + mid_ll), the rest as slots free; the next unit's take at the
    last tile, before its stores (take_ahead), returned for _dnq_land."""
    sm = c["sm"]
    ws = hx.wave_s()
    tl = l % 16
    NB = DNT_NB
    T = DNQ_TILES
    ring = sm + ugt_base(ws)
    g1t = tdm_g1(W2_TS // 4, 1)
    g1d = tdm_g1(16, 1)
    lo1 = i64((l % 16) * 4)
    sc = []
    for q in range_constexpr(min(NB, T)):
        tq_ = t0_ + q * 8
        _dnt_issue(c, e, tq_, ring + q * W2_TS, True, g1t, g1d)
        sc.append(_dnt_s(c, e, tq_, lo1))
    sched_barrier()
    if fx.const_expr("dnqmf" in c):
        if ws < n:
            _dnq_mid_fast(c, ui, ws, l, sm + DNU_STG0 + ws * PALW, ui | (ws << 9) | (7 << 16))
        if ws + 8 < n:
            _dnq_mid_fast(c, ui, ws + 8, l, sm + DNU_STG1 + ws * PALW, ui | ((ws + 8) << 9) | (7 << 16))
    elif fx.const_expr("midlane" in c):   # (cN c1s1 S1b) as dn_union's (key: t0_ - ws = this unit's first tile, with ui unique a unit)
        _mid_stage(c, ui, ui * NDN + t0_ - ws, n, ws, l, sm + DNU_STG0 + ws * PALW, sm + DNU_STG1 + ws * PALW, DYC_MW)
    else:
        if ws < n:
            if fx.const_expr("mcnt" in c):
                _mcnt_wait(c, ui)
            mid_ll(c, mid_row(c, ui, ws), l, sm + DNU_STG0 + ws * PALW, ui | (ws << 9) | (7 << 16))
        if ws + 8 < n:
            if fx.const_expr("mcnt" in c):
                _mcnt_wait(c, ui)
            mid_ll(c, mid_row(c, ui, ws + 8), l, sm + DNU_STG1 + ws * PALW, ui | ((ws + 8) << 9) | (7 << 16))
    hx.bar()
    wt = hx.lload(sm + O_WTS + pk * 4, F32)
    rowb = (tl < 8).select(sm + DNU_STG0 + tl * PALW, sm + DNU_STG1 + (tl - 8) * PALW)
    B = [(ldb_l(rowb, ks, l), hx.lload(rowb + 640 + ks * 4, I32)) for ks in range(DNU)]
    nxt = I32(0)
    for it in range_constexpr(T):
        q = it % NB
        tdm_wait(min(T, NB + it) - it - 1)   # issued so far: min(T, NB + it); tile it is the oldest outstanding
        bb = ring + q * W2_TS
        if fx.const_expr(it + 1 == T):   # (take_ahead) the next unit's take before this unit's last stores
            nxt = _dnq_take(c)
        _dnt_tile(c, bb, sc[q], B, n, pk, wt, t0_ + it * 8, l)
        if fx.const_expr(it + NB < T):
            llvm.inline_asm(None, [], "s_wait_dscnt 0x0", "~{memory}", has_side_effects=True)
            tn_ = t0_ + (it + NB) * 8
            _dnt_issue(c, e, tn_, bb, True, g1t, g1d)
            sc = sc[:q] + [_dnt_s(c, e, tn_, lo1)] + sc[q + 1:]
    return nxt


# ---- (dn-queue C, dnq) the routed down's units from a per-layer queue, taken in arrival order (gfx950 run_down_y / take_ahead) -----
# dn_union gives routed CTA i the static unit range [i U / 240, (i + 1) U / 240): a CTA whose UG / MID ended late holds the layer's
# last DY words (aw2cb1: ~20 us a layer of the DN -> push tail at TR 96 waits the slowest CTA's DY). Here a unit = (union entry ui,
# block bk of DNQ_TILES x 8 adjacent-by-wave 16-col tiles: wave w its tiles bk 8 DNQ_TILES + w + 8 j, j < DNQ_TILES) and the CTAs
# take units from ONE word a layer as they get there (lane 0 of wave 0, 64-bit: hi = the step epoch + 1, lo = the count; umax wipes
# a stale count, add returns the unit -- push_done's / the MID counters' umax + add), so the first CTAs to arrive run more units and
# the late ones fewer. The next unit is taken at the unit's last tile, BEFORE its DY stores (take_ahead: a take before the work let
# the first CTAs claim two units each and the last none; one after the stores waited their acknowledgements -- 950 12-05), its value
# broadcast through one LDS word (DNQ_SLOT) at the unit's closing LDS barrier. The queue word: rcnt's layer slot + DNQ_OFF (its own
# 128 B line past the 40 slice counters). Same DY words / tags / values as dn_union (a unit's tiles are the same WMMA chains); the
# MID rows of a unit's entry are staged once a unit (an entry's DNQ_BLKS units each stage them: ~10 x dn_union's MID reads, brief
# section 2 -- small next to the weights).
DNQ_TILES = 4                                # tiles a wave a unit (950 down_y_wave_tasks: 4 x 16 rows): a unit = 8 x 4 x 16 = 512 cols
DNQ_BLKS = NDN // (8 * DNQ_TILES)            # units an entry (10)
assert DNQ_BLKS * 8 * DNQ_TILES == NDN
assert RPG * DNQ_TILES <= 32 and NDN == 8 * NRC, "dycnt (_dyc_add_unit): a queue unit = DNQ_TILES whole slices of 8 tiles, one lane a (row group, slice) cell"
DNQ_OFF = 384                                # bytes into rcnt's layer slot (RCSTR 512: the 40 slice counters end at 320) -- the queue word on its own 128 B line
DNQ_SLOT = DNU_PK                            # LDS: the taken unit's broadcast word (DNU_PK is written only in part 2, past dn_union's bar_all)
DNQ_ENT = DNU_PK + 16                        # LDS: the union entry table [NENT_MAX] i32 = expert | layer << 16, built once a layer a CTA (_dnq_ent_build)
assert DNQ_ENT + 4 * NENT_MAX <= DNU_PK + DNU_PMAX * 256, "dn-queue C: the entry table must fit DNU_PK's block"
# (uet) the UG-built table lives from the UG's entry (part 0) to the down (part 1): NOT in DNU_PK's block (the previous layer's part-2
# push rows dpk = DNU_PK + 256 p overlap it -- main 12-08: no "probably ordered" region), but in the legacy union's overflow picks O_OVP
# (moe_union only; the udir path never writes O_OVP; union_init zeroes O_CNT2 / O_OVN, not O_OVP). Word 0: the entry count, then the table.
UNI_NW = O_OVP                               # (uet) the layer's union entry count (the down reads it: SGPRs do not cross layer parts)
UNI_ENT = O_OVP + 16                         # (uet) the union entry table [NENT_MAX] i32 = expert | layer << 16 (uni_find's order)
assert UNI_ENT + 4 * NENT_MAX <= O_OVP + NPCAP * 4 and NENT_MAX <= NPCAP, ("uet: the entry table must fit O_OVP", NENT_MAX, NPCAP)


@ASTRewriter.transform
def _dnq_ent_build(c, ent=None):
    """(dnq; main 12-08: the union derived ONCE a layer, cached in LDS, never per unit) the CTA's union entry table: entry ui ->
    expert e | (layer << 16), in uni_find's order (uni_masks' list order: layer-major, experts ascending), and the entry count.
    The chunk masks are made one at a time from the O_CNT words (uni_masks' predicates: layer k = the experts with more than 16 k
    picks) and dropped at once -- never the 12 x udir_layers masks live together (build-gate 12-08: holding them flipped TR96
    r0/r1/r3 sgpr_spill 205 -> 299). Wave w writes the chunks w mod 8 (each set lane at the prefix count + its chunk rank); the
    units then read their entry's expert / layer and run uni_pick only (no uni_masks / uni_find per unit: sp medCTA 3.7-4.3 us)."""
    l, sm = c["l"], c["sm"]
    ws = hx.wave_s()
    nl = udir_layers(c)
    nch = c.get("rne", NE) // 32
    cns = [hx.lload(sm + O_CNT + (cc * 32 + l) * 4, I32) for cc in range(nch)]
    base = I32(0)
    for k in range_constexpr(nl):
        for cc in range_constexpr(nch):
            m = ballot(cns[cc] > MAXTOK * k)
            if (ws == I32((k * nch + cc) % 8)) & (((m >> l) & 1) != 0):
                hx.lstore(sm + (DNQ_ENT if ent is None else ent) + (base + mbcnt(m)) * 4, I32(32 * cc + (k << 16)) + l)
            base = base + popc(m)
    return base


def _dnq_entry(c, ui, TR):
    """(dnq; plain python) entry ui's expert e, its pick count n (<= MAXTOK) and lane token slot tl's pick pk, from the LDS entry table
    (_dnq_ent_build) + uni_pick (uni_entry's values: the same e / layer, the same pick ranks)."""
    v = ufl(hx.lload(c["sm"] + (UNI_ENT if "uet" in c else DNQ_ENT) + ui * 4, I32))
    e = v & I32(0xFFFF)
    cu = dict(c, l=hx.opaque_v(fx.thread_idx.x) % 32)   # (an opaque lane: the pick chunks are re-read a unit, not held across the loop)
    if udir_layers(c) == 1:
        return (e,) + tuple(uni_pick(cu, e, uni_picks(cu), TR))
    return (e,) + tuple(uni_pick(cu, e, uni_picks(cu), TR, v >> 16))


@ASTRewriter.transform
def _dnq_take(c):
    """(dnq) lane 0 of wave 0: take the layer's next unit (umax to this step's epoch, then add 1; the old count) -- the returning
    atomic is issued here and waited where its value is stored (_dnq_land). Other lanes: 0."""
    v = I32(0)
    if (hx.wave_s() == 0) & (c["l"] == 0):
        hi = (fx.Int64(c["mep"]) & fx.Int64(0xFFFFFFFF)) << fx.Int64(32)
        hx.atomic_umax64(c["dnq"], hi)
        old = hx.atomic_add64(c["dnq"], 1)
        v = I32(old & fx.Int64(0xFFFFFFFF))
    return v


@ASTRewriter.transform
def _dnq_land(c, v):
    """(dnq) lane 0 of wave 0 stores its take v into DNQ_SLOT, the main waves' LDS barrier, every lane reads it (scalar)."""
    if (hx.wave_s() == 0) & (c["l"] == 0):
        hx.lstore(c["sm"] + DNQ_SLOT, v)
    hx.bar_lds()
    return ufl(hx.lload(c["sm"] + DNQ_SLOT, I32))


@ASTRewriter.transform
def _dnq_mid_fast(c, ui, pos, l, dst, dg):
    """(dn-queue C2, dnq_mf) one MID row of a queue unit staged without the arrival counter's round trip on the common path:
    lanes l < NUG peek their 9 LL words at once (SYSTEM scope: coherent, no WGP$ acquire needed -- each 8 B carries its tag), issued
    right behind the unit's first-tile weights, so the row's round trip overlaps the weights' instead of following the counter read
    + acquire (whose s_wait_loadcnt 0 also waited those weights). All words in (dnqts2: 100% of units find the entry complete) ->
    stored to LDS as mid_ll does. Any lane missing a tag -> the original path: ONE lane waits the entry's counter (_mcnt_wait), then
    mid_ll's own bounded per-word poll (no 18-lane polling before the counter says the row is in)."""
    ad = mid_row(c, ui, pos)
    mt_ = hx.hang_tag(c["mtag"], hx.SITE_MID_LL)
    lc = fx.min(l, I32(NUG - 1))   # (lanes >= NUG read lane NUG - 1's block again: no divergent loads)
    a = ad + i64(lc * 72)
    pg = [hx.peek(a + i64(8 * k)) for k in range(9)]
    bad = I32(0)
    for k in range_constexpr(9):
        bad = bad | (pg[k][1] != mt_).select(I32(1), I32(0))
    if ballot((l < NUG) & (bad != I32(0))) == I32(0):
        if l < NUG:
            hx.lstore(dst + l * 32, fx.Vector.from_elements([pg[k][0] for k in range(4)], I32), align=16)
            hx.lstore(dst + l * 32 + 16, fx.Vector.from_elements([pg[k][0] for k in range(4, 8)], I32), align=16)
            hx.lstore(dst + MROW + l, pg[8][0].to(fx.Int8))
        if (l >= NUG) & (l < KCODES):
            zv = fx.Vector.from_elements([I32(0)] * 4, I32)
            hx.lstore(dst + l * 32, zv, align=16)
            hx.lstore(dst + l * 32 + 16, zv, align=16)
            hx.lstore(dst + MROW + l, I32(1).to(fx.Int8))
    else:
        if fx.const_expr("mcnt" in c):
            _mcnt_wait(c, ui)
        mid_ll(c, ad, l, dst, dg)


@ASTRewriter.transform
def dn_union_q(c, TR):
    """(dn-queue C) Main waves (0..7) of a routed CTA: union down units from the layer's queue (block comment above) until it
    is past U = nuni x DNQ_BLKS. Per unit: the entry's MID rows staged (mid_ll, waves w / w + 8 as dn_union), wave w's DNQ_TILES
    tiles (dn_row's 5-step WMMA chain, the next tile's weights in flight), each lane (tl < n) puts its 8 cols of pick pk as 2 b128
    DY stores (dn_union's words, _bf16_mul1); the next unit taken before the last tile's stores."""
    l, sm = c["l"], c["sm"]
    ws = hx.wave_s()
    tl = l % 16
    first = _dnq_take(c)   # the first unit's take in flight while the entry table is built
    if fx.const_expr("uet" in c):   # (uet) the UG built this layer's table and count: read only
        nuni = ufl(hx.lload(c["sm"] + UNI_NW, I32))
    else:
        nuni = _dnq_ent_build(c)
    U = nuni * DNQ_BLKS
    lo = lane_offs(l, False)
    unit = _dnq_land(c, first)   # (its LDS barrier also publishes the entry table)
    while unit < U:
        ui = unit // DNQ_BLKS
        t0_ = (unit % DNQ_BLKS) * (8 * DNQ_TILES) + ws
        e, n, pk = _dnq_entry(c, ui, TR)
        if fx.const_expr("dnqchk" in c):   # (DIAGNOSTIC dnq_chk) the table's entry against uni_entry_lz's (the UG's derivation): any lane differing -> STOP, record site 15, extra 0xDC << 24 | ui
            ms2, _n2 = uni_masks(dict(c, l=hx.opaque_v(fx.thread_idx.x) % 32))
            e2, n2, pk2 = uni_entry_lz(c, ms2, ui, l, None, TR)
            hx.poll_fail_w((e2 != e) | (n2 != n) | ((tl < n) & (pk2 != pk)), hx.SITE_DN_DY, I32(0xDC << 24) | ui)
        if fx.const_expr("dnt" in c):   # (down-chain dnt) the unit's weight stream by TDM through the wave's UG ring
            nxt = _dnt_unit(c, e, n, pk, ui, t0_, l)
        else:
            def aload(it_):
                tt_ = fx.min(t0_ + it_ * 8, I32(NDN - 1))
                wb_ = c["w2"] + i64(e) * W2_E + i64(tt_) * W2_TS
                sb_ = c["s2"] + i64(e) * S2_E + i64(tt_ // 2) * W2_KC + i64(tt_ % 2) * 64
                return [lda(wb_ + i64(ks * 1024), sb_ + i64(ks * 128), lo) for ks in range(DNU)]

            aq = aload(0)   # the first tile's weights issued before the MID rows' wait
            sched_barrier()
            if fx.const_expr("dnqmf" in c):   # (dn-queue C2) the rows' words issued behind the weights, the counter only on a miss
                if ws < n:
                    _dnq_mid_fast(c, ui, ws, l, sm + DNU_STG0 + ws * PALW, ui | (ws << 9) | (7 << 16))
                if ws + 8 < n:
                    _dnq_mid_fast(c, ui, ws + 8, l, sm + DNU_STG1 + ws * PALW, ui | ((ws + 8) << 9) | (7 << 16))
            elif fx.const_expr("midlane" in c):   # (cN c1s1 S1b) as dn_union's (key: the unit)
                _mid_stage(c, ui, unit, n, ws, l, sm + DNU_STG0 + ws * PALW, sm + DNU_STG1 + ws * PALW, DYC_MW)
            else:
                if ws < n:
                    if fx.const_expr("mcnt" in c):
                        _mcnt_wait(c, ui)
                    mid_ll(c, mid_row(c, ui, ws), l, sm + DNU_STG0 + ws * PALW, ui | (ws << 9) | (7 << 16))
                if ws + 8 < n:
                    if fx.const_expr("mcnt" in c):
                        _mcnt_wait(c, ui)
                    mid_ll(c, mid_row(c, ui, ws + 8), l, sm + DNU_STG1 + ws * PALW, ui | ((ws + 8) << 9) | (7 << 16))
            hx.bar()   # the main waves only (the helpers run the shared down meanwhile)
            wt = hx.lload(sm + O_WTS + pk * 4, F32)
            rowb = (tl < 8).select(sm + DNU_STG0 + tl * PALW, sm + DNU_STG1 + (tl - 8) * PALW)
            B = [(ldb_l(rowb, ks, l), hx.lload(rowb + 640 + ks * 4, I32)) for ks in range(DNU)]
            nxt = I32(0)
            for it in range_constexpr(DNQ_TILES):
                tt = t0_ + it * 8
                cur = aq
                if fx.const_expr(it + 1 < DNQ_TILES):
                    aq = aload(it + 1)
                sched_barrier()
                acc = fx.Vector.filled(8, 0.0, F32)
                for ks in range_constexpr(DNU):
                    acc = wmma_fp4(avec(cur[ks]), cur[ks][2], B[ks][0], B[ks][1], acc)
                if fx.const_expr(it + 1 == DNQ_TILES):   # (take_ahead) the next unit's take before this unit's last stores
                    nxt = _dnq_take(c)
                if tl < n:
                    wb0 = i64(pk * (H // 2) + tt * 8 + (l // 16) * 4)
                    dwd = [_bf16_mul1(acc[2 * q], wt) | (_bf16_mul1(acc[2 * q + 1], wt) << 16) for q in range(4)]
                    for q2 in range_constexpr(2):
                        hx.put2_b128(c["dy"] + (wb0 + i64(2 * q2)) * 8, dwd[2 * q2], dwd[2 * q2 + 1], c["mtag"])
        if fx.const_expr("dyc" in c):   # (cN c1s1 S1) wave 0: the unit's tile-picks (DNQ_TILES whole slices) into the histogram
            if ws == 0:
                _dyc_add_unit(c, DYC_L, _dyc_cg(c, n, pk, TR), unit % DNQ_BLKS)
        unit = _dnq_land(c, nxt)   # the closing LDS barrier: the staging is the next unit's, and the take's broadcast


# ---- (down-chain dn16) the helper waves as a second team on the routed down's unit queue ----------------------------------------
# In a routed CTA the helpers (waves 8..15) run the UG's second round and then the rows' shared down (dn_union_shared: one WMMA chain
# a helper), then wait at part 1's bar_all while the 8 main waves run the routed down (dnqts1 TR72: a ~45 us down loop; the UG streams
# with 16 waves at ~40 GB/s a CTA, the down with 8 at ~22). dn16: past their shared down the helpers take units from the SAME
# per-layer queue word as the main waves (dn_union_q), so 16 waves stream the down and the queue balances the two teams and the CTAs.
# Same units, same WMMA chains, same DY words / tags / values (class A); only the executing wave changes.
# The team's own LDS: the MID staging in SHDL (dead once every helper's dn_union_shared has read it: the team's barrier 0), its
# broadcast word and its barrier words in DNU_PK's block (with uet the dnq entry table there is unused; part 2's packed rows come
# after part 1's bar_all). The team barrier is NOT a named barrier (NB_HELP has 9 members: wave 0 + the helpers): each helper's lane 0
# stores (tag, k) as one 64-bit LDS word into its slot of set k % 2, then lanes 0..7 re-read the 8 words (atomic 64-bit LDS loads,
# s_sleep, rounds-bounded: no clock on the helpers) until all hold this layer's tag and count k. Two sets: a wave can only reach
# barrier k + 2 (rewriting set k % 2) after every wave arrived at k + 1, i.e. after every wave left k. A stale word (another layer /
# step, or part 2's packed rows) never matches the 64-bit (tag, k). Waits: LDS only, one word a lane; no new global poll (the MID
# rows' waits are dn_union_q's). The queue word's returning atomic: lane 0 of wave 8, no poll on its 128 B line (as wave 0's).
DNQH_STG0 = SHDL                             # (dn16) the helper team's staged MID rows, tokens 0..7 [8][PALW]
DNQH_STG1 = SHDL + 8 * PALW                  # tokens 8..15
assert DNQH_STG1 + 8 * PALW <= SHDL + 8 * DNU * UNIT8
DNQH_SLOT = DNU_PK + 8                       # (dn16) the team's taken unit (DNQ_SLOT = DNU_PK is the main waves')
DNQH_ARR = DNU_PK + 64                       # (dn16) the team's barrier words [2 sets][8 helpers] x 8 B
DNQH_DONE = 0x7FFFFFFF                       # (dn16 hbar-stop) the unit a failed team barrier lands: >= every layer's U, the team's loop ends
assert DNQH_ARR + 128 <= DNU_PK + 256


@ASTRewriter.transform
def _hbar(c, k):
    """(dn16) the helper team's barrier number k (I32) of this layer (see the block comment): LDS ordering only (s_wait_dscnt 0
    before the arrival word: the staging / the broadcast word are LDS stores; no store-count wait for the DY stores in flight)."""
    l, sm = c["l"], c["sm"]
    tw = hx.wave_s() - 8
    tg = c["mtag"]
    base = sm + DNQH_ARR + (k % 2) * 64
    want = hx._w64(tg, k)
    wcmp = hx._w64(hx.hang_tag(tg, hx.SITE_LDS_TAG_DN), k)   # (cN hangsite, diagnostic: YF_HANGSITE=2 compares against a never-written word; else == want, no code)
    llvm.inline_asm(None, [], "s_wait_dscnt 0x0", "~{memory}", has_side_effects=True)
    if l == 0:
        hx.lstore(base + tw * 8, want, scope="workgroup")
    lc = fx.min(l, I32(7))
    n = I64(0)
    st_ = I32(0)   # (dn16 hbar-stop) this rank's STOP as read on the cold rounds (stop_cold64): a set STOP ends the wait, no failure of its own
    LT_ITERS = hx.park_iters()
    bad = ballot(hx.lload(base + lc * 8, fx.Int64, scope="workgroup") != wcmp)
    while (bad != I32(0)) & (n < I64(LT_ITERS)) & (st_ == I32(0)):
        hx.s_sleep(1)
        n = n + I64(1)
        st_ = hx.stop_cold64(st_, n, hx.SITE_LDS_TAG_DN)
        bad = ballot(hx.lload(base + lc * 8, fx.Int64, scope="workgroup") != wcmp)
    hx.poll_fail((bad != I32(0)) & (st_ == I32(0)), hx.SITE_LDS_TAG_DN, (base & I32(0xFFFFFF)) | I32(5 << 24))   # (who 5: the dn16 helper team)
    llvm.inline_asm(None, [], "", "~{memory}", has_side_effects=True)   # the other waves' LDS stores are read past this point
    return bad == I32(0)   # (dn16 hbar-stop) False: the barrier did not complete (ran out, or STOP): the team leaves its unit loop


@ASTRewriter.transform
def _dnqh_take(c):
    """(dn16) lane 0 of wave 8: the team's take of the layer's next unit (as _dnq_take: umax to the epoch, add 1, the old count)."""
    v = I32(0)
    if (hx.wave_s() == 8) & (c["l"] == 0):
        hi = (fx.Int64(c["mep"]) & fx.Int64(0xFFFFFFFF)) << fx.Int64(32)
        hx.atomic_umax64(c["dnq"], hi)
        old = hx.atomic_add64(c["dnq"], 1)
        v = I32(old & fx.Int64(0xFFFFFFFF))
    return v


@ASTRewriter.transform
def _dnqh_land(c, v, k, alive=None):
    """(dn16) lane 0 of wave 8 stores its take v into DNQH_SLOT, the team's barrier k, every lane reads it (scalar). (dn16 hbar-stop)
    This barrier or the unit's staging barrier (alive) failed: DNQH_DONE, the team's unit loop ends."""
    if (hx.wave_s() == 8) & (c["l"] == 0):
        hx.lstore(c["sm"] + DNQH_SLOT, v)
    ok = _hbar(c, k)
    if fx.const_expr(alive is not None):
        ok = ok & alive
    u = ufl(hx.lload(c["sm"] + DNQH_SLOT, I32))
    return ok.select(u, I32(DNQH_DONE))   # (dn16 hbar-stop) a failed barrier: no take is trusted, the unit loop ends (no global read / write past it)


@ASTRewriter.transform
def dn_union_qh(c, TR):
    """(dn16) Helper waves (8..15) of a routed CTA, past dn_union_shared: dn_union_q's units from the same queue word, team wave
    tw = wave - 8 in place of the main waves' wave index (its tiles t0 + tw + 8 j, its staged tokens tw / tw + 8), the staging in
    SHDL, the team's soft barrier for dn_union_q's two barriers a unit. A operand by lda (VGPR, one tile ahead: the helpers have no
    TDM ring). uet only (the entry table is the UG's, built before the helpers run)."""
    l, sm = c["l"], c["sm"]
    tw = hx.wave_s() - 8
    tl = l % 16
    first = _dnqh_take(c)
    nuni = ufl(hx.lload(sm + UNI_NW, I32))
    U = nuni * DNQ_BLKS
    lo = lane_offs(l, False)
    kb = I32(0)
    unit = _dnqh_land(c, first, kb)   # barrier 0: also every helper's dn_union_shared reads of SHDL are done
    kb = kb + 1
    while unit < U:
        ui = unit // DNQ_BLKS
        t0_ = (unit % DNQ_BLKS) * (8 * DNQ_TILES) + tw
        e, n, pk = _dnq_entry(c, ui, TR)

        def aload(it_):
            tt_ = fx.min(t0_ + it_ * 8, I32(NDN - 1))
            wb_ = c["w2"] + i64(e) * W2_E + i64(tt_) * W2_TS
            sb_ = c["s2"] + i64(e) * S2_E + i64(tt_ // 2) * W2_KC + i64(tt_ % 2) * 64
            return [lda(wb_ + i64(ks * 1024), sb_ + i64(ks * 128), lo) for ks in range(DNU)]

        aq = aload(0)
        sched_barrier()
        if fx.const_expr("dnqmf" in c):
            if tw < n:
                _dnq_mid_fast(c, ui, tw, l, sm + DNQH_STG0 + tw * PALW, ui | (tw << 9) | (7 << 16))
            if tw + 8 < n:
                _dnq_mid_fast(c, ui, tw + 8, l, sm + DNQH_STG1 + tw * PALW, ui | ((tw + 8) << 9) | (7 << 16))
        elif fx.const_expr("midlane" in c):   # (cN c1s1 S1b) the team's wave 8 waits the entry's counter once, its own word (key: the unit)
            _mid_stage(c, ui, unit, n, tw, l, sm + DNQH_STG0 + tw * PALW, sm + DNQH_STG1 + tw * PALW, DYC_MWH)
        else:
            if tw < n:
                if fx.const_expr("mcnt" in c):
                    _mcnt_wait(c, ui)
                mid_ll(c, mid_row(c, ui, tw), l, sm + DNQH_STG0 + tw * PALW, ui | (tw << 9) | (7 << 16))
            if tw + 8 < n:
                if fx.const_expr("mcnt" in c):
                    _mcnt_wait(c, ui)
                mid_ll(c, mid_row(c, ui, tw + 8), l, sm + DNQH_STG1 + tw * PALW, ui | ((tw + 8) << 9) | (7 << 16))
        okm = _hbar(c, kb)   # the unit's MID rows staged; (dn16 hbar-stop) failed: the unit's DY words are not written, the loop ends at its land
        kb = kb + 1
        wt = hx.lload(sm + O_WTS + pk * 4, F32)
        rowb = (tl < 8).select(sm + DNQH_STG0 + tl * PALW, sm + DNQH_STG1 + (tl - 8) * PALW)
        B = [(ldb_l(rowb, ks, l), hx.lload(rowb + 640 + ks * 4, I32)) for ks in range(DNU)]
        nxt = I32(0)
        for it in range_constexpr(DNQ_TILES):
            tt = t0_ + it * 8
            cur = aq
            if fx.const_expr(it + 1 < DNQ_TILES):
                aq = aload(it + 1)
            sched_barrier()
            acc = fx.Vector.filled(8, 0.0, F32)
            for ks in range_constexpr(DNU):
                acc = wmma_fp4(avec(cur[ks]), cur[ks][2], B[ks][0], B[ks][1], acc)
            if fx.const_expr(it + 1 == DNQ_TILES):   # (take_ahead)
                nxt = _dnqh_take(c)
            if (tl < n) & okm:   # (dn16 hbar-stop) no DY word from staging the team barrier did not order
                wb0 = i64(pk * (H // 2) + tt * 8 + (l // 16) * 4)
                dwd = [_bf16_mul1(acc[2 * q], wt) | (_bf16_mul1(acc[2 * q + 1], wt) << 16) for q in range(4)]
                for q2 in range_constexpr(2):
                    hx.put2_b128(c["dy"] + (wb0 + i64(2 * q2)) * 8, dwd[2 * q2], dwd[2 * q2 + 1], c["mtag"])
        if fx.const_expr("dyc" in c):   # (cN c1s1 S1) the team's wave 8: the unit's tile-picks into the team's histogram (none from staging the team barrier did not order)
            if (tw == 0) & okm:
                _dyc_add_unit(c, DYC_H, _dyc_cg(c, n, pk, TR), unit % DNQ_BLKS)
        unit = _dnqh_land(c, nxt, kb, okm)   # the staging is the next unit's, and the take's broadcast
        kb = kb + 1


@ASTRewriter.transform
def dn_union_shared(c, rr, TR):
    """Helper waves (8..15) of a routed CTA: the shared expert's down of its rows rr + RPG p (p < dn_passes(TR)) in one WMMA chain
    a tile (the rows as the tokens): helper 8 + (p % 8) stages row p's shared act (sh_act_q8_to) at DNU_SHS + p PALW and tags it;
    every helper waits the tags, then helper 8 + j does output tile j (A from SHDL, as dn_row's shared tiles) -> f32 at
    DNU_SHP + p 512 (row p's 128 cols)."""
    l, sm = c["l"], c["sm"]
    ws = hx.wave_s()
    tl = l % 16
    NPS = dn_passes(TR)
    for p in range_constexpr(NPS):
        if ws == 8 + p % 8:
            if rr + RPG * p < TR:
                if fx.const_expr("shcnt" in c):   # (cN midfix) with the shared-act counters sh_act_q8_to reads ONCE: wait the row group's counter first (as dn_row does)
                    _shcnt_wait(c, (rr + RPG * p) // 16)
                sh_act_q8_to(c, rr + RPG * p, l, sm + DNU_SHS + p * PALW)
            lds_tag_put(sm + DNU_SHT + p * 4, c["mtag"], l)
    for p in range_constexpr(NPS):
        lds_tag_wait(sm + DNU_SHT + p * 4, c["mtag"], 4)   # (who 4: the union down's shared helpers)
    j = ws - 8
    rowb = sm + DNU_SHS + fx.min(tl, I32(NPS - 1)) * PALW
    B = [(ldb_l(rowb, ks, l), hx.lload(rowb + 640 + ks * 4, I32)) for ks in range(DNU)]
    ra = [lda8_l(sm + SHDL + (j * DNU + ks) * UNIT8, l) for ks in range(DNU)]
    acc = fx.Vector.filled(8, 0.0, F32)
    for ks in range_constexpr(DNU):
        acc = wmma_fp8(avec8(ra[ks]), ra[ks][4], B[ks][0], B[ks][1], acc)
    if (tl < NPS) & (rr + RPG * tl < TR):
        hx.lstore(sm + DNU_SHP + tl * 512 + (j * 16 + (l // 16) * 8) * 4, fx.Vector.from_elements([acc[jj] for jj in range(8)], F32), align=16)


@ASTRewriter.transform
def dn_combine_peek(c, s):
    """(cN dnu) the first read of pass c["dnu_p"]'s row, slice s: the 6 picks' DY words of cols 128 s + 2 t, + 1 (LL, the layer's mtag) for t < 64 (the other lanes a clamped copy: the loads are issued
    by the whole CTA, no divergent code), returned with their addresses so the NEXT pass's reads can be in flight while this pass is summed and pushed (a one-deep pipeline over the passes)."""
    t, r = c["t"], c["row"]
    KT = c.get("ktop", TOPK)
    tc = fx.min(t, I32(63))
    ad = [c["dy"] + (i64(r * KT + k) * (H // 2) + i64(64 * s) + i64(tc)) * 8 for k in range(KT)]
    return ad, [hx.peek(a_) for a_ in ad]


def _cb_bar(c):
    """(band-wide W6a cblds; plain python, not AST-rewritten) the combine pass's handoff barrier: waves 0/1 wrote the packed row to LDS (dpk), wave 0's push_row reads it.
    With c["cblds"] the LDS-only bar_lds (s_wait_dscnt 0 + the named barrier): the pass's data dependency is LDS only, no wave of this CTA reads another's global stores,
    and push_done drains wave 0's stores (s_wait_storecnt 0) before the slice's arrival count, as before. Without it hx.bar(): its release fence also waits the
    previous pass's cross-rank push_row stores (one remote write acknowledgement a pass)."""
    if "cblds" in c:
        hx.bar_lds()
    else:
        hx.bar()


def dn_combine_sum(c, s, ad, pg):
    """(plain python, cN c1s1) the pass's sum: with YF_DYCNT=1 (c["dycm"]: the layer's DY counter already waited, dyc_wait) the words as peeked,
    every tag checked, a miss re-read by one lane (_dn_combine_sum_dyc); else the original per-word poll (_dn_combine_sum0)."""
    if "dycm" in c:
        return _dn_combine_sum_dyc(c, s, ad, pg)
    return _dn_combine_sum0(c, s, ad, pg)


@ASTRewriter.transform
def _dn_combine_sum_dyc(c, s, ad, pg):
    """(cN c1s1 S1) dn_combine_sum past the CTA's DY counter (dyc_wait: c["dycok"] 1 = reached exactly): t < 64 checks the 6 picks' words of its
    peek (every 8 B tag); a word not yet this layer's is re-read by ONE lane a wave with cold back-off until its tag is in (bounded; ran out ->
    SITE_DY_VIS: row, slice, t, the missing picks). No 64-lane poll. The same sum, order and pack as _dn_combine_sum0."""
    mt_ = hx.hang_tag(c["mtag"], hx.SITE_DN_DY)
    t, sm = c["t"], c["sm"]
    l = t % 32
    KT = c.get("ktop", TOPK)
    if t < 64:
        msk = I32(0)
        for k in range_constexpr(KT):
            msk = msk | (pg[k][1] != mt_).select(I32(1 << k), I32(0))
        # (§56.16: a word can trail its counter by ~0.3 s under the poll storm) a miss is re-read by ONE lane of the wave (the lowest missing;
        # the others re-read once after it got its words), every round s_sleep 1 + poll_backoff's cold sleeps, bounded (BACKOFF_POLL_ITERS),
        # STOP-aware; no poll at all past a failed / stopped counter wait (c["dycok"] 0: that wait has its record)
        m = ballot(msk != I32(0))
        n_ = fx.Int32(0)
        st_ = I32(0)
        sw = I32(0)
        lim = (c["dycok"] != I32(0)).select(fx.Int32(hx.BACKOFF_POLL_ITERS), fx.Int32(0))
        while (m != I32(0)) & (n_ < lim) & (st_ == I32(0)):
            hx.s_sleep(1)
            n_ = hx.poll_backoff(n_)
            st_ = hx.stop_cold(st_, n_, hx.SITE_DY_VIS)
            lead = _lowest_lane(m)
            me = (msk != I32(0)) & ((l == lead) | (sw != I32(0)))
            pg = [_peek_if(me & (pg[k][1] != mt_), ad[k], pg[k][0], pg[k][1]) for k in range(KT)]
            msk = I32(0)
            for k in range_constexpr(KT):
                msk = msk | (pg[k][1] != mt_).select(I32(1 << k), I32(0))
            m2 = ballot(msk != I32(0))
            sw = (((m2 >> lead) & I32(1)) == I32(0)).select(I32(1), I32(0))
            m = m2
        hx.poll_fail_w((msk != I32(0)) & (c["dycok"] != I32(0)) & (st_ == I32(0)), hx.SITE_DY_VIS, dyc_vis_extra(c["row"], s, t, msk, 1))
        shv = hx.lload(sm + DNU_SHP + c["dnu_p"] * 512 + (2 * t) * 4, F32, 2)
        a0 = (pg[0][0] << 16).bitcast(F32)
        a1 = (pg[0][0] & I32(-65536)).bitcast(F32)
        for k in range_constexpr(1, KT):
            a0 = a0 + (pg[k][0] << 16).bitcast(F32)
            a1 = a1 + (pg[k][0] & I32(-65536)).bitcast(F32)
        a0 = a0 + shv[0]
        a1 = a1 + shv[1]
        hx.lstore(_dpk_base(c, sm) + t * 4, _pk_bf2(a0, a1))
    _cb_bar(c)


@ASTRewriter.transform
def _dn_combine_sum0(c, s, ad, pg):
    """Pass c["dnu_p"]'s row, slice s (peeks `pg` of dn_combine_peek): t < 64 polls the words whose tag has not arrived (bounded, poll_fail_w), sums the 6 picks in pick order then adds the row's shared f32
    (dn_row's order and final pack) -> the packed bf16 pair at dpk + 4 t."""
    mt_ = hx.hang_tag(c["mtag"], hx.SITE_DN_DY)   # (cN hangsite, diagnostic: the compared tag)
    t, sm = c["t"], c["sm"]
    KT = c.get("ktop", TOPK)
    if t < 64:
        bad = I32(0)
        for k in range_constexpr(KT):
            bad = bad | (pg[k][1] != mt_).select(I32(1), I32(0))
        n_ = I64(0)
        st_ = I32(0)   # (cN stopcold)
        while (bad != 0) & (n_ < I64(hx.POLL_ITERS)) & (st_ == I32(0)):
            n_ = n_ + I64(1)
            hx.s_sleep(1)
            st_ = hx.stop_cold64(st_, n_, hx.SITE_DN_DY)
            pg = [_peek_if(pg[k][1] != mt_, ad[k], pg[k][0], pg[k][1]) for k in range(KT)]
            bad = I32(0)
            for k in range_constexpr(KT):
                bad = bad | (pg[k][1] != mt_).select(I32(1), I32(0))
        hx.poll_fail_w((bad != 0) & (st_ == I32(0)), hx.SITE_DN_DY)
        shv = hx.lload(sm + DNU_SHP + c["dnu_p"] * 512 + (2 * t) * 4, F32, 2)
        a0 = (pg[0][0] << 16).bitcast(F32)
        a1 = (pg[0][0] & I32(-65536)).bitcast(F32)
        for k in range_constexpr(1, KT):
            a0 = a0 + (pg[k][0] << 16).bitcast(F32)
            a1 = a1 + (pg[k][0] & I32(-65536)).bitcast(F32)
        a0 = a0 + shv[0]
        a1 = a1 + shv[1]
        hx.lstore(_dpk_base(c, sm) + t * 4, _pk_bf2(a0, a1))
    _cb_bar(c)


@ASTRewriter.transform
def dn_combine(c, s):
    """(perf) one pass: the peek then the sum (kept for a caller without the pipeline)."""
    ad, pg = dn_combine_peek(c, s)
    dn_combine_sum(c, s, ad, pg)


# ---- (dn-queue A, cb1r) the union down's combine in ONE round of the 16-wave CTA ---------------------------------------------
# dn_combine_sum + push_row ran a routed CTA's dn_passes(TR) rows one pass after another (64 lanes a pass, 2 cols each, an LDS
# barrier a pass: 16 serial passes at TR 96, ~9 us a layer of the DN -> push tail, aw2cb1). Here all 16 waves take them at once,
# right past dn_union's bar_all (layer_part 1): thread t = pass p (t // 32) x push slot q (t % 32) owns ONE 16 B recv slot =
# cols 128 s + 4 q .. + 3 of row rr + RPG p (TR 96: 16 x 32 = 512 threads, one round; TR 72: 384). Same words, same sum, same
# bf16 pack, same recv slots and tag as dn_combine_sum + push_row; the slice's arrival protocol (push_done: 6 CTAs a slice) is
# unchanged, its drain now covers every pushing wave (each wave s_wait_storecnt 0, then the CTA's bar_all before part 2's t 0 count).
# Readers / writers (main 12-07 rule D):
#   DY (`dy` = mout): written ONLY by this rank's routed CTAs (dn_union's main waves, put2_b128 = one b128 SCOPE_SYS store of two
#     self-tagged 8 B words, tag mtag); read here with ld16_sys (b128 SCOPE_SYS, every 8 B half checked on its own tag). The first
#     read stays SYS in step A (rule D's agent-scope first read is a separate step).
#   DNU_SHP (LDS): written by this CTA's helpers (dn_union_shared) before dn_union's bar_all.
#   recv slots: written here to all 4 ranks (put2_b128 SCOPE_SYS, the layer's tag), read by recv_owner on every rank (SYS, per-8-B tags).
# Waits: each thread waits its picks' words ONE AT A TIME (pick k's 16 B until both tags are in, then pick k + 1): one outstanding
# poll a lane, never two lanes on one word; a shared round budget (BACKOFF_POLL_ITERS with poll_backoff's cold sleep past
# BACKOFF_ROUNDS), a miss -> poll_fail_w at SITE_DN_DY (STOP + the failure record). No atomic in or near the loop (push_done's
# t 0 atomics run past the CTA barrier, after every wait of this CTA has ended).
CB1R_THREADS = 512


def dn_combine_push1(c, s, region, tag, TR):
    """(plain python, cN c1s1) the one-round combine: with YF_DYCNT (c["dycm"]) the CTA's DY counter first (dyc_wait: wave 0 lane 0, bar_all),
    then the words read once, a miss re-read by one lane (_dn_combine_push1_dyc); else the original (_dn_combine_push1_0)."""
    if "dycm" in c:
        c = dict(c, dycok=dyc_wait(c, c["rr"], s, TR, c["rr"] < RPG, True))
        return _dn_combine_push1_dyc(c, s, region, tag, TR)
    return _dn_combine_push1_0(c, s, region, tag, TR)


@ASTRewriter.transform
def _rx16b_if(need, a, x0, x1, x2, x3):
    """(cN c1s1) one b128 SYS re-read (ld16_sys) of the 16 B at a, only where `need`; else the values as they are."""
    if need:
        v = hx.ld16_sys(a)
        x0, x1, x2, x3 = v[0], v[1], v[2], v[3]
    return x0, x1, x2, x3


@ASTRewriter.transform
def _dn_combine_push1_dyc(c, s, region, tag, TR):
    """(cN c1s1 S1) dn_combine_push1 past the CTA's DY counter: each thread's 6 picks' 16 B read once (ld16_sys_many), every 8 B half's tag checked;
    a miss re-read by ONE lane a wave (cold back-off, bounded; ran out -> SITE_DY_VIS: row, slice, push slot q, the missing picks). The same
    sum, pack, recv slots, tag, drain and barrier as _dn_combine_push1_0."""
    t, sm, rank = c["t"], c["sm"], c["rank"]
    KT = c.get("ktop", TOPK)
    NPS = dn_passes(TR)
    assert NPS * 32 <= CB1R_THREADS, ("cb1r: more passes than one round holds", TR, NPS)
    assert c["NP"] // c["topk"] > 8, "cb1r: the wide steps' push form only (put2_b128)"
    mt = hx.hang_tag(c["mtag"], hx.SITE_DN_DY)
    p = t // 32
    q = t % 32
    rowp = c["rr"] + RPG * p
    if (p < NPS) & (rowp < TR):
        ad = [c["dy"] + (i64(rowp * KT + k) * (H // 2) + i64(64 * s) + i64(2 * q)) * 8 for k in range(KT)]
        g = hx.ld16_sys_many(ad)
        w = [[g[k][0], g[k][1], g[k][2], g[k][3]] for k in range(KT)]
        msk = I32(0)
        for k in range_constexpr(KT):
            msk = msk | ((w[k][1] != mt) | (w[k][3] != mt)).select(I32(1 << k), I32(0))
        m = ballot(msk != I32(0))   # (as _dn_combine_sum_dyc) a miss: ONE lane a wave re-reads its missing pairs, cold back-off, bounded
        n_ = fx.Int32(0)
        st_ = I32(0)
        sw = I32(0)
        lim = (c["dycok"] != I32(0)).select(fx.Int32(hx.BACKOFF_POLL_ITERS), fx.Int32(0))
        while (m != I32(0)) & (n_ < lim) & (st_ == I32(0)):
            hx.s_sleep(1)
            n_ = hx.poll_backoff(n_)
            st_ = hx.stop_cold(st_, n_, hx.SITE_DY_VIS)
            lead = _lowest_lane(m)
            me = (msk != I32(0)) & ((q == lead) | (sw != I32(0)))
            w = [list(_rx16b_if(me & ((w[k][1] != mt) | (w[k][3] != mt)), ad[k], w[k][0], w[k][1], w[k][2], w[k][3])) for k in range(KT)]
            msk = I32(0)
            for k in range_constexpr(KT):
                msk = msk | ((w[k][1] != mt) | (w[k][3] != mt)).select(I32(1 << k), I32(0))
            m2 = ballot(msk != I32(0))
            sw = (((m2 >> lead) & I32(1)) == I32(0)).select(I32(1), I32(0))
            m = m2
        hx.poll_fail_w((msk != I32(0)) & (c["dycok"] != I32(0)) & (st_ == I32(0)), hx.SITE_DY_VIS, dyc_vis_extra(rowp, s, q, msk, 2))
        shv = hx.lload(sm + DNU_SHP + p * 512 + (4 * q) * 4, F32, 4)
        a = [(w[0][0] << 16).bitcast(F32), (w[0][0] & I32(-65536)).bitcast(F32), (w[0][2] << 16).bitcast(F32), (w[0][2] & I32(-65536)).bitcast(F32)]
        for k in range_constexpr(1, KT):
            a = [a[0] + (w[k][0] << 16).bitcast(F32), a[1] + (w[k][0] & I32(-65536)).bitcast(F32),
                 a[2] + (w[k][2] << 16).bitcast(F32), a[3] + (w[k][2] & I32(-65536)).bitcast(F32)]
        w0 = _pk_bf2(a[0] + shv[0], a[1] + shv[1])
        w1 = _pk_bf2(a[2] + shv[2], a[3] + shv[3])
        slot = (rowp * NRC + s) * 32 + q
        for o in range_constexpr(D.TP):
            hx.put2_b128(c["recv"][o] + (i64((region * D.TP) * TPTG()) + i64(rank * TPTG()) + i64(slot)) * 16, w0, w1, tag)
        if fx.const_expr(RDIAG and "dbg" in c):
            if q == 0:
                hx.gstore(c["dbg"] + i64(((rank * 128 + rowp) * 40 + s) * 4), I32(tag))
    hx.wait_storecnt0()
    hx.bar_all()


@ASTRewriter.transform
def _dn_combine_push1_0(c, s, region, tag, TR):
    """(dn-queue A) routed CTA (rows c["rr"] + RPG p, slice s): the union down's combine and push of all its passes in one round of
    its 512 threads (see the block comment above). Every wave ends at its store drain and the CTA barrier."""
    t, sm, rank = c["t"], c["sm"], c["rank"]
    KT = c.get("ktop", TOPK)
    NPS = dn_passes(TR)
    assert NPS * 32 <= CB1R_THREADS, ("cb1r: more passes than one round holds", TR, NPS)
    assert c["NP"] // c["topk"] > 8, "cb1r: the wide steps' push form only (put2_b128)"
    mt = hx.hang_tag(c["mtag"], hx.SITE_DN_DY)   # (cN hangsite, diagnostic: the compared tag; as dn_combine_sum)
    p = t // 32
    q = t % 32
    rowp = c["rr"] + RPG * p
    if (p < NPS) & (rowp < TR):
        ad = [c["dy"] + (i64(rowp * KT + k) * (H // 2) + i64(64 * s) + i64(2 * q)) * 8 for k in range(KT)]
        g = hx.ld16_sys_many(ad)   # the 6 picks' 16 B (2 DY words each) in flight together, one round trip
        w = [[g[k][0], g[k][1], g[k][2], g[k][3]] for k in range(KT)]
        n_ = fx.Int32(0)
        st_ = I32(0)   # (cN stopcold) this rank's STOP as read on the cold rounds: a set STOP ends the wait (no failure of its own)
        for k in range_constexpr(KT):   # one word pair at a time: pick k's until its two tags are in
            a0, g0, a1, g1 = w[k][0], w[k][1], w[k][2], w[k][3]
            while ((g0 != mt) | (g1 != mt)) & (n_ < fx.Int32(hx.BACKOFF_POLL_ITERS)) & (st_ == I32(0)):
                hx.s_sleep(1)
                n_ = hx.poll_backoff(n_)
                st_ = hx.stop_cold(st_, n_, hx.SITE_DN_DY)
                v = hx.ld16_sys(ad[k])
                a0, g0, a1, g1 = v[0], v[1], v[2], v[3]
            w[k] = [a0, g0, a1, g1]
        bad = I32(0)
        for k in range_constexpr(KT):
            bad = bad | ((w[k][1] != mt) | (w[k][3] != mt)).select(I32(1), I32(0))
        hx.poll_fail_w((bad != 0) & (st_ == I32(0)), hx.SITE_DN_DY)
        shv = hx.lload(sm + DNU_SHP + p * 512 + (4 * q) * 4, F32, 4)   # the row's shared f32 (dn_union_shared), cols 4 q .. + 3
        a = [(w[0][0] << 16).bitcast(F32), (w[0][0] & I32(-65536)).bitcast(F32), (w[0][2] << 16).bitcast(F32), (w[0][2] & I32(-65536)).bitcast(F32)]
        for k in range_constexpr(1, KT):   # dn_combine_sum's order: picks 0..KT-1 in f32, then the shared f32
            a = [a[0] + (w[k][0] << 16).bitcast(F32), a[1] + (w[k][0] & I32(-65536)).bitcast(F32),
                 a[2] + (w[k][2] << 16).bitcast(F32), a[3] + (w[k][2] & I32(-65536)).bitcast(F32)]
        w0 = _pk_bf2(a[0] + shv[0], a[1] + shv[1])
        w1 = _pk_bf2(a[2] + shv[2], a[3] + shv[3])
        slot = (rowp * NRC + s) * 32 + q   # push_row's slot of (row, slice, t = q): w0 = cols 4 q, + 1, w1 = 4 q + 2, + 3
        for o in range_constexpr(D.TP):
            hx.put2_b128(c["recv"][o] + (i64((region * D.TP) * TPTG()) + i64(rank * TPTG()) + i64(slot)) * 16, w0, w1, tag)
        if fx.const_expr(RDIAG and "dbg" in c):   # (c16 diag) push_row's sender record [rank][row][slice] = tag
            if q == 0:
                hx.gstore(c["dbg"] + i64(((rank * 128 + rowp) * 40 + s) * 4), I32(tag))
    hx.wait_storecnt0()   # every pushing wave's stores acknowledged before the barrier: push_done's t 0 counts the slice past it
    hx.bar_all()
