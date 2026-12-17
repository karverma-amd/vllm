# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Ported from ROCm/ATOM e136fee24 (pull request 4540): atom/models/deepseek_v41/mono/gfx1250/kernels/head.py
# ruff: noqa
# fmt: off
"""The vocab-sharded LM head of one TP rank.
logits[48][32320] fp32 = x[48][5120] bf16 . W[32320][5120]^T bf16 (this rank's vocab slice; no logits all-gather).
256 CTAs x 8 waves, CTA b owns vocab tiles 8b..8b+7 (2020 tiles of 16). The 8 waves form 8/TW groups of TW waves; a group
owns TW tiles and splits K in TW parts: wave kq of the group streams the TW tiles' weights over K part kq and reuses each
x fragment it reads from LDS for TW tiles (LDS operand traffic / TW: without reuse the LDS reads were a large share of the head).
Weights pre-packed host-side as [tile][k-step][lane][16 bf16] (one contiguous 1 KB a wave load). x staged through LDS in
NPH phases (double-buffered async copies; a phase holds every K part's next CK columns). Partial sums of the TW waves are
reduced through LDS at the end."""
from __future__ import annotations


import flydsl.expr as fx
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl._mlir.dialects import llvm
from flydsl.compiler.ast_rewriter import ASTRewriter

from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import device as hx
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import dims as D
# the LM-head weights (331 MB a rank) are streamed non-temporal: default caching evicted the layer loop's hot scratch

T, HID, VR = 16, D.HID, D.VR   # (c1: 6 target / 5 draft rows) one 16-row WMMA group, not 48 rows
NT = VR // 16                 # 2020 vocab tiles
F32, I32, BF16 = fx.Float32, fx.Int32, fx.BFloat16


def i64(x):
    return fx.Int64(x)


NS8 = HID // 128               # (h8) K128 steps
BLK8 = 32 * 64 + 16 * 4        # (h8) bytes a (tile, k-step): 32 lanes x 64 B FP8, then 16 rows x 4 E8M0 codes
XS8 = HID + 16                 # (h8) LDS row stride of the MXFP8 x rows (16 rows)
XC8 = 16 * XS8                 # (h8) LDS: the x rows' E8M0 codes [16][HID // 32] after the rows
LDS8 = XC8 + 16 * (HID // 32)
HRB = (LDS8 + 255) // 256 * 256   # (hda8) the waves' weight rings past the x rows
HSL = 2176                       # (hda8) a ring slot (BLK8 2112 rounded to 128)
CTAS_H = 256                     # (hpart) the head's CTAs
TW_H = 2                         # (hpart) the head's tiles a wave group (tail.py)


def tpc_of(nt):
    """(hpart) tiles a CTA owns: the least of 1, 2, 4, 8 covering nt tiles on CTAS_H CTAs (8 = TP4's 2020 tiles; fewer at a
    wider TP, whose CTAs past nt / TPC would only re-read wrapped tiles). More than 8 a CTA is not a layout the waves cover."""
    need = -(-nt // CTAS_H)
    assert need <= 8, ("head: vocab shard wider than 8 tiles a CTA", nt)
    for c in (1, 2, 4, 8):
        if c >= need:
            return c


def nr_of(nsw):
    """(hpart) ring depth in K steps: 4 (the TP4 head's) when it divides a wave's NSW K steps, else the next that does."""
    for r in (4, 5, 2, 1):
        if nsw % r == 0:
            return r


TPC_T = tpc_of(NT)                       # (hpart) the target head's tiles a CTA
KP_T = 8 * TW_H // TPC_T                 # (hpart) its K parts a tile group (TP4: 2; TP8: 4)
HNB = TW_H * nr_of(NS8 // KP_T)          # (hpart) units in flight a wave (TP4: 8, unchanged; TP8: 10)
LDS8 = HRB + 8 * HNB * HSL       # (hda8) the head's LDS (launch smem >= this; the residual keep at 294912 untouched)
def hnb(MTH):
    """(c8) Ring units in flight a wave: HNB up to 32 rows (MTH <= 2); past it (MTH 3: the x rows are 254 KB) one K step of TW units
    so the head's LDS (x rows + 8 rings) stays under the 320 KB."""
    return HNB if MTH <= 2 else 4


HEAD_LDS_CAP = 327680 - 16   # (c16) the CU's LDS less the helpers' wake word: a head whose x rows + rings do not fit runs its K in phases (head_once_r8p)
HP_TW = 2                    # (c16) the phased head's wave groups (head_once_r8's TW)
HP_NPH = 5                   # (c16) K phases: 4 K128 steps of each wave's K part (NS8 / HP_TW = 20 steps) a phase
HP_SP = NS8 // HP_TW // HP_NPH
HP_XSL = HP_TW * HP_SP * 128 + 16   # (c16) LDS row stride of a phase's x slab: the 2 K parts' SP steps, then 16 B padding
HP_CSL = HP_TW * HP_SP * 4          # (c16) a row's E8M0 codes of a phase (2 K parts x SP steps x 4 B)


def head_geom(QR):
    """(c4) The head's row groups: MTH 16-row WMMA N tiles (1 up to 16 rows, the c1 / c2 values), the LDS offsets of the MXFP8 x
    rows' codes (XC) and of the weight rings (HRB), and the launch's LDS need (LDS).
    (c16) Past the CU's LDS (MTH >= 4: 64+ rows, the whole K of every row does not fit): the K-phased layout of head_once_r8p -- a slab of
    one phase's x columns (HP_XSL a row), its codes (HP_CSL a row), the rings; fewer than that of MTH <= 3 is unchanged."""
    MTH = (QR + 15) // 16
    XC = MTH * 16 * XS8
    HR = (XC + MTH * 16 * (HID // 32) + 255) // 256 * 256
    if HR + 8 * hnb(MTH) * HSL > HEAD_LDS_CAP:
        XC = MTH * 16 * HP_XSL
        HR = (XC + MTH * 16 * HP_CSL + 255) // 256 * 256
    return MTH, XC, HR, HR + 8 * hnb(MTH) * HSL


def head_nph(QR):
    """(c16) K phases of the head for QR rows: 1 = whole K resident (up to 48 rows, the c1..c8 head), else HP_NPH."""
    MTH = (QR + 15) // 16
    full = (MTH * 16 * XS8 + MTH * 16 * (HID // 32) + 255) // 256 * 256 + 8 * hnb(MTH) * HSL
    return 1 if full <= HEAD_LDS_CAP else HP_NPH


def x8off(QR):
    """(c4) Bytes of the head input's bf16 rows (16 rows, or 32 past 16) = where its MXFP8 rows start."""
    return ((QR + 15) // 16) * 16 * HID * 2


X8OFF = 16 * HID * 2             # (x8pre) the MXFP8 x rows past 16 bf16 rows of the head input: [16][HID] FP8, then [16][HID // 32] E8M0


def _e8m0_of(amax):
    """(h8) attention.e8m0_of: code_ceil(max(amax, 1e-10) / 448) clamped to [1, 254]."""
    v = fx.max(amax, F32(1e-10)) / F32(448.0)
    bits = v.bitcast(I32)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).select(I32(1), I32(0))
    return fx.max(fx.min(e, I32(254)), I32(1))


@ASTRewriter.transform
def head_once_r8(x, wb, out, t, l, w, sm, b, D, TW, QR=16, TPC=8):
    """(h8) the MXFP8 head: x rows -> MXFP8 in LDS (every CTA, 16 rows), then per wave TW tiles x its K part (NS8 / TW
    K128 steps), A = the packed FP8 weights (D-deep ring, non-temporal), B = the x8 fragment from LDS (reused for the TW
    tiles), partials of the TW waves of a group reduced through LDS (as head_once_r)."""
    assert TW == 1 or (TPC in (1, 2, 4, 8) and (8 * TW) % TPC == 0), TPC
    assert TW != 1 or TPC == 8
    KP = 8 * TW // TPC if TW != 1 else 1   # (hpart) K parts a tile group: the 8 waves are 8 / KP groups of KP waves; TPC = TW x 8 / KP tiles a CTA
    NSW = NS8 // KP
    NR = nr_of(NSW) if KP != TW else 4      # (hpart) ring depth in K steps (TP4 / KP == TW: 4, as before)
    HNBL = TW * NR
    MTH, XC8_, HRB_, _ = head_geom(QR)   # (c4) the head's row groups: MTH 16-row WMMA N tiles (MTH 1 = the c1 / c2 / TP8 code, unchanged)
    HNB_ = hnb(MTH)
    X8OFF_ = x8off(QR)
    if MTH > 1:   # (c4) rows 16..: the multi-row-group loop below keeps the TW K parts a group (no hpart cut): TPC 8, KP == TW; its ring depth from hnb(MTH)
        assert KP == TW and TPC == 8, ("head: MTH > 1 needs the TP4 tile / K-part cut", KP, TW, TPC)
        NR = HNB_ // TW
        HNBL = HNB_
    t = hx.opaque_v(t)
    l = hx.opaque_v(l)
    w = hx.opaque_v(w)
    b = hx.opaque_s(b)
    kq = w % KP
    grp = w // KP
    tiles = [(b * TPC + grp * TW + i) % NT for i in range(TW)]
    wt = [wb + i64(tiles[i]) * (NS8 * BLK8) + i64(kq * NSW) * BLK8 for i in range(TW)]

    # (hda8) the weight ring: unit (step s, tile i) in slot (s TW + i) % HNBL; the first HNBL // TW steps issued before x
    assert HNBL % TW == 0 and NSW >= HNBL // TW and HNBL <= HNB_
    ring = sm + HRB_ + w * (HNBL * HSL)

    def issA(slot, i, s):
        u = wt[i] + i64(s) * BLK8
        for cq in range_constexpr(4):
            hx.async_to_lds_b128(u + i64(cq * 512) + i64(l * 16), slot + cq * 512 + l * 16, 1)
        hx.async_to_lds_b128(u + i64(2048) + i64(fx.min(l, I32(3)) * 16), slot + 2048 + fx.min(l, I32(3)) * 16, 1)   # (cpol 1: non-temporal, as the product head and shA)

    NX8 = QR * (HID // 16 + HID // 32 // 16)   # (QR rows; rows 16.. of a MTH = 2 build)   # (x8pre) 16-byte copies: the QR FP8 rows, then their E8M0 code rows
    for it in range((NX8 + 255) // 256):   # (x8pre) the producer's MXFP8 rows -> LDS (before the ring: they land first)
        j = fx.min(t + it * 256, I32(NX8 - 1))
        isc = j >= I32(QR * (HID // 16))
        jr = j // (HID // 16)
        jc = j % (HID // 16)
        k = j - I32(QR * (HID // 16))
        kr = k // (HID // 32 // 16)
        kc = k % (HID // 32 // 16)
        g = isc.select(i64(16 * MTH * HID) + i64(kr * (HID // 32) + kc * 16), i64(jr * HID + jc * 16))
        ld = isc.select(XC8_ + kr * (HID // 32) + kc * 16, jr * XS8 + jc * 16)
        hx.async_to_lds_b128(x + i64(X8OFF_) + g, sm + ld)
    for s_ in range_constexpr(HNBL // TW):
        for i in range_constexpr(TW):
            issA(ring + (s_ * TW + i) * HSL, i, s_)
    rocdl.s_wait_asynccnt(HNBL * 5)   # (x8pre) this lane's x8 copies landed (the ring's HNB units may still be in flight)
    hx.bar()   # (x8pre) every lane's copies: the CTA's MXFP8 x rows in LDS (xh_out quantized them; no per-CTA loop)
    if fx.const_expr(MTH == 1):
        acc = [fx.Vector.filled(8, 0.0, F32) for _ in range(TW)]
        xr = sm + (l % 16) * XS8 + (l // 16) * 16
        assert NSW % D == 0
        nbad = I32(0)
        for s0 in range(0, NSW, NR):   # (runtime loop of NSW / NR, the ring's NR steps unrolled inside)
            for d in range_constexpr(NR):
                s = s0 + d
                ks = kq * NSW + s
                bp = [hx.lload(xr + ks * 128 + c * 32, I32, 4) for c in range(4)]
                bv = fx.Vector.from_elements([bp[c][e] for c in range(4) for e in range(4)], I32)
                sb = hx.lload(sm + XC8 + (l % 16) * (HID // 32) + ks * 4, I32)
                rocdl.s_wait_asynccnt((HNBL - TW) * 5)   # (this step's TW units landed: the later HNBL - TW still in flight)
                a = []
                for i in range_constexpr(TW):
                    slot = ring + (d * TW + i) * HSL
                    parts = [hx.lload(slot + l * 64 + c * 16, I32, 4) for c in range(4)]
                    sa = hx.lload(slot + 2048 + (l % 16) * 4, I32)
                    a.append((fx.Vector.from_elements([parts[c][e] for c in range(4) for e in range(4)], I32), sa))
                for i in range_constexpr(TW):
                    acc[i] = hx.wmma_mx(a[i][0], a[i][1], bv, sb, acc[i])
                llvm.inline_asm(None, [], "s_wait_dscnt 0x0", "~{memory}", has_side_effects=True)   # (the ring slots read)
                sp = fx.min(s + NR, I32(NSW - 1))   # (the last NR steps re-issue step NSW - 1, unused: a constant wait count)
                for i in range_constexpr(TW):
                    issA(ring + (d * TW + i) * HSL, i, sp)
                hx.intrin(None, "llvm.amdgcn.sched.barrier", [fx.Int32(0)])
        rocdl.s_wait_asynccnt(0)   # (the clamped re-issues drained before the LDS is reused)
        if fx.const_expr(TW == 1):
            if b * 8 + w < NT:
                for e in range_constexpr(8):
                    hx.gstore(out + (i64(l % 16) * VR + i64(tiles[0] * 16 + (l // 16) * 8 + e)) * 4, acc[0][e])
        else:
            hx.bar()
            gbase = sm + grp * (TW * KP * 32 * 32)
            for i in range_constexpr(TW):
                hx.lstore(gbase + ((i * KP + kq) * 32 + l) * 32, acc[i])
            hx.bar()
            tile = b * TPC + grp * TW + kq
            if fx.const_expr(KP > TW):   # (hpart) the group's first TW waves each finish one tile (sum of its KP K parts)
                fin = (kq < TW) & (tile < NT)
            else:
                fin = tile < NT
            if fin:
                sacc = hx.lload(gbase + ((kq * KP + 0) * 32 + l) * 32, F32, 8)
                for q in range_constexpr(1, KP):
                    sacc = sacc + hx.lload(gbase + ((kq * KP + q) * 32 + l) * 32, F32, 8)
                for e in range_constexpr(8):
                    hx.gstore(out + (i64(l % 16) * VR + i64(tile * 16 + (l // 16) * 8 + e)) * 4, sacc[e])

    else:   # (c4) rows 16.. (MTH x 16-row N tiles): the ring's A weights are loaded once a step and multiplied with every row group's x fragment
        acc = [[fx.Vector.filled(8, 0.0, F32) for _ in range(TW)] for _ in range(MTH)]
        assert NSW % D == 0
        NR = HNB_ // TW
        for s0 in range(0, NSW, NR):
            for d in range_constexpr(NR):
                s = s0 + d
                ks = kq * NSW + s
                bvs = []
                sbs = []
                for m in range_constexpr(MTH):
                    xr_m = sm + (l % 16 + 16 * m) * XS8 + (l // 16) * 16
                    bp = [hx.lload(xr_m + ks * 128 + c * 32, I32, 4) for c in range(4)]
                    bvs.append(fx.Vector.from_elements([bp[c][e] for c in range(4) for e in range(4)], I32))
                    sbs.append(hx.lload(sm + XC8_ + (l % 16 + 16 * m) * (HID // 32) + ks * 4, I32))
                rocdl.s_wait_asynccnt((HNB_ - TW) * 5)
                a = []
                for i in range_constexpr(TW):
                    slot = ring + (d * TW + i) * HSL
                    parts = [hx.lload(slot + l * 64 + c * 16, I32, 4) for c in range(4)]
                    sa = hx.lload(slot + 2048 + (l % 16) * 4, I32)
                    a.append((fx.Vector.from_elements([parts[c][e] for c in range(4) for e in range(4)], I32), sa))
                for m in range_constexpr(MTH):
                    for i in range_constexpr(TW):
                        acc[m][i] = hx.wmma_mx(a[i][0], a[i][1], bvs[m], sbs[m], acc[m][i])
                llvm.inline_asm(None, [], "s_wait_dscnt 0x0", "~{memory}", has_side_effects=True)
                sp = fx.min(s + NR, I32(NSW - 1))
                for i in range_constexpr(TW):
                    issA(ring + (d * TW + i) * HSL, i, sp)
                hx.intrin(None, "llvm.amdgcn.sched.barrier", [fx.Int32(0)])
        rocdl.s_wait_asynccnt(0)
        for m in range_constexpr(MTH):
            if fx.const_expr(TW == 1):
                if b * 8 + w < NT:
                    for e in range_constexpr(8):
                        hx.gstore(out + (i64(l % 16 + 16 * m) * VR + i64(tiles[0] * 16 + (l // 16) * 8 + e)) * 4, acc[m][0][e])
            else:
                hx.bar()
                gbase = sm + grp * (TW * TW * 32 * 32)
                for i in range_constexpr(TW):
                    hx.lstore(gbase + ((i * TW + kq) * 32 + l) * 32, acc[m][i])
                hx.bar()
                tile = b * 8 + grp * TW + kq
                if tile < NT:
                    sacc = hx.lload(gbase + ((kq * TW + 0) * 32 + l) * 32, F32, 8)
                    for q in range_constexpr(1, TW):
                        sacc = sacc + hx.lload(gbase + ((kq * TW + q) * 32 + l) * 32, F32, 8)
                    for e in range_constexpr(8):
                        hx.gstore(out + (i64(l % 16 + 16 * m) * VR + i64(tile * 16 + (l // 16) * 8 + e)) * 4, sacc[e])

@ASTRewriter.transform
def head_once_r8p(x, wb, out, t, l, w, sm, b, D, TW, QR=16):
    """(c16) head_once_r8 for QR rows whose x rows do not fit the LDS whole (head_nph > 1): the same MXFP8 WMMA head, the x rows staged in
    HP_NPH K phases -- phase ph holds columns [(kq NSW + ph HP_SP) 128, + HP_SP 128) of every row for each K part kq (a wave reads its own
    part), the codes of those steps -- through one slab (every wave done with the slab: a barrier; the slab copy waits every async copy).
    The weight ring and the accumulation (acc [MTH][TW]) as head_once_r8's MTH > 1 path; the reduce through LDS past the last phase."""
    assert TW == HP_TW
    NSW = NS8 // TW
    MTH, XCB, HRB_, _ = head_geom(QR)
    HNB_ = hnb(MTH)
    X8OFF_ = x8off(QR)
    SP, NPH = HP_SP, HP_NPH
    assert NSW == SP * NPH
    t = hx.opaque_v(t)
    l = hx.opaque_v(l)
    w = hx.opaque_v(w)
    b = hx.opaque_s(b)
    kq = w % TW
    grp = w // TW
    tiles = [(b * 8 + grp * TW + i) % NT for i in range(TW)]
    wt = [wb + i64(tiles[i]) * (NS8 * BLK8) + i64(kq * NSW) * BLK8 for i in range(TW)]
    assert HNB_ % TW == 0 and NSW >= HNB_ // TW
    NR = HNB_ // TW
    assert SP % NR == 0
    ring = sm + HRB_ + w * (HNB_ * HSL)

    def issA(slot, i, s):
        u = wt[i] + i64(s) * BLK8
        for cq in range_constexpr(4):
            hx.async_to_lds_b128(u + i64(cq * 512) + i64(l * 16), slot + cq * 512 + l * 16, 1)
        hx.async_to_lds_b128(u + i64(2048) + i64(fx.min(l, I32(3)) * 16), slot + 2048 + fx.min(l, I32(3)) * 16, 1)

    NXR = QR * TW * (SP * 128 // 16)   # 16-byte copies of one phase's x slab: QR rows x TW parts x SP steps x 128 B
    NXC = QR * TW                      # ... and its codes: one 16-byte copy (SP steps x 4 B) a (row, part)
    for s_ in range_constexpr(HNB_ // TW):
        for i in range_constexpr(TW):
            issA(ring + (s_ * TW + i) * HSL, i, s_)
    acc = [[fx.Vector.filled(8, 0.0, F32) for _ in range(TW)] for _ in range(MTH)]
    for ph in range(NPH):   # (runtime loop: one copy of the phase's code)
        if ph > 0:
            hx.bar()   # every wave's reads of the previous slab
        for it in range((NXR + NXC + 255) // 256):
            j = fx.min(t + it * 256, I32(NXR + NXC - 1))
            isc = j >= I32(NXR)
            jj = isc.select(j - I32(NXR), j)
            per = SP * 128 // 16
            r_ = isc.select(jj // TW, jj // (TW * per))
            kq_ = isc.select(jj % TW, (jj % (TW * per)) // per)
            c_ = jj % per
            g = isc.select(i64(16 * MTH * HID) + i64(r_ * (HID // 32) + (kq_ * NSW + ph * SP) * 4), i64(r_ * HID) + i64((kq_ * NSW + ph * SP) * 128 + c_ * 16))
            ld = isc.select(XCB + r_ * HP_CSL + kq_ * (SP * 4), r_ * HP_XSL + kq_ * (SP * 128) + c_ * 16)
            hx.async_to_lds_b128(x + i64(X8OFF_) + g, sm + ld)
        rocdl.s_wait_asynccnt(0)   # the slab (and the ring's units in flight: they land anyway)
        hx.bar()
        for s0 in range(0, SP, NR):   # (runtime loop, the ring's NR steps unrolled inside)
            for d in range_constexpr(NR):
                sl = s0 + d
                s = ph * SP + sl
                rocdl.s_wait_asynccnt((HNB_ - TW) * 5)
                a = []
                for i in range_constexpr(TW):
                    slot = ring + (d * TW + i) * HSL
                    parts = [hx.lload(slot + l * 64 + c * 16, I32, 4) for c in range(4)]
                    sa = hx.lload(slot + 2048 + (l % 16) * 4, I32)
                    a.append((fx.Vector.from_elements([parts[c][e] for c in range(4) for e in range(4)], I32), sa))
                for m in range_constexpr(MTH):   # (c16 spill) one M tile's x operand live at a time: MTH >= 5 held every tile's (16 + 1) VGPRs next to acc [MTH][TW] and spilled (TR 66: 2240 scratch ops)
                    xr_m = sm + (l % 16 + 16 * m) * HP_XSL + kq * (SP * 128) + (l // 16) * 16
                    bp = [hx.lload(xr_m + sl * 128 + c * 32, I32, 4) for c in range(4)]
                    bv_m = fx.Vector.from_elements([bp[c][e] for c in range(4) for e in range(4)], I32)
                    sb_m = hx.lload(sm + XCB + (l % 16 + 16 * m) * HP_CSL + kq * (SP * 4) + sl * 4, I32)
                    for i in range_constexpr(TW):
                        acc[m][i] = hx.wmma_mx(a[i][0], a[i][1], bv_m, sb_m, acc[m][i])
                llvm.inline_asm(None, [], "s_wait_dscnt 0x0", "~{memory}", has_side_effects=True)
                sp = fx.min(s + NR, I32(NSW - 1))
                for i in range_constexpr(TW):
                    issA(ring + (d * TW + i) * HSL, i, sp)
                hx.intrin(None, "llvm.amdgcn.sched.barrier", [fx.Int32(0)])
    rocdl.s_wait_asynccnt(0)
    for m in range_constexpr(MTH):
        hx.bar()
        gbase = sm + grp * (TW * TW * 32 * 32)
        for i in range_constexpr(TW):
            hx.lstore(gbase + ((i * TW + kq) * 32 + l) * 32, acc[m][i])
        hx.bar()
        tile = b * 8 + grp * TW + kq
        if tile < NT:
            sacc = hx.lload(gbase + ((kq * TW + 0) * 32 + l) * 32, F32, 8)
            for q in range_constexpr(1, TW):
                sacc = sacc + hx.lload(gbase + ((kq * TW + q) * 32 + l) * 32, F32, 8)
            for e in range_constexpr(8):
                hx.gstore(out + (i64(l % 16 + 16 * m) * VR + i64(tile * 16 + (l // 16) * 8 + e)) * 4, sacc[e])


def geom(TW, NPH):
    CK = HID // (TW * NPH)          # columns of one K part staged per phase
    XS = CK * 2 + 16                # LDS row stride (bytes), padded
    SUB = T * XS                    # one K part's slab
    BUF = TW * SUB                  # one phase buffer
    return CK, XS, SUB, BUF


@ASTRewriter.transform
def head_once_r(x, wb, out, t, l, w, sm, b, D, TW, NPH):
    """head_once with the K phases as a runtime loop (1/NPH of the code: the step tail runs once a step, cold
    instruction fetch of the unrolled code is slow under the weight stream). Needs SPP % D == 0."""
    assert (HID // (TW * NPH) // 32) % D == 0
    CK, XS, SUB, BUF = geom(TW, NPH)
    NS = HID // TW // 32            # k-steps of a wave
    SPP = CK // 32                  # k-steps a phase
    t = hx.opaque_v(t)   # addresses recomputed each pass, not hoisted out of the repetition loop (VGPR blow-up)
    l = hx.opaque_v(l)
    w = hx.opaque_v(w)
    b = hx.opaque_s(b)
    kq = w % TW
    grp = w // TW
    # the 2048 - 2020 slots past the last tile (CTAs 252..255) read real tiles mod NT (stores still guarded by tile < NT):
    # clamped to tile NT - 1 they were 28 waves streaming the same 229 KB, the head's slowest CTAs by ~5 us every step
    tiles = [(b * 8 + grp * TW + i) % NT for i in range(TW)]
    wt = [wb + i64(tiles[i]) * (16 * HID * 2) + i64(kq * NS) * 1024 + i64(l) * 32 for i in range(TW)]
    acc = [[fx.Vector.filled(8, 0.0, F32) for _ in range(NN)] for _ in range(TW)]

    def stage(ph):   # every K part's columns [part*HID/TW + ph*CK, +CK) -> buffer ph % 2 (async)
        for it in range_constexpr(T * TW * (CK // 8) // 256):
            i = t + it * 256
            part = i // (T * (CK // 8))
            r = i % (T * (CK // 8))
            row = r // (CK // 8)
            pc = r % (CK // 8)
            hx.async_to_lds_b128(x + (i64(row) * HID + i64(part * (HID // TW) + ph * CK + pc * 8)) * 2,
                                 sm + (ph % 2) * BUF + part * SUB + row * XS + pc * 16)

    hx.bar()
    stage(0)
    A = [[hx.gload(wt[i] + i64(s * 1024), BF16, 16, nt=True) for s in range(D)] for i in range(TW)]
    for ph in range(NPH):
        hx.wait_asynccnt0()
        hx.bar()
        if ph + 1 < NPH:
            stage(ph + 1)
        xb = sm + (ph % 2) * BUF + kq * SUB
        for kk in range_constexpr(SPP):
            s = ph * SPP + kk
            a = [A[i][kk % D] for i in range(TW)]
            sp = fx.min(s + D, I32(NS - 1))   # last phase re-loads the final step (unused) instead of a branch
            for i in range_constexpr(TW):
                A[i][kk % D] = hx.gload(wt[i] + i64(sp) * 1024, BF16, 16, nt=True)
            for n in range_constexpr(NN):
                bv = hx.lload(xb + (n * 16 + l % 16) * XS + (kk * 32 + (l // 16) * 16) * 2, BF16, 16)
                for i in range_constexpr(TW):
                    acc[i][n] = hx.wmma_bf16(a[i], bv, acc[i][n])
            hx.intrin(None, "llvm.amdgcn.sched.barrier", [fx.Int32(0)])
    if fx.const_expr(TW == 1):
        if b * 8 + w < NT:
            for n in range_constexpr(NN):
                for e in range_constexpr(8):
                    hx.gstore(out + (i64(n * 16 + l % 16) * VR + i64(tiles[0] * 16 + (l // 16) * 8 + e)) * 4, acc[0][n][e])
    else:
        # partials of the group through LDS: slot [tile i][kq][n][lane] vec8 f32; wave kq reduces tile kq
        hx.bar()
        gbase = sm + grp * (TW * TW * 3 * 32 * 32)
        for i in range_constexpr(TW):
            for n in range_constexpr(NN):
                hx.lstore(gbase + (((i * TW + kq) * 3 + n) * 32 + l) * 32, acc[i][n])
        hx.bar()
        tile = b * 8 + grp * TW + kq
        if tile < NT:
            for n in range_constexpr(NN):
                sacc = hx.lload(gbase + (((kq * TW + 0) * 3 + n) * 32 + l) * 32, F32, 8)
                for q in range_constexpr(1, TW):
                    sacc = sacc + hx.lload(gbase + (((kq * TW + q) * 3 + n) * 32 + l) * 32, F32, 8)
                for e in range_constexpr(8):
                    hx.gstore(out + (i64(n * 16 + l % 16) * VR + i64(tile * 16 + (l // 16) * 8 + e)) * 4, sacc[e])
