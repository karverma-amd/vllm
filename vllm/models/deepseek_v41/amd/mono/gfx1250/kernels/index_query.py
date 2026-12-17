# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Ported from ROCm/ATOM e136fee24 (pull request 4540): atom/models/deepseek_v41/mono/gfx1250/kernels/index_query.py
# ruff: noqa
# fmt: off
"""The indexer's query half for the whole-layer kernel (FULL / REINDEX layers): iw, iq, iquant.

The reduction orders are this kernel's own
(native gfx1250 is not the gfx950 wv_splitk order either); validation is the original tolerance.

    stage_iq    (CTAs 0..255, waves 0..2): iq rows b*16..+15 of the replicated indexer wq_b [4096][1280] (plain row-major
                FP8, 32x32 e8m0 block scales; the bind un-preshuffles the checkpoint's (16,16) layout) times the q latent
                qr8 / qrs (stage A's MXFP8, before q_norm's rsqrt, which the epilogue applies as stage C does), bf16, GPT-J
                RoPE of each 128-dim head's dims 64..127 (the layer's table, global for every indexer layer), bf16 -> IQ.
    stage_iw    (CTAs IW0..IW0+IW_SLICES-1, waves 0..5): a K slice of weights_proj [32][5120] bf16 times the normed rows
                (the attention front's axn), one 16x16 tile a wave over the slice's K steps -> f32 partials IWP[slice].
    stage_iquant (S x 32 (token, head) rows, a wave each): iw = bf16(sum of the slices' partials in slice order); the row's
                128 IQ values: amax (seed 1e-10), scale = amax * f32(1/448), inv = 1 / scale, e4m3(clamp(x inv)) -> iq_out
                [S][32][128]; iqs_out = scale; iw_out = (w scale) / 64.
"""
from __future__ import annotations


import flydsl.expr as fx
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import gpu, range_constexpr

from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import device as hx
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import dims as D
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import attention as AS_
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels.attention import rope_ld, CTAS, MTS_D, QL, HID, T, NORM_EPS, ld_op, mx_loop, mx_loop_m, rope_cs, rsq

F32, I32, BF16 = fx.Float32, fx.Int32, fx.BFloat16
HEADS, DIM = D.INDEX_HEADS, D.INDEX_DIM
IQ_ROWS = HEADS * DIM            # 4096
IW_SLICES = 32                   # K slices of weights_proj (5120 / 32 = 160 = 5 bf16 WMMA steps)
IW_K = HID // IW_SLICES
IW0 = 0                          # first CTA of stage_iw
AMAX_SEED = 1e-10
WSCALE = 1.0 / 64.0              # 128^-0.5 * 32^-0.5, exact


def i64(x):
    return fx.Int64(x)


def _iq_cs_loads(c, csn, pv, fi):
    """(plain python, not AST-rewritten: a rewritten `for r_ in range(..)` became a runtime loop and its index a list subscript) each M tile's 8 rows' RoPE cos / sin loads (on the positions pv) appended to csn[tile]."""
    for r_ in range(len(csn)):
        csn[r_].extend([(rope_ld(c, "rcos", pv[r_][i], fi).to(F32),
                         rope_ld(c, "rsin", pv[r_][i], fi).to(F32)) for i in range(8)])


def _iq_rstd(c, ACD, ssv, ssl_, rows):
    """(plain python at trace time) the 8 rows' rstd of the q latent: from ss (atomic sums) or, with ACD (tp8port bit 32), from the q blocks' shares in a fixed order."""
    if ACD:
        s6_ = AS_.a2_ss_red(c, ssl_)
        return [rsq(AS_.a2_pick6(s6_, rows[i]) / F32(QL) + F32(NORM_EPS)) for i in range(8)]
    return [rsq(ssv[i] / F32(QL) + F32(NORM_EPS)) for i in range(8)]


@ASTRewriter.transform
def stage_iq(c):
    """iq rows n0 = b*16..+15 (one 16-row tile a CTA); waves 0..2 the three 16-token M tiles."""
    t, b, w, l, MT = c["t"], c["b"], c["w"], c["l"], c["MT"]
    IQM_ = (-(-MT // 3)) > 1 and "iqm" in c
    if fx.const_expr(IQM_):
        if c["iqm"]:   # (cN iqmts) MT 4..6, a runtime switch (lflags bit 58, c["iqm"] / c["iqm_off"]), both forms in the ELF: ON = wave w's M tiles w and w + 3 on ONE iq K chain sharing every B load (attention.mx_loop_m), not one chain (and one weight stream) a round; each tile's accumulator is mx_loop's sequence alone (bit for bit)
            if w < 3:
                n0_m = b * 16
                brow_m = c["iqw"] + i64(n0_m + l % 16) * QL

                def fb_m(i):
                    kb = i * 128
                    return ld_op(brow_m, kb, l), hx.gload(c["iqws"] + i64(((n0_m + l % 16) // 32) * (QL // 32) + kb // 32), I32, align=4)

                def fa_of_m(r_):
                    mi_c = fx.min(w + 3 * r_, I32(MT - 1))   # (a tile past MT: the last tile's rows again -- computed, never stored)
                    arow_c = c["qr8"] + i64(mi_c * 16 + l % 16) * QL

                    def fa(i):
                        kb = i * 128
                        return ld_op(arow_c, kb, l), hx.gload(c["qrs"] + i64((mi_c * 16 + l % 16) * (QL // 32) + kb // 32), I32, align=4)
                    return fa

                d_m = (n0_m + l % 16) % DIM
                is_rope_m = d_m >= DIM - 64
                fi_m = fx.max((d_m - (DIM - 64)) // 2, I32(0))
                odd_m = (l & 1) == 1
                rows_m = [[fx.min(w + 3 * r_, I32(MT - 1)) * 16 + (l // 16) * 8 + i for i in range(8)] for r_ in range(-(-MT // 3))]
                ssv_m = [hx.gload(c["ss"] + i64(rows_m[r_][0]) * 4, F32, 8) for r_ in range(-(-MT // 3))]
                pv_m = [hx.gload(c["rpos"] + i64(rows_m[r_][0]) * 8, fx.Int64, 8) for r_ in range(-(-MT // 3))]
                hx.intrin(None, "llvm.amdgcn.sched.barrier", [I32(0)])
                csn_m = [[] for _ in range(-(-MT // 3))]

                def cs_loads_m():
                    _iq_cs_loads(c, csn_m, pv_m, fi_m)

                accs_m = mx_loop_m(QL // 128, [fa_of_m(r_) for r_ in range(-(-MT // 3))], fb_m, D=MTS_D, mid=cs_loads_m)
                for r_s in range_constexpr(-(-MT // 3)):
                    if w + 3 * r_s < MT:
                        rs_m = [rsq(ssv_m[r_s][i] / F32(QL) + F32(NORM_EPS)) for i in range(8)]
                        for i in range_constexpr(8):
                            cvi_m = accs_m[r_s][i] * rs_m[i]
                            x_m = cvi_m.to(BF16).to(F32)
                            y_m = cvi_m.shuffle_xor(1, 32).to(BF16).to(F32)
                            cs_m, sn_m = csn_m[r_s][i]
                            v_m = is_rope_m.select(odd_m.select(y_m * sn_m + x_m * cs_m, x_m * cs_m - y_m * sn_m), x_m)
                            c["stx"](c["iq"] + i64(rows_m[r_s][i] * IQ_ROWS + n0_m + l % 16) * 2, v_m.to(BF16))
        if c["iqm_off"]:
            _stage_iq_rounds(c)
    else:
        _stage_iq_rounds(c)


@ASTRewriter.transform
def _stage_iq_rounds(c):
    """(the original stage_iq body, moved) iq rows n0 = b*16..+15; waves 0..2 the 16-token M tiles, M tiles 3.. in further rounds."""
    t, b, w, l, MT = c["t"], c["b"], c["w"], c["l"], c["MT"]
    for r_mt in range_constexpr(-(-MT // 3)):   # (yf_iqfix) M tiles 3.. (tokens >= 48) in further rounds
        mi = w + 3 * r_mt
        if (w < 3) & (mi < MT):
            n0 = b * 16
            arow = c["qr8"] + i64(mi * 16 + l % 16) * QL
            brow = c["iqw"] + i64(n0 + l % 16) * QL

            ACD = AS_._acd(c)   # (tp8port acd, bit 32, TR <= 6, MT == 1) the q blocks' regions: A operand, codes (lane gathers) and the row sums from them
            if fx.const_expr(ACD and (MT != 1 or c["TR"] > 12)):
                raise ValueError("tp8p acd: stage_iq's MT == 1 form, TR <= 12")
            rowq_ = fx.min(mi * 16 + l % 16, I32(c["TR"] - 1))
            cw_ = AS_.a2_codes_ld(c) if ACD else None   # the code words: 4 loads up front, the K steps' codes by lane gathers

            def fa(i):
                kb = i * 128
                if fx.const_expr(ACD):
                    return AS_.a2_ld_op(c, rowq_, kb, l), AS_.a2_codes_lg(cw_, rowq_, kb)
                return ld_op(arow, kb, l), hx.gload(c["qrs"] + i64((mi * 16 + l % 16) * (QL // 32) + kb // 32), I32, align=4)

            def fb(i):
                kb = i * 128
                return ld_op(brow, kb, l), hx.gload(c["iqws"] + i64(((n0 + l % 16) // 32) * (QL // 32) + kb // 32), I32, align=4)

            # the epilogue's row loads (ss -> rsq, rpos -> RoPE cos / sin: two dependent trips a row) issued before the GEMM,
            # 8 rows together: inside the loop below they were ~16 serial round trips, ~3.9 of the stage's ~5.4 us (fixture)
            d = (n0 + l % 16) % DIM
            is_rope = d >= DIM - 64
            fi = fx.max((d - (DIM - 64)) // 2, I32(0))
            odd = (l & 1) == 1
            rows = [mi * 16 + (l // 16) * 8 + i for i in range(8)]
            # the epilogue's row loads: the 8 rows are contiguous, so their sums of squares and positions are one vector load
            # each, issued first; the cos / sin (on the positions) between the GEMV's first ring loads and its first WMMA.
            # (Per-row loads -- rsq(ss[r]), rope_cs(r) -- ran in the step kernel as 4 + 8 serial round trips before the
            # GEMV's first WMMA: s_wait_loadcnt 0 / 1 a row under the kernel's register pressure, 9ac662f71 ISA.)
            ssl_ = AS_.a2_ss_ld(c) if ACD else None
            ssv = None if ACD else hx.gload(c["ss"] + i64(rows[0]) * 4, F32, 8)
            pv = hx.gload(c["rpos"] + i64(rows[0]) * 8, fx.Int64, 8)
            hx.intrin(None, "llvm.amdgcn.sched.barrier", [I32(0)])
            csn = []

            def cs_loads():
                csn.extend([(rope_ld(c, "rcos", pv[i], fi).to(F32),
                             rope_ld(c, "rsin", pv[i], fi).to(F32)) for i in range(8)])

            acc = mx_loop(QL // 128, fa, fb, mid=cs_loads)
            rs = _iq_rstd(c, ACD, ssv, ssl_, rows)
            for i in range_constexpr(8):
                r = rows[i]
                cvi = acc[i] * rs[i]
                x = cvi.to(BF16).to(F32)
                y = cvi.shuffle_xor(1, 32).to(BF16).to(F32)
                cs, sn = csn[i]
                v = is_rope.select(odd.select(y * sn + x * cs, x * cs - y * sn), x)
                c["stx"](c["iq"] + i64(r * IQ_ROWS + n0 + l % 16) * 2, v.to(BF16))


@ASTRewriter.transform
def stage_iw(c):
    """Slice s = b - IW0 of K: waves 0..5 = (M tile w % 3, N tile w // 3) of [tokens][32 heads]. One M tile (MT 1, c1):
    waves 1 / 2 (N tiles 0 / 1), idle through stage_iq (wave 0 alone): iq and iw run side by side, not one after the
    other on wave 0 (iw was +1.0 us on the iw CTAs, the KV_C count's last arrivals)."""
    t, b, w, l, MT = c["t"], c["b"], c["w"], c["l"], c["MT"]
    s = b - IW0
    if fx.const_expr(MT == 1):
        wq = (w == 1) | (w == 2)
        mi = 0
        ni = w - 1
    else:
        wq = (w < 6) & (w % 3 < MT)
        mi = w % 3
        ni = w // 3
    if fx.const_expr(MT > 3 and "iqm" in c):
        if c["iqm"]:   # (cN iqmts) MT 4..6, the switch of stage_iq (bit 58): wave w's M tiles w % 3 and w % 3 + 3 in ONE pass over the slice's K (one B load a K step, two WMMAs), not a round each; each tile's chain is the original's (bit for bit)
            if (s >= 0) & (s < IW_SLICES) & (w < 6):
                k0_m = s * IW_K
                mi_b = fx.min(mi + 3, I32(MT - 1))   # (a tile past MT: the last tile's rows again -- computed, never stored)
                acc_a = fx.Vector.filled(8, 0.0, F32)
                acc_b = fx.Vector.filled(8, 0.0, F32)
                av_a = [hx.gload(c["axn"] + i64((mi * 16 + l % 16) * HID + k0_m + ks * 32 + (l // 16) * 16) * 2, BF16, 16)
                        for ks in range(IW_K // 32)]
                av_b = [hx.gload(c["axn"] + i64((mi_b * 16 + l % 16) * HID + k0_m + ks * 32 + (l // 16) * 16) * 2, BF16, 16)
                        for ks in range(IW_K // 32)]
                bv_m = [hx.gload(c["iww"] + i64((ni * 16 + l % 16) * HID + k0_m + ks * 32 + (l // 16) * 16) * 2, BF16, 16)
                        for ks in range(IW_K // 32)]
                for ks in range_constexpr(IW_K // 32):
                    acc_a = hx.wmma_bf16(av_a[ks], bv_m[ks], acc_a)
                    acc_b = hx.wmma_bf16(av_b[ks], bv_m[ks], acc_b)
                for i in range_constexpr(8):
                    c["stx"](c["iwp"] + i64((s * T + mi * 16 + (l // 16) * 8 + i) * HEADS + ni * 16 + l % 16) * 4, acc_a[i])
                    if mi + 3 < MT:
                        c["stx"](c["iwp"] + i64((s * T + (mi + 3) * 16 + (l // 16) * 8 + i) * HEADS + ni * 16 + l % 16) * 4, acc_b[i])
        if c["iqm_off"]:
            _stage_iw_rounds(c, wq, mi, ni, s)
    else:
        _stage_iw_rounds(c, wq, mi, ni, s)


@ASTRewriter.transform
def _stage_iw_rounds(c, wq, mi, ni, s):
    """(the original stage_iw loop, moved) the M tiles of the waves in rounds (M tiles 3.. in further rounds)."""
    t, b, w, l, MT = c["t"], c["b"], c["w"], c["l"], c["MT"]
    for r_mt in range_constexpr(1 if MT <= 3 else -(-MT // 3)):   # (yf_iqfix) M tiles 3.. (tokens >= 48)
        mi_r = mi + 3 * r_mt
        wq_r = wq if MT <= 3 else ((w < 6) & (mi_r < MT))
        if (s >= 0) & (s < IW_SLICES) & wq_r:
            k0 = s * IW_K
            acc = fx.Vector.filled(8, 0.0, F32)
            av = [hx.gload(c["axn"] + i64((mi_r * 16 + l % 16) * HID + k0 + ks * 32 + (l // 16) * 16) * 2, BF16, 16)
                  for ks in range(IW_K // 32)]
            bv = [hx.gload(c["iww"] + i64((ni * 16 + l % 16) * HID + k0 + ks * 32 + (l // 16) * 16) * 2, BF16, 16)
                  for ks in range(IW_K // 32)]
            for ks in range_constexpr(IW_K // 32):
                acc = hx.wmma_bf16(av[ks], bv[ks], acc)
            for i in range_constexpr(8):
                tok = mi_r * 16 + (l // 16) * 8 + i
                c["stx"](c["iwp"] + i64((s * T + tok) * HEADS + ni * 16 + l % 16) * 4, acc[i])


def iq_waves(MT):
    """iquant's waves a CTA (Python int): 6 at c1 (one M tile), else 8."""
    return 6 if MT == 1 else 8


@ASTRewriter.transform
def stage_iquant(c):
    """(token, head) row q = b * IQ_WAVES + w (S x 32 rows over the grid's waves), 4 dims a lane; c1 (one M tile): waves
    0..5 only (waves 6 / 7 run the REINDEX scorer's page prefill meanwhile), 32 CTAs."""
    t, b, w, l, TR = c["t"], c["b"], c["w"], c["l"], c["TR"]
    nw = iq_waves(c["MT"])
    for r_q in range_constexpr(-(-(TR * HEADS) // (nw * CTAS))):   # (yf_iqfix) TR > 64: more (token, head) rows than 256 CTAs x nw waves: further rounds
        q = (b + r_q * CTAS) * nw + w
        if (q < TR * HEADS) & (w < nw):
            tok = q // HEADS
            h = q % HEADS
            ws = F32(0.0)
            for s in range_constexpr(IW_SLICES):
                ws = ws + hx.gload(c["iwp"] + i64((s * T + tok) * HEADS + h) * 4, F32)
            wv = ws.to(BF16).to(F32)
            xv = hx.gload(c["iq"] + i64(tok * IQ_ROWS + h * DIM + 4 * l) * 2, BF16, 4)
            x = [xv[e].to(F32) for e in range(4)]
            if fx.const_expr(c["ifp4"]):   # FP4 query (natural): [tok][h] 64 B E2M1 + 4 E8M0, a 32-dim group = 8 lanes
                a4 = fx.max(fx.max(abs(x[0]), abs(x[1])), fx.max(abs(x[2]), abs(x[3])))
                for o_ in range_constexpr(3):
                    a4 = fx.max(a4, a4.shuffle_xor(1 << o_, 32))
                code4 = hx.mxfp4_code(a4)
                h16 = hx.fp4_lane4(x, hx.mxfp4_mul(code4))
                word4 = h16 | (fx.Int32(h16.shuffle_xor(1, 32)) << 16)
                sw = (hx.lane_gather(code4, fx.Int32(0)) | (hx.lane_gather(code4, fx.Int32(8)) << 8)
                      | (hx.lane_gather(code4, fx.Int32(16)) << 16) | (hx.lane_gather(code4, fx.Int32(24)) << 24))
                if l % 2 == 0:
                    c["stx"](c["iq_out"] + i64((tok * HEADS + h) * (DIM // 2) + (l // 2) * 4), word4)
                if l == 0:
                    c["stx"](c["iqs_out"] + i64(tok * HEADS + h) * 4, sw)
                    c["stx"](c["iw_out"] + i64(tok * HEADS + h) * 4, wv * F32(WSCALE))   # (the query scale not folded in)
            else:
                am = fx.max(fx.max(fx.max(abs(x[0]), abs(x[1])), fx.max(abs(x[2]), abs(x[3]))), F32(AMAX_SEED))
                for o in range_constexpr(5):
                    am = fx.max(am, am.shuffle_xor(16 >> o, 32))
                scale = am * F32(1.0 / 448.0)
                inv = F32(1.0) / scale
                cl = [fx.min(fx.max(x[e] * inv, F32(-448.0)), F32(448.0)) for e in range(4)]
                lo = hx.cvt_pk_fp8_w(0, cl[0], cl[1], False)
                word = hx.cvt_pk_fp8_w(lo, cl[2], cl[3], True)
                c["stx"](c["iq_out"] + i64((tok * HEADS + h) * DIM + 4 * l), word)
                if l == 0:
                    c["stx"](c["iqs_out"] + i64(tok * HEADS + h) * 4, scale)
                    c["stx"](c["iw_out"] + i64(tok * HEADS + h) * 4, (wv * scale) * F32(WSCALE))

# yf_iqfix
