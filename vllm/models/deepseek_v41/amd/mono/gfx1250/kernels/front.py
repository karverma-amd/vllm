# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Ported from ROCm/ATOM e136fee24 (pull request 4540): atom/models/deepseek_v41/mono/gfx1250/kernels/front.py
# ruff: noqa
# fmt: off
"""The mHC front of the decode layer (FFN front and attention front, one copy of the code: front_any).

96 CTAs = 6 groups x 16 positions, one 16-CTA hw cluster a group; CTA (g, p) owns tokens 8g..8g+7 and hidden cols
[320p, 320p+320):
  A  R'_j = bf16(post_j*y + sum_h comb[h][j]*R_h), x1 = bf16(sum_j pre_j*R'_j), square sums      (mhc_fused_post_pre_delayed)
     (an attention front before an Engram layer: + gate . value, _engram_gate)
  B  mixes partial (bf16 WMMA, R' tokens as M x fn hi/lo outputs as N, K = 4 streams x 320)
  -- cluster barrier 1
  C  normed = bf16(x1 * rsqrt(mean x1^2 + eps) * w) -> MXFP8 + bf16 (block codes: int32 attention front, int8 FFN front)
  FFN front only:
  D  router partial (this CTA's gate columns, all loads issued first)
  -- cluster barrier 2
  E1 every CTA: experts 24p..24p+23 of its 8 tokens: logits sum (16 parts), sqrtsoftplus, local top-6 (64-bit keys)
  -- cluster barrier 3
  E2 CTA p=0 (FFN front): merge 16 x 6 candidates a token -> ids, weights (renorm x1.5); CTA p=1: Sinkhorn of the 8
     tokens (wave = token, lane = comb element)

`c` keys: t b w l sm (traced); pointers (Int64): R y pre post comb fnh fnl hsc hbs nw gate gbias Rout xn x8 xs part plog
cand cands npre npost ncomb ids wts; rms_eps hc_eps norm_eps (python floats); runtime flags isffn xs32 merge first last;
rk (the residual streams' LDS region, kept between the fronts); optional eng engkv enggw engpart (Engram).
"""
from __future__ import annotations


import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import gpu, range_constexpr

from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import device as hx
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import dims as D
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import engram as ES
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import head as HF   # (x8pre) the head's MXFP8 quantization of xh
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels.attention import q8words, bf, cluster_sync, e8m0_of, inv_pow2, pack4, rsq, to_e4m3
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels.moe import sched_barrier, union_count, tkc_wait   # (tkc_wait: cN C1 tklane)
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels.rows import MRW, PASSES, TGx, rowoff
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels.rows import X8LS as X8LS_FN, X8RS, RSTR

T, H, NG, TG, CL, NE, TOPK = D.T_MAX, D.HID, 6, 8, D.CL, D.EXPERTS, D.TOPK


def router(c):
    """The router shape of front context c (c["ne"] experts, top c["topk"]; the target's 384 / 6 by default, the draft
    blocks' 128 / 3): (NE, TOPK, experts a CTA (E1), 32-lane rounds of the CL x TOPK candidates (E2))."""
    ne, topk = c.get("ne", NE), c.get("topk", TOPK)
    assert ne % CL == 0 and ne // CL <= 32 and CL * topk <= 96
    return ne, topk, ne // CL, (CL * topk + 31) // 32


COLS = H // CL          # 320
CP = COLS + 8           # padded LDS row (bf16)
FRONT_CTAS = NG * CL    # 96
F32, I32, I64, BF16 = fx.Float32, fx.Int32, fx.Int64, fx.BFloat16
# LDS layout (bytes)
O_RP = 0                                  # R' bf16 [16][4][CP] (rows 8..15 zero: the WMMA M padding)
O_XN = O_RP + 16 * 4 * CP * 2             # normed bf16 [16][CP] (rows 8..15 zero)
O_X1 = O_XN + 16 * CP * 2                 # x1 bf16 [8][CP]
O_RED = O_X1 + 8 * CP * 2                 # f32 [8 waves][2 tiles][32 lanes][8]
O_RSTD = O_RED + 8 * 2 * 32 * 8 * 4       # f32 [8]
FRONT_LDS = O_RSTD + 64
RK_BYTES = 8 * 4 * CP * 2                 # residual streams kept in LDS between fronts


def _tok0(c, x):
    """(c16, plain python) x + the entry front pass's token base (c["tok0"]: 48, 96 for TR > 48); x itself when 0 (no code)."""
    k = c.get("tok0", 0)
    return x if k == 0 else x + k


def _stx(c, addr, val):
    """Exchange store of an output other CTAs read after a handoff: device scope (hx.stx_dev) in the fence-free step
    kernel (c["hdev"]), else hx.gstore. (A bool in `c`: a function there breaks the AST rewriter's scf.if states.)"""
    (hx.stx_dev if c.get("hdev", False) else hx.gstore)(addr, val)


def i64(x):
    return fx.Int64(x)


def frcp(x):
    return F32(hx.intrin(F32.ir_type, "llvm.amdgcn.rcp.f32", [x]))


def dv(a, b):
    """a / b as a * rcp(b) (the Sinkhorn divisions)."""
    return a * frcp(b)


def fexp2(x):
    """e^x with the raw v_exp_f32."""
    return F32(hx.intrin(F32.ir_type, "llvm.amdgcn.exp2.f32", [x * F32(1.4426950408889634)]))


def fexp(x):
    return F32(hx.intrin(F32.ir_type, "llvm.exp.f32", [x]))


def fsqrt(x):
    return F32(hx.intrin(F32.ir_type, "llvm.sqrt.f32", [x]))


def fma(a, b, c):
    return F32(hx.intrin(F32.ir_type, "llvm.fma.f32", [a, b, c]))


def shx(v, o):
    """xor-shuffle of an i32 across the wave (through f32 bits)."""
    return v.bitcast(F32).shuffle_xor(o, 32).bitcast(I32)


def key64(hi, lo):
    return (fx.Int64(hi) << 32) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))





@ASTRewriter.transform
def _engram_gate(c, rq, tok, g, p, w, l, c0, cs, seg2):
    """The Engram gate of an attention front before an Engram layer (engram; gate.engram_post_wkv_reference):
    per branch j, f32 R'_j and key_j, rstd = rsqrt(mean R'^2 + 1e-20) rsqrt(mean key^2 + 1e-20), dot = sum(R' gw key)
    rstd / sqrt(H), gate = sigmoid(sign(dot) sqrt(max(|dot|, 1e-6))); returns R' <- bf16(R' + gate value). The three
    sums of a (token, branch) over the cluster's 16 x 320 columns: per-wave partials -> engpart -> cluster sync -> the 16
    records summed (same order on every CTA)."""
    ekv = c["engkv"] + i64(fx.min(tok, I32(c["TR"] - 1)) * (5 * H)) * 2
    kv = [[hx.gload(ekv + i64(h * H + c0 + cs[s_]) * 2, BF16, 8, align=16) for s_ in range(2)] for h in range(5)]
    gw = [[[hx.gload(c["enggw"] + i64(h * H + c0 + cs[s_] + 4 * u) * 4, F32, 4, align=16) for u in range(2)]
           for s_ in range(2)] for h in range(4)]
    pr = [F32(0.0)] * 12   # per branch: sum R'^2, sum key^2, sum R' gw key
    for s_ in range_constexpr(2):
        on = (s_ == 0) | seg2
        for e in range_constexpr(8):
            for j in range_constexpr(4):
                rf = rq[j][s_][e]
                kf = kv[j][s_][e].to(F32)
                gwe = gw[j][s_][e // 4][e % 4]
                pr[3 * j] = pr[3 * j] + on.select(rf * rf, F32(0.0))
                pr[3 * j + 1] = pr[3 * j + 1] + on.select(kf * kf, F32(0.0))
                pr[3 * j + 2] = pr[3 * j + 2] + on.select(rf * gwe * kf, F32(0.0))
    for o in range_constexpr(5):
        pr = [v + v.shuffle_xor(16 >> o, 32) for v in pr]
    rec = c["engpart"] + i64(((g * CL + p) * TG + w) * 16) * 4
    if l == 0:
        for k in range_constexpr(3):
            hx.gstore(rec + i64(16 * k), fx.Vector.from_elements(pr[4 * k:4 * k + 4], F32))
    cluster_sync()
    src = c["engpart"] + i64(((g * CL + fx.min(l, I32(CL - 1))) * TG + w) * 16) * 4
    got = [hx.gload(src + i64(16 * k), F32, 4) for k in range(3)]
    tot = [(l < CL).select(got[k // 4][k % 4], F32(0.0)) for k in range(12)]
    for o in range_constexpr(5):   # (lanes >= 16 hold 0: every lane gets the 16 records' sum)
        tot = [v + v.shuffle_xor(16 >> o, 32) for v in tot]
    live = tok < c["TR"]
    gate = []
    for j in range_constexpr(4):
        rstd = rsq(tot[3 * j] * F32(1.0 / H) + F32(D.RMS_EPS)) * rsq(tot[3 * j + 1] * F32(1.0 / H) + F32(D.RMS_EPS))
        dot = tot[3 * j + 2] * rstd * F32(1.0 / (H ** 0.5))
        mag = fsqrt(fx.max(abs(dot), F32(1e-6)))
        sg = (dot < F32(0.0)).select(-mag, mag)
        gate.append(live.select(frcp(F32(1.0) + fexp(-sg)), F32(0.0)))
    return [[[bf(rq[j][s_][e] + gate[j] * kv[4][s_][e].to(F32)).to(F32) for e in range(8)] for s_ in range(2)]
            for j in range(4)]


@ASTRewriter.transform
def front_A(c):
    """thread = token w, cols l*8..+8 and (lanes < 8) 256 + l*8..+8: 16-byte loads / stores. The residual streams stay in
    this CTA's LDS between the fronts (c["rk"]): from global at the first layer, to global (Rout) after the last."""
    t, b, w, l, sm = c["t"], c["b"], c["w"], c["l"], c["sm"]
    g = b // CL
    p = b % CL
    c0 = p * COLS
    tok = _tok0(c, g * TG + w)   # (c16) + the entry front pass's token base (tok0 = 48 j; 0: unchanged)
    seg2 = l < 8
    cs = [l * 8, 256 + fx.min(l, I32(7)) * 8]
    q = [hx.gload(c["pre"] + i64(tok * 4 + j) * 4, F32) for j in range(4)]
    pp = [hx.gload(c["post"] + i64(tok * 4 + j) * 4, F32) for j in range(4)]
    cm = [[hx.gload(c["comb"] + i64(tok * 16 + h * 4 + j) * 4, F32) for j in range(4)] for h in range(4)]
    rv = [[hx.lload(c["rk"] + ((w * 4 + h) * CP + cs[s_]) * 2, BF16, 8, align=16) for s_ in range(2)] for h in range(4)]
    if c["first"]:   # layer 0: from global (the carried list is replaced)
        rv = [[hx.gload(c["R"] + i64((tok * 4 + h) * H + c0 + cs[s_]) * 2, BF16, 8, align=16) for s_ in range(2)] for h in range(4)]
    yv = [hx.gload(c["y"] + i64(tok * H + c0 + cs[s_]) * 2, BF16, 8, align=16) for s_ in range(2)]
    sched_barrier()   # every load issued before the math (in the whole-layer kernel the scheduler split them in two batches)
    # R'_j = bf16(post_j y + sum_h comb[h][j] R_h): rq[j][s_][e] (f32 of the bf16)
    rq = [[[None] * 8 for _ in range(2)] for _ in range(4)]
    for s_ in range_constexpr(2):
        for e in range_constexpr(8):
            x = yv[s_][e].to(F32)
            f = [rv[h][s_][e].to(F32) for h in range(4)]
            for j in range_constexpr(4):
                rq[j][s_][e] = bf(fma(cm[3][j], f[3], fma(cm[2][j], f[2], fma(cm[1][j], f[1], fma(cm[0][j], f[0], pp[j] * x))))).to(F32)
    if fx.const_expr("eng" in c):
        if c["eng"]:
            rq = _engram_gate(c, rq, tok, g, p, w, l, c0, cs, seg2)
    sr = F32(0.0)
    sx = F32(0.0)
    for s_ in range_constexpr(2):
        outs = [[None] * 8 for _ in range(4)]
        x1s = [None] * 8
        srs = F32(0.0)
        sxs = F32(0.0)
        for e in range_constexpr(8):
            gq = []
            for j in range_constexpr(4):
                rf = rq[j][s_][e]
                gq.append(rf)
                srs = fma(rf, rf, srs)
                outs[j][e] = rf.to(BF16)
            x1 = bf(fma(q[3], gq[3], fma(q[2], gq[2], fma(q[1], gq[1], q[0] * gq[0]))))
            x1f = x1.to(F32)
            sxs = fma(x1f, x1f, sxs)
            x1s[e] = x1
        if fx.const_expr(s_ == 0):
            sr = sr + srs
            sx = sx + sxs
        else:
            sr = sr + seg2.select(srs, F32(0.0))
            sx = sx + seg2.select(sxs, F32(0.0))
        if (s_ == 0) | seg2:
            for j in range_constexpr(4):
                pv = fx.Vector.from_elements(outs[j], BF16)
                hx.lstore(c["rk"] + ((w * 4 + j) * CP + cs[s_]) * 2, pv, align=16)
                if c["last"]:
                    _stx(c, c["Rout"] + i64((tok * 4 + j) * H + c0 + cs[s_]) * 2, pv)
                hx.lstore(sm + O_RP + ((w * 4 + j) * CP + cs[s_]) * 2, pv, align=16)
            hx.lstore(sm + O_X1 + (w * CP + cs[s_]) * 2, fx.Vector.from_elements(x1s, BF16), align=16)
    for o in range_constexpr(5):
        sr = sr + sr.shuffle_xor(16 >> o, 32)
        sx = sx + sx.shuffle_xor(16 >> o, 32)
    if l == 0:
        base = c["part"] + i64(((g * CL + p) * TG + w) * 32) * 4
        hx.gstore(base + i64(24 * 4), sr)
        hx.gstore(base + i64(25 * 4), sx)
    # zero the M-padding rows 8..15 of R' and normed (16-byte stores)
    zero = fx.Vector.filled(4, 0, I32)
    for it in range_constexpr((8 * 4 * CP * 2 // 16 + 255) // 256):
        i = t + it * 256
        if i < 8 * 4 * CP * 2 // 16:
            hx.lstore(sm + O_RP + 8 * 4 * CP * 2 + i * 16, zero)
    for it in range_constexpr((8 * CP * 2 // 16 + 255) // 256):
        i = t + it * 256
        if i < 8 * CP * 2 // 16:
            hx.lstore(sm + O_XN + 8 * CP * 2 + i * 16, zero)
    hx.bar()


@ASTRewriter.transform
def front_B(c):
    """mixes partial: wave w takes K steps 5w..5w+4 of 40 (stream kk/10, col block kk%10), N tiles 0/1, fn hi + lo."""
    t, b, w, l, sm = c["t"], c["b"], c["w"], c["l"], c["sm"]
    g = b // CL
    p = b % CL
    c0 = p * COLS
    acc = [fx.Vector.filled(8, 0.0, F32), fx.Vector.filled(8, 0.0, F32)]
    fw = []
    for u in range_constexpr(5):   # all 20 fn operands issued first
        kk = w * 5 + u
        j = kk // 10
        ks = kk % 10
        for n in range_constexpr(2):
            # only rows 0..23 of the 32 are used (part keeps o < 24): the N tile 1 lanes 8..15 re-read rows 16..23
            # (same cache lines as lanes 0..7) instead of fetching the unused rows 24..31
            fr = (n * 16 + l % 8) if n == 1 else (n * 16 + l % 16)
            off = i64(fr * 4 * H + j * H + c0 + ks * 32 + (l // 16) * 16) * 2
            fw.append((hx.gload(c["fnh"] + off, BF16, 16, align=16), hx.gload(c["fnl"] + off, BF16, 16, align=16)))
    sched_barrier()
    for u in range_constexpr(5):
        kk = w * 5 + u
        j = kk // 10
        ks = kk % 10
        av = hx.lload(sm + O_RP + (((l % 16) * 4 + j) * CP + ks * 32 + (l // 16) * 16) * 2, BF16, 16, align=16)
        for n in range_constexpr(2):
            fh, fl = fw[u * 2 + n]
            acc[n] = hx.wmma_bf16(av, fh, acc[n])
            acc[n] = hx.wmma_bf16(av, fl, acc[n])
    for n in range_constexpr(2):
        hx.lstore(sm + O_RED + (((w * 2 + n) * 32 + l) * 8) * 4, acc[n])
    hx.bar()
    if t < TG * 24:
        tok = t // 24
        o = t % 24
        n = o // 16
        lane = o % 16
        s = F32(0.0)
        for ww in range_constexpr(8):
            s = s + hx.lload(sm + O_RED + (((ww * 2 + n) * 32 + lane) * 8 + tok) * 4, F32)
        hx.gstore(c["part"] + i64(((g * CL + p) * TG + tok) * 32 + o) * 4, s)


@ASTRewriter.transform
def front_C(c):
    """norm + MXFP8 of this CTA's 320 cols (8 tokens)."""
    t, b, w, l, sm = c["t"], c["b"], c["w"], c["l"], c["sm"]
    g = b // CL
    p = b % CL
    c0 = p * COLS
    if t < TG:
        s = F32(0.0)
        for qq in range_constexpr(CL):
            s = s + hx.gload(c["part"] + i64(((g * CL + qq) * TG + t) * 32 + 25) * 4, F32)
        hx.lstore(sm + O_RSTD + t * 4, rsq(s * F32(1.0 / H) + F32(c["norm_eps"])))
    hx.bar()
    rs = hx.lload(sm + O_RSTD + w * 4, F32)
    cs = [l * 8, 256 + fx.min(l, I32(7)) * 8]
    for s_ in range_constexpr(2):
        if (s_ == 0) | (l < 8):
            xv = hx.lload(sm + O_X1 + (w * CP + cs[s_]) * 2, BF16, 8, align=16)
            nv = hx.gload(c["nw"] + i64(c0 + cs[s_]) * 2, BF16, 8, align=16)
            o8 = [bf((xv[e].to(F32) * rs) * nv[e].to(F32)) for e in range(8)]
            hx.lstore(sm + O_XN + (w * CP + cs[s_]) * 2, fx.Vector.from_elements(o8, BF16), align=16)
    hx.bar()
    if t < TG * 10:
        tok = t // 10
        gi = t % 10
        row = _tok0(c, g * TG + tok)   # (c16) + the entry front pass's token base
        vs = [hx.lload(sm + O_XN + (tok * CP + gi * 32 + 8 * k) * 2, BF16, 8, align=16) for k in range(4)]
        vals = [vs[k][e].to(F32) for k in range(4) for e in range(8)]
        am = F32(0.0)
        for e in range_constexpr(32):
            am = fx.max(am, abs(vals[e]))
        code = e8m0_of(am)
        inv = inv_pow2(code)
        words = q8words([vals[e] for e in range(32)], inv)
        _stx(c, c["x8"] + i64(row * H + c0 + gi * 32), fx.Vector.from_elements(words[:4], I32))
        _stx(c, c["x8"] + i64(row * H + c0 + gi * 32 + 16), fx.Vector.from_elements(words[4:], I32))
        if c["xs32"]:   # the attention front: one int32 a 32-col block (the wq_a / wkv input); the FFN front: int8
            _stx(c, c["xs"] + i64(row * (H // 32) + c0 // 32 + gi) * 4, code)
        else:
            _stx(c, c["xs"] + i64(row * (H // 32) + c0 // 32 + gi), code.to(fx.Int8))
        for k in range_constexpr(4):
            _stx(c, c["xn"] + i64(row * H + c0 + gi * 32 + 8 * k) * 2, vs[k])


def _grow(w, m, l, NE):
    """gate row of wave w's tile m, lane l (clamped to the NE rows: the draft router has 128)."""
    r = (w * 3 + m) * 16 + l % 16
    return fx.min(r, I32(NE - 1)) if NE < D.EXPERTS else r


@ASTRewriter.transform
def front_D(c):
    """router partial: experts as M (this CTA's 320 gate columns, all loads issued first), tokens as N."""
    NE, TOPK, EPC, NCI = router(c)
    t, b, w, l, sm = c["t"], c["b"], c["w"], c["l"], c["sm"]
    gw = [[hx.gload(c["gate"] + i64(_grow(w, m, l, NE) * H + (b % CL) * COLS + k * 32 + (l // 16) * 16) * 2,
                    BF16, 16, align=16) for k in range(10)] for m in range(3)]
    sched_barrier()
    g = b // CL
    p = b % CL
    for m in range_constexpr(3):
        acc = fx.Vector.filled(8, 0.0, F32)
        for k in range_constexpr(10):
            xb = hx.lload(sm + O_XN + ((l % 16) * CP + k * 32 + (l // 16) * 16) * 2, BF16, 16, align=16)
            acc = hx.wmma_bf16(gw[m][k], xb, acc)
        if fx.const_expr(NE < D.EXPERTS):   # draft router (NE experts): tiles past NE computed on clamped rows, not stored
            if (l % 16 < TG) & ((w * 3 + m) * 16 < NE):
                hx.gstore(c["plog"] + i64(((g * CL + p) * TG + l % 16) * NE + (w * 3 + m) * 16 + (l // 16) * 8) * 4, acc)
        else:
            if l % 16 < TG:
                hx.gstore(c["plog"] + i64(((g * CL + p) * TG + l % 16) * NE + (w * 3 + m) * 16 + (l // 16) * 8) * 4, acc)


@ASTRewriter.transform
def front_E1(c):
    """experts 24p..24p+23 of the 8 tokens (wave = token): logits sum, score, local top-6 -> candidates."""
    NE, TOPK, EPC, NCI = router(c)
    t, b, w, l = c["t"], c["b"], c["w"], c["l"]
    g = b // CL
    p = b % CL
    e = EPC * p + fx.min(l, I32(EPC - 1))
    s = F32(0.0)
    for qq in range_constexpr(CL):
        s = s + hx.gload(c["plog"] + i64(((g * CL + qq) * TG + w) * NE + e) * 4, F32)
    lg = bf(s).to(F32)
    # sqrt(softplus(lg)) with the raw v_exp / v_log / v_sqrt (no accurate-lowering fixups)
    sp = (lg > F32(20.0)).select(lg, F32(hx.intrin(F32.ir_type, "llvm.amdgcn.log.f32", [F32(1.0) + F32(hx.intrin(F32.ir_type, "llvm.amdgcn.exp2.f32", [lg * F32(1.4426950408889634)]))])) * F32(0.6931471805599453))
    sc = F32(hx.intrin(F32.ir_type, "llvm.amdgcn.sqrt.f32", [sp]))
    u = (sc + hx.gload(c["gbias"] + i64(e) * 4, F32)).bitcast(I32)
    hi = ((u >> 31) != 0).select(u ^ I32(0x7FFFFFFF), u)       # order-preserving signed key
    live = l < EPC
    mh = live.select(hi, I32(-2147483647 - 1))
    ml = live.select(I32(NE - 1) - e, I32(0))
    msc = sc
    for r in range(TOPK):   # runtime loop (layer-loop code size)
        bh = mh
        bl = ml
        bsc = msc
        for o in range_constexpr(5):
            oh = shx(bh, 16 >> o)
            ol = shx(bl, 16 >> o)
            os_ = bsc.shuffle_xor(16 >> o, 32)
            gt = (oh > bh) | ((oh == bh) & (ol > bl))
            bh = gt.select(oh, bh)
            bl = gt.select(ol, bl)
            bsc = gt.select(os_, bsc)
        if l == 0:
            ci = ((g * CL + p) * TG + w) * TOPK + r
            hx.gstore(c["cand"] + i64(ci) * 8, key64(bh, bl))
            hx.gstore(c["cands"] + i64(ci) * 4, bsc)
        mine = (mh == bh) & (ml == bl)
        mh = mine.select(I32(-2147483647 - 1), mh)
        ml = mine.select(I32(0), ml)


@ASTRewriter.transform
def front_E2(c):
    """CTA p=0 of a group merges the 16 x 6 candidates of each token (wave = token); CTA p=1 runs the Sinkhorn of the
    group's 8 tokens lane-parallel (wave = token). The merge runs for the FFN front only (c["merge"], runtime)."""
    NE, TOPK, EPC, NCI = router(c)
    t, b, w, l = c["t"], c["b"], c["w"], c["l"]
    g = b // CL
    p = b % CL
    if (p == 0) & c["merge"]:
        row = _tok0(c, g * TG + w)
        ch, cl_, cs = [], [], []
        for i in range_constexpr(NCI):
            ci = l + 32 * i
            if fx.const_expr(32 * (i + 1) > CL * TOPK):   # the last round's lanes past the CL x TOPK candidates: none
                ci = fx.min(ci, I32(CL * TOPK - 1))
            qq = ci // TOPK
            rr = ci % TOPK
            k = hx.gload(c["cand"] + i64(((g * CL + qq) * TG + w) * TOPK + rr) * 8, I64)
            kh = I32(k >> 32)
            kl = I32(k & fx.Int64(0xFFFFFFFF))
            if fx.const_expr(32 * (i + 1) > CL * TOPK):
                kh = (l + 32 * i < CL * TOPK).select(kh, I32(-2147483647 - 1))
                kl = (l + 32 * i < CL * TOPK).select(kl, I32(-1))
            ch.append(kh)
            cl_.append(kl)
            cs.append(hx.gload(c["cands"] + i64(((g * CL + qq) * TG + w) * TOPK + rr) * 4, F32))
        wsum = F32(0.0)
        sel = I32(0)
        swv = F32(0.0)
        for r in range(TOPK):   # runtime loop (layer-loop code size)
            bh = ch[0]
            bl = cl_[0]
            bsc = cs[0]
            for i in range_constexpr(1, NCI):
                gt = (ch[i] > bh) | ((ch[i] == bh) & (cl_[i] > bl))
                bh = gt.select(ch[i], bh)
                bl = gt.select(cl_[i], bl)
                bsc = gt.select(cs[i], bsc)
            for o in range_constexpr(5):
                oh = shx(bh, 16 >> o)
                ol = shx(bl, 16 >> o)
                os_ = bsc.shuffle_xor(16 >> o, 32)
                gt = (oh > bh) | ((oh == bh) & (ol > bl))
                bh = gt.select(oh, bh)
                bl = gt.select(ol, bl)
                bsc = gt.select(os_, bsc)
            for i in range_constexpr(NCI):
                hit = (ch[i] == bh) & (cl_[i] == bl)
                ch[i] = hit.select(I32(-2147483647 - 1), ch[i])
                cl_[i] = hit.select(I32(-1), cl_[i])
            mine = l == r
            sel = mine.select(I32(NE - 1) - bl, sel)
            swv = mine.select(bsc, swv)
            wsum = wsum + bsc
        if l < TOPK:
            _stx(c, c["ids"] + i64(row * TOPK + l) * 4, sel)
            # the sum floored as aiter's topk_gating (RENORM_SUM_FLOOR 1e-20): six selected scores of exactly 0 (logits
            # below ~-17: log(1 + exp(x)) rounds to 0) gave 0 x rcp(0) = NaN weights
            _stx(c, c["wts"] + i64(row * TOPK + l) * 4, swv * frcp(fx.max(wsum, F32(1e-20))) * F32(1.5))
    if p == 1:
        # Sinkhorn, lane-parallel: CTA p=1, wave w = token w, lane e%16 = comb element (r = e/4, cc = e%4)
        row = _tok0(c, g * TG + w)
        lm = l % 25
        sacc = F32(0.0)
        for qq in range_constexpr(CL):
            sacc = sacc + hx.gload(c["part"] + i64(((g * CL + qq) * TG + w) * 32 + lm) * 4, F32)
        sb = c["sm"] + O_RED + w * 128
        if l < 25:
            hx.lstore(sb + l * 4, sacc)
        hx.bar()
        rstd = rsq(hx.lload(sb + 24 * 4, F32) * F32(1.0 / (4 * H)) + F32(c["rms_eps"]))
        e = l % 16
        j4 = l % 4
        mj = hx.lload(sb + j4 * 4, F32)
        mq = hx.lload(sb + (4 + j4) * 4, F32)
        me = hx.lload(sb + (8 + e) * 4, F32)
        sc0 = hx.gload(c["hsc"], F32)
        sc1 = hx.gload(c["hsc"] + i64(4), F32)
        sc2 = hx.gload(c["hsc"] + i64(8), F32)
        bj = hx.gload(c["hbs"] + i64(j4) * 4, F32)
        bq = hx.gload(c["hbs"] + i64(4 + j4) * 4, F32)
        be = hx.gload(c["hbs"] + i64(8 + e) * 4, F32)
        if l < 4:
            _stx(c, c["npre"] + i64(row * 4 + j4) * 4, frcp(F32(1.0) + fexp2(-(mj * rstd * sc0 + bj))) + F32(c["hc_eps"]))
            _stx(c, c["npost"] + i64(row * 4 + j4) * 4, F32(2.0) * frcp(F32(1.0) + fexp2(-(mq * rstd * sc1 + bq))))
        eps = F32(c["hc_eps"])

        def rsum(v):   # sum over the 4 lanes of a row (cc)
            v = v + v.shuffle_xor(1, 32)
            return v + v.shuffle_xor(2, 32)

        def csum(v):   # sum over the 4 lanes of a column (r)
            v = v + v.shuffle_xor(4, 32)
            return v + v.shuffle_xor(8, 32)

        A = me * rstd * sc2 + be
        mx = fx.max(A, A.shuffle_xor(1, 32))
        mx = fx.max(mx, mx.shuffle_xor(2, 32))
        ex = fexp2(A - mx)
        P = dv(ex, rsum(ex)) + eps
        P = dv(P, eps + csum(P))
        for it in range(19):   # runtime loop: code size (the layer loop must stay in the I-cache)
            P = dv(P, eps + rsum(P))
            P = dv(P, eps + csum(P))
        if l < 16:
            _stx(c, c["ncomb"] + i64(row * 16 + e) * 4, P)


@ASTRewriter.transform
def front_any(c):
    """Both fronts with one copy of the code (c["isffn"] runtime: FFN front = + router D / E1, int8 block codes, top-6
    merge; attention front = int32 codes, Sinkhorn only). c["eng"] (optional, runtime):
    the attention front before an Engram layer (front_A's _engram_gate)."""
    front_A(c)
    front_B(c)
    cluster_sync()
    front_C(c)
    if fx.const_expr(not c.get("norouter", False)):   # (v2: the router runs on its own CTAs, router_v2)
        if c["isffn"]:
            front_D(c)
            cluster_sync()
            front_E1(c)
            cluster_sync()
    front_E2(c)
    hx.bar()


# ==============================================================================================================
# (merged from router_v2.py)
# (v2) The FFN router as TileRT structures it: dedicated router CTAs with the gate rows in registers before the input
# arrives, scores published as LL words, and every MoE CTA running its own top-k (no partial-logit fan-in, no cluster
# barriers, no merge CTA, no device handoff).
# 
# router_v2 (CTAs RCTA0 .. RCTA0 + NRC - 1): CTA r owns experts [EPR r, EPR r + EPR) of all TR rows over the full K:
#   gate rows -> VGPR (thread t: 16-byte chunks t, t + 256, t + 512 < 640 of each row: 18 loads, 72 VGPRs), issued first;
#   wait for the FFN front's normed x (X8_PUB = FRONT_CTAS); dot (fp32 FMA a thread, wave shuffle, LDS over the waves);
#   logit -> bf16 (as front_E1), sqrt(softplus) with the raw v_exp / v_log / v_sqrt (as front_E1) -> LL word of the score.
# topk_v2 (every MoE CTA, wave r < TR = row r): the row's NE scores (hx.get, lane l: experts l + 32 i), + bias, the
#   order-preserving key (as front_E1 / E2: ties to the smaller expert id), 6 rounds of lane-max + wave shuffle; ids and
#   weights (unbiased scores renormalized x 1.5, sum floored 1e-20, as front_E2) into the MoE LDS (O_PID / O_WTS).

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa
# fmt: off


RCTA0, NRC = 160, 96   # the 96 CTAs past the owners: a router CTA that is also an owner started its MoE ~7 us late
TKPUB, TKCTA = False, 124   # (rtk, c1 udir: TKCTA alone runs the top-k after the NRC flags and publishes the picks)
RFLAG = True   # (r2ug) a router CTA's scores -> one LL flag after its stores land; the MoE CTAs' wave 0 polls the NRC
               # flags (3 words a lane), then every top-k wave reads its row once (not 1440 waves x 384 words a poll round)
RFL_OFF = 1175552   # plog: the router flags [parity][NRC] (past the Engram partials)
TKP_OFF = 24576     # (rtk) plog: the published picks [parity][<= 64] x 16 B (past the scores: < 8 rows with udir)
EPR = -(-NE // NRC)          # 4 experts a router CTA (the draft's 128: 2)
NCHUNK = H // 8          # 640 16-byte chunks a row
NI = NE // 32            # 12 experts a lane in the top-k




def xdpp(v, m):
    """i32 from lane ^ m (m < 16) through DPP row_xmask (gfx10+ 0x160 + m)."""
    return I32(llvm.call_intrinsic(I32.ir_type, "llvm.amdgcn.update.dpp.i32",
                                   [I32(v).ir_value(), I32(v).ir_value(), I32(0x160 + m).ir_value(), I32(0xF).ir_value(),
                                    I32(0xF).ir_value(), (fx.Int32(0) != fx.Int32(0)).ir_value()], [], []))


def ipf(kb, nl=31):
    """instruction prefetch of the next kb KB of code (as step.iprefetch): issued before a wait, so the code after
    it runs warm (the layer loop is larger than the instruction cache; cold fetches under the MoE weight stream are slow)."""
    for off in range(0, kb * 1024, 4096):
        llvm.inline_asm(None, [], f"s_prefetch_inst_pc_rel {off}, null, {nl}", "", has_side_effects=True)


def _tree(v, f):
    """a pairwise (balanced) reduction of a Python list of values (outside the AST rewriter: plain Python loops)."""
    while len(v) > 1:
        v = [f(v[j], v[j + 1]) for j in range(0, len(v) - 1, 2)] + ([v[-1]] if len(v) % 2 else [])
    return v[0]


def _smax(a, b):
    return (b > a).select(b, a)


def _wmax(v):
    """signed i32 max over the wave32: xor 8 / 4 / 2 / 1 on DPP row_xmask, xor 16 on one shuffle."""
    for o in (8, 4, 2, 1):
        v = _smax(v, xdpp(v, o))
    return _smax(v, shx(v, 16))



def _oem_pairs(n):
    """Batcher odd-even merge sort comparators (i < j) for n keys: the network for the next power of two, those past
    n dropped (padding there is the minimum: its comparators never swap)."""
    N = 1
    while N < n:
        N *= 2
    out = []

    def merge(lo, hi, r):
        st = r * 2
        if st < hi - lo:
            merge(lo, hi, st)
            merge(lo + r, hi, st)
            out.extend((i, i + r) for i in range(lo + r, hi - r, st))
        else:
            out.append((lo, lo + r))

    def sort(lo, hi):
        if hi - lo >= 1:
            mid = lo + (hi - lo) // 2
            sort(lo, mid)
            sort(mid + 1, hi)
            merge(lo, hi, 1)

    sort(0, N - 1)
    return [(i, j) for i, j in out if j < n]


def _score(lg):
    """sqrt(softplus(lg)) exactly as front_E1 (raw intrinsics)."""
    sp = (lg > F32(20.0)).select(lg, F32(hx.intrin(F32.ir_type, "llvm.amdgcn.log.f32", [F32(1.0) + F32(hx.intrin(F32.ir_type, "llvm.amdgcn.exp2.f32", [lg * F32(1.4426950408889634)]))])) * F32(0.6931471805599453))
    return F32(hx.intrin(F32.ir_type, "llvm.amdgcn.sqrt.f32", [sp]))


GL_OFF = 8192            # (past the owner post's 4096 + 2 KB sums: the gate rows land during the owner post) LDS: the CTA's EPR gate rows (bf16, row stride GL_STR), after a 4 KB reduction scratch
GL_STR = H * 2 + 16
XN_OFF = GL_OFF + EPR * GL_STR   # LDS: the rows' normed x (bf16 [TR][GL_STR / 2]) when the router normalizes x1 itself
RS_OFF = 2048                    # LDS: per (wave, row) square sums, then per row rstd (TR > 16: rs_off(TR), past the scores' 32-row stride)


XN_ROWS_MAX = 24   # (c16) router_v2's XN rows held in LDS at once (SELFN): TR*GL_STR + XN_OFF must stay below RKEEP / HWOFF; past it 16-row groups


def rs_off(TR):
    if TR > 48:   # 128 * RSTR(TR) = GL_OFF (the gate rows) from TR 49: the sums past the XN rows (16-row groups)
        return XN_OFF + 16 * GL_STR
    return 2048 if TR <= 16 else 4096 if TR <= 32 else 128 * RSTR(TR)   # TR > 32: past the scores' 32 x RSTR words = 128 x RSTR BYTES (was 32 x RSTR: words used as bytes, the square sums sat inside the scores and were overwritten)
KW = H // 32 // 8        # 20 K steps of 32 a wave


def _tp8p(c):
    """(cN-tp8port-1216, plain python at trace time) the TP8-c1 port bitmask of this segment (SegPlan.tp8p): 1 pk4, 2 dmg, 4 rgnt; 0 where the key is absent."""
    return int(c["tp8p"]) if "tp8p" in c else 0


@ASTRewriter.transform
def router_gate_pre(c):
    """(v2) The router CTA's gate rows -> LDS right after TP1, before the owner post (c: t b sm gate): the loads land
    while the owner post runs, not after it (router_v2 with gate_pre then skips them)."""
    t, b, sm = c["t"], c["b"], c["sm"]
    NE_ = c.get("ne", NE)   # (draft: 128 experts, 1 a router CTA)
    EPR_ = -(-NE_ // NRC)
    e0 = (b - RCTA0) * EPR_
    q = [t, t + 256, fx.min(t + 512, I32(NCHUNK - 1))]
    RGNT = bool(_tp8p(c) & 4)   # (tp8port rgnt, TP8 278e021c2) the gate rows (single use, each router CTA owns its rows) non-temporal: cache policy only
    G = [[hx.gload(c["gate"] + i64(fx.min(e0 + e, I32(NE_ - 1)) * H + q[j] * 8) * 2, BF16, 8, align=16, nt=RGNT) for j in range(3)] for e in range(EPR_)]
    for e in range_constexpr(EPR_):
        for j in range_constexpr(3):
            hx.lstore(sm + GL_OFF + e * GL_STR + q[j] * 16, G[e][j], align=16)


@ASTRewriter.transform
def wait_own3(base, o0, o1, o2, tag):
    """(ffnf P1) every lane waits for the 3 LL flags base + 8 o (its 3 owners), all peeks issued together and re-polled
    together (as device.wait_flags, same bound and back-off); the lane's own loads follow."""
    t0 = I64(0)
    a0 = base + i64(o0) * 8
    a1 = base + i64(o1) * 8
    a2 = base + i64(o2) * 8
    p0 = hx.peek(a0)
    p1 = hx.peek(a1)
    p2 = hx.peek(a2)
    bad = ((p0[1] != tag) | (p1[1] != tag) | (p2[1] != tag)).select(I32(1), I32(0))
    rn = I32(0)
    st_ = I32(0)   # (cN stopcold)
    while (bad != 0) & (t0 < I64((hx.BACKOFF_POLL_ITERS if hx.WIDE_STEP else hx.POLL_ITERS))) & (st_ == I32(0)):   # (the cold branch below makes a round ~15 us: bound by BACKOFF_POLL_ITERS on the wide steps)
        t0 = t0 + I64(1)
        hx.s_sleep(4)
        rn = rn + 1
        st_ = hx.stop_cold(st_, rn, hx.SITE_OWN3)
        if hx.unlikely(rn > I32(hx.BACKOFF_ROUNDS)):
            for _ in range_constexpr(4):
                hx.s_sleep(127)
        p0 = hx.peek(a0)
        p1 = hx.peek(a1)
        p2 = hx.peek(a2)
        bad = ((p0[1] != tag) | (p1[1] != tag) | (p2[1] != tag)).select(I32(1), I32(0))
    hx.poll_fail_w((bad != 0) & (st_ == I32(0)), hx.SITE_OWN3)


@ASTRewriter.transform
def router_v2(c, TR):
    """c: t b w l sm (LDS: 4 KB scratch + EPR gate rows), gate (bf16 [NE][H]), xn (bf16 [T][H]), x8pub (counter),
    scores (LL [T][NE] x 8 B), tag (epoch32). The dot as bf16 WMMA 16x16x32 (experts as M, rows as N),
    the K split over the 8 waves (20 steps each), A from the LDS copy of the gate rows, B the rows' xn from global."""
    t, b, w, l, sm = c["t"], c["b"], c["w"], c["l"], c["sm"]
    NE_ = c.get("ne", NE)   # (draft: 128 experts, 1 a router CTA)
    EPR_ = -(-NE_ // NRC)
    e0 = (b - RCTA0) * EPR_
    q = [t, t + 256, fx.min(t + 512, I32(NCHUNK - 1))]
    if fx.const_expr("gate_pre" not in c):
        G = [[hx.gload(c["gate"] + i64(fx.min(e0 + e, I32(NE_ - 1)) * H + q[j] * 8) * 2, BF16, 8, align=16, nt=bool(_tp8p(c) & 4)) for j in range(3)] for e in range(EPR_)]   # (tp8port rgnt)
    SELFN = "x1g" in c   # (v2) normalize x1 here (TileRT: the router reads x and computes the rms itself)
    if fx.const_expr("gate_pre" not in c):
        for e in range_constexpr(EPR_):
            for j in range_constexpr(3):
                hx.lstore(sm + GL_OFF + e * GL_STR + q[j] * 16, G[e][j], align=16)
    ipf(16, nl=31)
    if fx.const_expr(SELFN and "pflag" in c):   # (ffnf P1) each lane waits for its own 3 owners' flags (no barrier past the wait)
        hx.bar()
        wait_own3(c["pflag"], q[0] // 4, q[1] // 4, q[2] // 4, c["ptag"])
    else:
        if t == 0:
            if fx.const_expr(SELFN):
                hx.wait_count(c["postcnt"], 160, 11)
            else:
                hx.wait_count(c["x8pub"], c.get("x8n", FRONT_CTAS), 11)
        hx.bar()
    if fx.const_expr(SELFN and TR <= XN_ROWS_MAX):
        # (rnf) the rms norm weight folded into the gate rows (gate' = bf16(nw * gate), weight prep): the raw x1 rows
        # straight into the XN slots, each (wave, row) square sum alongside; the rstd scales the dot at the end (no
        # normalize pass, no rstd pass: 2 barriers fewer)
        v3 = t + 512 < NCHUNK
        XA = [[hx.gload(c["x1g"] + i64(r_ * H + q[j] * 8) * 2, BF16, 8, align=16) for j in range(3)] for r_ in range(TR)]
        for r_ in range_constexpr(TR):
            XR = XA[r_]
            s = F32(0.0)
            for j in range_constexpr(3):
                sj = F32(0.0)
                for e in range_constexpr(8):
                    xf = XR[j][e].to(F32)
                    sj = sj + xf * xf
                if fx.const_expr(j == 2):
                    sj = v3.select(sj, F32(0.0))
                s = s + sj
            for o in range_constexpr(5):
                s = s + s.shuffle_xor(16 >> o, 32)
            if l == 0:
                hx.lstore(sm + rs_off(TR) + (w * RSTR(TR) + r_) * 4, s)
            for j in range_constexpr(3):
                hx.lstore(sm + XN_OFF + r_ * GL_STR + q[j] * 16, XR[j], align=16)
        hx.bar()
    am = fx.min(l % 16, I32(EPR_ - 1))        # A row (expert; rows past EPR_ repeat the last: their outputs unused)
    bn = fx.min(l % 16, I32(TR - 1))          # B row (token)
    kh = (l // 16) * 16
    MTR = (TR + 15) // 16                     # (c4) 16-token WMMA N groups: rows 16.. of TR > 16 were never computed (lanes l >= 16 stored the experts 8..15 into their slots: garbage scores, c4 12-03)
    if fx.const_expr(SELFN and TR > XN_ROWS_MAX):
        # (c16) TR > 24: the rows' normed x1 do not fit the LDS at once (TR x GL_STR past RKEEP / the helpers' words, c16 12-04):
        # 16-row groups (one WMMA N group each) through XN rows 0..15, the same per-(wave, row) square sums and the same dots
        v3 = t + 512 < NCHUNK
        accs = [fx.Vector.filled(8, 0.0, F32) for _ in range(MTR)]
        for mi in range_constexpr(MTR):
            nr = min(16, TR - 16 * mi)
            XA = [[hx.gload(c["x1g"] + i64((16 * mi + r_) * H + q[j] * 8) * 2, BF16, 8, align=16) for j in range(3)] for r_ in range(nr)]
            for r_ in range_constexpr(nr):
                XR = XA[r_]
                s = F32(0.0)
                for j in range_constexpr(3):
                    sj = F32(0.0)
                    for e in range_constexpr(8):
                        xf = XR[j][e].to(F32)
                        sj = sj + xf * xf
                    if fx.const_expr(j == 2):
                        sj = v3.select(sj, F32(0.0))
                    s = s + sj
                for o in range_constexpr(5):
                    s = s + s.shuffle_xor(16 >> o, 32)
                if l == 0:
                    hx.lstore(sm + rs_off(TR) + (w * RSTR(TR) + 16 * mi + r_) * 4, s)
                for j in range_constexpr(3):
                    hx.lstore(sm + XN_OFF + r_ * GL_STR + q[j] * 16, XR[j], align=16)
            hx.bar()
            for ks in range_constexpr(KW):
                k0 = (w * KW + ks) * 32 + kh
                av = hx.lload(sm + GL_OFF + am * GL_STR + k0 * 2, BF16, 16, align=16)
                bv = hx.lload(sm + XN_OFF + fx.min(l % 16, I32(nr - 1)) * GL_STR + k0 * 2, BF16, 16, align=16)
                accs[mi] = hx.wmma_bf16(av, bv, accs[mi])
            hx.bar()   # (the next group's XN rows overwrite this one's)
        for mi in range_constexpr(MTR):
            if (l < 16) & (l + 16 * mi < TR):
                for i in range_constexpr(EPR_):
                    hx.lstore(sm + ((w * EPR_ + i) * RSTR(TR) + l + 16 * mi) * 4, accs[mi][i])
    PK4 = bool(_tp8p(c) & 1) and SELFN and (KW % 2 == 0) and (EPR_ <= 4) and (TR <= 8)   # (tp8port pk4, TP8 0f7f7effb; build-time bool)
    if fx.const_expr(MTR == 1 and PK4 and not (SELFN and TR > XN_ROWS_MAX)):
        # (pk4) the K loop on 4 independent accumulators over HALF the K steps: the 16 x 16 WMMA tile's A rows 0..3 / 4..7 and B columns 0..7 / 8..15
        # carry the two K halves (lane groups), so block (0, 0) holds K half 0 of rows 0..3 x tokens 0..7 and block (1, 1) K half 1 of the same
        # (rows 4..7 x tokens 8..15 read the same data): lane t < 8 sums its acc[e] + lane t + 8's acc[4 + e]. Class B: the f32 accumulation ORDER differs.
        HKW = KW // 2
        ga = ((l % 16) // 4) % 2                       # A row group: step ks (0) or ks + HKW (1)
        gb = (l % 16) // 8                             # B column group
        am4 = fx.min(l % 4, I32(EPR_ - 1))
        bn8 = fx.min(l % 8, I32(TR - 1))
        accs4 = [fx.Vector.filled(8, 0.0, F32) for _ in range(4)]
        for ks in range_constexpr(HKW):
            k0 = (w * KW + ks) * 32 + kh
            av = hx.lload(sm + GL_OFF + am4 * GL_STR + (k0 + ga * (HKW * 32)) * 2, BF16, 16, align=16)
            bv = hx.lload(sm + XN_OFF + bn8 * GL_STR + (k0 + gb * (HKW * 32)) * 2, BF16, 16, align=16)
            accs4[ks % 4] = hx.wmma_bf16(av, bv, accs4[ks % 4])
        acc4 = [(accs4[0][i] + accs4[1][i] + accs4[2][i] + accs4[3][i]) + (accs4[0][4 + i] + accs4[1][4 + i] + accs4[2][4 + i] + accs4[3][4 + i]).shuffle_xor(8, 32) for i in range(4)]
        if (l < TR):
            for i in range_constexpr(EPR_):
                hx.lstore(sm + ((w * EPR_ + i) * RSTR(TR) + l) * 4, acc4[i])
    if fx.const_expr(MTR == 1 and not PK4 and not (SELFN and TR > XN_ROWS_MAX)):
        acc = fx.Vector.filled(8, 0.0, F32)
        for ks in range_constexpr(KW):
            k0 = (w * KW + ks) * 32 + kh
            av = hx.lload(sm + GL_OFF + am * GL_STR + k0 * 2, BF16, 16, align=16)
            if fx.const_expr(SELFN):
                bv = hx.lload(sm + XN_OFF + bn * GL_STR + k0 * 2, BF16, 16, align=16)
            else:
                bv = hx.gload(c["xn"] + i64(bn * H + k0) * 2, BF16, 16, align=16)
            acc = hx.wmma_bf16(av, bv, acc)
        # lane l < 16: token l, experts 0..7 in acc[0..7]
        if (l < TR):
            for i in range_constexpr(EPR_):
                hx.lstore(sm + ((w * EPR_ + i) * RSTR(TR) + l) * 4, acc[i])
    if fx.const_expr(MTR != 1 and not (SELFN and TR > XN_ROWS_MAX)):
        accs = [fx.Vector.filled(8, 0.0, F32) for _ in range(MTR)]
        for ks in range_constexpr(KW):
            k0 = (w * KW + ks) * 32 + kh
            av = hx.lload(sm + GL_OFF + am * GL_STR + k0 * 2, BF16, 16, align=16)
            for mi in range_constexpr(MTR):
                bnm = fx.min(l % 16 + 16 * mi, I32(TR - 1))
                if fx.const_expr(SELFN):
                    bv = hx.lload(sm + XN_OFF + bnm * GL_STR + k0 * 2, BF16, 16, align=16)
                else:
                    bv = hx.gload(c["xn"] + i64(bnm * H + k0) * 2, BF16, 16, align=16)
                accs[mi] = hx.wmma_bf16(av, bv, accs[mi])
        for mi in range_constexpr(MTR):   # lane l < 16: token l + 16 mi, experts 0..7 in accs[mi][0..7]
            if (l < 16) & (l + 16 * mi < TR):
                for i in range_constexpr(EPR_):
                    hx.lstore(sm + ((w * EPR_ + i) * RSTR(TR) + l + 16 * mi) * 4, accs[mi][i])
    hx.bar()
    for rnd_ in range_constexpr((TR * EPR_ + 255) // 256):   # (c16) TR > 64: TR x EPR_ (row, expert) outputs exceed the 256 threads: one round a 256 (row 64.. had no score words: the top-k CTA polled them to the timeout)
        tt_ = t
        if fx.const_expr(rnd_ > 0):
            tt_ = t + 256 * rnd_
        if tt_ < TR * EPR_:
            r_ = tt_ // EPR_
            e = tt_ % EPR_
            s = F32(0.0)
            for ww in range_constexpr(8):
                s = s + hx.lload(sm + ((ww * EPR_ + e) * RSTR(TR) + r_) * 4, F32)
            if fx.const_expr(SELFN):   # (rnf) the row's rstd (the 8 waves' square sums, the same order as before)
                ss = F32(0.0)
                for ww in range_constexpr(8):
                    ss = ss + hx.lload(sm + rs_off(TR) + (ww * RSTR(TR) + r_) * 4, F32)
                s = s * rsq(ss * F32(1.0 / H) + F32(c["norm_eps"]))
            sc = _score(bf(s).to(F32))
            if e0 + e < NE_:   # (the draft's 128 experts: 2 a CTA, the CTAs past them none)
                hx.put(c["scores"] + i64(r_ * NE_ + e0 + e) * 8, sc.bitcast(I32), c["tag"])
    if fx.const_expr("rflag" in c):   # (RFLAG) the CTA's scores landed -> its one LL flag (the top-k polls the 96 flags)
        if fx.const_expr(TR * EPR_ > 32):
            hx.wait_storecnt0()
            hx.bar()
        if w == 0:   # (the puts above: wave 0's lanes)
            hx.wait_storecnt0()
            if l == 0:
                hx.put(c["rflag"] + i64(b - RCTA0) * 8, I32(0), c["tag"])


def router_v3_ok(TR, ne=NE):
    """router_v3 serves the SELFN steps past XN_ROWS_MAX rows (the c16 wide path), where its tasks fit the router CTAs (MTR x ceil(NE / EGN) <= NRC)."""
    mtr = (TR + 15) // 16
    egn = 16 if mtr * (-(-ne // 16)) <= NRC else 32
    return TR > XN_ROWS_MAX and mtr * (-(-ne // egn)) <= NRC


@ASTRewriter.transform
def _rv3_sumsq(c, mi, TR, q, RSS, w, l, v3):
    """router_v3's prologue as it was: the group's 16 rows' square sums, a row at a time (its 3 loads, then their sums)."""
    for r_ in range_constexpr(16):   # (the rows of the group; rows past TR repeat the last: their sums / outputs are not used)
        rowi = fx.min(16 * mi + r_, I32(TR - 1))
        XR = [hx.gload(c["x1g"] + i64(rowi * H + q[j] * 8) * 2, BF16, 8, align=16) for j in range(3)]
        s = F32(0.0)
        for j in range_constexpr(3):
            sj = F32(0.0)
            for e in range_constexpr(8):
                xf = XR[j][e].to(F32)
                sj = sj + xf * xf
            if fx.const_expr(j == 2):
                sj = v3.select(sj, F32(0.0))
            s = s + sj
        for o in range_constexpr(5):
            s = s + s.shuffle_xor(16 >> o, 32)
        if l == 0:
            hx.lstore(RSS + (w * 16 + r_) * 4, s)


RPF_D = 4   # (router-union rpf) rows of x1 loads in flight ahead of the row being summed


def _rpf_fence():
    """(rpf) an empty side-effecting inline asm: the machine scheduler moves no memory op across it (gfx950 12-08: sched_barrier(0)
    did not stop the VGPR-pressure sink of early loads back to their use, and added DPP-hazard nops). Emits no instruction."""
    llvm.inline_asm(None, [], "", "", has_side_effects=True)


@ASTRewriter.transform
def _rv3_sumsq_pf(c, mi, TR, q, RSS, w, l, v3):
    """(router-union rpf) _rv3_sumsq with the row loads RPF_D rows ahead (ATT sta_att72 TR72: the prologue was ~48 %% of router_v3's
    time -- 16 serial load round trips, one a row). The same rows, the same per-row arithmetic in the same order (lane chunk sums,
    the j == 2 select, the xor butterfly, one LDS word a (wave, row)): bit-identical square sums."""
    def ld(r_):
        rowi = fx.min(16 * mi + r_, I32(TR - 1))
        return [hx.gload(c["x1g"] + i64(rowi * H + q[j] * 8) * 2, BF16, 8, align=16) for j in range(3)]
    fl = [ld(r_) for r_ in range(RPF_D)]
    _rpf_fence()
    for r_ in range_constexpr(16):
        XR = fl[0]
        fl = fl[1:] + ([ld(r_ + RPF_D)] if r_ + RPF_D < 16 else [])
        _rpf_fence()   # pin row r_ + RPF_D's loads before row r_'s math (the scheduler must not sink them back to their use)
        s = F32(0.0)
        for j in range_constexpr(3):
            sj = F32(0.0)
            for e in range_constexpr(8):
                xf = XR[j][e].to(F32)
                sj = sj + xf * xf
            if fx.const_expr(j == 2):
                sj = v3.select(sj, F32(0.0))
            s = s + sj
        for o in range_constexpr(5):
            s = s + s.shuffle_xor(16 >> o, 32)
        if l == 0:
            hx.lstore(RSS + (w * 16 + r_) * 4, s)


@ASTRewriter.transform
def router_v3(c, TR):
    """(cN, wide steps TR > XN_ROWS_MAX) router_v2's work spread over CTAs by (16-row group, expert group) instead of one CTA looping the
    row groups: task j = b - RCTA0 of the NRC router CTAs = (mi = j // NEG, eg = j % NEG): rows 16 mi .. + 15 and experts EGN eg .. + EGN - 1
    (EGN 16: the whole WMMA M tile used, was 4 real experts of 16; EGN 32 = two M tiles when 24 x MTR tasks would not fit the 96 CTAs, TR > 64). One CTA
    = one group's latency (~10 us) whatever TR (router_v2: MTR groups in series, 31 / 42 / 53 us at TR 48 / 60 / 72).
    BIT-IDENTICAL to router_v2: every (row, expert) output is the same chain -- wave w's K segment [640 w, 640 w + 640) as 20 bf16 WMMA 16x16x32 steps in
    order (A = the (folded) gate rows, B = the raw x1 rows, f32 accumulate), the 8 wave partials summed in wave order from 0.0, times the rstd
    (the 8 per-wave square sums, same lane chunks / butterfly, summed in wave order), one bf16 rounding, the same score; element results of a WMMA do not
    depend on the other rows / experts of the tile. The operands come straight from global (no LDS staging: the gate rows of the CTA's experts and the
    16 rows' x1 would not fit both whole), 5 K steps in flight a group, the next group's loads issued before this group's WMMAs.
    c: as router_v2 (x1g, gate [NE][H] folded, scores, tag, pflag / ptag, rflag optional)."""
    t, b, w, l, sm = c["t"], c["b"], c["w"], c["l"], c["sm"]
    NE_ = c.get("ne", NE)
    MTR = (TR + 15) // 16
    EGN = 16 if MTR * (-(-NE_ // 16)) <= NRC else 32
    NEG = -(-NE_ // EGN)
    NMT = EGN // 16
    assert MTR * NEG <= NRC, (TR, MTR, NEG)
    jr = b - RCTA0
    eg = jr % NEG
    mi = jr // NEG
    live = mi < MTR
    ex0 = eg * EGN
    SCR = sm + GL_OFF                       # LDS [wave 8][EGN][16 rows] f32 partials, then the per-(wave, row) square sums
    RSS = SCR + 8 * EGN * 16 * 4
    q = [t, t + 256, fx.min(t + 512, I32(NCHUNK - 1))]
    ipf(16, nl=31)
    if live:
        RTRS = "rtrs" in c   # (cN-stk10-rtr) rstd from the owners' part2 [25] partials; the first gate group before the flag wait
        kh = (l // 16) * 16
        brow = fx.min(16 * mi + l % 16, I32(TR - 1))
        arow = [fx.min(ex0 + 16 * mt + l % 16, I32(NE_ - 1)) for mt in range(NMT)]
        accs = [fx.Vector.filled(8, 0.0, F32) for _ in range(NMT)]
        NGP = 5                                # K steps in flight a group
        assert KW % NGP == 0

        def ld_a(g):   # the gate rows' (A) operands of group g: independent of x1
            ops = []
            for s_ in range_constexpr(NGP):
                k0 = (w * KW + g * NGP + s_) * 32 + kh
                ops.append([hx.gload(c["gate"] + i64(arow[mt] * H + k0) * 2, BF16, 16, align=16) for mt in range(NMT)])
            return ops

        def ld_b(g):   # the x1 rows' (B) operands of group g
            return [hx.gload(c["x1g"] + i64(brow * H + (w * KW + g * NGP + s_) * 32 + kh) * 2, BF16, 16, align=16) for s_ in range(NGP)]

        def ld_group(g):
            avs_g = ld_a(g)
            bvs_g = ld_b(g)
            return [(avs_g[s_], bvs_g[s_]) for s_ in range(NGP)]
        if fx.const_expr(RTRS):
            assert "pflag" in c, "rtrs needs the owners' flag form"
            av0 = ld_a(0)   # (rtrs) group 0's gate loads under the flag wait below (they do not depend on x1)
        if fx.const_expr("pflag" in c):   # (ffnf P1) each lane waits for its own 3 owners' flags (the square-sum chunks)
            hx.bar()
            if fx.const_expr(not RTRS):
                wait_own3(c["pflag"], q[0] // 4, q[1] // 4, q[2] // 4, c["ptag"])
            hx.wait_flags(c["pflag"] + i64(20 * w) * 8, 20, c["ptag"], 0, l, 13, backoff=True)   # (this wave's K segment: owners 20 w .. 20 w + 19, columns 640 w ..)
        else:
            if t == 0:
                hx.wait_count(c["postcnt"], 160, 11)
            hx.bar()
        if fx.const_expr(RTRS):
            # (rtrs) the 8 waves' segments together are all 160 owners: past this barrier every owner's pflag was seen. An owner stores its
            # part2 [25] (stx_dev, agent scope) before its wait_storecnt0 + CTA barrier + pflag put (ffn_post_owner's tail; the helper
            # waves' passes: their drain + tag before the main waves' drain), so the partials are complete; loaded at agent scope (no WGP$ line).
            hx.bar()
            pvr = []
            for rr_ in range_constexpr(2):   # wave w: rows w and w + 8 of the group (rows past TR repeat the last, as the GEMM's B rows)
                wrow = fx.min(16 * mi + w + 8 * rr_, I32(TR - 1))
                pvr.append([hx.gload(c["part2"] + i64(((l + 32 * k) * MRW(TR) + wrow) * 32 + 25) * 4, F32, scope="agent") for k in range(NOWN // 32)])
            cur = [(av0[s_], bv_) for s_, bv_ in enumerate(ld_b(0))]
        else:
            v3 = t + 512 < NCHUNK
            if fx.const_expr("rpf" in c):   # (router-union rpf: the lflags switch RPFSW; both prologues in the ELF)
                if c["rpfon"]:
                    _rv3_sumsq_pf(c, mi, TR, q, RSS, w, l, v3)
                else:
                    _rv3_sumsq(c, mi, TR, q, RSS, w, l, v3)
            if fx.const_expr("rpf" not in c):
                _rv3_sumsq(c, mi, TR, q, RSS, w, l, v3)
            cur = ld_group(0)
        for g in range_constexpr(KW // NGP):
            nxt = ld_group(g + 1) if g + 1 < KW // NGP else None
            for s_ in range_constexpr(NGP):
                avs, bv = cur[s_]
                for mt in range_constexpr(NMT):
                    accs[mt] = hx.wmma_bf16(avs[mt], bv, accs[mt])
            cur = nxt
        if fx.const_expr(RTRS):   # (rtrs) the rows' rstd as x8_self derives it: the 160 partials summed in owner order (5 a lane, then the xor butterfly), rsq(s / H + eps)
            for rr_ in range_constexpr(2):
                sq = F32(0.0)
                for k in range_constexpr(NOWN // 32):
                    sq = sq + pvr[rr_][k]
                for o in range_constexpr(5):
                    sq = sq + sq.shuffle_xor(16 >> o, 32)
                if l == 0:
                    hx.lstore(RSS + (w + 8 * rr_) * 4, rsq(sq * F32(1.0 / H) + F32(c["norm_eps"])))
        for mt in range_constexpr(NMT):   # lanes < 16: experts 0..7 of the tile for row l, lanes >= 16: experts 8..15 for row l - 16
            for i in range_constexpr(8):
                hx.lstore(SCR + (((w * EGN + 16 * mt + (l // 16) * 8 + i) * 16) + l % 16) * 4, accs[mt][i])
        hx.bar()
        for rnd_ in range_constexpr(EGN // 16):   # 16 rows x EGN experts outputs, 256 threads a round
            tt_ = t + 256 * rnd_
            r_ = tt_ // EGN
            e = tt_ % EGN
            s = F32(0.0)
            for ww in range_constexpr(8):
                s = s + hx.lload(SCR + (((ww * EGN + e) * 16) + r_) * 4, F32)
            if fx.const_expr(RTRS):
                s = s * hx.lload(RSS + r_ * 4, F32)   # (rtrs) the row's rstd, stored above
            else:
                ss = F32(0.0)
                for ww in range_constexpr(8):
                    ss = ss + hx.lload(RSS + (ww * 16 + r_) * 4, F32)
                s = s * rsq(ss * F32(1.0 / H) + F32(c["norm_eps"]))
            sc = _score(bf(s).to(F32))
            if (16 * mi + r_ < TR) & (ex0 + e < NE_):
                hx.put(c["scores"] + i64((16 * mi + r_) * NE_ + ex0 + e) * 8, sc.bitcast(I32), c["tag"])
    if fx.const_expr("rflag" in c):   # (RFLAG) the CTA's scores landed -> its one LL flag (idle CTAs flag too: the top-k polls all NRC)
        hx.wait_storecnt0()
        hx.bar()
        if w == 0:
            hx.wait_storecnt0()
            if l == 0:
                hx.put(c["rflag"] + i64(b - RCTA0) * 8, I32(0), c["tag"])


# ---- (router-union e) router_v3's GEMM spread over more CTAs: tasks (row group mi, 32-expert group eg, K half kp)
RKS_EGN = 32                  # experts a task (two 16-expert WMMA M tiles): wave w runs tile w % 2 of K segment 4 kp + w // 2
RKS_NEG = NE // RKS_EGN       # 12 expert groups
RKS_EXCL_TK = 12              # top-k CTAs TKCTA .. TKCTA + 11 (PASSES(96)): no router task (their top-k must not wait their mix)
RKS_UNIT = 512 * 32           # bytes a task pair's K-half-1 partials take in the rks buffer: 512 outputs x 2 b128 units {d, tag, d, tag}
RKS_PAIRS = 6 * RKS_NEG       # the widest step's task pairs (TR96: 6 row groups); past their units: one 64-byte ready-flag slot a pair
RKS_BYTES = RKS_PAIRS * (RKS_UNIT + 64)   # (buffers.py allocates this)
RKS_HINT_TICKS = 2000000      # the ready flag's wait: a hint (20 ms at 100 MHz, as moe.RFLAG_HINT_TICKS), then the words' tag wait


def rks_tasks(TR):
    """(plain python) the spread router's task count: MTR x 12 expert groups x 2 K halves (TR 66: 120, TR 96: 144)."""
    return ((TR + 15) // 16) * RKS_NEG * 2


def rks_ctas():
    """(plain python) the CTAs that take a spread router task, in task order: the 96 router CTAs, then the owners past the
    x8 publishers (b % 40 == 0), the top-k CTAs and the shared CTAs (144 ..): 96 + 128 = 224 slots."""
    own = [b for b in range(144) if b % 40 != 0 and not (TKCTA <= b < TKCTA + RKS_EXCL_TK)]
    return list(range(RCTA0, RCTA0 + NRC)) + own


def rks_ok(TR):
    """The spread router serves the router_v3 widths whose tasks fit the slots."""
    return router_v3_ok(TR) and rks_tasks(TR) <= len(rks_ctas())


def _rks_slot(b):
    """(traced, CTA-uniform) CTA b's task slot in rks_ctas() order, -1 when it takes none."""
    ex = (b > I32(0)).select(I32(1), I32(0)) + (b > I32(40)).select(I32(1), I32(0)) + (b > I32(80)).select(I32(1), I32(0)) \
        + (b > I32(120)).select(I32(1), I32(0))
    tk = fx.min(fx.max(b - I32(TKCTA), I32(0)), I32(RKS_EXCL_TK))
    own_ok = (b < I32(144)) & ((b % I32(40)) != I32(0)) & ((b < I32(TKCTA)) | (b >= I32(TKCTA + RKS_EXCL_TK)))
    j_own = I32(NRC) + b - ex - tk
    return (b >= I32(RCTA0)).select(b - I32(RCTA0), own_ok.select(j_own, I32(-1)))


assert [j for j in range(len(rks_ctas()))] == list(range(len(rks_ctas())))
for _j, _b in enumerate(rks_ctas()):   # (the traced slot formula, checked here in plain python)
    _ex = (_b > 0) + (_b > 40) + (_b > 80) + (_b > 120)
    _tk = min(max(_b - TKCTA, 0), RKS_EXCL_TK)
    assert (_b - RCTA0 if _b >= RCTA0 else NRC + _b - _ex - _tk) == _j, (_b, _j)


@ASTRewriter.transform
def router_v3s(c, TR):
    """(router-union e, width gate wg_rks) router_v3's GEMM over up to 224 CTAs: task j (rks_ctas order) = pair j // 2 = (mi, eg)
    (rows 16 mi .., experts 32 eg ..) and K half kp = j % 2; wave w runs ONE 20-step WMMA chain: M tile w % 2 of K segment
    sg = 4 kp + w // 2 (the chain of router_v3's wave sg for that tile, step for step: the same operands, order and f32
    accumulator). The K-half-1 CTA publishes its 4 segments' partials (each output's 4 floats as two b128 SCOPE_SYS
    units {d, tag, d, tag}); the K-half-0 CTA computes the rows' square sums as router_v3 does (same lane chunks, butterfly,
    wave order), takes the remote partials (8-byte tagged peeks, re-polled together, bounded) and sums the 8 segments in
    segment order from 0.0, times the rstd, one bf16 rounding, the score, the put -- BIT-IDENTICAL to router_v3 / router_v2
    (every (row, expert) output is the same chain and the same sums: a WMMA element does not depend on the tile's other rows /
    experts). The gate's first K group is issued before the owner-flag waits (the gate does not depend on x1). An owner CTA's
    task runs after its own post (and before its mix_owner_g: the mix is off the critical path); the WGP$ is dropped after the
    waits (x1 is rewritten every layer at the same addresses and an owner CTA may hold an older line).
    c: t b w l sm gate x1g scores tag pflag ptag norm_eps rks (the K-half partials buffer, RKS_UNIT a pair)."""
    t, b, w, l, sm = c["t"], c["b"], c["w"], c["l"], c["sm"]
    assert c.get("ne", NE) == NE and "pflag" in c and rks_ok(TR), TR
    MTR = (TR + 15) // 16
    EGN = RKS_EGN
    j = _rks_slot(b)
    kp = j % 2
    pr = j // 2
    live = (j >= I32(0)) & (pr < I32(MTR * RKS_NEG))
    mi = pr // RKS_NEG
    eg = pr % RKS_NEG
    ex0 = eg * EGN
    mt = w % 2
    sl = w // 2
    sg = kp * 4 + sl
    SCR = sm + GL_OFF                       # LDS [4 local segments][EGN][16 rows] f32 partials (8 KB), then the per-(wave, row) square sums
    RSS = SCR + 4 * EGN * 16 * 4
    q = [t, t + 256, fx.min(t + 512, I32(NCHUNK - 1))]
    if live:
        kh = (l // 16) * 16
        brow = fx.min(16 * mi + l % 16, I32(TR - 1))
        arow = fx.min(ex0 + 16 * mt + l % 16, I32(NE - 1))
        NGP = 5
        assert KW % NGP == 0
        a0 = [hx.gload(c["gate"] + i64(arow * H + (sg * KW + s_) * 32 + kh) * 2, BF16, 16, align=16) for s_ in range(NGP)]   # (no x1 dependence: before the waits)
        hx.bar()   # (an owner CTA: its post's LDS reads done before this task's LDS writes)
        hx.wait_flags(c["pflag"] + i64(20 * sg) * 8, 20, c["ptag"], 0, l, 13, backoff=True)   # (this wave's K segment: owners 20 sg ..)
        if kp == 0:   # (the square sums read every column: each lane's own 3 owners)
            wait_own3(c["pflag"], q[0] // 4, q[1] // 4, q[2] // 4, c["ptag"])
        hx.bar()
        if t < 32:
            hx.acquire_se()
        hx.bar()

        def ld_b(g):
            return [hx.gload(c["x1g"] + i64(brow * H + (sg * KW + g * NGP + s_) * 32 + kh) * 2, BF16, 16, align=16) for s_ in range(NGP)]

        def ld_a(g):
            return [hx.gload(c["gate"] + i64(arow * H + (sg * KW + g * NGP + s_) * 32 + kh) * 2, BF16, 16, align=16) for s_ in range(NGP)]
        acc = fx.Vector.filled(8, 0.0, F32)
        ca, cb = a0, ld_b(0)
        for g in range_constexpr(KW // NGP):
            if fx.const_expr(g + 1 < KW // NGP):
                na, nb = ld_a(g + 1), ld_b(g + 1)
            for s_ in range_constexpr(NGP):
                acc = hx.wmma_bf16(ca[s_], cb[s_], acc)
            if fx.const_expr(g + 1 < KW // NGP):
                ca, cb = na, nb
        for i in range_constexpr(8):   # lanes < 16: experts 0..7 of the tile for row l, lanes >= 16: experts 8..15 for row l - 16 (router_v3's slots, local segment sl)
            hx.lstore(SCR + (((sl * EGN + 16 * mt + (l // 16) * 8 + i) * 16) + l % 16) * 4, acc[i])
        if kp == 0:
            v3 = t + 512 < NCHUNK
            for r_ in range_constexpr(16):   # router_v3's square sums, unchanged
                rowi = fx.min(16 * mi + r_, I32(TR - 1))
                XR = [hx.gload(c["x1g"] + i64(rowi * H + q[j_] * 8) * 2, BF16, 8, align=16) for j_ in range(3)]
                s = F32(0.0)
                for j_ in range_constexpr(3):
                    sj = F32(0.0)
                    for e in range_constexpr(8):
                        xf = XR[j_][e].to(F32)
                        sj = sj + xf * xf
                    if fx.const_expr(j_ == 2):
                        sj = v3.select(sj, F32(0.0))
                    s = s + sj
                for o in range_constexpr(5):
                    s = s + s.shuffle_xor(16 >> o, 32)
                if l == 0:
                    hx.lstore(RSS + (w * 16 + r_) * 4, s)
        hx.bar()
        ub = c["rks"] + i64(pr) * RKS_UNIT
        fla = c["rks"] + i64(RKS_PAIRS * RKS_UNIT) + i64(pr) * 64   # the pair's ready flag (one LL word, 64 B apart)
        if kp == 1:   # publish: output tt = (row r_, expert e) -> its 4 segment partials as two {d, tag, d, tag} units, then ONE ready flag
            for rnd_ in range_constexpr(EGN // 16):
                tt_ = t + 256 * rnd_
                r_ = tt_ // EGN
                e = tt_ % EGN
                pv = [hx.lload(SCR + (((s4 * EGN + e) * 16) + r_) * 4, F32).bitcast(I32) for s4 in range(4)]
                hx.put2_b128(ub + i64(tt_) * 32, pv[0], pv[1], c["tag"])
                hx.put2_b128(ub + i64(tt_) * 32 + i64(16), pv[2], pv[3], c["tag"])
            hx.wait_storecnt0()   # (every wave's partial units acknowledged before the flag: the rflag order)
            hx.bar()
            if w == 0:
                hx.wait_storecnt0()
                if l == 0:
                    hx.put(fla, I32(0), c["tag"])
        else:
            # ONE lane polls the pair's ready flag (wave 0 lane 0; no CTA x 256-lane polling) -- a HINT only, as rfhint: bounded by
            # RKS_HINT_TICKS (20 ms), past it counted (hint_miss) and NOT a failure; the other waves wait at the LDS barrier. Then every
            # thread reads its partial words once; their own tags are the proof (a bounded tag wait, the failure path at SITE_RKS)
            if w == 0:
                if l == 0:
                    ft0 = hx.clock()
                    fst = I32(0)
                    fg = hx.peek(fla)
                    while (fg[1] != c["tag"]) & (hx.clock() - ft0 < fx.Int64(RKS_HINT_TICKS)) & (fst == I32(0)):
                        hx.s_sleep(1)
                        fst = hx._stop_due(fst, ft0, hx.SITE_RKS)
                        fg = hx.peek(fla)
                    hx.hint_miss((fg[1] != c["tag"]) & (fst == I32(0)))
            hx.bar_lds()
            NRD = EGN // 16
            ads = [ub + i64(t + 256 * rnd_) * 32 + i64(8 * k_) for rnd_ in range(NRD) for k_ in range(4)]
            pg = [hx.peek(a_) for a_ in ads]
            bad = I32(0)
            for k_ in range_constexpr(4 * NRD):
                bad = bad | (pg[k_][1] != c["tag"]).select(I32(1), I32(0))
            st_ = I32(0)   # (cN stopcold)
            if hx.unlikely(bad != 0):   # (cold: after a seen flag the units are acknowledged; after a missed hint the words' own tag wait)
                t1 = I64(0)
                while (bad != 0) & (t1 < I64(hx.poll_bound())) & (st_ == I32(0)):
                    t1 = t1 + I64(1)
                    hx.s_sleep(4)
                    st_ = hx.stop_cold64(st_, t1, hx.SITE_RKS)
                    pg = [hx.peek(a_) for a_ in ads]
                    bad = I32(0)
                    for k_ in range_constexpr(4 * NRD):
                        bad = bad | (pg[k_][1] != c["tag"]).select(I32(1), I32(0))
            hx.poll_fail_w((bad != 0) & (st_ == I32(0)), hx.SITE_RKS)
            for rnd_ in range_constexpr(NRD):
                tt_ = t + 256 * rnd_
                r_ = tt_ // EGN
                e = tt_ % EGN
                s = F32(0.0)
                for s4 in range_constexpr(4):   # segments 0..3 (this CTA), then 4..7 (the K-half-1 CTA): router_v3's wave order
                    s = s + hx.lload(SCR + (((s4 * EGN + e) * 16) + r_) * 4, F32)
                for s4 in range_constexpr(4):
                    s = s + pg[rnd_ * 4 + s4][0].bitcast(F32)
                ss = F32(0.0)
                for ww in range_constexpr(8):
                    ss = ss + hx.lload(RSS + (ww * 16 + r_) * 4, F32)
                s = s * rsq(ss * F32(1.0 / H) + F32(c["norm_eps"]))
                sc = _score(bf(s).to(F32))
                if (16 * mi + r_ < TR) & (ex0 + e < NE):
                    hx.put(c["scores"] + i64((16 * mi + r_) * NE + ex0 + e) * 8, sc.bitcast(I32), c["tag"])


@ASTRewriter.transform
def scores_batch(base, tag, NI=NI):
    """The NI LL words base + 256 i (lane's experts l + 32 i): all issued at once, re-polled together until every tag
    matches (bounded); returns the payloads."""
    t0 = I64(0)
    pg = [hx.peek(base + i64(256 * i)) for i in range(NI)]
    bad = I32(0)
    for i in range_constexpr(NI):
        bad = bad | (pg[i][1] != tag).select(I32(1), I32(0))
    st_ = I32(0)   # (cN stopcold)
    while (bad != 0) & (t0 < I64(hx.poll_bound())) & (st_ == I32(0)):
        t0 = t0 + I64(1)
        hx.s_sleep(1)
        st_ = hx.stop_cold64(st_, t0, hx.SITE_SCORES)
        pg = [hx.peek(base + i64(256 * i)) for i in range(NI)]
        bad = I32(0)
        for i in range_constexpr(NI):
            bad = bad | (pg[i][1] != tag).select(I32(1), I32(0))
    hx.poll_fail_w((bad != 0) & (st_ == I32(0)), hx.SITE_SCORES)
    return [pg[i][0] for i in range(NI)]



def _k64(hi, lo):
    """(hi, lo) i32 pair as one i64 (hi signed, lo >= 0): the signed i64 order is the pair's lexicographic order."""
    return (I64(hi) << I64(32)) | (I64(lo) & I64(0xFFFFFFFF))


def _gt64(b, a):
    """(hi, lo) key b > key a (hi signed, lo >= 0): one 64-bit compare; the selects stay on the 32-bit halves."""
    return _k64(b[0], b[1]) > _k64(a[0], a[1])


def _sort_desc64(keys):
    """_sort_desc on (hi, lo, score) triples whose (hi, lo) keys are unique: one v_cmp_*_i64 a comparator (no tie
    compare, no SALU mask ops between the VALU compare and the selects)."""
    k = list(keys)
    for i, j in _oem_pairs(len(k)):
        a, b = k[i], k[j]
        gt = _gt64(b, a)
        k[i] = tuple(gt.select(b[q], a[q]) for q in range(3))
        k[j] = tuple(gt.select(a[q], b[q]) for q in range(3))
    return k


def _wmax64(v):
    """the (hi, lo, score) triple of the wave's largest (hi, lo) key (keys unique), in every lane: the xor butterfly of
    _wmax on the key's halves and the payload (DPP row_xmask 8 / 4 / 2 / 1, one permlanex16 for 16)."""
    for o in (8, 4, 2, 1, 16):
        hi, lo, sb = v[0], v[1], v[2].bitcast(I32)
        if o < 16:
            ov = (xdpp(hi, o), xdpp(lo, o), xdpp(sb, o).bitcast(F32))
        else:
            ov = (shx(hi, 16), shx(lo, 16), shx(sb, 16).bitcast(F32))
        gt = _gt64(ov, v)
        v = tuple(gt.select(ov[q], v[q]) for q in range(3))
    return v


@ASTRewriter.transform
def topk_v3(c, TR, pid_off, wts_off, write_ids):
    """topk_v2 with the same picks, weights and LDS outputs (bit for bit), a shorter dependent chain (r2ug: the top-k
    2.2 -> 1.3 us): the (key, reversed id) pair compared as one unique i64 (one v_cmp_*_i64 a comparator, the selects
    on the 32-bit halves: v_max_i64 / v_min_i64 selects made it 3.2 us), each pick's key AND raw score reduced over the
    wave together (every lane gets both: no tie ballot / readlane / branch, no LDS round trip for the weights), the
    lane's list shortened as the rounds go (round r needs only TOPK - r entries), ids and weights stored once at the
    end; with c["ucnt"] each pick also counted into the union's lists (moe.union_count). c["bias"]: the bias loads,
    issued by the caller before its wait."""
    w, l, sm = c["w"], c["l"], c["sm"]
    NE_ = c.get("ne", NE)
    NI_ = NE_ // 32
    TOPK_ = c.get("ktop", TOPK)
    tkp = c.get("tk_pass", None)   # (one pass on this CTA: the top-k passes run on PASSES(TR) CTAs)
    for p_ in range_constexpr(0 if tkp is None else tkp, PASSES(TR) if tkp is None else tkp + 1):   # (c2) row = w + 8 p_: the second pass (TR > 8) on waves w < TR - 8; one pass: as c1 (tk_pass: that pass only)
        row = rowoff(w, p_)
        if row < TR:
            bias = c["bias"] if "bias" in c else [hx.gload(c["gbias"] + i64(l + 32 * i) * 4, F32) for i in range(NI_)]
            ipf(16, nl=31)   # (the top-k and the union after it)
            sw = scores_batch(c["scores"] + i64(row * NE_ + l) * 8, c["tag"], NI_)
            ks = []
            for i in range_constexpr(NI_):
                sc = sw[i].bitcast(F32)
                u = (sc + bias[i]).bitcast(I32)
                ks.append((((u >> 31) != 0).select(u ^ I32(0x7FFFFFFF), u), I32(NE_ - 1) - (l + 32 * i), sc))
            lst = _sort_desc64(ks)[:TOPK_]
            wl = F32(0.0)
            sel = I32(0)
            psc = F32(0.0)
            for r in range_constexpr(TOPK_):
                h0 = lst[0]
                bk = _wmax64(h0)
                win = _k64(h0[0], h0[1]) == _k64(bk[0], bk[1])
                wl = wl + win.select(h0[2], F32(0.0))   # (the lane's own picks in pick order: topk_v2's sum order)
                sel = (l == r).select(I32(NE_ - 1) - bk[1], sel)
                psc = (l == r).select(bk[2], psc)
                n = TOPK_ - r - 1   # entries a lane may still need (TOPK_ <= NI_: 6 of 12, the draft's 3 of 4)
                lst = [tuple(win.select(lst[j + 1][q], lst[j][q]) for q in range(3)) for j in range(n)]
            for o in range_constexpr(5):
                if fx.const_expr(o < 4):
                    wl = wl + xdpp(wl.bitcast(I32), 8 >> o).bitcast(F32)
                else:
                    wl = wl + shx(wl.bitcast(I32), 16).bitcast(F32)
            if l < TOPK_:
                wfin = psc * frcp(fx.max(wl, F32(1e-20))) * F32(1.5)
                if fx.const_expr("tkpub" in c):   # (rtk) the top-k CTA: pick (row, l) -> one 16-byte pair of LL words
                    if fx.const_expr(hx.WIDE_STEP):   # (borrow b128) wide steps: the pair as one b128 SCOPE_SYS store (same 16 B; topk_take's 8-byte peeks unchanged); TR <= 8 keeps put2
                        hx.put2_b128(c["tkpub"] + i64(row * TOPK_ + l) * 16, sel, wfin.bitcast(I32), c["tag"])
                    else:
                        hx.put2(c["tkpub"] + i64(row * TOPK_ + l) * 16, sel, wfin.bitcast(I32), c["tag"])
                hx.lstore(sm + wts_off + (row * TOPK_ + l) * 4, wfin)
                if fx.const_expr(write_ids):
                    hx.lstore(sm + pid_off + (row * TOPK_ + l) * 4, sel)
                if fx.const_expr("ucnt" in c):   # (the union's lists initialized before: moe.union_init)
                    union_count(sm, row * TOPK_ + l, sel)


@ASTRewriter.transform
def topk_take(c, NP, pid_off, wts_off):
    """(rtk) A MoE CTA other than the top-k CTA (TKCTA): wave 0 takes the NP picks (id, weight) that CTA's topk_v3
    published (c: w l sm tkpub tag; pick p = one 16-byte pair of LL words at tkpub + 16 p) into the MoE LDS (pid_off /
    wts_off) and counts each into the union (moe.union_count: the lists initialized, a barrier before) -- every lane's
    peeks issued together and re-polled together (one round trip a poll), as wait_flags. The same ids / weights / counts
    as its own topk_v3 (bit for bit), without its 96 score flags, 12 score words a lane and selection."""
    w, l, sm = c["w"], c["l"], c["sm"]
    if fx.const_expr("tk8" in c):   # (router-union c, width gate wg_tk8) every wave takes its share: pick p = l + 32 (w + 8 k)
        _topk_take8(c, NP, pid_off, wts_off)
    if fx.const_expr("tk8" not in c):
        _topk_take0(c, NP, pid_off, wts_off)


@ASTRewriter.transform
def _topk_take0(c, NP, pid_off, wts_off):
    """topk_take's wave-0 take (the code as it was)."""
    tk_ = hx.hang_tag(c["tag"], hx.SITE_TOPK_TAKE)   # (cN hangsite, diagnostic)
    w, l, sm = c["w"], c["l"], c["sm"]
    if w == 0:
        K = (NP + 31) // 32
        ad = [c["tkpub"] + i64(fx.min(l + 32 * k, I32(NP - 1))) * 16 for k in range(K)]
        ipf(16, nl=31)   # (the union and the UG after it)
        t0 = I64(0)
        if fx.const_expr("tkc" in c):   # (cN C1 tklane) lane 0 waits the copy's arrival counter; the words below are then read once (the poll: a fallback)
            tkc_wait(c)
        pg = [hx.peek(ad[k]) for k in range(K)] + [hx.peek(ad[k] + i64(8)) for k in range(K)]
        bad = I32(0)
        for k in range_constexpr(2 * K):
            bad = bad | (pg[k][1] != tk_).select(I32(1), I32(0))
        st_ = I32(0)   # (cN stopcold)
        while (bad != 0) & (t0 < I64(hx.poll_bound())) & (st_ == I32(0)):
            t0 = t0 + I64(1)
            hx.s_sleep(1)
            st_ = hx.stop_cold64(st_, t0, hx.SITE_TOPK_TAKE)
            pg = [hx.peek(ad[k]) for k in range(K)] + [hx.peek(ad[k] + i64(8)) for k in range(K)]
            bad = I32(0)
            for k in range_constexpr(2 * K):
                bad = bad | (pg[k][1] != tk_).select(I32(1), I32(0))
        hx.poll_fail_w((bad != 0) & (st_ == I32(0)), hx.SITE_TOPK_TAKE)
        for k in range_constexpr(K):
            p = l + 32 * k
            if p < NP:
                hx.lstore(sm + pid_off + p * 4, pg[k][0])
                hx.lstore(sm + wts_off + p * 4, pg[K + k][0])
                union_count(sm, p, pg[k][0])




@ASTRewriter.transform
def _topk_take8(c, NP, pid_off, wts_off):
    """(router-union c, wg_tk8) topk_take with the union count over the CTA's 8 waves: wave 0 polls the NP published picks exactly as
    the wave-0 take does (the same peeks, bound and site: no more polling lanes than today) and stores ids / weights to O_PID / O_WTS;
    after a CTA barrier wave w's lane l counts picks p = l + 32 (w + 8 k) into the union (union_count: LDS atomics), reading the ids
    from LDS (TR96: 3 counts a lane, was 18 serial on wave 0). Same values: O_CNT is order-free and the arrival-ordered list slots
    (O_LST) are not read on the union-direct path (uni_pick ranks by pick order from O_PID ballots); the caller's barrier before the
    UG orders every wave's counts before uni_masks reads them."""
    tk_ = hx.hang_tag(c["tag"], hx.SITE_TOPK_TAKE)   # (cN hangsite, diagnostic: as _topk_take0)
    w, l, sm = c["w"], c["l"], c["sm"]
    if w == 0:
        K = (NP + 31) // 32
        ad = [c["tkpub"] + i64(fx.min(l + 32 * k, I32(NP - 1))) * 16 for k in range(K)]
        t0 = I64(0)
        if fx.const_expr("tkc" in c):   # (cN C1 tklane, as _topk_take0)
            tkc_wait(c)
        pg = [hx.peek(ad[k]) for k in range(K)] + [hx.peek(ad[k] + i64(8)) for k in range(K)]
        bad = I32(0)
        for k in range_constexpr(2 * K):
            bad = bad | (pg[k][1] != tk_).select(I32(1), I32(0))
        st_ = I32(0)   # (cN stopcold, as _topk_take0)
        while (bad != 0) & (t0 < I64(hx.poll_bound())) & (st_ == I32(0)):
            t0 = t0 + I64(1)
            hx.s_sleep(1)
            st_ = hx.stop_cold64(st_, t0, hx.SITE_TOPK_TAKE)
            pg = [hx.peek(ad[k]) for k in range(K)] + [hx.peek(ad[k] + i64(8)) for k in range(K)]
            bad = I32(0)
            for k in range_constexpr(2 * K):
                bad = bad | (pg[k][1] != tk_).select(I32(1), I32(0))
        hx.poll_fail_w((bad != 0) & (st_ == I32(0)), hx.SITE_TOPK_TAKE)
        for k in range_constexpr(K):
            p = l + 32 * k
            if p < NP:
                hx.lstore(sm + pid_off + p * 4, pg[k][0])
                hx.lstore(sm + wts_off + p * 4, pg[K + k][0])
    hx.bar_lds()   # (wave 0's O_PID stores -> every wave's counts)
    for k in range_constexpr((NP + 255) // 256):
        p = l + 32 * (w + 8 * k)
        if p < NP:
            union_count(sm, p, hx.lload(sm + pid_off + p * 4, I32))


# ==============================================================================================================
# (merged from mhc_v2.py)
# (v2) The FFN mHC as TileRT structures it: the post runs in the TP1 column owners right after their reduction (no
# 16-CTA front chain before the router).
# 
# ffn_post_owner (every CTA b, after its TP1 cols 80 (b // 4) + 20 (b % 4) .. + 19 are reduced into y1):
#   R'' = bf(post y + comb R'), x1 = bf(pre . R'') for its 20 cols x TR rows (the front_A arithmetic, fma order kept), R'' ->
#   Rout (the next attention front reads it from global), x1 -> x1g; per row partials: sum R''^2 (part2 [b][r][24]),
#   sum x1^2 ([25]) and the mix  sum_K fn[o] R'' (fnh + fnl, [o < 24]) over its 80 K entries (4 streams x 20 cols);
#   then counted (cnt).
# ffn_c2 (front CTAs g = 0, b < CL): waits for all CTAS owners, rstd of the full row from the 256 x1 partials, normed =
#   bf(x1 rs nw) of its 320 cols -> xn / x8 / xs (front_C's arithmetic), counted in x8pub.
# sinkhorn2 (CTA 1): the FFN mix of the 8 tokens from the 256 partials -> npre / npost / ncomb (front_E2's Sinkhorn).

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa
# fmt: off


CTAS = 256
NMIX = 24
OC = 32                 # cols an owner (fx-v3: 160 owners x 32 cols, the wo_b / TP slices)
NOWN = 160              # the column owners
RQO = 140000            # LDS: the owner's R'' [TR][4][20] f32 (past the router's LDS: the router CTAs run their mix after it)


def KVO(TR):
    """ffn_post_owner's LDS: the Engram value row (bf16 a thread) past the gate words [TGx(TR) rows][4] f32 at 6144."""
    return 6144 + 16 * TGx(TR)


def BQ(TR):
    """ffn_post_owner's LDS: the bf16 row tile's offset past the R'' tile [TR][4][OC] f32 (c1: 4384; below it the tile
    of 8 rows is 4096 B)."""
    return 4384 if TR <= 8 else TR * 512 + 288


def _demb_col(c, r, cc):
    """(plain: no control flow) the draft entry's block row r, col cc (f32): the anchor token's embedding at block
    position r % W = 0, else the noise row (draft_ctx.stage_block_state's R_h)."""
    aid = hx.gload(c["aid"] + i64(r // c["demb"]) * 4, I32)
    src = ((r % c["demb"]) == 0).select(c["emb"] + i64(aid) * (H * 2), c["noise"])
    return hx.gload(src + i64(cc) * 2, BF16).to(F32)


PQPS_PADW, PQPS_PADW_X8 = 40, 41   # (pqps, layout) ffn_post_owner's jumped-over pad, dwords


def _post_loads(R, pre, post, comb, r, cc):
    """The mHC post's inputs of (row r, col cc) that do not depend on the TP sum: R's 4 streams, pre, post, comb."""
    f = [hx.gload(R + i64((r * 4 + h) * H + cc) * 2, BF16).to(F32) for h in range(4)]
    q = [hx.gload(pre + i64(r * 4 + j) * 4, F32) for j in range(4)]
    pp = [hx.gload(post + i64(r * 4 + j) * 4, F32) for j in range(4)]
    cm = [[hx.gload(comb + i64(r * 16 + h * 4 + j) * 4, F32) for j in range(4)] for h in range(4)]
    return f, q, pp, cm


def post_loads(c, TR):
    """(tpov1) ffn_post_owner's TP-independent loads issued early, every CTA (a non-owner's b clamped to the last owner: its
    loads are in range and unused), so they land while the CTA waits the TP exchange. c: t b R pre post comb."""
    t = c["t"]
    r = fx.min(t // OC, I32(TR - 1))
    cc = fx.min(c["b"], I32(NOWN - 1)) * OC + t % OC
    return _post_loads(c["R"], c["pre"], c["post"], c["comb"], r, cc)


def _ps_trow(c):
    """(band-wide d2 postsplit; plain python) _post_body's row-thread index: c["t"] minus the helper waves' offset c["toff"] (256) when present."""
    if "toff" in c:
        return c["t"] - I32(c["toff"])
    return c["t"]


def PS_TAG(TR):
    """(band-wide d2 postsplit) LDS offset (from the post's sm = lds base + FRONT_LDS_OFF) of the split's 9 tag words: [0] the main waves' 'y2 in LDS'
    tag, [1 + hw] helper wave hw's 'my passes stored' tag. Past the owner's bf16 row tile (RQO + BQ + TR x 4 x OC x 2), 64-aligned."""
    return -(-(RQO + BQ(TR) + TR * 4 * OC * 2) // 64) * 64


@ASTRewriter.transform
def _ps_wait(a, tag):
    """(band-wide d2 postsplit) wait for the LDS tag word at a (bounded rounds, s_sleep, no clock): the helpers' 'y2 ready', the main waves' 'helpers done'."""
    n = I64(0)
    while (hx.lload(a, I32, scope="workgroup") != tag) & (n < I64(hx.park_iters())):
        hx.s_sleep(1)
        n = n + I64(1)


@ASTRewriter.transform
def ps_put(a, tag, l):
    """(band-wide d2 postsplit) this wave's LDS stores (and, by the caller's s_wait_storecnt 0, its global stores) before it: lane 0 posts tag at a."""
    hx.fence_release("workgroup")
    if l == 0:
        hx.lstore(a, tag, scope="workgroup")


def PS_TAGF(TR):
    """(d2b postsplit of the FFN post) LDS offset (from the post's sm) of its own 9 tag words, past d2's (PS_TAG): [0] the main waves' 'y1 in LDS'
    tag, [1 + hw] helper wave hw's 'my passes stored' tag. Separate from d2's words (the attention post at the layer's tail)."""
    return PS_TAG(TR) + 64


def _psf_bar_mark(c):
    """(d2b, plain python, trace time) remember the traced barrier count at the start of a split section (c's own key; no device code)."""
    c["_psfbar"] = hx.bar_count()


def _psf_bar_none(c, who):
    """(d2b, plain python, build-time assertion) no CTA barrier traced since _psf_bar_mark(c): between the 'y1 ready' tag and the 8 done tags
    neither the main waves (their even passes) nor the helpers (their odd passes) may reach a barrier -- the helpers join no MB / cluster
    barrier of part 0 (they are where nb_park was), so one there would wait the other side's tag forever (integrate-hangfix 12-07)."""
    n = hx.bar_count() - c["_psfbar"]
    assert n == 0, ("postsplitf: %d barrier(s) traced inside the %s split section" % (n, who))


@ASTRewriter.transform
def _psf_wait(a, tag, k):
    """(d2b) wait for the LDS tag word at a: bounded (park_iters rounds, s_sleep 1, no clock: a helper wave's loop as nb_park); ran out = a failed
    step (STOP + site SITE_PSF, extra k = the word's index), not a silent release. One lane a word (LDS only: no global poll)."""
    n = I64(0)
    while (hx.lload(a, I32, scope="workgroup") != tag) & (n < I64(hx.park_iters())):
        hx.s_sleep(1)
        n = n + I64(1)
    hx.poll_fail_w(n >= I64(hx.park_iters()), hx.SITE_PSF, k)


@ASTRewriter.transform
def _eng_pub(c, TR, p):
    """(cN fixc3 C3b, YF_ENGFP_MIN) pass p's half of the Engram gate in an Engram layer's attention post, ahead of the passes: _post_body's R' of
    (row 8 p + t // OC, col) -- the same loads and the same fma chain as _post_body's (no draft entry, no postsplit helpers: the main waves'
    t) -- and its Engram part up to the partials: the kv fetch (engram.eng_fetch / the local engkv), the 12 partial sums over the owner's 32
    cols (wave w = row), stored to engp (row 8 p + w: every pass its own rows). No flag, no wait here: ffn_post_owner publishes ONE flag after
    all passes and waits ONCE; _post_body (engfp) then sums the 160 records of its rows."""
    t, b, w, l = c["t"], c["b"], c["w"], c["l"]
    col0 = b * OC
    r = fx.min(rowoff(t // OC, p), I32(TR - 1))
    cc = col0 + t % OC
    if fx.const_expr("xv" in c):
        x = c["xv"]
    elif fx.const_expr("ylds" in c):
        x = hx.lload(c["ylds"] + (r * OC + t % OC) * 2, BF16).to(F32)
    else:
        x = hx.gload(c["y"] + i64(r * H + cc) * 2, BF16).to(F32)
    if fx.const_expr("pld" in c and p == 0):
        f, q, pp, cm = c["pld"]
    else:
        f, q, pp, cm = _post_loads(c["R"], c["pre"], c["post"], c["comb"], r, cc)
    rq = [bf(fma(cm[3][j], f[3], fma(cm[2][j], f[2], fma(cm[1][j], f[1], fma(cm[0][j], f[0], pp[j] * x))))).to(F32) for j in range(4)]
    ekv = c["engkv"] + i64(r * (5 * H) + cc) * 2
    kvv = [hx.gload(ekv + i64(h * H) * 2, BF16).to(F32) for h in range(5)]
    if fx.const_expr("erecv" in c):
        kve = ES.eng_fetch(c, b, r, cc, kvv)
    else:
        kve = kvv
    gw = [hx.gload(c["enggw"] + i64(h * H + cc) * 4, F32) for h in range(4)]
    pr = []
    for j in range_constexpr(4):
        pr += [rq[j] * rq[j], kve[j] * kve[j], rq[j] * gw[j] * kve[j]]
    for o in range_constexpr(5):
        pr = [v + v.shuffle_xor(16 >> o, 32) for v in pr]
    if (rowoff(w, p) < TR) & (l == 0):
        for k in range_constexpr(3):
            hx.stx_dev(c["engp"] + i64((b * MRW(TR) + rowoff(w, p)) * 16 + 4 * k) * 4, fx.Vector.from_elements(pr[4 * k:4 * k + 4], F32))


@ASTRewriter.transform
def _post_body(c, TR, p, pl=None):
    """c: t b w l sm (LDS scratch >= 6 KB), y, R, Rout, x1g, pre, post, comb, fnh, fnl, part2, cnt (or, the draft entry:
    demb (the block width W), aid, emb, noise in place of y / R / pre / post / comb)."""
    t, b, w, l, sm = c["t"], c["b"], c["w"], c["l"], c["sm"]
    tr = _ps_trow(c)   # (band-wide d2 postsplit) the row-thread index: t on the main waves, t - 256 on the helpers (their LDS scratch keeps t: 4096 + t * 8 past the main waves')
    col0 = b * OC
    live = (tr if p == 0 else tr + 256 * p) < TR * OC   # (row 8 p + t // OC < TR; OC = 32: 8 rows a pass)
    r = fx.min(rowoff(tr // OC, p), I32(TR - 1))
    cc = col0 + t % OC
    if fx.const_expr("demb" in c):
        # the draft entry (no layer before it): row r's block state as draft_ctx.stage_block_state defines it -- R_h = the
        # anchor token's embedding row (block position r % W = 0) or the noise row, y = 0, post = 0, comb = I, pre =
        # (1, 0, 0, 0) -- built here, the rest as a layer's attention post (draft stage 0 then runs as its later layers)
        x = F32(0.0)
        f = [_demb_col(c, r, cc)] * 4
        q = [F32(1.0 if j == 0 else 0.0) for j in range(4)]
        pp = [F32(0.0)] * 4
        cm = [[F32(1.0 if h == j else 0.0) for j in range(4)] for h in range(4)]
    else:
        if fx.const_expr("xv" in c):   # (streaming) y2 straight from the polling lane's registers
            x = c["xv"]
        elif fx.const_expr("ylds" in c):   # (seam) y2 from recv_owner's LDS copy (this CTA's 32 cols)
            x = hx.lload(c["ylds"] + (r * OC + t % OC) * 2, BF16).to(F32)
        else:
            x = hx.gload(c["y"] + i64(r * H + cc) * 2, BF16).to(F32)
        if fx.const_expr(pl is not None):   # (cN postpf) this pass's TP-independent loads, issued by the caller during the previous pass
            f, q, pp, cm = pl
        elif fx.const_expr("pld" in c and p == 0):   # (tpov1) issued before the TP poll by post_loads (the same loads)
            f, q, pp, cm = c["pld"]
        else:
            f, q, pp, cm = _post_loads(c["R"], c["pre"], c["post"], c["comb"], r, cc)
    if fx.const_expr("x8a" in c):   # (seam) the next layer's attention norm weight of this col
        anv = hx.gload(c["anw"] + i64(cc) * 2, BF16).to(F32)
    rq = [bf(fma(cm[3][j], f[3], fma(cm[2][j], f[2], fma(cm[1][j], f[1], fma(cm[0][j], f[0], pp[j] * x))))).to(F32) for j in range(4)]
    if fx.const_expr("engkv" in c):
        # (fx-v3) the Engram gate of the layer after (front_A's _engram_gate in the column owners): per (row, branch j)
        # sum R'^2, sum key^2, sum R' gw key over this owner's 32 cols (wave w = row), LL-published; every owner sums the
        # 160 records, gate_j = sigmoid(sign(dot) sqrt(max(|dot|, 1e-6))), R'_j <- bf(R'_j + gate_j value)
        ekv = c["engkv"] + i64(r * (5 * H) + cc) * 2
        kvv = [hx.gload(ekv + i64(h * H) * 2, BF16).to(F32) for h in range(5)]
        if hx.unlikely(c["eng"]):   # (c1 code size: 2 layers of 40, off the hot path)
            if fx.const_expr("erecv" in c):
                # (engtp) the columns of another rank's shard from its pushes (engram.eng_fetch); the value -> LDS
                kve = ES.eng_fetch(c, b, r, cc, kvv)
                hx.lstore(sm + KVO(TR) + t * 2, kve[4].to(BF16))   # (bf16-exact; ends below Y2L)
            else:
                kve = kvv
            if fx.const_expr("engfp" not in c):   # (cN fixc3 C3b) with engfp: the partials were published and waited for in ffn_post_owner's phase 1 (_eng_pub), nothing of this pass's own exchange
                gw = [hx.gload(c["enggw"] + i64(h * H + cc) * 4, F32) for h in range(4)]
                pr = []
                for j in range_constexpr(4):
                    pr += [rq[j] * rq[j], kve[j] * kve[j], rq[j] * gw[j] * kve[j]]
                for o in range_constexpr(5):
                    pr = [v + v.shuffle_xor(16 >> o, 32) for v in pr]
                if (rowoff(w, p) < TR) & (l == 0):
                    for k in range_constexpr(3):
                        hx.stx_dev(c["engp"] + i64((b * MRW(TR) + rowoff(w, p)) * 16 + 4 * k) * 4, fx.Vector.from_elements(pr[4 * k:4 * k + 4], F32))
                hx.wait_storecnt0()
                hx.bar()
                if t == 0:
                    hx.put(c["engflag"] + i64(b if p == 0 else b + NOWN * p) * 8, I32(0), c["engtag"])   # (c2: a flag set a pass: the second pass's readers must not see the first pass's flags)
                hx.wait_flags(c["engflag"] if p == 0 else c["engflag"] + i64(NOWN * 8 * p), NOWN, c["engtag"], w, l, 13)
                hx.bar()
            if rowoff(w, p) < TR:
                tot = [F32(0.0)] * 12
                for kq in range_constexpr(NOWN // 32):
                    src = c["engp"] + i64(((l + 32 * kq) * MRW(TR) + rowoff(w, p)) * 16) * 4
                    got = [hx.gload(src + i64(16 * k), F32, 4) for k in range(3)]
                    tot = [tot[k] + got[k // 4][k % 4] for k in range(12)]
                for o in range_constexpr(5):
                    tot = [v + v.shuffle_xor(16 >> o, 32) for v in tot]
                if l < 4:
                    gsel = F32(0.0)
                    for j in range_constexpr(4):
                        rstd = rsq(tot[3 * j] * F32(1.0 / H) + F32(D.RMS_EPS)) * rsq(tot[3 * j + 1] * F32(1.0 / H) + F32(D.RMS_EPS))
                        dot = tot[3 * j + 2] * rstd * F32(1.0 / (H ** 0.5))
                        mag = fsqrt(fx.max(abs(dot), F32(1e-6)))
                        sg = (dot < F32(0.0)).select(F32(0.0) - mag, mag)
                        gsel = (l == j).select(frcp(F32(1.0) + fexp(F32(0.0) - sg)), gsel)
                    hx.lstore(sm + 6144 + (rowoff(w, p) * 4 + l) * 4, gsel)
            hx.bar()
        gts = [hx.lload(sm + 6144 + (r * 4 + j) * 4, F32) for j in range(4)]
        if fx.const_expr("erecv" in c):
            kvv[4] = hx.lload(sm + KVO(TR) + t * 2, BF16).to(F32)
        rq = [c["eng"].select(bf(rq[j] + gts[j] * kvv[4]).to(F32), rq[j]) for j in range(4)]
    srs = F32(0.0)
    for j in range_constexpr(4):
        srs = fma(rq[j], rq[j], srs)
    x1 = bf(fma(q[3], rq[3], fma(q[2], rq[2], fma(q[1], rq[1], q[0] * rq[0]))))
    x1f = x1.to(F32)
    if fx.const_expr("x8a" in c):
        # (seam) the next layer's attention input straight from the owner (no publisher hop): the 32 cols of an owner
        # are one MXFP8 block, wave w = row r, lane = col. bf(x1 nw) WITHOUT the row's rstd (TileRT tail_next): stage A
        # is linear in x and its outputs only reach the q / kv RMSNorms (scale-free), so the next layer's A waits for
        # its 80 owners' apflags only. The indexer / compressor's normed axn stays with stage_Apub (axn only).
        xa = bf(x1f * anv).to(F32)
        am = abs(xa)
        for o in range_constexpr(5):
            am = fx.max(am, am.shuffle_xor(16 >> o, 32))
        acode = e8m0_of(am)
        xq = q8words([xa, xa.shuffle_xor(1, 32), xa.shuffle_xor(2, 32), xa.shuffle_xor(3, 32)], inv_pow2(acode))[0]
    if live:
        for j in range_constexpr(4):
            if fx.const_expr("x8a" not in c):
                hx.stx_dev(c["Rout"] + i64((r * 4 + j) * H + cc) * 2, rq[j].to(BF16))
            else:   # (S1 postv) stage the 4 rows' bf16 in this wave's LDS tile; one b64 store a lane below
                hx.lstore(sm + RQO + BQ(TR) + ((r * 4 + j) * OC + t % OC) * 2, rq[j].to(BF16))
            hx.lstore(sm + RQO + ((r * 4 + j) * OC + t % OC) * 4, rq[j])    # R'' for the mix (LDS [r][4][20] f32)
        if fx.const_expr("x8a" in c):   # (S1 postv) lane l: row j = l // 8, columns 4 (l % 8) .. + 3 of this owner (one wave's own tile)
            llvm.inline_asm(None, [], "s_wait_dscnt 0x0", "~{memory}", has_side_effects=True)
            lq = t % OC
            w4 = hx.lload(sm + RQO + BQ(TR) + ((r * 4 + lq // 8) * OC + (lq % 8) * 4) * 2, BF16, 4, align=8)
            hx.stx_dev(c["Rout"] + i64((r * 4 + lq // 8) * H + col0 + (lq % 8) * 4) * 2, w4)
        hx.stx_dev(c["x1g"] + i64(r * H + cc) * 2, x1)
        if fx.const_expr("x8a" in c):
            if t % 4 == 0:
                hx.stx_dev(c["x8a"] + i64(r * H + cc), xq)
            if t % OC == 0:
                hx.stx_dev(c["xsa"] + i64(r * (H // 32) + b) * 4, acode)   # (i32 codes, as stage_Apub wrote them)
        hx.lstore(sm + 4096 + t * 8, srs)
        hx.lstore(sm + 4096 + t * 8 + 4, x1f * x1f)
    # (pqps) per-row sums of the two squares, by the row's own wave: row r's 32 entries were written just above by wave r's
    # 32 lanes (t = r * OC + col), so wave r's lane 0 reads them back with no CTA barrier -- LDS ops of one wave complete
    # in order; s_wait_dscnt + a compiler memory clobber keeps the reads after the stores. Wide reads (b128: entries 2kk,
    # 2kk + 1 as a, z, a, z), the same k = 0..31 left-to-right f32 sums: bit for bit the former wave-0 sums. part2's
    # readers are past pflag (wait_storecnt0 + bar below), as before.
    assert OC == 32
    llvm.inline_asm(None, [], "s_wait_dscnt 0x0", "~{memory}", has_side_effects=True)
    wq = rowoff(tr // OC, p)
    if (wq < TR) & (t % OC == 0):
        a = F32(0.0)
        z = F32(0.0)
        V4 = [hx.lload(sm + 4096 + ((t // OC) * OC + 2 * kk) * 8, F32, 4, align=16) for kk in range(OC // 2)]   # (the wave's own 32 entries: written at 4096 + t * 8 this pass; wq = 8 p + wave past 8 rows would read other waves' / the gate words)   # (S2 rsum16)
        sched_barrier()   # (S2 rsum16: the 16 reads stay issued before the adds)
        for kk in range_constexpr(OC // 2):
            v4 = V4[kk]
            a = a + v4[0]
            z = z + v4[1]
            a = a + v4[2]
            z = z + v4[3]
        hx.stx_dev(c["part2"] + i64((b * MRW(TR) + wq) * 32 + 24) * 4, a)
        hx.stx_dev(c["part2"] + i64((b * MRW(TR) + wq) * 32 + 25) * 4, z)

@ASTRewriter.transform
def ffn_post_owner(c, TR):
    """c: t b w l sm (LDS scratch >= 6 KB), y, R, Rout, x1g, pre, post, comb, fnh, fnl, part2, cnt (or, the draft entry:
    demb (the block width W), aid, emb, noise in place of y / R / pre / post / comb). Rows past 8 (TR > 8) take a second
    pass of the same body (row = 8 p + t // OC); one count / flag after the passes."""
    t, b = c["t"], c["b"]
    NPS = PASSES(TR)
    if fx.const_expr("engfp" in c):   # (cN fixc3 C3b) an Engram layer (runtime c["eng"], CTA-uniform): every pass's Engram partials first, ONE flag, ONE wait; the passes below then only sum / gate
        if hx.unlikely(c["eng"]):   # (c1 code size: off the hot path, as _post_body's Engram branch)
            for p in range_constexpr(NPS):
                _eng_pub(c, TR, p)
            hx.wait_storecnt0()
            hx.bar()
            if t == 0:
                hx.put(c["engflag"] + i64(b) * 8, I32(0), c["engtag"])   # (the first pass's flag set, as the passes' own would for p = 0: every record of every pass is stored before it)
            hx.wait_flags(c["engflag"], NOWN, c["engtag"], c["w"], c["l"], 13)
            hx.bar()
    if fx.const_expr("psf" in c):   # (d2b postsplit of the FFN post) the main waves: the even passes; the odd ones on the owner CTA's helper waves (ffn_post_help_f) under the lflags switch PSFSW (bit 61; off: every pass here, as before). No Engram branch in this post
        if c["psfon"]:   # (lflags PSFSW on) the split
            _psf_bar_mark(c)
            if fx.const_expr("ppf" in c):   # (d2b + postpf, TR <= postpf_max) the main waves' even passes software-pipelined as postpf does (pass p + 2's TP-independent loads before pass p's body); the runtime bit picks, both loops in the ELF
                if c["ppf"]:
                    col0_ = b * OC
                    pl_ = c["pld"] if "pld" in c else _post_loads(c["R"], c["pre"], c["post"], c["comb"], fx.min(rowoff(t // OC, 0), I32(TR - 1)), col0_ + t % OC)
                    for p in range_constexpr(NPS):
                        if fx.const_expr(p % 2 == 0):
                            cur_ = pl_
                            if fx.const_expr(p + 2 < NPS):
                                pl_ = _post_loads(c["R"], c["pre"], c["post"], c["comb"], fx.min(rowoff(t // OC, p + 2), I32(TR - 1)), col0_ + t % OC)
                            _post_body(c, TR, p, cur_)
                if c["ppf_off"]:
                    for p in range_constexpr(NPS):
                        if fx.const_expr(p % 2 == 0):
                            _post_body(c, TR, p)
            else:
                for p in range_constexpr(NPS):
                    if fx.const_expr(p % 2 == 0):
                        _post_body(c, TR, p)
            _psf_bar_none(c, "main")
            if t < 8:   # the helpers' passes stored (each helper wave: s_wait_storecnt 0, then its tag): lanes 0..7 of wave 0 wait one helper each, before the drain / barrier / pflag below
                _psf_wait(c["sm"] + PS_TAGF(TR) + 4 + t * 4, c["ptag"], t + 1)
        if c["psfoff"]:   # (lflags PSFSW off) the main waves run every pass, as without psf (postpf's pipeline where ppf is keyed, else the plain loop): the code below the psf branch, verbatim
            if fx.const_expr("ppf" in c):
                if c["ppf"]:
                    col1_ = b * OC
                    pm_ = c["pld"] if "pld" in c else _post_loads(c["R"], c["pre"], c["post"], c["comb"], fx.min(rowoff(t // OC, 0), I32(TR - 1)), col1_ + t % OC)
                    for p in range_constexpr(NPS):
                        cu_ = pm_
                        if fx.const_expr(p + 1 < NPS):
                            pm_ = _post_loads(c["R"], c["pre"], c["post"], c["comb"], fx.min(rowoff(t // OC, p + 1), I32(TR - 1)), col1_ + t % OC)
                        _post_body(c, TR, p, cu_)
                if c["ppf_off"]:
                    for p in range_constexpr(NPS):
                        _post_body(c, TR, p)
            else:
                for p in range_constexpr(NPS):
                    _post_body(c, TR, p)
    elif fx.const_expr("psplit" in c):   # (band-wide d2 postsplit) the main waves: the even passes; the odd ones on the owner CTA's helper waves (ffn_post_help) unless c["psoff"] (an Engram layer: all here)
        for p in range_constexpr(NPS):
            if fx.const_expr(p % 2 == 0):
                _post_body(c, TR, p)
            else:
                if c["psoff"]:
                    _post_body(c, TR, p)
        if c["pson"]:   # the helpers' passes stored (each helper wave: s_wait_storecnt 0, then its tag): lanes 0..7 of wave 0 wait one helper each, before the drain / barrier / flag below
            if t < 8:
                _ps_wait(c["sm"] + PS_TAG(TR) + 4 + t * 4, c["ptag"])
    elif fx.const_expr(NPS > 1 and "demb" not in c and "ppf" in c):   # (cN postpf) runtime switch c["ppf"] (lflags POSTPFSW): software pipeline, pass p + 1's _post_loads issued before pass p's body (its stores / dscnt waits kept the compiler from hoisting them); both loops in the ELF
        if c["ppf"]:
            col0_ = b * OC
            pl_ = c["pld"] if "pld" in c else _post_loads(c["R"], c["pre"], c["post"], c["comb"], fx.min(rowoff(t // OC, 0), I32(TR - 1)), col0_ + t % OC)
            for p in range_constexpr(NPS):
                cur_ = pl_
                if fx.const_expr(p + 1 < NPS):
                    pl_ = _post_loads(c["R"], c["pre"], c["post"], c["comb"], fx.min(rowoff(t // OC, p + 1), I32(TR - 1)), col0_ + t % OC)
                _post_body(c, TR, p, cur_)
        if c["ppf_off"]:
            for p in range_constexpr(NPS):
                _post_body(c, TR, p)
    else:
        for p in range_constexpr(NPS):
            _post_body(c, TR, p)
    hx.wait_storecnt0()
    hx.bar()
    if t == 0:
        if fx.const_expr("pflag" in c):   # (v3 e9 / e1) one LL flag an owner, not a 256-way counter
            hx.put(c["pflag"] + i64(b) * 8, I32(0), c["ptag"])
            if fx.const_expr("apcnt" in c):   # (cN starve (b)) the apflag page's half counter (the waiters' one-lane hint)
                if c["apcon"]:   # (lflags APCNTSW, bit 56; off: no arrival, the waiters skip the counter as well)
                    hx.apcnt_arrive(c["pflag"], b, c["ptag"])
        else:
            hx.atomic_add(c["cnt"], 1)




NL1 = 6          # level-1 summing CTAs of the mix partials (CTAs SK0 .. SK0 + 5: idle until the scores)
ASK0 = 186   # the attention side's level-1 / Sinkhorn CTAs: past the column owners, before wo_a's CTAs 192..255 (at
# SK0 CTA 255 ran the Sinkhorn, then its wo_a tile's 128 KB weights: wo_a's last CTA, ~0.5 us a layer on the chain)
OPL = (NOWN + NL1 - 1) // NL1   # owners a level-1 CTA (43)


@ASTRewriter.transform
def ffn_post_help(c, TR):
    """(band-wide d2 postsplit) an owner CTA's helper waves (t 256..511, c["toff"] = 256): wait the main waves' 'y2 in LDS' tag, run the odd passes of
    ffn_post_owner (rows rowoff((t - 256) // 32, p): the rows the main waves skip), drain this wave's stores, post its done tag. Not in an Engram layer
    (c["pson"] false: the main waves run every pass there, with the Engram branch's CTA barriers)."""
    w, l = c["w"], c["l"]
    NPS = PASSES(TR)
    if c["pson"]:
        _ps_wait(c["sm"] + PS_TAG(TR), c["ptag"])
        for p in range_constexpr(NPS):
            if fx.const_expr(p % 2 == 1):
                _post_body(c, TR, p)
        hx.wait_storecnt0()
        ps_put(c["sm"] + PS_TAG(TR) + 4 + (w - 8) * 4, c["ptag"], l)


@ASTRewriter.transform
def ffn_post_help_f(c, TR):
    """(d2b postsplit of the FFN post) an owner CTA's helper waves (t 256..511, c["toff"] = 256), before they park for the layer's UG: wait the main
    waves' 'y1 in LDS' tag (tp3_sum's sum, posted past its bar_lds), run the odd passes of the FFN post (rows rowoff((t - 256) // 32, p): the rows
    the main waves skip; the same per-row arithmetic and stores), drain this wave's stores, post its done tag. The main waves' wave 0 waits the 8
    done tags before the post's s_wait_storecnt 0 + barrier + pflag, so pflag still follows every pass's global stores."""
    w, l = c["w"], c["l"]
    NPS = PASSES(TR)
    _psf_bar_mark(c)
    if l == 0:   # one lane a helper wave polls the 'y1 ready' word (LDS only); the wave's other lanes wait at the reconvergence (no multi-lane poll)
        _psf_wait(c["sm"] + PS_TAGF(TR), c["ptag"], I32(0))
    hx.fence_acquire("workgroup")
    for p in range_constexpr(NPS):
        if fx.const_expr(p % 2 == 1):
            _post_body(c, TR, p)
    _psf_bar_none(c, "helper")
    hx.wait_storecnt0()
    ps_put(c["sm"] + PS_TAGF(TR) + 4 + (w - 8) * 4, c["ptag"], l)


@ASTRewriter.transform
def _l1_s(c, j, TR):
    """mix_l1's sums as before: thread = (token, value), the OPL owners' 4 B loads of one value, summed in owner order."""
    t = c["t"]
    NT = TG * 25 if TR <= 8 else TR * 25
    for p in range_constexpr((NT + 255) // 256):
        ti = t if p == 0 else t + 256 * p
        if ti < NT:
            tok = ti // 25
            v = ti % 25
            k0 = j * OPL
            pv = [hx.gload(c["part2"] + i64(((fx.min(k0 + k, I32(NOWN - 1))) * MRW(TR) + tok) * 32 + v) * 4, F32) for k in range(OPL)]
            s = F32(0.0)
            for k in range_constexpr(OPL):
                s = s + (k0 + k < NOWN).select(pv[k], F32(0.0))
            hx.stx_dev(c["part3"] + i64((j * MRW(TR) + tok) * 32 + v) * 4, s)


L1G4 = 7   # (band-mid l1v4) value groups of 4 covering the 25 summed values (24..27: 25..27 ride along in the 32-float row, unread)


@ASTRewriter.transform
def _l1_v4(c, j, TR):
    """(band-mid l1v4) mix_l1's sums with thread = (token, value group of 4): ONE b128 load per owner (part2 values 4 g .. 4 g + 3, 16 B aligned:
    a row is 32 f32), each element summed in the same owner order as _l1_s (bit-identical part3[.., v] for v < 25); TR 72: 504 threads = 2 passes
    of 27 loads instead of 8 passes. part2 is this GPU's own (mix owners' / ffn_post_owner's stx_dev), past cnt2's count + acquire_se: no
    cross-GPU data, no per-8-B tags needed. part3 values 25..27 get sums of part2 25..27 (not read: the Sinkhorn reads v < 25)."""
    t = c["t"]
    NT = TR * L1G4
    for p in range_constexpr((NT + 255) // 256):
        ti = t if p == 0 else t + 256 * p
        if ti < NT:
            tok = ti // L1G4
            vg = ti % L1G4
            k0 = j * OPL
            pv = [hx.gload(c["part2"] + i64(((fx.min(k0 + k, I32(NOWN - 1))) * MRW(TR) + tok) * 32 + 4 * vg) * 4, F32, 4, align=16) for k in range(OPL)]
            s4 = []
            for e in range_constexpr(4):
                s = F32(0.0)
                for k in range_constexpr(OPL):
                    s = s + (k0 + k < NOWN).select(pv[k][e], F32(0.0))
                s4.append(s)
            hx.stx_dev(c["part3"] + i64((j * MRW(TR) + tok) * 32 + 4 * vg) * 4, fx.Vector.from_elements(s4, F32))


@ASTRewriter.transform
def mix_l1(c, j):
    """Level-1 CTA j (< NL1): thread t < TG * 25 = (token, value) sums owners [OPL j, OPL (j + 1)) of part2 -> part3 [j];
    counted in cnt3 (c2: TR > 8 rows take 25 TR threads in 2 passes). c: t part2 part3 cnt2 cnt3 (TR: default 6)."""
    t = c["t"]
    TR = c.get("TR", 6)
    if t == 0:
        hx.wait_count(c["cnt2"], NOWN, 14)
    hx.bar()
    if fx.const_expr("l1on" in c):   # (band-mid l1v4) compiled in where SegPlan.l1v4: BOTH forms, the layer row's lflags bit 62 picks
        if c["l1on"]:
            _l1_v4(c, j, TR)
        if c["l1off"]:
            _l1_s(c, j, TR)
    else:
        _l1_s(c, j, TR)
    hx.wait_storecnt0()
    hx.bar()
    if t == 0:
        hx.atomic_add(c["cnt3"], 1)


@ASTRewriter.transform
def _sink_body(c, TR, p):
    """CTA 1: front_E2's Sinkhorn (wave = token, lane = comb element) from the 256 owners' partials.
    c: t w l sm, part2, cnt, hsc, hbs, npre, npost, ncomb, rms_eps, hc_eps."""
    t, w, l = c["t"], c["w"], c["l"]
    row = rowoff(w, p)
    if t == 0:
        hx.wait_count(c["cnt3"], NL1, 14)
    hx.bar()
    lm = l % 25
    # (counted done: ffn_c2 of this CTA waited before) lane l sums owners l, l + 32, .. of all 25 values, then wave sums
    sb = c["sm"] + O_RED + w * 128
    pv = [hx.gload(c["part3"] + i64((k * MRW(TR) + rowoff(w, p)) * 32 + lm) * 4, F32) for k in range(NL1)]
    sacc = F32(0.0)
    for k in range_constexpr(NL1):
        sacc = sacc + pv[k]
    if l < 25:
        hx.lstore(sb + l * 4, sacc)
    hx.bar()
    rstd = rsq(hx.lload(sb + 24 * 4, F32) * F32(1.0 / (4 * H)) + F32(c["rms_eps"]))
    e = l % 16
    j4 = l % 4
    mj = hx.lload(sb + j4 * 4, F32)
    mq = hx.lload(sb + (4 + j4) * 4, F32)
    me = hx.lload(sb + (8 + e) * 4, F32)
    sc0 = hx.gload(c["hsc"], F32)
    sc1 = hx.gload(c["hsc"] + i64(4), F32)
    sc2 = hx.gload(c["hsc"] + i64(8), F32)
    bj = hx.gload(c["hbs"] + i64(j4) * 4, F32)
    bq = hx.gload(c["hbs"] + i64(4 + j4) * 4, F32)
    be = hx.gload(c["hbs"] + i64(8 + e) * 4, F32)
    if l < 4:
        hx.stx_dev(c["npre"] + i64(row * 4 + j4) * 4, frcp(F32(1.0) + fexp2(-(mj * rstd * sc0 + bj))) + F32(c["hc_eps"]))
        hx.stx_dev(c["npost"] + i64(row * 4 + j4) * 4, F32(2.0) * frcp(F32(1.0) + fexp2(-(mq * rstd * sc1 + bq))))
    eps = F32(c["hc_eps"])

    def rsum(v):
        v = v + v.shuffle_xor(1, 32)
        return v + v.shuffle_xor(2, 32)

    def csum(v):
        v = v + v.shuffle_xor(4, 32)
        return v + v.shuffle_xor(8, 32)

    A = me * rstd * sc2 + be
    mx = fx.max(A, A.shuffle_xor(1, 32))
    mx = fx.max(mx, mx.shuffle_xor(2, 32))
    ex = fexp2(A - mx)
    P = dv(ex, rsum(ex)) + eps
    P = dv(P, eps + csum(P))
    for it in range(19):
        P = dv(P, eps + rsum(P))
        P = dv(P, eps + csum(P))
    if l < 16:
        hx.stx_dev(c["ncomb"] + i64(row * 16 + e) * 4, P)

@ASTRewriter.transform
def sinkhorn2(c):
    """CTA 1: front_E2's Sinkhorn (wave = token, lane = comb element) from the 256 owners' partials; rows 8..15 (TR > 8)
    a second pass of the waves. c: t w l sm, part2, cnt, hsc, hbs, npre, npost, ncomb, rms_eps, hc_eps (TR: default 6)."""
    t = c["t"]
    TR = c.get("TR", 6)
    skp = c.get("sk_pass", None)   # (one pass on this CTA: the passes run on PASSES(TR) CTAs, rows are independent)
    for p in range_constexpr(PASSES(TR)):
        if fx.const_expr(skp is None or skp == p):
            _sink_body(c, TR, p)
    hx.wait_storecnt0()
    hx.bar()
    if t == 0:
        hx.atomic_add(c["done"], 1)


@ASTRewriter.transform
def mix_owner_gt(c, TR):
    """(cN mixw / mixskip) mix_owner_g's tail alone: the drain + per-owner count (a router CTA's helper: at its UG-start barrier)."""
    t = c["t"]
    if c.get("bs", I32(0)) < I32(RCTA0):
        hx.wait_storecnt0()
        hx.bar()
        if t == 0:
            hx.atomic_add(c["cnt2"], 1)


@ASTRewriter.transform
def mix_owner_gw(c, TR):
    """(cN mixw, YF_MIXW) mix_owner_g on the WMMA: the same 24 logits a row, part2[(b MRW + row) 32 + o] f32, then the same drain / bar / count.
    Wave w = M tile w (rows 16 w .. 16 w + 15, clamped to TR - 1; TR <= 128 -> <= 8 tiles), 2 N tiles (o 0..15, 16..23: tile 1's lanes 8..15
    re-read rows 16..23, their results unused), K = 4 streams x this owner's 32 columns = 4 K32 steps (front_B's operand layout:
    A = R (global bf16, lane l % 16 = row, (l // 16) 16 cols), B = fn hi / lo (bf16, lane l % 16 = o), two WMMAs a (stream, N tile)).
    fn = hi + lo exactly as the VALU path's fw (bf16 pair ~ fp32 to 2^-17); R bf16 x bf16 products exact, f32 accumulate: only the
    accumulation order / the matrix core's internal rounding differ (<= ~1e-5 of sum |terms| over the 128 terms, typ 1e-6; not bitwise).
    VGPR ~ 32 (A) + 128 (fn) + 16 (acc), the same order as front_B's 160 fn."""
    t, b = c["t"], c["b"]
    w = t // 32
    l = t % 32
    col0 = b * OC
    if w < (TR + 15) // 16:
        fw = []
        for j in range_constexpr(4):
            for n in range_constexpr(2):
                fr = (n * 16 + l % 8) if n == 1 else (n * 16 + l % 16)
                off = i64((fr * 4 + j) * H + col0 + (l // 16) * 16) * 2
                fw.append((hx.gload(c["fnh"] + off, BF16, 16, align=16), hx.gload(c["fnl"] + off, BF16, 16, align=16)))
        rr = fx.min(w * 16 + l % 16, I32(TR - 1))
        av = [hx.gload(c["Rq"] + i64((rr * 4 + j) * H + col0 + (l // 16) * 16) * 2, BF16, 16, align=16) for j in range(4)]
        sched_barrier()
        acc = [fx.Vector.filled(8, 0.0, F32), fx.Vector.filled(8, 0.0, F32)]
        for j in range_constexpr(4):
            for n in range_constexpr(2):
                fh, fl = fw[j * 2 + n]
                acc[n] = hx.wmma_bf16(av[j], fh, acc[n])
                acc[n] = hx.wmma_bf16(av[j], fl, acc[n])
        for n in range_constexpr(2):
            o = n * 16 + l % 16
            for i in range_constexpr(8):
                row = w * 16 + (l // 16) * 8 + i
                if n == 0:
                    if row < TR:
                        hx.stx_dev(c["part2"] + i64((b * MRW(TR) + row) * 32 + o) * 4, acc[n][i])
                else:
                    if (row < TR) & (l % 16 < 8):
                        hx.stx_dev(c["part2"] + i64((b * MRW(TR) + row) * 32 + o) * 4, acc[n][i])
    mix_owner_gt(c, TR)


@ASTRewriter.transform
def mix_owner_g(c, TR):
    """(v2, attention side) ffn_mix_owner with R'' read back from the owner's own global writes (c["Rq"]: aRout, bf16,
    the same values ffn_post_owner kept in LDS): runs after stage A / C, when the LDS copy is gone. c: t b fnh fnl Rq
    part2 cnt2. (cN mixsplit) TR >= 18 (>= 3 row groups): two thread groups (t < 96 and t in [128, 224); 160 of the 256 threads were idle)
    take the row groups in turn -- each row's sum is the same 32 fma in the same order, written to the same part2 slot: bit-identical,
    the per-owner count unchanged; TR < 18 is the code as it was (mix_owner_g1)."""
    if fx.const_expr("mixskip" in c):   # (cN YF_MIXSKIP, DIAGNOSTIC: part2 garbage) no logits, the drain / bar / count only
        mix_owner_gt(c, TR)
    elif fx.const_expr("mixw" in c):   # (cN YF_MIXW) the WMMA form
        mix_owner_gw(c, TR)
    else:
        if fx.const_expr(TR >= 18):
            t, b = c["t"], c["b"]
            col0 = b * OC
            hs = t // 128
            tq = t - hs * 128
            if (tq < NMIX * 4) & (t < 224):
                o = tq // 4
                j = tq % 4
                fh = [hx.gload(c["fnh"] + i64((o * 4 + j) * H + col0 + 4 * k) * 2, BF16, 4, align=8) for k in range(OC // 4)]
                fl = [hx.gload(c["fnl"] + i64((o * 4 + j) * H + col0 + 4 * k) * 2, BF16, 4, align=8) for k in range(OC // 4)]
                fw = [fh[k // 4][k % 4].to(F32) + fl[k // 4][k % 4].to(F32) for k in range(OC)]
                for pg in range_constexpr((-(-TR // 6) + 1) // 2):   # this thread group's pg-th row group: rows 6 (2 pg + hs) ..
                    g0 = (2 * pg + hs) * 6
                    rqv = [[hx.gload(c["Rq"] + i64((fx.min(g0 + ri, I32(TR - 1)) * 4 + j) * H + col0 + 4 * k) * 2, BF16, 4, align=8) for k in range(OC // 4)] for ri in range(6)]
                    for ri in range_constexpr(6):
                        s = F32(0.0)
                        for k in range_constexpr(OC):
                            s = fma(fw[k], rqv[ri][k // 4][k % 4].to(F32), s)
                        s = s + s.shuffle_xor(1, 32)
                        s = s + s.shuffle_xor(2, 32)
                        if (j == 0) & (g0 + ri < TR):
                            hx.stx_dev(c["part2"] + i64((b * MRW(TR) + g0 + ri) * 32 + o) * 4, s)
            if c.get("bs", I32(0)) < I32(RCTA0):   # (S1 m2de) a router CTA's (helper) drain + count: at its UG-start barrier
                hx.wait_storecnt0()
                hx.bar()
                if t == 0:
                    hx.atomic_add(c["cnt2"], 1)
        else:
            mix_owner_g1(c, TR)


@ASTRewriter.transform
def mix_owner_g1(c, TR):
    """mix_owner_g as it was (TR < 18)."""
    t, b = c["t"], c["b"]
    col0 = b * OC
    if t < NMIX * 4:
        o = t // 4
        j = t % 4
        wsum = [F32(0.0)] * max(8, TR)
        fh = [hx.gload(c["fnh"] + i64((o * 4 + j) * H + col0 + 4 * k) * 2, BF16, 4, align=8) for k in range(OC // 4)]
        fl = [hx.gload(c["fnl"] + i64((o * 4 + j) * H + col0 + 4 * k) * 2, BF16, 4, align=8) for k in range(OC // 4)]
        fw = None
        for g0 in range_constexpr(0, TR, 6):   # (c2) the rows in groups of 6 (c1: one group): 6 x 8 loads live, not TR x 8 (VGPR spill)
            rg = range(g0, min(g0 + 6, TR))
            rqv = [[hx.gload(c["Rq"] + i64((rr * 4 + j) * H + col0 + 4 * k) * 2, BF16, 4, align=8) for k in range(OC // 4)] for rr in rg]
            if g0 == 0:
                fw = [fh[k // 4][k % 4].to(F32) + fl[k // 4][k % 4].to(F32) for k in range(OC)]
            for ri, rr in enumerate(rg):
                s = F32(0.0)
                for k in range_constexpr(OC):
                    s = fma(fw[k], rqv[ri][k // 4][k % 4].to(F32), s)
                s = s + s.shuffle_xor(1, 32)
                s = s + s.shuffle_xor(2, 32)
                wsum[rr] = s
        if j == 0:
            for rr in range_constexpr(TR):
                hx.stx_dev(c["part2"] + i64((b * MRW(TR) + rr) * 32 + o) * 4, wsum[rr])
    if c.get("bs", I32(0)) < I32(RCTA0):   # (S1 m2de) a router CTA's (helper) drain + count: at its UG-start barrier
        hx.wait_storecnt0()
        hx.bar()
        if t == 0:
            hx.atomic_add(c["cnt2"], 1)


X8LO, X8LS = 220000, 250720   # (fx-v3) LDS (past the MoE / router / Sinkhorn areas): this CTA's x8 [TR][5120] and codes [TR][160] (+1024: rstd)


@ASTRewriter.transform
def x8_self(c, TR):
    """(fx-v3, TileRT mega_afm F0) every CTA normalizes and quantizes the FFN input itself into its LDS (no c2 hop):
    waits for the 160 owners' flags, rstd of each row from their partials (ffn_c2's sum order), then bf(x1 rs nw) and
    the MXFP8 block of each 32 cols (front_C's arithmetic). c: t w l sm x1g part2 pflag ptag nw norm_eps."""
    t, w, l, sm = c["t"], c["w"], c["l"], c["sm"]
    hx.wait_flags(c["pflag"], NOWN, c["ptag"], w, l, 13, backoff=True)
    hx.bar()
    X8LS_ = X8LS_FN(TR)
    for p in range_constexpr(PASSES(TR)):   # (c2) rows 8.. a second pass of the waves
        wr = fx.min(rowoff(w, p), I32(TR - 1))
        pv = [hx.gload(c["part2"] + i64(((l + 32 * k) * MRW(TR) + wr) * 32 + 25) * 4, F32) for k in range(NOWN // 32)]
        if rowoff(w, p) < TR:
            s = F32(0.0)
            for k in range_constexpr(NOWN // 32):
                s = s + pv[k]
            for o in range_constexpr(5):
                s = s + s.shuffle_xor(16 >> o, 32)
            if l == 0:
                if fx.const_expr(TR <= 14):
                    hx.lstore(sm + X8LS_ + X8RS(TR) + rowoff(w, p) * 4, rsq(s * F32(1.0 / H) + F32(c["norm_eps"])))
                else:   # (c4) the x8 rows go to global: LDS X8LO.. holds only the rows' rstd
                    hx.lstore(sm + X8LO + rowoff(w, p) * 4, rsq(s * F32(1.0 / H) + F32(c["norm_eps"])))
    hx.bar()
    NBK = TR * (H // 32)
    for it in range_constexpr((NBK + 255) // 256):
        blk = t + it * 256
        if blk < NBK:
            rr = blk // (H // 32)
            bc = blk % (H // 32)
            if fx.const_expr(TR <= 14):
                rs = hx.lload(sm + X8LS_ + X8RS(TR) + rr * 4, F32)
            else:
                rs = hx.lload(sm + X8LO + rr * 4, F32)
            xv = [hx.gload(c["x1g"] + i64(rr * H + bc * 32 + 8 * h) * 2, BF16, 8, align=16) for h in range(4)]
            nv = [hx.gload(c["nw"] + i64(bc * 32 + 8 * h) * 2, BF16, 8, align=16) for h in range(4)]
            vals = [bf((xv[h][e].to(F32) * rs) * nv[h][e].to(F32)).to(F32) for h in range(4) for e in range(8)]
            am = F32(0.0)
            for e in range_constexpr(32):
                am = fx.max(am, abs(vals[e]))
            code = e8m0_of(am)
            words = q8words(vals, inv_pow2(code))
            if fx.const_expr(TR <= 14):
                hx.lstore(sm + X8LO + rr * H + bc * 32, fx.Vector.from_elements(words[:4], I32), align=16)
                hx.lstore(sm + X8LO + rr * H + bc * 32 + 16, fx.Vector.from_elements(words[4:], I32), align=16)
                hx.lstore(sm + X8LS_ + rr * (H // 32) + bc, code.to(fx.Int8))
            else:   # (c4) TR > 14: the TR x 5120 B rows do not fit the LDS: every shared CTA writes them to the global x8 / xs itself
                hx.stx_dev(c["x8"] + i64(rr * H + bc * 32), fx.Vector.from_elements(words[:4], I32))
                hx.stx_dev(c["x8"] + i64(rr * H + bc * 32 + 16), fx.Vector.from_elements(words[4:], I32))
                hx.gstore(c["xs"] + i64(rr * (H // 32) + bc), code.to(fx.Int8), scope="agent", align=1)
    if fx.const_expr(TR > 14):
        hx.wait_storecnt0()
    hx.bar()


@ASTRewriter.transform
def x8_self_split(c, TR):
    """(yf_perf_x8split, TR > 14) x8_self for this shared CTA's own rows only: rows jsh + 16 q (q < ceil(TR / 16)), the rows
    whose LL flag it puts (x8_flag); every element's arithmetic is x8_self's (bit-identical words / codes). The rows' rstd at
    LDS X8LO + 4 q. c: t w l sm x1g part2 pflag ptag nw norm_eps x8 xs jsh."""
    t, w, l, sm, jsh = c["t"], c["w"], c["l"], c["sm"], c["jsh"]
    NQ = (TR + 15) // 16
    hx.wait_flags(c["pflag"], NOWN, c["ptag"], w, l, 13, backoff=True)
    hx.bar()
    for p in range_constexpr((NQ + 7) // 8):
        q = rowoff(w, p)
        rq = jsh + q * 16
        wr = fx.min(rq, I32(TR - 1))
        pv = [hx.gload(c["part2"] + i64(((l + 32 * k) * MRW(TR) + wr) * 32 + 25) * 4, F32) for k in range(NOWN // 32)]
        if (q < NQ) & (rq < TR):
            s = F32(0.0)
            for k in range_constexpr(NOWN // 32):
                s = s + pv[k]
            for o in range_constexpr(5):
                s = s + s.shuffle_xor(16 >> o, 32)
            if l == 0:
                hx.lstore(sm + X8LO + q * 4, rsq(s * F32(1.0 / H) + F32(c["norm_eps"])))
    hx.bar()
    NBK = NQ * (H // 32)
    for it in range_constexpr((NBK + 255) // 256):
        blk = t + it * 256
        q = fx.min(blk // (H // 32), I32(NQ - 1))
        bc = blk % (H // 32)
        rr = jsh + q * 16
        if (blk < NBK) & (rr < TR):
            rs = hx.lload(sm + X8LO + q * 4, F32)
            xv = [hx.gload(c["x1g"] + i64(rr * H + bc * 32 + 8 * h) * 2, BF16, 8, align=16) for h in range(4)]
            nv = [hx.gload(c["nw"] + i64(bc * 32 + 8 * h) * 2, BF16, 8, align=16) for h in range(4)]
            vals = [bf((xv[h][e].to(F32) * rs) * nv[h][e].to(F32)).to(F32) for h in range(4) for e in range(8)]
            am = F32(0.0)
            for e in range_constexpr(32):
                am = fx.max(am, abs(vals[e]))
            code = e8m0_of(am)
            words = q8words(vals, inv_pow2(code))
            hx.stx_dev(c["x8"] + i64(rr * H + bc * 32), fx.Vector.from_elements(words[:4], I32))
            hx.stx_dev(c["x8"] + i64(rr * H + bc * 32 + 16), fx.Vector.from_elements(words[4:], I32))
            hx.gstore(c["xs"] + i64(rr * (H // 32) + bc), code.to(fx.Int8), scope="agent", align=1)
    hx.wait_storecnt0()
    hx.bar()


XHB_CHUNK = 4   # (cN-stk11-draft xhb) xh_out's loop iterations whose loads are issued together (4: 36 VGPRs of loaded rows / weights at most)


def _xhb_chunks(nit, xhb):
    """The iteration indices of xh_out's normalize loop in groups (plain python): xhb <= 1 (off): one iteration a group, i.e. the loop as it was."""
    g = max(int(xhb), 1)
    return tuple(tuple(range(c0, min(c0 + g, nit))) for c0 in range(0, nit, g))


def _xh_rows(c, TR, its, rsm=None):
    """(xht) plain python (traced ops): the index math and the x1 / norm-weight loads of xh_out's iterations its (and, with rsm = the rstd words'
    LDS base, the rstd loads first: the order the loop always had). The x1 / weight loads depend on neither the rstd nor an earlier store, so the
    first chunk's can be issued ahead of the part2 / rsq phase (xhe: rsm None there, the rstd words are not written yet)."""
    t, b = c["t"], c["b"]
    i_ = [t + it * 256 for it in its]
    ic_ = [fx.min(i, I32(TR * 40 - 1)) for i in i_]   # (x8pre) every lane computes: 4 adjacent lanes share a 32-column block's amax
    rr_ = [ic // 40 for ic in ic_]
    cc_ = [b * 320 + (ic % 40) * 8 for ic in ic_]
    rs_ = [] if rsm is None else [hx.lload(rsm + rr * 4, F32) for rr in rr_]
    xv_ = [hx.gload(c["x1g"] + i64(rr_[j] * H + cc_[j]) * 2, BF16, 8, align=16) for j in range(len(its))]
    nv_ = [hx.gload(c["nw"] + i64(cc) * 2, BF16, 8, align=16) for cc in cc_]
    return i_, ic_, rr_, cc_, xv_, nv_, rs_


@ASTRewriter.transform
def xh_out(c, TR, xhb=0, xhe=False):
    """(fx-v3) the last layer's head input xh = bf(x1 rstd nw) (front_C's normed rows, as the attention front of the last
    layer wrote it) from the TP2 owners' x1 + square-sum partials: CTA b < 16 its 320 cols. c: t b w l sm x1g part2
    pflag ptag nw norm_eps xh."""
    t, b, w, l, sm = c["t"], c["b"], c["w"], c["l"], c["sm"]
    hx.wait_flags(c["pflag"], NOWN, c["ptag"], w, l, 13, backoff=True)
    hx.bar()
    XCH = _xhb_chunks((TR * 40 + 255) // 256, xhb)
    PRE = None
    if fx.const_expr(bool(xhe) and int(xhb) > 1):   # (xht) chunk 0's x1 / norm-weight loads under the part2 loads' round trip (past the flags: x1 is published)
        PRE = _xh_rows(c, TR, XCH[0])
    for p in range_constexpr(PASSES(TR)):   # (c2) rows 8.. a second pass of the waves
        wr = fx.min(rowoff(w, p), I32(TR - 1))
        pv = [hx.gload(c["part2"] + i64(((l + 32 * k) * MRW(TR) + wr) * 32 + 25) * 4, F32) for k in range(NOWN // 32)]
        if rowoff(w, p) < TR:
            s = F32(0.0)
            for k in range_constexpr(NOWN // 32):
                s = s + pv[k]
            for o in range_constexpr(5):
                s = s + s.shuffle_xor(16 >> o, 32)
            if l == 0:
                hx.lstore(sm + 6144 + rowoff(w, p) * 4, rsq(s * F32(1.0 / H) + F32(c["norm_eps"])))
    hx.bar()
    X8O = HF.x8off(TR)   # (x8pre) the MXFP8 rows sit past the head input's 16 (TR > 16: 32) bf16 rows
    # (cN-stk11-draft xhb) the iterations in groups of xhb (xhb <= 1: one a group = the loop as it was): a group's loads (rstd, x1 row, norm
    # weight) are issued together, then its normalize + quantize + stores. An iteration's loads cannot move above the previous
    # iteration's xh stores (no alias proof), so one at a time each paid a load round trip; same loads, arithmetic, stores.
    for ch in range_constexpr(len(XCH)):
        its = XCH[ch]
        if fx.const_expr(bool(xhe) and int(xhb) > 1 and ch == 0):
            i_, ic_, rr_, cc_, xv_, nv_, rs_ = PRE
            rs_ = [hx.lload(sm + 6144 + rr * 4, F32) for rr in rr_]   # (the rstd words are LDS: read past the phase's barrier above)
        else:
            i_, ic_, rr_, cc_, xv_, nv_, rs_ = _xh_rows(c, TR, its, sm + 6144)
        for j in range_constexpr(len(its)):
            i, ic, rr, cc, rs, xv, nv = i_[j], ic_[j], rr_[j], cc_[j], rs_[j], xv_[j], nv_[j]
            o8 = [bf((xv[e].to(F32) * rs) * nv[e].to(F32)) for e in range(8)]
            vals = [o8[e].to(F32) for e in range(8)]   # (x8pre) the head's quantization of these 8 columns (head_once_r8)
            am = F32(0.0)
            for e in range_constexpr(8):
                am = fx.max(am, abs(vals[e]))
            am = fx.max(am, am.shuffle_xor(1, 32))
            am = fx.max(am, am.shuffle_xor(2, 32))
            code = HF._e8m0_of(am)
            inv = ((I32(254) - code) << 23).bitcast(F32)
            cl = [fx.min(fx.max(vals[e] * inv, F32(-448.0)), F32(448.0)) for e in range(8)]
            q8 = []
            for k in range_constexpr(2):
                lo = hx.cvt_pk_fp8_w(I32(0), cl[4 * k], cl[4 * k + 1], False)
                q8.append(hx.cvt_pk_fp8_w(lo, cl[4 * k + 2], cl[4 * k + 3], True))
            if i < TR * 40:
                hx.stx_dev(c["xh"] + i64(rr * H + cc) * 2, fx.Vector.from_elements(o8, BF16))
                hx.stx_dev(c["xh"] + i64(X8O) + i64(rr * H + cc), fx.Vector.from_elements(q8, I32))
                if (ic % 4) == 0:
                    hx.gstore(c["xh"] + i64(X8O + 16 * ((TR + 15) // 16) * H) + i64(rr * (H // 32) + cc // 32), code.to(fx.Int8), scope="agent", align=1)
    hx.wait_storecnt0()
