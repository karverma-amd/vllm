# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Ported from ROCm/ATOM e136fee24 (pull request 4540): atom/models/deepseek_v41/mono/gfx1250/kernels/engram.py
# ruff: noqa
# fmt: off
"""Engram for the whole-layer kernel (layers 1 and 14). Semantics: atom/model_ops/engram/device/gate.py
(engram_post_wkv_reference).

Row k - 1 of the layer table carries lflags bit 7 ("the next layer has Engram") and that layer's Engram pointers: engw
[25600][6144] e4m3 (rows: 4 branch keys of 5120, then the shared value), engws [800][192] e8m0 (32 x 32 blocks), enggw
[4][5120] f32 (q_weight * k_weight), engemb [T][6144] bf16 (ATOM's staged rows, read in place).

    stage_engq   (layer k - 1, before A; every CTA): engemb -> MXFP8 eng8 [T][6144] / engs [T][192] (one 32-group a thread)
    stage_engkv  (layer k - 1, after A's handoff): kv = eng8 . engw^T, bf16 -> engkv [T][25600]; a wave task = (16-column
                 N tile, all MT M tiles)
The gate itself (R' += gate . value) is the attention front's (front._engram_gate)."""
from __future__ import annotations


import flydsl.expr as fx
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import range_constexpr

from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import device as hx
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import dims as D
from flydsl.expr import gpu, rocdl
from flydsl._mlir.dialects import llvm
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels.rows import TPTG, TP3W, LOOK_OFF_REL, TAIL_BYTES
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels.attention import CTAS, T, e8m0_of, inv_pow2, ld_op, q8words

F32, I32, BF16 = fx.Float32, fx.Int32, fx.BFloat16
EK = 6144            # engram embedding width
EG = EK // 32        # its 32-groups
HC, HD5 = D.HC, D.HID    # branches, hidden
EN = (HC + 1) * HD5  # 25600 kv columns
NT = EN // 16        # N tiles


def i64(x):
    return fx.Int64(x)


@ASTRewriter.transform
def stage_engq(c):
    """Group gi = b * 256 + t of T x EG: 32 bf16 -> amax -> e8m0 code -> 8 MXFP8 words (the kernel's q8words / e8m0_of,
    as every other activation quantization here). Rows >= TR: zeros (code of 0)."""
    t, b = c["t"], c["b"]
    gi = b * 256 + t
    if gi < T * EG:
        row = gi // EG
        g = gi % EG
        live = row < c["TR"]
        src = c["engemb"] + i64(fx.min(row, c["TR"] - 1) * EK + g * 32) * 2
        vs = [hx.gload(src + i64(16 * k), BF16, 8) for k in range(4)]
        vals = [live.select(vs[k][e].to(F32), F32(0.0)) for k in range(4) for e in range(8)]
        am = F32(0.0)
        for e in range_constexpr(32):
            am = fx.max(am, abs(vals[e]))
        code = e8m0_of(am)
        words = q8words(vals, inv_pow2(code))
        dst = c["eng8"] + i64(row * EK + g * 32)
        c["stx"](dst, fx.Vector.from_elements(words[:4], I32))
        c["stx"](dst + i64(16), fx.Vector.from_elements(words[4:], I32))
        c["stx"](c["engs"] + i64(row * EG + g), code.to(fx.Int8))


ED = 4                 # K128 steps of B operands in flight
ED_SH = 4              # (engtp) in flight on the sharded kv (a quarter of the tiles)
KCH = 3072             # K bytes of A staged in LDS at a time (2 chunks)
SPC = KCH // 128       # K128 steps a chunk
RS = KCH + 16          # padded LDS row of the A chunk (bank spread)
# (engtp) the kv sharded by TP rank: rank k computes the hidden columns [k * 1280, (k + 1) * 1280) of every branch
# (ETL = HID / 16 / TP N tiles a branch, ENT = 5 ETL a rank: TP4 80 / 400, TP8 40 / 200) and pushes them to the TP - 1 peers' receive regions as
# self-tagged LL words {rows 2p, 2p+1 | tag | rows 2p+2, 2p+3 | tag} (bf16, the same values it stores to its own engkv)
ETL = HD5 // 16 // D.TP
ENT = 5 * ETL
ETP_TG = TPTG()       # words a source rank in a receive region (attention.tp3's TP_TG): rows.TPTG = D.TP_TG up to 16 serve rows, wider past it


def eng_eoff(TR):
    """Word offset of the Engram words in a source rank's slice of receive region par * 2 (past tp3's 256 x TPG words):
    ((TR + 7) // 8) row octets x ENT tiles x 16 cols x 2 words."""
    n = ((TR + 7) // 8) * ENT * 32
    eo = TPTG() - n
    assert eo >= TP3W(TR), (TR, eo)   # tp3's payload words (rows.TP3W)
    return eo


def _pk2(a, b):
    return a.to(BF16).bitcast(fx.Int16).to(I32) & 0xFFFF | (b.to(BF16).bitcast(fx.Int16).to(I32) << 16)


@ASTRewriter.transform
def stage_engkv(c):
    """kv (see the module doc): a wave task = one 16-column N tile for all MT M tiles (1600 tasks = CTAs 0..199 x 8
    waves: every weight row read once). A (the MT*16 eng8 rows) is staged per CTA in LDS, KCH bytes at a time (async
    copies, issued after the chunk's first ED weight operands), so the A re-reads hit LDS, not L2. Runtime loops over
    the chunks and their K128 steps (code size: this sits in the layer loop). LDS [0, MT*16*RS + MT*16*KCH/32) is free
    here (between attention stages; the layer-resident residual streams sit at RKOFF)."""
    t, b, w, l, MT, sm = c["t"], c["b"], c["w"], c["l"], c["MT"], c["sm"]
    RA = MT * 16
    oa = sm
    osc = sm + RA * RS
    SH = "erecv" in c   # (engtp) this rank's ENT tiles, pushed to the peers
    # (engtp) a quarter of the tiles: 2x the K128 steps in flight a wave (the wave's serial load chain over its 98 KB
    # tile, not the bandwidth, set the stage's time); SPC = 24 is a multiple of both
    EDL = ED_SH if SH else ED
    if b * 8 < (ENT if SH else NT):
        q = b * 8 + w
        if fx.const_expr(SH):
            n0 = (q // ETL) * HD5 + (c["rank"] * ETL + q % ETL) * 16
        else:
            n0 = q * 16
        brow = c["engw"] + i64(n0 + l % 16) * EK
        bsc = c["engws"] + i64(((n0 + l % 16) // 32) * EG)

        def fb(k):
            return ld_op(brow, k * 128, l), hx.gload(bsc + i64(k * 4), I32, align=4)

        acc = [fx.Vector.filled(8, 0.0, F32) for _ in range(MT)]
        for ch in range(EK // KCH):
            k0 = ch * SPC
            ring = [fb(k0 + i) for i in range(EDL)]
            if fx.const_expr("engemb" in c):
                # (engq-in-CTA) the chunk's A rows quantized here from the bf16 embeddings (stage_engq's arithmetic, one
                # 32-group a thread a round: rows >= TR zeros, code of 0), straight into LDS: no eng8 / engs round trip,
                # no stage_engq and no ATTN_A handoff before this stage
                for it in range((RA * (KCH // 32) + 255) // 256):   # (a runtime loop: code size / registers)
                    e = t + it * 256
                    if e < RA * (KCH // 32):
                        row = e // (KCH // 32)
                        g = e % (KCH // 32)
                        live = row < c["TR"]
                        src = c["engemb"] + i64(fx.min(row, c["TR"] - 1) * EK + ch * KCH + g * 32) * 2
                        vs = [hx.gload(src + i64(16 * k), BF16, 8) for k in range(4)]
                        vals = [live.select(vs[k][e_].to(F32), F32(0.0)) for k in range(4) for e_ in range(8)]
                        am = F32(0.0)
                        for e_ in range_constexpr(32):
                            am = fx.max(am, abs(vals[e_]))
                        code = e8m0_of(am)
                        words = q8words(vals, inv_pow2(code))
                        hx.lstore(oa + row * RS + g * 32, fx.Vector.from_elements(words[:4], I32))
                        hx.lstore(oa + row * RS + g * 32 + 16, fx.Vector.from_elements(words[4:], I32))
                        hx.lstore(osc + row * (KCH // 32) + g, code.to(fx.Int8))
            else:
                for it in range((RA * KCH // 16 + 255) // 256):   # A chunk: RA rows x KCH bytes, 16 B a copy
                    e = t + it * 256
                    if e < RA * KCH // 16:
                        row = e // (KCH // 16)
                        col = e % (KCH // 16)
                        hx.async_to_lds_b128(c["eng8"] + i64(row * EK + ch * KCH + col * 16), oa + row * RS + col * 16)
                for it in range_constexpr((RA * KCH // 32 // 16 + 255) // 256):   # its scale codes: RA rows x KCH / 32 bytes
                    e = t + it * 256
                    if e < RA * KCH // 32 // 16:
                        row = e // (KCH // 32 // 16)
                        col = e % (KCH // 32 // 16)
                        hx.async_to_lds_b128(c["engs"] + i64(row * EG + ch * (KCH // 32) + col * 16), osc + row * (KCH // 32) + col * 16)
            hx.wait_asynccnt0()
            hx.bar()
            for ks in range(0, SPC, EDL):
                for i in range_constexpr(EDL):
                    bv, bs = ring[i]
                    kk = ks + i
                    for mi in range_constexpr(MT):
                        ar = oa + (mi * 16 + l % 16) * RS + kk * 128 + (l // 16) * 16
                        parts = [hx.lload(ar + cc * 32, I32, 4) for cc in range(4)]
                        av = fx.Vector.from_elements([parts[cc][e_] for cc in range(4) for e_ in range(4)], I32)
                        asc = hx.lload(osc + (mi * 16 + l % 16) * (KCH // 32) + kk * 4, I32)
                        acc[mi] = hx.wmma_mx(av, asc, bv, bs, acc[mi])
                    ring[i] = fb(k0 + fx.min(ks + i + EDL, I32(SPC - 1)))   # (the chunk's last EDL refills: unused)
            hx.bar()   # every wave done with this chunk before the next overwrites it
        for mi in range_constexpr(MT):
            for i in range_constexpr(8):
                r = mi * 16 + (l // 16) * 8 + i
                c["stx"](c["engkv"] + i64(r * EN + n0 + l % 16) * 2, acc[mi][i].to(BF16))
            if fx.const_expr(SH):
                if mi * 16 + (l // 16) * 8 < c["TR"]:
                    for u in range_constexpr(2):
                        v = fx.Vector.from_elements([_pk2(acc[mi][4 * u], acc[mi][4 * u + 1]), c["etag"],
                                                     _pk2(acc[mi][4 * u + 2], acc[mi][4 * u + 3]), c["etag"]], I32)
                        slot = ((mi * 2 + l // 16) * ENT + q) * 32 + (l % 16) * 2 + u
                        for o in range_constexpr(D.TP):
                            if o != c["rank"]:
                                hx.xstore16(c["erecv"][o] + i64(c["rank"] * TPTG() + slot) * 16, v)


@ASTRewriter.transform
def eng_fetch(c, b, r, cc, kvv):
    """(engtp) The gate owner b's kv of (row r, hidden col cc), 5 branches: its own rank's shard from kvv (the local
    engkv loads), another rank's (owner b's 32 cols: rank b // 40's) from that rank's pushes to this rank's receive
    words (c: erecv, etag, rank), polled on their tags (bounded, the stop protocol as moe.recv_owner)."""
    ksrc = b // (160 // D.TP)
    rem = ksrc != c["rank"]
    q0 = (cc - ksrc * (HD5 // D.TP)) // 16
    r8 = r % 8
    eb = c["erecv"] + i64(ksrc * TPTG() + ((r // 8) * ENT + q0) * 32 + (cc % 16) * 2 + r8 // 4) * 16
    gps = [eb + i64(h * ETL * 32 * 16) for h in range(5)]
    et0 = hx.clock()
    egot = hx.ld16_sys_many(gps)
    ebad = I32(0)
    for h in range_constexpr(5):
        ebad = ebad | ((egot[h][1] != c["etag"]) | (egot[h][3] != c["etag"])).select(I32(1), I32(0))
    ebad = rem.select(ebad, I32(0))
    est = I32(0)
    bo_n = fx.Int32(0)
    while (ebad != 0) & (hx.clock() - et0 < fx.Int64(hx.POLL_TICKS)) & (est == fx.Int32(0)):
        hx.s_sleep(0)
        est = hx._stop_due(est, et0, hx.SITE_ENG_FETCH)
        egot = hx.ld16_sys_many(gps)
        ebad = I32(0)
        for h in range_constexpr(5):
            ebad = ebad | ((egot[h][1] != c["etag"]) | (egot[h][3] != c["etag"])).select(I32(1), I32(0))
        bo_n = hx.poll_backoff(bo_n)
    hx._stop_mark((ebad != 0) & (est == fx.Int32(0)))
    hx.poll_fail_w((ebad != 0) & (est == fx.Int32(0)), hx.SITE_ENG_FETCH)   # (cN stopmark)
    hi = (r8 // 2) % 2 == 1
    odd = r % 2 == 1
    wvs = [hi.select(egot[h][2], egot[h][0]) for h in range(5)]
    return [rem.select(odd.select((wvs[h] & I32(-65536)).bitcast(F32), (wvs[h] << 16).bitcast(F32)), kvv[h]) for h in range(5)]


# ---- (engentry) the Engram kv of every Engram layer in the target entry, sharded by TP rank -----------------------------
ED_ENT = 8             # K128 steps of B operands in flight a wave (LDS ring)


def ent_geom(MT, top):
    """(B-ring depth, K128 steps of A per chunk) of the entry kv (stage_engkv_ent) for MT 16-row M tiles. Its LDS is A (RA = 16 MT rows
    x (128 KC + 16) B), their codes (RA x 4 KC), then 8 waves x depth x BST of ring, all below `top` (the helpers' wake word,
    step.HWOFF: a ring past it overwrote the wake word -- 8 deep at MT = 2 ended 34816 B past it, the helpers of the entry kv's CTAs
    woke at once on its garbage, c4 12-03). While A of the whole K (KC = 48 steps) fits: ED_ENT (MT = 1: unchanged) or the largest
    depth dividing the K steps (48) that does. Past it (MT 3: A alone is 295 KB, c8 12-03) A is quantized and consumed in K chunks:
    ED_ENT deep, KC the largest divisor of the K steps (a multiple of the depth) that fits."""
    RA = MT * 16
    NK_ = EK // 128
    ed = ED_ENT
    base = RA * RSF + RA * EG
    while ed > 1 and (base + 8 * ed * BST > top or NK_ % ed != 0):
        ed -= 1
    if base + 8 * ed * BST <= top:
        return ed, NK_
    for ed in range(ED_ENT, 0, -1):
        if NK_ % ed:
            continue
        for kc in range(NK_, 0, -1):
            if NK_ % kc == 0 and kc % ed == 0 and RA * (kc * 128 + 16) + RA * kc * 4 + 8 * ed * BST <= top:
                return ed, kc
    raise AssertionError((MT, top))


def ed_ent(MT, top):
    return ent_geom(MT, top)[0]


def kc_ent(MT, top):
    return ent_geom(MT, top)[1]


RSF = EK + 16          # padded LDS row of the whole A (bank spread)
BRS = 144              # LDS row of a B stage (16 rows x 128 B, padded)
BST = 16 * BRS         # one B stage of a wave
NSLOT = 2              # Engram layers (rows before them: the layer table's rows with lflags ENG_ENTRY)
# (engk2) The entry kv's K loop is one wave's serial chain (EK // 128 = 48 K128 steps over its 16-column tile), so a rank with
# few tiles (ENT small: a wide TP) leaves CTAs idle while that chain runs. Each tile's K is cut in KS parts, one wave each
# (the 8 waves of a CTA = 8 // KS tiles x KS parts), summed in LDS, as long as the CTAs the kv takes stay within
# KV_CTA_BUDGET (the kv's CTAs at one wave a tile: the budget's own width, so a rank with ENT >= 400 tiles keeps KS = 1).
KV_CTA_BUDGET = 100
KS_ENT = 1
while (KS_ENT * 2 <= 8 and (EK // 128) % (KS_ENT * 2 * ED_ENT) == 0 and NSLOT * ENT * (KS_ENT * 2) // 8 <= KV_CTA_BUDGET):
    KS_ENT *= 2
KV_CTAS = NSLOT * ENT * KS_ENT // 8   # CTAs the entry kv takes (stage_engkv_ent's CTA-tasks; the englook / enga CTAs follow)


ENGA_CTAS = NSLOT * 16 * EG // 256   # stage_enga's CTAs: a (slot, row, 32-group) a thread (MT 1: 16 rows a slot)


@ASTRewriter.transform
def stage_enga(c, e0, S):
    """The Engram rows' A for stage_engkv_ent, once (it quantized it in each of the kv's CTAs): thread (CTA b - e0) x 256 + t
    = (slot, row, 32-group) of NSLOT x 16 x EG -- its 32 codes + scale from its column owner's pushes (stage_englook),
    dequantized as ATOM's UVA lookup does (code x 2^(s - 127) -> bf16), quantized to MXFP8 (e8m0_of / q8words; rows
    >= TR: zeros) -> eng8 [slot][row][EK] / engs [slot][row][EG]; the CTA's count (enga_cnt) past its stores."""
    t, b = c["t"], c["b"]
    TR = c["TR"]
    RA = 16
    bb = b - e0
    if (bb >= 0) & (bb < ENGA_CTAS):
        e = bb * 256 + t
        sl = e // (RA * EG)
        r_ = e % (RA * EG)
        row = r_ // EG
        g = r_ % EG
        live = row < TR
        Sd = S(sl)
        col = g // 8
        gq = g % 8
        wb = (col // HPR) * look_words(TR) + ((sl * TR + fx.min(row, TR - 1)) * HPR + col % HPR) * LKW
        lps = [Sd["lmine"] + i64(wb + gq * 4 + k) * 16 for k in range(4)] + [Sd["lmine"] + i64(wb + 32) * 16]
        got = _poll_ll(lps, Sd["ltag"], live)
        sw = (gq < 4).select(got[4][0], got[4][2])
        scl = (((sw >> ((gq % 4) * 8)) & 255) << 23).bitcast(F32)
        fv = [hx.fp8x8_f32([got[k][0], got[k][2]]) for k in range(4)]
        vals = [live.select((fv[k][e_] * scl).to(BF16).to(F32), F32(0.0)) for k in range(4) for e_ in range(8)]
        am = F32(0.0)
        for e_ in range_constexpr(32):
            am = fx.max(am, abs(vals[e_]))
        code = e8m0_of(am)
        words = q8words(vals, inv_pow2(code))
        dst = c["eng8"] + i64((sl * RA + row) * EK + g * 32)
        hx.stx_dev(dst, fx.Vector.from_elements(words[:4], I32))
        hx.stx_dev(dst + i64(16), fx.Vector.from_elements(words[4:], I32))
        hx.stx_dev(c["engs"] + i64((sl * RA + row) * EG + g), code.to(fx.Int8))
        hx.wait_storecnt0()
        hx.bar()
        if t == 0:
            hx.atomic_add(c["enga_cnt"], 1)


@ASTRewriter.transform
def _enga_share(c, Sd, sl, pj, TPL, RA):
    """(cN fixc3 C3a, YF_ENGAW_MIN) kv CTA pj (of the slot's TPL) quantizes its share of the slot's RA x EG (row, 32-group) items,
    item e = (pj x 256 + t) + round x (TPL x 256): stage_enga's body verbatim (its 32 codes + scale from the column owner's pushes,
    dequantized as ATOM's UVA lookup does, quantized to MXFP8 by e8m0_of / q8words; rows >= TR: zeros, code 0) into eng8 / engs at
    the slot's stride RA x EK / RA x EG; the CTA's stores drained, then ONE count on c["enga_cnt"] (the caller waits NSLOT x TPL)."""
    t = c["t"]
    TR = c["TR"]
    for it in range_constexpr((RA * EG + TPL * 256 - 1) // (TPL * 256)):
        e = pj * 256 + t + it * (TPL * 256)
        if e < RA * EG:
            row = e // EG
            g = e % EG
            live = row < TR
            col = g // 8
            gq = g % 8
            wb = (col // HPR) * look_words(TR) + ((sl * TR + fx.min(row, TR - 1)) * HPR + col % HPR) * LKW
            lps = [Sd["lmine"] + i64(wb + gq * 4 + k) * 16 for k in range(4)] + [Sd["lmine"] + i64(wb + 32) * 16]
            got = _poll_ll(lps, Sd["ltag"], live)
            sw = (gq < 4).select(got[4][0], got[4][2])
            scl = (((sw >> ((gq % 4) * 8)) & 255) << 23).bitcast(F32)
            fv = [hx.fp8x8_f32([got[k][0], got[k][2]]) for k in range(4)]
            vals = [live.select((fv[k][e_] * scl).to(BF16).to(F32), F32(0.0)) for k in range(4) for e_ in range(8)]
            am = F32(0.0)
            for e_ in range_constexpr(32):
                am = fx.max(am, abs(vals[e_]))
            code = e8m0_of(am)
            words = q8words(vals, inv_pow2(code))
            dst = c["eng8"] + i64((sl * RA + row) * EK + g * 32)
            hx.stx_dev(dst, fx.Vector.from_elements(words[:4], I32))
            hx.stx_dev(dst + i64(16), fx.Vector.from_elements(words[4:], I32))
            hx.stx_dev(c["engs"] + i64((sl * RA + row) * EG + g), code.to(fx.Int8))
    hx.wait_storecnt0()
    hx.bar()
    if t == 0:
        hx.atomic_add(c["enga_cnt"], 1)


@ASTRewriter.transform
def stage_engkv_ent(c, e0, ncta, EDL, S, KC=None, wide=False):
    """The sharded kv (rank k's ENT 16-column N tiles a layer) of NSLOT Engram layers on the CTAs e0 ..
    e0 + ncta - 1 (the entry's CTAs without a front role): CTA-task j = (slot j // TPL, the tiles (j % TPL) (8 // KS) + w // KS, K part w % KS), one a CTA (TPL = ENT KS / 8).
    A (all of K): the slot's rows from stage_englook's pushes (polled), dequantized to bf16 and quantized in the CTA
    (e8m0_of / q8words per 32-group) into LDS once; the B
    loads come by whole rows into the wave's LDS ring (4 async copies of 4 rows a K128 step: the coalesced ring of the
    entry kv, b64e8aa06), each lane reading its wmma operand back. Stores: the slot's engkv (slot s at engkv + s T EN 2)
    and the self-tagged pushes to the peers (the slot's receive words, eng_fetch's layout). S: per-slot dicts (traced
    pointers / tags): engw engws erecv etag lmine ltag (S(slot), slot a traced i32). The kv bits are those of the replicated
    kv (an MXFP8 GEMM of the quantized rows, f32 accumulation in K order).
    wide (cN fixc3 C3a, YF_ENGAW_MIN; MT > 1 only, default off: no code of it is traced): the slot's A is quantized ONCE, spread over the
    slot's TPL kv CTAs (_enga_share: stage_enga's arithmetic, rows RA = 16 MT, slot stride RA x EK), counted on c["enga_cnt"] (NSLOT x TPL
    producers), and each kv CTA reads its A chunks back from eng8 / engs by async copies (aload) instead of quantizing all RA x EG
    groups itself (quant)."""
    t, b, w, l, MT, sm = c["t"], c["b"], c["w"], c["l"], c["MT"], c["sm"]
    TR = c["TR"]
    rank = c["rank"]
    RA = MT * 16
    NK = EK // 128
    KC = NK if KC is None else KC       # (c8) K128 steps of A resident a chunk (NK: the whole K, MT <= 2)
    RSC = KC * 128 + 16                 # (padded LDS row of A's chunk; KC = NK: RSF)
    EGC = KC * 4                        # (codes a row a chunk; KC = NK: EG)
    oa = sm
    osc = sm + RA * RSC
    ob = osc + RA * EGC + w * (EDL * BST)
    obw = ob + (l // 8) * BRS + (l % 8) * 16
    obr = ob + (l % 16) * BRS + (l // 16) * 16
    KS = KS_ENT                         # (engk2) K parts a tile (one wave each)
    assert KS == 1 or MT == 1, ("engram entry kv: the K-part cut (engk2) is not combined with the MT > 1 rows / K chunks", KS, MT)
    NKP = NK // KS                      # K128 steps a wave
    assert NKP % EDL == 0, (NKP, EDL)
    TPL = ENT * KS // 8                 # CTA-tasks a slot
    RAL = TR if MT == 1 else RA         # (eks2) A rows copied from eng8 (the rest: zeros written in LDS)
    bb = b - e0
    if (bb >= 0) & (bb < NSLOT * TPL) & (bb < ncta):
        sl = bb // TPL
        Sd = S(sl)   # (the slot's pointers / tag loaded for this CTA's slot only: fewer live scalars)
        engw, engws, etag, erecv = Sd["engw"], Sd["engws"], Sd["etag"], Sd["erecv"]
        engkv = c["engkv"] + i64(sl * (T * EN * 2))
        if fx.const_expr(KS == 1):
            q = (bb % TPL) * 8 + w
            kb0 = 0
        else:   # (engk2) wave w = tile w // KS, K part w % KS of the CTA's 8 // KS tiles
            q = (bb % TPL) * (8 // KS) + w // KS
            kb0 = (w % KS) * NKP
        n0 = (q // ETL) * HD5 + (rank * ETL + q % ETL) * 16
        bsrc = engw + i64(n0 + l // 8) * EK + i64((l % 8) * 16)
        bsc = engws + i64(((n0 + l % 16) // 32) * EG)

        def fbl(k, slot):
            for cc in range_constexpr(4):
                hx.async_to_lds_b128(bsrc + i64(cc * 4 * EK) + i64(k * 128), obw + slot * BST + cc * 4 * BRS)

        def fsc(k):
            return hx.gload(bsc + i64(k * 4), I32, align=4)

        for i in range_constexpr(EDL):   # the first EDL steps' B rows in flight while A is quantized
            fbl(kb0 + i, i)
        sring = [fsc(kb0 + i) for i in range(EDL)]
        if fx.const_expr(wide):   # (cN fixc3 C3a) this CTA's share of the slot's A quantization, then the count of every producer
            assert MT > 1 and KS == 1 and KC % 4 == 0, ("engram entry kv: engaw needs MT > 1, KS = 1, KC % 4 = 0", MT, KS, KC)
            _enga_share(c, Sd, sl, bb % TPL, TPL, RA)
            if t == 0:
                hx.wait_count(c["enga_cnt"], I32(NSLOT * TPL), 4)
            hx.bar()
        if fx.const_expr(MT == 1):
            # A (the slot's RA x EK MXFP8 rows + their e8m0 codes, stage_enga's, quantized once for every CTA) -> LDS, past
            # the producers' count (one waiter a CTA, then acquire)
            if t == 0:
                hx.wait_count(c["enga_cnt"], I32(ENGA_CTAS), 4)
            hx.bar()
            a8 = c["eng8"] + i64(sl * RA * EK)
            as_ = c["engs"] + i64(sl * RA * EG)
            for it in range_constexpr((RAL * EK // 16 + 255) // 256):   # the codes: 16 B chunks, each row padded to RSF in LDS
                u = t + it * 256
                if u < RAL * EK // 16:
                    hx.async_to_lds_b128(a8 + i64(u) * 16, oa + (u // (EK // 16)) * RSF + (u % (EK // 16)) * 16)
            if fx.const_expr(RAL < RA):   # (eks2) the dead rows (>= TR: eng8's zeros) written as zeros, not copied
                zq = fx.Vector.from_elements([I32(0)] * 4, I32)
                for it in range_constexpr(((RA - RAL) * (RSF // 16) + 255) // 256):
                    u = t + it * 256
                    if u < (RA - RAL) * (RSF // 16):
                        hx.lstore(oa + RAL * RSF + u * 16, zq)
                if t < (RA - RAL) * EG // 16:
                    hx.lstore(osc + RAL * EG + t * 16, zq)
            if t < RAL * EG // 16:
                hx.async_to_lds_b128(as_ + i64(t) * 16, osc + t * 16)
            hx.wait_asynccnt0()   # (the first EDL B steps' copies as well: the K loop's counts start from zero)
            hx.bar()
        acc = [fx.Vector.filled(8, 0.0, F32) for _ in range(MT)]

        def quant(ch):   # (MT > 1: the rows quantized in each CTA) A's K chunk ch (KC 128-column steps = GC 32-groups a row)
            GC = KC * 4
            for it in range((RA * GC + 255) // 256):   # RA rows x GC 32-groups (rows >= TR: zeros, code 0)
                e = t + it * 256
                if e < RA * GC:
                    row = e // GC
                    gl = e % GC
                    g = ch * GC + gl
                    live = row < TR
                    # the group's 32 codes + scale from its column owner's pushes (stage_englook), dequantized as ATOM's UVA
                    # lookup does (code x 2^(s - 127) -> bf16): the staged row's exact values
                    col = g // 8
                    gq = g % 8
                    wb = (col // HPR) * look_words(TR) + ((sl * TR + fx.min(row, TR - 1)) * HPR + col % HPR) * LKW
                    lps = [Sd["lmine"] + i64(wb + gq * 4 + k) * 16 for k in range(4)] + [Sd["lmine"] + i64(wb + 32) * 16]
                    got = _poll_ll(lps, Sd["ltag"], live)
                    sw = (gq < 4).select(got[4][0], got[4][2])
                    scl = (((sw >> ((gq % 4) * 8)) & 255) << 23).bitcast(F32)
                    fv = [hx.fp8x8_f32([got[k][0], got[k][2]]) for k in range(4)]
                    vals = [live.select((fv[k][e_] * scl).to(BF16).to(F32), F32(0.0)) for k in range(4) for e_ in range(8)]
                    am = F32(0.0)
                    for e_ in range_constexpr(32):
                        am = fx.max(am, abs(vals[e_]))
                    code = e8m0_of(am)
                    words = q8words(vals, inv_pow2(code))
                    hx.lstore(oa + row * RSC + gl * 32, fx.Vector.from_elements(words[:4], I32))
                    hx.lstore(oa + row * RSC + gl * 32 + 16, fx.Vector.from_elements(words[4:], I32))
                    hx.lstore(osc + row * EGC + gl, code.to(fx.Int8))
            hx.bar()
        def aload(ch):   # (cN fixc3 C3a) A's K chunk ch from eng8 / engs (the slot's rows, quantized once by _enga_share): async copies, rows at the LDS row stride RSC
            c16 = KC * 128 // 16   # 16 B pieces a row of the chunk
            n16 = EGC // 16        # its code pieces a row
            a8 = c["eng8"] + i64(sl * RA * EK)
            as_ = c["engs"] + i64(sl * RA * EG)
            for it in range_constexpr((RA * c16 + 255) // 256):
                u = t + it * 256
                if u < RA * c16:
                    hx.async_to_lds_b128(a8 + i64((u // c16) * EK + ch * KC * 128 + (u % c16) * 16), oa + (u // c16) * RSC + (u % c16) * 16)
            for it in range_constexpr((RA * n16 + 255) // 256):
                u = t + it * 256
                if u < RA * n16:
                    hx.async_to_lds_b128(as_ + i64((u // n16) * EG + ch * EGC + (u % n16) * 16), osc + (u // n16) * EGC + (u % n16) * 16)
            hx.wait_asynccnt0()   # (the B ring's copies in flight as well: the K loop's counts then start from zero, as the MT = 1 form's)
            hx.bar()

        if fx.const_expr(MT == 1 or KC == NK):   # (c8) A of the whole K in LDS (MT <= 2); MT > 1: the rows quantized in each CTA first
            if fx.const_expr(MT > 1):
                if fx.const_expr(wide):
                    aload(0)
                else:
                    quant(0)
            for ks in range(0, NKP, EDL):
                for i in range_constexpr(EDL):
                    kk = (ks + i) if KS == 1 else (kb0 + ks + i)
                    rocdl.s_wait_asynccnt((EDL - 1) * 4)
                    bp = [hx.lload(obr + i * BST + cc * 32, I32, 4) for cc in range(4)]
                    bv = fx.Vector.from_elements([bp[cc][e_] for cc in range(4) for e_ in range(4)], I32)
                    bs = sring[i]
                    for mi in range_constexpr(MT):
                        ar = oa + (mi * 16 + l % 16) * RSC + kk * 128 + (l // 16) * 16
                        parts = [hx.lload(ar + cc * 32, I32, 4) for cc in range(4)]
                        av = fx.Vector.from_elements([parts[cc][e_] for cc in range(4) for e_ in range(4)], I32)
                        asc = hx.lload(osc + (mi * 16 + l % 16) * EGC + kk * 4, I32)
                        acc[mi] = hx.wmma_mx(av, asc, bv, bs, acc[mi])
                    llvm.inline_asm(None, [], "s_wait_dscnt 0x0", "", has_side_effects=True)
                    kn = fx.min(kk + EDL, I32(NK - 1) if KS == 1 else (kb0 + (NKP - 1)))
                    fbl(kn, i)
                    sring[i] = fsc(kn)
        else:   # (c8) A in K chunks: every wave leaves a chunk (s_wait_dscnt 0 per step) before the next one overwrites it
            for ch in range_constexpr(NK // KC):   # (c16) unrolled: with the runtime loop's index variable ch the quantize's e8m0 arithmetic did not build (TR 96: 6 chunks; TR 36/48 never get here)
                if fx.const_expr(wide):
                    aload(ch)
                else:
                    quant(ch)
                for ks in range(ch * KC, ch * KC + KC, EDL):
                    for i in range_constexpr(EDL):
                        kk = ks + i
                        rocdl.s_wait_asynccnt((EDL - 1) * 4)
                        bp = [hx.lload(obr + i * BST + cc * 32, I32, 4) for cc in range(4)]
                        bv = fx.Vector.from_elements([bp[cc][e_] for cc in range(4) for e_ in range(4)], I32)
                        bs = sring[i]
                        for mi in range_constexpr(MT):
                            ar = oa + (mi * 16 + l % 16) * RSC + (kk - ch * KC) * 128 + (l // 16) * 16
                            parts = [hx.lload(ar + cc * 32, I32, 4) for cc in range(4)]
                            av = fx.Vector.from_elements([parts[cc][e_] for cc in range(4) for e_ in range(4)], I32)
                            asc = hx.lload(osc + (mi * 16 + l % 16) * EGC + (kk - ch * KC) * 4, I32)
                            acc[mi] = hx.wmma_mx(av, asc, bv, bs, acc[mi])
                        llvm.inline_asm(None, [], "s_wait_dscnt 0x0", "", has_side_effects=True)
                        for mi in range_constexpr(MT):   # each step's WMMAs stay in the step (hx.opaque_v8: else sunk to the stores, every fragment spilled)
                            acc[mi] = hx.opaque_v8(acc[mi])
                        kn = fx.min(kk + EDL, I32(NK - 1))
                        fbl(kn, i)
                        sring[i] = fsc(kn)
                hx.bar()
        hx.wait_asynccnt0()
        if fx.const_expr(KS > 1):
            # (engk2) the K parts of a tile summed in part order in LDS: each wave's own ring (idle past its loop: its copies
            # landed above) holds its partial, the part-0 wave adds the others' (f32)
            for mi in range_constexpr(MT):
                hx.lstore(ob + (mi * 32 + l) * 32, acc[mi])
            hx.bar()
            for pj in range_constexpr(1, KS):
                for mi in range_constexpr(MT):
                    pv = hx.lload(ob + pj * (EDL * BST) + (mi * 32 + l) * 32, F32, 8)
                    acc[mi] = fx.Vector.from_elements([acc[mi][e] + pv[e] for e in range(8)], F32)

        def fin():   # the tile's stores and pushes (the part-0 wave's, when the K is cut)
            for mi in range_constexpr(MT):
                for i in range_constexpr(8):
                    r = mi * 16 + (l // 16) * 8 + i
                    c["stx"](engkv + i64(r * EN + n0 + l % 16) * 2, acc[mi][i].to(BF16))
                if mi * 16 + (l // 16) * 8 < TR:
                    for u in range_constexpr(2):
                        v = fx.Vector.from_elements([_pk2(acc[mi][4 * u], acc[mi][4 * u + 1]), etag,
                                                     _pk2(acc[mi][4 * u + 2], acc[mi][4 * u + 3]), etag], I32)
                        slot = ((mi * 2 + l // 16) * ENT + q) * 32 + (l % 16) * 2 + u
                        for o in range_constexpr(D.TP):
                            if o != rank:
                                hx.xstore16(erecv[o] + i64(rank * TPTG() + slot) * 16, v)

        if fx.const_expr(KS > 1):
            if w % KS == 0:
                fin()
        else:
            fin()


# ---- (englook) the Engram rows' hash and host-table lookup in the target entry ------------------------------------------
# What ATOM's staging did on its side stream before the launch (hashing.engram_snapshot_indices on the step's snapshot,
# uva.uva_gather_into of this rank's hash columns, the TP all-gather), done by idle entry CTAs: a wave a (slot, row,
# column of this rank) hashes the row's n-grams (the snapshot the preparation graph still writes: EngramStaging._snapshot),
# reads the column's table row from the page-locked host shard (UVA: 256 e4m3 codes + 8 e8m0 scales) and pushes it raw,
# as LL words, to every rank's receive half (itself included); the entry kv's A loop polls them (the dequantization there).
NGR = 4                # n-gram length (the token and 3 before it)
NHC = 8                # hash columns a lookback length
NCOL = (NGR - 1) * NHC # 24 hash columns ("heads")
HPR = NCOL // D.TP        # columns a TP rank (its host shard)
LKW = 33               # LL words a (row, column): 32 code words of 8 B, then the 8 scale bytes
LW = 64                # int64 words a slot in englook (runner._englook fills them once)
LW_MULT, LW_SIZE, LW_OFF, LW_PAD, LW_ROW0, LW_WP, LW_SP, LW_SNAP = 0, 4, 28, 52, 53, 54, 55, 56
LOOK_OFF_C1 = D.RECV_SLOTS * D.TP_TG * 16 + 4 * D.TP * 48 * 96 * 16 + (64 << 10)   # bytes into a receive half at TR <= 16: past tail.SOFF2's Markov words
LOOK_END_C1 = D.RECV_SLOTS * D.TP_TG * 16 + D.RECV_TAIL                            # the half's end at TR <= 16 (step.RECV_HALF)
LOOK_OFF, LOOK_END = LOOK_OFF_C1, LOOK_END_C1   # (the TP8 head's names for the c1-size values: step.py's c1 layout asserts)


def look_off():
    return D.RECV_SLOTS * TPTG() * 16 + LOOK_OFF_REL()   # bytes into a receive half: past tail.SOFF2's Markov words (rows.LOOK_OFF_REL: grows with SERVE_MAX_ROWS)


def look_end():
    return D.RECV_SLOTS * TPTG() * 16 + TAIL_BYTES()


def look_words(TR):
    """LL words a source rank's pushes take in a receive half."""
    return NSLOT * TR * HPR * LKW


def look_ok(TR):
    """The pushes of TR rows fit the receive half's free tail (TR <= 32: every served width, runner.MAX_STEP_ROWS = 6)."""
    return look_off() + D.TP * look_words(TR) * 16 <= look_end()


@ASTRewriter.transform
def _poll_ll(ptrs, tag, want):
    """16-byte LL words {d0, tag, d1, tag} at ptrs, polled until every one carries tag (want False: no wait, the loads
    as they are); bounded, the stop protocol as eng_fetch."""
    t0 = hx.clock()
    got = hx.ld16_sys_many(ptrs)
    bad = I32(0)
    for k in range_constexpr(len(ptrs)):
        bad = bad | ((got[k][1] != tag) | (got[k][3] != tag)).select(I32(1), I32(0))
    bad = want.select(bad, I32(0))
    st = I32(0)
    bo_n = fx.Int32(0)
    while (bad != 0) & (hx.clock() - t0 < fx.Int64(hx.POLL_TICKS)) & (st == fx.Int32(0)):
        hx.s_sleep(0)
        st = hx._stop_due(st, t0, hx.SITE_ENG_POLL)
        got = hx.ld16_sys_many(ptrs)
        bad = I32(0)
        for k in range_constexpr(len(ptrs)):
            bad = bad | ((got[k][1] != tag) | (got[k][3] != tag)).select(I32(1), I32(0))
        bo_n = hx.poll_backoff(bo_n)
    hx._stop_mark((bad != 0) & (st == fx.Int32(0)))
    hx.poll_fail_w((bad != 0) & (st == fx.Int32(0)), hx.SITE_ENG_POLL)   # (cN stopmark)
    return got


@ASTRewriter.transform
def stage_englook(c, e0, ncta, S):
    """Wave task q = (CTA b - e0) x 8 + wave over NSLOT x TR x HPR (slot, row, this rank's column hl): the column's row id
    (hashing._engram_hash_kernel, SNAPSHOT: the lookbacks latch at DEAD -1 to the pad id, rolling = XOR of id x multiplier,
    id = rolling % size + offset (remsi, as Triton's), a padded row -2: no read, zeros), its 256 codes (lane l: bytes
    8l..8l+7) and 8 scales from the host shard (rows from LW_ROW0), pushed to the 4 ranks' receive halves: word ((slot TR
    + row) HPR + hl) LKW + l of this rank's source block (lane 0 also the scale word, + 32). S(slot): englook (the slot's
    int64 words), lrecv (the 4 ranks' look bases this step), ltag."""
    t, b, w, l = c["t"], c["b"], c["w"], c["l"]
    TR, rank = c["TR"], c["rank"]
    NIT = -(-NSLOT * TR * HPR // (8 * ncta))   # (c4+) englook tasks past 8 ncta (TR > 40): one more round of the wave tasks each
    for it_ in range_constexpr(NIT):
        q = w * ncta + (b - e0) if it_ == 0 else w * ncta + (b - e0) + it_ * 8 * ncta   # (engv2h) one or two waves a CTA over the englook CTAs
        if (b >= e0) & (b < e0 + ncta) & (q < NSLOT * TR * HPR):
            sl = q // (TR * HPR)
            rem = q % (TR * HPR)
            row = rem // HPR
            hl = rem % HPR
            col = hl + rank * HPR
            Sd = S(sl)
            P = Sd["englook"]
            snap = hx.gload(P + i64(LW_SNAP * 8), fx.Int64)
            zs = [hx.gload(snap + i64(row * NGR + k) * 8, fx.Int64) for k in range(NGR)]
            pad = hx.gload(P + i64(LW_PAD * 8), fx.Int64)
            blocked = zs[0] == fx.Int64(-1)
            roll = blocked.select(pad, zs[0]) * hx.gload(P + i64(LW_MULT * 8), fx.Int64)
            rolls = [roll]
            for k in range_constexpr(1, NGR):
                blocked = blocked | (zs[k] == fx.Int64(-1))
                roll = roll ^ (blocked.select(pad, zs[k]) * hx.gload(P + i64((LW_MULT + k) * 8), fx.Int64))
                rolls.append(roll)
            nl = col // NHC + 1
            rolling = (nl == 1).select(rolls[1], (nl == 2).select(rolls[2], rolls[3]))
            size = hx.gload(P + i64(LW_SIZE + col) * 8, fx.Int64)
            off = hx.gload(P + i64(LW_OFF + col) * 8, fx.Int64)
            padded = zs[0] == fx.Int64(-2)
            local = padded.select(fx.Int64(0), rolling % size + off - hx.gload(P + i64(LW_ROW0 * 8), fx.Int64))
            cw = hx.gload(hx.gload(P + i64(LW_WP * 8), fx.Int64) + local * 256 + i64(l * 8), I32, 2)
            sw = hx.gload(hx.gload(P + i64(LW_SP * 8), fx.Int64) + local * 8, I32, 2)
            z = I32(0)
            tag = Sd["ltag"]
            v = fx.Vector.from_elements([padded.select(z, cw[0]), tag, padded.select(z, cw[1]), tag], I32)
            vs = fx.Vector.from_elements([padded.select(z, sw[0]), tag, padded.select(z, sw[1]), tag], I32)
            wi = rank * look_words(TR) + ((sl * TR + row) * HPR + hl) * LKW
            for o in range_constexpr(D.TP):
                hx.xstore16(Sd["lrecv"][o] + i64(wi + l) * 16, v)
                if l == 0:
                    hx.xstore16(Sd["lrecv"][o] + i64(wi + 32) * 16, vs)
