# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) pull request 4540 at
# e136fee24, MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/gfx1250/kernels/prep.py
# ruff: noqa
# fmt: off
"""The step's inputs in one launch, ahead of the target launch on its stream: the values ``inputs.fill_step`` defines
(that function is their reference on the host; check mode holds this launch against it), from vLLM's own step tensors.

    CTA 0   the rows (one a thread): position, token, window (kmeta: first position, length, the request's block-table
            row, -), the scorer's request row (ibat) and visible compressed rows of the two ratios (vis1 / vis2); the
            pad rows' empty windows; the drafts the verify compares (dids); each request's compressor state block
            (the first block of its row of each state cache's block table)
    CTA 1   the draft context's RoPE rows (vLLM's cos_sin_cache: a position's 32 cos, then its 32 sin)
    CTA 2   the compress / write plans of the two ratios (-1 first, then the kept rows in order by one thread)
    CTA 3   the sampling words, from the page-locked host rows
    CTA 4   Engram's lookback snapshot [row][ngram] (int64): the compressed id of the row's token and of the ngram - 1
            before it -- the step's own tokens, then the runner's lookback window (vLLM's NgramHashState.forward; the
            target entry hashes it and looks the rows up, engram.stage_englook). -1: a position before the request's
            first or an image token (the n-gram is blocked from there on), the pad id: a token the window does not
            hold; a row whose own token is an image token is -2 (no lookup: its Engram output is zero, as its masked
            gate's)
    all     the hand-off counters and sums of squares zeroed, the Markov maxima at INT64_MIN

The pointers come from one int64 table (``keys``), filled by the host when an address changes; the sizes are the
build's."""
from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.typing import Int64

from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import device as hx
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import dims as D

I32, I64 = fx.Int32, fx.Int64
NCTA, THREADS = 16, 256
WORDS = 4   # attention.KMETA
RATIOS = (1, 2)   # the compression ratios of the plans (vis1 / cp1 / wp1, then vis2 / cp2 / wp2)


def keys(nstate):
    """The pointer table's names, in order. ring<i> / rstr<i> / slots<i>: state cache i's block table, its words a
    request, and the step buffer of its requests' state blocks; look / lstr: the lookback window and its words a
    request."""
    return ("pos ids breq rpos tids dids kmeta ibat vis1 vis2 cp1 wp1 cp2 wp2 rope ctxcos ctxsin spsrc spdst cnt ss "
            "mbest tmap look lstr snap").split() + [f"{k}{i}" for i in range(nstate) for k in ("ring", "rstr", "slots")]


def _i32(p, i):
    return hx.gload(p + I64(i) * 4, I32)


def _i64(p, i):
    return hx.gload(p + I64(i) * 8, I64)


def build(rows_per_request, extra_write, cap, nstate, ngram, depth, pad_id, dead_token, ncnt, nss, nmbest, nsp):
    """The launcher. cap: the step buffers' rows (plans, kmeta, ibat); nstate: compressor state caches; ngram / depth:
    the Engram n-gram length and the lookback window's columns; pad_id: the compressed pad id; dead_token: the image
    token; ncnt / nss / nsp: 4-byte words of the hand-off counters, the sums of squares and the sampling rows;
    nmbest: 8-byte words of the Markov maxima."""
    ROWS = rows_per_request
    RA, RB = RATIOS
    KEYS = keys(nstate)
    keyed = (ROWS, extra_write, cap, nstate, ngram, depth, pad_id, dead_token, ncnt, nss, nmbest, nsp)
    assert cap <= THREADS and 0 < depth and ngram - 1 <= depth

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def body(tab: Int64, n: fx.Int32, req: fx.Int32):
        _ = keyed
        t = hx.opaque_v(fx.thread_idx.x)
        b = hx.opaque_s(fx.block_idx.x)

        def P(name):
            return hx.gload(tab + I64(KEYS.index(name) * 8), I64)

        pos = P("pos")
        ids = P("ids")
        breq = P("breq")
        if b == 0:
            kmeta = P("kmeta")
            ibat = P("ibat")
            if t < n:
                p = _i64(pos, t)
                q = _i32(breq, t)
                first = fx.max(p - I64(D.WINDOW - 1), I64(0))
                hx.gstore(kmeta + I64(t * WORDS) * 4, first.to(I32))
                hx.gstore(kmeta + I64(t * WORDS + 1) * 4, (p + I64(1) - first).to(I32))
                hx.gstore(kmeta + I64(t * WORDS + 2) * 4, q)
                hx.gstore(kmeta + I64(t * WORDS + 3) * 4, I32(0))
                hx.gstore(P("rpos") + I64(t) * 8, p)
                hx.gstore(P("tids") + I64(t) * 4, _i32(ids, t))
                hx.gstore(ibat + I64(t) * 4, q)
                hx.gstore(P("vis1") + I64(t) * 4, ((p + I64(1)) // I64(RA)).to(I32))
                hx.gstore(P("vis2") + I64(t) * 4, ((p + I64(1)) // I64(RB)).to(I32))
            if (t >= n) & (t < cap):   # the pad rows: no window, no scorer row
                for u in range_constexpr(WORDS):
                    hx.gstore(kmeta + I64(t * WORDS + u) * 4, I32(0))
                hx.gstore(ibat + I64(t) * 4, I32(-1))
            if t < req * (ROWS - 1):
                hx.gstore(P("dids") + I64(t) * 4, _i32(ids, (t // (ROWS - 1)) * ROWS + 1 + t % (ROWS - 1)))
            if t < req:
                for s in range_constexpr(nstate):
                    blk = _i32(P(f"ring{s}"), I64(t) * P(f"rstr{s}"))
                    hx.gstore(P(f"slots{s}") + I64(t) * 4, blk)
        if b == 1:   # the draft context's RoPE rows (f32: the table's 32 cos, then 32 sin a position)
            rope = P("rope")
            half = D.RCS // 2
            for k0 in range_constexpr(0, cap * half, THREADS):
                k = t + k0
                if k < n * half:
                    src = _i64(pos, k // half) * I64(D.RCS) + I64(k % half)
                    hx.gstore(P("ctxcos") + I64(k) * 4, hx.gload(rope + src * 4, fx.Float32))
                    hx.gstore(P("ctxsin") + I64(k) * 4, hx.gload(rope + (src + I64(half)) * 4, fx.Float32))
        if b == 2:   # the plans: every row -1, then the kept rows [row, request, position, window] in order
            pls = [P("cp1"), P("wp1"), P("cp2"), P("wp2")]
            for f0 in range_constexpr(0, 4 * cap, THREADS):
                f = t + f0
                if f < 4 * cap:
                    for z in range_constexpr(4):
                        hx.gstore(pls[z] + I64(f) * 4, I32(-1))
            hx.wait_storecnt0()
            hx.bar()
            if t == 0:
                plans = [(RA, pls[0], pls[1]), (RB, pls[2], pls[3])]
                for z in range_constexpr(2):
                    R, cp, wp = plans[z]
                    ci = I32(0)
                    wi = I32(0)
                    for i_ in range(n):
                        i = I32(i_)
                        p = _i64(pos, i).to(I32)
                        j = i % ROWS
                        end = p - j + ROWS   # the request's end: its rows are consecutive positions
                        cm = ((p + I32(1)) % I32(R)) == I32(0)
                        wm = (p + I32(R + extra_write)) >= end
                        rec = [i, _i32(breq, i), p, fx.max(I32(R - 1) - j, I32(0))]
                        if cm & (ci < I32(cap)):
                            for u in range_constexpr(4):
                                hx.gstore(cp + I64(ci * 4 + u) * 4, rec[u])
                        if wm & (wi < I32(cap)):
                            for u in range_constexpr(4):
                                hx.gstore(wp + I64(wi * 4 + u) * 4, rec[u])
                        ci = ci + cm.select(I32(1), I32(0))
                        wi = wi + wm.select(I32(1), I32(0))
        if b == 3:   # the sampling words (f32), from the page-locked host rows
            spsrc = P("spsrc")
            spdst = P("spdst")
            for k0 in range_constexpr(0, nsp, THREADS):
                k = t + k0
                if k < nsp:
                    hx.gstore(spdst + I64(k) * 4, hx.gload(spsrc + I64(k) * 4, fx.Float32))
        if b == 4:   # Engram's lookback snapshot
            if t < n:
                tmap = P("tmap")
                look = P("look")
                local = t % ROWS
                q = _i32(breq, t)
                p = _i64(pos, t)
                lrow = look + I64(q) * P("lstr") * 4
                for shift in range_constexpr(ngram):
                    inb = local >= I32(shift)   # the step's own token
                    tok = _i32(ids, inb.select(t - I32(shift), I32(0)))
                    col = fx.min(fx.max(I32(shift - 1) - local, I32(0)), I32(depth - 1))
                    wt = _i32(lrow, col)
                    known = (I32(shift - 1) - local < I32(depth)) & (wt >= I32(0))
                    src = inb.select(tok, fx.max(wt, I32(0)))
                    cv = (src == I32(dead_token)).select(I64(-1), hx.gload(tmap + I64(src) * 4, I32).to(I64))
                    v = (inb | known).select(cv, I64(pad_id))
                    v = (p < I64(shift)).select(I64(-1), v)
                    if fx.const_expr(shift == 0):
                        v = (tok == I32(dead_token)).select(I64(-2), v)
                    hx.gstore(P("snap") + (I64(t) * I64(ngram) + I64(shift)) * 8, v)
        g = b * THREADS + t
        cnt = P("cnt")
        ss = P("ss")
        mbest = P("mbest")
        for s in range_constexpr(0, ncnt, NCTA * THREADS):
            if s + g < ncnt:
                hx.gstore(cnt + I64(s + g) * 4, I32(0))
        for s in range_constexpr(0, nss, NCTA * THREADS):
            if s + g < nss:
                hx.gstore(ss + I64(s + g) * 4, I32(0))
        for s in range_constexpr(0, nmbest, NCTA * THREADS):
            if s + g < nmbest:
                hx.gstore(mbest + I64(s + g) * 8, I64(-9223372036854775808))

    @flyc.jit
    def launch(tab: Int64, n: fx.Int32, req: fx.Int32, stream: fx.Stream = fx.Stream(None)):
        _ = keyed
        body(tab, n, req).launch(grid=(NCTA,), block=(THREADS,), smem=0, stream=stream)

    return launch
