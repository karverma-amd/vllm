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
build's.

A ``state`` build takes the positions, the tokens and the lookback window from vLLM's request states instead of from the
step tensors, as vLLM's own launches derive them for a decode step (``prepare_pos_seq_lens``,
``combine_sampled_and_draft_tokens``, the model state's lookback gather), and writes those step tensors too:

    request q of the batch: its state row r = idx[q], its computed tokens nc = nct[r]   (r * astr < 2^31: the host checks)
    row t (request t // ROWS, row j = t % ROWS of it): position nc + j; token: the last sampled one (last[r]) at j = 0,
            else draft j - 1 (drf[r][j - 1])
    lookback column c of request q: atok[r][nc - 1 - c], -1 before the request's first token
    CTA 5   vLLM's positions, input ids, sequence lengths (nc + ROWS) and lookback window"""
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


# a ``state`` build's pointers, past every other: the batch's index map [requests] i64, the request states' computed
# tokens [max] i32, last sampled tokens [max][1] i64, draft tokens [max][dstr] i64 and token history [max][astr] i32
# (dstr / astr: words a request), and vLLM's sequence lengths [requests] i32
STATE_KEYS = ("idx", "nct", "last", "drf", "dstr", "atok", "astr", "seql")


def keys(nstate, state=False):
    """The pointer table's names, in order. ring<i> / rstr<i> / slots<i>: state cache i's block table, its words a
    request, and the step buffer of its requests' state blocks; look / lstr: the lookback window and its words a
    request. state: with ``STATE_KEYS`` (appended: the other names keep their places)."""
    return (("pos ids breq rpos tids dids kmeta ibat vis1 vis2 cp1 wp1 cp2 wp2 rope ctxcos ctxsin spsrc spdst cnt ss "
             "mbest tmap look lstr snap").split() + [f"{k}{i}" for i in range(nstate) for k in ("ring", "rstr", "slots")]
            + (list(STATE_KEYS) if state else []))


def _i32(p, i):
    return hx.gload(p + I64(i) * 4, I32)


def _i64(p, i):
    return hx.gload(p + I64(i) * 8, I64)


def build(rows_per_request, extra_write, cap, nstate, ngram, depth, pad_id, dead_token, ncnt, nss, nmbest, nsp,
          state=False):
    """The launcher. cap: the step buffers' rows (plans, kmeta, ibat); nstate: compressor state caches; ngram / depth:
    the Engram n-gram length and the lookback window's columns; pad_id: the compressed pad id; dead_token: the image
    token; ncnt / nss / nsp: 4-byte words of the hand-off counters, the sums of squares and the sampling rows;
    nmbest: 8-byte words of the Markov maxima. state: the positions, tokens and lookback window from vLLM's request
    states (the module's docstring)."""
    ROWS = rows_per_request
    RA, RB = RATIOS
    state = bool(state)
    KEYS = keys(nstate, state)
    keyed = (ROWS, extra_write, cap, nstate, ngram, depth, pad_id, dead_token, ncnt, nss, nmbest, nsp) + (("state",) if state else ())
    assert cap <= THREADS and 0 < depth and ngram - 1 <= depth

    # (a state build) every index of its loads is a 32-bit lane value behind opaque_v: with a wave-uniform or a 64-bit
    # index LLVM selects a scaled-offset global load on a 64-bit VGPR address, which gfx1250 rejects ("scale_offset is not
    # supported for this instruction"; kernels/compressor.py stage_crow) -- also for the plan loop's scalar row index,
    # whose base pointer a state build keeps in VGPRs (_ix). The plain build's code is unchanged (_ix: identity).
    _ix = hx.opaque_v if state else (lambda x: x)

    def _sources(P, pos, ids):
        """(plain python, traced inside the body) The rows' positions and tokens, the lookback window's words and a
        request's computed tokens: from the step tensors, or (a state build) from vLLM's request states."""
        if not state:
            return (lambda i: _i64(pos, i)), (lambda i: _i32(ids, i)), (lambda q, col, lrow: _i32(lrow, col)), None
        sidx, snct = P("idx"), P("nct")

        def row_of(q):   # request q's row of the request states
            return hx.opaque_v(_i64(sidx, hx.opaque_v(q)).to(I32))

        def nc_of(q):   # request q's computed tokens (i32)
            return _i32(snct, row_of(q))

        def pos_at(i):
            return hx.opaque_v(nc_of(i // ROWS) + i % ROWS).to(I64)

        def id_at(i):
            r = row_of(i // ROWS)
            j = i % ROWS
            drafted = _i64(P("drf"), hx.opaque_v(r * P("dstr").to(I32) + fx.max(j - I32(1), I32(0)))).to(I32)
            return hx.opaque_v((j == I32(0)).select(_i64(P("last"), r).to(I32), drafted))

        def look_at(q, col, lrow):   # (q: the request of the batch)
            at = nc_of(q) - I32(1) - col
            tok = _i32(P("atok"), hx.opaque_v(row_of(q) * P("astr").to(I32) + fx.max(at, I32(0))))
            return hx.opaque_v((at >= I32(0)).select(tok, I32(-1)))

        return pos_at, id_at, look_at, nc_of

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
        pos_at, id_at, look_at, nc_of = _sources(P, pos, ids)
        if fx.const_expr(state):
            if b == 5:   # vLLM's own step tensors, as its launches fill them
                if t < n:
                    hx.gstore(pos + I64(t) * 8, pos_at(t))
                    hx.gstore(ids + I64(t) * 4, id_at(t))
                if t < req:
                    hx.gstore(P("seql") + I64(t) * 4, nc_of(t) + I32(ROWS))
                for k0 in range_constexpr(0, (cap // ROWS) * depth, THREADS):
                    k = t + k0
                    if k < req * depth:
                        hx.gstore(P("look") + (I64(k // depth) * P("lstr") + I64(k % depth)) * 4, look_at(k // depth, k % depth, None))
        if b == 0:
            kmeta = P("kmeta")
            ibat = P("ibat")
            if t < n:
                p = pos_at(t)
                q = _i32(breq, t)
                first = fx.max(p - I64(D.WINDOW - 1), I64(0))
                hx.gstore(kmeta + I64(t * WORDS) * 4, first.to(I32))
                hx.gstore(kmeta + I64(t * WORDS + 1) * 4, (p + I64(1) - first).to(I32))
                hx.gstore(kmeta + I64(t * WORDS + 2) * 4, q)
                hx.gstore(kmeta + I64(t * WORDS + 3) * 4, I32(0))
                hx.gstore(P("rpos") + I64(t) * 8, p)
                hx.gstore(P("tids") + I64(t) * 4, id_at(t))
                hx.gstore(ibat + I64(t) * 4, q)
                hx.gstore(P("vis1") + I64(t) * 4, ((p + I64(1)) // I64(RA)).to(I32))
                hx.gstore(P("vis2") + I64(t) * 4, ((p + I64(1)) // I64(RB)).to(I32))
            if (t >= n) & (t < cap):   # the pad rows: no window, no scorer row
                for u in range_constexpr(WORDS):
                    hx.gstore(kmeta + I64(t * WORDS + u) * 4, I32(0))
                hx.gstore(ibat + I64(t) * 4, I32(-1))
            if t < req * (ROWS - 1):
                hx.gstore(P("dids") + I64(t) * 4, id_at((t // (ROWS - 1)) * ROWS + 1 + t % (ROWS - 1)))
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
                    src = pos_at(k // half) * I64(D.RCS) + I64(k % half)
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
                        p = pos_at(i).to(I32)
                        j = i % ROWS
                        end = p - j + ROWS   # the request's end: its rows are consecutive positions
                        cm = ((p + I32(1)) % I32(R)) == I32(0)
                        wm = (p + I32(R + extra_write)) >= end
                        rec = [i, _i32(breq, _ix(i)), p, fx.max(I32(R - 1) - j, I32(0))]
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
                p = pos_at(t)
                lrow = look + I64(q) * P("lstr") * 4
                for shift in range_constexpr(ngram):
                    inb = local >= I32(shift)   # the step's own token
                    tok = id_at(inb.select(t - I32(shift), I32(0)))
                    col = fx.min(fx.max(I32(shift - 1) - local, I32(0)), I32(depth - 1))
                    wt = look_at(t // ROWS, col, lrow)   # (a state build: from the request states -- CTA 5 is writing vLLM's window)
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
