# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Ported from ROCm/ATOM e136fee24 (pull request 4540): atom/models/deepseek_v41/mono/gfx1250/kernels/rows.py
# ruff: noqa
# fmt: off
"""Row-count conventions of the step kernel for widths past one request (c2-1201). Pure functions of the build's target row
count TR; they equal the c1 constants for TR <= 8, and a TR <= 8 build must trace to the same IR as before (``rowoff`` returns
its argument for pass 0, not ``x + 0``)."""


def TGx(TR):
    """Token group width of the front: 8 up to 8 rows, else 16 (the WMMA tile's 16 rows; rows past TR stay zero)."""
    return 8 if TR <= 8 else 16 if TR <= 16 else 32 if TR <= 32 else (TR + 15) // 16 * 16   # (c16) TR > 32: the mix partials' row stride (MRW) >= TR (rows 32.. aliased the next CTA's rows 0..)


def PASSES(TR):
    """Passes of a wave = row (or thread = row x column) mapping: 1 up to 8 rows, else 2 (row = w + 8 * pass)."""
    return (TR + 7) // 8   # (c4: 3 passes at 17..24 rows; 1 / 2 up to 16, the c1 / c2 values)


def MRW(TR):
    """Row stride of the mix partials (part2 / part3 / engp): the token group width."""
    return TGx(TR)


def rowoff(x, p):
    """x + 8 * p for pass p (x itself for pass 0: no extra op in a TR <= 8 build)."""
    return x if p == 0 else x + 8 * p


def X8LS(TR):
    """LDS offset of the x8_self code rows: X8LO + TR rows x 5120 (c1: 250720). TR <= 14 only
    (codes + rstd end below RKEEP = 294912)."""
    return 220000 + max(min(TR, 14), 6) * 5120   # (a draft launch has TR = 5 rows: the c1 layout, 250720; past 14 rows the rows are global: f0_row's one LDS row only)


def RSTR(TR):
    """Row stride of the router's LDS scratch (per-wave square sums, per-(wave, expert) partial dots): 8 up to 8 rows, else 16
    (a stride of 8 let rows 8.. overwrite the next wave's / expert's rows 0..)."""
    return 8 if TR <= 8 else 16 if TR <= 16 else 32 if TR <= 32 else (TR + 15) // 16 * 16   # (c16) TR > 32: rows 32.. wrote over the next wave's rows 0..


def X8RS(TR):
    """Offset of the x8_self row rstd words ([TR] f32) from X8LS(TR): past the TR x 160 code bytes of the rows (c1 and up to 6
    rows: 1024, as before). With the rstd at a fixed 1024, the codes of rows 6.. wrote over it (row 6's bytes 960..1119) while
    rows 8.. still read it: their scale codes came out ~245 and the MoE's rows 8..11 went NaN (c2, 12-02)."""
    return max(1024, -(-(TR * 160) // 16) * 16)


def PAYB(TR):
    """First LDS byte past the TP payload ([TR][20] f32 = 80 TR B at sm + 0) for stages that start 'after the payload':
    roundup(80 TR + 32, 512) = 512 for TR <= 6 (c1 unchanged), 1024 at TR = 12, 1536 at TR = 16."""
    return -(-(80 * TR + 32) // 512) * 512


# ---- receive-buffer geometry (c4). One value per serve configuration, not per build: every width built in one process shares
# the receive buffer (its parity halves, the STOP word), so their layouts must agree. SERVE_MAX_ROWS is the widest step the
# runner builds (runner.MAX_STEP_ROWS must not exceed it). Up to 16 rows the TP slices keep their c1 / c2 size (every constant
# folds to the old number, TR <= 16 ELFs unchanged); past it they are 64K words (TR = 24: tp3 payload 256 x 80 words + Engram's
# 3 row octets x 12800 = 58880). Raising it changes the receive constants of EVERY width, so it moves only with c4 serving.
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import dims as D
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels.dims import SERVE_MAX_ROWS   # (single source: dims.py)


def TP3W(R):
    """Words a source rank's slice holds of tp3's payload at R rows: 160 owners x ((16 R + 1) // 2) (attention.tp3_push: owner b's
    words b * TPG2 + t; R = 24: 30720). The former 256 x ((10 R + 2) // 3) undercounted it from 17 rows (R = 24: 20480) and let
    Engram's first row octet overlap it (c4 12-03: eng_fetch rows 0..7 timed out)."""
    return 160 * ((16 * R + 1) // 2)


def TPTG(TR=None):
    """Words (16 B each) a source rank's slice of a TP receive region: 40960 up to 16 serve rows, then 65536 while the widest
    step's tp3 payload (TP3W: 160 x ((16 R + 1) // 2) words) and Engram's row octets (((R + 7) // 8) x 400 x 32 words) fit it
    (R = 24: 69120 -> 73728), else those words rounded up to 8192 (R = 48: 139264, R = 96: 278528)."""
    if SERVE_MAX_ROWS <= 16:
        return D.TP_TG
    need = TP3W(SERVE_MAX_ROWS) + ((SERVE_MAX_ROWS + 7) // 8) * 400 * 32
    return max(65536, -(-need // 8192) * 8192)


# ---- the receive half's tail (c4+): sampling slots, the draft context's main_proj slots, the Markov words, Engram's look words.
# SERVE_MAX_ROWS <= 16: the c1 layout (sampling slots 4 x 4 x 48 rows x 96 units x 16 B from the tail's start, the context
# slots at +512 KB, the Markov words at +1.18 MB, the look words 64 KB past them, a 2 MB tail). Past it the layout grows with
# the widest step R = SERVE_MAX_ROWS: the sampling slots take R rows (4 x 4 x R x 96 x 16 B), the context slots follow them
# (4 sources x 80 tiles x R rows x 48 B), then the Markov words, 64 KB, the look words (4 sources x 396 R words x 16 B), the
# whole rounded up to 2 MB. Every offset is a Python int of SERVE_MAX_ROWS (a build's TR does not enter: one layout a serve).
TAIL_UNITS = 96   # sample_common.UNITS (asserted in tail.py)
_C1 = SERVE_MAX_ROWS <= 16


def _up(x, a):
    return -(-x // a) * a


def SAMP_BYTES():
    """Bytes the sampling slots take from the tail's start."""
    return 4 * D.TP * (48 if _C1 else SERVE_MAX_ROWS) * TAIL_UNITS * 16   # 4 passes x TP sources


def CX_OFF_REL():
    """The context slots' offset in the tail (c1: 512 KB)."""
    return (512 << 10) if _C1 else _up(SAMP_BYTES(), 64 << 10)


def SOFF2_REL():
    """The Markov words' offset in the tail (c1: 1.18 MB, 4 x 4 x 48 x 96 x 16)."""
    c1 = 4 * D.TP * 48 * TAIL_UNITS * 16
    return c1 if _C1 else max(c1, _up(CX_OFF_REL() + D.TP * 80 * SERVE_MAX_ROWS * 3 * 16, 64 << 10))


def LOOK_OFF_REL():
    return SOFF2_REL() + (64 << 10)


def TAIL_BYTES():
    """Bytes of the tail (c1: 2 MB): to the end of the look words of the widest step."""
    return D.RECV_TAIL if _C1 else _up(LOOK_OFF_REL() + D.TP * 2 * SERVE_MAX_ROWS * 6 * 33 * 16, 2 << 20)


def RECV_HALF_FOR(TR=None):
    """Bytes a parity half of the receive buffer: 16 TP slices + the tail (sampling, Markov, ctx, Engram look)."""
    return D.RECV_SLOTS * TPTG() * 16 + TAIL_BYTES()
