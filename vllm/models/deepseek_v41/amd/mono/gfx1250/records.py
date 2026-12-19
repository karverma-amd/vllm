# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM's packed DeepSeek-V4.1 caches as the gfx1250 step kernel addresses and
encodes them, on the host (numpy).

The kernel stages (`kernels/attention.py` `rec_addr` / `rec_code` / `rec_f32`,
`kernels/compressor.py`, `kernels/index_score.py`) do this arithmetic on the
device. These functions are the same steps in the same order, for the tests
that hold the arithmetic to vLLM's writers and for the check mode, which
decodes what a step wrote.

- An `fp8_ds_mla` cache (`[blocks, records, 584]` uint8, block stride
  `stride(0)`): a block's records' 576 data bytes first (448 e4m3 dims, then
  the 64 RoPE dims as bf16), then 8 scale bytes a record (a UE8M0 code a
  64-block of the e4m3 dims, the eighth zero).
- The nvfp4_ds_mla family keeps a record's scales after its values: a V4.1
  sliding-window record (528 bytes: 512 e4m3 dims with the RoPE dims, then a
  UE8M0 code a 32 dims) and an NVFP4 compressed record (288 bytes: 512 e2m1
  dims, the even dim in a byte's low nibble, then an e4m3 scale a 16 dims).
- The FP8 indexer K cache (`[blocks, keys, 132]` uint8): a block's keys as
  16-key x 16-dim value tiles, then an fp32 power-of-two scale a key.
- The MXFP4 indexer K cache (`[blocks, keys, 68]` uint8, `index_fp4` builds):
  a block's keys' 64 E2M1 bytes in key order, then 4 UE8M0 codes a key.
- The compressor state cache (`[blocks, RING, 1024]` fp32): a request's ring,
  row `position % RING` holding that position's raw kv and score.
"""

import numpy as np

from .kernels import dims as D

REC, NOPE, RING = D.REC, D.NOPE, D.RING
RECORD_BYTES = REC + 8
INDEX_DIM = D.INDEX_DIM
INDEX_ROW_BYTES = INDEX_DIM + 4
FP8_MAX = np.float32(448.0)

_f32 = np.float32


def record_offsets(slot: int, shift: int) -> tuple[int, int, int]:
    """`(block, data offset, scales offset)` of record `slot` of a cache whose
    blocks hold `1 << shift` records: byte offsets from the block's start."""
    n = 1 << shift
    off = slot & (n - 1)
    return slot >> shift, off * REC, n * REC + off * 8


def index_offsets(slot: int, keys: int) -> tuple[int, np.ndarray, int]:
    """`(block, value offsets [128], scale offset)` of key `slot` of an indexer
    K cache whose blocks hold `keys` keys: byte offsets from the block's start,
    dim d of the key at `value offsets[d]`."""
    off = slot % keys
    d = np.arange(INDEX_DIM)
    values = (off // 16) * 16 * INDEX_DIM + (d // 16) * 256 + (off % 16) * 16 + d % 16
    return slot // keys, values, keys * INDEX_DIM + off * 4


def ring_offset(position: int) -> int:
    """fp32 word offset of `position`'s row in its request's state block."""
    return (position % RING) * 2 * D.KV_DIM


def window(position: int, start_floor: int = 0) -> tuple[int, int]:
    """`(first position, length)` of a causal row's sliding window: the last
    `dims.WINDOW` positions up to its own, not below `start_floor`."""
    first = max(position - (D.WINDOW - 1), 0, start_floor)
    return first, position + 1 - first


def draft_window(anchor: int) -> tuple[int, int]:
    """`(first position, length)` of a DSpark block's rows after `anchor`: the
    `dims.WINDOW` positions before the block and the whole block."""
    first = max(anchor - D.WINDOW + 1, 0)
    return first, anchor + D.DSPARK_W - first + 1


def window_slot(block_table_row: np.ndarray, position: int) -> int:
    """The sliding-window cache slot of `position` through a request's block
    table row."""
    n = 1 << D.WBLK_SH
    return int(block_table_row[position >> D.WBLK_SH]) * n + (position & (n - 1))


def div_448(x: np.ndarray) -> np.ndarray:
    """`x / 448` rounded to nearest in fp32, from `r = RN(1 / 448)` and one fma
    residual (`rec_code`'s quotient)."""
    x = np.asarray(x, dtype=_f32)
    r = _f32(1.0) / FP8_MAX
    q = (x * r).astype(_f32)
    # fma(-q, 448, x) and fma(residual, r, q): exact in float64, rounded once
    residual = (x.astype(np.float64) - q.astype(np.float64) * 448.0).astype(_f32)
    return (residual.astype(np.float64) * np.float64(r) + q.astype(np.float64)).astype(
        _f32
    )


def code_of(amax: np.ndarray) -> np.ndarray:
    """The UE8M0 code of a block of largest magnitude `amax`: the biased
    exponent of the smallest power of two >= max(amax, floor) / 448."""
    q = div_448(np.maximum(np.asarray(amax, dtype=_f32), _f32(D.REC_FLOOR)))
    bits = q.view(np.int32)
    return ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0)


def e4m3_decode(byte: np.ndarray, code: np.ndarray) -> np.ndarray:
    """e4m3 bytes times `2^(code - 127)` as fp32, by `rec_f32`'s integer steps:
    the scale goes into the exponent; a code no writer stores (< 16) is zero."""
    b = np.asarray(byte).astype(np.int32)
    code = np.broadcast_to(np.asarray(code).astype(np.int32), b.shape)
    e = (b >> 3) & 15
    m = b & 7
    sg = (b & 128).astype(np.uint32) << np.uint32(24)
    safe = np.maximum(code, 16)
    normal = (sg | ((e + safe - 7).astype(np.uint32) << np.uint32(23))
              | (m.astype(np.uint32) << np.uint32(20))).view(_f32)
    sub = (sg | ((safe - 9).astype(np.uint32) << np.uint32(23))).view(_f32) * m.astype(_f32)
    return np.where(code < 16, _f32(0.0), np.where(e == 0, sub, normal)).astype(_f32)


def e4m3_encode(v: np.ndarray) -> np.ndarray:
    """fp32 values (|v| <= 448) as e4m3 bytes, round to nearest even."""
    v = np.asarray(v, dtype=_f32)
    mag = np.abs(v).astype(np.float64)
    e = np.clip(np.floor(np.log2(np.maximum(mag, 2.0**-20))), -6, 8).astype(np.int64)
    step = np.exp2(e - 3.0)
    n = np.rint(mag / step).astype(np.int64)  # numpy rounds half to even
    carry = n == 16
    e, n = np.where(carry, e + 1, e), np.where(carry, 8, n)
    normal = n >= 8
    byte = np.where(normal, ((e + 7) << 3) | (n - 8), n)  # subnormal: e field 0
    byte = np.minimum(byte, 0x7E)  # 448
    return (byte | np.where(np.signbit(v), 0x80, 0)).astype(np.uint8)


def encode_record(latent: np.ndarray, rope: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`(data [576] uint8, scales [8] uint8)` of a record: `latent` the bf16
    row's 448 NoPE dims as fp32, `rope` its 64 rotated dims as bf16 bits
    (uint16)."""
    blocks = np.asarray(latent, dtype=_f32).reshape(7, 64)
    codes = code_of(np.abs(blocks).max(axis=1))
    inv = ((254 - codes).astype(np.uint32) << np.uint32(23)).view(_f32)
    scaled = np.clip(blocks * inv[:, None], -FP8_MAX, FP8_MAX)
    data = np.empty(REC, dtype=np.uint8)
    data[:NOPE] = e4m3_encode(scaled).reshape(NOPE)
    data[NOPE:] = np.asarray(rope, dtype=np.uint16).view(np.uint8)
    scales = np.zeros(8, dtype=np.uint8)
    scales[:7] = codes
    return data, scales


def decode_record(data: np.ndarray, scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`(the 448 NoPE dims as fp32, the 64 RoPE dims as bf16 bits)` of a
    record, as the attention reads its key."""
    data = np.asarray(data, dtype=np.uint8)
    codes = np.repeat(np.asarray(scales, dtype=np.uint8)[:7], 64)
    return e4m3_decode(data[:NOPE], codes), data[NOPE:REC].copy().view(np.uint16)


# ---- the nvfp4_ds_mla family ------------------------------------------------
WIN_V41, MAIN_FP4 = D.REC_WIN_V41, D.REC_MAIN_FP4
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=_f32)


def row_offset(slot: int, shift: int, row_bytes: int) -> tuple[int, int]:
    """`(block, byte offset from the block's start)` of record `slot` of a
    cache whose blocks hold `1 << shift` adjacent records of `row_bytes`."""
    return slot >> shift, (slot & ((1 << shift) - 1)) * row_bytes


def e2m1_encode(v: np.ndarray) -> np.ndarray:
    """fp32 values as E2M1 nibbles: round to nearest even, saturating at 6,
    the value's sign bit kept (the kernel's `e2m1`, vLLM's `_e2m1_nibble`)."""
    v = np.asarray(v, dtype=_f32)
    ax = np.abs(v)
    code = (
        (ax > 0.25).astype(np.uint8) + (ax >= 0.75) + (ax > 1.25) + (ax >= 1.75)
        + (ax > 2.5) + (ax >= 3.5) + (ax > 5.0)
    ).astype(np.uint8)
    return code | (np.signbit(v).astype(np.uint8) << 3)


def e2m1_decode(nibble: np.ndarray) -> np.ndarray:
    n = np.asarray(nibble).astype(np.uint8)
    return np.where(n & 8, -E2M1[n & 7], E2M1[n & 7]).astype(_f32)


def encode_window_v41(row: np.ndarray) -> np.ndarray:
    """A V4.1 sliding-window record `[528]` uint8 of a rotated row `[512]`
    fp32: e4m3 a 32-dim block, its UE8M0 code after the values."""
    blocks = np.asarray(row, dtype=_f32).reshape(16, 32)
    codes = code_of(np.abs(blocks).max(axis=1))
    inv = ((254 - codes).astype(np.uint32) << np.uint32(23)).view(_f32)
    out = np.empty(WIN_V41, dtype=np.uint8)
    out[:512] = e4m3_encode(np.clip(blocks * inv[:, None], -FP8_MAX, FP8_MAX)).reshape(512)
    out[512:] = codes
    return out


def decode_window_v41(record: np.ndarray) -> np.ndarray:
    """The 512 dims of a V4.1 sliding-window record as fp32."""
    record = np.asarray(record, dtype=np.uint8)
    return e4m3_decode(record[:512], np.repeat(record[512:WIN_V41], 32))


def encode_main_fp4(row: np.ndarray) -> np.ndarray:
    """An NVFP4 compressed record `[288]` uint8 of a rotated row `[512]` fp32:
    scale = e4m3(clamp(amax / 6, 2^-9, 448)) a 16-dim group, values
    e2m1(x / scale) with an IEEE divide."""
    tiles = np.asarray(row, dtype=_f32).reshape(32, 16)
    amax = np.abs(tiles).max(axis=1)
    scale_bytes = e4m3_encode(np.clip(amax * _f32(1.0 / 6.0), _f32(2.0**-9), FP8_MAX))
    scale = e4m3_decode(scale_bytes, np.full(32, 127))
    nib = e2m1_encode((tiles / scale[:, None]).astype(_f32)).reshape(256, 2)
    out = np.empty(MAIN_FP4, dtype=np.uint8)
    out[:256] = nib[:, 0] | (nib[:, 1] << 4)
    out[256:] = scale_bytes
    return out


def decode_main_fp4(record: np.ndarray) -> np.ndarray:
    """The 512 dims of an NVFP4 compressed record as fp32: e2m1 times its
    group's e4m3 scale."""
    record = np.asarray(record, dtype=np.uint8)
    packed = record[:256]
    values = np.stack([e2m1_decode(packed & 0xF), e2m1_decode(packed >> 4)], axis=1)
    scale = e4m3_decode(record[256:MAIN_FP4], np.full(32, 127))
    return (values.reshape(32, 16) * scale[:, None]).reshape(512).astype(_f32)


# ---- the MXFP4 indexer K cache (index_fp4 builds) ----------------------------
# vLLM's MXFP4 indexer K cache on gfx1250 (`[blocks, keys, 68]` uint8, aiter's
# natural order, `rocm_natural_mxfp4_indexer_k_store`): a block's keys' 64
# value bytes in key order, then their 4 UE8M0 codes each. A key's 128 dims are
# E2M1 (dims 2 b and 2 b + 1 in value byte b, the even dim the low nibble),
# scaled a 32-dim group by a UE8M0 code (code j: dims 32 j .. 32 j + 31). The
# step reads and writes it in place (`kernels/index_score.fp4_row`,
# `kernels/compressor`).
INDEX_FP4_PAYLOAD = INDEX_DIM // 2  # 64 bytes: 128 E2M1 nibbles, two a byte
INDEX_FP4_SCALE = INDEX_DIM // 32  # 4 UE8M0 codes, one a 32-dim group
INDEX_FP4_ROW_BYTES = INDEX_FP4_PAYLOAD + INDEX_FP4_SCALE
FP4_MIN_AMAX = _f32(6.0) * _f32(2.0) ** _f32(-126)  # `device.FP4_MIN_AMAX`


def index_fp4_offsets(slot: int, keys: int) -> tuple[int, int, int]:
    """`(block, value offset, codes offset)` of key `slot` of an MXFP4 indexer
    K cache whose blocks hold `keys` keys: byte offsets from the block's start
    of the key's 64 value bytes and of its 4 codes."""
    off = slot % keys
    return slot // keys, off * INDEX_FP4_PAYLOAD, keys * INDEX_FP4_PAYLOAD + off * INDEX_FP4_SCALE


def mxfp4_code(amax: np.ndarray) -> np.ndarray:
    """The UE8M0 code of a 32-wide group of largest magnitude `amax`: the biased
    exponent of the smallest power of two >= max(amax, 6 * 2^-126) / 6, by the
    kernel's integer steps (`device.mxfp4_code`)."""
    r = (np.maximum(np.asarray(amax, _f32), FP4_MIN_AMAX) * _f32(1.0 / 6.0)).astype(_f32)
    bits = r.view(np.int32)
    return ((bits + np.int32(0x7FFFFF)) >> 23).astype(np.int32)


def encode_index_fp4(key: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`(values [64] uint8, codes [4] uint8)` of an index key `[128]` fp32: a
    32-dim group's UE8M0 code, then E2M1 of its dims times `2^(127 - code)`
    (`device.mxfp4_code` / `mxfp4_mul`, `fp4_lane4`; aiter's
    `k_norm_rope_mxfp4_cache` writes the same bytes)."""
    blocks = np.asarray(key, dtype=_f32).reshape(INDEX_FP4_SCALE, 32)
    codes = mxfp4_code(np.abs(blocks).max(axis=1))
    mul = ((np.int32(254) - codes).astype(np.uint32) << np.uint32(23)).view(_f32)
    nib = e2m1_encode((blocks * mul[:, None]).astype(_f32).reshape(INDEX_DIM))
    nib = nib.reshape(INDEX_FP4_PAYLOAD, 2)
    return (nib[:, 0] | (nib[:, 1] << 4)).astype(np.uint8), codes.astype(np.uint8)


def decode_index_fp4(payload: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """The 128 dims of an index key as fp32: each E2M1 nibble times `2^(code - 127)`
    of its 32-dim group."""
    payload = np.asarray(payload, dtype=np.uint8)
    nib = np.empty(INDEX_DIM, dtype=np.uint8)
    nib[0::2] = payload & 0xF
    nib[1::2] = payload >> 4
    values = e2m1_decode(nib).reshape(INDEX_FP4_SCALE, 32)
    mul = (np.asarray(scale, np.uint8).astype(np.uint32) << np.uint32(23)).view(_f32)
    return (values * mul[:, None]).reshape(INDEX_DIM).astype(_f32)
