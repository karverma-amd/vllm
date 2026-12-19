# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gfx1250 step's cache arithmetic (`records`, the host form of the kernel
stages') against vLLM's writers' formulas, written out here from
`fused_compress_quant_cache._store_v4_record`,
`indexer_k_store._indexer_k_norm_rope_quant_store_kernel` and
`swa_decode_meta._decode_swa_meta_kernel`. Host-only."""

import numpy as np
import pytest
import torch

from vllm.models.deepseek_v41.amd.mono.gfx1250 import records as R
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import dims as D

rng = np.random.default_rng(0)


def e4m3_value(byte: int) -> float:
    sign = -1.0 if byte & 0x80 else 1.0
    e, m = (byte >> 3) & 15, byte & 7
    return sign * (m * 2.0**-9 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))


def test_the_integer_decode_is_e4m3_times_the_scale():
    bytes_ = np.array([b for b in range(256) if b & 0x7F != 0x7F], dtype=np.uint8)
    for code in (16, 100, 105, 118, 127, 128, 140, 200):
        got = R.e4m3_decode(bytes_, np.full(bytes_.shape, code))
        want = np.array([e4m3_value(int(b)) * 2.0 ** (code - 127) for b in bytes_])
        np.testing.assert_array_equal(got.astype(np.float64), want)


def test_an_unwritten_record_decodes_to_zero():
    assert not R.e4m3_decode(np.arange(256, dtype=np.uint8), np.zeros(256)).any()
    assert not R.e4m3_decode(np.arange(256, dtype=np.uint8), np.full(256, 15)).any()


def test_the_fma_quotient_is_the_ieee_division():
    x = np.concatenate(
        [
            np.exp2(rng.uniform(-14, 12, 200000)).astype(np.float32),
            np.float32(448.0) * np.exp2(np.arange(-20, 20)).astype(np.float32),
            np.nextafter(np.float32(448.0) * np.exp2(np.arange(-20, 20)).astype(np.float32),
                         np.float32(np.inf)),
            np.array([1e-4, 448.0, 447.99997, 0.4375], dtype=np.float32),
        ]
    )
    np.testing.assert_array_equal(R.div_448(x), x / np.float32(448.0))


def test_the_scale_code_is_vllms():
    amax = np.exp2(rng.uniform(-20, 9, 100000)).astype(np.float32)
    want = np.ceil(np.log2(np.maximum(amax, 1e-4).astype(np.float64) / 448.0)) + 127
    np.testing.assert_array_equal(R.code_of(amax), want.astype(np.int64))
    # an exact power of two times 448 keeps that power's code; the next float takes the next
    p = np.float32(448.0) * np.exp2(np.arange(-8, 4)).astype(np.float32)
    np.testing.assert_array_equal(R.code_of(p), np.arange(-8, 4) + 127)
    np.testing.assert_array_equal(
        R.code_of(np.nextafter(p, np.float32(np.inf))), np.arange(-8, 4) + 128
    )
    assert R.code_of(np.float32(0.0)) == R.code_of(np.float32(1e-4))


def test_the_e4m3_encode_is_torchs():
    v = np.concatenate(
        [
            rng.uniform(-448, 448, 50000),
            rng.uniform(-1, 1, 50000) * np.exp2(rng.uniform(-12, 0, 50000)),
            [0.0, 448.0, -448.0, 2.0**-9, 2.0**-10, 3 * 2.0**-10, 0.015625, 1.0625, 1.1875],
        ]
    ).astype(np.float32)
    want = torch.from_numpy(v).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    got = R.e4m3_encode(v)
    same = (got == want) | ((v == 0) & ((got & 0x7F) == 0) & ((want & 0x7F) == 0))
    assert same.all(), (v[~same][:5], got[~same][:5], want[~same][:5])


def vllm_record(normed: np.ndarray, rope_bits: np.ndarray):
    """`_store_v4_record`'s data and scale bytes of one bf16 latent row."""
    quant = normed.reshape(8, 64).astype(np.float32)
    amax = np.maximum(np.abs(quant).max(axis=1), np.float32(1e-4))
    exponent = np.ceil(np.log2(amax.astype(np.float64) / 448.0))
    scaled = np.clip(quant * np.exp2(-exponent)[:, None].astype(np.float32), -448, 448)
    fp8 = torch.from_numpy(scaled.astype(np.float32)).to(torch.float8_e4m3fn)
    data = np.empty(576, dtype=np.uint8)
    data[:448] = fp8.view(torch.uint8).numpy().reshape(512)[:448]
    data[448:] = rope_bits.view(np.uint8)
    scales = np.zeros(8, dtype=np.uint8)
    scales[:7] = np.clip(exponent + 127, 0, 255)[:7]
    return data, scales


def bf16(x: np.ndarray) -> np.ndarray:
    return torch.from_numpy(np.asarray(x, dtype=np.float32)).to(torch.bfloat16).float().numpy()


@pytest.mark.parametrize("magnitude", [1e-3, 0.05, 1.0, 30.0])
def test_a_record_is_vllms_bytes_and_decodes_within_half_a_step(magnitude):
    for _ in range(50):
        row = bf16(rng.normal(0, magnitude, 512))
        rope = rng.integers(0, 1 << 16, 64).astype(np.uint16)
        data, scales = R.encode_record(row[:448], rope)
        want_data, want_scales = vllm_record(row, rope)
        np.testing.assert_array_equal(scales, want_scales)
        np.testing.assert_array_equal(data, want_data)
        values, rope_out = R.decode_record(data, scales)
        np.testing.assert_array_equal(rope_out, rope)
        step = np.repeat(np.exp2(scales[:7].astype(np.float64) - 127), 64)
        # e4m3 keeps 4 significant bits: half a unit of the value's own binade
        ulp = np.exp2(np.floor(np.log2(np.maximum(np.abs(row[:448]) / step, 2.0**-6))) - 3)
        assert (np.abs(values - row[:448]) <= 0.5 * ulp * step + 1e-30).all()
        # what the attention reads is exact in bf16 (the kernel keeps its keys in bf16)
        np.testing.assert_array_equal(bf16(values), values)


def test_record_and_index_addresses_are_vllms():
    for block_records, shift in ((32, 5), (64, 6), (128, 7)):
        for slot in (0, 1, block_records - 1, block_records, 5 * block_records + 17):
            block, data, scales = R.record_offsets(slot, shift)
            # values = page + (slot % B) * 576; scales = page + B * 576 + (slot % B) * 8
            assert block == slot // block_records
            assert data == (slot % block_records) * 576
            assert scales == block_records * 576 + (slot % block_records) * 8
            assert scales + 8 <= block_records * R.RECORD_BYTES
    for keys in (32, 64, 128):
        seen = set()
        for slot in range(2 * keys):
            block, values, scale = R.index_offsets(slot, keys)
            p = slot % keys
            # val_ptr = block + (p // 16) * 16 * 128 + (p % 16) * 16; dim d at
            # (d // 16) * 16 * 16 + d % 16; scale = block + keys * 128 + p * 4
            d = np.arange(128)
            want = (p // 16) * 16 * 128 + (p % 16) * 16 + (d // 16) * 256 + d % 16
            np.testing.assert_array_equal(values, want)
            assert block == slot // keys and scale == keys * 128 + p * 4
            if block == 0:
                seen.update(values.tolist())
        assert seen == set(range(keys * 128))  # a block's keys tile its value bytes


def mxfp4_reference(key):
    """An MXFP4 key by the format's definition (log2 and the E2M1 grid), not by
    the kernel's bit steps: a 32-dim group's scale 2^ceil(log2(amax / 6)), then
    each value to the nearest E2M1 magnitude."""
    grid = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    groups = np.asarray(key, dtype=np.float64).reshape(4, 32)
    amax = np.maximum(np.abs(groups).max(axis=1), 6.0 * 2.0**-126)
    codes = np.ceil(np.log2(amax / 6.0)).astype(np.int64) + 127
    scaled = groups / np.exp2(codes - 127.0)[:, None]
    nib = np.abs(np.abs(scaled)[..., None] - grid).argmin(-1) | ((scaled < 0) << 3)
    nib = nib.reshape(64, 2)
    return (nib[:, 0] | (nib[:, 1] << 4)).astype(np.uint8), codes.astype(np.uint8)


def test_an_mxfp4_index_key_is_the_formats():
    """`encode_index_fp4` (the kernel's `mxfp4_code` / `mxfp4_mul` / `fp4_lane4`
    steps; aiter's `k_norm_rope_mxfp4_cache` writes the same bytes, checked on a
    GPU) against the format's definition."""
    rng = np.random.default_rng(3)
    for _ in range(300):
        key = (rng.normal(0, 1, 128) * np.repeat(np.exp2(rng.integers(-20, 20, 4)), 32)).astype(np.float32)
        key[rng.random(128) < 0.05] = 0.0
        values, codes = R.encode_index_fp4(key)
        want_values, want_codes = mxfp4_reference(key)
        np.testing.assert_array_equal(codes, want_codes)
        np.testing.assert_array_equal(values, want_values)
        decoded = R.decode_index_fp4(values, codes)
        step = np.repeat(np.exp2(codes.astype(np.float64) - 127), 32)
        # the E2M1 grid's widest gap is 4 .. 6: half of it, in the group's scale
        assert (np.abs(decoded - key) <= step).all()
        # no value saturates: the scale is the smallest power of two >= amax / 6
        assert (np.abs(decoded) <= 6 * step).all()
        # what the scorer reads is exact in bf16 and in e4m3 under one power-of-two scale (vLLM's FP8 scorers read
        # the key through that conversion)
        np.testing.assert_array_equal(bf16(decoded), decoded)
    zero = R.encode_index_fp4(np.zeros(128, np.float32))
    assert not zero[0].any() and (R.decode_index_fp4(*zero) == 0).all()


def test_an_mxfp4_index_key_is_addressed_as_aiter_writes_it():
    for keys in (32, 64, 128):
        seen = set()
        for slot in range(2 * keys):
            block, values, codes = R.index_fp4_offsets(slot, keys)
            p = slot % keys
            # aiter's natural order: a block's keys' 64-byte rows, then their 4 codes each
            assert (block, values, codes) == (slot // keys, p * 64, keys * 64 + p * 4)
            if block == 0:
                seen.update(range(values, values + 64))
                seen.update(range(codes, codes + 4))
        assert seen == set(range(keys * R.INDEX_FP4_ROW_BYTES))  # a block's keys tile its bytes
    assert R.INDEX_FP4_ROW_BYTES == 68


def test_windows_are_vllms():
    for pos in (0, 1, 126, 127, 128, 129, 5000):
        first, length = R.window(pos)
        assert first == max(pos - 127, 0) and length == pos + 1 - first <= D.WINDOW
    assert R.window(300, start_floor=250) == (250, 51)
    for anchor in (0, 3, 126, 127, 128, 4096):
        prefix_len, seq_len = anchor + 1, anchor + 1 + D.DSPARK_W
        first, length = R.draft_window(anchor)
        assert first == max(prefix_len - D.WINDOW, 0)
        assert length == seq_len - first <= D.WINDOW + D.DSPARK_W
    table = np.arange(100, 200)
    assert R.window_slot(table, 0) == 100 * 32
    assert R.window_slot(table, 31) == 100 * 32 + 31
    assert R.window_slot(table, 32) == 101 * 32
    assert R.window_slot(table, 70) == 102 * 32 + 6


def test_a_steps_ring_rows_never_alias_the_row_before_it():
    for first in range(64):
        written = {(first + k) % R.RING for k in range(D.ROWS_PER_REQ)}
        assert (first - 1) % R.RING not in written
        assert R.ring_offset(first) == (first % 8) * 1024


# ---- the nvfp4_ds_mla family -------------------------------------------------


def test_e2m1_is_round_to_nearest_even_with_the_sign_kept():
    ties = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)
    # a tie goes to the even code: 0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0
    np.testing.assert_array_equal(R.e2m1_encode(ties), [0, 2, 2, 4, 4, 6, 6])
    np.testing.assert_array_equal(R.e2m1_encode(-ties), [8, 10, 10, 12, 12, 14, 14])
    v = rng.uniform(-7, 7, 100000).astype(np.float32)
    got = R.e2m1_decode(R.e2m1_encode(v))
    nearest = R.E2M1[np.abs(np.abs(v)[:, None] - R.E2M1[None, :]).argmin(axis=1)]
    np.testing.assert_array_equal(np.abs(got), nearest)
    np.testing.assert_array_equal(np.signbit(got), np.signbit(v))
    assert R.e2m1_encode(np.float32(100.0)) == 7 and R.e2m1_encode(np.float32(-0.0)) == 8


def vllm_window_v41(rotated: np.ndarray) -> np.ndarray:
    """`_rope_quant_insert_mxfp8_kernel`'s record bytes of a rotated row."""
    quant = rotated.reshape(16, 32).astype(np.float32)
    amax = np.maximum(np.abs(quant).max(axis=1), np.float32(1e-4))
    exponent = np.ceil(np.log2(amax.astype(np.float64) / 448.0))
    scaled = np.clip(quant * np.exp2(-exponent)[:, None].astype(np.float32), -448, 448)
    fp8 = torch.from_numpy(scaled.astype(np.float32)).to(torch.float8_e4m3fn)
    out = np.empty(528, dtype=np.uint8)
    out[:512] = fp8.view(torch.uint8).numpy().reshape(512)
    out[512:] = np.clip(exponent + 127, 0, 255)
    return out


def vllm_main_fp4(rotated: np.ndarray) -> np.ndarray:
    """`_rope_quant_insert_nvfp4_kernel`'s record bytes of a rotated row."""
    tiles = rotated.reshape(32, 16).astype(np.float32)
    amax = np.abs(tiles).max(axis=1)
    scale = torch.from_numpy(np.clip(amax * np.float32(1.0 / 6.0), 0.001953125, 448.0))
    scale = scale.to(torch.float8_e4m3fn)
    scaled = tiles / scale.float().numpy()[:, None]
    nib = R.e2m1_encode(scaled.astype(np.float32)).reshape(256, 2)
    out = np.empty(288, dtype=np.uint8)
    out[:256] = nib[:, 0] | (nib[:, 1] << 4)
    out[256:] = scale.view(torch.uint8).numpy()
    return out


@pytest.mark.parametrize("magnitude", [1e-3, 0.05, 1.0, 30.0])
def test_the_v41_records_are_vllms_bytes(magnitude):
    for _ in range(50):
        row = rng.normal(0, magnitude, 512).astype(np.float32)
        np.testing.assert_array_equal(R.encode_window_v41(row), vllm_window_v41(row))
        np.testing.assert_array_equal(R.encode_main_fp4(row), vllm_main_fp4(row))


@pytest.mark.parametrize("magnitude", [1e-3, 0.05, 1.0, 30.0])
def test_the_v41_records_decode_to_what_they_encode(magnitude):
    for _ in range(50):
        row = rng.normal(0, magnitude, 512).astype(np.float32)
        window = R.decode_window_v41(R.encode_window_v41(row))
        # e4m3: within half a unit of the value's binade at the block's scale
        assert np.abs(window - row).max() <= np.abs(row).max() / 16 + 1e-6
        np.testing.assert_array_equal(bf16(window), window)  # exact in the kernel's bf16 key row
        main = R.decode_main_fp4(R.encode_main_fp4(row))
        tiles, back = row.reshape(32, 16), main.reshape(32, 16)
        # e2m1 of a group scaled to 6: within a quarter of the group's maximum,
        # or of the smallest scale (2^-9) for a group below it
        bound = np.abs(tiles).max(axis=1) / 4 + 2.0**-9
        assert (np.abs(back - tiles).max(axis=1) <= bound).all()
        np.testing.assert_array_equal(bf16(main), main)


def test_v41_record_addresses_are_vllms():
    for records, shift in ((32, 5), (64, 6)):
        for slot in (0, 1, records - 1, records, 7 * records + 3):
            for row_bytes in (528, 288):
                block, offset = R.row_offset(slot, shift, row_bytes)
                # values = page + (slot % CACHE_BLOCK) * row_bytes, scales after them
                assert block == slot // records
                assert offset == (slot % records) * row_bytes
