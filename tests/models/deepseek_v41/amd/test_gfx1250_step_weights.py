# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gfx1250 step's weight layouts (`weights`) and buffer catalog
(`buffers`). Host-only: CPU tensors, no launch."""

import importlib
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from vllm.models.deepseek_v41.amd.mono.gfx1250 import records as R
from vllm.models.deepseek_v41.amd.mono.gfx1250 import weights as W
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import dims as D

g = torch.Generator().manual_seed(0)


def fp8_linear(rows, k):
    return NS(
        weight=torch.randint(0, 255, (rows, k), dtype=torch.uint8, generator=g).view(
            torch.float8_e4m3fn
        ),
        weight_scale=torch.randint(100, 140, (rows // 32, k // 32), dtype=torch.uint8, generator=g),
    )


def test_an_mxfp8_linear_is_read_in_place():
    lin = fp8_linear(64, 128)
    w, s = W.fp8_rows(lin, 64, 128, "x")
    assert w.dtype == s.dtype == torch.uint8
    assert w.data_ptr() == lin.weight.data_ptr() and s.data_ptr() == lin.weight_scale.data_ptr()


@pytest.mark.parametrize(
    "change",
    [
        lambda l: setattr(l, "weight", l.weight.view(torch.uint8).float().to(torch.bfloat16)),
        lambda l: setattr(l, "weight", l.weight[:32]),
        lambda l: setattr(l, "weight_scale", l.weight_scale[:, :2]),
        lambda l: setattr(l, "weight_scale", None),
        lambda l: setattr(l, "weight_is_preshuffled", True),
        lambda l: setattr(l, "weight", l.weight.t()),
    ],
)
def test_any_other_linear_layout_is_refused(change):
    lin = fp8_linear(64, 128)
    change(lin)
    with pytest.raises(W.MonoUnsupported):
        W.fp8_rows(lin, 64, 128, "x")


def test_hi_lo_splits_an_fp32_mix_and_pads_it():
    fn = torch.randn(24, 4 * D.HID, generator=g)
    hi, lo = W.hi_lo(fn)
    assert hi.shape == lo.shape == (W.FN_ROWS * D.HID,) and hi.dtype == torch.bfloat16
    n = fn.numel()
    assert not hi[n:].any() and not lo[n:].any()
    err = (hi[:n].float() + lo[:n].float() - fn.reshape(-1)).abs()
    # two bf16 terms: the residual of a residual, 2^-16 of the value at most
    assert (err <= fn.reshape(-1).abs() * 2.0**-15 + 1e-30).all()
    with pytest.raises(W.MonoUnsupported):
        W.hi_lo(torch.zeros(W.FN_ROWS * D.HID + 1))


def test_the_routed_experts_are_read_in_place_or_refused():
    e = NS(**{name: torch.zeros((4, *shape), dtype=torch.uint8) for name, shape in W.ROUTED.values()})
    out = W.routed_experts(e, "flydsl", "flydsl")
    assert {k: v.data_ptr() for k, v in out.items()} == {
        k: getattr(e, name).data_ptr() for k, (name, _) in W.ROUTED.items()
    }
    with pytest.raises(W.MonoUnsupported, match="not flydsl"):
        W.routed_experts(e, "triton", "flydsl")
    # the Triton W4A4 backend pads a rank's 576 columns to 768, not 640
    e.w13_weight = torch.zeros(4, 2 * 768, D.HID // 2, dtype=torch.uint8)
    with pytest.raises(W.MonoUnsupported, match="w13_weight"):
        W.routed_experts(e, "flydsl", "flydsl")
    assert (W.ROUTED["mw13"][1], D.MOE_IPAD) == {4: ((1280, 2560), 640), 8: ((768, 2560), 384)}[D.TP]


def test_the_shared_plane_holds_every_weight_byte_once():
    I, H = D.MOE_I, D.HID
    gate_up = torch.randint(1, 255, (2 * I, H), dtype=torch.uint8, generator=g)
    gus = torch.randint(100, 140, (2 * I // 32, H // 32), dtype=torch.uint8, generator=g)
    down = torch.randint(1, 255, (H, I), dtype=torch.uint8, generator=g)
    ds = torch.randint(100, 140, (H // 32, I // 32), dtype=torch.uint8, generator=g)
    plane = W.pack_shared(gate_up, gus, down, ds)
    assert plane.shape == (W.EXPU, W.UNIT8)
    ug_units = W.NUG * W.UGU
    ug = plane[:ug_units, :2048].reshape(-1)
    assert torch.equal(torch.bincount(ug, minlength=256), torch.bincount(gate_up.reshape(-1), minlength=256))
    # the down's K is padded from I to MOE_IPAD with zero weights (scale 1.0)
    dn = plane[ug_units:, :2048].reshape(-1)
    counts = torch.bincount(dn, minlength=256)
    want = torch.bincount(down.reshape(-1), minlength=256)
    assert torch.equal(counts[1:], want[1:]) and counts[0] == H * (D.MOE_IPAD - I)
    scales = plane[ug_units:, 2048:].reshape(-1)
    assert int((scales == 127).sum()) >= H // 16 * W.DNU * 32 * 4 * (D.MOE_IPAD - I) // D.MOE_IPAD


def test_the_head_tiles_are_the_shards_mxfp8():
    v, h = 64, 256
    w = (torch.randn(v, h, generator=g) * torch.exp2(torch.randint(-6, 4, (v, 1), generator=g))).to(
        torch.bfloat16
    )
    tiles = W.tile_head(w).view(v // 16, h // 128, 2112).numpy()
    wf = w.float().numpy()
    for tile in range(v // 16):
        for step in range(h // 128):
            unit = tiles[tile, step]
            codes = unit[2048:].reshape(16, 4)
            for lane in (0, 5, 16, 31):
                row, half = lane % 16, lane // 16
                for c in range(4):
                    cols = step * 128 + half * 16 + c * 32 + np.arange(16)
                    block = (cols[0] - step * 128) // 32
                    code = int(codes[row, block])
                    got = R.e4m3_decode(unit[lane * 64 + c * 16 : lane * 64 + c * 16 + 16], np.full(16, code))
                    ref = wf[tile * 16 + row, cols]
                    amax = np.abs(wf[tile * 16 + row, step * 128 + block * 32 : step * 128 + block * 32 + 32]).max()
                    assert code == max(1, min(254, int(np.ceil(np.log2(max(amax, 1e-10) / 448.0))) + 127))
                    assert np.abs(got - ref).max() <= amax / 16 + 1e-12


def test_the_catalog_classifies_every_table_name_and_sizes_the_scratch():
    pytest.importorskip("flydsl")
    from vllm.models.deepseek_v41.amd.mono.gfx1250 import buffers as B

    P = "vllm.models.deepseek_v41.amd.mono.gfx1250.kernels."
    K = {n: importlib.import_module(P + n) for n in (
        "device attention front moe draft_ctx head sample_common sample markov tail step").split()}
    assert B.check_catalog(K) == []
    M = K["step"]
    assert [k for k in M.LKEYS if k not in B.LKEYS_ROLE] == []
    sizes = B.scratch_bytes(K, D.LAYERS + D.DRAFT_LAYERS)
    assert all(isinstance(v, int) and v > 0 for v in sizes.values())
    assert B.ILW == 1 << 20  # contexts up to 1M tokens
    assert (B.T_MAX, B.TD_MAX) == (D.MAX_REQ * 6, D.MAX_REQ * 5) and B.T_MAX == D.SERVE_MAX_ROWS
