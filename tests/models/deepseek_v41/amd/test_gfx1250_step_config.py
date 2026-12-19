# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gfx1250 single-launch step's refusals: host-only, no GPU and no
FlyDSL."""

import copy
from types import SimpleNamespace as NS

import pytest

from vllm.models.deepseek_v41.amd.mono.gfx1250 import config as C
from vllm.models.deepseek_v41.amd.mono.gfx1250 import device_query as Q


def text_config():
    cfg = NS(**dict(C.MODEL_DIMS))
    cfg.compress_ratios = list(C.COMPRESS_RATIOS)
    cfg.kv_source_layer_ids = list(C.KV_SOURCE_LAYERS)
    cfg.index_source_layer_ids = list(C.INDEX_SOURCE_LAYERS)
    cfg.engram_layer_ids = list(C.ENGRAM_LAYERS)
    cfg.dspark_target_layer_ids = list(C.DSPARK_TARGET_LAYERS)
    return cfg


def vllm_config():
    return NS(
        parallel_config=NS(
            tensor_parallel_size=C.TP,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=False,
            enable_batch_sharded_sampling=False,
        ),
        speculative_config=NS(
            method="dspark",
            num_speculative_tokens=5,
            enable_adaptive_verification=False,
            rejection_sample_method="block",
            draft_sample_method="probabilistic",
            synthetic_acceptance_rates=None,
        ),
        cache_config=NS(cache_dtype="fp8"),
        attention_config=NS(indexer_kv_dtype=None, indexer_sparse_logits=None),
        kernel_config=NS(moe_backend="aiter_flydsl_mxfp4_bf16"),
        model_config=NS(
            enable_trace_replay=False, return_sampling_mask=False, use_fp64_gumbel=False
        ),
        lora_config=None,
        watermark_config=None,
    )


def test_the_supported_deployment_is_not_refused():
    assert C.config_refusal(vllm_config(), text_config()) is None


def test_the_checkpoint_on_disk_is_the_one_the_step_is_built_for():
    import json
    import os

    path = "/data/DeepSeek-V4.1-Flash/config.json"
    if not os.path.exists(path):
        pytest.skip("no DeepSeek-V4.1-Flash checkpoint")
    with open(path) as f:
        assert C.model_refusal(NS(**json.load(f)["text_config"])) is None


def synthetic(rates):
    cfg = vllm_config()
    cfg.speculative_config.rejection_sample_method = "synthetic"
    cfg.speculative_config.synthetic_acceptance_rates = rates
    return cfg


@pytest.mark.parametrize(
    "length, words",
    [(3.51, (2, 0.51)), (1.0, (0, 0.0)), (6.0, (5, 0.0)), (4.0, (3, 0.0)), (1.25, (0, 0.25))],
)
def test_an_acceptance_length_is_served(length, words):
    # vLLM's minimum-variance schedule (SpeculativeConfig._acceptance_length_to_rates)
    drafts = length - 1
    full = int(drafts)
    rates = ([1.0] * full + [drafts - full] + [0.0] * (5 - full - 1))[:5]
    assert C.config_refusal(synthetic(rates), text_config()) is None
    nf, fr = C.forced_acceptance(rates)
    assert nf == words[0] and fr == pytest.approx(words[1])
    # the mean accepted drafts of the two words is the length's
    assert nf + fr == pytest.approx(drafts)


@pytest.mark.parametrize(
    "rates", [[0.9, 0.8, 0.7, 0.6, 0.5], [1.0, 0.5, 0.25, 0.0, 0.0], [1.0, 1.0, 0.5], [0.5, 0.5, 0.0, 0.0, 0.0]]
)
def test_other_acceptance_curves_are_refused(rates):
    why = C.config_refusal(synthetic(rates), text_config())
    assert why is not None and "synthetic acceptance" in why
    with pytest.raises(C.AcceptanceCurve):
        C.forced_acceptance(rates)


def test_real_verification_forces_nothing():
    assert C.forced_acceptance(None) is None


@pytest.mark.parametrize("dtype", [None, "auto", "fp8", "mxfp4"])
def test_both_indexer_key_formats_are_served(dtype):
    """FP8 rows, or with "mxfp4" the MXFP4 keys the `index_fp4` build scores."""
    cfg = vllm_config()
    cfg.attention_config.indexer_kv_dtype = dtype
    assert C.config_refusal(cfg, text_config()) is None


@pytest.mark.parametrize(
    "path, value, why",
    [
        ("parallel_config.tensor_parallel_size", 2 * C.TP, f"tensor parallel size {2 * C.TP}"),
        ("parallel_config.tensor_parallel_size", 2, "tensor parallel size 2"),
        ("parallel_config.data_parallel_size", 2, "parallelism"),
        ("parallel_config.decode_context_parallel_size", 8, "parallelism"),
        ("parallel_config.enable_expert_parallel", True, "expert parallelism"),
        ("parallel_config.enable_batch_sharded_sampling", True, "batch-sharded"),
        ("cache_config.cache_dtype", "fp8_e4m3", "KV cache dtype fp8_e4m3"),
        ("cache_config.cache_dtype", "bfloat16", "KV cache dtype bfloat16"),
        ("attention_config.indexer_kv_dtype", "bf16", "indexer cache dtype bf16"),
        ("attention_config.indexer_sparse_logits", True, "indexer_sparse_logits"),
        ("kernel_config.moe_backend", "aiter_triton_mxfp4_mxfp4", "MoE backend"),
        ("speculative_config", None, "speculative method None"),
        ("speculative_config.method", "eagle3", "speculative method eagle3"),
        ("speculative_config.num_speculative_tokens", 4, "4 speculative tokens"),
        ("speculative_config.enable_adaptive_verification", True, "adaptive"),
        ("speculative_config.rejection_sample_method", "fly", "rejection method fly"),
        ("speculative_config.rejection_sample_method", "standard", "standard"),
        ("lora_config", NS(), "LoRA"),
        ("watermark_config", NS(), "watermarking"),
        ("model_config.use_fp64_gumbel", True, "fp64 Gumbel"),
    ],
)
def test_other_deployments_are_refused(path, value, why):
    cfg = vllm_config()
    *parents, leaf = path.split(".")
    obj = cfg
    for name in parents:
        obj = getattr(obj, name)
    setattr(obj, leaf, value)
    refusal = C.config_refusal(cfg, text_config())
    assert refusal is not None and why in refusal


@pytest.mark.parametrize(
    "name, value",
    [(n, v) for n, v in C.MODEL_DIMS]
    + [
        ("compress_ratios", list(C.COMPRESS_RATIOS)),
        ("kv_source_layer_ids", list(C.KV_SOURCE_LAYERS)),
        ("index_source_layer_ids", list(C.INDEX_SOURCE_LAYERS)),
        ("engram_layer_ids", list(C.ENGRAM_LAYERS)),
        ("dspark_target_layer_ids", list(C.DSPARK_TARGET_LAYERS)),
    ],
)
def test_every_model_dimension_is_checked(name, value):
    cfg = text_config()
    changed = copy.copy(value)
    if isinstance(changed, list):
        changed = changed[:-1]
    elif isinstance(changed, str):
        changed = changed + "x"
    else:
        changed = changed * 2 + 1
    setattr(cfg, name, changed)
    refusal = C.config_refusal(vllm_config(), cfg)
    assert refusal is not None and refusal.startswith(name)
    delattr(cfg, name)
    assert C.model_refusal(cfg).startswith(name)


@pytest.mark.parametrize(
    "mask, refused", [("", False), ("  ", False), ("0:0-191", True), ("192", True)]
)
def test_a_cu_mask_in_the_environment_refuses(mask, refused):
    why = C.device_refusal({"HSA_CU_MASK": mask})
    assert (why is not None) == refused
    assert C.device_refusal({}) is None


BIN = (b"elf", "step", 256, 512, 315920, 16)


def admit(per_cu=1, cus=256, isa="gfx1250", wave=32, device="gfx1250:sramecc+", fail=None):
    def blocks(elf, symbol, threads, smem):
        if fail is not None:
            raise fail
        return per_cu

    return C.admission_refusal(
        [BIN, BIN], device, 32, cus, blocks, lambda elf: (isa, wave)
    )


@pytest.mark.parametrize(
    "kwargs, why",
    [
        ({}, None),
        ({"cus": 304}, None),  # 19 whole clusters of 16
        ({"cus": 255}, "holds 240 of the step's 256 CTAs"),
        ({"cus": 192}, "holds 192 of the step's 256 CTAs"),
        ({"per_cu": 0}, "holds 0 of the step's 256 CTAs"),
        ({"cus": 128, "per_cu": 2}, None),
        ({"isa": "gfx950"}, "built for gfx950, device is gfx1250"),
        ({"wave": 64}, "wave64, device wave size 32"),
        ({"isa": None, "wave": None}, None),
        ({"fail": RuntimeError("hipModuleLoadData: error 1")}, "cannot load step"),
        ({"fail": OSError("no libamdhip64")}, "cannot load step"),
    ],
)
def test_admission(kwargs, why):
    got = admit(**kwargs)
    assert got is None if why is None else (got is not None and why in got)


@pytest.mark.parametrize(
    "rows, reqs, served",
    [(6, 1, True), (12, 2, False), (48, 8, False), (5, 1, False), (8, 1, False),
     (12, 1, False), (0, 0, False), (6, 2, False)],
)
def test_only_one_request_of_six_rows_is_served(rows, reqs, served):
    assert C.step_rows_served(rows, reqs) is served


def msgpack_str(s: bytes) -> bytes:
    return bytes([0xA0 | len(s)]) + s if len(s) < 32 else b"\xd9" + bytes([len(s)]) + s


def test_a_code_object_names_its_isa_wave_symbol_and_scratch():
    elf = (
        b"\x7fELF.."
        + b"amdhsa.target" + msgpack_str(b"amdgcn-amd-amdhsa--gfx1250:sramecc+")
        + b".symbol" + msgpack_str(b"step_target.kd")
        + b".wavefront_size" + b"\x20"
        + b".private_segment_fixed_size" + b"\xcc\x90"
        + b".vgpr_spill_count" + b"\x00"
    )
    assert Q.code_object_target(elf) == ("gfx1250", 32)
    assert Q.entry_symbol(elf) == "step_target"
    assert Q.scratch_bytes(elf) == 0  # a private segment no VGPR spill uses
    assert Q.scratch_bytes(elf.replace(b"spill_count\x00", b"spill_count\x03")) == 0x90
    assert Q.code_object_target(b"\x7fELF") == (None, None)
    with pytest.raises(RuntimeError):
        Q.entry_symbol(b"\x7fELF")
