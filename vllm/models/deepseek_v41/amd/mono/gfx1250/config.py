# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) pull request 4542 at
# c7217c23f, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/gfx1250/config.py
# atom/mono/runtime/deployment.py
"""The one deployment the gfx1250 single-launch step is built for, and why a
deployment cannot run it.

DeepSeek-V4.1-Flash at TP4, one request a step, with DSpark and 5 draft tokens
(a verify of 6 rows), contexts up to 1M tokens, the `fp8_ds_mla` KV cache, the FP8 indexer cache and the FlyDSL MXFP4
routed experts. Three refusals, each None or the first reason:

- `config_refusal`: the serving configuration and the checkpoint's dimensions,
  from the config alone (no GPU, no FlyDSL);
- `device_refusal`: the process's environment;
- `admission_refusal`: what the built code objects ask of the device.

The kernels of a step wait for each other and for their TP peers, so every
rank must take the same verdict (`peer_memory.tp_agree`) before it launches.
"""

import os
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from .kernels import dims as D

TP = D.TP
SPEC_TOKENS = D.DSPARK_W
ROWS_PER_REQ = D.ROWS_PER_REQ
MAX_REQUESTS = 1
"""Requests a step: the kernels are built for concurrency 1 (their buffers'
capacity, `dims.MAX_REQ`, is wider)."""
MAX_ROWS = MAX_REQUESTS * ROWS_PER_REQ
NL, NDR = D.LAYERS, D.DRAFT_LAYERS

ARCH = "gfx1250"
KV_CACHE_DTYPES = ("auto", "fp8", "fp8_ds_mla", "nvfp4_ds_mla")
"""`--kv-cache-dtype` values the step is built for: those that resolve to the
`fp8_ds_mla` record on ROCm, and the `nvfp4_ds_mla` family."""
INDEXER_KV_DTYPES = (None, "auto", "fp8", "mxfp4")
"""Indexer cache dtypes the step is built for: FP8 rows ("auto" resolves to
them; 132-byte rows) and, with "mxfp4", MXFP4 keys in aiter's natural order
(68-byte rows), which the `index_fp4` build scores. The binding checks the
cache's rows (`tables.index_keys_fp4`)."""
MOE_BACKEND = "aiter_flydsl_mxfp4_bf16"
"""AITER's FlyDSL MXFP4 experts: gate/up-interleaved, shuffled w13, the layout
the step reads in place."""
REJECTION_METHODS = ("block", "synthetic")
"""Block verification, or acceptance at synthetic rates (a benchmark's
throughput measurement): the step's verify stage does both, the second for the
curve `forced_acceptance` takes."""
DRAFT_SAMPLE_METHODS = ("greedy", "probabilistic")

# The checkpoint's dimensions the kernels are compiled for (`kernels/dims.py`):
# (hf text config attribute, value).
MODEL_DIMS: tuple[tuple[str, Any], ...] = (
    ("hidden_size", D.HID),
    ("num_hidden_layers", D.LAYERS),
    ("num_attention_heads", D.Q_HEADS),
    ("head_dim", D.KV_DIM),
    ("q_lora_rank", D.Q_RANK),
    ("vocab_size", D.VOCAB),
    ("moe_intermediate_size", D.MOE_INTER),
    ("n_routed_experts", D.EXPERTS),
    ("num_experts_per_tok", D.TOPK),
    ("hc_mult", D.HC),
    ("index_n_heads", D.INDEX_HEADS),
    ("index_head_dim", D.INDEX_DIM),
    ("index_topk", 512),
    ("sliding_window", 128),
    ("qk_rope_head_dim", 64),
    ("num_nextn_predict_layers", D.DRAFT_LAYERS),
    ("dspark_n_routed_experts", D.DRAFT_EXPERTS),
    ("dspark_num_experts_per_tok", D.DRAFT_TOPK),
    ("dspark_block_size", D.DSPARK_W),
    ("dspark_markov_rank", 256),
    ("candidate_block_size", 8),
    ("hc_sinkhorn_iters", 20),
    ("n_shared_experts", 1),
    ("routed_scaling_factor", 1.5),
    ("swiglu_limit", 10.0),
    ("scoring_func", "sqrtsoftplus"),
    ("rms_norm_eps", D.RMS_EPS),
)
COMPRESS_RATIOS = (0, 0) + (2,) * 18 + (1,) * 20 + (0,) * D.DRAFT_LAYERS
KV_SOURCE_LAYERS = (2, 8, 14, 20)
INDEX_SOURCE_LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)
ENGRAM_LAYERS = (1, 14)
DSPARK_TARGET_LAYERS = (37, 38, 39)


class AcceptanceCurve(ValueError):
    """Synthetic acceptance rates the step's verify stage does not hold."""


def forced_acceptance(rates: Sequence[float] | None) -> tuple[int, float] | None:
    """vLLM's synthetic acceptance (`SpeculativeConfig.synthetic_acceptance_rates`:
    per-position unconditional rates, which `synthetic_acceptance_length`
    resolves to) as the verify stage's two words `(nf, fr)`: draft p is accepted
    with conditional rate 1 for p < nf, fr at p = nf and 0 past it. That is the
    minimum-variance schedule of an acceptance length; any other curve raises
    `AcceptanceCurve`. None (real verification) gives None."""
    if rates is None:
        return None
    rates = [float(r) for r in rates]
    if len(rates) != SPEC_TOKENS:
        raise AcceptanceCurve(
            f"synthetic acceptance over {len(rates)} positions (the step verifies "
            f"{SPEC_TOKENS} drafts)"
        )
    cond = [r / prev if prev > 0.0 else 0.0 for r, prev in zip(rates, [1.0, *rates[:-1]])]
    nf = 0
    while nf < SPEC_TOKENS and cond[nf] >= 1.0:
        nf += 1
    fr = cond[nf] if nf < SPEC_TOKENS else 0.0
    if not 0.0 <= fr < 1.0 or any(c != 0.0 for c in cond[nf + 1 :]):
        raise AcceptanceCurve(
            f"synthetic acceptance rates {rates} (the step takes 1 .. 1, f, 0 .. 0: "
            "an acceptance length)"
        )
    return nf, fr


def _acceptance_refusal(spec: Any) -> str | None:
    if spec is None or spec.rejection_sample_method != "synthetic":
        return None
    try:
        forced_acceptance(spec.synthetic_acceptance_rates)
    except AcceptanceCurve as err:
        return str(err)
    return None


def first_refusal(checks: Iterable[tuple[bool, str]]) -> str | None:
    """The reason of the first `(ok, reason)` that is not ok, or None."""
    for ok, reason in checks:
        if not ok:
            return reason
    return None


def model_refusal(text_config: Any) -> str | None:
    """Why the checkpoint is not the one the kernels are compiled for, or None.
    `text_config`: the HF text config (`hf_config`, or its `text_config`)."""
    checks = [
        (
            getattr(text_config, name, None) == value,
            f"{name} {getattr(text_config, name, None)} (the step is built for {value})",
        )
        for name, value in MODEL_DIMS
    ]
    for name, value in (
        ("compress_ratios", COMPRESS_RATIOS),
        ("kv_source_layer_ids", KV_SOURCE_LAYERS),
        ("index_source_layer_ids", INDEX_SOURCE_LAYERS),
        ("engram_layer_ids", ENGRAM_LAYERS),
        ("dspark_target_layer_ids", DSPARK_TARGET_LAYERS),
    ):
        got = getattr(text_config, name, None)
        checks.append(
            (
                got is not None and tuple(got) == value,
                f"{name} {got} (the step is built for {list(value)})",
            )
        )
    return first_refusal(checks)


def config_refusal(vllm_config: Any, text_config: Any) -> str | None:
    """Why this deployment cannot run the single-launch step, or None. Read
    from the configuration alone, so every TP rank reaches the same verdict."""
    par = vllm_config.parallel_config
    spec = vllm_config.speculative_config
    cache = vllm_config.cache_config
    attention = vllm_config.attention_config
    kernel = vllm_config.kernel_config
    model = vllm_config.model_config
    method = None if spec is None else spec.method
    checks = [
        (
            par.tensor_parallel_size == TP,
            f"tensor parallel size {par.tensor_parallel_size} (the step is TP{TP})",
        ),
        (
            par.pipeline_parallel_size == 1
            and par.data_parallel_size == 1
            and par.prefill_context_parallel_size == 1
            and par.decode_context_parallel_size == 1,
            "pipeline, data or context parallelism",
        ),
        (not par.enable_expert_parallel, "expert parallelism"),
        (
            not getattr(par, "enable_batch_sharded_sampling", False),
            "batch-sharded sampling",
        ),
        (
            cache.cache_dtype in KV_CACHE_DTYPES,
            f"KV cache dtype {cache.cache_dtype} (the step reads fp8_ds_mla or "
            "nvfp4_ds_mla records)",
        ),
        (
            attention.indexer_kv_dtype in INDEXER_KV_DTYPES,
            f"indexer cache dtype {attention.indexer_kv_dtype} (the step reads FP8 "
            "or MXFP4 index rows)",
        ),
        (
            not attention.indexer_sparse_logits,
            "indexer_sparse_logits (the step scores its own index rows)",
        ),
        (
            kernel.moe_backend == MOE_BACKEND,
            f"MoE backend {kernel.moe_backend} (the step reads the experts of "
            f"--moe-backend {MOE_BACKEND} in place)",
        ),
        (method == "dspark", f"speculative method {method} (the step drafts with DSpark)"),
        (
            spec is None or spec.num_speculative_tokens == SPEC_TOKENS,
            f"{getattr(spec, 'num_speculative_tokens', None)} speculative tokens "
            f"(the step verifies {SPEC_TOKENS})",
        ),
        (
            spec is None or not spec.enable_adaptive_verification,
            "adaptive verification (a request's verify is all "
            f"{ROWS_PER_REQ} rows)",
        ),
        (
            spec is None or spec.rejection_sample_method in REJECTION_METHODS,
            f"rejection method {getattr(spec, 'rejection_sample_method', None)} "
            f"(the step verifies with {' or '.join(REJECTION_METHODS)})",
        ),
        (_acceptance_refusal(spec) is None, _acceptance_refusal(spec) or ""),
        (
            spec is None or spec.draft_sample_method in DRAFT_SAMPLE_METHODS,
            f"draft sample method {getattr(spec, 'draft_sample_method', None)}",
        ),
        (getattr(vllm_config, "lora_config", None) is None, "LoRA adapters"),
        (getattr(vllm_config, "watermark_config", None) is None, "watermarking"),
        (
            not (
                getattr(model, "enable_trace_replay", False)
                or getattr(model, "return_sampling_mask", False)
                or getattr(model, "use_fp64_gumbel", False)
            ),
            "trace replay, sampling masks or fp64 Gumbel noise",
        ),
    ]
    why = first_refusal(checks)
    return why if why is not None else model_refusal(text_config)


def device_refusal(environ: Any = None) -> str | None:
    """Why the process's environment cannot run the step, from what is known
    before anything is built, or None. What the built code objects ask of the
    device is `admission_refusal`.

    A CU mask is refused here: the launch's clusters of `dims.CL` CTAs do not
    dispatch on a masked device, while the runtime and the occupancy query
    still report the unmasked one."""
    environ = os.environ if environ is None else environ
    mask = environ.get("HSA_CU_MASK", "").strip()
    if mask:
        return (
            f"HSA_CU_MASK={mask} (a masked device does not dispatch the step's "
            f"clusters of {D.CL})"
        )
    return None


Binary = tuple[bytes, str, int, int, int, int]
"""`(elf, symbol, grid, threads, dynamic LDS bytes, cluster)` of one kernel."""


def admission_refusal(
    binaries: Sequence[Binary],
    gcn_arch_name: str,
    wave_size: int,
    compute_units: int,
    blocks_per_cu: Callable[[bytes, str, int, int], int],
    code_object_target: Callable[[bytes], tuple[str | None, int | None]],
) -> str | None:
    """Why the device cannot run the step's built code objects, or None.

    The step is `dims.CTAS` persistent CTAs that wait for each other through a
    device-wide counter. A device that cannot keep all of them resident makes
    every hand-off run out its poll, and the results are wrong; such a device
    keeps vLLM's regular path. Asked of the code object and the runtime: the
    code object's ISA and wave width against the device's, and the CTAs of the
    loaded kernel the device keeps resident (HIP occupancy a CU, over whole
    clusters of CUs)."""
    device_isa = str(gcn_arch_name).split(":")[0]
    for elf, symbol, grid, threads, dyn_smem, cluster in binaries:
        isa, wave = code_object_target(elf)
        if isa is not None and isa != device_isa:
            return f"code object built for {isa}, device is {device_isa}"
        if wave is not None and wave != wave_size:
            return f"code object is wave{wave}, device wave size {wave_size}"
        try:
            per_cu = blocks_per_cu(elf, symbol, threads, dyn_smem)
        except (RuntimeError, OSError) as err:
            return f"the runtime cannot load {symbol} on this device: {err}"
        resident = (int(compute_units) // cluster) * cluster * per_cu
        if resident < grid:
            return (
                f"device holds {resident} of the step's {grid} CTAs "
                f"({compute_units} CUs, {per_cu} CTA a CU at {dyn_smem} B dynamic "
                f"LDS, whole clusters of {cluster}): a device-wide hand-off would "
                "wait for CTAs that cannot be resident"
            )
    return None


def step_rows_served(rows: int, num_reqs: int) -> bool:
    """A decode step the step kernel takes: whole requests of `ROWS_PER_REQ`
    rows (the anchor and its drafts), at most `MAX_REQUESTS`."""
    return 0 < rows <= MAX_ROWS and rows == num_reqs * ROWS_PER_REQ
