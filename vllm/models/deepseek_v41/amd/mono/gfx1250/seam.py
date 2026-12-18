# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Where the gfx1250 step kernel meets vLLM's model runner (`--monokernel` on
CDNA5).

A decode step of one request with its five drafts is one target launch and
one draft launch (`runner.StepRunner`) in place of the target forward, the LM
head, the sampler and verification, and the DSpark proposal:

- `StepSeam.takes` (the model state's `step_runs_eagerly`): whether the kernel
  serves the scheduled batch, from host state only, so every TP rank decides
  alike. A served step runs outside vLLM's CUDA graph; the runner replays its
  own.
- `StepSeam.step_metadata` (the model state's attention-metadata build): the
  step's block tables and state blocks, from the runner's own tables. vLLM's
  metadata builders are not run for a taken batch.
- `StepSeam.forward` (from `DeepseekV4Model.forward`): the Engram rows and the
  two launches.
- `StepSeam.take` (the samplers): the emitted tokens and the verdict.
- `StepSeam.drafts` (`DSparkSpeculator.propose`): the next step's drafts.

Any other batch (prefill, more requests, a request whose sampling the kernel
does not hold) runs vLLM's regular path, which reads and writes the same
caches.

`VLLM_DSV41_MONO_CHECK=1` runs the regular forward before each served step
and logs how far the kernel's hidden states are from it.
Check mode also writes every buffer's address range, a file a rank
(`VLLM_DSV41_MONO_CHECK_MAP` prefix), for placing a device memory fault.
"""

import os
import time
import weakref
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# The model module imports this one, possibly before the worker's TP group
# exists; the step's modules size themselves from that group when imported
# (`kernels/dims.py`), so they are imported where a step first needs them.
KV_RECORD = {"auto": "fp8", "fp8": "fp8", "fp8_ds_mla": "fp8", "nvfp4_ds_mla": "fp4"}
CHECK_ENV = "VLLM_DSV41_MONO_CHECK"
# Fewer launches between two target launches, each off unless "1" (not yet validated on a GPU):
#   TABLE_REUSE  the runner gathers a served batch's block tables, and this seam maps them to kernel blocks, when a
#                block table changed, not every step; the runner computes no slot mappings for it;
#   ROUND        the drafts the kernel drew are stored by vLLM's state update (one launch), and, once the state
#                preparation launch's values matched vLLM's on the first served steps (`runner.ROUND_CHECKS`), it fills
#                the step's positions, input ids, sequence lengths and lookback window from the request states instead
#                of three vLLM launches.
# Neither applies in check mode, where the regular forward reads all of them every step.
TABLE_REUSE_ENV = "VLLM_DSV41_MONO_TABLE_REUSE"
ROUND_ENV = "VLLM_DSV41_MONO_ROUND"
# "1": a step the regular path served (a request's prefill, with the first drafts it draws) releases its tokens when
# all of its GPU work is done, not while the drafts are still being drawn. The kernel's next step queues behind those
# drafts either way, so the request ends when it did; its first token is later by the drafts' GPU time (about 2.5 ms
# of TTFT) and the time from it to the second token shorter by the same. Off by default.
HOLD_OUTPUT_ENV = "VLLM_DSV41_MONO_HOLD_OUTPUT"
CHECK_MAP_ENV = "VLLM_DSV41_MONO_CHECK_MAP"  # prefix of each rank's address map (check mode)

_draft: Any = None  # the DSpark model of this worker (a weak reference)
_seam: "StepSeam | None" = None


def register_draft(model) -> None:
    """The DSpark draft model, as it is constructed."""
    global _draft
    _draft = weakref.ref(model)


def serving() -> "StepSeam | None":
    """The seam, when the step being run is the kernel's."""
    return _seam if _seam is not None and _seam.batch is not None else None


def on(vllm_config) -> bool:
    """`--monokernel` on a CDNA5 (gfx1250) GPU."""
    from vllm.platforms import current_platform

    if not current_platform.is_rocm() or not vllm_config.kernel_config.monokernel:
        return False
    from vllm.platforms.rocm import get_cdna_version

    return get_cdna_version() == 5


def deployment_refusal(vllm_config) -> str | None:
    """Why `--monokernel` cannot run this deployment on gfx1250, or None.
    From the configuration and the environment: identical on every rank."""
    from . import config as C
    from .buffers import ILW

    text = vllm_config.model_config.hf_config
    text = getattr(text, "text_config", text)
    why = C.config_refusal(vllm_config, text) or C.device_refusal()
    if why is None and vllm_config.model_config.max_model_len > ILW:
        why = (
            f"max_model_len {vllm_config.model_config.max_model_len} "
            f"(the step's index scorer holds {ILW} tokens)"
        )
    return why


def request_refusal(sampler, req_idx: int, params) -> str | None:
    """Why the kernel does not sample a request, or None. It holds
    temperature, top-p and a seed; everything else is vLLM's sampler's."""
    from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
    from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
    from vllm.v1.worker.gpu.sample.penalties import PenaltiesState

    def state(cls):
        return next(p for p in sampler.logits_processors if isinstance(p, cls))

    states = sampler.sampling_states
    if any(
        not isinstance(p, (LogitBiasState, PenaltiesState, BadWordsState))
        for p in sampler.logits_processors
    ):
        return "custom logits processors"
    if params.logprobs is not None or getattr(params, "prompt_logprobs", None) is not None:
        return "logprobs"
    if getattr(params, "structured_outputs", None) is not None:
        return "structured outputs"
    if states.min_p.np[req_idx] != 0.0:
        return "min_p"
    if states.top_k.np[req_idx] != states.vocab_size:
        return f"top_k {states.top_k.np[req_idx]}"
    bias = state(LogitBiasState)
    if (
        bias.num_allowed_token_ids.np[req_idx]
        or bias.num_logit_bias.np[req_idx]
        or bias.restore_when_all_masked.np[req_idx]
        or bias.num_stop_token_ids.np[req_idx]
    ):
        return "logit bias, allowed token ids or min_tokens"
    if state(PenaltiesState).use_penalty[req_idx]:
        return "penalties"
    if state(BadWordsState).num_bad_words.np[req_idx]:
        return "bad words"
    thinking = sampler.thinking_budget_state
    if thinking.enabled and thinking.use_thinking_budget[req_idx]:
        return "a thinking budget"
    return None


class StepSeam:
    def __init__(self, vllm_config, model, sampler) -> None:
        global _seam
        from . import config as C

        self.C = C
        self.rows = C.ROWS_PER_REQ
        self.vllm_config = vllm_config
        self.model = getattr(model, "language_model", model)
        self.sampler = sampler
        self.kv_rec = KV_RECORD[vllm_config.cache_config.cache_dtype]
        spec = vllm_config.speculative_config
        self.forced = self.C.forced_acceptance(
            spec.synthetic_acceptance_rates if spec.rejection_sample_method == "synthetic" else None
        )
        self.masked = bool(vllm_config.model_config.masked_token_ids)
        self.check = os.environ.get(CHECK_ENV, "0") == "1"
        self.reuse_tables = os.environ.get(TABLE_REUSE_ENV, "0") == "1" and not self.check
        self.round = os.environ.get(ROUND_ENV, "0") == "1" and not self.check
        self.hold_output = os.environ.get(HOLD_OUTPUT_ENV, "0") == "1"
        self._mapped: tuple | None = None  # (the runner's tables, vLLM's groups) -> the step's kernel tables (`_inputs`)
        # (ROUND) vLLM's request states of the step being prepared, and whether vLLM left the step's positions, input
        # ids, sequence lengths and lookback window to the preparation launch (the model state's `prepare_inputs`)
        self.state: tuple | None = None
        self.inputs_left = False
        self.req_ok = torch.zeros(sampler.sampling_states.max_num_reqs, dtype=torch.bool).numpy()
        self.runner: Any = None
        self.off: str | None = None  # why the kernel serves nothing more
        self.batch: Any = None  # the scheduled batch the kernel takes (`takes`)
        self.inputs: tuple | None = None  # its tables, state blocks and table rows (`step_metadata`)
        self.input_batch: Any = None  # its input batch
        self._skipped: tuple | None = None  # its empty attention metadata and vLLM's builders of it (`step_metadata`)
        self._by_layer: tuple | None = None
        self.served: Any = None  # the input batch whose target launch ran
        self.steps = self.fallbacks = 0
        self.regular_decode = 0  # the decode batches (no prefill in them) of `fallbacks`
        self.marks: dict[str, float] = {}  # host times on the way to the next step (the runner's timeline)
        self.check_rows = self.check_same = self.check_first = 0
        self._aux: list[torch.Tensor] = []
        _seam = self

    # ------------------------------------------------------------ requests
    def request_added(self, req_idx: int, params) -> None:
        why = request_refusal(self.sampler, req_idx, params)
        if why is not None:
            logger.info_once("gfx1250 step: a request keeps vLLM's regular path: %s.", why)
        self.req_ok[req_idx] = why is None

    # ------------------------------------------------------------ a step
    def _refusal(self, batch) -> str | None:
        if self.off is not None:
            return self.off
        if self.masked:
            return "masked token ids"
        if batch.has_prefill or len(batch.req_ids) != self.C.MAX_REQUESTS or batch.num_tokens != self.rows:
            return "not one request's verify rows"
        drafts = batch.num_draft_tokens_np
        if drafts is None or int(drafts[0]) != self.C.SPEC_TOKENS:
            return "a request without its drafts"
        if not self.req_ok[batch.idx_mapping_np].all():
            return "a request's sampling"
        return None

    def takes(self, batch) -> bool:
        """Whether the kernel serves the scheduled batch (`BatchReqState`).
        The first served step builds the runner, collectively."""
        self.served = None
        self.marks["batch"] = time.perf_counter()
        why = self._refusal(batch)
        if why is None and self.runner is None:
            why = self._build()
        if why is not None:
            self.batch = None
            self.fallbacks += 1
            if not batch.has_prefill:
                # A decode step on the regular path costs several served steps (many more when the TP group spans
                # hosts and its collectives cross them): counted, and logged at 1, 2, 4, 8, ... of them.
                self.regular_decode += 1
                if self.regular_decode & (self.regular_decode - 1) == 0:
                    logger.info(
                        "gfx1250 step: %d decode steps on vLLM's regular path so far (%d served); this one: %s",
                        self.regular_decode, self.steps, why,
                    )
            if self.runner is not None:
                self.runner.forget_drafts()  # the regular path draws the next drafts
            return False
        self.batch = batch
        return True

    def holds_output(self, input_batch) -> bool:
        """Whether the regular path's step for `input_batch` releases its
        tokens only once its GPU work, the drafts it draws included, is done
        (`HOLD_OUTPUT_ENV`): while the kernel serves decode, for a batch it
        did not serve."""
        held = self.hold_output and self.off is None and self.served is not input_batch
        if held:
            logger.info_once("gfx1250 step: a regular step's tokens are released when its drafts are drawn.")
        return held

    def _build(self) -> str | None:
        from vllm.v1.worker.gpu.spec_decode.utils import get_parallel_drafting_token_id

        from .runner import StepRunner
        from .weights import MonoUnsupported

        draft = _draft() if _draft is not None else None
        if draft is None:
            self.off = "no DSpark draft model"
            return self.off
        text = self.vllm_config.model_config.hf_config
        text = getattr(text, "text_config", text)
        try:
            self.runner = StepRunner(
                self.model.model, self.model.lm_head, draft.model, text, self.kv_rec,
                self.forced, get_parallel_drafting_token_id(text), state_prep=self.round,
            )
        except MonoUnsupported as err:
            self.off = str(err)
            logger.warning("gfx1250 step: off, vLLM's regular path serves decode: %s", err)
            return self.off
        draft.step_drafts = self.drafts
        base = self.model.model
        dev = self.runner.device
        self._aux = [
            torch.zeros(self.rows, self.C.D.HID, dtype=torch.bfloat16, device=dev)
            for _ in base.aux_hidden_state_layers
        ]
        # each row's request, its row of the block tables: one request a step
        self._table_rows = torch.zeros(self.rows, dtype=torch.int32, device=dev)
        logger.info("gfx1250 step: serving decode (kv %s%s)", self.kv_rec, ", check mode" if self.check else "")
        if self.check:
            path = f"{os.environ.get(CHECK_MAP_ENV, '/tmp/gfx1250_step')}.rank{self.runner.rank}.map"
            with open(path, "w") as f:
                for lo, hi, name in self.runner.tables.address_map():
                    f.write(f"{lo:#x} {hi:#x} {name}\n")
        return None

    def step_metadata(self, input_batch, block_tables, slot_mappings, attn_groups, regular=None) -> dict | None:
        """A taken batch's attention metadata: none. The kernel reads the
        runner's block tables, taken here; vLLM's own builders (a launch or
        more a cache group, ~1.3 ms of host time a step with the GPU idle)
        are not run for it. `regular()` builds vLLM's metadata of the batch:
        kept for a step the kernel declines once the forward has it
        (`_decline`), which the regular path then serves.

        Returns None for a batch the kernel does not take, for tables it
        cannot address (the regular path then serves, with vLLM's metadata)
        and in check mode, where the regular forward runs beside the kernel
        and needs vLLM's metadata.
        """
        self.marks["metadata"] = time.perf_counter()
        self.inputs = self.input_batch = self._skipped = None
        if self.batch is None:
            return None
        got = self._inputs(input_batch, block_tables, slot_mappings, attn_groups)
        if isinstance(got, str):
            self.off, self.batch = f"a served step's inputs: {got}", None
            logger.warning("gfx1250 step: off, vLLM's regular path serves decode: %s", got)
            self.runner.forget_drafts()
            return None
        self.inputs, self.input_batch = got, input_batch
        if self.check:
            return None
        # a served step reads no attention metadata (the kernel hashes and looks up Engram too): an empty dict, which
        # a declined step fills with vLLM's
        self._skipped = ({}, regular)
        return self._skipped[0]

    def fills_inputs(self) -> bool:
        """Whether the preparation launch fills the next served step's
        positions, input ids, sequence lengths and lookback window itself
        (`ROUND_ENV`, once its values matched vLLM's: `StepRunner.round_ok`)."""
        return self.round and self.off is None and self.runner is not None and self.runner.round_ok

    def _decline(self, why: str, base, args):
        """A taken step the kernel does not run after all: the kernel serves
        nothing more, and vLLM's regular forward serves this step -- over
        vLLM's attention metadata, built now when the step's builders were
        skipped."""
        self.off, self.batch, self.inputs = why, None, None
        logger.warning("gfx1250 step: off, vLLM's regular path serves decode: %s", why)
        self.runner.forget_drafts()
        skipped, self._skipped = self._skipped, None
        if skipped is not None:
            metadata, regular = skipped
            if regular is None:
                raise RuntimeError(f"gfx1250 step declined with no attention metadata to fall back on: {why}")
            metadata.update(regular())
        return base.forward_layers(*args)

    def _groups(self, attn_groups) -> dict:
        """Cache layer name -> its attention group (vLLM's, fixed after startup)."""
        if self._by_layer is None or self._by_layer[0] is not attn_groups:
            names = {name: g for groups in attn_groups for g in groups for name in g.layer_names}
            self._by_layer = (attn_groups, names)
        return self._by_layer[1]

    def _inputs(self, input_batch, block_tables, slot_mappings, attn_groups) -> tuple | str:
        """The step's block tables (the sliding-window caches', the
        compressed caches', the compressor state caches') and table rows, or
        why they are not what the kernel addresses. A cache's table is its
        group's, mapped to the cache's kernel blocks as vLLM's builders map
        it."""
        from .inputs import step_refusal

        end = int(input_batch.seq_lens_cpu_upper_bound[: input_batch.num_reqs].max())
        kept = self._mapped
        if self.reuse_tables and kept is not None and kept[0] is block_tables and kept[1] is attn_groups:
            # the runner gathered nothing since (the same tuple of tables: `ModelState.step_reuses_tables`): the kernel
            # block tables mapped from them stand (a launch a cache group otherwise)
            windows, compressed, states = kept[2]
            logger.info_once("gfx1250 step: the block tables of a served step are gathered when one changed.")
            why = step_refusal(input_batch.num_tokens, end, min(w.shape[1] for w in windows))
            return why if why is not None else (windows, compressed, states, self._table_rows)
        self._mapped = None
        t, groups, mapped = self.runner.tables, self._groups(attn_groups), {}

        def table(prefix):
            group = groups.get(prefix)
            if group is None:
                return None
            gid = group.kv_cache_group_id
            if gid not in mapped:
                mapped[gid] = group.map_to_kernel_block_table(block_tables[gid])
            return mapped[gid]

        windows = [table(layer.attn.swa_cache_layer.prefix) for layer in t.layers + t.dlayers]
        if any(w is None for w in windows):
            return "a layer whose sliding-window cache has no attention group"
        compressed, states = {}, {}
        for i in t.owners:
            attn = t.layers[i].attn
            main, index = table(attn.compressed_cache_prefix), table(attn.indexer.k_cache.prefix)
            if main is None or main is not index:
                return f"layer {i}: the compressed and index caches are not one cache group"
            compressed[i] = main
            if i in t.caches["state"]:
                ring = table(attn.compressor.state_cache.prefix)
                if ring is None:
                    return f"layer {i}: the compressor state cache has no attention group"
                # a request's ring is one block, the first of its table (vLLM's CompressorMetadataBuilder: a row's
                # slot is that block * RING + position % RING; the runner's slot mapping, a paged cache's, is not it):
                # the preparation launch reads it there
                states[i] = ring
        why = step_refusal(input_batch.num_tokens, end, min(w.shape[1] for w in windows))
        if why is not None:
            return why
        if self.reuse_tables:
            self._mapped = (block_tables, attn_groups, (windows, compressed, states))
        return windows, compressed, states, self._table_rows

    def _check_inputs(self, md: dict) -> None:
        """Check mode: the tables the step reads against the ones in vLLM's
        metadata (what the regular path's kernels read)."""
        windows, compressed, states, _ = self.inputs
        t, bad = self.runner.tables, []
        for layer, mine in zip(t.layers, windows):
            theirs = md[layer.attn.swa_cache_layer.prefix].block_table
            if mine.shape != theirs.shape or not torch.equal(mine, theirs):
                bad.append(f"window table of layer {layer.attn.layer_id}")
        for i, mine in compressed.items():
            attn = t.layers[i].attn
            for prefix in (attn.compressed_cache_prefix, attn.indexer.k_cache.prefix):
                theirs = md[prefix].block_table
                if mine.shape != theirs.shape or not torch.equal(mine, theirs):
                    bad.append(f"table of {prefix}")
            if i in states:
                slots = md[attn.compressor.state_cache.prefix].slot_mapping
                theirs = int(slots[0]) // self.C.D.RING
                if theirs != int(states[i][0, 0]):
                    bad.append(f"state block of layer {i} ({int(states[i][0, 0])}, vLLM's {theirs})")
        rows = md[t.layers[0].attn.swa_cache_layer.prefix].token_to_req_indices
        if rows is None or bool(rows[: self.rows].any()):
            bad.append("the rows' request")
        if bad:
            logger.error("gfx1250 step check %d: the step's inputs differ from vLLM's metadata: %s", self.steps, bad[:6])
        elif self.steps < 2:
            logger.info("gfx1250 step check %d: the step's tables and state blocks are those of vLLM's metadata", self.steps)

    def forward(self, base, input_ids, positions, intermediate_tensors, inputs_embeds, lookback_token_ids):
        """The target forward of a served step: `(hidden states, aux hidden
        states)`."""
        from vllm.forward_context import get_forward_context

        args = (input_ids, positions, intermediate_tensors, inputs_embeds, lookback_token_ids)
        self.marks["forward"] = time.perf_counter()
        batch, got = self.batch, self.inputs
        rows = positions.shape[0]
        if got is None or input_ids is None or rows != self.rows:
            return self._decline(f"a taken step reached the model with {rows} rows and no step inputs", base, args)
        if self.check:
            self._check_inputs(get_forward_context().attn_metadata)
        windows, compressed, states, table_rows = got
        if lookback_token_ids is None:
            return self._decline("a taken step reached the model with no lookback window", base, args)
        ref = None
        if self.check:
            if self.steps < 2:
                torch.cuda.synchronize()
                bad = self.runner.check_inputs(input_ids, positions, table_rows, states, lookback_token_ids)
                if bad:
                    logger.error("gfx1250 step check %d: the preparation launch's %s differ from their definition", self.steps, bad)
                else:
                    logger.info("gfx1250 step check %d: the preparation launch wrote the step's inputs as defined", self.steps)
            ref = base.forward_layers(*args)
            torch.cuda.synchronize()
            end = int(self.input_batch.seq_lens_cpu_upper_bound[: self.input_batch.num_reqs].max())
            logger.info("gfx1250 step check %d: launching the step (request ends at %d)", self.steps, end)
        from .weights import MonoUnsupported

        states_np = self.sampler.sampling_states
        idx = batch.idx_mapping_np
        try:
            self.runner.step(
                input_ids, positions, table_rows, windows, compressed, states, lookback_token_ids,
                batch.req_ids, states_np.temperature.np[idx], states_np.top_p.np[idx],
                [int(states_np.seeds.np[i]) if states_np.seeds_set[i] else None for i in idx],
                draft_temperatures=states_np.draft_temperature.np[idx], marks=self.marks,
                state=self.state if self.round else None, state_only=self.inputs_left,
            )
        except MonoUnsupported as err:  # refused before any launch: the regular path serves the step
            return self._decline(f"a taken step's launch: {err}", base, args)
        self.marks = {}
        self.served = self.input_batch
        self.steps += 1
        hidden = self.runner.hidden(rows)
        if ref is not None:
            ref = (ref[0] if isinstance(ref, tuple) else ref)[:rows]
            self._compare(ref, hidden, "model")
            # what the difference means for the output: the two paths' top tokens, through the same LM head
            top = [self.model.compute_logits(h).argmax(-1) for h in (ref, hidden)]
            same = top[0] == top[1]
            self.check_rows += rows
            self.check_same += int(same.sum())
            self.check_first += int(same[0])
            logger.info(
                "gfx1250 step check %d: top token agrees on %d of %d rows (%s | %s); so far %d of %d rows, "
                "%d of %d first rows",
                self.steps, int(same.sum()), rows, top[0].tolist(), top[1].tolist(),
                self.check_same, self.check_rows, self.check_first, self.steps,
            )
        return hidden, self._aux

    def _compare(self, ref: torch.Tensor, hidden: torch.Tensor, what: str) -> None:
        a, b = ref[: hidden.shape[0]].float(), hidden.float()
        err = (a - b).norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-12)
        cos = torch.nn.functional.cosine_similarity(a, b, dim=-1)
        logger.info(
            "gfx1250 step check %d, %s: relative error by row %s, cosine min %.5f",
            self.steps, what, " ".join(f"{e:.4f}" for e in err.tolist()), float(cos.min()),
        )

    # ------------------------------------------------------------ outputs
    def take(self, input_batch):
        """The served step's `SamplerOutput`, or None for another batch."""
        from vllm.v1.worker.gpu.sample.output import SamplerOutput

        if self.served is None or self.served is not input_batch:
            return None
        out, num_sampled, num_rejected = self.runner.verify_outputs(input_batch.num_reqs)
        self.marks["take"] = time.perf_counter()
        return SamplerOutput(
            sampled_token_ids=out,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,  # the accepted drafts and the bonus token
            num_rejected=num_rejected,
        )

    def drafts(self, input_batch) -> torch.Tensor | None:
        """The next step's drafts `[requests, 5]` (int32, for the caller to
        copy) when the kernel served `input_batch`, else None (the DSpark
        proposal runs)."""
        served, self.served = self.served, None
        if self.runner is not None:  # before DSpark's proposal too: in stream order, as the step's own
            self.runner.launch_draft()
        if served is None or served is not input_batch:
            return None
        self.marks["drafts"] = time.perf_counter()
        return self.runner.draft_ids(input_batch.num_reqs)


def step_sampler(base, seam: StepSeam):
    """`base` (vLLM's sampler or rejection sampler) as an object of a subclass
    of its class sharing its state: it returns the kernel's tokens on the
    steps the kernel served and the base's otherwise, and tells the seam of
    each request the sampler is given."""
    cls = type(base)

    def call(self, logits, input_batch, *args, **kwargs):
        out = seam.take(input_batch)
        if out is None:
            return cls.__call__(self, logits, input_batch, *args, **kwargs)
        return out

    members: dict[str, Any] = {"__call__": call}
    if hasattr(cls, "add_request"):

        def add_request(self, req_idx, sampling_params) -> None:
            cls.add_request(self, req_idx, sampling_params)
            seam.request_added(req_idx, sampling_params)

        members["add_request"] = add_request
    wrapper = type("Step" + cls.__name__, (cls,), members)
    out = wrapper.__new__(wrapper)
    out.__dict__ = base.__dict__
    return out
