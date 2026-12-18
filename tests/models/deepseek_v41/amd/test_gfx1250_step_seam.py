# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gfx1250 step's seam with vLLM's model runner (`seam`): which batches
the kernel takes, whose outputs the samplers and the DSpark proposal return.
Host-only: a stand-in runner, no device."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

pytest.importorskip("flydsl")

from vllm.models.deepseek_v41.amd.mono.gfx1250 import seam as S  # noqa: E402

from .test_gfx1250_step_config import text_config, vllm_config  # noqa: E402


class Runner:
    round_ok = False

    def __init__(self):
        self.forgot = 0
        self.asked = []
        self.calls = []

    def forget_drafts(self, req_ids=None):
        self.forgot += 1

    def launch_draft(self):
        self.calls.append("draft")

    def verify_outputs(self, requests):
        out = torch.tensor([[11, 12, 13, -1, -1, -1]], dtype=torch.int64)
        return out[:requests], torch.tensor([3])[:requests], torch.tensor([3])[:requests]

    def draft_ids(self, requests):
        self.asked.append(requests)
        self.calls.append("ids")
        return torch.arange(5, dtype=torch.int32).view(1, 5)


def config(**model):
    cfg = vllm_config()
    extra = dict(hf_config=text_config(), max_model_len=1 << 20, masked_token_ids=None)
    cfg.model_config = NS(**{**vars(cfg.model_config), **extra, **model})
    return cfg


def sampler(max_reqs=4):
    return NS(sampling_states=NS(max_num_reqs=max_reqs))


def seam(**model):
    s = S.StepSeam(config(**model), NS(), sampler())
    s.runner = Runner()
    s.req_ok[:] = True
    return s


def batch(**changes):
    b = dict(req_ids=["a"], num_tokens=6, has_prefill=False,
             num_draft_tokens_np=np.array([5], dtype=np.int32), idx_mapping_np=np.array([2]))
    b.update(changes)
    return NS(**b)


def test_the_deployment_check_reads_the_configuration(monkeypatch):
    monkeypatch.delenv("HSA_CU_MASK", raising=False)
    assert S.deployment_refusal(config()) is None
    cfg = config()
    cfg.model_config.max_model_len = (1 << 20) + 1
    assert "index scorer" in S.deployment_refusal(cfg)
    cfg = config()
    cfg.cache_config.cache_dtype = "bf16"
    assert "KV cache dtype bf16" in S.deployment_refusal(cfg)
    assert S.KV_RECORD["nvfp4_ds_mla"] == "fp4" and S.KV_RECORD["auto"] == "fp8"


def test_one_request_with_its_drafts_is_the_kernels():
    s = seam()
    assert s.takes(batch()) and S.serving() is s and s.fallbacks == 0


@pytest.mark.parametrize(
    "changes",
    [
        dict(has_prefill=True),
        dict(req_ids=["a", "b"], num_tokens=12),
        dict(num_tokens=5),
        dict(num_draft_tokens_np=None),
        dict(num_draft_tokens_np=np.array([4], dtype=np.int32)),
        dict(idx_mapping_np=np.array([3])),  # a request the kernel does not sample
    ],
)
def test_any_other_batch_keeps_the_regular_path(changes):
    s = seam()
    s.req_ok[3] = False
    assert s.takes(batch())
    assert not s.takes(batch(**changes))
    assert S.serving() is None and s.fallbacks == 1
    assert s.runner.forgot == 1  # the regular path draws the next drafts: the kernel's q is stale
    assert s.takes(batch())


def test_a_regular_steps_output_is_held_for_its_drafts_only_when_asked(monkeypatch):
    s = seam()
    regular, mine = batch(has_prefill=True), batch()
    assert not s.holds_output(regular)  # off by default
    monkeypatch.setenv(S.HOLD_OUTPUT_ENV, "1")
    s = seam()
    assert s.holds_output(regular)
    assert s.takes(mine)
    s.served = mine  # the kernel served it: its own drafts, nothing to wait for
    assert not s.holds_output(mine)
    s.served, s.off = None, "a cache the kernel cannot address"
    assert not s.holds_output(regular)  # the regular path serves decode: the overlap is its own


def test_the_decode_steps_left_to_the_regular_path_are_counted():
    """Prefill batches are the regular path's by design; a decode batch there
    is what costs latency, so those are counted apart (and logged)."""
    s = seam()
    assert not s.takes(batch(has_prefill=True))
    assert (s.fallbacks, s.regular_decode) == (1, 0)
    for n in range(1, 4):
        assert not s.takes(batch(num_draft_tokens_np=None))
        assert (s.fallbacks, s.regular_decode) == (1 + n, n)
    assert s.takes(batch()) and s.regular_decode == 3


def test_masked_token_ids_and_a_refused_runner_serve_nothing():
    assert not seam(masked_token_ids=[3]).takes(batch())
    s = seam()
    s.off = "a cache the kernel cannot address"
    assert not s.takes(batch()) and S.serving() is None


def test_the_outputs_belong_to_the_served_batch_only():
    s = seam()
    ib, other = NS(num_reqs=1), NS(num_reqs=1)
    assert s.take(ib) is None and s.drafts(ib) is None  # nothing served yet
    s.runner.calls.clear()
    s.served = ib
    assert s.take(other) is None
    out = s.take(ib)
    assert out.sampled_token_ids.dtype == torch.int64
    assert out.sampled_token_ids.tolist() == [[11, 12, 13, -1, -1, -1]]
    # two accepted drafts and the bonus token; three rejected
    assert out.num_sampled.tolist() == [3] and out.num_rejected.tolist() == [3]
    assert s.drafts(other) is None  # a proposal for another batch runs DSpark, and the step is over
    # the held draft launch goes out before DSpark's proposal, in stream order
    assert s.served is None and s.runner.asked == [] and s.runner.calls == ["draft"]
    s.runner.calls.clear()
    s.served = ib
    assert s.drafts(ib).tolist() == [[0, 1, 2, 3, 4]]
    # the proposal issues the held draft launch, then reads its drafts
    assert s.runner.calls == ["draft", "ids"]


def test_the_wrapped_sampler_shares_the_base_state():
    class Base:
        def __init__(self):
            self.calls, self.added = 0, []

        def add_request(self, req_idx, params):
            self.added.append(req_idx)

        def __call__(self, logits, input_batch, draft_logits=None):
            self.calls += 1
            return "base"

    class Rejection:
        def __call__(self, logits, input_batch, draft_logits=None):
            return "rejection"

    s = seam()
    seen = []
    s.request_added = lambda idx, params: seen.append(idx)
    base = Base()
    wrapped = S.step_sampler(base, s)
    assert isinstance(wrapped, Base) and wrapped.__dict__ is base.__dict__
    wrapped.add_request(1, None)
    assert base.added == [1] and seen == [1]
    ib = NS(num_reqs=1)
    assert wrapped(None, ib) == "base" and base.calls == 1
    s.served = ib
    assert wrapped(None, ib).num_sampled.tolist() == [3] and base.calls == 1
    rejection = S.step_sampler(Rejection(), s)
    assert not hasattr(rejection, "add_request")
    assert rejection(None, NS(num_reqs=1), None) == "rejection"


class Group:
    def __init__(self, gid, names, blocks_per_block=1):
        self.kv_cache_group_id, self.layer_names, self.k = gid, names, blocks_per_block
        self.mapped = 0

    def map_to_kernel_block_table(self, table):
        self.mapped += 1
        return table.repeat_interleave(self.k, dim=1) * self.k if self.k > 1 else table


def step_model(s):
    """A seam over a 2-target, 1-draft-layer stand-in: window groups 0 and 1,
    the compressed and index caches of layer 0 in group 2, its state ring in 3."""

    def layer(i, source=False):
        attn = NS(layer_id=i, swa_cache_layer=NS(prefix=f"L{i}.swa"))
        if source:
            attn.compressed_cache_prefix = f"L{i}.attn"
            attn.indexer = NS(k_cache=NS(prefix=f"L{i}.index"))
            attn.compressor = NS(state_cache=NS(prefix=f"L{i}.state"))
        return NS(attn=attn)

    layers, dlayers = [layer(0, True), layer(1)], [layer(2)]
    s.runner.tables = NS(layers=layers, dlayers=dlayers, owners=[0], caches={"state": {0: None}})
    s._table_rows = torch.zeros(6, dtype=torch.int32)
    groups = [[Group(0, ["L0.swa", "L2.swa"], 2)], [Group(1, ["L1.swa"], 2)],
              [Group(2, ["L0.attn", "L0.index"])], [Group(3, ["L0.state"])]]
    tables = tuple(torch.arange(1, 9, dtype=torch.int32).view(1, 8) + 10 * g for g in range(4))
    slots = torch.zeros(4, 6, dtype=torch.int64)
    # the runner's slots are a paged cache's (table[position // 8]): not the ring's, whose block is table[0]
    slots[3] = 33 * 8 + torch.arange(6) % 8
    ib = NS(num_reqs=1, num_tokens=6, seq_lens_cpu_upper_bound=np.array([100]),
            query_start_loc=torch.tensor([0, 6, 0]))
    return ib, tables, slots, groups


def test_a_taken_batch_reads_the_runner_tables_not_the_builders():
    s = seam()
    ib, tables, slots, groups = step_model(s)
    assert s.step_metadata(ib, tables, slots, groups) is None  # no batch taken: vLLM builds its metadata
    assert s.takes(batch())
    assert s.step_metadata(ib, tables, slots, groups) == {}  # a served step reads no attention metadata
    windows, compressed, states, table_rows = s.inputs
    assert [w.shape[1] for w in windows] == [16, 16, 16]  # the 32-token kernel blocks of 64-token blocks
    assert windows[0] is windows[2] and groups[0][0].mapped == 1  # a group's table is mapped once a step
    # a request's ring is the first block of its row of the state cache's table (not the runner's slot)
    assert compressed[0] is tables[2] and states[0] is tables[3] and int(states[0][0, 0]) == 31
    assert table_rows.tolist() == [0] * 6 and s.input_batch is ib


def test_the_kernel_tables_stand_while_the_runner_hands_the_same_tables(monkeypatch):
    """`TABLE_REUSE_ENV`: the runner hands a served batch the tuple of tables
    of its last gather while no block table changed; the kernel block
    tables mapped from them are then not mapped again. The step's bound on
    the request's end is checked every step."""
    monkeypatch.setenv(S.TABLE_REUSE_ENV, "1")
    s = seam()
    assert s.reuse_tables
    ib, tables, slots, groups = step_model(s)
    for _ in range(3):
        assert s.takes(batch())
        assert s.step_metadata(ib, tables, slots, groups) == {}
    assert [g[0].mapped for g in groups] == [1, 1, 1, 1]
    windows = s.inputs[0]
    gathered = tuple(t.clone() for t in tables)  # a gather: another tuple
    assert s.takes(batch())
    assert s.step_metadata(ib, gathered, slots, groups) == {}
    assert [g[0].mapped for g in groups] == [2, 2, 2, 2] and s.inputs[0][0] is not windows[0]
    far = NS(num_reqs=1, num_tokens=6, seq_lens_cpu_upper_bound=np.array([1 << 30]), query_start_loc=ib.query_start_loc)
    assert s.takes(batch())
    assert s.step_metadata(far, gathered, slots, groups) is None and s.off is not None
    # off unless asked for, and in check mode
    monkeypatch.delenv(S.TABLE_REUSE_ENV)
    assert not seam().reuse_tables
    monkeypatch.setenv(S.TABLE_REUSE_ENV, "1")
    monkeypatch.setenv(S.CHECK_ENV, "1")
    assert not seam().reuse_tables


def test_the_round_switch_fills_inputs_only_once_the_runner_checked(monkeypatch):
    """`ROUND_ENV`: vLLM leaves a served step's inputs to the preparation
    launch only after the runner held that launch's values against vLLM's
    (`round_ok`), never once the kernel is off, never in check mode."""
    assert not seam().round and not seam().fills_inputs()
    monkeypatch.setenv(S.ROUND_ENV, "1")
    s = seam()
    assert s.round and not s.fills_inputs()
    s.runner.round_ok = True
    assert s.fills_inputs()
    s.off = "a step's inputs"
    assert not s.fills_inputs()
    monkeypatch.setenv(S.CHECK_ENV, "1")
    assert not seam().round


def test_check_mode_keeps_vllm_metadata_beside_the_step():
    s = seam()
    s.check = True
    ib, tables, slots, groups = step_model(s)
    assert s.takes(batch())
    assert s.step_metadata(ib, tables, slots, groups) is None and s.inputs is not None


def test_tables_the_kernel_cannot_address_leave_the_regular_path():
    s = seam()
    ib, tables, slots, groups = step_model(s)
    groups[2] = [Group(2, ["L0.attn"])]
    groups.append([Group(4, ["L0.index"])])  # the index cache in a cache group of its own
    tables = (*tables, tables[2].clone())
    slots = torch.cat([slots, slots[:1]])
    assert s.takes(batch())
    assert s.step_metadata(ib, tables, slots, groups) is None
    assert "not one cache group" in s.off and S.serving() is None and s.inputs is None
    assert not s.takes(batch())


def test_a_step_declined_in_the_forward_falls_back_on_vllm_metadata():
    """The builders a taken step skipped run when the kernel declines it after all."""
    s = seam()
    ib, tables, slots, groups = step_model(s)
    assert s.takes(batch())
    md = s.step_metadata(ib, tables, slots, groups, lambda: {"L0.swa": "built"})
    assert md == {}
    base = NS(forward_layers=lambda *args: ("regular", args, dict(md)))
    ids, positions = torch.zeros(6, dtype=torch.int32), torch.zeros(5, dtype=torch.int64)  # a row short
    out = s.forward(base, ids, positions, None, None, torch.zeros(1, 3, dtype=torch.int32))
    assert out[0] == "regular" and out[2] == {"L0.swa": "built"} and md == {"L0.swa": "built"}
    assert "5 rows" in s.off and s.runner.forgot == 1 and S.serving() is None and not s.takes(batch())


def test_a_launch_refused_by_the_runner_is_the_regular_paths_step():
    s = seam()
    ib, tables, slots, groups = step_model(s)
    s.sampler.sampling_states = NS(
        max_num_reqs=4, temperature=NS(np=np.ones(4, dtype=np.float32)), top_p=NS(np=np.ones(4, dtype=np.float32)),
        seeds=NS(np=np.zeros(4, dtype=np.int64)), seeds_set=np.zeros(4, dtype=bool),
        draft_temperature=NS(np=np.ones(4, dtype=np.float32)),
    )

    def refuse(*args, **kwargs):
        from vllm.models.deepseek_v41.amd.mono.gfx1250.weights import MonoUnsupported

        raise MonoUnsupported("step inputs: ids torch.int64")

    s.runner.step = refuse
    assert s.takes(batch())
    md = s.step_metadata(ib, tables, slots, groups, lambda: {"L0.swa": "built"})
    base = NS(forward_layers=lambda *args: "regular")
    ids, positions = torch.zeros(6, dtype=torch.int64), torch.zeros(6, dtype=torch.int64)
    assert s.forward(base, ids, positions, None, None, torch.zeros(1, 3, dtype=torch.int32)) == "regular"
    assert md == {"L0.swa": "built"} and "step inputs" in s.off
