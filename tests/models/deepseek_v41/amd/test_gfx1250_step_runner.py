# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gfx1250 step runner's host decisions (`runner`): code generation, the
step time from the stamps, the receive buffer's layout. Host-only: no device,
no launch."""

import importlib
import os
from types import SimpleNamespace as NS

import numpy as np
import torch
import pytest

pytest.importorskip("flydsl")

from vllm.models.deepseek_v41.amd.mono.gfx1250 import runner as R  # noqa: E402
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import dims as D  # noqa: E402


@pytest.mark.parametrize(
    ("arch", "noretry", "off"),
    [
        ("gfx1250", 1, True),
        ("gfx1250", -1, True),
        ("gfx1250", 0, False),  # the driver retries faults
        ("gfx1250", None, False),  # unreadable
        ("gfx1250:xnack+", 1, False),
    ],
)
def test_xnack_off_code_only_where_nothing_retries(arch, noretry, off):
    env = {R.CODEGEN_ENV: "stale"}
    assert R.xnack_codegen(arch, noretry, env) is off
    assert env.get(R.CODEGEN_ENV) == ("0" if off else None)


def test_the_step_time_is_entry_to_last_exit():
    start = (5 << 32) + 1000
    exits = np.full(256, start + 400_000, dtype=np.int64)
    exits[40] += 50_000
    assert R.step_ms(start, exits) == 4.5 and R.step_ms(start, exits) < R.STEP_MS_LIMIT
    exits[7] = 0  # a CTA that left no stamp is not the last exit
    assert R.step_ms(start, exits) == 4.5
    assert R.step_ms(0, exits) == 0.0 and R.step_ms(start, np.zeros(256, dtype=np.int64)) == 0.0


def test_the_timeline_is_a_file_a_rank_when_asked(tmp_path):
    assert R.open_timeline(None, 0) is None and R.open_timeline("", 0) is None
    f = R.open_timeline(str(tmp_path / "step"), 2)
    f.write("1\n")
    head, line = (tmp_path / "step.rank2.csv").read_text().splitlines()
    assert head == "step,idle_ms,target_host_ms,draft_host_ms,target_ms," + ",".join(R.HOST_MARKS)
    assert line == "1"
    f.close()


def test_the_receive_buffer_holds_the_kernel_layout():
    M = importlib.import_module(R.KERNELS + ".step")
    lite = M.STOP_OFF + M.LITE_PAD
    n = R.recv_bytes(M.STOP_OFF, lite)
    assert n % (2 << 20) == 0 and M.STOP_OFF == 2 * M.RECV_HALF
    # past the halves: the STOP area, then the target launch's start stamps
    assert M.STOP_OFF + R.STOP_WORDS * 4 <= lite and lite + R.LITE_BYTES <= n


def test_the_failure_report_names_the_stop_words_and_the_last_ctas():
    stop = [0x80033320 - (1 << 32)] + [0] * 4 + [1] + [0] * 10  # the STOP word as int32, rank 1 stopped at site 0
    start = 1 << 40
    exits = np.full(D.CTAS, start + 250_000, dtype=np.int64)
    exits[17] = start + 2_000_000
    exits[200] = 0
    report = R.failure_report(stop, start, exits)
    assert "[0] 0x80033320, [5] 0x1" in report
    assert "without an exit stamp: 1 [200]" in report and "last exits (CTA: ms): 17: 20.0, " in report
    empty = R.failure_report([0] * 16, 0, np.zeros(D.CTAS, dtype=np.int64))
    assert empty.startswith("STOP area: none;") and empty.endswith("last exits (CTA: ms): none")


def test_the_draft_launch_is_issued_once_and_before_another_path_takes_over():
    r = R.StepRunner.__new__(R.StepRunner)
    calls = []
    r._launch = lambda i, args: calls.append((i, args))
    r.sampling = NS(launched=lambda: calls.append("launched"), forget=lambda ids: calls.append(("forget", ids)))
    r._draft_pending = None
    r.launch_draft()
    assert calls == []  # nothing held
    r._draft_pending = ("args",)
    r.launch_draft()
    r.launch_draft()
    assert calls == [(R.DRAFT, ("args",)), "launched"] and r._draft_pending is None
    calls.clear()
    r._draft_pending = ("args",)
    r.forget_drafts(["a"])
    assert calls == [(R.DRAFT, ("args",)), "launched", ("forget", ["a"])]


def _prep_runner(state_prep):
    """A runner's preparation-launch binding over stand-in buffers: one
    state cache, a 3-token lookback window."""
    from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import prep

    r = R.StepRunner.__new__(R.StepRunner)
    names = ("rpos tids dids kmeta ibat ibound1 ibound2 cplan1 wplan1 cplan2 wplan2 ctx_rcos ctx_rsin sparam snap "
             "slots4").split()
    r.tables = NS(lookup={"depth": 3, "token_map": torch.zeros(8, dtype=torch.int32)}, caches={"state": {4: None}},
                  step={k: torch.zeros(8, dtype=torch.int32) for k in names})
    r.scratch = {k: torch.zeros(8, dtype=torch.int32) for k in ("cnt", "ss", "mbest")}
    r.draft_rope = torch.zeros(8)
    r.sampling = NS(pinned=torch.zeros(8))
    r.K = {"prep": prep}
    r._state_prep = state_prep
    r._prep_keys = prep.keys(1, state_prep)
    r._ptab = torch.zeros(len(r._prep_keys), dtype=torch.int64)
    r._prep_bound = None
    step = dict(
        input_ids=torch.zeros(6, dtype=torch.int32), positions=torch.zeros(6, dtype=torch.int64),
        table_rows=torch.zeros(6, dtype=torch.int32), state_tables={4: torch.zeros(1, 4, dtype=torch.int32)},
        lookback=torch.zeros(1, 3, dtype=torch.int32),
    )
    state = (
        torch.zeros(1, dtype=torch.int64), torch.zeros(4, dtype=torch.int32), torch.zeros(4, 1, dtype=torch.int64),
        torch.zeros(4, 5, dtype=torch.int64), torch.zeros(4, 64, dtype=torch.int32), torch.zeros(1, dtype=torch.int32),
    )
    return r, step, state


def test_the_state_preparation_launch_is_pointed_at_the_request_states():
    r, step, state = _prep_runner(True)
    key = r._bind_prep(**step, state=state)
    word = dict(zip(r._prep_keys, r._ptab.tolist()))
    idx, computed, last, drafts, history, seq_lens = state
    assert word["idx"] == idx.data_ptr() and word["nct"] == computed.data_ptr() and word["last"] == last.data_ptr()
    assert word["drf"] == drafts.data_ptr() and word["atok"] == history.data_ptr() and word["seql"] == seq_lens.data_ptr()
    assert (word["dstr"], word["astr"]) == (5, 64)
    assert word["pos"] == step["positions"].data_ptr() and word["look"] == step["lookback"].data_ptr()
    # the same tensors: the same key, nothing rebound; no request states: another key, their words zero
    assert r._bind_prep(**step, state=state) == key
    other = r._bind_prep(**step)
    assert other != key
    word = dict(zip(r._prep_keys, r._ptab.tolist()))
    assert all(word[k] == 0 for k in r.K["prep"].STATE_KEYS) and word["pos"] == step["positions"].data_ptr()
    # a layout the launch does not read as vLLM's
    bad = (*state[:2], state[2].to(torch.int32), *state[3:])
    with pytest.raises(R.MonoUnsupported, match="request states"):
        r._bind_prep(**step, state=bad)


def test_a_runner_without_the_state_launch_binds_as_before():
    r, step, _ = _prep_runner(False)
    r._bind_prep(**step)
    assert len(r._ptab) == len(r.K["prep"].keys(1)) and "idx" not in r._prep_keys


def test_the_rotation_switch():
    assert R.rotation_mode(None) is None and R.rotation_mode("off") is None
    assert R.rotation_mode("vote") == "vote" and R.rotation_mode("2") == 2
    with pytest.raises(R.MonoUnsupported):
        R.rotation_mode("4")


def stamps(late_from, late=30, seed=0):
    """Start stamps of 256 CTAs whose cluster groups late_from .. +3 (mod 8) started `late` ticks late."""
    rng = np.random.default_rng(seed)
    a = 1_000_000 + rng.integers(0, 5, 256)
    for cl in range(16):
        if (cl % 8 - late_from) % 8 < 4:
            a[cl * 16 : cl * 16 + 16] += late
    return a.astype(np.int32)


@pytest.mark.parametrize("c", range(8))
def test_the_late_window_is_the_class(c):
    assert R.rotation_class(stamps(c)) == c


def test_the_class_survives_the_counter_wrap_and_a_missing_stamp_is_no_class():
    a = stamps(5).astype(np.int64) + (2**32 - 1_000_010)
    assert R.rotation_class((a & 0xFFFFFFFF).astype(np.uint32).view(np.int32)) == 5
    z = stamps(5)
    z[7] = 0
    assert R.rotation_class(z) is None


def test_a_request_votes_its_rotation_once():
    v = R.RotationVote(0)
    v.begin(("a",))
    for _ in range(3):
        v.add(stamps(1))
    assert v.rot == 3 and v.left == 0  # three alike decide: (-1) % 4
    v.add(stamps(2))
    assert v.rot == 3  # decided: no more votes for this request
    v.begin(("a",))
    assert v.left == 0
    v.begin(("b",))
    assert v.left == R.ROT_VOTE and v.rot == 3  # a new request votes; the rotation stays until it decides
    for c in (0, 4, 2, 6, 1):  # classes 0 and 4 are the same rotation
        v.add(stamps(c))
    assert v.rot == 0 and v.left == 0


def test_the_receive_buffer_holds_the_start_stamps():
    stop = 1 << 20
    assert R.recv_bytes(stop, stop + 4096) >= stop + 4096 + R.LITE_BYTES
    with pytest.raises(AssertionError):
        R.recv_bytes(stop, stop + 4)  # inside the STOP area


def test_a_sampled_steps_layer_stamps_are_one_fixed_record():
    """`layer_profile.py` (the benchmark folder) reads these records."""
    stamps = np.arange(43 * 8 * 256, dtype=np.int32).reshape(43, 8, 256)
    rec = R.layer_stamp_record(512, 1 << 40, (1 << 40) + 226_300, (7, 9), stamps)
    head = np.frombuffer(rec[:72], dtype=np.int64)
    assert head.tolist() == [R.LSTAMP_MAGIC, 512, 1 << 40, (1 << 40) + 226_300, 7, 9, 43, 8, 256]
    assert np.array_equal(np.frombuffer(rec[72:], dtype=np.int32).reshape(43, 8, 256), stamps)
    # without the draft launch's stamps (no GAP build) the pair is 0
    assert np.frombuffer(R.layer_stamp_record(1, 2, 3, None, stamps)[:72], dtype=np.int64)[4:6].tolist() == [0, 0]
    assert len(rec) == 72 + stamps.nbytes and R.LSTAMP_EVERY == 256


def test_a_requests_first_steps_are_one_line():
    # three steps: 2.5 ms and 4.0 ms apart, launches of 2.2 ms each
    first = [(1_000_000, 2.2, 1_220_000), (1_250_000, 2.2, 1_470_000), (1_650_000, 2.2, 1_870_000)]
    line = R.first_steps_line(first, 5, 3.25)
    assert "queued before its first step 3.250 ms after that step arrived" in line
    assert "a request of 5 served steps, its first 3: periods 2.500 4.000 ms" in line
    assert "target launches 2.200 2.200 2.200 ms" in line
    assert "to the next one's start 0.300 1.800 ms" in line


def test_compile_only_is_scoped(monkeypatch):
    monkeypatch.delenv("COMPILE_ONLY", raising=False)
    with pytest.raises(RuntimeError), R.compile_only():
        assert os.environ["COMPILE_ONLY"] == "1"
        raise RuntimeError
    assert "COMPILE_ONLY" not in os.environ


def test_the_statistics_line_leaves_the_waits_between_requests_out():
    stats = R.StepStats(every=4)
    tick = 100_000  # stamps a millisecond
    assert stats.add(10 * tick, 5.5, 4) is None
    assert stats.add(18 * tick, 5.5, 6) is None  # 8 ms after the first
    assert stats.add(5000 * tick, 5.7, 1) is None  # the next request: its wait is not a period
    line = stats.add(5008 * tick, 5.7, 5)
    assert line == "4 steps: period 8.000 ms, target launch 5.600 ms, 4.00 tokens a step, 500 tokens/s"
    assert stats.steps == 0 and stats.add(5016 * tick, 5.5, 1) is None and stats.periods == [8.0]


def test_the_statistics_line_splits_the_time_between_two_targets():
    """A measurement build's draft stamps: before the draft launch, the
    draft launch, after it; a step after a wait for a request is left out."""
    stats = R.StepStats(every=3)
    ms = 100_000  # ticks a millisecond
    # target 0: starts at 10 ms, runs 2 ms
    assert stats.add(10 * ms, 2.0, 4, end=12 * ms, draft=(0, 0)) is None
    # its draft: 12.05 .. 12.25 ms; target 1 starts at 12.30 ms
    assert stats.add(1_230_000, 2.0, 4, end=1_430_000, draft=(1_205_000, 1_225_000)) is None
    # a new request 400 ms later: no period, no split
    line = stats.add(41_430_000, 2.0, 4, end=41_630_000, draft=(1_435_000, 1_455_000))
    assert "period 2.300 ms" in line
    assert "between targets: 0.050 ms before the draft launch, draft launch 0.200 ms, 0.050 ms after it (1 steps)" in line
    # a build without the stamps says nothing of it
    plain = R.StepStats(every=2)
    plain.add(10 * ms, 2.0, 4, end=12 * ms)
    assert "between targets" not in plain.add(1_230_000, 2.0, 4, end=1_430_000)


def test_the_numa_opt_out_only_replaces_the_default_policy(tmp_path, monkeypatch):
    from vllm.models.deepseek_v41.amd.mono.gfx1250 import numa_opt_out as N

    switch = tmp_path / "numa_balancing"
    monkeypatch.setattr(N, "NUMA_BALANCING", str(switch))
    calls = []

    def syscall(policy):
        def call(number, *args):
            calls.append(number)
            if number == N.SYSCALLS["x86_64"][1]:
                args[0]._obj.value = policy  # get_mempolicy: the task's policy
            return 0
        return call

    switch.write_text("0\n")  # balancing off: nothing to do
    assert not N.opt_out_of_numa_balancing(syscall(N.MPOL_DEFAULT), "x86_64") and calls == []
    switch.write_text("1\n")
    assert N.opt_out_of_numa_balancing(syscall(N.MPOL_DEFAULT), "x86_64")
    assert calls == [N.SYSCALLS["x86_64"][1], N.SYSCALLS["x86_64"][0]]
    calls.clear()
    assert not N.opt_out_of_numa_balancing(syscall(2), "x86_64")  # an operator's policy (MPOL_BIND) is kept
    assert calls == [N.SYSCALLS["x86_64"][1]]
    assert not N.opt_out_of_numa_balancing(syscall(N.MPOL_DEFAULT), "riscv64")
    assert not N.balancing_on(str(tmp_path / "missing"))


def test_a_refused_numa_opt_out_only_warns(tmp_path, monkeypatch):
    from vllm.models.deepseek_v41.amd.mono.gfx1250 import numa_opt_out as N

    switch = tmp_path / "numa_balancing"
    switch.write_text("1\n")
    monkeypatch.setattr(N, "NUMA_BALANCING", str(switch))
    assert not N.opt_out_of_numa_balancing(lambda number, *args: -1, "x86_64")  # EPERM without CAP_SYS_NICE


def test_the_layer_orderings_are_read_from_the_environment():
    assert R.layer_orderings({}) == (False, 0)
    assert R.layer_orderings({R.WQKV_EARLY_ENV: "1", R.INDEX_FRONT_ENV: "2"}) == (True, 2)
    assert R.layer_orderings({R.WQKV_EARLY_ENV: "", R.INDEX_FRONT_ENV: "1"}) == (False, 1)
    for bad in ({R.WQKV_EARLY_ENV: "2"}, {R.INDEX_FRONT_ENV: "3"}, {R.INDEX_FRONT_ENV: "on"}):
        with pytest.raises(R.MonoUnsupported):
            R.layer_orderings(bad)
