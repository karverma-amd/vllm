# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gfx1250 step runner's host decisions (`runner`): code generation, the
step time from the stamps, the receive buffer's layout. Host-only: no device,
no launch."""

import importlib
import os

import numpy as np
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
    hx = importlib.import_module(R.KERNELS + ".device")
    n = R.recv_bytes(M.STOP_OFF, M.IXR_OFF)
    assert n % (2 << 20) == 0 and M.STOP_OFF == 2 * M.RECV_HALF
    # past the halves: the STOP area, a failure record a CTA, the wait map, then the selections' exchange area
    assert M.STOP_OFF + R.STOP_WORDS * 4 <= M.STOP_OFF + hx.FFS_OFF
    assert M.STOP_OFF + hx.FFS_OFF + 16 * D.CTAS <= M.STOP_OFF + hx.WMAP_OFF
    assert M.IXR_OFF == M.STOP_OFF + hx.WMAP_OFF + hx.WMAP_BYTES and M.IXR_OFF + R.IXR_BYTES <= n


def test_the_pinned_outputs_cover_the_expiry_words():
    WP = importlib.import_module(R.KERNELS + ".attention").WP
    params = WP.params_from()
    assert R.expiry_bytes(params) >= 16896
    assert R.expiry_bytes(dict(params, barstamp=True)) > R.expiry_bytes(dict(params, barstamp=False, awsplit=True))


def test_the_failure_report_names_the_expired_sites_and_the_last_ctas():
    hx = importlib.import_module(R.KERNELS + ".device")
    assert R.EXPIRY_WORDS * 4 <= R.expiry_bytes(importlib.import_module(R.KERNELS + ".attention").WP.params_from())
    expiry = [0] * R.EXPIRY_WORDS
    expiry[hx.SITE_NB_PARK] = 0x33320
    expiry[hx.SITE_WAIT0 + 3] = 0x33320
    stop = [0x80033320 - (1 << 32)] + [0] * 4 + [1] + [0] * 10  # the STOP word as int32, rank 1 stopped at site 0
    start = 1 << 40
    exits = np.full(D.CTAS, start + 250_000, dtype=np.int64)
    exits[17] = start + 2_000_000
    exits[200] = 0
    report = R.failure_report(expiry, stop, start, exits, hx._SITE_NAMES, hx.SITE_WAIT0)
    assert "nb_park (site 0): 0x33320" in report and "global wait 3 (site 35): 0x33320" in report
    assert "[0] 0x80033320, [5] 0x1" in report
    assert "without an exit stamp: 1 [200]" in report and "last exits (CTA: ms): 17: 20.0, " in report
    empty = R.failure_report([0] * R.EXPIRY_WORDS, [0] * 16, 0, np.zeros(D.CTAS, dtype=np.int64), {}, 32)
    assert empty.startswith("expired waits: none; STOP area: none;") and empty.endswith("last exits (CTA: ms): none")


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
