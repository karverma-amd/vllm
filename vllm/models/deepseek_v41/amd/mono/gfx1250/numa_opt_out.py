# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) pull request 4540 at
# e136fee24, MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/gfx1250/numa_opt_out.py
"""NUMA-balancing opt-out of the worker process that runs the gfx1250 step.

The driver tracks a process's GPU-mapped host memory (page-locked buffers)
through MMU notifiers. The kernel's automatic NUMA balancing scan marks those
pages inaccessible to sample them; the notifier then takes every GPU queue of
the process away until a worker revalidates it, a few milliseconds each time,
several times a second, and the persistent step kernel of every rank waits.
The pages are pinned, so the scan migrates nothing.

The scan skips memory whose policy is not the default one. `MPOL_LOCAL` places
pages as the default does, so the worker takes it as its task policy. The
host's `kernel.numa_balancing=0` does the same for every process and needs no
capability.
"""

import ctypes
import platform

from vllm.logger import init_logger

logger = init_logger(__name__)

NUMA_BALANCING = "/proc/sys/kernel/numa_balancing"
# the memory-policy syscalls (glibc exports neither): (set_mempolicy, get_mempolicy)
SYSCALLS = {"x86_64": (238, 239), "aarch64": (237, 236)}
MPOL_DEFAULT, MPOL_LOCAL = 0, 4


def balancing_on(path: str) -> bool:
    """Whether the host's automatic NUMA balancing is on (unreadable: off)."""
    try:
        with open(path) as f:
            return f.read().strip() not in ("", "0")
    except OSError:
        return False


def opt_out_of_numa_balancing(syscall=None, machine: str | None = None) -> bool:
    """Sets `MPOL_LOCAL` as the calling thread's memory policy when NUMA
    balancing is on and the policy is the default one (an operator's policy,
    `numactl`, is kept). Threads and processes started afterwards inherit it.
    Returns whether it set the policy.

    In a container the default seccomp profile refuses the calls without
    `CAP_SYS_NICE`; that only warns, and the host setting is the way.
    `syscall` and `machine` stand in for libc's and the platform's in tests.
    """
    numbers = SYSCALLS.get(machine or platform.machine())
    if numbers is None or not balancing_on(NUMA_BALANCING):
        return False
    try:
        if syscall is None:
            libc = ctypes.CDLL(None, use_errno=True)
            libc.syscall.restype = ctypes.c_long
            syscall = libc.syscall
        mode = ctypes.c_int(-1)
        if syscall(numbers[1], ctypes.byref(mode), None, ctypes.c_ulong(0), None, ctypes.c_ulong(0)):
            raise OSError(ctypes.get_errno(), "get_mempolicy")
        if mode.value != MPOL_DEFAULT:
            return False
        if syscall(numbers[0], ctypes.c_int(MPOL_LOCAL), None, ctypes.c_ulong(0)):
            raise OSError(ctypes.get_errno(), "set_mempolicy")
    except OSError as err:
        logger.warning(
            "gfx1250 step: NUMA balancing is on and the opt-out failed (%s); expect step-time spikes. "
            "Set kernel.numa_balancing=0 on the host, or give the container --cap-add SYS_NICE.", err,
        )
        return False
    logger.info("gfx1250 step: NUMA balancing is on; this worker's memory policy is MPOL_LOCAL")
    return True
