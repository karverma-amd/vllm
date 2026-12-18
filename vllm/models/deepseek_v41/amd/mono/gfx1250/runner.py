# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) pull request 4540 at
# e136fee24, MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/gfx1250/{runner,xnack}.py
"""The step kernel's runner on one TP rank: the builds, the bound tables, the
peer buffers, three launches a step.

The draft launch's deferral, the STOP check after the host preparation and
the cluster rotation (`VLLM_DSV41_MONO_ROTATION`, `RotationVote`) follow
ROCm/ATOM pull request 4542 (c7217c23f, `runner.SingleStepRunner`).

A step is `step()` (the preparation launch: the step's inputs from vLLM's
tensors; the target launch: Engram's lookup, 40 layers, head, sampling,
verification), `verify_outputs()` (the emitted tokens and the verdict,
copied out behind the target launch), `launch_draft()` (the draft launch on
the same stream: draft context, 3 draft layers, draft head, Markov; issued
at the proposal, once vLLM queued its copies of the step's outputs, so they
do not wait for it) and `draft_ids()` (the next step's drafts).

Construction is collective over the TP group: every rank reaches the same
agreements in the same order, so `MonoUnsupported` is raised on every rank or
on none.

A wait that runs out in the kernel (a hand-off or a peer's message did not
come) writes the STOP word on every rank's receive buffer; it is read behind
each target launch and `StepTimeout` raised at the next step: the outputs of a
step computed on stale data are not valid.

Every `STATS_STEPS` served steps one log line gives the step period, the
target launch's GPU time and the tokens a step emitted, from what a target
launch leaves anyway (its stamps, the verdict in page-locked memory): no wait,
no launch.

`VLLM_DSV41_MONO_TIMELINE=<prefix>` writes each served step's times to
`<prefix>.rank<r>.csv`: the host's (how long the GPU sat idle before the step,
the target and the draft launch from issue to completion) and the kernel's
own (the target launch by its stamps). It waits for each launch, so it is a
diagnostic mode: the step's outputs no longer overlap the draft launch.
"""

import contextlib
import importlib
import os
import time

import numpy as np
import torch

from vllm.logger import init_logger

from . import buffers
from .config import ROWS_PER_REQ, TP, admission_refusal
from .inputs import NGRAM, OUT_SLOT_ROW, SP_ROWS, SamplingRows, fill_step, step_refusal
from .kernels import dims as D
from .numa_opt_out import opt_out_of_numa_balancing
from .tables import StepTables, group_agree
from .weights import MonoUnsupported

logger = init_logger(__name__)

NL, NDR = D.LAYERS, D.DRAFT_LAYERS
KERNELS = __package__ + ".kernels"
KERNEL_MODULES = (
    "device attention front moe draft_ctx head sample_common sample markov tail step prep"
).split()
STOP_WORDS = 16  # int32 words of a receive buffer's STOP area: [0] the STOP word, [4 + rank] the site + 1 it stopped at
IXR_BYTES = (D.SERVE_MAX_ROWS + 24) * 512 * 8  # the index selections' exchange area past the STOP area (step.IXR_OFF)
LITE_BYTES = 4 * D.CTAS  # a rotating build's start stamps past the exchange area (step.LITE_OFF)
ROT_N = 4  # the cluster rotations: whole-cluster shifts 0..3 reach every split of the 8 cluster groups
ROT_VOTE = 5  # a request's steps whose start stamps vote its rotation (one step's class is wrong ~3% of the time)
POLL_EXPIRY_OFF = 8 << 20  # bytes into the pinned `outh`: the kernel's wait-expiry words (step.py tmo_ctx)
STEP_MS_LIMIT = 18000.0  # a wait that runs out costs its launch >= 20 s; a step is a few ms
EXPIRY_WORDS = 64  # the kernel's wait-expiry words at POLL_EXPIRY_OFF: one a site id below 64 (device.poll_fail)
STOP_GRACE_S = 60.0  # longer than a stuck peer's remaining bounded waits (~20 s each)
STATS_STEPS = 256  # served steps a statistics line
STATS_PERIOD_MS = 100.0  # a longer start-to-start time is the wait for a request, not a step's period
NORETRY_PARAM = "/sys/module/amdgpu/parameters/noretry"
CODEGEN_ENV = "LLVM_GFX1250_ANY_XNACK_CODEGEN"
TIMELINE_ENV = "VLLM_DSV41_MONO_TIMELINE"
ROTATION_ENV = "VLLM_DSV41_MONO_ROTATION"
# the host's way through the idle time before a step (the timeline's columns, ms since the previous step's draft launch
# completed): the samplers took the outputs, the proposal took the drafts, the next batch reached the worker, its
# attention metadata was being built, the model's forward was entered, the launch was issued
HOST_MARKS = ("take", "drafts", "batch", "metadata", "forward", "issue")
PREP, TARGET, DRAFT = 0, 1, 2  # the step's launchers, in stream order


def xnack_codegen(arch: str, noretry: int | None, environ) -> bool:
    """Selects FlyDSL's code generation for gfx1250 code objects with xnack
    "any" (LLVM reads `CODEGEN_ENV` at each build); returns whether it is the
    xnack-off one (no `s_wait_xcnt` after loads that overwrite their address
    registers: 813 of them in the target launch). The kernel's memory is all
    resident, so no access is retried. Off only where the device does not
    report xnack+ and the amdgpu driver does not retry faults (`noretry`
    readable and not 0)."""
    off = "xnack+" not in arch and noretry not in (None, 0)
    if off:
        environ[CODEGEN_ENV] = "0"
    else:
        environ.pop(CODEGEN_ENV, None)
    return off


def amdgpu_noretry() -> int | None:
    """The amdgpu module's `noretry` parameter, None where it cannot be read."""
    try:
        with open(NORETRY_PARAM) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


class StepTimeout(RuntimeError):
    """A wait of the step kernel ran out (a hand-off or a peer's tag did not
    arrive in time): the step's results were computed on stale data."""


def failure_report(
    expiry: list[int], stop: list[int], start: int, exits: np.ndarray, site_names: dict[int, str], wait0: int,
) -> str:
    """What a failed target launch left: the wait sites whose expiry word it
    wrote (site name: the launch epoch it wrote), the STOP area's nonzero words,
    and the CTAs that never stamped their exit or stamped it last (ms past
    CTA 0's entry)."""
    def name(i: int) -> str:
        if i in site_names:
            return site_names[i]
        return f"global wait {i - wait0}" if i >= wait0 else f"site {i}"

    expired = ", ".join(f"{name(i)} (site {i}): {w:#x}" for i, w in enumerate(expiry) if w) or "none"
    words = ", ".join(f"[{i}] {w & 0xFFFFFFFF:#x}" for i, w in enumerate(stop) if w) or "none"
    unstamped = np.flatnonzero(exits == 0)
    stamped = np.flatnonzero(exits != 0)
    last = ""
    if start and stamped.size:
        order = stamped[np.argsort(exits[stamped])[::-1][:6]]
        last = ", ".join(f"{int(c)}: {(int(exits[c]) - start) / 1e5:.1f}" for c in order)
    return (
        f"expired waits: {expired}; STOP area: {words}; CTAs without an exit stamp: "
        f"{unstamped.size} {unstamped[:16].tolist()}; last exits (CTA: ms): {last or 'none'}"
    )


def recv_bytes(stop_off: int, ixr_off: int) -> int:
    """Bytes of a rank's receive buffer: the two parity halves (the step epoch
    flips between them), the STOP area at `stop_off`, the kernel's failure
    records and wait map past it, then the index selections' exchange area at
    `ixr_off`; rounded to 2 MB."""
    assert ixr_off > stop_off
    return -(-(ixr_off + IXR_BYTES + LITE_BYTES) // (2 << 20)) * (2 << 20)


def rotation_mode(value: str | None) -> str | int | None:
    """`ROTATION_ENV`: unset or "off" builds the step without rotation;
    "vote" rotates each request by its first steps' start stamps; "0".."3"
    a fixed rotation (an A/B arm)."""
    if value in (None, "", "off"):
        return None
    if value == "vote":
        return value
    if value in {str(r) for r in range(ROT_N)}:
        return int(value)
    raise MonoUnsupported(f"{ROTATION_ENV}={value!r}: off, vote or 0..{ROT_N - 1}")


def rotation_class(stamps: np.ndarray) -> int | None:
    """The late window of a target launch's CTA start stamps (`[256]` int32,
    the steady counter's low word, by hardware CTA): the hardware queue
    dispatches the 16 clusters to two halves of the GPU, and the 8 cluster
    groups (cluster % 8) show 4 early and 4 late ones; the class is the late
    window's first group, 0..7 (None: a CTA left no stamp)."""
    a = stamps.astype(np.int64) & 0xFFFFFFFF
    if (a == 0).any():
        return None
    sk = ((a - a[0] + 2**31) & 0xFFFFFFFF) - 2**31  # start offsets, wrap-safe: later = larger
    sk = sk - np.median(sk)
    g = sk.reshape(16, 16).mean(1).reshape(2, 8).mean(0)
    g = g - g.mean()
    win = np.array([[1 if (k - s) % 8 < 4 else -1 for k in range(8)] for s in range(8)], dtype=np.float64)
    return int(np.argmax(win @ g / (np.linalg.norm(win, axis=1) * np.linalg.norm(g) + 1e-12)))


class RotationVote:
    """A request's cluster rotation (ROCm/ATOM #4542 `_rot_vote`): which
    clusters share a GPU half is drawn whenever the hardware queue starts
    after a drain, and the step runs 3-5% slower for some splits. The first
    `ROT_VOTE` steps' classes vote (3 alike decide early); rotation
    `(-class) % 4` puts the late window on the groups {0..3} | {4..7}."""

    def __init__(self, rank: int):
        self.rank, self.rot, self.changes = rank, 0, 0
        self.request, self.history, self.left = None, [], ROT_VOTE

    def begin(self, request) -> None:
        """The step's requests: another request votes anew."""
        if request != self.request:
            self.request, self.history, self.left = request, [], ROT_VOTE

    def add(self, stamps: np.ndarray) -> None:
        """One step's start stamps."""
        c = rotation_class(stamps)
        if c is None or self.left <= 0:
            return
        h = self.history
        h.append(c % ROT_N)
        self.left -= 1
        p = max(range(ROT_N), key=h.count)
        if h.count(p) >= 3 or len(h) >= ROT_VOTE:
            self.left = 0
            d = (-p) % ROT_N
            self.changes += int(d != self.rot)
            logger.info(
                "gfx1250 step: cluster class %d, rotation %d -> %d (rank %d, %d changes so far)",
                p, self.rot, d, self.rank, self.changes,
            )
            self.rot = d


def expiry_bytes(params: dict) -> int:
    """Bytes the kernel may write past `POLL_EXPIRY_OFF` of the pinned `outh`
    when a wait runs out, for the width plan's process parameters."""
    if params["barstamp"]:
        return 65536 + 40 * 256 * 32 + 256 * 16 * 4 * 4
    if params["awsplit"]:
        return 65536 + 40 * 256 * 32
    return 16896


def step_ms(start: int, exits: np.ndarray) -> float:
    """GPU milliseconds of a target launch from its stamps (the 100 MHz
    steady counter; 0: not stamped): CTA 0's entry to the last CTA's exit."""
    stamped = exits[exits != 0]
    if not start or not stamped.size:
        return 0.0
    return max(int(stamped.max()) - int(start), 0) / 1e5


class StepStats:
    """The served steps' figures over `every` steps: the step period (a target
    launch's start to the next one's, the waits between requests left out),
    the target launch's GPU time and the tokens a step emitted."""

    def __init__(self, every: int = STATS_STEPS) -> None:
        self.every = every
        self.last = 0
        self.periods: list[float] = []
        self.targets: list[float] = []
        self.tokens = self.steps = 0

    def add(self, start: int, target_ms: float, tokens: int) -> str | None:
        """One target launch: its start stamp (100 MHz ticks), GPU
        milliseconds and emitted tokens. Returns the line to log when
        `every` steps are in, else None."""
        if self.last and 0 < start - self.last < STATS_PERIOD_MS * 1e5:
            self.periods.append((start - self.last) / 1e5)
        self.last = start
        self.targets.append(target_ms)
        self.tokens += tokens
        self.steps += 1
        if self.steps < self.every:
            return None
        period = float(np.median(self.periods)) if self.periods else 0.0
        per_step = self.tokens / self.steps
        line = (
            f"{self.steps} steps: period {period:.3f} ms, target launch {float(np.median(self.targets)):.3f} ms, "
            f"{per_step:.2f} tokens a step" + (f", {per_step / period * 1e3:.0f} tokens/s" if period else "")
        )
        self.periods, self.targets, self.tokens, self.steps = [], [], 0, 0
        return line


def open_timeline(prefix: str | None, rank: int):
    """The rank's timeline file (line-buffered, with its header), or None
    when `prefix` is unset or empty."""
    if not prefix:
        return None
    f = open(f"{prefix}.rank{rank}.csv", "w", buffering=1)
    f.write("step,idle_ms,target_host_ms,draft_host_ms,target_ms," + ",".join(HOST_MARKS) + "\n")
    return f


@contextlib.contextmanager
def compile_only():
    """Launcher calls inside compile and keep the binary, and do not launch
    (FlyDSL reads the switch at every call)."""
    old = os.environ.get("COMPILE_ONLY")
    os.environ["COMPILE_ONLY"] = "1"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("COMPILE_ONLY", None)
        else:
            os.environ["COMPILE_ONLY"] = old


class StepRunner:
    """Args:
        target: the target's `DeepseekV4Model`.
        lm_head: the target's LM head.
        draft: the DSpark `DSparkDeepseekV4Model`.
        text_config: the checkpoint's text config.
        kv_rec: "fp8" (`fp8_ds_mla` caches) or "fp4" (`nvfp4_ds_mla`).
        forced: `config.forced_acceptance` of the deployment, or None.
        noise_token_id: the DSpark noise token.
    """

    def __init__(self, target, lm_head, draft, text_config, kv_rec, forced, noise_token_id) -> None:
        from vllm.distributed.parallel_state import get_tp_group
        from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend

        from ..common.peer_memory import MonoUnsupported as PeerUnsupported
        from ..common.peer_memory import PeerBuffer
        from ..common.plan import source_digest

        group = get_tp_group()
        if group.world_size != TP:
            raise MonoUnsupported(f"TP {group.world_size} (the step kernel is built for TP{TP})")
        self.rank, self.cpu_group = group.rank_in_group, group.cpu_group
        opt_out_of_numa_balancing()  # this worker owns the step's page-locked buffers
        self.device = torch.device("cuda", torch.cuda.current_device())
        props = torch.cuda.get_device_properties(self.device)
        off = xnack_codegen(props.gcnArchName, amdgpu_noretry(), os.environ)
        logger.info("gfx1250 step: xnack-%s code generation (%s)", "off" if off else "default", props.gcnArchName)
        try:
            self.K = {n: importlib.import_module(f"{KERNELS}.{n}") for n in KERNEL_MODULES}
        except Exception as err:  # a kernel source this FlyDSL cannot import: identical on every rank
            raise MonoUnsupported(f"step kernel import: {type(err).__name__}: {err}") from err
        M, SP, WP = self.K["step"], self.K["sample"], self.K["attention"].WP
        miss = buffers.check_catalog(self.K)
        if miss:
            raise MonoUnsupported(f"pointer catalog out of date: {miss[:4]}")
        if (SP.OUT_SLOT_ROW, SP.SP_ROWS) != (OUT_SLOT_ROW, SP_ROWS) or SP.COM_NEXIT < D.CTAS:
            raise MonoUnsupported("sampling layout: the output slot's row, the sampling rows or the exit stamps")
        if M.ES.NGR != NGRAM:
            raise MonoUnsupported(f"Engram n-grams of {M.ES.NGR} tokens")
        self.kv_rec = kv_rec
        self.softmax_scale = float(target.layers[0].attn.scale)
        self.draft_rope = draft.layers[0].attn.rotary_emb.cos_sin_cache
        self.scratch = {
            n: torch.zeros(b, dtype=torch.uint8, device=self.device)
            for n, b in buffers.scratch_bytes(self.K, NL + NDR).items()
        }
        # the verify also writes its outputs to pinned host memory, and a wait that runs out its expiry words past
        # POLL_EXPIRY_OFF of it
        self.scratch["outh"] = torch.zeros(
            max(self.scratch["outh"].numel(), POLL_EXPIRY_OFF + expiry_bytes(WP.params_from())),
            dtype=torch.uint8, pin_memory=True,
        )
        if (M.IXR_BYTES, M.LITE_OFF, M.LITE_BYTES) != (IXR_BYTES, M.IXR_OFF + IXR_BYTES, LITE_BYTES):
            raise MonoUnsupported("receive buffer: the exchange area or the start stamps moved")
        nbytes = recv_bytes(M.STOP_OFF, M.IXR_OFF)
        # fine-grained: the step's few-word peer pushes (Markov, sampling) waited ~80-100 us for an uncached store
        try:
            self.peer = PeerBuffer(nbytes, self.cpu_group, self.rank, TP, self.device, fine_grained=True)
        except PeerUnsupported as err:
            raise MonoUnsupported(str(err)) from err
        self.recv = [int(a) for a in self.peer.addresses.tolist()]
        # past the halves: the STOP area, the failure records, the wait map and the selections' exchange area, zeroed
        # once (the construction's collectives order it before any peer's write; a stop is final)
        self.peer.bytes[M.STOP_OFF :].zero_()
        self._stop = self.peer.bytes[M.STOP_OFF : M.STOP_OFF + STOP_WORDS * 4].view(torch.int32)
        self._stop_host = torch.zeros(STOP_WORDS, dtype=torch.int32, pin_memory=True)
        # the target launch's stamps: CTA 0's entry, then each CTA's exit
        self._stamps = (SP.COM_T0, SP.COM_EXIT, SP.COM_EXIT + D.CTAS)
        self._stamps_host = torch.zeros(self._stamps[2] - self._stamps[0], dtype=torch.int64, pin_memory=True)
        self._stop_ready = torch.cuda.Event()
        self._stop_ready.record()
        self._owed = False
        # the cluster rotation (`RotationVote`): the launch's `rot` argument; while a request votes, its target
        # launches' start stamps are copied with the STOP area
        self._rotation = rotation_mode(os.environ.get(ROTATION_ENV))
        self._vote = RotationVote(self.rank)
        if isinstance(self._rotation, int):
            self._vote.rot = self._rotation
        self._lite = self.peer.bytes[M.LITE_OFF : M.LITE_OFF + LITE_BYTES].view(torch.int32)
        self._lite_host = torch.zeros(D.CTAS, dtype=torch.int32, pin_memory=True)
        self._lite_owed = False
        self._stats = StepStats()
        # the verify's accepted drafts of the last step, in the page-locked copy of its outputs (slot 0's verdict)
        self._accepted = self.scratch["outh"][2 * SP.OUT_SLOT_BYTES : 2 * SP.OUT_SLOT_BYTES + 4].view(torch.int32)
        self.tables = StepTables(
            self.K, target, lm_head, draft, text_config, self.scratch, self.recv, self.rank,
            group.device_group, kv_rec, Mxfp4MoeBackend.AITER_FLYDSL_MXFP4_BF16, noise_token_id,
            cpu_group=self.cpu_group,
        )
        self.sampling = SamplingRows(forced)
        # the preparation launch's pointers (`kernels/prep.py` keys), refilled when an address changes
        self._prep_keys = self.K["prep"].keys(len(self.tables.caches["state"]))
        self._ptab = torch.zeros(len(self._prep_keys), dtype=torch.int64, device=self.device)
        self._prep_bound = None
        self._sources = source_digest("gfx1250/kernels", "gfx1250/plan")  # (the width plan's rules decide traced code)
        self._graph: tuple | None = None  # (key, {rotation: the step's CUDA graph})
        self._seen = None
        self._draft_pending: tuple | None = None  # the last step's draft launch arguments (`launch_draft`)
        self._ev_target = torch.cuda.Event()
        self.verify_ready = torch.cuda.Event()
        self.output_stream = torch.cuda.Stream()
        self._timeline = open_timeline(os.environ.get(TIMELINE_ENV), self.rank)
        self._t_done: float | None = None  # when the last timed step's draft launch completed
        self._steps = 0
        t0 = time.perf_counter()
        self.launchers = self._build()
        self._fast: list = [None, None, None]
        logger.info(
            "gfx1250 step: built in %.1f s, %.1f MB scratch, %.1f MB receive, kv %s%s%s (rank %d)",
            time.perf_counter() - t0, sum(t.numel() for t in self.scratch.values()) / 2**20,
            nbytes / 2**20, kv_rec, "" if forced is None else f", forced acceptance {forced}",
            "" if self._rotation is None else f", cluster rotation {self._rotation}", self.rank,
        )

    # ------------------------------------------------------------ builds
    def _build(self) -> tuple:
        """The target and draft launchers, compiled (JIT or disk cache) before
        the first launch and admitted on this device; then every rank waits
        for the others. The kernel's cross-rank polls give up after 2 s: ranks
        compiling seconds apart would time out the first launch."""
        from .code_objects import launcher_code_objects
        from .device_query import blocks_per_cu, code_object_target, entry_symbol

        M = self.K["step"]
        built = [
            M.build(ROWS_PER_REQ, self.rank, NL=NL, ndr=NDR, trd=D.DSPARK_W, part=part,
                    sources=self._sources, kv_rec=self.kv_rec, rotate=self._rotation is not None)
            for part in ("target", "draft")
        ]
        look, S = self.tables.lookup, self.scratch
        prep = self.K["prep"].build(
            ROWS_PER_REQ, ROWS_PER_REQ - 1, buffers.T_MAX, len(self.tables.caches["state"]), NGRAM,
            look["depth"], look["pad_id"], look["dead_token"],
            S["cnt"].numel() // 4, S["ss"].numel() // 4, S["mbest"].numel() // 8, self.sampling.pinned.numel(),
        )
        launchers = (prep, *(b[0] for b in built))
        why = None
        try:
            with compile_only():
                prep(self._ptab.data_ptr(), ROWS_PER_REQ, 1, stream=torch.cuda.current_stream())
                for launch in launchers[1:]:
                    launch(*self._launch_args(), stream=torch.cuda.current_stream())
            props = torch.cuda.get_device_properties(self.device)
            binaries = [
                (elf, entry_symbol(elf), D.CTAS, info["BLOCK"], info["SMEM"], D.CL)
                for launch, (_, info) in zip(launchers[1:], built)
                for elf in launcher_code_objects(launch)
            ]
            why = admission_refusal(
                binaries, props.gcnArchName, props.warp_size, props.multi_processor_count,
                blocks_per_cu, code_object_target,
            )
        except Exception as err:  # a compile that fails on this rank alone must still reach the agreement
            why = f"step kernel build: {type(err).__name__}: {err}"
        if not group_agree(why is None, self.cpu_group):
            raise MonoUnsupported(why or "another TP rank's device cannot run the step kernel")
        torch.distributed.barrier(group=self.cpu_group)
        return launchers

    def _launch_args(self, table: torch.Tensor | None = None, layers: int = NL) -> tuple:
        """A launch's arguments: the first four ranks' receive buffers, the
        hand-off counters, the softmax scale, the pointer tables, the
        target layer range (every layer: 0 .. `layers`) and the cluster
        rotation."""
        t = self.tables
        return (
            *self.recv[:4], self.scratch["cnt"].data_ptr(), self.softmax_scale,
            (t.fptab if table is None else table).data_ptr(), t.tp.data_ptr(), 0, layers, self._vote.rot,
        )

    def _launch(self, i: int, args: tuple) -> None:
        """Launcher `i`. Its first call goes through `flyc.compile`, which
        launches it and returns the compiled function called from then on: no
        signature binding or cache key a call (~0.15 ms of host time)."""
        import flydsl.compiler as flyc

        fast = self._fast[i]
        if fast is not None:
            fast(*args)
            return
        fn = flyc.compile(self.launchers[i], *args)
        if fn is None:
            raise MonoUnsupported("the step kernel has no compiled launcher")
        self._fast[i] = fn

    # ------------------------------------------------------------ a step
    def refusal(self, rows: int, end: int, window_tables) -> str | None:
        """`inputs.step_refusal` of a step over these block tables."""
        return step_refusal(rows, end, min(t.shape[1] for t in window_tables))

    def _report_failure(self, stop: list[int]) -> None:
        """Logs what the failed launch left on this rank, after `STOP_GRACE_S`:
        a rank still in its stuck launch ends it (its waits are bounded) and
        reports its own sites before this rank's exit unmaps the buffers it
        polls."""
        time.sleep(STOP_GRACE_S)
        hx = self.K["device"]
        expiry = self.scratch["outh"][POLL_EXPIRY_OFF : POLL_EXPIRY_OFF + 4 * EXPIRY_WORDS].view(torch.int32).tolist()
        t0, e0, _ = self._stamps
        stamps = self._stamps_host.numpy()
        report = failure_report(expiry, stop, int(stamps[0]), stamps[e0 - t0 :], hx._SITE_NAMES, hx.SITE_WAIT0)
        positions, req_ids = self._last_step
        logger.error(
            "gfx1250 step: rank %d, launch %d failed: %s; the next step's requests %s at positions %s",
            self.rank, self._steps, report, req_ids, positions.tolist(),
        )

    def _check_previous(self) -> float:
        """Raises `StepTimeout` when the previous target launch ran out a
        wait: its STOP area and stamps were copied behind it. Returns that
        launch's GPU milliseconds by its stamps (0.0: none owed)."""
        self._stop_ready.synchronize()
        words = self._stop_host.tolist()
        if words[0]:
            sites = {r: w - 1 for r, w in enumerate(words[4 : 4 + TP]) if w}
            self._report_failure(words)
            raise StepTimeout(
                f"gfx1250 step: a device wait ran out (STOP {words[0] & 0x7FFFFFFF:#x}, rank {self.rank}, "
                f"stopped sites by rank {sites}); the step's outputs are invalid"
            )
        if not self._owed:
            return 0.0
        self._owed = False
        t0, e0, e1 = self._stamps
        stamps = self._stamps_host.numpy()
        ms = step_ms(int(stamps[0]), stamps[e0 - t0 : e1 - t0])
        if ms > STEP_MS_LIMIT:
            self._report_failure(self._stop_host.tolist())
            raise StepTimeout(
                f"gfx1250 step: a step took {ms:.0f} ms on the GPU (a device wait ran out, rank {self.rank}); "
                "its outputs are invalid"
            )
        line = self._stats.add(int(stamps[0]), ms, int(self._accepted[0]) + 1)
        if line is not None and self.rank == 0:
            logger.info("gfx1250 step: %s", line)
        return ms

    def _bind_prep(self, input_ids, positions, table_rows, state_tables, lookback) -> tuple:
        """Points the preparation launch at this step's tensors; returns their
        addresses and strides (the key of the step's CUDA graph: a replay
        reads the same addresses)."""
        if (
            input_ids.dtype != torch.int32 or positions.dtype != torch.int64 or table_rows.dtype != torch.int32
            or lookback.dtype != torch.int32 or lookback.ndim != 2 or lookback.stride(1) != 1
            or lookback.shape[1] != self.tables.lookup["depth"]
            or not (input_ids.is_contiguous() and positions.is_contiguous() and table_rows.is_contiguous())
        ):
            raise MonoUnsupported(
                f"step inputs: ids {input_ids.dtype}, positions {positions.dtype}, rows {table_rows.dtype}, "
                f"lookback {tuple(lookback.shape)} {lookback.dtype}"
            )
        rings = {}
        for n, (layer, table) in enumerate(state_tables.items()):
            if table.dtype != torch.int32 or table.ndim != 2:
                raise MonoUnsupported(f"layer {layer} state block table {tuple(table.shape)} {table.dtype}")
            rings.update({f"ring{n}": table.data_ptr(), f"rstr{n}": table.stride(0)})
        key = (
            input_ids.data_ptr(), positions.data_ptr(), table_rows.data_ptr(), lookback.data_ptr(),
            lookback.stride(0), tuple(sorted(rings.items())),
        )
        if key == self._prep_bound:
            return key
        if list(state_tables) != list(self.tables.caches["state"]):
            raise MonoUnsupported(f"state block tables of layers {list(state_tables)}")
        S, C = self.tables.step, self.scratch
        at = {
            "pos": positions, "ids": input_ids, "breq": table_rows, "rpos": S["rpos"], "tids": S["tids"],
            "dids": S["dids"], "kmeta": S["kmeta"], "ibat": S["ibat"], "vis1": S["ibound1"], "vis2": S["ibound2"],
            "cp1": S["cplan1"], "wp1": S["wplan1"], "cp2": S["cplan2"], "wp2": S["wplan2"], "rope": self.draft_rope,
            "ctxcos": S["ctx_rcos"], "ctxsin": S["ctx_rsin"], "spsrc": self.sampling.pinned, "spdst": S["sparam"],
            "cnt": C["cnt"], "ss": C["ss"], "mbest": C["mbest"], "tmap": self.tables.lookup["token_map"],
            "look": lookback, "snap": S["snap"],
            **{f"slots{n}": S[f"slots{layer}"] for n, layer in enumerate(state_tables)},
        }
        values = {"lstr": lookback.stride(0), **rings}
        words = [values[k] if k in values else at[k].data_ptr() for k in self._prep_keys]
        self._ptab.copy_(torch.tensor(words, dtype=torch.int64))
        self._prep_bound = key
        return key

    def _prepare(self, rows: int) -> None:
        """The preparation launch of a step of `rows` rows, on the current stream."""
        self._launch(PREP, (self._ptab.data_ptr(), rows, rows // ROWS_PER_REQ, torch.cuda.current_stream()))

    def check_inputs(self, input_ids, positions, table_rows, state_tables, lookback) -> list[str]:
        """Check mode: the step buffers the preparation launch wrote against
        their definition (`inputs.fill_step`, which leaves the buffers filled).
        Returns the names of those that differ."""
        self._bind_prep(input_ids, positions, table_rows, state_tables, lookback)
        S, look = self.tables.step, self.tables.lookup
        names = [k for k in S if k not in ("kvw", "kvw_d", "dgeom", "ctx_geom", "kmeta_d", "rpos_d", "ksel", "ksel_d", "knsel", "knsel_d")]
        held = {"cnt": self.scratch["cnt"], "ss": self.scratch["ss"], "mbest": self.scratch["mbest"]}
        self._prepare(input_ids.numel())
        torch.cuda.synchronize()
        got = {k: S[k].clone() for k in names} | {k: v.clone() for k, v in held.items()}
        fill_step(
            S, self.scratch, positions, input_ids, table_rows, state_tables, self.draft_rope, lookback,
            look["token_map"], look["pad_id"], look["dead_token"],
        )
        S["sparam"].copy_(self.sampling.pinned)
        want = {k: S[k] for k in names} | held
        return [k for k in got if not torch.equal(got[k].view(torch.uint8), want[k].view(torch.uint8))]

    def step(
        self, input_ids, positions, table_rows, window_tables, compressed_tables, state_tables,
        lookback, req_ids, temperatures, top_ps, seeds=None, draft_temperatures=None, marks: dict | None = None,
    ) -> None:
        """One step's preparation and target launches, on the current stream;
        its draft launch is held for `launch_draft`.

        Args:
            input_ids, positions, table_rows: `[rows]`, as `inputs.fill_step`.
            window_tables: the 43 layers' sliding-window block tables.
            compressed_tables: kv source layer -> its compressed cache's
                block table (the index cache's too: one cache group).
            state_tables: kv source layer -> its compressor state cache's
                block table.
            lookback: `[requests, depth]` the tokens before each request's
                first row (the runner's Engram lookback window).
            req_ids, temperatures, top_ps, seeds, draft_temperatures: the
                requests' sampling (`SamplingRows.fill`).
            marks: the caller's host times (`HOST_MARKS`, `time.perf_counter`)
                on the way to this step, for the timeline.

        The preparation and target launches read fixed addresses only: the
        second step with the same addresses captures them as a CUDA graph,
        replayed from then on.
        """
        rows = input_ids.numel()
        if rows != len(req_ids) * ROWS_PER_REQ or rows != ROWS_PER_REQ:
            raise MonoUnsupported(f"{rows} rows for {len(req_ids)} requests")
        self.launch_draft()  # a previous step's draft no proposal issued: before this target, in stream order
        self.verify_ready.synchronize()  # the pinned sampling rows the previous launch read are free
        self._last_step = (positions, req_ids)
        timed = self._timeline is not None
        if timed:
            torch.cuda.synchronize()
            t_issue = time.perf_counter()
        self.sampling.fill(req_ids, temperatures, top_ps, seeds, draft_temperatures=draft_temperatures)
        self.tables.bind_step(window_tables, compressed_tables)
        key = (self._bind_prep(input_ids, positions, table_rows, state_tables, lookback), self.tables._tables_key)
        # The previous launch's STOP area: its copy queues behind that step's draft launch for GPU room, so this
        # step's host preparation, which needs none of it, runs first.
        self._check_previous()
        vote = self._vote
        if self._rotation == "vote":
            vote.begin(tuple(req_ids))
            if self._lite_owed:  # the previous launch's start stamps, copied with its STOP area
                self._lite_owed = False
                if vote.left > 0:
                    vote.add(self._lite_host.numpy())

        def first() -> None:
            self._prepare(rows)
            self._launch(TARGET, (*self._launch_args(), torch.cuda.current_stream()))

        if self._graph is not None and self._graph[0] == key:
            self._graph[1][vote.rot].replay()
        elif self._seen == key and self._fast[PREP] is not None and self._fast[TARGET] is not None:
            # the same addresses as the previous eager step: capture, then replay. A key change (vLLM rebuilt a
            # table) captures again. Voting: a graph a rotation (the launch's argument is baked into it), every one
            # now, so a later vote replays one that exists.
            graphs, cur = {}, vote.rot
            for rot in range(ROT_N) if self._rotation == "vote" else (cur,):
                vote.rot = rot
                graphs[rot] = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graphs[rot], capture_error_mode="thread_local"):
                    first()
            vote.rot = cur
            self._graph = (key, graphs)
            logger.info("gfx1250 step: captured the step graph, %d rotations (rank %d)", len(graphs), self.rank)
            graphs[cur].replay()
        else:
            self._seen = key
            first()
        self._ev_target.record()  # the verdict is ready here; the draft launch follows on the same stream
        if timed:
            self._ev_target.synchronize()
            t_target = time.perf_counter()
            t0, e0, e1 = self._stamps
            stamps = self.scratch["tcom"].view(torch.int64)[t0:e1].cpu().numpy()
            target = step_ms(int(stamps[0]), stamps[e0 - t0 :])
        self._draft_pending = (*self._launch_args(), torch.cuda.current_stream())
        self._steps += 1
        if timed:
            self.launch_draft()
            torch.cuda.synchronize()
            t_draft = time.perf_counter()
            done = self._t_done
            idle = 0.0 if done is None else (t_issue - done) * 1e3
            self._t_done = t_draft
            at = dict(marks or {}, issue=t_issue)
            cols = ",".join(
                f"{(at[k] - done) * 1e3:.4f}" if done is not None and k in at else "" for k in HOST_MARKS
            )
            self._timeline.write(
                f"{self._steps},{idle:.4f},{(t_target - t_issue) * 1e3:.4f},{(t_draft - t_target) * 1e3:.4f},"
                f"{target:.4f},{cols}\n"
            )

    def verify_outputs(self, requests: int):
        """`(tokens [requests, 6] int32, -1 past the emitted ones; verdict
        [3, requests] int32: accepted drafts, rejected drafts, anchor row)` of
        the last target launch, copied out of the scratch the next launch
        rewrites: on a side stream right behind the target launch, so the
        caller's wait for them overlaps the draft launch."""
        cur = torch.cuda.current_stream()
        with torch.cuda.stream(self.output_stream):
            self.output_stream.wait_event(self._ev_target)
            out = (
                self.scratch["outtok"].view(torch.int32)[: D.MAX_REQ * ROWS_PER_REQ]
                .view(D.MAX_REQ, ROWS_PER_REQ)[:requests].clone()
            )
            verdict = self.scratch["verdict"].view(torch.int32)[: 3 * D.MAX_REQ].view(3, D.MAX_REQ)[:, :requests].clone()
            self.verify_ready.record()
            # the launch's STOP area and stamps, read at the next step (`_check_previous`)
            self._stop_host.copy_(self._stop, non_blocking=True)
            t0, _, e1 = self._stamps
            self._stamps_host.copy_(self.scratch["tcom"].view(torch.int64)[t0:e1], non_blocking=True)
            if self._rotation == "vote" and self._vote.left > 0:  # only while the request votes
                self._lite_host.copy_(self._lite, non_blocking=True)
                self._lite_owed = True
            self._stop_ready.record()
            self._owed = True
        out.record_stream(cur)
        verdict.record_stream(cur)
        cur.wait_event(self.verify_ready)
        return out, verdict

    def draft_ids(self, requests: int) -> torch.Tensor:
        """The next step's drafts `[requests, 5]` int64 (the kernel's Markov
        block sampling)."""
        ids = self.scratch["mids"].view(torch.int32)[: D.MAX_REQ * D.DSPARK_W]
        return ids.view(D.MAX_REQ, D.DSPARK_W)[:requests].to(torch.int64)

    def hidden(self, rows: int) -> torch.Tensor:
        """The target's final hidden states `[rows, hidden]` bf16 of the last
        target launch (after the final norm), a view."""
        return self.scratch["xh"][: rows * D.HID * 2].view(torch.bfloat16).view(rows, D.HID)

    def launch_draft(self) -> None:
        """The last step's draft launch, held back from `step` until the
        caller queued its copies of the step's outputs (vLLM's sampled-token
        D2H, started before the proposal): queued behind the draft, they and
        the host's next step waited for it. Every rank issues it once, at the
        proposal, at the next step or before another path takes over."""
        args, self._draft_pending = self._draft_pending, None
        if args is None:
            return
        self._launch(DRAFT, args)
        self.sampling.launched()

    def forget_drafts(self, req_ids=None) -> None:
        """Another path drew these requests' next drafts."""
        self.launch_draft()
        self.sampling.forget(req_ids)

    def close(self) -> None:
        """Frees the peer buffers; only once no rank's kernel can touch them."""
        self.peer.close()
        if self._timeline is not None:
            self._timeline.close()
