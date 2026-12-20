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
from .tables import StepTables, group_agree, index_keys_fp4
from .weights import MonoUnsupported

logger = init_logger(__name__)

NL, NDR = D.LAYERS, D.DRAFT_LAYERS
KERNELS = __package__ + ".kernels"
KERNEL_MODULES = (
    "device attention front moe draft_ctx head sample_common sample markov tail step prep"
).split()
STOP_WORDS = 16  # int32 words of a receive buffer's STOP area: [0] the STOP word, [4 + rank] the site + 1 it stopped at
LITE_BYTES = 4 * D.CTAS  # the target launch's CTA start stamps, `step.LITE_PAD` past the STOP word
ROT_N = 4  # the cluster rotations: whole-cluster shifts 0..3 reach every split of the 8 cluster groups
ROT_VOTE = 5  # a request's steps whose start stamps vote its rotation (one step's class is wrong ~3% of the time)
STEP_MS_LIMIT = 18000.0  # a wait that runs out costs its launch >= 20 s; a step is a few ms
STOP_GRACE_S = 60.0  # longer than a stuck peer's remaining bounded waits (~20 s each)
STATS_STEPS = 256  # served steps a statistics line
STATS_PERIOD_MS = 100.0  # a longer start-to-start time is the wait for a request, not a step's period
NORETRY_PARAM = "/sys/module/amdgpu/parameters/noretry"
CODEGEN_ENV = "LLVM_GFX1250_ANY_XNACK_CODEGEN"
TIMELINE_ENV = "VLLM_DSV41_MONO_TIMELINE"
ROTATION_ENV = "VLLM_DSV41_MONO_ROTATION"
# the activations of the target's routed up / gate GEMM: "fp4" (ROCm/ATOM #4542's kernel as it is served) or "fp8"
# (MXFP8, as vLLM's regular path and the #4540 kernel compute them)
UG_ACT_ENV = "VLLM_DSV41_MONO_UG_ACT"
# "1": the draft launch stamps its start and end, and the statistics line splits the time between two target launches
# into what ran after the target launch (vLLM's sampler outputs and state update), the draft launch, and what ran after
# it (the next step's inputs and the preparation launch). A measurement build: the draft launch's code differs.
GAP_ENV = "VLLM_DSV41_MONO_GAP"
# Two orderings inside a layer (the same stages and arithmetic; from SGLang's gfx1250 port of this kernel). Off unless
# set; they must be the same on every rank of the group.
# "1": the column owners prefetch the next layer's stage-A weights while the TP sum of the layer's output is in flight
# (`step.build(wqkv_early=True)`), both launches.
WQKV_EARLY_ENV = "VLLM_DSV41_MONO_WQKV_EARLY"
# "1" or "2": the target launch's indexer layers run the index front (the index query, the head weights, their count)
# before the attention's stage C, and C while those stores drain (`step.build(index_front=...)`); "1" keeps the
# compressor GEMM in the front, "2" runs it past C.
INDEX_FRONT_ENV = "VLLM_DSV41_MONO_INDEX_FRONT"
# A file prefix: every CTA stamps up to eight points of each layer (`step.build(layer_stamps=True)`), and one step
# in `LSTAMP_EVERY` is appended to `<prefix>.rank<r>.bin` (`layer_stamp_record`): where a launch's time goes, layer by
# layer. A measurement build: both launches' code differs, so their times are this build's.
LAYER_STAMPS_ENV = "VLLM_DSV41_MONO_LAYER_STAMPS"
LSTAMP_EVERY = 256
LSTAMP_MAGIC = 0x504D54534C  # "LSTMP"
# the host's way through the idle time before a step (the timeline's columns, ms since the previous step's draft launch
# completed): the samplers took the outputs, the proposal took the drafts, the next batch reached the worker, its
# attention metadata was being built, the model's forward was entered, the launch was issued
HOST_MARKS = ("take", "drafts", "batch", "metadata", "forward", "issue")
PREP, TARGET, DRAFT = 0, 1, 2  # the step's launchers, in stream order
PREP_STATE = 3  # the preparation launch that reads vLLM's request states (`StepRunner(state_prep=True)`)
ROUND_CHECKS = 2  # served steps on which that launch's values are held against vLLM's before it replaces them
# the step buffers the kernel fills, not the preparation launch
NOT_PREPARED = ("kvw", "kvw_d", "dgeom", "ctx_geom", "kmeta_d", "rpos_d", "ksel", "ksel_d", "knsel", "knsel_d")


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


def failure_report(stop: list[int], start: int, exits: np.ndarray) -> str:
    """What a failed target launch left: the STOP area's nonzero words, and
    the CTAs that never stamped their exit or stamped it last (ms past CTA
    0's entry)."""
    words = ", ".join(f"[{i}] {w & 0xFFFFFFFF:#x}" for i, w in enumerate(stop) if w) or "none"
    unstamped = np.flatnonzero(exits == 0)
    stamped = np.flatnonzero(exits != 0)
    last = ""
    if start and stamped.size:
        order = stamped[np.argsort(exits[stamped])[::-1][:6]]
        last = ", ".join(f"{int(c)}: {(int(exits[c]) - start) / 1e5:.1f}" for c in order)
    return (
        f"STOP area: {words}; CTAs without an exit stamp: "
        f"{unstamped.size} {unstamped[:16].tolist()}; last exits (CTA: ms): {last or 'none'}"
    )


def layer_stamp_record(step: int, start: int, end: int, draft: tuple | None, stamps: np.ndarray) -> bytes:
    """One sampled step of a `LAYER_STAMPS_ENV` build: int64 `[LSTAMP_MAGIC,
    step, target start, target end, draft start, draft end, layers, parts,
    CTAs]` (100 MHz ticks; the draft pair is 0 without `GAP_ENV`), then the
    int32 stamps `[layers][parts][CTAs]` (the low 32 bits of the same clock;
    0: not stamped). The target layers are this step's; the draft layers are
    those of the draft launch before it (the previous step's)."""
    stamps = np.ascontiguousarray(stamps, dtype=np.int32)
    assert stamps.ndim == 3
    d0, d1 = draft or (0, 0)
    head = np.array([LSTAMP_MAGIC, step, start, end, d0, d1, *stamps.shape], dtype=np.int64)
    return head.tobytes() + stamps.tobytes()


FIRST_STEPS = 12  # (a GAP_ENV build) a request's first served steps whose times are logged when it ends


def first_steps_line(first: list, steps: int, queued_ms: float = 0.0) -> str:
    """A request's first served steps, `(target start, GPU ms, last exit)`
    each (100 MHz ticks): the periods between their target launches' starts,
    the launches, and the time from each launch's end to the next one's start.
    A short answer is a few steps long, so what its first steps cost over a
    steady step is what its tokens a second lose. queued_ms: how long the
    GPU still worked on what was queued before the request's first served
    step (the regular path's step before it: its prefill and first drafts)."""
    starts = [s for s, _, _ in first]
    periods = " ".join(f"{(b - a) / 1e5:.3f}" for a, b in zip(starts, starts[1:]))
    gaps = " ".join(f"{(first[i + 1][0] - first[i][2]) / 1e5:.3f}" for i in range(len(first) - 1))
    launches = " ".join(f"{ms:.3f}" for _, ms, _ in first)
    return (
        f"a request of {steps} served steps, its first {len(first)}: periods {periods} ms; "
        f"target launches {launches} ms; from a launch's end to the next one's start {gaps} ms; "
        f"the GPU finished the work queued before its first step {queued_ms:.3f} ms after that step arrived"
    )


def recv_bytes(stop_off: int, lite_off: int) -> int:
    """Bytes of a rank's receive buffer: the two parity halves (the step epoch
    flips between them), the STOP area at `stop_off`, then the target launch's
    start stamps at `lite_off`; rounded to 2 MB."""
    assert lite_off >= stop_off + STOP_WORDS * 4
    return -(-(lite_off + LITE_BYTES) // (2 << 20)) * (2 << 20)


def rotation_mode(value: str | None) -> str | int | None:
    """`ROTATION_ENV`: unset or "off" runs every step at rotation 0 (the
    identity); "vote" rotates each request by its first steps' start stamps; "0".."3"
    a fixed rotation (an A/B arm)."""
    if value in (None, "", "off"):
        return None
    if value == "vote":
        return value
    if value in {str(r) for r in range(ROT_N)}:
        return int(value)
    raise MonoUnsupported(f"{ROTATION_ENV}={value!r}: off, vote or 0..{ROT_N - 1}")


def layer_orderings(environ=os.environ) -> tuple[bool, int]:
    """`WQKV_EARLY_ENV` and `INDEX_FRONT_ENV`: (wqkv_early, index_front) of `step.build`."""
    early = environ.get(WQKV_EARLY_ENV) or "0"
    if early not in ("0", "1"):
        raise MonoUnsupported(f"{WQKV_EARLY_ENV}={early!r}: 0 or 1")
    front = environ.get(INDEX_FRONT_ENV) or "0"
    if front not in ("0", "1", "2"):
        raise MonoUnsupported(f"{INDEX_FRONT_ENV}={front!r}: 0, 1 or 2")
    return early == "1", int(front)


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
        self.last = self.last_end = 0
        self.periods: list[float] = []
        self.targets: list[float] = []
        self.gaps: list[tuple[float, float, float]] = []
        self.tokens = self.steps = 0

    def add(self, start: int, target_ms: float, tokens: int, end: int = 0, draft: tuple[int, int] | None = None) -> str | None:
        """One target launch: its start stamp (100 MHz ticks), GPU
        milliseconds and emitted tokens. Returns the line to log when
        `every` steps are in, else None.

        `end` (the launch's last exit stamp) and `draft` (the start and end
        stamps of the draft launch before it, a `GAP_ENV` build's) split the
        time since the previous target launch's end into before the draft
        launch, the draft launch and after it."""
        in_period = self.last and 0 < start - self.last < STATS_PERIOD_MS * 1e5
        if in_period:
            self.periods.append((start - self.last) / 1e5)
            if draft is not None and 0 < self.last_end <= draft[0] <= draft[1] <= start:
                self.gaps.append(((draft[0] - self.last_end) / 1e5, (draft[1] - draft[0]) / 1e5, (start - draft[1]) / 1e5))
        self.last, self.last_end = start, end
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
        if self.gaps:
            before, launch, after = (float(np.median([g[i] for g in self.gaps])) for i in range(3))
            line += (
                f"; between targets: {before:.3f} ms before the draft launch, draft launch {launch:.3f} ms, "
                f"{after:.3f} ms after it ({len(self.gaps)} steps)"
            )
        self.periods, self.targets, self.gaps, self.tokens, self.steps = [], [], [], 0, 0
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
        state_prep: also build the preparation launch that takes a step's
            positions, tokens and lookback window from vLLM's request states
            and writes vLLM's step tensors (`kernels/prep.py`, a state
            build). It replaces the regular one once `round_ok`: its values
            matched vLLM's on `ROUND_CHECKS` served steps (`_round_check`).
    """

    def __init__(self, target, lm_head, draft, text_config, kv_rec, forced, noise_token_id, state_prep=False) -> None:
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
        M, SP = self.K["step"], self.K["sample"]
        miss = buffers.check_catalog(self.K)
        if miss:
            raise MonoUnsupported(f"pointer catalog out of date: {miss[:4]}")
        if SP.OUT_SLOT_ROW != OUT_SLOT_ROW or SP_ROWS != buffers.T_MAX or SP.COM_NEXIT < D.CTAS:
            raise MonoUnsupported("sampling layout: the output slot's row, the sampling rows or the exit stamps")
        if M.ES.NGR != NGRAM:
            raise MonoUnsupported(f"Engram n-grams of {M.ES.NGR} tokens")
        self.kv_rec = kv_rec
        # the index keys the build scores and writes: MXFP4 (the caches of indexer_kv_dtype="mxfp4") or vLLM's FP8 tiles
        self.index_fp4 = index_keys_fp4(target)
        self.softmax_scale = float(target.layers[0].attn.scale)
        self.draft_rope = draft.layers[0].attn.rotary_emb.cos_sin_cache
        self.scratch = {
            n: torch.zeros(b, dtype=torch.uint8, device=self.device)
            for n, b in buffers.scratch_bytes(self.K, NL + NDR).items()
        }
        # the verify also writes its outputs to pinned host memory
        self.scratch["outh"] = torch.zeros(self.scratch["outh"].numel(), dtype=torch.uint8, pin_memory=True)
        lite_off = M.STOP_OFF + M.LITE_PAD
        nbytes = recv_bytes(M.STOP_OFF, lite_off)
        # fine-grained: the step's few-word peer pushes (Markov, sampling) waited ~80-100 us for an uncached store
        try:
            self.peer = PeerBuffer(nbytes, self.cpu_group, self.rank, TP, self.device, fine_grained=True)
        except PeerUnsupported as err:
            raise MonoUnsupported(str(err)) from err
        self.recv = [int(a) for a in self.peer.addresses.tolist()]
        # past the halves: the STOP area and the start stamps, zeroed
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
        ug_act = os.environ.get(UG_ACT_ENV) or "fp4"
        if ug_act not in ("fp4", "fp8"):
            raise MonoUnsupported(f"{UG_ACT_ENV}={ug_act!r}: fp4 or fp8")
        self._ug_fp4 = ug_act == "fp4"
        self._gap = os.environ.get(GAP_ENV, "0") == "1"
        self._wqkv_early, self._index_front = layer_orderings()
        self._host_times: list[tuple] = []  # (a GAP_ENV build) the host's side of each step
        self._stop_wait = 0.0
        self._t_issued = 0.0  # (a GAP_ENV build) when the host had issued the last target launch
        self._queued: list[float] = []  # the launches' start stamps less those times (seconds, an unknown clock offset)
        self._first_key: tuple | None = None  # (a GAP_ENV build) the request being served, its first steps, its steps
        self._first: list[tuple] = []
        self._first_n = 0
        self._first_queued = 0.0
        self._vote = RotationVote(self.rank)
        if isinstance(self._rotation, int):
            self._vote.rot = self._rotation
        self._lite = self.peer.bytes[lite_off : lite_off + LITE_BYTES].view(torch.int32)
        self._lite_host = torch.zeros(D.CTAS, dtype=torch.int32, pin_memory=True)
        self._lite_owed = False
        # (a LAYER_STAMPS_ENV build) the CTAs' layer stamps, past the start stamps in the receive buffer's slack
        prefix = os.environ.get(LAYER_STAMPS_ENV)
        self._layer_stamps = bool(prefix)
        self._lstamp_owed = False
        self._lstamp_file = None
        if prefix:
            lo = M.STOP_OFF + M.LSTAMP_PAD
            if lo + M.LSTAMP_BYTES > nbytes:
                raise MonoUnsupported("the layer stamps do not fit the receive buffer's slack")
            self._lstamp = self.peer.bytes[lo : lo + M.LSTAMP_BYTES].view(torch.int32)
            self._lstamp_host = torch.zeros(M.LSTAMP_BYTES // 4, dtype=torch.int32, pin_memory=True)
            self._lstamp_file = open(f"{prefix}.rank{self.rank}.bin", "ab")  # noqa: SIM115 - closed in close()
        self._stats = StepStats()
        # the verify's accepted drafts of the last step, in the page-locked copy of its outputs (slot 0's verdict)
        self._accepted = self.scratch["outh"][2 * SP.OUT_SLOT_BYTES : 2 * SP.OUT_SLOT_BYTES + 4].view(torch.int32)
        # the step's outputs for vLLM (`verify_outputs`): output slot 0 of the device pair, the tokens [MAX_REQ][6] at
        # word 0 and the verdict [3][MAX_REQ] past both slots' tokens; one is added to the accepted counts (verdict row 0)
        if SP.OUT_SLOT_BYTES != D.MAX_REQ * ROWS_PER_REQ * 4 or SP.VER_SLOT_BYTES != 3 * D.MAX_REQ * 4:
            raise MonoUnsupported("sampling layout: the output slot")
        self._out_verdict = 2 * SP.OUT_SLOT_BYTES // 4
        words = self._out_verdict + SP.VER_SLOT_BYTES // 4
        self._out_words = self.scratch["outsl"][: words * 4].view(torch.int32)
        self._out_plus = torch.zeros(words, dtype=torch.int64, device=self.device)
        self._out_plus[self._out_verdict : self._out_verdict + D.MAX_REQ] = 1
        self._out_slot_ok: bool | None = None  # checked at the first served step (`_check_out_slot`)
        self.tables = StepTables(
            self.K, target, lm_head, draft, text_config, self.scratch, self.recv, self.rank,
            group.device_group, kv_rec, Mxfp4MoeBackend.AITER_FLYDSL_MXFP4_BF16, noise_token_id,
            cpu_group=self.cpu_group, index_fp4=self.index_fp4,
        )
        self.sampling = SamplingRows(forced)
        # the preparation launch's pointers (`kernels/prep.py` keys), refilled when an address changes
        self._state_prep = bool(state_prep)
        self.round_ok = False
        self._round_checks = 0
        self._prep_keys = self.K["prep"].keys(len(self.tables.caches["state"]), self._state_prep)
        self._ptab = torch.zeros(len(self._prep_keys), dtype=torch.int64, device=self.device)
        self._prep_bound = None
        self._sources = source_digest("gfx1250/kernels")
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
        self._fast: list = [None, None, None, None]
        logger.info(
            "gfx1250 step: built in %.1f s, %.1f MB scratch, %.1f MB receive, kv %s, index keys %s, "
            "routed up/gate activations %s%s%s (rank %d)",
            time.perf_counter() - t0, sum(t.numel() for t in self.scratch.values()) / 2**20,
            nbytes / 2**20, kv_rec, "mxfp4" if self.index_fp4 else "fp8", ug_act,
            "" if forced is None else f", forced acceptance {forced}",
            ("" if self._rotation is None else f", cluster rotation {self._rotation}")
            + (", draft launch stamps (a measurement build)" if self._gap else "")
            + (", layer stamps (a measurement build)" if self._layer_stamps else "")
            + (", the next layer's stage-A weights prefetched early" if self._wqkv_early else "")
            + (f", index front before stage C (mode {self._index_front})" if self._index_front else ""), self.rank,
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
                    sources=self._sources, kv_rec=self.kv_rec, index_fp4=self.index_fp4, ug_fp4=self._ug_fp4,
                    draft_stamps=self._gap, layer_stamps=self._layer_stamps, wqkv_early=self._wqkv_early,
                    index_front=self._index_front if part == "target" else 0)
            for part in ("target", "draft")
        ]
        look, S = self.tables.lookup, self.scratch
        prep = self.K["prep"].build(
            ROWS_PER_REQ, ROWS_PER_REQ - 1, buffers.T_MAX, len(self.tables.caches["state"]), NGRAM,
            look["depth"], look["pad_id"], look["dead_token"],
            S["cnt"].numel() // 4, S["ss"].numel() // 4, S["mbest"].numel() // 8, self.sampling.pinned.numel(),
        )
        launchers = (prep, *(b[0] for b in built))
        if self._state_prep:
            try:  # (a failure here leaves the regular preparation launch: alike on every rank, the same source)
                state = self.K["prep"].build(
                    ROWS_PER_REQ, ROWS_PER_REQ - 1, buffers.T_MAX, len(self.tables.caches["state"]), NGRAM,
                    look["depth"], look["pad_id"], look["dead_token"],
                    S["cnt"].numel() // 4, S["ss"].numel() // 4, S["mbest"].numel() // 8, self.sampling.pinned.numel(),
                    state=True,
                )
                with compile_only():
                    state(self._ptab.data_ptr(), ROWS_PER_REQ, 1, stream=torch.cuda.current_stream())
                launchers = (*launchers, state)
            except Exception as err:
                self._state_prep = False
                logger.warning("gfx1250 step: no state preparation launch (%s: %s)", type(err).__name__, err)
        why = None
        try:
            with compile_only():
                prep(self._ptab.data_ptr(), ROWS_PER_REQ, 1, stream=torch.cuda.current_stream())
                for launch in launchers[1:3]:
                    launch(*self._launch_args(), stream=torch.cuda.current_stream())
            props = torch.cuda.get_device_properties(self.device)
            binaries = [
                (elf, entry_symbol(elf), D.CTAS, info["BLOCK"], info["SMEM"], D.CL)
                for launch, (_, info) in zip(launchers[1:3], built)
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
        t0, e0, _ = self._stamps
        stamps = self._stamps_host.numpy()
        report = failure_report(stop, int(stamps[0]), stamps[e0 - t0 :])
        positions, req_ids = self._last_step
        logger.error(
            "gfx1250 step: rank %d, launch %d failed: %s; the next step's requests %s at positions %s",
            self.rank, self._steps, report, req_ids, positions.tolist(),
        )

    def _check_previous(self) -> float:
        """Raises `StepTimeout` when the previous target launch ran out a
        wait: its STOP area and stamps were copied behind it. Returns that
        launch's GPU milliseconds by its stamps (0.0: none owed)."""
        t_stop = time.perf_counter() if self._gap else 0.0
        self._stop_ready.synchronize()
        if self._gap:
            self._stop_wait = time.perf_counter() - t_stop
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
        exits = stamps[e0 - t0 : e1 - t0]
        ms = step_ms(int(stamps[0]), exits)
        if ms > STEP_MS_LIMIT:
            self._report_failure(self._stop_host.tolist())
            raise StepTimeout(
                f"gfx1250 step: a step took {ms:.0f} ms on the GPU (a device wait ran out, rank {self.rank}); "
                "its outputs are invalid"
            )
        # (a GAP_ENV build) tcom's two words past the start stamp: the start and end of the draft launch before this target
        draft = (int(stamps[1]), int(stamps[2])) if self._gap else None
        if self._gap:  # the request's first served steps (`first_steps_line`, logged when the next request starts)
            self._first_n += 1
            if len(self._first) < FIRST_STEPS:
                self._first.append((int(stamps[0]), ms, int(exits.max())))
        if self._lstamp_owed:  # (a LAYER_STAMPS_ENV build) this launch was a sampled one: its layer stamps, to the file
            self._lstamp_owed = False
            M = self.K["step"]
            self._lstamp_file.write(layer_stamp_record(
                self._steps, int(stamps[0]), int(exits.max()), draft,
                self._lstamp_host.numpy().reshape(-1, M.LSTAMP_PARTS, D.CTAS),
            ))
            self._lstamp_file.flush()
        if self._gap and self._t_issued:  # this launch's start on the device clock, less when the host had issued it
            self._queued.append(int(stamps[0]) * 1e-8 - self._t_issued)
        line = self._stats.add(int(stamps[0]), ms, int(self._accepted[0]) + 1, int(exits.max()), draft)
        if line is not None and self._gap:  # (measurement) every rank, with the host's side of the step
            waits = np.array(self._host_times) if self._host_times else np.zeros((1, 6))
            self._host_times = []
            late = float((waits[:, 0] < 0.005).mean())
            med = [float(np.median(waits[:, i])) for i in range(6)]
            line += (
                f"; host: waited {med[0]:.3f} ms for the previous target launch "
                f"(no wait on {late:.0%} of steps), {med[1]:.3f} ms for its STOP copy, "
                f"issued {med[2]:.3f} ms after it (p90 {float(np.percentile(waits[:, 2], 90)):.3f}): sampling rows "
                f"{med[3]:.3f}, tables and checks {med[4]:.3f}, launch {med[5]:.3f}"
            )
            if len(self._queued) > 8:
                # How long an issued launch then sat behind the device's queue: the stamps are the device's clock and
                # the issue times the host's, so only their spread over these steps is known -- the least of them is
                # a launch that started as soon as it was issued (the host was the late one).
                q = (np.array(self._queued) - min(self._queued)) * 1e3
                line += (
                    f"; issued launches waited {float(np.median(q)):.3f} ms on the device (p10 "
                    f"{float(np.percentile(q, 10)):.3f}), under 0.010 ms on {float((q < 0.010).mean()):.0%} of steps"
                )
            self._queued = []
            line += f" (rank {self.rank})"
            logger.info("gfx1250 step: %s", line)
        elif line is not None and self.rank == 0:
            logger.info("gfx1250 step: %s", line)
        return ms

    def _bind_prep(self, input_ids, positions, table_rows, state_tables, lookback, state=None) -> tuple:
        """Points the preparation launch at this step's tensors; returns their
        addresses and strides (the key of the step's CUDA graph: a replay
        reads the same addresses). state: vLLM's request states for the state
        preparation launch (`step`), or None."""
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
            None if state is None else tuple(t.data_ptr() for t in state),
        )
        if key == self._prep_bound:
            return key
        from_state: dict = {}
        if state is not None:
            idx, computed, last, drafts, history, seq_lens = state
            if (
                idx.dtype != torch.int64 or computed.dtype != torch.int32 or last.dtype != torch.int64
                or drafts.dtype != torch.int64 or history.dtype != torch.int32 or seq_lens.dtype != torch.int32
                or last.ndim != 2 or last.stride(0) != 1 or drafts.ndim != 2 or drafts.shape[1] != D.DSPARK_W
                or drafts.stride(1) != 1 or history.ndim != 2 or history.stride(1) != 1
                or history.shape[0] * history.stride(0) >= 1 << 31 or drafts.shape[0] * drafts.stride(0) >= 1 << 31
                or not (idx.is_contiguous() and computed.is_contiguous() and seq_lens.is_contiguous())
            ):
                raise MonoUnsupported("the request states' layout (the state preparation launch)")
            from_state = {"idx": idx, "nct": computed, "last": last, "drf": drafts, "atok": history, "seql": seq_lens}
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
        if self._state_prep:  # (the state launch's pointers: zero for a step that does not take it)
            values.update({k: 0 for k in self.K["prep"].STATE_KEYS})
            if state is not None:
                at.update(from_state)
                for k in from_state:
                    del values[k]
                values.update(dstr=from_state["drf"].stride(0), astr=from_state["atok"].stride(0))
        words = [values[k] if k in values else at[k].data_ptr() for k in self._prep_keys]
        self._ptab.copy_(torch.tensor(words, dtype=torch.int64))
        self._prep_bound = key
        return key

    def _prepare(self, rows: int, from_state: bool = False) -> None:
        """The preparation launch of a step of `rows` rows, on the current
        stream (from_state: the one that reads vLLM's request states)."""
        self._launch(
            PREP_STATE if from_state else PREP,
            (self._ptab.data_ptr(), rows, rows // ROWS_PER_REQ, torch.cuda.current_stream()),
        )

    def _round_check(self, rows: int, input_ids, positions, lookback, seq_lens) -> None:
        """One of the first `ROUND_CHECKS` served steps of a runner with a
        state preparation launch: that launch's values against vLLM's.

        vLLM's launches filled the step's positions, input ids, sequence
        lengths and lookback window; they are set aside and overwritten, the
        state launch fills them and the step buffers from the request states,
        and both are compared with vLLM's values and with the step buffers
        the regular preparation launch derives from them. vLLM's values are
        put back either way: this step runs on them. Equal on `ROUND_CHECKS`
        steps: `round_ok`. Any difference: the state launch is not used."""
        req = rows // ROWS_PER_REQ
        S = self.tables.step
        names = [k for k in S if k not in NOT_PREPARED]
        mine = {"positions": positions[:rows], "input ids": input_ids[:rows], "sequence lengths": seq_lens[:req],
                "lookback window": lookback[:req]}
        theirs = {k: v.clone() for k, v in mine.items()}
        for v in mine.values():
            v.fill_(-7)
        self._prepare(rows, from_state=True)
        torch.cuda.synchronize()
        got = {k: v.clone() for k, v in mine.items()} | {k: S[k].clone() for k in names}
        for k, v in mine.items():
            v.copy_(theirs[k])
        self._prepare(rows)
        torch.cuda.synchronize()
        want = theirs | {k: S[k] for k in names}
        bad = [k for k in got if not torch.equal(got[k].view(torch.uint8), want[k].reshape(got[k].shape).view(torch.uint8))]
        if bad:
            self._state_prep = False
            k = bad[0]
            logger.warning(
                "gfx1250 step: the state preparation launch differs from vLLM's values in %s (rank %d; %s: %s against "
                "%s); not used", bad, self.rank, k, got[k].flatten()[:12].tolist(), want[k].flatten()[:12].tolist(),
            )
            return
        self._round_checks += 1
        if self._round_checks >= ROUND_CHECKS:
            self.round_ok = True
            logger.info(
                "gfx1250 step: the state preparation launch matched vLLM's values on %d steps; it fills the served "
                "steps' positions, input ids, sequence lengths and lookback window from now on (rank %d)",
                self._round_checks, self.rank,
            )

    def check_inputs(self, input_ids, positions, table_rows, state_tables, lookback) -> list[str]:
        """Check mode: the step buffers the preparation launch wrote against
        their definition (`inputs.fill_step`, which leaves the buffers filled).
        Returns the names of those that differ."""
        self._bind_prep(input_ids, positions, table_rows, state_tables, lookback)
        S, look = self.tables.step, self.tables.lookup
        names = [k for k in S if k not in NOT_PREPARED]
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
        state: tuple | None = None, state_only: bool = False,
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
            state: vLLM's request states for the state preparation launch
                (the batch's index map, the computed tokens, last sampled
                tokens, draft tokens and token history, and vLLM's sequence
                lengths), or None.
            state_only: vLLM left the step's positions, input ids, sequence
                lengths and lookback window to that launch: refused
                (`MonoUnsupported`) when it cannot run.

        The preparation and target launches read fixed addresses only: the
        second step with the same addresses captures them as a CUDA graph,
        replayed from then on.
        """
        rows = input_ids.numel()
        if rows != len(req_ids) * ROWS_PER_REQ or rows != ROWS_PER_REQ:
            raise MonoUnsupported(f"{rows} rows for {len(req_ids)} requests")
        self.launch_draft()  # a previous step's draft no proposal issued: before this target, in stream order
        # the sampling words: computed while the previous target launch still runs, published after it
        self.sampling.stage(req_ids, temperatures, top_ps, seeds, draft_temperatures=draft_temperatures)
        t_arrive = time.perf_counter() if self._gap else 0.0
        self.verify_ready.synchronize()  # the pinned sampling rows the previous launch read are free
        t_wake = time.perf_counter() if self._gap else 0.0
        self._last_step = (positions, req_ids)
        timed = self._timeline is not None
        if timed:
            torch.cuda.synchronize()
            t_issue = time.perf_counter()
        self.sampling.publish()
        t_fill = time.perf_counter() if self._gap else 0.0
        self.tables.bind_step(window_tables, compressed_tables)
        if not self._state_prep:
            state = None
        from_state = state is not None and self.round_ok
        if state_only and not from_state:
            raise MonoUnsupported("the step's inputs were left to the state preparation launch, which is not in use")
        key = (
            self._bind_prep(input_ids, positions, table_rows, state_tables, lookback, state),
            self.tables._tables_key, from_state,
        )
        # The previous launch's STOP area: its copy queues behind that step's draft launch for GPU room, so this
        # step's host preparation, which needs none of it, runs first.
        self._check_previous()
        if self._gap and tuple(req_ids) != self._first_key:  # (measurement) another request: the last one's first steps
            if len(self._first) > 1 and self.rank == 0:
                logger.info("gfx1250 step: %s", first_steps_line(self._first, self._first_n, self._first_queued * 1e3))
            self._first_key, self._first, self._first_n = tuple(req_ids), [], 0
            # what the regular path left queued on the GPU (the step before a request's first served one: its prefill
            # and the drafts it drew): this step's launches would wait behind it anyway
            t_queued = time.perf_counter()
            torch.cuda.synchronize()
            self._first_queued = time.perf_counter() - t_queued
        vote = self._vote
        if self._rotation == "vote":
            vote.begin(tuple(req_ids))
            if self._lite_owed:  # the previous launch's start stamps, copied with its STOP area
                self._lite_owed = False
                if vote.left > 0:
                    vote.add(self._lite_host.numpy())

        if state is not None and not self.round_ok:
            self._round_check(rows, input_ids, positions, lookback, state[5])
        t_ready = time.perf_counter() if self._gap else 0.0

        def first() -> None:
            self._prepare(rows, from_state)
            self._launch(TARGET, (*self._launch_args(), torch.cuda.current_stream()))

        prep = PREP_STATE if from_state else PREP
        if self._graph is not None and self._graph[0] == key:
            self._graph[1][vote.rot].replay()
        elif self._seen == key and self._fast[prep] is not None and self._fast[TARGET] is not None:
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
        if self._gap:  # (measurement) the host's wait for the previous target launch, then its time to issue this one
            self._t_issued = time.perf_counter()
            self._host_times.append((
                (t_wake - t_arrive) * 1e3, self._stop_wait * 1e3, (self._t_issued - t_wake) * 1e3,
                (t_fill - t_wake) * 1e3, (t_ready - t_fill) * 1e3, (self._t_issued - t_ready) * 1e3,
            ))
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
        """`(tokens [requests, 6] int64, -1 past the emitted ones; emitted
        tokens [requests] int64: the accepted drafts and the bonus token;
        rejected drafts [requests] int64)` of the last target launch, as
        vLLM's `SamplerOutput` holds them.

        One launch: the kernel's output slot (`sample.OUT_SLOT_BYTES`: the
        tokens, then the verdict) widened to int64 into a new tensor, with one
        added to the accepted counts; the three results are views of it. On a
        side stream right behind the target launch, so the caller's wait for
        them overlaps the draft launch. (Each small launch between two target
        launches costs the step ~3-5 us: these were five.)"""
        cur = torch.cuda.current_stream()
        with torch.cuda.stream(self.output_stream):
            self.output_stream.wait_event(self._ev_target)
            wide = None
            if self._out_slot_ok is not False:
                wide = torch.add(self._out_words, self._out_plus)  # int32 + int64 -> a new int64 tensor
                if self._out_slot_ok is None and not self._check_out_slot(wide):
                    wide = None
            if wide is None:  # the launch's own outputs, copied and widened (five launches)
                v0, n = self._out_verdict, D.MAX_REQ * ROWS_PER_REQ
                wide = torch.zeros_like(self._out_plus)
                wide[:n] = self.scratch["outtok"].view(torch.int32)[:n]
                wide[v0:] = self.scratch["verdict"].view(torch.int32)[: 3 * D.MAX_REQ]
                wide += self._out_plus
            self.verify_ready.record()
            # the launch's STOP area and stamps, read at the next step (`_check_previous`)
            self._stop_host.copy_(self._stop, non_blocking=True)
            t0, _, e1 = self._stamps
            self._stamps_host.copy_(self.scratch["tcom"].view(torch.int64)[t0:e1], non_blocking=True)
            if self._rotation == "vote" and self._vote.left > 0:  # only while the request votes
                self._lite_host.copy_(self._lite, non_blocking=True)
                self._lite_owed = True
            if self._layer_stamps and self._steps % LSTAMP_EVERY == 0:  # a sampled step's layer stamps
                self._lstamp_host.copy_(self._lstamp, non_blocking=True)
                self._lstamp_owed = True
            self._stop_ready.record()
            self._owed = True
        wide.record_stream(cur)
        cur.wait_event(self.verify_ready)
        v0 = self._out_verdict
        out = wide[: D.MAX_REQ * ROWS_PER_REQ].view(D.MAX_REQ, ROWS_PER_REQ)[:requests]
        return out, wide[v0 : v0 + requests], wide[v0 + D.MAX_REQ : v0 + D.MAX_REQ + requests]

    def _check_out_slot(self, wide: torch.Tensor) -> bool:
        """Once, at the first served step: whether the output slot
        `verify_outputs` reads holds what the launch wrote to its `outtok` /
        `verdict` scratch (request 0's tokens and verdict). When it does not,
        the outputs are copied from that scratch from then on."""
        v0 = self._out_verdict
        tokens = self.scratch["outtok"].view(torch.int32)[:ROWS_PER_REQ].to(torch.int64)
        verdict = self.scratch["verdict"].view(torch.int32)[: 3 * D.MAX_REQ : D.MAX_REQ].to(torch.int64)
        verdict[0] += 1
        self._out_slot_ok = bool(torch.equal(wide[:ROWS_PER_REQ], tokens) and torch.equal(wide[v0::D.MAX_REQ], verdict))
        if self._out_slot_ok:
            logger.info("gfx1250 step: the output slot holds the launch's outputs (rank %d)", self.rank)
        else:
            logger.warning(
                "gfx1250 step: the output slot differs from the launch's outputs (rank %d): %s %s against %s %s; "
                "copying the outputs instead", self.rank, wide[:ROWS_PER_REQ].tolist(), wide[v0::D.MAX_REQ].tolist(),
                tokens.tolist(), verdict.tolist(),
            )
        return self._out_slot_ok

    def draft_ids(self, requests: int) -> torch.Tensor:
        """The next step's drafts `[requests, 5]` int32 (the kernel's Markov
        block sampling): a view of the scratch the next draft launch
        rewrites, for the caller to copy (its copy widens them: no launch
        here)."""
        ids = self.scratch["mids"].view(torch.int32)[: D.MAX_REQ * D.DSPARK_W]
        return ids.view(D.MAX_REQ, D.DSPARK_W)[:requests]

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
        if self._lstamp_file is not None:
            self._lstamp_file.close()
