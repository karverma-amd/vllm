# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Ported from ROCm/ATOM e136fee24 (pull request 4540): atom/models/deepseek_v41/mono/gfx1250/kernels/device.py
# ruff: noqa
# fmt: off
"""Low-level helpers of the step kernel: raw 64-bit global addresses and LDS byte offsets, scoped loads / stores /
atomics, gfx1250 intrinsics (WMMA, FP8 conversions, clocks), and the bounded polls (wait_count, handoff) with their
timeout counter.

All functions are traced inside a @flyc.kernel body.
"""
from __future__ import annotations

import os as _os
import re as _re
from flydsl.expr import gpu, range_constexpr

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm
from flydsl.compiler.ast_rewriter import ASTRewriter as _ASTR
from flydsl.expr import gpu, rocdl
from flydsl._mlir.dialects import rocdl as _rd
from flydsl.expr.typing import T, as_ir_value
from vllm.models.deepseek_v41.amd.mono.gfx1250.plan import width_plan as WP   # (width plan P3a: the process constants, read once by the plan)

# ---------------------------------------------------------------- types
def i32():
    return ir.IntegerType.get_signless(32)


def i64():
    return ir.IntegerType.get_signless(64)


def vty(n, elem):
    return ir.VectorType.get([n], elem)


def gptr_ty():
    return ir.Type.parse("!llvm.ptr<1>")


def lptr_ty():
    return ir.Type.parse("!llvm.ptr<3>")


def _v(x):
    return as_ir_value(x) if not isinstance(x, ir.Value) else x


# ---------------------------------------------------------------- addresses
def gptr(addr):
    """Global pointer from a 64-bit byte address (fx.Int64)."""
    return llvm.IntToPtrOp(gptr_ty(), _v(fx.Int64(addr))).result


def lds_base():
    """Byte offset of the kernel's dynamic LDS (fx.Int32)."""
    p = fx.get_dyn_shared()
    return fx.Int32(fx.Int64(fx.ptrtoint(p)))


def lptr(off):
    """LDS pointer from a byte offset (fx.Int32)."""
    return llvm.IntToPtrOp(lptr_ty(), _v(fx.Int32(off))).result


# ---------------------------------------------------------------- loads / stores
_ORD = {None: None, "relaxed": llvm.AtomicOrdering.monotonic}


def _wrap(res, kind, n):
    if n == 1:
        return kind(res)
    return fx.Vector(res, (n,), kind)


def gload(addr, kind=fx.Int32, n=1, nt=False, scope=None, align=None):
    """Load n elements of `kind` at global byte address `addr`. scope='agent' -> relaxed device-scope atomic load."""
    ty = kind.ir_type if n == 1 else vty(n, kind.ir_type)
    kw = dict(alignment=align or (kind.width // 8) * n)
    if nt:
        kw["nontemporal"] = True
    if scope == "system":
        kw["ordering"] = llvm.AtomicOrdering.monotonic
    elif scope:
        kw["ordering"] = llvm.AtomicOrdering.monotonic
        kw["syncscope"] = scope
    return _wrap(llvm.LoadOp(ty, gptr(addr), **kw).result, kind, n)


_EB = {"i8": 1, "i16": 2, "i32": 4, "i64": 8, "f16": 2, "bf16": 2, "f32": 4, "f64": 8}


def tbytes(t):
    """Size in bytes of a scalar or vector<N x elem> MLIR type."""
    s = str(t)
    m = _re.fullmatch(r"vector<(\d+)x(\w+)>", s)
    return int(m[1]) * _EB[m[2]] if m else _EB[s]


def gstore(addr, val, nt=False, scope=None, align=None):
    v = _v(val)
    kw = {"alignment": align or tbytes(v.type)}
    if nt:
        kw["nontemporal"] = True
    if scope == "system":   # (v3) relaxed system-scope atomic store (SCOPE_SYS: past every non-coherent cache level)
        kw["ordering"] = llvm.AtomicOrdering.monotonic
    elif scope:
        kw["ordering"] = llvm.AtomicOrdering.monotonic
        kw["syncscope"] = scope
    llvm.StoreOp(v, gptr(addr), **kw)


def lload(off, kind=fx.Int32, n=1, align=None, scope=None):
    """scope='workgroup' -> a relaxed atomic LDS load (re-read in a poll loop, not hoisted)."""
    ty = kind.ir_type if n == 1 else vty(n, kind.ir_type)
    kw = dict(alignment=align or (kind.width // 8) * n)
    if scope:
        kw["ordering"] = llvm.AtomicOrdering.monotonic
        kw["syncscope"] = scope
    return _wrap(llvm.LoadOp(ty, lptr(off), **kw).result, kind, n)


def lstore(off, val, align=None, scope=None):
    v = _v(val)
    kw = {"alignment": align or tbytes(v.type)}
    if scope:
        kw["ordering"] = llvm.AtomicOrdering.monotonic
        kw["syncscope"] = scope
    llvm.StoreOp(v, lptr(off), **kw)


# ---------------------------------------------------------------- atomics / fences / sync
def atomic_add(addr, val, scope="agent"):
    return fx.Int32(llvm.AtomicRMWOp(llvm.AtomicBinOp.add, gptr(addr), _v(fx.Int32(val)),
                                     llvm.AtomicOrdering.monotonic, syncscope=scope, alignment=4).result)


def atomic_add64(addr, val, scope="agent"):
    """(cN midcnt) 64-bit atomic add (the old value returned): the epoch-tagged arrival counters (hi 32: the step epoch + 1, lo 32: the count)."""
    return fx.Int64(llvm.AtomicRMWOp(llvm.AtomicBinOp.add, gptr(addr), _v(fx.Int64(val)),
                                     llvm.AtomicOrdering.monotonic, syncscope=scope, alignment=8).result)


def atomic_umax64(addr, val, scope="agent"):
    """(cN midcnt) 64-bit unsigned atomic max (the old value returned): raises a counter word to (this step's epoch << 32) when it still holds an older epoch (a stale count is wiped by the replacement), no-op once it is current."""
    return fx.Int64(llvm.AtomicRMWOp(llvm.AtomicBinOp.umax, gptr(addr), _v(fx.Int64(val)),
                                     llvm.AtomicOrdering.monotonic, syncscope=scope, alignment=8).result)


def atomic_add64_nr(addr, val, scope="agent"):
    """(band-mid x8cw) atomic_add64 with NO return value: the result is never taken, so the AMDGPU selector emits the no-return form
    (global_atomic_add_u64 without the return bit; a returning atomic near a polled word is v3.17's starvation root cause)."""
    llvm.AtomicRMWOp(llvm.AtomicBinOp.add, gptr(addr), _v(fx.Int64(val)), llvm.AtomicOrdering.monotonic, syncscope=scope, alignment=8)


def atomic_umax64_nr(addr, val, scope="agent"):
    """(band-mid x8cw) atomic_umax64 with NO return value (as atomic_add64_nr)."""
    llvm.AtomicRMWOp(llvm.AtomicBinOp.umax, gptr(addr), _v(fx.Int64(val)), llvm.AtomicOrdering.monotonic, syncscope=scope, alignment=8)


def atomic_fadd(addr, val, scope="agent"):
    llvm.AtomicRMWOp(llvm.AtomicBinOp.fadd, gptr(addr), _v(fx.Float32(val)), llvm.AtomicOrdering.monotonic,
                     syncscope=scope, alignment=4)


def latomic_add_f32(off, val):
    llvm.AtomicRMWOp(llvm.AtomicBinOp.fadd, lptr(off), _v(fx.Float32(val)), llvm.AtomicOrdering.monotonic,
                     syncscope="workgroup", alignment=4)


def latomic_max_u32(off, val):
    llvm.AtomicRMWOp(llvm.AtomicBinOp.umax, lptr(off), _v(fx.Int32(val)), llvm.AtomicOrdering.monotonic,
                     syncscope="workgroup", alignment=4)


def fence_release(scope):
    llvm.fence(llvm.AtomicOrdering.release, syncscope=scope)


def fence_acquire(scope):
    llvm.fence(llvm.AtomicOrdering.acquire, syncscope=scope)


def intrin(res_ty, name, args):
    return llvm.call_intrinsic(res_ty, name, [_v(a) for a in args], [], [])


def s_sleep(n=1):
    rocdl.s_sleep(n)


def acquire_se():
    """Agent acquire on gfx1250 (GFX12.5 model, no MTYPE NC): global_inv scope:SCOPE_SE (drops the WGP$'s clean lines) +
    s_wait_loadcnt 0. One wave a CTA suffices: a work-group's waves run in one WGP and share its WGP$."""
    llvm.inline_asm(None, [], "global_inv scope:SCOPE_SE\ns_wait_loadcnt 0x0", "~{memory}", has_side_effects=True)


def wait_storecnt0():
    llvm.inline_asm(None, [], "s_wait_storecnt 0x0", "", has_side_effects=True)


_BARN = [0]   # (d2b) trace-time count of the CTA / cluster barriers emitted (bar, bar_lds, bar_all, cluster_barrier): a build-time check
             # compares two readings within ONE trace (a delta, never a value carried across traces); traced code never reads it


def bar_count():
    """(d2b, plain python, trace time) the number of barrier calls traced so far (see _BARN)."""
    return _BARN[0]


def cluster_barrier():
    """__builtin_amdgcn_s_cluster_barrier(); in the 16-wave CTA (NB16) the main waves' barrier, then wave 0 signals the
    cluster barrier for the CTA and the main waves wait it (the builtin's -1 barrier would wait the parked helpers)."""
    _BARN[0] += 1
    if not NB16:
        intrin(None, "llvm.amdgcn.s.cluster.barrier", [])
        return
    bar()
    _cbar16(wave_s())


@_ASTR.transform
def _cbar16(wv):
    if wv == 0:
        _rd.s_barrier_signal(-3)
    _rd.s_barrier_wait(-3)


# ---------------------------------------------------------------- the 16-wave CTA (named barriers)
# The step body runs 16 waves a CTA: waves 0..7 its code as before, waves 8..15 (the helpers) parked in named barrier
# HB (s_barrier_wait: no clock polls) until wave 0 wakes them for a stage that splits its work over 16 waves (the routed
# down: dn_row). Every CTA barrier of the main waves is named barrier MB (8 members); a -1 barrier would wait the helpers.
# NB16 is a trace-time flag: set while the step body is traced (its launch is 512 threads); every other kernel that
# shares these helpers keeps gpu.barrier().
NB16 = False
NB_MAIN, NB_HELP = "mono_nb_main", "mono_nb_help"


_NBAR_ASPACE = []


def _nbar_aspace():
    """The address space the installed MLIR's rocdl.s.barrier.init verifier takes for a named barrier: 3 (LDS, FlyDSL
    0.5.3) or 15 (FlyDSL 0.5.5). Probed once by verifying a one-op module, not read off a version string."""
    if not _NBAR_ASPACE:
        found = None
        for asp in (3, 15):
            try:
                with ir.Context() as ctx, ir.Location.unknown():
                    ctx.load_all_available_dialects()
                    ir.Module.parse(
                        'module { llvm.mlir.global internal @nb() {addr_space = %d : i32} : '
                        '!llvm.target<"amdgcn.named.barrier", 0> '
                        'llvm.func @f() { %%p = llvm.mlir.addressof @nb : !llvm.ptr<%d> '
                        'rocdl.s.barrier.init %%p member_cnt = 1 : !llvm.ptr<%d> llvm.return } }' % (asp, asp, asp)
                    )
                found = asp
                break
            except Exception:  # noqa: BLE001 - the verifier rejecting this address space
                continue
        if found is None:
            raise RuntimeError("no address space accepted by rocdl.s.barrier.init for a named barrier (tried 3, 15)")
        _NBAR_ASPACE.append(found)
    return _NBAR_ASPACE[0]


def _nbar(name):
    """The named barrier `name` (an LDS global of type target("amdgcn.named.barrier", 0) in the gpu.module, created once;
    the compiler counts it in the kernel descriptor) -> its pointer."""
    asp = _nbar_aspace()
    from flydsl._mlir.dialects import llvm as _ll
    op = ir.InsertionPoint.current.block.owner
    while op is not None and op.name not in ("gpu.module", "builtin.module"):
        op = op.parent
    body = op.regions[0].blocks[0]
    if not any(o.name == "llvm.mlir.global" and ir.StringAttr(o.attributes["sym_name"]).value == name
               for o in body.operations):
        ty = ir.Type.parse('!llvm.target<"amdgcn.named.barrier", 0>')
        with ir.InsertionPoint.at_block_begin(body):
            g = _ll.GlobalOp(ty, name, ir.Attribute.parse("#llvm.linkage<internal>"), addr_space=asp)
            blk = g.initializer.blocks.append()
            with ir.InsertionPoint(blk):
                _ll.ReturnOp(arg=_ll.mlir_poison(ty))
    return _ll.mlir_addressof(ir.Type.parse("!llvm.ptr<%d>" % asp), name)


def wave_s():
    """The wave's index (scalar: readfirstlane)."""
    return fx.Int32(_rd.readfirstlane(i32(), _v(fx.Int32(fx.thread_idx.x) // 32)))


def bar():
    """The main waves' CTA barrier: gpu.barrier(); in the 16-wave CTA named barrier MB (its fences as gpu.barrier's)."""
    _BARN[0] += 1
    if not NB16:
        gpu.barrier()
        return
    fence_release("workgroup")
    _rd.s_barrier_signal_var(_nbar(NB_MAIN), 0)
    _rd.s_barrier_wait(1)
    fence_acquire("workgroup")


def bar_lds():
    """(nsw) The main waves' CTA barrier ordering LDS only: s_wait_dscnt 0 (waits for LDS / dscnt only, not for stores:
    global stores may still be in flight), then the named barrier, then a compiler-only memory clobber (no fence
    instruction, no workgroup acquire). Only where no global store of this CTA is read by its other waves past it."""
    _BARN[0] += 1
    llvm.inline_asm(None, [], "s_wait_dscnt 0x0", "~{memory}", has_side_effects=True)
    if not NB16:
        _rd.s_barrier_signal(-1)
        _rd.s_barrier_wait(-1)
    else:
        _rd.s_barrier_signal_var(_nbar(NB_MAIN), 0)
        _rd.s_barrier_wait(1)
    # (no workgroup acquire fence: the memory legalizer emits s_wait_storecnt_dscnt 0 for it; a compiler-only barrier
    # keeps the LDS reads below it -- LDS is coherent in the work-group)
    llvm.inline_asm(None, [], "", "~{memory}", has_side_effects=True)


BARST_OFF = 65536 + 40 * 256 * 32   # (cN barstamp, DIAGNOSTIC) bytes past outh + 8 MB (after awsplit's area): [CTA 256][wave 16][slot 4] int32
BARST_BYTES = 256 * 16 * 4 * 4      # slots: 0 bar_all entered, 1 bar_all left (the caller's tag), 2 nb_park entered, 3 nb_park left (the token; bit 30: ran out)


def _barst_on():
    fc = _fail()
    return fc is not None and len(fc) > 6 and fc[6] and WIDE_STEP


@_ASTR.transform
def bar_stamp(slot, val):
    """(cN barstamp, DIAGNOSTIC build parameter, never in a delivery build) lane 0 of the calling wave stores val at outh + 8 MB + BARST_OFF +
    ((CTA * 16 + wave) * 4 + slot) * 4 (system scope: the host's watchdog report reads it beside a stuck kernel)."""
    if fx.const_expr(_barst_on()):
        tc = getattr(_TMO, "c", None)
        if fx.const_expr(tc is not None):
            if (fx.Int32(fx.thread_idx.x) % 32) == 0:
                gstore(tc[0]() + fx.Int64(BARST_OFF) + fx.Int64(4) * (fx.Int64(fx.block_idx.x) * fx.Int64(64) + fx.Int64(wave_s()) * fx.Int64(4) + fx.Int64(slot)),
                       fx.Int32(val), scope="system")


def bar_all(tag=None):
    """(16-wave CTA) a barrier of all 16 waves (-1: the main waves joined to MB, the helpers to HB, both count). tag (optional): the
    barstamp diagnostic's value (the caller's epoch / layer word) stamped by every wave before and after (no code unless barstamp)."""
    _BARN[0] += 1
    if fx.const_expr(tag is not None):
        bar_stamp(0, tag)
    fence_release("workgroup")
    _rd.s_barrier_signal(-1)
    _rd.s_barrier_wait(-1)
    fence_acquire("workgroup")
    if fx.const_expr(tag is not None):
        bar_stamp(1, tag)


_HW = None   # the body's helper-word LDS offset (set by nb_enter at trace time): +12 is wave 0's progress word


def set_hw(h):
    global _HW
    _HW = h


# (DIAG) the per-step failure diagnostics -- wave 0's progress word (LDS + a per-CTA SYS store into pinned memory), the UG's per-CTA / per-entry words and union fingerprints, the mid_ll
# producer records -- cost real time every step (SYS stores to host memory, wide steps: TR12 3.1 -> 12.8 ms with them on). Off by default; YF_V41_DIAG=1 turns them on for a
# diagnosis run (a process constant read at import; the FlyDSL cache key follows from the traced code). The cold-path failure code (poll_fail, its site / expiry words, the STOP
# broadcast) is not behind it.
DIAG = WP.PROC.v41_diag   # (width plan: YF_V41_DIAG, read once by the plan at import)


@_ASTR.transform
def mark(stage, tag=None):
    """Wave 0 lane 0 writes the CTA's progress word (hwoff + 12): the last global wait wave 0 entered (100 + site) or passed (200 + site); read by poll_fail's failure record. Wide steps only."""
    if fx.const_expr(DIAG and WIDE_STEP and _HW is not None):
        if (wave_s() == 0) & ((fx.Int32(fx.thread_idx.x) % 32) == 0):
            lstore(lds_base() + _HW + 12, fx.Int32(stage), scope="workgroup")
            tc = getattr(_TMO, "c", None)
            if fx.const_expr(tc is not None):   # and the same word in a per-CTA global array (outh + 8 MB + 4352 + 4 CTA): the host reads where EVERY CTA's wave 0 last was, failing or not
                gstore(tc[0]() + fx.Int64(4352) + fx.Int64(4) * fx.Int64(fx.block_idx.x), fx.Int32(stage), scope="system")
                if fx.const_expr(tag is not None):   # + the wait's tag (epoch32: step epoch, layer, site) at + 5376 + 4 CTA: which LAYER of which step the CTA is at
                    gstore(tc[0]() + fx.Int64(5376) + fx.Int64(4) * fx.Int64(fx.block_idx.x), tag, scope="system")


@_ASTR.transform
def diag_word(off, val):
    """Wide steps: wave 0 lane 0 stores `val` at outh + 8 MB + off + 4 CTA (the host reads it with the failure records; off 6400: the UG's (nr | u0 << 9 | groups << 20), 7424: (first group's expert | its pick count << 9))."""
    if fx.const_expr(DIAG and WIDE_STEP and _HW is not None):
        if (wave_s() == 0) & ((fx.Int32(fx.thread_idx.x) % 32) == 0):
            tc = getattr(_TMO, "c", None)
            if fx.const_expr(tc is not None):
                gstore(tc[0]() + fx.Int64(off) + fx.Int64(4) * fx.Int64(fx.block_idx.x), val, scope="system")


@_ASTR.transform
def diag_entry(ui, val):
    """Wide steps: lane 0 of the calling wave stores `val` (expert | picks << 9) at outh + 8 MB + 8448 + 4 ui: the pick count the UG producer of union entry ui used (the host compares it with the slot a down consumer waited for)."""
    if fx.const_expr(DIAG and WIDE_STEP and _HW is not None):
        tc = getattr(_TMO, "c", None)
        if fx.const_expr(tc is not None):
            if ((fx.Int32(fx.thread_idx.x) % 32) == 0) & (ui < fx.Int32(800)):
                gstore(tc[0]() + fx.Int64(8448) + fx.Int64(4) * fx.Int64(ui), val, scope="system")


@_ASTR.transform
def nb_enter(hwoff, stopa=None):
    """(16-wave CTA, the body's first statement) wave 0 sets up MB (8 members) and HB (the 8 helpers + wave 0's wake
    signal), and zeroes the helpers' wake word (LDS byte hwoff past the dynamic LDS base: nb_park / nb_wake), a -1
    barrier, then each wave joins its own. Returns the wave index (scalar).
    stopa (sgpr-budget SGB_COLD; a thunk giving this rank's STOP word address): wave 0 stores it into the stop_addr_stash word
    (hwoff + STOPA_OFF) BEFORE the -1 barrier, so every wave's cold path that reads the stash is ordered after the store."""
    set_hw(hwoff)   # (the progress word / failure record know where this body's helper words are)
    wv = wave_s()
    if wv == 0:
        _rd.s_barrier_init(_nbar(NB_MAIN), 8)
        _rd.s_barrier_init(_nbar(NB_HELP), 9)
        lstore(lds_base() + hwoff, fx.Int32(0), scope="workgroup")
        lstore(lds_base() + hwoff + 4, fx.Int32(0), scope="workgroup")   # (kvh) the helpers' kv drain counter
        if fx.const_expr(PFDEFER and WIDE_STEP):   # (band-narrow pfdefer) no parked failure
            lstore(lds_base() + hwoff + PFW_OFF, fx.Int32(0), scope="workgroup")
        if fx.const_expr(stopa is not None and PFDEFER and WIDE_STEP):   # (sgpr-budget SGB_COLD) the STOP address stash, before the barrier
            lstore(lds_base() + hwoff + STOPA_OFF, fx.Int64(stopa()), scope="workgroup")
    bar_all()
    if wv < 8:
        _rd.s_barrier_join(_nbar(NB_MAIN))
        _rd.s_barrier_join(_nbar(NB_MAIN))   # (cN H5) twice: gfx12.5's s_barrier_join may complete spuriously (LLVM from 11-25 emits it twice; the FlyDSL image's LLVM, 941a04e69 of 08-09, does not)
    else:
        _rd.s_barrier_join(_nbar(NB_HELP))
        _rd.s_barrier_join(_nbar(NB_HELP))
    return wv


def park_iters():   # (plain python, trace time: WIDE_STEP is the width's)
    return POLL_ITERS + POLL_ITERS // 5 if WIDE_STEP else POLL_ITERS


@_ASTR.transform
def nb_park(hwoff, tok):
    """(a helper wave) wait until wave 0's wake word (LDS hwoff) reaches this layer's token tok (nb_wake): an LDS poll,
    bounded (POLL_TICKS), not named barrier HB -- a wave waiting in a named barrier lost its arrival across a whole-GPU
    freeze (CT11_STEPRUN §13: the helpers never left HB, the step never ended); LDS and wave state survive it."""
    if fx.const_expr(_barst_on()):   # (cN barstamp, diagnostic)
        bar_stamp(2, fx.Int32(tok))
    rn = I64(0)
    PARK_ITERS = park_iters()   # (wide steps: the park outlives wave 0's own bounded waits (BACKOFF_POLL_ITERS ~22 s vs POLL_ITERS ~20 s), so the first expiry names the wait wave 0 is stuck in, not the helpers that merely parked early; ~24 s < the host's 30 s)
    while (lload(lds_base() + hwoff, fx.Int32, scope="workgroup") < tok) & (rn < I64(PARK_ITERS)):   # (iteration count, no clock in a helper wave's loop)
        s_sleep(1)
        rn = rn + I64(1)
    if fx.const_expr(WIDE_STEP):   # (the failure record's extra value: the awaited token and the wake word the park saw)
        poll_fail(rn >= I64(PARK_ITERS), SITE_NB_PARK, (fx.Int32(tok) << 16) | (lload(lds_base() + hwoff, fx.Int32, scope="workgroup") & fx.Int32(0xFFFF)))
    else:
        poll_fail(rn >= I64(PARK_ITERS), SITE_NB_PARK)   # (a park that ran out is a failed step, not a released helper)
    if fx.const_expr(_barst_on()):   # (cN barstamp, diagnostic) bit 30: the park ran out and fell through
        bar_stamp(3, fx.Int32(tok) | (rn >= I64(PARK_ITERS)).select(fx.Int32(1 << 30), fx.Int32(0)))
    fence_acquire("workgroup")


def nb_wake(hwoff, tok):
    """(wave 0) release the parked helpers: the layer's token into the wake word (LDS it wrote before is visible to them)."""
    fence_release("workgroup")
    lstore(lds_base() + hwoff, tok, scope="workgroup")


def clock():
    """__builtin_readsteadycounter() (100 MHz)."""
    return fx.Int64(intrin(i64(), "llvm.readsteadycounter", []))


# (rot, ROCm/ATOM #4542 c7217c23f) runtime cluster rotation of the role index: ROT[0] = the kernel's rot argument (set at the start of
# the traced body of a rotating build), None = identity (the hardware index, the code of a build without rotation)
ROT = [None]


def rot_bid():
    """The CTA's role index: the hardware index with its cluster (of 16) shifted by ROT[0], modulo the 16 clusters. Whole clusters
    move, so a role keeps its cluster mates and its rank in the cluster."""
    x = fx.Int32(fx.block_idx.x)
    r = ROT[0]
    if r is None:
        return fx.block_idx.x
    return ((((x >> 4) + r) & fx.Int32(15)) * fx.Int32(16)) + (x & fx.Int32(15))


@_ASTR.transform
def lite_put(addr):
    """(kt-lite) thread 0 of the CTA stores the low 32 bits of the 100 MHz steady counter at addr."""
    if fx.thread_idx.x == 0:
        gstore(addr, fx.Int32(clock()))


def prefetch(addr):
    """__builtin_amdgcn_global_prefetch(p, 0)."""
    intrin(None, "llvm.amdgcn.global.prefetch", [gptr(addr), fx.Int32(0)])


def getpc():
    return fx.Int64(llvm.inline_asm(i64(), [], "s_getpc_b64 $0", "=s", has_side_effects=True))


@_ASTR.transform
def code_prefetch(t, b, endp, kb):
    """Warm L2 with this kernel's code from here up to the end PC its previous run recorded at endp (code_end; 0 on the
    first run: nothing), at most `kb` KB: one global_prefetch of a 128-byte line a thread, CTA-major. A launch's first
    pass over its layer loop otherwise fetches the code from HBM (the step's weight stream evicts it); an unbounded
    prefetch past the code object faults."""
    pc = getpc()
    end = gload(endp, fx.Int64)
    nl = fx.min(fx.max((end - pc) // 128, fx.Int64(0)), fx.Int64(kb * 8))
    i = fx.Int64(b) * 256 + fx.Int64(t)
    if i < nl:
        prefetch(pc + i * 128)


@_ASTR.transform
def code_prefetch_all(t, endp, kb):
    """Every CTA warms L2 with this kernel's code from here for `kb` KB (one 128-byte global_prefetch a line, the CTA's
    threads striding over all of it), up to the end PC the previous run recorded at endp (code_end): code is fetched
    through the L2 of the XCD a CU sits on, and every CTA covering the whole range warms every XCD whatever the CTA
    placement (a CTA-split range, as code_prefetch, leaves each XCD a part). Bounded twice: by the recorded end (inside
    .text; 0 on the first run: nothing) and by `kb` (the build's layout keeps here + kb inside .text). An implausible end
    (not 0 < end - here < 512 KB) prefetches nothing."""
    pc = getpc()
    end = gload(endp, fx.Int64)
    ok = (end > pc) & (end - pc < fx.Int64(512 * 1024))
    nl = ok.select(fx.min((end - pc) // 128, fx.Int64(kb * 8)), fx.Int64(0))
    for j in range_constexpr((kb * 8 + 255) // 256):
        i = fx.Int64(t) + fx.Int64(j * 256)
        if i < nl:
            prefetch(pc + i * 128)


@_ASTR.transform
def code_prefetch_near(t, b, endp, kb, off=0, one_in=1, pc=None):
    """Warm L2 with the code a stage is about to run, just before it (the entry's code_prefetch_all no longer holds by
    the middle of a layer: the weight stream evicts it): from here + off (bytes, a compile-time constant) for `kb` KB,
    one 128-byte global_prefetch a line, the CTA's threads striding over it; one_in > 1: only CTAs b % one_in == 0
    issue it (a cluster's L2 is shared). Bounded as code_prefetch_all: by the end PC the previous run recorded at endp
    (code_end; nothing on the first run) and nothing on an implausible end (not 0 < end - here < 512 KB). pc: "here"
    taken by the caller (getpc on its hot path) when this call sits in a cold block."""
    if fx.const_expr(pc is None):
        pc = getpc()
    end = gload(endp, fx.Int64)
    ok = (end > pc + fx.Int64(off)) & (end - pc < fx.Int64(512 * 1024))
    nl = ok.select(fx.min((end - pc - fx.Int64(off)) // 128, fx.Int64(kb * 8)), fx.Int64(0))
    if fx.const_expr(one_in > 1):
        nl = ((b % one_in) == 0).select(nl, fx.Int64(0))
    for j in range_constexpr((kb * 8 + 255) // 256):
        i = fx.Int64(t) + fx.Int64(j * 256)
        if i < nl:
            prefetch(pc + fx.Int64(off) + i * 128)


@_ASTR.transform
def code_prefetch_from(t, recp, endp, kb):
    """Warm L2 with the code from the PC a stage recorded at recp (its entry, written by its first run) for kb KB, one
    128-byte global_prefetch a line, the CTA's threads striding over it; bounded by the recorded end (endp): nothing
    before both are recorded or on an implausible range."""
    st = gload(recp, fx.Int64)
    end = gload(endp, fx.Int64)
    ok = (st > fx.Int64(0)) & (end > st) & (end - st < fx.Int64(512 * 1024))
    nl = ok.select(fx.min((end - st) // 128, fx.Int64(kb * 8)), fx.Int64(0))
    for j in range_constexpr((kb * 8 + 255) // 256):
        i = fx.Int64(t) + fx.Int64(j * 256)
        if i < nl:
            prefetch(st + i * 128)


@_ASTR.transform
def code_end(t, b, endp):
    """Record this kernel's PC near its end for the next run's code_prefetch."""
    if (b == 0) & (t == 0):
        gstore(endp, getpc())


def async_to_lds_b128(gaddr, loff, cpol=0):
    """__builtin_amdgcn_global_load_async_to_lds_b128(g, l, 0, cpol)."""
    intrin(None, "llvm.amdgcn.global.load.async.to.lds.b128", [gptr(gaddr), lptr(loff), fx.Int32(0), fx.Int32(cpol)])


def wait_asynccnt0():
    rocdl.s_wait_asynccnt(0)


def opaque_v(x):
    """asm volatile("" : "+v"(x)) on an i32."""
    return fx.Int32(llvm.inline_asm(i32(), [_v(fx.Int32(x))], "", "=v,0", has_side_effects=True))


def opaque_v8(x):
    """asm volatile("" : "+v"(x)) on a vector<8xf32> WMMA accumulator: the WMMAs that produced it stay before this point.
    (A WMMA has no side effects: in a fully unrolled K loop folded into one basic block the DAG scheduler sinks every WMMA to
    the accumulator's final use and keeps all the A / B fragments live until there -- the TR >= 65 entry kv spilled 16 KB a
    lane; neither s_wait_dscnt "~{memory}" nor sched_barrier orders a pure computation.)"""
    return fx.Vector(llvm.inline_asm(vty(8, T.f32), [_v(x)], "", "=v,0", has_side_effects=True), (8,), fx.Float32)


def opaque_s(x):
    """asm volatile("" : "+s"(x)) on an i32."""
    return fx.Int32(llvm.inline_asm(i32(), [_v(fx.Int32(x))], "", "=s,0", has_side_effects=True))


def opaque_s64(x):
    """(sgpr-budget) asm volatile("" : "+s"(x)) on an i64: a value the compiler can neither CSE with another use nor hoist above this
    point -- an address built from it (fp + C) is formed at the use (folded into the s_load immediate), not held live from an earlier one."""
    return fx.Int64(llvm.inline_asm(i64(), [_v(fx.Int64(x))], "", "=s,0", has_side_effects=True))


# (sgpr-budget) the body's SGPR-budget measures, a bit set (width plan build parameter ``sgb``; set by step.body at the START of its trace and
# cleared at its end, as NB16: never set at build time). Wide steps only (TR <= 8: the c1 / TP8 ELF unchanged).
SGB_COLD = 1   # the failure / STOP cold paths take nothing long-lived: the STOP address from LDS (stashed once), the failure generation from an
               # opaque epoch at the use, the CTA's record offset from an opaque block id at the use
SGB_ONCE = 2   # the step's one-time pointers (tpep, cyc, mchist, the receive bases the tail takes) re-loaded at their second use (opaque fp),
               # not one value held from the entry to the tail
SGB_LTAB = 4   # a layer-table load = one opaque row base (fp + 8 (NT + Ly NK)) + the key's immediate offset: no per-key base (fp + 8 (NT + idx)) hoisted out of the layer loop
SGB_ATAB = 8   # attention / step table loads from an opaque fp: fp + 8 i folded into the s_load immediate at each use, no hoisted fp + C
SGB = 0


def sgb(bit):
    """(plain python, trace time) whether SGPR-budget measure ``bit`` is on in the body being traced."""
    return bool(SGB & bit)


# ---------------------------------------------------------------- matrix
def wmma_mx(a, sa, b, sb, c):
    """__builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(0, a, 0, b, 0, c, 0, 0, sa, 0, 0, sb, false, false):
    a, b vector<16xi32> (fp8 e4m3), c vector<8xf32>, sa/sb i32 E8M0 x4."""
    r = rocdl.wmma_scale_f32_16x16x128_f8f6f4(vty(8, T.f32), _v(a), _v(b), _v(c), _v(fx.Int32(sa)), _v(fx.Int32(sb)),
                                              fmtA=0, fmtB=0)
    return fx.Vector(r, (8,), fx.Float32)


def wmma_f4f4(a, sa, b, sb, c):
    """__builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(4, a, 4, b, 0, c, 0, 0, sa, 0, 0, sb): A and B FP4 E2M1
    (8 dwords used of 16), sa / sb i32 E8M0 x4 (one code a 32-wide K block)."""
    r = rocdl.wmma_scale_f32_16x16x128_f8f6f4(vty(8, T.f32), _v(a), _v(b), _v(c), _v(fx.Int32(sa)), _v(fx.Int32(sb)),
                                              fmtA=4, fmtB=4)
    return fx.Vector(r, (8,), fx.Float32)


# ---- MXFP4 (the FP4 index plane / query: aiter _mxfp4_ceil_scale_from_amax + _mxfp4_pack_bits, bit for bit)
FP4_MIN_AMAX = 6.0 * 2.0 ** -126


def mxfp4_code(amax):
    """E8M0 code of a 32-wide group: ceil_pow2(max(amax, 6 * 2^-126) * f32(1 / 6))."""
    r = (fx.max(amax, fx.Float32(FP4_MIN_AMAX)) * fx.Float32(1.0 / 6.0)).bitcast(fx.Int32)
    return (r + fx.Int32(0x7FFFFF)) >> 23


def mxfp4_mul(code):
    """2^(127 - code) (exact): the value a group is multiplied by before E2M1."""
    return ((fx.Int32(254) - code) << 23).bitcast(fx.Float32)


def e2m1(x):
    """E2M1 nibble of x (RNE, saturating at 6), the sign bit always x's (-0 and negatives rounded to 0 give 0x8)."""
    ax = abs(x)
    one, zero = fx.Int32(1), fx.Int32(0)
    n = ((ax > fx.Float32(0.25)).select(one, zero) + (ax >= fx.Float32(0.75)).select(one, zero)
         + (ax > fx.Float32(1.25)).select(one, zero) + (ax >= fx.Float32(1.75)).select(one, zero)
         + (ax > fx.Float32(2.5)).select(one, zero) + (ax >= fx.Float32(3.5)).select(one, zero)
         + (ax > fx.Float32(5.0)).select(one, zero))
    return n | (((x.bitcast(fx.Int32) >> 31) & fx.Int32(1)) << 3)


# ---- FP4 KV (the main pool's compressed rows: fused_compress "planar_fp4" = quantization.fp4_groups(E4M3_SCALE=True),
# read by packed_rows._read_plane): E2M1 values, an E4M3 scale a 16 dims
FP4_KV_MIN_AMAX = 6.0 * 2.0 ** -9   # the scale's floor: 2^-9, E4M3's smallest subnormal


def e4m3_f32(byte):
    """An E4M3 byte (the low 8 bits of an i32) -> its exact f32."""
    return fp8x2_to_f32(fx.Int32(byte) & fx.Int32(255), False)[0]


def fp4kv_scale(amax):
    """(E4M3 byte, its f32) of a 16-dim group's scale: e4m3(max(amax, 6 * 2^-9) * f32(1 / 6)), RNE (the cvt), clamped
    to 448 first (an amax past 2688 saturates)."""
    v = fx.min(fx.max(amax, fx.Float32(FP4_KV_MIN_AMAX)) * fx.Float32(1.0 / 6.0), fx.Float32(448.0))
    byte = cvt_pk_fp8(v) & fx.Int32(255)
    return byte, e4m3_f32(byte)



def e8m0_f32(code):
    """An E8M0 code -> 2^(code - 127) as packed_rows._e8m0 reads it (0: 2^-127, 255: NaN)."""
    c = fx.Int32(code)
    bits = (c == fx.Int32(0)).select(fx.Int32(0x00400000), (c == fx.Int32(255)).select(fx.Int32(0x7FC00000), c << 23))
    return bits.bitcast(fx.Float32)


def fp4x8_f32(word):
    """8 E2M1 nibbles of an i32 (nibble k = element k) -> 8 exact f32: v_cvt_scale_pk8_f32_fp4 unscaled (the E8M0 2^0 in
    every byte of the scale word: lanes 16..31 read another byte than lanes 0..15)."""
    r = rocdl.cvt_scale_pk8_f32_fp4(vty(8, T.f32), _v(fx.Int32(word)), _v(fx.Int32(0x7F7F7F7F)), 0)
    return fx.Vector(r, (8,), fx.Float32)


def fp8x8_f32(words):
    """8 E4M3 bytes (2 i32, byte k = element k) -> 8 exact f32: v_cvt_scale_pk8_f32_fp8 unscaled."""
    r = rocdl.cvt_scale_pk8_f32_fp8(vty(8, T.f32), _v(fx.Vector.from_elements(list(words), fx.Int32)),
                                    _v(fx.Int32(0x7F7F7F7F)), 0)
    return fx.Vector(r, (8,), fx.Float32)


def fp4_lane4(v, mul):
    """4 values (a lane's 4 adjacent dims, already scaled-ready) -> 16 bits: byte 0 = dims 0 (low) / 1, byte 1 = 2 / 3."""
    nb = [e2m1(v[j] * mul) for j in range(4)]
    return nb[0] | (nb[1] << 4) | (nb[2] << 8) | (nb[3] << 12)


def wmma_bf16(a, b, c):
    """__builtin_amdgcn_wmma_f32_16x16x32_bf16(false, a, false, b, 0, c, false, false): a, b vector<16xbf16>."""
    r = rocdl.wmma_f32_16x16x32_bf16_(vty(8, T.f32), _v(a), _v(b), _v(c))
    return fx.Vector(r, (8,), fx.Float32)


def ds_load_tr16(loff):
    """__builtin_amdgcn_ds_load_tr16_b128_v8bf16(lds ptr) -> vector<8xbf16>."""
    r = intrin(vty(8, T.bf16), "llvm.amdgcn.ds.load.tr16.b128.v8bf16", [lptr(loff)])
    return fx.Vector(r, (8,), fx.BFloat16)


def cvt_pk_fp8(a, b=0.0):
    """__builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false) & 0xff -> e4m3 byte in an i32."""
    r = rocdl.cvt_pk_fp8_f32(i32(), _v(fx.Float32(a)), _v(fx.Float32(b)), _v(fx.Int32(0)), False)
    return fx.Int32(r)


def stx_dev(addr, val):
    """Exchange store at device scope (scope:SCOPE_DEV): relaxed agent-scope atomic stores of <= 8 bytes each, so a
    fence-free handoff (every wave s_wait_storecnt 0 + relaxed counter) publishes them (HDEV)."""
    nb = tbytes(_v(val).type)
    if nb == 16:
        v = val.bitcast(fx.Int64)
        gstore(addr, v[0], scope="agent", align=8)
        gstore(addr + fx.Int64(8), v[1], scope="agent", align=8)
    elif nb == 8 and isinstance(val, fx.Vector):
        gstore(addr, val.bitcast(fx.Int64)[0], scope="agent", align=8)
    elif nb == 2 and not isinstance(val, fx.Vector):
        gstore(addr, val.bitcast(fx.Int16), scope="agent", align=2)
    else:
        gstore(addr, val, scope="agent", align=nb)


def sload64(addr):
    """i64 load through the constant address space (addrspace 4) at a wave-uniform address -> s_load_b64 (scalar cache;
    for read-only tables such as pointer tables)."""
    p = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<4>"), _v(fx.Int64(addr))).result
    return fx.Int64(llvm.LoadOp(fx.Int64.ir_type, p, alignment=8).result)


def llvm_wait_loads():
    """s_wait_loadcnt 0 (diagnostic)."""
    llvm.inline_asm(None, [], "s_wait_loadcnt 0x0", "", has_side_effects=True)


def cvt_pk_fp8_w(old, a, b, hi):
    """__builtin_amdgcn_cvt_pk_fp8_f32(a, b, old, hi): e4m3(a), e4m3(b) into the low (hi=False) / high 16 bits of old."""
    r = rocdl.cvt_pk_fp8_f32(i32(), _v(fx.Float32(a)), _v(fx.Float32(b)), _v(fx.Int32(old)), hi)
    return fx.Int32(r)


def vbitcast_i32x4(v):
    """8 x bf16 (16 bytes) -> 4 x i32 vector (llvm.bitcast)."""
    return _wrap(llvm.BitcastOp(vty(4, i32()), _v(v)).result, fx.Int32, 4)


def latomic_add_i32(off, val):
    llvm.AtomicRMWOp(llvm.AtomicBinOp.add, lptr(off), _v(fx.Int32(val)), llvm.AtomicOrdering.monotonic,
                     syncscope="workgroup", alignment=4)


def latomic_add_i32_rtn(off, val):
    """LDS atomic add (workgroup scope), returning the old value."""
    return fx.Int32(llvm.AtomicRMWOp(llvm.AtomicBinOp.add, lptr(off), _v(fx.Int32(val)), llvm.AtomicOrdering.monotonic,
                                     syncscope="workgroup", alignment=4).result)


def lane_gather(v, src_lane):
    """Lane src_lane's value of v (ds_bpermute)."""
    return fx.Int32(rocdl.ds_bpermute(T.i32, _v(fx.Int32(src_lane) * 4), _v(fx.Int32(v))))


def fresh(v):
    """v (per-lane Int32) through an opaque move: computed at its use, not hoisted / CSE'd across stages."""
    return fx.Int32(llvm.inline_asm(i32(), [_v(fx.Int32(v))], "v_mov_b32 $0, $1", "=v,v", has_side_effects=True))


def fp8x2_to_f32(word, hi, signed_zero=False):
    """e4m3 bytes 0,1 (hi=False) or 2,3 (hi=True) of an i32 -> two exact f32 (integer decode: the packed cvt's
    encoding is rejected on gfx1250). signed_zero: 0x80 -> -0 (the cast's value; else +0)."""
    w = fx.Int32(word)
    out = []
    for k in (2, 3) if hi else (0, 1):
        b = (w >> (8 * k)) & 255
        e = (b >> 3) & 15
        m = b & 7
        sg = (b & 128) << 24
        normal = (sg | ((e + 120) << 23) | (m << 20)).bitcast(fx.Float32)
        sub = (m.to(fx.Float32) * fx.Float32(2.0 ** -9))
        if signed_zero:   # (the magnitude's bits with the sign bit: exact, -0 kept)
            sub = (sub.bitcast(fx.Int32) | sg).bitcast(fx.Float32)
        else:
            sub = ((b & 128) != 0).select(fx.Float32(0.0) - sub, sub)
        out.append((e == 0).select(sub, normal))
    return out[0], out[1]


def unlikely(b):
    """llvm.expect(b, false): block placement moves the guarded code out of the hot path (I-cache)."""
    i1 = ir.IntegerType.get_signless(1)
    f = arith.ConstantOp(i1, ir.IntegerAttr.get(i1, 0)).result
    return fx.Boolean(llvm.call_intrinsic(i1, "llvm.expect.i1", [_v(b), f], [], []))


def likely(b):
    """llvm.expect(b, true): the guarded code stays on the fall-through path."""
    i1 = ir.IntegerType.get_signless(1)
    t = arith.ConstantOp(i1, ir.IntegerAttr.get(i1, 1)).result
    return fx.Boolean(llvm.call_intrinsic(i1, "llvm.expect.i1", [_v(b), t], [], []))


# Every bounded poll (cross-rank tag waits, device handoffs) gives up after POLL_TICKS clock ticks (20 s: the first
# launch's rank skew, module load, must not hit it) and the kernel goes on with whatever it read. The failure closure:
# the cross-rank polls (TP1 / TP2 receives, the sampling / Markov exchanges; fail_ctx) also end on the step's STOP word,
# and one that times out writes STOP on every rank, so a lost peer message costs one timeout, not one a poll; the
# in-rank waits keep their single loop (their code size is the step's cost: a STOP check in every one of them cost
# 50-150 us a step) and a timed-out one shows in its launch's GPU time (>= POLL_TICKS). The host fails the run on
# either before the step's outputs are handed out (runner.launch).
POLL_TICKS = 2000000000   # (v2 study) 20 s: the first launch's rank skew (module load) must not time out a poll (a timeout desyncs the TP receive halves for every later step)
# (cN rxtag) also the bound of the per-word tag waits after a hint flag (recv_owner, poll_unit, poll_units): a word may land
# milliseconds after its flag (rank-level 2-5 ms stalls under HBM load: TP8_PEERMEM_1207 s6/7, push-flag-perf litmus). Keep
# it >> 5 ms -- never shorten it for faster failure reports (use the diagnostics); see cN_poll_site_registry_design_1207.md
# The plain polls (no STOP / diagnostic site) bound their loop by an iteration count, not a clock read: a GET_REALTIME
# message each loop head (and one at each wait's start, queued behind the loads in flight) was a large share of the
# waits' kmcnt stalls (ATT, 12-04). ~0.14 us an iteration => 150e6 ~ 20 s; the back-off loops (>= 15 us a round past
# BACKOFF_ROUNDS) 1.5e6. The polls that carry the STOP check (_stop_due) keep the clock.
POLL_ITERS = 150000000
# (cN pollbound) The global polls without a back-off (wait_count / get / wait_flags / scores_batch / topk_take / hpp2 / the grouped scorer's crow flags) are bounded by a ROUND COUNT; a round is a system-scope peek (~0.5-1.5 us), so
# POLL_ITERS = 150M rounds was minutes, not the intended ~25 s (a hang sat silent ~5 min before its failure record). On the wide steps the bound is WIDE_POLL_ITERS (20M rounds ~ 10-40 s): only the immediate of the loop's
# compare changes -- no clock read, no back-off code, nothing added to the hot polling path; the failure exit is the existing cold poll_fail.
WIDE_POLL_ITERS = 20000000


def poll_bound():
    """(plain python, trace time) the round bound of a global poll loop that has no back-off."""
    return WIDE_POLL_ITERS if WIDE_STEP else POLL_ITERS
BACKOFF_POLL_ITERS = 1500000
# A cross-rank poll reads the STOP word only after FAST_TICKS (the normal waits are microseconds: no extra load).
FAST_TICKS = 10000        # 100 us


# The LL flag fan-ins (FFN post F_P / attention post AP: 160 owner flags; router scores: 96 router flags; ~100+
# waiting CTAs each) back off: past BACKOFF_ROUNDS poll rounds (each >= ~1 us: a system-scope load round trip and the
# loop's clock read, so >= ~5 ms; no normal wait comes near it, a whole step is ~4 ms) every round sleeps
# 4 x s_sleep 127 more. Without it, ~120 CTAs re-polling the F_P lines with uncached (system-scope) loads every
# s_sleep(1) starved the one owner still on its way to its put: on g13-10 (gfx1250) its own memory requests did not
# complete until the pollers gave up at POLL_TICKS (20 s), and the step failed (pollhang, 11-16: the flag landed 7.5 us
# after its pollers stopped).
# The loop itself is the original one (its clock read, its order); the back-off is a round counter and a cold branch,
# at these sites only. Cheaper-looking variants cost the step 25-80 us on CT11 t3: a second clock read a round
# (s_sendmsg_rtn GET_REALTIME), a timed pause loop at every poll site (code layout: 56 sites), the loop rewritten to
# reuse its clock value.
BACKOFF_ROUNDS = 5000


import threading as _threading

_FAIL = _threading.local()


def fail_ctx(stop=None, peers=(), gen=None, rank=None, stopcold=False, hangsite=-1, barstamp=False, waitmap=True):
    """The traced body's failure closure: stop, a function giving this rank's STOP word's address (i64; the word zeroed
    once, at construction; evaluated only in a slow / timed-out poll: no address held live across the kernel), peers,
    the functions giving every rank's (this one's included), gen, the launch's generation (i32, never 0), the value a timeout writes
    (which step failed). fail_ctx() ends it."""
    _FAIL.c = None if stop is None else (stop, tuple(peers), gen, rank, bool(stopcold), int(hangsite), bool(barstamp), bool(waitmap))   # stopcold: the width plan's build parameter (stop_cold reads STOP on cold rounds)


def _fail():
    return getattr(_FAIL, "c", None)


def _gen(fc):
    """The failure generation (the value a timeout writes into STOP words): fc[2], a value or (sgpr-budget SGB_COLD) a thunk evaluated at the use."""
    return fc[2]() if callable(fc[2]) else fc[2]


def _stop_addr(fc):
    """This rank's STOP word address for a cold path: (sgpr-budget SGB_COLD, wide steps, stashed) one LDS load of stop_addr_stash's word,
    else fc[0]() (a table load + offset that the compiler shares between the ~100 cold sites and holds live)."""
    if sgb(SGB_COLD) and PFDEFER and WIDE_STEP and _HW is not None:
        return _stopa_lds()
    return fc[0]()


def _stopa_lds():
    """This rank's STOP word address from stop_addr_stash's LDS word (_HW + STOPA_OFF): the one stash _stop_read, _wmap_put and the
    sgb cold paths share (no second copy)."""
    return lload(lds_base() + _HW + STOPA_OFF, fx.Int64)


@_ASTR.transform
def _stop_due(prev, t0, site=None):
    """(one poll loop) past FAST_TICKS: the STOP word (a system-scope load; no fence: the polled tags live in uncached
    peer memory, and an agent-scope acquire every round of every slow poll stalled whole steps for 0.2-1.7 s whenever
    a step's ranks started > 100 us apart); before it, prev (no extra load on the normal path)."""
    fc = _fail()
    r = prev
    if fx.const_expr(fc is not None):
        if unlikely(clock() - t0 > fx.Int64(FAST_TICKS)):   # (c1 code size: off the hot path, never past 100 us in c1 serving)
            r = gload(_stop_addr(fc), fx.Int32, scope="system")
            if fx.const_expr(site is not None and WIDE_STEP and PFDEFER and _HW is not None and fc[4] and fc[7]):   # (cN waitmap: clock-bounded waits) leaving on STOP: one record with the wait's TRUE start (t0)
                if (r != fx.Int32(0)) & ((fx.Int32(fx.thread_idx.x) % 32) == 0):
                    _wmap_clock_rec(site, t0)
    return r


def _hang_on(site):
    """(cN hangsite, DIAGNOSTIC; plain python, trace time) whether this build's injected never-satisfied wait is `site` (the width plan's
    hangsite: a site id, -1 none). Wide steps only."""
    fc = _fail()
    return fc is not None and WIDE_STEP and fc[5] >= 0 and fc[5] == site


def hang_tag(tag, site):
    """(cN hangsite) the tag a wait compares against: a tag no producer writes where this is the injected site (the STOP audit's
    deliberate-hang arm: one never-written tag a site class), else tag unchanged (no code)."""
    return (tag ^ fx.Int32(1 << 29)) if _hang_on(site) else tag


def hang_cnt(target, site, w64=False):
    """(cN hangsite) a counter wait's target, out of reach where this is the injected site (w64: an Int64 target)."""
    if not _hang_on(site):
        return target
    return target + (fx.Int64(1 << 20) if w64 else fx.Int32(1 << 20))


@_ASTR.transform
def stop_addr_stash():
    """(cN stopcold) thread 0 stores this rank's STOP word address into LDS (_HW + STOPA_OFF), once, right after fail_ctx. The first
    cold STOP read happens past BACKOFF_ROUNDS rounds (>= ~5 ms) and after the body's first barriers, so the store is long visible."""
    fc = _fail()
    if fx.const_expr(fc is not None and fc[4] and not sgb(SGB_COLD) and PFDEFER and WIDE_STEP and _HW is not None):   # (sgpr-budget SGB_COLD: stored by nb_enter before its barrier instead)
        if fx.thread_idx.x == 0:
            lstore(lds_base() + _HW + STOPA_OFF, fx.Int64(fc[0]()))


WMAP_OFF = 8192   # (cN waitmap, main 12-08) bytes past this rank's STOP word: [CTA 256][wave 16] x 16 B -- every wait that reached its cold
                  # rounds records {site + 1 | wave << 12, clock lo at its first cold round, clock lo when it left on STOP, rounds}: the host's map of
                  # where every CTA / wave was waiting and since when (the earliest-started wait on a word nobody produces = the root)
WMAP_BYTES = 256 * 16 * 16


def _wmap_put(site, first):
    """(cN waitmap, cold path only) this wave's wait-map entry: first -> words 0 / 1 (site, the clock at the first cold round); else words 2 / 3
    (the clock as it leaves on STOP, rounds = 0 marker kept simple: 1)."""
    base = _stopa_lds() + fx.Int64(WMAP_OFF) + fx.Int64(16) * (fx.Int64(fx.block_idx.x) * fx.Int64(16) + fx.Int64(wave_s()))
    ck = clock().to(fx.Int32)
    if fx.const_expr(first):
        gstore(base, fx.Int32(site + 1) | (wave_s() << 12), scope="system")
        gstore(base + fx.Int64(4), ck, scope="system")
    else:
        gstore(base + fx.Int64(8), ck, scope="system")
        gstore(base + fx.Int64(12), fx.Int32(1), scope="system")


def _wmap_clock_rec(site, t0):
    """(cN waitmap, cold path) a clock-bounded wait leaving on STOP: {site + 1 | wave << 12, its start clock lo (t0: exact), now lo, 2}."""
    base = lload(lds_base() + _HW + STOPA_OFF, fx.Int64) + fx.Int64(WMAP_OFF) + fx.Int64(16) * (fx.Int64(fx.block_idx.x) * fx.Int64(16) + fx.Int64(wave_s()))
    gstore(base, fx.Int32(site + 1) | (wave_s() << 12), scope="system")
    gstore(base + fx.Int64(4), t0.to(fx.Int32), scope="system")
    gstore(base + fx.Int64(8), clock().to(fx.Int32), scope="system")
    gstore(base + fx.Int64(12), fx.Int32(2), scope="system")


def _stop_read():
    """(cN stopcold, trace time) one system-scope load of this rank's STOP word: the address from LDS where stashed, else rebuilt."""
    fc = _fail()
    if fx.const_expr(PFDEFER and WIDE_STEP and _HW is not None):
        return gload(_stopa_lds(), fx.Int32, scope="system")
    return gload(fc[0](), fx.Int32, scope="system")


@_ASTR.transform
def stop_cold(prev, n, site=None):
    """(cN stopcold, main 12-08 global STOP audit; same contract as dn-queue's bcb571e33) a ROUND-bounded poll's STOP read: past
    BACKOFF_ROUNDS rounds (>= ~5 ms of waiting; never on a normal wait) this rank's STOP word (one system-scope load a cold round),
    else prev. The loop ends at once when another wait of this rank already failed (STOP set: pfdefer writes this rank's word at
    once), so a failed step reaches the host in milliseconds instead of every later wait sitting out its own bound ("crawl", dnqn1).
    n: an Int32 round counter. Wide steps only (TR <= 8: the c1 / TP8 ELF unchanged)."""
    fc = _fail()
    r = prev
    if fx.const_expr(fc is not None and WIDE_STEP and fc[4]):
        if unlikely(n > I32(BACKOFF_ROUNDS)):
            if fx.const_expr(site is not None and PFDEFER and _HW is not None and fc[7]):   # (cN waitmap) the wait's first cold round: where and since when
                if (n == I32(BACKOFF_ROUNDS + 1)) & ((fx.Int32(fx.thread_idx.x) % 32) == 0):
                    _wmap_put(site, True)
            r = _stop_read()
            if fx.const_expr(site is not None and PFDEFER and _HW is not None and fc[7]):   # (cN waitmap) leaving on STOP: when
                if (r != fx.Int32(0)) & ((fx.Int32(fx.thread_idx.x) % 32) == 0):
                    _wmap_put(site, False)
    return r


@_ASTR.transform
def stop_cold64(prev, n, site=None):
    """stop_cold for an Int64 round counter."""
    fc = _fail()
    r = prev
    if fx.const_expr(fc is not None and WIDE_STEP and fc[4]):
        if unlikely(n > I64(BACKOFF_ROUNDS)):
            if fx.const_expr(site is not None and PFDEFER and _HW is not None and fc[7]):   # (cN waitmap) the wait's first cold round: where and since when
                if (n == I64(BACKOFF_ROUNDS + 1)) & ((fx.Int32(fx.thread_idx.x) % 32) == 0):
                    _wmap_put(site, True)
            r = _stop_read()
            if fx.const_expr(site is not None and PFDEFER and _HW is not None and fc[7]):   # (cN waitmap) leaving on STOP: when
                if (r != fx.Int32(0)) & ((fx.Int32(fx.thread_idx.x) % 32) == 0):
                    _wmap_put(site, False)
    return r


@_ASTR.transform
def hint_miss(missed):
    """(cN rfhint) a hint wait (the arrival flags) that ran out its hint bound and fell back to the words' own tag waits:
    +1 on this rank's STOP-area word 12 (STOP_OFF + 48: past the STOP word and the 4 ranks' site words; zeroed once, never
    a step; the host copies the 64 B area every launch and logs its growth). Off the hot path (unlikely)."""
    fc = _fail()
    if fx.const_expr(fc is not None):
        if unlikely(missed):
            atomic_add(_stop_addr(fc) + fx.Int64(48), 1)   # (agent scope: a local word, read by the host after the launch)


@_ASTR.transform
def apr_count(word, hit):
    """(cN aprdiag, DIAGNOSTIC build parameter, never in a delivery build) +1 on this rank's STOP-area word ``word`` (13: recv_owner (a')
    waves whose one flag read missed and that waited the LDS tag; 14: (a') checks, one a CTA a layer) where ``hit``. Agent scope, local;
    the host logs the words' growth with the hint word (12)."""
    fc = _fail()
    if fx.const_expr(fc is not None):
        if unlikely(hit):
            atomic_add(_stop_addr(fc) + fx.Int64(4 * word), 1)


# (band-narrow pfdefer, YF_PFDEFER=1, wide steps) a failed wait's in-place cold code shrinks to ONE system store (this rank's STOP word = gen: this rank's
# STOP-aware polls end at once) + the first failure's (site, extra, wave) in three LDS words past the helper words (_HW + 16 ..); wave 0 flushes them at
# each target layer's end and at the body's end (pf_flush): the STOP broadcast to every rank, the expiry word, the failure record and the site words --
# the same words as before, written later. Every inlined copy of the old path kept the stop / record addresses and the epoch live or reloadable at each
# of ~100 sites (build-gate pfcf: TR12 target hot v_readlane 831 -> 87 with the path empty). The launch's smem grows 16 B (PFW_BYTES).
PFDEFER = not DIAG   # (stack, integrate-hangfix 12-08) ON in every delivery build, no switch (loopback pfd6: target TR12 -1.32%, TR48 -0.85%, TR66 -2.57%, TR96 -0.84%, draft -1.2%; width plan rule 1: no PROC switch for kernel code); a DIAG build keeps the immediate path (the v3.1x lines rely on its timing)
PFW_OFF = 16
FFS_OFF = 4096    # (pfdefer v6) the first-failure records' offset past this rank's STOP word in its receive buffer: 16 B a CTA (runner.RECV_BYTES keeps 8 KB past the STOP word)
STOPA_OFF = 32    # (cN stopcold) bytes past _HW: this rank's STOP word ADDRESS (8 B), stored once by thread 0 after fail_ctx (stop_addr_stash):
                  # the cold STOP reads load it from LDS instead of rebuilding it from the kernel-argument table in every loop
                  # (build-gate 12-08: the rebuilt address put ~200 readlanes a site class into the hot section, TR96 target hot readlane 623 -> 1270)
PFW_BYTES = 24 if PFDEFER else 0   # (pfdefer: 16 B of parked-failure words at _HW + 16 .. 31; + the STOP address at _HW + 32 .. 39)
PFW_SITE_MAX = 4096   # (tr54-fault) a parked word pf_flush acts on: site + 1 of a registered site (device.site: ids + 1 < 4096)


@_ASTR.transform
def _stop_mark(failed):
    """A poll that timed out (failed: this lane's, not because of a STOP it saw): STOP = gen on every rank."""
    fc = _fail()
    if fx.const_expr(fc is not None and PFDEFER and WIDE_STEP):   # (band-narrow pfdefer) this rank's STOP now, the broadcast at pf_flush
        if unlikely(failed):
            gstore(_stop_addr(fc), _gen(fc), scope="system")
    elif fx.const_expr(fc is not None):
        if unlikely(failed):   # (a timeout: off the hot path)
            for a in fc[1]:
                gstore(a(), _gen(fc), scope="system")


# ---- (poll unification v2, cN 12-06) a CTA-local wait that ran out is a FAILED STEP, never a silent release -------------------------------
# nb_park / wait_lds_tag / moe.lds_tag_wait are bounded by POLL_ITERS (~20 s, an iteration count: no clock in the loop, the c1 design;
# they were 1 << 30 rounds ~150 s and LTW = 1 << 20 ~0.15 s with a SILENT fall-through). On expiry: STOP on every rank (_stop_mark) and ONE
# 4-byte word in the diagnostic area (pinned outh + 8 MB) naming the site, stamped with the launch epoch -- nothing else: no tag / actual
# value (a live value in the loop and 4 stores a site grew the step's code 4 KB and its scratch 5x at TR 6: the c1 widths keep their ELF class).
# (cN sitereg) ONE registry of the poll-failure sites. Ids 0..31 are the reserved local sites (their numbers are in old logs / failrec files); ids >= 64 are handed out by site(name) in definition order and are recorded in the
# per-CTA failure record and the STOP area only (no expiry word: the 64 expiry words are full); 32..63 are the global waits' (SITE_WAIT0 + their site id: wait_count / get / wait_flags).
_SITE_NAMES = {}


def _site_fixed(i, name):
    assert i not in _SITE_NAMES and 0 <= i < 32 and name not in _SITE_NAMES.values(), (i, name)
    _SITE_NAMES[i] = name
    return i


_SITE_NEXT = [64]


def site(name):
    """The next free site id (>= 64) for `name` (unique: a duplicate name raises at import)."""
    assert name not in _SITE_NAMES.values(), name
    i = _SITE_NEXT[0]
    assert i + 1 < 4096, "site ids must fit the first-failure record's 12 bits (FFS_OFF)"
    _SITE_NEXT[0] = i + 1
    _SITE_NAMES[i] = name
    return i


SITE_NB_PARK = _site_fixed(0, "nb_park")
SITE_LDS_TAG = _site_fixed(1, "wait_lds_tag")
SITE_LDS_TAG_DN = _site_fixed(2, "moe.lds_tag_wait")
SITE_WAIT0 = 32   # expiry-word index of the global waits (wait_count / get / wait_flags): SITE_WAIT0 + their site id
SITE_MID_CAP = _site_fixed(3, "moe_ug mid8 capacity")
SITE_KV_A2 = _site_fixed(4, "stage_kv_h A2 flags")        # attention.stage_kv_h: the kv helper's wait for the A2 flags (global)
SITE_KV_LDS = _site_fixed(5, "stage_kv_h LDS A2 word")       # stage_kv_h: the sibling waves' LDS wait for the A2 word
SITE_KV_CNT = _site_fixed(6, "stage_kv_h kv count")      # stage_kv_h: the kv rows' LDS count
SITE_HPP2 = _site_fixed(7, "target_layer hpp2")         # step.target_layer: the helper wave's C-flag poll (hpp2)
SITE_IQ_GRP = _site_fixed(8, "index_score crow flags")       # index_score.stage_score_grouped: the crow flags poll
SITE_DCWAIT = _site_fixed(9, "_d_cwait")       # attention._d_cwait: the helper wave's LDS wait for C
SITE_OWN3 = _site_fixed(10, "front.wait_own3")        # front.wait_own3
SITE_SCORES = _site_fixed(11, "front.scores_batch")      # front.scores_batch
SITE_TOPK_TAKE = _site_fixed(12, "front.topk_take")   # front.topk_take
SITE_MID_LL = _site_fixed(13, "moe.mid_ll")      # moe.mid_ll
SITE_DN_DY = _site_fixed(15, "moe.dn_combine DY")       # moe.dn_combine: the union down's DY words (the 6 picks' bf16 partials of a row's slice) (dnu)
SITE_SH_ACT = _site_fixed(14, "moe.sh_act_q8")      # moe.sh_act_q8   # moe_ug: the step's routed union has more entries than mid8's LL region holds (a broken bound: STOP + this word, not a silent overwrite of the next buffer)
SITE_CTX_UNITS = _site_fixed(24, "draft_ctx.poll_units")    # draft_ctx.poll_units: the ctx_split main_proj exchange's 16 B units did not all arrive (cN ctxpush)
SITE_TP_ALLRED = site("attention.tp_allreduce")       # the peers' LL pairs (dead code today) (cN stopmark)
SITE_TP3_SUM = site("attention.tp3_sum")               # the 3 peers' bf16 pairs of the owner's [r][32] slice
SITE_RECV_OWNER = site("moe.recv_owner")               # the 4 ranks' push_row words; extra: owner b << 8 | item & 255
SITE_RECV_OWNER_S = site("moe.recv_owner_s")           # the streaming single-round form (TR <= 8)
SITE_ENG_FETCH = site("engram.eng_fetch")              # another rank's Engram shard words
SITE_ENG_POLL = site("engram._poll_ll")                # the Engram LL words
SITE_SAMPLE_UNIT = site("sample_common.poll_unit")     # a sampling / Markov exchange unit; extra: the caller's site argument
SITE_MIDCNT = site("dn_row MID arrival counter")
SITE_MID_VIS = site("mid_ll visibility (counter reached, word missing)")
SITE_RFLAG = site("recv_owner arrival flags")
SITE_RECV_VIS = site("recv_owner visibility")
SITE_SHCNT = site("dn_row shared-act counter")
SITE_SH_VIS = site("sh_act_q8 visibility")
SITE_X8C = site("x8 arrival counter (x8cw: the x8 rows' one-lane wait)")   # (band-mid x8cw; appended last: no other site id moves)
SITE_RKS = site("front.router_v3s K-half partials")   # (router-union e) the K-half-0 CTA's wait for the K-half-1 CTA's {d, tag, d, tag} partials; extra: unused (0)
SITE_TOPK_SLOT = site("topk list slot out of range (DIAG)")   # (DIAG builds only) select_ma m0 / m1, select_mf pos past the 256-slot row list: STOP + record, the global store skipped; extra: the slot value
SITE_PSF = site("front.postsplitf LDS tag")          # (d2b) the FFN post split's LDS tags: a helper's 'y1 ready', wave 0's 'helper done'; extra: tag word index
SITE_MK_TOK = site("markov.markov_once draft token id range (DIAG)")   # (draft-owner, tr54-fault follow-up) the token id x read from LDS LX outside [0, VOCAB): DIAG builds only; extra: x
SITE_D1M = site("attention.d1m pass-0 partial flags (one lane)")   # (attn-d-onepass d1m) an idle CTA's one-lane wait for a two-pass row cluster's 16 pass-0 partial flags; appended last: no other site id moves
SITE_IXR = site("topk.ixr_recv: the rank-split selections' irow words")   # (idx-dedup) a peer's rows of a selecting layer did not all arrive
SITE_DY_VIS = site("moe.dn_combine DY visibility (counter reached, word missing)")   # (cN c1s1 S1, YF_DYCNT) the DY counter reached its count but a word's tag is not this layer's, or the count overshot; extra: moe.dyc_vis_extra / dyc_cnt_extra; appended last: no other site id moves
_TMO = _threading.local()


def tmo_ctx(base=None, ep=None):
    """The traced body's expiry-word area: base = a function giving its address (i64), ep = the launch's epoch (i32). tmo_ctx() ends it."""
    _TMO.c = None if base is None else (base, ep)


@_ASTR.transform
def poll_fail_w(failed, site, extra=None):
    """poll_fail for the WIDE steps only (TR > 8): the c1 widths keep their ELF (no code at all)."""
    if fx.const_expr(WIDE_STEP):
        poll_fail(failed, site, extra)


@_ASTR.transform
def poll_fail(failed, site, extra=None):
    """The cold epilogue of a CTA-local wait (failed: it ran out): STOP on every rank + the site's expiry word + this CTA's failure record (outh + 8 MB + 256 + 16 * CTA: site + 1, the wave-0
    progress word of the CTA (mark: the last global wait wave 0 entered / left), the failing wave, `extra` (a site-specific value: nb_park's awaited token << 16 | the wake word it saw))."""
    c = getattr(_TMO, "c", None)
    fc = _fail()
    if fx.const_expr(PFDEFER and WIDE_STEP and _HW is not None):   # (band-narrow pfdefer) this rank's STOP + the first failure in LDS; pf_flush writes the rest
        if unlikely(failed):
            _stop_mark(failed)
            pa = lds_base() + _HW + PFW_OFF
            if lload(pa, fx.Int32, scope="workgroup") == fx.Int32(0):
                ex_ = fx.Int32(0) if extra is None else extra
                lstore(pa + 4, ex_, scope="workgroup")
                lstore(pa + 8, wave_s(), scope="workgroup")
                lstore(pa, fx.Int32(site + 1), scope="workgroup")
                if fx.const_expr(fc is not None):   # (v6) the first failure's 16 B NOW, ONE b128 system store off this rank's STOP word (the address _stop_mark just used: no second base live):
                    ck_ = clock()                    # [extra, site + 1 (12 b) | wave << 12 (4 b) | clock low 16 << 16, clock lo, clock hi] at STOP + FFS_OFF + 16 CTA (the receive buffer's tail past the STOP area)
                    hi_ = fx.Int32(site + 1) | ((wave_s() & fx.Int32(15)) << 12) | ((ck_ & fx.Int64(0xFFFF)).to(fx.Int32) << 16)
                    blk_ = opaque_s(fx.block_idx.x) if sgb(SGB_COLD) else fx.block_idx.x   # (sgpr-budget) the record offset formed here, not shared with a hot 16 b
                    gstore_b128_sys(_stop_addr(fc) + fx.Int64(FFS_OFF) + fx.Int64(16) * fx.Int64(blk_),
                                    fx.Vector.from_elements([ex_, hi_, ck_.to(fx.Int32), (ck_ >> fx.Int64(32)).to(fx.Int32)], fx.Int32))
    else:
        if unlikely(failed):
            _stop_mark(failed)
            if fx.const_expr(c is not None):
                if fx.const_expr(not isinstance(site, int) or site < 64):   # (cN sitereg) the 64 expiry words belong to ids < 64; a registry id (>= 64) is in the failure record + the STOP area only
                    gstore(c[0]() + fx.Int64(4 * site), fx.Int32(c[1]), scope="system")
                if fx.const_expr(_HW is not None and WIDE_STEP):   # (wide steps only: the c1 widths' failure path is the unextended one)
                    rec = c[0]() + fx.Int64(256) + fx.Int64(16) * fx.Int64(fx.block_idx.x)
                    gstore(rec, fx.Int32(site + 1), scope="system")
                    gstore(rec + fx.Int64(4), lload(lds_base() + _HW + 12, fx.Int32, scope="workgroup"), scope="system")
                    gstore(rec + fx.Int64(8), wave_s(), scope="system")
                    gstore(rec + fx.Int64(12), fx.Int32(0) if extra is None else extra, scope="system")
            if fx.const_expr(fc is not None and fc[3] is not None):   # the site on EVERY rank's receive buffer (STOP_OFF + 16 + 4 * the failing rank: site + 1): the first rank to stop reads who failed where
                for a in fc[1]:
                    gstore(a() + fx.Int64(16 + 4 * fc[3]), fx.Int32(site + 1), scope="system")


@_ASTR.transform
def pf_flush():
    """(band-narrow pfdefer) wave 0 of a CTA, at a target layer's end and at the body's end: a failure parked in LDS by poll_fail -> the STOP broadcast
    to every rank, the site's expiry word (ids < 64), this CTA's failure record and the site words on every rank (poll_fail's old words), then the LDS
    word cleared. One copy a call site (not one a poll site)."""
    if fx.const_expr(PFDEFER and WIDE_STEP and _HW is not None):
        pa = lds_base() + _HW + PFW_OFF
        w = lload(pa, fx.Int32, scope="workgroup")
        # (tr54-fault) w comes from LDS and becomes a global address below (the expiry word outh + 8 MB + 4 (w - 1)) and the STOP broadcast:
        # only a real parked failure's site + 1 (1 .. PFW_SITE_MAX, device.site's bound) is acted on -- in the branch's own condition (one
        # cold branch, as before the guard: the separate counter branch moved TR66's hot lane +197). Any other nonzero value is a stray LDS
        # store over the parked-failure word (TR54's draft head before 195cacd1f: wild expiry-word stores, page faults on every rank); it is
        # left alone (no global store). Such stores are caught at build time instead: lds_map.check bounds every listed region (both heads
        # included) by HWOFF, and plan/check.py --geom runs that audit over every served width.
        if unlikely((w >= fx.Int32(1)) & (w <= fx.Int32(PFW_SITE_MAX))):
            c = getattr(_TMO, "c", None)
            fc = _fail()
            ex = lload(pa + 4, fx.Int32, scope="workgroup")
            wf = lload(pa + 8, fx.Int32, scope="workgroup")
            if fx.const_expr(fc is not None):
                for a in fc[1]:
                    gstore(a(), _gen(fc), scope="system")
            if fx.const_expr(c is not None):
                if w <= fx.Int32(64):   # (site ids < 64 own an expiry word)
                    gstore(c[0]() + fx.Int64(4) * fx.Int64(w - fx.Int32(1)), fx.Int32(c[1]), scope="system")
                rec = c[0]() + fx.Int64(256) + fx.Int64(16) * fx.Int64(fx.block_idx.x)
                gstore(rec, w, scope="system")
                gstore(rec + fx.Int64(4), lload(lds_base() + _HW + 12, fx.Int32, scope="workgroup"), scope="system")
                gstore(rec + fx.Int64(8), wf, scope="system")
                gstore(rec + fx.Int64(12), ex, scope="system")
            if fx.const_expr(fc is not None and fc[3] is not None):
                for a in fc[1]:
                    gstore(a() + fx.Int64(16 + 4 * fc[3]), w, scope="system")
            lstore(pa, fx.Int32(0), scope="workgroup")


@_ASTR.transform
def wait_lds_tag(off, tag):
    """Spin (this wave) until the LDS word at off holds tag: a CTA-local signal from one wave that polled a device
    counter for its CTA (one global poller a CTA, not one a wave: many pollers starve the producers' memory requests)."""
    rn = I64(0)
    LT_ITERS = park_iters()   # (wide steps: outlives wave 0's own bounded waits, see nb_park)
    while (lload(off, fx.Int32, scope="workgroup") != tag) & (rn < I64(LT_ITERS)):
        s_sleep(1)
        rn = rn + I64(1)
    poll_fail(rn >= I64(LT_ITERS), SITE_LDS_TAG)


# (ipw8) the instruction-prefetch window of the poll helpers (wait_count / wait_flags): s_prefetch_inst_pc_rel prefetches 4 KB a
# step, so 8 KB = offsets 0 and 4096 after the wait. Every site's farthest prefetched byte must stay inside the loaded code image
# (PT_LOAD vaddr + memsz, 4 KB rounded; a window past it raised GCVM faults at 16 / 24 KB): any change that
# adds wait sites near the tail or widens this must be re-checked for every rank, target and draft.
IPF_WINDOW_KB = 8   # wait_count's window
# (ipw20) wait_flags' window, per kernel part (KB; the kernel body sets IPF_FLAGS_KB at trace time, as it does NB16). Loopback, TS+novopd
# head with the 8 KB window as the base, ab2 palindrome, 4 shifted code layouts: 20 / 24 KB for the target launch (draft 16 KB) is another
# -18 +- 3 us a step; 28 KB gives ~3 of it back and 32 KB more (the lines past the next wait's own prefetch are fetched twice). The
# draft launch's code image is small: its farthest wait_flags site + window must stay inside the loaded image, so it stops at 16 KB.
IPF_FLAGS_KB_TARGET = 20
IPF_FLAGS_KB_DRAFT = 16
IPF_FLAGS_KB = IPF_FLAGS_KB_TARGET


@_ASTR.transform
def wait_count(addr, n, site, acq=True):
    """Spin until the agent-scope int32 counter at addr reaches n (bounded: POLL_TICKS, a timeout counted at site), then
    acquire (acquire_se) for the CTA.
    addr: an address, or a function giving it (evaluated in the loop, as the polls were written before this helper)."""
    for _q_off in range_constexpr(0, IPF_WINDOW_KB * 1024, 4096):   # (Q ipw2) the code after this wait -> I$
        llvm.inline_asm(None, [], f"s_prefetch_inst_pc_rel {_q_off}, null, 31", "", has_side_effects=True)
    if fx.const_expr(DIAG and site is not None and WIDE_STEP):
        mark(400 + site)
    t0 = fx.Int64(0)
    st_ = I32(0)   # (cN stopcold) this rank's STOP, read on the cold rounds only
    if fx.const_expr(site is not None):
        n = hang_cnt(fx.Int32(n), SITE_WAIT0 + site)   # (cN hangsite, diagnostic; no code unless injected)
    while (gload(addr() if callable(addr) else addr, fx.Int32, scope="agent") < n) & (t0 < fx.Int64(poll_bound())) & (st_ == I32(0)):
        t0 = t0 + fx.Int64(1)
        s_sleep(1)
        st_ = stop_cold64(st_, t0, None if site is None else SITE_WAIT0 + site)
    if fx.const_expr(site is not None and WIDE_STEP):   # (poll unification) a wait that ran out is a failed step: STOP on every rank + this site's expiry word, not a silent fall-through
        poll_fail(t0 >= fx.Int64(poll_bound()), SITE_WAIT0 + site)
        if fx.const_expr(DIAG):
            mark(500 + site)
    if fx.const_expr(acq):   # (acq False: the caller's reads past the count are at agent scope themselves)
        acquire_se()   # (GFX12.5) the agent acquire of the count: the CTA's WGP$ drops lines the counted producers may have changed


@_ASTR.transform
def handoff(cnt, t, hdev, n=256, site=None, wait=None):
    """Device-wide handoff of n CTAs on counter cnt (thread t). hdev: the stages' exchange stores are device-scope ->
    every wave waits its stores, no fences; else every wave waits its stores (the agent release: gfx1250 has no MTYPE NC,
    so no global_wb) and t0 acquires for the CTA after the count (acquire_se). wait (optional, a callable returning a
    CTA-uniform bool, evaluated in t0's branch): only the CTAs where it holds wait for the count; the others arrive
    (stores drained, counted) and go on (eks)."""
    if fx.const_expr(hdev):
        wait_storecnt0()
        bar()
        if t == 0:
            atomic_add(cnt, 1)
            if fx.const_expr(wait is None):
                wait_count(cnt, n, 4 if site is None else site)
            else:
                if wait():
                    wait_count(cnt, n, 4 if site is None else site)
        bar()
    else:   # (GFX12.5) release = every wave's s_wait_storecnt 0 (no global_wb); acquire = t0's SE invalidate
        wait_storecnt0()
        bar()
        if t == 0:
            atomic_add(cnt, 1)
            if fx.const_expr(wait is None):
                wait_count(cnt, n, 5 if site is None else site)   # (its acquire inside)
            else:
                if wait():
                    wait_count(cnt, n, 5 if site is None else site)
        bar()


# ==============================================================================================================
I32, I64 = fx.Int32, fx.Int64
ASTRewriter = _ASTR
# (merged from ll.py)
# LL (data + tag) hand-off primitives for the v2 layer (TileRT-style point-to-point dependencies, no counters).
# 
# An LL word is 8 bytes: a 4-byte payload and a 4-byte tag written by ONE device-scope 8-byte store, so a reader that sees
# the tag also sees the payload (no s_wait_storecnt / counter / fence). Two formats, as TileRT's tail kernel:
#   - 32-bit tag (bf16 x2 / f32 / i32 payloads): tag = the site's 32-bit epoch;
#   - FP8 packs: tag = epoch24 | (e8m0 scale << 24), so the block scale arrives with its data.
# Epoch of a site: the step epoch (`tpep`, +1 a step), the layer and a site id -> unique over a step's sites and changes every
# step, so a stale word from an earlier step never matches and the buffers are never zeroed (a 2^32 / 2^24 wrap is far beyond
# any run: 1024 layer-site slots a step).

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.


LL_SCOPE = "system"   # (v3) the LL words' scope: agent-scope writers were not enough across XCDs (rare 20 s stalls; Codex saw the same on gfx950)
SITES = 16            # site ids a layer
LAYER_SLOTS = 64      # layers (target + draft) a step


def epoch32(tep, layer, site):
    """32-bit tag of (step epoch, layer, site)."""
    return (tep * (LAYER_SLOTS * SITES) + layer * SITES + site) | I32(-2147483648)   # bit 31 set: never equals a zeroed word



def _w64(lo, hi):
    return (I64(hi) << I64(32)) | (I64(lo) & I64(0xFFFFFFFF))


def put(addr, payload, tag):
    """One LL word: payload (i32 bits) + tag, a single relaxed device-scope 8-byte store."""
    gstore(addr, _w64(payload, tag), scope=LL_SCOPE, align=8)


def put2(addr, p0, p1, tag):
    """Two LL words (16 B): each half self-tagged, so the halves may land in any order."""
    put(addr, p0, tag)
    put(addr + I64(8), p1, tag)



def peek(addr):
    """(payload, tag) of one LL word, one relaxed device-scope 8-byte load."""
    w = gload(addr, I64, scope=LL_SCOPE, align=8)
    return I32(w), I32(w >> I64(32))


@ASTRewriter.transform
def get(addr, tag, site):
    """Spin until the LL word at addr carries tag (bounded: POLL_TICKS, a timeout counted at site); returns the payload."""
    t0 = I64(0)
    st_ = I32(0)   # (cN stopcold)
    tag = hang_tag(tag, SITE_WAIT0 + site)   # (cN hangsite, diagnostic)
    p, g = peek(addr)
    while (g != tag) & (t0 < I64(poll_bound())) & (st_ == I32(0)):
        t0 = t0 + I64(1)
        s_sleep(1)
        p, g = peek(addr)
        st_ = stop_cold64(st_, t0, SITE_WAIT0 + site)
    if fx.const_expr(WIDE_STEP):
        poll_fail(t0 >= I64(poll_bound()), SITE_WAIT0 + site)   # (poll unification: wide steps)
    return p



# (cN starve (b)) the apflag waits poll ONE counter word with ONE lane before the flags: where the width plan's SegPlan.apcnt (apcnt_w) is on,
# the producers get key "apcnt" (ffn_post_owner) and the waiters a cnts list (wait_flags); at run time the lflags switch APCNTSW (bit 56, every row) picks counters (on) or the flags alone (off), both paths compiled in
APCNT_OFF = 3072   # (cN starve (b)) bytes into an F_AP flag page: the two 80-owner halves' arrival counters (the flags end at 160 x 8 = 1280)
APCNT_STRIDE = 256   # (cN starve (b)) the two half counters on cache lines of their own (128 B lines; 256 apart), away from the flags and each other
APCNT_HINT_TICKS = 2000000   # 20 ms: the counter is a hint (as rfhint): past it the flags' own tag poll decides


def apcnt_cnts(c, page, kh=None):
    """(cN starve (b); plain python, trace time) the site-9 waiter's counter words when the caller's dict has key "apcnt" (the width plan's
    SegPlan.apcnt), else None (wait_flags then polls the flags as before): (words, on) -- both halves, or K half kh's alone; on = the
    lflags switch APCNTSW (bit 56) value the caller read."""
    if "apcnt" not in c:
        return None
    assert "apcon" in c, "apcnt without its lflags switch value apcon (APCNTSW, bit 56)"
    if kh is None:
        return ([page + I64(APCNT_OFF), page + I64(APCNT_OFF + APCNT_STRIDE)], c["apcon"])
    return ([page + I64(APCNT_OFF) + I64(kh) * I64(APCNT_STRIDE)], c["apcon"])


def apcnt_arrive(page, b, tag):
    """(cN starve (b), owner t 0 after its apflag put) this owner's arrival on its half's counter (8 B: hi = the flag's tag, lo = the count; umax raises
    a stale word to (tag << 32), +1)."""
    a = page + I64(APCNT_OFF) + I64(APCNT_STRIDE) * I64(b // 80)
    atomic_umax64(a, (I64(tag) & I64(0x7FFFFFFF)) << I64(32))   # (bit 31 dropped: the word stays non-negative, the waiters' signed compare is the unsigned one)
    atomic_add64(a, 1)


@_ASTR.transform
def _apcnt_wait(cnts, per, tag):
    """(cN starve (b)) ONE lane: until every counter word in cnts holds (tag, >= per), bounded APCNT_HINT_TICKS (a hint: no failure, the flags decide)."""
    t0 = clock()
    want = ((I64(tag) & I64(0x7FFFFFFF)) << I64(32)) + I64(per)
    bad = I32(0)
    for i in range_constexpr(len(cnts)):
        bad = bad | (gload(cnts[i], I64, scope="agent") < want).select(I32(1), I32(0))
    while (bad != I32(0)) & (clock() - t0 < I64(APCNT_HINT_TICKS)):
        s_sleep(8)   # (main 12-08: the readers' interval; the word is the only thing on its line)
        bad = I32(0)
        for i in range_constexpr(len(cnts)):
            bad = bad | (gload(cnts[i], I64, scope="agent") < want).select(I32(1), I32(0))


@ASTRewriter.transform
def wait_flags(base, n, tag, w, l, site, backoff=False, cnts=None):
    """(v3) Wave 0 waits for the n LL flags base + 8 i (lane l: flags l, l + 32, ..), every lane's peeks issued together
    and re-polled together (one round trip a poll, not one a flag); the caller's barrier follows. backoff: the owners'
    fan-in sites (a cold back-off past BACKOFF_ROUNDS rounds)."""
    for _q_off in range_constexpr(0, IPF_FLAGS_KB * 1024, 4096):   # (Q ipw2) the code after this wait -> I$
        llvm.inline_asm(None, [], f"s_prefetch_inst_pc_rel {_q_off}, null, 31", "", has_side_effects=True)
    if w == 0:
        mark(100 + site, tag)
        if fx.const_expr(cnts is not None):   # (cN starve (b)) one lane waits the owners' arrival counter(s) first: the 32 lanes' flag polls below then nearly always see every flag at their first read (was: 32 lanes x K flags polled every round by every waiting CTA -- the polling storm that starved the slice's 6th pusher, v3.16c)
            if (l == I32(0)) & cnts[1]:   # (lflags APCNTSW on; off: the flags' poll alone, as before)
                _apcnt_wait(cnts[0], n // len(cnts[0]), tag)
        tag_ = hang_tag(tag, SITE_WAIT0 + site)   # (cN hangsite, diagnostic: the compared tag; mark() keeps the real one)
        K = (n + 31) // 32
        ad = [base + I64(fx.min(l + 32 * k, I32(n - 1))) * I64(8) for k in range(K)]
        t0 = I64(0)
        pg = [peek(ad[k]) for k in range(K)]
        bad = I32(0)
        for k in range_constexpr(K):
            bad = bad | (pg[k][1] != tag_).select(I32(1), I32(0))
        st_ = I32(0)   # (cN stopcold) this rank's STOP on the cold rounds: the loop ends when another wait already failed
        if fx.const_expr(backoff):
            rn = I32(0)
            while (bad != 0) & (t0 < I64(BACKOFF_POLL_ITERS)) & (st_ == I32(0)):
                t0 = t0 + I64(1)
                s_sleep(1)
                rn = rn + 1
                st_ = stop_cold(st_, rn, SITE_WAIT0 + site)
                if unlikely(rn > I32(BACKOFF_ROUNDS)):
                    for _ in range_constexpr(4):
                        s_sleep(127)
                pg = [peek(ad[k]) for k in range(K)]
                bad = I32(0)
                for k in range_constexpr(K):
                    bad = bad | (pg[k][1] != tag_).select(I32(1), I32(0))
        else:
            while (bad != 0) & (t0 < I64(poll_bound())) & (st_ == I32(0)):
                t0 = t0 + I64(1)
                s_sleep(1)
                st_ = stop_cold64(st_, t0, SITE_WAIT0 + site)
                pg = [peek(ad[k]) for k in range(K)]
                bad = I32(0)
                for k in range_constexpr(K):
                    bad = bad | (pg[k][1] != tag_).select(I32(1), I32(0))
        if fx.const_expr(WIDE_STEP):
            poll_fail((bad != 0) & (st_ == I32(0)), SITE_WAIT0 + site)   # (poll unification, wide steps) the flags did not all arrive: STOP + the site's expiry word (not when the loop left on STOP: the first failure's record stays the cause)
        mark(200 + site, tag)



@ASTRewriter.transform
def wait_tags_r(base, stride, off, n, tag, w, l, site):
    """(tp8port acd, TP8 9e916e7a0's wait_tags_r) wait_flags over tags that sit `stride` bytes apart (+ off): the q blocks' 256 B regions' tags.
    Wave 0 waits for the n tags base + stride i + off (lane l: tags l, l + 32, ..), every lane's peeks issued together and re-polled together
    (one round trip a poll, not one a tag); the caller's barrier follows. The other waves' `bad` is masked to 0 (their one peek round is dropped
    by the loop test: no `while` under a runtime `if`). No back-off form (the q blocks' fan-in is 40 tags)."""
    for _q_off in range_constexpr(0, IPF_FLAGS_KB * 1024, 4096):   # (Q ipw2) the code after this wait -> I$
        llvm.inline_asm(None, [], f"s_prefetch_inst_pc_rel {_q_off}, null, 31", "", has_side_effects=True)
    if w == 0:
        mark(100 + site, tag)
    tag_ = hang_tag(tag, SITE_WAIT0 + site)   # (cN hangsite, diagnostic: the compared tag; mark() keeps the real one)
    K = (n + 31) // 32
    ad = [base + I64(fx.min(l + 32 * k, I32(n - 1))) * I64(stride) + I64(off) for k in range(K)]
    t0 = I64(0)
    pg = [peek(ad[k]) for k in range(K)]
    bad = I32(0)
    for k in range_constexpr(K):
        bad = bad | (pg[k][1] != tag_).select(I32(1), I32(0))
    bad = (w == 0).select(bad, I32(0))
    st_ = I32(0)   # (cN stopcold) this rank's STOP on the cold rounds: the loop ends when another wait already failed
    while (bad != 0) & (t0 < I64(poll_bound())) & (st_ == I32(0)):
        t0 = t0 + I64(1)
        s_sleep(1)
        st_ = stop_cold64(st_, t0, SITE_WAIT0 + site)
        pg = [peek(ad[k]) for k in range(K)]
        bad = I32(0)
        for k in range_constexpr(K):
            bad = bad | (pg[k][1] != tag_).select(I32(1), I32(0))
        bad = (w == 0).select(bad, I32(0))
    if fx.const_expr(WIDE_STEP):
        poll_fail((bad != 0) & (st_ == I32(0)), SITE_WAIT0 + site)   # (poll unification, wide steps) the tags did not all arrive: STOP + the site's expiry word
    if w == 0:
        mark(200 + site, tag)


def stx_sys(addr, val):
    """(tp8port acd, TP8 9e916e7a0) Exchange store at system scope (the LL words' scope), relaxed atomic stores <= 8 bytes: a region's payload next to its tag."""
    nb = tbytes(_v(val).type)
    if nb == 8 and isinstance(val, fx.Vector):
        gstore(addr, val.bitcast(fx.Int64)[0], scope="system", align=8)
    else:
        gstore(addr, val, scope="system", align=nb)




def gstore_b128_sys(addr, val):
    """(b128) One non-atomic global_store_b128 with scope:SCOPE_SYS (aiter's lamport_store_b128: cpol "" == system on gfx1250;
    inline asm: the LLVM atomic store path splits 16 B into two b64). The two tag words of the 16 B are each checked by the
    reader, so even a torn 16 B is never taken as complete."""
    llvm.inline_asm(None, [_v(fx.Int64(addr)), _v(val)], "global_store_b128 $0, $1, off scope:SCOPE_SYS", "v,v,~{memory}",
                    has_side_effects=True)


def put2_b128(addr, p0, p1, tag):
    """(borrow b128) put2's two self-tagged LL words ({p0, tag} at addr, {p1, tag} at addr + 8: the same 16 bytes, the same
    addresses) as ONE global_store_b128 scope:SCOPE_SYS instead of two 8-byte SCOPE_SYS stores (TP8 ec4d43cdb's tp3_push form).
    The readers keep their 8-byte system-scope peeks: each 8-byte half carries its own tag, so a torn 16 B shows the reader one
    half with its new tag and one with the old (re-polled / reported), never a half whose payload and tag disagree. addr must
    be 16-byte aligned (every caller's slot is)."""
    gstore_b128_sys(addr, fx.Vector.from_elements([fx.Int32(p0), fx.Int32(tag), fx.Int32(p1), fx.Int32(tag)], fx.Int32))


def gstore_b128_dev(addr, val):
    """One non-atomic global_store_b128 with scope:SCOPE_DEV on the instruction (inline asm: the LLVM atomic store path
    splits 16 B into two b64); visible to other CUs past the issuer's s_wait_storecnt 0, no fence / global_wb."""
    llvm.inline_asm(None, [_v(fx.Int64(addr)), _v(val)], "global_store_b128 $0, $1, off scope:SCOPE_DEV", "v,v,~{memory}",
                    has_side_effects=True)



def tagmix(tag, a, b, c):
    """(cN R1) the tag word of a {a, b, c, tag'} 16 B unit: tag' = tag ^ (a C1 + b C2 + c C3) (mod 2^32, odd C). A store torn at 8 B
    across GPUs (v3.14 cdv314c: one b128 SCOPE_SYS store seen half-arrived) leaves one half old: the reader's recomputed tag'
    then differs (a single changed word always: odd C; several: ~2^-32), so the unit is re-polled, never taken. Words that
    are bit-equal old and new give the same values anyway.
    Boundary (the zeroed buffer): an all-zero unit gives tagmix(tag, 0, 0, 0) = tag, read against its word 3 = 0, so it
    never matches as long as tag != 0. Every caller's tag is nonzero: the served kernels' tags are epoch32(...) (+ k <= 3
    on a site-0 tag: no carry out of the 4 site bits), bit 31 always set; the standalone fixtures' constants (tail.py: 1,
    101, + k) are nonzero. unit2 has the same boundary (both tag words 0 != tag). Keep tag != 0 for any new caller."""
    return tag ^ (I32(a) * I32(-1640531535) + I32(b) * I32(-2048144777) + I32(c) * I32(-1028477379))


def unit3(a, b, c, tag):
    """(cN R1) the 16 B of a 3-word unit: [a, b, c, tagmix(tag, a, b, c)]."""
    return fx.Vector.from_elements([I32(a), I32(b), I32(c), tagmix(tag, a, b, c)], I32)


def unit2(a, b, tag):
    """(cN R1) the 16 B of a 2-word unit: [a, tag, b, tag] (each 8 B self-tagged, Engram's / push_row's form)."""
    return fx.Vector.from_elements([I32(a), I32(tag), I32(b), I32(tag)], I32)


def unit_ok(g, tag, words):
    """(cN R1) whether the 16 B g (ld16_sys) is a complete unit of tag: words 3 -> tagmix check, words 2 -> both tags."""
    if words == 2:
        return (g[1] == tag) & (g[3] == tag)
    return g[3] == tagmix(tag, g[0], g[1], g[2])


def unit_words(g, words):
    """(cN R1) the data words of a complete unit (list)."""
    return [g[0], g[2]] if words == 2 else [g[0], g[1], g[2]]


def ld16_sys(addr):
    """(cN rxsys) the 16 B at addr (a receive area a PEER GPU stores into) as two relaxed system-scope 8-byte loads (hx.peek's
    form, scope:SCOPE_SYS) -> vector<4 x i32>. A non-temporal / default-scope load may read a stale line of a peer's store
    (RCCL gfx1250: P2P is coherent only with system scope on both sides; ATOM a4facf263: MI455 polls kept the old tag)."""
    # (cN ld16 b128, tr90-owner 12-08) ONE global_load_b128 scope:SCOPE_SYS (gstore_b128_sys's mirror; inline asm: LLVM's atomic load
    # path splits 16 B into two b64), its wait inside the asm (the compiler does not count an inline-asm load). Same SYS cache policy
    # as the two 8 B loads; a torn 16 B is still caught by the per-8-B tags / R1's mixed tag word. Was two serial 8 B SYS loads:
    # loopback TR90 +7.38%, TR96 +3.79% (rxsys / R1 bisection). TP8: SYS b128 read 2.42 us vs NT 2.40 us
    return ld16_sys_many([addr])[0]


def ld16_sys_many(addrs):
    """(cN ld16 b128) the 16 B units at addrs: every global_load_b128 scope:SCOPE_SYS issued first, then ONE s_wait_loadcnt 0, then each
    result passed through an empty side-effect asm tied to it (=v,0) -- the side-effect asms keep their order, so no use of a result
    can move above the wait (the compiler does not count inline-asm loads). One round trip for a source list, not one a source."""
    raw = [llvm.inline_asm(vty(4, i32()), [_v(fx.Int64(a))], "global_load_b128 $0, $1, off scope:SCOPE_SYS", "=&v,v,~{memory}",
                           has_side_effects=True) for a in addrs]
    llvm.inline_asm(None, [], "s_wait_loadcnt 0x0", "~{memory}", has_side_effects=True)
    out = [llvm.inline_asm(vty(4, i32()), [x], "", "=v,0", has_side_effects=True) for x in raw]
    return [fx.Vector(x, (4,), fx.Int32) for x in out]


@_ASTR.transform
def xstore16(addr, val):
    """(ordfix) a cross-rank 16 B exchange store (the draft context, Engram rows / look, sampling, Markov pushes): one global_store_b128 with scope:SCOPE_SYS at every
    width (cN rxsys: TR <= 8 used a non-temporal store, not coherent across GPUs). Torn 16 B: only units tagged every 8 B (Engram's {d, tag, d, tag}) are safe;
    the {w0, w1, w2, tag} units (draft context, sampling, Markov) check one tag -- TP8 audit R1, to be re-laid out."""
    gstore_b128_sys(addr, val)   # (cN rxsys) every width: a non-SYS (nt) store into a peer's buffer is not coherent across GPUs (RCCL gfx1250 rccl_ptr.h)


WIDE_STEP = False   # set by step.build(TR) for TR > 8: the c1 / TP8 widths (one request, TR <= 8) keep their hot polls (the cold back-off is a wide-step measure)


def set_wide_step(v):
    global WIDE_STEP
    WIDE_STEP = bool(v)


AWS_OFF = 65536   # (cN awsplit, diagnostic) bytes past the pinned outh + 8 MB: the stage-A split stamps [layer][CTA][4] x 8 B (steady counter, 100 MHz); the runner allocates it when YF_AWSPLIT=1


def aws_addr(Ly, b):
    """(cN awsplit) the address of the stamp row of (layer Ly, CTA b): 4 x 8 B (stage_A entry, upstream ready, A done, C done), None without the expiry-word area."""
    c = getattr(_TMO, "c", None)
    if c is None:
        return None
    return c[0]() + I64(AWS_OFF) + (I64(Ly) * I64(256) + I64(b)) * I64(32)


@_ASTR.transform
def aws_stamp(addr, k):
    """(cN awsplit) thread 0 of the CTA stores the steady counter at stamp slot k (a system-scope store: pinned host memory)."""
    if fx.thread_idx.x == fx.Int32(0):
        gstore(addr + I64(8 * k), clock(), scope="system")


@_ASTR.transform
def poll_backoff(n):
    """One round of a cross-CTA poll: the round counter n + 1; past BACKOFF_ROUNDS rounds the poller sleeps ~4 x 127 s_sleep cold between polls. ~120 CTAs re-polling one flag line with uncached
    system-scope loads every 1 us starved the producers' stores of the same memory channel at wide steps (the rare 20 s stalls, 'pollhang' 11-16): a poll that waited that long is waiting for a slow producer,
    not a message in flight, so it backs off (cold path: no cost to a poll that is satisfied). The CTA-local LDS waits (nb_park, wait_lds_tag, lds_tag_wait) do NOT back off (a cold sleep there hangs them)."""
    if fx.const_expr(WIDE_STEP):
        n = n + 1
        if unlikely(n > I32(BACKOFF_ROUNDS)):
            for _ in range_constexpr(4):
                s_sleep(127)
    return n
