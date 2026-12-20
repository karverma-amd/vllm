# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gfx1250 single-request step over vLLM's caches (`kv_rec`) compiles (no launch, no GPU:
FlyDSL's compile-only switch with `FLYDSL_GPU_ARCH=gfx1250`), and its code
objects are what admission expects: gfx1250, wave32, no scratch."""

import os

import pytest

pytest.importorskip("flydsl")

from vllm.models.deepseek_v41.amd.mono.gfx1250 import config as C  # noqa: E402
from vllm.models.deepseek_v41.amd.mono.gfx1250 import device_query as Q  # noqa: E402
from vllm.models.deepseek_v41.amd.mono.gfx1250 import runner as R  # noqa: E402
from vllm.models.deepseek_v41.amd.mono.gfx1250.code_objects import (  # noqa: E402
    CodeObjectError,
    launcher_code_objects,
)
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import dims as D  # noqa: E402
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import prep, step  # noqa: E402

WIDTHS = range(C.ROWS_PER_REQ, C.MAX_ROWS + 1, C.ROWS_PER_REQ)
# bytes a lane, by the TP width the kernels are built for (a two-tray TP8 spills more in both launches)
SCRATCH_BOUND = {4: {"target": 704, "draft": 80}, 8: {"target": 712, "draft": 120}}[C.TP]


@pytest.fixture(autouse=True)
def compile_only(monkeypatch):
    monkeypatch.setenv("COMPILE_ONLY", "1")
    monkeypatch.setenv("FLYDSL_GPU_ARCH", C.ARCH)


def build(rows, part, rank=0, kv_rec="fp8"):
    launch, info = step.build(
        rows,
        rank,
        part=part,
        sources="test",
        NL=C.NL,
        ndr=C.NDR,
        trd=rows // C.ROWS_PER_REQ * C.SPEC_TOKENS,
        kv_rec=kv_rec,
    )
    launch(0, 0, 0, 0, 0, 1.0, 0, 0, 0, C.NL, 0)
    return launch, info


@pytest.mark.parametrize("rows", WIDTHS)
@pytest.mark.parametrize("part", ["target", "draft"])
@pytest.mark.parametrize("kv_rec", ["fp8", "fp4"])
def test_the_step_builds_for_gfx1250_wave32(rows, part, kv_rec):
    """Over vLLM's fp8_ds_mla caches and over its nvfp4_ds_mla family."""
    launch, info = build(rows, part, kv_rec=kv_rec)
    elfs = launcher_code_objects(launch)
    assert len(elfs) == 1
    (elf,) = elfs
    assert Q.code_object_target(elf) == (C.ARCH, 32)
    assert Q.entry_symbol(elf)
    # The launches spill VGPRs under FlyDSL 0.5.5: at TP4 the target 688 B a
    # lane, the draft 8 B. A build that spills more has regressed.
    assert Q.scratch_bytes(elf) <= SCRATCH_BOUND[part]
    # admission with these code objects on a device that keeps a CTA a CU
    binaries = [(elf, Q.entry_symbol(elf), D.CTAS, step.BLOCK, info["SMEM"], D.CL)]
    one = lambda *a: 1  # noqa: E731
    assert (
        C.admission_refusal(binaries, "gfx1250", 32, 256, one, Q.code_object_target)
        is None
    )
    assert "192 of the step's 256" in C.admission_refusal(
        binaries, "gfx1250", 32, 192, one, Q.code_object_target
    )
    assert "built for gfx1250, device is gfx950" in C.admission_refusal(
        binaries, "gfx950", 64, 256, one, Q.code_object_target
    )


@pytest.mark.parametrize("part", ["target", "draft"])
def test_the_vendored_bf16_pool_build_still_compiles(part):
    launch, _ = build(C.ROWS_PER_REQ, part, kv_rec=False)
    assert launcher_code_objects(launch)


def test_the_two_packed_formats_are_two_builds():
    a, _ = build(C.ROWS_PER_REQ, "draft", kv_rec="fp8")
    fp8 = launcher_code_objects(a)[0]
    b, _ = build(C.ROWS_PER_REQ, "draft", kv_rec="fp4")
    assert launcher_code_objects(b)[0] != fp8
    with pytest.raises(AssertionError):
        step.build(C.ROWS_PER_REQ, 0, part="draft", sources="test", kv_rec="fp4", kv_fp4=True)


@pytest.mark.parametrize("rank", [0, D.TP - 1])
def test_the_mxfp4_index_keys_are_a_build_of_the_target_launch(rank):
    """`index_fp4` over vLLM's caches: the scorer and the compressor address
    aiter's natural-order MXFP4 keys (`index_score.fp4_row`). The draft launch
    scores no index keys; the default build is unchanged."""
    fp8 = launcher_code_objects(build(C.ROWS_PER_REQ, "target", rank=rank)[0])[0]
    launch, _ = step.build(
        C.ROWS_PER_REQ, rank, part="target", sources="test", NL=C.NL, ndr=C.NDR,
        trd=C.SPEC_TOKENS, kv_rec="fp8", index_fp4=True,
    )
    launch(0, 0, 0, 0, 0, 1.0, 0, 0, 0, C.NL, 0)
    (fp4,) = launcher_code_objects(launch)
    assert fp4 != fp8 and Q.code_object_target(fp4) == (C.ARCH, 32)
    assert Q.scratch_bytes(fp4) <= SCRATCH_BOUND["target"]
    draft, _ = step.build(
        C.ROWS_PER_REQ, rank, part="draft", sources="test", NL=C.NL, ndr=C.NDR,
        trd=C.SPEC_TOKENS, kv_rec="fp8", index_fp4=True,
    )
    draft(0, 0, 0, 0, 0, 1.0, 0, 0, 0, C.NL, 0)
    assert launcher_code_objects(draft) == launcher_code_objects(build(C.ROWS_PER_REQ, "draft", rank=rank)[0])
    assert launcher_code_objects(build(C.ROWS_PER_REQ, "target", rank=rank)[0])[0] == fp8


def test_the_routed_up_gate_activations_are_a_build_switch():
    """`ug_fp4=False` keeps MXFP8 activations in the target's routed up / gate
    GEMM (ROCm/ATOM #4542 reads MXFP4 there); the draft launch has no such path."""
    fp4 = launcher_code_objects(build(C.ROWS_PER_REQ, "target")[0])[0]
    launch, _ = step.build(
        C.ROWS_PER_REQ, 0, part="target", sources="test", NL=C.NL, ndr=C.NDR,
        trd=C.SPEC_TOKENS, kv_rec="fp8", ug_fp4=False,
    )
    launch(0, 0, 0, 0, 0, 1.0, 0, 0, 0, C.NL, 0)
    (fp8,) = launcher_code_objects(launch)
    assert fp8 != fp4 and Q.scratch_bytes(fp8) <= SCRATCH_BOUND["target"]
    # the default again: a later build's trace is not left on the other setting
    assert launcher_code_objects(build(C.ROWS_PER_REQ, "target", rank=1)[0])


def test_the_draft_stamps_are_a_draft_only_measurement_build():
    """`draft_stamps` adds the draft launch's start and end stamps: the
    draft launch's code differs, within the scratch bound; the target
    launch's code is the default build's."""
    def elf(part, **kw):
        launch, _ = step.build(
            C.ROWS_PER_REQ, 0, part=part, sources="test", NL=C.NL, ndr=C.NDR,
            trd=C.SPEC_TOKENS, kv_rec="fp8", **kw,
        )
        launch(0, 0, 0, 0, 0, 1.0, 0, 0, 0, C.NL, 0)
        (code,) = launcher_code_objects(launch)
        return code

    plain, stamped = elf("draft"), elf("draft", draft_stamps=True)
    assert stamped != plain
    assert Q.scratch_bytes(stamped) <= SCRATCH_BOUND["draft"]
    assert elf("target", draft_stamps=True) == elf("target")


def test_the_layer_stamps_are_a_measurement_build_of_both_launches():
    """`layer_stamps` adds every CTA's stamps of each layer's five points:
    both launches' code differs, within the scratch bounds, and the stamps
    lie past the start stamps, inside the receive buffer's 2 MB of slack."""
    for part in ("target", "draft"):
        plain = launcher_code_objects(build(C.ROWS_PER_REQ, part)[0])[0]
        launch, _ = step.build(
            C.ROWS_PER_REQ, 0, part=part, sources="test", NL=C.NL, ndr=C.NDR,
            trd=C.SPEC_TOKENS, kv_rec="fp8", layer_stamps=True,
        )
        launch(0, 0, 0, 0, 0, 1.0, 0, 0, 0, C.NL, 0)
        (stamped,) = launcher_code_objects(launch)
        assert stamped != plain and Q.scratch_bytes(stamped) <= SCRATCH_BOUND[part]
    assert step.LSTAMP_PAD >= step.LITE_PAD + R.LITE_BYTES
    assert step.LSTAMP_BYTES == (C.NL + C.NDR) * step.LSTAMP_PARTS * D.CTAS * 4
    end = step.STOP_OFF + step.LSTAMP_PAD + step.LSTAMP_BYTES
    assert end <= R.recv_bytes(step.STOP_OFF, step.STOP_OFF + step.LITE_PAD)


def test_the_two_layer_orderings_are_builds_of_their_launches():
    """`wqkv_early` (both launches) and `index_front` (the target launch's
    indexer layers) are builds of their own, within the scratch bounds. The
    draft launch has no indexer layer, and the default builds are unchanged."""
    def elf(part, **kw):
        launch, _ = step.build(
            C.ROWS_PER_REQ, 0, part=part, sources="test", NL=C.NL, ndr=C.NDR,
            trd=C.SPEC_TOKENS, kv_rec="fp8", **kw,
        )
        launch(0, 0, 0, 0, 0, 1.0, 0, 0, 0, C.NL, 0)
        (code,) = launcher_code_objects(launch)
        return code

    target, draft = elf("target"), elf("draft")
    early = {"target": elf("target", wqkv_early=True), "draft": elf("draft", wqkv_early=True)}
    fronts = [elf("target", index_front=mode) for mode in (1, 2)]
    assert len({target, early["target"], *fronts}) == 4 and early["draft"] != draft
    for code in (early["target"], *fronts):
        assert Q.code_object_target(code) == (C.ARCH, 32)
        assert Q.scratch_bytes(code) <= SCRATCH_BOUND["target"]
    assert Q.scratch_bytes(early["draft"]) <= SCRATCH_BOUND["draft"]
    assert elf("draft", index_front=2) == draft
    assert elf("target") == target
    with pytest.raises(AssertionError):
        step.build(C.ROWS_PER_REQ, 0, part="target", sources="test", kv_rec="fp8", index_front=3)


@pytest.mark.parametrize("mode", [1, 2])
def test_the_index_fronts_lds_regions_are_not_live_together(mode, monkeypatch):
    """With `index_front` stage C runs between the index front and the rest of
    the index chain, over LDS the compressor GEMM and the iquant words also
    use: never in the same stage (`step.index_front_lds`)."""
    rows = {name: (lo, hi, first, last) for name, lo, hi, first, last in step.index_front_lds(C.ROWS_PER_REQ, mode)}
    part, cgk, words = rows["C.part"], rows["cgk.part"], rows["iquant.words"]
    assert part[0] <= cgk[0] and cgk[1] <= part[1] and part[0] <= words[0] and words[1] <= part[1]
    assert cgk[2:] == (("front", "front") if mode == 1 else ("post", "post"))
    assert part[2:] == ("C", "C") and words[2:] == ("post", "post")
    assert rows["rx.pf"][0] >= rows["C.ss"][1]
    # a compressor GEMM that ran beside C would be refused
    table = step.index_front_table
    monkeypatch.setattr(
        step, "index_front_table",
        lambda TR, m: [(n, lo, hi, "C" if n == "cgk.part" else a, "C" if n == "cgk.part" else b)
                       for n, lo, hi, a, b in table(TR, m)],
    )
    with pytest.raises(AssertionError, match="cgk.part"):
        step.index_front_lds(C.ROWS_PER_REQ, mode)


def test_the_start_stamps_are_past_the_stop_area():
    assert step.LITE_PAD >= R.STOP_WORDS * 4


def test_every_rank_builds_its_own_specialization():
    names = set()
    for rank in range(C.TP):
        launch, _ = build(C.ROWS_PER_REQ, "target", rank)
        names.add(launcher_code_objects(launch)[0])
    assert len(names) == C.TP


def test_a_launcher_that_compiled_nothing_is_not_read():
    with pytest.raises(CodeObjectError):
        launcher_code_objects(object())


def test_the_dynamic_lds_fits_a_gfx1250_cu():
    _, info = step.build(C.MAX_ROWS, 0, part="target", sources="test", trd=40)
    assert info["SMEM"] <= int(os.environ.get("GFX1250_LDS_BYTES", 320 * 1024))


def test_the_preparation_launch_compiles():
    """The step's inputs in one launch: 3 state caches, 4-grams over a 3-token lookback window."""
    launch = prep.build(C.ROWS_PER_REQ, C.SPEC_TOKENS, D.T_MAX, 3, 4, 3, 7, 129264, 4096, 8256, 480, 97 * 8)
    launch(0, C.ROWS_PER_REQ, 1)
    (elf,) = launcher_code_objects(launch)
    assert Q.code_object_target(elf) == (C.ARCH, 32) and Q.entry_symbol(elf)
    assert Q.scratch_bytes(elf) == 0
    assert len(prep.keys(3)) == len(set(prep.keys(3)))


def test_the_state_preparation_launch_compiles_and_keeps_the_pointer_places():
    """A `state` build reads the rows' positions, tokens and the lookback
    window from vLLM's request states; its pointers are past every other,
    so one pointer table serves both builds."""
    args = (C.ROWS_PER_REQ, C.SPEC_TOKENS, D.T_MAX, 3, 4, 3, 7, 129264, 4096, 8256, 480, 97 * 8)
    plain = prep.build(*args)
    plain(0, C.ROWS_PER_REQ, 1)
    launch = prep.build(*args, state=True)
    launch(0, C.ROWS_PER_REQ, 1)
    (elf,) = launcher_code_objects(launch)
    assert Q.code_object_target(elf) == (C.ARCH, 32) and Q.entry_symbol(elf)
    assert Q.scratch_bytes(elf) == 0
    assert elf != launcher_code_objects(plain)[0]
    names = prep.keys(3, state=True)
    assert names[: len(prep.keys(3))] == prep.keys(3) and names[len(prep.keys(3)) :] == list(prep.STATE_KEYS)
    assert len(names) == len(set(names))
