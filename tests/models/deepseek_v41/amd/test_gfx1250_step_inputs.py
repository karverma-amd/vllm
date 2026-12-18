# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gfx1250 step's inputs (`inputs`). Host-only, CPU tensors."""

import numpy as np
import pytest
import torch

pytest.importorskip("flydsl")

from vllm.models.deepseek_v41.amd.mono.gfx1250 import inputs as I  # noqa: E402
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import dims as D  # noqa: E402

T, ROWS = I.T, I.ROWS


def buffers():
    z = lambda n, fill=0: torch.full((n,), fill, dtype=torch.int32)
    S = {
        "rpos": torch.zeros(T, dtype=torch.int64), "tids": z(T, 7), "dids": z(40, 7), "kmeta": z(T * 4, 7),
        "ibat": z(T, 7), "ctx_rcos": torch.ones(T * 32), "ctx_rsin": torch.ones(T * 32),
        "slots2": z(D.MAX_REQ, 7), "slots20": z(D.MAX_REQ, 7),
        "snap": torch.full((T * I.NGRAM,), 7, dtype=torch.int64),
    }
    for r in (1, 2):
        S.update({f"ibound{r}": z(T), f"cplan{r}": z(T * 4, 7), f"wplan{r}": z(T * 4, 7)})
    scratch = {"cnt": torch.ones(64, dtype=torch.int32), "ss": torch.ones(64, dtype=torch.int32),
               "mbest": torch.ones(16, dtype=torch.int64)}
    return S, scratch


TOKEN_MAP = torch.arange(300, dtype=torch.int32) * 2  # a token's compressed id: twice the token
PAD, DEAD = 5, 250


def lookback(*held, table_row=3):
    """The lookback window `[requests, 3]`: `held` in request `table_row`'s row, nothing in the others."""
    out = torch.full((table_row + 1, 3), -1, dtype=torch.int32)
    out[table_row] = torch.tensor(held, dtype=torch.int32)
    return out


def fill(first_pos, table_row=3):
    S, scratch = buffers()
    pos = torch.arange(first_pos, first_pos + ROWS)
    rope = torch.arange((first_pos + ROWS) * D.RCS, dtype=torch.float32).view(-1, D.RCS)
    # a request's ring is the first block of its row of the state cache's block table
    rings = {2: torch.tensor([[5, 6]], dtype=torch.int32), 20: torch.tensor([[9, 1]], dtype=torch.int32)}
    I.fill_step(S, scratch, pos, torch.arange(100, 100 + ROWS), torch.full((ROWS,), table_row), rings, rope,
                lookback(50, 51, -1, table_row=table_row), TOKEN_MAP, PAD, DEAD)
    return S, scratch, rope


def snapshot(first_pos, ids=None, held=(50, 51, -1)):
    ids = torch.arange(100, 100 + ROWS) if ids is None else torch.tensor(ids)
    return I.engram_snapshot(torch.arange(first_pos, first_pos + ROWS), ids, torch.full((ROWS,), 3),
                             lookback(*held), TOKEN_MAP, PAD, DEAD).tolist()


def test_the_engram_snapshot_is_each_rows_ngram():
    snap = snapshot(1000)
    # row 0: its token, then the window's 3 (the last not held: the pad id)
    assert snap[0] == [200, 100, 102, PAD]
    # row 2: the step's own 3 tokens, then the window's newest
    assert snap[2] == [204, 202, 200, 100] and snap[5] == [210, 208, 206, 204]
    S, _, _ = fill(1000)
    assert S["snap"].view(T, I.NGRAM)[:ROWS].tolist() == snap and (S["snap"].view(T, I.NGRAM)[ROWS:] == 7).all()


def test_the_snapshot_blocks_at_the_request_start_and_at_image_tokens():
    # the request starts at position 0: nothing before it, whatever the window holds
    assert snapshot(0)[0] == [200, -1, -1, -1] and snapshot(0)[2] == [204, 202, 200, -1]
    assert snapshot(1)[0] == [200, 100, -1, -1]
    # an image token blocks the n-grams that reach it; its own row looks nothing up
    snap = snapshot(1000, ids=[100, DEAD, 102, 103, 104, 105])
    assert snap[1][0] == I.SNAP_NO_LOOKUP and snap[2] == [204, -1, 200, 100] and snap[4] == [208, 206, 204, -1]
    assert snapshot(1000, held=(DEAD, 51, 52))[0] == [200, -1, 102, 104]


def test_a_step_names_its_rows_windows_and_drafts():
    S, scratch, rope = fill(1000)
    assert S["rpos"][:ROWS].tolist() == list(range(1000, 1006))
    assert S["tids"][:ROWS].tolist() == list(range(100, 106)) and S["dids"][:5].tolist() == list(range(101, 106))
    meta = S["kmeta"].view(T, 4)
    # the causal window of vLLM's sliding-window attention: max(p - 127, 0) .. p
    assert meta[2].tolist() == [1002 - 127, 128, 3, 0] and not meta[ROWS:].any()
    assert S["ibat"][:ROWS].tolist() == [3] * ROWS and (S["ibat"][ROWS:] == -1).all()
    assert S["slots2"][0] == 5 and S["slots20"][0] == 9
    assert torch.equal(S["ctx_rcos"].view(T, 32)[4], rope[1004, :32])
    assert torch.equal(S["ctx_rsin"].view(T, 32)[4], rope[1004, 32:])
    assert not scratch["cnt"].any() and not scratch["ss"].any() and (scratch["mbest"] == I.INT64_MIN).all()
    S, _, _ = fill(10)
    assert S["kmeta"].view(T, 4)[0].tolist() == [0, 11, 3, 0]


@pytest.mark.parametrize("first_pos", [1000, 1001, 0])
def test_the_plans_are_the_compressor_arithmetic(first_pos):
    S, _, _ = fill(first_pos)
    pos = list(range(first_pos, first_pos + ROWS))
    assert S["ibound1"][:ROWS].tolist() == [p + 1 for p in pos]
    assert S["ibound2"][:ROWS].tolist() == [(p + 1) // 2 for p in pos]
    # ratio 2: a group closes at an odd position, with the row before it
    closing = [(j, 3, p, max(1 - j, 0)) for j, p in enumerate(pos) if p % 2]
    c2 = S["cplan2"].view(T, 4)
    assert [tuple(r) for r in c2[: len(closing)].tolist()] == closing and (c2[len(closing):] == -1).all()
    # ratio 1: every row is a record; every row of the step is rewritten (its positions repeat after a rejection)
    c1, w2 = S["cplan1"].view(T, 4), S["wplan2"].view(T, 4)
    assert c1[:ROWS, 2].tolist() == pos and (c1[ROWS:] == -1).all()
    assert w2[:ROWS, 0].tolist() == list(range(ROWS)) and (w2[ROWS:] == -1).all()


def test_steps_past_the_kernel_bounds_are_refused():
    assert I.step_refusal(ROWS, 1000, 64) is None
    assert I.step_refusal(ROWS, I.ILW, I.ILW // 32) is None
    assert "index scorer" in I.step_refusal(ROWS, I.ILW + 1, 1 << 20)
    assert "block table" in I.step_refusal(ROWS, 2049, 64)
    assert "whole requests" in I.step_refusal(ROWS + 1, 100, 64)
    assert "whole requests" in I.step_refusal(0, 100, 64)


def words(rows):
    sp = rows.pinned.numpy()
    return sp, sp.view(np.int32)


def test_the_sampling_rows_follow_the_request():
    rows = I.SamplingRows()
    rows.fill(["a"], [0.5], [0.9])
    sp, ints = words(rows)
    assert (sp[:ROWS, 0] == 2.0).all() and (sp[:ROWS, 4] == 2.0).all()
    assert np.allclose(sp[:ROWS, 1], 0.9) and not ints[:ROWS, 3].any()
    assert not ints[:ROWS, 5].any()  # no kernel q yet: the one-hot rule
    assert ints[ROWS:, 3].all() and (sp[ROWS:, 0] == 1.0).all()
    seed0 = ints[0, 2]
    rows.launched()
    rows.fill(["a"], [0.5], [0.9], out_slot=1)
    sp, ints = words(rows)
    assert ints[:ROWS, 5].all() and not ints[:ROWS, 6].any()
    assert ints[0, 2] != seed0 and ints[I.OUT_SLOT_ROW, 7] == 1
    rows.forget(["a"])
    rows.fill(["a"], [0.0], [0.9])
    sp, ints = words(rows)
    assert ints[:ROWS, 3].all() and (sp[:ROWS, 1] == 1.0).all() and not ints[:ROWS, 5].any()


def test_a_seeded_request_repeats_its_noise_and_moves_each_step():
    def run(warm):
        rows = I.SamplingRows()
        for _ in range(warm):
            rows.fill(["other"], [1.0], [1.0])
        out = []
        for _ in range(3):
            rows.fill(["a"], [1.0], [1.0], seeds=[1234])
            out.append((int(words(rows)[1][0, 2]), int(words(rows)[1][0, 7])))
        return out

    a, b = run(0), run(5)
    assert a == b and len(set(a)) == 3


def test_forced_acceptance_rides_the_bonus_row():
    rows = I.SamplingRows(forced=(3, 0.51))
    rows.fill(["a"], [1.0], [1.0])
    sp, ints = words(rows)
    assert ints[ROWS - 1, 5] == I.SIM_MAGIC and ints[ROWS - 1, 6] == 3 and sp[ROWS - 1, 7] == np.float32(0.51)
    assert ints[0, 5] == 0


def test_the_drafts_take_their_own_temperature():
    rows = I.SamplingRows()
    rows.fill(["a"], [0.8], [0.9], draft_temperatures=[0.68])  # draft_temperature_scale 0.85
    sp, _ = words(rows)
    assert np.allclose(sp[:ROWS, 0], 1 / 0.8) and np.allclose(sp[:ROWS, 4], 1 / 0.68)
    rows.fill(["a"], [0.0], [0.9], draft_temperatures=[0.0])  # a greedy request drafts greedily
    sp, ints = words(rows)
    assert (sp[:ROWS, 4] == 1.0).all() and ints[:ROWS, 3].all()
    with pytest.raises(I.MonoUnsupported, match="greedy drafts"):
        rows.fill(["a"], [0.8], [0.9], draft_temperatures=[0.0])


def test_the_sampling_words_are_staged_before_they_are_published():
    """`stage` computes a step's words and leaves the pinned buffer the
    previous launch may still read; `publish` writes them."""
    rows = I.SamplingRows()
    rows.fill(["a"], [0.5], [0.9])
    before = rows.pinned.clone()
    rows.stage(["a"], [0.25], [0.8])
    assert torch.equal(rows.pinned, before)
    rows.publish()
    assert not torch.equal(rows.pinned, before)
    assert float(rows.pinned[0, 0]) == 4.0 and abs(float(rows.pinned[0, 1]) - 0.8) < 1e-6
    # the same words as one `fill` of the same step
    other = I.SamplingRows()
    other.fill(["a"], [0.5], [0.9])
    other.fill(["a"], [0.25], [0.8])
    assert torch.equal(other.pinned, rows.pinned)
