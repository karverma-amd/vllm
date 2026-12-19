# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gfx1250 step's pointer tables over vLLM's caches (`tables`). Host-only:
stand-in modules with CPU tensors, the weight layouts stubbed (they have
their own tests), no launch."""

import importlib
from types import SimpleNamespace as NS

import pytest
import torch

pytest.importorskip("flydsl")

from vllm.models.deepseek_v41.amd.mono.gfx1250 import buffers as B  # noqa: E402
from vllm.models.deepseek_v41.amd.mono.gfx1250 import tables as TB  # noqa: E402
from vllm.models.deepseek_v41.amd.mono.gfx1250.kernels import dims as D  # noqa: E402

P = "vllm.models.deepseek_v41.amd.mono.gfx1250.kernels."
K = {n: importlib.import_module(P + n) for n in (
    "device attention front moe draft_ctx head sample_common sample markov tail step prep").split()}
M, ST, CX = K["step"], K["tail"], K["draft_ctx"]
NL, NDR = D.LAYERS, D.DRAFT_LAYERS
RATIOS = [0, 0] + [2] * 18 + [1] * 20 + [0] * NDR
KV_SOURCES, INDEX_SOURCES, CANDIDATES, ENGRAM = (2, 8, 14, 20), (2, 8, 14, 20, 26, 32), 20, (1, 14)
ES = M.ES
CONFIG = NS(compress_ratios=RATIOS, kv_source_layer_ids=KV_SOURCES,
            index_source_layer_ids=INDEX_SOURCES, candidate_source_layer_id=CANDIDATES)
BLOCKS = 4


def small(n=64, dtype=torch.uint8):
    return torch.zeros(n, dtype=dtype)


def cache(records, record):
    return NS(kv_cache=torch.zeros(BLOCKS, records, record, dtype=torch.uint8))


def model(kv_rec="fp4", main_records=64, index_fp4=False):
    record = TB.INDEX_RECORD_FP4 if index_fp4 else TB.INDEX_RECORD
    index = {s: NS(k_cache=cache(main_records, record)) for s in KV_SOURCES}
    for source in index.values():
        source.k_cache.rocm_natural_mxfp4 = index_fp4
    layers = []
    for i in range(NL + NDR):
        target = i < NL
        ratio = RATIOS[i] if target else 0
        attn = NS(
            layer_id=i, compress_ratio=ratio, indexer=None, compressor=None,
            rotary_emb=NS(cos_sin_cache=torch.zeros(256, D.RCS)),
            swa_cache_layer=cache(32, TB.WINDOW_RECORD[kv_rec]),
        )
        if target and i in INDEX_SOURCES:
            attn.indexer = index.get(i) or NS(k_cache=None)
        if target and i in KV_SOURCES:
            attn.kv_cache = torch.zeros(BLOCKS, main_records, TB.MAIN_RECORD[kv_rec], dtype=torch.uint8)
            attn.compressor = NS(state_cache=NS(kv_cache=torch.zeros(BLOCKS, D.RING, 2 * D.KV_DIM)))
        quant = NS(mxfp4_backend="flydsl")
        ffn = NS(experts=NS(routed_experts=NS(quant_method=quant)), shared_experts=NS())
        layers.append(NS(attn=attn, ffn=ffn, engram=engram(ENGRAM.index(i)) if target and i in ENGRAM else None))
    return NS(layers=layers[:NL], norm=NS(), engram_hash=hash_state()), NS(layers=layers[NL:], norm=NS())


def engram(index, rank=0, rows=16):
    """An Engram layer's module: this rank's shard of its table (FP8 rows, a scale a 32 of them)."""
    table = NS(
        weight=torch.empty(rows, TB.ENGRAM_ROW, dtype=torch.float8_e4m3fn),
        weight_scale_inv=torch.zeros(rows, TB.ENGRAM_ROW // 32, dtype=torch.uint8),
        cpu_offload=False, packed_fp4=False, dp_size=1, peer_rows=0,
        part_n_hash_cols=ES.HPR, head_start=rank * ES.HPR, vocab_start_idx=1000 * (index + 1),
    )
    return NS(embed_tokens=table, layer_hash_index=index)


def hash_state():
    """vLLM's `NgramHashState`: a multiplier a (layer, lookback), a size and an offset a (layer, column)."""
    return NS(
        multipliers=torch.arange(2 * ES.NGR, dtype=torch.int64).view(2, ES.NGR) * 2 + 1,
        primes=torch.arange(2 * ES.NCOL).view(2, ES.NGR - 1, ES.NHC) + 100,
        offsets=torch.arange(2 * ES.NCOL).view(2, ES.NCOL) * 10,
        lookback_depth=ES.NGR - 1, token_map=torch.arange(64, dtype=torch.int32), pad_id=5,
    )


@pytest.fixture
def stub_weights(monkeypatch):
    names = {
        "layer_row": "wqkv wqkv_s wqb wqb_s woa woa_s wob wob_s qnw kvnw sink fnh fnl hsc hbs nw gate gatef "
                     "gbias afnh afnl ahsc ahbs anw",
        "attention_front": "afnh afnl ahsc ahbs anw",
        "routed_experts": "mw13 ms13 mw2 ms2",
        "indexer": "iqw iqws iww",
        "compressor": "cwkv cnw cape cwk cknw",
        "engram": "engw engws enggw",
        "tail": "emb hw mw1 mw2 mpw mps mnw wkv0 wkv1 wkv2 wks0 wks1 wks2 knw0 knw1 knw2",
    }
    for fn, keys in names.items():
        monkeypatch.setattr(TB.W, fn, lambda *a, _k=keys, **kw: {k: small() for k in _k.split()})
    monkeypatch.setattr(TB.W, "shared_plane", lambda *a: small())
    monkeypatch.setattr(TB.W, "noise_row", lambda *a: small())


def scratch():
    names = {k for k, r in {**B.FPTRS_ROLE, **B.ATAB_ROLE, **B.TPTRS_ROLE, **B.CTPTRS_ROLE}.items() if r == B.SCRATCH}
    return {k: small(ES.NSLOT * ES.LW * 8 if k == "englook" else 64) for k in names}


def tables(target, draft, kv_rec="fp4", index_fp4=False):
    return TB.StepTables(K, target, NS(), draft, CONFIG, scratch(), [0x1000 * (r + 1) for r in range(D.TP)],
                         0, None, kv_rec, "flydsl", 0, index_fp4=index_fp4)


def block_tables(words=8):
    return ([torch.zeros(D.MAX_REQ, words, dtype=torch.int32) for _ in range(NL + NDR)],
            {s: torch.zeros(D.MAX_REQ, words, dtype=torch.int32) for s in KV_SOURCES})


def row(t, Ly):
    return dict(zip(M.LKEYS, t.rows[Ly]))


def test_the_layer_plans_follow_the_checkpoint_topology():
    plans = TB.layer_plans(RATIOS, KV_SOURCES, INDEX_SOURCES, CANDIDATES, ENGRAM)
    assert [p.lflags for p in plans[:3]] == [128 | 512, 0, 1 | 8 | 2]  # Engram next: its lookup and kv at the entry
    assert plans[13].lflags == 128 | 512
    assert plans[20].lflags == 1 | 8 | 2 | 4 | 32  # ratio 1 source, the candidates' producer
    assert plans[26].lflags == 1 | 8 | 64 and plans[26].kv_owner == 20 and plans[26].topk_owner == 26
    assert plans[19].lflags == 0 and (plans[19].kv_owner, plans[19].topk_owner) == (14, 14)
    assert plans[39].topk_owner == 32
    with pytest.raises(TB.MonoUnsupported, match="another ratio"):
        TB.layer_plans(RATIOS, KV_SOURCES, (2, 8, 14), CANDIDATES, ENGRAM)


@pytest.mark.parametrize("kv_rec", ["fp8", "fp4"])
def test_the_rows_address_vllm_caches(stub_weights, kv_rec):
    target, draft = model(kv_rec)
    t = tables(target, draft, kv_rec)
    assert len(t.rows) == NL + NDR + 2 and all(len(r) == len(M.LKEYS) for r in t.rows)
    assert t.fptab.numel() == len(M.FPTRS) + len(M.ATAB) + len(t.rows) * len(M.LKEYS)
    assert not any(v == 0 for v in t.tp.tolist())
    r5, a5 = row(t, 5), target.layers[5].attn
    assert r5["wkv"] == a5.swa_cache_layer.kv_cache.data_ptr()
    assert r5["wstr"] == 32 * TB.WINDOW_RECORD[kv_rec]
    assert r5["rcos"] == a5.rotary_emb.cos_sin_cache.data_ptr()
    # a consuming layer reads its sources: layer 2's compressed cache and selection
    assert r5["mkv"] == target.layers[2].attn.kv_cache.data_ptr()
    assert (r5["mstr"], r5["msh"]) == (64 * TB.MAIN_RECORD[kv_rec], 6)
    assert r5["ksel"] == t.irow[2].data_ptr() and r5["knsel"] == t.step["ibound2"].data_ptr()
    assert r5["ibat"] == 0 and r5["lflags"] == 0  # it runs no scorer
    r2, a2 = row(t, 2), target.layers[2].attn
    assert r2["iplane"] == r2["cplane"] == a2.indexer.k_cache.kv_cache.data_ptr()
    assert (r2["istr"], r2["irpp"], r2["cprow"], r2["crpp"]) == (64 * TB.INDEX_RECORD, 64, 64, 64)
    state = a2.compressor.state_cache.kv_cache
    assert r2["ckv"] == state.data_ptr() and r2["cscore"] == state.data_ptr() + 4 * D.KV_DIM
    assert r2["cstate"] == D.RING * 2 * D.KV_DIM * 4
    assert r2["slots"] == t.step["slots2"].data_ptr() != row(t, 8)["slots"]
    # ratio 1 keeps no ring; a REINDEX layer scores its kv source's keys
    assert row(t, 20)["cstate"] == 0
    assert row(t, 26)["iplane"] == target.layers[20].attn.indexer.k_cache.kv_cache.data_ptr()
    assert row(t, 26)["isel"] == t.isel[26].data_ptr()
    # window-only layers and the draft's: the step's window keys
    assert row(t, 0)["ksel"] == t.step["ksel"].data_ptr() and row(t, 0)["mkv"] == 0
    assert row(t, NL + 1)["ksel"] == t.step["ksel_d"].data_ptr() + B.T_MAX * 512 * 16
    assert [row(t, Ly)["lflags"] & 16 for Ly in range(NL - 5, NL)] == [0, 16, 16, 16, 0]
    # the row before an Engram layer holds its weights; the entry looks its rows up (no staged embeddings)
    assert row(t, 0)["engw"] == t.engram[1]["engw"].data_ptr() and row(t, 0)["engemb"] == 0
    assert row(t, 1)["engw"] == 0
    # the entries: layer 0's and draft layer 0's caches, no layer flags (their rows' switch bits only)
    for entry, block in ((TB.ENTRY_TARGET, 0), (TB.ENTRY_DRAFT, NL)):
        assert row(t, entry)["wkv"] == row(t, block)["wkv"]
        assert row(t, entry)["lflags"] == 0


def test_an_mxfp4_indexer_cache_is_bound_for_an_index_fp4_build(stub_weights):
    """`indexer_kv_dtype="mxfp4"` on gfx1250: 68-byte keys in aiter's natural
    order. The rows carry the same block geometry as for the FP8 tiles (the
    kernel's `fp4_row` addresses a key from `iplane`, `istr` and `msh`)."""
    target, draft = model("fp8", index_fp4=True)
    assert TB.index_keys_fp4(target) and not TB.index_keys_fp4(model("fp8")[0])
    t = tables(target, draft, "fp8", index_fp4=True)
    r2, a2 = row(t, 2), target.layers[2].attn
    assert r2["iplane"] == r2["cplane"] == a2.indexer.k_cache.kv_cache.data_ptr()
    assert (r2["istr"], r2["irpp"], r2["cprow"], r2["crpp"]) == (64 * TB.INDEX_RECORD_FP4, 64, 64, 64)
    assert r2["iscale"] == 0 and r2["msh"] == 6  # no separate scale plane: the codes follow a block's rows
    assert TB.INDEX_RECORD_FP4 == 68
    # a build and a cache of two formats are refused, either way round
    with pytest.raises(TB.MonoUnsupported, match="132-byte records"):
        tables(target, draft, "fp8")
    with pytest.raises(TB.MonoUnsupported, match="68-byte records"):
        tables(*model("fp8"), "fp8", index_fp4=True)
    target.layers[8].attn.indexer.k_cache.rocm_natural_mxfp4 = False
    with pytest.raises(TB.MonoUnsupported, match="two formats"):
        TB.index_keys_fp4(target)


def test_a_step_binds_its_block_tables_once(stub_weights):
    target, draft = model()
    t = tables(target, draft)
    wins, mains = block_tables()
    assert t.bind_step(wins, mains) and not t.bind_step(wins, mains)
    assert (row(t, 7)["wbt"], row(t, 7)["wbts"]) == (wins[7].data_ptr(), 8)
    assert row(t, TB.ENTRY_DRAFT)["wbt"] == wins[NL].data_ptr()
    assert (row(t, 26)["btab"], row(t, 26)["bstride"]) == (mains[20].data_ptr(), 8)
    ctx = dict(zip(CX.CTPTRS, t.ctxtab.tolist()))
    assert ctx["wd1"] == draft.layers[1].attn.swa_cache_layer.kv_cache.data_ptr()
    assert ctx["ws1"] == wins[NL + 1].data_ptr()
    assert t.step["ctx_geom"].tolist() == [32 * TB.WINDOW_RECORD["fp4"]] * 3 + [8] * 3
    at = len(M.FPTRS) + len(M.ATAB) + 7 * len(M.LKEYS) + M.LKEYS.index("wbt")
    assert t.fptab[at].item() == wins[7].data_ptr()
    # a moved table (vLLM rebuilt its metadata) is bound again
    wins[7] = torch.zeros(D.MAX_REQ, 16, dtype=torch.int32)
    assert t.bind_step(wins, mains) and row(t, 7)["wbts"] == 16
    wins[3] = wins[3].long()
    with pytest.raises(TB.MonoUnsupported, match="layer 3 window block table"):
        t.bind_step(wins, mains)


def test_the_address_map_places_a_cache_address(stub_weights):
    target, draft = model()
    t = tables(target, draft)
    cache = target.layers[8].attn.indexer.k_cache.kv_cache
    inside = cache.data_ptr() + 100
    hits = [name for lo, hi, name in t.address_map() if lo <= inside < hi]
    assert hits == [f"cache.index[8] {tuple(cache.shape)} torch.uint8"]
    names = [name.split()[0] for _, _, name in t.address_map()]
    assert {"tp.xh", "fp.kmeta", "sel[2]", "cache.window[42]", "cache.state[2]"} <= set(names)
    assert "cache.state[20]" not in names  # ratio 1 keeps no ring


def test_a_cache_the_kernel_cannot_address_is_refused(stub_weights):
    target, draft = model("fp8")
    with pytest.raises(TB.MonoUnsupported, match="528-byte records"):
        tables(target, draft, "fp4")
    target, draft = model(main_records=48)
    with pytest.raises(TB.MonoUnsupported, match="not a power of two"):
        tables(target, draft)
    target, draft = model()
    c = target.layers[4].attn.swa_cache_layer
    c.kv_cache = torch.zeros(BLOCKS * 32 * D.REC_WIN_V41 + 8, dtype=torch.uint8)[8:].view(BLOCKS, 32, -1)
    with pytest.raises(TB.MonoUnsupported, match="not 16-byte aligned"):
        tables(target, draft)
    target, draft = model()
    target.layers[9].attn.compress_ratio = 1
    with pytest.raises(TB.MonoUnsupported, match="layer 9 is not the checkpoint's topology"):
        tables(target, draft)


def test_the_entry_looks_engram_up_in_this_ranks_shard(stub_weights):
    target, draft = model()
    sc = scratch()
    t = TB.StepTables(K, target, NS(), draft, CONFIG, sc, [0x1000 * (r + 1) for r in range(D.TP)],
                      0, None, "fp4", "flydsl", 0)
    look = sc["englook"].view(torch.int64).view(ES.NSLOT, ES.LW)
    hs = target.engram_hash
    for slot, layer in enumerate(ENGRAM):
        table = target.layers[layer].engram.embed_tokens
        assert look[slot, ES.LW_MULT : ES.LW_MULT + ES.NGR].tolist() == hs.multipliers[slot].tolist()
        assert look[slot, ES.LW_SIZE : ES.LW_SIZE + ES.NCOL].tolist() == hs.primes[slot].flatten().tolist()
        assert look[slot, ES.LW_OFF : ES.LW_OFF + ES.NCOL].tolist() == hs.offsets[slot].tolist()
        assert (int(look[slot, ES.LW_PAD]), int(look[slot, ES.LW_ROW0])) == (5, 1000 * (slot + 1))
        assert int(look[slot, ES.LW_WP]) == table.weight.data_ptr()
        assert int(look[slot, ES.LW_SP]) == table.weight_scale_inv.data_ptr()
        assert int(look[slot, ES.LW_SNAP]) == t.step["snap"].data_ptr()
    assert t.step["snap"].numel() == B.T_MAX * ES.NGR and t.lookup["depth"] == 3


@pytest.mark.parametrize(
    ("change", "why"),
    [
        (lambda tab: setattr(tab, "cpu_offload", True), "host memory"),
        (lambda tab: setattr(tab, "head_start", ES.HPR), "columns"),
        (lambda tab: setattr(tab, "weight", torch.zeros(16, 128, dtype=torch.uint8)), "Engram table"),
    ],
)
def test_an_engram_table_the_entry_cannot_read_is_refused(stub_weights, change, why):
    target, draft = model()
    change(target.layers[ENGRAM[1]].engram.embed_tokens)
    with pytest.raises(TB.MonoUnsupported, match=why):
        tables(target, draft)
