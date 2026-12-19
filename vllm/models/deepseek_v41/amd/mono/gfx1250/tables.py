# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) pull request 4540 at
# e136fee24, MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/gfx1250/tables.py
"""The step kernel's pointer tables, from vLLM's loaded model and caches.

- `fptab`: `step.FPTRS`, then `step.ATAB`, then one `step.LKEYS` row a layer:
  the 40 target layers, the 3 draft layers, the draft entry's row (draft
  layer 0's attention front) and the target entry's (layer 0's);
- `tp`: `tail.TPTRS` (head, sampling, verify, draft head, Markov);
- `ctxtab`: `draft_ctx.CTPTRS` (the draft context KV), its address in `fptab`.

Every pointer is the address of a tensor this object keeps (weights and step
buffers) or of one of vLLM's caches and block tables. The weights and caches
are bound once (`StepTables`); the block tables are vLLM's per-step metadata,
bound by `bind_step`, which refills the device tables only when an address or
a stride changed.

The kernel is built with `kv_rec` (`step.build`): "fp8" for vLLM's fp8_ds_mla
caches, "fp4" for its nvfp4_ds_mla family; and with `index_fp4` for an MXFP4
indexer K cache (`index_keys_fp4`), else for vLLM's FP8 one. A cache of another
record, an unaligned base or stride, or a block size that is not a power of
two raises `MonoUnsupported`.
"""

from dataclasses import dataclass

import torch

from . import buffers
from . import weights as W
from .kernels import dims as D
from .weights import MonoUnsupported

NL, NDR = D.LAYERS, D.DRAFT_LAYERS
T = buffers.T_MAX
ILW = buffers.ILW  # the scorer's row width: the widest index bound of a step
CTX_TAPS = (NL - 4, NL - 3, NL - 2)  # rows whose outputs feed the draft context
ENTRY_DRAFT, ENTRY_TARGET = NL + NDR, NL + NDR + 1
# lflags (`step.py`): bit 0 a selecting layer's body, 1 compressor, 2 ratio 1,
# 3 indexer, 4 draft-context tap, 5 produces the candidate blocks, 6 scores
# candidates, 7 the next layer has Engram, 9 the target entry runs that
# Engram's lookup and kv (`step.ENG_ENTRY`: every Engram layer's, here)
F_BODY, F_COMP, F_RATIO1, F_INDEX, F_TAP, F_CAND, F_REINDEX, F_ENGRAM, F_ENTRY = (
    1, 2, 4, 8, 16, 32, 64, 128, 512,
)
ENGRAM_ROW = 256  # an Engram table row's FP8 bytes (a UE8M0 scale a 32 of them follows in the scale table)
WINDOW_RECORD = {"fp8": D.REC + 8, "fp4": D.REC_WIN_V41}
MAIN_RECORD = {"fp8": D.REC + 8, "fp4": D.REC_MAIN_FP4}
INDEX_RECORD = D.INDEX_DIM + 4  # an FP8 index key and its fp32 scale
INDEX_RECORD_FP4 = D.INDEX_DIM // 2 + D.INDEX_DIM // 32  # an MXFP4 index key: its E2M1 bytes and 4 UE8M0 codes
ALIGN = 16  # the kernel's widest store into a cache
# row entries that are 0 when a layer has none: the values, and the pointers
# the kernel tests (a non-zero `ibat` runs the scorer) or never reads there
ZERO_KEYS = frozenset(
    k for k, role in buffers.LKEYS_ROLE.items() if role == buffers.VALUE
) | frozenset("engw engws enggw engemb ibat iscale kwd kws kmd kms mkv".split())  # (engemb: the entry looks up)


@dataclass(frozen=True)
class LayerPlan:
    """What a target layer's row asks of the kernel, from the checkpoint's
    layer topology."""

    ratio: int  # 0: sliding window only
    selects: bool  # an index source: scores and selects its own keys
    compresses: bool  # a kv source: writes compressed and index records
    topk_owner: int | None  # the index source whose selection it reads
    kv_owner: int | None  # the kv source whose compressed cache it reads
    produces_candidates: bool
    scores_candidates: bool
    engram_next: bool

    @property
    def lflags(self) -> int:
        f = 0
        if self.selects:
            f |= F_BODY | F_INDEX
            if self.produces_candidates:
                f |= F_CAND
            elif self.scores_candidates:
                f |= F_REINDEX
            if self.compresses:
                f |= F_COMP | (F_RATIO1 if self.ratio == 1 else 0)
        if self.engram_next:
            f |= F_ENGRAM | F_ENTRY
        return f


def layer_plans(
    ratios, kv_sources, index_sources, candidate_source: int, engram_layers
) -> list[LayerPlan]:
    """The target layers' plans from the checkpoint's `compress_ratios`,
    `kv_source_layer_ids`, `index_source_layer_ids`,
    `candidate_source_layer_id` and `engram_layer_ids`. A layer reads the
    latest kv source and index source at or below it; index sources past the
    candidate source score its candidate blocks."""
    plans = []
    for i in range(NL):
        ratio = int(ratios[i])
        if not ratio:
            plans.append(
                LayerPlan(0, False, False, None, None, False, False, i + 1 in engram_layers)
            )
            continue
        kv_owner = max(s for s in kv_sources if s <= i)
        topk_owner = max(s for s in index_sources if s <= i)
        selects = i in index_sources
        plans.append(
            LayerPlan(
                ratio=ratio,
                selects=selects,
                compresses=i in kv_sources,
                topk_owner=topk_owner,
                kv_owner=kv_owner,
                produces_candidates=selects and i == candidate_source,
                scores_candidates=selects and 0 <= candidate_source < i,
                engram_next=i + 1 in engram_layers,
            )
        )
    for i, p in enumerate(plans):
        if p.ratio and plans[p.topk_owner].ratio != p.ratio:
            raise MonoUnsupported(f"layer {i} reads a selection of another ratio")
        if p.compresses and not p.selects:
            raise MonoUnsupported(f"layer {i} compresses without an indexer")
    return plans


def group_agree(ok: bool, group) -> bool:
    """Whether `ok` holds on every rank of the CPU process group `group`
    (None: one rank). Collective: every rank calls it at the same point."""
    if group is None:
        return ok
    flag = torch.tensor([int(ok)], dtype=torch.int32)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=group)
    return bool(flag.item())


def _log2(n: int, what: str) -> int:
    if n <= 0 or n & (n - 1):
        raise MonoUnsupported(f"{what} {n} is not a power of two")
    return n.bit_length() - 1


def cache_view(cache: torch.Tensor, record: int, what: str) -> tuple[int, int, int]:
    """`(address, block stride in bytes, records a block)` of a packed uint8
    cache `[blocks, records, record]`, refused unless the kernel can address
    it: bytes, that record, an aligned base and stride."""
    if (
        cache.dtype != torch.uint8
        or cache.ndim != 3
        or cache.shape[-1] != record
        or cache.stride(-1) != 1
        or cache.stride(1) != record
    ):
        raise MonoUnsupported(
            f"{what} {tuple(cache.shape)} {cache.dtype} strides {cache.stride()} "
            f"(the step is built for {record}-byte records)"
        )
    ptr, stride = cache.data_ptr(), cache.stride(0)
    if ptr % ALIGN or stride % ALIGN:
        raise MonoUnsupported(f"{what} at {ptr:#x}, block stride {stride}: not {ALIGN}-byte aligned")
    return ptr, stride, cache.shape[1]


def index_keys_fp4(target) -> bool:
    """Whether the target's indexer K caches hold MXFP4 keys in aiter's natural
    order (`indexer_kv_dtype="mxfp4"` on gfx1250: the cache layers'
    `rocm_natural_mxfp4`), which `step.build(index_fp4=True)` scores and
    writes; False for vLLM's FP8 tiles. Caches of both kinds are refused."""
    kinds = {
        bool(getattr(b.attn.indexer.k_cache, "rocm_natural_mxfp4", False))
        for b in target.layers
        if getattr(b.attn, "indexer", None) is not None and b.attn.indexer.k_cache is not None
    }
    if len(kinds) > 1:
        raise MonoUnsupported("indexer K caches of two formats")
    return kinds == {True}


def table_view(table: torch.Tensor, what: str) -> tuple[int, int]:
    """`(address, words a request)` of an int32 block table `[requests, blocks]`."""
    if table.dtype != torch.int32 or table.ndim != 2 or table.stride(1) != 1:
        raise MonoUnsupported(f"{what} {tuple(table.shape)} {table.dtype} strides {table.stride()}")
    return table.data_ptr(), table.stride(0)


def rope_table(rotary_emb) -> int:
    """The address of a layer's RoPE table: vLLM's `cos_sin_cache`, fp32
    `[positions][dims.RCS]` (the 32 cos, then the 32 sin)."""
    t = rotary_emb.cos_sin_cache
    if t.dtype != torch.float32 or t.ndim != 2 or t.shape[1] != D.RCS or not t.is_contiguous():
        raise MonoUnsupported(f"RoPE table {tuple(t.shape)} {t.dtype}")
    return t.data_ptr()


def sparam_default(rows: int, dev) -> torch.Tensor:
    """`[rows][8]` (`sample.SPW`): invT f32, top_p f32, seed i32, greedy i32 |
    invTd f32, hasq i32, qsrc i32, seed_acc i32 -- greedy rows (argmax, no q)
    until a step fills them."""
    sp = torch.zeros(rows, 8, dtype=torch.float32, device=dev)
    sp[:, 0], sp[:, 1], sp[:, 4] = 1.0, 1.0, 1.0
    sp.view(torch.int32)[:, 3] = 1
    return sp


class StepTables:
    """The bound tables of one TP rank.

    Args:
        K: the kernel modules by name (`step`, `tail`, `draft_ctx`, `markov`).
        target: the target's `DeepseekV4Model` (`layers`, `embed_tokens`, `norm`).
        lm_head: the target's LM head.
        draft: the DSpark `DSparkDeepseekV4Model`.
        text_config: the checkpoint's text config (layer topology).
        scratch: the runner's scratch buffers by name (`buffers.scratch_bytes`).
        recv: the TP ranks' receive buffer addresses.
        rank: this rank in the TP group.
        tp_group: the TP device process group (the weight gathers are collective).
        kv_rec: "fp8" or "fp4", the build's KV format.
        flydsl_backend: `Mxfp4MoeBackend.AITER_FLYDSL_MXFP4_BF16`.
        noise_token_id: the DSpark noise token (`get_parallel_drafting_token_id`).
        cpu_group: the TP CPU process group, None for one rank. The checks of
            what differs between ranks (cache addresses and strides) are
            agreed over it before the first collective gather, so every rank
            raises or none does.
        index_fp4: the build's index key format (`index_keys_fp4`).
    """

    def __init__(
        self, K, target, lm_head, draft, text_config, scratch, recv, rank, tp_group,
        kv_rec, flydsl_backend, noise_token_id, cpu_group=None, index_fp4=False,
    ) -> None:
        M, ST, CX = K["step"], K["tail"], K["draft_ctx"]
        self.M, self.ST, self.CX = M, ST, CX
        self.kv_rec, self.recv, self.rank = kv_rec, list(recv), rank
        self.index_fp4 = bool(index_fp4)
        dev = next(iter(scratch.values())).device
        self.dev = dev
        why = None
        try:
            self._bind_local(target, draft, text_config)
        except MonoUnsupported as err:
            why = err
        if not group_agree(why is None, cpu_group):
            raise MonoUnsupported(str(why) if why else "another TP rank cannot bind the step tables")
        layers, dlayers = self.layers, self.dlayers
        engram_layers = self.engram_layers
        full = [i for i in self.selecting if not self.plans[i].scores_candidates]
        # the anchored-selection slots of the layers that select over every key: layer // 6, distinct
        if sorted(i // 6 for i in full) != list(range(len(full))) or len(full) > M.TK.MF_SLOTS:
            raise MonoUnsupported(f"selecting layers {full}")

        def z32(n, fill=0):
            return torch.full((n,), fill, dtype=torch.int32, device=dev)

        self.dummy = torch.zeros(1 << 20, dtype=torch.uint8, device=dev)
        # STEP buffers, filled a step (`inputs`), sized for the widest step
        self.step = {
            "kmeta": z32(T * 4),
            "knsel": z32(T),
            "ksel": z32(T * 512 * 4),  # 16 B a slot {real, tag, prow, tag}
            "rpos": torch.zeros(T, dtype=torch.int64, device=dev),
            "kmeta_d": z32(T * 4),
            "rpos_d": torch.zeros(T, dtype=torch.int64, device=dev),
            "ksel_d": z32(NDR * T * 512 * 4),
            "knsel_d": z32(T),
            "dids": z32(buffers.TD_MAX),
            "ctx_rcos": torch.zeros(T * 32, dtype=torch.float32, device=dev),
            "ctx_rsin": torch.zeros(T * 32, dtype=torch.float32, device=dev),
            "ctx_geom": z32(2 * NDR),  # the draft caches' block bytes, then their block tables' words a request
            "tids": z32(T),
            "sparam": sparam_default(T, dev),
            "ibat": z32(T, -1),
            "ibound1": z32(T),
            "ibound2": z32(T),
            "cplan1": z32(T * 4, -1),
            "cplan2": z32(T * 4, -1),
            "wplan1": z32(T * 4, -1),
            "wplan2": z32(T * 4, -1),
            # names the kernel's tables hold for the product's ring pool: not read over vLLM's caches
            "kvw": z32(T, -1),
            "kvw_d": z32(T, -1),
            "dgeom": z32(64),
            # Engram's lookback snapshot [row][n-gram]: the entry hashes it (`inputs.engram_snapshot`)
            "snap": torch.zeros(T * M.ES.NGR, dtype=torch.int64, device=dev),
        }
        look = self._look_words.clone()
        look[:, M.ES.LW_SNAP] = self.step["snap"].data_ptr()
        scratch["englook"].view(torch.int64)[: look.numel()].copy_(look.view(-1))
        for i in self.owners:  # each kv source's state blocks (a request each)
            self.step[f"slots{i}"] = z32(D.MAX_REQ)
        # STATE: the draft distribution of the last kernel step, read by the next verification
        self.state = {
            "qlog": torch.zeros(D.MAX_REQ * D.DSPARK_W * K["markov"].VR, dtype=torch.float32, device=dev),
            "qids": z32(D.MAX_REQ * D.DSPARK_W, -1),
        }
        # the selecting layers' scorer outputs and selections
        self.isel = {i: z32((T + 1) * 512, -1) for i in self.selecting}
        self.irow = {i: z32((T + 1) * 512 * 4) for i in self.selecting}  # a selected key: 16 B {real, tag, prow, tag}
        self.ilog = torch.zeros((T + 1) * ILW, dtype=torch.float32, device=dev)
        self.ibmax = torch.zeros((T + 1) * (ILW // 8), dtype=torch.float32, device=dev)
        self.icand = z32((T + 1) * 2048)

        # ---- weights
        self.idx_w = {i: W.indexer(layers[i].attn.indexer) for i in self.selecting}
        self.comp_w = {i: W.compressor(layers[i].attn) for i in self.owners}
        self.engram = {}
        for k in engram_layers:
            self.engram[k] = W.engram(layers[k].engram, tp_group)
        rows = [
            W.layer_row(layers[i], layers[i + 1] if i + 1 < NL else None, None if i + 1 < NL else target.norm)
            for i in range(NL)
        ] + [
            W.layer_row(dlayers[j], dlayers[j + 1] if j + 1 < NDR else None, None if j + 1 < NDR else draft.norm)
            for j in range(NDR)
        ]
        dentry = W.attention_front(dlayers[0])  # the draft entry: draft layer 0's attention front
        tentry = W.attention_front(layers[0])  # the target entry: layer 0's
        blocks = layers + dlayers
        experts = [
            W.routed_experts(
                b.ffn.experts.routed_experts,
                getattr(b.ffn.experts.routed_experts.quant_method, "mxfp4_backend", None),
                flydsl_backend,
            )
            for b in blocks
        ]
        shared = [W.shared_plane(b.ffn.shared_experts) for b in blocks]
        tail = W.tail(target, lm_head, draft, tp_group, rank)
        tail["noise"] = W.noise_row(tail["emb"], int(noise_token_id))
        self.keep = [rows, dentry, tentry, experts, shared, tail, self.idx_w, self.comp_w, self.engram]

        # ---- fp: FPTRS, ATAB
        src = dict(scratch)
        src.setdefault("tpep", torch.zeros(16, dtype=torch.uint8, device=dev))  # the step epoch word
        src.update(rows[0])
        src.update(shplane=shared[0], emb=tail["emb"], noise=tail["noise"])
        src.update({k: v for k, v in self.step.items() if not k.startswith("ctx_")})
        # the layer-to-layer state: a layer's FFN front reads the gates the previous attention front wrote
        src.update(pre=scratch["anpre"], post=scratch["anpost"], comb=scratch["ancomb"], R=scratch["aRout"])
        # (ATAB names of the product's ring pool and bf16 RoPE tables: not read over vLLM's caches)
        src.update(kv=self.dummy, rcos=self.dummy, rsin=self.dummy)
        self.ctx_src = {
            **{k: scratch[k] for k in ("aux8", "auxs", "hpre", "hpref", "h8", "hs", "kvp")},
            **{k: tail[k] for k in ("mpw", "mps", "mnw")},
            **{f"{p}{j}": tail[f"{p}{j}"] for p in ("wkv", "wks", "knw") for j in range(NDR)},
            "rcos": self.step["ctx_rcos"],
            "rsin": self.step["ctx_rsin"],
            "roff": self.step["ctx_geom"],
            "rpos": self.step["rpos"],
            "kmeta": self.step["kmeta"],
            "kvw": self.step["kvw"],
            "ring": self.dummy,
        }
        self.ctxtab = torch.zeros(len(CX.CTPTRS), dtype=torch.int64, device=dev)
        src["ctxtab"] = self.ctxtab
        tsrc = dict(scratch)
        tsrc.update(
            hw=tail["hw"], mw1=tail["mw1"], mw2=tail["mw2"], dids=self.step["dids"],
            sparam=self.step["sparam"], **self.state,
        )
        miss = [k for k in M.FPTRS if k not in src] + [k for k in ST.TPTRS if k not in tsrc]
        miss += [k for k in M.ATAB if k not in src and not k.startswith("recv")]
        miss += [k for k in CX.CTPTRS if k not in self.ctx_src and k[:2] not in ("wd", "ws")]
        if miss:
            raise MonoUnsupported(f"step tables: no buffer for {miss[:6]}")
        self.src, self.tsrc = src, tsrc
        self.rows = [self._row(rows[Ly], experts[Ly], shared[Ly], Ly) for Ly in range(NL + NDR)]
        self.rows.append(self._row({**rows[NL], **dentry}, experts[NL], shared[NL], ENTRY_DRAFT))
        self.rows.append(self._row({**rows[0], **tentry}, experts[0], shared[0], ENTRY_TARGET))
        self.fptab = torch.zeros(
            len(M.FPTRS) + len(M.ATAB) + len(self.rows) * len(M.LKEYS), dtype=torch.int64, device=dev
        )
        self.tp = torch.tensor([tsrc[k].data_ptr() for k in ST.TPTRS], dtype=torch.int64, device=dev)
        self._tables_key = None  # the block tables last bound (`bind_step`)
        self._ctx_tables = [0] * NDR
        self._fill()

    # ------------------------------------------------------------ this rank's checks
    def _bind_local(self, target, draft, text_config) -> None:
        """The topology and vLLM's caches and RoPE tables (bound once: their
        tensors stay put). No collective: a rank may fail here alone."""
        layers = list(target.layers)
        dlayers = list(draft.layers)
        if len(layers) != NL or len(dlayers) != NDR:
            raise MonoUnsupported(f"{len(layers)} target layers, {len(dlayers)} draft layers")
        self.layers, self.dlayers = layers, dlayers
        engram_layers = self.engram_layers = [i for i in range(NL) if getattr(layers[i], "engram", None) is not None]
        self.plans = layer_plans(
            text_config.compress_ratios,
            text_config.kv_source_layer_ids,
            text_config.index_source_layer_ids,
            text_config.candidate_source_layer_id,
            engram_layers,
        )
        for i, plan in enumerate(self.plans):
            a = layers[i].attn
            if (
                a.compress_ratio != plan.ratio
                or (a.indexer is not None) != plan.selects
                or (a.compressor is not None) != plan.compresses
            ):
                raise MonoUnsupported(f"layer {i} is not the checkpoint's topology")
        self.selecting = [i for i, p in enumerate(self.plans) if p.selects]
        self.owners = [i for i, p in enumerate(self.plans) if p.compresses]
        self.ropes = [rope_table(b.attn.rotary_emb) for b in layers + dlayers]
        self.caches = self._bind_caches()
        self._look_words = self._bind_engram(target)

    def _bind_engram(self, target) -> torch.Tensor:
        """The target entry's Engram lookup inputs, `engram.LW` int64 words a
        slot (an Engram layer): the layer's hash constants (multipliers,
        column sizes and offsets, pad id) and this rank's shard of its table
        (its FP8 rows, their scales, its first row). The entry hashes the
        step's lookback snapshot and reads the rows itself; `self.lookup` is
        what the snapshot is made from (`inputs.engram_snapshot`)."""
        from vllm.models.deepseek_v41.common.mm_preprocess import IMAGE_SENTINEL_BASE_ID

        ES, lids = self.M.ES, self.engram_layers
        hs = getattr(target, "engram_hash", None)
        if hs is None or [k - 1 for k in lids] != list(self.M.ENG_ROWS) or len(lids) != ES.NSLOT:
            raise MonoUnsupported(f"Engram layers {lids} (the step's entry serves the layers after rows {self.M.ENG_ROWS})")
        if (
            tuple(hs.multipliers.shape[1:]) != (ES.NGR,)
            or tuple(hs.primes.shape[1:]) != (ES.NGR - 1, ES.NHC)
            or tuple(hs.offsets.shape[1:]) != (ES.NCOL,)
            or hs.lookback_depth < ES.NGR - 1
            or hs.token_map.dtype != torch.int32
        ):
            raise MonoUnsupported(
                f"Engram hashing: {tuple(hs.primes.shape[1:])} columns of {tuple(hs.multipliers.shape[1:])}-grams, "
                f"lookback {hs.lookback_depth}"
            )
        self.lookup = {
            "token_map": hs.token_map, "pad_id": int(hs.pad_id), "depth": int(hs.lookback_depth),
            "dead_token": IMAGE_SENTINEL_BASE_ID,
        }
        self.engram_tables = {}
        words = torch.zeros(ES.NSLOT, ES.LW, dtype=torch.int64)
        for slot, k in enumerate(lids):
            op = self.layers[k].engram
            tab, i = op.embed_tokens, op.layer_hash_index
            rows, scales = tab.weight.data, tab.weight_scale_inv.data
            if tab.cpu_offload or tab.packed_fp4 or tab.dp_size != 1 or tab.peer_rows:
                raise MonoUnsupported(
                    f"layer {k} Engram table: host memory, MXFP4 rows or a DP-shared table "
                    "(the step's entry reads this rank's FP8 shard on its device)"
                )
            if (
                rows.dtype != torch.float8_e4m3fn
                or scales.dtype != torch.uint8
                or tuple(rows.shape[1:]) != (ENGRAM_ROW,)
                or tuple(scales.shape) != (rows.shape[0], ENGRAM_ROW // 32)
                or not (rows.is_contiguous() and scales.is_contiguous())
                or tab.part_n_hash_cols != ES.HPR
                or tab.head_start != self.rank * ES.HPR
            ):
                raise MonoUnsupported(
                    f"layer {k} Engram table {tuple(rows.shape)} {rows.dtype}, scales {tuple(scales.shape)}, "
                    f"columns {tab.head_start} .. +{tab.part_n_hash_cols}"
                )
            self.engram_tables[k] = (rows, scales)
            words[slot, ES.LW_MULT : ES.LW_MULT + ES.NGR] = hs.multipliers[i].cpu().to(torch.int64)
            words[slot, ES.LW_SIZE : ES.LW_SIZE + ES.NCOL] = hs.primes[i].reshape(-1).cpu().to(torch.int64)
            words[slot, ES.LW_OFF : ES.LW_OFF + ES.NCOL] = hs.offsets[i].cpu().to(torch.int64)
            words[slot, ES.LW_PAD] = int(hs.pad_id)
            words[slot, ES.LW_ROW0] = int(tab.vocab_start_idx)
            words[slot, ES.LW_WP] = rows.data_ptr()
            words[slot, ES.LW_SP] = scales.data_ptr()
        return words

    # ------------------------------------------------------------ vLLM's caches
    def _bind_caches(self) -> dict:
        """Each layer's sliding-window cache, each kv source's compressed,
        index and state caches: addresses and geometry."""
        kv_rec = self.kv_rec
        caches = {"win": [], "main": {}, "index": {}, "state": {}}
        for b in self.layers + self.dlayers:
            ptr, stride, n = cache_view(
                b.attn.swa_cache_layer.kv_cache, WINDOW_RECORD[kv_rec],
                f"layer {b.attn.layer_id} sliding-window cache",
            )
            if n != 1 << D.WBLK_SH:
                raise MonoUnsupported(f"sliding-window cache blocks of {n} tokens")
            caches["win"].append((ptr, stride))
        for i in self.owners:
            a = self.layers[i].attn
            ptr, stride, n = cache_view(a.kv_cache, MAIN_RECORD[kv_rec], f"layer {i} compressed cache")
            caches["main"][i] = (ptr, stride, _log2(n, f"layer {i} compressed records a block"))
            iptr, istride, keys = cache_view(
                a.indexer.k_cache.kv_cache, INDEX_RECORD_FP4 if self.index_fp4 else INDEX_RECORD,
                f"layer {i} indexer cache",
            )
            if keys != n or keys % 16:
                raise MonoUnsupported(f"layer {i} indexer cache blocks of {keys} keys ({n} records)")
            caches["index"][i] = (iptr, istride, keys)
            if self.plans[i].ratio == 2:
                state = a.compressor.state_cache.kv_cache
                if (
                    state.dtype != torch.float32
                    or tuple(state.shape[1:]) != (D.RING, 2 * D.KV_DIM)
                    or state.stride(1) != 2 * D.KV_DIM
                    or state.stride(2) != 1
                ):
                    raise MonoUnsupported(f"layer {i} compressor state {tuple(state.shape)} {state.dtype}")
                caches["state"][i] = (state.data_ptr(), state.stride(0) * 4)
        return caches

    def _row(self, w, experts, shared, Ly) -> list[int]:
        """One LKEYS row (pointers and values): the layer's weights, planes,
        RoPE table, caches, and its selection, scorer and compressor entries.
        The block tables are bound a step (`bind_step`)."""
        M = self.M
        p = {k: v.data_ptr() for k, v in w.items()}
        p.update({k: v.data_ptr() for k, v in experts.items()})
        entry = Ly >= NL + NDR
        block = {ENTRY_DRAFT: NL, ENTRY_TARGET: 0}.get(Ly, Ly)  # the layer whose caches the row addresses
        wptr, wstride = self.caches["win"][block]
        p.update(
            shplane=shared.data_ptr(), rcos=self.ropes[block], rsin=self.ropes[block] + D.RCS // 2 * 4,
            wkv=wptr, wstr=wstride, lflags=0,
        )
        if block >= NL:  # a draft layer: window keys only
            j = block - NL
            p.update(
                ksel=self.step["ksel_d"].data_ptr() + j * T * 512 * 16,
                knsel=self.step["knsel_d"].data_ptr(),
            )
            return self._row_values(p, Ly)
        p.update(ksel=self.step["ksel"].data_ptr(), knsel=self.step["knsel"].data_ptr())
        if entry:
            return self._row_values(p, Ly)
        plan = self.plans[Ly]
        p["lflags"] = plan.lflags | (F_TAP if Ly in CTX_TAPS else 0)
        if plan.engram_next:
            p.update({k: v.data_ptr() for k, v in self.engram[Ly + 1].items()})
        if plan.ratio:
            mptr, mstride, msh = self.caches["main"][plan.kv_owner]
            p.update(
                ksel=self.irow[plan.topk_owner].data_ptr(),
                knsel=self.step[f"ibound{plan.ratio}"].data_ptr(),
                mkv=mptr, mstr=mstride, msh=msh,
            )
        if plan.selects:
            iptr, istride, keys = self.caches["index"][plan.kv_owner]
            p.update({k: v.data_ptr() for k, v in self.idx_w[Ly].items()})
            p.update(
                ibat=self.step["ibat"].data_ptr(),
                ibound=self.step[f"ibound{plan.ratio}"].data_ptr(),
                ilog=self.ilog.data_ptr(), ilw=ILW,
                isel=self.isel[Ly].data_ptr(), irow=self.irow[Ly].data_ptr(),
                ibmax=self.ibmax.data_ptr(), icand=self.icand.data_ptr(),
                # a selected key's slot: block * irpp + id % irpp (cprow = irpp, imain 0)
                iplane=iptr, istr=istride, irpp=keys, cprow=keys, imain=0,
            )
            if plan.compresses:
                p.update({k: v.data_ptr() for k, v in self.comp_w[Ly].items()})
                state = self.caches["state"].get(Ly)
                p.update(
                    cplan=self.step[f"cplan{plan.ratio}"].data_ptr(),
                    wplan=self.step[f"wplan{plan.ratio}"].data_ptr(),
                    ccap=T, wcap=T, slots=self.step[f"slots{Ly}"].data_ptr(),
                    cmain=0, crpp=keys, cplane=iptr,
                )
                if state is not None:  # ratio 2: the request's ring of raw [kv | score] rows
                    p.update(ckv=state[0], cscore=state[0] + D.KV_DIM * 4, cstate=state[1])
        return self._row_values(p, Ly)

    def _row_values(self, p: dict, Ly: int) -> list[int]:
        """The row in LKEYS order: an unset value or switch (`ZERO_KEYS`) is 0,
        any other unset pointer the zero buffer."""
        return [
            int(p[k]) if k in p else (0 if k in ZERO_KEYS else self.dummy.data_ptr())
            for k in self.M.LKEYS
        ]

    # ------------------------------------------------------------ a step's block tables
    def bind_step(self, window_tables, compressed_tables) -> bool:
        """This step's block tables: `window_tables[Ly]` the sliding-window
        cache group's of each of the 43 layers, `compressed_tables[i]` each kv
        source's compressed cache group's (int32 `[requests, blocks]`).
        Refills the device tables when an address or stride changed; returns
        whether it did."""
        # (a cache group's table serves many layers: its address and stride are read once, not once a layer -- 43 reads a
        # step were ~0.03 ms of the host's time between two target launches)
        views: dict = {}

        def view(t, layer, what):
            v = views.get(id(t))
            if v is None:
                v = views[id(t)] = table_view(t, f"layer {layer} {what} block table")
            return v

        wins = [view(t, Ly, "window") for Ly, t in enumerate(window_tables)]
        mains = {i: view(compressed_tables[i], i, "compressed") for i in self.owners}
        key = (tuple(wins), tuple(sorted(mains.items())))
        if key == self._tables_key:
            return False
        self._tables_key = key
        L = self.M.LKEYS
        ix = {k: L.index(k) for k in ("wbt", "wbts", "btab", "bstride")}
        for Ly, row in enumerate(self.rows):
            block = {ENTRY_DRAFT: NL, ENTRY_TARGET: 0}.get(Ly, Ly)
            row[ix["wbt"]], row[ix["wbts"]] = wins[block]
        for Ly in self.selecting:
            self.rows[Ly][ix["btab"]], self.rows[Ly][ix["bstride"]] = mains[self.plans[Ly].kv_owner]
        geom = [self.caches["win"][NL + j][1] for j in range(NDR)] + [wins[NL + j][1] for j in range(NDR)]
        self.step["ctx_geom"].copy_(torch.tensor(geom, dtype=torch.int32))
        self._ctx_tables = [wins[NL + j][0] for j in range(NDR)]
        self._fill()
        return True

    def address_map(self) -> list[tuple[int, int, str]]:
        """`(first byte, past the last byte, name)` of every buffer the tables
        point at, sorted: where a device memory fault's address falls names
        the buffer the kernel ran off (check mode writes it to a file)."""
        out: list[tuple[int, int, str]] = []

        def add(name: str, t) -> None:
            if isinstance(t, torch.Tensor):
                if t.numel():
                    lo = t.data_ptr()
                    # a strided view (a cache's blocks): to the end of its storage
                    end = t.untyped_storage().data_ptr() + t.untyped_storage().nbytes()
                    hi = lo + t.numel() * t.element_size() if t.is_contiguous() else end
                    out.append((lo, hi, f"{name} {tuple(t.shape)} {t.dtype}"))
            elif isinstance(t, dict):
                for k, v in t.items():
                    add(f"{name}.{k}", v)
            elif isinstance(t, (list, tuple)):
                for i, v in enumerate(t):
                    add(f"{name}[{i}]", v)

        add("fp", self.src)
        add("tp", self.tsrc)
        add("ctx", self.ctx_src)
        add("state", self.state)
        add("weights", self.keep)
        add("sel", [self.isel, self.irow, self.ilog, self.ibmax, self.icand])
        add("engram", [self.engram_tables, self.lookup["token_map"]])
        add("tables", [self.fptab, self.tp, self.ctxtab])
        for Ly, b in enumerate(self.layers + self.dlayers):
            a = b.attn
            add(f"cache.window[{Ly}]", a.swa_cache_layer.kv_cache)
            add(f"rope[{Ly}]", a.rotary_emb.cos_sin_cache)
        for i in self.owners:
            a = self.layers[i].attn
            add(f"cache.main[{i}]", a.kv_cache)
            add(f"cache.index[{i}]", a.indexer.k_cache.kv_cache)
            if i in self.caches["state"]:
                add(f"cache.state[{i}]", a.compressor.state_cache.kv_cache)
        for o, addr in enumerate(self.recv):
            out.append((addr, addr, f"recv{o} (base)"))
        return sorted(set(out))

    def _fill(self) -> None:
        M, CX = self.M, self.CX
        rv = {f"recv{o}": a for o, a in enumerate(self.recv)}
        head = [self.src[k].data_ptr() for k in M.FPTRS]
        head += [rv[k] if k in rv else self.src[k].data_ptr() for k in M.ATAB]
        self.fptab.copy_(torch.tensor(head + [v for row in self.rows for v in row], dtype=torch.int64))
        ctx = []
        for k in CX.CTPTRS:
            if k[:2] == "wd":  # the draft layers' sliding-window caches
                ctx.append(self.caches["win"][NL + int(k[2:])][0])
            elif k[:2] == "ws":  # their block tables
                ctx.append(self._ctx_tables[int(k[2:])])
            else:
                ctx.append(self.ctx_src[k].data_ptr())
        self.ctxtab.copy_(torch.tensor(ctx, dtype=torch.int64))
