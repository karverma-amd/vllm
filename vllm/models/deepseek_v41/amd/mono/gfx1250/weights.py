# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) pull request 4542 at
# c7217c23f, MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/gfx1250/weights/{layer,planes,draft}.py
"""The gfx1250 step kernel's weights, from vLLM's loaded DeepSeek-V4.1 modules.

Each function returns tensors by the kernel's table names (`kernels/step.py`
LKEYS, `kernels/tail.py` TPTRS, `kernels/draft_ctx.py` CTPTRS). A tensor is the
module's own parameter where the kernel reads that layout (FP8 linears in
checkpoint row order with 32 x 32 E8M0 block scales, the FlyDSL MXFP4 experts,
bf16 norms), read in place; otherwise a copy in the kernel's layout (fp32
norms, the mHC mixes as bf16 hi / lo halves, the shared expert's plane, the
MXFP8 head tiles, tables gathered over the TP group). The caller keeps every
tensor alive: the kernel holds addresses.

A module whose tensors are not in the layout the kernel is compiled for raises
`MonoUnsupported`, which leaves the deployment on vLLM's regular path.
"""

import numpy as np
import torch
import torch.distributed as dist

from .kernels import dims as D

H, I, PAD = D.HID, D.MOE_I, D.MOE_IPAD
FN_ROWS = 128  # fnh / fnl: the hc fn's 24 x 4 H, zero padded to 32 x 4 rows of H
ATTN_SHAPES = {  # kernel name -> (attention attribute, rows, K): the rank's shard
    "wqkv": ("fused_wqa_wkv", D.Q_RANK + D.KV_DIM, H),
    "wqb": ("wq_b", D.HEADS * D.KV_DIM, D.Q_RANK),
    "woa": ("wo_a", D.GROUPS * D.O_RANK, 8 * D.KV_DIM),
    "wob": ("wo_b", H, D.GROUPS * D.O_RANK),
}
QKV_ROWS = D.Q_RANK + D.KV_DIM
ENG_W, ENG_N = 6144, (D.HC + 1) * H  # Engram: embedding width; kv rows
UGU, NUG, DNU, NDN = 160, I // 32, PAD // 128, H // 16
EXPU = NUG * UGU + NDN * DNU  # the shared expert plane's units
UNIT8 = 2176  # an FP8 unit: 32 lanes x 64 weight bytes + 32 lanes x 4 E8M0 codes
# the routed experts as AITER's gfx1250 FlyDSL MoE keeps them: [E] + shape
ROUTED = {
    "mw13": ("w13_weight", (2 * PAD, H // 2)),
    "ms13": ("w13_weight_scale", (2 * PAD // 32, H // 32 * 32)),
    "mw2": ("w2_weight", (H, PAD // 2)),
    "ms2": ("w2_weight_scale", (H // 32, PAD // 32 * 32)),
}


class MonoUnsupported(Exception):
    """The loaded model is outside what the step kernel is compiled for."""


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.data if t.dtype == torch.uint8 else t.data.view(torch.uint8)


def fp8_rows(linear, rows: int, k: int, name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """An MXFP8 linear's `(weight [rows, k] uint8, scale [rows / 32, k / 32]
    uint8)`, read in place: E4M3 in checkpoint row order, a 32 x 32 block's
    E8M0 code. Anything else (a dequantized or preshuffled weight) is refused."""
    weight = getattr(linear, "weight", None)
    scale = getattr(linear, "weight_scale", None)
    if (
        weight is None
        or scale is None
        or weight.element_size() != 1
        or scale.element_size() != 1
        or tuple(weight.shape) != (rows, k)
        or tuple(scale.shape) != (rows // 32, k // 32)
        or not weight.is_contiguous()
        or not scale.is_contiguous()
        or getattr(linear, "weight_is_preshuffled", False)
    ):
        raise MonoUnsupported(
            f"{name}: weight {None if weight is None else tuple(weight.shape)} "
            f"{getattr(weight, 'dtype', None)}, scale "
            f"{None if scale is None else tuple(scale.shape)}; the step reads E4M3 "
            f"[{rows}, {k}] in checkpoint row order with E8M0 [{rows // 32}, {k // 32}]"
        )
    return _bytes(weight), _bytes(scale)


def as_dtype(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """`t` as `dtype`, contiguous: itself when it already is, else a copy."""
    if t.dtype == dtype and t.is_contiguous():
        return t.data
    return t.data.to(dtype).contiguous()


def hi_lo(fn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """An fp32 mHC mix `fn` as bf16 `(hi, lo)` with fn ~= hi + lo, flat and
    zero padded to FN_ROWS x H."""
    f = fn.detach().float().reshape(-1)
    if f.numel() > FN_ROWS * H:
        raise MonoUnsupported(f"hc fn {tuple(fn.shape)} > {FN_ROWS} x {H}")
    hi = torch.zeros(FN_ROWS * H, dtype=torch.bfloat16, device=f.device)
    lo = torch.zeros_like(hi)
    hi[: f.numel()] = f.to(torch.bfloat16)
    lo[: f.numel()] = (f - hi[: f.numel()].float()).to(torch.bfloat16)
    return hi, lo


def attention(attn) -> dict[str, torch.Tensor]:
    """A layer's attention weights (`DeepseekV4Attention`)."""
    out = {}
    for name, (attr, rows, k) in ATTN_SHAPES.items():
        out[name], out[name + "_s"] = fp8_rows(
            getattr(attn, attr), rows, k, f"layer {attn.layer_id} {attr}"
        )
    # qnw padded to the whole qkv row: the C epilogue loads qnw[col] for every
    # column, the kv ones too, before it selects
    qnw = torch.zeros(QKV_ROWS, dtype=torch.float32, device=attn.q_norm.weight.device)
    qnw[: D.Q_RANK].copy_(attn.q_norm.weight.data.float())
    out["qnw"] = qnw
    out["kvnw"] = as_dtype(attn.kv_norm.weight, torch.float32)
    sink = attn.attn_sink
    if sink is None or sink.numel() != D.HEADS:
        raise MonoUnsupported(f"layer {attn.layer_id} attn_sink {sink}")
    out["sink"] = as_dtype(sink, torch.float32)
    return out


def ffn_front(layer) -> dict[str, torch.Tensor]:
    """A layer's FFN front: its mHC mix, norm and router."""
    fnh, fnl = hi_lo(layer.hc_ffn_fn)
    gate = layer.ffn.gate
    if tuple(gate.weight.shape) != (layer.ffn.n_routed_experts, H):
        raise MonoUnsupported(f"router gate {tuple(gate.weight.shape)}")
    nw = layer.ffn_norm.weight.data.to(torch.bfloat16)
    return {
        "fnh": fnh,
        "fnl": fnl,
        "hsc": as_dtype(layer.hc_ffn_scale, torch.float32),
        "hbs": as_dtype(layer.hc_ffn_base, torch.float32),
        "nw": as_dtype(layer.ffn_norm.weight, torch.bfloat16),
        "gate": as_dtype(gate.weight, torch.bfloat16),
        # the router's rows with the FFN norm weight folded in (it scales by rstd)
        "gatef": (gate.weight.data.float() * nw.float()[None, :])
        .to(torch.bfloat16)
        .contiguous(),
        "gbias": as_dtype(gate.e_score_correction_bias, torch.float32),
    }


def attention_front(next_layer=None, final_norm=None) -> dict[str, torch.Tensor]:
    """The attention front that ends a layer: the next layer's attention mix
    and norm, or (a segment's last layer) the final collapse, of which the
    kernel reads only `final_norm`'s weight (V4.1 has no learned head mix)."""
    if next_layer is not None:
        afnh, afnl = hi_lo(next_layer.hc_attn_fn)
        return {
            "afnh": afnh,
            "afnl": afnl,
            "ahsc": as_dtype(next_layer.hc_attn_scale, torch.float32),
            "ahbs": as_dtype(next_layer.hc_attn_base, torch.float32),
            "anw": as_dtype(next_layer.attn_norm.weight, torch.bfloat16),
        }
    dev = final_norm.weight.device
    zero = torch.zeros(FN_ROWS * H, dtype=torch.bfloat16, device=dev)
    return {
        "afnh": zero,
        "afnl": zero,
        "ahsc": torch.zeros(3, dtype=torch.float32, device=dev),
        "ahbs": torch.zeros(24, dtype=torch.float32, device=dev),
        "anw": as_dtype(final_norm.weight, torch.bfloat16),
    }


def layer_row(layer, next_layer=None, final_norm=None) -> dict[str, torch.Tensor]:
    """A layer-table row's weights (the caches, RoPE table, indexer,
    compressor and Engram entries are bound apart)."""
    return {
        **attention(layer.attn),
        **ffn_front(layer),
        **attention_front(next_layer, final_norm),
    }


def routed_experts(experts, backend, flydsl_backend) -> dict[str, torch.Tensor]:
    """A layer's routed experts, read in place: AITER's gfx1250 FlyDSL MXFP4
    layout (gate / up rows interleaved, 16 x 16 tile shuffle, n32k4 scales,
    the rank's intermediate columns padded to `dims.MOE_IPAD`).

    Args:
        experts: the layer's `routed_experts` module.
        backend: its MXFP4 backend (`quant_method.mxfp4_backend`).
        flydsl_backend: `Mxfp4MoeBackend.AITER_FLYDSL_MXFP4_BF16`.
    """
    if backend != flydsl_backend:
        raise MonoUnsupported(f"routed experts on {backend}, not {flydsl_backend}")
    out = {}
    for key, (name, shape) in ROUTED.items():
        t = getattr(experts, name, None)
        if (
            t is None
            or t.element_size() != 1
            or tuple(t.shape[1:]) != shape
            or not t.is_contiguous()
        ):
            raise MonoUnsupported(
                f"routed experts {name} "
                f"{None if t is None else (tuple(t.shape), t.dtype)}, expected "
                f"[E]{list(shape)} bytes"
            )
        out[key] = _bytes(t)
    return out


def _shared_maps(ish: int):
    lane = np.arange(32)
    r = lane % 16
    wofs = (
        16 * (lane // 16)[:, None, None]
        + 32 * np.arange(4)[None, :, None]
        + np.arange(16)[None, None, :]
    )  # [32][4][16]
    tp = np.arange(NUG * 4)
    ug_rows = np.where(
        r[None, :] < 8, tp[:, None] * 8 + r[None, :], ish + tp[:, None] * 8 + (r[None, :] - 8)
    )
    ug_off = np.arange(40)[:, None, None, None] * 128 + wofs[None]
    g, tl = tp // 4, tp % 4
    ug_u = (g[:, None] * 40 + np.arange(40)[None, :]) * 4 + tl[:, None]
    dn_rows = np.arange(NDN)[:, None] * 16 + r[None, :]
    dn_off = np.arange(DNU)[:, None, None, None] * 128 + wofs[None]
    dn_u = NUG * UGU + np.arange(NDN)[:, None] * DNU + np.arange(DNU)[None, :]
    sc_ug = np.arange(40)[:, None] * 4 + np.arange(4)[None, :]
    sc_dn = np.arange(DNU)[:, None] * 4 + np.arange(4)[None, :]
    return ug_rows, ug_off, ug_u, dn_rows, dn_off, dn_u, sc_ug, sc_dn


def pack_shared(gate_up, gate_up_scale, down, down_scale) -> torch.Tensor:
    """The shared expert's FP8 plane `[EXPU][UNIT8]` in the routed planes' unit
    order (lane l: row l % 16, K chunks 16 (l // 16) + 32 c, c < 4), from the
    rank's checkpoint-layout parameters: gate_up `[2 I, H]` (gate rows, then
    up rows) with its block scales `[2 I / 32, H / 32]`, down `[H, I]` with
    `[H / 32, I / 32]`."""
    dev = gate_up.device
    ug_rows, ug_off, ug_u, dn_rows, dn_off, dn_u, sc_ug, sc_dn = (
        torch.as_tensor(a, device=dev) for a in _shared_maps(gate_up.shape[0] // 2)
    )
    ug, dn = gate_up.view(torch.uint8), down.view(torch.uint8)
    ugs = gate_up_scale.view(torch.uint8).repeat_interleave(32, 0)  # a code a row
    dns = down_scale.view(torch.uint8).repeat_interleave(32, 0)
    out = torch.empty((EXPU, UNIT8), dtype=torch.uint8, device=dev)
    out[ug_u.reshape(-1), :2048] = ug[
        ug_rows[:, None, :, None, None], ug_off[None]
    ].reshape(NUG * 4 * 40, 2048)
    out[ug_u.reshape(-1), 2048:] = ugs[
        ug_rows[:, None, :, None], sc_ug[None, :, None, :]
    ].reshape(NUG * 4 * 40, 128)
    kd = dn.shape[1]
    w = dn[dn_rows[:, None, :, None, None], dn_off.clamp(max=kd - 1)[None]]
    w = torch.where((dn_off < kd)[None], w, torch.zeros((), dtype=torch.uint8, device=dev))
    out[dn_u.reshape(-1), :2048] = w.reshape(NDN * DNU, 2048)
    sc = dns[dn_rows[:, None, :, None], sc_dn.clamp(max=NUG - 1)[None, :, None, :]]
    sc = torch.where(
        (sc_dn < NUG)[None, :, None, :], sc, torch.full((), 127, dtype=torch.uint8, device=dev)
    )
    out[dn_u.reshape(-1), 2048:] = sc.reshape(NDN * DNU, 128)
    return out


def shared_plane(shared) -> torch.Tensor:
    """The plane of a layer's `shared_experts` module."""
    gate_up, gate_up_scale = fp8_rows(shared.gate_up_proj, 2 * I, H, "shared gate_up_proj")
    down, down_scale = fp8_rows(shared.down_proj, H, I, "shared down_proj")
    return pack_shared(gate_up, gate_up_scale, down, down_scale)


def indexer(ix) -> dict[str, torch.Tensor]:
    """An index source's scorer weights (`DeepseekV4Indexer`)."""
    iqw, iqws = fp8_rows(
        ix.wq_b, D.INDEX_HEADS * D.INDEX_DIM, D.Q_RANK, "indexer wq_b"
    )
    weights = ix.weights_proj.weight
    if tuple(weights.shape) != (D.INDEX_HEADS, H):
        raise MonoUnsupported(f"indexer weights_proj {tuple(weights.shape)}")
    return {"iqw": iqw, "iqws": iqws, "iww": as_dtype(weights, torch.bfloat16)}


def compressor(attn) -> dict[str, torch.Tensor]:
    """A kv source's compressor and index-key weights. The pad position
    embedding the kernel adds to the scores (`cape`) is zero in V4.1."""
    cmp_, ix, ratio = attn.compressor, attn.indexer, attn.compress_ratio
    cw = cmp_.fused_wkv_wgate.weight
    rows = D.KV_DIM * (2 if ratio == 2 else 1)
    if tuple(cw.shape) != (rows, H) or cw.dtype != torch.bfloat16:
        raise MonoUnsupported(
            f"layer {attn.layer_id} compressor wkv {tuple(cw.shape)} {cw.dtype}"
        )
    wk = ix.wk.weight
    if tuple(wk.shape) != (D.INDEX_DIM, D.KV_DIM):
        raise MonoUnsupported(f"layer {attn.layer_id} indexer wk {tuple(wk.shape)}")
    return {
        "cwkv": cw.data if cw.is_contiguous() else cw.data.contiguous(),
        "cnw": as_dtype(cmp_.norm.weight, torch.bfloat16),
        "cape": torch.zeros(2, D.KV_DIM, dtype=torch.float32, device=cw.device),
        "cwk": as_dtype(wk, torch.bfloat16),
        "cknw": as_dtype(ix.k_norm.weight, torch.bfloat16),
    }


def gather_rows(shard: torch.Tensor, group) -> torch.Tensor:
    """A row-sharded tensor whole on every rank: the TP group's shards in rank
    order. Collective over `group`."""
    out = torch.empty(
        (shard.shape[0] * dist.get_world_size(group), *shard.shape[1:]),
        dtype=shard.dtype,
        device=shard.device,
    )
    dist.all_gather_into_tensor(out, shard.contiguous(), group=group)
    return out


def whole(shard: torch.Tensor, rows: int, group) -> torch.Tensor:
    """`shard` when it holds all `rows`, else its all-gather over `group`."""
    return shard.data if shard.shape[0] == rows else gather_rows(shard.data, group)


def engram(op, group) -> dict[str, torch.Tensor]:
    """An Engram layer's projection and gate. vLLM shards `wkv`'s rows over the
    TP group and gathers its output; the kernel indexes the whole projection
    (a rank computes its hidden columns of every branch), so the rows are
    gathered once here."""
    wkv = op.wkv
    w = whole(_bytes(wkv.weight), ENG_N, group)
    ws = whole(_bytes(wkv.weight_scale), ENG_N // 32, group)
    if (
        tuple(w.shape) != (ENG_N, ENG_W)
        or tuple(ws.shape) != (ENG_N // 32, ENG_W // 32)
        or tuple(op.q_weight.shape) != (D.HC, H)
        or tuple(op.k_weight.shape) != (D.HC, H)
    ):
        raise MonoUnsupported(f"engram wkv {tuple(w.shape)} / {tuple(ws.shape)}")
    return {
        "engw": w.contiguous(),
        "engws": ws.contiguous(),
        "enggw": (op.q_weight.data.float() * op.k_weight.data.float()).contiguous(),
    }


def tile_head(w: torch.Tensor) -> torch.Tensor:
    """The rank's LM head shard `[V / tp, H]` bf16 as the MXFP8 head's uint8
    `[V / 16][H / 128 x 2112]`: per (16-row tile, 128-column step) 32 lanes x
    64 B of E4M3 (lane l: row l % 16, the 16-column chunks (l // 16) 16 + 32 c)
    then 16 rows x 4 E8M0 codes. Codes: ceil(log2(max(amax, 1e-10) / 448)) +
    127 in [1, 254]; values w * 2^(127 - code) clamped to +-448, round to
    nearest even."""
    v, h = w.shape
    nt, ns = v // 16, h // 128
    res = torch.empty(nt, ns * 2112, dtype=torch.uint8, device=w.device)
    out = res.view(nt, ns, 2112)
    for t0 in range(0, nt, 256):  # in tile chunks: the fp32 copy is 2x the shard
        t1 = min(nt, t0 + 256)
        x = w[t0 * 16 : t1 * 16].float().view(t1 - t0, 16, ns, 4, 32)
        am = x.abs().amax(-1).clamp_min(1e-10) / 448.0
        m, e = torch.frexp(am)  # am = m 2^e, m in [0.5, 1)
        code = (e - (m == 0.5).to(e.dtype) + 127).clamp(1, 254)
        q = (x * torch.exp2((127 - code).float()).unsqueeze(-1)).clamp(-448.0, 448.0)
        q = q.to(torch.float8_e4m3fn).view(torch.uint8).view(t1 - t0, 16, ns, 128)
        d = q.view(t1 - t0, 16, ns, 4, 2, 16).permute(0, 2, 4, 1, 3, 5)
        out[t0:t1, :, :2048] = d.reshape(t1 - t0, ns, 2048)
        out[t0:t1, :, 2048:] = code.to(torch.uint8).permute(0, 2, 1, 3).reshape(
            t1 - t0, ns, 64
        )
    return res


def tail(target_model, lm_head, draft_model, group, rank: int) -> dict[str, torch.Tensor]:
    """The step tail's and the draft context's weights.

    Args:
        target_model: the target's `DeepseekV4Model` (its `embed_tokens`,
            `norm`).
        lm_head: the target's LM head (vocab-sharded).
        draft_model: the DSpark `DSparkDeepseekV4Model` (`main_proj`,
            `main_norm`, `layers`, `norm`, `markov_head`).
        group: the TP process group (the gathers are collective).
        rank: this rank in it.
    """
    out = {}
    emb = whole(target_model.embed_tokens.weight, D.VOCAB, group)
    if tuple(emb.shape) != (D.VOCAB, H) or emb.dtype != torch.bfloat16:
        raise MonoUnsupported(f"embedding {tuple(emb.shape)} {emb.dtype}")
    out["emb"] = emb
    hw = lm_head.weight
    if tuple(hw.shape) != (D.VR, H) or hw.dtype != torch.bfloat16:
        raise MonoUnsupported(f"LM head shard {tuple(hw.shape)} {hw.dtype}")
    out["hw"] = tile_head(hw.data)
    markov = draft_model.markov_head
    out["mw1"] = as_dtype(whole(markov.markov_w1.weight, D.VOCAB, group), torch.bfloat16)
    w2 = markov.markov_w2.weight.data
    out["mw2"] = as_dtype(
        w2[rank * D.VR : (rank + 1) * D.VR] if w2.shape[0] == D.VOCAB else w2,
        torch.bfloat16,
    )
    if out["mw1"].shape[1] != out["mw2"].shape[1] or out["mw2"].shape[0] != D.VR:
        raise MonoUnsupported(
            f"Markov head {tuple(out['mw1'].shape)} / {tuple(out['mw2'].shape)}"
        )
    out["mpw"], out["mps"] = fp8_rows(
        draft_model.main_proj, H, D.DRAFT_LAYERS * H, "draft main_proj"
    )
    out["mnw"] = as_dtype(draft_model.main_norm.weight, torch.bfloat16)
    for j, layer in enumerate(draft_model.layers):
        w, s = fp8_rows(
            layer.attn.fused_wqa_wkv, QKV_ROWS, H, f"draft layer {j} fused_wqa_wkv"
        )
        # the stage's KV projection: the rows after the q latent's
        out[f"wkv{j}"] = w[D.Q_RANK :].contiguous()
        out[f"wks{j}"] = s[D.Q_RANK // 32 :].contiguous()
        out[f"knw{j}"] = as_dtype(layer.attn.kv_norm.weight, torch.bfloat16)
    return out


def noise_row(emb: torch.Tensor, token_id: int) -> torch.Tensor:
    """The DSpark noise token's embedding row."""
    return emb[token_id].contiguous()
