# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Ported from ROCm/ATOM e136fee24 (pull request 4540): atom/models/deepseek_v41/mono/gfx1250/kernels/dims.py
"""The step kernel's model and deployment dimensions, defined once (every kernel module takes its sizes from here).

DeepSeek-V4.1-Flash, TP over ``TP`` ranks (the one place it is set, from the serving config's tensor_parallel_size: 4 or 8), DSpark with 5 draft tokens, at most 8 requests a step. Per-rank widths are the model's over
TP; the step's row counts are capacities (a build's actual rows, 6 a request, are its TR).
"""

# --- model --------------------------------------------------------------------------------------------------------
HID = 5120  # hidden size
Q_RANK = 1280  # q latent (q_lora_rank)
KV_DIM = 512  # compressed kv / head dim
Q_HEADS = 64  # attention heads
MOE_INTER = 2304  # routed / shared expert intermediate size
EXPERTS = 384  # routed experts
TOPK = 6  # experts a token
VOCAB = 129280
LAYERS = 40  # target layers
HC = 4  # mHC residual streams
INDEX_HEADS, INDEX_DIM = 32, 128
RMS_EPS = 1e-20  # rms_norm_eps

# --- vLLM's caches -------------------------------------------------------------------------------------------------
WINDOW = 128  # sliding_window
REC = 576  # an fp8_ds_mla record's data bytes: NOPE e4m3 dims, then the 64 RoPE dims as bf16
NOPE = 448  # (7 blocks of 64, a UE8M0 scale byte each: a block's records, then 8 scale bytes a record)
REC_FLOOR = 1e-4  # the amax floor of a record's 64-block and of an index key
WBLK_SH = 5  # log2 of the tokens a sliding-window cache block holds (32)
REC_WIN_V41 = 528  # a V4.1 sliding-window record: 512 e4m3 dims (RoPE included), then a UE8M0 scale a 32 dims
REC_MAIN_FP4 = 288  # an NVFP4 compressed record: 512 e2m1 dims (256 bytes, even dim low), then an e4m3 scale a 16 dims
RCS = 64  # f32 words a position of a RoPE table (cos_sin_cache): 32 cos, then 32 sin
RING = 8  # rows a request's compressor state ring holds: [kv 512 | score 512] f32 each

# --- the DSpark draft -----------------------------------------------------------------------------------------------
DRAFT_LAYERS = 3
DRAFT_EXPERTS, DRAFT_TOPK = 128, 3
DSPARK_W = 5  # draft tokens a request (a draft block's rows)

# --- deployment -----------------------------------------------------------------------------------------------------


def _deployment_tp() -> int:
    """The TP this process serves: vLLM's TP group, once it exists (the step modules are imported after the workers'
    groups are built). No group (compile-only tools, tests): 4, the deployment the step was first written for."""
    try:
        from vllm.distributed.parallel_state import get_tensor_model_parallel_world_size

        return int(get_tensor_model_parallel_world_size())
    except (AssertionError, ImportError, RuntimeError):
        return 4


TP = _deployment_tp()  # ranks (the step kernel's receive buffers, exchange sources, and every per-rank width below)
O_GROUPS, O_RANK = 8, 1024  # wo_a groups of the model, each O_RANK output rows
HEADS = Q_HEADS // TP  # attention heads a rank (TP4: 16)
GROUPS = O_GROUPS // TP  # wo_a groups a rank (TP4: 2)
MOE_I = MOE_INTER // TP  # expert intermediate columns a rank (TP4: 576)
MOE_PAD_ALIGN = 128  # the production MoE pads a rank's share to a multiple of this (FusedMoE pad_align)
MOE_IPAD = -(-MOE_I // MOE_PAD_ALIGN) * MOE_PAD_ALIGN  # MOE_I as the production MoE stores it, padded (the kernel reads its experts in place; TP4: 640, TP8: 384)
VR = VOCAB // TP  # vocab rows a rank (TP4: 32320)
# The widest step the serving config builds, in target rows (6 a request): the single source of every row-count-dependent size (receive buffer slices and tail, LDS
# regions, scratch, flag areas, the request tables). A build with SERVE_MAX_ROWS <= 48 (8 requests) keeps every constant at its c1 value; rows.py and the kernels import it.
SERVE_MAX_ROWS = 96   # (vLLM port) 8 requests of capacity: the constants of the c1 / c2 builds; vLLM serves one request a step

MAX_REQ = 8 if SERVE_MAX_ROWS <= 48 else -(-SERVE_MAX_ROWS // 6)  # requests a step (c16: 16 for a 96-row serve config; every build with SERVE_MAX_ROWS <= 48 keeps 8: constants unchanged)
ROWS_PER_REQ = DSPARK_W + 1  # target rows a request: the anchor + its drafts
T_MAX = MAX_REQ * ROWS_PER_REQ  # 48 target rows (buffer / layout capacity)
# tcom (i64 words; sample.COM_* / prep.py): the commit slots [COM_SLOT, +MAX_REQ), each request's first position [COM_FIRST, +MAX_REQ), the request count COM_REQ, the
# launch's start stamp COM_T0, then the CTAs' exit stamps from COM_EXIT (c16: the old fixed 8 / 16 / 24 / 25 / 32 are these at MAX_REQ = 8, so a build with SERVE_MAX_ROWS <= 48 is unchanged)
COM_SLOT = 8
COM_FIRST = COM_SLOT + MAX_REQ
COM_REQ = COM_FIRST + MAX_REQ
COM_T0 = COM_REQ + 1
COM_EXIT = -(-(COM_T0 + 1) // 8) * 8

# --- the exchange ---------------------------------------------------------------------------------------------------
TP_REGIONS = 4  # TP exchange regions of a receive half (each TP words slot: one per source rank)
TP_TG = 40960  # 16-byte words a (region, source) slot
RECV_SLOTS = TP_REGIONS * TP  # (region, source) slots of a receive half's TP area (TP4: 16)
RECV_TAIL = (2 << 20) * max(1, TP // 4)  # bytes of a receive half past the TP area: the sampling / Markov / look words (the sampling slots grow with TP)

# --- the launch -----------------------------------------------------------------------------------------------------
CTAS, THREADS, WAVES = 256, 256, 8
CL = 16  # CTAs a hardware cluster

assert Q_HEADS % TP == 0 and O_GROUPS % TP == 0 and MOE_INTER % TP == 0 and VOCAB % TP == 0
