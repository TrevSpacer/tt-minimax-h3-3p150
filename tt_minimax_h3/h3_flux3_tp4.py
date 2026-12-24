#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""Co-Resident TP=4 FLUX 3 Image Klein + 9B Qwen3.5 PUP Engine & Drop-In :8199 HTTP Server.

Shares ONE MeshDevice(1, 4) (FABRIC_1D_RING, K4 2 links/hop) with MiniMax H3 inside h6_server_fast.py
behind PriorityDeviceLock(PRIO_FLUX3=1) with ZERO weight reloads:
  1. Flux3TransformerTP4   (~1.65 GiB/card): 43 blocks TP=4 BFP8 + 4 Blackhole C++ Mesh kernels + persistent trace
  2. Flux3TextEncoderTP4   (~0.85 GiB/card): 32L Qwen3-VL-4B TP=4 BFP8 (+BF16 L4..7 down_proj) + fused GQA NRS
  3. Flux3VaePair          (~0.17 GiB/card): Zero-L1_SMALL Conv3d Decoder + Encoder + Welford HiFi4/FP32 GroupNorm
  4. Flux3PupTP4           (~2.25 GiB/card): 32L 9B Qwen3.5 (24 GDN + 8 Attn) + 27L PUP ViT TP=4, host embed_tokens
Total FLUX 3 VRAM footprint: ~4.9 GiB/card (~19.6 GiB across 4 cards).
"""
from __future__ import annotations

import base64
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import io
import json
import math
import os
import struct
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError
import torch
import torch.nn.functional as F

try:
    import ttnn
except ImportError:
    ttnn = None

# ---- Architecture Constants (Rule 2a named constants) ----
TILE_SIZE = 32
DEFAULT_TP = 4
VALID_TP_SIZES = (1, 4)
DEFAULT_CCL_LINKS = 2
TRACE_REGION_BYTES = 140_000_000
DEFAULT_DRAM_BANKS = 8
BF16_ROUND_SHIFT = 16
BF16_ROUND_BIAS = 0x7FFF
BF16_TRUNC_MASK = 0xFFFF0000
MS_PER_SEC = 1000.0

FLUX3_DIM = 3072
FLUX3_HEADS = 24
FLUX3_HEAD_DIM = 128
FLUX3_MLP_HIDDEN = 9216
FLUX3_IN_CHANNELS = 128
FLUX3_CTX_DIM = 20480
FLUX3_N_MODE = 5
FLUX3_N_JOINT = 28
FLUX3_S_MAX = 20480
FLUX3_ROPE_THETA = 10000.0
FLUX3_ROPE_AXES = (32, 32, 32, 32)
ROPE_NUM_AXES = 4
ROPE_AXIS_L = 3
ROPE_BATCH_NDIM = 3
FLUX3_SHIFT = 6.93
FLUX3_IMAGE_ROPE_SCALE = 0.5
FLUX3_TIME_SCALE = 1000.0
FLUX3_LN_EPS = 1e-6
FLUX3_BN_EPS = 1e-4
TIME_SIN_HALF_DIM = 128
MOD_IMG_COUNT = 8
MOD_ZERO_COUNT = 12
MOD_SEG_STRIDE = 3
MOD_FINAL_SCALE_IDX = 6
MOD_FINAL_SHIFT_IDX = 7
MOD_REF_START_IDX = 3
MOD_JIMG_START_IDX = 3
MOD_JTXT_START_IDX = 6
MOD_JREF_START_IDX = 9
BH_SEG_MIN_SEQ = 1024
QKV_CHUNKS = 3
MM_BLOCK_LARGE = 8
MM_BLOCK_M_LARGE = 16
MM_BLOCK_M_QKV_BF16 = 12
MM_BLOCK_M_OUT = 16
MM_BLOCK_M_OUT_BF16 = 12
MM_BLOCK_K_MLP = 16
MM_BLOCK_K_OUT = 12
MM_BLOCK_K_QKV = 12
MM_BLOCK_N_QKV_10REF = 12
MM_BLOCK_N_MLP = 12
MM_BLOCK_SMALL = 4
MM_SUBBLOCK_FP32 = (2, 2)
MM_SUBBLOCK_BF16 = (2, 4)
FLUX3_QKV_HGRP = 6
FLUX3_I2I_PAD_MULT = 256
FLUX3_1REF_SEQ_10K = 10240
FLUX3_10REF_SEQ_THRESH = 16384
FLUX3_SP_SLICE_LAST_MIN_EXTRA = 512
SP_SHARD_DIM_4D = 2
RS_CONTIG_NUM_WORKERS = 8
RS_CONTIG_CHUNKS_PER_SYNC = 160
RS_CONTIG_BUFFERS_PER_CHANNEL = 2
RS_CONTIG_SEM_COUNT = 3
RS_PINGPONG_DEPTH = 2
TE_TRACE_SEQ_LEN = 256
VAE_D2H_POOL_WORKERS = 4
SDPA_TXT_Q_CHUNK = 64
SDPA_TXT_K_CHUNK = 128
SDPA_K_CHUNKS_BFP8 = (1024, 896, 768, 640, 512, 256)
SDPA_K_CHUNK_BF16_HI = 768
SDPA_K_CHUNK_BF16_MID = 512
SDPA_K_CHUNK_BF16_LO = 256
SDPA_Q_CHUNK_1REF = 320
SDPA_K_CHUNK_1REF = 640
SDPA_Q_CHUNK_10REF = 384
SDPA_K_CHUNK_10REF = 640
INIT_TFED_VAL = 1000.0
INIT_TGT_VAL = 900.0
INIT_DT_VAL = -0.1
SLOT_TIER_FAMILY_IDX = 4
SEG3_ROWS = 3

TE_DIM = 2560
TE_FFN = 9728
TE_HEADS = 32
TE_KV_HEADS = 8
TE_HEAD_DIM = 128
TE_LAYERS = 32
TE_EPS = 1e-6
TE_ROPE_THETA = 5_000_000.0
TE_TAP_LAYERS = (4, 8, 12, 16, 20, 24, 28, 32)
TE_TAP_SET = frozenset(k - 1 for k in TE_TAP_LAYERS)
TE_PAD_MULTIPLE = 256
TE_MAX_SEQ = 8192
TE_BF16_DOWN_RANGE = (4, 7)
TE_MASK_NEG_INF = -1e4
TE_MM_SMALL_M_BLK = 2
TE_MM_SMALL_N_BLK_QKV = 2
TE_MM_SMALL_N_BLK = 4
TE_MM_SMALL_SEQ_THRESH = 512
TE_PROMPT_CACHE_MAX = 16
ROPE_DEV_CACHE_MAX = 16

PUP_DIM = 4096
PUP_FFN = 12288
PUP_VOCAB = 248320
PUP_LAYERS = 32
PUP_ATTN_MOD = 4
PUP_ATTN_REM = 3
PUP_NH = 16
PUP_NKV = 4
PUP_HD = 256
PUP_ROPE_DIM = 64
PUP_KD = 128
PUP_NK = 16
PUP_NV = 32
PUP_VD = 128
PUP_CONV_K = 4
PUP_CONV_HIST_TAPS = 3
PUP_C_QKV = 8192
PUP_K_BASE_OFF = 2048
PUP_V_BASE_OFF = 4096
PUP_GDN_QKV_CH = 384
PUP_GDN_PARAMS_WIDTH = 144
PUP_GDN_NORM_END = 130
PUP_EPS = 1e-6
PUP_ROPE_THETA = 1e7
PUP_MROPE_SECTION = (11, 11, 10)
MROPE_AXES = 3
PUP_EOS_IDS = frozenset((248044, 248046))
PUP_IMG_PAD_ID = 248056
PUP_IMG_PAD_TOKEN = "<|image_pad|>"
PUP_TCAP_DEFAULT = 4608
PUP_TCAP_MARGIN = 4
PUP_SDPA_DEC_Q_CHUNK = 32
PUP_SDPA_DEC_K_CHUNK = 128
PUP_GDN_CHUNK_SIZE = 64
PUP_DRAM_SHARD_WPB = 2
PUP_DRAM_SHARD_WPB_1 = 1
PUP_DRAM_SHARD_WORKERS = DEFAULT_DRAM_BANKS * PUP_DRAM_SHARD_WPB
PUP_DRAM_IN0_BLK_W_4K = 8
PUP_DRAM_IN0_BLK_W_1K = 4
PUP_DRAM_IN0_BLK_W_3K = 6
PUP_DRAM_IN0_BLK_W_LM = 4
PUP_DRAM_IN0_BLK_W_MAX = 16
PUP_DEC_TRACE_PAIR_STEPS = 4
PUP_IN_ALL_PAD_COLS = 3328
PUP_LM_HALF_COLS = 15616
PUP_LM_SPLIT_PARTS = 4
PUP_GDN_PRE_CHUNK_SIZE = 32
PUP_GDN_PRE_QKV_COLS = 2048
PUP_GDN_MASK_QUAD_HALF = 16
PUP_GDN_MASK_TILES = 3
PUP_PREFILL_BUCKETS = (256, 512, 768, 1024, 1536, 2048, 3328, 3584, 4608)
PUP_PREFILL_M_BLOCK_SMALL = 320
PUP_PREFILL_M_BLOCK_MED = 640
PUP_PREFILL_M_BLOCK_LARGE = 1536
PUP_VIT_CACHE_MAX = 32
PUP_VIT_HASH_BYTES = 16
PUP_1D_IBW_ATTN = 4
PUP_1D_IBW_MLP = 8
PUP_1D_IBW_LM = 16
PUP_1D_SUBBLOCK_CANDS = (4, 3, 2, 1)
PUP_DECODE_PIPE_SLOTS = 4
PUP_LOGIT_MAX_DIMS = 4
GDN_CHUNK_PERM = (0, 2, 1, 3)
PUP_SHARD8_GRID_X = 8
PUP_SHARD8_GRID_Y = 1
PUP_RMS_8C_BLK_W = (PUP_DIM // DEFAULT_DRAM_BANKS) // TILE_SIZE
PUP_RMS_8C_SUBBLK_W = 4
PUP_NORM_SH_ROWS = PUP_DIM // TILE_SIZE
PUP_VIT_DIM = 1152
PUP_VIT_FFN = 4304
PUP_VIT_FFN_PAD_TP4 = 4352
PUP_VIT_HEADS = 16
PUP_VIT_HEAD_DIM = 72
PUP_VIT_HEAD_DIM_PAD = 96
PUP_VIT_DEPTH = 27
PUP_VIT_PATCH = 16
PUP_VIT_MERGE = 2
PUP_VIT_MERGE_CH = (PUP_VIT_MERGE ** 2) * PUP_VIT_DIM
PUP_VIT_FACTOR = PUP_VIT_PATCH * PUP_VIT_MERGE
PUP_VIT_BASE_GRID = 48
PUP_VIT_ROPE_THETA = 10000.0
PUP_VIT_ROPE_HALF = 36
PUP_VIT_MIN_SIDE = 64
PUP_VIT_NORM_HALF = 0.5
PUP_RGB_SCALE = 255.0
PUP_VIT_PATCH_PERM = (2, 5, 3, 6, 0, 1, 4, 7)
PUP_VIT_PE_PERM = (1, 3, 2, 4, 0)

ALIGN_PX = 16
LATENT_DOWNSAMPLE = 8
REF_CACHE_MAX = 32
REF_RGB_HALF = 127.5
REF_DEFAULT_AREA = 262144
DEFAULT_WIDTH = 2048
DEFAULT_HEIGHT = 1120
DEFAULT_SEED = 2601
DEFAULT_FLUX3_HOST = "0.0.0.0"
DEFAULT_FLUX3_PORT = 8199
MIN_DIM_PX = 256
MAX_DIM_PX = 3072
MAX_REFS = 10
PUP_DEFAULT_MAX_NEW = 512
PUP_MIN_NEW = 16
PUP_MAX_NEW = 1024
MAX_BODY_BYTES = 128 * 1024 * 1024
HTTP_OK = 200
HTTP_BAD_REQUEST = 400
HTTP_NOT_FOUND = 404
HTTP_INTERNAL_ERROR = 500
FLUX3_ALLOWED_IO_ROOTS = tuple(
    p.strip()
    for p in os.environ.get("FLUX3_ALLOWED_IO_ROOTS", "/tmp,./input,./output,./models").split(",")
    if p.strip()
)
FLUX3_ALLOWED_OUT_EXTS = (".png", ".jpg", ".jpeg", ".webp")
ROUND_S_DIGITS = 3
ROUND_ENC_DIGITS = 4
MIB_BYTES = 1024 * 1024
RGB_CHANNELS = 3
NO_MID_RANGE = (999, -1)
ULTRA_V2_NUM_STEPS = 16
ULTRA_V2_HI_STEPS = frozenset((0, 1, 14, 15))
SDPA_Q_CHUNK_LARGE = 256
M_1K_THRESHOLD = 6144
M_SMALL_THRESHOLD = 1024
TXT_SDPA_THRESHOLD = 1024
ONEHOT_K = 32
WARMUP_PROMPT = "Warmup studio product photograph on neutral gray backdrop."

PROFILES = {
    "ultra":       dict(n_steps=16, kernel_mode="ultra_v2",    desc="Default 16-step BF16 pixel-twin (TP=4 K4 mesh)"),
    "ultra_exact": dict(n_steps=16, kernel_mode="ultra_exact", desc="Single-trace 16-step max fidelity (TP=4)"),
    "balanced":    dict(n_steps=16, kernel_mode="balanced",    desc="Single-trace 16-step HiFi2-SDPA (TP=4)"),
    "fast16":      dict(n_steps=16, kernel_mode="fast",        desc="Max-speed full 16-step (TP=4)"),
    "quality":     dict(n_steps=12, kernel_mode="ultra_exact", desc="Fast editorial 12-step (TP=4)"),
    "direct10":    dict(n_steps=10, kernel_mode="fast",        desc="Ultra-fast interactive 10-step (TP=4)"),
}

TIER_SPECS = {
    "ultra_exact": dict(
        edge_mm=("HiFi2", False),
        mid_mm=("LoFi", False),
        edge_sdpa=("HiFi2", False, True),
        mid_sdpa=("LoFi", False, True),
        mid_range=(1, 27),
        img_mid_range=(1, 4),
        edge_xc_bfp8=True,
        edge_bfp8_io=True,
    ),
    "balanced": dict(
        edge_mm=("HiFi2", True),
        mid_mm=("LoFi", False),
        edge_sdpa=("HiFi2", False, False),
        mid_sdpa=("HiFi2", False, True),
        mid_range=(3, 25),
        img_mid_range=(1, 4),
        edge_xc_bfp8=False,
        edge_bfp8_io=False,
    ),
    "fast": dict(
        edge_mm=("LoFi", False),
        mid_mm=("LoFi", False),
        edge_sdpa=("LoFi", False, True),
        mid_sdpa=("LoFi", False, True),
        mid_range=(0, FLUX3_N_JOINT),
        img_mid_range=(0, FLUX3_N_MODE),
        edge_xc_bfp8=True,
        edge_bfp8_io=True,
    ),
}
TIER_SPECS["ultra"] = TIER_SPECS["ultra_exact"]

MOD_SOURCES_IMG = (
    "early_stream_modulations.image.linear.weight",
    "single_stream_modulations.image.linear.weight",
    "norm_out.linear.weight",
)
MOD_SCALE_IDX_IMG = frozenset((1, 4, 6))
MOD_SOURCES_ZERO = (
    "early_stream_modulations.txt.linear.weight",
    "early_stream_modulations.image_cond.linear.weight",
    "single_stream_modulations.txt.linear.weight",
    "single_stream_modulations.image_cond.linear.weight",
)
MOD_SCALE_IDX_ZERO = frozenset((1, 4, 7, 10))
FLUX3_PNG_COMPRESS_LEVEL = 1
REF_RAW_HASH_BYTES = 16


def _ref_raw_cache_key(im: Image.Image, ref_area: int) -> str:
    """Fast BLAKE2b key over raw pre-resize reference image bytes + size/mode/ref_area (skips LANCZOS on cache hit)."""
    h = hashlib.blake2b(digest_size=REF_RAW_HASH_BYTES)
    h.update(f"{im.size[0]}x{im.size[1]}:{im.mode}:{int(ref_area)}:".encode("ascii"))
    h.update(im.tobytes())
    return h.hexdigest()


# ---- Pure Card-Free Math & Sharding Helpers ----

def align_up(n: int, mult: int = TILE_SIZE) -> int:
    return ((n + mult - 1) // mult) * mult


def interleave_swiglu_weight(w_gate_t: torch.Tensor, w_up_t: torch.Tensor) -> torch.Tensor:
    """Interleave [K, N] gate and [K, N] up weights into 32-col tile pairs [gate_t0, up_t0, ...] for fuse_swiglu=True."""
    k_dim, n_dim = w_gate_t.shape
    n_tiles = n_dim // TILE_SIZE
    g_tiles = w_gate_t.reshape(k_dim, n_tiles, TILE_SIZE)
    u_tiles = w_up_t.reshape(k_dim, n_tiles, TILE_SIZE)
    return torch.stack((g_tiles, u_tiles), dim=2).reshape(k_dim, 2 * n_dim).contiguous()


def bf16_round_f32(x: float) -> float:
    u = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    v = (u + BF16_ROUND_BIAS + ((u >> BF16_ROUND_SHIFT) & 1)) & BF16_TRUNC_MASK
    return struct.unpack("<f", struct.pack("<I", v))[0]


def fed_timestep(sigma: float) -> float:
    return bf16_round_f32(float(sigma) * FLUX3_TIME_SCALE)


def flux3_sigmas(n_steps: int, n_img: int = 0) -> list[float]:
    """Exact Flux3 FlowMatchEulerDiscreteScheduler(shift=6.93) sigma schedule."""
    del n_img
    t = np.linspace(1.0, 1.0 / n_steps, n_steps, dtype=np.float64)
    sig = (FLUX3_SHIFT * t) / (1.0 + (FLUX3_SHIFT - 1.0) * t)
    return [float(np.float32(x)) for x in sig] + [0.0]


def build_step_tier_map(schedule_mode: str, n_steps: int) -> list[str]:
    if schedule_mode == "ultra_v2" and n_steps == ULTRA_V2_NUM_STEPS:
        return ["ultra_exact" if k in ULTRA_V2_HI_STEPS else "fast" for k in range(n_steps)]
    tier_key = "ultra_exact" if schedule_mode == "ultra_v2" else schedule_mode
    return [tier_key] * n_steps


def flux3_padded_layout(n_img: int, seq_l: int, n_ref: int) -> tuple[int, int, int]:
    """Return (n_ref_pad, seq_real, seq_pad) for 256-aligned [img, txt, ref, pad] joint layout."""
    n_ref_pad = align_up(int(n_ref), FLUX3_I2I_PAD_MULT) if int(n_ref) > 0 else 0
    seq_real = int(n_img) + int(seq_l) + int(n_ref)
    seq_pad = align_up(int(n_img) + int(seq_l) + n_ref_pad, FLUX3_I2I_PAD_MULT)
    return n_ref_pad, seq_real, seq_pad


def compute_flux3_temb_cpu(
    t_fed: float,
    target_fed: float,
    time_l1_w: torch.Tensor,
    time_l2_w: torch.Tensor,
    guid_l1_w: torch.Tensor,
    guid_l2_w: torch.Tensor,
    time_mod_img_w: torch.Tensor,
    time_mod_img_b: torch.Tensor,
    time_mod_zero_w: torch.Tensor,
    time_mod_zero_b: torch.Tensor,
    dim: int = FLUX3_DIM,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Exact FP32 CPU computation of FLUX 3 timestep + guidance AdaLN modulations (evicts 377 MiB/card)."""
    tpf = torch.exp(
        -math.log(FLUX3_ROPE_THETA) * torch.arange(TIME_SIN_HALF_DIM, dtype=torch.float32) / float(TIME_SIN_HALF_DIM)
    )

    def _embed(val: float, l1_w: torch.Tensor, l2_w: torch.Tensor) -> torch.Tensor:
        ang = float(val) * tpf
        proj = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1)
        h1 = torch.nn.functional.silu(proj @ l1_w)
        return h1 @ l2_w

    eg = _embed(target_fed, guid_l1_w, guid_l2_w)
    e_img = torch.nn.functional.silu(_embed(t_fed, time_l1_w, time_l2_w) + eg)
    mod_img = e_img @ time_mod_img_w + time_mod_img_b
    e_zero = torch.nn.functional.silu(_embed(0.0, time_l1_w, time_l2_w) + eg)
    mod_zero = e_zero @ time_mod_zero_w + time_mod_zero_b
    mi = [mod_img[i * dim : (i + 1) * dim].contiguous() for i in range(MOD_IMG_COUNT)]
    mz = [mod_zero[i * dim : (i + 1) * dim].contiguous() for i in range(MOD_ZERO_COUNT)]
    return mi, mz


def fit_ref(w: int, h: int, area: int = REF_DEFAULT_AREA) -> tuple[int, int]:
    s = min(1.0, (area / max(1, w * h)) ** 0.5)
    fw = max(ALIGN_PX, int(w * s) // ALIGN_PX * ALIGN_PX)
    fh = max(ALIGN_PX, int(h * s) // ALIGN_PX * ALIGN_PX)
    while fw * fh > area and (fw > ALIGN_PX or fh > ALIGN_PX):
        if fw >= fh:
            fw -= ALIGN_PX
        else:
            fh -= ALIGN_PX
    return fw, fh


def make_img_ids(h_tok: int, w_tok: int, l_coord: float = 0.0) -> torch.Tensor:
    ids = torch.zeros(h_tok, w_tok, ROPE_NUM_AXES, dtype=torch.float32)
    ids[:, :, 1] = torch.arange(h_tok, dtype=torch.float32)[:, None] * FLUX3_IMAGE_ROPE_SCALE
    ids[:, :, 2] = torch.arange(w_tok, dtype=torch.float32)[None, :] * FLUX3_IMAGE_ROPE_SCALE
    if l_coord != 0.0:
        ids[:, :, ROPE_AXIS_L] = float(l_coord)
    return ids.reshape(-1, ROPE_NUM_AXES)


def make_txt_ids(seq_len: int) -> torch.Tensor:
    ids = torch.zeros(seq_len, ROPE_NUM_AXES, dtype=torch.float32)
    ids[:, ROPE_AXIS_L] = torch.arange(seq_len, dtype=torch.float32)
    return ids


def make_ref_ids(ref_grids: list[tuple[int, int]]) -> torch.Tensor:
    parts = [make_img_ids(rh, rw, l_coord=-(1 + idx)) for idx, (rh, rw) in enumerate(ref_grids)]
    return torch.cat(parts, dim=0)


def build_rope_f3(
    ids: torch.Tensor, half_split: bool = False, valid_len: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch exact Flux2PosEmbed(theta=10000, axes_dim=[32,32,32,32]) -> (cos, sin) float32 [S, 128]."""
    if ids.ndim == ROPE_BATCH_NDIM:
        ids = ids[0]
    cos_parts: list[torch.Tensor] = []
    sin_parts: list[torch.Tensor] = []
    for axis_i, ax_dim in enumerate(FLUX3_ROPE_AXES):
        pos = ids[:, axis_i].to(torch.float64)
        inv_freq = 1.0 / (FLUX3_ROPE_THETA ** (torch.arange(0, ax_dim, 2, dtype=torch.float64) / float(ax_dim)))
        ang = torch.outer(pos, inv_freq)
        c = torch.cos(ang).repeat_interleave(2, dim=-1).to(torch.float32)
        s = torch.sin(ang).repeat_interleave(2, dim=-1).to(torch.float32)
        cos_parts.append(c)
        sin_parts.append(s)
    cos = torch.cat(cos_parts, dim=-1).contiguous()
    sin = torch.cat(sin_parts, dim=-1).contiguous()
    if half_split:
        from h3_bh_kernels import to_halfsplit_rope
        cos, sin = to_halfsplit_rope(cos, sin)
    if valid_len is not None and valid_len < int(cos.shape[0]):
        cos[int(valid_len) :] = 0.0
        sin[int(valid_len) :] = 0.0
    return cos, sin


def make_init_latents(h_tok: int, w_tok: int, seed: int) -> torch.Tensor:
    g = torch.Generator("cpu").manual_seed(int(seed))
    lat = torch.randn((1, FLUX3_IN_CHANNELS, h_tok, w_tok), generator=g, dtype=torch.float32).to(torch.bfloat16)
    return lat.flatten(2).transpose(1, 2).contiguous()


def shard_flux3_transformer_block(
    state: dict[str, torch.Tensor], prefix: str, tp: int = DEFAULT_TP, half_split: bool = False
) -> dict[str, Any]:
    """Partition one FLUX 3 mode/joint block across tp cards (exact FP64-tested Megatron TP)."""
    if tp not in VALID_TP_SIZES:
        raise ValueError(f"Unsupported FLUX 3 tp={tp}; expected one of {VALID_TP_SIZES}")
    p = prefix + "." if prefix and not prefix.endswith(".") else prefix
    wq = state[p + "attn.to_q.weight"]
    wk = state[p + "attn.to_k.weight"]
    wv = state[p + "attn.to_v.weight"]
    wo = state[p + "attn.to_out.0.weight"]
    w_lin_in = state[p + "ff.linear_in.weight"]
    w_lin_out = state[p + "ff.linear_out.weight"]
    norm_q = state[p + "attn.norm_q.weight"]
    norm_k = state[p + "attn.norm_k.weight"]

    d = int(wq.shape[0])
    mlp = int(w_lin_in.shape[0]) // 2
    if (d % tp) != 0 or (mlp % tp) != 0:
        raise ValueError(f"FLUX 3 block dims (D={d}, MLP={mlp}) not divisible by tp={tp}")
    if half_split:
        from h3_bh_kernels import halfsplit_head_perm
        perm = halfsplit_head_perm(FLUX3_HEAD_DIM)
        n_heads = d // FLUX3_HEAD_DIM
        wq = wq.reshape(n_heads, FLUX3_HEAD_DIM, -1)[:, perm, :].reshape(d, -1).contiguous()
        wk = wk.reshape(n_heads, FLUX3_HEAD_DIM, -1)[:, perm, :].reshape(d, -1).contiguous()
        norm_q = norm_q[perm].contiguous()
        norm_k = norm_k[perm].contiguous()
    dc = d // tp
    mc = mlp // tp
    w_gate_full = w_lin_in[:mlp]
    w_up_full = w_lin_in[mlp:]

    to_qkv: list[torch.Tensor] = []
    proj_mlp: list[torch.Tensor] = []
    proj_out: list[torch.Tensor] = []
    for c in range(tp):
        qkv_c = torch.cat(
            (wq[c * dc : (c + 1) * dc], wk[c * dc : (c + 1) * dc], wv[c * dc : (c + 1) * dc]),
            dim=0,
        ).T.contiguous()
        to_qkv.append(qkv_c)

        g_c = w_gate_full[c * mc : (c + 1) * mc].T.contiguous()
        u_c = w_up_full[c * mc : (c + 1) * mc].T.contiguous()
        proj_mlp.append(interleave_swiglu_weight(g_c, u_c))

        out_c = torch.cat(
            (wo[:, c * dc : (c + 1) * dc], w_lin_out[:, c * mc : (c + 1) * mc]),
            dim=1,
        ).T.contiguous()
        proj_out.append(out_c)

    return {
        "to_qkv": to_qkv,
        "proj_mlp": proj_mlp,
        "proj_out": proj_out,
        "norm_q": norm_q,
        "norm_k": norm_k,
    }


def shard_flux3_textenc_layer(
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    wo: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    tp: int = DEFAULT_TP,
) -> dict[str, list[torch.Tensor]]:
    """Partition one Qwen3-VL-4B text encoder layer across tp cards (8Q/2KV heads, 2432 FFN/card at TP=4)."""
    if tp not in VALID_TP_SIZES:
        raise ValueError(f"Unsupported TextEnc tp={tp}; expected one of {VALID_TP_SIZES}")
    q_dim = int(wq.shape[0])
    kv_dim = int(wk.shape[0])
    ffn = int(wg.shape[0])
    if (q_dim % tp) != 0 or (kv_dim % tp) != 0 or (ffn % tp) != 0:
        raise ValueError(f"TextEnc dims ({q_dim}, {kv_dim}, {ffn}) not divisible by tp={tp}")
    qc, kvc, mc = q_dim // tp, kv_dim // tp, ffn // tp
    w_qkv, w_o, w_gu, w_down = [], [], [], []
    for c in range(tp):
        w_qkv.append(
            torch.cat(
                (wq[c * qc : (c + 1) * qc], wk[c * kvc : (c + 1) * kvc], wv[c * kvc : (c + 1) * kvc]),
                dim=0,
            ).T.contiguous()
        )
        w_o.append(wo[:, c * qc : (c + 1) * qc].T.contiguous())
        g_c = wg[c * mc : (c + 1) * mc].T.contiguous()
        u_c = wu[c * mc : (c + 1) * mc].T.contiguous()
        w_gu.append(interleave_swiglu_weight(g_c, u_c))
        w_down.append(wd[:, c * mc : (c + 1) * mc].T.contiguous())
    return {"w_qkv": w_qkv, "w_o": w_o, "w_gu": w_gu, "w_down": w_down}


def shard_pup_mlp_weights(
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    tp: int = DEFAULT_TP,
    interleaved: bool = True,
) -> dict[str, list[torch.Tensor]]:
    """Partition one 9B Qwen3.5 PUP MLP layer across tp cards (3072 FFN/card at TP=4)."""
    if tp not in VALID_TP_SIZES:
        raise ValueError(f"Unsupported PUP tp={tp}; expected one of {VALID_TP_SIZES}")
    ffn = int(wg.shape[0])
    if (ffn % tp) != 0:
        raise ValueError(f"PUP FFN={ffn} not divisible by tp={tp}")
    mc = ffn // tp
    w_gu, w_down = [], []
    for c in range(tp):
        g_c = wg[c * mc : (c + 1) * mc].T.contiguous()
        u_c = wu[c * mc : (c + 1) * mc].T.contiguous()
        w_gu.append(interleave_swiglu_weight(g_c, u_c) if interleaved else torch.cat((g_c, u_c), dim=1).contiguous())
        w_down.append(wd[:, c * mc : (c + 1) * mc].T.contiguous())
    return {"w_gu": w_gu, "w_down": w_down}


@torch.inference_mode()
def gdn_prefill_chunkwise_fp32(
    q_n: torch.Tensor,
    k_n: torch.Tensor,
    v_a: torch.Tensor,
    log_decay: torch.Tensor,
    beta_all: torch.Tensor,
    chunk_size: int = PUP_GDN_CHUNK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 chunkwise-WY BLAS-3 GDN recurrence (20x faster than Python step loop, <1e-5 diff)."""
    seq_t, nv, kd = q_n.shape
    vd = int(v_a.shape[-1])
    if seq_t == 0:
        return torch.empty((0, nv, vd), dtype=torch.float32), torch.zeros((nv, kd, vd), dtype=torch.float32)

    c_sz = max(1, min(int(chunk_size), seq_t))
    n_chunks = (seq_t + c_sz - 1) // c_sz
    t_pad = n_chunks * c_sz
    if t_pad > seq_t:
        pad = t_pad - seq_t
        q_n = F.pad(q_n, (0, 0, 0, 0, 0, pad))
        k_n = F.pad(k_n, (0, 0, 0, 0, 0, pad))
        v_a = F.pad(v_a, (0, 0, 0, 0, 0, pad))
        log_decay = F.pad(log_decay, (0, 0, 0, pad))
        beta_all = F.pad(beta_all, (0, 0, 0, pad))

    # Reshape to [n_chunks, nv, c_sz, ...] so all chunks solve L@[W, U] in one batched triangular solve
    q_c = q_n.reshape(n_chunks, c_sz, nv, kd).permute(*GDN_CHUNK_PERM).contiguous()
    k_c = k_n.reshape(n_chunks, c_sz, nv, kd).permute(*GDN_CHUNK_PERM).contiguous()
    v_c = v_a.reshape(n_chunks, c_sz, nv, vd).permute(*GDN_CHUNK_PERM).contiguous()
    g_c = log_decay.reshape(n_chunks, c_sz, nv).permute(0, 2, 1).contiguous()
    b_c = beta_all.reshape(n_chunks, c_sz, nv).permute(0, 2, 1).contiguous()

    g_cum = torch.cumsum(g_c, dim=-1)  # [N, nv, C], <= 0
    g_diff = (g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).clamp(max=0.0)
    decay_mat = torch.exp(g_diff)
    tril_strict = torch.tril(torch.ones((c_sz, c_sz), dtype=torch.float32), diagonal=-1)
    tril_incl = torch.tril(torch.ones((c_sz, c_sz), dtype=torch.float32), diagonal=0)
    eye_c = torch.eye(c_sz, dtype=torch.float32)

    kk = torch.matmul(k_c, k_c.transpose(-1, -2))
    l_mat = eye_c + (kk * decay_mat * b_c.unsqueeze(-1)) * tril_strict

    exp_g = torch.exp(g_cum)
    b_k = k_c * (b_c * exp_g).unsqueeze(-1)
    b_v = v_c * b_c.unsqueeze(-1)
    rhs = torch.cat((b_k, b_v), dim=-1)
    sol = torch.linalg.solve_triangular(l_mat, rhs, upper=False, unitriangular=True)
    w_all = sol[..., :kd]
    u_all = sol[..., kd:]

    q_dec = q_c * exp_g.unsqueeze(-1)
    qk_m = (torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_mat) * tril_incl
    g_end = g_cum[..., -1:]
    k_end = k_c * torch.exp((g_end - g_cum).clamp(max=0.0)).unsqueeze(-1)
    chunk_decay = torch.exp(g_end).unsqueeze(-1)

    s_mat = torch.zeros((nv, kd, vd), dtype=torch.float32)
    o_chunks = torch.empty((n_chunks, nv, c_sz, vd), dtype=torch.float32)
    for ci in range(n_chunks):
        delta = u_all[ci] - torch.bmm(w_all[ci], s_mat)
        o_chunks[ci] = torch.bmm(q_dec[ci], s_mat) + torch.bmm(qk_m[ci], delta)
        s_mat = s_mat * chunk_decay[ci] + torch.bmm(k_end[ci].transpose(-1, -2), delta)

    o_all = o_chunks.permute(*GDN_CHUNK_PERM).reshape(t_pad, nv, vd)
    return o_all[:seq_t].contiguous(), s_mat.contiguous()


def _te_rope_cos_sin(pos_1d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (TE_ROPE_THETA ** (torch.arange(0, TE_HEAD_DIM, 2, dtype=torch.float32) / TE_HEAD_DIM))
    freqs = torch.outer(pos_1d.float(), inv)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().unsqueeze(0).unsqueeze(0), emb.sin().unsqueeze(0).unsqueeze(0)


def _te_causal_pad_mask(real_len: int, pad_len: int) -> torch.Tensor:
    m = torch.full((pad_len, pad_len), TE_MASK_NEG_INF, dtype=torch.bfloat16)
    tril = torch.tril(torch.ones((pad_len, pad_len), dtype=torch.bool))
    valid_k = torch.arange(pad_len)[None, :] < real_len
    keep = tril & valid_k
    for q in range(real_len, pad_len):
        keep[q, :real_len] = True
    m.masked_fill_(keep, 0.0)
    return m.unsqueeze(0).unsqueeze(0)


def pup_rope_1tok(pos3: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Exact Qwen3.5 interleaved 3-axis mRoPE for 1 token (partial=0.25 -> 64 dims, theta=1e7)."""
    inv = 1.0 / (PUP_ROPE_THETA ** (np.arange(0, PUP_ROPE_DIM, 2, dtype=np.float32) / float(PUP_ROPE_DIM)))
    f = np.outer(np.asarray(pos3, dtype=np.float32), inv).astype(np.float32)
    c0, s0 = np.cos(f[0]).copy(), np.sin(f[0]).copy()
    for axis, off in ((1, 1), (2, 2)):
        idx = slice(off, PUP_MROPE_SECTION[axis] * MROPE_AXES, MROPE_AXES)
        c0[idx] = np.cos(f[axis])[idx]
        s0[idx] = np.sin(f[axis])[idx]
    return np.concatenate([c0, c0], axis=-1), np.concatenate([s0, s0], axis=-1)


def pup_rope_batch(pos3: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact Qwen3.5 interleaved 3-axis mRoPE for [3, T] positions -> (cos, sin) [T, 64] float32."""
    inv = 1.0 / (PUP_ROPE_THETA ** (np.arange(0, PUP_ROPE_DIM, 2, dtype=np.float32) / float(PUP_ROPE_DIM)))
    p3 = np.asarray(pos3, dtype=np.float32)
    f0 = p3[0][:, None] * inv[None, :]
    c0 = np.cos(f0).astype(np.float32, copy=True)
    s0 = np.sin(f0).astype(np.float32, copy=True)
    for axis, off in ((1, 1), (2, 2)):
        idx = slice(off, PUP_MROPE_SECTION[axis] * MROPE_AXES, MROPE_AXES)
        fa = p3[axis][:, None] * inv[None, idx]
        c0[:, idx] = np.cos(fa)
        s0[:, idx] = np.sin(fa)
    return np.concatenate([c0, c0], axis=-1), np.concatenate([s0, s0], axis=-1)


def pick_pup_prefill_bucket(seq_t: int) -> int:
    """Choose tightest padded sequence length bucket for 9B PUP prefill (always multiple of 32)."""
    n = max(TILE_SIZE, int(seq_t))
    for b in PUP_PREFILL_BUCKETS:
        if n <= b:
            return b
    return align_up(n, TILE_SIZE)


def pick_pup_prefill_m_block(tp_pad: int) -> int:
    """Adaptive MinimalMatmul M_block_size so small T2I prefills saturate the 11x10 Blackhole grid."""
    if tp_pad <= PUP_PREFILL_M_BLOCK_SMALL:
        return 1
    if tp_pad <= PUP_PREFILL_M_BLOCK_MED:
        return 2
    if tp_pad <= PUP_PREFILL_M_BLOCK_LARGE:
        return MM_BLOCK_SMALL
    return MM_BLOCK_LARGE


def _make_pup_gdn_quadrant_masks() -> torch.Tensor:
    """Build [1, 1, 32, 96] FP32 quadrant masks (Qtl, Qbr, Q10) for ttnn.transformer.chunk_gated_delta_rule."""
    h = PUP_GDN_MASK_QUAD_HALF
    qtl = torch.zeros((TILE_SIZE, TILE_SIZE), dtype=torch.float32)
    qtl[:h, :h] = 1.0
    qbr = torch.zeros((TILE_SIZE, TILE_SIZE), dtype=torch.float32)
    qbr[h:, h:] = 1.0
    q10 = torch.zeros((TILE_SIZE, TILE_SIZE), dtype=torch.float32)
    q10[h:, :h] = 1.0
    return torch.cat((qtl, qbr, q10), dim=-1).reshape(1, 1, TILE_SIZE, PUP_GDN_MASK_TILES * TILE_SIZE).contiguous()


def _make_rot_tmat_bf16() -> torch.Tensor:
    """Adjacent-pair RoPE transformation matrix: x @ tmat = [-x1, x0, -x3, x2, ...]."""
    m = torch.zeros((TILE_SIZE, TILE_SIZE), dtype=torch.bfloat16)
    for i in range(0, TILE_SIZE, 2):
        m[i, i + 1] = 1.0
        m[i + 1, i] = -1.0
    return m.reshape(1, 1, TILE_SIZE, TILE_SIZE).contiguous()


def _dram_view(mesh) -> dict[str, float]:
    try:
        mv = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
        nb = int(getattr(mv, "num_banks", DEFAULT_DRAM_BANKS))
        alloc = float(getattr(mv, "total_bytes_allocated_per_bank", 0)) * nb / MIB_BYTES
        free = float(getattr(mv, "total_bytes_free_per_bank", 0)) * nb / MIB_BYTES
        return {"allocated_mib": round(alloc, 1), "free_mib": round(free, 1), "total_mib": round(alloc + free, 1)}
    except Exception:
        return {}


def _torch_host_for_ttnn(t: torch.Tensor, dtype) -> torch.Tensor:
    if dtype == ttnn.float32:
        return t.float().contiguous()
    int_dts = tuple(dt for dt in (getattr(ttnn, "int32", None), getattr(ttnn, "uint32", None)) if dt is not None)
    if dtype in int_dts:
        return t.to(torch.int32).contiguous()
    return t.to(torch.bfloat16).contiguous()


def _rep_mapper(mesh):
    tp = int(mesh.shape[1])
    if tp > 1 and hasattr(ttnn, "ShardTensor2dMesh"):
        return ttnn.ShardTensor2dMesh(mesh, dims=(None, None), mesh_shape=(1, tp))
    return ttnn.ReplicateTensorToMesh(mesh)


def _shard0_mapper(mesh):
    tp = int(mesh.shape[1])
    if tp > 1 and hasattr(ttnn, "ShardTensor2dMesh"):
        return ttnn.ShardTensor2dMesh(mesh, dims=(None, 0), mesh_shape=(1, tp))
    return ttnn.ShardTensorToMesh(mesh, dim=0)


def _put_rep(mesh, t: torch.Tensor, dtype, layout=None, memory_config=None):
    if layout is None:
        layout = ttnn.TILE_LAYOUT
    if memory_config is None:
        memory_config = ttnn.DRAM_MEMORY_CONFIG
    t_h = _torch_host_for_ttnn(t, dtype)
    if int(mesh.shape[1]) == 1:
        return ttnn.from_torch(t_h, dtype=dtype, layout=layout, device=mesh, memory_config=memory_config)
    tt = ttnn.from_torch(
        t_h,
        dtype=ttnn.bfloat16 if dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b) else dtype,
        layout=layout,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG if dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b) else memory_config,
        mesh_mapper=_rep_mapper(mesh),
    )
    if dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b):
        tq = ttnn.typecast(tt, dtype)
        ttnn.deallocate(tt)
        if memory_config != ttnn.DRAM_MEMORY_CONFIG:
            ts = ttnn.to_memory_config(tq, memory_config)
            ttnn.deallocate(tq)
            return ts
        return tq
    return tt


def _put_sharded(mesh, parts: list[torch.Tensor], dtype, layout=None, memory_config=None):
    """Shard list of equal-shaped tensors along dim=0 across MeshShape(1, tp), preserving per-card rank/shape."""
    if layout is None:
        layout = ttnn.TILE_LAYOUT
    if memory_config is None:
        memory_config = ttnn.DRAM_MEMORY_CONFIG
    tp = int(mesh.shape[1])
    if tp == 1:
        return _put_rep(mesh, parts[0], dtype, layout=layout, memory_config=memory_config)
    cat = torch.cat([_torch_host_for_ttnn(p, dtype) for p in parts], dim=0).contiguous()
    tt = ttnn.from_torch(
        cat,
        dtype=ttnn.bfloat16 if dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b) else dtype,
        layout=layout,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG if dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b) else memory_config,
        mesh_mapper=_shard0_mapper(mesh),
    )
    if dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b):
        tq = ttnn.typecast(tt, dtype)
        ttnn.deallocate(tt)
        if memory_config != ttnn.DRAM_MEMORY_CONFIG:
            ts = ttnn.to_memory_config(tq, memory_config)
            ttnn.deallocate(tq)
            return ts
        return tq
    return tt


def _make_rect_grid(n_cores: int, max_x: int):
    full_rows, rem = divmod(n_cores, max_x)
    ranges = set()
    if full_rows > 0:
        ranges.add(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(max_x - 1, full_rows - 1)))
    if rem > 0:
        ranges.add(ttnn.CoreRange(ttnn.CoreCoord(0, full_rows), ttnn.CoreCoord(rem - 1, full_rows)))
    return ttnn.CoreRangeSet(ranges)


def _make_dram_width_sharded_cfg(rows: int, cols: int, num_banks: int = DEFAULT_DRAM_BANKS):
    bank_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_banks - 1, 0))})
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(bank_grid, (rows, cols // num_banks), ttnn.ShardOrientation.ROW_MAJOR),
    )


def _make_pup_1d_cfg(grid, k_dim: int, n_dim: int, ibw: int):
    del k_dim
    ntiles = (n_dim + TILE_SIZE - 1) // TILE_SIZE
    max_c = int(grid.x) * int(grid.y)
    best_cols, best_rows, best_pcn = 1, 1, ntiles
    for c in range(min(ntiles, max_c), 0, -1):
        pcn = (ntiles + c - 1) // c
        cols = min(int(grid.x), c)
        rows = (c + cols - 1) // cols
        if rows <= int(grid.y) and pcn * c >= ntiles:
            best_cols, best_rows, best_pcn = cols, rows, pcn
            break
    osw = next((w for w in PUP_1D_SUBBLOCK_CANDS if best_pcn % w == 0), 1)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(best_cols, best_rows),
        in0_block_w=ibw,
        out_subblock_h=1,
        out_subblock_w=osw,
        out_block_h=1,
        out_block_w=best_pcn,
        per_core_M=1,
        per_core_N=best_pcn,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
    )


def _host_sharded(mesh, parts: list[torch.Tensor], dtype, layout=None):
    """Create host-side sharded tensor ready for copy_host_to_device_tensor on TP=1 or TP=4."""
    if layout is None:
        layout = ttnn.TILE_LAYOUT
    tp = int(mesh.shape[1])
    if tp == 1:
        t_h = parts[0].float().contiguous() if dtype == ttnn.float32 else parts[0].to(torch.bfloat16).contiguous()
        return ttnn.from_torch(t_h, dtype=dtype, layout=layout, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    cat = torch.cat(
        [p.float() if dtype == ttnn.float32 else p.to(torch.bfloat16) for p in parts],
        dim=0,
    ).contiguous()
    return ttnn.from_torch(cat, dtype=dtype, layout=layout, mesh_mapper=_shard0_mapper(mesh))


_put_sharded_2d = _put_sharded


def _all_reduce_tp(t, tp: int, num_links: int = DEFAULT_CCL_LINKS, memory_config=None):
    if tp <= 1:
        return t
    if memory_config is not None:
        out = ttnn.all_reduce(
            t, cluster_axis=1, num_links=num_links, topology=ttnn.Topology.Ring, memory_config=memory_config
        )
    else:
        out = ttnn.all_reduce(t, cluster_axis=1, num_links=num_links, topology=ttnn.Topology.Ring)
    ttnn.deallocate(t)
    return out


# ---- 1. TP=4 Qwen3-VL-4B Text Encoder (~0.85 GiB/card, ~40 ms) ----

class Flux3TextEncoderTP4:
    """32-layer Qwen3-VL-4B text encoder sharded TP=4 on MeshDevice(1, 4) with fused GQA QKV NRS."""

    def __init__(self, mesh, bh_kernels, te_dir: str, tp: int = DEFAULT_TP, num_links: int = DEFAULT_CCL_LINKS):
        from safetensors.torch import load_file
        from tokenizers import Tokenizer

        self.mesh = mesh
        self.bh = bh_kernels
        self.te_dir = te_dir
        self.tp = tp
        self.num_links = min(int(num_links), DEFAULT_CCL_LINKS) if tp >= DEFAULT_TP else int(num_links)
        self.nh_q = TE_HEADS // tp
        self.nh_kv = TE_KV_HEADS // tp
        self.grid = mesh.compute_with_storage_grid_size()

        self.kc_mm = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=True,
        )
        self.kc_sdpa = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
            fp32_dest_acc_en=True,
        )
        self.mm_cfg = ttnn.MinimalMatmulConfig(
            M_block_size=MM_BLOCK_LARGE, K_block_size=MM_BLOCK_LARGE, N_block_size=MM_BLOCK_LARGE,
            subblock_h=MM_SUBBLOCK_FP32[0], subblock_w=MM_SUBBLOCK_FP32[1],
            compute_with_storage_grid_size=self.grid,
        )
        self.mm_cfg_sm_qkv = ttnn.MinimalMatmulConfig(
            M_block_size=TE_MM_SMALL_M_BLK, K_block_size=MM_BLOCK_LARGE, N_block_size=TE_MM_SMALL_N_BLK_QKV,
            subblock_h=MM_SUBBLOCK_FP32[0], subblock_w=MM_SUBBLOCK_FP32[1],
            compute_with_storage_grid_size=self.grid,
        )
        self.mm_cfg_sm = ttnn.MinimalMatmulConfig(
            M_block_size=TE_MM_SMALL_M_BLK, K_block_size=MM_BLOCK_LARGE, N_block_size=TE_MM_SMALL_N_BLK,
            subblock_h=MM_SUBBLOCK_FP32[0], subblock_w=MM_SUBBLOCK_FP32[1],
            compute_with_storage_grid_size=self.grid,
        )
        self._prompt_cache: OrderedDict[str, tuple[torch.Tensor, int, int]] = OrderedDict()
        self._rope_mask_cache: OrderedDict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
        self._trace_bufs: dict[str, Any] = {
            "in_h": ttnn.empty(
                (1, 1, TE_TRACE_SEQ_LEN, TE_DIM), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
            "in_cos": ttnn.empty(
                (1, 1, TE_TRACE_SEQ_LEN, TE_HEAD_DIM), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
            "in_sin": ttnn.empty(
                (1, 1, TE_TRACE_SEQ_LEN, TE_HEAD_DIM), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
            "in_mask": ttnn.empty(
                (1, 1, TE_TRACE_SEQ_LEN, TE_TRACE_SEQ_LEN), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
            "out_buf": ttnn.empty(
                (1, TE_TRACE_SEQ_LEN, len(TE_TAP_LAYERS) * TE_DIM), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
            "mm": ttnn.ReplicateTensorToMesh(mesh),
        }
        self._trace_slot: dict[str, Any] | None = None
        self._trace_warmed: bool = False
        self._trace_failed: bool = False
        self._trace_last_prompt: str | None = None
        self._trace_last_real_len: int = 0
        self.use_trace: bool = True

        t0 = time.perf_counter()
        self.tok = Tokenizer.from_file(os.path.join(te_dir, "tokenizer.json"))
        self.pad_id = self.tok.token_to_id("<|endoftext|>")

        idx = json.load(open(os.path.join(te_dir, "model.safetensors.index.json"), encoding="utf-8"))
        wm = idx["weight_map"]
        needed = {"model.language_model.embed_tokens.weight"}
        for i in range(TE_LAYERS):
            p = f"model.language_model.layers.{i}."
            for s in (
                "input_layernorm.weight", "post_attention_layernorm.weight",
                "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                "self_attn.o_proj.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight",
                "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
            ):
                needed.add(p + s)
        sd: dict[str, torch.Tensor] = {}
        for sh_name in sorted(set(wm[k] for k in needed if k in wm)):
            raw = load_file(os.path.join(te_dir, sh_name))
            for k in list(raw.keys()):
                if k in needed:
                    sd[k] = raw[k]
            del raw

        self.embed_table = sd.pop("model.language_model.embed_tokens.weight").to(torch.bfloat16)
        self.layers: list[dict[str, Any]] = []
        bf16_lo, bf16_hi = TE_BF16_DOWN_RANGE
        for i in range(TE_LAYERS):
            p = f"model.language_model.layers.{i}."
            sh = shard_flux3_textenc_layer(
                sd.pop(p + "self_attn.q_proj.weight"),
                sd.pop(p + "self_attn.k_proj.weight"),
                sd.pop(p + "self_attn.v_proj.weight"),
                sd.pop(p + "self_attn.o_proj.weight"),
                sd.pop(p + "mlp.gate_proj.weight"),
                sd.pop(p + "mlp.up_proj.weight"),
                sd.pop(p + "mlp.down_proj.weight"),
                tp=tp,
            )
            qn = sd.pop(p + "self_attn.q_norm.weight")
            kn = sd.pop(p + "self_attn.k_norm.weight")
            wd_dt = ttnn.bfloat16 if (bf16_lo <= i <= bf16_hi) else ttnn.bfloat8_b
            self.layers.append({
                "in_norm": _put_rep(mesh, sd.pop(p + "input_layernorm.weight").reshape(1, 1, 1, TE_DIM), ttnn.bfloat16),
                "post_norm": _put_rep(mesh, sd.pop(p + "post_attention_layernorm.weight").reshape(1, 1, 1, TE_DIM), ttnn.bfloat16),
                "q_norm32": _put_rep(mesh, qn.reshape(1, 1, 1, TE_HEAD_DIM).expand(1, 1, TILE_SIZE, TE_HEAD_DIM), ttnn.bfloat16),
                "k_norm32": _put_rep(mesh, kn.reshape(1, 1, 1, TE_HEAD_DIM).expand(1, 1, TILE_SIZE, TE_HEAD_DIM), ttnn.bfloat16),
                "w_qkv": _put_sharded_2d(mesh, sh["w_qkv"], ttnn.bfloat8_b),
                "w_o": _put_sharded_2d(mesh, sh["w_o"], ttnn.bfloat8_b),
                "w_gu": _put_sharded_2d(mesh, sh["w_gu"], ttnn.bfloat8_b),
                "w_down": _put_sharded_2d(mesh, sh["w_down"], wd_dt),
            })
        sd.clear()
        gc.collect()
        self.load_s = round(time.perf_counter() - t0, 2)

    def release_trace(self) -> bool:
        sl = self._trace_slot
        if sl is None:
            return False
        tid = sl.get("tid")
        if tid is not None:
            try:
                ttnn.release_trace(self.mesh, tid)
            except Exception:
                pass
        self._trace_slot = None
        self._trace_last_prompt = None
        self._trace_last_real_len = 0
        ttnn.synchronize_device(self.mesh)
        return True

    def close(self) -> None:
        self.release_trace()
        for k in ("in_h", "in_cos", "in_sin", "in_mask", "out_buf"):
            t = self._trace_bufs.get(k)
            if t is not None and t.is_allocated():
                ttnn.deallocate(t)
        self._trace_bufs.clear()
        for ly in self.layers:
            for t in ly.values():
                if t is not None and t.is_allocated():
                    ttnn.deallocate(t)
        self.layers.clear()

    def _run_traced_graph(self, in_h, in_cos, in_sin, in_mask, out_buf, seq_len: int) -> None:
        scale = TE_HEAD_DIM ** -0.5
        h = ttnn.clone(in_h)
        taps: list = []
        try:
            for i, ly in enumerate(self.layers):
                n = ttnn.rms_norm(h, epsilon=TE_EPS, weight=ly["in_norm"], compute_kernel_config=self.kc_mm)
                qkv = ttnn.experimental.minimal_matmul(
                    n, ly["w_qkv"], config=self.mm_cfg_sm_qkv, compute_kernel_config=self.kc_mm,
                )
                ttnn.deallocate(n)
                q, k, v = self.bh.qwen_gqa_qkv_nrs(
                    qkv, ly["q_norm32"], ly["k_norm32"], in_cos, in_sin,
                    self.nh_q, self.nh_kv, out_dtype=ttnn.bfloat16,
                )
                ttnn.deallocate(qkv)
                attn_flat = ttnn.transformer.scaled_dot_product_attention(
                    q, k, v, attn_mask=in_mask, is_causal=False, scale=scale,
                    compute_kernel_config=self.kc_sdpa, output_concat_heads=True,
                )
                ttnn.deallocate(q)
                ttnn.deallocate(k)
                ttnn.deallocate(v)
                o_proj = ttnn.experimental.minimal_matmul(
                    attn_flat, ly["w_o"], config=self.mm_cfg_sm, compute_kernel_config=self.kc_mm,
                )
                ttnn.deallocate(attn_flat)
                o_proj = _all_reduce_tp(o_proj, self.tp, self.num_links)
                h_mid = ttnn.add(h, o_proj)
                ttnn.deallocate(o_proj)
                if (i - 1) not in TE_TAP_SET:
                    ttnn.deallocate(h)
                h = h_mid
                n2 = ttnn.rms_norm(h, epsilon=TE_EPS, weight=ly["post_norm"], compute_kernel_config=self.kc_mm)
                sw = ttnn.experimental.minimal_matmul(
                    n2, ly["w_gu"], config=self.mm_cfg_sm, compute_kernel_config=self.kc_mm, fuse_swiglu=True,
                )
                ttnn.deallocate(n2)
                mlp = ttnn.experimental.minimal_matmul(
                    sw, ly["w_down"], config=self.mm_cfg_sm, compute_kernel_config=self.kc_mm,
                )
                ttnn.deallocate(sw)
                mlp = _all_reduce_tp(mlp, self.tp, self.num_links)
                h_next = ttnn.add(h, mlp)
                ttnn.deallocate(mlp)
                ttnn.deallocate(h)
                h = h_next
                if i in TE_TAP_SET:
                    taps.append(h)
            stacked = ttnn.concat(taps, dim=-1)
            out_v = ttnn.reshape(stacked, (1, seq_len, len(TE_TAP_LAYERS) * TE_DIM))
            ttnn.copy(out_v, out_buf)
            ttnn.deallocate(stacked)
        finally:
            for t_ in taps:
                if t_ is not None and t_.is_allocated():
                    ttnn.deallocate(t_)
            if h is not None and h.is_allocated():
                ttnn.deallocate(h)

    def _ensure_trace_slot(self, x_h4: torch.Tensor, cos_h: torch.Tensor, sin_h: torch.Tensor, mask_h: torch.Tensor):
        if self._trace_slot is not None:
            return self._trace_slot
        tb = self._trace_bufs
        in_h, in_cos, in_sin, in_mask, out_buf, mm = (
            tb["in_h"], tb["in_cos"], tb["in_sin"], tb["in_mask"], tb["out_buf"], tb["mm"]
        )
        try:
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(x_h4, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mm), in_h
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(cos_h.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=mm), in_cos
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(sin_h.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=mm), in_sin
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(mask_h.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mm), in_mask
            )
            if not self._trace_warmed:
                self._run_traced_graph(in_h, in_cos, in_sin, in_mask, out_buf, TE_TRACE_SEQ_LEN)
                ttnn.synchronize_device(self.mesh)
                self._trace_warmed = True
            tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
            try:
                self._run_traced_graph(in_h, in_cos, in_sin, in_mask, out_buf, TE_TRACE_SEQ_LEN)
            finally:
                ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
            ttnn.synchronize_device(self.mesh)
            self._trace_slot = {
                "tid": tid, "in_h": in_h, "in_cos": in_cos, "in_sin": in_sin, "in_mask": in_mask,
                "out_buf": out_buf, "mm": mm,
            }
            return self._trace_slot
        except Exception as exc:
            self._trace_failed = True
            print(f"[h3-flux3-te] trace capture unavailable ({exc}); running eager cleanly", flush=True)
            return None

    def tokenize(self, prompt: str) -> tuple[torch.Tensor, int, int, torch.Tensor]:
        text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        ids = self.tok.encode(text, add_special_tokens=False).ids[:TE_MAX_SEQ]
        real_len = len(ids)
        pad_len = min(math.ceil(max(1, real_len) / TE_PAD_MULTIPLE) * TE_PAD_MULTIPLE, TE_MAX_SEQ)
        padded = ids + [self.pad_id] * (pad_len - real_len)
        pos = torch.arange(pad_len, dtype=torch.long)
        pos[real_len:] = 1
        return torch.tensor(padded, dtype=torch.long), real_len, pad_len, pos

    def encode_to_device(self, prompt: str, allow_trace_capture: bool = True):
        """Run 32L Qwen3-VL-4B TP=4 -> [1, L, 20480] BF16 replicated on all 4 cards (traced at L=256 + LRU)."""
        if self._trace_slot is not None and self._trace_last_prompt == prompt:
            return self._trace_slot["out_buf"], TE_TRACE_SEQ_LEN, self._trace_last_real_len

        cached = self._prompt_cache.get(prompt)
        if cached is not None:
            self._prompt_cache.move_to_end(prompt)
            pe_cpu, seq_len, real_len = cached
            return _put_rep(self.mesh, pe_cpu, ttnn.bfloat16), seq_len, real_len

        ids, real_len, seq_len, pos = self.tokenize(prompt)
        l_tile = align_up(seq_len, TILE_SIZE)
        x_host = self.embed_table[ids]
        if l_tile > seq_len:
            x_host = torch.cat((x_host, torch.zeros((l_tile - seq_len, TE_DIM), dtype=torch.bfloat16)), dim=0)
            pos = torch.cat((pos, torch.ones((l_tile - seq_len,), dtype=torch.long)), dim=0)

        rm_key = (real_len, l_tile)
        rm_cached = self._rope_mask_cache.get(rm_key)
        if rm_cached is not None:
            self._rope_mask_cache.move_to_end(rm_key)
            cos_h, sin_h, mask_h = rm_cached
        else:
            cos_h, sin_h = _te_rope_cos_sin(pos)
            mask_h = _te_causal_pad_mask(real_len, l_tile)
            self._rope_mask_cache[rm_key] = (cos_h, sin_h, mask_h)
            while len(self._rope_mask_cache) > TE_PROMPT_CACHE_MAX:
                self._rope_mask_cache.popitem(last=False)

        can_trace = self.use_trace and (not self._trace_failed) and seq_len == TE_TRACE_SEQ_LEN and l_tile == TE_TRACE_SEQ_LEN
        if can_trace and (self._trace_slot is not None or allow_trace_capture):
            x_h4 = x_host.reshape(1, 1, TE_TRACE_SEQ_LEN, TE_DIM).contiguous()
            sl = self._ensure_trace_slot(x_h4, cos_h, sin_h, mask_h)
            if sl is not None:
                mm = sl["mm"]
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(x_h4, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mm), sl["in_h"]
                )
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(cos_h.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=mm),
                    sl["in_cos"],
                )
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(sin_h.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=mm),
                    sl["in_sin"],
                )
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(mask_h.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mm),
                    sl["in_mask"],
                )
                ttnn.execute_trace(self.mesh, sl["tid"], cq_id=0, blocking=False)
                self._trace_last_prompt = prompt
                self._trace_last_real_len = real_len
                return sl["out_buf"], seq_len, real_len

        use_sm = l_tile <= TE_MM_SMALL_SEQ_THRESH
        cfg_qkv = self.mm_cfg_sm_qkv if use_sm else self.mm_cfg
        cfg_mm = self.mm_cfg_sm if use_sm else self.mm_cfg

        h = _put_rep(self.mesh, x_host.reshape(1, 1, l_tile, TE_DIM), ttnn.bfloat16)
        cos = _put_rep(self.mesh, cos_h, ttnn.float32)
        sin = _put_rep(self.mesh, sin_h, ttnn.float32)
        mask = _put_rep(self.mesh, mask_h, ttnn.bfloat16)
        scale = TE_HEAD_DIM ** -0.5

        taps: list = []
        try:
            for i, ly in enumerate(self.layers):
                n = ttnn.rms_norm(h, epsilon=TE_EPS, weight=ly["in_norm"], compute_kernel_config=self.kc_mm)
                qkv = ttnn.experimental.minimal_matmul(
                    n, ly["w_qkv"], config=cfg_qkv, compute_kernel_config=self.kc_mm,
                )
                ttnn.deallocate(n)

                q, k, v = self.bh.qwen_gqa_qkv_nrs(
                    qkv, ly["q_norm32"], ly["k_norm32"], cos, sin,
                    self.nh_q, self.nh_kv, out_dtype=ttnn.bfloat16,
                )
                ttnn.deallocate(qkv)

                attn_flat = ttnn.transformer.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask, is_causal=False, scale=scale,
                    compute_kernel_config=self.kc_sdpa, output_concat_heads=True,
                )
                ttnn.deallocate(q)
                ttnn.deallocate(k)
                ttnn.deallocate(v)

                o_proj = ttnn.experimental.minimal_matmul(
                    attn_flat, ly["w_o"], config=cfg_mm, compute_kernel_config=self.kc_mm,
                )
                ttnn.deallocate(attn_flat)
                o_proj = _all_reduce_tp(o_proj, self.tp, self.num_links)

                h_mid = ttnn.add(h, o_proj)
                ttnn.deallocate(o_proj)
                if (i - 1) not in TE_TAP_SET or l_tile != seq_len:
                    ttnn.deallocate(h)
                h = h_mid

                n2 = ttnn.rms_norm(h, epsilon=TE_EPS, weight=ly["post_norm"], compute_kernel_config=self.kc_mm)
                sw = ttnn.experimental.minimal_matmul(
                    n2, ly["w_gu"], config=cfg_mm, compute_kernel_config=self.kc_mm, fuse_swiglu=True,
                )
                ttnn.deallocate(n2)
                mlp = ttnn.experimental.minimal_matmul(
                    sw, ly["w_down"], config=cfg_mm, compute_kernel_config=self.kc_mm,
                )
                ttnn.deallocate(sw)
                mlp = _all_reduce_tp(mlp, self.tp, self.num_links)

                h_next = ttnn.add(h, mlp)
                ttnn.deallocate(mlp)
                ttnn.deallocate(h)
                h = h_next

                if i in TE_TAP_SET:
                    taps.append(h if l_tile == seq_len else ttnn.slice(h, [0, 0, 0, 0], [1, 1, seq_len, TE_DIM]))

            stacked = ttnn.concat(taps, dim=-1)
            out = ttnn.reshape(stacked, (1, seq_len, len(TE_TAP_LAYERS) * TE_DIM))
            out_rm = ttnn.untilize(out, use_multicore=True)
            try:
                sh0 = ttnn.get_device_tensors(out_rm)[0] if self.tp > 1 else out_rm
                pe_cpu = ttnn.to_torch(sh0).reshape(1, seq_len, len(TE_TAP_LAYERS) * TE_DIM).to(torch.bfloat16).clone()
            finally:
                if out_rm.is_allocated():
                    ttnn.deallocate(out_rm)
            self._prompt_cache[prompt] = (pe_cpu, seq_len, real_len)
            self._prompt_cache.move_to_end(prompt)
            while len(self._prompt_cache) > TE_PROMPT_CACHE_MAX:
                self._prompt_cache.popitem(last=False)
            return out, seq_len, real_len
        finally:
            for t_ in (cos, sin, mask):
                if t_ is not None and t_.is_allocated():
                    ttnn.deallocate(t_)
            for t_ in taps:
                if t_ is not None and t_.is_allocated():
                    ttnn.deallocate(t_)
            if h is not None and h.is_allocated():
                ttnn.deallocate(h)


# ---- 2. TP=4 FLUX 3 5.6B Transformer (~1.65 GiB/card, 4 Blackhole C++ Mesh kernels + Persistent Trace) ----

class Flux3TransformerTP4:
    """5.6B FLUX 3 Image Klein Transformer sharded TP=4 on MeshDevice(1, 4) with zero-CCL L1 norm fusion."""

    def __init__(
        self,
        mesh,
        bh_kernels,
        f3_kernels,
        model_dir: str,
        tp: int = DEFAULT_TP,
        num_links: int = DEFAULT_CCL_LINKS,
        use_trace: bool = True,
    ):
        from safetensors.torch import load_file

        self.mesh = mesh
        self.bh = bh_kernels
        self.f3k = f3_kernels
        self.tp = tp
        self.num_links = min(int(num_links), DEFAULT_CCL_LINKS) if tp >= DEFAULT_TP else int(num_links)
        self.nh_local = FLUX3_HEADS // tp
        self.use_trace = use_trace
        self.grid = mesh.compute_with_storage_grid_size()
        self.arch = mesh.arch()

        self.kc_hifi4 = ttnn.init_device_compute_kernel_config(
            self.arch, math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=True,
        )
        self.kc_hifi2_acc = ttnn.init_device_compute_kernel_config(
            self.arch, math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=True,
        )
        self.kc_ln = ttnn.init_device_compute_kernel_config(
            self.arch, math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
            fp32_dest_acc_en=True,
        )
        self.tmat_bf16 = _put_rep(mesh, _make_rot_tmat_bf16(), ttnn.bfloat16)
        self.time_proj_factor = None

        t0 = time.perf_counter()
        tdir = os.path.join(model_dir, "transformer")
        idx = json.load(open(os.path.join(tdir, "diffusion_pytorch_model.safetensors.index.json"), encoding="utf-8"))
        state: dict[str, torch.Tensor] = {}
        for sh_name in sorted(set(idx["weight_map"].values())):
            state.update(load_file(os.path.join(tdir, sh_name)))

        self.time_l1_w_cpu = state.pop("timestep_embedder.linear_1.weight").T.to(torch.float32).contiguous()
        self.time_l2_w_cpu = state.pop("timestep_embedder.linear_2.weight").T.to(torch.float32).contiguous()
        self.guid_l1_w_cpu = state.pop("target_timestep_embedder.linear_1.weight").T.to(torch.float32).contiguous()
        self.guid_l2_w_cpu = state.pop("target_timestep_embedder.linear_2.weight").T.to(torch.float32).contiguous()
        self.x_emb_img_w = _put_rep(mesh, state.pop("x_embedders.image.weight").T, ttnn.bfloat16)
        self.x_emb_ref_w = _put_rep(mesh, state.pop("x_embedders.image_cond.weight").T, ttnn.bfloat16)
        self.ctx_emb_w = _put_rep(mesh, state.pop("context_embedder.weight").T, ttnn.bfloat16)
        self.proj_out_w = _put_rep(mesh, state.pop("proj_out.weight").T, ttnn.bfloat16)

        self.time_mod_img_w_cpu = torch.cat([state.pop(k) for k in MOD_SOURCES_IMG], dim=0).T.to(torch.float32).contiguous()
        self.time_mod_img_b_cpu = torch.cat([
            torch.full((FLUX3_DIM,), 1.0 if i in MOD_SCALE_IDX_IMG else 0.0, dtype=torch.float32)
            for i in range(MOD_IMG_COUNT)
        ]).contiguous()

        self.time_mod_zero_w_cpu = torch.cat([state.pop(k) for k in MOD_SOURCES_ZERO], dim=0).T.to(torch.float32).contiguous()
        self.time_mod_zero_b_cpu = torch.cat([
            torch.full((FLUX3_DIM,), 1.0 if i in MOD_SCALE_IDX_ZERO else 0.0, dtype=torch.float32)
            for i in range(MOD_ZERO_COUNT)
        ]).contiguous()
        self._cpu_sig_cache: dict[tuple, tuple[list, list, list]] = {}
        self._dev_sig_cache: dict[tuple, dict[str, Any]] = {}

        def _load_group(st_prefix: str, count: int) -> list[dict[str, Any]]:
            grp = []
            for i in range(count):
                sh = shard_flux3_transformer_block(state, f"{st_prefix}.{i}", tp=tp, half_split=True)
                for suf in (
                    "attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight", "attn.to_out.0.weight",
                    "attn.norm_q.weight", "attn.norm_k.weight", "ff.linear_in.weight", "ff.linear_out.weight",
                ):
                    state.pop(f"{st_prefix}.{i}.{suf}")
                nq32 = sh["norm_q"].reshape(1, 1, 1, FLUX3_HEAD_DIM).expand(1, 1, TILE_SIZE, FLUX3_HEAD_DIM)
                nk32 = sh["norm_k"].reshape(1, 1, 1, FLUX3_HEAD_DIM).expand(1, 1, TILE_SIZE, FLUX3_HEAD_DIM)
                grp.append({
                    "to_qkv_w": _put_sharded_2d(mesh, sh["to_qkv"], ttnn.bfloat8_b),
                    "norm_q_w32": _put_rep(mesh, nq32, ttnn.bfloat16),
                    "norm_k_w32": _put_rep(mesh, nk32, ttnn.bfloat16),
                    "proj_mlp_w": _put_sharded_2d(mesh, sh["proj_mlp"], ttnn.bfloat8_b),
                    "proj_out_w": _put_sharded_2d(mesh, sh["proj_out"], ttnn.bfloat8_b),
                })
            return grp

        self.txt_blocks = _load_group("txt_mode_blocks", FLUX3_N_MODE)
        self.img_blocks = _load_group("mode_blocks.image", FLUX3_N_MODE)
        self.ref_blocks = _load_group("mode_blocks.image_cond", FLUX3_N_MODE)
        self.joint_blocks = _load_group("single_transformer_blocks", FLUX3_N_JOINT)
        state.clear()
        gc.collect()

        self.use_sp = (
            self.tp == DEFAULT_TP
            and hasattr(ttnn.experimental, "reduce_scatter_minimal_async")
            and hasattr(ttnn.experimental, "reduce_scatter_minimal_async_create_intermediate_buffer")
            and hasattr(ttnn.experimental, "high_bw_all_gather")
        )
        self._rs_sems: list[list] = []
        self._rs_bar_sems: list = []
        if self.use_sp:
            all_cores = ttnn.CoreRangeSet(
                {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(int(self.grid.x) - 1, int(self.grid.y) - 1))}
            )
            self._rs_sems = [
                [ttnn.create_global_semaphore(self.mesh, all_cores, 0) for _ in range(RS_CONTIG_SEM_COUNT)]
                for _ in range(RS_PINGPONG_DEPTH)
            ]
            self._rs_bar_sems = [
                ttnn.create_global_semaphore(self.mesh, all_cores, 0) for _ in range(RS_PINGPONG_DEPTH)
            ]
            ttnn.synchronize_device(self.mesh)

        self.tier_cfgs = {k: self._build_tier_cfg(k) for k in ("ultra_exact", "balanced", "fast")}
        self.active_slot: dict[str, Any] | None = None
        self.warmed_shapes: set[tuple] = set()
        self._host_sig_cache: dict[tuple, tuple[list, list, list]] = {}
        self._rope_dev_cache: OrderedDict[tuple, tuple[Any, Any]] = OrderedDict()
        self.load_s = round(time.perf_counter() - t0, 2)

    def _build_tier_cfg(self, tkey: str) -> dict[str, Any]:
        ts = TIER_SPECS[tkey]
        e_fid, e_fp32 = ts["edge_mm"]
        m_fid, m_fp32 = ts["mid_mm"]
        es_fid, es_xa, es_q8 = ts["edge_sdpa"]
        ms_fid, ms_xa, ms_q8 = ts["mid_sdpa"]

        def mk_mm(fid, fp32):
            return ttnn.init_device_compute_kernel_config(
                self.arch, math_fidelity=getattr(ttnn.MathFidelity, fid),
                math_approx_mode=False, fp32_dest_acc_en=fp32, packer_l1_acc=True,
            )

        def mk_sd(fid, approx):
            return ttnn.init_device_compute_kernel_config(
                self.arch, math_fidelity=getattr(ttnn.MathFidelity, fid),
                math_approx_mode=approx, fp32_dest_acc_en=False,
            )

        kc_safe = mk_sd("HiFi2", False)
        edge_io8 = bool(ts.get("edge_bfp8_io", False))
        return {
            "edge": dict(
                kc_mm=mk_mm(e_fid, e_fp32), kc_sdpa=mk_sd(es_fid, es_xa), kc_sdpa_safe=kc_safe,
                sdpa_mf=getattr(ttnn.MathFidelity, es_fid),
                fp32_mm=e_fp32, exp_approx=es_xa, q_bfp8=es_q8, x_c_bfp8=bool(ts["edge_xc_bfp8"]),
                qkv_mf=ttnn.MathFidelity.HiFi2 if edge_io8 else ttnn.MathFidelity.HiFi4,
                qkv_out_bfp8=edge_io8, p_out_bfp8=edge_io8,
            ),
            "mid": dict(
                kc_mm=mk_mm(m_fid, m_fp32), kc_sdpa=mk_sd(ms_fid, ms_xa), kc_sdpa_safe=kc_safe,
                sdpa_mf=getattr(ttnn.MathFidelity, ms_fid),
                fp32_mm=m_fp32, exp_approx=ms_xa, q_bfp8=ms_q8, x_c_bfp8=True,
                qkv_mf=ttnn.MathFidelity.HiFi2, qkv_out_bfp8=True, p_out_bfp8=True,
            ),
            "mid_range": ts["mid_range"],
            "img_mid_range": ts["img_mid_range"] or NO_MID_RANGE,
        }

    def _clear_dev_sig_cache(self) -> None:
        for entry in self._dev_sig_cache.values():
            for t_ in entry.get("owned", ()):
                if t_ is not None and t_.is_allocated():
                    ttnn.deallocate(t_)
        self._dev_sig_cache.clear()

    def clear_trace_cache(self) -> None:
        sl = self.active_slot
        if sl is not None:
            for tid in sl["tids"].values():
                try:
                    ttnn.release_trace(self.mesh, tid)
                except Exception:
                    pass
            for t in sl["owned"]:
                if t is not None and t.is_allocated():
                    ttnn.deallocate(t)
            self.active_slot = None
        self._clear_dev_sig_cache()
        ttnn.synchronize_device(self.mesh)

    def close(self) -> None:
        self.clear_trace_cache()
        for t_tup in getattr(self, "_txt_batch_aux", {}).values():
            for t_ in t_tup:
                if t_ is not None and t_.is_allocated():
                    ttnn.deallocate(t_)
        if hasattr(self, "_txt_batch_aux"):
            self._txt_batch_aux.clear()
        for dc, ds in self._rope_dev_cache.values():
            if dc is not None and dc.is_allocated():
                ttnn.deallocate(dc)
            if ds is not None and ds.is_allocated():
                ttnn.deallocate(ds)
        self._rope_dev_cache.clear()
        for attr in (
            "tmat_bf16", "time_proj_factor", "time_l1_w", "time_l2_w", "guid_l1_w", "guid_l2_w",
            "x_emb_img_w", "x_emb_ref_w", "ctx_emb_w", "proj_out_w",
            "time_mod_img_w", "time_mod_img_b", "time_mod_zero_w", "time_mod_zero_b",
        ):
            t = getattr(self, attr, None)
            if t is not None and t.is_allocated():
                ttnn.deallocate(t)
                setattr(self, attr, None)
        for grp in (self.txt_blocks, self.img_blocks, self.ref_blocks, self.joint_blocks):
            for blk in grp:
                for t in blk.values():
                    if t is not None and t.is_allocated():
                        ttnn.deallocate(t)
            grp.clear()

    def _make_mm_cfg(
        self, seq_len: int, fp32_mm: bool, is_mlp: bool = False, is_out: bool = False, bfp8_in: bool = False,
        is_qkv_bfp8_out: bool = False,
    ):
        if seq_len <= M_SMALL_THRESHOLD:
            mb, kb, nb = MM_BLOCK_SMALL, MM_BLOCK_LARGE, MM_BLOCK_LARGE
        elif fp32_mm:
            mb, kb, nb = MM_BLOCK_LARGE, MM_BLOCK_LARGE, MM_BLOCK_LARGE
        elif bfp8_in:
            if is_mlp:
                mb, kb, nb = MM_BLOCK_M_LARGE, MM_BLOCK_K_MLP, MM_BLOCK_LARGE
            elif is_out:
                mb, kb, nb = MM_BLOCK_M_OUT, MM_BLOCK_K_OUT, MM_BLOCK_LARGE
            elif seq_len >= FLUX3_10REF_SEQ_THRESH:
                mb, kb, nb = MM_BLOCK_M_QKV_BF16, MM_BLOCK_K_QKV, MM_BLOCK_N_QKV_10REF if is_qkv_bfp8_out else MM_BLOCK_LARGE
            else:
                mb, kb, nb = MM_BLOCK_M_LARGE, MM_BLOCK_K_QKV, MM_BLOCK_LARGE
        else:
            mb = MM_BLOCK_M_OUT_BF16 if is_out else (MM_BLOCK_M_LARGE if is_mlp else MM_BLOCK_M_QKV_BF16)
            kb = MM_BLOCK_LARGE
            nb = MM_BLOCK_LARGE
        sh, sw = MM_SUBBLOCK_FP32 if fp32_mm else MM_SUBBLOCK_BF16
        return ttnn.MinimalMatmulConfig(
            M_block_size=mb, K_block_size=kb, N_block_size=nb,
            subblock_h=sh, subblock_w=sw, compute_with_storage_grid_size=self.grid,
        )

    def _reduce_scatter_sp(self, sl: dict[str, Any], x_4d, slot_idx: int):
        key = (tuple(int(d) for d in x_4d.shape), x_4d.dtype)
        s_idx = slot_idx % RS_PINGPONG_DEPTH
        inter_b, out_b, pen_b = sl["rs_bufs"][key][s_idx]
        return ttnn.experimental.reduce_scatter_minimal_async(
            x_4d,
            dim=SP_SHARD_DIM_4D,
            multi_device_global_semaphore=self._rs_sems[s_idx],
            barrier_semaphore=self._rs_bar_sems[s_idx],
            persistent_output_buffers=[inter_b, out_b, pen_b],
            num_links=self.num_links,
            topology=ttnn.Topology.Ring,
            cluster_axis=1,
            num_workers_per_link=RS_CONTIG_NUM_WORKERS,
            num_buffers_per_channel=RS_CONTIG_BUFFERS_PER_CHANNEL,
            chunks_per_sync=RS_CONTIG_CHUNKS_PER_SYNC,
        )

    def _all_gather_sp(self, sl: dict[str, Any], x_sp_4d):
        out_shape = (
            int(x_sp_4d.shape[0]),
            int(x_sp_4d.shape[1]),
            int(x_sp_4d.shape[SP_SHARD_DIM_4D]) * self.tp,
            int(x_sp_4d.shape[-1]),
        )
        buf = sl["ag_bufs"][(out_shape, x_sp_4d.dtype)]
        ttnn.experimental.high_bw_all_gather(
            x_sp_4d, SP_SHARD_DIM_4D, output_tensor=buf, cluster_axis=1, num_links=self.num_links
        )
        return buf

    def _pick_sdpa_chunks(self, seq_len: int, q_bfp8: bool) -> tuple[int, int]:
        if seq_len <= TXT_SDPA_THRESHOLD:
            return SDPA_TXT_Q_CHUNK, SDPA_TXT_K_CHUNK
        if q_bfp8:
            if seq_len >= FLUX3_10REF_SEQ_THRESH:
                return SDPA_Q_CHUNK_10REF, SDPA_K_CHUNK_10REF
            if seq_len == FLUX3_1REF_SEQ_10K:
                return SDPA_Q_CHUNK_1REF, SDPA_K_CHUNK_1REF
            kc = next((c for c in SDPA_K_CHUNKS_BFP8 if (seq_len % c) == 0), SDPA_K_CHUNKS_BFP8[-1])
            return SDPA_Q_CHUNK_LARGE, kc
        if (seq_len % SDPA_K_CHUNK_BF16_HI) == 0:
            kc = SDPA_K_CHUNK_BF16_HI
        elif (seq_len % SDPA_K_CHUNK_BF16_MID) == 0:
            kc = SDPA_K_CHUNK_BF16_MID
        else:
            kc = SDPA_K_CHUNK_BF16_LO
        return SDPA_Q_CHUNK_LARGE, kc

    def _pick_sdpa_cfg(self, seq_len: int, q_bfp8: bool, exp_approx: bool):
        qc, kc = self._pick_sdpa_chunks(seq_len, q_bfp8)
        return ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(self.grid.x, self.grid.y),
            q_chunk_size=qc, k_chunk_size=kc, exp_approx_mode=exp_approx,
        )

    def _get_cpu_schedule_mods(self, sig: list[float]):
        skey = tuple(sig)
        cached = self._cpu_sig_cache.get(skey)
        if cached is not None:
            return cached
        n_steps = len(sig) - 1
        mi_all, mz_all, dt_all = [], [], []
        for k in range(n_steps):
            mi_k, mz_k = compute_flux3_temb_cpu(
                fed_timestep(sig[k]),
                fed_timestep(sig[k + 1]),
                self.time_l1_w_cpu,
                self.time_l2_w_cpu,
                self.guid_l1_w_cpu,
                self.guid_l2_w_cpu,
                self.time_mod_img_w_cpu,
                self.time_mod_img_b_cpu,
                self.time_mod_zero_w_cpu,
                self.time_mod_zero_b_cpu,
                dim=FLUX3_DIM,
            )
            mi_all.append(mi_k)
            mz_all.append(mz_k)
            dt_all.append(float(sig[k + 1] - sig[k]))
        cached = (mi_all, mz_all, dt_all)
        self._cpu_sig_cache[skey] = cached
        return cached

    def _get_dev_schedule_tables(
        self, sig: list[float], has_ref: bool, use_bh_img: bool, use_bh_ref: bool, use_bh_jnt: bool, use_sp_jnt: bool,
    ) -> dict[str, Any]:
        dkey = (tuple(sig), bool(has_ref), bool(use_bh_img), bool(use_bh_ref), bool(use_bh_jnt), bool(use_sp_jnt))
        cached = self._dev_sig_cache.get(dkey)
        if cached is not None:
            return cached
        self._clear_dev_sig_cache()
        mi_all, mz_all, dt_all = self._get_cpu_schedule_mods(sig)
        n_steps = len(dt_all)
        owned: list = []

        def _put_bf16(t: torch.Tensor):
            d_t = _put_rep(self.mesh, t.to(torch.bfloat16).contiguous(), ttnn.bfloat16)
            owned.append(d_t)
            return d_t

        def _seg1_row(v: torch.Tensor) -> torch.Tensor:
            return v.reshape(1, 1, FLUX3_DIM).expand(1, TILE_SIZE, FLUX3_DIM)

        def _seg3_rows(va: torch.Tensor, vb: torch.Tensor, vc: torch.Tensor) -> torch.Tensor:
            return torch.cat([_seg1_row(va), _seg1_row(vb), _seg1_row(vc)], dim=1)

        # Batched [n_steps, 1, FLUX3_DIM] txt_blocks modulation vectors
        txt_sh = _put_bf16(torch.stack([mz[0] for mz in mz_all], dim=0).unsqueeze(1))
        txt_sc = _put_bf16(torch.stack([mz[1] for mz in mz_all], dim=0).unsqueeze(1))
        txt_g = _put_bf16(torch.stack([mz[2] for mz in mz_all], dim=0).unsqueeze(1))

        steps_dev: list[dict[str, Any]] = []
        for k in range(n_steps):
            mi, mz = mi_all[k], mz_all[k]
            st_d: dict[str, Any] = {}
            dt_t = _put_rep(self.mesh, torch.tensor([[dt_all[k]]], dtype=torch.float32), ttnn.float32)
            owned.append(dt_t)
            st_d["dt"] = dt_t
            if use_bh_img:
                st_d["img_seg1"] = tuple(_put_bf16(_seg1_row(mi[i])) for i in range(MOD_SEG_STRIDE))
            else:
                st_d["img_fb"] = tuple(_put_bf16(mi[i].reshape(1, 1, FLUX3_DIM)) for i in range(MOD_SEG_STRIDE))
            if has_ref:
                r0 = MOD_REF_START_IDX
                if use_bh_ref:
                    st_d["ref_seg1"] = tuple(_put_bf16(_seg1_row(mz[r0 + i])) for i in range(MOD_SEG_STRIDE))
                else:
                    st_d["ref_fb"] = tuple(
                        _put_bf16(mz[r0 + i].reshape(1, 1, FLUX3_DIM)) for i in range(MOD_SEG_STRIDE)
                    )
            ji0, jt0, jr0 = MOD_JIMG_START_IDX, MOD_JTXT_START_IDX, MOD_JREF_START_IDX
            if use_bh_jnt:
                # Joint order is [img, txt, ref, pad]: row 0=img, row 1=txt, row 2=ref (or txt if T2I)
                st_d["jnt_seg3"] = tuple(
                    _put_bf16(_seg3_rows(mi[ji0 + i], mz[jt0 + i], mz[jr0 + i] if has_ref else mz[jt0 + i]))
                    for i in range(MOD_SEG_STRIDE)
                )
            else:
                st_d["jnt_fb"] = (
                    tuple(_put_bf16(mi[ji0 + i].reshape(1, 1, FLUX3_DIM)) for i in range(MOD_SEG_STRIDE)),
                    tuple(_put_bf16(mz[jt0 + i].reshape(1, 1, FLUX3_DIM)) for i in range(MOD_SEG_STRIDE)),
                    tuple(_put_bf16(mz[jr0 + i].reshape(1, 1, FLUX3_DIM)) for i in range(MOD_SEG_STRIDE)),
                )
            f_shape = (1, 1, 1, FLUX3_DIM) if use_sp_jnt else (1, 1, FLUX3_DIM)
            st_d["final_sc"] = _put_bf16(mi[MOD_FINAL_SCALE_IDX].reshape(f_shape))
            st_d["final_sh"] = _put_bf16(mi[MOD_FINAL_SHIFT_IDX].reshape(f_shape))
            if use_bh_jnt:
                fsh = mi[MOD_FINAL_SHIFT_IDX]
                fsc = mi[MOD_FINAL_SCALE_IDX]
                st_d["final_seg3"] = (
                    _put_bf16(_seg3_rows(fsh, fsh, fsh)),
                    _put_bf16(_seg3_rows(fsc, fsc, fsc)),
                )
            steps_dev.append(st_d)

        entry = {"owned": owned, "txt_mods": (txt_sh, txt_sc, txt_g), "steps": steps_dev}
        self._dev_sig_cache[dkey] = entry
        return entry

    def _run_txt_blocks_batched(self, sl: dict[str, Any], txt_mods, n_steps: int, seq_l: int):
        """Run all 5 txt_blocks across all n_steps in one batched [n_steps, seq_l, 3072] pass (5 ARs vs 80!)."""
        txt_sh, txt_sc, txt_g = txt_mods
        cfg = self.tier_cfgs["ultra_exact"]["edge"]
        total_seq = n_steps * seq_l
        rope_c, rope_s, cu_txt = self._get_txt_batch_aux(n_steps, seq_l, sl["rope_txt_c"], sl["rope_txt_s"])
        t = ttnn.repeat(sl["dev_prompt_emb"], (n_steps, 1, 1))
        sdpa_pc = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(self.grid.x, self.grid.y),
            q_chunk_size=SDPA_TXT_Q_CHUNK,
            k_chunk_size=SDPA_TXT_K_CHUNK,
            exp_approx_mode=False,
        )
        mc_qkv = self._make_mm_cfg(total_seq, cfg["fp32_mm"], is_mlp=False, bfp8_in=cfg["x_c_bfp8"])
        mc_mlp = self._make_mm_cfg(total_seq, cfg["fp32_mm"], is_mlp=True, bfp8_in=cfg["x_c_bfp8"])
        mc_out = self._make_mm_cfg(total_seq, cfg["fp32_mm"], is_out=True, bfp8_in=cfg["q_bfp8"])
        qkv_out_dt = ttnn.bfloat8_b if cfg.get("qkv_out_bfp8", False) else ttnn.bfloat16
        q_dt = ttnn.bfloat8_b if cfg["q_bfp8"] else ttnn.bfloat16
        mlp_dt = ttnn.bfloat8_b if cfg["q_bfp8"] else ttnn.bfloat16
        for blk in self.txt_blocks:
            ln = ttnn.layer_norm(t, epsilon=FLUX3_LN_EPS, compute_kernel_config=self.kc_ln)
            sc = ttnn.multiply(ln, txt_sc)
            ttnn.deallocate(ln)
            ad = ttnn.add(sc, txt_sh)
            ttnn.deallocate(sc)
            x_c = ttnn.reshape(ad, (1, total_seq, FLUX3_DIM))
            if cfg["x_c_bfp8"]:
                x_c8 = ttnn.typecast(x_c, ttnn.bfloat8_b)
                ttnn.deallocate(x_c)
                x_c = x_c8
            qf, kf, vf = ttnn.experimental.minimal_matmul_split(
                x_c, blk["to_qkv_w"], chunks=QKV_CHUNKS, dim=-1, config=mc_qkv,
                compute_kernel_config=cfg["kc_mm"], dtype=qkv_out_dt,
            )
            q, k, v = self.bh.qkv_nrs_halfsplit_bfp8(
                qf, kf, vf, blk["norm_q_w32"], blk["norm_k_w32"],
                rope_c, rope_s, self.nh_local,
                out_dtype=q_dt, kv_dtype=ttnn.bfloat8_b,
                hgrp=FLUX3_QKV_HGRP, math_fidelity=cfg.get("qkv_mf", ttnn.MathFidelity.HiFi4),
            )
            ttnn.deallocate(qf)
            ttnn.deallocate(kf)
            ttnn.deallocate(vf)
            x_a_4d = ttnn.transformer.scaled_dot_product_attention(
                q, k, v, is_causal=False, cu_window_seqlens=cu_txt,
                program_config=sdpa_pc, compute_kernel_config=cfg["kc_sdpa_safe"], output_concat_heads=True,
            )
            ttnn.deallocate(q)
            ttnn.deallocate(k)
            ttnn.deallocate(v)
            x_a = ttnn.squeeze(x_a_4d, 0)
            mlp = ttnn.experimental.minimal_matmul(
                x_c, blk["proj_mlp_w"], config=mc_mlp, compute_kernel_config=cfg["kc_mm"],
                dtype=mlp_dt, fuse_swiglu=True,
            )
            ttnn.deallocate(x_c)
            p_loc = ttnn.experimental.minimal_matmul(
                [x_a, mlp], blk["proj_out_w"], config=mc_out,
                compute_kernel_config=cfg["kc_mm"], dtype=ttnn.bfloat16,
            )
            ttnn.deallocate(x_a)
            ttnn.deallocate(mlp)
            p_all = _all_reduce_tp(p_loc, self.tp, self.num_links)
            p3 = ttnn.reshape(p_all, (n_steps, seq_l, FLUX3_DIM))
            t_next = ttnn.addcmul(t, p3, txt_g)
            ttnn.deallocate(t)
            ttnn.deallocate(p_all)
            t = t_next
        return t

    def _get_txt_batch_aux(self, n_steps: int, seq_l: int, rope_txt_c, rope_txt_s):
        key = ("txt_batch_aux", n_steps, seq_l)
        aux = getattr(self, "_txt_batch_aux", None)
        if aux is None:
            aux = {}
            self._txt_batch_aux = aux
        cached = aux.get(key)
        if cached is not None:
            return cached
        rc = ttnn.repeat(rope_txt_c, (1, 1, n_steps, 1))
        rs = ttnn.repeat(rope_txt_s, (1, 1, n_steps, 1))
        cu = ttnn.from_torch(
            torch.arange(0, (n_steps + 1) * seq_l, seq_l, dtype=torch.int32),
            dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        aux[key] = (rc, rs, cu)
        return rc, rs, cu

    def _run_block(
        self, sl: dict[str, Any], blk, cfg, x, seq_len: int, n_img: int, n_mid: int,
        rope_cos, rope_sin, seg_tbl, mods_fallback, last: bool, pre_xc, next_norm_dt,
        sp_mode: bool = False, x_is_full: bool = True, rs_slot: int = 0,
        s_logical: int | None = None, sp_slice_last: bool = False,
        final_seg3_tbl=None,
    ):
        norm_out_dt = ttnn.bfloat8_b if cfg["x_c_bfp8"] else ttnn.bfloat16
        use_bh_seg = (
            (seg_tbl is not None)
            and (seq_len >= BH_SEG_MIN_SEQ)
            and (n_img % TILE_SIZE == 0)
            and (n_mid % TILE_SIZE == 0)
        )
        xc_owned = True
        if pre_xc is not None:
            if sp_mode:
                xc_full_4d = self._all_gather_sp(sl, pre_xc)
                ttnn.deallocate(pre_xc)
                x_c = ttnn.reshape(xc_full_4d, (1, seq_len, FLUX3_DIM))
                xc_owned = False
            else:
                x_c = pre_xc
        elif use_bh_seg:
            b_tbl, w_tbl, _g_tbl = seg_tbl
            x_c = self.f3k.layernorm_seg3(x, w_tbl, b_tbl, n_img, n_mid, norm_out_dt)
        else:
            shift, scale1, _gate = mods_fallback
            ln = ttnn.layer_norm(x, epsilon=FLUX3_LN_EPS, compute_kernel_config=self.kc_ln)
            sc = ttnn.multiply(ln, scale1)
            ttnn.deallocate(ln)
            ad = ttnn.add(sc, shift)
            ttnn.deallocate(sc)
            if norm_out_dt == ttnn.bfloat8_b:
                x_c = ttnn.typecast(ad, ttnn.bfloat8_b)
                ttnn.deallocate(ad)
            else:
                x_c = ad

        qkv_out_bfp8 = bool(cfg.get("qkv_out_bfp8", False))
        mc_qkv = self._make_mm_cfg(
            seq_len, cfg["fp32_mm"], is_mlp=False, bfp8_in=cfg["x_c_bfp8"], is_qkv_bfp8_out=qkv_out_bfp8,
        )
        qkv_out_dt = ttnn.bfloat8_b if qkv_out_bfp8 else ttnn.bfloat16
        qf, kf, vf = ttnn.experimental.minimal_matmul_split(
            x_c, blk["to_qkv_w"], chunks=QKV_CHUNKS, dim=-1, config=mc_qkv,
            compute_kernel_config=cfg["kc_mm"], dtype=qkv_out_dt,
        )

        q_dt = ttnn.bfloat8_b if cfg["q_bfp8"] else ttnn.bfloat16
        q, k, v = self.bh.qkv_nrs_halfsplit_bfp8(
            qf, kf, vf, blk["norm_q_w32"], blk["norm_k_w32"],
            rope_cos, rope_sin, self.nh_local,
            out_dtype=q_dt, kv_dtype=ttnn.bfloat8_b,
            hgrp=FLUX3_QKV_HGRP, math_fidelity=cfg.get("qkv_mf", ttnn.MathFidelity.HiFi4),
        )
        ttnn.deallocate(qf)
        ttnn.deallocate(kf)
        ttnn.deallocate(vf)

        qc, kc = self._pick_sdpa_chunks(seq_len, cfg["q_bfp8"])
        partial_q = (seq_len % qc != 0)
        use_safe = (seq_len < M_1K_THRESHOLD) or partial_q
        eff_kc_sdpa = cfg["kc_sdpa_safe"] if use_safe else cfg["kc_sdpa"]
        eff_xa = False if use_safe else cfg["exp_approx"]
        use_masked_sdpa = (s_logical is not None) and (s_logical < seq_len) and (seq_len <= M_1K_THRESHOLD)
        if use_masked_sdpa:
            sdpa_mf = ttnn.MathFidelity.HiFi2 if use_safe else cfg["sdpa_mf"]
            x_a_4d = self.bh.dense_sdpa_masked(
                q, k, v, s_logical=s_logical, q_chunk=qc, k_chunk=kc,
                math_fidelity=sdpa_mf, exp_approx=eff_xa, out_dtype=q_dt,
            )
        else:
            sdpa_pc = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=(self.grid.x, self.grid.y),
                q_chunk_size=qc, k_chunk_size=kc, exp_approx_mode=eff_xa,
            )
            x_a_4d = ttnn.transformer.scaled_dot_product_attention(
                q, k, v, is_causal=False, program_config=sdpa_pc,
                compute_kernel_config=eff_kc_sdpa, output_concat_heads=True,
            )
        ttnn.deallocate(q)
        ttnn.deallocate(k)
        ttnn.deallocate(v)
        x_a = ttnn.squeeze(x_a_4d, 0)

        mlp_seq = seq_len
        slice_last_nimg = (
            last
            and (n_img < seq_len)
            and ((not sp_mode) or (sp_slice_last and (n_img % (self.tp * TILE_SIZE) == 0)))
        )
        if slice_last_nimg:
            x_c_s = ttnn.slice(x_c, [0, 0, 0], [1, n_img, FLUX3_DIM])
            x_a_s = ttnn.slice(x_a, [0, 0, 0], [1, n_img, FLUX3_DIM // self.tp])
            if xc_owned:
                ttnn.deallocate(x_c)
            ttnn.deallocate(x_a)
            x_c, x_a = x_c_s, x_a_s
            xc_owned = True
            if not sp_mode:
                x_s = ttnn.slice(x, [0, 0, 0], [1, n_img, FLUX3_DIM])
                ttnn.deallocate(x)
                x = x_s
            mlp_seq = n_img

        mlp_dt = ttnn.bfloat8_b if cfg["q_bfp8"] else ttnn.bfloat16
        mc_mlp = self._make_mm_cfg(mlp_seq, cfg["fp32_mm"], is_mlp=True, bfp8_in=cfg["x_c_bfp8"])
        mlp = ttnn.experimental.minimal_matmul(
            x_c, blk["proj_mlp_w"], config=mc_mlp, compute_kernel_config=cfg["kc_mm"],
            dtype=mlp_dt, fuse_swiglu=True,
        )
        if xc_owned:
            ttnn.deallocate(x_c)

        mc_out = self._make_mm_cfg(mlp_seq, cfg["fp32_mm"], is_out=True, bfp8_in=cfg["q_bfp8"])
        p_out_dt = ttnn.bfloat8_b if (sp_mode and cfg.get("p_out_bfp8", False)) else ttnn.bfloat16
        p_loc = ttnn.experimental.minimal_matmul(
            [x_a, mlp], blk["proj_out_w"], config=mc_out,
            compute_kernel_config=cfg["kc_mm"], dtype=p_out_dt,
        )
        ttnn.deallocate(x_a)
        ttnn.deallocate(mlp)

        p_owned = True
        if sp_mode:
            p_4d = ttnn.reshape(p_loc, (1, 1, mlp_seq, FLUX3_DIM))
            p = self._reduce_scatter_sp(sl, p_4d, rs_slot)
            ttnn.deallocate(p_loc)
            p_owned = False
        else:
            p = _all_reduce_tp(p_loc, self.tp, self.num_links)

        x_owned = True
        eff_slice_x_sp = sp_mode and x_is_full
        if slice_last_nimg and sp_mode:
            x_full_4d = self._all_gather_sp(sl, x)
            ttnn.deallocate(x)
            x = ttnn.reshape(x_full_4d, (1, seq_len, FLUX3_DIM))
            x_owned = False
            eff_slice_x_sp = True

        next_xc = None
        if use_bh_seg and last and (final_seg3_tbl is not None):
            fb_tbl, fw_tbl, g_tbl = final_seg3_tbl
            out, next_xc = self.f3k.addcmul_layernorm_seg3_v2(
                x, p, g_tbl, fw_tbl, fb_tbl, n_img, 0 if slice_last_nimg else n_mid, ttnn.bfloat16,
                sp_mode=sp_mode, slice_x_sp=eff_slice_x_sp,
            )
        elif use_bh_seg and (next_norm_dt is not None) and (not last):
            b_tbl, w_tbl, g_tbl = seg_tbl
            out, next_xc = self.f3k.addcmul_layernorm_seg3_v2(
                x, p, g_tbl, w_tbl, b_tbl, n_img, n_mid, next_norm_dt,
                sp_mode=sp_mode, slice_x_sp=eff_slice_x_sp,
            )
        elif use_bh_seg:
            _b_tbl, _w_tbl, g_tbl = seg_tbl
            out = self.f3k.addcmul_seg3(
                x, p, g_tbl, n_img, 0 if slice_last_nimg else n_mid,
                sp_mode=sp_mode, slice_x_sp=eff_slice_x_sp,
            )
        else:
            gate = mods_fallback[2]
            if last and int(gate.shape[1]) > 1:
                gs = ttnn.slice(gate, [0, 0, 0], [1, n_img, FLUX3_DIM])
                out = ttnn.addcmul(x, p, gs)
                ttnn.deallocate(gs)
            else:
                out = ttnn.addcmul(x, p, gate)
        if x_owned:
            ttnn.deallocate(x)
        if p_owned:
            ttnn.deallocate(p)
        return out, next_xc

    def _copy_step_mods(self, sl: dict[str, Any], st_d: dict[str, Any]) -> None:
        ttnn.copy(st_d["dt"], sl["dev_dt"])
        if not sl["use_bh_jnt"]:
            ttnn.copy(st_d["final_sc"], sl["dev_fsc"])
            ttnn.copy(st_d["final_sh"], sl["dev_fsh"])
        if sl["use_bh_img"]:
            for src, dst in zip(st_d["img_seg1"], sl["dev_img_seg1"]):
                ttnn.copy(src, dst)
        else:
            for src, dst in zip(st_d["img_fb"], sl["dev_img_fb"]):
                ttnn.copy(src, dst)
        if sl["has_ref"]:
            if sl["use_bh_ref"]:
                for src, dst in zip(st_d["ref_seg1"], sl["dev_ref_seg1"]):
                    ttnn.copy(src, dst)
            else:
                for src, dst in zip(st_d["ref_fb"], sl["dev_ref_fb"]):
                    ttnn.copy(src, dst)
        if sl["use_bh_jnt"]:
            for src, dst in zip(st_d["jnt_seg3"], sl["dev_jnt_seg3"]):
                ttnn.copy(src, dst)
            for src, dst in zip(st_d["final_seg3"], sl["dev_final_seg3"]):
                ttnn.copy(src, dst)
        else:
            for src_g, dst_g in zip(st_d["jnt_fb"], sl["dev_jnt_fb"]):
                for src, dst in zip(src_g, dst_g):
                    ttnn.copy(src, dst)

    def _forward_hoisted(
        self, sl: dict[str, Any], tc: dict[str, Any], n_img: int, n_ref: int, n_ref_pad: int, seq_l: int,
    ):
        has_ref = n_ref > 0
        seq_real = n_img + seq_l + n_ref
        seq_pad = sl["seq_pad"]
        use_bh_img = sl["use_bh_img"]
        use_sp_img = sl["use_sp_img"]
        use_bh_ref = sl["use_bh_ref"]
        use_sp_ref = sl["use_sp_ref"]
        use_bh_jnt = sl["use_bh_jnt"]
        use_sp_jnt = sl["use_sp_jnt"]
        sp_slice_last = sl["sp_slice_last"]

        x = ttnn.matmul(sl["dev_lat"], self.x_emb_img_w, compute_kernel_config=self.kc_hifi2_acc)
        img_seg1 = sl["dev_img_seg1"] if use_bh_img else None
        m_img = sl["dev_img_fb"] if not use_bh_img else None
        img_lo, img_hi = tc["img_mid_range"]
        pre_xc = None
        for i, blk in enumerate(self.img_blocks):
            bcfg = tc["mid"] if (img_lo <= i < img_hi) else tc["edge"]
            nxt_dt = None
            if use_bh_img and (i + 1 < len(self.img_blocks)):
                nc = tc["mid"] if (img_lo <= (i + 1) < img_hi) else tc["edge"]
                nxt_dt = ttnn.bfloat8_b if nc["x_c_bfp8"] else ttnn.bfloat16
            x, pre_xc = self._run_block(
                sl, blk, bcfg, x, n_img, n_img, 0, sl["rope_img_c"], sl["rope_img_s"],
                img_seg1, m_img, False, pre_xc, nxt_dt,
                sp_mode=use_sp_img, x_is_full=(i == 0), rs_slot=i,
            )
        x_owned = True
        if use_sp_img:
            x_full_4d = self._all_gather_sp(sl, x)
            ttnn.deallocate(x)
            x_view = ttnn.reshape(x_full_4d, (1, n_img, FLUX3_DIM))
            if has_ref and n_ref_pad == n_img:
                x = ttnn.clone(x_view)
                x_owned = True
            else:
                x = x_view
                x_owned = False

        # [img, txt, ref, pad] joint token order (destroys 1-ref & 10-ref 4-cliff collapse!)
        parts = [x, sl["dev_txt_step"]]
        owned_parts = [x] if x_owned else []
        if has_ref:
            r = ttnn.clone(sl["dev_ref_emb"])
            ref_seg1 = sl["dev_ref_seg1"] if use_bh_ref else None
            m_ref = sl["dev_ref_fb"] if not use_bh_ref else None
            r_lo, r_hi = tc["img_mid_range"]
            r_pre = None
            for i, blk in enumerate(self.ref_blocks):
                bcfg = tc["mid"] if (r_lo <= i < r_hi) else tc["edge"]
                nxt_dt = None
                if use_bh_ref and (i + 1 < len(self.ref_blocks)):
                    nc = tc["mid"] if (r_lo <= (i + 1) < r_hi) else tc["edge"]
                    nxt_dt = ttnn.bfloat8_b if nc["x_c_bfp8"] else ttnn.bfloat16
                r, r_pre = self._run_block(
                    sl, blk, bcfg, r, n_ref_pad, n_ref_pad, 0, sl["rope_ref_c"], sl["rope_ref_s"],
                    ref_seg1, m_ref, False, r_pre, nxt_dt,
                    sp_mode=use_sp_ref, x_is_full=(i == 0), rs_slot=i, s_logical=n_ref,
                )
            if use_sp_ref:
                r_full_4d = self._all_gather_sp(sl, r)
                ttnn.deallocate(r)
                r = ttnn.reshape(r_full_4d, (1, n_ref_pad, FLUX3_DIM))
            else:
                owned_parts.append(r)
            parts.append(r)

        seq = ttnn.concat(parts, dim=1)
        for pt in owned_parts:
            ttnn.deallocate(pt)

        seg3_tbl = sl["dev_jnt_seg3"] if use_bh_jnt else None
        tok_fb = None
        if not use_bh_jnt:
            j_img, j_txt, j_ref = sl["dev_jnt_fb"]
            r_img = ttnn.concat(list(j_img), dim=-1)
            r_txt = ttnn.concat(list(j_txt), dim=-1)
            r_ref = ttnn.concat(list(j_ref), dim=-1) if has_ref else ttnn.zeros_like(r_img)
            mods3 = ttnn.concat([r_img, r_txt, r_ref], dim=1)
            ttnn.deallocate(r_img)
            ttnn.deallocate(r_txt)
            ttnn.deallocate(r_ref)
            mods_pad = ttnn.pad(mods3, [(0, 0), (0, ONEHOT_K - SEG3_ROWS), (0, 0)], value=0.0)
            ttnn.deallocate(mods3)
            tok = ttnn.matmul(sl["onehot"], mods_pad, compute_kernel_config=self.kc_hifi4)
            ttnn.deallocate(mods_pad)
            tok_fb = (
                ttnn.slice(tok, [0, 0, 0], [1, seq_pad, FLUX3_DIM]),
                ttnn.slice(tok, [0, 0, FLUX3_DIM], [1, seq_pad, 2 * FLUX3_DIM]),
                ttnn.slice(tok, [0, 0, 2 * FLUX3_DIM], [1, seq_pad, SEG3_ROWS * FLUX3_DIM]),
            )
            ttnn.deallocate(tok)

        j_lo, j_hi = tc["mid_range"]
        j_pre = None
        final_seg3_tbl = (
            (sl["dev_final_seg3"][0], sl["dev_final_seg3"][1], seg3_tbl[2]) if use_bh_jnt else None
        )
        for i, blk in enumerate(self.joint_blocks):
            is_last = (i + 1 == len(self.joint_blocks))
            bcfg = tc["mid"] if (j_lo <= i < j_hi) else tc["edge"]
            nxt_dt = None
            if use_bh_jnt and not is_last:
                nc = tc["mid"] if (j_lo <= (i + 1) < j_hi) else tc["edge"]
                nxt_dt = ttnn.bfloat8_b if nc["x_c_bfp8"] else ttnn.bfloat16
            seq, j_pre = self._run_block(
                sl, blk, bcfg, seq, seq_pad, n_img, seq_l, sl["rope_jnt_c"], sl["rope_jnt_s"],
                seg3_tbl, tok_fb, is_last, j_pre, nxt_dt,
                sp_mode=use_sp_jnt, x_is_full=(i == 0), rs_slot=i,
                s_logical=seq_real, sp_slice_last=sp_slice_last,
                final_seg3_tbl=final_seg3_tbl if is_last else None,
            )
        if tok_fb is not None:
            for t_ in tok_fb:
                ttnn.deallocate(t_)

        if j_pre is not None:
            ttnn.deallocate(seq)
            ad_out = j_pre
        else:
            ln_out = ttnn.layer_norm(seq, epsilon=FLUX3_LN_EPS, compute_kernel_config=self.kc_ln)
            ttnn.deallocate(seq)
            sc_out = ttnn.multiply(ln_out, sl["dev_fsc"])
            ttnn.deallocate(ln_out)
            ad_out = ttnn.add(sc_out, sl["dev_fsh"])
            ttnn.deallocate(sc_out)
        noise = ttnn.matmul(ad_out, self.proj_out_w, compute_kernel_config=self.kc_hifi2_acc)
        ttnn.deallocate(ad_out)
        noise_borrowed = False
        if use_sp_jnt:
            n_full_4d = self._all_gather_sp(sl, noise)
            ttnn.deallocate(noise)
            if sp_slice_last:
                noise = ttnn.reshape(n_full_4d, (1, n_img, FLUX3_IN_CHANNELS))
                noise_borrowed = True
            else:
                n_full = ttnn.reshape(n_full_4d, (1, seq_pad, FLUX3_IN_CHANNELS))
                noise = ttnn.slice(n_full, [0, 0, 0], [1, n_img, FLUX3_IN_CHANNELS])
        return noise, noise_borrowed

    def _get_or_put_rope(self, rkey: tuple, ids_builder, valid_len: int | None = None):
        cached = self._rope_dev_cache.get(rkey)
        if cached is not None:
            self._rope_dev_cache.move_to_end(rkey)
            return cached
        c, s = build_rope_f3(ids_builder(), half_split=True, valid_len=valid_len)
        dc = _put_rep(self.mesh, c.unsqueeze(0).unsqueeze(0), ttnn.float32)
        ds = _put_rep(self.mesh, s.unsqueeze(0).unsqueeze(0), ttnn.float32)
        self._rope_dev_cache[rkey] = (dc, ds)
        self._rope_dev_cache.move_to_end(rkey)
        active_rkeys = self.active_slot.get("rope_keys", ()) if self.active_slot is not None else ()
        while len(self._rope_dev_cache) > ROPE_DEV_CACHE_MAX:
            old_k = next((k for k in self._rope_dev_cache if k not in active_rkeys and k != rkey), None)
            if old_k is None:
                break
            oc, os_ = self._rope_dev_cache.pop(old_k)
            if oc is not None and oc.is_allocated():
                ttnn.deallocate(oc)
            if os_ is not None and os_.is_allocated():
                ttnn.deallocate(os_)
        return dc, ds

    def _step_slot_tier(
        self, sl: dict[str, Any], tkey: str, n_img: int, n_ref: int, n_ref_pad: int, seq_l: int,
    ) -> None:
        dev_lat = sl["dev_lat"]
        dev_lat_f32 = sl["dev_lat_f32"]
        dev_dt = sl["dev_dt"]
        noise, noise_borrowed = self._forward_hoisted(sl, self.tier_cfgs[tkey], n_img, n_ref, n_ref_pad, seq_l)
        dn = ttnn.multiply(noise, dev_dt)
        if not noise_borrowed:
            ttnn.deallocate(noise)
        s_f32 = ttnn.add(dev_lat_f32, dn)
        ttnn.deallocate(dn)
        ttnn.copy(s_f32, dev_lat_f32)
        upd = ttnn.typecast(s_f32, ttnn.bfloat16)
        ttnn.deallocate(s_f32)
        ttnn.copy(upd, dev_lat)
        ttnn.deallocate(upd)

    def _ensure_tier_traced(
        self, sl: dict[str, Any], tkey: str, h_tok: int, w_tok: int, n_ref: int, n_ref_pad: int, seq_l: int
    ) -> None:
        if tkey in sl["tids"]:
            return
        n_img = h_tok * w_tok
        wkey = (h_tok, w_tok, n_ref, n_ref_pad, seq_l, tkey, self.use_sp)
        if wkey not in self.warmed_shapes:
            self._step_slot_tier(sl, tkey, n_img, n_ref, n_ref_pad, seq_l)
            ttnn.synchronize_device(self.mesh)
            self.warmed_shapes.add(wkey)
        if not self.use_trace or sl.get("trace_failed", False):
            return
        try:
            tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
            try:
                self._step_slot_tier(sl, tkey, n_img, n_ref, n_ref_pad, seq_l)
            finally:
                ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
            ttnn.synchronize_device(self.mesh)
            sl["tids"][tkey] = tid
            sl["traced"] = True
        except Exception as exc:
            for tid in sl["tids"].values():
                try:
                    ttnn.release_trace(self.mesh, tid)
                except Exception:
                    pass
            sl["tids"].clear()
            sl["traced"] = False
            sl["trace_failed"] = True
            print(f"[h3-flux3-tp4] trace capture unavailable ({exc}); running eager cleanly", flush=True)

    def _run_txt_prep_graph(self, sl: dict[str, Any], n_steps: int, seq_l: int) -> None:
        p_emb = ttnn.matmul(sl["dev_pe"], self.ctx_emb_w, compute_kernel_config=self.kc_hifi2_acc)
        ttnn.copy(p_emb, sl["dev_prompt_emb"])
        ttnn.deallocate(p_emb)
        if sl["has_ref"]:
            r_emb = ttnn.matmul(sl["dev_ref_raw"], self.x_emb_ref_w, compute_kernel_config=self.kc_hifi2_acc)
            ttnn.copy(r_emb, sl["dev_ref_emb"])
            ttnn.deallocate(r_emb)
        txt_out = self._run_txt_blocks_batched(sl, sl["dev_txt_mods"], n_steps, seq_l)
        for k in range(n_steps):
            tk = ttnn.slice(txt_out, [k, 0, 0], [k + 1, seq_l, FLUX3_DIM])
            ttnn.copy(tk, sl["dev_txt_steps"][k])
            ttnn.deallocate(tk)
        ttnn.deallocate(txt_out)

    def _ensure_txt_prep_traced(self, sl: dict[str, Any], seq_l: int) -> None:
        if "txt_prep" in sl["tids"]:
            return
        wkey = ("txt_prep", seq_l, sl["has_ref"], sl["n_ref_pad"])
        if wkey not in self.warmed_shapes:
            self._run_txt_prep_graph(sl, ULTRA_V2_NUM_STEPS, seq_l)
            ttnn.synchronize_device(self.mesh)
            self.warmed_shapes.add(wkey)
        if not self.use_trace or sl.get("trace_failed", False):
            return
        try:
            tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
            try:
                self._run_txt_prep_graph(sl, ULTRA_V2_NUM_STEPS, seq_l)
            finally:
                ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
            ttnn.synchronize_device(self.mesh)
            sl["tids"]["txt_prep"] = tid
        except Exception as exc:
            print(f"[h3-flux3-tp4] txt_prep trace unavailable ({exc}); running eager", flush=True)

    def _build_slot(self, skey, h_tok, w_tok, n_ref, n_ref_pad, seq_l, seq_pad, ref_grids):
        n_img = h_tok * w_tok
        has_ref = n_ref > 0
        seq_real = n_img + seq_l + n_ref
        owned: list = []
        tids: dict[str, Any] = {}
        try:
            rg_tup = tuple(ref_grids)
            rk_img = ("img", h_tok, w_tok)
            rk_txt = ("txt", seq_l)
            rk_ref = ("ref_pad_z", rg_tup, n_ref, n_ref_pad) if has_ref else None
            rk_jnt = ("jnt_itr_pad_z", h_tok, w_tok, seq_l, rg_tup, seq_real, seq_pad)

            def _make_ref_pad_ids():
                r_ids = make_ref_ids(ref_grids)
                pad_r = n_ref_pad - int(r_ids.shape[0])
                if pad_r > 0:
                    r_ids = torch.cat([r_ids, torch.zeros((pad_r, ROPE_NUM_AXES), dtype=torch.float32)], dim=0)
                return r_ids

            def _make_jnt_pad_ids():
                parts = [make_img_ids(h_tok, w_tok), make_txt_ids(seq_l)]
                if has_ref:
                    parts.append(make_ref_ids(ref_grids))
                j_ids = torch.cat(parts, dim=0)
                pad_j = seq_pad - int(j_ids.shape[0])
                if pad_j > 0:
                    j_ids = torch.cat([j_ids, torch.zeros((pad_j, ROPE_NUM_AXES), dtype=torch.float32)], dim=0)
                return j_ids

            ric, ris = self._get_or_put_rope(rk_img, lambda: make_img_ids(h_tok, w_tok))
            rtc, rts = self._get_or_put_rope(rk_txt, lambda: make_txt_ids(seq_l))
            rrc, rrs = self._get_or_put_rope(rk_ref, _make_ref_pad_ids, valid_len=n_ref) if has_ref else (None, None)
            rjc, rjs = self._get_or_put_rope(rk_jnt, _make_jnt_pad_ids, valid_len=seq_real)
            rope_keys = tuple(k for k in (rk_img, rk_txt, rk_ref, rk_jnt) if k is not None)

            sp_mult = self.tp * TILE_SIZE
            use_bh_img = (n_img >= BH_SEG_MIN_SEQ) and (n_img % TILE_SIZE == 0)
            use_sp_img = self.use_sp and use_bh_img and (n_img % sp_mult == 0)
            use_bh_ref = has_ref and (n_ref_pad >= BH_SEG_MIN_SEQ) and (n_ref_pad % TILE_SIZE == 0)
            use_sp_ref = self.use_sp and use_bh_ref and (n_ref_pad % sp_mult == 0)
            use_bh_jnt = (seq_pad >= BH_SEG_MIN_SEQ) and (n_img % TILE_SIZE == 0) and (seq_l % TILE_SIZE == 0)
            use_sp_jnt = self.use_sp and use_bh_jnt and (seq_pad % sp_mult == 0)
            sp_slice_last = (
                use_sp_jnt
                and (n_img < seq_pad)
                and ((seq_pad - n_img) >= FLUX3_SP_SLICE_LAST_MIN_EXTRA)
                and (n_img % sp_mult == 0)
            )

            onehot = None
            if not use_bh_jnt:
                oh = torch.zeros((1, seq_pad, ONEHOT_K), dtype=torch.bfloat16)
                oh[0, :n_img, 0] = 1.0
                oh[0, n_img : n_img + seq_l, 1] = 1.0
                if has_ref:
                    oh[0, n_img + seq_l : n_img + seq_l + n_ref_pad, 2] = 1.0
                onehot = _put_rep(self.mesh, oh, ttnn.bfloat16)
                owned.append(onehot)

            def _alloc_rep(shape, dt=ttnn.bfloat16):
                t_ = _put_rep(self.mesh, torch.zeros(shape, dtype=torch.float32 if dt == ttnn.float32 else torch.bfloat16), dt)
                owned.append(t_)
                return t_

            dev_pe = _alloc_rep((1, seq_l, FLUX3_CTX_DIM), ttnn.bfloat16)
            dev_ref_raw = _alloc_rep((1, n_ref_pad, FLUX3_IN_CHANNELS), ttnn.bfloat16) if has_ref else None
            dev_prompt_emb = _alloc_rep((1, seq_l, FLUX3_DIM), ttnn.bfloat16)
            dev_ref_emb = _alloc_rep((1, n_ref_pad, FLUX3_DIM), ttnn.bfloat16) if has_ref else None
            dev_lat = _alloc_rep((1, n_img, FLUX3_IN_CHANNELS), ttnn.bfloat16)
            dev_lat_f32 = _alloc_rep((1, n_img, FLUX3_IN_CHANNELS), ttnn.float32)
            dev_txt_step = _alloc_rep((1, seq_l, FLUX3_DIM), ttnn.bfloat16)
            dev_txt_steps = [_alloc_rep((1, seq_l, FLUX3_DIM), ttnn.bfloat16) for _ in range(ULTRA_V2_NUM_STEPS)]
            dev_txt_mods = tuple(
                _alloc_rep((ULTRA_V2_NUM_STEPS, 1, FLUX3_DIM), ttnn.bfloat16) for _ in range(MOD_SEG_STRIDE)
            )
            dev_dt = _alloc_rep((1, 1), ttnn.float32)
            f_shape = (1, 1, 1, FLUX3_DIM) if use_sp_jnt else (1, 1, FLUX3_DIM)
            dev_fsc = _alloc_rep(f_shape, ttnn.bfloat16)
            dev_fsh = _alloc_rep(f_shape, ttnn.bfloat16)
            dev_final_seg3 = (
                (_alloc_rep((1, SEG3_ROWS * TILE_SIZE, FLUX3_DIM)), _alloc_rep((1, SEG3_ROWS * TILE_SIZE, FLUX3_DIM)))
                if use_bh_jnt
                else None
            )

            dev_img_seg1 = tuple(_alloc_rep((1, TILE_SIZE, FLUX3_DIM)) for _ in range(MOD_SEG_STRIDE)) if use_bh_img else None
            dev_img_fb = tuple(_alloc_rep((1, 1, FLUX3_DIM)) for _ in range(MOD_SEG_STRIDE)) if not use_bh_img else None
            dev_ref_seg1 = (
                tuple(_alloc_rep((1, TILE_SIZE, FLUX3_DIM)) for _ in range(MOD_SEG_STRIDE))
                if (has_ref and use_bh_ref)
                else None
            )
            dev_ref_fb = (
                tuple(_alloc_rep((1, 1, FLUX3_DIM)) for _ in range(MOD_SEG_STRIDE))
                if (has_ref and not use_bh_ref)
                else None
            )
            dev_jnt_seg3 = (
                tuple(_alloc_rep((1, SEG3_ROWS * TILE_SIZE, FLUX3_DIM)) for _ in range(MOD_SEG_STRIDE))
                if use_bh_jnt
                else None
            )
            dev_jnt_fb = (
                tuple(tuple(_alloc_rep((1, 1, FLUX3_DIM)) for _ in range(MOD_SEG_STRIDE)) for _ in range(SEG3_ROWS))
                if not use_bh_jnt
                else None
            )

            rs_bufs: dict[tuple, list[tuple]] = {}
            ag_bufs: dict[tuple, Any] = {}
            if self.use_sp:
                sp_seqs: list[int] = []
                if use_sp_img:
                    sp_seqs.append(n_img)
                if use_sp_ref and n_ref_pad not in sp_seqs:
                    sp_seqs.append(n_ref_pad)
                if use_sp_jnt and seq_pad not in sp_seqs:
                    sp_seqs.append(seq_pad)
                shard_2d = ttnn.ShardTensor2dMesh(
                    self.mesh, dims=(None, SP_SHARD_DIM_4D), mesh_shape=(1, self.tp)
                )
                rep_2d = _rep_mapper(self.mesh)
                for sp_s in sp_seqs:
                    in_sh = (1, 1, sp_s, FLUX3_DIM)
                    host_tpl = torch.zeros(in_sh, dtype=torch.bfloat16)
                    for rs_dt in (ttnn.bfloat16, ttnn.bfloat8_b):
                        probe_t = ttnn.from_torch(
                            host_tpl,
                            dtype=rs_dt,
                            layout=ttnn.TILE_LAYOUT,
                            device=self.mesh,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            mesh_mapper=rep_2d,
                        )
                        try:
                            slots = []
                            for _ in range(RS_PINGPONG_DEPTH):
                                ic_pair = ttnn.experimental.reduce_scatter_minimal_async_create_intermediate_buffer(
                                    probe_t, SP_SHARD_DIM_4D, cluster_axis=1, topology=ttnn.Topology.Ring
                                )
                                out_b = ttnn.from_torch(
                                    host_tpl,
                                    dtype=rs_dt,
                                    layout=ttnn.TILE_LAYOUT,
                                    device=self.mesh,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                    mesh_mapper=shard_2d,
                                )
                                slots.append((ic_pair[0], out_b, ic_pair[1]))
                                owned.extend([ic_pair[0], out_b, ic_pair[1]])
                            rs_bufs[(in_sh, rs_dt)] = slots
                        finally:
                            if probe_t.is_allocated():
                                ttnn.deallocate(probe_t)
                    for ag_dt in (ttnn.bfloat16, ttnn.bfloat8_b):
                        ag_b = _put_rep(self.mesh, host_tpl, ag_dt)
                        ag_bufs[(in_sh, ag_dt)] = ag_b
                        owned.append(ag_b)
                if use_sp_jnt:
                    n_ag_s = n_img if sp_slice_last else seq_pad
                    n_sh = (1, 1, n_ag_s, FLUX3_IN_CHANNELS)
                    ag_n = _put_rep(self.mesh, torch.zeros(n_sh, dtype=torch.bfloat16), ttnn.bfloat16)
                    ag_bufs[(n_sh, ttnn.bfloat16)] = ag_n
                    owned.append(ag_n)
                ttnn.synchronize_device(self.mesh)

            return {
                "key": skey, "tids": tids, "owned": owned, "rope_keys": rope_keys,
                "rs_bufs": rs_bufs, "ag_bufs": ag_bufs,
                "has_ref": has_ref, "n_ref_pad": n_ref_pad, "seq_pad": seq_pad,
                "use_bh_img": use_bh_img, "use_sp_img": use_sp_img,
                "use_bh_ref": use_bh_ref, "use_sp_ref": use_sp_ref,
                "use_bh_jnt": use_bh_jnt, "use_sp_jnt": use_sp_jnt,
                "sp_slice_last": sp_slice_last,
                "dev_pe": dev_pe, "dev_ref_raw": dev_ref_raw,
                "dev_prompt_emb": dev_prompt_emb, "dev_ref_emb": dev_ref_emb,
                "dev_lat": dev_lat, "dev_lat_f32": dev_lat_f32,
                "dev_txt_step": dev_txt_step, "dev_txt_steps": dev_txt_steps, "dev_txt_mods": dev_txt_mods,
                "dev_dt": dev_dt, "dev_fsc": dev_fsc, "dev_fsh": dev_fsh, "dev_final_seg3": dev_final_seg3,
                "dev_img_seg1": dev_img_seg1, "dev_img_fb": dev_img_fb,
                "dev_ref_seg1": dev_ref_seg1, "dev_ref_fb": dev_ref_fb,
                "dev_jnt_seg3": dev_jnt_seg3, "dev_jnt_fb": dev_jnt_fb,
                "onehot": onehot,
                "rope_img_c": ric, "rope_img_s": ris, "rope_txt_c": rtc, "rope_txt_s": rts,
                "rope_ref_c": rrc, "rope_ref_s": rrs, "rope_jnt_c": rjc, "rope_jnt_s": rjs,
                "traced": False, "trace_failed": False,
            }
        except Exception:
            for tid in tids.values():
                try:
                    ttnn.release_trace(self.mesh, tid)
                except Exception:
                    pass
            for t_ in owned:
                if t_ is not None and t_.is_allocated():
                    ttnn.deallocate(t_)
            ttnn.synchronize_device(self.mesh)
            raise

    def denoise(
        self, pe_dev, seq_l: int, init_lat: torch.Tensor, h_tok: int, w_tok: int,
        ref_toks: torch.Tensor | None, ref_grids: list[tuple[int, int]], profile_name: str,
    ):
        prof = PROFILES[profile_name]
        n_steps = prof["n_steps"]
        kmode = prof["kernel_mode"]
        n_img = h_tok * w_tok
        has_ref = ref_toks is not None and len(ref_grids) > 0
        n_ref = sum(rh * rw for rh, rw in ref_grids) if has_ref else 0
        n_ref_pad, _seq_real, seq_pad = flux3_padded_layout(n_img, seq_l, n_ref)
        if seq_pad > FLUX3_S_MAX:
            raise ValueError(f"FLUX 3 padded sequence S_pad={seq_pad} exceeds S_MAX={FLUX3_S_MAX}")

        tier_family = "balanced" if kmode == "balanced" else "std"
        skey = (h_tok, w_tok, n_ref, seq_l, tier_family, tuple(ref_grids))
        t_setup0 = time.perf_counter()
        trace_hit = self.active_slot is not None and self.active_slot["key"] == skey
        if not trace_hit:
            self.clear_trace_cache()
            self.active_slot = self._build_slot(
                skey, h_tok, w_tok, n_ref, n_ref_pad, seq_l, seq_pad, ref_grids,
            )

        sl = self.active_slot
        sig = flux3_sigmas(n_steps, n_img)
        sched = self._get_dev_schedule_tables(
            sig, has_ref, sl["use_bh_img"], sl["use_bh_ref"], sl["use_bh_jnt"], sl["use_sp_jnt"],
        )
        steps_dev = sched["steps"]
        step_tiers = build_step_tier_map(kmode, n_steps)
        needed_tiers = tuple(dict.fromkeys(step_tiers))
        use_txt_prep_trace = (n_steps == ULTRA_V2_NUM_STEPS)
        had_all_tiers = (
            trace_hit
            and all(tk in sl["tids"] for tk in needed_tiers)
            and ((not use_txt_prep_trace) or ("txt_prep" in sl["tids"]))
        )
        # Ensure batched txt_blocks aux buffers exist before ANY trace capture
        self._get_txt_batch_aux(n_steps, seq_l, sl["rope_txt_c"], sl["rope_txt_s"])

        # Copy inputs into persistent slot buffers (ZERO device allocations on trace_hit=True!)
        ttnn.copy(pe_dev, sl["dev_pe"])
        if has_ref:
            ref_in = ref_toks
            if n_ref_pad > n_ref:
                pad_z = torch.zeros((1, n_ref_pad - n_ref, FLUX3_IN_CHANNELS), dtype=ref_toks.dtype)
                ref_in = torch.cat([ref_toks, pad_z], dim=1).contiguous()
            h_ref = ttnn.from_torch(
                ref_in.to(torch.bfloat16).contiguous(),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
            ttnn.copy_host_to_device_tensor(h_ref, sl["dev_ref_raw"])

        if use_txt_prep_trace:
            for src_m, dst_m in zip(sched["txt_mods"], sl["dev_txt_mods"]):
                ttnn.copy(src_m, dst_m)

        unwarmed = [
            tk for tk in needed_tiers
            if (h_tok, w_tok, n_ref, n_ref_pad, seq_l, tk, self.use_sp) not in self.warmed_shapes
        ]
        need_any_capture = unwarmed or any(tk not in sl["tids"] for tk in needed_tiers) or (
            use_txt_prep_trace and ("txt_prep" not in sl["tids"])
        )
        if need_any_capture:
            if sl["tids"]:
                for tid in sl["tids"].values():
                    try:
                        ttnn.release_trace(self.mesh, tid)
                    except Exception:
                        pass
                sl["tids"].clear()
                sl["traced"] = False
            self._copy_step_mods(sl, steps_dev[0])
            if use_txt_prep_trace:
                wkey_tp = ("txt_prep", seq_l, sl["has_ref"], sl["n_ref_pad"])
                if wkey_tp not in self.warmed_shapes:
                    self._run_txt_prep_graph(sl, ULTRA_V2_NUM_STEPS, seq_l)
                    ttnn.synchronize_device(self.mesh)
                    self.warmed_shapes.add(wkey_tp)
            for tk in unwarmed:
                self._step_slot_tier(sl, tk, n_img, n_ref, n_ref_pad, seq_l)
                ttnn.synchronize_device(self.mesh)
                self.warmed_shapes.add((h_tok, w_tok, n_ref, n_ref_pad, seq_l, tk, self.use_sp))
            if use_txt_prep_trace:
                self._ensure_txt_prep_traced(sl, seq_l)
            for tk in needed_tiers:
                self._ensure_tier_traced(sl, tk, h_tok, w_tok, n_ref, n_ref_pad, seq_l)

        h_init_f32 = ttnn.from_torch(
            init_lat.to(torch.float32).contiguous(),
            dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        h_init = ttnn.from_torch(
            init_lat.to(torch.bfloat16).contiguous(),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        ttnn.copy_host_to_device_tensor(h_init_f32, sl["dev_lat_f32"])
        ttnn.copy_host_to_device_tensor(h_init, sl["dev_lat"])
        setup_s = time.perf_counter() - t_setup0

        t_den0 = time.perf_counter()
        if use_txt_prep_trace and ("txt_prep" in sl["tids"]):
            ttnn.execute_trace(self.mesh, sl["tids"]["txt_prep"], cq_id=0, blocking=False)
        else:
            p_emb = ttnn.matmul(sl["dev_pe"], self.ctx_emb_w, compute_kernel_config=self.kc_hifi2_acc)
            ttnn.copy(p_emb, sl["dev_prompt_emb"])
            ttnn.deallocate(p_emb)
            if has_ref:
                r_emb = ttnn.matmul(sl["dev_ref_raw"], self.x_emb_ref_w, compute_kernel_config=self.kc_hifi2_acc)
                ttnn.copy(r_emb, sl["dev_ref_emb"])
                ttnn.deallocate(r_emb)
            txt_out = self._run_txt_blocks_batched(sl, sched["txt_mods"], n_steps, seq_l)
            for k in range(n_steps):
                tk = ttnn.slice(txt_out, [k, 0, 0], [k + 1, seq_l, FLUX3_DIM])
                ttnn.copy(tk, sl["dev_txt_steps"][k])
                ttnn.deallocate(tk)
            ttnn.deallocate(txt_out)

        use_traced = sl["traced"] and all(tk in sl["tids"] for tk in needed_tiers)
        tids = sl["tids"]
        for k in range(n_steps):
            self._copy_step_mods(sl, steps_dev[k])
            ttnn.copy(sl["dev_txt_steps"][k], sl["dev_txt_step"])
            if use_traced:
                ttnn.execute_trace(self.mesh, tids[step_tiers[k]], cq_id=0, blocking=False)
            else:
                self._step_slot_tier(sl, step_tiers[k], n_img, n_ref, n_ref_pad, seq_l)
        ttnn.synchronize_device(self.mesh)
        den_s = time.perf_counter() - t_den0

        metrics = {
            "n_steps": n_steps,
            "n_evals": n_steps,
            "denoise_s": round(den_s, ROUND_S_DIGITS),
            "s_per_eval": round(den_s / max(1, n_steps), ROUND_ENC_DIGITS),
            "setup_s": round(setup_s, ROUND_S_DIGITS),
            "trace_hit": had_all_tiers and sl["traced"],
            "traced": sl["traced"],
            "n_ref": n_ref,
            "L": seq_l,
        }
        return sl["dev_lat"], metrics


# ---- 3. TP=4 9B Qwen3.5 Prompt Upsampler + 27L PUP ViT (~2.25 GiB/card, host embed_tokens) ----

class Flux3PupTP4:
    """32L Qwen3.5 9B (24 GDN + 8 Attn) + 27L ViT sharded TP=4 on MeshDevice(1, 4), host embed_tokens."""

    def __init__(
        self,
        mesh,
        f3_kernels,
        pup_dir: str,
        tp: int = DEFAULT_TP,
        num_links: int = DEFAULT_CCL_LINKS,
        bfp4_mlp_range: tuple[int, int] | None = None,
        tcap: int = PUP_TCAP_DEFAULT,
        use_trace: bool = True,
    ):
        from tokenizers import Tokenizer
        from h3_qwen3vl_card2 import MmapSafetensors, make_rotate_half_matrix

        self.mesh = mesh
        self.f3k = f3_kernels
        self.pup_dir = pup_dir
        self.tp = tp
        self.num_links = min(int(num_links), DEFAULT_CCL_LINKS) if tp >= DEFAULT_TP else int(num_links)
        self.bfp4_mlp_range = bfp4_mlp_range
        self.tcap = tcap
        self.use_trace = use_trace
        self.grid = mesh.compute_with_storage_grid_size()
        self.nh_local = PUP_NH // tp
        self.nkv_local = PUP_NKV // tp
        self.nk_local = PUP_NK // tp
        self.nv_local = PUP_NV // tp
        self.mlp_local = PUP_FFN // tp
        self.dim_local = PUP_DIM // tp
        self.vocab_local = PUP_VOCAB // tp

        self.kc_h2 = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=True,
        )
        self.kc_lofi = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=True,
        )
        self.kc_lofi_dec = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True,
            fp32_dest_acc_en=False, packer_l1_acc=True,
        )
        self.kc_sdpa = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
            fp32_dest_acc_en=True,
        )
        self.kc_norm = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
            fp32_dest_acc_en=True,
        )
        in_all_cols_raw = 2 * self.nk_local * PUP_KD + 2 * self.nv_local * PUP_VD + 2 * TILE_SIZE
        self.in_all_pad_cols = align_up(in_all_cols_raw, DEFAULT_DRAM_BANKS * TILE_SIZE)
        qkv_cols = 2 * self.nh_local * PUP_HD + 2 * self.nkv_local * PUP_HD
        self.lm_half_cols = align_up(
            (self.vocab_local + PUP_LM_SPLIT_PARTS - 1) // PUP_LM_SPLIT_PARTS,
            DEFAULT_DRAM_BANKS * TILE_SIZE,
        )
        self.cfg1d_in_all = _make_pup_1d_cfg(self.grid, PUP_DIM, self.in_all_pad_cols, PUP_1D_IBW_ATTN)
        self.cfg1d_out = _make_pup_1d_cfg(self.grid, self.nv_local * PUP_VD, PUP_DIM, PUP_1D_IBW_ATTN)
        self.cfg1d_qkv = _make_pup_1d_cfg(self.grid, PUP_DIM, qkv_cols, PUP_1D_IBW_ATTN)
        self.cfg1d_o = _make_pup_1d_cfg(self.grid, self.nh_local * PUP_HD, PUP_DIM, PUP_1D_IBW_ATTN)
        self.cfg1d_mlp_gu = _make_pup_1d_cfg(self.grid, PUP_DIM, 2 * self.mlp_local, PUP_1D_IBW_MLP)
        self.cfg1d_mlp_dn = _make_pup_1d_cfg(self.grid, self.mlp_local, PUP_DIM, PUP_1D_IBW_MLP)
        self.cfg1d_lm_head = _make_pup_1d_cfg(self.grid, PUP_DIM, self.vocab_local, PUP_1D_IBW_LM)

        grid8 = _make_rect_grid(DEFAULT_DRAM_BANKS, int(self.grid.x))
        grid16 = _make_rect_grid(PUP_DRAM_SHARD_WORKERS, int(self.grid.x))
        self.grid8 = grid8
        self.grid16 = grid16
        self.pc_rms_8c = ttnn.LayerNormShardedMultiCoreProgramConfig(
            compute_with_storage_grid_size=(PUP_SHARD8_GRID_X, PUP_SHARD8_GRID_Y),
            subblock_w=PUP_RMS_8C_SUBBLK_W,
            block_h=1,
            block_w=PUP_RMS_8C_BLK_W,
            inplace=False,
        )
        self.ar_buf_mem_8c = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(
                grid8,
                (TILE_SIZE * tp, PUP_DIM // DEFAULT_DRAM_BANKS),
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
        )
        full_grid = ttnn.CoreRangeSet({
            ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(int(self.grid.x) - 1, int(self.grid.y) - 1))
        })
        self.ar_sem_8c = ttnn.create_global_semaphore(mesh, full_grid, 0) if tp > 1 else None
        self.ar_buf_8c = None
        self.in0_sh_4096 = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid8, (TILE_SIZE, PUP_DIM // DEFAULT_DRAM_BANKS), ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.in0_sh_1024 = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(
                grid8, (TILE_SIZE, (self.nv_local * PUP_VD) // DEFAULT_DRAM_BANKS), ttnn.ShardOrientation.ROW_MAJOR
            ),
        )
        self.in0_sh_mlp = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid8, (TILE_SIZE, self.mlp_local // DEFAULT_DRAM_BANKS), ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.out_sh_in_all = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(
                grid8, (TILE_SIZE, self.in_all_pad_cols // DEFAULT_DRAM_BANKS), ttnn.ShardOrientation.ROW_MAJOR
            ),
        )
        self.out_sh_qkv = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid8, (TILE_SIZE, qkv_cols // DEFAULT_DRAM_BANKS), ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.out_sh_mlp_gu = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(
                grid16, (TILE_SIZE, (2 * self.mlp_local) // PUP_DRAM_SHARD_WORKERS), ttnn.ShardOrientation.ROW_MAJOR
            ),
        )
        self.out_sh_lm_half = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(
                grid8, (TILE_SIZE, self.lm_half_cols // DEFAULT_DRAM_BANKS), ttnn.ShardOrientation.ROW_MAJOR
            ),
        )
        self.out_sh_4096 = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid16, (TILE_SIZE, PUP_DIM // PUP_DRAM_SHARD_WORKERS), ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.kv_sh_mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(
                ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))}),
                (TILE_SIZE, PUP_HD),
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
        )
        self.dcfg_in_all = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=PUP_DRAM_IN0_BLK_W_4K,
            per_core_M=1,
            per_core_N=self.in_all_pad_cols // (DEFAULT_DRAM_BANKS * TILE_SIZE),
            fused_activation=None,
            num_workers_per_dram_bank=PUP_DRAM_SHARD_WPB_1,
        )
        self.dcfg_out = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=PUP_DRAM_IN0_BLK_W_1K,
            per_core_M=1,
            per_core_N=PUP_DIM // (DEFAULT_DRAM_BANKS * TILE_SIZE),
            fused_activation=None,
            num_workers_per_dram_bank=PUP_DRAM_SHARD_WPB_1,
        )
        self.dcfg_qkv = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=PUP_DRAM_IN0_BLK_W_4K,
            per_core_M=1,
            per_core_N=qkv_cols // (DEFAULT_DRAM_BANKS * TILE_SIZE),
            fused_activation=None,
            num_workers_per_dram_bank=PUP_DRAM_SHARD_WPB_1,
        )
        self.dcfg_o = self.dcfg_out
        self.dcfg_gu = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=PUP_DRAM_IN0_BLK_W_4K,
            per_core_M=1,
            per_core_N=(2 * self.mlp_local) // (PUP_DRAM_SHARD_WORKERS * TILE_SIZE),
            fused_activation=None,
            num_workers_per_dram_bank=PUP_DRAM_SHARD_WPB,
        )
        dn_k_tiles_core = (self.mlp_local // DEFAULT_DRAM_BANKS) // TILE_SIZE
        self.dcfg_dn = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=math.gcd(PUP_DRAM_IN0_BLK_W_3K, dn_k_tiles_core),
            per_core_M=1,
            per_core_N=PUP_DIM // (PUP_DRAM_SHARD_WORKERS * TILE_SIZE),
            fused_activation=None,
            num_workers_per_dram_bank=PUP_DRAM_SHARD_WPB,
        )
        self.dcfg_lm = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=PUP_DRAM_IN0_BLK_W_LM,
            per_core_M=1,
            per_core_N=self.lm_half_cols // (DEFAULT_DRAM_BANKS * TILE_SIZE),
            fused_activation=None,
            num_workers_per_dram_bank=PUP_DRAM_SHARD_WPB_1,
        )
        self.mm_cfg_dec = ttnn.MinimalMatmulConfig(
            M_block_size=1, K_block_size=MM_BLOCK_LARGE, N_block_size=MM_BLOCK_LARGE,
            subblock_h=1, subblock_w=MM_SUBBLOCK_BF16[1],
            compute_with_storage_grid_size=self.grid,
        )
        self.mm_cfg_pre_by_mb = {
            mb: ttnn.MinimalMatmulConfig(
                M_block_size=mb,
                K_block_size=MM_BLOCK_LARGE,
                N_block_size=MM_BLOCK_LARGE,
                subblock_h=1 if mb == 1 else MM_SUBBLOCK_FP32[0],
                subblock_w=MM_SUBBLOCK_FP32[1],
                compute_with_storage_grid_size=self.grid,
            )
            for mb in (1, 2, MM_BLOCK_SMALL, MM_BLOCK_LARGE)
        }
        self.mm_cfg_pre = self.mm_cfg_pre_by_mb[MM_BLOCK_LARGE]
        self.gdn_chunk_eye = _put_rep(
            mesh, torch.eye(TILE_SIZE, dtype=torch.float32).reshape(1, 1, TILE_SIZE, TILE_SIZE), ttnn.float32
        )
        self.gdn_chunk_tril = _put_rep(
            mesh,
            torch.tril(torch.ones((TILE_SIZE, TILE_SIZE), dtype=torch.float32)).reshape(1, 1, TILE_SIZE, TILE_SIZE),
            ttnn.float32,
        )
        self.gdn_chunk_ones = _put_rep(
            mesh, torch.ones((1, 1, TILE_SIZE, TILE_SIZE), dtype=torch.float32), ttnn.float32
        )
        self.gdn_chunk_masks = _put_rep(mesh, _make_pup_gdn_quadrant_masks(), ttnn.float32)
        self.vit_cache: OrderedDict[str, tuple[np.ndarray, int, int]] = OrderedDict()

        t0 = time.perf_counter()
        self.tok = Tokenizer.from_file(os.path.join(pup_dir, "tokenizer.json"))
        with open(os.path.join(pup_dir, "system_prompts.json"), "r", encoding="utf-8") as f:
            self.sys_prompts = json.load(f)

        ckpt = os.path.join(pup_dir, "model.safetensors")
        st = MmapSafetensors(ckpt)
        try:
            self.embed_table = st.get("model.language_model.embed_tokens.weight").to(torch.bfloat16)
            emb_parts = [
                self.embed_table[:, c * self.dim_local : (c + 1) * self.dim_local].contiguous() for c in range(tp)
            ]
            self.emb_table_sh = _put_sharded(mesh, emb_parts, ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
            del emb_parts
            fn_w = 1.0 + st.get("model.language_model.norm.weight").float()
            self.final_norm = _put_rep(mesh, fn_w.reshape(1, 1, 1, PUP_DIM), ttnn.bfloat16)
            self.final_norm_sh = _put_rep(
                mesh, fn_w.reshape(1, 1, PUP_NORM_SH_ROWS, TILE_SIZE), ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT
            )
            lm_h_full = st.get("lm_head.weight")
            dram_sh_lm = _make_dram_width_sharded_cfg(PUP_DIM, self.lm_half_cols)
            lm_parts_host: list[list[torch.Tensor]] = [[] for _ in range(PUP_LM_SPLIT_PARTS)]
            total_lm_cols = PUP_LM_SPLIT_PARTS * self.lm_half_cols
            for c in range(tp):
                chunk = lm_h_full[c * self.vocab_local : (c + 1) * self.vocab_local].T.contiguous()
                if total_lm_cols > self.vocab_local:
                    padded = torch.zeros((PUP_DIM, total_lm_cols), dtype=chunk.dtype)
                    padded[:, : self.vocab_local] = chunk
                    chunk = padded
                for pi in range(PUP_LM_SPLIT_PARTS):
                    c0 = pi * self.lm_half_cols
                    lm_parts_host[pi].append(chunk[:, c0 : c0 + self.lm_half_cols].contiguous())
            del lm_h_full
            self.lm_head = None
            self.lm_head_parts = [
                _put_sharded_2d(mesh, part_list, ttnn.bfloat8_b, memory_config=dram_sh_lm)
                for part_list in lm_parts_host
            ]
            del lm_parts_host

            dram_sh_gu = _make_dram_width_sharded_cfg(PUP_DIM, 2 * self.mlp_local)
            dram_sh_dn = _make_dram_width_sharded_cfg(self.mlp_local, PUP_DIM)
            dram_sh_in_all = _make_dram_width_sharded_cfg(PUP_DIM, self.in_all_pad_cols)
            dram_sh_out = _make_dram_width_sharded_cfg(self.nv_local * PUP_VD, PUP_DIM)
            dram_sh_qkv = _make_dram_width_sharded_cfg(PUP_DIM, qkv_cols)
            dram_sh_o = _make_dram_width_sharded_cfg(self.nh_local * PUP_HD, PUP_DIM)

            self.layers: list[dict[str, Any]] = []
            for i in range(PUP_LAYERS):
                p = f"model.language_model.layers.{i}."
                is_attn = (i % PUP_ATTN_MOD == PUP_ATTN_REM)
                is_bfp4 = (
                    bfp4_mlp_range is not None and bfp4_mlp_range[0] <= i < bfp4_mlp_range[1]
                )
                mlp_dt = ttnn.bfloat4_b if is_bfp4 else ttnn.bfloat8_b
                sh_m = shard_pup_mlp_weights(
                    st.get(p + "mlp.gate_proj.weight"),
                    st.get(p + "mlp.up_proj.weight"),
                    st.get(p + "mlp.down_proj.weight"),
                    tp=tp,
                    interleaved=True,
                )
                in_nw = 1.0 + st.get(p + "input_layernorm.weight").float()
                po_nw = 1.0 + st.get(p + "post_attention_layernorm.weight").float()
                ly: dict[str, Any] = {
                    "is_attn": is_attn,
                    "is_bfp4": is_bfp4,
                    "in_norm": _put_rep(mesh, in_nw.reshape(1, 1, 1, PUP_DIM), ttnn.bfloat16),
                    "in_norm_sh": _put_rep(
                        mesh, in_nw.reshape(1, 1, PUP_NORM_SH_ROWS, TILE_SIZE), ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT
                    ),
                    "post_norm": _put_rep(mesh, po_nw.reshape(1, 1, 1, PUP_DIM), ttnn.bfloat16),
                    "post_norm_sh": _put_rep(
                        mesh, po_nw.reshape(1, 1, PUP_NORM_SH_ROWS, TILE_SIZE), ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT
                    ),
                    "mlp_gu": _put_sharded_2d(mesh, sh_m["w_gu"], mlp_dt, memory_config=dram_sh_gu),
                    "mlp_down": _put_sharded_2d(mesh, sh_m["w_down"], mlp_dt, memory_config=dram_sh_dn),
                }
                del sh_m
                if not is_attn:
                    q = p + "linear_attn."
                    w_qkv = st.get(q + "in_proj_qkv.weight")
                    w_z = st.get(q + "in_proj_z.weight")
                    w_b = st.get(q + "in_proj_b.weight")
                    w_a = st.get(q + "in_proj_a.weight")
                    w_out = st.get(q + "out_proj.weight")
                    conv_raw = st.get(q + "conv1d.weight").float()
                    a_log = st.get(q + "A_log").float()
                    dt_b = st.get(q + "dt_bias").float()
                    nw = st.get(q + "norm.weight").float()
                    exp_alog = torch.exp(a_log)

                    kd_c = self.nk_local * PUP_KD
                    vd_c = self.nv_local * PUP_VD
                    in_all_parts, out_parts, convw_parts, convw_pre_parts, params_parts = [], [], [], [], []
                    for c in range(tp):
                        wq_c = w_qkv[c * kd_c : (c + 1) * kd_c]
                        wk_c = w_qkv[PUP_K_BASE_OFF + c * kd_c : PUP_K_BASE_OFF + (c + 1) * kd_c]
                        wv_c = w_qkv[PUP_V_BASE_OFF + c * vd_c : PUP_V_BASE_OFF + (c + 1) * vd_c]
                        wz_c = w_z[c * vd_c : (c + 1) * vd_c]
                        wb_pad = torch.zeros((TILE_SIZE, PUP_DIM), dtype=w_b.dtype)
                        wb_pad[: self.nv_local] = w_b[c * self.nv_local : (c + 1) * self.nv_local]
                        wa_pad = torch.zeros((TILE_SIZE, PUP_DIM), dtype=w_a.dtype)
                        wa_pad[: self.nv_local] = w_a[c * self.nv_local : (c + 1) * self.nv_local]
                        cat_in = torch.cat((wq_c, wk_c, wv_c, wz_c, wb_pad, wa_pad), dim=0).T.contiguous()
                        if self.in_all_pad_cols > cat_in.shape[1]:
                            pad_in = torch.zeros((PUP_DIM, self.in_all_pad_cols), dtype=cat_in.dtype)
                            pad_in[:, : cat_in.shape[1]] = cat_in
                            cat_in = pad_in
                        in_all_parts.append(cat_in)
                        out_parts.append(w_out[:, c * vd_c : (c + 1) * vd_c].T.contiguous())

                        cw_c = torch.zeros((self.nv_local, PUP_CONV_K * PUP_GDN_QKV_CH), dtype=torch.float32)
                        cw_pre_c = torch.zeros(
                            (1, 1, PUP_CONV_K * TILE_SIZE, 2 * kd_c + vd_c), dtype=torch.float32
                        )
                        for tap in range(PUP_CONV_K):
                            vec = torch.cat((
                                conv_raw[c * kd_c : (c + 1) * kd_c, 0, tap],
                                conv_raw[PUP_K_BASE_OFF + c * kd_c : PUP_K_BASE_OFF + (c + 1) * kd_c, 0, tap],
                                conv_raw[PUP_V_BASE_OFF + c * vd_c : PUP_V_BASE_OFF + (c + 1) * vd_c, 0, tap],
                            ))
                            cw_pre_c[0, 0, tap * TILE_SIZE : (tap + 1) * TILE_SIZE, :] = vec[None, :]
                        gp_c = torch.zeros((self.nv_local, PUP_GDN_PARAMS_WIDTH), dtype=torch.float32)
                        for hl in range(self.nv_local):
                            vh = c * self.nv_local + hl
                            kh = vh >> 1
                            for tap in range(PUP_CONV_K):
                                t_off = tap * PUP_GDN_QKV_CH
                                cw_c[hl, t_off : t_off + PUP_KD] = conv_raw[kh * PUP_KD : (kh + 1) * PUP_KD, 0, tap]
                                cw_c[hl, t_off + PUP_KD : t_off + 2 * PUP_KD] = conv_raw[
                                    PUP_K_BASE_OFF + kh * PUP_KD : PUP_K_BASE_OFF + (kh + 1) * PUP_KD, 0, tap
                                ]
                                cw_c[hl, t_off + 2 * PUP_KD : t_off + PUP_GDN_QKV_CH] = conv_raw[
                                    PUP_V_BASE_OFF + vh * PUP_VD : PUP_V_BASE_OFF + (vh + 1) * PUP_VD, 0, tap
                                ]
                            gp_c[hl, 0] = exp_alog[vh]
                            gp_c[hl, 1] = dt_b[vh]
                            gp_c[hl, 2:PUP_GDN_NORM_END] = nw
                        convw_parts.append(cw_c)
                        convw_pre_parts.append(cw_pre_c)
                        params_parts.append(gp_c)

                    ly.update({
                        "in_all": _put_sharded_2d(mesh, in_all_parts, ttnn.bfloat8_b, memory_config=dram_sh_in_all),
                        "out": _put_sharded_2d(mesh, out_parts, ttnn.bfloat8_b, memory_config=dram_sh_out),
                        "conv_w": _put_sharded(mesh, convw_parts, ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT),
                        "conv_w_pre": _put_sharded(mesh, convw_pre_parts, ttnn.float32),
                        "norm_w_pre": _put_rep(
                            mesh, nw.reshape(1, 1, 1, PUP_VD).expand(1, 1, TILE_SIZE, PUP_VD).contiguous(), ttnn.float32
                        ),
                        "gdn_params": _put_sharded(mesh, params_parts, ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT),
                        "S": _put_rep(mesh, torch.zeros((1, self.nv_local, PUP_KD, PUP_VD), dtype=torch.float32), ttnn.float32),
                        "conv_hist": _put_rep(
                            mesh,
                            torch.zeros((self.nv_local, PUP_CONV_HIST_TAPS * PUP_GDN_QKV_CH), dtype=torch.float32),
                            ttnn.float32,
                            layout=ttnn.ROW_MAJOR_LAYOUT,
                        ),
                        "conv_w_host": torch.stack(convw_parts, dim=0).reshape(PUP_NV, PUP_CONV_K, PUP_GDN_QKV_CH),
                        "exp_alog_host": exp_alog,
                        "dt_bias_host": dt_b,
                        "norm_w_host": nw,
                    })
                    del w_qkv, w_z, w_b, w_a, w_out, conv_raw
                else:
                    q = p + "self_attn."
                    wq = st.get(q + "q_proj.weight").reshape(PUP_NH, 2 * PUP_HD, PUP_DIM)
                    wk = st.get(q + "k_proj.weight").reshape(PUP_NKV, PUP_HD, PUP_DIM)
                    wv = st.get(q + "v_proj.weight").reshape(PUP_NKV, PUP_HD, PUP_DIM)
                    wo = st.get(q + "o_proj.weight").reshape(PUP_DIM, PUP_NH, PUP_HD)
                    qkv_parts, o_parts = [], []
                    for c in range(tp):
                        qh = wq[c * self.nh_local : (c + 1) * self.nh_local]
                        q_only = qh[:, :PUP_HD, :].reshape(self.nh_local * PUP_HD, PUP_DIM)
                        g_only = qh[:, PUP_HD:, :].reshape(self.nh_local * PUP_HD, PUP_DIM)
                        kc = wk[c * self.nkv_local : (c + 1) * self.nkv_local].reshape(self.nkv_local * PUP_HD, PUP_DIM)
                        vc = wv[c * self.nkv_local : (c + 1) * self.nkv_local].reshape(self.nkv_local * PUP_HD, PUP_DIM)
                        qkv_parts.append(torch.cat((q_only, g_only, kc, vc), dim=0).T.contiguous())
                        o_parts.append(wo[:, c * self.nh_local : (c + 1) * self.nh_local, :].reshape(PUP_DIM, -1).T.contiguous())
                    ly.update({
                        "qkv": _put_sharded_2d(mesh, qkv_parts, ttnn.bfloat8_b, memory_config=dram_sh_qkv),
                        "o": _put_sharded_2d(mesh, o_parts, ttnn.bfloat8_b, memory_config=dram_sh_o),
                        "q_norm": _put_rep(mesh, (1.0 + st.get(q + "q_norm.weight").float()).reshape(1, 1, 1, PUP_HD), ttnn.bfloat16),
                        "k_norm": _put_rep(mesh, (1.0 + st.get(q + "k_norm.weight").float()).reshape(1, 1, 1, PUP_HD), ttnn.bfloat16),
                        "K_cache": _put_rep(mesh, torch.zeros((1, self.nkv_local, tcap, PUP_HD), dtype=torch.bfloat16), ttnn.bfloat16),
                        "V_cache": _put_rep(mesh, torch.zeros((1, self.nkv_local, tcap, PUP_HD), dtype=torch.bfloat16), ttnn.bfloat16),
                    })
                    del wq, wk, wv, wo
                self.layers.append(ly)

            self.vit_patch_w = st.get("model.visual.patch_embed.proj.weight").reshape(PUP_VIT_DIM, -1).float().contiguous()
            self.vit_patch_b = st.get("model.visual.patch_embed.proj.bias").float().contiguous()
            self.vit_pos_embed = st.get("model.visual.pos_embed.weight").float().contiguous()
            self.vit_jrot = _put_rep(
                mesh,
                make_rotate_half_matrix(PUP_VIT_HEAD_DIM_PAD, PUP_VIT_HEAD_DIM).reshape(1, 1, PUP_VIT_HEAD_DIM_PAD, PUP_VIT_HEAD_DIM_PAD),
                ttnn.bfloat16,
            )
            self.vit_nh_local = PUP_VIT_HEADS // tp
            self.vit_blocks: list[dict[str, Any]] = []
            for i in range(PUP_VIT_DEPTH):
                vp = f"model.visual.blocks.{i}."
                wqkv = st.get(vp + "attn.qkv.weight").reshape(QKV_CHUNKS, PUP_VIT_HEADS, PUP_VIT_HEAD_DIM, PUP_VIT_DIM)
                bqkv = st.get(vp + "attn.qkv.bias").reshape(QKV_CHUNKS, PUP_VIT_HEADS, PUP_VIT_HEAD_DIM)
                wproj = st.get(vp + "attn.proj.weight").reshape(PUP_VIT_DIM, PUP_VIT_HEADS, PUP_VIT_HEAD_DIM)
                wfc1 = st.get(vp + "mlp.linear_fc1.weight")
                bfc1 = st.get(vp + "mlp.linear_fc1.bias")
                wfc2 = st.get(vp + "mlp.linear_fc2.weight")
                wfc1_p = torch.zeros((PUP_VIT_FFN_PAD_TP4, PUP_VIT_DIM), dtype=wfc1.dtype)
                wfc1_p[:PUP_VIT_FFN] = wfc1
                bfc1_p = torch.zeros((PUP_VIT_FFN_PAD_TP4,), dtype=bfc1.dtype)
                bfc1_p[:PUP_VIT_FFN] = bfc1
                wfc2_p = torch.zeros((PUP_VIT_DIM, PUP_VIT_FFN_PAD_TP4), dtype=wfc2.dtype)
                wfc2_p[:, :PUP_VIT_FFN] = wfc2
                ffn_c = PUP_VIT_FFN_PAD_TP4 // tp

                qkv_w_p, qkv_b_p, proj_w_p, fc1_w_p, fc1_b_p, fc2_w_p = [], [], [], [], [], []
                for c in range(tp):
                    h0, h1 = c * self.vit_nh_local, (c + 1) * self.vit_nh_local
                    wq_c = torch.zeros((QKV_CHUNKS, self.vit_nh_local, PUP_VIT_HEAD_DIM_PAD, PUP_VIT_DIM), dtype=wqkv.dtype)
                    wq_c[:, :, :PUP_VIT_HEAD_DIM] = wqkv[:, h0:h1]
                    qkv_w_p.append(wq_c.reshape(-1, PUP_VIT_DIM).T.contiguous())
                    bq_c = torch.zeros((QKV_CHUNKS, self.vit_nh_local, PUP_VIT_HEAD_DIM_PAD), dtype=bqkv.dtype)
                    bq_c[:, :, :PUP_VIT_HEAD_DIM] = bqkv[:, h0:h1]
                    qkv_b_p.append(bq_c.reshape(1, 1, 1, -1).contiguous())
                    wp_c = torch.zeros((PUP_VIT_DIM, self.vit_nh_local, PUP_VIT_HEAD_DIM_PAD), dtype=wproj.dtype)
                    wp_c[:, :, :PUP_VIT_HEAD_DIM] = wproj[:, h0:h1]
                    proj_w_p.append(wp_c.reshape(PUP_VIT_DIM, -1).T.contiguous())
                    f0, f1 = c * ffn_c, (c + 1) * ffn_c
                    fc1_w_p.append(wfc1_p[f0:f1].T.contiguous())
                    fc1_b_p.append(bfc1_p[f0:f1].reshape(1, 1, 1, ffn_c).contiguous())
                    fc2_w_p.append(wfc2_p[:, f0:f1].T.contiguous())
                self.vit_blocks.append({
                    "n1_w": _put_rep(mesh, st.get(vp + "norm1.weight").reshape(1, 1, 1, PUP_VIT_DIM), ttnn.bfloat16),
                    "n1_b": _put_rep(mesh, st.get(vp + "norm1.bias").reshape(1, 1, 1, PUP_VIT_DIM), ttnn.bfloat16),
                    "n2_w": _put_rep(mesh, st.get(vp + "norm2.weight").reshape(1, 1, 1, PUP_VIT_DIM), ttnn.bfloat16),
                    "n2_b": _put_rep(mesh, st.get(vp + "norm2.bias").reshape(1, 1, 1, PUP_VIT_DIM), ttnn.bfloat16),
                    "qkv_w": _put_sharded_2d(mesh, qkv_w_p, ttnn.bfloat8_b),
                    "qkv_b": _put_sharded(mesh, qkv_b_p, ttnn.bfloat16),
                    "proj_w": _put_sharded_2d(mesh, proj_w_p, ttnn.bfloat8_b),
                    "proj_b": _put_rep(mesh, st.get(vp + "attn.proj.bias").reshape(1, 1, 1, PUP_VIT_DIM), ttnn.bfloat16),
                    "fc1_w": _put_sharded_2d(mesh, fc1_w_p, ttnn.bfloat8_b),
                    "fc1_b": _put_sharded(mesh, fc1_b_p, ttnn.bfloat16),
                    "fc2_w": _put_sharded_2d(mesh, fc2_w_p, ttnn.bfloat8_b),
                    "fc2_b": _put_rep(mesh, st.get(vp + "mlp.linear_fc2.bias").reshape(1, 1, 1, PUP_VIT_DIM), ttnn.bfloat16),
                })

            m_fc1_w = st.get("model.visual.merger.linear_fc1.weight")
            m_fc1_b = st.get("model.visual.merger.linear_fc1.bias")
            m_fc2_w = st.get("model.visual.merger.linear_fc2.weight")
            m_c = int(m_fc1_w.shape[0]) // tp
            self.vit_merger = {
                "n_w": _put_rep(mesh, st.get("model.visual.merger.norm.weight").reshape(1, 1, 1, PUP_VIT_DIM), ttnn.bfloat16),
                "n_b": _put_rep(mesh, st.get("model.visual.merger.norm.bias").reshape(1, 1, 1, PUP_VIT_DIM), ttnn.bfloat16),
                "fc1_w": _put_sharded_2d(mesh, [m_fc1_w[c * m_c : (c + 1) * m_c].T.contiguous() for c in range(tp)], ttnn.bfloat8_b),
                "fc1_b": _put_sharded(mesh, [m_fc1_b[c * m_c : (c + 1) * m_c].reshape(1, 1, 1, m_c).contiguous() for c in range(tp)], ttnn.bfloat16),
                "fc2_w": _put_sharded_2d(mesh, [m_fc2_w[:, c * m_c : (c + 1) * m_c].T.contiguous() for c in range(tp)], ttnn.bfloat8_b),
                "fc2_b": _put_rep(mesh, st.get("model.visual.merger.linear_fc2.bias").reshape(1, 1, 1, PUP_DIM), ttnn.bfloat16),
            }
        finally:
            st.close()
            gc.collect()

        p_range = np.arange(tcap, dtype=np.int64)
        cos_rows, sin_rows = pup_rope_batch(np.stack((p_range, p_range, p_range), axis=0))
        self.dec_cos_tbl = _put_rep(mesh, torch.from_numpy(cos_rows), ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.dec_sin_tbl = _put_rep(mesh, torch.from_numpy(sin_rows), ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.vocab_card_offs = _put_sharded(
            mesh,
            [torch.tensor([[[[c * self.vocab_local]]]], dtype=torch.int32) for c in range(tp)],
            ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )

        self.in_h = _put_rep(mesh, torch.zeros((1, 1, TILE_SIZE, PUP_DIM), dtype=torch.bfloat16), ttnn.bfloat16)
        self.in_cos = _put_rep(mesh, torch.zeros((1, 1, 1, PUP_ROPE_DIM), dtype=torch.bfloat16), ttnn.bfloat16)
        self.in_sin = _put_rep(mesh, torch.zeros((1, 1, 1, PUP_ROPE_DIM), dtype=torch.bfloat16), ttnn.bfloat16)
        self.in_cur_pos = _put_rep(mesh, torch.tensor([0], dtype=torch.int32), ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.in_mrope_pos = _put_rep(
            mesh, torch.zeros((1, 1), dtype=torch.int32), ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        self.out_id_slots = [
            _put_rep(mesh, torch.zeros((1, 1), dtype=torch.int32), ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
            for _ in range(PUP_DECODE_PIPE_SLOTS)
        ]
        self.gdn_out_buf = None
        self.decode_tid = None
        self.decode_tids: list[Any] = []
        self.decode_out_id = None
        self.decode_warmed = False
        self.load_s = round(time.perf_counter() - t0, 2)

    def _ensure_gdn_out_buf(self) -> None:
        if self.gdn_out_buf is None or not self.gdn_out_buf.is_allocated():
            self.gdn_out_buf = _put_rep(
                self.mesh,
                torch.zeros((1, 1, TILE_SIZE, self.nv_local * PUP_VD), dtype=torch.bfloat16),
                ttnn.bfloat16,
                memory_config=self.in0_sh_1024,
            )
        if self.tp > 1 and (getattr(self, "ar_buf_8c", None) is None or not self.ar_buf_8c.is_allocated()):
            self.ar_buf_8c = _put_rep(
                self.mesh,
                torch.zeros((1, self.tp, TILE_SIZE, PUP_DIM), dtype=torch.bfloat16),
                ttnn.bfloat16,
                memory_config=self.ar_buf_mem_8c,
            )

    def _all_reduce_sh8(self, x_sh):
        if self.tp <= 1:
            return x_sh
        out = ttnn.experimental.all_reduce_async(
            x_sh,
            self.ar_buf_8c,
            1,
            self.mesh,
            self.ar_sem_8c,
            memory_config=self.in0_sh_4096,
            topology=ttnn.Topology.Ring,
            num_links=self.num_links,
            use_optimal_ccl_for_llama=True,
        )
        ttnn.deallocate(x_sh)
        return out

    def release_trace(self) -> None:
        for tid in getattr(self, "decode_tids", []):
            if tid is not None:
                try:
                    ttnn.release_trace(self.mesh, tid)
                except Exception:
                    pass
        if hasattr(self, "decode_tids"):
            self.decode_tids = []
        if self.decode_tid is not None:
            try:
                ttnn.release_trace(self.mesh, self.decode_tid)
            except Exception:
                pass
            self.decode_tid = None
            self.decode_out_id = None
        if getattr(self, "gdn_out_buf", None) is not None and self.gdn_out_buf.is_allocated():
            ttnn.deallocate(self.gdn_out_buf)
            self.gdn_out_buf = None
        if getattr(self, "ar_buf_8c", None) is not None and self.ar_buf_8c.is_allocated():
            ttnn.deallocate(self.ar_buf_8c)
            self.ar_buf_8c = None

    def close(self) -> None:
        self.release_trace()
        for t in getattr(self, "out_id_slots", []):
            if t is not None and t.is_allocated():
                ttnn.deallocate(t)
        if hasattr(self, "out_id_slots"):
            self.out_id_slots = []
        for t in getattr(self, "lm_head_parts", []):
            if t is not None and t.is_allocated():
                ttnn.deallocate(t)
        if hasattr(self, "lm_head_parts"):
            self.lm_head_parts = []
        for attr in (
            "emb_table_sh", "dec_cos_tbl", "dec_sin_tbl", "vocab_card_offs",
            "final_norm", "final_norm_sh", "lm_head", "vit_jrot", "in_h", "in_cos", "in_sin",
            "in_cur_pos", "in_mrope_pos", "gdn_out_buf", "ar_buf_8c",
            "gdn_chunk_eye", "gdn_chunk_tril", "gdn_chunk_ones", "gdn_chunk_masks",
        ):
            t = getattr(self, attr, None)
            if t is not None and t.is_allocated():
                ttnn.deallocate(t)
                setattr(self, attr, None)
        for ly in self.layers:
            for k, v in ly.items():
                if hasattr(v, "is_allocated") and v.is_allocated():
                    ttnn.deallocate(v)
        self.layers.clear()
        for blk in self.vit_blocks:
            for v in blk.values():
                if v is not None and v.is_allocated():
                    ttnn.deallocate(v)
        self.vit_blocks.clear()
        for v in self.vit_merger.values():
            if v is not None and v.is_allocated():
                ttnn.deallocate(v)
        self.vit_merger.clear()

    def _apply_partial_rope(self, x, cos, sin, mem=None):
        d0, d1, d2 = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        mc = mem or ttnn.DRAM_MEMORY_CONFIG
        xr = ttnn.slice(x, [0, 0, 0, 0], [d0, d1, d2, PUP_ROPE_DIM], memory_config=mc)
        x_pass = ttnn.slice(x, [0, 0, 0, PUP_ROPE_DIM], [d0, d1, d2, PUP_HD], memory_config=mc)
        half = PUP_ROPE_DIM // 2
        x1 = ttnn.slice(xr, [0, 0, 0, 0], [d0, d1, d2, half], memory_config=mc)
        x2 = ttnn.slice(xr, [0, 0, 0, half], [d0, d1, d2, PUP_ROPE_DIM], memory_config=mc)
        nx2 = ttnn.neg(x2, memory_config=mc)
        ttnn.deallocate(x2)
        rot = ttnn.concat([nx2, x1], dim=-1, memory_config=mc)
        ttnn.deallocate(nx2)
        ttnn.deallocate(x1)
        a = ttnn.multiply(xr, cos, memory_config=mc)
        b = ttnn.multiply(rot, sin, memory_config=mc)
        ttnn.deallocate(xr)
        ttnn.deallocate(rot)
        x_rot = ttnn.add(a, b, memory_config=mc)
        ttnn.deallocate(a)
        ttnn.deallocate(b)
        out = ttnn.concat([x_rot, x_pass], dim=-1, memory_config=mc)
        ttnn.deallocate(x_rot)
        ttnn.deallocate(x_pass)
        return out

    @staticmethod
    def _vit_cache_key(im: Image.Image, max_area: int) -> str:
        h = hashlib.blake2b(digest_size=PUP_VIT_HASH_BYTES)
        h.update(f"{im.size[0]}x{im.size[1]}:{im.mode}:{int(max_area)}:".encode("ascii"))
        h.update(im.tobytes())
        return h.hexdigest()

    def _prepare_vit_host_item(self, im: Image.Image, max_area: int):
        im_rgb = im.convert("RGB")
        w, h = im_rgb.size
        area = max(1, w * h)
        scale = math.sqrt(min(area, max_area) / float(area))
        rw = max(PUP_VIT_MIN_SIDE, int(round(w * scale / PUP_VIT_FACTOR)) * PUP_VIT_FACTOR)
        rh = max(PUP_VIT_MIN_SIDE, int(round(h * scale / PUP_VIT_FACTOR)) * PUP_VIT_FACTOR)
        im_r = im_rgb.resize((rw, rh), Image.Resampling.BICUBIC)
        arr = (np.asarray(im_r, dtype=np.float32) / PUP_RGB_SCALE - PUP_VIT_NORM_HALF) / PUP_VIT_NORM_HALF
        chw = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(1).repeat(1, 2, 1, 1)
        gh, gw = rh // PUP_VIT_PATCH, rw // PUP_VIT_PATCH
        mh, mw = gh // PUP_VIT_MERGE, gw // PUP_VIT_MERGE
        patches = (
            chw.reshape(RGB_CHANNELS, 2, mh, PUP_VIT_MERGE, PUP_VIT_PATCH, mw, PUP_VIT_MERGE, PUP_VIT_PATCH)
            .permute(*PUP_VIT_PATCH_PERM)
            .reshape(gh * gw, -1)
        )
        toks = patches @ self.vit_patch_w.T + self.vit_patch_b
        pe_grid = self.vit_pos_embed.reshape(1, PUP_VIT_BASE_GRID, PUP_VIT_BASE_GRID, PUP_VIT_DIM).permute(0, RGB_CHANNELS, 1, 2)
        pe_interp = F.interpolate(pe_grid, size=(gh, gw), mode="bilinear", align_corners=False)
        pe_ord = (
            pe_interp.squeeze(0)
            .reshape(PUP_VIT_DIM, mh, PUP_VIT_MERGE, mw, PUP_VIT_MERGE)
            .permute(*PUP_VIT_PE_PERM)
            .reshape(gh * gw, PUP_VIT_DIM)
        )
        n_tok = gh * gw
        n_pad = align_up(n_tok, TILE_SIZE)
        x_h = (toks + pe_ord).to(torch.bfloat16)
        if n_pad > n_tok:
            x_h = torch.cat((x_h, torch.zeros((n_pad - n_tok, PUP_VIT_DIM), dtype=torch.bfloat16)), dim=0)
        return x_h, gh, gw, mh, mw, n_tok, n_pad

    def _run_vit_group_device(self, items: list[tuple[torch.Tensor, int, int, int, int, int, int]]) -> list[tuple[np.ndarray, int, int]]:
        """Run B>=1 same-grid PUP ViT images together: batches all Linear+AR ops (cuts ARs B-fold) with exact per-image SDPA."""
        bsz = len(items)
        _, gh, gw, mh, mw, n_tok, n_pad = items[0]
        inv18 = 1.0 / (PUP_VIT_ROPE_THETA ** (torch.arange(0, PUP_VIT_ROPE_HALF, 2, dtype=torch.float32) / float(PUP_VIT_ROPE_HALF)))
        r_idx = (torch.arange(mh)[:, None, None, None] * 2 + torch.arange(2)[None, None, :, None]).expand(mh, mw, 2, 2).reshape(-1)
        c_idx = (torch.arange(mw)[None, :, None, None] * 2 + torch.arange(2)[None, None, None, :]).expand(mh, mw, 2, 2).reshape(-1)
        rot_r = torch.outer(r_idx.float(), inv18)
        rot_c = torch.outer(c_idx.float(), inv18)
        emb = torch.cat((rot_r, rot_c, rot_r, rot_c), dim=-1)
        cos_h = torch.ones((1, 1, n_pad, PUP_VIT_HEAD_DIM_PAD), dtype=torch.bfloat16)
        sin_h = torch.zeros((1, 1, n_pad, PUP_VIT_HEAD_DIM_PAD), dtype=torch.bfloat16)
        cos_h[0, 0, :n_tok, :PUP_VIT_HEAD_DIM] = emb.cos().to(torch.bfloat16)
        sin_h[0, 0, :n_tok, :PUP_VIT_HEAD_DIM] = emb.sin().to(torch.bfloat16)

        x_cat = torch.stack([it[0] for it in items], dim=0).reshape(bsz, 1, n_pad, PUP_VIT_DIM).contiguous()
        x = _put_rep(self.mesh, x_cat, ttnn.bfloat16)
        cos_d = _put_rep(self.mesh, cos_h, ttnn.bfloat16)
        sin_d = _put_rep(self.mesh, sin_h, ttnn.bfloat16)
        vit_scale = PUP_VIT_HEAD_DIM ** -0.5
        try:
            for b in self.vit_blocks:
                n1 = ttnn.layer_norm(x, epsilon=PUP_EPS, weight=b["n1_w"], bias=b["n1_b"], compute_kernel_config=self.kc_norm)
                qkv_m = ttnn.matmul(n1, b["qkv_w"], compute_kernel_config=self.kc_h2)
                ttnn.deallocate(n1)
                qkv = ttnn.add(qkv_m, b["qkv_b"])
                ttnn.deallocate(qkv_m)
                q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                    qkv, num_heads=self.vit_nh_local, num_kv_heads=self.vit_nh_local,
                    transpose_k_heads=False, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                ttnn.deallocate(qkv)
                qj = ttnn.matmul(q, self.vit_jrot, compute_kernel_config=self.kc_norm)
                qa = ttnn.multiply(q, cos_d)
                qb = ttnn.multiply(qj, sin_d)
                ttnn.deallocate(q)
                ttnn.deallocate(qj)
                qr = ttnn.add(qa, qb)
                ttnn.deallocate(qa)
                ttnn.deallocate(qb)

                kj = ttnn.matmul(k, self.vit_jrot, compute_kernel_config=self.kc_norm)
                ka = ttnn.multiply(k, cos_d)
                kb = ttnn.multiply(kj, sin_d)
                ttnn.deallocate(k)
                ttnn.deallocate(kj)
                kr = ttnn.add(ka, kb)
                ttnn.deallocate(ka)
                ttnn.deallocate(kb)

                ao = ttnn.transformer.scaled_dot_product_attention(
                    qr, kr, v, is_causal=False, scale=vit_scale,
                    compute_kernel_config=self.kc_sdpa, output_concat_heads=True,
                )
                ttnn.deallocate(qr)
                ttnn.deallocate(kr)
                ttnn.deallocate(v)
                ao4 = ttnn.reshape(ao, (bsz, 1, n_pad, self.vit_nh_local * PUP_VIT_HEAD_DIM_PAD))
                proj_m = ttnn.matmul(ao4, b["proj_w"], compute_kernel_config=self.kc_h2)
                ttnn.deallocate(ao)
                proj_ar = _all_reduce_tp(proj_m, self.tp, self.num_links)
                proj = ttnn.add(proj_ar, b["proj_b"])
                ttnn.deallocate(proj_ar)
                x2 = ttnn.add(x, proj)
                ttnn.deallocate(x)
                ttnn.deallocate(proj)

                n2 = ttnn.layer_norm(x2, epsilon=PUP_EPS, weight=b["n2_w"], bias=b["n2_b"], compute_kernel_config=self.kc_norm)
                fc1_m = ttnn.matmul(n2, b["fc1_w"], compute_kernel_config=self.kc_h2)
                ttnn.deallocate(n2)
                fc1_b = ttnn.add(fc1_m, b["fc1_b"])
                ttnn.deallocate(fc1_m)
                fc1_a = ttnn.gelu(fc1_b, fast_and_approximate_mode=True)
                ttnn.deallocate(fc1_b)
                fc2_m = ttnn.matmul(fc1_a, b["fc2_w"], compute_kernel_config=self.kc_h2)
                ttnn.deallocate(fc1_a)
                fc2_ar = _all_reduce_tp(fc2_m, self.tp, self.num_links)
                fc2 = ttnn.add(fc2_ar, b["fc2_b"])
                ttnn.deallocate(fc2_ar)
                x = ttnn.add(x2, fc2)
                ttnn.deallocate(x2)
                ttnn.deallocate(fc2)

            mn = ttnn.layer_norm(x, epsilon=PUP_EPS, weight=self.vit_merger["n_w"], bias=self.vit_merger["n_b"], compute_kernel_config=self.kc_norm)
            ttnn.deallocate(x)
            x = None
            mn_rm = ttnn.to_layout(mn, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(mn)
            if n_pad > n_tok:
                mn_s = ttnn.slice(mn_rm, [0, 0, 0, 0], [bsz, 1, n_tok, PUP_VIT_DIM])
                ttnn.deallocate(mn_rm)
            else:
                mn_s = mn_rm
            m_flat = ttnn.reshape(mn_s, (bsz, 1, mh * mw, PUP_VIT_MERGE_CH))
            m_pad = align_up(mh * mw, TILE_SIZE)
            if m_pad > mh * mw:
                m_p = ttnn.pad(m_flat, [(0, 0), (0, 0), (0, m_pad - mh * mw), (0, 0)], value=0.0)
                ttnn.deallocate(mn_s)
                md = ttnn.to_layout(m_p, ttnn.TILE_LAYOUT)
                ttnn.deallocate(m_p)
            else:
                md = ttnn.to_layout(m_flat, ttnn.TILE_LAYOUT)
                ttnn.deallocate(mn_s)
            m1_m = ttnn.matmul(md, self.vit_merger["fc1_w"], compute_kernel_config=self.kc_h2)
            ttnn.deallocate(md)
            m1_b = ttnn.add(m1_m, self.vit_merger["fc1_b"])
            ttnn.deallocate(m1_m)
            m1_a = ttnn.gelu(m1_b, fast_and_approximate_mode=False)
            ttnn.deallocate(m1_b)
            m2_m = ttnn.matmul(m1_a, self.vit_merger["fc2_w"], compute_kernel_config=self.kc_h2)
            ttnn.deallocate(m1_a)
            m2_ar = _all_reduce_tp(m2_m, self.tp, self.num_links)
            m2 = ttnn.add(m2_ar, self.vit_merger["fc2_b"])
            ttnn.deallocate(m2_ar)
            sh_m = ttnn.get_device_tensors(m2)[0] if self.tp > 1 else m2
            vis_all = ttnn.to_torch(sh_m).reshape(bsz, m_pad, PUP_DIM)[:, : mh * mw, :].float().numpy()
            ttnn.deallocate(m2)
            return [(vis_all[k].copy(), mh, mw) for k in range(bsz)]
        finally:
            for t_ in (x, cos_d, sin_d):
                if t_ is not None and t_.is_allocated():
                    ttnn.deallocate(t_)

    def encode_vit_images_batch(
        self, images: list[Image.Image], max_area: int = REF_DEFAULT_AREA
    ) -> list[tuple[np.ndarray, int, int]]:
        """Encode 1..10 PUP ViT reference images with BLAKE2b host-RAM LRU + same-grid batching."""
        if not images:
            return []
        results: list[tuple[np.ndarray, int, int] | None] = [None] * len(images)
        groups: dict[tuple[int, int], list[tuple[int, str, tuple]]] = {}
        for idx, im in enumerate(images):
            key = self._vit_cache_key(im, max_area)
            hit = self.vit_cache.get(key)
            if hit is not None:
                self.vit_cache.move_to_end(key)
                results[idx] = hit
                continue
            prep = self._prepare_vit_host_item(im, max_area)
            gkey = (prep[1], prep[2])
            groups.setdefault(gkey, []).append((idx, key, prep))
        for grp in groups.values():
            outs = self._run_vit_group_device([g[2] for g in grp])
            for (idx, key, _prep), res in zip(grp, outs):
                self.vit_cache[key] = res
                while len(self.vit_cache) > PUP_VIT_CACHE_MAX:
                    self.vit_cache.popitem(last=False)
                results[idx] = res
        return [r for r in results if r is not None]

    def encode_vit_image(self, im: Image.Image, max_area: int = REF_DEFAULT_AREA) -> tuple[np.ndarray, int, int]:
        return self.encode_vit_images_batch([im], max_area=max_area)[0]

    @torch.inference_mode()
    def _gdn_prefill_cpu_exact(self, all_shards: list[torch.Tensor], ly: dict[str, Any], seq_t: int):
        """Vectorized FP32 exact GDN recurrence over all 32 value heads (~30-60 ms on EPYC)."""
        nv_l = self.nv_local
        kd_l = self.nk_local * PUP_KD
        vd_l = nv_l * PUP_VD
        q_h = torch.empty((seq_t, PUP_NV, PUP_KD), dtype=torch.float32)
        k_h = torch.empty((seq_t, PUP_NV, PUP_KD), dtype=torch.float32)
        v_h = torch.empty((seq_t, PUP_NV, PUP_VD), dtype=torch.float32)
        z_h = torch.empty((seq_t, PUP_NV, PUP_VD), dtype=torch.float32)
        b_h = torch.empty((seq_t, PUP_NV), dtype=torch.float32)
        a_h = torch.empty((seq_t, PUP_NV), dtype=torch.float32)
        for c, sh in enumerate(all_shards):
            sh_f = sh.reshape(-1, sh.shape[-1])[:seq_t].float()
            qc = sh_f[:, :kd_l].reshape(seq_t, self.nk_local, PUP_KD).repeat_interleave(2, dim=1)
            kc = sh_f[:, kd_l : 2 * kd_l].reshape(seq_t, self.nk_local, PUP_KD).repeat_interleave(2, dim=1)
            vc = sh_f[:, 2 * kd_l : 2 * kd_l + vd_l].reshape(seq_t, nv_l, PUP_VD)
            zc = sh_f[:, 2 * kd_l + vd_l : 2 * kd_l + 2 * vd_l].reshape(seq_t, nv_l, PUP_VD)
            bc = sh_f[:, 2 * kd_l + 2 * vd_l : 2 * kd_l + 2 * vd_l + nv_l]
            ac = sh_f[:, 2 * kd_l + 2 * vd_l + TILE_SIZE : 2 * kd_l + 2 * vd_l + TILE_SIZE + nv_l]
            h0, h1 = c * nv_l, (c + 1) * nv_l
            q_h[:, h0:h1] = qc
            k_h[:, h0:h1] = kc
            v_h[:, h0:h1] = vc
            z_h[:, h0:h1] = zc
            b_h[:, h0:h1] = bc
            a_h[:, h0:h1] = ac

        qkv_cat = torch.cat((q_h, k_h, v_h), dim=-1)
        pad3 = torch.zeros((PUP_CONV_HIST_TAPS, PUP_NV, PUP_GDN_QKV_CH), dtype=torch.float32)
        padded = torch.cat((pad3, qkv_cat), dim=0)
        cw = ly["conv_w_host"]
        conv_out = (
            padded[0:seq_t] * cw[:, 0, :]
            + padded[1 : seq_t + 1] * cw[:, 1, :]
            + padded[2 : seq_t + 2] * cw[:, 2, :]
            + padded[PUP_CONV_HIST_TAPS : seq_t + PUP_CONV_HIST_TAPS] * cw[:, PUP_CONV_HIST_TAPS, :]
        )
        act = F.silu(conv_out)
        q_a = act[:, :, :PUP_KD]
        k_a = act[:, :, PUP_KD : 2 * PUP_KD]
        v_a = act[:, :, 2 * PUP_KD : PUP_GDN_QKV_CH]
        q_n = q_a * torch.rsqrt((q_a * q_a).sum(dim=-1, keepdim=True) + PUP_EPS) * (PUP_KD ** -0.5)
        k_n = k_a * torch.rsqrt((k_a * k_a).sum(dim=-1, keepdim=True) + PUP_EPS)

        exp_alog = ly["exp_alog_host"]
        dt_b = ly["dt_bias_host"]
        nw = ly["norm_w_host"]
        log_decay = -exp_alog[None, :] * F.softplus(a_h + dt_b[None, :])
        beta_all = torch.sigmoid(b_h)

        o_all, s_mat = gdn_prefill_chunkwise_fp32(q_n, k_n, v_a, log_decay, beta_all)

        o_norm = o_all * torch.rsqrt((o_all * o_all).mean(dim=-1, keepdim=True) + PUP_EPS)
        o_gated = o_norm * nw[None, None, :] * F.silu(z_h)
        hist_final = (
            padded[seq_t : seq_t + PUP_CONV_HIST_TAPS]
            .permute(1, 0, 2)
            .reshape(PUP_NV, PUP_CONV_HIST_TAPS * PUP_GDN_QKV_CH)
            .contiguous()
        )
        return o_gated, s_mat, hist_final

    def _run_prefill(self, x_pre: np.ndarray, pos3_pre: np.ndarray) -> None:
        seq_t = int(x_pre.shape[0])
        tp_pad = min(pick_pup_prefill_bucket(seq_t), self.tcap)
        if tp_pad < seq_t:
            tp_pad = align_up(seq_t, TILE_SIZE)
        mm_cfg = self.mm_cfg_pre_by_mb[pick_pup_prefill_m_block(tp_pad)]
        xp = np.zeros((tp_pad, PUP_DIM), dtype=np.float32)
        xp[:seq_t] = x_pre
        h = _put_rep(self.mesh, torch.from_numpy(xp).reshape(1, 1, tp_pad, PUP_DIM), ttnn.bfloat16)

        cos_arr = np.zeros((tp_pad, PUP_ROPE_DIM), dtype=np.float32)
        sin_arr = np.zeros((tp_pad, PUP_ROPE_DIM), dtype=np.float32)
        c_b, s_b = pup_rope_batch(pos3_pre[:, :seq_t])
        cos_arr[:seq_t], sin_arr[:seq_t] = c_b, s_b
        cos_d = _put_rep(self.mesh, torch.from_numpy(cos_arr).reshape(1, 1, tp_pad, PUP_ROPE_DIM), ttnn.bfloat16)
        sin_d = _put_rep(self.mesh, torch.from_numpy(sin_arr).reshape(1, 1, tp_pad, PUP_ROPE_DIM), ttnn.bfloat16)

        try:
            for i, ly in enumerate(self.layers):
                n = ttnn.rms_norm(h, epsilon=PUP_EPS, weight=ly["in_norm"], compute_kernel_config=self.kc_norm)
                if not ly["is_attn"]:
                    all_dev = ttnn.experimental.minimal_matmul(
                        n, ly["in_all"], config=mm_cfg, compute_kernel_config=self.kc_h2,
                    )
                    ttnn.deallocate(n)
                    q_a, k_a, v_a = self.f3k.pup_gdn_pre_conv_tp4(all_dev, ly["conv_w_pre"], seq_t)
                    g_o, b_o = self.f3k.pup_gdn_pre_ba_hist_tp4(all_dev, ly["gdn_params"], ly["conv_hist"], seq_t)
                    o_hm, s_fin = ttnn.transformer.chunk_gated_delta_rule(
                        q_a, k_a, v_a, g_o, b_o,
                        chunk_size=PUP_GDN_PRE_CHUNK_SIZE,
                        wy_inverse=ttnn.ChunkGdnWyInverse.FORWARD_SUBSTITUTION,
                        output_head_major=True,
                        output_final_state=True,
                        eye=self.gdn_chunk_eye,
                        tril=self.gdn_chunk_tril,
                        ones=self.gdn_chunk_ones,
                        masks=self.gdn_chunk_masks,
                    )
                    ttnn.deallocate(q_a)
                    ttnn.deallocate(k_a)
                    ttnn.deallocate(v_a)
                    ttnn.deallocate(g_o)
                    ttnn.deallocate(b_o)
                    ttnn.copy(s_fin, ly["S"])
                    ttnn.deallocate(s_fin)
                    o_dev = self.f3k.pup_gdn_pre_norm_gate_tp4(o_hm, all_dev, ly["norm_w_pre"])
                    ttnn.deallocate(o_hm)
                    ttnn.deallocate(all_dev)
                    dh_loc = ttnn.experimental.minimal_matmul(
                        o_dev, ly["out"], config=mm_cfg, compute_kernel_config=self.kc_h2,
                    )
                    ttnn.deallocate(o_dev)
                    dh = _all_reduce_tp(dh_loc, self.tp, self.num_links)
                else:
                    qkv = ttnn.experimental.minimal_matmul(
                        n, ly["qkv"], config=mm_cfg, compute_kernel_config=self.kc_h2,
                    )
                    ttnn.deallocate(n)
                    qc = self.nh_local * PUP_HD
                    kvc = self.nkv_local * PUP_HD
                    q_f = ttnn.slice(qkv, [0, 0, 0, 0], [1, 1, tp_pad, qc])
                    g_f = ttnn.slice(qkv, [0, 0, 0, qc], [1, 1, tp_pad, 2 * qc])
                    k_f = ttnn.slice(qkv, [0, 0, 0, 2 * qc], [1, 1, tp_pad, 2 * qc + kvc])
                    v_f = ttnn.slice(qkv, [0, 0, 0, 2 * qc + kvc], [1, 1, tp_pad, 2 * qc + 2 * kvc])
                    ttnn.deallocate(qkv)

                    q_b = ttnn.permute(ttnn.reshape(q_f, (1, tp_pad, self.nh_local, PUP_HD)), (0, 2, 1, RGB_CHANNELS))
                    k_b = ttnn.permute(ttnn.reshape(k_f, (1, tp_pad, self.nkv_local, PUP_HD)), (0, 2, 1, RGB_CHANNELS))
                    v_b = ttnn.permute(ttnn.reshape(v_f, (1, tp_pad, self.nkv_local, PUP_HD)), (0, 2, 1, RGB_CHANNELS))
                    ttnn.deallocate(q_f)
                    ttnn.deallocate(k_f)
                    ttnn.deallocate(v_f)

                    qn = ttnn.rms_norm(q_b, epsilon=PUP_EPS, weight=ly["q_norm"], compute_kernel_config=self.kc_norm)
                    kn = ttnn.rms_norm(k_b, epsilon=PUP_EPS, weight=ly["k_norm"], compute_kernel_config=self.kc_norm)
                    ttnn.deallocate(q_b)
                    ttnn.deallocate(k_b)
                    q_rot = self._apply_partial_rope(qn, cos_d, sin_d)
                    k_rot = self._apply_partial_rope(kn, cos_d, sin_d)
                    ttnn.deallocate(qn)
                    ttnn.deallocate(kn)

                    ttnn.fill_cache(ly["K_cache"], k_rot, 0)
                    ttnn.fill_cache(ly["V_cache"], v_b, 0)

                    ao = ttnn.transformer.scaled_dot_product_attention(
                        q_rot, k_rot, v_b, attn_mask=None, is_causal=True, scale=PUP_HD ** -0.5,
                        compute_kernel_config=self.kc_sdpa, output_concat_heads=True,
                    )
                    ttnn.deallocate(q_rot)
                    ttnn.deallocate(k_rot)
                    ttnn.deallocate(v_b)
                    sig_g = ttnn.sigmoid_accurate(g_f)
                    ttnn.deallocate(g_f)
                    gated = ttnn.multiply(ao, sig_g)
                    ttnn.deallocate(ao)
                    ttnn.deallocate(sig_g)
                    dh_loc = ttnn.experimental.minimal_matmul(
                        gated, ly["o"], config=mm_cfg, compute_kernel_config=self.kc_h2,
                    )
                    ttnn.deallocate(gated)
                    dh = _all_reduce_tp(dh_loc, self.tp, self.num_links)

                h_mid = ttnn.add(h, dh)
                ttnn.deallocate(h)
                ttnn.deallocate(dh)
                h = h_mid

                if i + 1 < PUP_LAYERS:
                    n2 = ttnn.rms_norm(h, epsilon=PUP_EPS, weight=ly["post_norm"], compute_kernel_config=self.kc_norm)
                    kc_m = self.kc_lofi if ly["is_bfp4"] else self.kc_h2
                    sw = ttnn.experimental.minimal_matmul(
                        n2, ly["mlp_gu"], config=mm_cfg, compute_kernel_config=kc_m, fuse_swiglu=True,
                    )
                    ttnn.deallocate(n2)
                    mlp_loc = ttnn.experimental.minimal_matmul(
                        sw, ly["mlp_down"], config=mm_cfg, compute_kernel_config=kc_m,
                    )
                    ttnn.deallocate(sw)
                    mlp = _all_reduce_tp(mlp_loc, self.tp, self.num_links)
                    h_nxt = ttnn.add(h, mlp)
                    ttnn.deallocate(h)
                    ttnn.deallocate(mlp)
                    h = h_nxt
            ttnn.synchronize_device(self.mesh)
        finally:
            for t_ in (h, cos_d, sin_d):
                if t_ is not None and t_.is_allocated():
                    ttnn.deallocate(t_)

    def _pup_local_argmax_tp(self, loc_val_rm, loc_idx_rm):
        """Gather 4 per-card (max_val, global_idx) scalars across TP=4 and select global winner [1, 1] UINT32 RM."""
        if self.tp <= 1:
            u32 = ttnn.typecast(loc_idx_rm, ttnn.uint32)
            ttnn.deallocate(loc_val_rm)
            ttnn.deallocate(loc_idx_rm)
            return ttnn.reshape(u32, (1, 1))
        vals_4 = ttnn.all_gather(
            loc_val_rm, dim=-1, cluster_axis=1, num_links=self.num_links, topology=ttnn.Topology.Ring
        )
        ttnn.deallocate(loc_val_rm)
        g_idx_4 = ttnn.all_gather(
            loc_idx_rm, dim=-1, cluster_axis=1, num_links=self.num_links, topology=ttnn.Topology.Ring
        )
        ttnn.deallocate(loc_idx_rm)
        win_c = ttnn.argmax(vals_4, dim=-1, keepdim=True)
        ttnn.deallocate(vals_4)
        g_idx_f32 = ttnn.typecast(g_idx_4, ttnn.float32)
        ttnn.deallocate(g_idx_4)
        win_f = ttnn.gather(g_idx_f32, dim=-1, index=ttnn.reshape(win_c, (1, 1, 1, 1)))
        ttnn.deallocate(g_idx_f32)
        ttnn.deallocate(win_c)
        win_u32 = ttnn.typecast(win_f, ttnn.uint32)
        ttnn.deallocate(win_f)
        return ttnn.reshape(win_u32, (1, 1))

    def _decode_step_graph(self, out_slot_buf=None):
        l1 = ttnn.L1_MEMORY_CONFIG
        sdpa_dec_pc = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(self.grid.x, self.grid.y),
            q_chunk_size=PUP_SDPA_DEC_Q_CHUNK, k_chunk_size=PUP_SDPA_DEC_K_CHUNK,
        )
        self._ensure_gdn_out_buf()
        cos_e = ttnn.embedding(self.in_mrope_pos, self.dec_cos_tbl, layout=ttnn.TILE_LAYOUT, memory_config=l1)
        sin_e = ttnn.embedding(self.in_mrope_pos, self.dec_sin_tbl, layout=ttnn.TILE_LAYOUT, memory_config=l1)
        step_cos = ttnn.reshape(cos_e, (1, 1, 1, PUP_ROPE_DIM))
        step_sin = ttnn.reshape(sin_e, (1, 1, 1, PUP_ROPE_DIM))

        h = ttnn.interleaved_to_sharded(self.in_h, self.in0_sh_4096)
        n_sh = ttnn.rms_norm(
            h, epsilon=PUP_EPS, weight=self.layers[0]["in_norm_sh"],
            memory_config=self.in0_sh_4096, program_config=self.pc_rms_8c,
            compute_kernel_config=self.kc_norm,
        )
        for i, ly in enumerate(self.layers):
            if not ly["is_attn"]:
                all_p = ttnn.matmul(
                    n_sh, ly["in_all"], memory_config=self.out_sh_in_all, dtype=ttnn.bfloat16,
                    program_config=self.dcfg_in_all, compute_kernel_config=self.kc_lofi_dec,
                )
                ttnn.deallocate(n_sh)
                self.f3k.pup_gdn_step_tp4(
                    all_p, ly["conv_hist"], ly["conv_w"], ly["gdn_params"], ly["S"], self.gdn_out_buf,
                )
                ttnn.deallocate(all_p)
                ao_sh = ttnn.matmul(
                    self.gdn_out_buf, ly["out"], memory_config=self.in0_sh_4096, dtype=ttnn.bfloat16,
                    program_config=self.dcfg_out, compute_kernel_config=self.kc_lofi_dec,
                )
                attn_out = self._all_reduce_sh8(ao_sh)
            else:
                qkv = ttnn.matmul(
                    n_sh, ly["qkv"], memory_config=self.out_sh_qkv, dtype=ttnn.bfloat16,
                    program_config=self.dcfg_qkv, compute_kernel_config=self.kc_lofi_dec,
                )
                ttnn.deallocate(n_sh)
                q_dram, k_sh, v_sh = self.f3k.pup_attn_prep_l1(
                    qkv, ly["q_norm"], ly["k_norm"], step_cos, step_sin, self.kv_sh_mem,
                )
                ttnn.experimental.paged_update_cache(ly["K_cache"], k_sh, update_idxs_tensor=self.in_cur_pos)
                ttnn.experimental.paged_update_cache(ly["V_cache"], v_sh, update_idxs_tensor=self.in_cur_pos)
                ttnn.deallocate(k_sh)
                ttnn.deallocate(v_sh)
                sdpa_o = ttnn.transformer.scaled_dot_product_attention_decode(
                    q_dram, ly["K_cache"], ly["V_cache"], is_causal=True,
                    cur_pos_tensor=self.in_cur_pos, scale=PUP_HD ** -0.5,
                    memory_config=l1, program_config=sdpa_dec_pc, compute_kernel_config=self.kc_sdpa,
                )
                ttnn.deallocate(q_dram)
                gated_sh = self.f3k.pup_attn_gate_sh8(sdpa_o, qkv, self.in0_sh_1024)
                ttnn.deallocate(sdpa_o)
                ttnn.deallocate(qkv)
                ao_sh = ttnn.matmul(
                    gated_sh, ly["o"], memory_config=self.in0_sh_4096, dtype=ttnn.bfloat16,
                    program_config=self.dcfg_o, compute_kernel_config=self.kc_lofi_dec,
                )
                ttnn.deallocate(gated_sh)
                attn_out = self._all_reduce_sh8(ao_sh)

            ttnn.add_(h, attn_out)
            ttnn.deallocate(attn_out)
            n2_sh = ttnn.rms_norm(
                h, epsilon=PUP_EPS, weight=ly["post_norm_sh"],
                memory_config=self.in0_sh_4096, program_config=self.pc_rms_8c,
                compute_kernel_config=self.kc_norm,
            )

            gu_sh16 = ttnn.matmul(
                n2_sh, ly["mlp_gu"], memory_config=self.out_sh_mlp_gu, dtype=ttnn.bfloat16,
                program_config=self.dcfg_gu, compute_kernel_config=self.kc_lofi_dec,
            )
            ttnn.deallocate(n2_sh)
            act_sh = self.f3k.pup_swiglu_sh16_to_sh8(gu_sh16, self.in0_sh_mlp)
            ttnn.deallocate(gu_sh16)
            dn_sh16 = ttnn.matmul(
                act_sh, ly["mlp_down"], memory_config=self.out_sh_4096, dtype=ttnn.bfloat16,
                program_config=self.dcfg_dn, compute_kernel_config=self.kc_lofi_dec,
            )
            ttnn.deallocate(act_sh)
            mlp_out = self._all_reduce_sh8(dn_sh16)

            ttnn.add_(h, mlp_out)
            ttnn.deallocate(mlp_out)
            next_w_sh = self.layers[i + 1]["in_norm_sh"] if i + 1 < PUP_LAYERS else self.final_norm_sh
            n_sh = ttnn.rms_norm(
                h, epsilon=PUP_EPS, weight=next_w_sh,
                memory_config=self.in0_sh_4096, program_config=self.pc_rms_8c,
                compute_kernel_config=self.kc_norm,
            )

        ttnn.deallocate(cos_e)
        ttnn.deallocate(sin_e)
        ttnn.deallocate(h)

        loc_val, loc_idx = None, None
        for pi, lm_part in enumerate(self.lm_head_parts):
            lg_q = ttnn.matmul(
                n_sh, lm_part, memory_config=self.out_sh_lm_half, dtype=ttnn.bfloat16,
                program_config=self.dcfg_lm, compute_kernel_config=self.kc_lofi_dec,
            )
            nxt_val, nxt_idx = self.f3k.pup_argmax_max_l1(
                lg_q, None, self.vocab_local,
                col_base=pi * self.lm_half_cols, prev_val=loc_val, prev_idx=loc_idx,
            )
            ttnn.deallocate(lg_q)
            if loc_val is not None:
                ttnn.deallocate(loc_val)
                ttnn.deallocate(loc_idx)
            loc_val, loc_idx = nxt_val, nxt_idx
        ttnn.deallocate(n_sh)
        tok_id = self._pup_local_argmax_tp(loc_val, loc_idx)

        emb_loc = ttnn.embedding(tok_id, self.emb_table_sh, layout=ttnn.TILE_LAYOUT, memory_config=l1)
        emb4 = ttnn.reshape(emb_loc, (1, 1, 1, self.dim_local))
        emb32_loc = ttnn.pad(emb4, [(0, 0), (0, 0), (0, TILE_SIZE - 1), (0, 0)], value=0.0)
        ttnn.deallocate(emb_loc)
        if self.tp > 1:
            emb32 = ttnn.all_gather(
                emb32_loc, dim=-1, cluster_axis=1, num_links=self.num_links,
                topology=ttnn.Topology.Ring, memory_config=l1,
            )
            ttnn.deallocate(emb32_loc)
        else:
            emb32 = emb32_loc
        ttnn.copy(emb32, self.in_h)
        ttnn.deallocate(emb32)
        ttnn.plus_one(self.in_cur_pos)
        ttnn.plus_one(self.in_mrope_pos)

        if out_slot_buf is not None:
            ttnn.copy(tok_id, out_slot_buf)
            ttnn.deallocate(tok_id)
            return out_slot_buf
        return tok_id

    def upsample_prompt(
        self, prompt: str, ref_images=None, max_new_tokens: int = PUP_DEFAULT_MAX_NEW,
        ref_area: int = REF_DEFAULT_AREA,
    ) -> tuple[str, dict[str, Any]]:
        t_all = time.perf_counter()
        self.release_trace()
        has_refs = bool(ref_images)
        sys_txt = self.sys_prompts["i2i" if has_refs else "t2i"].strip()
        vis_embeds, vis_grids, user_parts = [], [], []
        if ref_images:
            for v_emb, mh, mw in self.encode_vit_images_batch(list(ref_images), max_area=ref_area):
                vis_embeds.append(v_emb)
                vis_grids.append((mh, mw))
                user_parts.append(f"<|vision_start|>{PUP_IMG_PAD_TOKEN * (mh * mw)}<|vision_end|>")
        user_parts.append(prompt.strip())
        full_text = (
            f"<|im_start|>system\n{sys_txt}<|im_end|>\n"
            f"<|im_start|>user\n{''.join(user_parts)}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        ids = self.tok.encode(full_text, add_special_tokens=False).ids
        n_tok = len(ids)
        if n_tok >= self.tcap - PUP_TCAP_MARGIN:
            raise RuntimeError(f"PUP input length {n_tok} exceeds tcap={self.tcap}")
        max_new = min(int(max_new_tokens), self.tcap - n_tok)

        x_all = self.embed_table[torch.tensor(ids, dtype=torch.long)].float().numpy()
        pos3 = np.zeros((MROPE_AXES, n_tok), dtype=np.int64)
        img_idx = pos_cursor = i = 0
        while i < n_tok:
            if ids[i] == PUP_IMG_PAD_ID and img_idx < len(vis_embeds):
                mh, mw = vis_grids[img_idx]
                n_vis = mh * mw
                x_all[i : i + n_vis] = vis_embeds[img_idx]
                for r in range(mh):
                    for c in range(mw):
                        p = i + r * mw + c
                        pos3[0, p], pos3[1, p], pos3[2, p] = pos_cursor, pos_cursor + r, pos_cursor + c
                pos_cursor += max(mh, mw)
                i += n_vis
                img_idx += 1
            else:
                pos3[0, i] = pos3[1, i] = pos3[2, i] = pos_cursor
                pos_cursor += 1
                i += 1

        t_pre0 = time.perf_counter()
        self._run_prefill(x_all[:-1], pos3[:, :-1])
        prefill_s = time.perf_counter() - t_pre0

        mm = ttnn.ReplicateTensorToMesh(self.mesh)
        def write_h(vec_bf16: torch.Tensor):
            buf = torch.zeros((1, 1, TILE_SIZE, PUP_DIM), dtype=torch.bfloat16)
            buf[0, 0, 0] = vec_bf16
            ht = ttnn.from_torch(buf, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mm)
            ttnn.copy_host_to_device_tensor(ht, self.in_h)

        write_h(torch.from_numpy(x_all[-1]).to(torch.bfloat16))
        cur_pos = n_tok - 1
        cur_p3 = (int(pos3[0, -1]), int(pos3[1, -1]), int(pos3[2, -1]))
        next_mrope = pos_cursor
        use_oncard_emb = getattr(self, "emb_table_sh", None) is not None

        t_dec0 = time.perf_counter()
        gen_ids: list[int] = []
        step_ms: list[float] = []
        stopped = "max_new"

        if use_oncard_emb:
            hp = ttnn.from_torch(
                torch.tensor([cur_pos], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mm
            )
            hm = ttnn.from_torch(
                torch.tensor([[cur_p3[0]]], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mm
            )
            ttnn.copy_host_to_device_tensor(hp, self.in_cur_pos)
            ttnn.copy_host_to_device_tensor(hm, self.in_mrope_pos)
            self._ensure_gdn_out_buf()

            def _read_slot(slot_t) -> int:
                sh0 = ttnn.get_device_tensors(slot_t)[0] if self.tp > 1 else slot_t
                return int(ttnn.to_torch(sh0).reshape(-1)[0].item())

            start_step = 0
            if self.use_trace and not self.decode_warmed and max_new > 0:
                id_t = self._decode_step_graph(out_slot_buf=self.out_id_slots[0])
                ttnn.synchronize_device(self.mesh)
                self.decode_warmed = True
                tok_val = _read_slot(id_t)
                start_step = 1
                if tok_val in PUP_EOS_IDS:
                    stopped = "eos"
                    start_step = max_new
                else:
                    gen_ids.append(tok_val)
                    cur_pos += 1
                    if cur_pos >= self.tcap:
                        stopped = "tcap"
                        start_step = max_new

            if self.use_trace and not self.decode_tids and start_step + PUP_DEC_TRACE_PAIR_STEPS <= max_new:
                tid = None
                try:
                    tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
                    try:
                        for slot_buf in self.out_id_slots[:PUP_DEC_TRACE_PAIR_STEPS]:
                            self._decode_step_graph(out_slot_buf=slot_buf)
                    finally:
                        ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
                    self.decode_tids = [tid]
                except Exception as exc:
                    if tid is not None:
                        try:
                            ttnn.release_trace(self.mesh, tid)
                        except Exception:
                            pass
                    self.use_trace = False
                    print(f"[h3-flux3-pup] trace capture unavailable ({exc}); running eager", flush=True)

            if self.use_trace and self.decode_tids and start_step < max_new:
                tid_batch = self.decode_tids[0]
                slots = self.out_id_slots[:PUP_DEC_TRACE_PAIR_STEPS]
                step = start_step
                while step < max_new and cur_pos + PUP_DEC_TRACE_PAIR_STEPS <= self.tcap:
                    ts0 = time.perf_counter()
                    ttnn.execute_trace(self.mesh, tid_batch, cq_id=0, blocking=False)
                    batch_vals = [_read_slot(s) for s in slots]
                    per_tok_ms = (time.perf_counter() - ts0) * MS_PER_SEC / PUP_DEC_TRACE_PAIR_STEPS
                    if step > start_step:
                        for bi in range(PUP_DEC_TRACE_PAIR_STEPS):
                            if step + bi < max_new:
                                step_ms.append(per_tok_ms)
                    hit_stop = False
                    for tv in batch_vals:
                        if step >= max_new:
                            break
                        if tv in PUP_EOS_IDS:
                            stopped = "eos"
                            hit_stop = True
                            break
                        gen_ids.append(tv)
                        cur_pos += 1
                        step += 1
                        if cur_pos >= self.tcap:
                            stopped = "tcap"
                            hit_stop = True
                            break
                    if hit_stop:
                        break
                if stopped == "max_new" and step < max_new and cur_pos < self.tcap:
                    self.release_trace()
                    while step < max_new and cur_pos < self.tcap:
                        id_t = self._decode_step_graph(out_slot_buf=slots[0])
                        tok_val = _read_slot(id_t)
                        if tok_val in PUP_EOS_IDS:
                            stopped = "eos"
                            break
                        gen_ids.append(tok_val)
                        cur_pos += 1
                        step += 1
                        if cur_pos >= self.tcap:
                            stopped = "tcap"
                            break
            else:
                out_slot = self.out_id_slots[0]
                for step in range(start_step, max_new):
                    ts0 = time.perf_counter()
                    id_t = self._decode_step_graph(out_slot_buf=out_slot)
                    tok_val = _read_slot(id_t)
                    dt_ms = (time.perf_counter() - ts0) * MS_PER_SEC
                    if step > start_step:
                        step_ms.append(dt_ms)
                    if tok_val in PUP_EOS_IDS:
                        stopped = "eos"
                        break
                    gen_ids.append(tok_val)
                    cur_pos += 1
                    if cur_pos >= self.tcap:
                        stopped = "tcap"
                        break
        else:
            def write_pos(p3: tuple[int, int, int], cp: int):
                c64, s64 = pup_rope_1tok(p3)
                hc = ttnn.from_torch(
                    torch.from_numpy(c64).to(torch.bfloat16).reshape(1, 1, 1, PUP_ROPE_DIM),
                    dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mm,
                )
                hs = ttnn.from_torch(
                    torch.from_numpy(s64).to(torch.bfloat16).reshape(1, 1, 1, PUP_ROPE_DIM),
                    dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mm,
                )
                hp = ttnn.from_torch(
                    torch.tensor([cp], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mm
                )
                ttnn.copy_host_to_device_tensor(hc, self.in_cos)
                ttnn.copy_host_to_device_tensor(hs, self.in_sin)
                ttnn.copy_host_to_device_tensor(hp, self.in_cur_pos)

            for step in range(max_new):
                ts0 = time.perf_counter()
                write_pos(cur_p3, cur_pos)
                if self.use_trace and self.decode_tid is None:
                    if not self.decode_warmed:
                        id_t = self._decode_step_graph()
                        ttnn.synchronize_device(self.mesh)
                        self.decode_warmed = True
                        try:
                            tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
                            try:
                                self.decode_out_id = self._decode_step_graph()
                            finally:
                                ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
                            self.decode_tid = tid
                        except Exception as exc:
                            self.use_trace = False
                            print(f"[h3-flux3-pup] trace capture unavailable ({exc}); running eager", flush=True)
                    else:
                        try:
                            tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
                            try:
                                self.decode_out_id = self._decode_step_graph()
                            finally:
                                ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
                            self.decode_tid = tid
                            ttnn.execute_trace(self.mesh, self.decode_tid, cq_id=0, blocking=False)
                            id_t = self.decode_out_id
                        except Exception as exc:
                            self.use_trace = False
                            id_t = self._decode_step_graph()
                            print(f"[h3-flux3-pup] trace capture unavailable ({exc}); running eager", flush=True)
                elif self.decode_tid is not None:
                    ttnn.execute_trace(self.mesh, self.decode_tid, cq_id=0, blocking=False)
                    id_t = self.decode_out_id
                else:
                    id_t = self._decode_step_graph()

                sh0 = ttnn.get_device_tensors(id_t)[0] if self.tp > 1 else id_t
                tok_val = int(ttnn.to_torch(sh0).reshape(-1)[0].item())
                if id_t is not self.decode_out_id and id_t.is_allocated():
                    ttnn.deallocate(id_t)
                dt_ms = (time.perf_counter() - ts0) * MS_PER_SEC
                if step > 0:
                    step_ms.append(dt_ms)

                if tok_val in PUP_EOS_IDS:
                    stopped = "eos"
                    break
                gen_ids.append(tok_val)
                cur_pos += 1
                cur_p3 = (next_mrope, next_mrope, next_mrope)
                next_mrope += 1
                if cur_pos >= self.tcap:
                    stopped = "tcap"
                    break
                write_h(self.embed_table[tok_val])

        decode_s = time.perf_counter() - t_dec0
        caption = self.tok.decode(gen_ids, skip_special_tokens=True).strip()
        meta = {
            "pup_s": round(time.perf_counter() - t_all, ROUND_S_DIGITS),
            "pup_prefill_s": round(prefill_s, ROUND_S_DIGITS),
            "pup_decode_s": round(decode_s, ROUND_S_DIGITS),
            "pup_median_ms_tok": round(float(np.median(step_ms)), 2) if step_ms else 0.0,
            "pup_in_tokens": n_tok,
            "pup_out_tokens": len(gen_ids),
            "pup_stopped": stopped,
            "pup_traced": self.decode_tid is not None,
        }
        return caption, meta


# ---- 4. Unified Co-Resident FLUX 3 TP=4 Engine ----

class CoResidentFlux3Engine:
    """Mounts all 6 FLUX 3 models onto a shared MeshDevice(1, 4) (~4.9 GiB/card, zero reloads)."""

    def __init__(
        self,
        mesh,
        model_dir: str,
        pup_dir: str | None = None,
        load_pup: bool = True,
        tp: int = DEFAULT_TP,
        num_links: int = DEFAULT_CCL_LINKS,
        pup_bfp4_range: tuple[int, int] | None = None,
        use_trace: bool = True,
        log=print,
    ):
        from safetensors.torch import load_file
        from h3_bh_kernels import H3BlackholeKernels
        from h3_flux3_kernels import (
            Flux3MeshKernels,
            build_flux3_vae_decoder,
            build_flux3_vae_encoder,
            decode_flux3_vae_wpar,
            ondev_postprocess_uint8,
            postprocess_bf16_rm_to_u8,
        )

        self.mesh = mesh
        self.model_dir = model_dir
        self.pup_dir = pup_dir
        self.load_pup = bool(load_pup and pup_dir)
        self.tp = tp
        self.num_links = min(int(num_links), DEFAULT_CCL_LINKS) if tp >= DEFAULT_TP else int(num_links)
        self.log = log
        self._ondev_post_u8 = ondev_postprocess_uint8
        self._post_bf16_rm_u8 = postprocess_bf16_rm_to_u8
        self._decode_vae_wpar = decode_flux3_vae_wpar
        self._vae_d2h_pool = ThreadPoolExecutor(max_workers=VAE_D2H_POOL_WORKERS)

        t0 = time.perf_counter()
        self.bh = None
        self.f3k = None
        self.transformer = None
        self.textenc = None
        self.vae_dec = None
        self.vae_enc = None
        self.pup: Flux3PupTP4 | None = None
        try:
            self.bh = H3BlackholeKernels(mesh, dim=FLUX3_DIM, eps=FLUX3_LN_EPS)
            self.f3k = Flux3MeshKernels(mesh, dim=FLUX3_DIM, eps=FLUX3_LN_EPS)

            self.transformer = Flux3TransformerTP4(
                mesh, self.bh, self.f3k, model_dir, tp=tp, num_links=num_links, use_trace=use_trace
            )
            self.textenc = Flux3TextEncoderTP4(
                mesh, self.bh, os.path.join(model_dir, "text_encoder"), tp=tp, num_links=num_links
            )

            vae_sd = load_file(os.path.join(model_dir, "vae", "diffusion_pytorch_model.safetensors"))
            self.vae_dec = build_flux3_vae_decoder(mesh, vae_sd)
            self.vae_enc = build_flux3_vae_encoder(mesh, vae_sd)
            del vae_sd
            gc.collect()

            if self.load_pup:
                self.pup = Flux3PupTP4(
                    mesh, self.f3k, pup_dir, tp=tp, num_links=num_links,
                    bfp4_mlp_range=pup_bfp4_range, use_trace=use_trace,
                )
        except BaseException:
            self.close()
            raise

        self.ref_cache: OrderedDict[str, tuple[torch.Tensor, tuple[int, int]]] = OrderedDict()
        self.ref_raw_cache: OrderedDict[str, tuple[torch.Tensor, tuple[int, int]]] = OrderedDict()
        self.started_at = time.monotonic()
        self.busy = False
        self.requests_ok = 0
        self.requests_err = 0
        self.last_dram = _dram_view(mesh)
        self.load_s = round(time.perf_counter() - t0, 2)
        self.log(
            f"[h3-flux3-tp4] CO-RESIDENT READY in {self.load_s:.1f}s | tp={tp} | "
            f"tx={self.transformer.load_s}s te={self.textenc.load_s}s "
            f"pup={self.pup.load_s if self.pup else 'off'}s | DRAM={self.last_dram}"
        )

    @property
    def cached_traces(self) -> int:
        return 1 if (self.transformer is not None and self.transformer.active_slot is not None and self.transformer.active_slot.get("traced")) else 0

    def release_traces(self) -> bool:
        """Release all active TT-Metal traces before cross-engine handoff (prevents trace/buffer aliasing)."""
        released = False
        if self.transformer is not None and self.transformer.active_slot is not None:
            self.transformer.clear_trace_cache()
            released = True
        textenc = getattr(self, "textenc", None)
        if textenc is not None and getattr(textenc, "_trace_slot", None) is not None:
            if textenc.release_trace():
                released = True
        if self.pup is not None and (
            self.pup.decode_tid is not None
            or bool(getattr(self.pup, "decode_tids", None))
            or (getattr(self.pup, "gdn_out_buf", None) is not None and self.pup.gdn_out_buf.is_allocated())
        ):
            self.pup.release_trace()
            released = True
        return released

    def close(self) -> None:
        pool = getattr(self, "_vae_d2h_pool", None)
        if pool is not None:
            pool.shutdown(wait=False)
            self._vae_d2h_pool = None
        if self.pup is not None:
            self.pup.close()
            self.pup = None
        if self.transformer is not None:
            self.transformer.close()
            self.transformer = None
        if self.textenc is not None:
            self.textenc.close()
            self.textenc = None
        from h3_flux3_kernels import _iter_modules
        for vmod in (self.vae_dec, self.vae_enc):
            if vmod is None:
                continue
            for m in _iter_modules(vmod):
                for val in getattr(m, "__dict__", {}).values():
                    t_data = getattr(val, "data", val)
                    if hasattr(t_data, "is_allocated") and t_data.is_allocated():
                        ttnn.deallocate(t_data)
        self.vae_dec = None
        self.vae_enc = None
        if self.f3k is not None:
            self.f3k.close()
            self.f3k = None
        if self.bh is not None:
            self.bh.close()
            for t_ in (self.bh.sc_dev, self.bh.eps_dev, self.bh.sc_pool256_dev):
                if t_ is not None and t_.is_allocated():
                    ttnn.deallocate(t_)
            self.bh = None

    def _encode_refs(self, ref_images: list[Image.Image], ref_area: int = REF_DEFAULT_AREA):
        if not ref_images:
            return None, [], 0.0
        t0 = time.perf_counter()
        n_refs = len(ref_images)
        tok_parts: list[torch.Tensor | None] = [None] * n_refs
        grids: list[tuple[int, int] | None] = [None] * n_refs
        misses_by_shape: dict[tuple[int, int], list[tuple[int, str, str, torch.Tensor]]] = {}
        raw_cache = getattr(self, "ref_raw_cache", None)

        for idx, im in enumerate(ref_images):
            if im.mode != "RGB":
                im = im.convert("RGB")
            raw_key = _ref_raw_cache_key(im, ref_area)
            if raw_cache is not None:
                raw_hit = raw_cache.get(raw_key)
                if raw_hit is not None:
                    raw_cache.move_to_end(raw_key)
                    tok_parts[idx], grids[idx] = raw_hit
                    continue
            fw, fh = fit_ref(*im.size, ref_area)
            s = max(fw / im.size[0], fh / im.size[1])
            rs = im.resize((max(fw, round(im.size[0] * s)), max(fh, round(im.size[1] * s))), Image.Resampling.LANCZOS)
            left, top = (rs.size[0] - fw) // 2, (rs.size[1] - fh) // 2
            im_fit = rs.crop((left, top, left + fw, top + fh))
            key = hashlib.md5(im_fit.tobytes()).hexdigest() + f"_{fw}x{fh}"
            cached = self.ref_cache.get(key)
            if cached is not None:
                self.ref_cache.move_to_end(key)
                tok_parts[idx], grids[idx] = cached
                if raw_cache is not None:
                    raw_cache[raw_key] = cached
                    while len(raw_cache) > REF_CACHE_MAX:
                        raw_cache.popitem(last=False)
            else:
                arr = np.asarray(im_fit, dtype=np.float32) / REF_RGB_HALF - 1.0
                img_t = torch.from_numpy(arr).unsqueeze(0).to(torch.bfloat16)
                misses_by_shape.setdefault((fh, fw), []).append((idx, key, raw_key, img_t))

        pool = getattr(self, "_vae_d2h_pool", None)
        for (fh, fw), items in misses_by_shape.items():
            rh, rw = fh // ALIGN_PX, fw // ALIGN_PX
            grid = (rh, rw)
            pos = 0
            while pos < len(items):
                if self.tp > 1 and (len(items) - pos) > 1:
                    chunk = items[pos : pos + self.tp]
                    pos += len(chunk)
                    batch_list = [img_item for _idx, _key, _raw_key, img_item in chunk]
                    while len(batch_list) < self.tp:
                        batch_list.append(batch_list[-1])
                    batch_t = torch.cat(batch_list, dim=0).contiguous()
                    dev_toks = self.vae_enc.encode_image_to_tokens(batch_t, shard_batch=True)
                    ttnn.synchronize_device(self.mesh)
                    shards = ttnn.get_device_tensors(dev_toks)[: len(chunk)]
                    hosts = list(pool.map(ttnn.to_torch, shards)) if pool is not None else [ttnn.to_torch(s) for s in shards]
                    ttnn.deallocate(dev_toks)
                    for (idx, key, raw_key, _), h_t in zip(chunk, hosts):
                        toks_t = h_t.reshape(1, rh * rw, FLUX3_IN_CHANNELS).to(torch.bfloat16).clone()
                        tok_parts[idx] = toks_t
                        grids[idx] = grid
                        self.ref_cache[key] = (toks_t, grid)
                        while len(self.ref_cache) > REF_CACHE_MAX:
                            self.ref_cache.popitem(last=False)
                        if raw_cache is not None:
                            raw_cache[raw_key] = (toks_t, grid)
                            while len(raw_cache) > REF_CACHE_MAX:
                                raw_cache.popitem(last=False)
                else:
                    idx, key, raw_key, img_t = items[pos]
                    pos += 1
                    dev_toks = self.vae_enc.encode_image_to_tokens(img_t)
                    ttnn.synchronize_device(self.mesh)
                    sh0 = ttnn.get_device_tensors(dev_toks)[0] if self.tp > 1 else dev_toks
                    toks_t = ttnn.to_torch(sh0).reshape(1, rh * rw, FLUX3_IN_CHANNELS).to(torch.bfloat16).clone()
                    ttnn.deallocate(dev_toks)
                    tok_parts[idx] = toks_t
                    grids[idx] = grid
                    self.ref_cache[key] = (toks_t, grid)
                    while len(self.ref_cache) > REF_CACHE_MAX:
                        self.ref_cache.popitem(last=False)
                    if raw_cache is not None:
                        raw_cache[raw_key] = (toks_t, grid)
                        while len(raw_cache) > REF_CACHE_MAX:
                            raw_cache.popitem(last=False)
        return torch.cat(tok_parts, dim=1), grids, time.perf_counter() - t0

    def upsample_prompt(
        self, prompt: str, ref_images=None, max_new_tokens: int = PUP_DEFAULT_MAX_NEW,
        ref_area: int = REF_DEFAULT_AREA,
    ) -> tuple[str, dict[str, Any]]:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if not (PUP_MIN_NEW <= int(max_new_tokens) <= PUP_MAX_NEW):
            raise ValueError(f"max_new_tokens must be in [{PUP_MIN_NEW}, {PUP_MAX_NEW}]")
        if ref_images and len(ref_images) > MAX_REFS:
            raise ValueError(f"too many ref images ({len(ref_images)}), max is {MAX_REFS}")
        if self.pup is None:
            raise RuntimeError("auto_upsample/upsample requested but PUP is not loaded")
        self.busy = True
        try:
            self.transformer.clear_trace_cache()
            if getattr(self, "textenc", None) is not None and hasattr(self.textenc, "release_trace"):
                self.textenc.release_trace()
            caption, meta = self.pup.upsample_prompt(
                prompt, ref_images=ref_images, max_new_tokens=max_new_tokens, ref_area=ref_area
            )
            self.last_dram = _dram_view(self.mesh)
            meta["dram_free_mib"] = self.last_dram.get("free_mib")
            return caption, meta
        except BaseException:
            if self.pup is not None:
                self.pup.release_trace()
            raise
        finally:
            self.busy = False

    def generate(
        self,
        prompt: str,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        seed: int = DEFAULT_SEED,
        profile: str = "ultra",
        ref_images=None,
        ref_area: int = REF_DEFAULT_AREA,
        auto_upsample: bool = False,
        pup_max_new_tokens: int = PUP_DEFAULT_MAX_NEW,
    ) -> tuple[Image.Image, dict[str, Any]]:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if width < MIN_DIM_PX or height < MIN_DIM_PX or width > MAX_DIM_PX or height > MAX_DIM_PX:
            raise ValueError(f"width/height must be in [{MIN_DIM_PX}, {MAX_DIM_PX}], got {width}x{height}")
        if width % ALIGN_PX or height % ALIGN_PX:
            raise ValueError(f"width/height must be multiples of {ALIGN_PX}, got {width}x{height}")
        if ref_images and len(ref_images) > MAX_REFS:
            raise ValueError(f"too many ref images ({len(ref_images)}), max is {MAX_REFS}")
        if profile not in PROFILES:
            raise ValueError(f"unknown profile {profile!r}, choose from {sorted(PROFILES)}")
        if auto_upsample and not (PUP_MIN_NEW <= int(pup_max_new_tokens) <= PUP_MAX_NEW):
            raise ValueError(f"pup_max_new_tokens must be in [{PUP_MIN_NEW}, {PUP_MAX_NEW}]")

        self.busy = True
        try:
            t_all = time.perf_counter()
            active_prompt = prompt
            pup_meta = None
            if auto_upsample:
                if self.pup is None:
                    raise RuntimeError("auto_upsample requested but PUP is not loaded")
                self.transformer.clear_trace_cache()
                if getattr(self, "textenc", None) is not None and hasattr(self.textenc, "release_trace"):
                    self.textenc.release_trace()
                active_prompt, pup_meta = self.pup.upsample_prompt(
                    prompt, ref_images=ref_images or [], max_new_tokens=pup_max_new_tokens, ref_area=ref_area
                )
                self.pup.release_trace()
            elif self.pup is not None:
                self.pup.release_trace()

            h_tok, w_tok = height // ALIGN_PX, width // ALIGN_PX
            tier_family = "balanced" if PROFILES[profile]["kernel_mode"] == "balanced" else "std"
            want_ref = bool(ref_images)
            sl_cur = self.transformer.active_slot
            shape_matches = (
                sl_cur is not None
                and sl_cur["key"][0] == h_tok
                and sl_cur["key"][1] == w_tok
                and (sl_cur["key"][2] > 0) == want_ref
                and sl_cur["key"][SLOT_TIER_FAMILY_IDX] == tier_family
            )
            if sl_cur is not None and not shape_matches:
                self.transformer.clear_trace_cache()
                if getattr(self, "textenc", None) is not None and hasattr(self.textenc, "release_trace"):
                    self.textenc.release_trace()

            ref_toks, ref_grids, ref_s = self._encode_refs(ref_images or [], ref_area=ref_area)

            t_te = time.perf_counter()
            pe_dev, seq_l, _real_len = self.textenc.encode_to_device(
                active_prompt, allow_trace_capture=shape_matches
            )
            te_s = time.perf_counter() - t_te
            pe_borrowed = pe_dev is self.textenc._trace_bufs.get("out_buf")

            init_lat = make_init_latents(h_tok, w_tok, seed)
            try:
                borrowed_lat, metrics = self.transformer.denoise(
                    pe_dev, seq_l, init_lat, h_tok, w_tok, ref_toks, ref_grids, profile
                )
                if not pe_borrowed:
                    ttnn.deallocate(pe_dev)
                pe_dev = None

                t_vae0 = time.perf_counter()
                try:
                    u8_np = self._decode_vae_wpar(
                        self.vae_dec, borrowed_lat, height=height, width=width,
                        mesh=self.mesh, pool=getattr(self, "_vae_d2h_pool", None),
                    )
                except RuntimeError as exc:
                    if "Out of Memory" not in str(exc):
                        raise
                    self.transformer.clear_trace_cache()
                    if getattr(self, "textenc", None) is not None and hasattr(self.textenc, "release_trace"):
                        self.textenc.release_trace()
                    gc.collect()
                    u8_np = self._decode_vae_wpar(
                        self.vae_dec, borrowed_lat, height=height, width=width,
                        mesh=self.mesh, pool=getattr(self, "_vae_d2h_pool", None),
                    )
                vae_s = time.perf_counter() - t_vae0
            finally:
                if (not pe_borrowed) and pe_dev is not None and pe_dev.is_allocated():
                    ttnn.deallocate(pe_dev)

            pil_img = Image.fromarray(np.ascontiguousarray(u8_np, dtype=np.uint8), mode="RGB")
            metrics["vae_s"] = round(vae_s, ROUND_S_DIGITS)
            metrics["total_hot_s"] = round(metrics["denoise_s"] + vae_s, ROUND_S_DIGITS)
            metrics["text_enc_s"] = round(te_s, ROUND_ENC_DIGITS)
            metrics["ref_enc_s"] = round(ref_s, ROUND_ENC_DIGITS)
            metrics["wall_total_s"] = round(time.perf_counter() - t_all, ROUND_S_DIGITS)
            metrics["hot_compute_s"] = round(te_s + ref_s + metrics["total_hot_s"], ROUND_S_DIGITS)
            metrics["width"], metrics["height"], metrics["profile"] = width, height, profile
            metrics["tp"] = self.tp
            self.last_dram = _dram_view(self.mesh)
            metrics["dram_free_mib"] = self.last_dram.get("free_mib")
            if pup_meta is not None:
                metrics.update(pup_meta)
                metrics["upsampled_prompt"] = active_prompt
            self.requests_ok += 1
            return pil_img, metrics
        except Exception:
            self.requests_err += 1
            raise
        finally:
            if self.pup is not None:
                self.pup.release_trace()
            self.busy = False

    def warmup_default_traces(self) -> None:
        t0 = time.perf_counter()
        _, m = self.generate(
            WARMUP_PROMPT, width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT, seed=DEFAULT_SEED, profile="ultra"
        )
        self.requests_ok = 0
        self.log(
            f"[h3-flux3-tp4] WARMUP 2K COMPLETE in {time.perf_counter() - t0:.1f}s "
            f"(den={m['denoise_s']}s vae={m['vae_s']}s traced={m['traced']} free={m['dram_free_mib']} MiB)"
        )


# ---- 5. Drop-In :8199 Background HTTP Server behind PriorityDeviceLock ----

class _Flux3HTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _allowed_io_roots() -> tuple[str, ...]:
    env_roots = os.environ.get("FLUX3_ALLOWED_IO_ROOTS", "").strip()
    if env_roots:
        return tuple(p for p in env_roots.split(":") if p.strip())
    return FLUX3_ALLOWED_IO_ROOTS


def validate_io_path(
    raw_path: str,
    *,
    for_write: bool = False,
    allowed_roots: tuple[str, ...] | None = None,
) -> str:
    """Enforce CWE-22 path containment under allowed roots and safe extensions for HTTP file I/O."""
    if not isinstance(raw_path, str) or not raw_path.strip() or "\x00" in raw_path:
        raise ValueError("invalid file path")
    roots = allowed_roots if allowed_roots is not None else _allowed_io_roots()
    resolved = os.path.realpath(raw_path)
    contained = False
    for root in roots:
        root_real = os.path.realpath(root)
        try:
            if os.path.commonpath([resolved, root_real]) == root_real:
                contained = True
                break
        except ValueError:
            continue
    if not contained:
        raise ValueError(f"path {raw_path!r} resolves outside allowed roots")
    if for_write:
        ext = os.path.splitext(resolved)[1].lower()
        if ext not in FLUX3_ALLOWED_OUT_EXTS:
            raise ValueError(f"unsupported output extension {ext!r}; allowed: {FLUX3_ALLOWED_OUT_EXTS}")
    else:
        if not os.path.isfile(resolved):
            raise FileNotFoundError(f"reference image not found: {raw_path!r}")
    return resolved


def _decode_refs(req: dict[str, Any]) -> list[Image.Image]:
    refs: list[Image.Image] = []
    raw_paths = req.get("ref_paths") or []
    raw_b64 = req.get("ref_b64") or []
    if len(raw_paths) + len(raw_b64) > MAX_REFS:
        raise ValueError(f"too many ref images ({len(raw_paths) + len(raw_b64)}), max is {MAX_REFS}")
    for p in raw_paths:
        resolved = validate_io_path(p, for_write=False)
        with Image.open(resolved) as im:
            refs.append(im.convert("RGB"))
    for b64 in raw_b64:
        try:
            raw = base64.b64decode(b64, validate=True)
            with Image.open(io.BytesIO(raw)) as im:
                refs.append(im.convert("RGB"))
        except Exception as exc:
            raise ValueError(f"invalid ref_b64 image: {exc}") from exc
    return refs


def start_flux3_http_background(
    engine: Any,
    host: str,
    port: int,
    device_lock: Any,
    prio: int = 1,
) -> tuple[ThreadingHTTPServer, threading.Thread]:
    """Start drop-in :8199 FLUX 3 HTTP server on a daemon thread behind PriorityDeviceLock (no signal mutations)."""

    def _dev_ctx():
        if getattr(device_lock, "is_priority_lock", False):
            return device_lock.acquire(prio)
        return device_lock

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            print(f"[h3-flux3-http] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _read_json_body(self) -> dict[str, Any]:
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError as exc:
                raise ValueError("invalid Content-Length header") from exc
            if n <= 0 or n > MAX_BODY_BYTES:
                raise ValueError(f"request body size {n} out of bounds (1..{MAX_BODY_BYTES})")
            try:
                data = json.loads(self.rfile.read(n).decode("utf-8"))
            except Exception as exc:
                raise ValueError(f"malformed JSON body: {exc}") from exc
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def do_GET(self):
            if self.path == "/health":
                self._send_json(
                    HTTP_OK,
                    {
                        "ok": True,
                        "service": "h3-flux3-tp4-coresident",
                        "tp": getattr(engine, "tp", DEFAULT_TP),
                        "busy": bool(engine.busy or device_lock.locked()),
                        "uptime_s": round(time.monotonic() - engine.started_at, 1),
                        "requests_ok": engine.requests_ok,
                        "requests_err": engine.requests_err,
                        "cached_traces": getattr(engine, "cached_traces", 0),
                        "profiles": sorted(PROFILES),
                        "load_pup": bool(engine.load_pup),
                        "dram": dict(engine.last_dram),
                    },
                )
                return
            if self.path == "/profiles":
                self._send_json(HTTP_OK, {"ok": True, "default": "ultra", "profiles": PROFILES})
                return
            self._send_json(HTTP_NOT_FOUND, {"ok": False, "error": f"unknown endpoint {self.path!r}"})

        def do_POST(self):
            if self.path not in ("/generate", "/upsample"):
                self._send_json(HTTP_NOT_FOUND, {"ok": False, "error": f"unknown endpoint {self.path!r}"})
                return
            try:
                req = self._read_json_body()
                if "prompt" not in req:
                    raise ValueError("missing required field 'prompt'")
                refs = _decode_refs(req)
                if self.path == "/upsample":
                    with _dev_ctx():
                        caption, meta = engine.upsample_prompt(
                            prompt=req["prompt"],
                            ref_images=refs,
                            max_new_tokens=int(req.get("max_new_tokens", req.get("pup_max_new_tokens", PUP_DEFAULT_MAX_NEW))),
                            ref_area=int(req.get("ref_area", REF_DEFAULT_AREA)),
                        )
                    self._send_json(HTTP_OK, {"ok": True, "upsampled_prompt": caption, "metrics": meta})
                    return

                safe_out = validate_io_path(req["out_path"], for_write=True) if req.get("out_path") else None
                with _dev_ctx():
                    img, metrics = engine.generate(
                        prompt=req["prompt"],
                        width=int(req.get("width", DEFAULT_WIDTH)),
                        height=int(req.get("height", DEFAULT_HEIGHT)),
                        seed=int(req.get("seed", DEFAULT_SEED)),
                        profile=req.get("profile", "ultra"),
                        ref_images=refs,
                        ref_area=int(req.get("ref_area", REF_DEFAULT_AREA)),
                        auto_upsample=bool(req.get("auto_upsample", False)),
                        pup_max_new_tokens=int(req.get("pup_max_new_tokens", PUP_DEFAULT_MAX_NEW)),
                    )
                if safe_out:
                    img.save(safe_out, compress_level=FLUX3_PNG_COMPRESS_LEVEL)
                resp: dict[str, Any] = {"ok": True, "metrics": metrics}
                if req.get("return_png", True):
                    buf = io.BytesIO()
                    img.save(buf, format="PNG", compress_level=FLUX3_PNG_COMPRESS_LEVEL)
                    resp["png_b64"] = base64.b64encode(buf.getvalue()).decode("ascii")
                self._send_json(HTTP_OK, resp)
            except (ValueError, KeyError, TypeError, FileNotFoundError, UnidentifiedImageError) as exc:
                self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": str(exc)})
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                self._send_json(HTTP_INTERNAL_ERROR, {"ok": False, "error": str(exc)})

    srv = _Flux3HTTPServer((host, port), Handler)
    th = threading.Thread(target=srv.serve_forever, name="h3-flux3-http", daemon=True)
    th.start()
    print(
        f"[h3-flux3-http] co-resident background thread listening on http://{host}:{port} "
        f"(GET /health, /profiles; POST /generate, /upsample)",
        flush=True,
    )
    return srv, th
