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
MM_BLOCK_SMALL = 4
MM_SUBBLOCK_FP32 = (2, 2)
MM_SUBBLOCK_BF16 = (2, 4)
SDPA_TXT_Q_CHUNK = 64
SDPA_TXT_K_CHUNK = 128
SDPA_K_CHUNKS_BFP8 = (1024, 768, 512, 256)
SDPA_K_CHUNK_BF16_HI = 512
SDPA_K_CHUNK_BF16_LO = 256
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
PUP_TCAP_DEFAULT = 2560
PUP_TCAP_MARGIN = 4
PUP_SDPA_DEC_Q_CHUNK = 32
PUP_SDPA_DEC_K_CHUNK = 128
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
ULTRA_V2_HI_STEPS = frozenset((0, 1, 2, 3, 10, 11, 12, 13, 14, 15))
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
        edge_mm=("HiFi2", True),
        mid_mm=("LoFi", False),
        edge_sdpa=("HiFi2", False, False),
        mid_sdpa=("HiFi2", False, True),
        mid_range=(4, 24),
        img_mid_range=None,
        edge_xc_bfp8=False,
    ),
    "balanced": dict(
        edge_mm=("HiFi2", True),
        mid_mm=("LoFi", False),
        edge_sdpa=("HiFi2", False, False),
        mid_sdpa=("HiFi2", False, True),
        mid_range=(3, 25),
        img_mid_range=(1, 4),
        edge_xc_bfp8=False,
    ),
    "fast": dict(
        edge_mm=("HiFi2", False),
        mid_mm=("LoFi", False),
        edge_sdpa=("HiFi2", False, False),
        mid_sdpa=("LoFi", True, True),
        mid_range=(1, 27),
        img_mid_range=(1, 4),
        edge_xc_bfp8=True,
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


def build_rope_f3(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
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
    return torch.cat(cos_parts, dim=-1).contiguous(), torch.cat(sin_parts, dim=-1).contiguous()


def make_init_latents(h_tok: int, w_tok: int, seed: int) -> torch.Tensor:
    g = torch.Generator("cpu").manual_seed(int(seed))
    lat = torch.randn((1, FLUX3_IN_CHANNELS, h_tok, w_tok), generator=g, dtype=torch.float32).to(torch.bfloat16)
    return lat.flatten(2).transpose(1, 2).contiguous()


def shard_flux3_transformer_block(state: dict[str, torch.Tensor], prefix: str, tp: int = DEFAULT_TP) -> dict[str, Any]:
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
    wg: torch.Tensor, wu: torch.Tensor, wd: torch.Tensor, tp: int = DEFAULT_TP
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
        w_gu.append(interleave_swiglu_weight(g_c, u_c))
        w_down.append(wd[:, c * mc : (c + 1) * mc].T.contiguous())
    return {"w_gu": w_gu, "w_down": w_down}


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


def _put_rep(mesh, t: torch.Tensor, dtype, layout=None):
    if layout is None:
        layout = ttnn.TILE_LAYOUT
    t_h = t.float().contiguous() if dtype == ttnn.float32 else t.to(torch.bfloat16).contiguous()
    if int(mesh.shape[1]) == 1:
        return ttnn.from_torch(t_h, dtype=dtype, layout=layout, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    tt = ttnn.from_torch(
        t_h,
        dtype=ttnn.bfloat16 if dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b) else dtype,
        layout=layout,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    if dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b):
        tq = ttnn.typecast(tt, dtype)
        ttnn.deallocate(tt)
        return tq
    return tt


def _put_sharded(mesh, parts: list[torch.Tensor], dtype, layout=None):
    """Shard list of equal-shaped tensors along dim=0 across MeshShape(1, tp), preserving per-card rank/shape."""
    if layout is None:
        layout = ttnn.TILE_LAYOUT
    tp = int(mesh.shape[1])
    if tp == 1:
        return _put_rep(mesh, parts[0], dtype, layout=layout)
    cat = torch.cat(
        [p.float() if dtype == ttnn.float32 else p.to(torch.bfloat16) for p in parts],
        dim=0,
    ).contiguous()
    tt = ttnn.from_torch(
        cat,
        dtype=ttnn.bfloat16 if dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b) else dtype,
        layout=layout,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )
    if dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b):
        tq = ttnn.typecast(tt, dtype)
        ttnn.deallocate(tt)
        return tq
    return tt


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
    return ttnn.from_torch(cat, dtype=dtype, layout=layout, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))


_put_sharded_2d = _put_sharded


def _all_reduce_tp(t, tp: int, num_links: int = DEFAULT_CCL_LINKS):
    if tp <= 1:
        return t
    out = ttnn.all_reduce(t, cluster_axis=1, num_links=num_links)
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

    def close(self) -> None:
        for ly in self.layers:
            for t in ly.values():
                if t is not None and t.is_allocated():
                    ttnn.deallocate(t)
        self.layers.clear()

    def tokenize(self, prompt: str) -> tuple[torch.Tensor, int, int, torch.Tensor]:
        text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        ids = self.tok.encode(text, add_special_tokens=False).ids[:TE_MAX_SEQ]
        real_len = len(ids)
        pad_len = min(math.ceil(max(1, real_len) / TE_PAD_MULTIPLE) * TE_PAD_MULTIPLE, TE_MAX_SEQ)
        padded = ids + [self.pad_id] * (pad_len - real_len)
        pos = torch.arange(pad_len, dtype=torch.long)
        pos[real_len:] = 1
        return torch.tensor(padded, dtype=torch.long), real_len, pad_len, pos

    def encode_to_device(self, prompt: str):
        """Run 32L Qwen3-VL-4B TP=4 -> [1, L, 20480] BF16 replicated on all 4 cards (zero host roundtrip!)."""
        ids, real_len, seq_len, pos = self.tokenize(prompt)
        l_tile = align_up(seq_len, TILE_SIZE)
        x_host = self.embed_table[ids]
        if l_tile > seq_len:
            x_host = torch.cat((x_host, torch.zeros((l_tile - seq_len, TE_DIM), dtype=torch.bfloat16)), dim=0)
            pos = torch.cat((pos, torch.ones((l_tile - seq_len,), dtype=torch.long)), dim=0)

        cos_h, sin_h = _te_rope_cos_sin(pos)
        mask_h = _te_causal_pad_mask(real_len, l_tile)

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
                    n, ly["w_qkv"], config=self.mm_cfg, compute_kernel_config=self.kc_mm,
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
                    attn_flat, ly["w_o"], config=self.mm_cfg, compute_kernel_config=self.kc_mm,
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
                    n2, ly["w_gu"], config=self.mm_cfg, compute_kernel_config=self.kc_mm, fuse_swiglu=True,
                )
                ttnn.deallocate(n2)
                mlp = ttnn.experimental.minimal_matmul(
                    sw, ly["w_down"], config=self.mm_cfg, compute_kernel_config=self.kc_mm,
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

        tpf = torch.exp(
            -math.log(FLUX3_ROPE_THETA) * torch.arange(TIME_SIN_HALF_DIM, dtype=torch.float32) / float(TIME_SIN_HALF_DIM)
        ).reshape(1, 1, 1, TIME_SIN_HALF_DIM)
        self.time_proj_factor = _put_rep(mesh, tpf, ttnn.float32)

        t0 = time.perf_counter()
        tdir = os.path.join(model_dir, "transformer")
        idx = json.load(open(os.path.join(tdir, "diffusion_pytorch_model.safetensors.index.json"), encoding="utf-8"))
        state: dict[str, torch.Tensor] = {}
        for sh_name in sorted(set(idx["weight_map"].values())):
            state.update(load_file(os.path.join(tdir, sh_name)))

        self.time_l1_w = _put_rep(mesh, state.pop("timestep_embedder.linear_1.weight").T, ttnn.bfloat16)
        self.time_l2_w = _put_rep(mesh, state.pop("timestep_embedder.linear_2.weight").T, ttnn.bfloat16)
        self.guid_l1_w = _put_rep(mesh, state.pop("target_timestep_embedder.linear_1.weight").T, ttnn.bfloat16)
        self.guid_l2_w = _put_rep(mesh, state.pop("target_timestep_embedder.linear_2.weight").T, ttnn.bfloat16)
        self.x_emb_img_w = _put_rep(mesh, state.pop("x_embedders.image.weight").T, ttnn.bfloat16)
        self.x_emb_ref_w = _put_rep(mesh, state.pop("x_embedders.image_cond.weight").T, ttnn.bfloat16)
        self.ctx_emb_w = _put_rep(mesh, state.pop("context_embedder.weight").T, ttnn.bfloat16)
        self.proj_out_w = _put_rep(mesh, state.pop("proj_out.weight").T, ttnn.bfloat16)

        w_mi = torch.cat([state.pop(k) for k in MOD_SOURCES_IMG], dim=0).T.contiguous()
        b_mi = torch.cat([
            torch.full((FLUX3_DIM,), 1.0 if i in MOD_SCALE_IDX_IMG else 0.0, dtype=torch.bfloat16)
            for i in range(MOD_IMG_COUNT)
        ]).reshape(1, 1, MOD_IMG_COUNT * FLUX3_DIM)
        self.time_mod_img_w = _put_rep(mesh, w_mi, ttnn.bfloat16)
        self.time_mod_img_b = _put_rep(mesh, b_mi, ttnn.bfloat16)

        w_mz = torch.cat([state.pop(k) for k in MOD_SOURCES_ZERO], dim=0).T.contiguous()
        b_mz = torch.cat([
            torch.full((FLUX3_DIM,), 1.0 if i in MOD_SCALE_IDX_ZERO else 0.0, dtype=torch.bfloat16)
            for i in range(MOD_ZERO_COUNT)
        ]).reshape(1, 1, MOD_ZERO_COUNT * FLUX3_DIM)
        self.time_mod_zero_w = _put_rep(mesh, w_mz, ttnn.bfloat16)
        self.time_mod_zero_b = _put_rep(mesh, b_mz, ttnn.bfloat16)

        def _load_group(st_prefix: str, count: int) -> list[dict[str, Any]]:
            grp = []
            for i in range(count):
                sh = shard_flux3_transformer_block(state, f"{st_prefix}.{i}", tp=tp)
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

        self.tier_cfgs = {k: self._build_tier_cfg(k) for k in ("ultra_exact", "balanced", "fast")}
        self.active_slot: dict[str, Any] | None = None
        self.warmed_shapes: set[tuple] = set()
        self._host_sig_cache: dict[tuple, tuple[list, list, list]] = {}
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
        return {
            "edge": dict(
                kc_mm=mk_mm(e_fid, e_fp32), kc_sdpa=mk_sd(es_fid, es_xa), kc_sdpa_safe=kc_safe,
                fp32_mm=e_fp32, exp_approx=es_xa, q_bfp8=es_q8, x_c_bfp8=bool(ts["edge_xc_bfp8"]),
            ),
            "mid": dict(
                kc_mm=mk_mm(m_fid, m_fp32), kc_sdpa=mk_sd(ms_fid, ms_xa), kc_sdpa_safe=kc_safe,
                fp32_mm=m_fp32, exp_approx=ms_xa, q_bfp8=ms_q8, x_c_bfp8=True,
            ),
            "mid_range": ts["mid_range"],
            "img_mid_range": ts["img_mid_range"] or NO_MID_RANGE,
        }

    def clear_trace_cache(self) -> None:
        sl = self.active_slot
        if sl is None:
            return
        for tid in sl["tids"].values():
            try:
                ttnn.release_trace(self.mesh, tid)
            except Exception:
                pass
        for t in sl["owned"]:
            if t is not None and t.is_allocated():
                ttnn.deallocate(t)
        self.active_slot = None
        ttnn.synchronize_device(self.mesh)

    def close(self) -> None:
        self.clear_trace_cache()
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

    def _make_mm_cfg(self, seq_len: int, fp32_mm: bool):
        mb = MM_BLOCK_SMALL if seq_len <= M_SMALL_THRESHOLD else MM_BLOCK_LARGE
        sh, sw = MM_SUBBLOCK_FP32 if fp32_mm else MM_SUBBLOCK_BF16
        return ttnn.MinimalMatmulConfig(
            M_block_size=mb, K_block_size=MM_BLOCK_LARGE, N_block_size=MM_BLOCK_LARGE,
            subblock_h=sh, subblock_w=sw, compute_with_storage_grid_size=self.grid,
        )

    def _pick_sdpa_cfg(self, seq_len: int, q_bfp8: bool, exp_approx: bool):
        if seq_len <= TXT_SDPA_THRESHOLD:
            qc, kc = SDPA_TXT_Q_CHUNK, SDPA_TXT_K_CHUNK
        elif q_bfp8:
            qc = SDPA_Q_CHUNK_LARGE
            kc = next((c for c in SDPA_K_CHUNKS_BFP8 if seq_len % c == 0), SDPA_K_CHUNKS_BFP8[-1])
        else:
            qc = SDPA_Q_CHUNK_LARGE
            kc = SDPA_K_CHUNK_BF16_HI if (seq_len % SDPA_K_CHUNK_BF16_HI == 0) else SDPA_K_CHUNK_BF16_LO
        return ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(self.grid.x, self.grid.y),
            q_chunk_size=qc, k_chunk_size=kc, exp_approx_mode=exp_approx,
        )

    def _run_temb(self, t_fed, target_fed, zero):
        def embed_one(ts, l1_w, l2_w):
            emb = ttnn.multiply(ts, self.time_proj_factor)
            c = ttnn.cos(emb)
            s = ttnn.sin(emb)
            ttnn.deallocate(emb)
            proj_f32 = ttnn.concat([c, s], dim=-1)
            ttnn.deallocate(c)
            ttnn.deallocate(s)
            proj = ttnn.typecast(proj_f32, ttnn.bfloat16)
            ttnn.deallocate(proj_f32)
            h1 = ttnn.matmul(proj, l1_w, compute_kernel_config=self.kc_hifi4)
            ttnn.deallocate(proj)
            ttnn.silu(h1, output_tensor=h1)
            h2 = ttnn.matmul(h1, l2_w, compute_kernel_config=self.kc_hifi4)
            ttnn.deallocate(h1)
            return h2

        eg = embed_one(target_fed, self.guid_l1_w, self.guid_l2_w)
        et_img = embed_one(t_fed, self.time_l1_w, self.time_l2_w)
        e_img = ttnn.add(et_img, eg)
        ttnn.deallocate(et_img)
        ttnn.silu(e_img, output_tensor=e_img)
        e_img3 = ttnn.reshape(e_img, (1, 1, FLUX3_DIM))
        mod_img_raw = ttnn.matmul(e_img3, self.time_mod_img_w, compute_kernel_config=self.kc_hifi4)
        ttnn.deallocate(e_img)
        mod_img = ttnn.add(mod_img_raw, self.time_mod_img_b)
        ttnn.deallocate(mod_img_raw)

        et_zero = embed_one(zero, self.time_l1_w, self.time_l2_w)
        e_zero = ttnn.add(et_zero, eg)
        ttnn.deallocate(et_zero)
        ttnn.deallocate(eg)
        ttnn.silu(e_zero, output_tensor=e_zero)
        e_zero3 = ttnn.reshape(e_zero, (1, 1, FLUX3_DIM))
        mod_zero_raw = ttnn.matmul(e_zero3, self.time_mod_zero_w, compute_kernel_config=self.kc_hifi4)
        ttnn.deallocate(e_zero)
        mod_zero = ttnn.add(mod_zero_raw, self.time_mod_zero_b)
        ttnn.deallocate(mod_zero_raw)

        mi = [ttnn.slice(mod_img, [0, 0, i * FLUX3_DIM], [1, 1, (i + 1) * FLUX3_DIM]) for i in range(MOD_IMG_COUNT)]
        ttnn.deallocate(mod_img)
        mz = [ttnn.slice(mod_zero, [0, 0, i * FLUX3_DIM], [1, 1, (i + 1) * FLUX3_DIM]) for i in range(MOD_ZERO_COUNT)]
        ttnn.deallocate(mod_zero)
        return mi, mz

    def _run_block(
        self, blk, cfg, x, seq_len: int, n_img: int, n_ref: int,
        rope_cos, rope_sin, seg_tbl, mods_fallback, last: bool, pre_xc, next_norm_dt,
    ):
        norm_out_dt = ttnn.bfloat8_b if cfg["x_c_bfp8"] else ttnn.bfloat16
        use_bh_seg = (
            (seg_tbl is not None)
            and (seq_len >= BH_SEG_MIN_SEQ)
            and (n_img % TILE_SIZE == 0)
            and (n_ref % TILE_SIZE == 0)
        )
        if pre_xc is not None:
            x_c = pre_xc
        elif use_bh_seg:
            b_tbl, w_tbl, _g_tbl = seg_tbl
            x_c = self.f3k.layernorm_seg3(x, w_tbl, b_tbl, n_img, n_ref, norm_out_dt)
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

        mc = self._make_mm_cfg(seq_len, cfg["fp32_mm"])
        qf, kf, vf = ttnn.experimental.minimal_matmul_split(
            x_c, blk["to_qkv_w"], chunks=QKV_CHUNKS, dim=-1, config=mc,
            compute_kernel_config=cfg["kc_mm"], dtype=ttnn.bfloat16,
        )

        q_dt = ttnn.bfloat8_b if cfg["q_bfp8"] else ttnn.bfloat16
        q, k, v = self.bh.qkv_nrs_bfp8(
            qf, kf, vf, blk["norm_q_w32"], blk["norm_k_w32"],
            rope_cos, rope_sin, self.tmat_bf16, self.nh_local,
            out_dtype=q_dt, kv_dtype=ttnn.bfloat8_b,
        )
        ttnn.deallocate(qf)
        ttnn.deallocate(kf)
        ttnn.deallocate(vf)

        partial_q = (seq_len % SDPA_Q_CHUNK_LARGE != 0)
        use_safe = (seq_len < M_1K_THRESHOLD) or partial_q
        eff_kc_sdpa = cfg["kc_sdpa_safe"] if use_safe else cfg["kc_sdpa"]
        eff_xa = False if use_safe else cfg["exp_approx"]
        sdpa_pc = self._pick_sdpa_cfg(seq_len, cfg["q_bfp8"], eff_xa)
        x_a_4d = ttnn.transformer.scaled_dot_product_attention(
            q, k, v, is_causal=False, program_config=sdpa_pc,
            compute_kernel_config=eff_kc_sdpa, output_concat_heads=True,
        )
        ttnn.deallocate(q)
        ttnn.deallocate(k)
        ttnn.deallocate(v)
        x_a = ttnn.squeeze(x_a_4d, 0)

        mlp_seq = seq_len
        if last:
            x_c_s = ttnn.slice(x_c, [0, 0, 0], [1, n_img, FLUX3_DIM])
            x_a_s = ttnn.slice(x_a, [0, 0, 0], [1, n_img, FLUX3_DIM // self.tp])
            x_s = ttnn.slice(x, [0, 0, 0], [1, n_img, FLUX3_DIM])
            ttnn.deallocate(x_c)
            ttnn.deallocate(x_a)
            ttnn.deallocate(x)
            x_c, x_a, x = x_c_s, x_a_s, x_s
            mlp_seq = n_img

        mlp_dt = ttnn.bfloat8_b if cfg["q_bfp8"] else ttnn.bfloat16
        mc_m = self._make_mm_cfg(mlp_seq, cfg["fp32_mm"])
        mlp = ttnn.experimental.minimal_matmul(
            x_c, blk["proj_mlp_w"], config=mc_m, compute_kernel_config=cfg["kc_mm"],
            dtype=mlp_dt, fuse_swiglu=True,
        )
        ttnn.deallocate(x_c)

        p_loc = ttnn.experimental.minimal_matmul(
            [x_a, mlp], blk["proj_out_w"], config=mc_m,
            compute_kernel_config=cfg["kc_mm"], dtype=ttnn.bfloat16,
        )
        ttnn.deallocate(x_a)
        ttnn.deallocate(mlp)
        p = _all_reduce_tp(p_loc, self.tp, self.num_links)

        next_xc = None
        if use_bh_seg and (next_norm_dt is not None) and (not last):
            b_tbl, w_tbl, g_tbl = seg_tbl
            out, next_xc = self.f3k.addcmul_layernorm_seg3_v2(
                x, p, g_tbl, w_tbl, b_tbl, n_img, n_ref, next_norm_dt
            )
        elif use_bh_seg:
            _b_tbl, _w_tbl, g_tbl = seg_tbl
            out = self.f3k.addcmul_seg3(x, p, g_tbl, n_img, 0 if last else n_ref)
        else:
            gate = mods_fallback[2]
            if last and int(gate.shape[1]) > 1:
                gs = ttnn.slice(gate, [0, 0, 0], [1, n_img, FLUX3_DIM])
                out = ttnn.addcmul(x, p, gs)
                ttnn.deallocate(gs)
            else:
                out = ttnn.addcmul(x, p, gate)
        ttnn.deallocate(x)
        ttnn.deallocate(p)
        return out, next_xc

    def _forward_hoisted(self, sl: dict[str, Any], tc: dict[str, Any], n_img: int, n_ref: int, seq_l: int):
        has_ref = n_ref > 0
        seq_s = n_img + n_ref + seq_l
        mi, mz = self._run_temb(sl["dev_tfed"], sl["dev_tgt"], sl["dev_zero"])
        try:
            x = ttnn.matmul(sl["dev_lat"], self.x_emb_img_w, compute_kernel_config=self.kc_hifi2_acc)
            m_img = (mi[0], mi[1], mi[2])
            use_bh_img = (n_img >= BH_SEG_MIN_SEQ) and (n_img % TILE_SIZE == 0)
            img_seg1 = self.f3k.build_seg1_tables(m_img) if use_bh_img else None
            img_lo, img_hi = tc["img_mid_range"]
            pre_xc = None
            for i, blk in enumerate(self.img_blocks):
                bcfg = tc["mid"] if (img_lo <= i < img_hi) else tc["edge"]
                nxt_dt = None
                if use_bh_img and (i + 1 < len(self.img_blocks)):
                    nc = tc["mid"] if (img_lo <= (i + 1) < img_hi) else tc["edge"]
                    nxt_dt = ttnn.bfloat8_b if nc["x_c_bfp8"] else ttnn.bfloat16
                x, pre_xc = self._run_block(
                    blk, bcfg, x, n_img, n_img, 0, sl["rope_img_c"], sl["rope_img_s"],
                    img_seg1, m_img, False, pre_xc, nxt_dt,
                )
            if img_seg1 is not None:
                for t_ in img_seg1:
                    ttnn.deallocate(t_)

            t = ttnn.clone(sl["dev_prompt_emb"])
            m_txt = (mz[0], mz[1], mz[2])
            for blk in self.txt_blocks:
                t, _ = self._run_block(
                    blk, tc["edge"], t, seq_l, seq_l, 0, sl["rope_txt_c"], sl["rope_txt_s"],
                    None, m_txt, False, None, None,
                )

            parts = [x]
            if has_ref:
                r = ttnn.clone(sl["dev_ref_emb"])
                m_ref = tuple(mz[MOD_REF_START_IDX : MOD_REF_START_IDX + MOD_SEG_STRIDE])
                use_bh_ref = (n_ref >= BH_SEG_MIN_SEQ) and (n_ref % TILE_SIZE == 0)
                ref_seg1 = self.f3k.build_seg1_tables(m_ref) if use_bh_ref else None
                r_pre = None
                for i, blk in enumerate(self.ref_blocks):
                    nxt_dt = None
                    if use_bh_ref and (i + 1 < len(self.ref_blocks)):
                        nxt_dt = ttnn.bfloat8_b if tc["edge"]["x_c_bfp8"] else ttnn.bfloat16
                    r, r_pre = self._run_block(
                        blk, tc["edge"], r, n_ref, n_ref, 0, sl["rope_ref_c"], sl["rope_ref_s"],
                        ref_seg1, m_ref, False, r_pre, nxt_dt,
                    )
                if ref_seg1 is not None:
                    for t_ in ref_seg1:
                        ttnn.deallocate(t_)
                parts.append(r)
            parts.append(t)

            seq = ttnn.concat(parts, dim=1)
            for pt in parts:
                ttnn.deallocate(pt)

            j_img = tuple(mi[MOD_JIMG_START_IDX : MOD_JIMG_START_IDX + MOD_SEG_STRIDE])
            j_txt = tuple(mz[MOD_JTXT_START_IDX : MOD_JTXT_START_IDX + MOD_SEG_STRIDE])
            j_ref = tuple(mz[MOD_JREF_START_IDX : MOD_JREF_START_IDX + MOD_SEG_STRIDE])
            use_bh_joint = (seq_s >= BH_SEG_MIN_SEQ) and (n_img % TILE_SIZE == 0) and (n_ref % TILE_SIZE == 0)
            seg3_tbl = None
            tok_fb = None
            if use_bh_joint:
                seg3_tbl = self.f3k.build_seg3_tables(j_img, j_ref if has_ref else None, j_txt)
            else:
                r_img = ttnn.concat(list(j_img), dim=-1)
                r_txt = ttnn.concat(list(j_txt), dim=-1)
                r_ref = ttnn.concat(list(j_ref), dim=-1) if has_ref else ttnn.zeros_like(r_img)
                mods3 = ttnn.concat([r_img, r_ref, r_txt], dim=1)
                ttnn.deallocate(r_img)
                ttnn.deallocate(r_ref)
                ttnn.deallocate(r_txt)
                mods_pad = ttnn.pad(mods3, [(0, 0), (0, ONEHOT_K - SEG3_ROWS), (0, 0)], value=0.0)
                ttnn.deallocate(mods3)
                tok = ttnn.matmul(sl["onehot"], mods_pad, compute_kernel_config=self.kc_hifi4)
                ttnn.deallocate(mods_pad)
                tok_fb = (
                    ttnn.slice(tok, [0, 0, 0], [1, seq_s, FLUX3_DIM]),
                    ttnn.slice(tok, [0, 0, FLUX3_DIM], [1, seq_s, 2 * FLUX3_DIM]),
                    ttnn.slice(tok, [0, 0, 2 * FLUX3_DIM], [1, seq_s, SEG3_ROWS * FLUX3_DIM]),
                )
                ttnn.deallocate(tok)

            j_lo, j_hi = tc["mid_range"]
            j_pre = None
            for i, blk in enumerate(self.joint_blocks):
                is_last = (i + 1 == len(self.joint_blocks))
                bcfg = tc["mid"] if (j_lo <= i < j_hi) else tc["edge"]
                nxt_dt = None
                if use_bh_joint and not is_last:
                    nc = tc["mid"] if (j_lo <= (i + 1) < j_hi) else tc["edge"]
                    nxt_dt = ttnn.bfloat8_b if nc["x_c_bfp8"] else ttnn.bfloat16
                seq, j_pre = self._run_block(
                    blk, bcfg, seq, seq_s, n_img, n_ref, sl["rope_jnt_c"], sl["rope_jnt_s"],
                    seg3_tbl, tok_fb, is_last, j_pre, nxt_dt,
                )
            if seg3_tbl is not None:
                for t_ in seg3_tbl:
                    ttnn.deallocate(t_)
            if tok_fb is not None:
                for t_ in tok_fb:
                    ttnn.deallocate(t_)

            ln_out = ttnn.layer_norm(seq, epsilon=FLUX3_LN_EPS, compute_kernel_config=self.kc_ln)
            ttnn.deallocate(seq)
            sc_out = ttnn.multiply(ln_out, mi[MOD_FINAL_SCALE_IDX])
            ttnn.deallocate(ln_out)
            ad_out = ttnn.add(sc_out, mi[MOD_FINAL_SHIFT_IDX])
            ttnn.deallocate(sc_out)
            noise = ttnn.matmul(ad_out, self.proj_out_w, compute_kernel_config=self.kc_hifi2_acc)
            ttnn.deallocate(ad_out)
            return noise
        finally:
            for t_ in mi:
                if t_.is_allocated():
                    ttnn.deallocate(t_)
            for t_ in mz:
                if t_.is_allocated():
                    ttnn.deallocate(t_)

    def _get_host_schedule(self, sig: list[float]):
        key = tuple(sig)
        cached = self._host_sig_cache.get(key)
        if cached is not None:
            return cached
        n_steps = len(sig) - 1
        mm = ttnn.ReplicateTensorToMesh(self.mesh)
        def mk_sc(v: float):
            return ttnn.from_torch(
                torch.tensor([[v]], dtype=torch.float32), dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT, mesh_mapper=mm,
            )
        h_tfed = [mk_sc(fed_timestep(sig[k])) for k in range(n_steps)]
        h_tgt = [mk_sc(fed_timestep(sig[k + 1])) for k in range(n_steps)]
        h_dt = [mk_sc(sig[k + 1] - sig[k]) for k in range(n_steps)]
        cached = (h_tfed, h_tgt, h_dt)
        self._host_sig_cache[key] = cached
        return cached

    def _build_slot(self, skey, h_tok, w_tok, n_ref, seq_l, ref_grids, new_prompt_emb, new_ref_emb, init_lat):
        n_img = h_tok * w_tok
        has_ref = n_ref > 0
        seq_s = n_img + n_ref + seq_l
        owned: list = []
        tids: dict[str, Any] = {}
        try:
            img_ids = make_img_ids(h_tok, w_tok)
            txt_ids = make_txt_ids(seq_l)
            ref_ids = make_ref_ids(ref_grids) if has_ref else None
            jnt_ids = torch.cat([img_ids, ref_ids, txt_ids], dim=0) if has_ref else torch.cat([img_ids, txt_ids], dim=0)

            def put_rope(ids):
                c, s = build_rope_f3(ids)
                dc = _put_rep(self.mesh, c.unsqueeze(0).unsqueeze(0), ttnn.float32)
                ds = _put_rep(self.mesh, s.unsqueeze(0).unsqueeze(0), ttnn.float32)
                owned.extend([dc, ds])
                return dc, ds

            ric, ris = put_rope(img_ids)
            rtc, rts = put_rope(txt_ids)
            rrc, rrs = put_rope(ref_ids) if has_ref else (None, None)
            rjc, rjs = put_rope(jnt_ids)

            onehot = None
            if (n_img % TILE_SIZE != 0) or (n_ref % TILE_SIZE != 0) or (seq_s < BH_SEG_MIN_SEQ):
                oh = torch.zeros((1, seq_s, ONEHOT_K), dtype=torch.bfloat16)
                oh[0, :n_img, 0] = 1.0
                if has_ref:
                    oh[0, n_img : n_img + n_ref, 1] = 1.0
                oh[0, n_img + n_ref :, 2] = 1.0
                onehot = _put_rep(self.mesh, oh, ttnn.bfloat16)
                owned.append(onehot)

            dev_prompt_emb = ttnn.clone(new_prompt_emb)
            dev_ref_emb = ttnn.clone(new_ref_emb) if has_ref else None
            dev_lat = _put_rep(self.mesh, init_lat, ttnn.bfloat16)
            dev_zero = _put_rep(self.mesh, torch.tensor([[0.0]], dtype=torch.float32), ttnn.float32)
            dev_tfed = _put_rep(self.mesh, torch.tensor([[INIT_TFED_VAL]], dtype=torch.float32), ttnn.float32)
            dev_tgt = _put_rep(self.mesh, torch.tensor([[INIT_TGT_VAL]], dtype=torch.float32), ttnn.float32)
            dev_dt = _put_rep(self.mesh, torch.tensor([[INIT_DT_VAL]], dtype=torch.float32), ttnn.float32)
            owned.extend([dev_prompt_emb, dev_ref_emb, dev_lat, dev_zero, dev_tfed, dev_tgt, dev_dt])

            sl = {
                "key": skey, "tids": tids, "owned": owned,
                "dev_prompt_emb": dev_prompt_emb, "dev_ref_emb": dev_ref_emb, "dev_lat": dev_lat,
                "dev_zero": dev_zero, "dev_tfed": dev_tfed, "dev_tgt": dev_tgt, "dev_dt": dev_dt,
                "onehot": onehot,
                "rope_img_c": ric, "rope_img_s": ris, "rope_txt_c": rtc, "rope_txt_s": rts,
                "rope_ref_c": rrc, "rope_ref_s": rrs, "rope_jnt_c": rjc, "rope_jnt_s": rjs,
                "traced": False,
            }

            def step_fn(tkey: str):
                noise = self._forward_hoisted(sl, self.tier_cfgs[tkey], n_img, n_ref, seq_l)
                lat_f32 = ttnn.typecast(dev_lat, ttnn.float32)
                dn = ttnn.multiply(noise, dev_dt)
                ttnn.deallocate(noise)
                s_f32 = ttnn.add(lat_f32, dn)
                ttnn.deallocate(lat_f32)
                ttnn.deallocate(dn)
                upd = ttnn.typecast(s_f32, ttnn.bfloat16)
                ttnn.deallocate(s_f32)
                ttnn.copy(upd, dev_lat)
                ttnn.deallocate(upd)

            tier_family = skey[SLOT_TIER_FAMILY_IDX]
            tiers = ("balanced",) if tier_family == "balanced" else ("ultra_exact", "fast")
            for tkey in tiers:
                wkey = (h_tok, w_tok, n_ref, seq_l, tkey)
                if wkey not in self.warmed_shapes:
                    step_fn(tkey)
                    ttnn.synchronize_device(self.mesh)
                    self.warmed_shapes.add(wkey)

            if self.use_trace:
                try:
                    for tkey in tiers:
                        tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
                        try:
                            step_fn(tkey)
                        finally:
                            ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
                        ttnn.synchronize_device(self.mesh)
                        tids[tkey] = tid
                    sl["traced"] = True
                except Exception as exc:
                    for tid in tids.values():
                        try:
                            ttnn.release_trace(self.mesh, tid)
                        except Exception:
                            pass
                    tids.clear()
                    sl["traced"] = False
                    print(f"[h3-flux3-tp4] trace capture unavailable ({exc}); running eager cleanly", flush=True)
            return sl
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
        seq_s = n_img + n_ref + seq_l
        if seq_s > FLUX3_S_MAX:
            raise ValueError(f"FLUX 3 sequence S={seq_s} exceeds S_MAX={FLUX3_S_MAX}")

        tier_family = "balanced" if kmode == "balanced" else "std"
        skey = (h_tok, w_tok, n_ref, seq_l, tier_family, tuple(ref_grids))
        t_setup0 = time.perf_counter()
        trace_hit = self.active_slot is not None and self.active_slot["key"] == skey
        if not trace_hit:
            self.clear_trace_cache()

        new_prompt_emb = ttnn.matmul(pe_dev, self.ctx_emb_w, compute_kernel_config=self.kc_hifi2_acc)
        new_ref_emb = None
        if has_ref:
            dev_ref = _put_rep(self.mesh, ref_toks, ttnn.bfloat16)
            try:
                new_ref_emb = ttnn.matmul(dev_ref, self.x_emb_ref_w, compute_kernel_config=self.kc_hifi2_acc)
            finally:
                if dev_ref.is_allocated():
                    ttnn.deallocate(dev_ref)

        try:
            if not trace_hit:
                self.active_slot = self._build_slot(
                    skey, h_tok, w_tok, n_ref, seq_l, ref_grids, new_prompt_emb, new_ref_emb, init_lat
                )
            else:
                ttnn.copy(new_prompt_emb, self.active_slot["dev_prompt_emb"])
                if has_ref:
                    ttnn.copy(new_ref_emb, self.active_slot["dev_ref_emb"])
        finally:
            if new_prompt_emb.is_allocated():
                ttnn.deallocate(new_prompt_emb)
            if new_ref_emb is not None and new_ref_emb.is_allocated():
                ttnn.deallocate(new_ref_emb)

        sl = self.active_slot
        h_init = ttnn.from_torch(
            init_lat.to(torch.bfloat16).contiguous(),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        ttnn.copy_host_to_device_tensor(h_init, sl["dev_lat"])
        ttnn.synchronize_device(self.mesh)
        setup_s = time.perf_counter() - t_setup0

        sig = flux3_sigmas(n_steps, n_img)
        h_tfed, h_tgt, h_dt = self._get_host_schedule(sig)
        step_tiers = build_step_tier_map(kmode, n_steps)

        t_den0 = time.perf_counter()
        dev_tfed, dev_tgt, dev_dt = sl["dev_tfed"], sl["dev_tgt"], sl["dev_dt"]
        if sl["traced"]:
            tids = sl["tids"]
            for k in range(n_steps):
                ttnn.copy_host_to_device_tensor(h_tfed[k], dev_tfed)
                ttnn.copy_host_to_device_tensor(h_tgt[k], dev_tgt)
                ttnn.copy_host_to_device_tensor(h_dt[k], dev_dt)
                ttnn.execute_trace(self.mesh, tids[step_tiers[k]], cq_id=0, blocking=False)
        else:
            dev_lat = sl["dev_lat"]
            for k in range(n_steps):
                ttnn.copy_host_to_device_tensor(h_tfed[k], dev_tfed)
                ttnn.copy_host_to_device_tensor(h_tgt[k], dev_tgt)
                ttnn.copy_host_to_device_tensor(h_dt[k], dev_dt)
                noise = self._forward_hoisted(sl, self.tier_cfgs[step_tiers[k]], n_img, n_ref, seq_l)
                lat_f32 = ttnn.typecast(dev_lat, ttnn.float32)
                dn = ttnn.multiply(noise, dev_dt)
                ttnn.deallocate(noise)
                s_f32 = ttnn.add(lat_f32, dn)
                ttnn.deallocate(lat_f32)
                ttnn.deallocate(dn)
                upd = ttnn.typecast(s_f32, ttnn.bfloat16)
                ttnn.deallocate(s_f32)
                ttnn.copy(upd, dev_lat)
                ttnn.deallocate(upd)
        ttnn.synchronize_device(self.mesh)
        den_s = time.perf_counter() - t_den0

        final_lat = ttnn.clone(sl["dev_lat"])
        metrics = {
            "n_steps": n_steps,
            "n_evals": n_steps,
            "denoise_s": round(den_s, ROUND_S_DIGITS),
            "s_per_eval": round(den_s / max(1, n_steps), ROUND_ENC_DIGITS),
            "setup_s": round(setup_s, ROUND_S_DIGITS),
            "trace_hit": trace_hit and sl["traced"],
            "traced": sl["traced"],
            "n_ref": n_ref,
            "L": seq_l,
        }
        return final_lat, metrics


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
        self.vocab_local = PUP_VOCAB // tp

        self.kc_h2 = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=True,
        )
        self.kc_lofi = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=True,
        )
        self.kc_sdpa = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
            fp32_dest_acc_en=True,
        )
        self.kc_norm = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
            fp32_dest_acc_en=True,
        )
        self.mm_cfg_dec = ttnn.MinimalMatmulConfig(
            M_block_size=1, K_block_size=MM_BLOCK_LARGE, N_block_size=MM_BLOCK_LARGE,
            subblock_h=1, subblock_w=MM_SUBBLOCK_BF16[1],
            compute_with_storage_grid_size=self.grid,
        )
        self.mm_cfg_pre = ttnn.MinimalMatmulConfig(
            M_block_size=MM_BLOCK_LARGE, K_block_size=MM_BLOCK_LARGE, N_block_size=MM_BLOCK_LARGE,
            subblock_h=MM_SUBBLOCK_FP32[0], subblock_w=MM_SUBBLOCK_FP32[1],
            compute_with_storage_grid_size=self.grid,
        )

        t0 = time.perf_counter()
        self.tok = Tokenizer.from_file(os.path.join(pup_dir, "tokenizer.json"))
        with open(os.path.join(pup_dir, "system_prompts.json"), "r", encoding="utf-8") as f:
            self.sys_prompts = json.load(f)

        ckpt = os.path.join(pup_dir, "model.safetensors")
        st = MmapSafetensors(ckpt)
        try:
            self.embed_table = st.get("model.language_model.embed_tokens.weight").to(torch.bfloat16)
            self.final_norm = _put_rep(
                mesh, (1.0 + st.get("model.language_model.norm.weight").float()).reshape(1, 1, 1, PUP_DIM), ttnn.bfloat16
            )
            lm_h_full = st.get("lm_head.weight")
            lm_parts = [
                lm_h_full[c * self.vocab_local : (c + 1) * self.vocab_local].T.contiguous() for c in range(tp)
            ]
            del lm_h_full
            self.lm_head = _put_sharded_2d(mesh, lm_parts, ttnn.bfloat8_b)
            del lm_parts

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
                )
                ly: dict[str, Any] = {
                    "is_attn": is_attn,
                    "is_bfp4": is_bfp4,
                    "in_norm": _put_rep(mesh, (1.0 + st.get(p + "input_layernorm.weight").float()).reshape(1, 1, 1, PUP_DIM), ttnn.bfloat16),
                    "post_norm": _put_rep(mesh, (1.0 + st.get(p + "post_attention_layernorm.weight").float()).reshape(1, 1, 1, PUP_DIM), ttnn.bfloat16),
                    "mlp_gu": _put_sharded_2d(mesh, sh_m["w_gu"], mlp_dt),
                    "mlp_down": _put_sharded_2d(mesh, sh_m["w_down"], mlp_dt),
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
                    in_all_parts, out_parts, convw_parts, params_parts = [], [], [], []
                    for c in range(tp):
                        wq_c = w_qkv[c * kd_c : (c + 1) * kd_c]
                        wk_c = w_qkv[PUP_K_BASE_OFF + c * kd_c : PUP_K_BASE_OFF + (c + 1) * kd_c]
                        wv_c = w_qkv[PUP_V_BASE_OFF + c * vd_c : PUP_V_BASE_OFF + (c + 1) * vd_c]
                        wz_c = w_z[c * vd_c : (c + 1) * vd_c]
                        wb_pad = torch.zeros((TILE_SIZE, PUP_DIM), dtype=w_b.dtype)
                        wb_pad[: self.nv_local] = w_b[c * self.nv_local : (c + 1) * self.nv_local]
                        wa_pad = torch.zeros((TILE_SIZE, PUP_DIM), dtype=w_a.dtype)
                        wa_pad[: self.nv_local] = w_a[c * self.nv_local : (c + 1) * self.nv_local]
                        in_all_parts.append(torch.cat((wq_c, wk_c, wv_c, wz_c, wb_pad, wa_pad), dim=0).T.contiguous())
                        out_parts.append(w_out[:, c * vd_c : (c + 1) * vd_c].T.contiguous())

                        cw_c = torch.zeros((self.nv_local, PUP_CONV_K * PUP_GDN_QKV_CH), dtype=torch.float32)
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
                        params_parts.append(gp_c)

                    ly.update({
                        "in_all": _put_sharded_2d(mesh, in_all_parts, ttnn.bfloat8_b),
                        "out": _put_sharded_2d(mesh, out_parts, ttnn.bfloat8_b),
                        "conv_w": _put_sharded(mesh, convw_parts, ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT),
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
                        "qkv": _put_sharded_2d(mesh, qkv_parts, ttnn.bfloat8_b),
                        "o": _put_sharded_2d(mesh, o_parts, ttnn.bfloat8_b),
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

        self.in_h = _put_rep(mesh, torch.zeros((1, 1, TILE_SIZE, PUP_DIM), dtype=torch.bfloat16), ttnn.bfloat16)
        self.in_cos = _put_rep(mesh, torch.zeros((1, 1, 1, PUP_ROPE_DIM), dtype=torch.bfloat16), ttnn.bfloat16)
        self.in_sin = _put_rep(mesh, torch.zeros((1, 1, 1, PUP_ROPE_DIM), dtype=torch.bfloat16), ttnn.bfloat16)
        self.in_cur_pos = ttnn.from_torch(
            torch.tensor([0], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self.gdn_out_buf = _put_rep(
            mesh, torch.zeros((1, 1, TILE_SIZE, self.nv_local * PUP_VD), dtype=torch.bfloat16), ttnn.bfloat16
        )
        self.decode_tid = None
        self.decode_out_id = None
        self.decode_warmed = False
        self.load_s = round(time.perf_counter() - t0, 2)

    def release_trace(self) -> None:
        if self.decode_tid is not None:
            try:
                ttnn.release_trace(self.mesh, self.decode_tid)
            except Exception:
                pass
            self.decode_tid = None
            self.decode_out_id = None

    def close(self) -> None:
        self.release_trace()
        for attr in ("final_norm", "lm_head", "vit_jrot", "in_h", "in_cos", "in_sin", "in_cur_pos", "gdn_out_buf"):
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

    def _apply_partial_rope(self, x, cos, sin):
        d0, d1, d2 = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        xr = ttnn.slice(x, [0, 0, 0, 0], [d0, d1, d2, PUP_ROPE_DIM])
        x_pass = ttnn.slice(x, [0, 0, 0, PUP_ROPE_DIM], [d0, d1, d2, PUP_HD])
        half = PUP_ROPE_DIM // 2
        x1 = ttnn.slice(xr, [0, 0, 0, 0], [d0, d1, d2, half])
        x2 = ttnn.slice(xr, [0, 0, 0, half], [d0, d1, d2, PUP_ROPE_DIM])
        nx2 = ttnn.neg(x2)
        ttnn.deallocate(x2)
        rot = ttnn.concat([nx2, x1], dim=-1)
        ttnn.deallocate(nx2)
        ttnn.deallocate(x1)
        a = ttnn.multiply(xr, cos)
        b = ttnn.multiply(rot, sin)
        ttnn.deallocate(xr)
        ttnn.deallocate(rot)
        x_rot = ttnn.add(a, b)
        ttnn.deallocate(a)
        ttnn.deallocate(b)
        out = ttnn.concat([x_rot, x_pass], dim=-1)
        ttnn.deallocate(x_rot)
        ttnn.deallocate(x_pass)
        return out

    def encode_vit_image(self, im: Image.Image, max_area: int = REF_DEFAULT_AREA) -> tuple[np.ndarray, int, int]:
        im = im.convert("RGB")
        w, h = im.size
        area = max(1, w * h)
        scale = math.sqrt(min(area, max_area) / float(area))
        rw = max(PUP_VIT_MIN_SIDE, int(round(w * scale / PUP_VIT_FACTOR)) * PUP_VIT_FACTOR)
        rh = max(PUP_VIT_MIN_SIDE, int(round(h * scale / PUP_VIT_FACTOR)) * PUP_VIT_FACTOR)
        im_r = im.resize((rw, rh), Image.Resampling.BICUBIC)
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

        x = _put_rep(self.mesh, x_h.reshape(1, 1, n_pad, PUP_VIT_DIM), ttnn.bfloat16)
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
                proj_m = ttnn.matmul(ao, b["proj_w"], compute_kernel_config=self.kc_h2)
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
            sh0 = ttnn.get_device_tensors(mn)[0] if self.tp > 1 else mn
            mn_h = ttnn.to_torch(sh0).reshape(-1, PUP_VIT_DIM)[:n_tok].reshape(1, 1, mh * mw, PUP_VIT_MERGE_CH)
            ttnn.deallocate(mn)
            m_pad = align_up(mh * mw, TILE_SIZE)
            if m_pad > mh * mw:
                mn_h = torch.cat((mn_h, torch.zeros((1, 1, m_pad - mh * mw, PUP_VIT_MERGE_CH), dtype=mn_h.dtype)), dim=2)
            md = _put_rep(self.mesh, mn_h, ttnn.bfloat16)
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
            vis_np = ttnn.to_torch(sh_m).reshape(-1, PUP_DIM)[: mh * mw].float().numpy()
            ttnn.deallocate(m2)
            return vis_np, mh, mw
        finally:
            for t_ in (x, cos_d, sin_d):
                if t_ is not None and t_.is_allocated():
                    ttnn.deallocate(t_)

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
        decay_all = torch.exp(-exp_alog[None, :] * F.softplus(a_h + dt_b[None, :]))
        beta_all = torch.sigmoid(b_h)

        s_mat = torch.zeros((PUP_NV, PUP_KD, PUP_VD), dtype=torch.float32)
        o_all = torch.empty((seq_t, PUP_NV, PUP_VD), dtype=torch.float32)
        for t in range(seq_t):
            s_mat.mul_(decay_all[t, :, None, None])
            kt = k_n[t]
            qt = q_n[t]
            kv = torch.bmm(kt.unsqueeze(1), s_mat).squeeze(1)
            delta = (v_a[t] - kv) * beta_all[t, :, None]
            s_mat.add_(torch.bmm(kt.unsqueeze(2), delta.unsqueeze(1)))
            o_all[t] = torch.bmm(qt.unsqueeze(1), s_mat).squeeze(1)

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
        tp_pad = align_up(seq_t, TILE_SIZE)
        xp = np.zeros((tp_pad, PUP_DIM), dtype=np.float32)
        xp[:seq_t] = x_pre
        h = _put_rep(self.mesh, torch.from_numpy(xp).reshape(1, 1, tp_pad, PUP_DIM), ttnn.bfloat16)

        cos_arr = np.zeros((tp_pad, PUP_ROPE_DIM), dtype=np.float32)
        sin_arr = np.zeros((tp_pad, PUP_ROPE_DIM), dtype=np.float32)
        for t in range(seq_t):
            c1, s1 = pup_rope_1tok((int(pos3_pre[0, t]), int(pos3_pre[1, t]), int(pos3_pre[2, t])))
            cos_arr[t], sin_arr[t] = c1, s1
        cos_d = _put_rep(self.mesh, torch.from_numpy(cos_arr).reshape(1, 1, tp_pad, PUP_ROPE_DIM), ttnn.bfloat16)
        sin_d = _put_rep(self.mesh, torch.from_numpy(sin_arr).reshape(1, 1, tp_pad, PUP_ROPE_DIM), ttnn.bfloat16)
        mask_h = _te_causal_pad_mask(seq_t, tp_pad)
        mask_d = _put_rep(self.mesh, mask_h, ttnn.bfloat16)

        try:
            for i, ly in enumerate(self.layers):
                n = ttnn.rms_norm(h, epsilon=PUP_EPS, weight=ly["in_norm"], compute_kernel_config=self.kc_norm)
                if not ly["is_attn"]:
                    all_dev = ttnn.experimental.minimal_matmul(
                        n, ly["in_all"], config=self.mm_cfg_pre, compute_kernel_config=self.kc_h2,
                    )
                    ttnn.deallocate(n)
                    dev_ts = ttnn.get_device_tensors(all_dev) if self.tp > 1 else [all_dev]
                    shards_h = [ttnn.to_torch(dt) for dt in dev_ts]
                    ttnn.deallocate(all_dev)

                    o_gated, s_mat, hist_final = self._gdn_prefill_cpu_exact(shards_h, ly, seq_t)
                    s_parts = [s_mat[c * self.nv_local : (c + 1) * self.nv_local].unsqueeze(0) for c in range(self.tp)]
                    h_parts = [hist_final[c * self.nv_local : (c + 1) * self.nv_local] for c in range(self.tp)]
                    s_host = _host_sharded(self.mesh, s_parts, ttnn.float32, layout=ttnn.TILE_LAYOUT)
                    h_host = _host_sharded(self.mesh, h_parts, ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
                    ttnn.copy_host_to_device_tensor(s_host, ly["S"])
                    ttnn.copy_host_to_device_tensor(h_host, ly["conv_hist"])

                    o_pad = torch.zeros((tp_pad, PUP_NV, PUP_VD), dtype=torch.bfloat16)
                    o_pad[:seq_t] = o_gated.to(torch.bfloat16)
                    o_parts = [
                        o_pad[:, c * self.nv_local : (c + 1) * self.nv_local, :].reshape(1, 1, tp_pad, self.nv_local * PUP_VD)
                        for c in range(self.tp)
                    ]
                    o_dev = _put_sharded(self.mesh, o_parts, ttnn.bfloat16)
                    dh_loc = ttnn.experimental.minimal_matmul(
                        o_dev, ly["out"], config=self.mm_cfg_pre, compute_kernel_config=self.kc_h2,
                    )
                    ttnn.deallocate(o_dev)
                    dh = _all_reduce_tp(dh_loc, self.tp, self.num_links)
                else:
                    qkv = ttnn.experimental.minimal_matmul(
                        n, ly["qkv"], config=self.mm_cfg_pre, compute_kernel_config=self.kc_h2,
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
                        q_rot, k_rot, v_b, attn_mask=mask_d, is_causal=False, scale=PUP_HD ** -0.5,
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
                        gated, ly["o"], config=self.mm_cfg_pre, compute_kernel_config=self.kc_h2,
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
                        n2, ly["mlp_gu"], config=self.mm_cfg_pre, compute_kernel_config=kc_m, fuse_swiglu=True,
                    )
                    ttnn.deallocate(n2)
                    mlp_loc = ttnn.experimental.minimal_matmul(
                        sw, ly["mlp_down"], config=self.mm_cfg_pre, compute_kernel_config=kc_m,
                    )
                    ttnn.deallocate(sw)
                    mlp = _all_reduce_tp(mlp_loc, self.tp, self.num_links)
                    h_nxt = ttnn.add(h, mlp)
                    ttnn.deallocate(h)
                    ttnn.deallocate(mlp)
                    h = h_nxt
            ttnn.synchronize_device(self.mesh)
        finally:
            for t_ in (h, cos_d, sin_d, mask_d):
                if t_ is not None and t_.is_allocated():
                    ttnn.deallocate(t_)

    def _decode_step_graph(self):
        kv_sh_mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(
                ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))}),
                (TILE_SIZE, PUP_HD),
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
        )
        sdpa_dec_pc = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(self.grid.x, self.grid.y),
            q_chunk_size=PUP_SDPA_DEC_Q_CHUNK, k_chunk_size=PUP_SDPA_DEC_K_CHUNK,
        )
        h = self.in_h
        for i, ly in enumerate(self.layers):
            n = ttnn.rms_norm(h, epsilon=PUP_EPS, weight=ly["in_norm"], compute_kernel_config=self.kc_norm)
            if not ly["is_attn"]:
                all_p = ttnn.experimental.minimal_matmul(
                    n, ly["in_all"], config=self.mm_cfg_dec, compute_kernel_config=self.kc_h2,
                )
                ttnn.deallocate(n)
                self.f3k.pup_gdn_step_tp4(
                    all_p, ly["conv_hist"], ly["conv_w"], ly["gdn_params"], ly["S"], self.gdn_out_buf,
                )
                ttnn.deallocate(all_p)
                ao_loc = ttnn.experimental.minimal_matmul(
                    self.gdn_out_buf, ly["out"], config=self.mm_cfg_dec, compute_kernel_config=self.kc_h2,
                )
                attn_out = _all_reduce_tp(ao_loc, self.tp, self.num_links)
            else:
                qkv = ttnn.experimental.minimal_matmul(
                    n, ly["qkv"], config=self.mm_cfg_dec, compute_kernel_config=self.kc_h2,
                )
                ttnn.deallocate(n)
                qc = self.nh_local * PUP_HD
                kvc = self.nkv_local * PUP_HD
                q_s = ttnn.slice(qkv, [0, 0, 0, 0], [1, 1, 1, qc])
                gate = ttnn.slice(qkv, [0, 0, 0, qc], [1, 1, 1, 2 * qc])
                k_s = ttnn.slice(qkv, [0, 0, 0, 2 * qc], [1, 1, 1, 2 * qc + kvc])
                v_s = ttnn.slice(qkv, [0, 0, 0, 2 * qc + kvc], [1, 1, 1, 2 * qc + 2 * kvc])
                ttnn.deallocate(qkv)

                q_raw = ttnn.reshape(q_s, (1, 1, self.nh_local, PUP_HD))
                k_raw = ttnn.reshape(k_s, (1, 1, self.nkv_local, PUP_HD))
                v_raw = ttnn.reshape(v_s, (1, 1, self.nkv_local, PUP_HD))
                qn = ttnn.rms_norm(q_raw, epsilon=PUP_EPS, weight=ly["q_norm"], compute_kernel_config=self.kc_norm)
                kn = ttnn.rms_norm(k_raw, epsilon=PUP_EPS, weight=ly["k_norm"], compute_kernel_config=self.kc_norm)
                ttnn.deallocate(q_s)
                ttnn.deallocate(k_s)
                q_rot = self._apply_partial_rope(qn, self.in_cos, self.in_sin)
                k_rot = self._apply_partial_rope(kn, self.in_cos, self.in_sin)
                ttnn.deallocate(qn)
                ttnn.deallocate(kn)

                k_sh = ttnn.interleaved_to_sharded(k_rot, kv_sh_mem)
                v_sh = ttnn.interleaved_to_sharded(v_raw, kv_sh_mem)
                ttnn.deallocate(k_rot)
                ttnn.deallocate(v_s)
                ttnn.experimental.paged_update_cache(ly["K_cache"], k_sh, update_idxs_tensor=self.in_cur_pos)
                ttnn.experimental.paged_update_cache(ly["V_cache"], v_sh, update_idxs_tensor=self.in_cur_pos)
                ttnn.deallocate(k_sh)
                ttnn.deallocate(v_sh)

                sdpa_o = ttnn.transformer.scaled_dot_product_attention_decode(
                    q_rot, ly["K_cache"], ly["V_cache"], is_causal=True,
                    cur_pos_tensor=self.in_cur_pos, scale=PUP_HD ** -0.5,
                    program_config=sdpa_dec_pc, compute_kernel_config=self.kc_sdpa,
                )
                ttnn.deallocate(q_rot)
                out_flat = ttnn.reshape(sdpa_o, (1, 1, 1, qc))
                sig_g = ttnn.sigmoid_accurate(gate)
                ttnn.deallocate(gate)
                gated = ttnn.multiply(out_flat, sig_g)
                ttnn.deallocate(sdpa_o)
                ttnn.deallocate(sig_g)
                gated32 = ttnn.pad(gated, [(0, 0), (0, 0), (0, TILE_SIZE - 1), (0, 0)], value=0.0)
                ttnn.deallocate(gated)
                ao_loc = ttnn.experimental.minimal_matmul(
                    gated32, ly["o"], config=self.mm_cfg_dec, compute_kernel_config=self.kc_h2,
                )
                ttnn.deallocate(gated32)
                attn_out = _all_reduce_tp(ao_loc, self.tp, self.num_links)

            h_a = ttnn.add(h, attn_out)
            if i > 0:
                ttnn.deallocate(h)
            ttnn.deallocate(attn_out)
            h = h_a

            n2 = ttnn.rms_norm(h, epsilon=PUP_EPS, weight=ly["post_norm"], compute_kernel_config=self.kc_norm)
            kc_m = self.kc_lofi if ly["is_bfp4"] else self.kc_h2
            sw = ttnn.experimental.minimal_matmul(
                n2, ly["mlp_gu"], config=self.mm_cfg_dec, compute_kernel_config=kc_m, fuse_swiglu=True,
            )
            ttnn.deallocate(n2)
            mlp_loc = ttnn.experimental.minimal_matmul(
                sw, ly["mlp_down"], config=self.mm_cfg_dec, compute_kernel_config=kc_m,
            )
            ttnn.deallocate(sw)
            mlp_out = _all_reduce_tp(mlp_loc, self.tp, self.num_links)
            h_m = ttnn.add(h, mlp_out)
            ttnn.deallocate(h)
            ttnn.deallocate(mlp_out)
            h = h_m

        h_fin = ttnn.rms_norm(h, epsilon=PUP_EPS, weight=self.final_norm, compute_kernel_config=self.kc_norm)
        ttnn.deallocate(h)
        lg_loc32 = ttnn.experimental.minimal_matmul(
            h_fin, self.lm_head, config=self.mm_cfg_dec, compute_kernel_config=self.kc_h2,
        )
        ttnn.deallocate(h_fin)
        lg_loc = ttnn.slice(lg_loc32, [0, 0, 0, 0], [1, 1, 1, self.vocab_local])
        ttnn.deallocate(lg_loc32)
        if self.tp > 1:
            logits = ttnn.all_gather(lg_loc, dim=-1, cluster_axis=1, num_links=self.num_links)
            ttnn.deallocate(lg_loc)
        else:
            logits = lg_loc
        rm = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(logits)
        tok_id = ttnn.argmax(rm, dim=-1, keepdim=False)
        ttnn.deallocate(rm)
        return tok_id

    def upsample_prompt(
        self, prompt: str, ref_images=None, max_new_tokens: int = PUP_DEFAULT_MAX_NEW,
        ref_area: int = REF_DEFAULT_AREA,
    ) -> tuple[str, dict[str, Any]]:
        t_all = time.perf_counter()
        has_refs = bool(ref_images)
        sys_txt = self.sys_prompts["i2i" if has_refs else "t2i"].strip()
        vis_embeds, vis_grids, user_parts = [], [], []
        for im in (ref_images or []):
            v_emb, mh, mw = self.encode_vit_image(im, max_area=ref_area)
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

        self.release_trace()
        t_pre0 = time.perf_counter()
        self._run_prefill(x_all[:-1], pos3[:, :-1])
        prefill_s = time.perf_counter() - t_pre0

        mm = ttnn.ReplicateTensorToMesh(self.mesh)
        def write_h(vec_bf16: torch.Tensor):
            buf = torch.zeros((1, 1, TILE_SIZE, PUP_DIM), dtype=torch.bfloat16)
            buf[0, 0, 0] = vec_bf16
            ht = ttnn.from_torch(buf, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mm)
            ttnn.copy_host_to_device_tensor(ht, self.in_h)

        def write_pos(p3: tuple[int, int, int], cur_pos: int):
            c64, s64 = pup_rope_1tok(p3)
            hc = ttnn.from_torch(torch.from_numpy(c64).to(torch.bfloat16).reshape(1, 1, 1, PUP_ROPE_DIM), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mm)
            hs = ttnn.from_torch(torch.from_numpy(s64).to(torch.bfloat16).reshape(1, 1, 1, PUP_ROPE_DIM), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mm)
            hp = ttnn.from_torch(torch.tensor([cur_pos], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mm)
            ttnn.copy_host_to_device_tensor(hc, self.in_cos)
            ttnn.copy_host_to_device_tensor(hs, self.in_sin)
            ttnn.copy_host_to_device_tensor(hp, self.in_cur_pos)

        write_h(torch.from_numpy(x_all[-1]).to(torch.bfloat16))
        cur_pos = n_tok - 1
        cur_p3 = (int(pos3[0, -1]), int(pos3[1, -1]), int(pos3[2, -1]))
        next_mrope = pos_cursor

        t_dec0 = time.perf_counter()
        gen_ids: list[int] = []
        step_ms: list[float] = []
        stopped = "max_new"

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
            ondev_postprocess_uint8,
        )

        self.mesh = mesh
        self.model_dir = model_dir
        self.pup_dir = pup_dir
        self.load_pup = bool(load_pup and pup_dir)
        self.tp = tp
        self.num_links = min(int(num_links), DEFAULT_CCL_LINKS) if tp >= DEFAULT_TP else int(num_links)
        self.log = log
        self._ondev_post_u8 = ondev_postprocess_uint8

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
        if self.pup is not None and self.pup.decode_tid is not None:
            self.pup.release_trace()
            released = True
        return released

    def close(self) -> None:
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
        tok_parts, grids = [], []
        for im in ref_images:
            im = im.convert("RGB")
            fw, fh = fit_ref(*im.size, ref_area)
            s = max(fw / im.size[0], fh / im.size[1])
            rs = im.resize((max(fw, round(im.size[0] * s)), max(fh, round(im.size[1] * s))), Image.Resampling.LANCZOS)
            left, top = (rs.size[0] - fw) // 2, (rs.size[1] - fh) // 2
            im_fit = rs.crop((left, top, left + fw, top + fh))
            key = hashlib.md5(im_fit.tobytes()).hexdigest() + f"_{fw}x{fh}"
            cached = self.ref_cache.get(key)
            if cached is not None:
                self.ref_cache.move_to_end(key)
                toks_t, grid = cached
            else:
                arr = np.asarray(im_fit, dtype=np.float32) / REF_RGB_HALF - 1.0
                img_t = torch.from_numpy(arr).unsqueeze(0).to(torch.bfloat16)
                dev_toks = self.vae_enc.encode_image_to_tokens(img_t)
                ttnn.synchronize_device(self.mesh)
                rh, rw = fh // ALIGN_PX, fw // ALIGN_PX
                sh0 = ttnn.get_device_tensors(dev_toks)[0] if self.tp > 1 else dev_toks
                toks_t = ttnn.to_torch(sh0).reshape(1, rh * rw, FLUX3_IN_CHANNELS).to(torch.bfloat16).clone()
                ttnn.deallocate(dev_toks)
                grid = (rh, rw)
                self.ref_cache[key] = (toks_t, grid)
                while len(self.ref_cache) > REF_CACHE_MAX:
                    self.ref_cache.popitem(last=False)
            tok_parts.append(toks_t)
            grids.append(grid)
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
            caption, meta = self.pup.upsample_prompt(
                prompt, ref_images=ref_images, max_new_tokens=max_new_tokens, ref_area=ref_area
            )
            self.pup.release_trace()
            self.last_dram = _dram_view(self.mesh)
            meta["dram_free_mib"] = self.last_dram.get("free_mib")
            return caption, meta
        finally:
            if self.pup is not None:
                self.pup.release_trace()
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
                active_prompt, pup_meta = self.pup.upsample_prompt(
                    prompt, ref_images=ref_images or [], max_new_tokens=pup_max_new_tokens, ref_area=ref_area
                )
                self.pup.release_trace()
            elif self.pup is not None:
                self.pup.release_trace()

            ref_toks, ref_grids, ref_s = self._encode_refs(ref_images or [], ref_area=ref_area)

            t_te = time.perf_counter()
            pe_dev, seq_l, _real_len = self.textenc.encode_to_device(active_prompt)
            ttnn.synchronize_device(self.mesh)
            te_s = time.perf_counter() - t_te

            h_tok, w_tok = height // ALIGN_PX, width // ALIGN_PX
            init_lat = make_init_latents(h_tok, w_tok, seed)
            final_lat = z_dev = out_nhwc = u8_dev = None
            try:
                final_lat, metrics = self.transformer.denoise(
                    pe_dev, seq_l, init_lat, h_tok, w_tok, ref_toks, ref_grids, profile
                )
                ttnn.deallocate(pe_dev)
                pe_dev = None

                t_vae0 = time.perf_counter()
                z_dev = self.vae_dec.preprocess_and_unpatchify(
                    final_lat, height=height // LATENT_DOWNSAMPLE, width=width // LATENT_DOWNSAMPLE
                )
                ttnn.deallocate(final_lat)
                final_lat = None
                try:
                    out_nhwc = self.vae_dec.forward(z_dev, traced=False)
                except RuntimeError as exc:
                    if "Out of Memory" not in str(exc):
                        raise
                    self.transformer.clear_trace_cache()
                    gc.collect()
                    out_nhwc = self.vae_dec.forward(z_dev, traced=False)
                ttnn.deallocate(z_dev)
                z_dev = None
                u8_dev = self._ondev_post_u8(out_nhwc)
                ttnn.deallocate(out_nhwc)
                out_nhwc = None
                sh0 = ttnn.get_device_tensors(u8_dev)[0] if self.tp > 1 else u8_dev
                u8_np = ttnn.to_torch(sh0).squeeze(0).numpy()[:height, :width, :RGB_CHANNELS]
                ttnn.deallocate(u8_dev)
                u8_dev = None
                ttnn.synchronize_device(self.mesh)
                vae_s = time.perf_counter() - t_vae0
            finally:
                for t_ in (pe_dev, final_lat, z_dev, out_nhwc, u8_dev):
                    if t_ is not None and t_.is_allocated():
                        ttnn.deallocate(t_)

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
                    img.save(safe_out)
                resp: dict[str, Any] = {"ok": True, "metrics": metrics}
                if req.get("return_png", True):
                    buf = io.BytesIO()
                    img.save(buf, format="PNG")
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
