#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""On-card Qwen3-VL-32B (50L LM + 27L FP32-residual ViT + 3 DeepStack mergers) for MiniMax H3 on 1x P150 (card 2).

Supports all three MiniMax H3 conditioning modes with zero CPU transformer compute:
  - t2va   : pure text prompt
  - fl2va  : 1-2 anchor images (<Picture i>: <vision>) + prompt
  - ref2va : ordered reference images, 2-fps Blender/reference video blocks (2-frame temporal patches
             with timestamps), audio labels, + prompt

Replaces 84-143 s & 50-74 GiB host RAM CPU Qwen3-VL-32B inference with <1 s on standalone P150 card 2
while keeping cards 0,1 100% dedicated to TP=2 Video DiT + VAE.
"""

from __future__ import annotations

from collections import OrderedDict
import gc
import hashlib
import io
import json
import math
import mmap
import os
from pathlib import Path
import pickle
import re
import signal
import socket
import stat
import struct
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import Qwen2Tokenizer

import ttnn

# ---- Model & architecture constants (verified from qwen3vl_32b_minimax_h3_bf16.safetensors & ComfyUI) ----
DEFAULT_CKPT = "./models/text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors"
DEFAULT_TOKENIZER_DIR = "./models/text_encoders/qwen25_tokenizer"
DEFAULT_HTTP_HOST = "127.0.0.1"
DEFAULT_HTTP_PORT = 8198

TILE_SIZE = 32
LM_DIM = 5120
LM_FFN = 25600
LM_HEADS = 64
LM_KV_HEADS = 8
LM_HEAD_DIM = 128
LM_Q_DIM = LM_HEADS * LM_HEAD_DIM          # 8192
LM_KV_DIM = LM_KV_HEADS * LM_HEAD_DIM      # 1024
LM_QKV_DIM = LM_Q_DIM + 2 * LM_KV_DIM      # 10240
LM_LAYERS = 50
LM_EPS = 1e-6
LM_ROPE_THETA = 5_000_000.0
LM_ROPE_DIMS = (24, 20, 20)
# Exact spike-forming layers measured by layer-by-layer trace: L06 (tok0 sink) and L43 (vision sinks)
DEFAULT_BF16_LM_LAYERS = (6, 43)
DEFAULT_VIT_DEVICE = "cpu"
VALID_VIT_DEVICES = ("cpu", "card")
QWEN_TP4 = 4
VALID_QWEN_TP_SIZES = (1, QWEN_TP4)
DEFAULT_QWEN_CCL_LINKS = 2
DEFAULT_LM_FIDELITY = "HiFi4"
DEFAULT_ATTN_BF16 = True
DEFAULT_CPU_VIT_THREADS = 32

VIT_DIM = 1152
VIT_FFN = 4304
VIT_FFN_PAD = 4320                         # next multiple of 32 (16 zero cols; GELU(0)=0 exact)
VIT_FFN_PAD_TP4 = 4352                     # next multiple of 4*32=128 (48 zero cols; GELU(0)=0 exact)
VIT_ATTN_MASK_NEG_INF_F32 = -1e9
VIT_GELU_TANH_COEFF = 0.044715
VIT_GELU_SQRT_2_OVER_PI = 0.7978845608028654
VIT_HEADS = 16
VIT_HEAD_DIM = 72
VIT_HEAD_DIM_PAD = 96                      # next multiple of 32 (24 zero lanes; dot+scale exact)
VIT_QKV_PAD_DIM = 3 * VIT_HEADS * VIT_HEAD_DIM_PAD  # 4608
VIT_OUT_PAD_DIM = VIT_HEADS * VIT_HEAD_DIM_PAD      # 1536
VIT_LAYERS = 27
VIT_PATCH_SIZE = 16
VIT_TEMPORAL_PATCH = 2
VIT_MERGE_SIZE = 2
VIT_MERGE_DIM = VIT_DIM * (VIT_MERGE_SIZE ** 2)     # 4608
VIT_POS_GRID_SIDE = 48
VIT_EPS = 1e-6
VIT_ROPE_THETA = 10_000.0
VIT_DEEPSTACK_LAYERS = (8, 16, 24)

VISION_START_ID = 151652
VISION_END_ID = 151653
PAD_TOKEN_ID = 151643
QWEN_IMAGE_MEAN = (0.5, 0.5, 0.5)
QWEN_IMAGE_STD = (0.5, 0.5, 0.5)
MIN_VISION_PIXELS = 3136
MAX_VISION_PIXELS = 12_845_056
SDPA_MASK_NEG_INF = -1e4
DEFAULT_L1_SMALL_BYTES = 16384
VIT_ATTN_Q_CHUNK = 2048
VIT_ATTN_HEAD_STEP = 4
VIT_ATTN_WV_TERMS = 3
VIT_MAX_BATCH_LARGE = 4
VIT_MAX_BATCH_SMALL = 8
VIT_SMALL_SEQ_THRESH = 2048
VIT_MERGE_FACTOR = VIT_MERGE_SIZE ** 2
VIT_GRID_DEV_CACHE_MAX = 16
VIT_SEQ_BUCKETS = (1600, 2560, 2880, 3200, 3520, 4096, 5120, 6400)
VIT_MERGED_BUCKETS = (320, 640, 960, 1024, 1280, 1600, 1920, 2048)
VIT_GRID_ROW_ALIGN = 320
VIT_HALFSPLIT_HALF = VIT_HEAD_DIM // 2
VIT_HALFSPLIT_T0_END = TILE_SIZE
VIT_HALFSPLIT_T1_END = TILE_SIZE * 2
VIT_HALFSPLIT_T2_LO_START = TILE_SIZE * 2
VIT_HALFSPLIT_T2_HI_START = TILE_SIZE * 2 + (TILE_SIZE // 2)
VIT_HALFSPLIT_REM = VIT_HALFSPLIT_HALF - TILE_SIZE
VIT_QK_PERM_ORDER = (0, 1, 3, 2)
VIT_QK_PARTS = 2
QWEN_LM_SEQ_BUCKETS = (
    128, 256, 512, 768, 1024, 1280, 1536, 2048, 3072, 4096,
    5120, 6144, 7168, 8192, 9216, 10240, 11264, 12288, 14336, 16384,
    18432, 20480, 22528, 24576, 28672, 32768, 36864,
)
QWEN_LM_SMALL_M_THRESH = 1536
QWEN_LM_SMALL_M_BLK = 4
QWEN_LM_LONG_M_THRESH = 2048
QWEN_LM_LONG_M_BLK = 8
QWEN_LM_LONG_K_BLK = 12
QWEN_LM_LONG_N_BLK = 8
QWEN_LM_LONG_MLP_N_BLK = 12
QWEN_LM_SP_MIN_SEQ = 4096
QWEN_RS_CONTIG_NUM_WORKERS = 8
QWEN_RS_CONTIG_CHUNKS_PER_SYNC = 160
QWEN_RS_CONTIG_BUFFERS_PER_CHANNEL = 2
QWEN_RS_CONTIG_SEM_COUNT = 3
QWEN_RS_PINGPONG_DEPTH = 2
QWEN_RS_BUF_CACHE_MAX = 2
QWEN_AG_BUF_CACHE_MAX = 2
QWEN_SHM_DIR = "/dev/shm"
QWEN_SHM_PREFIX = "/dev/shm/h3_qwen3vl_resp_"
QWEN_SHM_MIME = "application/vnd.h3-shm+json"
QWEN_SHM_HEADER = "X-H3-Shm"
QWEN_PARENT_TRACKED_HEADER = "X-H3-Parent-Tracked"
QWEN_STANDALONE_MIN_RENDER_S = 0.001
QWEN_STANDALONE_ROUND_DIGITS = 3
QWEN_WORK_ID_HEX_CHARS = 10
QWEN_SHM_HAVE_COND_HEADER = "X-H3-Have-Cond"
QWEN_SHM_FILE_MODE = 0o600
QWEN_SHM_TTL_S = 120.0
QWEN_SHM_SWEEP_INTERVAL_S = 30.0
QWEN_HTTP_CONN_TIMEOUT_S = 60.0
QWEN_SHM_COND_ELEM_BYTES = 2
QWEN_SHM_TAG_ELEM_BYTES = 8
TENSOR_4D_RANK = 4
QWEN_LM_NEG_MATMUL_THRESH = 64
QWEN_LM_NEG_1D_GRID_80 = (10, 8)
QWEN_LM_NEG_1D_GRID_100 = (10, 10)
QWEN_LM_NEG_1D_IN0_BLK_W = 4
QWEN_LM_NEG_1D_MAX_DST = 4
QWEN_LM_NEG_RMS_GRID = (8, 2)
QWEN_LM_NEG_GU_M32_K = 16
QWEN_LM_NEG_GU_M32_N = 8
QWEN_LM_NEG_GU_M32_SW = 4
QWEN_LM_NEG_GU_M64_M = 2
QWEN_LM_NEG_GU_M64_SW = 2
QWEN_LM_FUSED_ARMS_MIN_SEQ = 512
SDPA_LM_SMALL_Q_CHUNK = 128
SDPA_LM_SMALL_K_CHUNK = 128
SDPA_LM_SMALL_SEQ_THRESH = 2048
PREFIX_KV_MIN_MATCH = 128
PREFIX_KV_MAX_LEN = 16384
PREFIX_KV_RETAIN_MAX_LEN = 16384
PREFIX_KV_HEAVY_VIDEO_RETAIN_LEN = 2048
PREFIX_KV_RETAIN_MIN_FREE_DRAM_MIB = 5500.0
PREFIX_KV_HASH_BYTES = 16
PREFIX_SUF_BUCKETS = (32, 64, 128, 256, 512)
PREFIX_KV_RESERVE_SUF = 128
PREFIX_KV_CAP_STEP = 256
PREFIX_KV_CAP_FL2VA_MIN = 1536
PREFIX_SDPA_Q_CHUNK = 32
PREFIX_SDPA_K_CHUNK = 128
HTTP_CONFLICT = 409
VIDEO_REF_SAMPLE_FPS = 2
PIXEL_SCALE_NORM = 255.0
MIB_BYTES = 1024 * 1024
MM_BLOCK_SIZE = 8
MM_SUBBLOCK_FP32 = (2, 2)
MM_SUBBLOCK_BF16 = (2, 4)
SDPA_VIT_Q_CHUNK = 256
SDPA_VIT_K_CHUNK = 512
SDPA_VIT_MASKED_Q_CHUNK = 128
SDPA_VIT_MASKED_K_CHUNK = 256
SDPA_LM_Q_CHUNK = 256
SDPA_LM_K_CHUNK = 256
SDPA_LM_LONG_SEQ_THRESH = 4096
SDPA_LM_LONG_Q_CHUNK = 128
SDPA_LM_LONG_K_CHUNK = 512
ORACLE_W = 1280
ORACLE_H = 704
BLENDER_DEMO_FRAMES = 20
BLENDER_DEMO_H = 480
BLENDER_DEMO_W = 832
SAFETENSORS_HEADER_LEN_BYTES = 8
RGB_CHANNELS = 3
QKV_PARTS = 3
BILINEAR_CORNERS = 4
PATCH_PERMUTE_ORDER = (0, 3, 6, 4, 7, 2, 1, 5, 8)
POS_EMBED_PERMUTE_ORDER = (0, 1, 3, 2, 4, 5)
QKV_UNBIND_PERMUTE = (1, 0, 2, 3)
MROPE_AXES = 3
MROPE_STRIDE = 3
DEFAULT_DRAM_BANKS = 8
LM_LOG_INTERVAL = 10
TIMING_DECIMALS = 4
P10_DIVISOR = 10
HTTP_OK = 200
HTTP_BAD_REQUEST = 400
HTTP_NOT_FOUND = 404
HTTP_TOO_MANY_REQUESTS = 429
HTTP_INTERNAL_ERROR = 500
MAX_HTTP_BODY_BYTES = 512 * 1024 * 1024
QWEN_HTTP_MAX_CONCURRENT_READS = 4
MAX_REF_INPUT_PIXELS = 33_554_432
VIT_HOST_CACHE_MAX = 64
VIT_CACHE_HASH_BYTES = 16
DEFAULT_PICTURE_LABEL = "<Picture %d>: "
MAX_PICTURE_LABEL_LEN = 64
SAFE_PICTURE_LABEL_RE = re.compile(r"^[^%]*%(?:d|i|u|s)[^%]*$")
SAFE_CONTENT_LENGTH_TOKEN_RE = re.compile(r"^[0-9]+$")

_SAFETENSOR_DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
}


def align_up(n: int, mult: int = TILE_SIZE) -> int:
    return ((n + mult - 1) // mult) * mult


def get_prefix_kv_retain_max() -> int:
    """Resolve max Qwen3-VL prefix KV length retained across calls (default 16384; env H3_QWEN_PREFIX_KV_RETAIN_MAX)."""
    raw = os.environ.get("H3_QWEN_PREFIX_KV_RETAIN_MAX", "").strip()
    if not raw:
        return PREFIX_KV_RETAIN_MAX_LEN
    try:
        val = int(raw)
    except ValueError:
        return PREFIX_KV_RETAIN_MAX_LEN
    return max(PREFIX_KV_MIN_MATCH, min(PREFIX_KV_MAX_LEN, val))


_QWEN_SHM_LAST_SWEEP_MONO = [0.0]


def sweep_stale_qwen_shm(*, max_age_s: float = QWEN_SHM_TTL_S, force: bool = False) -> int:
    """Reap orphaned UID-owned /dev/shm/h3_qwen3vl_resp_*.bin files older than max_age_s."""
    now_mono = time.monotonic()
    if (not force) and (now_mono - _QWEN_SHM_LAST_SWEEP_MONO[0]) < QWEN_SHM_SWEEP_INTERVAL_S:
        return 0
    _QWEN_SHM_LAST_SWEEP_MONO[0] = now_mono
    if not os.path.isdir(QWEN_SHM_DIR):
        return 0
    uid = os.getuid()
    now_wall = time.time()
    removed = 0
    try:
        for fname in os.listdir(QWEN_SHM_DIR):
            if not (fname.startswith("h3_qwen3vl_resp_") and fname.endswith(".bin")):
                continue
            fpath = os.path.join(QWEN_SHM_DIR, fname)
            try:
                st = os.lstat(fpath)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode) or st.st_uid != uid:
                continue
            if (now_wall - st.st_mtime) >= max_age_s:
                try:
                    os.unlink(fpath)
                    removed += 1
                except OSError:
                    pass
    except OSError:
        pass
    return removed


def write_qwen_shm_response(
    res: dict[str, Any],
    *,
    delta_prefix_len: int = 0,
    parent_hash: str = "",
) -> dict[str, Any]:
    """Write raw contiguous BF16 cond (full or prefix-delta suffix) + int64 tags into /dev/shm via mmap."""
    sweep_stale_qwen_shm()
    cond_raw = res["cond"]
    if delta_prefix_len > 0 and not res.get("cond_is_delta", False):
        cond_raw = cond_raw[:, delta_prefix_len:, :]
    cond_bf16 = cond_raw.to(torch.bfloat16).contiguous()
    tags_i64 = res["minimax_token_tags"].to(torch.int64).contiguous()
    cond_u8 = cond_bf16.view(torch.uint8).numpy()
    tags_u8 = tags_i64.view(torch.uint8).numpy()
    cond_nbytes = int(cond_u8.nbytes)
    tags_nbytes = int(tags_u8.nbytes)
    total_nbytes = cond_nbytes + tags_nbytes
    fd, shm_path = tempfile.mkstemp(prefix="h3_qwen3vl_resp_", suffix=".bin", dir=QWEN_SHM_DIR)
    try:
        os.fchmod(fd, QWEN_SHM_FILE_MODE)
        if total_nbytes > 0:
            os.ftruncate(fd, total_nbytes)
            with mmap.mmap(fd, total_nbytes, access=mmap.ACCESS_WRITE) as mm:
                if cond_nbytes > 0:
                    mm[:cond_nbytes] = memoryview(cond_u8).cast("B")
                if tags_nbytes > 0:
                    mm[cond_nbytes:] = memoryview(tags_u8).cast("B")
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            os.unlink(shm_path)
        except FileNotFoundError:
            pass
        raise
    os.close(fd)
    return {
        "shm_path": shm_path,
        "cond_shape": list(cond_bf16.shape),
        "cond_nbytes": cond_nbytes,
        "tags_shape": list(tags_i64.shape),
        "tags_nbytes": tags_nbytes,
        "delta_prefix_len": int(delta_prefix_len),
        "parent_hash": str(parent_hash),
        "full_hash": str(res.get("full_hash", "")),
        "seq_len": int(res["seq_len"]),
        "seq_pad": int(res["seq_pad"]),
        "vit_s": float(res["vit_s"]),
        "lm_s": float(res["lm_s"]),
        "total_s": float(res["total_s"]),
    }


def read_qwen_shm_response(
    meta: dict[str, Any],
    *,
    parent_cond: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Read & unlink /dev/shm raw BF16 cond (or prefix-delta suffix) + int64 tags via mmap (CWE-22 safe)."""
    raw_path = str(meta.get("shm_path", ""))
    if not raw_path or ".." in raw_path.split(os.sep):
        raise ValueError(f"Refusing invalid shm_path: {raw_path!r}")
    norm_p = os.path.normpath(raw_path)
    if os.path.islink(norm_p):
        raise ValueError(f"Refusing symlink shm_path: {raw_path!r}")
    real_p = os.path.realpath(norm_p)
    if os.path.dirname(real_p) != QWEN_SHM_DIR or not real_p.startswith(QWEN_SHM_PREFIX):
        raise ValueError(f"Refusing shm_path outside {QWEN_SHM_PREFIX}: {raw_path!r}")
    cond_shape = tuple(int(v) for v in meta["cond_shape"])
    tags_shape = tuple(int(v) for v in meta["tags_shape"])
    if any(v < 0 for v in cond_shape) or any(v < 0 for v in tags_shape):
        raise ValueError(f"SHM metadata has negative shape dimensions: {cond_shape}, {tags_shape}")
    cond_nbytes = int(meta["cond_nbytes"])
    tags_nbytes = int(meta["tags_nbytes"])
    exp_cond = math.prod(cond_shape) * QWEN_SHM_COND_ELEM_BYTES
    exp_tags = math.prod(tags_shape) * QWEN_SHM_TAG_ELEM_BYTES
    if cond_nbytes != exp_cond or tags_nbytes != exp_tags or cond_nbytes < 0 or tags_nbytes < 0:
        raise ValueError(f"SHM metadata byte mismatch: {cond_nbytes} vs {exp_cond}, {tags_nbytes} vs {exp_tags}")
    total_nbytes = cond_nbytes + tags_nbytes
    fd = -1
    can_unlink = False
    try:
        open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(real_p, open_flags)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid():
            raise ValueError(f"SHM file failed ownership/regular-file check: {real_p}")
        can_unlink = True
        st_size = st.st_size
        if st_size != total_nbytes:
            raise ValueError(f"SHM file size mismatch: {st_size} != {total_nbytes}")
        if total_nbytes == 0:
            cond = torch.empty(cond_shape, dtype=torch.bfloat16)
            tags = torch.empty(tags_shape, dtype=torch.int64)
        else:
            with mmap.mmap(fd, total_nbytes, access=mmap.ACCESS_COPY) as mm:
                if cond_nbytes == 0:
                    cond = torch.empty(cond_shape, dtype=torch.bfloat16)
                else:
                    cond = (
                        torch.frombuffer(mm, dtype=torch.uint8, count=cond_nbytes, offset=0)
                        .view(torch.bfloat16)
                        .reshape(cond_shape)
                        .clone()
                    )
                if tags_nbytes == 0:
                    tags = torch.empty(tags_shape, dtype=torch.int64)
                else:
                    tags = (
                        torch.frombuffer(mm, dtype=torch.uint8, count=tags_nbytes, offset=cond_nbytes)
                        .view(torch.int64)
                        .reshape(tags_shape)
                        .clone()
                    )
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if can_unlink:
            try:
                os.unlink(real_p)
            except FileNotFoundError:
                pass
    delta_prefix_len = int(meta.get("delta_prefix_len", 0))
    if delta_prefix_len > 0:
        if parent_cond is None or int(parent_cond.shape[1]) < delta_prefix_len:
            raise ValueError(f"Prefix-delta SHM response requires parent_cond of length >= {delta_prefix_len}")
        cond = torch.cat((parent_cond[:, :delta_prefix_len, :].to(torch.bfloat16), cond), dim=1).contiguous()
    return {
        "cond": cond,
        "minimax_token_tags": tags,
        "full_hash": str(meta.get("full_hash", "")),
        "seq_len": int(meta["seq_len"]),
        "seq_pad": int(meta["seq_pad"]),
        "vit_s": float(meta.get("vit_s", 0.0)),
        "lm_s": float(meta.get("lm_s", 0.0)),
        "total_s": float(meta.get("total_s", 0.0)),
    }


def bucket_prefix_kv_cap(run_pad: int, save_p: int) -> int:
    """Bucket causal prefix KV capacity so consecutive fl2va shots reuse identical device KV addresses."""
    need = max(int(run_pad), int(save_p)) + PREFIX_KV_RESERVE_SUF
    if need <= PREFIX_KV_CAP_FL2VA_MIN:
        return PREFIX_KV_CAP_FL2VA_MIN
    return align_up(need, PREFIX_KV_CAP_STEP)


def bucket_lm_seq_len(seq_len: int) -> int:
    """Coarse-bucket LM sequence length to avoid per-32-token ProgramCache JIT stalls (causal-invariant)."""
    for bucket in QWEN_LM_SEQ_BUCKETS:
        if seq_len <= bucket:
            return bucket
    return align_up(seq_len, TILE_SIZE)


def bucket_vit_seq_len(n_real: int) -> int:
    """Coarse-bucket ViT token length to 320-aligned (10-tile grid-aligned) shapes (exact via n_real mask)."""
    for bucket in VIT_SEQ_BUCKETS:
        if n_real <= bucket:
            return bucket
    return align_up(n_real, VIT_GRID_ROW_ALIGN)


def bucket_vit_merged_len(n_merged: int) -> int:
    """Coarse-bucket ViT merger token length to 320-aligned (10-tile grid-aligned) shapes."""
    for bucket in VIT_MERGED_BUCKETS:
        if n_merged <= bucket:
            return bucket
    return align_up(n_merged, VIT_GRID_ROW_ALIGN)


def interleave_swiglu_weight(w_gate_t: torch.Tensor, w_up_t: torch.Tensor) -> torch.Tensor:
    """Interleave [K, N] gate and [K, N] up weights into 32-col tile pairs [gate_t0, up_t0, ...] for fuse_swiglu=True."""
    k_dim, n_dim = w_gate_t.shape
    n_tiles = n_dim // TILE_SIZE
    g_tiles = w_gate_t.reshape(k_dim, n_tiles, TILE_SIZE)
    u_tiles = w_up_t.reshape(k_dim, n_tiles, TILE_SIZE)
    return torch.stack((g_tiles, u_tiles), dim=2).reshape(k_dim, 2 * n_dim).contiguous()


def shard_qwen3vl_layer_weights(
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    wo: torch.Tensor,
    wgate: torch.Tensor,
    wup: torch.Tensor,
    wdown: torch.Tensor,
    tp: int = 1,
    fuse_swiglu: bool = True,
) -> dict[str, list[torch.Tensor]]:
    """Partition one Qwen3-VL LM layer's weights for Megatron TP=tp (returns per-card transposed [K, N] lists)."""
    if tp not in VALID_QWEN_TP_SIZES:
        raise ValueError(f"Unsupported Qwen3-VL tp={tp}; expected one of {VALID_QWEN_TP_SIZES}")
    q_dim = int(wq.shape[0])
    kv_dim = int(wk.shape[0])
    ffn_dim = int(wgate.shape[0])
    if (q_dim % tp) != 0 or (kv_dim % tp) != 0 or (ffn_dim % tp) != 0:
        raise ValueError(f"Weight dims (q={q_dim}, kv={kv_dim}, ffn={ffn_dim}) not divisible by tp={tp}")
    q_c = q_dim // tp
    kv_c = kv_dim // tp
    ffn_c = ffn_dim // tp

    w_qkv: list[torch.Tensor] = []
    w_o: list[torch.Tensor] = []
    w_down: list[torch.Tensor] = []
    w_gu: list[torch.Tensor] = []
    w_gate: list[torch.Tensor] = []
    w_up: list[torch.Tensor] = []

    for c in range(tp):
        qkv_c = torch.cat(
            (
                wq[c * q_c : (c + 1) * q_c],
                wk[c * kv_c : (c + 1) * kv_c],
                wv[c * kv_c : (c + 1) * kv_c],
            ),
            dim=0,
        ).T.contiguous()
        w_qkv.append(qkv_c)
        w_o.append(wo[:, c * q_c : (c + 1) * q_c].T.contiguous())
        w_down.append(wdown[:, c * ffn_c : (c + 1) * ffn_c].T.contiguous())
        g_c = wgate[c * ffn_c : (c + 1) * ffn_c].T.contiguous()
        u_c = wup[c * ffn_c : (c + 1) * ffn_c].T.contiguous()
        if fuse_swiglu:
            w_gu.append(interleave_swiglu_weight(g_c, u_c))
        else:
            w_gate.append(g_c)
            w_up.append(u_c)

    out: dict[str, list[torch.Tensor]] = {"w_qkv": w_qkv, "w_o": w_o, "w_down": w_down}
    if fuse_swiglu:
        out["w_gu"] = w_gu
    else:
        out["w_gate"] = w_gate
        out["w_up"] = w_up
    return out




def vit_pack_halfsplit_96(x: torch.Tensor) -> torch.Tensor:
    """Pack [..., VIT_HEAD_DIM=72] into 3-tile halfsplit [..., 96] so rotate_half needs zero JRot matmul."""
    out = torch.zeros((*x.shape[:-1], VIT_HEAD_DIM_PAD), dtype=x.dtype, device=x.device)
    out[..., :VIT_HALFSPLIT_T0_END] = x[..., :VIT_HALFSPLIT_T0_END]
    out[..., VIT_HALFSPLIT_T0_END:VIT_HALFSPLIT_T1_END] = x[
        ..., VIT_HALFSPLIT_HALF : VIT_HALFSPLIT_HALF + VIT_HALFSPLIT_T0_END
    ]
    out[..., VIT_HALFSPLIT_T2_LO_START : VIT_HALFSPLIT_T2_LO_START + VIT_HALFSPLIT_REM] = x[
        ..., VIT_HALFSPLIT_T0_END:VIT_HALFSPLIT_HALF
    ]
    out[..., VIT_HALFSPLIT_T2_HI_START : VIT_HALFSPLIT_T2_HI_START + VIT_HALFSPLIT_REM] = x[
        ..., VIT_HALFSPLIT_HALF + VIT_HALFSPLIT_T0_END : VIT_HEAD_DIM
    ]
    return out


def vit_rot_pos_cos_sin_halfsplit(grid_thw: torch.Tensor, n_pad: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 2D ViT RoPE (cos, signed_sin) packed in 3-tile halfsplit layout (1, 1, n_pad, 96) float32."""
    cos_u, sin_u = _vit_rot_pos_cos_sin(grid_thw, head_dim=VIT_HEAD_DIM)
    cos_raw = cos_u.squeeze(1)
    sin_raw = sin_u.squeeze(1)
    sin_signed = torch.cat((-sin_raw[..., :VIT_HALFSPLIT_HALF], sin_raw[..., VIT_HALFSPLIT_HALF:]), dim=-1)
    total_tokens = int(cos_raw.shape[0])
    cos_pad = torch.zeros((1, 1, n_pad, VIT_HEAD_DIM_PAD), dtype=torch.float32)
    sin_pad = torch.zeros((1, 1, n_pad, VIT_HEAD_DIM_PAD), dtype=torch.float32)
    cos_pad[0, 0, :total_tokens, :] = vit_pack_halfsplit_96(cos_raw)
    sin_pad[0, 0, :total_tokens, :] = vit_pack_halfsplit_96(sin_signed)
    return cos_pad, sin_pad


def shard_qwen3vl_vit_block_weights(
    wqkv: torch.Tensor,
    bqkv: torch.Tensor,
    wproj: torch.Tensor,
    bproj: torch.Tensor,
    wfc1: torch.Tensor,
    bfc1: torch.Tensor,
    wfc2: torch.Tensor,
    bfc2: torch.Tensor,
    tp: int = 1,
    halfsplit_qk: bool = False,
) -> dict[str, Any]:
    """Partition one Qwen3-VL ViT block's weights for Megatron TP=tp (returns transposed [K, N] shard lists)."""
    if tp not in VALID_QWEN_TP_SIZES:
        raise ValueError(f"Unsupported ViT tp={tp}; expected one of {VALID_QWEN_TP_SIZES}")
    if (VIT_HEADS % tp) != 0:
        raise ValueError(f"VIT_HEADS={VIT_HEADS} not divisible by tp={tp}")
    nh_c = VIT_HEADS // tp
    ffn_pad = VIT_FFN_PAD_TP4 if tp > 1 else VIT_FFN_PAD
    ffn_c = ffn_pad // tp

    wqkv_r = wqkv.reshape(QKV_PARTS, VIT_HEADS, VIT_HEAD_DIM, VIT_DIM)
    bqkv_r = bqkv.reshape(QKV_PARTS, VIT_HEADS, VIT_HEAD_DIM)
    wproj_r = wproj.reshape(VIT_DIM, VIT_HEADS, VIT_HEAD_DIM)

    wfc1_p = torch.zeros((ffn_pad, VIT_DIM), dtype=wfc1.dtype)
    wfc1_p[:VIT_FFN, :] = wfc1
    bfc1_p = torch.zeros((ffn_pad,), dtype=bfc1.dtype)
    bfc1_p[:VIT_FFN] = bfc1
    wfc2_p = torch.zeros((VIT_DIM, ffn_pad), dtype=wfc2.dtype)
    wfc2_p[:, :VIT_FFN] = wfc2

    qkv_w: list[torch.Tensor] = []
    qkv_b: list[torch.Tensor] = []
    proj_w: list[torch.Tensor] = []
    fc1_w: list[torch.Tensor] = []
    fc1_b: list[torch.Tensor] = []
    fc2_w: list[torch.Tensor] = []

    for c in range(tp):
        h0, h1 = c * nh_c, (c + 1) * nh_c
        wq_c = torch.zeros((QKV_PARTS, nh_c, VIT_HEAD_DIM_PAD, VIT_DIM), dtype=wqkv.dtype)
        bq_c = torch.zeros((QKV_PARTS, nh_c, VIT_HEAD_DIM_PAD), dtype=bqkv.dtype)
        if halfsplit_qk:
            wq_qk = wqkv_r[:VIT_QK_PARTS, h0:h1, :, :].permute(*VIT_QK_PERM_ORDER)
            wq_c[:VIT_QK_PARTS] = vit_pack_halfsplit_96(wq_qk).permute(*VIT_QK_PERM_ORDER)
            wq_c[VIT_QK_PARTS, :, :VIT_HEAD_DIM, :] = wqkv_r[VIT_QK_PARTS, h0:h1, :, :]
            bq_c[:VIT_QK_PARTS] = vit_pack_halfsplit_96(bqkv_r[:VIT_QK_PARTS, h0:h1, :])
            bq_c[VIT_QK_PARTS, :, :VIT_HEAD_DIM] = bqkv_r[VIT_QK_PARTS, h0:h1, :]
        else:
            wq_c[:, :, :VIT_HEAD_DIM, :] = wqkv_r[:, h0:h1, :, :]
            bq_c[:, :, :VIT_HEAD_DIM] = bqkv_r[:, h0:h1, :]
        qkv_w.append(wq_c.reshape(QKV_PARTS * nh_c * VIT_HEAD_DIM_PAD, VIT_DIM).T.contiguous())
        qkv_b.append(bq_c.reshape(1, QKV_PARTS * nh_c * VIT_HEAD_DIM_PAD).contiguous())

        wp_c = torch.zeros((VIT_DIM, nh_c, VIT_HEAD_DIM_PAD), dtype=wproj.dtype)
        wp_c[:, :, :VIT_HEAD_DIM] = wproj_r[:, h0:h1, :]
        proj_w.append(wp_c.reshape(VIT_DIM, nh_c * VIT_HEAD_DIM_PAD).T.contiguous())

        f0, f1 = c * ffn_c, (c + 1) * ffn_c
        fc1_w.append(wfc1_p[f0:f1, :].T.contiguous())
        fc1_b.append(bfc1_p[f0:f1].reshape(1, ffn_c).contiguous())
        fc2_w.append(wfc2_p[:, f0:f1].T.contiguous())

    return {
        "qkv_w": qkv_w,
        "qkv_b": qkv_b,
        "proj_w": proj_w,
        "proj_b": bproj.reshape(1, 1, 1, VIT_DIM).contiguous(),
        "fc1_w": fc1_w,
        "fc1_b": fc1_b,
        "fc2_w": fc2_w,
        "fc2_b": bfc2.reshape(1, 1, 1, VIT_DIM).contiguous(),
    }


def shard_qwen3vl_vit_merger_weights(
    fc1_w: torch.Tensor,
    fc1_b: torch.Tensor,
    fc2_w: torch.Tensor,
    fc2_b: torch.Tensor,
    tp: int = 1,
) -> dict[str, Any]:
    """Partition one Qwen3-VL ViT merger's weights for Megatron TP=tp."""
    if tp not in VALID_QWEN_TP_SIZES:
        raise ValueError(f"Unsupported ViT merger tp={tp}; expected one of {VALID_QWEN_TP_SIZES}")
    mid = int(fc1_w.shape[0])
    if (mid % tp) != 0:
        raise ValueError(f"Merger mid dim {mid} not divisible by tp={tp}")
    mid_c = mid // tp
    w1_list = [fc1_w[c * mid_c : (c + 1) * mid_c, :].T.contiguous() for c in range(tp)]
    b1_list = [fc1_b[c * mid_c : (c + 1) * mid_c].reshape(1, mid_c).contiguous() for c in range(tp)]
    w2_list = [fc2_w[:, c * mid_c : (c + 1) * mid_c].T.contiguous() for c in range(tp)]
    return {
        "fc1_w": w1_list,
        "fc1_b": b1_list,
        "fc2_w": w2_list,
        "fc2_b": fc2_b.reshape(1, 1, 1, int(fc2_w.shape[0])).contiguous(),
    }


SAFETENSORS_MAX_HEADER_BYTES = 100 * 1024 * 1024


class MmapSafetensors:
    """Zero-copy mmap safetensors reader — keeps host RAM low during 48 GB checkpoint streaming."""

    def __init__(self, path: str):
        self.path = path
        self._f = None
        self._mm = None
        try:
            self._f = open(path, "rb")
            file_size = os.fstat(self._f.fileno()).st_size
            hdr_raw = self._f.read(SAFETENSORS_HEADER_LEN_BYTES)
            if len(hdr_raw) != SAFETENSORS_HEADER_LEN_BYTES:
                raise ValueError(f"truncated safetensors header in {path}")
            header_len = struct.unpack("<Q", hdr_raw)[0]
            if (
                header_len == 0
                or header_len > SAFETENSORS_MAX_HEADER_BYTES
                or (SAFETENSORS_HEADER_LEN_BYTES + header_len) > file_size
            ):
                raise ValueError(f"invalid safetensors header size {header_len} (file_size={file_size}) in {path}")
            hdr_bytes = self._f.read(header_len)
            if len(hdr_bytes) != header_len:
                raise ValueError(f"truncated safetensors header payload in {path}")
            self.header = json.loads(hdr_bytes)
            self._data_offset = SAFETENSORS_HEADER_LEN_BYTES + header_len
            self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_COPY)
        except BaseException:
            self.close()
            raise

    def get(self, key: str) -> torch.Tensor:
        meta = self.header[key]
        start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        dt = _SAFETENSOR_DTYPES[meta["dtype"]]
        shape = meta["shape"]
        if not isinstance(shape, (list, tuple)) or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape):
            raise ValueError(f"Invalid safetensors shape {shape!r} for {key!r}")
        elem_size = torch.empty((), dtype=dt).element_size()
        expected_bytes = math.prod(shape) * elem_size
        if (
            start < 0
            or end < start
            or (self._data_offset + end) > len(self._mm)
            or (end - start) != expected_bytes
        ):
            raise ValueError(
                f"Invalid safetensors slice [{start}:{end}] (expected={expected_bytes}, d0={self._data_offset}, len={len(self._mm)}) for {key!r}"
            )
        if end == start:
            return torch.empty(shape, dtype=dt)
        mv = memoryview(self._mm)[self._data_offset + start : self._data_offset + end]
        try:
            return torch.frombuffer(mv, dtype=dt).reshape(shape).clone()
        finally:
            mv.release()

    def close(self) -> None:
        mm = getattr(self, "_mm", None)
        if mm is not None:
            self._mm = None
            mm.close()
        fh = getattr(self, "_f", None)
        if fh is not None:
            self._f = None
            try:
                fh.close()
            except OSError:
                pass


# ---- Pure PyTorch preprocessing & RoPE math (matches ComfyUI minimax.py / qwen3vl.py / qwen35.py / llama.py) ----

def load_image_tensor(path: str, width: int | None = None, height: int | None = None, crop: str = "disabled") -> torch.Tensor:
    """Load RGB image as [1, H, W, 3] float32 in [0, 1], optionally resized with Lanczos (matches ComfyUI)."""
    with Image.open(path) as raw_im:
        rw, rh = raw_im.size
        if rw <= 0 or rh <= 0 or (rw * rh) > MAX_REF_INPUT_PIXELS:
            raise ValueError(f"Image {path!r} ({rw}x{rh}) exceeds max {MAX_REF_INPUT_PIXELS} pixels")
        im = raw_im.convert("RGB")
    if width is not None and height is not None and (im.width != width or im.height != height):
        if crop == "center":
            old_aspect = im.width / im.height
            new_aspect = width / height
            if old_aspect > new_aspect:
                new_w = round(im.height * new_aspect)
                x0 = (im.width - new_w) // 2
                im = im.crop((x0, 0, x0 + new_w, im.height))
            elif old_aspect < new_aspect:
                new_h = round(im.width / new_aspect)
                y0 = (im.height - new_h) // 2
                im = im.crop((0, y0, im.width, y0 + new_h))
        im = im.resize((width, height), resample=Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.float32) / PIXEL_SCALE_NORM
    return torch.from_numpy(arr).unsqueeze(0)


def _compute_resized_hw(height: int, width: int) -> tuple[int, int]:
    factor = VIT_PATCH_SIZE * VIT_MERGE_SIZE
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > MAX_VISION_PIXELS:
        beta = math.sqrt((height * width) / MAX_VISION_PIXELS)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < MIN_VISION_PIXELS:
        beta = math.sqrt(MIN_VISION_PIXELS / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def process_image_patches(image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[1, H, W, 3] float32 in [0,1] -> (flatten_patches [N, 1536], grid_thw [1, 3]). Matches process_qwen2vl_images."""
    _, height, width, _ = image.shape
    img = image[0].permute(2, 0, 1).float()
    h_bar, w_bar = _compute_resized_hw(height, width)
    if h_bar == height and w_bar == width:
        img_resized = img
    else:
        img_resized = F.interpolate(img.unsqueeze(0), size=(h_bar, w_bar), mode="bilinear", align_corners=False).squeeze(0)
    mean = torch.tensor(QWEN_IMAGE_MEAN, dtype=torch.float32).view(RGB_CHANNELS, 1, 1)
    std = torch.tensor(QWEN_IMAGE_STD, dtype=torch.float32).view(RGB_CHANNELS, 1, 1)
    norm = (img_resized - mean) / std
    grid_h = h_bar // VIT_PATCH_SIZE
    grid_w = w_bar // VIT_PATCH_SIZE
    grid_thw = torch.tensor([[1, grid_h, grid_w]], dtype=torch.long)
    pv = norm.unsqueeze(0).repeat(VIT_TEMPORAL_PATCH, 1, 1, 1)
    patches = pv.reshape(
        1, VIT_TEMPORAL_PATCH, RGB_CHANNELS,
        grid_h // VIT_MERGE_SIZE, VIT_MERGE_SIZE, VIT_PATCH_SIZE,
        grid_w // VIT_MERGE_SIZE, VIT_MERGE_SIZE, VIT_PATCH_SIZE,
    )
    patches = patches.permute(*PATCH_PERMUTE_ORDER)
    flatten = patches.reshape(grid_h * grid_w, RGB_CHANNELS * VIT_TEMPORAL_PATCH * VIT_PATCH_SIZE * VIT_PATCH_SIZE)
    return flatten, grid_thw


def process_video_block_patches(frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[2, H, W, 3] float32 in [0,1] -> (flatten_patches [N, 1536], grid_thw [1, 3]). Matches minimax.process_video_block."""
    _, height, width, _ = frames.shape
    imgs = frames.permute(0, RGB_CHANNELS, 1, 2).float()
    h_bar, w_bar = _compute_resized_hw(height, width)
    if h_bar != height or w_bar != width:
        imgs = F.interpolate(imgs, size=(h_bar, w_bar), mode="bilinear", align_corners=False)
    mean = torch.tensor(QWEN_IMAGE_MEAN, dtype=torch.float32).view(1, RGB_CHANNELS, 1, 1)
    std = torch.tensor(QWEN_IMAGE_STD, dtype=torch.float32).view(1, RGB_CHANNELS, 1, 1)
    imgs = (imgs - mean) / std
    grid_h = h_bar // VIT_PATCH_SIZE
    grid_w = w_bar // VIT_PATCH_SIZE
    patches = imgs.reshape(
        1, VIT_TEMPORAL_PATCH, RGB_CHANNELS,
        grid_h // VIT_MERGE_SIZE, VIT_MERGE_SIZE, VIT_PATCH_SIZE,
        grid_w // VIT_MERGE_SIZE, VIT_MERGE_SIZE, VIT_PATCH_SIZE,
    )
    patches = patches.permute(*PATCH_PERMUTE_ORDER)
    flatten = patches.reshape(grid_h * grid_w, RGB_CHANNELS * VIT_TEMPORAL_PATCH * VIT_PATCH_SIZE * VIT_PATCH_SIZE)
    grid_thw = torch.tensor([[1, grid_h, grid_w]], dtype=torch.long)
    return flatten, grid_thw


def vit_pos_embed_interpolate(pos_embed_weight: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
    """Exact match to Qwen35VisionModel.fast_pos_embed_interpolate on host."""
    grid_thw_list = grid_thw.tolist()
    grid_ts = [int(r[0]) for r in grid_thw_list]
    grid_hs = [int(r[1]) for r in grid_thw_list]
    grid_ws = [int(r[2]) for r in grid_thw_list]
    idx_list: list[list[int]] = [[] for _ in range(BILINEAR_CORNERS)]
    weight_list: list[list[float]] = [[] for _ in range(BILINEAR_CORNERS)]
    side = VIT_POS_GRID_SIDE
    for _, h, w in grid_thw_list:
        h_idxs = torch.linspace(0, side - 1, h)
        w_idxs = torch.linspace(0, side - 1, w)
        h_fl = h_idxs.int()
        w_fl = w_idxs.int()
        h_cl = (h_fl + 1).clip(max=side - 1)
        w_cl = (w_fl + 1).clip(max=side - 1)
        dh = h_idxs - h_fl
        dw = w_idxs - w_fl
        bh = h_fl * side
        bhc = h_cl * side
        indices = [
            (bh[None].T + w_fl[None]).flatten(),
            (bh[None].T + w_cl[None]).flatten(),
            (bhc[None].T + w_fl[None]).flatten(),
            (bhc[None].T + w_cl[None]).flatten(),
        ]
        weights = [
            ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
            ((1 - dh)[None].T * dw[None]).flatten(),
            (dh[None].T * (1 - dw)[None]).flatten(),
            (dh[None].T * dw[None]).flatten(),
        ]
        for j in range(BILINEAR_CORNERS):
            idx_list[j].extend(indices[j].tolist())
            weight_list[j].extend(weights[j].tolist())
    idx_t = torch.tensor(idx_list, dtype=torch.long)
    wt_t = torch.tensor(weight_list, dtype=pos_embed_weight.dtype)
    pe = pos_embed_weight[idx_t] * wt_t[:, :, None]
    # Pairwise sum matches ComfyUI Qwen35VisionModel.fast_pos_embed_interpolate BF16 rounding exactly.
    pe_tl, pe_tr, pe_bl, pe_br = pe.unbind(0)
    patch_pe = (pe_tl + pe_tr + pe_bl + pe_br).split([h * w for h, w in zip(grid_hs, grid_ws)])
    out = []
    ms = VIT_MERGE_SIZE
    for pe_i, t, h, w in zip(patch_pe, grid_ts, grid_hs, grid_ws):
        pe_i = pe_i.repeat(t, 1)
        pe_i = pe_i.view(t, h // ms, ms, w // ms, ms, -1).permute(*POS_EMBED_PERMUTE_ORDER).flatten(0, BILINEAR_CORNERS)
        out.append(pe_i)
    return torch.cat(out, dim=0)


def _vit_rot_pos_cos_sin(grid_thw: torch.Tensor, head_dim: int = VIT_HEAD_DIM) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Qwen35VisionModel 2D RoPE cos/sin -> ([N, 1, head_dim], [N, 1, head_dim]) float32."""
    dim = head_dim // 2
    inv_freq = 1.0 / (VIT_ROPE_THETA ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    grid_list = grid_thw.tolist()
    max_hw = max(max(int(h), int(w)) for _, h, w in grid_list)
    freq_table = torch.outer(torch.arange(max_hw, dtype=torch.float32), inv_freq)
    total_tokens = sum(int(t * h * w) for t, h, w in grid_list)
    pos_ids = torch.empty((total_tokens, 2), dtype=torch.long)
    off = 0
    ms = VIT_MERGE_SIZE
    for t, h, w in grid_list:
        t, h, w = int(t), int(h), int(w)
        mh, mw = h // ms, w // ms
        br = torch.arange(mh)
        bc = torch.arange(mw)
        ir = torch.arange(ms)
        ic = torch.arange(ms)
        r_idx = (br[:, None, None, None] * ms + ir[None, None, :, None]).expand(mh, mw, ms, ms).reshape(-1)
        c_idx = (bc[None, :, None, None] * ms + ic[None, None, None, :]).expand(mh, mw, ms, ms).reshape(-1)
        coords = torch.stack((r_idx, c_idx), dim=-1)
        if t > 1:
            coords = coords.repeat(t, 1)
        pos_ids[off : off + coords.shape[0]] = coords
        off += coords.shape[0]
    rot = freq_table[pos_ids].flatten(1)
    emb = torch.cat((rot, rot), dim=-1)
    return emb.cos().unsqueeze(1), emb.sin().unsqueeze(1)


def vit_rot_pos_cos_sin_padded(grid_thw: torch.Tensor, n_pad: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Qwen35VisionModel 2D RoPE cos/sin padded to (1, 1, n_pad, VIT_HEAD_DIM_PAD=96)."""
    cos_u, sin_u = _vit_rot_pos_cos_sin(grid_thw, head_dim=VIT_HEAD_DIM)
    total_tokens = int(cos_u.shape[0])
    cos_pad = torch.zeros((1, 1, n_pad, VIT_HEAD_DIM_PAD), dtype=torch.float32)
    sin_pad = torch.zeros((1, 1, n_pad, VIT_HEAD_DIM_PAD), dtype=torch.float32)
    cos_pad[0, 0, :total_tokens, :VIT_HEAD_DIM] = cos_u.squeeze(1)
    sin_pad[0, 0, :total_tokens, :VIT_HEAD_DIM] = sin_u.squeeze(1)
    return cos_pad, sin_pad


def make_rotate_half_matrix(head_dim_pad: int, active_dim: int) -> torch.Tensor:
    """J such that x @ J = [-x2, x1, 0_tail] over active_dim (exact +/-1 in BF16/FP32)."""
    half = active_dim // 2
    j = torch.zeros((head_dim_pad, head_dim_pad), dtype=torch.float32)
    for c in range(half):
        j[c + half, c] = -1.0
        j[c, c + half] = 1.0
    return j


def build_qwen2vl_mrope_position_ids(embeds_info: list[dict[str, Any]], seq_len: int) -> torch.Tensor | None:
    """Exact match to comfy.text_encoders.qwen_vl.qwen2vl_mrope_position_ids -> [3, seq_len] or None."""
    position_ids = None
    offset = 0
    for e in embeds_info:
        if e.get("type") == "image":
            grid = e["grid"]
            start = int(e["index"])
            if position_ids is None:
                position_ids = torch.zeros((MROPE_AXES, seq_len), dtype=torch.float32)
                position_ids[:, :start] = torch.arange(0, start, dtype=torch.float32)
            size = int(e["size"])
            end = size + start
            len_max = int(grid.max()) // 2
            start_next = len_max + start
            position_ids[:, end:] = torch.arange(
                start_next + offset, start_next + (seq_len - end) + offset, dtype=torch.float32
            )
            position_ids[0, start:end] = start + offset
            max_h = int(grid[0][1]) // 2
            position_ids[1, start:end] = (
                torch.arange(start + offset, start + max_h + offset, dtype=torch.float32)
                .unsqueeze(1)
                .repeat(1, math.ceil((end - start) / max_h))
                .flatten(0)[: end - start]
            )
            max_w = int(grid[0][2]) // 2
            position_ids[2, start:end] = (
                torch.arange(start + offset, start + max_w + offset, dtype=torch.float32)
                .unsqueeze(0)
                .repeat(math.ceil((end - start) / max_w), 1)
                .flatten(0)[: end - start]
            )
            offset += len_max - (end - start)
    return position_ids


def build_lm_rope_cos_sin(position_ids: torch.Tensor | None, seq_len: int, seq_pad: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Qwen3-VL interleaved mRoPE (3-axis) or 1D RoPE cos/sin -> [1, 1, seq_pad, 128] float32."""
    if position_ids is None:
        pos = torch.arange(0, seq_len, dtype=torch.float32).unsqueeze(0)
    else:
        pos = position_ids.float()
    inv_freq = 1.0 / (LM_ROPE_THETA ** (torch.arange(0, LM_HEAD_DIM, 2, dtype=torch.float32) / LM_HEAD_DIM))
    inv_exp = inv_freq[None, :, None].expand(pos.shape[0], -1, 1)
    pos_exp = pos[:, None, :]
    freqs = (inv_exp @ pos_exp).transpose(1, 2)
    if pos.shape[0] > 1:
        freqs_inter = freqs[0].clone()
        for axis_idx, offset in ((1, 1), (2, 2)):
            length = LM_ROPE_DIMS[axis_idx] * MROPE_STRIDE
            idx = slice(offset, length, MROPE_STRIDE)
            freqs_inter[..., idx] = freqs[axis_idx, ..., idx]
        emb = torch.cat((freqs_inter, freqs_inter), dim=-1)
    else:
        emb = torch.cat((freqs[0], freqs[0]), dim=-1)

    cos = torch.ones((1, 1, seq_pad, LM_HEAD_DIM), dtype=torch.float32)
    sin = torch.zeros((1, 1, seq_pad, LM_HEAD_DIM), dtype=torch.float32)
    cos[0, 0, :seq_len] = emb.cos()
    sin[0, 0, :seq_len] = emb.sin()
    return cos, sin


def token_tags_from_embeds_info(seq_len: int, embeds_info: list[dict[str, Any]]) -> torch.Tensor:
    """Exact match to minimax.token_tags_from_embeds_info: 0 on vision spans (incl. start/end), 1 on text."""
    tags = torch.ones(seq_len, dtype=torch.long)
    for e in embeds_info:
        if e.get("type") == "image":
            tags[max(0, int(e["index"]) - 1) : int(e["index"]) + int(e["size"]) + 1] = 0
    return tags


def gate_stats_fp64(ref: torch.Tensor, got: torch.Tensor) -> dict[str, float]:
    """Hub-standard FP64 3-metric gate: (pcc, scale, resid_post, disc) + max_abs / rmse."""
    a = ref.double().flatten()
    b = got.double().flatten()
    if a.numel() != b.numel():
        raise ValueError(f"shape mismatch: ref {tuple(ref.shape)} vs got {tuple(got.shape)}")
    am = a - a.mean()
    bm = b - b.mean()
    d = am.norm() * bm.norm()
    pcc = float((am @ bm) / d) if d > 0 else float("nan")
    bb = float(b @ b)
    scale = float((a @ b) / bb) if bb > 0 else float("nan")
    na = float(a.norm())
    resid_post = float((a - scale * b).norm() / na) if na > 0 else float("nan")
    disc = float(abs(1.0 - scale) / (1.0 - pcc)) if (pcc < 1.0) else float("inf")
    diff = (a - b).abs()
    return {
        "pcc": pcc,
        "scale": scale,
        "resid_post": resid_post,
        "disc": disc,
        "max_abs": float(diff.max().item()),
        "rmse": float(diff.pow(2).mean().sqrt().item()),
        "n": int(a.numel()),
    }


def dram_mib(device) -> dict[str, float]:
    """Query DRAM allocation on ttnn 0.81.1 MeshDevice."""
    try:
        mv = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
        nb = int(getattr(mv, "num_banks", DEFAULT_DRAM_BANKS))
        alloc = float(getattr(mv, "total_bytes_allocated_per_bank", 0)) * nb / MIB_BYTES
        free = float(getattr(mv, "total_bytes_free_per_bank", 0)) * nb / MIB_BYTES
        return {"allocated_mib": round(alloc, 1), "free_mib": round(free, 1)}
    except Exception:
        return {}


def _validate_card2_config(vit_device: str, attn_bf16: bool, tp: int = 1) -> None:
    """Validate ViT placement and LM attention precision against the per-card DRAM budget."""
    if tp not in VALID_QWEN_TP_SIZES:
        raise ValueError(f"Unsupported tp={tp}; expected one of {VALID_QWEN_TP_SIZES}")
    if vit_device not in VALID_VIT_DEVICES:
        raise ValueError(f"Unsupported vit_device {vit_device!r}; expected one of {VALID_VIT_DEVICES}")
    if tp == 1 and vit_device == "card" and attn_bf16:
        raise ValueError(
            "attn_bf16=True requires vit_device='cpu' on tp=1 so freed ViT DRAM (~2.46 GiB) fits all-50 Attention BF16 safely"
        )


class _CpuQwen3VLVision:
    """Bit-exact PyTorch FP32 host ViT (27L + 4 mergers, ~2.2 GiB RAM, 0 Card 2 DRAM).

    Eliminates ttnn.layer_norm FP32 rsqrt drift across high-gain ViT blocks (blk 09/26) and
    frees ~2.46 GiB of Card 2 DRAM for all-50-layer LM Attention BF16 promotion.
    """

    def __init__(self, st: MmapSafetensors):
        self.vit_dim = VIT_DIM
        self.vit_heads = VIT_HEADS
        self.vit_head_dim = VIT_HEAD_DIM
        self.vit_merge_dim = VIT_MERGE_DIM
        self.vit_eps = VIT_EPS
        self.deepstack_layers = VIT_DEEPSTACK_LAYERS
        self.pos_embed_w = st.get("visual.pos_embed.weight")  # native BF16 for exact ComfyUI pos_embed
        self.patch_w = st.get("visual.patch_embed.proj.weight").reshape(VIT_DIM, -1).float().contiguous()
        self.patch_b = st.get("visual.patch_embed.proj.bias").float().contiguous()
        self.blocks: list[dict[str, torch.Tensor]] = []
        for i in range(VIT_LAYERS):
            p = f"visual.blocks.{i}."
            self.blocks.append({
                "n1_w": st.get(p + "norm1.weight").float().contiguous(),
                "n1_b": st.get(p + "norm1.bias").float().contiguous(),
                "n2_w": st.get(p + "norm2.weight").float().contiguous(),
                "n2_b": st.get(p + "norm2.bias").float().contiguous(),
                "qkv_w": st.get(p + "attn.qkv.weight").float().contiguous(),
                "qkv_b": st.get(p + "attn.qkv.bias").float().contiguous(),
                "proj_w": st.get(p + "attn.proj.weight").float().contiguous(),
                "proj_b": st.get(p + "attn.proj.bias").float().contiguous(),
                "fc1_w": st.get(p + "mlp.linear_fc1.weight").float().contiguous(),
                "fc1_b": st.get(p + "mlp.linear_fc1.bias").float().contiguous(),
                "fc2_w": st.get(p + "mlp.linear_fc2.weight").float().contiguous(),
                "fc2_b": st.get(p + "mlp.linear_fc2.bias").float().contiguous(),
            })
        self.merger: dict[str, torch.Tensor] = {
            "n_w": st.get("visual.merger.norm.weight").float().contiguous(),
            "n_b": st.get("visual.merger.norm.bias").float().contiguous(),
            "fc1_w": st.get("visual.merger.linear_fc1.weight").float().contiguous(),
            "fc1_b": st.get("visual.merger.linear_fc1.bias").float().contiguous(),
            "fc2_w": st.get("visual.merger.linear_fc2.weight").float().contiguous(),
            "fc2_b": st.get("visual.merger.linear_fc2.bias").float().contiguous(),
        }
        self.deepstack: list[dict[str, torch.Tensor]] = []
        for k in range(len(VIT_DEEPSTACK_LAYERS)):
            dp = f"visual.deepstack_merger_list.{k}."
            self.deepstack.append({
                "n_w": st.get(dp + "norm.weight").float().contiguous(),
                "n_b": st.get(dp + "norm.bias").float().contiguous(),
                "fc1_w": st.get(dp + "linear_fc1.weight").float().contiguous(),
                "fc1_b": st.get(dp + "linear_fc1.bias").float().contiguous(),
                "fc2_w": st.get(dp + "linear_fc2.weight").float().contiguous(),
                "fc2_b": st.get(dp + "linear_fc2.bias").float().contiguous(),
            })

    @torch.inference_mode()
    def encode(
        self, flatten_patches: torch.Tensor, grid_thw: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run exact FP32 ViT + main merger + 3 DeepStack mergers matching ComfyUI Qwen3VLVisionModel."""
        n_real = int(flatten_patches.shape[0])
        x = F.linear(flatten_patches.float(), self.patch_w, self.patch_b) + vit_pos_embed_interpolate(
            self.pos_embed_w, grid_thw
        )
        cos, sin = _vit_rot_pos_cos_sin(grid_thw, head_dim=self.vit_head_dim)
        half = self.vit_head_dim // 2
        vit_scale = self.vit_head_dim ** -0.5
        ds_map = {layer_idx: ds_i for ds_i, layer_idx in enumerate(self.deepstack_layers)}
        ds_out: list[torch.Tensor] = []

        for i, b in enumerate(self.blocks):
            h = F.layer_norm(x, (self.vit_dim,), b["n1_w"], b["n1_b"], eps=self.vit_eps)
            qkv = F.linear(h, b["qkv_w"], b["qkv_b"])
            q, k, v = (
                qkv.reshape(n_real, QKV_PARTS, self.vit_heads, self.vit_head_dim).permute(*QKV_UNBIND_PERMUTE).unbind(0)
            )
            qr = q * cos + torch.cat((-q[..., half:], q[..., :half]), dim=-1) * sin
            kr = k * cos + torch.cat((-k[..., half:], k[..., :half]), dim=-1) * sin
            ao = (
                F.scaled_dot_product_attention(
                    qr.transpose(0, 1).unsqueeze(0),
                    kr.transpose(0, 1).unsqueeze(0),
                    v.transpose(0, 1).unsqueeze(0),
                    is_causal=False,
                    scale=vit_scale,
                )
                .squeeze(0)
                .transpose(0, 1)
                .reshape(n_real, self.vit_dim)
            )
            x2 = x + F.linear(ao, b["proj_w"], b["proj_b"])
            h2 = F.layer_norm(x2, (self.vit_dim,), b["n2_w"], b["n2_b"], eps=self.vit_eps)
            fc1 = F.linear(h2, b["fc1_w"], b["fc1_b"])
            x = x2 + F.linear(F.gelu(fc1, approximate="tanh"), b["fc2_w"], b["fc2_b"])
            if i in ds_map:
                m = self.deepstack[ds_map[i]]
                xm = F.layer_norm(
                    x.reshape(-1, self.vit_merge_dim), (self.vit_merge_dim,), m["n_w"], m["n_b"], eps=self.vit_eps
                )
                ds_out.append(F.linear(F.gelu(F.linear(xm, m["fc1_w"], m["fc1_b"])), m["fc2_w"], m["fc2_b"]).to(torch.bfloat16))

        m = self.merger
        xn = F.layer_norm(x, (self.vit_dim,), m["n_w"], m["n_b"], eps=self.vit_eps).reshape(-1, self.vit_merge_dim)
        merged = F.linear(F.gelu(F.linear(xn, m["fc1_w"], m["fc1_b"])), m["fc2_w"], m["fc2_b"]).to(torch.bfloat16)
        return merged, ds_out


class OnCardMiniMaxQwen3VL:
    """50-layer Qwen3-VL-32B LM on 1x P150 (card 2) + exact FP32 ViT (host CPU default or card fallback)."""

    def __init__(
        self,
        device,
        ckpt_path: str = DEFAULT_CKPT,
        tokenizer_dir: str = DEFAULT_TOKENIZER_DIR,
        lm_weight_dtype=ttnn.bfloat8_b,
        vit_fp32: bool = True,
        fidelity: str = DEFAULT_LM_FIDELITY,
        fp32_acc: bool = True,
        bf16_layers: tuple[int, ...] = DEFAULT_BF16_LM_LAYERS,
        fuse_swiglu: bool = True,
        verbose: bool = True,
        vit_device: str = DEFAULT_VIT_DEVICE,
        attn_bf16: bool | None = None,
        tp: int = 1,
        ccl_num_links: int = DEFAULT_QWEN_CCL_LINKS,
        use_fused_add_rmsnorm: bool = False,
        use_fused_gqa_qkv_nrs: bool = False,
    ):
        if attn_bf16 is None:
            attn_bf16 = DEFAULT_ATTN_BF16 if (vit_device == "cpu" or tp >= 4) else False
        _validate_card2_config(vit_device, attn_bf16, tp=tp)

        self.device = device
        self.tp = tp
        self.lm_heads_local = LM_HEADS // tp
        self.lm_kv_heads_local = LM_KV_HEADS // tp
        self.vit_heads_local = VIT_HEADS // tp
        self.ccl_num_links = ccl_num_links
        self.use_fused_add_rmsnorm = use_fused_add_rmsnorm
        self.use_fused_gqa_qkv_nrs = use_fused_gqa_qkv_nrs
        self.bh_kernels = None
        if use_fused_add_rmsnorm or use_fused_gqa_qkv_nrs or (vit_device == "card" and vit_fp32):
            from h3_bh_kernels import H3BlackholeKernels

            self.bh_kernels = H3BlackholeKernels(device, dim=LM_DIM, eps=LM_EPS)
        self.ckpt_path = ckpt_path
        self.lm_weight_dtype = lm_weight_dtype
        self.vit_device = vit_device
        self.vit_fp32 = vit_fp32
        self.vit_dtype = ttnn.float32 if vit_fp32 else ttnn.bfloat16
        self.fidelity = fidelity
        self.fp32_acc = fp32_acc
        self.bf16_layers = frozenset(bf16_layers)
        self.attn_bf16 = attn_bf16
        self.fuse_swiglu = fuse_swiglu
        self.verbose = verbose
        self.grid = device.compute_with_storage_grid_size()

        self.kc_mm = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=getattr(ttnn.MathFidelity, fidelity),
            math_approx_mode=False,
            fp32_dest_acc_en=fp32_acc,
            packer_l1_acc=True,
        )
        self.kc_exact = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.kc_mlp_hifi2 = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.kc_sdpa = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        )
        self.kc_vit_sdpa = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        )
        self.kc_vit_split_hi = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi3,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.kc_vit_split_lo = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.kc_vit_split = self.kc_vit_split_hi
        self.kc_vit_sm = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        )

        sb_h, sb_w = MM_SUBBLOCK_FP32 if fp32_acc else MM_SUBBLOCK_BF16
        self.mm_cfg = ttnn.MinimalMatmulConfig(
            M_block_size=MM_BLOCK_SIZE,
            K_block_size=MM_BLOCK_SIZE,
            N_block_size=MM_BLOCK_SIZE,
            subblock_h=sb_h,
            subblock_w=sb_w,
            compute_with_storage_grid_size=self.grid,
        )
        self.mm_cfg_exact = ttnn.MinimalMatmulConfig(
            M_block_size=MM_BLOCK_SIZE,
            K_block_size=MM_BLOCK_SIZE,
            N_block_size=MM_BLOCK_SIZE,
            subblock_h=MM_SUBBLOCK_FP32[0],
            subblock_w=MM_SUBBLOCK_FP32[1],
            compute_with_storage_grid_size=self.grid,
        )
        self.mm_cfg_small_m = ttnn.MinimalMatmulConfig(
            M_block_size=QWEN_LM_SMALL_M_BLK,
            K_block_size=MM_BLOCK_SIZE,
            N_block_size=MM_BLOCK_SIZE,
            subblock_h=MM_SUBBLOCK_FP32[0],
            subblock_w=MM_SUBBLOCK_FP32[1],
            compute_with_storage_grid_size=self.grid,
        )
        self.mm_cfg_long = ttnn.MinimalMatmulConfig(
            M_block_size=QWEN_LM_LONG_M_BLK,
            K_block_size=QWEN_LM_LONG_K_BLK,
            N_block_size=QWEN_LM_LONG_N_BLK,
            subblock_h=MM_SUBBLOCK_FP32[0],
            subblock_w=MM_SUBBLOCK_FP32[1],
            compute_with_storage_grid_size=self.grid,
        )
        self.mm_cfg_long_mlp = ttnn.MinimalMatmulConfig(
            M_block_size=QWEN_LM_LONG_M_BLK,
            K_block_size=QWEN_LM_LONG_K_BLK,
            N_block_size=QWEN_LM_LONG_MLP_N_BLK,
            subblock_h=MM_SUBBLOCK_FP32[0],
            subblock_w=MM_SUBBLOCK_FP32[1],
            compute_with_storage_grid_size=self.grid,
        )
        self.mm_cfg_neg_gu_32 = ttnn.MinimalMatmulConfig(
            M_block_size=1,
            K_block_size=QWEN_LM_NEG_GU_M32_K,
            N_block_size=QWEN_LM_NEG_GU_M32_N,
            subblock_h=1,
            subblock_w=QWEN_LM_NEG_GU_M32_SW,
            compute_with_storage_grid_size=self.grid,
        )
        self.mm_cfg_neg_gu_64 = ttnn.MinimalMatmulConfig(
            M_block_size=QWEN_LM_NEG_GU_M64_M,
            K_block_size=QWEN_LM_NEG_GU_M32_K,
            N_block_size=QWEN_LM_NEG_GU_M32_N,
            subblock_h=QWEN_LM_NEG_GU_M64_M,
            subblock_w=QWEN_LM_NEG_GU_M64_SW,
            compute_with_storage_grid_size=self.grid,
        )
        self.neg_core_grid = ttnn.CoreGrid(y=self.grid.y, x=self.grid.x)
        self._neg_1d_pcs: dict[tuple[str, int], Any] = {}
        self._neg_rms_cfgs: dict[int, tuple[Any, Any]] = {}
        if self.tp == QWEN_TP4 and self.grid.x >= QWEN_LM_NEG_1D_GRID_100[0] and self.grid.y >= QWEN_LM_NEG_1D_GRID_100[1]:
            qkv_nt = (LM_QKV_DIM // self.tp) // TILE_SIZE
            wo_nt = LM_DIM // TILE_SIZE
            gu_nt = (2 * LM_FFN // self.tp) // TILE_SIZE
            dn_nt = LM_DIM // TILE_SIZE
            for m_neg in (TILE_SIZE, QWEN_LM_NEG_MATMUL_THRESH):
                mt = m_neg // TILE_SIZE
                for op_k, nt, g_xy in (
                    ("qkv", qkv_nt, QWEN_LM_NEG_1D_GRID_80),
                    ("wo", wo_nt, QWEN_LM_NEG_1D_GRID_80),
                    ("gu", gu_nt, QWEN_LM_NEG_1D_GRID_100),
                    ("dn", dn_nt, QWEN_LM_NEG_1D_GRID_80),
                ):
                    nc = g_xy[0] * g_xy[1]
                    if (nt % nc) == 0:
                        pc_n = nt // nc
                        sub_w = min(QWEN_LM_NEG_1D_MAX_DST // mt, pc_n)
                        while sub_w > 1 and (pc_n % sub_w) != 0:
                            sub_w -= 1
                        self._neg_1d_pcs[(op_k, m_neg)] = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                            compute_with_storage_grid_size=g_xy,
                            in0_block_w=QWEN_LM_NEG_1D_IN0_BLK_W,
                            out_subblock_h=mt,
                            out_subblock_w=sub_w,
                            per_core_M=mt,
                            per_core_N=pc_n,
                            fuse_batch=True,
                            fused_activation=None,
                            mcast_in0=True,
                        )
            rx, ry = QWEN_LM_NEG_RMS_GRID
            rnc = rx * ry
            if self.grid.x >= rx and self.grid.y >= ry and (LM_DIM % (rnc * TILE_SIZE)) == 0:
                rms_crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(rx - 1, ry - 1))})
                w_per_core = LM_DIM // rnc
                for m_neg in (TILE_SIZE, QWEN_LM_NEG_MATMUL_THRESH):
                    mt = m_neg // TILE_SIZE
                    sh_mc = ttnn.MemoryConfig(
                        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                        ttnn.BufferType.L1,
                        ttnn.ShardSpec(rms_crs, (m_neg, w_per_core), ttnn.ShardOrientation.ROW_MAJOR),
                    )
                    rn_pc = ttnn.LayerNormShardedMultiCoreProgramConfig(
                        compute_with_storage_grid_size=(rx, ry),
                        subblock_w=1,
                        block_h=mt,
                        block_w=w_per_core // TILE_SIZE,
                        inplace=False,
                    )
                    self._neg_rms_cfgs[m_neg] = (sh_mc, rn_pc)
        self._vit_grid_dev_cache: OrderedDict[tuple[tuple[int, ...], ...], tuple[Any, Any, Any]] = OrderedDict()
        self._neg_trace_cache: dict[str, Any] | None = None
        self._vit_trace_cache: dict[str, Any] | None = None
        self._vit_use_fused_fp32 = bool(vit_device == "card" and vit_fp32 and self.bh_kernels is not None)
        self._rs_sems: list[list] = []
        self._rs_bar_sems: list = []
        self._rs_bufs: dict[tuple, list] = {}
        self._ag_bufs: dict[tuple, Any] = {}
        self._use_sp_ring = bool(
            self.tp == QWEN_TP4
            and hasattr(ttnn, "create_global_semaphore")
            and hasattr(ttnn.experimental, "reduce_scatter_minimal_async")
            and hasattr(ttnn.experimental, "reduce_scatter_minimal_async_create_intermediate_buffer")
            and hasattr(ttnn.experimental, "high_bw_all_gather")
        )
        if self._use_sp_ring:
            all_cores = ttnn.CoreRangeSet(
                {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(int(self.grid.x) - 1, int(self.grid.y) - 1))}
            )
            self._rs_sems = [
                [ttnn.create_global_semaphore(self.device, all_cores, 0) for _ in range(QWEN_RS_CONTIG_SEM_COUNT)]
                for _ in range(QWEN_RS_PINGPONG_DEPTH)
            ]
            self._rs_bar_sems = [
                ttnn.create_global_semaphore(self.device, all_cores, 0) for _ in range(QWEN_RS_PINGPONG_DEPTH)
            ]
            ttnn.synchronize_device(self.device)

        self.tokenizer = Qwen2Tokenizer.from_pretrained(tokenizer_dir)
        self.embed_tokens: torch.Tensor | None = None
        self.cpu_vit: _CpuQwen3VLVision | None = None
        self.vit_pos_embed: torch.Tensor | None = None
        self.vit_patch_w = None
        self.vit_patch_b = None
        self.vit_blocks: list[dict[str, Any]] = []
        self.vit_merger: dict[str, Any] = {}
        self.vit_deepstack: list[dict[str, Any]] = []
        self.lm_layers: list[dict[str, Any]] = []
        self.vit_jrot = None
        self.lm_jrot = None
        self.load_s = 0.0
        # 0-DRAM host-RAM LRU cache for merged + 3x DeepStack ViT outputs (bit-exact across prompt edits)
        self._vit_host_cache: OrderedDict[bytes, tuple[torch.Tensor, list[torch.Tensor]]] = OrderedDict()
        self._vit_host_lock = threading.Lock()
        self._vit_media_cache: OrderedDict[bytes, list[tuple[bytes, torch.Tensor]]] = OrderedDict()
        self._vit_media_lock = threading.Lock()
        self._vit_cache_hits = 0
        self._vit_cache_misses = 0
        self._vit_nvme_cache = self._init_vit_nvme_cache()
        self._vit_nvme_hits = 0
        # 1-slot causal prefix KV + hidden cache (bit-exact Neg LM & repeated-image suffix acceleration)
        self._prefix_kv_cache: dict[str, Any] | None = None
        self._prefix_kv_hits = 0

        try:
            self._load()
        except BaseException:
            self.close()
            raise

    def _put(self, t: torch.Tensor, dtype=ttnn.bfloat16):
        if self.tp == 1:
            if dtype == ttnn.float32:
                t = t.float()
            return ttnn.from_torch(
                t.contiguous(),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        t_host = t.float().contiguous() if dtype == ttnn.float32 else t.to(torch.bfloat16).contiguous()
        tt = ttnn.from_torch(
            t_host,
            dtype=ttnn.bfloat16 if dtype == ttnn.bfloat8_b else dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.device),
        )
        if dtype == ttnn.bfloat8_b:
            t8 = ttnn.typecast(tt, ttnn.bfloat8_b)
            ttnn.deallocate(tt)
            return t8
        return tt

    def _put_sharded(self, parts: list[torch.Tensor], dtype=ttnn.bfloat16):
        if self.tp == 1:
            p0 = parts[0]
            if p0.ndim == 2 and p0.shape[0] == 1:
                p0 = p0.reshape(1, 1, 1, p0.shape[1])
            return self._put(p0, dtype)
        stacked = torch.stack(
            [p.float().unsqueeze(0) if dtype == ttnn.float32 else p.to(torch.bfloat16).unsqueeze(0) for p in parts],
            dim=0,
        ).contiguous()
        tt = ttnn.from_torch(
            stacked,
            dtype=ttnn.bfloat16 if dtype == ttnn.bfloat8_b else dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(self.device, dim=0),
        )
        if dtype == ttnn.bfloat8_b:
            t8 = ttnn.typecast(tt, ttnn.bfloat8_b)
            ttnn.deallocate(tt)
            return t8
        return tt

    def _put_sp(self, t_4d: torch.Tensor, dtype=ttnn.bfloat16):
        """Shard a [1, 1, S, D] tensor across dim=2 onto the (1, 4) MeshDevice for Sequence Parallel LM."""
        mapper = (
            ttnn.ShardTensor2dMesh(self.device, mesh_shape=(1, self.tp), dims=(None, 2))
            if hasattr(ttnn, "ShardTensor2dMesh")
            else ttnn.ShardTensorToMesh(self.device, dim=2)
        )
        t_host = t_4d.float().contiguous() if dtype == ttnn.float32 else t_4d.to(torch.bfloat16).contiguous()
        return ttnn.from_torch(
            t_host,
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mapper,
        )

    def _clear_sp_bufs(self) -> None:
        for slot_list in getattr(self, "_rs_bufs", {}).values():
            for ib, ob, pb in slot_list:
                for _t in (ib, ob, pb):
                    if _t is not None:
                        try:
                            ttnn.deallocate(_t)
                        except Exception:
                            pass
        if hasattr(self, "_rs_bufs"):
            self._rs_bufs.clear()
        for buf in getattr(self, "_ag_bufs", {}).values():
            if buf is not None:
                try:
                    ttnn.deallocate(buf)
                except Exception:
                    pass
        if hasattr(self, "_ag_bufs"):
            self._ag_bufs.clear()

    def _release_rs(self, t) -> None:
        if t is None:
            return
        t_id = id(t)
        t_addr = t.buffer_address() if hasattr(t, "buffer_address") else None
        for slot_list in self._rs_bufs.values():
            for _ib, ob, _pb in slot_list:
                if id(ob) == t_id or (
                    t_addr is not None and hasattr(ob, "buffer_address") and ob.buffer_address() == t_addr
                ):
                    return
        ttnn.deallocate(t)

    def _release_ag(self, t) -> None:
        if t is None:
            return
        t_id = id(t)
        t_addr = t.buffer_address() if hasattr(t, "buffer_address") else None
        for buf in self._ag_bufs.values():
            if id(buf) == t_id or (
                t_addr is not None and hasattr(buf, "buffer_address") and buf.buffer_address() == t_addr
            ):
                return
        ttnn.deallocate(t)

    def _reduce_scatter_sp(self, x, slot: int = 0):
        in_shape = tuple(int(v) for v in x.shape)
        out_shape = (in_shape[0], in_shape[1], in_shape[2] // self.tp, in_shape[-1])
        key = (in_shape, x.dtype)
        slot_list = self._rs_bufs.get(key)
        if slot_list is None:
            while len(self._rs_bufs) >= QWEN_RS_BUF_CACHE_MAX:
                old_k, old_slots = next(iter(self._rs_bufs.items()))
                del self._rs_bufs[old_k]
                for ib, ob, pb in old_slots:
                    ttnn.deallocate(ib)
                    ttnn.deallocate(ob)
                    ttnn.deallocate(pb)
            slot_list = []
            for _ in range(QWEN_RS_PINGPONG_DEPTH):
                ic_pair = ttnn.experimental.reduce_scatter_minimal_async_create_intermediate_buffer(
                    x, 2, cluster_axis=1, topology=ttnn.Topology.Ring
                )
                out_b = ttnn.empty(
                    out_shape,
                    dtype=x.dtype,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                slot_list.append((ic_pair[0], out_b, ic_pair[1]))
            ttnn.synchronize_device(self.device)
            self._rs_bufs[key] = slot_list
        s_idx = slot % QWEN_RS_PINGPONG_DEPTH
        inter_b, out_b, pen_b = slot_list[s_idx]
        return ttnn.experimental.reduce_scatter_minimal_async(
            x,
            dim=2,
            multi_device_global_semaphore=self._rs_sems[s_idx],
            barrier_semaphore=self._rs_bar_sems[s_idx],
            persistent_output_buffers=[inter_b, out_b, pen_b],
            num_links=self.ccl_num_links,
            topology=ttnn.Topology.Ring,
            cluster_axis=1,
            num_workers_per_link=QWEN_RS_CONTIG_NUM_WORKERS,
            num_buffers_per_channel=QWEN_RS_CONTIG_BUFFERS_PER_CHANNEL,
            chunks_per_sync=QWEN_RS_CONTIG_CHUNKS_PER_SYNC,
        )

    def _all_gather_sp(self, x):
        out_shape = (int(x.shape[0]), int(x.shape[1]), int(x.shape[2]) * self.tp, int(x.shape[-1]))
        key = (out_shape, x.dtype)
        buf = self._ag_bufs.get(key)
        if buf is None:
            while len(self._ag_bufs) >= QWEN_AG_BUF_CACHE_MAX:
                old_k, old_b = next(iter(self._ag_bufs.items()))
                del self._ag_bufs[old_k]
                ttnn.deallocate(old_b)
            buf = ttnn.empty(
                out_shape,
                dtype=x.dtype,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self._ag_bufs[key] = buf
        ttnn.experimental.high_bw_all_gather(
            x, 2, output_tensor=buf, cluster_axis=1, num_links=self.ccl_num_links
        )
        return buf

    def _vit_split_pair(self, a):
        """Split FP32 tensor into (ah_bf16, al_bf16) via single-pass L1 Blackhole kernel when available."""
        if self.bh_kernels is not None:
            return self.bh_kernels.vit_split_bf16_pair(a)
        ah_b = ttnn.typecast(a, ttnn.bfloat16)
        ah = ttnn.typecast(ah_b, ttnn.float32)
        al = ttnn.subtract(a, ah)
        ttnn.deallocate(ah)
        al_b = ttnn.typecast(al, ttnn.bfloat16)
        ttnn.deallocate(al)
        return ah_b, al_b

    def _vit_split_mm(self, a, b_bf16):
        """Exact FP32 activation x BF16 weight matmul via 2D-flattened ttnn.matmul (zero minimal_matmul LTO JIT!)."""
        ah_b, al_b = self._vit_split_pair(a)
        orig_shape = tuple(int(v) for v in ah_b.shape)
        flat_m = len(orig_shape) == TENSOR_4D_RANK and orig_shape[1] > 1
        if flat_m:
            bsz, s_len, k_dim = orig_shape[1], orig_shape[2], orig_shape[-1]
            ah_2d = ttnn.reshape(ah_b, (1, 1, bsz * s_len, k_dim))
            al_2d = ttnn.reshape(al_b, (1, 1, bsz * s_len, k_dim))
        else:
            ah_2d, al_2d = ah_b, al_b
        o1 = ttnn.matmul(ah_2d, b_bf16, dtype=ttnn.float32, compute_kernel_config=self.kc_vit_split_hi)
        ttnn.deallocate(ah_b)
        o2 = ttnn.matmul(al_2d, b_bf16, dtype=ttnn.float32, compute_kernel_config=self.kc_vit_split_lo)
        ttnn.deallocate(al_b)
        out = ttnn.add(o1, o2)
        ttnn.deallocate(o1)
        ttnn.deallocate(o2)
        if flat_m:
            out = ttnn.reshape(out, (1, bsz, s_len, int(out.shape[-1])))
        return out

    def _vit_split_mm_fp32(self, a, b, *, b_pair=None):
        """Exact FP32 x FP32 matmul via ah@bh (HiFi3) + ah@bl (HiFi2) + al@bh (HiFi2) in FP32 dest."""
        ah_b, al_b = self._vit_split_pair(a)
        own_b = b_pair is None
        bh_b, bl_b = self._vit_split_pair(b) if own_b else b_pair
        s1 = ttnn.matmul(ah_b, bh_b, dtype=ttnn.float32, compute_kernel_config=self.kc_vit_split_hi)
        s2 = ttnn.matmul(ah_b, bl_b, dtype=ttnn.float32, compute_kernel_config=self.kc_vit_split_lo)
        s3 = ttnn.matmul(al_b, bh_b, dtype=ttnn.float32, compute_kernel_config=self.kc_vit_split_lo)
        ttnn.deallocate(ah_b)
        ttnn.deallocate(al_b)
        if own_b:
            ttnn.deallocate(bh_b)
            ttnn.deallocate(bl_b)
        s12 = ttnn.add(s1, s2)
        ttnn.deallocate(s1)
        ttnn.deallocate(s2)
        out = ttnn.add(s12, s3)
        ttnn.deallocate(s12)
        ttnn.deallocate(s3)
        return out

    def _vit_mm(self, a, b, bias=None, all_reduce: bool = False, res=None):
        """Exact split_mm for FP32 ViT (BF16 weights -> ~0.31 GiB/card at TP=4), optional TP all_reduce + bias + res."""
        if self.vit_fp32:
            out = self._vit_split_mm(a, b)
            if all_reduce and self.tp > 1:
                g = ttnn.all_gather(out, dim=0, cluster_axis=1)
                ttnn.deallocate(out)
                if self.tp == QWEN_TP4 and self.bh_kernels is not None:
                    out = self.bh_kernels.vit_sum4_bias_res_fp32(g, bias, res)
                    ttnn.deallocate(g)
                    return out
                b_len = int(g.shape[1])
                s_len = int(g.shape[2])
                w_dim = int(g.shape[-1])
                parts = [ttnn.slice(g, [c, 0, 0, 0], [c + 1, b_len, s_len, w_dim]) for c in range(self.tp)]
                ttnn.deallocate(g)
                if self.tp == QWEN_TP4:
                    p01 = ttnn.add(parts[0], parts[1])
                    p23 = ttnn.add(parts[2], parts[3])
                    for p_t in parts:
                        ttnn.deallocate(p_t)
                    out = ttnn.add(p01, p23)
                    ttnn.deallocate(p01)
                    ttnn.deallocate(p23)
                else:
                    acc = parts[0]
                    for p_t in parts[1:]:
                        nxt = ttnn.add(acc, p_t)
                        ttnn.deallocate(acc)
                        ttnn.deallocate(p_t)
                        acc = nxt
                    out = acc
            if bias is not None:
                out2 = ttnn.add(out, bias)
                ttnn.deallocate(out)
                out = out2
            if res is not None:
                out3 = ttnn.add(res, out)
                ttnn.deallocate(out)
                return out3
            return out
        out = ttnn.experimental.minimal_matmul(
            a, b, bias_tensor=None if all_reduce else bias, config=self.mm_cfg_exact, compute_kernel_config=self.kc_exact
        )
        if all_reduce and self.tp > 1:
            out_ar = ttnn.all_reduce(out, cluster_axis=1, num_links=self.ccl_num_links, topology=ttnn.Topology.Ring)
            ttnn.deallocate(out)
            out = out_ar
            if bias is not None:
                out2 = ttnn.add(out, bias)
                ttnn.deallocate(out)
                out = out2
        if res is not None:
            out3 = ttnn.add(res, out)
            ttnn.deallocate(out)
            return out3
        return out

    def _vit_mm_from_pair(self, pair, b, bias=None, all_reduce: bool = False, res=None):
        """Exact split_mm directly from pre-split (ah_bf16, al_bf16) via 2D-flattened ttnn.matmul."""
        ah_b, al_b = pair
        orig_shape = tuple(int(v) for v in ah_b.shape)
        flat_m = len(orig_shape) == TENSOR_4D_RANK and orig_shape[1] > 1
        if flat_m:
            bsz, s_len, k_dim = orig_shape[1], orig_shape[2], orig_shape[-1]
            ah_2d = ttnn.reshape(ah_b, (1, 1, bsz * s_len, k_dim))
            al_2d = ttnn.reshape(al_b, (1, 1, bsz * s_len, k_dim))
        else:
            ah_2d, al_2d = ah_b, al_b
        o1 = ttnn.matmul(ah_2d, b, dtype=ttnn.float32, compute_kernel_config=self.kc_vit_split_hi)
        ttnn.deallocate(ah_b)
        o2 = ttnn.matmul(al_2d, b, dtype=ttnn.float32, compute_kernel_config=self.kc_vit_split_lo)
        ttnn.deallocate(al_b)
        out = ttnn.add(o1, o2)
        ttnn.deallocate(o1)
        ttnn.deallocate(o2)
        if flat_m:
            out = ttnn.reshape(out, (1, bsz, s_len, int(out.shape[-1])))
        if all_reduce and self.tp > 1:
            g = ttnn.all_gather(out, dim=0, cluster_axis=1)
            ttnn.deallocate(out)
            if self.tp == QWEN_TP4 and self.bh_kernels is not None:
                out = self.bh_kernels.vit_sum4_bias_res_fp32(g, bias, res)
                ttnn.deallocate(g)
                return out
            b_len = int(g.shape[1])
            s_len = int(g.shape[2])
            w_dim = int(g.shape[-1])
            parts = [ttnn.slice(g, [c, 0, 0, 0], [c + 1, b_len, s_len, w_dim]) for c in range(self.tp)]
            ttnn.deallocate(g)
            acc = parts[0]
            for p_t in parts[1:]:
                nxt = ttnn.add(acc, p_t)
                ttnn.deallocate(acc)
                ttnn.deallocate(p_t)
                acc = nxt
            out = acc
        if bias is not None:
            out2 = ttnn.add(out, bias)
            ttnn.deallocate(out)
            out = out2
        if res is not None:
            out3 = ttnn.add(res, out)
            ttnn.deallocate(out)
            return out3
        return out

    def _vit_exact_ln(self, x, wt, bt, dim: int, *, out_pair: bool = False):
        """IEEE-754 exact FP32 LayerNorm (5-step u32 butterfly L1 kernel when available; zero reduce_tile!)."""
        if not self.vit_fp32:
            return ttnn.layer_norm(x, epsilon=VIT_EPS, weight=wt, bias=bt, compute_kernel_config=self.kc_exact)
        if self.bh_kernels is not None:
            return self.bh_kernels.vit_exact_ln_fp32_v2(x, wt, bt, eps=VIT_EPS, out_pair=out_pair)
        inv_d = 1.0 / float(dim)
        s = ttnn.sum(x, dim=-1, keepdim=True, compute_kernel_config=self.kc_exact)
        m = ttnn.multiply(s, inv_d)
        ttnn.deallocate(s)
        xc = ttnn.subtract(x, m)
        ttnn.deallocate(m)
        sq = ttnn.multiply(xc, xc)
        sv = ttnn.sum(sq, dim=-1, keepdim=True, compute_kernel_config=self.kc_exact)
        ttnn.deallocate(sq)
        v = ttnn.multiply(sv, inv_d)
        ttnn.deallocate(sv)
        ve = ttnn.add(v, VIT_EPS)
        ttnn.deallocate(v)
        rstd = ttnn.rsqrt(ve, fast_and_approximate_mode=False)
        ttnn.deallocate(ve)
        yn = ttnn.multiply(xc, rstd)
        ttnn.deallocate(xc)
        ttnn.deallocate(rstd)
        yw = ttnn.multiply(yn, wt)
        ttnn.deallocate(yn)
        out = ttnn.add(yw, bt)
        ttnn.deallocate(yw)
        if out_pair:
            pair = self._vit_split_pair(out)
            ttnn.deallocate(out)
            return pair
        return out

    def _vit_gelu_tanh(self, x):
        """Exact IEEE-754 FP32 tanh-GELU (rmse=3.5e-8 via L1 tanh_tile kernel; avoids gelu_tanh_tile 8.9e-4 bias)."""
        if not self.vit_fp32:
            return ttnn.gelu(x, fast_and_approximate_mode=False)
        if self.bh_kernels is not None:
            return self.bh_kernels.vit_tanh_gelu_fp32(x)
        x2 = ttnn.multiply(x, x)
        x3 = ttnn.multiply(x2, x)
        ttnn.deallocate(x2)
        t1 = ttnn.multiply(x3, VIT_GELU_TANH_COEFF)
        ttnn.deallocate(x3)
        t2 = ttnn.add(x, t1)
        ttnn.deallocate(t1)
        u = ttnn.multiply(t2, VIT_GELU_SQRT_2_OVER_PI)
        ttnn.deallocate(t2)
        th = ttnn.tanh(u, fast_and_approximate_mode=False)
        ttnn.deallocate(u)
        th1 = ttnn.add(th, 1.0)
        ttnn.deallocate(th)
        hx = ttnn.multiply(x, 0.5)
        out = ttnn.multiply(hx, th1)
        ttnn.deallocate(hx)
        ttnn.deallocate(th1)
        return out

    def _vit_fp32_attention(self, qr, kr, v, mask_1d, vit_scale: float):
        """100% FP32 exact ViT attention with folded vit_scale, hoisted K/V BF16-pair splits, and Q-chunking."""
        bsz = int(qr.shape[0])
        nh = int(qr.shape[1])
        n_pad = int(qr.shape[2])
        head_step = min(VIT_ATTN_HEAD_STEP, nh)
        chunks = []
        for h0 in range(0, nh, head_step):
            h1 = min(nh, h0 + head_step)
            if head_step == nh:
                qh, kh, vh = qr, kr, v
            else:
                qh = ttnn.slice(qr, [0, h0, 0, 0], [bsz, h1, n_pad, VIT_HEAD_DIM_PAD])
                kh = ttnn.slice(kr, [0, h0, 0, 0], [bsz, h1, n_pad, VIT_HEAD_DIM_PAD])
                vh = ttnn.slice(v, [0, h0, 0, 0], [bsz, h1, n_pad, VIT_HEAD_DIM_PAD])
            q_scaled = ttnn.multiply(qh, vit_scale)
            if head_step != nh:
                ttnn.deallocate(qh)
            kt = ttnn.transpose(kh, -2, -1)
            if head_step != nh:
                ttnn.deallocate(kh)
            kt_pair = self._vit_split_pair(kt)
            ttnn.deallocate(kt)
            if VIT_ATTN_WV_TERMS == 1:
                vh_pair = (ttnn.typecast(vh, ttnn.bfloat16), None)
            else:
                vh_pair = self._vit_split_pair(vh)
            if head_step != nh:
                ttnn.deallocate(vh)

            def _wv_mm(w_f32):
                if VIT_ATTN_WV_TERMS == 1:
                    wh = ttnn.typecast(w_f32, ttnn.bfloat16)
                    res_wv = ttnn.matmul(wh, vh_pair[0], dtype=ttnn.float32, compute_kernel_config=self.kc_vit_split_hi)
                    ttnn.deallocate(wh)
                    return res_wv
                return self._vit_split_mm_fp32(w_f32, None, b_pair=vh_pair)

            if n_pad > VIT_ATTN_Q_CHUNK:
                q_parts = []
                for q0 in range(0, n_pad, VIT_ATTN_Q_CHUNK):
                    q1 = min(n_pad, q0 + VIT_ATTN_Q_CHUNK)
                    qs_blk = ttnn.slice(q_scaled, [0, 0, q0, 0], [bsz, h1 - h0, q1, VIT_HEAD_DIM_PAD])
                    sc = self._vit_split_mm_fp32(qs_blk, None, b_pair=kt_pair)
                    ttnn.deallocate(qs_blk)
                    if mask_1d is not None:
                        sc_m = ttnn.add(sc, mask_1d)
                        ttnn.deallocate(sc)
                        sc = sc_m
                    w = ttnn.softmax(sc, dim=-1, numeric_stable=True, compute_kernel_config=self.kc_vit_sm)
                    ttnn.deallocate(sc)
                    q_parts.append(_wv_mm(w))
                    ttnn.deallocate(w)
                oh = ttnn.concat(q_parts, dim=2)
                for qp in q_parts:
                    ttnn.deallocate(qp)
            else:
                sc = self._vit_split_mm_fp32(q_scaled, None, b_pair=kt_pair)
                if mask_1d is not None:
                    sc_m = ttnn.add(sc, mask_1d)
                    ttnn.deallocate(sc)
                    sc = sc_m
                w = ttnn.softmax(sc, dim=-1, numeric_stable=True, compute_kernel_config=self.kc_vit_sm)
                ttnn.deallocate(sc)
                oh = _wv_mm(w)
                ttnn.deallocate(w)
            ttnn.deallocate(q_scaled)
            ttnn.deallocate(kt_pair[0])
            ttnn.deallocate(kt_pair[1])
            ttnn.deallocate(vh_pair[0])
            if vh_pair[1] is not None:
                ttnn.deallocate(vh_pair[1])
            chunks.append(oh)
        if len(chunks) == 1:
            cat = chunks[0]
        else:
            cat = ttnn.concat(chunks, dim=1)
            for c in chunks:
                ttnn.deallocate(c)
        out = ttnn.experimental.nlp_concat_heads(cat)
        ttnn.deallocate(cat)
        return out

    def _lm_mm(self, a, b, *, kc, cfg, fuse_swiglu: bool = False):
        return ttnn.experimental.minimal_matmul(
            a, b, config=cfg, compute_kernel_config=kc, fuse_swiglu=fuse_swiglu
        )

    def _weight_cache_spec(self) -> tuple[dict[str, Any], list[str]]:
        sig = {
            "tp": int(self.tp),
            "vit_device": str(self.vit_device),
            "vit_fp32": bool(self.vit_fp32),
            "vit_fused_fp32": bool(self._vit_use_fused_fp32),
            "attn_bf16": bool(self.attn_bf16),
            "fuse_swiglu": bool(self.fuse_swiglu),
            "use_fused_gqa_qkv_nrs": bool(self.use_fused_gqa_qkv_nrs),
            "lm_weight_dtype": str(self.lm_weight_dtype),
            "bf16_layers": sorted(int(x) for x in self.bf16_layers),
            "ttnn_ver": str(getattr(ttnn, "__version__", "unknown")),
        }
        files: list[str] = []
        if self.vit_device != "cpu":
            files.extend(["vit_patch_w.tensorbin", "vit_patch_b.tensorbin"])
            for i in range(VIT_LAYERS):
                for k in ("n1_w", "n1_b", "n2_w", "n2_b", "qkv_w", "qkv_b", "proj_w", "proj_b", "fc1_w", "fc1_b", "fc2_w", "fc2_b"):
                    files.append(f"vb{i}_{k}.tensorbin")
            for k in ("n_w", "n_b", "fc1_w", "fc1_b", "fc2_w", "fc2_b"):
                files.append(f"vm_{k}.tensorbin")
            for k_idx in range(len(VIT_DEEPSTACK_LAYERS)):
                for k in ("n_w", "n_b", "fc1_w", "fc1_b", "fc2_w", "fc2_b"):
                    files.append(f"vd{k_idx}_{k}.tensorbin")
        for i in range(LM_LAYERS):
            for k in ("in_norm", "post_norm", "q_norm", "k_norm", "w_qkv", "w_o", "w_down"):
                files.append(f"lm{i}_{k}.tensorbin")
            if self.use_fused_gqa_qkv_nrs:
                files.extend([f"lm{i}_q_norm32.tensorbin", f"lm{i}_k_norm32.tensorbin"])
            if self.fuse_swiglu:
                files.append(f"lm{i}_w_gu.tensorbin")
            else:
                files.extend([f"lm{i}_w_gate.tensorbin", f"lm{i}_w_up.tensorbin"])
        return sig, files

    def _try_load_from_weight_cache(self, st: MmapSafetensors, cache_dir: Path, sig: dict[str, Any], files: list[str]) -> bool:
        import h3_weight_cache as wc

        if not wc.validate_cache_dir(cache_dir, self.ckpt_path, expected_files=files, sig=sig):
            return False
        loaded_all: list[Any] = []
        ld_idx = [0]

        def _ld(fname: str):
            wc.fadvise_tensor_window(cache_dir, files, ld_idx[0])
            ld_idx[0] += 1
            t = ttnn.load_tensor(str(wc.safe_tensor_path(cache_dir, fname)), device=self.device)
            loaded_all.append(t)
            return t

        try:
            if self.vit_device != "cpu":
                self.vit_pos_embed = st.get("visual.pos_embed.weight")
                self.vit_jrot = self._put(
                    make_rotate_half_matrix(VIT_HEAD_DIM_PAD, VIT_HEAD_DIM).reshape(
                        1, 1, VIT_HEAD_DIM_PAD, VIT_HEAD_DIM_PAD
                    ),
                    ttnn.bfloat16,
                )
                self.vit_patch_w = _ld("vit_patch_w.tensorbin")
                self.vit_patch_b = _ld("vit_patch_b.tensorbin")
                for i in range(VIT_LAYERS):
                    self.vit_blocks.append({
                        k: _ld(f"vb{i}_{k}.tensorbin")
                        for k in ("n1_w", "n1_b", "n2_w", "n2_b", "qkv_w", "qkv_b", "proj_w", "proj_b", "fc1_w", "fc1_b", "fc2_w", "fc2_b")
                    })
                self.vit_merger = {
                    k: _ld(f"vm_{k}.tensorbin")
                    for k in ("n_w", "n_b", "fc1_w", "fc1_b", "fc2_w", "fc2_b")
                }
                for k_idx in range(len(VIT_DEEPSTACK_LAYERS)):
                    self.vit_deepstack.append({
                        k: _ld(f"vd{k_idx}_{k}.tensorbin")
                        for k in ("n_w", "n_b", "fc1_w", "fc1_b", "fc2_w", "fc2_b")
                    })
            for i in range(LM_LAYERS):
                is_exact = i in self.bf16_layers
                attn_dt = ttnn.bfloat16 if (is_exact or self.attn_bf16) else self.lm_weight_dtype
                mlp_dt = ttnn.bfloat16 if is_exact else self.lm_weight_dtype
                entry: dict[str, Any] = {
                    k: _ld(f"lm{i}_{k}.tensorbin")
                    for k in ("in_norm", "post_norm", "q_norm", "k_norm", "w_qkv", "w_o", "w_down")
                }
                entry["kc"] = self.kc_exact if (is_exact or attn_dt == ttnn.bfloat16) else self.kc_mm
                entry["kc_mlp"] = self.kc_exact if (is_exact or mlp_dt != ttnn.bfloat8_b) else self.kc_mlp_hifi2
                entry["cfg"] = self.mm_cfg_exact if is_exact else self.mm_cfg
                entry["is_exact"] = is_exact
                if self.use_fused_gqa_qkv_nrs:
                    entry["q_norm32"] = _ld(f"lm{i}_q_norm32.tensorbin")
                    entry["k_norm32"] = _ld(f"lm{i}_k_norm32.tensorbin")
                if self.fuse_swiglu:
                    entry["w_gu"] = _ld(f"lm{i}_w_gu.tensorbin")
                else:
                    entry["w_gate"] = _ld(f"lm{i}_w_gate.tensorbin")
                    entry["w_up"] = _ld(f"lm{i}_w_up.tensorbin")
                self.lm_layers.append(entry)
            ttnn.synchronize_device(self.device)
            return True
        except Exception as exc:
            print(f"[h3-qwen3vl] NVMe weight cache load failed ({exc}); invalidating and rebuilding from safetensors", flush=True)
            wc.invalidate_manifest(cache_dir)
            for t in loaded_all:
                try:
                    ttnn.deallocate(t)
                except Exception:
                    pass
            if self.vit_jrot is not None:
                try:
                    ttnn.deallocate(self.vit_jrot)
                except Exception:
                    pass
                self.vit_jrot = None
            self.vit_patch_w = None
            self.vit_patch_b = None
            self.vit_blocks.clear()
            self.vit_merger = {}
            self.vit_deepstack.clear()
            self.lm_layers.clear()
            return False

    def _save_to_weight_cache(self, cache_dir: Path, sig: dict[str, Any], files: list[str]) -> None:
        import h3_weight_cache as wc

        t_s0 = time.perf_counter()
        try:
            wc.ensure_private_cache_dir(cache_dir)
            if self.vit_device != "cpu":
                ttnn.dump_tensor(str(wc.safe_tensor_path(cache_dir, "vit_patch_w.tensorbin")), self.vit_patch_w)
                ttnn.dump_tensor(str(wc.safe_tensor_path(cache_dir, "vit_patch_b.tensorbin")), self.vit_patch_b)
                for i, blk in enumerate(self.vit_blocks):
                    for k, val in blk.items():
                        ttnn.dump_tensor(str(wc.safe_tensor_path(cache_dir, f"vb{i}_{k}.tensorbin")), val)
                for k, val in self.vit_merger.items():
                    ttnn.dump_tensor(str(wc.safe_tensor_path(cache_dir, f"vm_{k}.tensorbin")), val)
                for k_idx, dm in enumerate(self.vit_deepstack):
                    for k, val in dm.items():
                        ttnn.dump_tensor(str(wc.safe_tensor_path(cache_dir, f"vd{k_idx}_{k}.tensorbin")), val)
            for i, ent in enumerate(self.lm_layers):
                for k in ("in_norm", "post_norm", "q_norm", "k_norm", "w_qkv", "w_o", "w_down"):
                    ttnn.dump_tensor(str(wc.safe_tensor_path(cache_dir, f"lm{i}_{k}.tensorbin")), ent[k])
                if self.use_fused_gqa_qkv_nrs:
                    ttnn.dump_tensor(str(wc.safe_tensor_path(cache_dir, f"lm{i}_q_norm32.tensorbin")), ent["q_norm32"])
                    ttnn.dump_tensor(str(wc.safe_tensor_path(cache_dir, f"lm{i}_k_norm32.tensorbin")), ent["k_norm32"])
                if self.fuse_swiglu:
                    ttnn.dump_tensor(str(wc.safe_tensor_path(cache_dir, f"lm{i}_w_gu.tensorbin")), ent["w_gu"])
                else:
                    ttnn.dump_tensor(str(wc.safe_tensor_path(cache_dir, f"lm{i}_w_gate.tensorbin")), ent["w_gate"])
                    ttnn.dump_tensor(str(wc.safe_tensor_path(cache_dir, f"lm{i}_w_up.tensorbin")), ent["w_up"])
            wc.write_manifest_atomic(cache_dir, self.ckpt_path, files=files, sig=sig)
            print(f"[h3-qwen3vl] saved NVMe flatbuffer weight cache ({len(files)} tensors) in {time.perf_counter() - t_s0:.2f} s", flush=True)
        except Exception as exc:
            wc.invalidate_manifest(cache_dir)
            print(f"[h3-qwen3vl] NVMe weight cache save skipped ({exc})", flush=True)

    def _load(self) -> None:
        t0 = time.perf_counter()
        vdt = self.vit_dtype
        st = MmapSafetensors(self.ckpt_path)
        cache_dir: Path | None = None
        cache_sig: dict[str, Any] = {}
        cache_files: list[str] = []
        use_cache = hasattr(ttnn, "load_tensor") and hasattr(ttnn, "dump_tensor")
        if use_cache:
            try:
                import h3_weight_cache as wc

                use_cache = wc.weight_cache_enabled()
                if use_cache:
                    cache_sig, cache_files = self._weight_cache_spec()
                    cache_dir = wc.resolve_cache_dir(wc.get_weight_cache_root(), self.ckpt_path, component="qwen3vl", sig=cache_sig)
            except Exception:
                use_cache = False
        try:
            self.embed_tokens = st.get("model.embed_tokens.weight").to(torch.bfloat16)
            self.lm_jrot = self._put(
                make_rotate_half_matrix(LM_HEAD_DIM, LM_HEAD_DIM).reshape(1, 1, LM_HEAD_DIM, LM_HEAD_DIM),
                ttnn.bfloat16,
            )

            if self.vit_device == "cpu":
                self.cpu_vit = _CpuQwen3VLVision(st)
                if self.verbose:
                    print(f"[h3-qwen3vl] ViT (exact FP32 host CPU) + 4 mergers loaded in {time.perf_counter() - t0:.2f} s", flush=True)

            if use_cache and cache_dir is not None and self._try_load_from_weight_cache(st, cache_dir, cache_sig, cache_files):
                print(
                    f"[h3-qwen3vl] NVMe flatbuffer cache HIT ({len(cache_files)} tensors) in {time.perf_counter() - t0:.2f} s",
                    flush=True,
                )
            else:
                if self.vit_device != "cpu":
                    self.vit_pos_embed = st.get("visual.pos_embed.weight")  # native BF16 for exact pos_embed
                    # All checkpoint ViT linear weights are native BF16 -> exact on BF16 grid for split_mm (half DRAM!)
                    vit_w_dt = ttnn.bfloat16
                    self.vit_jrot = self._put(
                        make_rotate_half_matrix(VIT_HEAD_DIM_PAD, VIT_HEAD_DIM).reshape(
                            1, 1, VIT_HEAD_DIM_PAD, VIT_HEAD_DIM_PAD
                        ),
                        vit_w_dt,
                    )

                    pw = st.get("visual.patch_embed.proj.weight").reshape(VIT_DIM, -1).T.contiguous()
                    pb = st.get("visual.patch_embed.proj.bias").reshape(1, 1, 1, VIT_DIM)
                    self.vit_patch_w = self._put(pw, vit_w_dt)
                    self.vit_patch_b = self._put(pb, vdt)

                    def _put_bcast_1d(t_1d: torch.Tensor, dim_sz: int, *, require_tp4: bool = False):
                        t_r = t_1d.reshape(1, 1, 1, dim_sz)
                        if self._vit_use_fused_fp32 and ((not require_tp4) or self.tp == QWEN_TP4):
                            t_r = t_r.expand(1, 1, TILE_SIZE, dim_sz).contiguous()
                        return self._put(t_r, vdt)

                    for i in range(VIT_LAYERS):
                        p = f"visual.blocks.{i}."
                        sh_v = shard_qwen3vl_vit_block_weights(
                            st.get(p + "attn.qkv.weight"),
                            st.get(p + "attn.qkv.bias"),
                            st.get(p + "attn.proj.weight"),
                            st.get(p + "attn.proj.bias"),
                            st.get(p + "mlp.linear_fc1.weight"),
                            st.get(p + "mlp.linear_fc1.bias"),
                            st.get(p + "mlp.linear_fc2.weight"),
                            st.get(p + "mlp.linear_fc2.bias"),
                            tp=self.tp,
                            halfsplit_qk=self._vit_use_fused_fp32,
                        )
                        self.vit_blocks.append({
                            "n1_w": _put_bcast_1d(st.get(p + "norm1.weight"), VIT_DIM),
                            "n1_b": _put_bcast_1d(st.get(p + "norm1.bias"), VIT_DIM),
                            "n2_w": _put_bcast_1d(st.get(p + "norm2.weight"), VIT_DIM),
                            "n2_b": _put_bcast_1d(st.get(p + "norm2.bias"), VIT_DIM),
                            "qkv_w": self._put_sharded(sh_v["qkv_w"], vit_w_dt),
                            "qkv_b": self._put_sharded(sh_v["qkv_b"], vdt),
                            "proj_w": self._put_sharded(sh_v["proj_w"], vit_w_dt),
                            "proj_b": _put_bcast_1d(sh_v["proj_b"], VIT_DIM, require_tp4=True),
                            "fc1_w": self._put_sharded(sh_v["fc1_w"], vit_w_dt),
                            "fc1_b": self._put_sharded(sh_v["fc1_b"], vdt),
                            "fc2_w": self._put_sharded(sh_v["fc2_w"], vit_w_dt),
                            "fc2_b": _put_bcast_1d(sh_v["fc2_b"], VIT_DIM, require_tp4=True),
                        })

                    msh = shard_qwen3vl_vit_merger_weights(
                        st.get("visual.merger.linear_fc1.weight"),
                        st.get("visual.merger.linear_fc1.bias"),
                        st.get("visual.merger.linear_fc2.weight"),
                        st.get("visual.merger.linear_fc2.bias"),
                        tp=self.tp,
                    )
                    self.vit_merger = {
                        "n_w": _put_bcast_1d(st.get("visual.merger.norm.weight"), VIT_DIM),
                        "n_b": _put_bcast_1d(st.get("visual.merger.norm.bias"), VIT_DIM),
                        "fc1_w": self._put_sharded(msh["fc1_w"], vit_w_dt),
                        "fc1_b": self._put_sharded(msh["fc1_b"], vdt),
                        "fc2_w": self._put_sharded(msh["fc2_w"], vit_w_dt),
                        "fc2_b": _put_bcast_1d(msh["fc2_b"], LM_DIM, require_tp4=True),
                    }
                    for k in range(len(VIT_DEEPSTACK_LAYERS)):
                        dp = f"visual.deepstack_merger_list.{k}."
                        dsh = shard_qwen3vl_vit_merger_weights(
                            st.get(dp + "linear_fc1.weight"),
                            st.get(dp + "linear_fc1.bias"),
                            st.get(dp + "linear_fc2.weight"),
                            st.get(dp + "linear_fc2.bias"),
                            tp=self.tp,
                        )
                        self.vit_deepstack.append({
                            "n_w": _put_bcast_1d(st.get(dp + "norm.weight"), VIT_MERGE_DIM),
                            "n_b": _put_bcast_1d(st.get(dp + "norm.bias"), VIT_MERGE_DIM),
                            "fc1_w": self._put_sharded(dsh["fc1_w"], vit_w_dt),
                            "fc1_b": self._put_sharded(dsh["fc1_b"], vdt),
                            "fc2_w": self._put_sharded(dsh["fc2_w"], vit_w_dt),
                            "fc2_b": _put_bcast_1d(dsh["fc2_b"], LM_DIM, require_tp4=True),
                        })

                    if self.verbose:
                        print(f"[h3-qwen3vl] ViT (TP={self.tp} {'exact FP32' if self.vit_fp32 else 'BF16'} card) + 4 mergers loaded in {time.perf_counter() - t0:.2f} s", flush=True)

                for i in range(LM_LAYERS):
                    p = f"model.layers.{i}."
                    wq = st.get(p + "self_attn.q_proj.weight")
                    wk = st.get(p + "self_attn.k_proj.weight")
                    wv = st.get(p + "self_attn.v_proj.weight")
                    wo = st.get(p + "self_attn.o_proj.weight")
                    wgate = st.get(p + "mlp.gate_proj.weight")
                    wup = st.get(p + "mlp.up_proj.weight")
                    wdown = st.get(p + "mlp.down_proj.weight")
                    shards = shard_qwen3vl_layer_weights(
                        wq, wk, wv, wo, wgate, wup, wdown, tp=self.tp, fuse_swiglu=self.fuse_swiglu
                    )
                    del wq, wk, wv, wo, wgate, wup, wdown

                    is_exact = i in self.bf16_layers
                    attn_dt = ttnn.bfloat16 if (is_exact or self.attn_bf16) else self.lm_weight_dtype
                    mlp_dt = ttnn.bfloat16 if is_exact else self.lm_weight_dtype

                    qn_raw = st.get(p + "self_attn.q_norm.weight")
                    kn_raw = st.get(p + "self_attn.k_norm.weight")
                    entry: dict[str, Any] = {
                        "in_norm": self._put(st.get(p + "input_layernorm.weight").reshape(1, 1, 1, LM_DIM), ttnn.bfloat16),
                        "post_norm": self._put(st.get(p + "post_attention_layernorm.weight").reshape(1, 1, 1, LM_DIM), ttnn.bfloat16),
                        "q_norm": self._put(qn_raw.reshape(1, 1, 1, LM_HEAD_DIM), ttnn.bfloat16),
                        "k_norm": self._put(kn_raw.reshape(1, 1, 1, LM_HEAD_DIM), ttnn.bfloat16),
                        "w_qkv": self._put_sharded(shards["w_qkv"], attn_dt),
                        "w_o": self._put_sharded(shards["w_o"], attn_dt),
                        "w_down": self._put_sharded(shards["w_down"], mlp_dt),
                        "kc": self.kc_exact if (is_exact or attn_dt == ttnn.bfloat16) else self.kc_mm,
                        "kc_mlp": self.kc_exact if (is_exact or mlp_dt != ttnn.bfloat8_b) else self.kc_mlp_hifi2,
                        "cfg": self.mm_cfg_exact if is_exact else self.mm_cfg,
                        "is_exact": is_exact,
                    }
                    if self.use_fused_gqa_qkv_nrs:
                        entry["q_norm32"] = self._put(qn_raw.reshape(1, 1, 1, LM_HEAD_DIM).expand(1, 1, TILE_SIZE, LM_HEAD_DIM), ttnn.bfloat16)
                        entry["k_norm32"] = self._put(kn_raw.reshape(1, 1, 1, LM_HEAD_DIM).expand(1, 1, TILE_SIZE, LM_HEAD_DIM), ttnn.bfloat16)
                    if self.fuse_swiglu:
                        entry["w_gu"] = self._put_sharded(shards["w_gu"], mlp_dt)
                    else:
                        entry["w_gate"] = self._put_sharded(shards["w_gate"], mlp_dt)
                        entry["w_up"] = self._put_sharded(shards["w_up"], mlp_dt)

                    self.lm_layers.append(entry)
                    del shards
                    if self.verbose and (i + 1) % LM_LOG_INTERVAL == 0:
                        print(f"[h3-qwen3vl] loaded LM {i + 1}/{LM_LAYERS} ({time.perf_counter() - t0:.1f} s)", flush=True)
                if use_cache and cache_dir is not None:
                    self._save_to_weight_cache(cache_dir, cache_sig, cache_files)
        finally:
            st.close()
            gc.collect()
        self.load_s = time.perf_counter() - t0
        if self.verbose:
            print(f"[h3-qwen3vl] READY in {self.load_s:.2f} s | DRAM={dram_mib(self.device)}", flush=True)

    # ---- Vision tower on card 2 / TP=4 ----
    def _run_merger_device(self, x_dev, n_real: int, m: dict[str, Any], pre_shuffle_norm: bool):
        """Merge 4 adjacent spatial tokens [1, B, N_pad, 1152] -> device BF16 tensor [1, B, N_m_pad, 5120] (deferred D2H!)."""
        bsz = int(x_dev.shape[1])
        n_pad = int(x_dev.shape[2])
        n_merged = n_real // VIT_MERGE_FACTOR
        n_merged_pad = bucket_vit_merged_len(n_merged) if self._vit_use_fused_fp32 else align_up(n_merged, TILE_SIZE)
        if pre_shuffle_norm:
            xn = self._vit_exact_ln(x_dev, m["n_w"], m["n_b"], VIT_DIM, out_pair=False)
        else:
            xn = x_dev
        xn_rm = ttnn.untilize(xn, use_multicore=True)
        if pre_shuffle_norm:
            ttnn.deallocate(xn)
        if n_pad > n_real:
            xn_real_rm = ttnn.slice(xn_rm, [0, 0, 0, 0], [1, bsz, n_real, VIT_DIM])
            ttnn.deallocate(xn_rm)
        else:
            xn_real_rm = xn_rm
        xd_rm = ttnn.reshape(xn_real_rm, (1, bsz, n_merged, VIT_MERGE_DIM))
        if n_merged_pad > n_merged:
            xd_pad_rm = ttnn.pad(xd_rm, [(0, 0), (0, 0), (0, n_merged_pad - n_merged), (0, 0)], 0.0)
            ttnn.deallocate(xd_rm)
            xd_rm = xd_pad_rm
        xd = ttnn.tilize(xd_rm, use_multicore=True)
        ttnn.deallocate(xd_rm)
        if not pre_shuffle_norm:
            if self._vit_use_fused_fp32:
                xd_pair = self._vit_exact_ln(xd, m["n_w"], m["n_b"], VIT_MERGE_DIM, out_pair=True)
                ttnn.deallocate(xd)
                h1 = self._vit_mm_from_pair(xd_pair, m["fc1_w"], m["fc1_b"], all_reduce=False)
            else:
                xd2 = self._vit_exact_ln(xd, m["n_w"], m["n_b"], VIT_MERGE_DIM)
                ttnn.deallocate(xd)
                h1 = self._vit_mm(xd2, m["fc1_w"], m["fc1_b"], all_reduce=False)
                ttnn.deallocate(xd2)
        else:
            h1 = self._vit_mm(xd, m["fc1_w"], m["fc1_b"], all_reduce=False)
            ttnn.deallocate(xd)
        h1a = ttnn.gelu(h1, fast_and_approximate_mode=False)
        ttnn.deallocate(h1)
        h2 = self._vit_mm(h1a, m["fc2_w"], m["fc2_b"], all_reduce=(self.tp > 1))
        ttnn.deallocate(h1a)
        h2_bf16 = ttnn.typecast(h2, ttnn.bfloat16) if self.vit_fp32 else h2
        if self.vit_fp32:
            ttnn.deallocate(h2)
        return h2_bf16, bsz, n_merged, n_merged_pad

    def _merger_dev_to_host(self, dev_pack: tuple[Any, int, int, int]) -> list[torch.Tensor]:
        h2_bf16, bsz, n_merged, n_merged_pad = dev_pack
        try:
            out_all = ttnn.to_torch(ttnn.get_device_tensors(h2_bf16)[0] if self.tp > 1 else h2_bf16)
        finally:
            try:
                if h2_bf16 is not None and (not hasattr(h2_bf16, "is_allocated") or h2_bf16.is_allocated()):
                    ttnn.deallocate(h2_bf16)
            except Exception:
                pass
        out_all = out_all.reshape(bsz, n_merged_pad, LM_DIM)[:, :n_merged, :].to(torch.bfloat16).contiguous()
        return [out_all[b].contiguous() for b in range(bsz)]

    def _run_merger(self, x_dev, n_real: int, m: dict[str, Any], pre_shuffle_norm: bool) -> list[torch.Tensor]:
        """Merge 4 adjacent spatial tokens [1, B, N_pad, 1152] -> list[B] of [N_real//4, 5120] bf16 on-device."""
        return self._merger_dev_to_host(self._run_merger_device(x_dev, n_real, m, pre_shuffle_norm))

    def _get_vit_grid_tensors(self, grid_thw: torch.Tensor, n_real: int, n_pad: int) -> tuple[Any, Any, Any]:
        """Cache per-grid (pos_dev, cos_d, sin_d) on device to skip repeated CPU interp + 3 H2Ds."""
        gkey = tuple(tuple(int(v) for v in row) for row in grid_thw.tolist())
        cached = self._vit_grid_dev_cache.get(gkey)
        if cached is not None:
            self._vit_grid_dev_cache.move_to_end(gkey)
            return cached
        vdt = self.vit_dtype
        pos_h = vit_pos_embed_interpolate(self.vit_pos_embed, grid_thw)
        if n_pad > n_real:
            pos_pad = torch.cat((pos_h, torch.zeros((n_pad - n_real, VIT_DIM), dtype=pos_h.dtype)), dim=0)
        else:
            pos_pad = pos_h
        pos_dev = None
        cos_d = None
        sin_d = None
        try:
            pos_dev = self._put(pos_pad.reshape(1, 1, n_pad, VIT_DIM), vdt)
            if self._vit_use_fused_fp32:
                cos_h, sin_h = vit_rot_pos_cos_sin_halfsplit(grid_thw, n_pad)
            else:
                cos_h, sin_h = vit_rot_pos_cos_sin_padded(grid_thw, n_pad)
            cos_d = self._put(cos_h, vdt)
            sin_d = self._put(sin_h, vdt)
        except BaseException:
            for _t in (pos_dev, cos_d, sin_d):
                if _t is not None:
                    try:
                        ttnn.deallocate(_t)
                    except Exception:
                        pass
            raise
        entry = (pos_dev, cos_d, sin_d)
        self._vit_grid_dev_cache[gkey] = entry
        while len(self._vit_grid_dev_cache) > VIT_GRID_DEV_CACHE_MAX:
            _old_k, old_ts = self._vit_grid_dev_cache.popitem(last=False)
            for t in old_ts:
                ttnn.deallocate(t)
        return entry

    @staticmethod
    def _vit_block_cache_key(flatten_patches: torch.Tensor, grid_thw: torch.Tensor) -> bytes:
        h = hashlib.blake2b(digest_size=VIT_CACHE_HASH_BYTES)
        g_c = grid_thw.detach().cpu().contiguous()
        f_c = flatten_patches.detach().cpu().contiguous()
        h.update(str(tuple(g_c.shape)).encode("ascii"))
        h.update(memoryview(g_c.numpy()))
        h.update(str((tuple(f_c.shape), str(f_c.dtype))).encode("ascii"))
        h.update(memoryview(f_c.view(torch.uint8).numpy()))
        return h.digest()

    def _run_vit_fused_27_device(self, x_in, pos_dev, cos_d, sin_d, n_real: int):
        """Pure device graph for 27-block fused FP32 ViT + 4 mergers (Metal-traceable!)."""
        x_pe = x = x2 = qkv = fc1 = None
        qh = ql = kh = kl = vh = vl = None
        h_pair = attn_pair = h2_pair = fc1a_pair = None
        ds_dev_packs: list[tuple[Any, int, int, int]] = []
        merged_dev_pack = None
        try:
            x_pe = self._vit_mm(x_in, self.vit_patch_w, self.vit_patch_b)
            x = ttnn.add(x_pe, pos_dev)
            ttnn.deallocate(x_pe); x_pe = None
            vit_scale = VIT_HEAD_DIM ** -0.5
            ds_index_map = {layer_idx: ds_i for ds_i, layer_idx in enumerate(VIT_DEEPSTACK_LAYERS)}
            for i, blk in enumerate(self.vit_blocks):
                h_pair = self._vit_exact_ln(x, blk["n1_w"], blk["n1_b"], VIT_DIM, out_pair=True)
                qkv = self._vit_mm_from_pair(h_pair, blk["qkv_w"], blk["qkv_b"], all_reduce=False)
                h_pair = None
                qh, ql, kh, kl, vh, vl = self.bh_kernels.vit_qkv_rope_split_fp32(
                    qkv, cos_d, sin_d, self.vit_heads_local, vit_scale
                )
                ttnn.deallocate(qkv); qkv = None
                attn_pair = self.bh_kernels.vit_flash_attn_fp32_split(qh, ql, kh, kl, vh, vl, n_real)
                for t_tmp in (qh, ql, kh, kl, vh, vl):
                    ttnn.deallocate(t_tmp)
                qh = ql = kh = kl = vh = vl = None
                x2 = self._vit_mm_from_pair(attn_pair, blk["proj_w"], blk["proj_b"], all_reduce=(self.tp > 1), res=x)
                attn_pair = None
                ttnn.deallocate(x); x = None

                h2_pair = self._vit_exact_ln(x2, blk["n2_w"], blk["n2_b"], VIT_DIM, out_pair=True)
                fc1 = self._vit_mm_from_pair(h2_pair, blk["fc1_w"], blk["fc1_b"], all_reduce=False)
                h2_pair = None
                fc1a_pair = self.bh_kernels.vit_tanh_gelu_fp32(fc1, out_pair=True)
                ttnn.deallocate(fc1); fc1 = None
                x = self._vit_mm_from_pair(fc1a_pair, blk["fc2_w"], blk["fc2_b"], all_reduce=(self.tp > 1), res=x2)
                fc1a_pair = None
                ttnn.deallocate(x2); x2 = None

                if i in ds_index_map:
                    ds_dev_packs.append(self._run_merger_device(x, n_real, self.vit_deepstack[ds_index_map[i]], pre_shuffle_norm=False))

            merged_dev_pack = self._run_merger_device(x, n_real, self.vit_merger, pre_shuffle_norm=True)
            ttnn.deallocate(x); x = None
            return merged_dev_pack, ds_dev_packs
        except BaseException:
            to_free: list[Any] = [x_pe, x, x2, qkv, fc1, qh, ql, kh, kl, vh, vl]
            for pair in (h_pair, attn_pair, h2_pair, fc1a_pair):
                if isinstance(pair, tuple):
                    to_free.extend(pair)
            if merged_dev_pack is not None:
                to_free.append(merged_dev_pack[0])
            for dp in ds_dev_packs:
                if dp is not None:
                    to_free.append(dp[0])
            seen_ids: set[int] = set()
            for _t in to_free:
                if _t is not None and id(_t) not in seen_ids:
                    seen_ids.add(id(_t))
                    try:
                        if not hasattr(_t, "is_allocated") or _t.is_allocated():
                            ttnn.deallocate(_t)
                    except Exception:
                        pass
            raise

    def _encode_vision_batch_device(
        self, flats: list[torch.Tensor], grid_thw: torch.Tensor
    ) -> list[tuple[torch.Tensor, list[torch.Tensor]]]:
        """Run 27-block exact FP32 ViT + 4 mergers on a batch of same-grid blocks [1, B, n_pad, D]."""
        vdt = self.vit_dtype
        bsz = len(flats)
        n_real = int(flats[0].shape[0])
        n_pad = bucket_vit_seq_len(n_real) if self._vit_use_fused_fp32 else align_up(n_real, TILE_SIZE)

        fp_list = []
        for fl in flats:
            if n_pad > n_real:
                fl = torch.cat((fl, torch.zeros((n_pad - n_real, fl.shape[1]), dtype=fl.dtype)), dim=0)
            fp_list.append(fl)
        fp_batch = torch.stack(fp_list, dim=0).unsqueeze(0).contiguous()  # [1, B, n_pad, 1536]

        pos_dev, cos_d, sin_d = self._get_vit_grid_tensors(grid_thw, n_real, n_pad)

        if self._vit_use_fused_fp32:
            if getattr(self, "enable_vit_trace", False):
                gkey = tuple(tuple(int(v) for v in row) for row in grid_thw.tolist())
                tkey = (bsz, gkey, id(pos_dev))
                vc = getattr(self, "_vit_trace_cache", None)
                if vc is not None and vc["key"] == tkey:
                    ttnn.copy_host_to_device_tensor(self._to_host_replicated(fp_batch, vdt), vc["x_in"])
                    ttnn.execute_trace(self.device, vc["tid"], cq_id=0, blocking=False)
                    ds_per_item: list[list[torch.Tensor]] = [[] for _ in range(bsz)]
                    for dp in vc["ds_packs"]:
                        h2_bf16, _b, n_m, n_mp = dp
                        arr = ttnn.to_torch(ttnn.get_device_tensors(h2_bf16)[0] if self.tp > 1 else h2_bf16)
                        arr = arr.reshape(bsz, n_mp, LM_DIM)[:, :n_m, :].to(torch.bfloat16).contiguous()
                        for b in range(bsz):
                            ds_per_item[b].append(arr[b].contiguous())
                    h2_m, _bm, n_mm, n_mmp = vc["merged_pack"]
                    arr_m = ttnn.to_torch(ttnn.get_device_tensors(h2_m)[0] if self.tp > 1 else h2_m)
                    arr_m = arr_m.reshape(bsz, n_mmp, LM_DIM)[:, :n_mm, :].to(torch.bfloat16).contiguous()
                    return [(arr_m[b].contiguous(), ds_per_item[b]) for b in range(bsz)]

                # Cold grid: warmup (produces exact result for this call!) then capture Metal Trace for next calls
                self._release_vit_trace()
                x_in_s = self._put(fp_batch, vdt)
                w_merged, w_ds = self._run_vit_fused_27_device(x_in_s, pos_dev, cos_d, sin_d, n_real)
                ds_per_item = [[] for _ in range(bsz)]
                for dp in w_ds:
                    ds_batch = self._merger_dev_to_host(dp)
                    for b in range(bsz):
                        ds_per_item[b].append(ds_batch[b])
                merged_batch = self._merger_dev_to_host(w_merged)
                result = [(merged_batch[b], ds_per_item[b]) for b in range(bsz)]

                tid = ttnn.begin_trace_capture(self.device, cq_id=0)
                try:
                    t_merged, t_ds = self._run_vit_fused_27_device(x_in_s, pos_dev, cos_d, sin_d, n_real)
                finally:
                    ttnn.end_trace_capture(self.device, tid, cq_id=0)
                self._vit_trace_cache = {
                    "key": tkey,
                    "tid": tid,
                    "x_in": x_in_s,
                    "merged_pack": t_merged,
                    "ds_packs": t_ds,
                }
                return result

            x_in = self._put(fp_batch, vdt)
            merged_dev_pack = None
            ds_dev_packs = []
            try:
                merged_dev_pack, ds_dev_packs = self._run_vit_fused_27_device(x_in, pos_dev, cos_d, sin_d, n_real)
            finally:
                try:
                    if not hasattr(x_in, "is_allocated") or x_in.is_allocated():
                        ttnn.deallocate(x_in)
                except Exception:
                    pass
            try:
                ds_per_item = [[] for _ in range(bsz)]
                for idx_dp, dp in enumerate(ds_dev_packs):
                    ds_dev_packs[idx_dp] = None
                    ds_batch = self._merger_dev_to_host(dp)
                    for b in range(bsz):
                        ds_per_item[b].append(ds_batch[b])
                mp_use = merged_dev_pack
                merged_dev_pack = None
                merged_batch = self._merger_dev_to_host(mp_use)
                return [(merged_batch[b], ds_per_item[b]) for b in range(bsz)]
            except BaseException:
                if merged_dev_pack is not None:
                    try:
                        ttnn.deallocate(merged_dev_pack[0])
                    except Exception:
                        pass
                for dp in ds_dev_packs:
                    if dp is not None:
                        try:
                            ttnn.deallocate(dp[0])
                        except Exception:
                            pass
                raise

        x_in = x_pe = x = attn_mask_d = mask_1d_f32 = merged_dev_pack = None
        ds_dev_packs: list[Any] = []
        try:
            x_in = self._put(fp_batch, vdt)
            x_pe = self._vit_mm(x_in, self.vit_patch_w, self.vit_patch_b)
            ttnn.deallocate(x_in)
            x_in = None
            x = ttnn.add(x_pe, pos_dev)
            ttnn.deallocate(x_pe)
            x_pe = None

            if n_pad > n_real:
                if self.vit_fp32:
                    mh_f32 = torch.zeros((1, 1, 1, n_pad), dtype=torch.float32)
                    mh_f32[0, 0, 0, n_real:] = VIT_ATTN_MASK_NEG_INF_F32
                    mask_1d_f32 = self._put(mh_f32, ttnn.float32)
                else:
                    mask_h = torch.zeros((1, 1, n_pad, n_pad), dtype=torch.bfloat16)
                    mask_h[:, :, :, n_real:] = SDPA_MASK_NEG_INF
                    attn_mask_d = self._put(mask_h, ttnn.bfloat16)
                q_chunk = min(SDPA_VIT_MASKED_Q_CHUNK, n_pad)
                k_chunk = min(SDPA_VIT_MASKED_K_CHUNK, n_pad)
            else:
                q_chunk = min(SDPA_VIT_Q_CHUNK, n_pad)
                k_chunk = min(SDPA_VIT_K_CHUNK, n_pad)

            sdpa_pc = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=self.grid,
                q_chunk_size=q_chunk,
                k_chunk_size=k_chunk,
                exp_approx_mode=False,
            )
            vit_scale = VIT_HEAD_DIM ** -0.5

            ds_index_map = {layer_idx: ds_i for ds_i, layer_idx in enumerate(VIT_DEEPSTACK_LAYERS)}

            for i, blk in enumerate(self.vit_blocks):
                h = self._vit_exact_ln(x, blk["n1_w"], blk["n1_b"], VIT_DIM)
                qkv = self._vit_mm(h, blk["qkv_w"], blk["qkv_b"], all_reduce=False)
                ttnn.deallocate(h)

                qkv_b = ttnn.reshape(qkv, (bsz, 1, n_pad, int(qkv.shape[-1]))) if bsz > 1 else qkv
                q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                    qkv_b,
                    num_heads=self.vit_heads_local,
                    num_kv_heads=self.vit_heads_local,
                    transpose_k_heads=False,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                ttnn.deallocate(qkv)

                qj = self._vit_split_mm(q, self.vit_jrot) if self.vit_fp32 else ttnn.matmul(q, self.vit_jrot, compute_kernel_config=self.kc_exact)
                qa = ttnn.mul(q, cos_d)
                qb = ttnn.mul(qj, sin_d)
                ttnn.deallocate(q)
                ttnn.deallocate(qj)
                qr = ttnn.add(qa, qb)
                ttnn.deallocate(qa)
                ttnn.deallocate(qb)

                kj = self._vit_split_mm(k, self.vit_jrot) if self.vit_fp32 else ttnn.matmul(k, self.vit_jrot, compute_kernel_config=self.kc_exact)
                ka = ttnn.mul(k, cos_d)
                kb = ttnn.mul(kj, sin_d)
                ttnn.deallocate(k)
                ttnn.deallocate(kj)
                kr = ttnn.add(ka, kb)
                ttnn.deallocate(ka)
                ttnn.deallocate(kb)

                if self.vit_fp32:
                    attn_flat = self._vit_fp32_attention(qr, kr, v, mask_1d_f32, vit_scale)
                elif attn_mask_d is not None:
                    attn_flat = ttnn.transformer.scaled_dot_product_attention(
                        qr, kr, v,
                        attn_mask=attn_mask_d,
                        is_causal=False,
                        scale=vit_scale,
                        program_config=sdpa_pc,
                        compute_kernel_config=self.kc_vit_sdpa,
                        output_concat_heads=True,
                    )
                else:
                    attn_flat = ttnn.transformer.scaled_dot_product_attention(
                        qr, kr, v,
                        is_causal=False,
                        scale=vit_scale,
                        program_config=sdpa_pc,
                        compute_kernel_config=self.kc_vit_sdpa,
                        output_concat_heads=True,
                    )
                ttnn.deallocate(qr)
                ttnn.deallocate(kr)
                ttnn.deallocate(v)

                attn_1b = ttnn.reshape(attn_flat, (1, bsz, n_pad, int(attn_flat.shape[-1]))) if bsz > 1 else attn_flat
                x2 = self._vit_mm(attn_1b, blk["proj_w"], blk["proj_b"], all_reduce=(self.tp > 1), res=x)
                ttnn.deallocate(attn_flat)
                ttnn.deallocate(x)
                x = x2

                h2 = self._vit_exact_ln(x, blk["n2_w"], blk["n2_b"], VIT_DIM)
                fc1 = self._vit_mm(h2, blk["fc1_w"], blk["fc1_b"], all_reduce=False)
                ttnn.deallocate(h2)
                fc1a = self._vit_gelu_tanh(fc1)
                ttnn.deallocate(fc1)
                x_next = self._vit_mm(fc1a, blk["fc2_w"], blk["fc2_b"], all_reduce=(self.tp > 1), res=x)
                ttnn.deallocate(fc1a)
                ttnn.deallocate(x)
                x = x_next

                if i in ds_index_map:
                    ds_dev_packs.append(self._run_merger_device(x, n_real, self.vit_deepstack[ds_index_map[i]], pre_shuffle_norm=False))

            merged_dev_pack = self._run_merger_device(x, n_real, self.vit_merger, pre_shuffle_norm=True)
            ttnn.deallocate(x)
            x = None
            if attn_mask_d is not None:
                ttnn.deallocate(attn_mask_d)
                attn_mask_d = None
            if mask_1d_f32 is not None:
                ttnn.deallocate(mask_1d_f32)
                mask_1d_f32 = None

            ds_per_item = [[] for _ in range(bsz)]
            while ds_dev_packs:
                dp = ds_dev_packs.pop(0)
                ds_batch = self._merger_dev_to_host(dp)
                for b in range(bsz):
                    ds_per_item[b].append(ds_batch[b])
            mp = merged_dev_pack
            merged_dev_pack = None
            merged_batch = self._merger_dev_to_host(mp)
            return [(merged_batch[b], ds_per_item[b]) for b in range(bsz)]
        except BaseException:
            for _t in (x_in, x_pe, x, attn_mask_d, mask_1d_f32):
                if _t is not None:
                    try:
                        if not hasattr(_t, "is_allocated") or _t.is_allocated():
                            ttnn.deallocate(_t)
                    except Exception:
                        pass
            for _dp in ([merged_dev_pack] if merged_dev_pack is not None else []) + list(ds_dev_packs):
                _t = _dp[0] if isinstance(_dp, tuple) and _dp else None
                if _t is not None:
                    try:
                        if not hasattr(_t, "is_allocated") or _t.is_allocated():
                            ttnn.deallocate(_t)
                    except Exception:
                        pass
            raise

    def _to_host_replicated(self, t: torch.Tensor, dt):
        """Build host-side tile tensor ready for ttnn.copy_host_to_device_tensor on TP=1 or TP=4."""
        if self.tp > 1:
            return ttnn.from_torch(
                t.contiguous(),
                dtype=dt,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.device),
            )
        return ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT)

    def _release_vit_trace(self) -> None:
        vc = getattr(self, "_vit_trace_cache", None)
        self._vit_trace_cache = None
        if vc is None:
            return
        tid = vc.get("tid")
        if tid is not None:
            try:
                ttnn.release_trace(self.device, tid)
            except Exception:
                pass
        if vc.get("x_in") is not None:
            try:
                ttnn.deallocate(vc["x_in"])
            except Exception:
                pass
        mp = vc.get("merged_pack")
        if mp is not None and mp[0] is not None:
            try:
                ttnn.deallocate(mp[0])
            except Exception:
                pass
        for dp in vc.get("ds_packs") or ():
            if dp is not None and dp[0] is not None:
                try:
                    ttnn.deallocate(dp[0])
                except Exception:
                    pass

    def release_traces(self, *, drop_large_kv: bool = True, max_retain_len: int | None = None) -> None:
        """Release any captured Neg LM and ViT Metal Traces (safe from PriorityDeviceLock before H3/FLUX3).

        Retains prefix KV caches up to H3_QWEN_PREFIX_KV_RETAIN_MAX (default 16384, ~812 MiB/card max on TP=4
        for 16 full-res 1280x704 refs) across same-engine Image edits while guarding free DRAM
        (>= PREFIX_KV_RETAIN_MIN_FREE_DRAM_MIB) and allowing heavy Video (243f / B2) passes to pass max_retain_len=2048.
        """
        self._release_vit_trace()
        tc = getattr(self, "_neg_trace_cache", None)
        self._neg_trace_cache = None
        if tc is not None:
            tid = tc.get("tid")
            if tid is not None:
                try:
                    ttnn.release_trace(self.device, tid)
                except Exception:
                    pass
            for k in ("h_in", "cos_in", "sin_in", "mask_in", "h_out"):
                t = tc.get(k)
                if t is not None:
                    try:
                        ttnn.deallocate(t)
                    except Exception:
                        pass
            for t in tc.get("ds_in") or ():
                if t is not None:
                    try:
                        ttnn.deallocate(t)
                    except Exception:
                        pass
        if not drop_large_kv:
            return
        self._clear_sp_bufs()
        pc = getattr(self, "_prefix_kv_cache", None)
        if pc is not None and pc.get("k_list"):
            kv_len = int(pc["k_list"][0].shape[2])
            eff_len = int(pc["seq_len"]) if pc.get("seq_len") is not None else kv_len
            retain_lim = (
                get_prefix_kv_retain_max()
                if max_retain_len is None
                else max(PREFIX_KV_MIN_MATCH, min(PREFIX_KV_MAX_LEN, int(max_retain_len)))
            )
            dm = dram_mib(self.device)
            free_mib = dm.get("free_mib")
            low_dram = free_mib is not None and float(free_mib) < PREFIX_KV_RETAIN_MIN_FREE_DRAM_MIB
            if low_dram and getattr(self, "_vit_grid_dev_cache", None):
                for grid_ts in list(self._vit_grid_dev_cache.values()):
                    for gt in grid_ts:
                        if gt is not None:
                            try:
                                ttnn.deallocate(gt)
                            except Exception:
                                pass
                self._vit_grid_dev_cache.clear()
            should_drop = (eff_len > retain_lim) or (low_dram and eff_len > PREFIX_KV_HEAVY_VIDEO_RETAIN_LEN)
            if should_drop:
                self._prefix_kv_cache = None
                for t in pc.get("k_list", ()):
                    if t is not None:
                        try:
                            ttnn.deallocate(t)
                        except Exception:
                            pass
                for t in pc.get("v_list", ()):
                    if t is not None:
                        try:
                            ttnn.deallocate(t)
                        except Exception:
                            pass

    def _run_lm_layers(
        self,
        h,
        cos_d,
        sin_d,
        *,
        run_pad: int,
        use_prefix: bool,
        prefix_len: int,
        pcache: dict[str, Any] | None,
        use_fill_cache: bool,
        suf_mask_d,
        sdpa_pc,
        ds_devs: list[Any] | None,
        save_prefix: bool,
        save_p: int,
        new_k_list: list[Any],
        new_v_list: list[Any],
        dealloc_ds: bool = True,
        reuse_kv_lists: tuple[list[Any], list[Any]] | None = None,
        use_sp: bool = False,
    ):
        """Execute all LM layers (used by untraced Pos/Neg, SP long-seq Pos, and Metal-traced Neg)."""
        lm_scale = LM_HEAD_DIM ** -0.5
        use_small_m = run_pad <= QWEN_LM_SMALL_M_THRESH
        use_long_m = run_pad >= QWEN_LM_LONG_M_THRESH
        use_neg_mm = run_pad <= QWEN_LM_NEG_MATMUL_THRESH
        neg_gu_cfg = self.mm_cfg_neg_gu_32 if run_pad <= TILE_SIZE else self.mm_cfg_neg_gu_64
        use_gqa_fused = bool(self.use_fused_gqa_qkv_nrs and self.bh_kernels is not None)
        use_fused_arms = bool(
            self.use_fused_add_rmsnorm and self.bh_kernels is not None and run_pad >= QWEN_LM_FUSED_ARMS_MIN_SEQ
        )

        def _mm_lin(a, b, kc, cfg, op_k: str):
            if use_neg_mm:
                pc1d = self._neg_1d_pcs.get((op_k, run_pad))
                if pc1d is not None:
                    return ttnn.matmul(a, b, program_config=pc1d, compute_kernel_config=kc)
                return ttnn.matmul(a, b, compute_kernel_config=kc, core_grid=self.neg_core_grid)
            return self._lm_mm(a, b, kc=kc, cfg=cfg)

        neg_rms_cfg = self._neg_rms_cfgs.get(run_pad) if use_neg_mm else None

        def _rms_norm(x_t, w_t, kc):
            if neg_rms_cfg is not None:
                sh_mc, rn_pc = neg_rms_cfg
                x_sh = ttnn.to_memory_config(x_t, sh_mc)
                n_sh = ttnn.rms_norm(
                    x_sh, epsilon=LM_EPS, weight=w_t, memory_config=sh_mc, program_config=rn_pc, compute_kernel_config=kc
                )
                ttnn.deallocate(x_sh)
                out_t = ttnn.to_memory_config(n_sh, ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(n_sh)
                return out_t
            return ttnn.rms_norm(x_t, epsilon=LM_EPS, weight=w_t, compute_kernel_config=kc)

        # Truncate block_hashes BEFORE fill_cache overwrites [prefix_len..prefix_len+run_pad) in-place,
        # so a future prompt extending an earlier prompt can never silently attend to overwritten K/V slots.
        if use_prefix and use_fill_cache and pcache is not None and "block_hashes" in pcache:
            pcache["block_hashes"] = list(pcache["block_hashes"])[: prefix_len // TILE_SIZE]

        pre_n = None
        h2 = None
        n_sp = n = qkv = q = k = v = qn = kn = qj = qa = qb = qr = kj = ka = kb = kr = None
        kp = vp = k_all = v_all = attn_flat = o_proj = o_red = n2_sp = n2 = gu_raw = gate = up = sw = down = down_red = n_next_sp = None
        k_buf = v_buf = None
        n_layers = len(self.lm_layers)
        succeeded = False
        try:
            for i, ly in enumerate(self.lm_layers):
                ly_kc = ly["kc"]
                ly_kc_mlp = ly.get("kc_mlp", ly_kc)
                ly_cfg = self.mm_cfg_small_m if use_small_m else (self.mm_cfg_long if use_long_m else ly["cfg"])
                ly_cfg_mlp = (
                    self.mm_cfg_small_m
                    if use_small_m
                    else (self.mm_cfg_long_mlp if (use_long_m and not ly.get("is_exact", False)) else ly_cfg)
                )
                if pre_n is not None:
                    n = pre_n
                    pre_n = None
                elif use_sp:
                    n_sp = _rms_norm(h, ly["in_norm"], ly_kc)
                    n = self._all_gather_sp(n_sp)
                    ttnn.deallocate(n_sp); n_sp = None
                else:
                    n = _rms_norm(h, ly["in_norm"], ly_kc)
                qkv = _mm_lin(n, ly["w_qkv"], ly_kc, ly_cfg, "qkv")
                if use_sp:
                    self._release_ag(n); n = None
                else:
                    ttnn.deallocate(n); n = None

                if use_gqa_fused:
                    qr, kr, v = self.bh_kernels.qwen_gqa_qkv_nrs(
                        qkv,
                        ly["q_norm32"],
                        ly["k_norm32"],
                        cos_d,
                        sin_d,
                        self.lm_heads_local,
                        self.lm_kv_heads_local,
                        out_dtype=ttnn.bfloat16,
                    )
                    ttnn.deallocate(qkv); qkv = None
                else:
                    q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                        qkv,
                        num_heads=self.lm_heads_local,
                        num_kv_heads=self.lm_kv_heads_local,
                        transpose_k_heads=False,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    ttnn.deallocate(qkv); qkv = None

                    qn = ttnn.rms_norm(q, epsilon=LM_EPS, weight=ly["q_norm"], compute_kernel_config=ly_kc)
                    ttnn.deallocate(q); q = None
                    kn = ttnn.rms_norm(k, epsilon=LM_EPS, weight=ly["k_norm"], compute_kernel_config=ly_kc)
                    ttnn.deallocate(k); k = None

                    qj = ttnn.matmul(qn, self.lm_jrot, compute_kernel_config=self.kc_exact)
                    qa = ttnn.mul(qn, cos_d)
                    qb = ttnn.mul(qj, sin_d)
                    ttnn.deallocate(qn); qn = None
                    ttnn.deallocate(qj); qj = None
                    qr = ttnn.add(qa, qb)
                    ttnn.deallocate(qa); qa = None
                    ttnn.deallocate(qb); qb = None

                    kj = ttnn.matmul(kn, self.lm_jrot, compute_kernel_config=self.kc_exact)
                    ka = ttnn.mul(kn, cos_d)
                    kb = ttnn.mul(kj, sin_d)
                    ttnn.deallocate(kn); kn = None
                    ttnn.deallocate(kj); kj = None
                    kr = ttnn.add(ka, kb)
                    ttnn.deallocate(ka); ka = None
                    ttnn.deallocate(kb); kb = None

                if use_prefix and pcache is not None:
                    kp_full = pcache["k_list"][i]
                    vp_full = pcache["v_list"][i]
                    if use_fill_cache:
                        ttnn.fill_cache(kp_full, kr, 0, update_idx=prefix_len)
                        ttnn.fill_cache(vp_full, v, 0, update_idx=prefix_len)
                        ttnn.deallocate(kr); kr = None
                        ttnn.deallocate(v); v = None
                        attn_flat = ttnn.transformer.scaled_dot_product_attention(
                            qr, kp_full, vp_full,
                            attn_mask=suf_mask_d,
                            is_causal=False,
                            scale=lm_scale,
                            program_config=sdpa_pc,
                            compute_kernel_config=self.kc_sdpa,
                            output_concat_heads=True,
                        )
                        ttnn.deallocate(qr); qr = None
                    else:
                        if int(kp_full.shape[2]) > prefix_len:
                            kp = ttnn.slice(kp_full, [0, 0, 0, 0], [1, self.lm_kv_heads_local, prefix_len, LM_HEAD_DIM])
                            vp = ttnn.slice(vp_full, [0, 0, 0, 0], [1, self.lm_kv_heads_local, prefix_len, LM_HEAD_DIM])
                            k_all = ttnn.concat([kp, kr], dim=2)
                            v_all = ttnn.concat([vp, v], dim=2)
                            ttnn.deallocate(kp); kp = None
                            ttnn.deallocate(vp); vp = None
                        else:
                            k_all = ttnn.concat([kp_full, kr], dim=2)
                            v_all = ttnn.concat([vp_full, v], dim=2)
                        ttnn.deallocate(kr); kr = None
                        ttnn.deallocate(v); v = None
                        attn_flat = ttnn.transformer.scaled_dot_product_attention(
                            qr, k_all, v_all,
                            attn_mask=suf_mask_d,
                            is_causal=False,
                            scale=lm_scale,
                            program_config=sdpa_pc,
                            compute_kernel_config=self.kc_sdpa,
                            output_concat_heads=True,
                        )
                        ttnn.deallocate(qr); qr = None
                        ttnn.deallocate(k_all); k_all = None
                        ttnn.deallocate(v_all); v_all = None
                else:
                    attn_flat = ttnn.transformer.scaled_dot_product_attention(
                        qr, kr, v,
                        is_causal=True,
                        scale=lm_scale,
                        program_config=sdpa_pc,
                        compute_kernel_config=self.kc_sdpa,
                        output_concat_heads=True,
                    )
                    ttnn.deallocate(qr); qr = None
                    if save_prefix:
                        kv_cap = bucket_prefix_kv_cap(run_pad, save_p)
                        if reuse_kv_lists is not None and len(reuse_kv_lists[0]) > i:
                            k_buf_r = reuse_kv_lists[0][i]
                            v_buf_r = reuse_kv_lists[1][i]
                            ttnn.fill_cache(k_buf_r, kr, 0, update_idx=0)
                            ttnn.fill_cache(v_buf_r, v, 0, update_idx=0)
                            ttnn.deallocate(kr); kr = None
                            ttnn.deallocate(v); v = None
                            new_k_list.append(k_buf_r)
                            new_v_list.append(v_buf_r)
                        elif kv_cap == run_pad:
                            new_k_list.append(kr); kr = None
                            new_v_list.append(v); v = None
                        else:
                            k_buf = ttnn.zeros(
                                (1, self.lm_kv_heads_local, kv_cap, LM_HEAD_DIM),
                                dtype=ttnn.bfloat16,
                                layout=ttnn.TILE_LAYOUT,
                                device=self.device,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            )
                            v_buf = ttnn.zeros(
                                (1, self.lm_kv_heads_local, kv_cap, LM_HEAD_DIM),
                                dtype=ttnn.bfloat16,
                                layout=ttnn.TILE_LAYOUT,
                                device=self.device,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            )
                            ttnn.fill_cache(k_buf, kr, 0, update_idx=0)
                            ttnn.fill_cache(v_buf, v, 0, update_idx=0)
                            ttnn.deallocate(kr); kr = None
                            ttnn.deallocate(v); v = None
                            new_k_list.append(k_buf); k_buf = None
                            new_v_list.append(v_buf); v_buf = None
                    else:
                        ttnn.deallocate(kr); kr = None
                        ttnn.deallocate(v); v = None

                o_proj = _mm_lin(attn_flat, ly["w_o"], ly_kc, ly_cfg, "wo")
                ttnn.deallocate(attn_flat); attn_flat = None
                ly_fused_arms = bool(use_fused_arms and not ly.get("is_exact", False))
                if use_sp:
                    o_red = self._reduce_scatter_sp(o_proj, slot=0)
                    ttnn.deallocate(o_proj); o_proj = None
                    if ly_fused_arms:
                        h2, n2_sp = self.bh_kernels.add_rmsnorm_bfp8(h, o_red, ly["post_norm"], out_dtype=ttnn.bfloat16)
                        ttnn.deallocate(h); h = None
                        self._release_rs(o_red); o_red = None
                    else:
                        h2 = ttnn.add(h, o_red)
                        ttnn.deallocate(h); h = None
                        self._release_rs(o_red); o_red = None
                        n2_sp = _rms_norm(h2, ly["post_norm"], ly_kc)
                    n2 = self._all_gather_sp(n2_sp)
                    ttnn.deallocate(n2_sp); n2_sp = None
                else:
                    if self.tp > 1:
                        o_proj_ar = ttnn.all_reduce(
                            o_proj, cluster_axis=1, num_links=self.ccl_num_links, topology=ttnn.Topology.Ring
                        )
                        ttnn.deallocate(o_proj)
                        o_proj = o_proj_ar
                    if ly_fused_arms:
                        h2, n2 = self.bh_kernels.add_rmsnorm_bfp8(h, o_proj, ly["post_norm"], out_dtype=ttnn.bfloat16)
                        ttnn.deallocate(h); h = None
                        ttnn.deallocate(o_proj); o_proj = None
                    else:
                        h2 = ttnn.add(h, o_proj)
                        ttnn.deallocate(h); h = None
                        ttnn.deallocate(o_proj); o_proj = None
                        n2 = _rms_norm(h2, ly["post_norm"], ly_kc)
                if self.fuse_swiglu:
                    gu_pc1d = self._neg_1d_pcs.get(("gu", run_pad)) if use_neg_mm else None
                    if gu_pc1d is not None and self.bh_kernels is not None:
                        gu_raw = ttnn.matmul(n2, ly["w_gu"], program_config=gu_pc1d, compute_kernel_config=ly_kc_mlp)
                        if use_sp:
                            self._release_ag(n2); n2 = None
                        else:
                            ttnn.deallocate(n2); n2 = None
                        sw = self.bh_kernels.qwen_swiglu_tilepairs(gu_raw)
                        ttnn.deallocate(gu_raw); gu_raw = None
                    else:
                        sw = self._lm_mm(n2, ly["w_gu"], kc=ly_kc_mlp, cfg=neg_gu_cfg if use_neg_mm else ly_cfg_mlp, fuse_swiglu=True)
                        if use_sp:
                            self._release_ag(n2); n2 = None
                        else:
                            ttnn.deallocate(n2); n2 = None
                else:
                    gate = _mm_lin(n2, ly["w_gate"], ly_kc_mlp, ly_cfg_mlp, "gate")
                    up = _mm_lin(n2, ly["w_up"], ly_kc_mlp, ly_cfg_mlp, "up")
                    if use_sp:
                        self._release_ag(n2); n2 = None
                    else:
                        ttnn.deallocate(n2); n2 = None
                    sw = ttnn.mul(
                        gate,
                        up,
                        input_tensor_a_activations=[ttnn._ttnn.activation.EltwiseUnaryWithParam(ttnn.UnaryOpType.SILU)],
                    )
                    ttnn.deallocate(gate); gate = None
                    ttnn.deallocate(up); up = None

                down = _mm_lin(sw, ly["w_down"], ly_kc_mlp, ly_cfg, "dn")
                ttnn.deallocate(sw); sw = None
                has_ds_here = bool(ds_devs is not None and i < len(ds_devs) and ds_devs[i] is not None)
                can_fuse_next = bool(
                    use_fused_arms
                    and (not has_ds_here)
                    and (i + 1 < n_layers)
                    and (not self.lm_layers[i + 1].get("is_exact", False))
                )
                if use_sp:
                    down_red = self._reduce_scatter_sp(down, slot=1)
                    ttnn.deallocate(down); down = None
                    if can_fuse_next:
                        h, n_next_sp = self.bh_kernels.add_rmsnorm_bfp8(
                            h2, down_red, self.lm_layers[i + 1]["in_norm"], out_dtype=ttnn.bfloat16
                        )
                        ttnn.deallocate(h2); h2 = None
                        self._release_rs(down_red); down_red = None
                        pre_n = self._all_gather_sp(n_next_sp)
                        ttnn.deallocate(n_next_sp); n_next_sp = None
                    else:
                        h = ttnn.add(h2, down_red)
                        ttnn.deallocate(h2); h2 = None
                        self._release_rs(down_red); down_red = None
                else:
                    if self.tp > 1:
                        down_ar = ttnn.all_reduce(
                            down, cluster_axis=1, num_links=self.ccl_num_links, topology=ttnn.Topology.Ring
                        )
                        ttnn.deallocate(down)
                        down = down_ar
                    if can_fuse_next:
                        h, pre_n = self.bh_kernels.add_rmsnorm_bfp8(
                            h2, down, self.lm_layers[i + 1]["in_norm"], out_dtype=ttnn.bfloat16
                        )
                        ttnn.deallocate(h2); h2 = None
                        ttnn.deallocate(down); down = None
                    else:
                        h = ttnn.add(h2, down)
                        ttnn.deallocate(h2); h2 = None
                        ttnn.deallocate(down); down = None

                if has_ds_here and ds_devs is not None:
                    h_ds = ttnn.add(h, ds_devs[i])
                    ttnn.deallocate(h)
                    if dealloc_ds:
                        ttnn.deallocate(ds_devs[i])
                        ds_devs[i] = None
                    h = h_ds
            succeeded = True
            return h
        finally:
            if not succeeded:
                for _ag in (pre_n, n, n2):
                    if _ag is not None:
                        try:
                            if use_sp:
                                self._release_ag(_ag)
                            elif not hasattr(_ag, "is_allocated") or _ag.is_allocated():
                                ttnn.deallocate(_ag)
                        except Exception:
                            pass
                for _rs in (o_red, down_red):
                    if _rs is not None:
                        try:
                            self._release_rs(_rs)
                        except Exception:
                            pass
                seen_ids: set[int] = set()
                for _t in (
                    h2, h, n_sp, qkv, q, k, v, qn, kn, qj, qa, qb, qr, kj, ka, kb, kr,
                    kp, vp, k_all, v_all, attn_flat, o_proj, n2_sp, gu_raw, gate, up, sw, down,
                    n_next_sp, k_buf, v_buf,
                ):
                    if _t is not None and id(_t) not in seen_ids:
                        seen_ids.add(id(_t))
                        try:
                            if not hasattr(_t, "is_allocated") or _t.is_allocated():
                                ttnn.deallocate(_t)
                        except Exception:
                            pass

    def _init_vit_nvme_cache(self):
        try:
            import h3_weight_cache as wc
        except Exception:
            return None
        if not wc.ref_nvme_cache_enabled():
            return None
        return wc.NvmeTensorDiskCache(
            wc.get_ref_nvme_cache_root(),
            namespace="qwen_vit",
            max_total_bytes=wc.get_ref_nvme_max_bytes("qwen_vit"),
        )

    def _vit_nvme_key(self, ckey: bytes) -> str:
        sig = f"qwen_vit_v1|{os.path.basename(str(self.ckpt_path))}|{int(self.vit_fp32)}|".encode("utf-8")
        return hashlib.blake2b(sig + ckey, digest_size=VIT_CACHE_HASH_BYTES).hexdigest()

    def _vit_host_lock_obj(self) -> threading.Lock:
        lk = getattr(self, "_vit_host_lock", None)
        if lk is None:
            lk = threading.Lock()
            self._vit_host_lock = lk
        return lk

    def _vit_nvme_get(self, ckey: bytes) -> tuple[torch.Tensor, list[torch.Tensor]] | None:
        nc = getattr(self, "_vit_nvme_cache", None)
        if nc is None:
            return None
        hit = nc.get(self._vit_nvme_key(ckey))
        if hit is None:
            return None
        tensors, meta = hit
        if "merged" not in tensors:
            return None
        merged = tensors["merged"]
        n_ds = int(meta.get("n_ds", 0))
        if n_ds != len(VIT_DEEPSTACK_LAYERS):
            return None
        if merged.ndim != 2 or int(merged.shape[1]) != LM_DIM:
            return None
        ds_list = [tensors[f"ds_{i}"] for i in range(n_ds) if f"ds_{i}" in tensors]
        if len(ds_list) != n_ds or any(tuple(d.shape) != tuple(merged.shape) for d in ds_list):
            return None
        with self._vit_host_lock_obj():
            self._vit_nvme_hits = getattr(self, "_vit_nvme_hits", 0) + 1
        return merged, ds_list

    def _vit_nvme_put(self, ckey: bytes, merged: torch.Tensor, deepstack: list[torch.Tensor]) -> None:
        nc = getattr(self, "_vit_nvme_cache", None)
        if nc is None:
            return
        try:
            payload = {"merged": merged}
            for i, d_t in enumerate(deepstack):
                payload[f"ds_{i}"] = d_t
            nc.put(self._vit_nvme_key(ckey), payload, meta={"n_ds": len(deepstack)})
        except Exception as exc:
            print(f"[qwen3vl] WARN: ViT NVMe cache write failed ({exc})", flush=True)

    def encode_vision_blocks_batch(
        self, items: list[tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, bytes]]
    ) -> list[tuple[torch.Tensor, list[torch.Tensor]]]:
        """Encode multiple vision blocks, reusing _vit_host_cache + optional NVMe cache and micro-batching misses."""
        if not items:
            return []
        cache = getattr(self, "_vit_host_cache", None)
        host_lock = self._vit_host_lock_obj()
        results: list[tuple[torch.Tensor, list[torch.Tensor]] | None] = [None] * len(items)
        misses_by_grid: dict[tuple[tuple[int, ...], ...], list[tuple[list[int], bytes | None, torch.Tensor, torch.Tensor]]] = {}
        pending_by_ckey: dict[bytes, tuple[list[int], bytes | None, torch.Tensor, torch.Tensor]] = {}

        for idx, item in enumerate(items):
            if len(item) == QKV_PARTS:
                flat, grid, pre_ckey = item
                ckey = pre_ckey if cache is not None else None
            else:
                flat, grid = item
                ckey = self._vit_block_cache_key(flat, grid) if cache is not None else None
            if cache is not None and ckey is not None:
                with host_lock:
                    if ckey in cache:
                        cache.move_to_end(ckey)
                        self._vit_cache_hits = getattr(self, "_vit_cache_hits", 0) + 1
                        results[idx] = cache[ckey]
                        continue
            if cache is not None and ckey is not None:
                nvme_res = self._vit_nvme_get(ckey)
                if nvme_res is not None:
                    with host_lock:
                        cache[ckey] = nvme_res
                        cache.move_to_end(ckey)
                        while len(cache) > VIT_HOST_CACHE_MAX:
                            cache.popitem(last=False)
                        self._vit_cache_hits = getattr(self, "_vit_cache_hits", 0) + 1
                    results[idx] = nvme_res
                    continue
            if ckey is not None and ckey in pending_by_ckey:
                pending_by_ckey[ckey][0].append(idx)
                with host_lock:
                    self._vit_cache_hits = getattr(self, "_vit_cache_hits", 0) + 1
                continue
            if cache is not None:
                with host_lock:
                    self._vit_cache_misses = getattr(self, "_vit_cache_misses", 0) + 1
            if self.vit_device == "cpu" and self.cpu_vit is not None:
                res = self.cpu_vit.encode(flat, grid)
                results[idx] = res
                if cache is not None and ckey is not None:
                    with host_lock:
                        cache[ckey] = res
                        cache.move_to_end(ckey)
                        while len(cache) > VIT_HOST_CACHE_MAX:
                            cache.popitem(last=False)
                    self._vit_nvme_put(ckey, res[0], res[1])
                continue
            gkey = tuple(tuple(int(v) for v in row) for row in grid.tolist())
            entry = ([idx], ckey, flat, grid)
            misses_by_grid.setdefault(gkey, []).append(entry)
            if ckey is not None:
                pending_by_ckey[ckey] = entry

        if misses_by_grid and getattr(self, "_neg_trace_cache", None) is not None:
            self.release_traces(drop_large_kv=False)
        for group in misses_by_grid.values():
            n_pad = align_up(int(group[0][2].shape[0]), TILE_SIZE)
            max_b = VIT_MAX_BATCH_SMALL if n_pad <= VIT_SMALL_SEQ_THRESH else VIT_MAX_BATCH_LARGE
            for start in range(0, len(group), max_b):
                chunk = group[start : start + max_b]
                flats = [fl for _idxs, _ckey, fl, _gr in chunk]
                _, _, _, grid = chunk[0]
                batch_out = self._encode_vision_batch_device(flats, grid)
                for (orig_idxs, ckey, _fl, _gr), res in zip(chunk, batch_out):
                    for orig_idx in orig_idxs:
                        results[orig_idx] = res
                    if cache is not None and ckey is not None:
                        with host_lock:
                            cache[ckey] = res
                            cache.move_to_end(ckey)
                            while len(cache) > VIT_HOST_CACHE_MAX:
                                cache.popitem(last=False)
                        self._vit_nvme_put(ckey, res[0], res[1])

        return [r for r in results if r is not None]

    def encode_vision_block(
        self, flatten_patches: torch.Tensor, grid_thw: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run 27-block FP32 ViT + main merger + 3 DeepStack mergers (host-RAM LRU cached)."""
        return self.encode_vision_blocks_batch([(flatten_patches, grid_thw)])[0]

    # ---- Tokenize + splice vision blocks (supports t2va, fl2va, ref2va incl. Blender videos) ----
    def _text_ids(self, s: str) -> list[int]:
        return self.tokenizer(s, add_special_tokens=False)["input_ids"]

    def prepare_sequence_host(
        self,
        prompt: str,
        images: list[Any] | None = None,
        ref_items: list[dict[str, Any]] | None = None,
        picture_label: str = DEFAULT_PICTURE_LABEL,
    ) -> list[tuple[str, Any]]:
        """Run all pure-CPU tokenization, embed lookup, vision patchification, and BLAKE2b outside dev_lock."""
        plan: list[tuple[str, Any]] = []
        media_lock = getattr(self, "_vit_media_lock", None)
        if media_lock is None:
            media_lock = threading.Lock()
            self._vit_media_lock = media_lock
        media_cache = getattr(self, "_vit_media_cache", None)
        if media_cache is None:
            media_cache = OrderedDict()
            self._vit_media_cache = media_cache

        def _lookup_media_cache(mkey: bytes) -> list[tuple[bytes, torch.Tensor]]:
            with media_lock:
                entry = media_cache.get(mkey)
                if entry is None:
                    raise KeyError("vit_cache_miss")
                media_cache.move_to_end(mkey)
                return list(entry)

        def add_text(s: str) -> None:
            ids = self._text_ids(s)
            if ids:
                plan.append(("emb", self.embed_tokens[torch.tensor(ids, dtype=torch.long)]))

        def add_token_id(tid: int) -> None:
            plan.append(("emb", self.embed_tokens[tid : tid + 1]))

        def _unpack_u8(t: torch.Tensor) -> torch.Tensor:
            if t.dtype == torch.uint8:
                return t.to(torch.float32) / PIXEL_SCALE_NORM
            return t

        def add_vision(data: torch.Tensor, video_block: bool = False, media_key: bytes | None = None) -> None:
            add_token_id(VISION_START_ID)
            data_f = _unpack_u8(data)
            flat, grid = process_video_block_patches(data_f) if video_block else process_image_patches(data_f)
            ckey = self._vit_block_cache_key(flat, grid)
            plan.append(("vit", (flat, grid, ckey, media_key)))
            add_token_id(VISION_END_ID)

        def add_cached_vision_block(ckey: bytes, grid: torch.Tensor, mkey: bytes | None = None) -> None:
            add_token_id(VISION_START_ID)
            plan.append(("vit_hit", (ckey, grid, mkey)))
            add_token_id(VISION_END_ID)

        if ref_items:
            counters = {"image": 0, "audio": 0, "video": 0}
            for item in ref_items:
                kind = item["type"]
                counters[kind] += 1
                mkey = item.get("media_key")
                if kind == "image":
                    add_text(f"<Picture {counters['image']}>: ")
                    if item.get("data") is None and mkey is not None:
                        entry = _lookup_media_cache(mkey)
                        ckey_c, grid_c = entry[0]
                        add_cached_vision_block(ckey_c, grid_c, mkey)
                    else:
                        add_vision(item["data"], video_block=False, media_key=mkey)
                elif kind == "audio":
                    add_text(f"<Audio {counters['audio']}>: ")
                elif kind == "video":
                    add_text(f"<Video {counters['video']}>: ")
                    if item.get("data") is None and mkey is not None:
                        entry = _lookup_media_cache(mkey)
                        timestamps = item.get("timestamps")
                        if timestamps is None:
                            timestamps = [i / float(VIDEO_REF_SAMPLE_FPS) for i in range(len(entry) * 2)]
                        for b_idx, (ckey_c, grid_c) in enumerate(entry):
                            idx0 = b_idx * 2
                            idx1 = min(idx0 + 1, len(timestamps) - 1)
                            block_ts = (timestamps[idx0] + timestamps[idx1]) / 2.0
                            add_text(f"<{block_ts:.1f} seconds>")
                            add_cached_vision_block(ckey_c, grid_c, mkey)
                    else:
                        frames = item["data"]
                        timestamps = item.get("timestamps")
                        if timestamps is None:
                            timestamps = [i / float(VIDEO_REF_SAMPLE_FPS) for i in range(frames.shape[0])]
                        if frames.shape[0] % 2 == 1:
                            frames = torch.cat((frames, frames[-1:]), dim=0)
                            timestamps = list(timestamps) + [timestamps[-1]]
                        v_blocks: list[tuple[bytes, torch.Tensor]] = []
                        for idx in range(0, frames.shape[0], 2):
                            block_ts = (timestamps[idx] + timestamps[idx + 1]) / 2.0
                            add_text(f"<{block_ts:.1f} seconds>")
                            add_vision(frames[idx : idx + 2], video_block=True, media_key=None)
                            _flat_v, grid_v, ckey_v, _ = plan[-2][1]
                            v_blocks.append((ckey_v, grid_v))
                        if mkey is not None:
                            plan.append(("vit_media_register", (mkey, v_blocks)))
                else:
                    raise ValueError(f"Unknown ref_item type: {kind!r}")
        elif images:
            for i, img in enumerate(images):
                add_text(picture_label % (i + 1))
                if isinstance(img, dict) and img.get("data") is None and img.get("media_key") is not None:
                    entry = _lookup_media_cache(img["media_key"])
                    ckey_c, grid_c = entry[0]
                    add_cached_vision_block(ckey_c, grid_c, img["media_key"])
                elif isinstance(img, dict) and img.get("data") is not None:
                    add_vision(img["data"], video_block=False, media_key=img.get("media_key"))
                else:
                    add_vision(img, video_block=False)

        add_text(prompt)
        if not plan:
            add_token_id(PAD_TOKEN_ID)
        return plan

    def _finish_sequence_sparse(
        self, host_plan: list[tuple[str, Any]]
    ) -> tuple[list[torch.Tensor], int, list[dict[str, Any]], torch.Tensor, list[tuple[int, int, list[torch.Tensor]]]]:
        """Resolve ViT cache misses on-device without materializing full-seq embeds or DeepStack tensors."""
        vit_cache = getattr(self, "_vit_host_cache", None)
        host_lock = self._vit_host_lock_obj()
        media_cache = getattr(self, "_vit_media_cache", None)
        media_lock = getattr(self, "_vit_media_lock", None)
        vit_items = [(p[0], p[1], p[2]) for kind, p in host_plan if kind == "vit"]
        # Release _neg_trace_cache on true RAM misses when NVMe is disabled (when NVMe is enabled,
        # encode_vision_blocks_batch checks RAM + NVMe first and releases strictly on card misses).
        if vit_items:
            if vit_cache is None:
                has_ram_miss = True
            else:
                with host_lock:
                    has_ram_miss = any(ck not in vit_cache for _fl, _gr, ck in vit_items)
        else:
            has_ram_miss = False
        if (
            has_ram_miss
            and getattr(self, "_vit_nvme_cache", None) is None
            and getattr(self, "vit_device", "card") == "card"
            and getattr(self, "_neg_trace_cache", None) is not None
        ):
            self.release_traces(drop_large_kv=False)
        vit_outputs = self.encode_vision_blocks_batch(vit_items) if vit_items else []
        vit_iter = iter(vit_outputs)

        def _store_media_key(mkey: bytes, entries: list[tuple[bytes, torch.Tensor]]) -> None:
            if media_cache is None:
                return
            if media_lock is not None:
                with media_lock:
                    media_cache[mkey] = entries
                    media_cache.move_to_end(mkey)
                    while len(media_cache) > VIT_HOST_CACHE_MAX:
                        media_cache.popitem(last=False)
            else:
                media_cache[mkey] = entries
                media_cache.move_to_end(mkey)
                while len(media_cache) > VIT_HOST_CACHE_MAX:
                    media_cache.popitem(last=False)

        chunks: list[torch.Tensor] = []
        embeds_info: list[dict[str, Any]] = []
        ds_spans: list[tuple[int, int, list[torch.Tensor]]] = []
        cursor = 0
        for kind, payload in host_plan:
            if kind == "emb":
                chunks.append(payload)
                cursor += int(payload.shape[0])
            elif kind == "vit_media_register":
                mkey_v, v_blocks_reg = payload
                _store_media_key(mkey_v, v_blocks_reg)
            elif kind == "vit_hit":
                ckey, grid = payload[0], payload[1]
                mkey_hit = payload[2] if len(payload) > 2 else None
                hit_val = None
                if vit_cache is not None:
                    with host_lock:
                        if ckey in vit_cache:
                            vit_cache.move_to_end(ckey)
                            self._vit_cache_hits = getattr(self, "_vit_cache_hits", 0) + 1
                            hit_val = vit_cache[ckey]
                if hit_val is not None:
                    merged, deepstack = hit_val
                else:
                    nvme_res = self._vit_nvme_get(ckey)
                    if nvme_res is None:
                        if mkey_hit is not None and media_cache is not None:
                            if media_lock is not None:
                                with media_lock:
                                    media_cache.pop(mkey_hit, None)
                            else:
                                media_cache.pop(mkey_hit, None)
                        raise KeyError("vit_cache_miss")
                    merged, deepstack = nvme_res
                    with host_lock:
                        if vit_cache is not None:
                            vit_cache[ckey] = nvme_res
                            vit_cache.move_to_end(ckey)
                            while len(vit_cache) > VIT_HOST_CACHE_MAX:
                                vit_cache.popitem(last=False)
                        self._vit_cache_hits = getattr(self, "_vit_cache_hits", 0) + 1
                start = cursor
                size = int(merged.shape[0])
                chunks.append(merged)
                embeds_info.append(
                    {"type": "image", "index": start, "size": size, "grid": grid, "vit_ckey": ckey}
                )
                ds_spans.append((start, start + size, deepstack))
                cursor += size
            else:
                _flat, grid, ckey, mkey = payload
                merged, deepstack = next(vit_iter)
                if mkey is not None:
                    _store_media_key(mkey, [(ckey, grid)])
                start = cursor
                size = int(merged.shape[0])
                chunks.append(merged)
                embeds_info.append(
                    {"type": "image", "index": start, "size": size, "grid": grid, "vit_ckey": ckey}
                )
                ds_spans.append((start, start + size, deepstack))
                cursor += size

        tags = token_tags_from_embeds_info(cursor, embeds_info)
        return chunks, cursor, embeds_info, tags, ds_spans

    @staticmethod
    def _slice_sparse_chunks(chunks: list[torch.Tensor], start: int, end: int) -> torch.Tensor:
        """Materialize ONLY tokens in [start, end) from sparse chunks (skips prefix copy!)."""
        parts: list[torch.Tensor] = []
        cur = 0
        for c in chunks:
            sz = int(c.shape[0])
            c_end = cur + sz
            if c_end > start and cur < end:
                ov0 = max(cur, start) - cur
                ov1 = min(c_end, end) - cur
                parts.append(c[ov0:ov1])
            cur = c_end
            if cur >= end:
                break
        if len(parts) == 1:
            return parts[0]
        return torch.cat(parts, dim=0)

    @staticmethod
    def _slice_sparse_ds(
        ds_spans: list[tuple[int, int, list[torch.Tensor]]],
        start: int,
        end: int,
    ) -> list[torch.Tensor] | None:
        """Materialize ONLY DeepStack spans overlapping [start, end) (0 B allocated on prefix hit!)."""
        overlaps = [(s, max(s, start), min(e, end), ds_list) for s, e, ds_list in ds_spans if e > start and s < end]
        if not overlaps:
            return None
        length = end - start
        out = [torch.zeros((length, LM_DIM), dtype=torch.bfloat16) for _ in range(len(VIT_DEEPSTACK_LAYERS))]
        for s, ov0, ov1, ds_list in overlaps:
            dst0 = ov0 - start
            dst1 = ov1 - start
            src0 = ov0 - s
            src1 = ov1 - s
            for k in range(len(VIT_DEEPSTACK_LAYERS)):
                out[k][dst0:dst1] = ds_list[k][src0:src1]
        if start > 0 and not any(bool(d.any()) for d in out):
            return None
        return out

    def finish_sequence_device(
        self, host_plan: list[tuple[str, Any]]
    ) -> tuple[torch.Tensor, list[dict[str, Any]], torch.Tensor, list[torch.Tensor] | None]:
        """Resolve any ViT cache misses on-device (batched by grid) and splice final embeds + DeepStack tensors."""
        chunks, cursor, embeds_info, tags, ds_spans = self._finish_sequence_sparse(host_plan)
        embeds = self._slice_sparse_chunks(chunks, 0, cursor)
        deepstack_full = self._slice_sparse_ds(ds_spans, 0, cursor)
        return embeds, embeds_info, tags, deepstack_full

    def clear_prefix_kv_cache(self) -> None:
        """Deallocate all device K/V tensors stored in the 1-slot causal prefix cache and release Neg trace."""
        self.release_traces()
        entry = getattr(self, "_prefix_kv_cache", None)
        self._prefix_kv_cache = None
        if entry is None:
            return
        for t in entry.get("k_list", ()):
            if t is not None:
                ttnn.deallocate(t)
        for t in entry.get("v_list", ()):
            if t is not None:
                ttnn.deallocate(t)

    @staticmethod
    def _bucket_prefix_suf_len(run_len: int) -> int:
        for bucket in PREFIX_SUF_BUCKETS:
            if run_len <= bucket:
                return bucket
        return align_up(run_len, TILE_SIZE)

    @staticmethod
    def _prefix_block_hashes_sparse(
        chunks: list[torch.Tensor],
        embeds_info: list[dict[str, Any]],
        position_ids: torch.Tensor | None,
        has_ds: bool,
        n_blocks: int,
    ) -> tuple[list[bytes], bytes]:
        """Bit-identical causal-invariant digests directly over sparse chunks (0 full-seq concat!)."""
        chunk_spans: list[tuple[int, int, torch.Tensor]] = []
        seq_len = 0
        for c in chunks:
            sz = int(c.shape[0])
            chunk_spans.append((seq_len, seq_len + sz, c))
            seq_len += sz

        def _hash_text_span(h_obj, a: int, b: int) -> None:
            for c0, c1, c in chunk_spans:
                if c1 <= a:
                    continue
                if c0 >= b:
                    break
                ov0 = max(a, c0) - c0
                ov1 = min(b, c1) - c0
                h_obj.update(memoryview(c[ov0:ov1].contiguous().view(torch.uint8).numpy()))

        vis_spans: list[tuple[int, int, bytes]] = []
        for e in embeds_info:
            if e.get("type") == "image":
                s = int(e["index"])
                sz = int(e["size"])
                ck = e.get("vit_ckey")
                if ck is None:
                    h_fb = hashlib.blake2b(digest_size=PREFIX_KV_HASH_BYTES)
                    _hash_text_span(h_fb, s, s + sz)
                    ck = h_fb.digest()
                vis_spans.append((s, s + sz, ck))
        vis_spans.sort()

        pos_u8 = (
            position_ids.transpose(0, 1).contiguous().view(torch.uint8).numpy()
            if position_ids is not None
            else None
        )
        has_ds_b = b"1" if has_ds else b"0"

        def _update_range(h_obj, r0: int, r1: int) -> None:
            h_obj.update(has_ds_b)
            if pos_u8 is not None:
                h_obj.update(memoryview(pos_u8[r0:r1]))
            else:
                h_obj.update(f"1d:{r0}:{r1}".encode("ascii"))
            cur = r0
            for vs, ve, ck in vis_spans:
                if ve <= cur:
                    continue
                if vs >= r1:
                    break
                if vs > cur:
                    h_obj.update(b"T")
                    _hash_text_span(h_obj, cur, vs)
                ov0 = max(cur, vs)
                ov1 = min(r1, ve)
                h_obj.update(b"V")
                h_obj.update(ck)
                h_obj.update(struct.pack("<II", ov0 - vs, ov1 - vs))
                cur = ov1
            if cur < r1:
                h_obj.update(b"T")
                _hash_text_span(h_obj, cur, r1)

        hashes: list[bytes] = []
        h_full = hashlib.blake2b(digest_size=PREFIX_KV_HASH_BYTES)
        for b in range(n_blocks):
            t0 = b * TILE_SIZE
            t1 = t0 + TILE_SIZE
            hb = hashlib.blake2b(digest_size=PREFIX_KV_HASH_BYTES)
            _update_range(hb, t0, t1)
            dg = hb.digest()
            hashes.append(dg)
            h_full.update(dg)
        rem_start = n_blocks * TILE_SIZE
        if rem_start < seq_len:
            _update_range(h_full, rem_start, seq_len)
        return hashes, h_full.digest()

    @staticmethod
    def _prefix_block_hashes(
        embeds_h: torch.Tensor,
        embeds_info: list[dict[str, Any]],
        position_ids: torch.Tensor | None,
        ds_full: list[torch.Tensor] | None,
        n_blocks: int,
    ) -> tuple[list[bytes], bytes]:
        """O(text_tokens + vision_blocks) exact causal-invariant digests (~0.25 ms vs 750 ms raw tensor hash!)."""
        return OnCardMiniMaxQwen3VL._prefix_block_hashes_sparse(
            [embeds_h], embeds_info, position_ids, ds_full is not None, n_blocks
        )

    def build_sequence(
        self,
        prompt: str,
        images: list[torch.Tensor] | None = None,
        ref_items: list[dict[str, Any]] | None = None,
        picture_label: str = DEFAULT_PICTURE_LABEL,
    ) -> tuple[torch.Tensor, list[dict[str, Any]], torch.Tensor, list[torch.Tensor] | None]:
        """Build spliced BF16 input embeds [L, 5120], embeds_info, minimax_token_tags [L], and 3x deepstack [L, 5120]."""
        return self.finish_sequence_device(
            self.prepare_sequence_host(prompt, images=images, ref_items=ref_items, picture_label=picture_label)
        )

    # ---- 50-layer LM forward on card 2 / TP=4 ----
    def encode(
        self,
        prompt: str,
        images: list[torch.Tensor] | None = None,
        ref_items: list[dict[str, Any]] | None = None,
        *,
        picture_label: str = DEFAULT_PICTURE_LABEL,
        _precomputed_seq: tuple[torch.Tensor, list[dict[str, Any]], torch.Tensor, list[torch.Tensor] | None, float] | None = None,
        _host_plan: list[tuple[str, Any]] | None = None,
        _have_cond_hash: str = "",
        allow_neg_trace: bool = True,
    ) -> dict[str, Any]:
        """Full Qwen3-VL-32B forward (TP=1 or TP=4) with 1-slot causal prefix KV cache -> dict(cond, tags, timing)."""
        if _precomputed_seq is not None:
            embeds_pre, embeds_info, token_tags, ds_pre, t_vit = _precomputed_seq
            t0 = time.perf_counter() - t_vit
            chunks = [embeds_pre]
            seq_len = int(embeds_pre.shape[0])
            ds_spans = [(0, seq_len, ds_pre)] if ds_pre is not None else []
        elif _host_plan is not None:
            t0 = time.perf_counter()
            chunks, seq_len, embeds_info, token_tags, ds_spans = self._finish_sequence_sparse(_host_plan)
            t_vit = time.perf_counter() - t0
        else:
            t0 = time.perf_counter()
            plan = self.prepare_sequence_host(prompt, images=images, ref_items=ref_items, picture_label=picture_label)
            chunks, seq_len, embeds_info, token_tags, ds_spans = self._finish_sequence_sparse(plan)
            t_vit = time.perf_counter() - t0

        seq_pad = bucket_lm_seq_len(seq_len)
        position_ids = build_qwen2vl_mrope_position_ids(embeds_info, seq_len)
        cos_h, sin_h = build_lm_rope_cos_sin(position_ids, seq_len, seq_pad)

        t_lm0 = time.perf_counter()
        n_full_blocks = seq_len // TILE_SIZE
        cur_block_hashes, cur_full_hash = self._prefix_block_hashes_sparse(
            chunks, embeds_info, position_ids, bool(ds_spans), n_full_blocks if seq_len >= PREFIX_KV_MIN_MATCH else 0
        )

        # Check 1-slot causal prefix KV + hidden cache
        pcache = getattr(self, "_prefix_kv_cache", None)
        if pcache is not None and pcache["seq_len"] == seq_len and pcache["full_hash"] == cur_full_hash:
            self._prefix_kv_hits = getattr(self, "_prefix_kv_hits", 0) + 1
            full_hex = cur_full_hash.hex()
            exact_delta = bool(_have_cond_hash and _have_cond_hash == full_hex)
            out_torch = (
                torch.empty((1, 0, LM_DIM), dtype=torch.bfloat16)
                if exact_delta
                else pcache["cond_host"].clone()
            )
            t_lm = time.perf_counter() - t_lm0
            return {
                "cond": out_torch,
                "minimax_token_tags": token_tags,
                "full_hash": full_hex,
                "parent_hash": full_hex if exact_delta else "",
                "prefix_len": seq_len if exact_delta else 0,
                "cond_is_delta": exact_delta,
                "seq_len": seq_len,
                "seq_pad": seq_pad,
                "vit_s": round(t_vit, TIMING_DECIMALS),
                "lm_s": round(t_lm, TIMING_DECIMALS),
                "total_s": round(time.perf_counter() - t0, TIMING_DECIMALS),
            }

        prefix_len = 0
        if pcache is not None and cur_block_hashes:
            cached_hashes = pcache["block_hashes"]
            max_blk = min(len(cur_block_hashes), len(cached_hashes))
            matched = 0
            while matched < max_blk and cur_block_hashes[matched] == cached_hashes[matched]:
                matched += 1
            cand_p = matched * TILE_SIZE
            if (
                cand_p == seq_len
                and cand_p >= PREFIX_KV_MIN_MATCH
                and pcache.get("cond_host") is not None
                and int(pcache["cond_host"].shape[1]) >= seq_len
            ):
                self._prefix_kv_hits = getattr(self, "_prefix_kv_hits", 0) + 1
                parent_hex_ex = pcache["full_hash"].hex()
                exact_delta = bool(_have_cond_hash and _have_cond_hash == parent_hex_ex)
                cond_exact = (
                    torch.empty((1, 0, LM_DIM), dtype=torch.bfloat16)
                    if exact_delta
                    else pcache["cond_host"][:, :seq_len, :].clone()
                )
                return {
                    "cond": cond_exact,
                    "minimax_token_tags": token_tags,
                    "full_hash": cur_full_hash.hex(),
                    "parent_hash": parent_hex_ex if exact_delta else "",
                    "prefix_len": seq_len if exact_delta else 0,
                    "cond_is_delta": exact_delta,
                    "seq_len": seq_len,
                    "seq_pad": seq_pad,
                    "vit_s": round(t_vit, TIMING_DECIMALS),
                    "lm_s": 0.0,
                    "total_s": round(time.perf_counter() - t0, TIMING_DECIMALS),
                }
            max_suf = min(seq_len // 2, PREFIX_SUF_BUCKETS[-1])
            if cand_p >= PREFIX_KV_MIN_MATCH and cand_p < seq_len and (seq_len - cand_p) <= max_suf:
                prefix_len = cand_p

        use_prefix = prefix_len > 0 and pcache is not None
        if use_prefix:
            self._prefix_kv_hits = getattr(self, "_prefix_kv_hits", 0) + 1
            run_len = seq_len - prefix_len
            run_pad = self._bucket_prefix_suf_len(run_len)
            embeds_run = self._slice_sparse_chunks(chunks, prefix_len, seq_len)
            cos_run = cos_h[:, :, prefix_len : prefix_len + run_len, :]
            sin_run = sin_h[:, :, prefix_len : prefix_len + run_len, :]
            if run_pad > run_len:
                pad_z = torch.zeros((1, 1, run_pad - run_len, LM_HEAD_DIM), dtype=torch.float32)
                pad_o = torch.ones((1, 1, run_pad - run_len, LM_HEAD_DIM), dtype=torch.float32)
                cos_run = torch.cat((cos_run, pad_o), dim=2)
                sin_run = torch.cat((sin_run, pad_z), dim=2)
                embeds_pad = torch.cat(
                    (embeds_run, torch.zeros((run_pad - run_len, LM_DIM), dtype=torch.bfloat16)), dim=0
                )
            else:
                embeds_pad = embeds_run
            ds_run = self._slice_sparse_ds(ds_spans, prefix_len, seq_len)
        else:
            run_len = seq_len
            run_pad = seq_pad
            cos_run = cos_h
            sin_run = sin_h
            embeds_all = self._slice_sparse_chunks(chunks, 0, seq_len)
            if run_pad > run_len:
                embeds_pad = torch.cat(
                    (embeds_all, torch.zeros((run_pad - run_len, LM_DIM), dtype=torch.bfloat16)), dim=0
                )
            else:
                embeds_pad = embeds_all
            ds_run = self._slice_sparse_ds(ds_spans, 0, seq_len)

        save_prefix = (not use_prefix) and (PREFIX_KV_MIN_MATCH <= seq_len <= PREFIX_KV_MAX_LEN) and (n_full_blocks > 0)
        save_p = n_full_blocks * TILE_SIZE if save_prefix else 0
        reuse_kv_lists: tuple[list[Any], list[Any]] | None = None
        if save_prefix:
            want_kv_cap = bucket_prefix_kv_cap(run_pad, save_p)
            if (
                pcache is not None
                and pcache.get("k_list")
                and len(pcache["k_list"]) == len(self.lm_layers)
                and int(pcache["k_list"][0].shape[2]) == want_kv_cap
            ):
                # Reuse static KV buffer addresses in-place so _neg_trace_cache stays hot across shots!
                reuse_kv_lists = (pcache["k_list"], pcache["v_list"])
                self._prefix_kv_cache = None
            else:
                self.clear_prefix_kv_cache()

        elif (not use_prefix) and seq_len > PREFIX_KV_MAX_LEN and pcache is not None:
            self.clear_prefix_kv_cache()
            pcache = None

        h = None
        cos_d = None
        sin_d = None
        suf_mask_d = None
        ds_devs: list[Any] | None = None
        new_k_list: list[Any] = []
        new_v_list: list[Any] = []
        try:
            use_gqa_fused = bool(self.use_fused_gqa_qkv_nrs and self.bh_kernels is not None)
            rope_dt = ttnn.float32 if use_gqa_fused else ttnn.bfloat16
            kv_cap = int(pcache["k_list"][0].shape[2]) if (use_prefix and pcache is not None and pcache["k_list"]) else 0
            use_fill_cache = bool(use_prefix and (prefix_len + run_pad <= kv_cap))

            if use_prefix:
                tot_kv = kv_cap if use_fill_cache else (prefix_len + run_pad)
                q_idx = torch.arange(run_pad, dtype=torch.long).unsqueeze(1) + prefix_len
                k_idx = torch.arange(tot_kv, dtype=torch.long).unsqueeze(0)
                valid_mask = (k_idx <= q_idx) & (k_idx < prefix_len + run_pad)
                mask_h = torch.where(
                    valid_mask,
                    torch.zeros((run_pad, tot_kv), dtype=torch.bfloat16),
                    torch.full((run_pad, tot_kv), SDPA_MASK_NEG_INF, dtype=torch.bfloat16),
                ).reshape(1, 1, run_pad, tot_kv)
                sdpa_pc = ttnn.SDPAProgramConfig(
                    compute_with_storage_grid_size=self.grid,
                    q_chunk_size=min(PREFIX_SDPA_Q_CHUNK, run_pad),
                    k_chunk_size=min(PREFIX_SDPA_K_CHUNK, tot_kv),
                    exp_approx_mode=False,
                )
            elif run_pad <= SDPA_LM_SMALL_SEQ_THRESH:
                mask_h = None
                sdpa_pc = ttnn.SDPAProgramConfig(
                    compute_with_storage_grid_size=self.grid,
                    q_chunk_size=min(SDPA_LM_SMALL_Q_CHUNK, run_pad),
                    k_chunk_size=min(SDPA_LM_SMALL_K_CHUNK, run_pad),
                    exp_approx_mode=False,
                )
            elif run_pad >= SDPA_LM_LONG_SEQ_THRESH:
                mask_h = None
                sdpa_pc = ttnn.SDPAProgramConfig(
                    compute_with_storage_grid_size=self.grid,
                    q_chunk_size=min(SDPA_LM_LONG_Q_CHUNK, run_pad),
                    k_chunk_size=min(SDPA_LM_LONG_K_CHUNK, run_pad),
                    exp_approx_mode=False,
                )
            else:
                mask_h = None
                sdpa_pc = ttnn.SDPAProgramConfig(
                    compute_with_storage_grid_size=self.grid,
                    q_chunk_size=min(SDPA_LM_Q_CHUNK, run_pad),
                    k_chunk_size=min(SDPA_LM_K_CHUNK, run_pad),
                    exp_approx_mode=False,
                )

            can_trace_neg = bool(
                allow_neg_trace
                and use_prefix
                and use_fill_cache
                and run_pad <= QWEN_LM_NEG_MATMUL_THRESH
                and getattr(self, "enable_neg_trace", True)
            )
            if can_trace_neg and pcache is not None and mask_h is not None:
                kv_id = id(pcache["k_list"][0])
                has_ds = ds_run is not None
                tkey = (prefix_len, run_pad, kv_cap, kv_id, has_ds)
                tc = getattr(self, "_neg_trace_cache", None)
                h_4d = embeds_pad.reshape(1, 1, run_pad, LM_DIM)
                ds_pad_list: list[torch.Tensor] = []
                if has_ds and ds_run is not None:
                    for ds_t in ds_run:
                        if run_pad > run_len:
                            ds_t = torch.cat((ds_t, torch.zeros((run_pad - run_len, LM_DIM), dtype=torch.bfloat16)), dim=0)
                        ds_pad_list.append(ds_t.reshape(1, 1, run_pad, LM_DIM))
                pos_sig = (
                    hashlib.blake2b(
                        memoryview(position_ids[:, prefix_len:seq_len].contiguous().view(torch.uint8).numpy()),
                        digest_size=PREFIX_KV_HASH_BYTES,
                    ).digest()
                    if position_ids is not None
                    else ("1d", prefix_len, seq_len)
                )
                ds_entries = [
                    (e.get("vit_ckey"), int(e["index"]), int(e["size"]))
                    for e in embeds_info
                    if e.get("type") == "image" and int(e["index"]) + int(e["size"]) > prefix_len
                ] if has_ds else []
                ds_sig = tuple(ds_entries) if (has_ds and all(ck is not None for ck, _, _ in ds_entries)) else None
                if tc is None or tc["key"] != tkey:
                    self.release_traces(drop_large_kv=False)
                    h_in = cos_in = sin_in = mask_in = h_w = h_w_out = h_c = h_out = tid = None
                    ds_in: list[Any] | None = None
                    try:
                        h_in = self._put(h_4d, ttnn.bfloat16)
                        cos_in = self._put(cos_run, rope_dt)
                        sin_in = self._put(sin_run, rope_dt)
                        mask_in = self._put(mask_h, ttnn.bfloat16)
                        ds_in = [self._put(dt_h, ttnn.bfloat16) for dt_h in ds_pad_list] if has_ds else None
                        # Warmup compile produces exact result for this cold call; read it before capturing trace
                        h_w = ttnn.clone(h_in)
                        h_w_out = self._run_lm_layers(
                            h_w, cos_in, sin_in,
                            run_pad=run_pad, use_prefix=True, prefix_len=prefix_len,
                            pcache=pcache, use_fill_cache=True, suf_mask_d=mask_in,
                            sdpa_pc=sdpa_pc, ds_devs=ds_in, save_prefix=False, save_p=0,
                            new_k_list=[], new_v_list=[], dealloc_ds=False,
                        )
                        h_w = None
                        h_read = ttnn.get_device_tensors(h_w_out)[0] if self.tp > 1 else h_w_out
                        out_run = ttnn.to_torch(h_read).reshape(-1, LM_DIM)[:run_len].to(torch.bfloat16)
                        ttnn.deallocate(h_w_out)
                        h_w_out = None
                        tid = ttnn.begin_trace_capture(self.device, cq_id=0)
                        try:
                            h_c = ttnn.clone(h_in)
                            h_out = self._run_lm_layers(
                                h_c, cos_in, sin_in,
                                run_pad=run_pad, use_prefix=True, prefix_len=prefix_len,
                                pcache=pcache, use_fill_cache=True, suf_mask_d=mask_in,
                                sdpa_pc=sdpa_pc, ds_devs=ds_in, save_prefix=False, save_p=0,
                                new_k_list=[], new_v_list=[], dealloc_ds=False,
                            )
                            h_c = None
                        finally:
                            ttnn.end_trace_capture(self.device, tid, cq_id=0)
                        tc = {
                            "key": tkey,
                            "tid": tid,
                            "h_in": h_in,
                            "cos_in": cos_in,
                            "sin_in": sin_in,
                            "mask_in": mask_in,
                            "ds_in": ds_in,
                            "h_out": h_out,
                            "last_pos_sig": pos_sig,
                            "last_ds_sig": ds_sig,
                        }
                        self._neg_trace_cache = tc
                    except BaseException:
                        if tid is not None:
                            try:
                                ttnn.release_trace(self.device, tid)
                            except Exception:
                                pass
                        for _t in (h_w, h_w_out, h_c, h_out, h_in, cos_in, sin_in, mask_in):
                            if _t is not None:
                                try:
                                    if not hasattr(_t, "is_allocated") or _t.is_allocated():
                                        ttnn.deallocate(_t)
                                except Exception:
                                    pass
                        for _t in (ds_in or ()):
                            if _t is not None:
                                try:
                                    if not hasattr(_t, "is_allocated") or _t.is_allocated():
                                        ttnn.deallocate(_t)
                                except Exception:
                                    pass
                        raise
                else:
                    ttnn.copy_host_to_device_tensor(self._to_host_replicated(h_4d, ttnn.bfloat16), tc["h_in"])
                    if tc.get("last_pos_sig") != pos_sig:
                        ttnn.copy_host_to_device_tensor(self._to_host_replicated(cos_run, rope_dt), tc["cos_in"])
                        ttnn.copy_host_to_device_tensor(self._to_host_replicated(sin_run, rope_dt), tc["sin_in"])
                        tc["last_pos_sig"] = pos_sig
                    if has_ds and tc.get("ds_in") and (ds_sig is None or tc.get("last_ds_sig") != ds_sig):
                        for dt_h, dt_dev in zip(ds_pad_list, tc["ds_in"]):
                            ttnn.copy_host_to_device_tensor(self._to_host_replicated(dt_h, ttnn.bfloat16), dt_dev)
                        tc["last_ds_sig"] = ds_sig
                    if use_fill_cache and pcache is not None and "block_hashes" in pcache:
                        pcache["block_hashes"] = list(pcache["block_hashes"])[: prefix_len // TILE_SIZE]
                    ttnn.execute_trace(self.device, tc["tid"], cq_id=0, blocking=False)
                    h_read = ttnn.get_device_tensors(tc["h_out"])[0] if self.tp > 1 else tc["h_out"]
                    out_run = ttnn.to_torch(h_read).reshape(-1, LM_DIM)[:run_len].to(torch.bfloat16)
                parent_hex = pcache["full_hash"].hex()
                cond_is_delta = bool(_have_cond_hash and _have_cond_hash == parent_hex)
                if cond_is_delta:
                    out_torch = out_run.unsqueeze(0).contiguous()
                else:
                    out_torch = torch.cat((pcache["cond_host"][0, :prefix_len], out_run), dim=0).unsqueeze(0).contiguous()
            else:
                if getattr(self, "_neg_trace_cache", None) is not None:
                    self.release_traces(drop_large_kv=False)
                use_sp = bool(
                    self._use_sp_ring
                    and (not use_prefix)
                    and run_pad >= QWEN_LM_SP_MIN_SEQ
                    and (run_pad % (self.tp * TILE_SIZE)) == 0
                    and os.environ.get("H3_QWEN_LM_SP", "0") == "1"
                )
                h_4d_in = embeds_pad.reshape(1, 1, run_pad, LM_DIM)
                h = self._put_sp(h_4d_in, ttnn.bfloat16) if use_sp else self._put(h_4d_in, ttnn.bfloat16)
                cos_d = self._put(cos_run, rope_dt)
                sin_d = self._put(sin_run, rope_dt)
                if mask_h is not None:
                    suf_mask_d = self._put(mask_h, ttnn.bfloat16)
                if ds_run is not None:
                    ds_devs = []
                    for ds_t in ds_run:
                        if run_pad > run_len:
                            ds_t = torch.cat((ds_t, torch.zeros((run_pad - run_len, LM_DIM), dtype=torch.bfloat16)), dim=0)
                        ds_4d = ds_t.reshape(1, 1, run_pad, LM_DIM)
                        ds_devs.append(self._put_sp(ds_4d, ttnn.bfloat16) if use_sp else self._put(ds_4d, ttnn.bfloat16))

                h_in_lm = h
                h = None
                h = self._run_lm_layers(
                    h_in_lm, cos_d, sin_d,
                    run_pad=run_pad, use_prefix=use_prefix, prefix_len=prefix_len,
                    pcache=pcache, use_fill_cache=use_fill_cache, suf_mask_d=suf_mask_d,
                    sdpa_pc=sdpa_pc, ds_devs=ds_devs, save_prefix=save_prefix, save_p=save_p,
                    new_k_list=new_k_list, new_v_list=new_v_list, reuse_kv_lists=reuse_kv_lists,
                    use_sp=use_sp,
                )
                if use_sp:
                    shards = [ttnn.to_torch(s).reshape(-1, LM_DIM) for s in ttnn.get_device_tensors(h)]
                    out_run = torch.cat(shards, dim=0)[:run_len].to(torch.bfloat16)
                else:
                    h_read = ttnn.get_device_tensors(h)[0] if self.tp > 1 else h
                    out_run = ttnn.to_torch(h_read).reshape(-1, LM_DIM)[:run_len].to(torch.bfloat16)
                if use_prefix:
                    parent_hex = pcache["full_hash"].hex() if pcache is not None else ""
                    cond_is_delta = bool(_have_cond_hash and _have_cond_hash == parent_hex)
                    if cond_is_delta:
                        out_torch = out_run.unsqueeze(0).contiguous()
                    else:
                        out_torch = torch.cat((pcache["cond_host"][0, :prefix_len], out_run), dim=0).unsqueeze(0).contiguous()
                else:
                    parent_hex = ""
                    cond_is_delta = False
                    out_torch = out_run.unsqueeze(0).contiguous()
                    if save_prefix:
                        self._prefix_kv_cache = {
                            "seq_len": seq_len,
                            "full_hash": cur_full_hash,
                            "block_hashes": cur_block_hashes,
                            "cond_host": out_torch.clone(),
                            "k_list": new_k_list,
                            "v_list": new_v_list,
                        }
                        new_k_list = []
                        new_v_list = []
                        reuse_kv_lists = None
        finally:
            def _safe_dealloc(t: Any) -> None:
                if t is not None:
                    try:
                        if not hasattr(t, "is_allocated") or t.is_allocated():
                            ttnn.deallocate(t)
                    except Exception:
                        pass

            _safe_dealloc(h)
            _safe_dealloc(cos_d)
            _safe_dealloc(sin_d)
            _safe_dealloc(suf_mask_d)
            if ds_devs is not None:
                for ds_t in ds_devs:
                    _safe_dealloc(ds_t)
            if reuse_kv_lists is not None:
                self.release_traces(drop_large_kv=False)
                seen_ids: set[int] = set()
                for t in (*new_k_list, *new_v_list, *reuse_kv_lists[0], *reuse_kv_lists[1]):
                    if t is not None and id(t) not in seen_ids:
                        seen_ids.add(id(t))
                        _safe_dealloc(t)
            else:
                for t in new_k_list:
                    _safe_dealloc(t)
                for t in new_v_list:
                    _safe_dealloc(t)
        t_lm = time.perf_counter() - t_lm0
        total_s = time.perf_counter() - t0
        return {
            "cond": out_torch,
            "minimax_token_tags": token_tags,
            "full_hash": cur_full_hash.hex(),
            "parent_hash": parent_hex if use_prefix else "",
            "prefix_len": prefix_len if use_prefix else 0,
            "cond_is_delta": cond_is_delta if use_prefix else False,
            "seq_len": seq_len,
            "seq_pad": seq_pad,
            "vit_s": round(t_vit, TIMING_DECIMALS),
            "lm_s": round(t_lm, TIMING_DECIMALS),
            "total_s": round(total_s, TIMING_DECIMALS),
        }


    def close(self) -> None:
        """Release all device-resident weights and optional kernel scratch (does not close shared MeshDevice)."""
        def _safe_free(t: Any) -> None:
            if t is None:
                return
            try:
                if not hasattr(t, "is_allocated") or t.is_allocated():
                    ttnn.deallocate(t)
            except Exception:
                pass

        self.clear_prefix_kv_cache()
        self._clear_sp_bufs()
        vit_grid = getattr(self, "_vit_grid_dev_cache", None)
        if isinstance(vit_grid, dict):
            for old_ts in vit_grid.values():
                for t in old_ts:
                    _safe_free(t)
            vit_grid.clear()
        if getattr(self, "bh_kernels", None) is not None:
            self.bh_kernels.close()
            self.bh_kernels = None
        for attr in ("lm_jrot", "vit_jrot", "vit_patch_w", "vit_patch_b"):
            t = getattr(self, attr, None)
            if t is not None:
                _safe_free(t)
                setattr(self, attr, None)
        vit_blocks = getattr(self, "vit_blocks", None)
        if isinstance(vit_blocks, list):
            for blk in vit_blocks:
                for t in blk.values():
                    _safe_free(t)
            vit_blocks.clear()
        vit_merger = getattr(self, "vit_merger", None)
        if isinstance(vit_merger, dict):
            for t in vit_merger.values():
                _safe_free(t)
            vit_merger.clear()
        vit_ds = getattr(self, "vit_deepstack", None)
        if isinstance(vit_ds, list):
            for m in vit_ds:
                for t in m.values():
                    _safe_free(t)
            vit_ds.clear()
        lm_layers = getattr(self, "lm_layers", None)
        if isinstance(lm_layers, list):
            for ly in lm_layers:
                for k, v in ly.items():
                    if k not in ("kc", "kc_mlp", "cfg", "is_exact") and v is not None:
                        _safe_free(v)
            lm_layers.clear()


# ---- Persistent HTTP Daemon (t2va / fl2va / ref2va incl. Blender videos) ----

def serve_http(enc: OnCardMiniMaxQwen3VL, host: str, port: int) -> None:
    """Standalone persistent HTTP server with SIGTERM/SIGINT handlers; /health never blocks behind /encode."""
    srv = _build_qwen_http_server(enc, host, port, threading.Lock(), prio=0)

    def _shutdown_handler(signum, _frame):
        print(f"[h3-qwen3vl-http] received signal {signum}, shutting down...", flush=True)
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown_handler)
    signal.signal(signal.SIGINT, _shutdown_handler)
    print(f"[h3-qwen3vl-http] listening on http://{host}:{port} (GET /health, POST /encode)", flush=True)
    srv.serve_forever()
    srv.server_close()


class _QwenStandaloneTracker:
    """Fail-open telemetry recorder for standalone :8198 Qwen3-VL /encode calls (not parent-tracked)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._closed = False
        self._sched_mod: Any = None
        self._telemetry: Any = None
        try:
            tools_d = str(Path(__file__).resolve().parent)
            if tools_d not in sys.path:
                sys.path.insert(0, tools_d)
            import h3_queue_scheduler as _qsched

            self._sched_mod = _qsched
            qlog = Path(os.environ.get("H3_QWEN_EVENTS_LOG", str(_qsched.DEFAULT_SCHEDULER_STATE_DIR / "qwen_events.jsonl")))
            self._telemetry = _qsched.TelemetryLog(qlog)
        except Exception:
            self._sched_mod = None
            self._telemetry = None

    def record(self, *, seq_len: int, total_s: float) -> None:
        with self._lock:
            if self._closed or self._telemetry is None or self._sched_mod is None:
                return
            tel = self._telemetry
            smod = self._sched_mod
        dur_s = round(max(QWEN_STANDALONE_MIN_RENDER_S, float(total_s)), QWEN_STANDALONE_ROUND_DIGITS)
        try:
            tel.record(
                "external_task_done",
                actor=smod.OPERATOR,
                target={
                    "work_id": f"qwen_{uuid.uuid4().hex[:QWEN_WORK_ID_HEX_CHARS]}",
                    "kind": "external",
                    "tenant": smod.OPERATOR,
                    "source": "qwen3-vl",
                    "model": "qwen3_vl",
                    "recipe": {"model": "qwen3_vl"},
                    "summary": f"qwen3-vl encode (S={int(seq_len)})",
                    "created_ms": int(time.time() * 1000),
                },
                metrics={
                    "status": "done",
                    "render_s": dur_s,
                    "stages": {"qwen_s": dur_s},
                },
            )
        except Exception:
            pass

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            tel = self._telemetry
            self._telemetry = None
        if tel is not None:
            try:
                tel.close()
            except Exception:
                pass


def _build_qwen_http_server(
    enc: OnCardMiniMaxQwen3VL,
    host: str,
    port: int,
    device_lock: Any,
    prio: int = 0,
) -> ThreadingHTTPServer:
    """Create a thread-safe Qwen3-VL HTTP server sharing device_lock (zero signal overrides)."""
    ROUND_TOTAL_S_DIGITS = 3
    vit_cpu_lock = threading.Lock()
    cached_dram: list[dict[str, float]] = [dram_mib(enc.device)]
    stats = {"requests": 0, "last_s": 0.0, "total_s": 0.0, "boot_ts": time.time()}
    qwen_stats_lock = threading.Lock()

    def _qwen_stats_snapshot() -> dict[str, Any]:
        with qwen_stats_lock:
            return dict(stats)
    qwen_tracker = _QwenStandaloneTracker()

    def _dev_ctx():
        if getattr(device_lock, "supports_release_traces_only", False):
            return device_lock.acquire(prio, keep_qwen_trace=True, release_traces_only=True)
        if getattr(device_lock, "is_priority_lock", False):
            return device_lock.acquire(prio, keep_qwen_trace=True)
        return device_lock

    sweep_stale_qwen_shm(force=True)
    body_sem = threading.BoundedSemaphore(QWEN_HTTP_MAX_CONCURRENT_READS)

    class _ReusableQwenHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

        def server_close(self) -> None:
            js = getattr(self, "job_store", None)
            if js is not None and callable(getattr(js, "close", None)):
                try:
                    js.close()
                except Exception:
                    pass
            super().server_close()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = QWEN_HTTP_CONN_TIMEOUT_S

        def log_message(self, fmt, *args):
            print(f"[h3-qwen3vl-http] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, code: int, payload: dict[str, Any], *, close: bool = False) -> None:
            raw = json.dumps(payload).encode("utf-8")
            if close:
                self.close_connection = True
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                if close:
                    self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                self.close_connection = True

        def do_GET(self):
            req_path = urllib.parse.urlsplit(self.path).path
            if req_path == "/health":
                pc = getattr(enc, "_prefix_kv_cache", None)
                pkv_len = int(pc.get("seq_len", 0)) if isinstance(pc, dict) and pc.get("k_list") else 0
                host_lock_h = getattr(enc, "_vit_host_lock", None)
                if host_lock_h is not None:
                    with host_lock_h:
                        vc_entries = len(getattr(enc, "_vit_host_cache", ()))
                        vc_hits = getattr(enc, "_vit_cache_hits", 0)
                        vc_misses = getattr(enc, "_vit_cache_misses", 0)
                        vc_nvme_hits = getattr(enc, "_vit_nvme_hits", 0)
                else:
                    vc_entries = len(getattr(enc, "_vit_host_cache", ()))
                    vc_hits = getattr(enc, "_vit_cache_hits", 0)
                    vc_misses = getattr(enc, "_vit_cache_misses", 0)
                    vc_nvme_hits = getattr(enc, "_vit_nvme_hits", 0)
                q_snap = _qwen_stats_snapshot()
                self._send_json(
                    HTTP_OK,
                    {
                        "ok": True,
                        "service": "h3-qwen3vl-card2",
                        "tp": getattr(enc, "tp", 1),
                        "vit_device": enc.vit_device,
                        "vit_fp32": enc.vit_fp32,
                        "attn_bf16": enc.attn_bf16,
                        "fidelity": enc.fidelity,
                        "fp32_acc": enc.fp32_acc,
                        "fuse_swiglu": enc.fuse_swiglu,
                        "bf16_layers": sorted(enc.bf16_layers),
                        "load_s": round(enc.load_s, 2),
                        "dram": dict(cached_dram[0]),
                        "requests": q_snap["requests"],
                        "last_s": q_snap["last_s"],
                        "total_s": round(float(q_snap["total_s"]), ROUND_TOTAL_S_DIGITS),
                        "vit_cache_entries": vc_entries,
                        "vit_cache_hits": vc_hits,
                        "vit_cache_misses": vc_misses,
                        "vit_nvme_hits": vc_nvme_hits,
                        "prefix_kv_hits": getattr(enc, "_prefix_kv_hits", 0),
                        "prefix_kv_len": pkv_len,
                        "busy": device_lock.locked(),
                        "modes": ["t2va", "fl2va", "ref2va", "image"],
                    },
                )
                return
            self._send_json(HTTP_NOT_FOUND, {"ok": False, "error": f"unknown path {self.path}"})

        def do_POST(self):
            req_path = urllib.parse.urlsplit(self.path).path
            if req_path != "/encode":
                self._send_json(HTTP_NOT_FOUND, {"ok": False, "error": f"unknown path {self.path}"}, close=True)
                return
            try:
                if self.headers.get("Transfer-Encoding"):
                    self._send_json(
                        HTTP_BAD_REQUEST,
                        {"ok": False, "error": "chunked Transfer-Encoding is not supported; send Content-Length"},
                        close=True,
                    )
                    return
                cl_raw = self.headers.get_all("Content-Length") or []
                cl_parsed: set[int] = set()
                for v in cl_raw:
                    for tok in str(v).split(","):
                        ts = tok.strip()
                        if not SAFE_CONTENT_LENGTH_TOKEN_RE.fullmatch(ts):
                            self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": "invalid Content-Length header"}, close=True)
                            return
                        cl_parsed.add(int(ts))
                if len(cl_parsed) > 1:
                    self._send_json(
                        HTTP_BAD_REQUEST,
                        {"ok": False, "error": "conflicting duplicate Content-Length headers"},
                        close=True,
                    )
                    return
                length = next(iter(cl_parsed)) if cl_parsed else 0
                if length <= 0 or length > MAX_HTTP_BODY_BYTES:
                    self._send_json(
                        HTTP_BAD_REQUEST, {"ok": False, "error": f"invalid Content-Length {length}"}, close=True
                    )
                    return
                if not body_sem.acquire(blocking=False):
                    self._send_json(
                        HTTP_TOO_MANY_REQUESTS,
                        {"ok": False, "error": "too many concurrent /encode body reads; retry shortly"},
                        close=True,
                    )
                    return
                try:
                    try:
                        body = self.rfile.read(length)
                    except (TimeoutError, socket.timeout, ConnectionResetError, BrokenPipeError, OSError):
                        self.close_connection = True
                        return
                    if len(body) != length:
                        self._send_json(
                            HTTP_BAD_REQUEST,
                            {"ok": False, "error": f"truncated request body ({len(body)}/{length} bytes)"},
                            close=True,
                        )
                        return
                    ct = self.headers.get("Content-Type", "").lower()
                    try:
                        if "application/octet-stream" in ct:
                            req = torch.load(io.BytesIO(body), map_location="cpu", weights_only=True)
                        else:
                            req = json.loads(body.decode("utf-8"))
                        if not isinstance(req, dict):
                            raise ValueError("request payload must be a dict/object")
                    except (
                        ValueError,
                        json.JSONDecodeError,
                        UnicodeDecodeError,
                        RuntimeError,
                        EOFError,
                        pickle.UnpicklingError,
                        zipfile.BadZipFile,
                        KeyError,
                    ) as exc:
                        self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": f"invalid request payload: {exc}"})
                        return
                    finally:
                        body = b""
                finally:
                    body_sem.release()

                prompt = str(req.get("prompt", ""))
                images = req.get("images")
                ref_items = req.get("ref_items")
                raw_pl = req.get("picture_label")
                if raw_pl is None:
                    picture_label = DEFAULT_PICTURE_LABEL
                elif not isinstance(raw_pl, str):
                    self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": "picture_label must be a string"})
                    return
                else:
                    picture_label = raw_pl or DEFAULT_PICTURE_LABEL
                    if len(picture_label) > MAX_PICTURE_LABEL_LEN or not SAFE_PICTURE_LABEL_RE.fullmatch(picture_label):
                        self._send_json(
                            HTTP_BAD_REQUEST,
                            {"ok": False, "error": "invalid picture_label format (must be <= 64 chars with one %d/%s placeholder)"},
                        )
                        return

                if ref_items is not None:
                    if not isinstance(ref_items, list):
                        self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": "ref_items must be a list"})
                        return
                    for r_idx, r_item in enumerate(ref_items):
                        if not isinstance(r_item, dict) or r_item.get("type") not in ("image", "audio", "video"):
                            self._send_json(
                                HTTP_BAD_REQUEST,
                                {"ok": False, "error": f"invalid ref_items[{r_idx}] type"},
                            )
                            return
                        r_kind = r_item["type"]
                        if r_kind in ("image", "video"):
                            r_data = r_item.get("data")
                            r_mk = r_item.get("media_key")
                            if r_data is None and r_mk is None:
                                self._send_json(
                                    HTTP_BAD_REQUEST,
                                    {"ok": False, "error": f"ref_items[{r_idx}] ({r_kind}) requires data or media_key"},
                                )
                                return
                            if r_data is not None and not torch.is_tensor(r_data):
                                self._send_json(
                                    HTTP_BAD_REQUEST,
                                    {"ok": False, "error": f"ref_items[{r_idx}].data must be a tensor"},
                                )
                                return
                            if r_mk is not None and not (
                                (isinstance(r_mk, bytes) and len(r_mk) > 0)
                                or (isinstance(r_mk, str) and bool(r_mk.strip()))
                            ):
                                self._send_json(
                                    HTTP_BAD_REQUEST,
                                    {"ok": False, "error": f"ref_items[{r_idx}].media_key must be non-empty bytes or str"},
                                )
                                return
                if images is not None:
                    if not isinstance(images, list):
                        self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": "images must be a list"})
                        return
                    for img_idx, it in enumerate(images):
                        if torch.is_tensor(it):
                            continue
                        if isinstance(it, str):
                            if not it.strip():
                                self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": f"images[{img_idx}] path is empty"})
                                return
                            continue
                        if isinstance(it, dict):
                            has_valid = False
                            if "path" in it and it["path"] is not None:
                                if not isinstance(it["path"], str) or not it["path"].strip():
                                    self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": f"images[{img_idx}].path must be a non-empty string"})
                                    return
                                has_valid = True
                            if "media_key" in it and it["media_key"] is not None:
                                mk_val = it["media_key"]
                                if not (
                                    (isinstance(mk_val, bytes) and len(mk_val) > 0)
                                    or (isinstance(mk_val, str) and bool(mk_val.strip()))
                                ):
                                    self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": f"images[{img_idx}].media_key must be non-empty bytes or str"})
                                    return
                                has_valid = True
                            if "data" in it and it["data"] is not None:
                                if not torch.is_tensor(it["data"]):
                                    self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": f"images[{img_idx}].data must be a tensor"})
                                    return
                                has_valid = True
                            if has_valid:
                                continue
                        self._send_json(
                            HTTP_BAD_REQUEST,
                            {"ok": False, "error": f"invalid images[{img_idx}] element"},
                        )
                        return

                if images and isinstance(images, list) and any(
                    isinstance(it, str) or (isinstance(it, dict) and isinstance(it.get("path"), str)) for it in images
                ):
                    try:
                        loaded_imgs = []
                        for it in images:
                            if isinstance(it, str):
                                loaded_imgs.append(load_image_tensor(it))
                            elif isinstance(it, dict) and isinstance(it.get("path"), str):
                                loaded_imgs.append(
                                    load_image_tensor(it["path"], it.get("width"), it.get("height"), it.get("crop", "disabled"))
                                )
                            else:
                                loaded_imgs.append(it)
                        images = loaded_imgs
                    except (ValueError, TypeError, OSError, Image.DecompressionBombError) as exc:
                        self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": f"invalid image input: {exc}"})
                        return

                precomp = None
                host_plan = None
                try:
                    if enc.vit_device == "cpu":
                        with vit_cpu_lock:
                            tv0 = time.perf_counter()
                            e_h, e_info, t_tags, ds_f = enc.build_sequence(
                                prompt, images=images, ref_items=ref_items, picture_label=picture_label
                            )
                            precomp = (e_h, e_info, t_tags, ds_f, time.perf_counter() - tv0)
                    else:
                        host_plan = enc.prepare_sequence_host(
                            prompt, images=images, ref_items=ref_items, picture_label=picture_label
                        )
                except KeyError as kexc:
                    if kexc.args and kexc.args[0] == "vit_cache_miss":
                        self._send_json(HTTP_CONFLICT, {"ok": False, "error": "vit_cache_miss"})
                        return
                    raise
                except (ValueError, TypeError) as exc:
                    self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": f"invalid sequence input: {exc}"})
                    return

                want_shm = self.headers.get(QWEN_SHM_HEADER) == "1"
                have_cond_hdr = self.headers.get(QWEN_SHM_HAVE_COND_HEADER, "").strip() if want_shm else ""
                with _dev_ctx():
                    try:
                        res = enc.encode(
                            prompt, images=images, ref_items=ref_items,
                            _precomputed_seq=precomp, _host_plan=host_plan,
                            _have_cond_hash=have_cond_hdr,
                        )
                        enc_s_raw = res.get("total_s")
                        enc_s = (
                            float(enc_s_raw)
                            if (isinstance(enc_s_raw, (int, float)) and not isinstance(enc_s_raw, bool) and math.isfinite(float(enc_s_raw)) and float(enc_s_raw) >= 0.0)
                            else 0.0
                        )
                        with qwen_stats_lock:
                            stats["requests"] += 1
                            stats["last_s"] = enc_s
                            stats["total_s"] += enc_s
                    except KeyError as kexc:
                        if kexc.args and kexc.args[0] == "vit_cache_miss":
                            self._send_json(HTTP_CONFLICT, {"ok": False, "error": "vit_cache_miss"})
                            return
                        raise
                    finally:
                        cached_dram[0] = dram_mib(enc.device)

                if self.headers.get(QWEN_PARENT_TRACKED_HEADER) != "1":
                    qwen_tracker.record(
                        seq_len=int(res.get("seq_len") or 0),
                        total_s=float(res.get("total_s") or 0.0),
                    )

                if want_shm:
                    delta_p = int(res.get("prefix_len", 0)) if res.get("cond_is_delta", False) else 0
                    meta = write_qwen_shm_response(
                        res,
                        delta_prefix_len=delta_p,
                        parent_hash=str(res.get("parent_hash", "")) if delta_p > 0 else "",
                    )
                    out_bytes = json.dumps(meta).encode("utf-8")
                    try:
                        self.send_response(HTTP_OK)
                        self.send_header("Content-Type", QWEN_SHM_MIME)
                        self.send_header("Content-Length", str(len(out_bytes)))
                        self.send_header("X-Encode-Seconds", str(res["total_s"]))
                        self.send_header("X-Seq-Len", str(res["seq_len"]))
                        self.end_headers()
                        self.wfile.write(out_bytes)
                    except OSError:
                        self.close_connection = True
                        try:
                            os.unlink(meta["shm_path"])
                        except FileNotFoundError:
                            pass
                else:
                    buf = io.BytesIO()
                    torch.save(res, buf)
                    out_bytes = buf.getvalue()
                    try:
                        self.send_response(HTTP_OK)
                        self.send_header("Content-Type", "application/octet-stream")
                        self.send_header("Content-Length", str(len(out_bytes)))
                        self.send_header("X-Encode-Seconds", str(res["total_s"]))
                        self.send_header("X-Seq-Len", str(res["seq_len"]))
                        self.end_headers()
                        self.wfile.write(out_bytes)
                    except OSError:
                        self.close_connection = True
            except Exception as exc:
                self._send_json(
                    HTTP_INTERNAL_ERROR, {"ok": False, "error": f"{type(exc).__name__}: {exc}"}, close=True
                )

    srv = _ReusableQwenHTTPServer((host, port), Handler)
    srv.job_store = qwen_tracker  # type: ignore[attr-defined]
    srv.qwen_stats_snapshot = _qwen_stats_snapshot  # type: ignore[attr-defined]
    return srv


def start_http_background(
    enc: OnCardMiniMaxQwen3VL,
    host: str,
    port: int,
    device_lock: Any,
    prio: int = 0,
) -> tuple[ThreadingHTTPServer, threading.Thread]:
    """Start Qwen3-VL HTTP server on a background daemon thread without touching process signals."""
    srv = _build_qwen_http_server(enc, host, port, device_lock, prio=prio)
    th = threading.Thread(target=srv.serve_forever, name="h3-qwen3vl-http", daemon=True)
    th.start()
    print(f"[h3-qwen3vl-http] background thread listening on http://{host}:{port} (GET /health, POST /encode)", flush=True)
    return srv, th


def run_oracle_gate(args) -> int:
    """Validate card 2 Qwen3-VL-32B against real shipped CPU cond_grid banks + Blender 20f ref2va."""
    import sys

    if "./comfy" not in sys.path:
        sys.path.insert(0, "./comfy")

    if args.tp == 4:
        rc = ttnn.FabricRouterConfig()
        rc.max_packet_payload_size_bytes = 4352
        ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING, router_config=rc)
    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, args.tp), l1_small_size=DEFAULT_L1_SMALL_BYTES)
    try:
        bf16_layers = (
            tuple(int(x) for x in args.bf16_layers.split(",") if x.strip())
            if args.bf16_layers != "default"
            else DEFAULT_BF16_LM_LAYERS
        )
        enc = OnCardMiniMaxQwen3VL(
            dev,
            ckpt_path=args.ckpt,
            lm_weight_dtype=getattr(ttnn, args.lm_dtype),
            vit_fp32=not args.vit_bf16,
            fidelity=args.fidelity,
            fp32_acc=not args.bf16_acc,
            bf16_layers=bf16_layers,
            fuse_swiglu=not args.no_fuse_swiglu,
            vit_device=args.vit_device,
            attn_bf16=False if args.no_attn_bf16 else None,
            tp=args.tp,
            use_fused_add_rmsnorm=args.fused_add_rmsnorm,
        )

        cases = [
            (
                "anime_action_duel_1280x704",
                "$HOME/bakeoff_multi/in/h3/anime_action_duel.txt",
                "$HOME/bakeoff_multi/flux/out/anime_action_duel.png",
                ORACLE_W,
                ORACLE_H,
                "$HOME/h3_sweetspot/cond_grid/cond_anime_action_duel_1280x704x243.pt",
            ),
            (
                "bible_face_closeup_1280x704",
                "$HOME/bakeoff_multi/in/h3/bible_face_closeup.txt",
                "$HOME/bakeoff_multi/flux/out/bible_face_closeup_v2.png",
                ORACLE_W,
                ORACLE_H,
                "$HOME/h3_sweetspot/cond_grid/cond_bible_face_closeup_1280x704x243.pt",
            ),
        ]

        results: dict[str, Any] = {
            "load_s": round(enc.load_s, 2),
            "dram": dram_mib(dev),
            "config": {
                "vit_device": enc.vit_device,
                "vit_fp32": enc.vit_fp32,
                "attn_bf16": enc.attn_bf16,
                "fidelity": enc.fidelity,
                "fp32_acc": enc.fp32_acc,
                "fuse_swiglu": enc.fuse_swiglu,
                "bf16_layers": sorted(enc.bf16_layers),
            },
        }
        for name, prompt_path, img_path, w, h, bank_path in cases:
            with open(prompt_path, "r", encoding="utf-8") as _pf:
                raw_prompt = _pf.read()
            prompt = raw_prompt.strip()
            img = load_image_tensor(img_path, width=w, height=h, crop="disabled")
            bank = torch.load(bank_path, map_location="cpu", weights_only=False)
            ref_cond = bank["conditioning"][0][0]
            ref_tags = bank["conditioning"][0][1]["minimax_token_tags"]

            want_txt = int((ref_tags == 1).sum().item())
            pic_prefix_len = len(enc._text_ids("<Picture 1>: "))
            if len(enc._text_ids(prompt)) + pic_prefix_len != want_txt and len(enc._text_ids(raw_prompt)) + pic_prefix_len == want_txt:
                prompt = raw_prompt

            cold = enc.encode(prompt, images=[img])
            hot = enc.encode(prompt, images=[img])

            if args.save_prefix:
                torch.save(hot["cond"], f"{args.save_prefix}_{name}.pt")

            tags_exact = bool(torch.equal(ref_tags, hot["minimax_token_tags"]))
            stats_all = gate_stats_fp64(ref_cond, hot["cond"])
            vis_mask = ref_tags == 0
            txt_mask = ref_tags == 1
            stats_vis = gate_stats_fp64(ref_cond[0, vis_mask], hot["cond"][0, vis_mask])
            stats_txt = gate_stats_fp64(ref_cond[0, txt_mask], hot["cond"][0, txt_mask])
            per_tok_pcc = sorted(
                gate_stats_fp64(ref_cond[0, t], hot["cond"][0, t])["pcc"] for t in range(int(ref_cond.shape[1]))
            )
            p10_tok_pcc = per_tok_pcc[len(per_tok_pcc) // P10_DIVISOR]
            med_tok_pcc = per_tok_pcc[len(per_tok_pcc) // 2]
            results[name] = {
                "seq_len": hot["seq_len"],
                "tags_exact": tags_exact,
                "cold_s": cold["total_s"],
                "hot_s": hot["total_s"],
                "hot_vit_s": hot["vit_s"],
                "hot_lm_s": hot["lm_s"],
                "all": stats_all,
                "vision": stats_vis,
                "text": stats_txt,
                "per_tok_pcc_p10": p10_tok_pcc,
                "per_tok_pcc_median": med_tok_pcc,
            }
            print(
                f"[GATE {name}] tags_exact={tags_exact} seq={hot['seq_len']} "
                f"cold={cold['total_s']:.3f}s hot={hot['total_s']:.3f}s (vit={hot['vit_s']:.3f}s lm={hot['lm_s']:.3f}s) | "
                f"ALL pcc={stats_all['pcc']:.6f} | VIS pcc={stats_vis['pcc']:.6f} | TXT pcc={stats_txt['pcc']:.6f} | "
                f"tok_pcc p10={p10_tok_pcc:.6f} med={med_tok_pcc:.6f}",
                flush=True,
            )

        # T2V pure-text benchmark (256 tokens)
        with open("$HOME/bakeoff_multi/in/h3/anime_action_duel.txt", "r", encoding="utf-8") as _tf:
            t2v_prompt = _tf.read().strip()
        t2v_cold = enc.encode(t2v_prompt)
        t2v_hot = enc.encode(t2v_prompt)
        print(
            f"[T2V pure-text] seq={t2v_hot['seq_len']} cold={t2v_cold['total_s']:.3f}s hot={t2v_hot['total_s']:.3f}s",
            flush=True,
        )
        results["t2v_256"] = {"seq_len": t2v_hot["seq_len"], "cold_s": t2v_cold["total_s"], "hot_s": t2v_hot["total_s"]}

        # 20-frame 832x480 Blender video ref2va benchmark (4,000 tokens!)
        dummy_video = torch.rand((BLENDER_DEMO_FRAMES, BLENDER_DEMO_H, BLENDER_DEMO_W, RGB_CHANNELS), dtype=torch.float32)
        bv = enc.encode(
            "Follow the exact camera trajectory and subject motion from the reference Blender animation.",
            ref_items=[{"type": "video", "data": dummy_video}],
        )
        bv_hot = enc.encode(
            "Follow the exact camera trajectory and subject motion from the reference Blender animation.",
            ref_items=[{"type": "video", "data": dummy_video}],
        )
        print(
            f"[BLENDER-VIDEO 20f 832x480 ref2va] seq={bv_hot['seq_len']} "
            f"cold={bv['total_s']:.3f}s hot={bv_hot['total_s']:.3f}s "
            f"(vit={bv_hot['vit_s']:.3f}s lm={bv_hot['lm_s']:.3f}s)",
            flush=True,
        )
        results["blender_video_20f_832x480"] = {
            "seq_len": bv_hot["seq_len"],
            "cold_s": bv["total_s"],
            "hot_s": bv_hot["total_s"],
            "hot_vit_s": bv_hot["vit_s"],
            "hot_lm_s": bv_hot["lm_s"],
        }
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as fh:
                json.dump(results, fh, indent=2)
        return 0
    finally:
        ttnn.close_mesh_device(dev)


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="MiniMax H3 On-Card Qwen3-VL-32B (card 2)")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--tp", type=int, choices=list(VALID_QWEN_TP_SIZES), default=1)
    ap.add_argument("--fused-add-rmsnorm", action="store_true", help="Fuse residual add + post_norm via Blackhole C++ kernel")
    ap.add_argument("--lm-dtype", default="bfloat8_b")
    ap.add_argument("--vit-device", choices=VALID_VIT_DEVICES, default=DEFAULT_VIT_DEVICE, help="Exact FP32 ViT on host CPU (default) or on-card fallback")
    ap.add_argument("--vit-bf16", action="store_true", help="Use BF16 ViT instead of default FP32-residual ViT (only with --vit-device card)")
    ap.add_argument("--no-attn-bf16", action="store_true", help="Disable all-50-layer LM Attention BF16 promotion")
    ap.add_argument("--fidelity", default=DEFAULT_LM_FIDELITY)
    ap.add_argument("--bf16-acc", action="store_true", help="Use BF16 dest acc (8-tile 2x4) on non-spike LM layers")
    ap.add_argument("--bf16-layers", default="default", help="Comma-separated LM layers in BF16+HiFi4 (default: 6,43)")
    ap.add_argument("--no-fuse-swiglu", action="store_true")
    ap.add_argument("--oracle-gate", action="store_true")
    ap.add_argument("--save-prefix", default="")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--serve-http", action="store_true")
    ap.add_argument("--host", default=DEFAULT_HTTP_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_HTTP_PORT)
    ap.add_argument("--warmup", action="store_true", help="Run a warm-up encode before opening HTTP server")
    args = ap.parse_args()

    if args.vit_device == "cpu":
        vit_threads = int(os.environ.get("H3_VIT_CPU_THREADS", str(DEFAULT_CPU_VIT_THREADS)))
        torch.set_num_threads(max(1, min(vit_threads, os.cpu_count() or 1)))

    if args.oracle_gate:
        return run_oracle_gate(args)

    if args.serve_http:
        if args.tp == 4:
            rc = ttnn.FabricRouterConfig()
            rc.max_packet_payload_size_bytes = 4352
            ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING, router_config=rc)
        dev = ttnn.open_mesh_device(ttnn.MeshShape(1, args.tp), l1_small_size=DEFAULT_L1_SMALL_BYTES)
        try:
            bf16_layers = (
                tuple(int(x) for x in args.bf16_layers.split(",") if x.strip())
                if args.bf16_layers != "default"
                else DEFAULT_BF16_LM_LAYERS
            )
            enc = OnCardMiniMaxQwen3VL(
                dev,
                ckpt_path=args.ckpt,
                lm_weight_dtype=getattr(ttnn, args.lm_dtype),
                vit_fp32=not args.vit_bf16,
                fidelity=args.fidelity,
                fp32_acc=not args.bf16_acc,
                bf16_layers=bf16_layers,
                fuse_swiglu=not args.no_fuse_swiglu,
                vit_device=args.vit_device,
                attn_bf16=False if args.no_attn_bf16 else None,
                tp=args.tp,
                use_fused_add_rmsnorm=args.fused_add_rmsnorm,
            )
            if args.warmup:
                enc.encode("warmup prompt")
            serve_http(enc, args.host, args.port)
        finally:
            ttnn.close_mesh_device(dev)
        return 0

    ap.error("Specify --oracle-gate or --serve-http")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
