#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""h3_upscale.py -- Two-tier cinema 2K upscaling & post-refinement for MiniMax H3 clips.

Tiers (proven by live 1x/4x/8x silicon verification Blackhole P150):
  - filmic-2k  : 0-card-cost instant 10-bit mastering (Lanczos3 + deband + AMD CAS +
                 subtle filmic contrast curve + fine 35mm organic luma grain + audio preservation).
  - seedvr2-7b : Hero AI 2K upscaler (36 blocks, normal MLP, +63% FG/BG depth,
                 2.85x cleaner skin than 3B), with default tone-lock fusion, OOM-safe
                 `--chunk 1 --first-extra 0` VAE decode, strict idle guard + `h3-stack`
                 lock/unlock + `trap restore EXIT`, and lossless audio muxing (fixes R-S8-SILENT).
  - seedvr2-3b : Legacy 3B upscaler, defaulting to Skin-Safe Frequency-Separated
                 Adaptive Detail Fusion to suppress 3B's flat-skin crack halos.
"""
from __future__ import annotations

import argparse
import base64
from collections import deque
import contextlib
import dataclasses
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import hashlib
import importlib
import io
import json
import math
import os
import queue
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

# ---- Named Constants (Rule 2a) -------------------------------------------------------------------
DEFAULT_OUT_W = 1920
DEFAULT_OUT_H = 1056
MIN_DIM_PX = 16
MAX_DIM_PX = 7680
DIM_ALIGN = 2
SEEDVR2_FRAME_MOD = 4
SEEDVR2_FRAME_REM = 1
SEEDVR2_VALID_TP = (1, 2, 4)
SEEDVR2_VALID_CARDS = (1, 2, 3, 4)
SEEDVR2_DIT_MODES = ("auto", "dp", "tp4-resident")
SEEDVR2_WEIGHT_DTYPES = ("bf16", "bfp8_b")
SEEDVR2_TP4_SPLIT_MIN_FRAMES = 49
SEEDVR2_UPLOAD_WORKERS = 4
MAIN_POST_WORKERS = 4
FUSE_DEFAULT_WORKERS = 8
FUSE_MAX_WORKERS = 16
FUSE_PREFETCH_FRAMES = 16
FUSE_MIN_PAR_FRAMES = 4
STDERR_KEY_LINES = 8
OUTPUTS_READY_MARKER = "SEEDVR2_OUTPUTS_READY"
CLIP_READY_PREFIX = "SEEDVR2_CLIP_READY"
DEFAULT_BATCH_WINDOW_SIZE = 16
DEFAULT_MAX_REMOTE_GIB = 24.0
MAX_STREAM_INFLIGHT = 2
PREP_ELEM_BYTES = 2
GIB_BYTES = 1024 ** 3
READER_JOIN_TIMEOUT_S = 10.0
REMOTE_TP4_CACHE_SUBDIR = ".cache/h3_tt_weights"
SEEDVR2_DEFAULT_OVERLAP = 5
SEEDVR2_MIN_CHUNK_FRAMES = 17
SEEDVR2_MIN_FRAMES_FOR_SPLIT = 29
SEEDVR2_WORKER_RAM_GIB = 42
SEEDVR2_RAM_RESERVE_GIB = 32
SEEDVR2_HOST_CPU_BUDGET = 44
REMOTE_JIT_DP_SUBDIR = ".cache/tt-metal-cache-dp"
REMOTE_JIT_SRC_SUBDIR = ".cache/tt-metal-cache"
COSINE_HALF = 0.5
BLEND_PROGRESS_ONE = 1.0

DEFAULT_BIT_DEPTH = 10
VALID_BIT_DEPTHS = (8, 10)
DEFAULT_CRF_8BIT = 14
DEFAULT_CRF_10BIT = 13
MAX_CRF = 51
DEFAULT_AUDIO_BITRATE = "256k"
DEFAULT_CAS_STRENGTH = 0.30
MAX_CAS_STRENGTH = 1.0
DEFAULT_GRAIN_SIGMA = 2.5
MAX_GRAIN_SIGMA = 12.0
DEFAULT_DEBAND_FILTER = "deband=1thr=0.015:2thr=0.015:3thr=0.015:range=12:blur=1"
DEFAULT_FILMIC_CURVE = "curves=m='0/0 0.08/0.065 0.5/0.5 0.92/0.94 1/1'"
FFV1_SLICES_LARGE = 24
FFV1_SLICES_MED = 12
FFV1_SLICES_SMALL = 4
FFV1_AREA_LARGE = 262144
FFV1_AREA_MED = 65536

# Skin-Safe Frequency-Separated Adaptive Detail Fusion constants (verified 4x/8x on shot_02)
ADAPTIVE_LP_PASSES = 3
ADAPTIVE_GRAD_PASSES = 2
ADAPTIVE_DELTA_CLAMP = 14.0
ADAPTIVE_GRAD_LO = 4.0
ADAPTIVE_GRAD_SPAN = 12.0
ADAPTIVE_W_FLAT = 0.10
SEP_BLUR_CENTER_W = 2.0
SEP_BLUR_EDGE_W = 3.0
SEP_BLUR_NORM = 0.25
ADAPTIVE_W_EDGE_MAX = 0.50
TONE_LOCK_DEFAULT_ALPHA = 0.85
TONE_LOCK_LP_PASSES = 3
LUMA_R = 0.2126
LUMA_G = 0.7152
LUMA_B = 0.0722
GAUSS3_CENTER_W = 4.0
GAUSS3_NORM = 16.0
PIXEL_MAX = 255.0
RGB_CHANNELS = 3
RGB_NDIM = 3
MD5_CHUNK_BYTES = 1048576
FPS_ROUND_DIGITS = 4
FFV1_BIT_DEPTH = 16
REMOTE_ID_BYTES = 4

PROBE_TIMEOUT_S = 30
ENCODE_TIMEOUT_S = 3600
REMOTE_TIMEOUT_S = 7200
STDERR_TAIL_CHARS = 1500
DEFAULT_REMOTE_HOST = "host"
REMOTE_SEEDVR_DIR = "/mnt/host-HDDdata/ColdStore/seedvr"
REMOTE_TTNN_PY = "python3"
REMOTE_TT_METAL_HOME = "$HOME/ttm-2610"
REMOTE_H3_STACK = "./scripts/h3-stack"
REMOTE_COMFY_QUEUE_URL = "http://127.0.0.1:8188/api/queue"
REMOTE_IMAGE_HEALTH_URL = "http://127.0.0.1:8199/health"
REMOTE_READY_FILE = "/tmp/tt_minimax_h3_h6.ready"
DEFAULT_SCHEDULER_URL = "http://127.0.0.1:8197"
REMOTE_CHECKPOINT_ROOT = "$HOME/.cache/h3_seedvr2_jobs"
SEEDVR2_STAGE_HELPERS = (
    "h3_seedvr2_job.py",
    "h3_seedvr2_tp4.py",
    "h3_seedvr2_vae_fast.py",
    "h3_seedvr2_kernels.py",
    "h3_weight_cache.py",
    "h3_queue_scheduler.py",
)
SAFE_CKPT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
REMOTE_STOP_WAIT_S = 45
REMOTE_RESTORE_WAIT_S = 90
REMOTE_SEEDVR_SEED = 666
REMOTE_VAE_CHUNK = 1
REMOTE_VAE_FIRST_EXTRA = 0
SAFE_HOST_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@-]*$")
STDERR_SPOOL_BYTES = 65536
SUBPROCESS_WAIT_KILL_S = 5
SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
MP4_SAFE_AUDIO_CODECS = frozenset(("aac", "mp3", "opus", "ac3", "eac3"))
USDU_DEFAULT_DENOISE = 0.5328
USDU_MIN_DENOISE = 0.05
USDU_MAX_DENOISE = 0.95
USDU_DEFAULT_TILE_SIZE = 1152
USDU_DEFAULT_TILE_PADDING = 96
USDU_DEFAULT_STEPS = 6
USDU_MIN_STEPS = 1
USDU_MAX_STEPS = 12
USDU_DEFAULT_SEED = 42
USDU_SEED_MODULUS = 1 << 32
USDU_DEFAULT_PORT = 8199
USDU_MIN_PORT = 1
USDU_MAX_PORT = 65535
USDU_HTTP_TIMEOUT_S = 180
USDU_SEAM_DENOISE_RATIO = 0.70
USDU_ROUND_DIGITS = 3
USDU_MAX_DIM_PX = 8192
USDU_MAX_INPUT_PIXELS = 8192 * 8192
USDU_MAX_HTTP_RESP_BYTES = 64 * 1024 * 1024
USDU_CANVAS_ALIGN = 32
USDU_DEFAULT_PROMPT = "ultra detailed crisp natural photography, fine micro texture, sharp focus"
VUSDU_DEFAULT_TILE_W = 1024
VUSDU_DEFAULT_TILE_H = 576
VUSDU_DEFAULT_TILE_PADDING = 128
VUSDU_DEFAULT_DENOISE = 0.28
VUSDU_MIN_DENOISE = 0.05
VUSDU_MAX_DENOISE = 0.85
VUSDU_DEFAULT_STEPS = 5
VUSDU_MIN_STEPS = 2
VUSDU_MAX_STEPS = 16
VUSDU_BATCH_WORKERS = 2
VUSDU_DEFAULT_CFG_VIDEO = 1.0
VUSDU_MIN_CFG_VIDEO = 1.0
VUSDU_MAX_CFG_VIDEO = 4.0
VUSDU_DEFAULT_SHIFT_VIDEO = 5.0
VUSDU_MIN_SHIFT_VIDEO = 1.0
VUSDU_MAX_SHIFT_VIDEO = 15.0
VUSDU_DEFAULT_PROFILE = "bfp8_sparse"
VUSDU_MAX_INPUT_BYTES = 48 * 1024 * 1024
VUSDU_MAX_RESP_BYTES = 256 * 1024 * 1024
VUSDU_MAGIC_FOURCC_START = 4
VUSDU_MAGIC_FOURCC_END = 8
VUSDU_MAGIC_MIN_BYTES = 12
VUSDU_REMOTE_TIMEOUT_S = 1200

UPSCALE_PRESET_ALIGN = 32
UPSCALE_PRESET_AUTO_SCALE = 1.5
MIN_NORMALIZE_LUFS = -30.0
MAX_NORMALIZE_LUFS = 0.0
LOUDNORM_MAX_LUFS = -5.0
LOUDNORM_TRUE_PEAK_DB = -1.5
LOUDNORM_LRA = 11
LUFS_SHORT_CLIP_S = 0.400
DEFAULT_LOUDNORM_SAMPLE_RATE = 48000
MIN_AUDIO_SAMPLE_RATE = 8000
MAX_AUDIO_SAMPLE_RATE = 192000
REMOTE_GC_JOIN_TIMEOUT_S = float(PROBE_TIMEOUT_S) * 2.0

UPSCALE_PRESET_TABLE: tuple[tuple[str, str, tuple[int, int] | None], ...] = (
    ("auto_1_5x", "Auto 1.5x Match Aspect (Zero Crop) [Default]", None),
    ("cinema_16_9", "2K Cinema 16:9 (1920x1056)", (1920, 1056)),
    ("portrait_9_16", "2K Portrait 9:16 (1056x1920)", (1056, 1920)),
    ("square_1_1", "2K Square 1:1 (1440x1440)", (1440, 1440)),
    ("custom", "Custom (width x height)", None),
)
UPSCALE_PRESET_MAP: dict[str, tuple[int, int] | None] = {k: dims for k, _lbl, dims in UPSCALE_PRESET_TABLE}
UPSCALE_PRESET_KEYS: frozenset[str] = frozenset(UPSCALE_PRESET_MAP.keys())

# ---- Typed Data Tables (Rule 2b) -----------------------------------------------------------------
UPSCALE_BACKENDS: dict[str, dict[str, Any]] = {
    "filmic-2k": {
        "kind": "local",
        "default_fusion": "raw",
        "variant": None,
        "ckpt_rel": None,
        "description": "0-card 10-bit Lanczos3 + deband + AMD CAS + filmic curve + 35mm grain",
    },
    "seedvr2-7b": {
        "kind": "seedvr2",
        "default_fusion": "tone-lock",
        "variant": "7B",
        "ckpt_rel": "ckpt/7b/seedvr2_ema_7b.pth",
        "description": "host SeedVR2-7B (36 blk, normal MLP, +63% FG/BG depth, clean skin)",
    },
    "seedvr2-3b": {
        "kind": "seedvr2",
        "default_fusion": "adaptive",
        "variant": "3B",
        "ckpt_rel": "ckpt/seedvr2_ema_3b.pth",
        "description": "host SeedVR2-3B with Skin-Safe Adaptive Detail Fusion",
    },
    "tt-usdu": {
        "kind": "tt_usdu",
        "default_fusion": "raw",
        "variant": None,
        "ckpt_rel": None,
        "description": "host 4x P150 MiniMax-H3-Image (:8199) tiled Ultimate SD Upscale (zero CUDA)",
    },
    "tt-usdu-video": {
        "kind": "tt_usdu_video",
        "default_fusion": "tone-lock",
        "variant": None,
        "ckpt_rel": None,
        "description": "host resident 4x P150 MiniMax-H3 3D Video-DiT Ultimate SD Upscale via :8197 (zero service stop)",
    },
}

FUSION_MODES: dict[str, dict[str, Any]] = {
    "raw": {"uses_base": False, "alpha": 1.0},
    "tone-lock": {"uses_base": True, "alpha": TONE_LOCK_DEFAULT_ALPHA},
    "adaptive": {"uses_base": True, "alpha": 1.0},
}


class UpscaleError(Exception):
    """Domain error for invalid upscale parameters, unsafe paths, or pipeline failures."""


@dataclass(frozen=True)
class UpscaleSpec:
    input_path: Path
    output_path: Path
    backend: str
    fusion: str
    width: int
    height: int
    bit_depth: int = DEFAULT_BIT_DEPTH
    crf: int | None = None
    grain_sigma: float = DEFAULT_GRAIN_SIGMA
    cas_strength: float = DEFAULT_CAS_STRENGTH
    master_ffv1: bool = False
    host: str = DEFAULT_REMOTE_HOST
    tp: int = 1
    qc_gate: bool = True


# ---- Pure Validation & Math Core -----------------------------------------------------------------
def _reject_bad_path_chars(raw: str | Path, label: str) -> str:
    txt = str(raw)
    if not txt.strip() or any(ch in txt for ch in ("\x00", "\n", "\r")):
        raise UpscaleError(f"{label} contains empty or control characters: {raw!r}")
    return txt


def validate_upscale_paths(input_path: str | Path, output_path: str | Path, *, master_ffv1: bool = False) -> tuple[Path, Path]:
    """Validate input/output paths, rejecting symlinks on outputs before resolve() and checking MKV for FFV1."""
    in_raw = Path(_reject_bad_path_chars(input_path, "input_path"))
    out_raw = Path(_reject_bad_path_chars(output_path, "output_path"))
    if out_raw.is_symlink():
        raise UpscaleError(f"refusing symlink output path: {out_raw}")
    if out_raw.parent.exists() and out_raw.parent.is_symlink():
        raise UpscaleError(f"refusing symlink output directory: {out_raw.parent}")
    if master_ffv1 and out_raw.suffix.lower() != ".mkv":
        raise UpscaleError(f"--master-ffv1 requires an .mkv output path (MP4 cannot mux FFV1+FLAC), got {out_raw.name!r}")
    in_res = in_raw.resolve()
    if not in_res.is_file():
        raise UpscaleError(f"input clip not found: {in_res}")
    out_res = out_raw.resolve()
    if in_res == out_res:
        raise UpscaleError(f"output path must differ from input path: {out_res}")
    return in_res, out_res


def validate_dims(width: int, height: int) -> tuple[int, int]:
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, int)
        or not isinstance(height, int)
        or width < MIN_DIM_PX
        or height < MIN_DIM_PX
        or width > MAX_DIM_PX
        or height > MAX_DIM_PX
        or (width % DIM_ALIGN) != 0
        or (height % DIM_ALIGN) != 0
    ):
        raise UpscaleError(f"output size must be even integers in [{MIN_DIM_PX}..{MAX_DIM_PX}], got {width}x{height}")
    return width, height


def validate_upscale_area(
    width: int,
    height: int,
    *,
    max_side: int,
    max_area: int,
    align: int = UPSCALE_PRESET_ALIGN,
) -> tuple[int, int]:
    """Validate aligned dimensions against symmetric max_side & max_area bounds (supports 16:9, 9:16, 1:1)."""
    w, h = validate_dims(width, height)
    if align > 1 and ((w % align) != 0 or (h % align) != 0):
        raise UpscaleError(f"output size {w}x{h} must be multiples of {align}")
    if w > max_side or h > max_side:
        raise UpscaleError(f"output size {w}x{h} exceeds max side {max_side}px")
    if (w * h) > max_area:
        raise UpscaleError(f"output size {w}x{h} ({w * h} px) exceeds max area {max_area} px")
    return w, h


def resolve_upscale_dims(
    src_w: int,
    src_h: int,
    *,
    preset: str = "auto_1_5x",
    width: int = 0,
    height: int = 0,
    max_side: int,
    max_area: int,
    align: int = UPSCALE_PRESET_ALIGN,
) -> tuple[int, int]:
    """Resolve target (width, height) from UPSCALE_PRESET_TABLE preserving source aspect on auto_1_5x."""
    key = str(preset or "custom").strip().lower()
    if key not in UPSCALE_PRESET_MAP:
        raise UpscaleError(f"unsupported resolution_preset {preset!r}; expected one of {sorted(UPSCALE_PRESET_KEYS)}")
    if key == "auto_1_5x":
        sw, sh = validate_dims(int(src_w), int(src_h))
        fw = float(sw) * UPSCALE_PRESET_AUTO_SCALE
        fh = float(sh) * UPSCALE_PRESET_AUTO_SCALE
        scale = 1.0
        if max(fw, fh) > float(max_side):
            scale = min(scale, float(max_side) / max(fw, fh))
        if (fw * fh * scale * scale) > float(max_area):
            scale = min(scale, math.sqrt(float(max_area) / (fw * fh)))
        rw = max(align, int(round((fw * scale) / float(align))) * align)
        rh = max(align, int(round((fh * scale) / float(align))) * align)
        while rw > max_side or rh > max_side or (rw * rh) > max_area:
            if rw >= rh and rw > align:
                rw -= align
            elif rh > align:
                rh -= align
            else:
                break
        return validate_upscale_area(rw, rh, max_side=max_side, max_area=max_area, align=align)
    fixed = UPSCALE_PRESET_MAP[key]
    if fixed is not None:
        return validate_upscale_area(fixed[0], fixed[1], max_side=max_side, max_area=max_area, align=align)
    return validate_upscale_area(int(width), int(height), max_side=max_side, max_area=max_area, align=align)


def parse_size_wh(text: str) -> tuple[int, int]:
    m = re.fullmatch(r"\s*(\d+)\s*[xX]\s*(\d+)\s*", str(text or ""))
    if not m:
        raise UpscaleError(f"invalid --size {text!r}; expected WxH (e.g. 1920x1056)")
    return validate_dims(int(m.group(1)), int(m.group(2)))


def _box_blur3(img: np.ndarray, passes: int) -> np.ndarray:
    """Separable [1, 2, 1]/4 x [1, 2, 1]/4 edge-replicated binomial blur (bit-identical to 2D 3x3, 2.66x faster)."""
    out = np.array(img, dtype=np.float32, copy=True)
    tmp = np.empty_like(out)
    c2 = np.float32(SEP_BLUR_CENTER_W)
    c3 = np.float32(SEP_BLUR_EDGE_W)
    cn = np.float32(SEP_BLUR_NORM)
    for _ in range(passes):
        if out.shape[0] == 1:
            tmp[...] = out
        else:
            np.add(out[:-2], out[2:], out=tmp[1:-1])
            tmp[1:-1] += c2 * out[1:-1]
            tmp[0] = c3 * out[0] + out[1]
            tmp[-1] = out[-2] + c3 * out[-1]
            tmp *= cn
        if out.shape[1] == 1:
            out[...] = tmp
        else:
            np.add(tmp[:, :-2], tmp[:, 2:], out=out[:, 1:-1])
            out[:, 1:-1] += c2 * tmp[:, 1:-1]
            out[:, 0] = c3 * tmp[:, 0] + tmp[:, 1]
            out[:, -1] = tmp[:, -2] + c3 * tmp[:, -1]
            out *= cn
    return out


def _luma_bt709(img: np.ndarray) -> np.ndarray:
    return np.float32(LUMA_R) * img[..., 0] + np.float32(LUMA_G) * img[..., 1] + np.float32(LUMA_B) * img[..., 2]


def adaptive_detail_fuse(
    base_rgb: np.ndarray,
    sr_rgb: np.ndarray,
    *,
    delta_clamp: float = ADAPTIVE_DELTA_CLAMP,
    w_flat: float = ADAPTIVE_W_FLAT,
    w_edge_max: float = ADAPTIVE_W_EDGE_MAX,
    grain_sigma: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Skin-Safe Frequency-Separated Adaptive Detail Fusion (Lanczos LP + edge-gated clamped SR HF)."""
    if base_rgb.shape != sr_rgb.shape or base_rgb.ndim != RGB_NDIM or base_rgb.shape[2] != RGB_CHANNELS:
        raise UpscaleError(f"adaptive_detail_fuse requires matching [H, W, 3] RGB arrays, got {base_rgb.shape} vs {sr_rgb.shape}")
    if delta_clamp <= 0.0 or not math.isfinite(delta_clamp):
        raise UpscaleError(f"delta_clamp must be positive finite, got {delta_clamp!r}")
    base = base_rgb.astype(np.float32, copy=False)
    diff = sr_rgb.astype(np.float32, copy=False) - base
    # By linearity of convolution: (sr - sr_lp) - (base - base_lp) == (sr - base) - lp(sr - base) (2x fewer blurs!)
    delta_hf = diff - _box_blur3(diff, ADAPTIVE_LP_PASSES)
    dc_f = np.float32(delta_clamp)
    delta_clamped = dc_f * np.tanh(delta_hf * np.float32(1.0 / float(delta_clamp)))
    y_base = _luma_bt709(base)
    gx = np.empty_like(y_base)
    gx[:, 0] = 0.0
    np.subtract(y_base[:, 1:], y_base[:, :-1], out=gx[:, 1:])
    gy = np.empty_like(y_base)
    gy[0, :] = 0.0
    np.subtract(y_base[1:, :], y_base[:-1, :], out=gy[1:, :])
    grad_s = _box_blur3(np.hypot(gx, gy), ADAPTIVE_GRAD_PASSES)
    w_edge = np.clip((grad_s - np.float32(ADAPTIVE_GRAD_LO)) * np.float32(1.0 / ADAPTIVE_GRAD_SPAN), 0.0, 1.0)
    weight = (np.float32(w_flat) + np.float32(w_edge_max) * w_edge)[..., None]
    out = base + weight * delta_clamped
    if grain_sigma > 0.0:
        rng = np.random.default_rng(int(seed))
        out = out + rng.normal(0.0, float(grain_sigma), size=(base.shape[0], base.shape[1], 1)).astype(np.float32)
    return np.clip(np.rint(out), 0.0, PIXEL_MAX).astype(np.uint8)


def blend_with_tone_lock(
    base_rgb: np.ndarray,
    sr_rgb: np.ndarray,
    *,
    alpha: float = TONE_LOCK_DEFAULT_ALPHA,
    grain_sigma: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Keep SR micro-detail & optical depth while anchoring low-pass color/exposure to base_rgb."""
    if base_rgb.shape != sr_rgb.shape or base_rgb.ndim != RGB_NDIM or base_rgb.shape[2] != RGB_CHANNELS:
        raise UpscaleError(f"blend_with_tone_lock requires matching [H, W, 3] RGB arrays, got {base_rgb.shape} vs {sr_rgb.shape}")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or not (0.0 <= float(alpha) <= 1.0):
        raise UpscaleError(f"alpha must be in [0.0, 1.0], got {alpha!r}")
    base = base_rgb.astype(np.float32, copy=False)
    sr = sr_rgb.astype(np.float32, copy=False)
    base_lp = _box_blur3(base, TONE_LOCK_LP_PASSES)
    sr_lp = _box_blur3(sr, TONE_LOCK_LP_PASSES)
    sr_hf = sr - sr_lp
    # Anchor 85% of low-pass tone to base and blend SR high-frequency + partial local tone at alpha
    tone_anchored_sr = base_lp + (1.0 - float(alpha)) * (sr_lp - base_lp) + sr_hf
    out = (1.0 - float(alpha)) * base + float(alpha) * tone_anchored_sr
    if grain_sigma > 0.0:
        rng = np.random.default_rng(int(seed))
        out = out + rng.normal(0.0, float(grain_sigma), size=(base.shape[0], base.shape[1], 1)).astype(np.float32)
    return np.clip(np.rint(out), 0.0, PIXEL_MAX).astype(np.uint8)


def _ffv1_slices(width: int, height: int) -> int:
    area = width * height
    if area >= FFV1_AREA_LARGE:
        return FFV1_SLICES_LARGE
    if area >= FFV1_AREA_MED:
        return FFV1_SLICES_MED
    return FFV1_SLICES_SMALL


def build_filmic_2k_argv(
    input_path: str | Path,
    output_path: str | Path,
    *,
    width: int = DEFAULT_OUT_W,
    height: int = DEFAULT_OUT_H,
    has_audio: bool = True,
    bit_depth: int = DEFAULT_BIT_DEPTH,
    crf: int | None = None,
    grain_sigma: float = DEFAULT_GRAIN_SIGMA,
    cas_strength: float = DEFAULT_CAS_STRENGTH,
    master_ffv1: bool = False,
) -> list[str]:
    """Build shell-free ffmpeg argv for 0-card filmic-2k upscaling & mastering."""
    w, h = validate_dims(width, height)
    in_p = Path(_reject_bad_path_chars(input_path, "input_path"))
    out_p = Path(_reject_bad_path_chars(output_path, "output_path"))
    if master_ffv1 and out_p.suffix.lower() != ".mkv":
        raise UpscaleError(f"--master-ffv1 requires an .mkv output path, got {out_p.name!r}")
    if bit_depth not in VALID_BIT_DEPTHS:
        raise UpscaleError(f"bit_depth must be one of {VALID_BIT_DEPTHS}, got {bit_depth!r}")
    if isinstance(cas_strength, bool) or not (0.0 <= float(cas_strength) <= MAX_CAS_STRENGTH):
        raise UpscaleError(f"cas_strength must be in [0.0, {MAX_CAS_STRENGTH}], got {cas_strength!r}")
    if isinstance(grain_sigma, bool) or not (0.0 <= float(grain_sigma) <= MAX_GRAIN_SIGMA):
        raise UpscaleError(f"grain_sigma must be in [0.0, {MAX_GRAIN_SIGMA}], got {grain_sigma!r}")
    eff_crf = (DEFAULT_CRF_10BIT if bit_depth == 10 else DEFAULT_CRF_8BIT) if crf is None else int(crf)
    if isinstance(crf, bool) or not (0 <= eff_crf <= MAX_CRF):
        raise UpscaleError(f"crf must be in [0, {MAX_CRF}], got {crf!r}")

    pix_fmt = "gbrp16le" if master_ffv1 else ("yuv420p10le" if bit_depth == 10 else "yuv420p")
    vf_parts = [
        f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos+accurate_rnd+full_chroma_int",
        f"crop={w}:{h}",
        "setsar=1",
        f"format={pix_fmt}",
        DEFAULT_DEBAND_FILTER,
    ]
    if float(cas_strength) > 0.0:
        vf_parts.append(f"cas=strength={float(cas_strength):.3f}")
    vf_parts.append(DEFAULT_FILMIC_CURVE)
    if float(grain_sigma) > 0.0:
        vf_parts.append(f"noise=c0s={float(grain_sigma):.2f}:c0f=t+u")

    argv = ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y", "-i", str(in_p), "-vf", ",".join(vf_parts)]
    if master_ffv1:
        argv.extend([
            "-c:v", "ffv1", "-level", "3", "-coder", "1", "-context", "1", "-g", "1",
            "-slices", str(_ffv1_slices(w, h)), "-slicecrc", "1",
            "-pix_fmt", "gbrp16le", "-color_range", "pc",
        ])
        if has_audio:
            argv.extend(["-map", "0:v:0", "-map", "0:a:0", "-c:a", "flac", "-compression_level", "8"])
        else:
            argv.extend(["-map", "0:v:0", "-an"])
    else:
        argv.extend([
            "-c:v", "libx264", "-preset", "medium", "-crf", str(eff_crf),
            "-pix_fmt", pix_fmt,
            *(["-profile:v", "high10"] if bit_depth == 10 else []),
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            "-movflags", "+faststart",
        ])
        if has_audio:
            argv.extend(["-map", "0:v:0", "-map", "0:a:0", "-c:a", "aac", "-b:a", DEFAULT_AUDIO_BITRATE])
        else:
            argv.extend(["-map", "0:v:0", "-an"])
    argv.append(str(out_p))
    return argv


def plan_temporal_chunks(
    total_frames: int,
    num_cards: int,
    *,
    overlap: int = SEEDVR2_DEFAULT_OVERLAP,
) -> list[tuple[int, int]]:
    """Partition total_frames (1 mod 4) into <= num_cards overlapping (start%4==0, len%4==1) chunks."""
    if isinstance(total_frames, bool) or not isinstance(total_frames, int) or total_frames < 1 or (total_frames % SEEDVR2_FRAME_MOD) != SEEDVR2_FRAME_REM:
        raise UpscaleError(f"SeedVR2 requires frames == 1 (mod 4) (R-HLEN-8), got {total_frames!r}")
    if isinstance(num_cards, bool) or not isinstance(num_cards, int) or num_cards not in SEEDVR2_VALID_CARDS:
        raise UpscaleError(f"cards must be one of {SEEDVR2_VALID_CARDS}, got {num_cards!r}")
    if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 1 or (overlap % SEEDVR2_FRAME_MOD) != SEEDVR2_FRAME_REM or overlap >= SEEDVR2_MIN_CHUNK_FRAMES:
        raise UpscaleError(f"overlap must be 1 (mod 4) in [1, {SEEDVR2_MIN_CHUNK_FRAMES - 1}], got {overlap!r}")

    if num_cards == 1 or total_frames < SEEDVR2_MIN_FRAMES_FOR_SPLIT:
        return [(0, total_frames)]

    total_blocks = (total_frames - SEEDVR2_FRAME_REM) // SEEDVR2_FRAME_MOD
    ov_blocks = (overlap - SEEDVR2_FRAME_REM) // SEEDVR2_FRAME_MOD
    min_blocks = (SEEDVR2_MIN_CHUNK_FRAMES - SEEDVR2_FRAME_REM) // SEEDVR2_FRAME_MOD
    min_step = max(1, min_blocks - ov_blocks)
    max_k = (total_blocks - min_blocks) // min_step + 1
    k = min(num_cards, max(1, max_k))
    if k <= 1:
        return [(0, total_frames)]

    starts_b: list[int] = [0]
    span_b = total_blocks - ov_blocks
    for j in range(1, k):
        raw_b = round(float(j * span_b) / float(k))
        lo = starts_b[-1] + min_step
        rem_after = k - 1 - j
        hi = total_blocks - min_blocks - rem_after * min_step
        starts_b.append(max(lo, min(hi, raw_b)))

    chunks: list[tuple[int, int]] = []
    for i in range(k):
        s_f = starts_b[i] * SEEDVR2_FRAME_MOD
        e_f = total_frames if i == k - 1 else (starts_b[i + 1] + ov_blocks) * SEEDVR2_FRAME_MOD + SEEDVR2_FRAME_REM
        chunks.append((s_f, e_f))
    return chunks


def blend_temporal_chunks(
    chunk_paths: Sequence[Path],
    chunks: Sequence[tuple[int, int]],
    width: int,
    height: int,
    out_raw_path: Path,
) -> int:
    """Stream overlapping RGB24 chunk files into one seamless RGB24 file via raised-cosine overlap blending."""
    if not chunk_paths or len(chunk_paths) != len(chunks):
        raise UpscaleError("chunk_paths and chunks must be non-empty and equal length")
    if out_raw_path.is_symlink():
        raise UpscaleError(f"refusing symlink output path: {out_raw_path}")
    validate_dims(width, height)
    frame_bytes = int(width) * int(height) * RGB_CHANNELS
    for p, (s_f, e_f) in zip(chunk_paths, chunks):
        if p.is_symlink():
            raise UpscaleError(f"refusing symlink chunk path: {p}")
        expected_sz = (e_f - s_f) * frame_bytes
        if not p.is_file() or p.stat().st_size != expected_sz:
            got_sz = p.stat().st_size if p.is_file() else -1
            raise UpscaleError(f"chunk raw file truncated or wrong size {p}: got {got_sz} B, expected {expected_sz} B")

    total_frames = int(chunks[-1][1])
    written = 0
    with contextlib.ExitStack() as stack:
        files = [stack.enter_context(open(p, "rb")) for p in chunk_paths]
        out_f = stack.enter_context(open(out_raw_path, "wb"))
        for f_idx in range(total_frames):
            active: list[tuple[int, int]] = []
            for c_idx, (s_f, e_f) in enumerate(chunks):
                if s_f <= f_idx < e_f:
                    active.append((c_idx, f_idx - s_f))
            if not active:
                raise UpscaleError(f"frame {f_idx} uncovered by chunks {chunks}")
            if len(active) == 1:
                c_idx, rel = active[0]
                files[c_idx].seek(rel * frame_bytes)
                buf = files[c_idx].read(frame_bytes)
                if len(buf) != frame_bytes:
                    raise UpscaleError(f"truncated read on chunk {c_idx} frame {rel}")
                out_f.write(buf)
            else:
                (c_prev, rel_prev), (c_next, rel_next) = active[0], active[-1]
                ov_len = int(chunks[c_prev][1] - chunks[c_next][0])
                ov_off = int(f_idx - chunks[c_next][0])
                w_next = COSINE_HALF * (BLEND_PROGRESS_ONE - math.cos(math.pi * float(ov_off + 1) / float(ov_len + 1)))
                files[c_prev].seek(rel_prev * frame_bytes)
                files[c_next].seek(rel_next * frame_bytes)
                b_prev = files[c_prev].read(frame_bytes)
                b_next = files[c_next].read(frame_bytes)
                if len(b_prev) != frame_bytes or len(b_next) != frame_bytes:
                    raise UpscaleError(f"truncated overlap read at frame {f_idx}")
                a_prev = np.frombuffer(b_prev, dtype=np.uint8).astype(np.float32)
                a_next = np.frombuffer(b_next, dtype=np.uint8).astype(np.float32)
                blended = np.clip(np.rint((BLEND_PROGRESS_ONE - w_next) * a_prev + w_next * a_next), 0.0, PIXEL_MAX).astype(np.uint8)
                out_f.write(blended.tobytes())
            written += 1
    return written


def validate_checkpoint_id(ckpt_id: str) -> str:
    clean = str(ckpt_id or "").strip()
    if not SAFE_CKPT_ID_RE.fullmatch(clean):
        raise UpscaleError(f"unsafe checkpoint_id {ckpt_id!r}; expected [A-Za-z0-9][A-Za-z0-9._-]{{0,63}}")
    return clean


def plan_seedvr2_tp4_chunks(frames: int, cards: int) -> list[tuple[int, int]]:
    """Split single long clips (>= 85f) across cards in tp4-resident mode for ~4x VAE encode/decode speed."""
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1 or (frames % SEEDVR2_FRAME_MOD) != SEEDVR2_FRAME_REM:
        raise UpscaleError(f"SeedVR2 tp4 chunks require frames >= 1 with frames == 1 (mod 4), got {frames!r}")
    if isinstance(cards, bool) or not isinstance(cards, int) or cards not in SEEDVR2_VALID_CARDS:
        raise UpscaleError(f"cards must be one of {SEEDVR2_VALID_CARDS}, got {cards!r}")
    if cards > 1 and frames >= SEEDVR2_TP4_SPLIT_MIN_FRAMES:
        return plan_temporal_chunks(frames, cards)
    return [(0, frames)]


def resolve_seedvr2_dit_mode(backend: str, *, cards: int, dit_mode: str = "auto") -> str:
    """Resolve effective SeedVR2 DiT mode: 'auto' on seedvr2-7b + 4 cards selects 'tp4-resident'."""
    if dit_mode not in SEEDVR2_DIT_MODES:
        raise UpscaleError(f"dit_mode must be one of {SEEDVR2_DIT_MODES}, got {dit_mode!r}")
    if dit_mode == "tp4-resident":
        if backend != "seedvr2-7b":
            raise UpscaleError(f"dit_mode='tp4-resident' requires backend='seedvr2-7b', got {backend!r}")
        return "tp4-resident"
    if dit_mode == "auto" and backend == "seedvr2-7b" and cards == max(SEEDVR2_VALID_CARDS):
        return "tp4-resident"
    return "dp"


REMOTE_SCHEDULER_URL = DEFAULT_SCHEDULER_URL


def _seedvr2_sched_prelude() -> list[str]:
    return [
        'SCHED_ID="upscale-$(basename "$WORK")"',
        "SCHED_DONE=0",
        'sched_post() { curl -sf -m 3 -H "Content-Type: application/json" -d "$2" '
        + shlex.quote(REMOTE_SCHEDULER_URL)
        + '"$1" >/dev/null 2>&1 || true; }',
    ]


USDU_TAG_RAND_BYTES = 4
SAFE_BATCH_TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$")


def _seedvr2_sched_register_line(label: str, *, model: str = "seedvr2_7b") -> str:
    body = json.dumps({
        "task_id": "__TID__",
        "name": label,
        "tenant": "operator",
        "source": "seedvr2",
        "model": model,
        "resumable": False,
        "progress": "encode",
    })
    shell_arg = shlex.quote(body).replace("__TID__", "'\"$SCHED_ID\"'")
    return f'sched_post "/scheduler/tasks/register" {shell_arg}'


def _seedvr2_sched_hb_line(stage: str) -> str:
    body = shlex.quote(json.dumps({"progress": stage}))
    return f'sched_post "/scheduler/tasks/${{SCHED_ID}}/heartbeat" {body}'


def _seedvr2_sched_done_lines() -> list[str]:
    body = shlex.quote(json.dumps({"state": "done", "progress": "complete"}))
    return [
        "SCHED_DONE=1",
        f'sched_post "/scheduler/tasks/${{SCHED_ID}}/state" {body}',
    ]


def _seedvr2_sched_restore_line() -> str:
    body = shlex.quote(json.dumps({"state": "failed", "progress": "aborted"}))
    return f'  if [ "$SCHED_DONE" = "0" ]; then sched_post "/scheduler/tasks/${{SCHED_ID}}/state" {body}; fi'


def compute_effective_window_size(
    max_frames: int,
    src_w: int,
    src_h: int,
    res_w: int,
    res_h: int,
    *,
    cards: int,
    window_size: int = DEFAULT_BATCH_WINDOW_SIZE,
    max_remote_gib: float = DEFAULT_MAX_REMOTE_GIB,
) -> int:
    """Compute bounded prep+encode streaming window size so host NVMe stays under max_remote_gib (always >= cards)."""
    if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 0:
        raise UpscaleError(f"window_size must be non-negative int, got {window_size!r}")
    if isinstance(max_remote_gib, bool) or not isinstance(max_remote_gib, (int, float)) or not math.isfinite(max_remote_gib) or float(max_remote_gib) < 0.0:
        raise UpscaleError(f"max_remote_gib must be non-negative finite number, got {max_remote_gib!r}")
    if window_size == 0:
        return 0
    cap_g = float(max_remote_gib)
    if cap_g <= 0.0:
        return int(window_size)
    raw_b = int(max_frames) * int(src_w) * int(src_h) * RGB_CHANNELS
    prep_b = int(max_frames) * int(res_w) * int(res_h) * RGB_CHANNELS * PREP_ELEM_BYTES
    clip_peak = max(1, raw_b + prep_b)
    fit = max(int(cards), int((cap_g * GIB_BYTES) // clip_peak))
    return min(int(window_size), fit)


def build_seedvr2_job_remote_script(
    *,
    remote_work: str,
    jobs: Sequence[dict[str, Any]],
    mode: str = "tp4-resident",
    backend: str = "seedvr2-7b",
    cards: int = 4,
    tp: int = 1,
    weight_dtype: str = "bf16",
    oncard_gather: bool = True,
    fast_host: bool = True,
    gc_intermediates: bool = False,
    window_size: int = DEFAULT_BATCH_WINDOW_SIZE,
    max_remote_gib: float = DEFAULT_MAX_REMOTE_GIB,
    seed: int = REMOTE_SEEDVR_SEED,
    scheduler_url: str | None = DEFAULT_SCHEDULER_URL,
    task_name: str | None = None,
) -> str:
    """Build remote launcher invoking h3_seedvr2_job.py (scheduler-registered, cooperative pause/resume, checkpointed)."""
    if mode == "tp4-resident" and backend != "seedvr2-7b":
        raise UpscaleError(f"tp4-resident mode is only supported for 'seedvr2-7b', got {backend!r}")
    if weight_dtype not in SEEDVR2_WEIGHT_DTYPES:
        raise UpscaleError(f"weight_dtype must be one of {SEEDVR2_WEIGHT_DTYPES}, got {weight_dtype!r}")
    if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 0:
        raise UpscaleError(f"window_size must be a non-negative int, got {window_size!r}")
    if isinstance(max_remote_gib, bool) or not isinstance(max_remote_gib, (int, float)) or not math.isfinite(float(max_remote_gib)) or float(max_remote_gib) < 0.0:
        raise UpscaleError(f"max_remote_gib must be a finite non-negative number, got {max_remote_gib!r}")
    if not jobs:
        raise UpscaleError("build_seedvr2_job_remote_script requires at least 1 job")
    _reject_bad_path_chars(remote_work, "remote_work")

    clean_jobs: list[dict[str, Any]] = []
    for idx, jb in enumerate(jobs):
        jid = str(jb.get("job_id") or f"s{idx:03d}")
        raw_n = str(jb["raw_name"])
        mp4_n = str(jb.get("mp4_name") or "")
        out_n = str(jb["out_name"])
        if not SAFE_NAME_RE.fullmatch(jid) or not SAFE_NAME_RE.fullmatch(raw_n) or not SAFE_NAME_RE.fullmatch(out_n):
            raise UpscaleError(f"unsafe SeedVR2 job identifier/filename in job {idx}: {jb!r}")
        if mp4_n and not SAFE_NAME_RE.fullmatch(mp4_n):
            raise UpscaleError(f"unsafe SeedVR2 mp4_name in job {idx}: {mp4_n!r}")
        sw, sh = validate_dims(int(jb["src_w"]), int(jb["src_h"]))
        rw, rh = validate_dims(int(jb["res_w"]), int(jb["res_h"]))
        nf = int(jb["frames"])
        if isinstance(jb["frames"], bool) or nf < 1 or (nf % SEEDVR2_FRAME_MOD) != SEEDVR2_FRAME_REM:
            raise UpscaleError(f"SeedVR2 job {jid} requires frames == 1 (mod 4), got {nf}")
        row_c: dict[str, Any] = {"job_id": jid, "raw_name": raw_n, "out_name": out_n, "src_w": sw, "src_h": sh, "res_w": rw, "res_h": rh, "frames": nf}
        if mp4_n:
            row_c["mp4_name"] = mp4_n
        clean_jobs.append(row_c)

    spec_obj = {
        "work_dir": remote_work,
        "mode": mode,
        "backend": backend,
        "tenant": "operator",
        "model": backend.replace("-", "_"),
        "cards": int(cards),
        "tp": int(tp),
        "weight_dtype": weight_dtype,
        "oncard_gather": bool(oncard_gather),
        "fast_host": bool(fast_host),
        "gc_intermediates": bool(gc_intermediates),
        "window_size": int(window_size),
        "max_remote_gib": float(max_remote_gib),
        "seed": int(seed),
        "scheduler_url": scheduler_url,
        "task_name": task_name or f"SeedVR2 {backend} {mode} ({len(clean_jobs)} clips, {clean_jobs[0]['res_w']}x{clean_jobs[0]['res_h']})",
        "jobs": clean_jobs,
    }
    q_work = shlex.quote(remote_work)
    q_spec = shlex.quote(json.dumps(spec_obj, indent=2))
    return "\n".join([
        "set -euo pipefail",
        f"WORK={q_work}",
        'mkdir -p "$WORK"',
        f'printf "%s\\n" {q_spec} > "$WORK/job_spec.json"',
        'python3 "$WORK/h3_seedvr2_job.py" --spec "$WORK/job_spec.json"',
        "",
    ])


def build_seedvr2_tp4_remote_script(
    *,
    remote_work: str,
    jobs: Sequence[dict[str, Any]],
    backend: str = "seedvr2-7b",
    weight_dtype: str = "bf16",
    oncard_gather: bool = True,
    seed: int = REMOTE_SEEDVR_SEED,
) -> str:
    """Build hardened remote bash script pairing exact causal VAE with on-card resident TP=4 SeedVR2-7B."""
    if backend != "seedvr2-7b":
        raise UpscaleError(f"tp4-resident mode is only supported for 'seedvr2-7b', got {backend!r}")
    if weight_dtype not in SEEDVR2_WEIGHT_DTYPES:
        raise UpscaleError(f"weight_dtype must be one of {SEEDVR2_WEIGHT_DTYPES}, got {weight_dtype!r}")
    if not jobs:
        raise UpscaleError("build_seedvr2_tp4_remote_script requires at least 1 job")
    _reject_bad_path_chars(remote_work, "remote_work")

    clean_jobs: list[dict[str, Any]] = []
    for idx, jb in enumerate(jobs):
        jid = str(jb.get("job_id") or f"s{idx:03d}")
        raw_n = str(jb["raw_name"])
        out_n = str(jb["out_name"])
        if not SAFE_NAME_RE.fullmatch(jid) or not SAFE_NAME_RE.fullmatch(raw_n) or not SAFE_NAME_RE.fullmatch(out_n):
            raise UpscaleError(f"unsafe TP4 job identifier/filename in job {idx}: {jb!r}")
        sw, sh = validate_dims(int(jb["src_w"]), int(jb["src_h"]))
        rw, rh = validate_dims(int(jb["res_w"]), int(jb["res_h"]))
        nf = int(jb["frames"])
        if nf < 1 or (nf % SEEDVR2_FRAME_MOD) != SEEDVR2_FRAME_REM:
            raise UpscaleError(f"SeedVR2 job {jid} requires frames == 1 (mod 4), got {nf}")
        clean_jobs.append({"job_id": jid, "raw_name": raw_n, "out_name": out_n, "src_w": sw, "src_h": sh, "res_w": rw, "res_h": rh, "frames": nf})

    meta = UPSCALE_BACKENDS[backend]
    q_work = shlex.quote(remote_work)
    q_svr = shlex.quote(REMOTE_SEEDVR_DIR)
    q_py = shlex.quote(REMOTE_TTNN_PY)
    q_tmh = shlex.quote(REMOTE_TT_METAL_HOME)
    q_stack = shlex.quote(REMOTE_H3_STACK)
    q_ckpt = shlex.quote(f"{REMOTE_SEEDVR_DIR}/{meta['ckpt_rel']}")
    q_reason = shlex.quote(f"h3-upscale-{backend}-tp4-resident")
    gather_flag = "" if oncard_gather else " --no-oncard-gather"

    lines = [
        "set -euo pipefail",
        f"WORK={q_work}",
        f"SVR={q_svr}",
        f"PY={q_py}",
        'BASE_HOME="$HOME"',
        f'JIT_DP="$BASE_HOME/{REMOTE_JIT_DP_SUBDIR}/$(basename "$WORK")"',
        'mkdir -p "$WORK/extra_deps"',
        'for pkg in einops rotary_embedding_torch beartype; do ln -sfn "$SVR/pydeps/$pkg" "$WORK/extra_deps/$pkg"; done',
        'for pkg in omegaconf antlr4 yaml _yaml; do ln -sfn "$SVR/pydeps2/$pkg" "$WORK/extra_deps/$pkg"; done',
        f"export TT_METAL_HOME={q_tmh}",
        "export TT_METAL_LOGGER_LEVEL=WARNING",
        'PY_CLIP="$WORK/extra_deps:$SVR/e2ekit:$SVR/s5a:./tt_metal_src:$HOME/ttm-2610:$HOME/ttm-2610/models"',
        'PY_TP4="$WORK:./tt_metal_src:$HOME/ttm-2610"',
    ]
    for jb in clean_jobs:
        jid = jb["job_id"]
        lines.append(
            f'PYTHONPATH="$PY_CLIP" "$PY" "$SVR/e2ekit/e2e_clip.py" prep '
            f'--raw "$WORK/{jb["raw_name"]}" --out "$WORK/prep_{jid}.pt" '
            f'--src-w {jb["src_w"]} --src-h {jb["src_h"]} --frames {jb["frames"]} '
            f'--res-w {jb["res_w"]} --res-h {jb["res_h"]} --expect-size {jb["res_w"]}x{jb["res_h"]}'
        )
    lines.extend([
        f'q_json=$(curl -sf {shlex.quote(REMOTE_COMFY_QUEUE_URL)} || echo "{{}}")',
        f'h_json=$(curl -sf {shlex.quote(REMOTE_IMAGE_HEALTH_URL)} || echo "{{}}")',
        '"$PY" -c \'import json,sys; q=json.loads(sys.argv[1]); h=json.loads(sys.argv[2]); sys.exit(1) if (q.get("queue_running") or q.get("queue_pending") or h.get("busy")) else print("IDLE_CONFIRMED")\' "$q_json" "$h_json"',
        "PIDS=()",
        *_seedvr2_sched_prelude(),
        "wait_refcnt_zero() {",
        f"  for _i in $(seq 1 {REMOTE_STOP_WAIT_S}); do",
        '    [ "$(cat /sys/module/tenstorrent/refcnt 2>/dev/null || echo 0)" = "0" ] && return 0',
        "    sleep 1",
        "  done",
        "}",
        "restore() {",
        '  for _pid in "${PIDS[@]}"; do',
        '    pkill -TERM -P "$_pid" 2>/dev/null || true',
        '    kill -TERM "$_pid" 2>/dev/null || true',
        "  done",
        "  wait 2>/dev/null || true",
        '  rm -rf "$JIT_DP" || true',
        "  systemctl --user start h6-card-h3family.service || true",
        f"  for _i in $(seq 1 {REMOTE_RESTORE_WAIT_S}); do",
        f'    if [ -f {shlex.quote(REMOTE_READY_FILE)} ] && curl -sf {shlex.quote(REMOTE_IMAGE_HEALTH_URL)} | grep -q \'"ok": true\'; then break; fi',
        "    sleep 1",
        "  done",
        _seedvr2_sched_restore_line(),
        f"  {q_stack} unlock || true",
        "}",
        "trap restore EXIT",
        f"{q_stack} lock {q_reason}",
        _seedvr2_sched_register_line(
            f"SeedVR2 {backend} TP4 ({len(clean_jobs)} clip(s))",
            model=backend.replace("-", "_"),
        ),
        "systemctl --user stop h6-card-h3family.service",
        "wait_refcnt_zero",
    ])
    if len(clean_jobs) == 1:
        jb = clean_jobs[0]
        jid = jb["job_id"]
        lines.extend([
            f'TT_VISIBLE_DEVICES=0 PYTHONPATH="$PY_CLIP" "$PY" "$SVR/e2ekit/e2e_clip.py" encode '
            f'--input "$WORK/prep_{jid}.pt" --out "$WORK/lat_in_{jid}.pt" '
            f'--src-w {jb["src_w"]} --src-h {jb["src_h"]} --frames {jb["frames"]} '
            f'--res-w {jb["res_w"]} --res-h {jb["res_h"]} '
            f'--ckpt "$SVR/ckpt/ema_vae.pth" --cards 1 --math-fidelity HiFi2 --chunk 4 --stop-file "$WORK/STOP"',
            "wait_refcnt_zero",
            _seedvr2_sched_hb_line("dit"),
            f'TT_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH="$PY_TP4" "$PY" "$WORK/h3_seedvr2_tp4.py" '
            f'--ckpt {q_ckpt} --pos-emb "$SVR/ckpt/pos_emb.pt" --extra-path "$WORK/extra_deps" '
            f'--input "$WORK/lat_in_{jid}.pt" --out "$WORK/lat_out_{jid}.pt" '
            f'--weight-dtype {shlex.quote(weight_dtype)} --cache-dir "$BASE_HOME/{REMOTE_TP4_CACHE_SUBDIR}" '
            f'--seed {int(seed)} --stop-file "$WORK/STOP"{gather_flag}',
            "wait_refcnt_zero",
            f'TT_VISIBLE_DEVICES=0 PYTHONPATH="$PY_CLIP" "$PY" "$SVR/e2ekit/e2e_clip.py" decode '
            f'--input "$WORK/lat_out_{jid}.pt" --out "$WORK/{jb["out_name"]}" '
            f'--src-w {jb["src_w"]} --src-h {jb["src_h"]} --frames {jb["frames"]} '
            f'--res-w {jb["res_w"]} --res-h {jb["res_h"]} '
            f'--ckpt "$SVR/ckpt/ema_vae.pth" --cards 1 --math-fidelity HiFi2 '
            f'--chunk {REMOTE_VAE_CHUNK} --first-extra {REMOTE_VAE_FIRST_EXTRA} --stop-file "$WORK/STOP"',
        ])
    else:
        eff_vae_cards = min(max(SEEDVR2_VALID_CARDS), len(clean_jobs))
        manifest_rows = [
            {"input": f"{remote_work}/lat_in_{jb['job_id']}.pt", "out": f"{remote_work}/lat_out_{jb['job_id']}.pt", "seed": int(seed)}
            for jb in clean_jobs
        ]
        manifest_json = shlex.quote(json.dumps(manifest_rows))
        lines.extend([
            f'EFF_CARDS={eff_vae_cards}',
            f'OMP_PER_CARD=$(( {SEEDVR2_HOST_CPU_BUDGET} / EFF_CARDS ))',
            'export OMP_NUM_THREADS="$OMP_PER_CARD" MKL_NUM_THREADS="$OMP_PER_CARD" OPENBLAS_NUM_THREADS="$OMP_PER_CARD"',
            'for c in $(seq 0 $((EFF_CARDS - 1))); do',
            '  mkdir -p "$JIT_DP/c${c}/.cache"',
            f'  if [ -d "$BASE_HOME/{REMOTE_JIT_SRC_SUBDIR}" ]; then cp -a --reflink=auto "$BASE_HOME/{REMOTE_JIT_SRC_SUBDIR}" "$JIT_DP/c${{c}}/.cache/tt-metal-cache"; fi',
            "done",
            "JOBS=(",
        ])
        for jb in clean_jobs:
            lines.append(f'  "{jb["job_id"]}:{jb["src_w"]}:{jb["src_h"]}:{jb["frames"]}:{jb["res_w"]}:{jb["res_h"]}:{jb["out_name"]}"')
        lines.extend([
            ")",
            'run_vae_phase() {',
            '  local phase="$1"',
            "  PIDS=()",
            '  for c in $(seq 0 $((EFF_CARDS - 1))); do',
            "    (",
            '      local w_home="$JIT_DP/c${c}"',
            '      cd "$w_home"',
            '      idx="$c"',
            '      while [ "$idx" -lt "${#JOBS[@]}" ]; do',
            '        IFS=":" read -r jid sw sh nf rw rh outn <<< "${JOBS[$idx]}"',
            '        if [ "$phase" = "encode" ]; then',
            '          HOME="$w_home" TT_VISIBLE_DEVICES="$c" PYTHONPATH="$PY_CLIP" "$PY" "$SVR/e2ekit/e2e_clip.py" encode '
            '--input "$WORK/prep_${jid}.pt" --out "$WORK/lat_in_${jid}.pt" --src-w "$sw" --src-h "$sh" --frames "$nf" '
            '--res-w "$rw" --res-h "$rh" --ckpt "$SVR/ckpt/ema_vae.pth" --cards 1 --math-fidelity HiFi2 --chunk 4 --stop-file "$WORK/STOP_c${c}"',
            "        else",
            '          HOME="$w_home" TT_VISIBLE_DEVICES="$c" PYTHONPATH="$PY_CLIP" "$PY" "$SVR/e2ekit/e2e_clip.py" decode '
            '--input "$WORK/lat_out_${jid}.pt" --out "$WORK/${outn}" --src-w "$sw" --src-h "$sh" --frames "$nf" '
            f'--res-w "$rw" --res-h "$rh" --ckpt "$SVR/ckpt/ema_vae.pth" --cards 1 --math-fidelity HiFi2 --chunk {REMOTE_VAE_CHUNK} --first-extra {REMOTE_VAE_FIRST_EXTRA} --stop-file "$WORK/STOP_c${{c}}"',
            "        fi",
            '        idx=$((idx + EFF_CARDS))',
            "      done",
            '    ) > "$WORK/vae_${phase}_c${c}.log" 2>&1 &',
            "    PIDS+=($!)",
            "  done",
            "  local rc=0",
            '  for c in $(seq 0 $((EFF_CARDS - 1))); do',
            '    if ! wait "${PIDS[$c]}"; then tail -n 30 "$WORK/vae_${phase}_c${c}.log" >&2 || true; rc=1; fi',
            "  done",
            '  PIDS=()',
            '  return "$rc"',
            "}",
            "run_vae_phase encode",
            "wait_refcnt_zero",
            _seedvr2_sched_hb_line("dit"),
            f'printf "%s\\n" {manifest_json} > "$WORK/tp4_batch.json"',
            f'TT_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH="$PY_TP4" "$PY" "$WORK/h3_seedvr2_tp4.py" '
            f'--ckpt {q_ckpt} --pos-emb "$SVR/ckpt/pos_emb.pt" --extra-path "$WORK/extra_deps" '
            f'--batch-manifest "$WORK/tp4_batch.json" '
            f'--weight-dtype {shlex.quote(weight_dtype)} --cache-dir "$BASE_HOME/{REMOTE_TP4_CACHE_SUBDIR}" '
            f'--seed {int(seed)} --stop-file "$WORK/STOP"{gather_flag}',
            "wait_refcnt_zero",
            _seedvr2_sched_hb_line("decode"),
            "run_vae_phase decode",
        ])
    lines.extend(_seedvr2_sched_done_lines())
    lines.append("")
    return "\n".join(lines)


def build_seedvr2_dp_remote_script(
    *,
    remote_work: str,
    jobs: Sequence[dict[str, Any]],
    backend: str = "seedvr2-7b",
    cards: int = 4,
    seed: int = REMOTE_SEEDVR_SEED,
    fast_host: bool = True,
) -> str:
    """Build hardened 4-card DP remote bash script with per-card CoW JIT caches & single lock/restore cycle."""
    if backend not in UPSCALE_BACKENDS or UPSCALE_BACKENDS[backend]["kind"] != "seedvr2":
        raise UpscaleError(f"backend {backend!r} is not a SeedVR2 backend")
    if isinstance(cards, bool) or not isinstance(cards, int) or cards not in SEEDVR2_VALID_CARDS:
        raise UpscaleError(f"cards must be one of {SEEDVR2_VALID_CARDS}, got {cards!r}")
    if not jobs:
        raise UpscaleError("build_seedvr2_dp_remote_script requires at least 1 job")
    _reject_bad_path_chars(remote_work, "remote_work")

    clean_jobs: list[dict[str, Any]] = []
    for idx, jb in enumerate(jobs):
        jid = str(jb.get("job_id") or f"j{idx}")
        raw_n = str(jb["raw_name"])
        out_n = str(jb["out_name"])
        if not SAFE_NAME_RE.fullmatch(jid) or not SAFE_NAME_RE.fullmatch(raw_n) or not SAFE_NAME_RE.fullmatch(out_n):
            raise UpscaleError(f"unsafe DP job identifier/filename in job {idx}: {jb!r}")
        sw, sh = validate_dims(int(jb["src_w"]), int(jb["src_h"]))
        rw, rh = validate_dims(int(jb["res_w"]), int(jb["res_h"]))
        nf = int(jb["frames"])
        if nf < 1 or (nf % SEEDVR2_FRAME_MOD) != SEEDVR2_FRAME_REM:
            raise UpscaleError(f"SeedVR2 job {jid} requires frames == 1 (mod 4), got {nf}")
        clean_jobs.append({"job_id": jid, "raw_name": raw_n, "out_name": out_n, "src_w": sw, "src_h": sh, "res_w": rw, "res_h": rh, "frames": nf})

    meta = UPSCALE_BACKENDS[backend]
    variant = meta["variant"]
    ckpt_rel = meta["ckpt_rel"]
    q_work = shlex.quote(remote_work)
    q_svr = shlex.quote(REMOTE_SEEDVR_DIR)
    q_py = shlex.quote(REMOTE_TTNN_PY)
    q_tmh = shlex.quote(REMOTE_TT_METAL_HOME)
    q_stack = shlex.quote(REMOTE_H3_STACK)
    q_ckpt = shlex.quote(f"{REMOTE_SEEDVR_DIR}/{ckpt_rel}")
    q_reason = shlex.quote(f"h3-upscale-{backend}-dp{cards}")
    fast_flags = " --host-dtype bf16 --bucket-gather direct" if fast_host else ""

    lines = [
        "set -euo pipefail",
        f"WORK={q_work}",
        f"SVR={q_svr}",
        f"PY={q_py}",
        'BASE_HOME="$HOME"',
        f'JIT_DP="$BASE_HOME/{REMOTE_JIT_DP_SUBDIR}/$(basename "$WORK")"',
        'mkdir -p "$WORK/extra_deps"',
        'for pkg in einops rotary_embedding_torch beartype; do ln -sfn "$SVR/pydeps/$pkg" "$WORK/extra_deps/$pkg"; done',
        'for pkg in omegaconf antlr4 yaml _yaml; do ln -sfn "$SVR/pydeps2/$pkg" "$WORK/extra_deps/$pkg"; done',
        f"export TT_METAL_HOME={q_tmh}",
        "export TT_METAL_LOGGER_LEVEL=WARNING",
        'PY_CLIP="$WORK/extra_deps:$SVR/e2ekit:$SVR/s5a:./tt_metal_src:$HOME/ttm-2610:$HOME/ttm-2610/models"',
        'PY_DIT="./tt_metal_src:$HOME/ttm-2610"',
    ]
    # 1. CPU prep ALL jobs BEFORE checking idle / stopping resident services
    for jb in clean_jobs:
        jid = jb["job_id"]
        lines.append(
            f'PYTHONPATH="$PY_CLIP" "$PY" "$SVR/e2ekit/e2e_clip.py" prep '
            f'--raw "$WORK/{jb["raw_name"]}" --out "$WORK/prep_{jid}.pt" '
            f'--src-w {jb["src_w"]} --src-h {jb["src_h"]} --frames {jb["frames"]} '
            f'--res-w {jb["res_w"]} --res-h {jb["res_h"]} --expect-size {jb["res_w"]}x{jb["res_h"]}'
        )
    # 2. Strict idle check, lock/stop resident stack, THEN read post-stop MemAvailable for EFF_CARDS
    lines.extend([
        f'q_json=$(curl -sf {shlex.quote(REMOTE_COMFY_QUEUE_URL)} || echo "{{}}")',
        f'h_json=$(curl -sf {shlex.quote(REMOTE_IMAGE_HEALTH_URL)} || echo "{{}}")',
        '"$PY" -c \'import json,sys; q=json.loads(sys.argv[1]); h=json.loads(sys.argv[2]); sys.exit(1) if (q.get("queue_running") or q.get("queue_pending") or h.get("busy")) else print("IDLE_CONFIRMED")\' "$q_json" "$h_json"',
        "PIDS=()",
        *_seedvr2_sched_prelude(),
        "restore() {",
        '  for _pid in "${PIDS[@]}"; do',
        '    pkill -TERM -P "$_pid" 2>/dev/null || true',
        '    kill -TERM "$_pid" 2>/dev/null || true',
        "  done",
        "  wait 2>/dev/null || true",
        '  rm -rf "$JIT_DP" || true',
        "  systemctl --user start h6-card-h3family.service || true",
        f"  for _i in $(seq 1 {REMOTE_RESTORE_WAIT_S}); do",
        f'    if [ -f {shlex.quote(REMOTE_READY_FILE)} ] && curl -sf {shlex.quote(REMOTE_IMAGE_HEALTH_URL)} | grep -q \'"ok": true\'; then break; fi',
        "    sleep 1",
        "  done",
        _seedvr2_sched_restore_line(),
        f"  {q_stack} unlock || true",
        "}",
        "trap restore EXIT",
        f"{q_stack} lock {q_reason}",
        _seedvr2_sched_register_line(
            f"SeedVR2 {backend} DP{cards} ({len(clean_jobs)} clip(s))",
            model=backend.replace("-", "_"),
        ),
        "systemctl --user stop h6-card-h3family.service",
        f"for _i in $(seq 1 {REMOTE_STOP_WAIT_S}); do",
        '  [ "$(cat /sys/module/tenstorrent/refcnt 2>/dev/null || echo 0)" = "0" ] && break',
        "  sleep 1",
        "done",
        'AVAIL_GIB=$(awk \'/MemAvailable:/ {print int($2/1048576)}\' /proc/meminfo)',
        f'MEM_CAP=$(( (AVAIL_GIB - {SEEDVR2_RAM_RESERVE_GIB}) / {SEEDVR2_WORKER_RAM_GIB} ))',
        'if [ "$MEM_CAP" -lt 1 ]; then MEM_CAP=1; fi',
        'EFF_CARDS={min_cards}'.format(min_cards=min(cards, len(clean_jobs))),
        'if [ "$EFF_CARDS" -gt "$MEM_CAP" ]; then EFF_CARDS="$MEM_CAP"; fi',
        f'OMP_PER_CARD=$(( {SEEDVR2_HOST_CPU_BUDGET} / EFF_CARDS ))',
        'if [ "$OMP_PER_CARD" -lt 1 ]; then OMP_PER_CARD=1; fi',
        'export OMP_NUM_THREADS="$OMP_PER_CARD" MKL_NUM_THREADS="$OMP_PER_CARD" OPENBLAS_NUM_THREADS="$OMP_PER_CARD"',
        'echo "[dp] avail=${AVAIL_GIB}GiB eff_cards=${EFF_CARDS} omp=${OMP_PER_CARD}"',
        # 3. Seed isolated CoW JIT cache per active card (zero concurrent writer corruption, 100% warm hits)
        'for c in $(seq 0 $((EFF_CARDS - 1))); do',
        '  mkdir -p "$JIT_DP/c${c}/.cache"',
        f'  if [ -d "$BASE_HOME/{REMOTE_JIT_SRC_SUBDIR}" ]; then cp -a --reflink=auto "$BASE_HOME/{REMOTE_JIT_SRC_SUBDIR}" "$JIT_DP/c${{c}}/.cache/tt-metal-cache"; fi',
        "done",
        # 4. Run job manifest via per-card round-robin worker function
        "run_one_job() {",
        '  local card="$1" jid="$2" sw="$3" sh="$4" nf="$5" rw="$6" rh="$7" outn="$8"',
        '  local w_home="$JIT_DP/c${card}"',
        '  local stopf="$WORK/STOP_c${card}"',
        '  cd "$w_home"',
        '  HOME="$w_home" TT_VISIBLE_DEVICES="$card" PYTHONPATH="$PY_CLIP" "$PY" "$SVR/e2ekit/e2e_clip.py" encode '
        '--input "$WORK/prep_${jid}.pt" --out "$WORK/lat_in_${jid}.pt" '
        '--src-w "$sw" --src-h "$sh" --frames "$nf" --res-w "$rw" --res-h "$rh" '
        '--ckpt "$SVR/ckpt/ema_vae.pth" --cards 1 --math-fidelity HiFi2 --chunk 4 --stop-file "$stopf"',
        f'  HOME="$w_home" TT_VISIBLE_DEVICES="$card" PYTHONPATH="$PY_DIT" "$PY" "$SVR/s7b/tools/e2e_dit.py" '
        f'--variant {shlex.quote(variant)} --repo "$SVR/SeedVR" --shim "$SVR/s7b/shim" --tools "$SVR/s7b/tools" '
        f'--models "$SVR/s7b/models" --extra-path "$WORK/extra_deps" --ckpt {q_ckpt} --pos-emb "$SVR/ckpt/pos_emb.pt" '
        f'--input "$WORK/lat_in_${{jid}}.pt" --out "$WORK/lat_out_${{jid}}.pt" --seed {int(seed)} --tp 1 '
        f'--gather host --ack-host-gather --mesh-hoist 1{fast_flags} --stop-file "$stopf"',
        '  HOME="$w_home" TT_VISIBLE_DEVICES="$card" PYTHONPATH="$PY_CLIP" "$PY" "$SVR/e2ekit/e2e_clip.py" decode '
        '--input "$WORK/lat_out_${jid}.pt" --out "$WORK/${outn}" '
        '--src-w "$sw" --src-h "$sh" --frames "$nf" --res-w "$rw" --res-h "$rh" '
        f'--ckpt "$SVR/ckpt/ema_vae.pth" --cards 1 --math-fidelity HiFi2 --chunk {REMOTE_VAE_CHUNK} --first-extra {REMOTE_VAE_FIRST_EXTRA} --stop-file "$stopf"',
        "}",
        "JOBS=(",
    ])
    for jb in clean_jobs:
        lines.append(f'  "{jb["job_id"]}:{jb["src_w"]}:{jb["src_h"]}:{jb["frames"]}:{jb["res_w"]}:{jb["res_h"]}:{jb["out_name"]}"')
    lines.extend([
        ")",
        'for c in $(seq 0 $((EFF_CARDS - 1))); do',
        "  (",
        '    idx="$c"',
        '    while [ "$idx" -lt "${#JOBS[@]}" ]; do',
        '      IFS=":" read -r jid sw sh nf rw rh outn <<< "${JOBS[$idx]}"',
        '      run_one_job "$c" "$jid" "$sw" "$sh" "$nf" "$rw" "$rh" "$outn"',
        '      idx=$((idx + EFF_CARDS))',
        "    done",
        '  ) > "$WORK/card_${c}.log" 2>&1 &',
        "  PIDS+=($!)",
        "done",
        "RC=0",
        'for c in $(seq 0 $((EFF_CARDS - 1))); do',
        '  if ! wait "${PIDS[$c]}"; then',
        '    echo "[dp] card ${c} FAILED:" >&2',
        '    tail -n 40 "$WORK/card_${c}.log" >&2 || true',
        "    RC=1",
        "  fi",
        "done",
        'if [ "$RC" = "0" ]; then',
        *[f"  {ln}" for ln in _seedvr2_sched_done_lines()],
        "fi",
        'exit "$RC"',
        "",
    ])
    return "\n".join(lines)


def build_seedvr2_remote_script(
    *,
    remote_work: str,
    raw_name: str,
    src_w: int,
    src_h: int,
    frames: int,
    res_w: int = DEFAULT_OUT_W,
    res_h: int = DEFAULT_OUT_H,
    backend: str = "seedvr2-7b",
    tp: int = 1,
    seed: int = REMOTE_SEEDVR_SEED,
    fast_host: bool = True,
) -> str:
    """Build hardened remote bash script for host SeedVR2-7B / 3B execution.

    Invariants enforced:
      1. Frames must satisfy `frames % 4 == 1` (R-HLEN-8).
      2. CPU-only `e2e_clip.py prep` runs BEFORE checking/stopping cards.
      3. Strict `:8188/api/queue` + `:8199/health` idle check aborts untouched if busy.
      4. `h3-stack lock` + `trap restore EXIT` guarantees `h6-card-h3family.service` restore & unlock.
      5. Clean `extra_deps` overlay (including `beartype`) avoids shadowing venv `huggingface_hub`.
      6. VAE decode enforces `--chunk 1 --first-extra 0` to avoid the 8.82 GB `--chunk 4` DRAM OOM.
    """
    if backend not in UPSCALE_BACKENDS or UPSCALE_BACKENDS[backend]["kind"] != "seedvr2":
        raise UpscaleError(f"backend {backend!r} is not a SeedVR2 backend")
    if tp not in SEEDVR2_VALID_TP:
        raise UpscaleError(f"tp must be one of {SEEDVR2_VALID_TP}, got {tp!r}")
    validate_dims(src_w, src_h)
    validate_dims(res_w, res_h)
    if frames < 1 or (frames % SEEDVR2_FRAME_MOD) != SEEDVR2_FRAME_REM:
        raise UpscaleError(f"SeedVR2 requires frames == 1 (mod 4) (R-HLEN-8), got {frames}")
    if not SAFE_NAME_RE.fullmatch(raw_name):
        raise UpscaleError(f"unsafe raw filename: {raw_name!r}")
    _reject_bad_path_chars(remote_work, "remote_work")

    meta = UPSCALE_BACKENDS[backend]
    variant = meta["variant"]
    ckpt_rel = meta["ckpt_rel"]
    vis_devs = ",".join(str(i) for i in range(tp))
    q_work = shlex.quote(remote_work)
    q_raw = shlex.quote(f"{remote_work}/{raw_name}")
    q_svr = shlex.quote(REMOTE_SEEDVR_DIR)
    q_py = shlex.quote(REMOTE_TTNN_PY)
    q_tmh = shlex.quote(REMOTE_TT_METAL_HOME)
    q_stack = shlex.quote(REMOTE_H3_STACK)
    q_ckpt = shlex.quote(f"{REMOTE_SEEDVR_DIR}/{ckpt_rel}")
    q_reason = shlex.quote(f"h3-upscale-{backend}")
    fast_flags = " --host-dtype bf16 --bucket-gather direct" if fast_host else ""

    return "\n".join([
        "set -euo pipefail",
        f"WORK={q_work}",
        f"SVR={q_svr}",
        f"PY={q_py}",
        'mkdir -p "$WORK/extra_deps"',
        'for pkg in einops rotary_embedding_torch beartype; do ln -sfn "$SVR/pydeps/$pkg" "$WORK/extra_deps/$pkg"; done',
        'for pkg in omegaconf antlr4 yaml _yaml; do ln -sfn "$SVR/pydeps2/$pkg" "$WORK/extra_deps/$pkg"; done',
        f"export TT_METAL_HOME={q_tmh}",
        "export TT_METAL_LOGGER_LEVEL=WARNING",
        'PYTHONPATH="$WORK/extra_deps:$SVR/e2ekit:$SVR/s5a:./tt_metal_src:$HOME/ttm-2610:$HOME/ttm-2610/models" \\',
        f'"$PY" "$SVR/e2ekit/e2e_clip.py" prep --raw {q_raw} --out "$WORK/prep.pt" --src-w {src_w} --src-h {src_h} --frames {frames} --res-w {res_w} --res-h {res_h} --expect-size {res_w}x{res_h}',
        f'q_json=$(curl -sf {shlex.quote(REMOTE_COMFY_QUEUE_URL)} || echo "{{}}")',
        f'h_json=$(curl -sf {shlex.quote(REMOTE_IMAGE_HEALTH_URL)} || echo "{{}}")',
        '"$PY" -c \'import json,sys; q=json.loads(sys.argv[1]); h=json.loads(sys.argv[2]); sys.exit(1) if (q.get("queue_running") or q.get("queue_pending") or h.get("busy")) else print("IDLE_CONFIRMED")\' "$q_json" "$h_json"',
        *_seedvr2_sched_prelude(),
        "restore() {",
        _seedvr2_sched_restore_line(),
        "  systemctl --user start h6-card-h3family.service || true",
        f"  for _i in $(seq 1 {REMOTE_RESTORE_WAIT_S}); do",
        f'    if [ -f {shlex.quote(REMOTE_READY_FILE)} ] && curl -sf {shlex.quote(REMOTE_IMAGE_HEALTH_URL)} | grep -q \'"ok": true\'; then break; fi',
        "    sleep 1",
        "  done",
        f"  {q_stack} unlock || true",
        "}",
        "trap restore EXIT",
        f"{q_stack} lock {q_reason}",
        _seedvr2_sched_register_line(
            f"SeedVR2 {backend} ({frames}f)",
            model=backend.replace("-", "_"),
        ),
        "systemctl --user stop h6-card-h3family.service",
        f"for _i in $(seq 1 {REMOTE_STOP_WAIT_S}); do",
        '  [ "$(cat /sys/module/tenstorrent/refcnt 2>/dev/null || echo 0)" = "0" ] && break',
        "  sleep 1",
        "done",
        f"export TT_VISIBLE_DEVICES={shlex.quote(vis_devs)}",
        'PYTHONPATH="$WORK/extra_deps:$SVR/e2ekit:$SVR/s5a:./tt_metal_src:$HOME/ttm-2610:$HOME/ttm-2610/models" \\',
        f'"$PY" "$SVR/e2ekit/e2e_clip.py" encode --input "$WORK/prep.pt" --out "$WORK/lat_in.pt" --src-w {src_w} --src-h {src_h} --frames {frames} --res-w {res_w} --res-h {res_h} --ckpt "$SVR/ckpt/ema_vae.pth" --cards 1 --math-fidelity HiFi2 --chunk 4',
        'PYTHONPATH="./tt_metal_src:$HOME/ttm-2610" \\',
        f'"$PY" "$SVR/s7b/tools/e2e_dit.py" --variant {shlex.quote(variant)} --repo "$SVR/SeedVR" --shim "$SVR/s7b/shim" --tools "$SVR/s7b/tools" --models "$SVR/s7b/models" --extra-path "$WORK/extra_deps" --ckpt {q_ckpt} --pos-emb "$SVR/ckpt/pos_emb.pt" --input "$WORK/lat_in.pt" --out "$WORK/lat_out.pt" --seed {int(seed)} --tp {int(tp)} --gather host --ack-host-gather --mesh-hoist 1{fast_flags}',
        'PYTHONPATH="$WORK/extra_deps:$SVR/e2ekit:$SVR/s5a:./tt_metal_src:$HOME/ttm-2610:$HOME/ttm-2610/models" \\',
        _seedvr2_sched_hb_line("decode"),
        f'"$PY" "$SVR/e2ekit/e2e_clip.py" decode --input "$WORK/lat_out.pt" --out "$WORK/out_sr.rgb24" --src-w {src_w} --src-h {src_h} --frames {frames} --res-w {res_w} --res-h {res_h} --ckpt "$SVR/ckpt/ema_vae.pth" --cards 1 --math-fidelity HiFi2 --chunk {REMOTE_VAE_CHUNK} --first-extra {REMOTE_VAE_FIRST_EXTRA}',
        *_seedvr2_sched_done_lines(),
        "",
    ])


# ---- I/O Adapters (ffprobe, streaming fusion, QC, remote dispatch) -------------------------------
def probe_video_meta(clip_path: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "stream=codec_type,codec_name,width,height,r_frame_rate,nb_frames,sample_rate:format=duration",
            "-of", "json", str(clip_path),
        ],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=PROBE_TIMEOUT_S, check=False,
    )
    if proc.returncode != 0:
        raise UpscaleError(f"ffprobe failed on {clip_path}: {proc.stderr.strip()}")
    info = json.loads(proc.stdout or "{}")
    streams = info.get("streams") or []
    vids = [s for s in streams if s.get("codec_type") == "video"]
    if not vids:
        raise UpscaleError(f"no video stream in {clip_path}")
    v0 = vids[0]
    w, h = int(v0["width"]), int(v0["height"])
    rate_txt = str(v0.get("r_frame_rate") or "24/1")
    num, den = (int(p) for p in rate_txt.split("/", 1)) if "/" in rate_txt else (int(float(rate_txt)), 1)
    fps = float(num) / float(max(den, 1))
    nb_raw = str(v0.get("nb_frames") or "")
    if nb_raw.isdigit():
        frames = int(nb_raw)
    else:
        dur = float((info.get("format") or {}).get("duration") or 0.0)
        frames = max(1, round(dur * fps))
    auds = [s for s in streams if s.get("codec_type") == "audio"]
    has_audio = bool(auds)
    sr_raw = str(auds[0].get("sample_rate") or "") if auds else ""
    audio_sample_rate = int(sr_raw) if sr_raw.isdigit() else None
    audio_codec = (str(auds[0].get("codec_name") or "").strip().lower() or None) if auds else None
    return {"width": w, "height": h, "frames": frames, "fps": fps, "has_audio": has_audio, "audio_sample_rate": audio_sample_rate, "audio_codec": audio_codec}


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(MD5_CHUNK_BYTES), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_qc_gates(out_path: Path, *, expect_audio: bool, expected_sample_rate: int | None = None) -> tuple[dict[str, Any], dict[str, Any] | None]:
    import h3_audio_gate as ag
    import h3_frame_gate as fg

    f_rep, f_arr = fg.evaluate_media_file(out_path)
    del f_arr
    fg_dict = dataclasses.asdict(f_rep)
    ag_dict: dict[str, Any] | None = None
    if expect_audio:
        a_thr = ag.DEFAULT_AUDIO_THRESHOLDS
        if expected_sample_rate is not None and expected_sample_rate > 0:
            a_thr = dataclasses.replace(a_thr, expected_sample_rate=int(expected_sample_rate))
        a_rep, a_wf = ag.evaluate_media_file(out_path, thresholds=a_thr)
        del a_wf
        ag_dict = dataclasses.asdict(a_rep)
    return fg_dict, ag_dict


def build_lufs_audio_filter(
    audio_source: Path,
    *,
    target_lufs: float,
    eff_sr: int,
    frames: int,
    fps: float,
) -> str:
    """Return ffmpeg -af chain for target_lufs, guarding <0.400s clips from loudnorm blowup."""
    clip_dur_s = (
        float(frames) / float(fps)
        if (frames > 0 and math.isfinite(float(fps)) and float(fps) > 0.0)
        else 0.0
    )
    if clip_dur_s >= LUFS_SHORT_CLIP_S:
        return (
            f"loudnorm=I={float(target_lufs):.2f}:TP={LOUDNORM_TRUE_PEAK_DB}:LRA={LOUDNORM_LRA},"
            f"aresample={int(eff_sr)}"
        )
    gain_db = 0.0
    try:
        import h3_audio_gate as ag

        wf, src_sr, _vdur, _meta = ag.probe_media_audio(audio_source)
        _norm, norm_meta = ag.normalize_waveform_lufs(
            wf,
            sample_rate=int(src_sr),
            target_lufs=float(target_lufs),
            peak_ceiling_db=LOUDNORM_TRUE_PEAK_DB,
        )
        raw_gain = float(norm_meta.get("applied_gain_db", 0.0))
        if math.isfinite(raw_gain):
            gain_db = raw_gain
    except Exception:
        gain_db = 0.0
    return f"volume={gain_db:.2f}dB,aresample={int(eff_sr)}"


def fuse_video_files(
    base_video: Path,
    sr_raw_rgb24: Path,
    out_path: Path,
    *,
    width: int,
    height: int,
    fps: float,
    frames: int,
    audio_source: Path | None,
    fusion: str = "tone-lock",
    bit_depth: int = DEFAULT_BIT_DEPTH,
    crf: int | None = None,
    grain_sigma: float = 0.0,
    master_ffv1: bool = False,
    cancel_event: Any = None,
    normalize_lufs: float = 0.0,
    audio_sample_rate: int | None = None,
    fuse_workers: int = FUSE_DEFAULT_WORKERS,
) -> int:
    """Stream-fuse Lanczos-scaled base video + raw RGB24 SR output in bounded frame RAM, preserving audio."""
    if fusion not in FUSION_MODES:
        raise UpscaleError(f"invalid fusion mode {fusion!r}; expected {sorted(FUSION_MODES)}")
    if isinstance(fuse_workers, bool) or not isinstance(fuse_workers, int) or fuse_workers < 1 or fuse_workers > FUSE_MAX_WORKERS:
        raise UpscaleError(f"fuse_workers must be int in [1, {FUSE_MAX_WORKERS}], got {fuse_workers!r}")
    if (
        isinstance(normalize_lufs, bool)
        or not math.isfinite(float(normalize_lufs))
        or (
            float(normalize_lufs) != 0.0
            and not (MIN_NORMALIZE_LUFS <= float(normalize_lufs) <= LOUDNORM_MAX_LUFS)
        )
    ):
        raise UpscaleError(
            f"normalize_lufs must be 0.0 (off) or finite in [{MIN_NORMALIZE_LUFS}, {LOUDNORM_MAX_LUFS}], got {normalize_lufs!r}"
        )
    eff_lufs = float(normalize_lufs)
    eff_sr = DEFAULT_LOUDNORM_SAMPLE_RATE
    if audio_sample_rate is not None:
        if (
            isinstance(audio_sample_rate, bool)
            or not isinstance(audio_sample_rate, int)
            or not (MIN_AUDIO_SAMPLE_RATE <= audio_sample_rate <= MAX_AUDIO_SAMPLE_RATE)
        ):
            raise UpscaleError(f"invalid audio_sample_rate: {audio_sample_rate!r}")
        eff_sr = int(audio_sample_rate)
    af_loudnorm = (
        [
            "-af",
            build_lufs_audio_filter(
                audio_source,
                target_lufs=eff_lufs,
                eff_sr=eff_sr,
                frames=frames,
                fps=fps,
            ),
            "-ar",
            str(eff_sr),
        ]
        if (audio_source is not None and eff_lufs < 0.0)
        else []
    )
    validate_dims(width, height)
    frame_bytes = width * height * RGB_CHANNELS
    eff_crf = (DEFAULT_CRF_10BIT if bit_depth == 10 else DEFAULT_CRF_8BIT) if crf is None else int(crf)
    pix_fmt = "gbrp16le" if master_ffv1 else ("yuv420p10le" if bit_depth == 10 else "yuv420p")

    dec_cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-i", str(base_video),
        "-vf", f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos+accurate_rnd+full_chroma_int,crop={width}:{height},setsar=1",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    enc_cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "-",
    ]
    if audio_source is not None:
        enc_cmd.extend(["-i", str(audio_source)])
    if master_ffv1:
        enc_cmd.extend([
            "-c:v", "ffv1", "-level", "3", "-coder", "1", "-context", "1", "-g", "1",
            "-slices", str(_ffv1_slices(width, height)), "-slicecrc", "1",
            "-pix_fmt", "gbrp16le", "-color_range", "pc",
        ])
        if audio_source is not None:
            enc_cmd.extend(["-map", "0:v:0", "-map", "1:a:0", *af_loudnorm, "-c:a", "flac", "-compression_level", "8"])
        else:
            enc_cmd.extend(["-map", "0:v:0", "-an"])
    else:
        enc_cmd.extend([
            "-c:v", "libx264", "-preset", "medium", "-crf", str(eff_crf), "-pix_fmt", pix_fmt,
            *(["-profile:v", "high10"] if bit_depth == 10 else []),
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            "-movflags", "+faststart",
        ])
        if audio_source is not None:
            enc_cmd.extend(["-map", "0:v:0", "-map", "1:a:0", *af_loudnorm, "-c:a", "aac", "-b:a", DEFAULT_AUDIO_BITRATE])
        else:
            enc_cmd.extend(["-map", "0:v:0", "-an"])
    enc_cmd.append(str(out_path))

    dec_err_f = tempfile.SpooledTemporaryFile(max_size=STDERR_SPOOL_BYTES)
    enc_err_f = tempfile.SpooledTemporaryFile(max_size=STDERR_SPOOL_BYTES)
    need_base = not (fusion == "raw" and grain_sigma <= 0.0)

    def _fuse_one_frame(sr_b: bytes, base_b: bytes, f_idx: int) -> bytes:
        sr_arr = np.frombuffer(sr_b, dtype=np.uint8).reshape(height, width, RGB_CHANNELS)
        base_arr = np.frombuffer(base_b, dtype=np.uint8).reshape(height, width, RGB_CHANNELS)
        if fusion == "adaptive":
            out_arr = adaptive_detail_fuse(base_arr, sr_arr, grain_sigma=grain_sigma, seed=f_idx + 1)
        elif fusion == "tone-lock":
            out_arr = blend_with_tone_lock(base_arr, sr_arr, grain_sigma=grain_sigma, seed=f_idx + 1)
        else:
            out_arr = blend_with_tone_lock(sr_arr, sr_arr, alpha=1.0, grain_sigma=grain_sigma, seed=f_idx + 1)
        return np.ascontiguousarray(out_arr).tobytes()

    use_par_fuse = bool(need_base and fuse_workers > 1 and frames >= FUSE_MIN_PAR_FRAMES)
    p_dec: subprocess.Popen[bytes] | None = None
    p_enc: subprocess.Popen[bytes] | None = None
    pool: ThreadPoolExecutor | None = None
    written = 0
    try:
        p_dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=dec_err_f) if need_base else None
        p_enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=enc_err_f)
        if use_par_fuse:
            pool = ThreadPoolExecutor(max_workers=int(fuse_workers), thread_name_prefix="h3-fuse")
        assert p_enc.stdin is not None
        broken_pipe = False
        try:
            with open(sr_raw_rgb24, "rb") as f_sr:
                if pool is None:
                    for idx in range(frames):
                        if cancel_event is not None and cancel_event.is_set():
                            raise UpscaleError("fusion cancelled")
                        sr_buf = f_sr.read(frame_bytes)
                        if len(sr_buf) < frame_bytes:
                            break
                        if not need_base:
                            p_enc.stdin.write(sr_buf)
                            written += 1
                            continue
                        assert p_dec is not None and p_dec.stdout is not None
                        base_buf = p_dec.stdout.read(frame_bytes)
                        if len(base_buf) < frame_bytes:
                            break
                        p_enc.stdin.write(_fuse_one_frame(sr_buf, base_buf, idx))
                        written += 1
                else:
                    assert p_dec is not None and p_dec.stdout is not None
                    inflight: deque[Any] = deque()
                    for idx in range(frames):
                        if cancel_event is not None and cancel_event.is_set():
                            raise UpscaleError("fusion cancelled")
                        sr_buf = f_sr.read(frame_bytes)
                        if len(sr_buf) < frame_bytes:
                            break
                        base_buf = p_dec.stdout.read(frame_bytes)
                        if len(base_buf) < frame_bytes:
                            break
                        inflight.append(pool.submit(_fuse_one_frame, sr_buf, base_buf, idx))
                        while len(inflight) >= FUSE_PREFETCH_FRAMES:
                            if cancel_event is not None and cancel_event.is_set():
                                raise UpscaleError("fusion cancelled")
                            p_enc.stdin.write(inflight.popleft().result())
                            written += 1
                    while inflight:
                        if cancel_event is not None and cancel_event.is_set():
                            raise UpscaleError("fusion cancelled")
                        p_enc.stdin.write(inflight.popleft().result())
                        written += 1
        except BrokenPipeError:
            broken_pipe = True
        try:
            p_enc.stdin.close()
        except OSError:
            pass
        p_enc.stdin = None
        if broken_pipe and p_dec is not None:
            if p_dec.stdout is not None:
                try:
                    p_dec.stdout.close()
                except OSError:
                    pass
                p_dec.stdout = None
            if p_dec.poll() is None:
                p_dec.terminate()
                try:
                    p_dec.wait(timeout=SUBPROCESS_WAIT_KILL_S)
                except subprocess.TimeoutExpired:
                    p_dec.kill()
                    p_dec.wait()
        rc_enc = p_enc.wait(timeout=ENCODE_TIMEOUT_S)
        rc_dec = p_dec.wait(timeout=PROBE_TIMEOUT_S) if (p_dec is not None and not broken_pipe) else 0
        enc_err_f.seek(0)
        dec_err_f.seek(0)
        enc_err = enc_err_f.read().decode(errors="replace")
        dec_err = dec_err_f.read().decode(errors="replace")
        if broken_pipe or rc_enc != 0 or rc_dec != 0 or written == 0:
            raise UpscaleError(
                f"streaming fusion failed (broken_pipe={broken_pipe}, written={written}, enc_rc={rc_enc}, dec_rc={rc_dec}): "
                f"{(enc_err or dec_err)[-STDERR_TAIL_CHARS:]}"
            )
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        for proc in (p_enc, p_dec):
            if proc is None:
                continue
            for pipe in (proc.stdin, proc.stdout):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=SUBPROCESS_WAIT_KILL_S)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        for spf in (enc_err_f, dec_err_f):
            try:
                spf.close()
            except OSError:
                pass
    return written


def upscale_clip(
    input_path: str | Path,
    output_path: str | Path,
    *,
    backend: str = "filmic-2k",
    fusion: str | None = None,
    width: int = DEFAULT_OUT_W,
    height: int = DEFAULT_OUT_H,
    bit_depth: int = DEFAULT_BIT_DEPTH,
    crf: int | None = None,
    grain_sigma: float = DEFAULT_GRAIN_SIGMA,
    cas_strength: float = DEFAULT_CAS_STRENGTH,
    master_ffv1: bool = False,
    host: str = DEFAULT_REMOTE_HOST,
    tp: int = 1,
    cards: int = 1,
    dit_mode: str = "auto",
    weight_dtype: str = "bf16",
    oncard_gather: bool = True,
    checkpoint_id: str | None = None,
    scheduler_url: str | None = DEFAULT_SCHEDULER_URL,
    fast_host: bool = True,
    window_size: int = DEFAULT_BATCH_WINDOW_SIZE,
    max_remote_gib: float = DEFAULT_MAX_REMOTE_GIB,
    gc_intermediates: bool = True,
    qc_gate: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute or dry-run a 2K upscale & post-refinement job, preserving audio and verifying QC."""
    if backend not in UPSCALE_BACKENDS:
        raise UpscaleError(f"unknown backend {backend!r}; expected one of {sorted(UPSCALE_BACKENDS)}")
    eff_fusion = fusion or str(UPSCALE_BACKENDS[backend]["default_fusion"])
    if eff_fusion not in FUSION_MODES:
        raise UpscaleError(f"unknown fusion {eff_fusion!r}; expected one of {sorted(FUSION_MODES)}")
    if not SAFE_HOST_RE.fullmatch(host):
        raise UpscaleError(f"unsafe remote host name: {host!r}")
    if bit_depth not in VALID_BIT_DEPTHS:
        raise UpscaleError(f"bit_depth must be one of {VALID_BIT_DEPTHS}, got {bit_depth!r}")
    if isinstance(grain_sigma, bool) or not isinstance(grain_sigma, (int, float)) or not math.isfinite(grain_sigma) or not (0.0 <= float(grain_sigma) <= MAX_GRAIN_SIGMA):
        raise UpscaleError(f"grain_sigma must be finite in [0.0, {MAX_GRAIN_SIGMA}], got {grain_sigma!r}")
    if isinstance(cas_strength, bool) or not isinstance(cas_strength, (int, float)) or not math.isfinite(cas_strength) or not (0.0 <= float(cas_strength) <= MAX_CAS_STRENGTH):
        raise UpscaleError(f"cas_strength must be finite in [0.0, {MAX_CAS_STRENGTH}], got {cas_strength!r}")
    if crf is not None and (isinstance(crf, bool) or not isinstance(crf, int) or not (0 <= crf <= MAX_CRF)):
        raise UpscaleError(f"crf must be an int in [0, {MAX_CRF}], got {crf!r}")
    if tp not in SEEDVR2_VALID_TP:
        raise UpscaleError(f"tp must be one of {SEEDVR2_VALID_TP}, got {tp!r}")
    if isinstance(cards, bool) or not isinstance(cards, int) or cards not in SEEDVR2_VALID_CARDS:
        raise UpscaleError(f"cards must be one of {SEEDVR2_VALID_CARDS}, got {cards!r}")
    if dit_mode not in SEEDVR2_DIT_MODES:
        raise UpscaleError(f"dit_mode must be one of {SEEDVR2_DIT_MODES}, got {dit_mode!r}")
    if weight_dtype not in SEEDVR2_WEIGHT_DTYPES:
        raise UpscaleError(f"weight_dtype must be one of {SEEDVR2_WEIGHT_DTYPES}, got {weight_dtype!r}")
    if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 0:
        raise UpscaleError(f"window_size must be a non-negative int, got {window_size!r}")
    if isinstance(max_remote_gib, bool) or not isinstance(max_remote_gib, (int, float)) or not math.isfinite(float(max_remote_gib)) or float(max_remote_gib) < 0.0:
        raise UpscaleError(f"max_remote_gib must be a finite non-negative number, got {max_remote_gib!r}")

    ckpt_clean = validate_checkpoint_id(checkpoint_id) if checkpoint_id else None
    in_p, out_p = validate_upscale_paths(input_path, output_path, master_ffv1=master_ffv1)
    w, h = validate_dims(width, height)
    meta = probe_video_meta(in_p)

    eff_dit_mode = (
        resolve_seedvr2_dit_mode(backend, cards=cards, dit_mode=dit_mode)
        if UPSCALE_BACKENDS[backend]["kind"] == "seedvr2"
        else "local"
    )
    use_tp4_resident = eff_dit_mode == "tp4-resident"
    if UPSCALE_BACKENDS[backend]["kind"] == "seedvr2" and not use_tp4_resident and cards == 1:
        eff_dit_mode = "single"

    chunks = (
        plan_seedvr2_tp4_chunks(meta["frames"], cards)
        if use_tp4_resident
        else (
            plan_temporal_chunks(meta["frames"], cards)
            if (UPSCALE_BACKENDS[backend]["kind"] == "seedvr2" and cards > 1)
            else [(0, meta["frames"])]
        )
    )
    plan_info: dict[str, Any] = {
        "input": str(in_p),
        "output": str(out_p),
        "backend": backend,
        "fusion": eff_fusion,
        "src_width": meta["width"],
        "src_height": meta["height"],
        "width": w,
        "height": h,
        "frames": meta["frames"],
        "fps": round(float(meta["fps"]), FPS_ROUND_DIGITS),
        "has_audio": bool(meta["has_audio"]),
        "bit_depth": FFV1_BIT_DEPTH if master_ffv1 else bit_depth,
        "master_ffv1": bool(master_ffv1),
        "cards": int(cards),
        "dit_mode": eff_dit_mode,
        "weight_dtype": weight_dtype,
        "oncard_gather": bool(oncard_gather),
        "checkpoint_id": ckpt_clean,
        "scheduler_url": scheduler_url,
        "fast_host": bool(fast_host),
        "chunks": [list(c) for c in chunks],
        "dry_run": bool(dry_run),
    }

    if dry_run:
        if UPSCALE_BACKENDS[backend]["kind"] == "seedvr2":
            if use_tp4_resident:
                if len(chunks) > 1:
                    tp4_jobs = [
                        {
                            "job_id": f"c{i}", "raw_name": f"in_c{i}.rgb24", "out_name": f"out_c{i}.rgb24",
                            "src_w": meta["width"], "src_h": meta["height"],
                            "frames": e_f - s_f, "res_w": w, "res_h": h,
                        }
                        for i, (s_f, e_f) in enumerate(chunks)
                    ]
                else:
                    tp4_jobs = [{
                        "job_id": "s000", "raw_name": "input.rgb24", "out_name": "out_sr.rgb24",
                        "src_w": meta["width"], "src_h": meta["height"],
                        "frames": meta["frames"], "res_w": w, "res_h": h,
                    }]
                plan_info["remote_script_preview"] = build_seedvr2_job_remote_script(
                    remote_work=f"{REMOTE_CHECKPOINT_ROOT}/{ckpt_clean}" if ckpt_clean else "/tmp/h3_upscale_dryrun",
                    jobs=tp4_jobs, mode="tp4-resident", backend=backend, cards=max(SEEDVR2_VALID_CARDS),
                    weight_dtype=weight_dtype, oncard_gather=oncard_gather, scheduler_url=scheduler_url,
                )
            elif len(chunks) > 1:
                dp_jobs = [
                    {
                        "job_id": f"c{i}", "raw_name": f"in_c{i}.rgb24", "out_name": f"out_c{i}.rgb24",
                        "src_w": meta["width"], "src_h": meta["height"],
                        "frames": e_f - s_f, "res_w": w, "res_h": h,
                    }
                    for i, (s_f, e_f) in enumerate(chunks)
                ]
                plan_info["remote_script_preview"] = build_seedvr2_dp_remote_script(
                    remote_work="/tmp/h3_upscale_dryrun", jobs=dp_jobs,
                    backend=backend, cards=cards, fast_host=fast_host,
                )
            else:
                plan_info["remote_script_preview"] = build_seedvr2_remote_script(
                    remote_work="/tmp/h3_upscale_dryrun",
                    raw_name="input.rgb24",
                    src_w=meta["width"], src_h=meta["height"],
                    frames=meta["frames"], res_w=w, res_h=h,
                    backend=backend, tp=tp, fast_host=fast_host,
                )
        else:
            plan_info["ffmpeg_argv"] = build_filmic_2k_argv(
                in_p, out_p, width=w, height=h, has_audio=meta["has_audio"],
                bit_depth=bit_depth, crf=crf, grain_sigma=grain_sigma,
                cas_strength=cas_strength, master_ffv1=master_ffv1,
            )
        plan_info["ok"] = True
        return plan_info

    out_p.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_p.suffix or ".mp4"
    tmp_out = out_p.with_name(f".{out_p.stem}.tmp_{os.getpid()}{suffix}")
    rep_p = out_p.with_suffix(".report.json")
    if rep_p.is_symlink():
        raise UpscaleError(f"refusing symlink report path: {rep_p}")
    tmp_rep = rep_p.with_name(f".{rep_p.name}.tmp_{os.getpid()}")

    try:
        if UPSCALE_BACKENDS[backend]["kind"] == "local":
            argv = build_filmic_2k_argv(
                in_p, tmp_out, width=w, height=h, has_audio=meta["has_audio"],
                bit_depth=bit_depth, crf=crf, grain_sigma=grain_sigma,
                cas_strength=cas_strength, master_ffv1=master_ffv1,
            )
            proc = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=ENCODE_TIMEOUT_S, check=False)
            if proc.returncode != 0:
                raise UpscaleError(f"filmic-2k ffmpeg failed (rc={proc.returncode}): {proc.stderr.strip()[-STDERR_TAIL_CHARS:]}")
        else:
            remote_work = (
                f"{REMOTE_CHECKPOINT_ROOT}/{ckpt_clean}"
                if ckpt_clean
                else f"/tmp/h3_upscale_{os.getpid()}_{os.urandom(REMOTE_ID_BYTES).hex()}"
            )
            remote_ok = False
            with tempfile.TemporaryDirectory(prefix=".h3_up_", dir=str(out_p.parent)) as tdir:
                local_raw = Path(tdir) / "input.rgb24"
                local_sr = Path(tdir) / "out_sr.rgb24"
                subprocess.run(
                    ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y", "-i", str(in_p),
                     "-f", "rawvideo", "-pix_fmt", "rgb24", str(local_raw)],
                    stdin=subprocess.DEVNULL, check=True, timeout=ENCODE_TIMEOUT_S,
                )
                try:
                    subprocess.run(["ssh", "--", host, f"mkdir -p {shlex.quote(remote_work)}"], stdin=subprocess.DEVNULL, check=True, timeout=PROBE_TIMEOUT_S)
                    for helper_name in SEEDVR2_STAGE_HELPERS:
                        subprocess.run(["scp", "--", str(TOOLS_DIR / helper_name), f"{host}:{remote_work}/{helper_name}"], stdin=subprocess.DEVNULL, check=True, timeout=PROBE_TIMEOUT_S)
                    if use_tp4_resident:
                        if len(chunks) > 1:
                            src_fb = meta["width"] * meta["height"] * RGB_CHANNELS
                            tp4_jobs: list[dict[str, Any]] = []
                            local_out_chunks: list[Path] = []
                            with open(local_raw, "rb") as rf:
                                for idx, (s_f, e_f) in enumerate(chunks):
                                    in_c = Path(tdir) / f"in_c{idx}.rgb24"
                                    rf.seek(s_f * src_fb)
                                    in_c.write_bytes(rf.read((e_f - s_f) * src_fb))
                                    subprocess.run(["scp", "--", str(in_c), f"{host}:{remote_work}/in_c{idx}.rgb24"], stdin=subprocess.DEVNULL, check=True, timeout=ENCODE_TIMEOUT_S)
                                    tp4_jobs.append({
                                        "job_id": f"c{idx}", "raw_name": f"in_c{idx}.rgb24", "out_name": f"out_c{idx}.rgb24",
                                        "src_w": meta["width"], "src_h": meta["height"],
                                        "frames": e_f - s_f, "res_w": w, "res_h": h,
                                    })
                                    local_out_chunks.append(Path(tdir) / f"out_c{idx}.rgb24")
                            script = build_seedvr2_job_remote_script(
                                remote_work=remote_work, jobs=tp4_jobs, mode="tp4-resident",
                                backend=backend, cards=max(SEEDVR2_VALID_CARDS), weight_dtype=weight_dtype,
                                oncard_gather=oncard_gather, scheduler_url=scheduler_url,
                                gc_intermediates=False, max_remote_gib=0.0,
                            )
                            proc = subprocess.run(["ssh", "--", host, "bash -s"], input=script, capture_output=True, text=True, timeout=REMOTE_TIMEOUT_S, check=False)
                            if proc.returncode != 0:
                                raise UpscaleError(f"remote TP4 resident {backend} failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()[-STDERR_TAIL_CHARS:]}")
                            for idx, out_c in enumerate(local_out_chunks):
                                subprocess.run(["scp", "--", f"{host}:{remote_work}/out_c{idx}.rgb24", str(out_c)], stdin=subprocess.DEVNULL, check=True, timeout=ENCODE_TIMEOUT_S)
                            blend_temporal_chunks(local_out_chunks, chunks, w, h, local_sr)
                        else:
                            tp4_jobs = [{
                                "job_id": "s000", "raw_name": "input.rgb24", "out_name": "out_sr.rgb24",
                                "src_w": meta["width"], "src_h": meta["height"],
                                "frames": meta["frames"], "res_w": w, "res_h": h,
                            }]
                            subprocess.run(["scp", "--", str(local_raw), f"{host}:{remote_work}/input.rgb24"], stdin=subprocess.DEVNULL, check=True, timeout=ENCODE_TIMEOUT_S)
                            script = build_seedvr2_job_remote_script(
                                remote_work=remote_work, jobs=tp4_jobs, mode="tp4-resident",
                                backend=backend, cards=max(SEEDVR2_VALID_CARDS), weight_dtype=weight_dtype,
                                oncard_gather=oncard_gather, scheduler_url=scheduler_url,
                                gc_intermediates=False, max_remote_gib=0.0,
                            )
                            proc = subprocess.run(["ssh", "--", host, "bash -s"], input=script, capture_output=True, text=True, timeout=REMOTE_TIMEOUT_S, check=False)
                            if proc.returncode != 0:
                                raise UpscaleError(f"remote TP4 resident {backend} failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()[-STDERR_TAIL_CHARS:]}")
                            subprocess.run(["scp", "--", f"{host}:{remote_work}/out_sr.rgb24", str(local_sr)], stdin=subprocess.DEVNULL, check=True, timeout=ENCODE_TIMEOUT_S)
                    elif len(chunks) > 1:
                        src_fb = meta["width"] * meta["height"] * RGB_CHANNELS
                        dp_jobs: list[dict[str, Any]] = []
                        local_out_chunks: list[Path] = []
                        with open(local_raw, "rb") as rf:
                            for idx, (s_f, e_f) in enumerate(chunks):
                                in_c = Path(tdir) / f"in_c{idx}.rgb24"
                                rf.seek(s_f * src_fb)
                                in_c.write_bytes(rf.read((e_f - s_f) * src_fb))
                                subprocess.run(["scp", "--", str(in_c), f"{host}:{remote_work}/in_c{idx}.rgb24"], stdin=subprocess.DEVNULL, check=True, timeout=ENCODE_TIMEOUT_S)
                                dp_jobs.append({
                                    "job_id": f"c{idx}", "raw_name": f"in_c{idx}.rgb24", "out_name": f"out_c{idx}.rgb24",
                                    "src_w": meta["width"], "src_h": meta["height"],
                                    "frames": e_f - s_f, "res_w": w, "res_h": h,
                                })
                                local_out_chunks.append(Path(tdir) / f"out_c{idx}.rgb24")
                        script = build_seedvr2_job_remote_script(
                            remote_work=remote_work, jobs=dp_jobs, mode="dp",
                            backend=backend, cards=cards, fast_host=fast_host, scheduler_url=scheduler_url,
                            gc_intermediates=False, max_remote_gib=0.0,
                        )
                        proc = subprocess.run(["ssh", "--", host, "bash -s"], input=script, capture_output=True, text=True, timeout=REMOTE_TIMEOUT_S, check=False)
                        if proc.returncode != 0:
                            raise UpscaleError(f"remote DP {backend} failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()[-STDERR_TAIL_CHARS:]}")
                        for idx, out_c in enumerate(local_out_chunks):
                            subprocess.run(["scp", "--", f"{host}:{remote_work}/out_c{idx}.rgb24", str(out_c)], stdin=subprocess.DEVNULL, check=True, timeout=ENCODE_TIMEOUT_S)
                        blend_temporal_chunks(local_out_chunks, chunks, w, h, local_sr)
                    else:
                        single_jobs = [{
                            "job_id": "s000", "raw_name": "input.rgb24", "out_name": "out_sr.rgb24",
                            "src_w": meta["width"], "src_h": meta["height"],
                            "frames": meta["frames"], "res_w": w, "res_h": h,
                        }]
                        script = build_seedvr2_job_remote_script(
                            remote_work=remote_work, jobs=single_jobs, mode="single",
                            backend=backend, cards=1, tp=tp, fast_host=fast_host, scheduler_url=scheduler_url,
                            gc_intermediates=False, max_remote_gib=0.0,
                        )
                        subprocess.run(["scp", "--", str(local_raw), f"{host}:{remote_work}/input.rgb24"], stdin=subprocess.DEVNULL, check=True, timeout=ENCODE_TIMEOUT_S)
                        proc = subprocess.run(["ssh", "--", host, "bash -s"], input=script, capture_output=True, text=True, timeout=REMOTE_TIMEOUT_S, check=False)
                        if proc.returncode != 0:
                            raise UpscaleError(f"remote {backend} failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()[-STDERR_TAIL_CHARS:]}")
                        subprocess.run(["scp", "--", f"{host}:{remote_work}/out_sr.rgb24", str(local_sr)], stdin=subprocess.DEVNULL, check=True, timeout=ENCODE_TIMEOUT_S)
                    remote_ok = True
                finally:
                    if not ckpt_clean or remote_ok:
                        subprocess.run(["ssh", "--", host, f"rm -rf {shlex.quote(remote_work)}"], stdin=subprocess.DEVNULL, check=False, timeout=PROBE_TIMEOUT_S)
                fuse_video_files(
                    in_p, local_sr, tmp_out,
                    width=w, height=h, fps=float(meta["fps"]), frames=int(meta["frames"]),
                    audio_source=in_p if meta["has_audio"] else None,
                    fusion=eff_fusion, bit_depth=bit_depth, crf=crf,
                    grain_sigma=grain_sigma if eff_fusion != "raw" else 0.0,
                    master_ffv1=master_ffv1,
                )

        out_meta = probe_video_meta(tmp_out)
        if meta["has_audio"] and not out_meta["has_audio"]:
            raise UpscaleError("audio stream dropped during upscale (R-S8-SILENT guard)")

        fg_dict: dict[str, Any] | None = None
        ag_dict: dict[str, Any] | None = None
        qc_ok = True
        if qc_gate:
            fg_dict, ag_dict = _run_qc_gates(
                tmp_out,
                expect_audio=bool(meta["has_audio"]),
                expected_sample_rate=meta.get("audio_sample_rate"),
            )
            qc_ok = bool(fg_dict.get("passed")) and (ag_dict is None or bool(ag_dict.get("passed")))

        report = {
            **plan_info,
            "md5": _md5_file(tmp_out),
            "out_frames": out_meta["frames"],
            "has_audio": bool(out_meta["has_audio"]),
            "frame_gate": fg_dict,
            "audio_gate": ag_dict,
            "ok": bool(qc_ok),
        }
        tmp_rep.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_rep, rep_p)
        if not qc_ok:
            raise UpscaleError(f"QC gate failed on {out_p}; see {rep_p}")
        os.replace(tmp_out, out_p)
        return report
    except BaseException:
        for lf in (tmp_out, tmp_rep):
            try:
                if lf.exists():
                    lf.unlink()
            except OSError:
                pass
        raise


def _resolve_picklable_post_worker() -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Return a forkserver/spawn-picklable _post_one_batch_clip even when loaded via h3's importlib alias."""
    tools_s = str(TOOLS_DIR)
    if tools_s not in sys.path:
        sys.path.insert(0, tools_s)
    cur_pp = os.environ.get("PYTHONPATH", "")
    if tools_s not in cur_pp.split(os.pathsep):
        os.environ["PYTHONPATH"] = tools_s + (os.pathsep + cur_pp if cur_pp else "")
    if __name__ == "h3_upscale":
        return _post_one_batch_clip
    real_mod = importlib.import_module("h3_upscale")
    return real_mod._post_one_batch_clip


def _post_one_batch_clip(task: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable worker for true multi-core Main post-processing (fusion + x264 + QC)."""
    c = Path(task["clip"])
    local_sr = Path(task["local_sr"])
    dst = Path(task["dst"])
    if dst.is_symlink():
        raise UpscaleError(f"refusing symlink batch output path: {dst}")
    tmp_dst = dst.with_name(f".{dst.stem}.tmp_{os.getpid()}_{task['job_id']}{task['ext']}")
    try:
        fuse_video_files(
            c, local_sr, tmp_dst,
            width=int(task["width"]), height=int(task["height"]),
            fps=float(task["fps"]), frames=int(task["frames"]),
            audio_source=c if task["has_audio"] else None,
            fusion=str(task["fusion"]), bit_depth=int(task["bit_depth"]), crf=task["crf"],
            grain_sigma=float(task["grain_sigma"]),
            master_ffv1=bool(task["master_ffv1"]),
        )
        fg_dict, ag_dict = (
            _run_qc_gates(tmp_dst, expect_audio=bool(task["has_audio"]), expected_sample_rate=task["audio_sample_rate"])
            if task["qc_gate"]
            else (None, None)
        )
        ok_c = (fg_dict is None or bool(fg_dict.get("passed"))) and (ag_dict is None or bool(ag_dict.get("passed")))
        if not ok_c:
            raise UpscaleError(f"batch QC failed on {c.name}")
        os.replace(tmp_dst, dst)
    except BaseException:
        tmp_dst.unlink(missing_ok=True)
        raise
    finally:
        local_sr.unlink(missing_ok=True)
    return {"input": str(c), "output": str(dst), "ok": True, "md5": _md5_file(dst)}


def upscale_batch(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    backend: str = "seedvr2-7b",
    fusion: str | None = None,
    width: int = DEFAULT_OUT_W,
    height: int = DEFAULT_OUT_H,
    bit_depth: int = DEFAULT_BIT_DEPTH,
    crf: int | None = None,
    grain_sigma: float = DEFAULT_GRAIN_SIGMA,
    cas_strength: float = DEFAULT_CAS_STRENGTH,
    master_ffv1: bool = False,
    host: str = DEFAULT_REMOTE_HOST,
    cards: int = 4,
    dit_mode: str = "auto",
    weight_dtype: str = "bf16",
    oncard_gather: bool = True,
    checkpoint_id: str | None = None,
    scheduler_url: str | None = DEFAULT_SCHEDULER_URL,
    fast_host: bool = True,
    window_size: int = DEFAULT_BATCH_WINDOW_SIZE,
    max_remote_gib: float = DEFAULT_MAX_REMOTE_GIB,
    gc_intermediates: bool = True,
    qc_gate: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Upscale a directory of MP4 clips concurrently across 1..4 cards in ONE lock/restore window."""
    if backend not in UPSCALE_BACKENDS:
        raise UpscaleError(f"unknown backend {backend!r}; expected one of {sorted(UPSCALE_BACKENDS)}")
    eff_fusion = fusion or str(UPSCALE_BACKENDS[backend]["default_fusion"])
    if eff_fusion not in FUSION_MODES:
        raise UpscaleError(f"unknown fusion {eff_fusion!r}; expected one of {sorted(FUSION_MODES)}")
    if not SAFE_HOST_RE.fullmatch(host):
        raise UpscaleError(f"unsafe remote host name: {host!r}")
    if isinstance(cards, bool) or not isinstance(cards, int) or cards not in SEEDVR2_VALID_CARDS:
        raise UpscaleError(f"cards must be one of {SEEDVR2_VALID_CARDS}, got {cards!r}")
    if weight_dtype not in SEEDVR2_WEIGHT_DTYPES:
        raise UpscaleError(f"weight_dtype must be one of {SEEDVR2_WEIGHT_DTYPES}, got {weight_dtype!r}")
    if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 0:
        raise UpscaleError(f"window_size must be a non-negative int, got {window_size!r}")
    if isinstance(max_remote_gib, bool) or not isinstance(max_remote_gib, (int, float)) or not math.isfinite(float(max_remote_gib)) or float(max_remote_gib) < 0.0:
        raise UpscaleError(f"max_remote_gib must be a finite non-negative number, got {max_remote_gib!r}")
    eff_dit_mode = (
        resolve_seedvr2_dit_mode(backend, cards=cards, dit_mode=dit_mode)
        if UPSCALE_BACKENDS[backend]["kind"] == "seedvr2"
        else "local"
    )
    use_tp4_resident = eff_dit_mode == "tp4-resident"
    ckpt_clean = validate_checkpoint_id(checkpoint_id) if checkpoint_id else None
    if bit_depth not in VALID_BIT_DEPTHS:
        raise UpscaleError(f"bit_depth must be one of {VALID_BIT_DEPTHS}, got {bit_depth!r}")
    if isinstance(grain_sigma, bool) or not isinstance(grain_sigma, (int, float)) or not math.isfinite(grain_sigma) or not (0.0 <= float(grain_sigma) <= MAX_GRAIN_SIGMA):
        raise UpscaleError(f"grain_sigma must be finite in [0.0, {MAX_GRAIN_SIGMA}], got {grain_sigma!r}")
    if isinstance(cas_strength, bool) or not isinstance(cas_strength, (int, float)) or not math.isfinite(cas_strength) or not (0.0 <= float(cas_strength) <= MAX_CAS_STRENGTH):
        raise UpscaleError(f"cas_strength must be finite in [0.0, {MAX_CAS_STRENGTH}], got {cas_strength!r}")
    if crf is not None and (isinstance(crf, bool) or not isinstance(crf, int) or not (0 <= crf <= MAX_CRF)):
        raise UpscaleError(f"crf must be an int in [0, {MAX_CRF}], got {crf!r}")
    w, h = validate_dims(width, height)

    in_raw = Path(_reject_bad_path_chars(input_dir, "input_dir"))
    if in_raw.is_symlink() or not in_raw.is_dir():
        raise UpscaleError(f"input_dir must be a regular directory: {in_raw}")
    in_d = in_raw.resolve()
    out_raw = Path(_reject_bad_path_chars(output_dir, "output_dir"))
    if out_raw.is_symlink() or (out_raw.parent.exists() and out_raw.parent.is_symlink()):
        raise UpscaleError(f"refusing symlink output_dir: {out_raw}")
    out_d = out_raw.resolve()

    clips = sorted(
        p for p in in_d.glob("*.mp4")
        if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(in_d)
    )
    if not clips:
        raise UpscaleError(f"no regular .mp4 clips found in {in_d}")

    metas = [probe_video_meta(c) for c in clips]
    ext = ".mkv" if master_ffv1 else ".mp4"
    eff_win = compute_effective_window_size(
        max(int(m["frames"]) for m in metas),
        max(int(m["width"]) for m in metas),
        max(int(m["height"]) for m in metas),
        w,
        h,
        cards=max(SEEDVR2_VALID_CARDS) if use_tp4_resident else cards,
        window_size=window_size,
        max_remote_gib=max_remote_gib,
    )
    dp_jobs = [
        {
            "job_id": f"s{i:03d}", "raw_name": f"in_s{i:03d}.rgb24", "mp4_name": f"in_s{i:03d}.mp4",
            "out_name": f"out_s{i:03d}.rgb24",
            "src_w": m["width"], "src_h": m["height"], "frames": m["frames"], "res_w": w, "res_h": h,
        }
        for i, m in enumerate(metas)
    ]
    if dry_run:
        rep: dict[str, Any] = {
            "ok": True, "dry_run": True, "backend": backend, "fusion": eff_fusion,
            "cards": cards, "dit_mode": eff_dit_mode, "weight_dtype": weight_dtype,
            "checkpoint_id": ckpt_clean, "scheduler_url": scheduler_url,
            "fast_host": bool(fast_host), "window_size": eff_win,
            "max_remote_gib": float(max_remote_gib), "gc_intermediates": bool(gc_intermediates),
            "count": len(clips),
            "clips": [str(c) for c in clips], "output_dir": str(out_d),
        }
        if UPSCALE_BACKENDS[backend]["kind"] == "seedvr2":
            rw_preview = f"{REMOTE_CHECKPOINT_ROOT}/{ckpt_clean}" if ckpt_clean else "/tmp/h3_batch_dryrun"
            if use_tp4_resident:
                rep["remote_script_preview"] = build_seedvr2_job_remote_script(
                    remote_work=rw_preview, jobs=dp_jobs, mode="tp4-resident", backend=backend,
                    cards=max(SEEDVR2_VALID_CARDS), weight_dtype=weight_dtype,
                    oncard_gather=oncard_gather, gc_intermediates=gc_intermediates,
                    window_size=eff_win, max_remote_gib=max_remote_gib, scheduler_url=scheduler_url,
                )
            else:
                rep["remote_script_preview"] = build_seedvr2_job_remote_script(
                    remote_work=rw_preview, jobs=dp_jobs, mode="dp", backend=backend,
                    cards=cards, fast_host=fast_host, gc_intermediates=gc_intermediates,
                    window_size=eff_win, max_remote_gib=max_remote_gib, scheduler_url=scheduler_url,
                )
        return rep

    out_d.mkdir(parents=True, exist_ok=True)
    if UPSCALE_BACKENDS[backend]["kind"] != "seedvr2":
        results = [
            upscale_clip(
                c, out_d / f"{c.stem}_{backend}{ext}", backend=backend, fusion=eff_fusion,
                width=w, height=h, bit_depth=bit_depth, crf=crf, grain_sigma=grain_sigma,
                cas_strength=cas_strength, master_ffv1=master_ffv1, qc_gate=qc_gate,
            )
            for c in clips
        ]
        return {"ok": all(r["ok"] for r in results), "backend": backend, "count": len(results), "results": results}

    remote_work = (
        f"{REMOTE_CHECKPOINT_ROOT}/{ckpt_clean}"
        if ckpt_clean
        else f"/tmp/h3_batch_{os.getpid()}_{os.urandom(REMOTE_ID_BYTES).hex()}"
    )
    script = (
        build_seedvr2_job_remote_script(
            remote_work=remote_work, jobs=dp_jobs, mode="tp4-resident", backend=backend,
            cards=max(SEEDVR2_VALID_CARDS), weight_dtype=weight_dtype,
            oncard_gather=oncard_gather, gc_intermediates=gc_intermediates,
            window_size=eff_win, max_remote_gib=max_remote_gib, scheduler_url=scheduler_url,
        )
        if use_tp4_resident
        else build_seedvr2_job_remote_script(
            remote_work=remote_work, jobs=dp_jobs, mode="dp", backend=backend,
            cards=cards, fast_host=fast_host, gc_intermediates=gc_intermediates,
            window_size=eff_win, max_remote_gib=max_remote_gib, scheduler_url=scheduler_url,
        )
    )
    results = []
    remote_ok = False
    t_batch0 = time.perf_counter()
    timings: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix=".h3_batch_", dir=str(out_d)) as tdir:
        try:
            t_up0 = time.perf_counter()
            subprocess.run(["ssh", "--", host, f"mkdir -p {shlex.quote(remote_work)}"], stdin=subprocess.DEVNULL, check=True, timeout=PROBE_TIMEOUT_S)
            for helper_name in SEEDVR2_STAGE_HELPERS:
                subprocess.run(["scp", "--", str(TOOLS_DIR / helper_name), f"{host}:{remote_work}/{helper_name}"], stdin=subprocess.DEVNULL, check=True, timeout=PROBE_TIMEOUT_S)
            # Upload tiny compressed .mp4 clips in parallel (~35x smaller than .rgb24); host EPYC decodes in Phase 0
            def _upload_mp4(pair: tuple[Path, dict[str, Any]]) -> None:
                c_p, jb_p = pair
                subprocess.run(
                    ["scp", "--", str(c_p), f"{host}:{remote_work}/{jb_p['mp4_name']}"],
                    stdin=subprocess.DEVNULL, check=True, timeout=ENCODE_TIMEOUT_S,
                )

            with ThreadPoolExecutor(max_workers=min(SEEDVR2_UPLOAD_WORKERS, len(clips))) as up_pool:
                list(up_pool.map(_upload_mp4, zip(clips, dp_jobs)))
            timings["upload_s"] = round(time.perf_counter() - t_up0, 2)
            t_rem0 = time.perf_counter()
            proc = subprocess.Popen(
                ["ssh", "--", host, "bash -s"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            out_thr: threading.Thread | None = None
            err_thr: threading.Thread | None = None
            pull_thr: threading.Thread | None = None
            gc_q: queue.Queue[tuple[str, str] | None] = queue.Queue()
            gc_stop_evt = threading.Event()
            gc_thr: threading.Thread | None = None
            try:
                stdout_lines: list[str] = []
                stderr_lines: list[str] = []
                ready_evt = threading.Event()
                abort_evt = threading.Event()
                outputs_ready = [False]
                job_index_by_id = {jb["job_id"]: idx for idx, jb in enumerate(dp_jobs)}
                clip_q: queue.Queue[int | None] = queue.Queue()
                enqueued_ids: set[str] = set()
                enq_lock = threading.Lock()
                streamed_count = [0]
                resumed_results: dict[int, dict[str, Any]] = {}
                ckpt_sidecars: list[Path] = []
                if ckpt_clean is not None:
                    for idx_r, (c_r, jb_r) in enumerate(zip(clips, dp_jobs)):
                        dst_r = out_d / f"{c_r.stem}_{backend}_2k{ext}"
                        side_r = out_d / f".ckpt_{ckpt_clean}_{jb_r['job_id']}.json"
                        ckpt_sidecars.append(side_r)
                        if (
                            not side_r.is_symlink()
                            and side_r.is_file()
                            and not dst_r.is_symlink()
                            and dst_r.is_file()
                            and dst_r.stat().st_size > 0
                        ):
                            try:
                                cached_rep = json.loads(side_r.read_text(encoding="utf-8"))
                                if isinstance(cached_rep, dict) and cached_rep.get("ok"):
                                    resumed_results[idx_r] = cached_rep
                                    enqueued_ids.add(jb_r["job_id"])
                            except (OSError, ValueError):
                                pass

                def _enqueue_job_id(jid_str: str) -> None:
                    if abort_evt.is_set():
                        return
                    idx_j = job_index_by_id.get(jid_str)
                    if idx_j is None:
                        return
                    with enq_lock:
                        if jid_str in enqueued_ids:
                            return
                        enqueued_ids.add(jid_str)
                    clip_q.put(idx_j)

                def _drain_stdout() -> None:
                    try:
                        assert proc.stdout is not None
                        for ln in proc.stdout:
                            stdout_lines.append(ln)
                            s_ln = ln.strip()
                            if s_ln.startswith(CLIP_READY_PREFIX + " "):
                                parts = s_ln.split()
                                if len(parts) >= 2 and parts[1] in job_index_by_id:
                                    streamed_count[0] += 1
                                    _enqueue_job_id(parts[1])
                            elif s_ln == OUTPUTS_READY_MARKER:
                                outputs_ready[0] = True
                                for jb_rem in dp_jobs:
                                    _enqueue_job_id(jb_rem["job_id"])
                                ready_evt.set()
                    finally:
                        ready_evt.set()

                def _drain_stderr() -> None:
                    assert proc.stderr is not None
                    for ln in proc.stderr:
                        stderr_lines.append(ln)

                out_thr = threading.Thread(target=_drain_stdout, daemon=True)
                err_thr = threading.Thread(target=_drain_stderr, daemon=True)
                out_thr.start()
                err_thr.start()

                def _gc_worker() -> None:
                    while True:
                        item = gc_q.get()
                        if item is None:
                            return
                        if gc_stop_evt.is_set():
                            continue
                        jid_gc, out_name_gc = item
                        q_rm = shlex.quote(f"{remote_work}/{out_name_gc}")
                        q_mk = shlex.quote(f"{remote_work}/ckpt_pulled_{jid_gc}.done")
                        try:
                            subprocess.run(
                                ["ssh", "--", host, f"touch {q_mk} && rm -f {q_rm}"],
                                stdin=subprocess.DEVNULL, check=False, timeout=PROBE_TIMEOUT_S,
                            )
                        except (OSError, subprocess.SubprocessError):
                            pass

                if gc_intermediates:
                    gc_thr = threading.Thread(target=_gc_worker, name="h3-remote-gc", daemon=True)
                    gc_thr.start()

                # Streaming per-clip bounded offload + 32-core Main post-proc: overlaps decode & restore and bounds host NVMe + Main RAM!
                eff_grain = grain_sigma if eff_fusion != "raw" else 0.0
                n_post = min(MAIN_POST_WORKERS, len(clips))
                inflight_sem = threading.BoundedSemaphore(MAX_STREAM_INFLIGHT)
                futs_by_idx: dict[int, Any] = {}
                pull_err: list[BaseException] = []
                t_post_first = [0.0]

                post_worker_fn = _resolve_picklable_post_worker()
                with ProcessPoolExecutor(max_workers=n_post) as post_pool:
                    def _on_post_done(fut_done: Any, dst_p: Path, jb_done: dict[str, Any]) -> None:
                        try:
                            if fut_done.cancelled() or fut_done.exception() is not None:
                                return
                            res_done = fut_done.result()
                            if not (not dst_p.is_symlink() and dst_p.is_file() and dst_p.stat().st_size > 0):
                                return
                            if ckpt_clean is not None:
                                side_p = out_d / f".ckpt_{ckpt_clean}_{jb_done['job_id']}.json"
                                if not side_p.is_symlink():
                                    tmp_s = side_p.with_name(f".{side_p.name}.tmp_{os.getpid()}")
                                    try:
                                        tmp_s.write_text(json.dumps(res_done) + "\n", encoding="utf-8")
                                        os.replace(tmp_s, side_p)
                                    except OSError:
                                        tmp_s.unlink(missing_ok=True)
                            if gc_intermediates:
                                # Enqueue remote GC off ProcessPoolExecutor's done-callback manager thread!
                                gc_q.put((jb_done["job_id"], jb_done["out_name"]))
                        finally:
                            inflight_sem.release()

                    def _pull_worker() -> None:
                        try:
                            while True:
                                idx_j = clip_q.get()
                                if idx_j is None or abort_evt.is_set():
                                    return
                                if t_post_first[0] == 0.0:
                                    t_post_first[0] = time.perf_counter()
                                c_j, m_j, jb_j = clips[idx_j], metas[idx_j], dp_jobs[idx_j]
                                local_sr = Path(tdir) / jb_j["out_name"]
                                inflight_sem.acquire()
                                submitted = False
                                try:
                                    if abort_evt.is_set():
                                        return
                                    subprocess.run(
                                        ["scp", "--", f"{host}:{remote_work}/{jb_j['out_name']}", str(local_sr)],
                                        stdin=subprocess.DEVNULL, check=True, timeout=ENCODE_TIMEOUT_S,
                                    )
                                    exp_b = int(m_j["frames"]) * w * h * RGB_CHANNELS
                                    if not local_sr.is_file() or local_sr.stat().st_size != exp_b:
                                        raise UpscaleError(f"pulled raw SR truncated on {jb_j['job_id']}: {local_sr}")
                                    if abort_evt.is_set():
                                        return
                                    dst = out_d / f"{c_j.stem}_{backend}_2k{ext}"
                                    fut = post_pool.submit(post_worker_fn, {
                                        "clip": str(c_j),
                                        "local_sr": str(local_sr),
                                        "dst": str(dst),
                                        "ext": ext,
                                        "job_id": jb_j["job_id"],
                                        "width": w,
                                        "height": h,
                                        "fps": float(m_j["fps"]),
                                        "frames": int(m_j["frames"]),
                                        "has_audio": bool(m_j["has_audio"]),
                                        "audio_sample_rate": m_j.get("audio_sample_rate"),
                                        "fusion": eff_fusion,
                                        "bit_depth": bit_depth,
                                        "crf": crf,
                                        "grain_sigma": eff_grain,
                                        "master_ffv1": master_ffv1,
                                        "qc_gate": qc_gate,
                                    })
                                    fut.add_done_callback(lambda f_d, _dst=dst, _jb=jb_j: _on_post_done(f_d, _dst, _jb))
                                    futs_by_idx[idx_j] = fut
                                    submitted = True
                                finally:
                                    if not submitted:
                                        local_sr.unlink(missing_ok=True)
                                        inflight_sem.release()
                        except BaseException as exc_p:
                            pull_err.append(exc_p)
                            abort_evt.set()
                            ready_evt.set()
                            try:
                                if proc.poll() is None:
                                    proc.terminate()
                            except Exception:
                                pass

                    pull_thr = threading.Thread(target=_pull_worker, daemon=True)
                    pull_thr.start()
                    try:
                        assert proc.stdin is not None
                        proc.stdin.write(script)
                        proc.stdin.close()
                        if not ready_evt.wait(timeout=REMOTE_TIMEOUT_S):
                            abort_evt.set()
                            proc.kill()
                            raise UpscaleError(f"remote SeedVR2 batch {backend} timed out after {REMOTE_TIMEOUT_S}s")
                        if pull_err:
                            abort_evt.set()
                            if proc.poll() is None:
                                proc.terminate()
                                try:
                                    proc.wait(timeout=SUBPROCESS_WAIT_KILL_S)
                                except subprocess.TimeoutExpired:
                                    proc.kill()
                            clip_q.put(None)
                            pull_thr.join(timeout=READER_JOIN_TIMEOUT_S)
                            raise pull_err[0]

                        rc_rem = proc.wait(timeout=REMOTE_TIMEOUT_S)
                        out_thr.join(timeout=READER_JOIN_TIMEOUT_S)
                        err_thr.join(timeout=READER_JOIN_TIMEOUT_S)
                        timings["remote_s"] = round(time.perf_counter() - t_rem0, 2)
                        if rc_rem != 0:
                            abort_evt.set()
                            clip_q.put(None)
                            pull_thr.join(timeout=READER_JOIN_TIMEOUT_S)
                            if pull_err:
                                raise pull_err[0]
                            raw_err = ("".join(stderr_lines) or "".join(stdout_lines)).strip()
                            key_lines = [ln for ln in raw_err.splitlines() if any(k in ln for k in ("TT_FATAL", "FAIL:", "Error:", "Exception", "Traceback"))]
                            summary = "\n".join(key_lines[-STDERR_KEY_LINES:]) + "\n---\n" + raw_err[-STDERR_TAIL_CHARS:] if key_lines else raw_err[-STDERR_TAIL_CHARS:]
                            raise UpscaleError(f"remote SeedVR2 batch {backend} failed (rc={rc_rem}): {summary}")

                        for jb_rem in dp_jobs:
                            _enqueue_job_id(jb_rem["job_id"])
                        clip_q.put(None)
                        pull_thr.join()
                        if pull_err:
                            raise pull_err[0]
                        results = [
                            resumed_results[i] if i in resumed_results else futs_by_idx[i].result()
                            for i in range(len(clips))
                        ]
                        for side_p in ckpt_sidecars:
                            if not side_p.is_symlink():
                                side_p.unlink(missing_ok=True)
                        t_post_end = time.perf_counter()
                        timings["main_post_s"] = round(t_post_end - t_post_first[0], 2) if t_post_first[0] > 0.0 else 0.0
                        timings["post_overlapped_restore"] = bool(outputs_ready[0] or streamed_count[0] > 0)
                        timings["streamed_clips"] = int(streamed_count[0])
                        timings["window_size"] = int(eff_win)

                        for ln in reversed(stdout_lines):
                            ln_s = ln.strip()
                            if ln_s.startswith("{") and ln_s.endswith("}"):
                                try:
                                    rem_obj = json.loads(ln_s)
                                    if isinstance(rem_obj, dict) and isinstance(rem_obj.get("phase_timings"), dict):
                                        timings["remote_phases"] = rem_obj["phase_timings"]
                                        break
                                except ValueError:
                                    pass
                    except BaseException:
                        gc_stop_evt.set()
                        raise
                    finally:
                        abort_evt.set()
                        clip_q.put(None)
                        if proc.poll() is None:
                            proc.terminate()
                            try:
                                proc.wait(timeout=SUBPROCESS_WAIT_KILL_S)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                                proc.wait()
                        out_thr.join(timeout=READER_JOIN_TIMEOUT_S)
                        err_thr.join(timeout=READER_JOIN_TIMEOUT_S)
                        pull_thr.join(timeout=READER_JOIN_TIMEOUT_S)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=SUBPROCESS_WAIT_KILL_S)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                for thr_j in (out_thr, err_thr, pull_thr):
                    if thr_j is not None and thr_j.is_alive():
                        thr_j.join(timeout=READER_JOIN_TIMEOUT_S)
                if gc_thr is not None:
                    gc_q.put(None)
                    gc_thr.join(timeout=REMOTE_GC_JOIN_TIMEOUT_S)
                for pipe_p in (proc.stdin, proc.stdout, proc.stderr):
                    if pipe_p is not None:
                        try:
                            pipe_p.close()
                        except OSError:
                            pass
            timings["total_s"] = round(time.perf_counter() - t_batch0, 2)
            remote_ok = True
        finally:
            if not ckpt_clean or remote_ok:
                subprocess.run(["ssh", "--", host, f"rm -rf {shlex.quote(remote_work)}"], stdin=subprocess.DEVNULL, check=False, timeout=PROBE_TIMEOUT_S)
    return {"ok": True, "backend": backend, "cards": cards, "dit_mode": eff_dit_mode, "count": len(results), "timings": timings, "results": results}


def _default_usdu_http_post(url: str, payload: dict[str, Any], timeout_s: int) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise UpscaleError(f"unsafe TT-USDU endpoint URL: {url!r}")
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            raw = resp.read(USDU_MAX_HTTP_RESP_BYTES + 1)
    except urllib.error.HTTPError as exc:
        try:
            err_txt = exc.read(STDERR_TAIL_CHARS).decode("utf-8", errors="replace")
        finally:
            exc.close()
        raise UpscaleError(f"TT-USDU HTTP {exc.code} from {url}: {err_txt}") from exc
    except Exception as exc:
        raise UpscaleError(f"TT-USDU request failed on {url}: {exc}") from exc
    if len(raw) > USDU_MAX_HTTP_RESP_BYTES:
        raise UpscaleError(f"TT-USDU response from {url} exceeded {USDU_MAX_HTTP_RESP_BYTES} bytes")
    try:
        data = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise UpscaleError(f"invalid JSON from {url}: {exc}") from exc
    if not isinstance(data, dict):
        raise UpscaleError(f"unexpected TT-USDU response payload from {url}")
    return data


def upscale_still_usdu(
    input_path: str | Path,
    output_path: str | Path,
    *,
    width: int = DEFAULT_OUT_W,
    height: int = DEFAULT_OUT_H,
    denoise: float = USDU_DEFAULT_DENOISE,
    tile_size: int = USDU_DEFAULT_TILE_SIZE,
    tile_padding: int = USDU_DEFAULT_TILE_PADDING,
    prompt: str = USDU_DEFAULT_PROMPT,
    steps: int = USDU_DEFAULT_STEPS,
    seed: int = USDU_DEFAULT_SEED,
    seam_fix: bool = False,
    host: str = DEFAULT_REMOTE_HOST,
    image_port: int = USDU_DEFAULT_PORT,
    timeout_s: int = USDU_HTTP_TIMEOUT_S,
    dry_run: bool = False,
    http_post_fn: Callable[[str, dict[str, Any], int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Upscale a PNG/JPG/WebP still via host :8199 Rectified-Flow tiled Ultimate SD Upscale (zero CUDA)."""
    from PIL import Image
    import tt_minimax_h3.nodes as usdu_nodes

    if not SAFE_HOST_RE.fullmatch(host) or "@" in host:
        raise UpscaleError(f"unsafe TT-USDU host name: {host!r}")
    if isinstance(image_port, bool) or not isinstance(image_port, int) or not (USDU_MIN_PORT <= image_port <= USDU_MAX_PORT):
        raise UpscaleError(f"image_port must be in [{USDU_MIN_PORT}..{USDU_MAX_PORT}], got {image_port!r}")
    if isinstance(denoise, bool) or not isinstance(denoise, (int, float)) or not math.isfinite(float(denoise)) or not (USDU_MIN_DENOISE <= float(denoise) <= USDU_MAX_DENOISE):
        raise UpscaleError(f"denoise must be finite in [{USDU_MIN_DENOISE}..{USDU_MAX_DENOISE}], got {denoise!r}")
    if isinstance(steps, bool) or not isinstance(steps, int) or not (USDU_MIN_STEPS <= steps <= USDU_MAX_STEPS):
        raise UpscaleError(f"steps must be in [{USDU_MIN_STEPS}..{USDU_MAX_STEPS}], got {steps!r}")
    if isinstance(width, bool) or isinstance(height, bool) or not isinstance(width, int) or not isinstance(height, int):
        raise UpscaleError(f"TT-USDU size must be integers, got {width!r}x{height!r}")
    if width < USDU_CANVAS_ALIGN or height < USDU_CANVAS_ALIGN or width > USDU_MAX_DIM_PX or height > USDU_MAX_DIM_PX or (width % USDU_CANVAS_ALIGN) != 0 or (height % USDU_CANVAS_ALIGN) != 0:
        raise UpscaleError(f"TT-USDU output size must be multiples of {USDU_CANVAS_ALIGN} in [{USDU_CANVAS_ALIGN}..{USDU_MAX_DIM_PX}], got {width}x{height}")
    clean_prompt = str(prompt or "").strip()
    if not clean_prompt:
        raise UpscaleError("TT-USDU requires a non-empty --prompt")

    in_p, out_p = validate_upscale_paths(input_path, output_path, master_ffv1=False)
    try:
        tiles = usdu_nodes.plan_usdu_tiles(width, height, tile_size=tile_size, tile_padding=tile_padding, seam_fix=seam_fix)
    except ValueError as exc:
        raise UpscaleError(str(exc)) from exc

    endpoint = f"http://{host}:{image_port}/v1/images/edits"
    plan_info: dict[str, Any] = {
        "input": str(in_p),
        "output": str(out_p),
        "backend": "tt-usdu",
        "width": width,
        "height": height,
        "denoise": float(denoise),
        "tile_size": int(tile_size),
        "tile_padding": int(tile_padding),
        "steps": int(steps),
        "seed": int(seed),
        "seam_fix": bool(seam_fix),
        "tiles": len(tiles),
        "endpoint": endpoint,
        "dry_run": bool(dry_run),
    }
    if dry_run:
        plan_info["ok"] = True
        return plan_info

    t0 = time.monotonic()
    post_fn = http_post_fn if http_post_fn is not None else _default_usdu_http_post
    with Image.open(in_p) as src_im:
        src_w, src_h = src_im.size
        if src_w <= 0 or src_h <= 0 or (src_w * src_h) > USDU_MAX_INPUT_PIXELS:
            raise UpscaleError(f"input image {src_w}x{src_h} exceeds max {USDU_MAX_INPUT_PIXELS} pixels")
        src_rgb = src_im.convert("RGB")
        base_rgb = np.asarray(src_rgb.resize((width, height), Image.Resampling.LANCZOS), dtype=np.uint8)

    usdu_tag = f"usdu_{os.urandom(USDU_TAG_RAND_BYTES).hex()}"

    def _post_tile(spec: dict[str, Any], canvas_rgb: np.ndarray, tile_den: float, tile_seed: int) -> np.ndarray:
        x, y, tw, th = int(spec["x"]), int(spec["y"]), int(spec["w"]), int(spec["h"])
        crop = canvas_rgb[y : y + th, x : x + tw]
        buf = io.BytesIO()
        Image.fromarray(crop, mode="RGB").save(buf, format="PNG")
        payload = {
            "prompt": clean_prompt,
            "model": "tt_usdu_stills",
            "batch_id": usdu_tag,
            "atomic_group": usdu_tag,
            "init_image_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
            "denoise": float(tile_den),
            "size": f"{tw}x{th}",
            "min_generation_area": int(tw * th),
            "num_inference_steps": int(steps),
            "seed": int(tile_seed) % USDU_SEED_MODULUS,
        }
        resp = post_fn(endpoint, payload, int(timeout_s))
        data = resp.get("data") or []
        if not data or "b64_json" not in data[0]:
            raise UpscaleError(f"TT-USDU tile response missing data[0].b64_json: {resp}")
        try:
            return usdu_nodes._decode_usdu_tile_b64(str(data[0]["b64_json"]), tw, th)
        except ValueError as exc:
            raise UpscaleError(str(exc)) from exc

    grid_specs = [t for t in tiles if t["pass"] == "grid"]
    seam_specs = [t for t in tiles if t["pass"] == "seam"]
    grid_pairs = [(sp, _post_tile(sp, base_rgb, float(denoise), int(seed) + idx)) for idx, sp in enumerate(grid_specs)]
    merged = usdu_nodes.blend_usdu_tiles(width, height, grid_pairs, feather_px=tile_padding)
    if seam_specs:
        seam_den = max(USDU_MIN_DENOISE, round(float(denoise) * USDU_SEAM_DENOISE_RATIO, USDU_ROUND_DIGITS))
        seam_pairs = [
            (sp, _post_tile(sp, merged, seam_den, int(seed) + len(grid_specs) + idx))
            for idx, sp in enumerate(seam_specs)
        ]
        merged = usdu_nodes._composite_seam_tiles(merged, seam_pairs, feather_px=tile_padding)

    out_p.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_p.suffix or ".png"
    tmp_out = out_p.with_name(f".{out_p.stem}.tmp_{os.getpid()}{suffix}")
    try:
        Image.fromarray(merged, mode="RGB").save(tmp_out)
        os.replace(tmp_out, out_p)
    except BaseException:
        tmp_out.unlink(missing_ok=True)
        raise

    return {
        **plan_info,
        "src_width": src_w,
        "src_height": src_h,
        "md5": _md5_file(out_p),
        "elapsed_s": round(time.monotonic() - t0, USDU_ROUND_DIGITS),
        "ok": True,
    }


def _build_vusdu_remote_submit_py(gateway_url: str, timeout_s: int) -> str:
    max_resp = int(VUSDU_MAX_RESP_BYTES)
    return (
        "import json, re, sys, time, urllib.error, urllib.request\n"
        f"base = {gateway_url!r}.rstrip('/')\n"
        "def _open_read(req_or_url, timeout, limit=None):\n"
        "    try:\n"
        "        with urllib.request.urlopen(req_or_url, timeout=timeout) as r:\n"
        "            return r.read() if limit is None else r.read(limit)\n"
        "    except urllib.error.HTTPError as exc:\n"
        "        try:\n"
        "            raise\n"
        "        finally:\n"
        "            exc.close()\n"
        "req_bytes = sys.stdin.buffer.read()\n"
        "req = urllib.request.Request(base + '/jobs', data=req_bytes, headers={'Content-Type': 'application/json'}, method='POST')\n"
        "job = json.loads(_open_read(req, 60, 65536).decode('utf-8'))\n"
        "jid = str(job.get('job_id', ''))\n"
        "if not re.fullmatch(r'[0-9a-f]{12}', jid):\n"
        "    raise SystemExit(f'invalid job_id from gateway: {jid!r}')\n"
        f"deadline = time.monotonic() + {int(timeout_s)}\n"
        "while True:\n"
        "    if time.monotonic() > deadline:\n"
        "        try:\n"
        "            creq = urllib.request.Request(base + '/jobs/' + jid + '/cancel', data=b'{}', headers={'Content-Type': 'application/json'}, method='POST')\n"
        "            with urllib.request.urlopen(creq, timeout=10) as _cr:\n"
        "                pass\n"
        "        except urllib.error.HTTPError as exc:\n"
        "            try:\n"
        "                pass\n"
        "            finally:\n"
        "                exc.close()\n"
        "        except Exception:\n"
        "            pass\n"
        "        raise SystemExit(f'video_usdu job {jid} timed out')\n"
        "    st = json.loads(_open_read(base + '/jobs/' + jid, 30, 65536).decode('utf-8'))\n"
        "    state = st.get('status') or st.get('state')\n"
        "    if state == 'done':\n"
        "        break\n"
        "    if state in ('failed', 'cancelled', 'error'):\n"
        "        raise SystemExit(f'video_usdu job {jid} {state}: {st.get(\"error\")}')\n"
        "    time.sleep(0.5)\n"
        f"out_bytes = _open_read(base + '/jobs/' + jid + '/result', 120, {max_resp} + 1)\n"
        f"if len(out_bytes) > {max_resp}:\n"
        f"    raise SystemExit(f'video_usdu result exceeded {max_resp} B limit')\n"
        "sys.stdout.buffer.write(out_bytes)\n"
    )


def build_stream_copy_remux_argv(
    video_src: Path,
    audio_src: Path | None,
    out_path: Path,
    *,
    audio_codec: str | None = None,
) -> list[str]:
    """Build zero-reencode ffmpeg remux argv copying host CRF-14 video + compatible original audio."""
    argv = [
        "ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y",
        "-i", str(video_src),
    ]
    if audio_src is not None:
        argv.extend(["-i", str(audio_src), "-map", "0:v:0", "-map", "1:a:0?"])
    else:
        argv.extend(["-map", "0:v:0", "-an"])
    ac_clean = str(audio_codec or "").strip().lower() or None
    a_args = (
        (["-c:a", "copy"] if (ac_clean is None or ac_clean in MP4_SAFE_AUDIO_CODECS) else ["-c:a", "aac", "-b:a", "192k"])
        if audio_src is not None
        else []
    )
    argv.extend([
        "-c:v", "copy",
        *a_args,
        "-movflags", "+faststart",
        str(out_path),
    ])
    return argv


def upscale_video_usdu(
    input_path: str | Path,
    output_path: str | Path,
    *,
    width: int = DEFAULT_OUT_W,
    height: int = DEFAULT_OUT_H,
    fusion: str | None = None,
    bit_depth: int = DEFAULT_BIT_DEPTH,
    crf: int | None = None,
    grain_sigma: float = DEFAULT_GRAIN_SIGMA,
    master_ffv1: bool = False,
    tile_w: int = VUSDU_DEFAULT_TILE_W,
    tile_h: int = VUSDU_DEFAULT_TILE_H,
    tile_padding: int = VUSDU_DEFAULT_TILE_PADDING,
    denoise: float = VUSDU_DEFAULT_DENOISE,
    steps: int = VUSDU_DEFAULT_STEPS,
    cfg_video: float = VUSDU_DEFAULT_CFG_VIDEO,
    shift_video: float = VUSDU_DEFAULT_SHIFT_VIDEO,
    prompt: str | None = None,
    profile: str = VUSDU_DEFAULT_PROFILE,
    seed: int = USDU_DEFAULT_SEED,
    seam_fix: bool = False,
    host: str = DEFAULT_REMOTE_HOST,
    scheduler_url: str = DEFAULT_SCHEDULER_URL,
    batch_id: str | None = None,
    qc_gate: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Upscale a MiniMax-H3 video via resident 4x P150 3D Video-DiT USDU :8197 (zero service stop)."""
    import tt_minimax_h3.video_usdu as vusdu

    clean_batch_id: str | None = None
    if batch_id is not None and str(batch_id) != "":
        if not isinstance(batch_id, str) or not SAFE_BATCH_TAG_RE.fullmatch(batch_id.strip()):
            raise UpscaleError(f"invalid batch_id: {batch_id!r}")
        clean_batch_id = batch_id.strip()

    eff_fusion = fusion or str(UPSCALE_BACKENDS["tt-usdu-video"]["default_fusion"])
    if eff_fusion not in FUSION_MODES:
        raise UpscaleError(f"unknown fusion {eff_fusion!r}; expected one of {sorted(FUSION_MODES)}")
    if not SAFE_HOST_RE.fullmatch(host):
        raise UpscaleError(f"unsafe remote host name: {host!r}")
    parsed_gw = urllib.parse.urlparse(str(scheduler_url or DEFAULT_SCHEDULER_URL).strip())
    if parsed_gw.scheme != "http" or parsed_gw.hostname not in ("127.0.0.1", "localhost"):
        raise UpscaleError(f"scheduler_url must be a loopback http:// URL, got {scheduler_url!r}")
    if isinstance(denoise, bool) or not math.isfinite(float(denoise)) or not (VUSDU_MIN_DENOISE <= float(denoise) <= VUSDU_MAX_DENOISE):
        raise UpscaleError(f"tt-usdu-video denoise must be in [{VUSDU_MIN_DENOISE}..{VUSDU_MAX_DENOISE}], got {denoise!r}")
    if isinstance(steps, bool) or not isinstance(steps, int) or not (VUSDU_MIN_STEPS <= steps <= VUSDU_MAX_STEPS):
        raise UpscaleError(f"tt-usdu-video steps must be in [{VUSDU_MIN_STEPS}..{VUSDU_MAX_STEPS}], got {steps!r}")
    if isinstance(cfg_video, bool) or not math.isfinite(float(cfg_video)) or not (VUSDU_MIN_CFG_VIDEO <= float(cfg_video) <= VUSDU_MAX_CFG_VIDEO):
        raise UpscaleError(f"cfg_video must be in [{VUSDU_MIN_CFG_VIDEO}..{VUSDU_MAX_CFG_VIDEO}], got {cfg_video!r}")
    if isinstance(shift_video, bool) or not math.isfinite(float(shift_video)) or not (VUSDU_MIN_SHIFT_VIDEO <= float(shift_video) <= VUSDU_MAX_SHIFT_VIDEO):
        raise UpscaleError(f"shift_video must be in [{VUSDU_MIN_SHIFT_VIDEO}..{VUSDU_MAX_SHIFT_VIDEO}], got {shift_video!r}")

    in_p, out_p = validate_upscale_paths(input_path, output_path, master_ffv1=master_ffv1)
    try:
        tiles = vusdu.plan_video_usdu_tiles(width, height, tile_w=tile_w, tile_h=tile_h, tile_padding=tile_padding, seam_fix=seam_fix)
    except vusdu.VideoUSDUError as exc:
        raise UpscaleError(str(exc)) from exc
    meta = probe_video_meta(in_p)
    clean_prompt = str(prompt or vusdu.DEFAULT_PROMPT).strip() or vusdu.DEFAULT_PROMPT

    plan_info: dict[str, Any] = {
        "input": str(in_p),
        "output": str(out_p),
        "backend": "tt-usdu-video",
        "fusion": eff_fusion,
        "profile": str(profile),
        "src_width": meta["width"],
        "src_height": meta["height"],
        "width": width,
        "height": height,
        "frames": meta["frames"],
        "fps": round(float(meta["fps"]), FPS_ROUND_DIGITS),
        "has_audio": bool(meta["has_audio"]),
        "tile_w": int(tiles[0]["w"]),
        "tile_h": int(tiles[0]["h"]),
        "tile_padding": int(tile_padding),
        "tiles": len(tiles),
        "denoise": float(denoise),
        "steps": int(steps),
        "cfg_video": float(cfg_video),
        "shift_video": float(shift_video),
        "seam_fix": bool(seam_fix),
        "seed": int(seed),
        "host": host,
        "scheduler_url": str(scheduler_url),
        **({"batch_id": clean_batch_id} if clean_batch_id is not None else {}),
        "dry_run": bool(dry_run),
    }
    if dry_run:
        plan_info["ok"] = True
        return plan_info

    in_size = in_p.stat().st_size
    if in_size > VUSDU_MAX_INPUT_BYTES:
        raise UpscaleError(f"input clip {in_p.name} ({in_size} B) exceeds :8197 limit {VUSDU_MAX_INPUT_BYTES} B")
    src_bytes = in_p.read_bytes()

    payload = {
        "mode": "video_usdu",
        "profile": str(profile),
        "width": int(width),
        "height": int(height),
        "length": int(meta["frames"]),
        "tile_w": int(tile_w),
        "tile_h": int(tile_h),
        "tile_padding": int(tile_padding),
        "denoise": float(denoise),
        "steps": int(steps),
        "cfg_video": float(cfg_video),
        "shift_video": float(shift_video),
        "seam_fix": bool(seam_fix),
        "seed": int(seed),
        "positive_prompt": clean_prompt,
        "quality_gate": False,
        **({"batch_id": clean_batch_id} if clean_batch_id is not None else {}),
        "source_video_b64": base64.b64encode(src_bytes).decode("ascii"),
    }
    t0 = time.monotonic()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_p.suffix or ".mp4"
    tid = threading.get_ident()
    tmp_out = out_p.with_name(f".{out_p.stem}.tmp_{os.getpid()}_{tid}{suffix}")
    if tmp_out.is_symlink():
        raise UpscaleError(f"refusing symlink temp output path: {tmp_out}")
    rep_p = out_p.with_suffix(".report.json")
    if rep_p.is_symlink():
        raise UpscaleError(f"refusing symlink report path: {rep_p}")
    tmp_rep = rep_p.with_name(f".{rep_p.name}.tmp_{os.getpid()}_{tid}")
    if tmp_rep.is_symlink():
        raise UpscaleError(f"refusing symlink temp report path: {tmp_rep}")

    try:
        py_src = _build_vusdu_remote_submit_py(str(scheduler_url), VUSDU_REMOTE_TIMEOUT_S)
        py_b64 = base64.b64encode(py_src.encode("utf-8")).decode("ascii")
        remote_cmd = f"python3 -c 'import base64; exec(base64.b64decode(\"{py_b64}\"))'"
        proc = subprocess.run(
            ["ssh", "--", host, remote_cmd],
            input=json.dumps(payload).encode("utf-8"),
            capture_output=True,
            timeout=VUSDU_REMOTE_TIMEOUT_S + PROBE_TIMEOUT_S,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            raise UpscaleError(
                f"remote tt-usdu-video failed on {host} (rc={proc.returncode}): {proc.stderr.decode('utf-8', errors='replace')[-STDERR_TAIL_CHARS:]}"
            )
        ret = proc.stdout
        valid_magic = (
            (len(ret) >= VUSDU_MAGIC_MIN_BYTES and ret[VUSDU_MAGIC_FOURCC_START:VUSDU_MAGIC_FOURCC_END] == b"ftyp")
            or ret.startswith(b"\x1a\x45\xdf\xa3")
            or (
                len(ret) >= VUSDU_MAGIC_MIN_BYTES
                and ret[:VUSDU_MAGIC_FOURCC_START] == b"RIFF"
                and ret[VUSDU_MAGIC_FOURCC_END:VUSDU_MAGIC_MIN_BYTES] == b"AVI "
            )
        )
        if not valid_magic:
            raise UpscaleError(f"remote tt-usdu-video returned non-video payload ({len(ret)} B)")
        is_mp4_payload = len(ret) >= VUSDU_MAGIC_MIN_BYTES and ret[VUSDU_MAGIC_FOURCC_START:VUSDU_MAGIC_FOURCC_END] == b"ftyp"
        use_stream_copy = eff_fusion == "raw" and not master_ffv1 and is_mp4_payload and out_p.suffix.lower() == ".mp4"
        with tempfile.TemporaryDirectory(prefix=".h3_vusdu_", dir=str(out_p.parent)) as tdir:
            srv_mp4 = Path(tdir) / "srv_vusdu.mp4"
            srv_mp4.write_bytes(ret)
            if use_stream_copy:
                argv_rmx = build_stream_copy_remux_argv(
                    srv_mp4,
                    in_p if meta["has_audio"] else None,
                    tmp_out,
                    audio_codec=meta.get("audio_codec"),
                )
                subprocess.run(argv_rmx, stdin=subprocess.DEVNULL, check=True, timeout=ENCODE_TIMEOUT_S)
            else:
                srv_raw = Path(tdir) / "srv_vusdu.rgb24"
                subprocess.run(
                    ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y", "-i", str(srv_mp4),
                     "-f", "rawvideo", "-pix_fmt", "rgb24", str(srv_raw)],
                    stdin=subprocess.DEVNULL, check=True, timeout=ENCODE_TIMEOUT_S,
                )
                fuse_video_files(
                    in_p, srv_raw, tmp_out,
                    width=width, height=height, fps=float(meta["fps"]), frames=int(meta["frames"]),
                    audio_source=in_p if meta["has_audio"] else None,
                    fusion=eff_fusion, bit_depth=bit_depth, crf=crf,
                    grain_sigma=grain_sigma if eff_fusion != "raw" else 0.0,
                    master_ffv1=master_ffv1,
                )

        out_meta = probe_video_meta(tmp_out)
        if meta["has_audio"] and not out_meta["has_audio"]:
            raise UpscaleError("audio stream dropped during tt-usdu-video upscale")
        fg_dict: dict[str, Any] | None = None
        ag_dict: dict[str, Any] | None = None
        qc_ok = True
        if qc_gate:
            fg_dict, ag_dict = _run_qc_gates(
                tmp_out, expect_audio=bool(meta["has_audio"]), expected_sample_rate=meta.get("audio_sample_rate")
            )
            qc_ok = bool(fg_dict.get("passed")) and (ag_dict is None or bool(ag_dict.get("passed")))
        report = {
            **plan_info,
            "stream_copy_remux": bool(use_stream_copy),
            "md5": _md5_file(tmp_out),
            "out_frames": out_meta["frames"],
            "elapsed_s": round(time.monotonic() - t0, USDU_ROUND_DIGITS),
            "frame_gate": fg_dict,
            "audio_gate": ag_dict,
            "ok": bool(qc_ok),
        }
        tmp_rep.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_rep, rep_p)
        if not qc_ok:
            raise UpscaleError(f"QC gate failed on {out_p}; see {rep_p}")
        os.replace(tmp_out, out_p)
        return report
    except BaseException:
        for lf in (tmp_out, tmp_rep):
            try:
                if lf.exists():
                    lf.unlink()
            except OSError:
                pass
        raise


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Two-tier cinema 2K upscaling & TT-USDU 4K still refinement for MiniMax H3.")
    ap.add_argument("input", help="source video/image file or directory with --batch")
    ap.add_argument("--out", required=True, help="output path (.mp4/.mkv/.png), or dir with --batch")
    ap.add_argument("--backend", choices=sorted(UPSCALE_BACKENDS), default="filmic-2k")
    ap.add_argument("--fusion", choices=sorted(FUSION_MODES), default=None, help="SR detail fusion mode (default per backend)")
    ap.add_argument("--size", default=f"{DEFAULT_OUT_W}x{DEFAULT_OUT_H}", help=f"output WxH (default {DEFAULT_OUT_W}x{DEFAULT_OUT_H})")
    ap.add_argument("--bit-depth", type=int, choices=VALID_BIT_DEPTHS, default=DEFAULT_BIT_DEPTH)
    ap.add_argument("--crf", type=int, default=None)
    ap.add_argument("--grain", type=float, default=DEFAULT_GRAIN_SIGMA, help="35mm luma grain sigma (0 = off)")
    ap.add_argument("--cas", type=float, default=DEFAULT_CAS_STRENGTH, help="AMD CAS strength for filmic-2k (0..1)")
    ap.add_argument("--master-ffv1", action="store_true", help="lossless FFV1 level 3 gbrp16le + FLAC MKV master")
    ap.add_argument("--host", default=DEFAULT_REMOTE_HOST, help="remote card host for SeedVR2 / TT-USDU backends")
    ap.add_argument("--tp", type=int, choices=SEEDVR2_VALID_TP, default=1)
    ap.add_argument("--cards", type=int, choices=SEEDVR2_VALID_CARDS, default=1, help="concurrent P150 cards for DP=4 temporal sharding or --batch (1..4)")
    ap.add_argument("--dit-mode", choices=SEEDVR2_DIT_MODES, default="auto", help="SeedVR2 DiT execution mode (auto, dp, tp4-resident)")
    ap.add_argument("--weight-dtype", choices=SEEDVR2_WEIGHT_DTYPES, default="bf16", help="TP=4 resident weight precision (bf16 or bfp8_b)")
    ap.add_argument("--no-oncard-gather", action="store_true", help="disable on-card ttnn.embedding window gather (use TP=4 host gather)")
    ap.add_argument("--checkpoint-id", default=None, help="persistent remote checkpoint job ID for zero-redo resume across pauses/interrupts")
    ap.add_argument("--scheduler-url", default=DEFAULT_SCHEDULER_URL, help="host scheduler registration URL (default http://127.0.0.1:8197)")
    ap.add_argument("--no-scheduler", action="store_true", help="disable scheduler task registration")
    ap.add_argument("--no-fast-host", action="store_true", help="disable bf16 host-gather / direct bucket-gather (use fp32 baseline)")
    ap.add_argument("--batch", action="store_true", help="upscale all .mp4 clips in input directory concurrently into --out directory")
    ap.add_argument("--window-size", type=int, default=DEFAULT_BATCH_WINDOW_SIZE, help="bounded streaming prep+encode window size for long batches (default 16, 0=unbounded)")
    ap.add_argument("--max-remote-gib", type=float, default=DEFAULT_MAX_REMOTE_GIB, help="soft NVMe high-water cap in GiB for streaming offload/backpressure (default 24.0)")
    ap.add_argument("--denoise", type=float, default=None, help="TT-USDU denoise (default 0.5328 for tt-usdu, 0.28 for tt-usdu-video)")
    ap.add_argument("--tile-size", type=int, default=USDU_DEFAULT_TILE_SIZE, help="TT-USDU still tile size in px (multiple of 32)")
    ap.add_argument("--tile-w", type=int, default=VUSDU_DEFAULT_TILE_W, help="tt-usdu-video tile width in px (multiple of 32)")
    ap.add_argument("--tile-h", type=int, default=VUSDU_DEFAULT_TILE_H, help="tt-usdu-video tile height in px (multiple of 32)")
    ap.add_argument("--tile-padding", type=int, default=None, help="TT-USDU overlap feather padding (default 96 still, 128 video)")
    ap.add_argument("--prompt", default=None, help="TT-USDU detail refinement prompt")
    ap.add_argument("--steps", type=int, default=None, help="TT-USDU step count (default 6 for tt-usdu stills, 5 for tt-usdu-video)")
    ap.add_argument("--cfg-video", type=float, default=VUSDU_DEFAULT_CFG_VIDEO, help="tt-usdu-video guidance (1.0=BasicGuider default, >1.0=APG)")
    ap.add_argument("--shift-video", type=float, default=VUSDU_DEFAULT_SHIFT_VIDEO, help="tt-usdu-video sigma shift")
    ap.add_argument("--profile", default=VUSDU_DEFAULT_PROFILE, help="tt-usdu-video resident H3 profile (bfp8_sparse, pristine_hifi4, ...)")
    ap.add_argument("--seed", type=int, default=USDU_DEFAULT_SEED, help="TT-USDU base RNG seed")
    ap.add_argument("--seam-fix", action="store_true", help="TT-USDU optional second seam-centered refinement pass")
    ap.add_argument("--image-port", type=int, default=USDU_DEFAULT_PORT, help="TT-USDU :8199 image server port")
    ap.add_argument("--no-qc", action="store_true", help="skip post-encode Frame + Audio QC gates")
    ap.add_argument("--dry-run", action="store_true", help="validate and print plan JSON without executing")
    ap.add_argument("--json", action="store_true", help="print full JSON report")
    a = ap.parse_args(argv)
    try:
        w, h = parse_size_wh(a.size)
        if a.backend == "tt-usdu":
            if a.batch:
                raise UpscaleError("--batch is only supported for video backends, not tt-usdu")
            rep = upscale_still_usdu(
                a.input, a.out, width=w, height=h,
                denoise=USDU_DEFAULT_DENOISE if a.denoise is None else a.denoise,
                tile_size=a.tile_size,
                tile_padding=USDU_DEFAULT_TILE_PADDING if a.tile_padding is None else a.tile_padding,
                prompt=USDU_DEFAULT_PROMPT if a.prompt is None else a.prompt,
                steps=USDU_DEFAULT_STEPS if a.steps is None else a.steps, seed=a.seed, seam_fix=a.seam_fix,
                host=a.host, image_port=a.image_port, dry_run=a.dry_run,
            )
        elif a.backend == "tt-usdu-video":
            eff_vsteps = VUSDU_DEFAULT_STEPS if a.steps is None else a.steps
            eff_vpad = VUSDU_DEFAULT_TILE_PADDING if a.tile_padding is None else a.tile_padding
            eff_vden = VUSDU_DEFAULT_DENOISE if a.denoise is None else a.denoise
            if a.batch:
                in_raw = Path(_reject_bad_path_chars(a.input, "input_dir"))
                if in_raw.is_symlink() or not in_raw.is_dir():
                    raise UpscaleError(f"input_dir must be a regular directory: {in_raw}")
                in_d = in_raw.resolve()
                out_raw = Path(_reject_bad_path_chars(a.out, "output_dir"))
                if out_raw.is_symlink() or (out_raw.parent.exists() and out_raw.parent.is_symlink()):
                    raise UpscaleError(f"refusing symlink output_dir: {out_raw}")
                out_d = out_raw.resolve()
                clips = sorted(
                    p for p in in_d.glob("*.mp4")
                    if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(in_d)
                )
                if not clips:
                    raise UpscaleError(f"no regular .mp4 clips found in {in_d}")
                ext = ".mkv" if a.master_ffv1 else ".mp4"
                eff_workers = min(VUSDU_BATCH_WORKERS, len(clips))
                if a.dry_run:
                    # Run full parameter validation via upscale_video_usdu(dry_run=True) on clip 0 so invalid host/URL/denoise fail loud!
                    sample_plan = upscale_video_usdu(
                        clips[0], out_d / f"{clips[0].stem}_tt-usdu-video_2k{ext}",
                        width=w, height=h, fusion=a.fusion,
                        bit_depth=a.bit_depth, crf=a.crf, grain_sigma=a.grain, master_ffv1=a.master_ffv1,
                        tile_w=a.tile_w, tile_h=a.tile_h, tile_padding=eff_vpad,
                        denoise=eff_vden, steps=eff_vsteps, cfg_video=a.cfg_video, shift_video=a.shift_video,
                        prompt=a.prompt, profile=a.profile, seed=a.seed, seam_fix=a.seam_fix,
                        host=a.host, scheduler_url=a.scheduler_url, qc_gate=not a.no_qc, dry_run=True,
                    )
                    rep = {
                        "ok": True, "dry_run": True, "backend": "tt-usdu-video",
                        "fusion": sample_plan["fusion"],
                        "count": len(clips), "workers": eff_workers, "clips": [str(c) for c in clips],
                        "output_dir": str(out_d), "width": w, "height": h,
                        "tile_w": sample_plan["tile_w"], "tile_h": sample_plan["tile_h"],
                        "denoise": sample_plan["denoise"], "steps": sample_plan["steps"],
                        "cfg_video": sample_plan["cfg_video"],
                    }
                else:
                    out_d.mkdir(parents=True, exist_ok=True)
                    t_batch = time.monotonic()
                    abort_ev = threading.Event()
                    vusdu_batch_id = f"vusdu_{os.urandom(USDU_TAG_RAND_BYTES).hex()}"

                    def _run_one_vusdu(clip_p: Path) -> dict[str, Any]:
                        if abort_ev.is_set():
                            raise UpscaleError("batch aborted after sibling clip failure")
                        return upscale_video_usdu(
                            clip_p, out_d / f"{clip_p.stem}_tt-usdu-video_2k{ext}",
                            width=w, height=h, fusion=a.fusion,
                            bit_depth=a.bit_depth, crf=a.crf, grain_sigma=a.grain, master_ffv1=a.master_ffv1,
                            tile_w=a.tile_w, tile_h=a.tile_h, tile_padding=eff_vpad,
                            denoise=eff_vden, steps=eff_vsteps, cfg_video=a.cfg_video, shift_video=a.shift_video,
                            prompt=a.prompt, profile=a.profile, seed=a.seed, seam_fix=a.seam_fix,
                            host=a.host, scheduler_url=a.scheduler_url, batch_id=vusdu_batch_id,
                            qc_gate=not a.no_qc, dry_run=False,
                        )

                    vpool = ThreadPoolExecutor(max_workers=eff_workers)
                    fut_map = {vpool.submit(_run_one_vusdu, c): idx for idx, c in enumerate(clips)}
                    batch_res: list[dict[str, Any] | None] = [None] * len(clips)
                    aborted = False
                    try:
                        for fu in as_completed(fut_map):
                            batch_res[fut_map[fu]] = fu.result()
                    except BaseException:
                        aborted = True
                        abort_ev.set()
                        for fu in fut_map:
                            fu.cancel()
                        vpool.shutdown(wait=False, cancel_futures=True)
                        raise
                    finally:
                        if not aborted:
                            vpool.shutdown(wait=True)
                    ordered_res = [r for r in batch_res if r is not None]
                    rep = {
                        "ok": all(r["ok"] for r in ordered_res),
                        "backend": "tt-usdu-video",
                        "count": len(ordered_res),
                        "workers": eff_workers,
                        "elapsed_s": round(time.monotonic() - t_batch, USDU_ROUND_DIGITS),
                        "results": ordered_res,
                    }
            else:
                rep = upscale_video_usdu(
                    a.input, a.out, width=w, height=h, fusion=a.fusion,
                    bit_depth=a.bit_depth, crf=a.crf, grain_sigma=a.grain, master_ffv1=a.master_ffv1,
                    tile_w=a.tile_w, tile_h=a.tile_h, tile_padding=eff_vpad,
                    denoise=eff_vden, steps=eff_vsteps, cfg_video=a.cfg_video, shift_video=a.shift_video,
                    prompt=a.prompt, profile=a.profile, seed=a.seed, seam_fix=a.seam_fix,
                    host=a.host, scheduler_url=a.scheduler_url, qc_gate=not a.no_qc, dry_run=a.dry_run,
                )
        elif a.batch:
            rep = upscale_batch(
                a.input, a.out, backend=a.backend, fusion=a.fusion,
                width=w, height=h, bit_depth=a.bit_depth, crf=a.crf,
                grain_sigma=a.grain, cas_strength=a.cas, master_ffv1=a.master_ffv1,
                host=a.host, cards=a.cards, dit_mode=a.dit_mode,
                weight_dtype=a.weight_dtype, oncard_gather=not a.no_oncard_gather,
                checkpoint_id=a.checkpoint_id,
                scheduler_url=None if a.no_scheduler else a.scheduler_url,
                fast_host=not a.no_fast_host,
                window_size=a.window_size,
                max_remote_gib=a.max_remote_gib,
                qc_gate=not a.no_qc, dry_run=a.dry_run,
            )
        else:
            rep = upscale_clip(
                a.input, a.out, backend=a.backend, fusion=a.fusion,
                width=w, height=h, bit_depth=a.bit_depth, crf=a.crf,
                grain_sigma=a.grain, cas_strength=a.cas, master_ffv1=a.master_ffv1,
                host=a.host, tp=a.tp, cards=a.cards, dit_mode=a.dit_mode,
                weight_dtype=a.weight_dtype, oncard_gather=not a.no_oncard_gather,
                checkpoint_id=a.checkpoint_id,
                scheduler_url=None if a.no_scheduler else a.scheduler_url,
                fast_host=not a.no_fast_host,
                window_size=a.window_size,
                max_remote_gib=a.max_remote_gib,
                qc_gate=not a.no_qc, dry_run=a.dry_run,
            )
    except UpscaleError as exc:
        print(f"h3_upscale: FAIL: {exc}", file=sys.stderr)
        return 2
    if a.json or a.dry_run:
        print(json.dumps(rep, indent=2))
    elif a.backend == "tt-usdu":
        print(f"UPSCALE USDU {rep['output']}: {rep['width']}x{rep['height']} tiles={rep['tiles']} denoise={rep['denoise']} elapsed={rep['elapsed_s']}s ok={rep['ok']}")
    elif a.batch:
        print(f"UPSCALE BATCH {a.out}: {rep['count']} clips via {rep['backend']} (cards={a.cards}) ok={rep['ok']}")
    else:
        print(f"UPSCALE {rep['output']}: {rep['backend']} ({rep['fusion']}) {rep['width']}x{rep['height']} {rep['bit_depth']}-bit audio={rep['has_audio']} ok={rep['ok']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
