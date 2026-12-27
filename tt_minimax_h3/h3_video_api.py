#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Guarded loopback HTTP gateway for MiniMax H3 v3 (127.0.0.1:8197).

Exposes MiniMax H3 v3 (fl2va, t2va, ref2va) to sandboxed local clients such as sandboxed local clients
without sharing $HOME, h6.sock, Card 2 :8198, or arbitrary ComfyUI graph execution:
  - Validates every field against strict allow-lists and byte/count caps.
  - Builds a hardcoded ComfyUI API graph using TTMiniMaxH3StackLoader + TTMiniMaxH3CinemaSampler.
  - Dispatches through comfy.service (:8188)'s FIFO queue so friend renders serialize cleanly
    behind gui's own renders with zero card collision and zero duplicate model RAM.
  - Cleans up all staged input media and temporary output MP4 files in finally:.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import glob
import hashlib
import hmac
import http.server
import json
import math
import os
import re
import secrets
import signal
import socket
import stat
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request
import uuid

DEFAULT_BIND_HOST = "127.0.0.1"
DEFAULT_BIND_PORT = 8197
DEFAULT_COMFY_URL = "http://127.0.0.1:8188"
DEFAULT_COMFY_INPUT_DIR = "./input"
DEFAULT_COMFY_OUTPUT_DIR = "./output"
DEFAULT_READY_FILE = "/tmp/tt_minimax_h3_h6.ready"
DEFAULT_IMAGE_BACKEND_URL = "http://127.0.0.1:8199"
DEFAULT_STACK_SCRIPT = "./scripts/h3-stack"
DEFAULT_STACK_LOCK_FILE = "./tt_minimax_h3/h3_stack.lock"
DEFAULT_OWNER_TOKEN_FILE = str(Path.home() / ".config" / "h3-video-api" / "owner.token")
DEFAULT_STACK_SWITCH_COOLDOWN_S = 60.0
DEFAULT_STACK_SWITCH_TIMEOUT_S = 180.0
STACK_HEALTH_PROBE_TIMEOUT_S = 2.0
STACK_READY_POLL_S = 0.5
MAX_STACK_REQUEST_BYTES = 16384
MAX_LOCK_FILE_BYTES = 8192
MAX_OWNER_TOKEN_BYTES = 256
MIN_OWNER_TOKEN_CHARS = 16
OWNER_TOKEN_BYTES = 32
OWNER_DIR_MODE = 0o700
OWNER_FILE_MODE = 0o600
OWNER_FORBIDDEN_MODE_MASK = 0o077
STACK_SCRIPT_DETAIL_MAX_CHARS = 400
MIN_STACK_SWITCH_TIMEOUT_S = 10.0
OWNER_TOKEN_HEADER = "X-H3-Owner-Token"
SAFE_PROMPT_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
VALID_STACKS = frozenset({"flux3", "h3image"})
STACK_SERVICE_TO_STACK: dict[str, str] = {
    "minimax-h3-image-4p150": "h3image",
    "h3-flux3-tp4-coresident": "flux3",
}
STACK_TO_SERVICE: dict[str, str] = {
    "h3image": "minimax-h3-image-4p150",
    "flux3": "h3-flux3-tp4-coresident",
}
STACK_TO_IMAGE_BACKEND: dict[str, str] = {
    "h3image": "minimax-h3-image",
    "flux3": "flux3",
}

POLL_INTERVAL_S = 0.03
WS_ACTIVE_POLL_INTERVAL_S = 0.25
HISTORY_POLL_MAX_RETRY_S = 20.0
HISTORY_POLL_RETRY_SLEEP_S = 0.5
QUEUE_LIVENESS_CHECK_INTERVAL_S = 5.0
QUEUE_MISSING_FAIL_PROBES = 2
COMFY_ERROR_MAX_CHARS = 1024
METRICS_HEADER_MAX_BYTES = 4096
JOB_REAPER_INTERVAL_S = 30.0
JOB_STORE_MAX_RESULT_BYTES = 1024 * 1024 * 1024
WORKER_SHUTDOWN_JOIN_S = 5.0
STACK_VERIFY_MIN_GRACE_S = 15.0
WS_OPCODE_CONT = 0x0
WS_DRAIN_CHUNK_BYTES = 65536
WS_MAX_DISCARD_BYTES = 32 * 1024 * 1024
ACTIVE_JOBS_STATE_MODE = 0o600
BEST_RANK_SENTINEL_FAILS = 999
SUBPROCESS_KILL_WAIT_S = 2.0
DEFAULT_JOB_TIMEOUT_S = 900.0
HTTP_CLIENT_TIMEOUT_S = 30.0
HEALTH_TIMEOUT_S = 5.0
HTTP_CONN_TIMEOUT_S = 60.0
ORPHAN_TEMP_MIN_AGE_S = 600.0
ORPHAN_LOG_PREVIEW_MAX = 5
SAFE_ORPHAN_TEMP_RE = re.compile(r"^_h3api_[A-Za-z0-9._-]+$")
DEFAULT_STATS_FILENAME = "h6_server_stats.json"

MAX_REQUEST_BYTES = 128 * 1024 * 1024
MAX_RESPONSE_MP4_BYTES = 256 * 1024 * 1024
MAX_PROMPT_CHARS = 16384
MAX_IMAGE_BYTES = 24 * 1024 * 1024
MAX_VIDEO_BYTES = 48 * 1024 * 1024
MAX_AUDIO_BYTES = 24 * 1024 * 1024
MAX_REF_IMAGES = 9
MAX_REF_VIDEOS = 3
MAX_REF_AUDIOS = 3

CANVAS_MULTIPLE = 32
MIN_DIM_PX = 256
MAX_DIM_PX = 1920
DEFAULT_W = 1280
DEFAULT_H = 704

FRAME_GRID_BASE = 5
FRAME_GRID_STEP = 17
MIN_FRAMES = 5
MAX_FRAMES = 243
DEFAULT_FRAMES = 141
DEFAULT_SEED = 7919
MAX_SEED = (1 << 63) - 1
DEFAULT_FPS = 24.0
MAX_STEPS_OVERRIDE = 32
MAX_CFG_OVERRIDE = 6.0
MIN_CFG_AUDIO_OVERRIDE = -1.0
MIN_ETA_OVERRIDE = -1.0
MAX_ETA_OVERRIDE = 1.0
MIN_NORMALIZE_LUFS = -30.0
MAX_NORMALIZE_LUFS = 0.0
VALID_AUDIO_MODES = frozenset({"inherit", "apg", "cfg"})
DEFAULT_AUDIO_MODE = "inherit"
QUALITY_GATE_MIN_FRAMES = 39
DEFAULT_QUALITY_GATE_RETRIES = 3
MAX_QUALITY_GATE_RETRIES = 3
RETRY_SEED_STRIDE = 1009
SEED_MODULUS = (1 << 31) - 1
METRICS_ROUND_DIGITS = 2
TEMP_ROUND_DIGITS = 1
MILLICELSIUS_DIV = 1000.0
GATE_METRIC_ROUND_DIGITS = 3
DEFAULT_FAIL_P16_SENTINEL = 999.0
JOB_ID_HEX_CHARS = 12
SAFE_JOB_ID_RE = re.compile(r"^[0-9a-f]{12}$")
MAX_STORED_JOBS = 32
MAX_ACTIVE_JOBS = 8
JOB_TTL_S = 600.0
JOB_RESULT_TTL_S = 180.0
WS_MAX_FRAME_BYTES = 1 * 1024 * 1024
WS_READ_TIMEOUT_S = 1.0
WS_CONNECT_TIMEOUT_S = 3.0
WS_OPCODE_TEXT = 0x1
WS_OPCODE_CLOSE = 0x8
WS_OPCODE_PING = 0x9
WS_OPCODE_PONG = 0xA
WS_FIN_MASK = 0x80
WS_OP_MASK = 0x0F
WS_MASK_BIT = 0x80
WS_LEN_MASK = 0x7F
WS_LEN_EXT16 = 126
WS_LEN_EXT64 = 127
WS_EXT64_BYTES = 8
WS_MASK_KEY_BYTES = 4
WS_MASK_INDEX_MASK = 3
WS_KEY_NONCE_BYTES = 16
WS_HANDSHAKE_MAX_BYTES = 4096
WS_HANDSHAKE_CHUNK_BYTES = 512
WS_PONG_MAX_PAYLOAD = 125
WS_DEFAULT_HTTP_PORT = 80
WS_DEFAULT_HTTPS_PORT = 443
WS_THREAD_JOIN_TIMEOUT_S = 2.0
CANCEL_DRAIN_MAX_BYTES = 65536
WS_MAGIC_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
HTTP_ACCEPTED = 202
HTTP_CONFLICT = 409
HTTP_GONE = 410
HTTP_TOO_MANY_REQUESTS = 429
COMFY_NODE_STAGES: dict[str, str] = {
    "1": "Loading H3 Stack",
    "4": "Encoding Conditioning",
    "5": "Encoding Conditioning",
    "6": "Preparing Sampler",
    "7": "Denoising DiT",
    "8": "Decoding Video & Audio",
    "9": "Quality Gate",
    "10": "Assembling Video",
    "11": "Saving MP4",
}
GATE_SUBPROC_TIMEOUT_S = 120.0
GATE_OUTPUT_PREVIEW_CHARS = 200
DEFAULT_GATE_PYTHON_CANDIDATES = (
    "python3",
    "./comfy/.venv/bin/python",
)

VALID_MODES = frozenset({"fl2va", "t2va", "ref2va"})
VALID_PROFILES = frozenset({"bfp8_sparse", "bfp8_sparse_hi", "bfp8_fast", "bfp8_turbo", "pristine", "pristine_bf16"})
VALID_TIERS = frozenset(
    {
        "fast48_pristine",
        "smart12_cinema",
        "sub90_cinema_v3",
        "sub90_exact_action",
        "fast_guided_12",
        "cinema_16_extreme",
        "final_16_full",
        "fast_daily_unguided",
        "ref2va_5f_lookdev",
        "draft",
        "final",
    }
)
VALID_REF_IMAGE_SIZES = frozenset({"match", "max"})

DEFAULT_PROFILE = "bfp8_sparse"
DEFAULT_TIER = "fast48_pristine"
DEFAULT_REF_IMAGE_SIZE = "match"
DEFAULT_NEGATIVE_PROMPT = (
    "blurry, distorted face, extra fingers, morphing limbs, flickering, temporal jitter, "
    "static frozen frame, compression artifacts, text, watermark"
)
FL2VA_FIRST_FRAME_PREFIX = (
    "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
)
FL2VA_FIRST_LAST_FRAME_PREFIX = (
    "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced, "
    "and at the end of the target video, <Picture 2> (from [Shot 1]) is fully referenced."
)
DEFAULT_SOUNDSCAPE = "Natural ambient room tone. No voices, no speech."
DIALOGUE_SOUNDSCAPE = "Natural cinematic ambient soundscape with clear spoken dialogue matching the scene."
MUSIC_SCORE_DEFAULT = "Cinematic musical score matching the prompt."
SPEECH_CUE_RE = re.compile(
    r'\b(says?|speaks?|speaking|spoken|whispers?|shouts?|yells?|dialogue|dialog|voice|voices|narrat\w+|sings?|singing|speech|monologue|conversation)\b|"[^"]{2,}"',
    re.IGNORECASE,
)
MUSIC_CUE_RE = re.compile(
    r"\b(music|musical|orchestra\w*|symphon\w*|violin|cello|piano|guitar|drums?|soundtrack|score|melody|choir|choral|synth|piano|strings|brass|song)\b",
    re.IGNORECASE,
)
STRUCTURED_PROMPT_MARKER = "integrated_multimodal_description:"
MODE_KEY_TO_LABEL: dict[str, str] = {
    "fl2va": "fl2va — Image / Text / First+Last to Video (Sub-90s) [Default]",
    "ref2va": "ref2va — Multi-Ref (<=9 pics, <=3 vids, <=3 audios) + Blender",
}
PROFILE_KEY_TO_LABEL: dict[str, str] = {
    "bfp8_sparse": "bfp8_sparse — Sub-90s Cinema Master v3 (1.5m 141f / 2.8m 243f) [Default]",
    "bfp8_sparse_hi": "bfp8_sparse_hi — Higher-Density Sparse HiFi2 (K=56)",
    "bfp8_fast": "bfp8_fast — 100% Dense HiFi2 (Extreme Fast Action)",
    "bfp8_turbo": "bfp8_turbo — Fast Guided Dense LoFi",
    "pristine": "pristine — HiFi2 Matmul + BF16 Residuals (Co-Resident Final)",
    "pristine_bf16": "pristine_bf16 — Pure BF16 Reference (Gold Master)",
}
TIER_KEY_TO_LABEL: dict[str, str] = {
    "fast48_pristine": "Fast-48s Pristine (10st res_2m, sh=8.0, APG [0.75,0.96] stride=1) [Default]",
    "draft": "Fast-48s Pristine (10st res_2m, sh=8.0, APG [0.75,0.96] stride=1) [Default]",
    "smart12_cinema": "Smart-12 Cinema Master (12st res_2m, sh=12.0, APG s>=0.75 stride=1)",
    "sub90_cinema_v3": "Legacy Draft 10st (10st res_2m, sh=12.0, APG s>=0.98 stride=2)",
    "sub90_exact_action": "Sub-90s Exact Action (10st res_2m, sh=12.0, APG s>=0.98 stride=1)",
    "fast_guided_12": "Fast Guided Cinema (12st res_2m, sh=12.0, APG s>=0.82 stride=2)",
    "cinema_16_extreme": "Cinema Master 16st Extreme Action (16st res_2m, sh=12.0, APG s>=0.82 stride=1)",
    "final_16_full": "Final Pristine 16st Full Guidance (16st res_2m, sh=12.0, APG s>=0.00 stride=1)",
    "final": "Final Pristine 16st Full Guidance (16st res_2m, sh=12.0, APG s>=0.00 stride=1)",
    "fast_daily_unguided": "Fast Daily Unguided (10st res_2m, BasicGuider — No Negative)",
    "ref2va_5f_lookdev": "Ref2VA 5f Rapid Look-Dev (10st res_2m, sh=8.0, APG [0.75,0.96] stride=1)",
}
CUSTOM_CANVAS_LABEL = "Custom (use custom_width & custom_height — snapped /32)"
CUSTOM_DURATION_LABEL = "Custom (use custom_frames — snapped to 17k+5)"
TEMP_PREFIX = "_h3api_"

HTTP_OK = 200
HTTP_BAD_REQUEST = 400
HTTP_FORBIDDEN = 403
HTTP_PAYLOAD_TOO_LARGE = 413
HTTP_UNPROCESSABLE = 422
HTTP_LOCKED = 423
HTTP_NOT_FOUND = 404
HTTP_INTERNAL_ERROR = 500
HTTP_BAD_GATEWAY = 502
HTTP_GATEWAY_TIMEOUT = 504


class BadRequestError(ValueError):
    """Raised on client input validation failures (maps to HTTP 400)."""


class QualityGateFailedError(RuntimeError):
    """Raised when reject_on_gate_fail=True and all quality-gate retries fail (maps to HTTP 422)."""

    def __init__(self, metrics: dict[str, Any]) -> None:
        self.metrics = metrics
        qg = metrics.get("quality_gate") or {}
        super().__init__(
            f"Quality gate FAILED after {qg.get('attempts', 0)} attempt(s): {'; '.join(qg.get('failures') or ())}"
        )


@dataclass(frozen=True)
class GatewayConfig:
    host: str
    port: int
    comfy_url: str
    comfy_input_dir: Path
    comfy_output_dir: Path
    ready_file: Path
    poll_interval_s: float = POLL_INTERVAL_S
    job_timeout_s: float = DEFAULT_JOB_TIMEOUT_S
    allow_ckpt_switch: bool = True
    gate_eval_fn: Callable[[bytes], dict[str, Any]] | None = None
    image_backend_url: str = DEFAULT_IMAGE_BACKEND_URL
    stack_script: Path = Path(DEFAULT_STACK_SCRIPT)
    stack_lock_file: Path = Path(DEFAULT_STACK_LOCK_FILE)
    owner_token_file: Path = Path(DEFAULT_OWNER_TOKEN_FILE)
    allow_stack_switch: bool = True
    stack_switch_cooldown_s: float = DEFAULT_STACK_SWITCH_COOLDOWN_S
    stack_switch_timeout_s: float = DEFAULT_STACK_SWITCH_TIMEOUT_S
    stack_switch_fn: Callable[[str, bool, float], tuple[bool, str]] | None = None


@dataclass(frozen=True)
class GenerateRequest:
    mode: str
    stack_mode: str
    profile: str
    tier: str
    width: int
    height: int
    length: int
    seed: int
    positive_prompt: str
    negative_prompt: str
    ref_image_size: str
    steps_override: int
    cfg_video_override: float
    eta_override: float
    first_frame: bytes | None
    last_frame: bytes | None
    ref_images: tuple[bytes, ...]
    ref_videos: tuple[bytes, ...]
    ref_audios: tuple[bytes, ...]
    cfg_audio_override: float = -1.0
    audio_mode: str = DEFAULT_AUDIO_MODE
    normalize_lufs: float = 0.0
    quality_gate: bool = False
    max_retries: int = DEFAULT_QUALITY_GATE_RETRIES
    reject_on_gate_fail: bool = False


def _parse_int_bounded(raw: Any, default: int, lo: int, hi: int, label: str) -> int:
    if raw is None:
        return default
    if isinstance(raw, bool):
        raise BadRequestError(f"Invalid numeric parameter {label}: {raw!r}")
    try:
        val = int(raw)
    except (TypeError, ValueError) as exc:
        raise BadRequestError(f"Invalid numeric parameter {label}: {exc}") from exc
    return max(lo, min(hi, val))


def _parse_float_bounded(raw: Any, default: float, lo: float, hi: float, label: str) -> float:
    if raw is None:
        return default
    if isinstance(raw, bool):
        raise BadRequestError(f"Invalid numeric parameter {label}: {raw!r}")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise BadRequestError(f"Invalid numeric parameter {label}: {exc}") from exc
    if not math.isfinite(val):
        raise BadRequestError(f"Invalid numeric parameter {label}: must be finite, got {raw!r}")
    return max(lo, min(hi, val))


def _snap_dim(raw: Any, default: int) -> int:
    if isinstance(raw, bool):
        raise BadRequestError(f"Invalid dimension: {raw!r}")
    try:
        v = int(raw) if raw is not None else default
    except (TypeError, ValueError) as exc:
        raise BadRequestError(f"Invalid dimension: {raw!r}") from exc
    v = max(MIN_DIM_PX, min(MAX_DIM_PX, v))
    return max(MIN_DIM_PX, round(v / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)


def _snap_frames(raw: Any) -> int:
    if isinstance(raw, bool):
        raise BadRequestError(f"Invalid length: {raw!r}")
    try:
        v = int(raw) if raw is not None else DEFAULT_FRAMES
    except (TypeError, ValueError) as exc:
        raise BadRequestError(f"Invalid length: {raw!r}") from exc
    v = max(MIN_FRAMES, min(MAX_FRAMES, v))
    rem = (v - FRAME_GRID_BASE) % FRAME_GRID_STEP
    if rem != 0:
        v += FRAME_GRID_STEP - rem
    return min(MAX_FRAMES, v)


def _decode_b64_blob(raw: Any, label: str, max_bytes: int) -> bytes:
    if not isinstance(raw, str) or not raw.strip():
        raise BadRequestError(f"{label} must be a non-empty base64 string")
    try:
        data = base64.b64decode(raw, validate=True)
    except Exception as exc:
        raise BadRequestError(f"Invalid base64 in {label}") from exc
    if not data or len(data) > max_bytes:
        raise BadRequestError(f"{label} size {len(data)} exceeds limit {max_bytes}")
    return data


def _check_image_magic(data: bytes, label: str) -> bytes:
    is_png = data.startswith(b"\x89PNG\r\n\x1a\n")
    is_jpg = data.startswith(b"\xff\xd8\xff")
    is_webp = len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    if not (is_png or is_jpg or is_webp):
        raise BadRequestError(f"{label} is not a valid PNG/JPEG/WebP image")
    return data


def _image_ext(data: bytes) -> str:
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return ".png"


def _parse_bool_flag(raw: Any, label: str) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off", ""):
            return False
    raise BadRequestError(f"Invalid boolean flag {label}: {raw!r}")


def validate_generate_payload(payload: dict[str, Any]) -> GenerateRequest:
    if not isinstance(payload, dict):
        raise BadRequestError("JSON body must be an object")

    mode = str(payload.get("mode", "fl2va")).strip().lower()
    if mode not in VALID_MODES:
        raise BadRequestError(f"Unsupported mode {mode!r}; expected one of {sorted(VALID_MODES)}")

    profile = str(payload.get("profile", DEFAULT_PROFILE)).strip()
    if profile not in VALID_PROFILES:
        raise BadRequestError(f"Unsupported profile {profile!r}; expected one of {sorted(VALID_PROFILES)}")

    tier = str(payload.get("tier", DEFAULT_TIER)).strip()
    if tier not in VALID_TIERS:
        raise BadRequestError(f"Unsupported tier {tier!r}; expected one of {sorted(VALID_TIERS)}")

    pos = payload.get("positive_prompt")
    if not isinstance(pos, str) or not pos.strip():
        raise BadRequestError("positive_prompt must be a non-empty string")
    if len(pos) > MAX_PROMPT_CHARS:
        raise BadRequestError(f"positive_prompt exceeds {MAX_PROMPT_CHARS} chars")

    neg_raw = payload.get("negative_prompt")
    if neg_raw is None:
        neg = DEFAULT_NEGATIVE_PROMPT
    elif isinstance(neg_raw, str):
        neg = neg_raw[:MAX_PROMPT_CHARS]
    else:
        raise BadRequestError("negative_prompt must be a string")

    ref_img_size = str(payload.get("ref_image_size", DEFAULT_REF_IMAGE_SIZE)).strip().lower()
    if ref_img_size not in VALID_REF_IMAGE_SIZES:
        raise BadRequestError(f"Unsupported ref_image_size {ref_img_size!r}")

    seed = _parse_int_bounded(payload.get("seed"), DEFAULT_SEED, 0, MAX_SEED, "seed")
    steps_ov = _parse_int_bounded(payload.get("steps_override"), 0, 0, MAX_STEPS_OVERRIDE, "steps_override")
    cfg_ov = _parse_float_bounded(payload.get("cfg_video_override"), 0.0, 0.0, MAX_CFG_OVERRIDE, "cfg_video_override")
    cfg_a_ov = _parse_float_bounded(
        payload.get("cfg_audio_override"), MIN_CFG_AUDIO_OVERRIDE, MIN_CFG_AUDIO_OVERRIDE, MAX_CFG_OVERRIDE, "cfg_audio_override"
    )
    audio_mode = str(payload.get("audio_mode", DEFAULT_AUDIO_MODE)).strip().lower()
    if audio_mode not in VALID_AUDIO_MODES:
        raise BadRequestError(f"Unsupported audio_mode {audio_mode!r}; expected one of {sorted(VALID_AUDIO_MODES)}")
    raw_lufs = payload.get("normalize_lufs")
    if raw_lufs is None:
        norm_lufs = 0.0
    else:
        if isinstance(raw_lufs, bool):
            raise BadRequestError(f"Invalid numeric parameter normalize_lufs: {raw_lufs!r}")
        try:
            norm_lufs = float(raw_lufs)
        except (TypeError, ValueError) as exc:
            raise BadRequestError(f"Invalid numeric parameter normalize_lufs: {exc}") from exc
        if not math.isfinite(norm_lufs) or norm_lufs < MIN_NORMALIZE_LUFS or norm_lufs > MAX_NORMALIZE_LUFS:
            raise BadRequestError(
                f"normalize_lufs must be finite in [{MIN_NORMALIZE_LUFS}, {MAX_NORMALIZE_LUFS}], got {raw_lufs!r}"
            )
    eta_ov = _parse_float_bounded(payload.get("eta_override"), -1.0, MIN_ETA_OVERRIDE, MAX_ETA_OVERRIDE, "eta_override")

    width = _snap_dim(payload.get("width"), DEFAULT_W)
    height = _snap_dim(payload.get("height"), DEFAULT_H)
    length = _snap_frames(payload.get("length"))

    raw_qg = payload.get("quality_gate")
    quality_gate = (length >= QUALITY_GATE_MIN_FRAMES) if raw_qg is None else _parse_bool_flag(raw_qg, "quality_gate")
    raw_retries = payload.get("max_retries", DEFAULT_QUALITY_GATE_RETRIES)
    if isinstance(raw_retries, bool):
        raise BadRequestError(f"Invalid max_retries: {raw_retries!r}")
    try:
        max_retries = int(raw_retries)
    except (TypeError, ValueError) as exc:
        raise BadRequestError(f"Invalid max_retries: {exc}") from exc
    if max_retries < 0 or max_retries > MAX_QUALITY_GATE_RETRIES:
        raise BadRequestError(f"max_retries must be in [0, {MAX_QUALITY_GATE_RETRIES}], got {max_retries}")
    raw_rej = payload.get("reject_on_gate_fail")
    reject_on_gate_fail = False if raw_rej is None else _parse_bool_flag(raw_rej, "reject_on_gate_fail")

    first_frame = (
        _check_image_magic(_decode_b64_blob(payload["first_frame_b64"], "first_frame_b64", MAX_IMAGE_BYTES), "first_frame_b64")
        if payload.get("first_frame_b64")
        else None
    )
    last_frame = (
        _check_image_magic(_decode_b64_blob(payload["last_frame_b64"], "last_frame_b64", MAX_IMAGE_BYTES), "last_frame_b64")
        if payload.get("last_frame_b64")
        else None
    )

    def _decode_list(key: str, max_count: int, max_bytes: int, is_img: bool = False) -> tuple[bytes, ...]:
        items = payload.get(key)
        if items is None:
            return ()
        if not isinstance(items, list):
            raise BadRequestError(f"{key} must be a list")
        if len(items) > max_count:
            raise BadRequestError(f"{key} has {len(items)} items (max {max_count})")
        out: list[bytes] = []
        for idx, item in enumerate(items, 1):
            blob = _decode_b64_blob(item, f"{key}[{idx}]", max_bytes)
            if is_img:
                _check_image_magic(blob, f"{key}[{idx}]")
            out.append(blob)
        return tuple(out)

    ref_images = _decode_list("ref_images_b64", MAX_REF_IMAGES, MAX_IMAGE_BYTES, is_img=True)
    ref_videos = _decode_list("ref_videos_b64", MAX_REF_VIDEOS, MAX_VIDEO_BYTES, is_img=False)
    ref_audios = _decode_list("ref_audios_b64", MAX_REF_AUDIOS, MAX_AUDIO_BYTES, is_img=False)

    stack_mode = "ref2va" if mode == "ref2va" else "fl2va"
    return GenerateRequest(
        mode=mode,
        stack_mode=stack_mode,
        profile=profile,
        tier=tier,
        width=width,
        height=height,
        length=length,
        seed=seed,
        positive_prompt=pos.strip(),
        negative_prompt=neg.strip(),
        ref_image_size=ref_img_size,
        steps_override=steps_ov,
        cfg_video_override=cfg_ov,
        cfg_audio_override=cfg_a_ov,
        audio_mode=audio_mode,
        normalize_lufs=norm_lufs,
        eta_override=eta_ov,
        first_frame=first_frame,
        last_frame=last_frame,
        ref_images=ref_images,
        ref_videos=ref_videos,
        ref_audios=ref_audios,
        quality_gate=quality_gate,
        max_retries=max_retries,
        reject_on_gate_fail=reject_on_gate_fail,
    )


def format_h3_positive_prompt(
    prompt: str,
    *,
    mode: str,
    has_first_frame: bool,
    has_last_frame: bool,
) -> str:
    """Wrap plain fl2va/t2va prompts in MiniMax H3's native multimodal schema (preserves structured prompts verbatim)."""
    body = prompt.strip()
    if mode == "ref2va" or STRUCTURED_PROMPT_MARKER in body:
        return body
    shot_line = body if body.startswith("[Shot") else f"[Shot 1] {body}"
    sections: list[str] = []
    if mode == "fl2va" and has_first_frame and has_last_frame and "<Picture 1>" not in body:
        sections.append(FL2VA_FIRST_LAST_FRAME_PREFIX)
    elif mode == "fl2va" and has_first_frame and "<Picture 1>" not in body:
        sections.append(FL2VA_FIRST_FRAME_PREFIX)
    sections.append(f"{STRUCTURED_PROMPT_MARKER}\n{shot_line}")
    has_speech = bool(SPEECH_CUE_RE.search(body))
    has_music = bool(MUSIC_CUE_RE.search(body))
    sections.append(f"overall_soundscape:\n{DIALOGUE_SOUNDSCAPE if has_speech else DEFAULT_SOUNDSCAPE}")
    sections.append(f"non_diegetic_music:\n{MUSIC_SCORE_DEFAULT if has_music else 'N/A'}")
    return "\n\n".join(sections)


def build_comfy_graph(
    req: GenerateRequest,
    staged: dict[str, Any],
    output_prefix: str,
    allow_ckpt_switch: bool,
) -> dict[str, Any]:
    """Build a strictly hardcoded ComfyUI API graph targeting local TTMiniMaxH3 nodes."""
    graph: dict[str, Any] = {
        "1": {
            "class_type": "TTMiniMaxH3StackLoader",
            "inputs": {
                "mode": MODE_KEY_TO_LABEL[req.stack_mode],
                "profile": PROFILE_KEY_TO_LABEL[req.profile],
                "canvas": CUSTOM_CANVAS_LABEL,
                "duration": CUSTOM_DURATION_LABEL,
                "auto_switch_ckpt": bool(allow_ckpt_switch),
                "custom_width": req.width,
                "custom_height": req.height,
                "custom_frames": req.length,
            },
        },
        "6": {
            "class_type": "TTMiniMaxH3CinemaSampler",
            "inputs": {
                "model": ["1", 0],
                "positive": ["4", 0],
                "negative": ["5", 0],
                "tier": TIER_KEY_TO_LABEL[req.tier],
                "seed": req.seed,
                "steps_override": req.steps_override,
                "cfg_video_override": req.cfg_video_override,
                "cfg_audio_override": req.cfg_audio_override,
                "eta_override": req.eta_override,
                "audio_mode": req.audio_mode,
            },
        },
        "7": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["6", 0],
                "guider": ["6", 1],
                "sampler": ["6", 2],
                "sigmas": ["6", 3],
                "latent_image": ["4", 1],
            },
        },
        "8": {
            "class_type": "TTMiniMaxH3DecodeAV",
            "inputs": {
                "samples": ["7", 0],
                "video_vae": ["1", 2],
                "audio_vae": ["1", 3],
                "fps": DEFAULT_FPS,
                "normalize_lufs": req.normalize_lufs,
            },
        },
        "11": {
            "class_type": "SaveVideo",
            "inputs": {"video": ["8", 0], "filename_prefix": output_prefix, "format": "auto", "codec": "auto"},
        },
    }

    next_id = 20
    if req.mode == "ref2va":
        ref_inputs: dict[str, Any] = {}
        for idx, fname in enumerate(staged.get("ref_images", [])):
            nid = str(next_id)
            next_id += 1
            graph[nid] = {"class_type": "LoadImage", "inputs": {"image": fname}}
            ref_inputs[f"ref_images.ref_image_{idx}"] = [nid, 0]
        for idx, fname in enumerate(staged.get("ref_videos", [])):
            vid_id = str(next_id)
            gvc_id = str(next_id + 1)
            next_id += 2
            graph[vid_id] = {"class_type": "LoadVideo", "inputs": {"file": fname}}
            graph[gvc_id] = {"class_type": "GetVideoComponents", "inputs": {"video": [vid_id, 0]}}
            ref_inputs[f"ref_videos.ref_video_{idx}"] = [gvc_id, 0]
        for idx, fname in enumerate(staged.get("ref_audios", [])):
            aid = str(next_id)
            next_id += 1
            graph[aid] = {"class_type": "LoadAudio", "inputs": {"audio": fname}}
            ref_inputs[f"ref_audios.ref_audio_{idx}"] = [aid, 0]

        for nid, prompt_txt in (("4", req.positive_prompt), ("5", req.negative_prompt)):
            inputs = {
                "clip": ["1", 1],
                "vae": ["1", 2],
                "audio_vae": ["1", 3],
                "prompt": prompt_txt,
                "width": ["1", 4],
                "height": ["1", 5],
                "length": ["1", 6],
                "ref_image_size": req.ref_image_size,
            }
            # Keep reference anchors on both Positive and Negative (blind-eye 5/6 winner: R-H3-4C-FLOOR6-BLIND-PICK-2026-12-25).
            inputs.update(ref_inputs)
            graph[nid] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": inputs}
    else:
        kf_inputs: dict[str, Any] = {}
        if req.mode == "fl2va" and staged.get("first_frame"):
            nid = str(next_id)
            next_id += 1
            graph[nid] = {"class_type": "LoadImage", "inputs": {"image": staged["first_frame"]}}
            kf_inputs["first_frame"] = [nid, 0]
        if req.mode == "fl2va" and staged.get("last_frame"):
            nid = str(next_id)
            next_id += 1
            graph[nid] = {"class_type": "LoadImage", "inputs": {"image": staged["last_frame"]}}
            kf_inputs["last_frame"] = [nid, 0]

        pos_prompt_fmt = format_h3_positive_prompt(
            req.positive_prompt,
            mode=req.mode,
            has_first_frame=bool(kf_inputs.get("first_frame")),
            has_last_frame=bool(kf_inputs.get("last_frame")),
        )
        for nid, prompt_txt in (("4", pos_prompt_fmt), ("5", req.negative_prompt)):
            inputs = {
                "clip": ["1", 1],
                "vae": ["1", 2],
                "prompt": prompt_txt,
                "width": ["1", 4],
                "height": ["1", 5],
                "length": ["1", 6],
            }
            # Keep first/last keyframes on both Positive and Negative so APG/CFG guides motion rather than freezing
            # toward frame 0 (blind-eye 5/6 winner: R-H3-4C-FLOOR6-BLIND-PICK-2026-12-25).
            inputs.update(kf_inputs)
            graph[nid] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": inputs}

    return graph


def _safe_write_staged(root_dir: Path, filename: str, data: bytes) -> Path:
    root = root_dir.resolve()
    target = (root / filename).resolve()
    if not target.is_relative_to(root) or not target.name.startswith(TEMP_PREFIX):
        raise ValueError(f"Unsafe staged path rejected: {target}")
    target.write_bytes(data)
    return target


def _safe_read_under(root_dir: Path, subfolder: str, filename: str) -> bytes | None:
    if not filename or not filename.startswith(TEMP_PREFIX):
        return None
    if "/" in filename or "\\" in filename or "\x00" in filename or "\x00" in subfolder:
        return None
    sub_parts = Path(subfolder).parts if subfolder else ()
    if any(p in ("", ".", "..", "/") for p in sub_parts) or Path(subfolder).is_absolute():
        return None
    root = root_dir.resolve()
    cur = root
    for part in sub_parts:
        cur = cur / part
        if os.path.islink(cur):
            return None
    raw_path = cur / filename
    if os.path.islink(raw_path):
        return None
    try:
        resolved = raw_path.resolve(strict=True)
    except OSError:
        return None
    if not resolved.is_relative_to(root):
        return None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(raw_path, flags)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_RESPONSE_MP4_BYTES:
            os.close(fd)
            return None
        if not os.path.samefile(fd, resolved):
            os.close(fd)
            return None
        with os.fdopen(fd, "rb") as fh:
            data = fh.read(MAX_RESPONSE_MP4_BYTES + 1)
            return data if len(data) <= MAX_RESPONSE_MP4_BYTES else None
    except OSError:
        try:
            os.close(fd)
        except OSError:
            pass
        return None


def _safe_unlink_under(root_dir: Path, subfolder: str, filename: str) -> None:
    if not filename or not filename.startswith(TEMP_PREFIX):
        return
    root = root_dir.resolve()
    candidate = (root / subfolder / filename).resolve() if subfolder else (root / filename).resolve()
    if candidate.is_relative_to(root) and candidate.is_file():
        try:
            candidate.unlink()
        except OSError:
            pass


def _http_get_json(url: str, timeout_s: float) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read()
            if not raw or not raw.strip():
                return {}
            return json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"ComfyUI HTTP {exc.code} at {url}: {body}") from exc


def _resolve_gate_python() -> str:
    env_py = (os.environ.get("H3_GATE_PYTHON") or "").strip()
    if env_py and os.path.isfile(env_py):
        return env_py
    for cand in DEFAULT_GATE_PYTHON_CANDIDATES:
        if os.path.isfile(cand):
            return cand
    return sys.executable


def _run_gate_script_json(script_name: str, mp4_path: Path) -> dict[str, Any]:
    gate_script = Path(__file__).resolve().parent / script_name
    if not gate_script.is_file():
        raise FileNotFoundError(f"Gate script missing: {gate_script}")
    gate_py = _resolve_gate_python()
    proc = subprocess.run(
        [gate_py, str(gate_script), str(mp4_path), "--json"],
        capture_output=True,
        text=True,
        timeout=GATE_SUBPROC_TIMEOUT_S,
    )
    if proc.returncode not in (0, 1):
        raise RuntimeError(f"{script_name} subprocess failed (rc={proc.returncode}): {proc.stderr.strip()}")
    records = json.loads(proc.stdout)
    if not isinstance(records, list) or not records or not isinstance(records[0], dict):
        raise RuntimeError(f"Unexpected {script_name} --json output: {proc.stdout[:GATE_OUTPUT_PREVIEW_CHARS]}")
    return records[0]


def _default_gate_eval_mp4(mp4_bytes: bytes) -> dict[str, Any]:
    """Evaluate every decoded frame + audio track of MP4 bytes with h3_frame_gate + h3_audio_gate."""
    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    with tempfile.TemporaryDirectory(prefix="h3gate_") as td:
        mp4_path = Path(td) / "clip.mp4"
        mp4_path.write_bytes(mp4_bytes)
        try:
            import h3_frame_gate as fg

            rep, _frames = fg.evaluate_media_file(mp4_path)
            result = rep.to_summary_dict()
        except ImportError:
            result = _run_gate_script_json("h3_frame_gate.py", mp4_path)

        audio_summary: dict[str, Any] | None = None
        audio_error: str | None = None
        try:
            import h3_audio_gate as ag

            a_rep, _wf = ag.evaluate_media_file(mp4_path)
            audio_summary = a_rep.to_summary_dict()
        except ImportError:
            audio_script = Path(__file__).resolve().parent / "h3_audio_gate.py"
            if audio_script.is_file():
                try:
                    audio_summary = _run_gate_script_json("h3_audio_gate.py", mp4_path)
                except Exception as exc:
                    audio_error = f"audio_gate_error:{type(exc).__name__}:{exc}"
        except Exception as exc:
            audio_error = f"audio_gate_error:{type(exc).__name__}:{exc}"

        if audio_error is not None:
            print(f"[h3-video-api] WARN: {audio_error}", flush=True)
            result["passed"] = False
            existing = list(result.get("failures") or [])
            existing.append(audio_error[:COMFY_ERROR_MAX_CHARS])
            result["failures"] = existing
        elif audio_summary is not None:
            result["audio_gate"] = audio_summary
            if not audio_summary.get("passed", True):
                result["passed"] = False
                existing = list(result.get("failures") or [])
                existing.extend(f"audio:{f}" for f in (audio_summary.get("failures") or ()))
                result["failures"] = existing
        return result


def _derive_retry_seed(initial_seed: int, attempt_idx: int) -> int:
    if attempt_idx == 0:
        return int(initial_seed)
    return int((int(initial_seed) + attempt_idx * RETRY_SEED_STRIDE) % SEED_MODULUS)


class _JobCancelledError(Exception):
    """Raised when an async video job is cancelled by the client mid-render."""


def _decode_ws_frame_from_bytes(buf: bytes) -> tuple[int, bytes]:
    """Decode a single RFC 6455 WebSocket frame from raw bytes (server->client unmasked or masked)."""
    if len(buf) < 2:
        raise ValueError("Truncated WebSocket header")
    b0, b1 = buf[0], buf[1]
    opcode = b0 & WS_OP_MASK
    masked = bool(b1 & WS_MASK_BIT)
    plen = b1 & WS_LEN_MASK
    off = 2
    if plen == WS_LEN_EXT16:
        if len(buf) < off + 2:
            raise ValueError("Truncated WebSocket 16-bit length")
        plen = struct.unpack("!H", buf[off : off + 2])[0]
        off += 2
    elif plen == WS_LEN_EXT64:
        if len(buf) < off + WS_EXT64_BYTES:
            raise ValueError("Truncated WebSocket 64-bit length")
        plen = struct.unpack("!Q", buf[off : off + WS_EXT64_BYTES])[0]
        off += WS_EXT64_BYTES
    if plen > WS_MAX_FRAME_BYTES:
        raise ValueError(f"WebSocket frame too large: {plen}")
    mask_key = b""
    if masked:
        if len(buf) < off + WS_MASK_KEY_BYTES:
            raise ValueError("Truncated WebSocket mask key")
        mask_key = buf[off : off + WS_MASK_KEY_BYTES]
        off += WS_MASK_KEY_BYTES
    if len(buf) < off + plen:
        raise ValueError("Truncated WebSocket payload")
    payload = buf[off : off + plen]
    if masked:
        payload = bytes(b ^ mask_key[i & WS_MASK_INDEX_MASK] for i, b in enumerate(payload))
    return opcode, payload


def _ws_read_exact(
    sock: socket.socket,
    n: int,
    stop_event: threading.Event,
    rx_buf: bytearray | None = None,
) -> bytes | None:
    chunks: list[bytes] = []
    got = 0
    if rx_buf:
        take = min(n, len(rx_buf))
        chunks.append(bytes(rx_buf[:take]))
        del rx_buf[:take]
        got += take
    while got < n:
        if stop_event.is_set():
            return None
        try:
            c = sock.recv(n - got)
        except socket.timeout:
            continue
        except OSError:
            return None
        if not c:
            return None
        chunks.append(c)
        got += len(c)
    return b"".join(chunks)


def _ws_drain_exact(
    sock: socket.socket,
    n: int,
    stop_event: threading.Event,
    rx_buf: bytearray | None = None,
) -> bool:
    rem = int(n)
    if rx_buf and rem > 0:
        take = min(rem, len(rx_buf))
        del rx_buf[:take]
        rem -= take
    while rem > 0:
        if stop_event.is_set():
            return False
        try:
            c = sock.recv(min(WS_DRAIN_CHUNK_BYTES, rem))
        except socket.timeout:
            continue
        except OSError:
            return False
        if not c:
            return False
        rem -= len(c)
    return True


def _ws_read_frame_ex(
    sock: socket.socket,
    stop_event: threading.Event,
    rx_buf: bytearray | None = None,
) -> tuple[bool, int, bytes | None] | None:
    """Read one RFC 6455 frame returning (fin, opcode, payload_or_None_if_oversized_skipped)."""
    hdr = _ws_read_exact(sock, 2, stop_event, rx_buf)
    if hdr is None:
        return None
    b0, b1 = hdr[0], hdr[1]
    fin = bool(b0 & WS_FIN_MASK)
    opcode = b0 & WS_OP_MASK
    masked = bool(b1 & WS_MASK_BIT)
    plen = b1 & WS_LEN_MASK
    if plen == WS_LEN_EXT16:
        ext = _ws_read_exact(sock, 2, stop_event, rx_buf)
        if ext is None:
            return None
        plen = struct.unpack("!H", ext)[0]
    elif plen == WS_LEN_EXT64:
        ext = _ws_read_exact(sock, WS_EXT64_BYTES, stop_event, rx_buf)
        if ext is None:
            return None
        plen = struct.unpack("!Q", ext)[0]
    mask_key = b""
    if masked:
        mk = _ws_read_exact(sock, WS_MASK_KEY_BYTES, stop_event, rx_buf)
        if mk is None:
            return None
        mask_key = mk
    if plen > WS_MAX_FRAME_BYTES:
        if plen > WS_MAX_DISCARD_BYTES:
            return None
        if not _ws_drain_exact(sock, plen, stop_event, rx_buf):
            return None
        return fin, opcode, None
    payload = _ws_read_exact(sock, plen, stop_event, rx_buf) if plen > 0 else b""
    if payload is None:
        return None
    if masked:
        payload = bytes(b ^ mask_key[i & WS_MASK_INDEX_MASK] for i, b in enumerate(payload))
    return fin, opcode, payload


def _ws_read_frame(
    sock: socket.socket,
    stop_event: threading.Event,
    rx_buf: bytearray | None = None,
) -> tuple[int, bytes] | None:
    res = _ws_read_frame_ex(sock, stop_event, rx_buf)
    if res is None or res[2] is None:
        return None
    return res[1], res[2]


class _ComfyWsProgressMonitor:
    """Pure-stdlib RFC 6455 WebSocket listener forwarding ComfyUI progress events for a single prompt_id."""

    def __init__(
        self,
        comfy_url: str,
        client_id: str,
        on_progress: Callable[[int | None, int | None, str | None, bool], None],
        wakeup_event: threading.Event | None = None,
    ) -> None:
        self._comfy_url = comfy_url
        self._client_id = client_id
        self._on_progress = on_progress
        self._wakeup = wakeup_event
        self._prompt_id: str | None = None
        self._stop = threading.Event()
        self._sock: socket.socket | None = None
        self._rx_buf = bytearray()
        self._thread: threading.Thread | None = None
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return bool(self._connected and self._thread is not None and self._thread.is_alive())

    def set_prompt_id(self, prompt_id: str) -> None:
        self._prompt_id = str(prompt_id)

    def start(self) -> None:
        parsed = urllib.parse.urlparse(self._comfy_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (WS_DEFAULT_HTTPS_PORT if parsed.scheme == "https" else WS_DEFAULT_HTTP_PORT)
        if parsed.scheme not in ("http", "ws"):
            return
        sock: socket.socket | None = None
        try:
            sock = socket.create_connection((host, port), timeout=WS_CONNECT_TIMEOUT_S)
            key = base64.b64encode(os.urandom(WS_KEY_NONCE_BYTES)).decode("ascii")
            qs = urllib.parse.urlencode({"clientId": self._client_id})
            req = (
                f"GET /ws?{qs} HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {key}\r\n"
                "Sec-WebSocket-Version: 13\r\n\r\n"
            ).encode("ascii")
            sock.sendall(req)
            resp = b""
            while b"\r\n\r\n" not in resp and len(resp) < WS_HANDSHAKE_MAX_BYTES:
                c = sock.recv(WS_HANDSHAKE_CHUNK_BYTES)
                if not c:
                    break
                resp += c
            if b"\r\n\r\n" not in resp:
                sock.close()
                return
            hdr_bytes, leftover = resp.split(b"\r\n\r\n", 1)
            expected_accept = base64.b64encode(
                hashlib.sha1((key + WS_MAGIC_GUID).encode("ascii")).digest()
            ).decode("ascii")
            if b" 101 " not in hdr_bytes.split(b"\r\n", 1)[0] or expected_accept.encode("ascii") not in hdr_bytes:
                sock.close()
                return
            self._rx_buf = bytearray(leftover)
            sock.settimeout(WS_READ_TIMEOUT_S)
            self._sock = sock
            self._connected = True
            self._thread = threading.Thread(target=self._loop, name=f"h3-ws-{self._client_id[:8]}", daemon=True)
            self._thread.start()
        except Exception:
            self._connected = False
            if sock is not None and self._sock is None:
                try:
                    sock.close()
                except OSError:
                    pass
            if self._sock is not None:
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None

    def _loop(self) -> None:
        sock = self._sock
        if sock is None:
            return
        frag_buf: bytearray | None = None
        frag_oversized = False
        try:
            while not self._stop.is_set():
                frame = _ws_read_frame_ex(sock, self._stop, self._rx_buf)
                if frame is None:
                    break
                fin, opcode, payload = frame
                if opcode == WS_OPCODE_CLOSE:
                    break
                if opcode == WS_OPCODE_PING:
                    if payload is None:
                        continue
                    mk = os.urandom(WS_MASK_KEY_BYTES)
                    pl = payload[:WS_PONG_MAX_PAYLOAD]
                    masked_pl = bytes(b ^ mk[i & WS_MASK_INDEX_MASK] for i, b in enumerate(pl))
                    try:
                        sock.sendall(bytes([WS_FIN_MASK | WS_OPCODE_PONG, WS_MASK_BIT | len(pl)]) + mk + masked_pl)
                    except OSError:
                        break
                    continue
                if opcode == WS_OPCODE_PONG:
                    continue
                if opcode == WS_OPCODE_TEXT:
                    if payload is None:
                        frag_buf = None
                        frag_oversized = not fin
                        continue
                    if not fin:
                        frag_buf = bytearray(payload)
                        frag_oversized = False
                        continue
                    msg_bytes = payload
                elif opcode == WS_OPCODE_CONT:
                    if frag_oversized or frag_buf is None or payload is None:
                        if fin:
                            frag_buf = None
                            frag_oversized = False
                        continue
                    if len(frag_buf) + len(payload) > WS_MAX_FRAME_BYTES:
                        frag_buf = None
                        frag_oversized = not fin
                        continue
                    frag_buf.extend(payload)
                    if not fin:
                        continue
                    msg_bytes = bytes(frag_buf)
                    frag_buf = None
                else:
                    if not fin:
                        frag_buf = None
                        frag_oversized = True
                    continue
                try:
                    ev = json.loads(msg_bytes.decode("utf-8"))
                except Exception:
                    continue
                if not isinstance(ev, dict):
                    continue
                etype = ev.get("type")
                data = ev.get("data") or {}
                if not isinstance(data, dict):
                    continue
                target_pid = self._prompt_id
                if target_pid is None:
                    continue
                ev_pid = data.get("prompt_id")
                if ev_pid is not None and str(ev_pid) != target_pid:
                    continue
                if etype == "progress":
                    try:
                        v = int(data.get("value", 0))
                        m = int(data.get("max", 0))
                    except (TypeError, ValueError):
                        continue
                    self._on_progress(v, m, None, False)
                elif etype == "executing":
                    node_id = data.get("node")
                    if node_id is not None:
                        stage = COMFY_NODE_STAGES.get(str(node_id), f"Node {node_id}")
                        self._on_progress(None, None, stage, False)
                    elif self._wakeup is not None:
                        self._wakeup.set()
                elif etype == "execution_interrupted":
                    if ev_pid is None or str(ev_pid) != target_pid:
                        continue
                    self._on_progress(None, None, "Cancelled", True)
                    if self._wakeup is not None:
                        self._wakeup.set()
                    break
        finally:
            self._connected = False
            try:
                sock.close()
            except OSError:
                pass

    def stop(self) -> None:
        self._stop.set()
        if self._sock is not None:
            try:
                self._sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                self._sock.close()
            except OSError:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=WS_THREAD_JOIN_TIMEOUT_S)


def _cancel_comfy_prompt(base_url: str, prompt_id: str, *, interrupt_if_queue_unavailable: bool = False) -> None:
    """Safely cancel a specific ComfyUI prompt: delete from pending queue and ONLY interrupt if THIS prompt is running."""
    pid = str(prompt_id or "").strip()
    if not pid:
        return
    base = base_url.rstrip("/")
    try:
        _http_post_json(f"{base}/api/queue", {"delete": [pid]}, HTTP_CLIENT_TIMEOUT_S)
    except Exception as exc:
        print(f"[h3-video-api] WARN: comfy queue delete failed for {pid} ({exc})", flush=True)
    should_interrupt = False
    try:
        q = _http_get_json(f"{base}/api/queue", HEALTH_TIMEOUT_S)
        running = q.get("queue_running") or []
        should_interrupt = any(
            isinstance(item, (list, tuple)) and len(item) >= 2 and str(item[1]) == pid
            for item in running
        )
    except Exception:
        should_interrupt = bool(interrupt_if_queue_unavailable)
    if should_interrupt:
        try:
            _http_post_json(f"{base}/api/interrupt", {}, HTTP_CLIENT_TIMEOUT_S)
        except Exception as exc:
            print(f"[h3-video-api] WARN: comfy interrupt failed for {pid} ({exc})", flush=True)


def _format_comfy_execution_error(messages: Any) -> str:
    """Extract concise, bounded ComfyUI execution error text (never dump raw multi-KB PyTorch tensor reprs)."""
    if isinstance(messages, list):
        for item in reversed(messages):
            if isinstance(item, (list, tuple)) and len(item) >= 2 and item[0] == "execution_error" and isinstance(item[1], dict):
                info = item[1]
                node_type = str(info.get("node_type") or info.get("node_id") or "")
                exc_type = str(info.get("exception_type") or "Error")
                exc_msg = str(info.get("exception_message") or "").strip()
                parts = [p for p in (node_type, f"{exc_type}: {exc_msg}" if exc_msg else exc_type) if p]
                return " | ".join(parts)[:COMFY_ERROR_MAX_CHARS]
    return str(messages)[:COMFY_ERROR_MAX_CHARS]


def _prompt_in_comfy_queue(queue_obj: dict[str, Any], prompt_id: str) -> bool:
    for bucket in ("queue_running", "queue_pending"):
        for item in queue_obj.get(bucket) or ():
            if isinstance(item, (list, tuple)) and len(item) >= 2 and str(item[1]) == prompt_id:
                return True
    return False


def _run_comfy_attempt(
    cfg: GatewayConfig,
    req: GenerateRequest,
    staged_names: dict[str, Any],
    job_id: str,
    seed: int,
    attempt_idx: int,
    *,
    cancel_event: threading.Event | None = None,
    on_prompt_id: Callable[[str], None] | None = None,
    on_progress: Callable[[int | None, int | None, str | None], None] | None = None,
) -> bytes:
    """Dispatch one ComfyUI render attempt, read MP4 bytes safely, and unlink its temp output immediately."""
    out_subfolder = ""
    out_filename = ""
    ws_mon: _ComfyWsProgressMonitor | None = None
    ws_wakeup = threading.Event()
    prompt_id: str | None = None
    try:
        if cancel_event is not None and cancel_event.is_set():
            raise _JobCancelledError("Job cancelled before ComfyUI submission")
        att_req = (
            req
            if int(seed) == int(req.seed)
            else GenerateRequest(
                mode=req.mode,
                stack_mode=req.stack_mode,
                profile=req.profile,
                tier=req.tier,
                width=req.width,
                height=req.height,
                length=req.length,
                seed=int(seed),
                positive_prompt=req.positive_prompt,
                negative_prompt=req.negative_prompt,
                ref_image_size=req.ref_image_size,
                steps_override=req.steps_override,
                cfg_video_override=req.cfg_video_override,
                cfg_audio_override=req.cfg_audio_override,
                audio_mode=req.audio_mode,
                normalize_lufs=req.normalize_lufs,
                eta_override=req.eta_override,
                first_frame=req.first_frame,
                last_frame=req.last_frame,
                ref_images=req.ref_images,
                ref_videos=req.ref_videos,
                ref_audios=req.ref_audios,
                quality_gate=req.quality_gate,
                max_retries=req.max_retries,
                reject_on_gate_fail=req.reject_on_gate_fail,
            )
        )
        suffix = "" if attempt_idx == 0 else f"_a{attempt_idx}"
        output_prefix = f"video/{TEMP_PREFIX}{job_id}{suffix}"
        graph = build_comfy_graph(att_req, staged_names, output_prefix, cfg.allow_ckpt_switch)
        base = cfg.comfy_url.rstrip("/")
        client_id = f"h3api_{job_id}_{attempt_idx}"
        ws_interrupted = [False]
        if on_progress is not None:
            def _ws_cb(val: int | None, mx: int | None, stg: str | None, intr: bool) -> None:
                if intr:
                    ws_interrupted[0] = True
                on_progress(val, mx, stg)

            ws_mon = _ComfyWsProgressMonitor(base, client_id, _ws_cb, wakeup_event=ws_wakeup)
            ws_mon.start()
        queued = _http_post_json(f"{base}/api/prompt", {"prompt": graph, "client_id": client_id}, HTTP_CLIENT_TIMEOUT_S)
        prompt_id = str(queued.get("prompt_id") or "")
        if not prompt_id:
            raise RuntimeError(f"ComfyUI rejected prompt: {queued}")
        if ws_mon is not None:
            ws_mon.set_prompt_id(prompt_id)
        if on_prompt_id is not None:
            on_prompt_id(prompt_id)

        deadline = time.perf_counter() + cfg.job_timeout_s
        entry: dict[str, Any] | None = None
        first_poll_err_t: float | None = None
        last_queue_check_t = time.monotonic()
        missing_queue_probes = 0
        while time.perf_counter() < deadline:
            if cancel_event is not None and cancel_event.is_set():
                _cancel_comfy_prompt(base, prompt_id)
                raise _JobCancelledError(f"MiniMax H3 render cancelled (prompt_id={prompt_id})")
            if ws_interrupted[0]:
                raise _JobCancelledError(f"MiniMax H3 render interrupted on ComfyUI (prompt_id={prompt_id})")
            try:
                hist = _http_get_json(f"{base}/api/history/{urllib.parse.quote(prompt_id)}", HTTP_CLIENT_TIMEOUT_S)
                first_poll_err_t = None
            except Exception as poll_exc:
                now_err = time.monotonic()
                if first_poll_err_t is None:
                    first_poll_err_t = now_err
                elif (now_err - first_poll_err_t) >= HISTORY_POLL_MAX_RETRY_S:
                    _cancel_comfy_prompt(base, prompt_id, interrupt_if_queue_unavailable=True)
                    raise RuntimeError(
                        f"Lost contact with ComfyUI /api/history for {HISTORY_POLL_MAX_RETRY_S:.0f}s "
                        f"(prompt_id={prompt_id}): {poll_exc}"
                    ) from poll_exc
                time.sleep(HISTORY_POLL_RETRY_SLEEP_S)
                continue
            if prompt_id in hist:
                entry = hist[prompt_id]
                break
            now_m = time.monotonic()
            if (now_m - last_queue_check_t) >= QUEUE_LIVENESS_CHECK_INTERVAL_S:
                last_queue_check_t = now_m
                try:
                    q_obj = _http_get_json(f"{base}/api/queue", HEALTH_TIMEOUT_S)
                    if _prompt_in_comfy_queue(q_obj, prompt_id):
                        missing_queue_probes = 0
                    else:
                        hist2 = _http_get_json(f"{base}/api/history/{urllib.parse.quote(prompt_id)}", HEALTH_TIMEOUT_S)
                        if prompt_id in hist2:
                            entry = hist2[prompt_id]
                            break
                        missing_queue_probes += 1
                        if missing_queue_probes >= QUEUE_MISSING_FAIL_PROBES:
                            raise RuntimeError(
                                f"ComfyUI lost prompt {prompt_id} (absent from /api/queue and /api/history; "
                                "comfy.service may have restarted)"
                            )
                except RuntimeError:
                    raise
                except Exception:
                    pass
            if ws_mon is not None and ws_mon.is_connected:
                ws_wakeup.wait(timeout=WS_ACTIVE_POLL_INTERVAL_S)
                ws_wakeup.clear()
            else:
                time.sleep(cfg.poll_interval_s)

        if entry is None:
            _cancel_comfy_prompt(base, prompt_id, interrupt_if_queue_unavailable=True)
            raise TimeoutError(f"MiniMax H3 render timed out after {cfg.job_timeout_s:.0f}s (prompt_id={prompt_id})")

        status = entry.get("status", {})
        if status.get("status_str") != "success":
            if cancel_event is not None and cancel_event.is_set():
                raise _JobCancelledError(f"MiniMax H3 render cancelled (prompt_id={prompt_id})")
            raise RuntimeError(f"ComfyUI H3 execution failed: {_format_comfy_execution_error(status.get('messages'))}")

        save_out = entry.get("outputs", {}).get("11", {})
        items = save_out.get("images") or save_out.get("videos") or []
        if not items:
            raise RuntimeError(f"SaveVideo produced no output entry: {save_out}")
        meta = items[0]
        out_filename = str(meta["filename"])
        out_subfolder = str(meta.get("subfolder") or "")
        out_type = str(meta.get("type") or "output")

        mp4_bytes = _safe_read_under(cfg.comfy_output_dir, out_subfolder, out_filename) if out_type == "output" else None
        if mp4_bytes is None:
            qs = urllib.parse.urlencode({"filename": out_filename, "subfolder": out_subfolder, "type": out_type})
            with urllib.request.urlopen(f"{base}/api/view?{qs}", timeout=HTTP_CLIENT_TIMEOUT_S) as r:
                mp4_bytes = r.read()
        return mp4_bytes
    finally:
        if ws_mon is not None:
            ws_mon.stop()
        if out_filename:
            _safe_unlink_under(cfg.comfy_output_dir, out_subfolder, out_filename)


def execute_generate(
    cfg: GatewayConfig,
    req: GenerateRequest,
    *,
    job_id: str | None = None,
    cancel_event: threading.Event | None = None,
    on_prompt_id: Callable[[str], None] | None = None,
    on_progress: Callable[[int | None, int | None, str | None, int], None] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    t0 = time.perf_counter()
    job_id = job_id if job_id and SAFE_JOB_ID_RE.match(job_id) else uuid.uuid4().hex[:JOB_ID_HEX_CHARS]
    staged_paths: list[Path] = []
    staged_names: dict[str, Any] = {
        "first_frame": None,
        "last_frame": None,
        "ref_images": [],
        "ref_videos": [],
        "ref_audios": [],
    }

    try:
        if req.first_frame is not None:
            fn = f"{TEMP_PREFIX}{job_id}_kf1{_image_ext(req.first_frame)}"
            staged_paths.append(_safe_write_staged(cfg.comfy_input_dir, fn, req.first_frame))
            staged_names["first_frame"] = fn
        if req.last_frame is not None:
            fn = f"{TEMP_PREFIX}{job_id}_kf2{_image_ext(req.last_frame)}"
            staged_paths.append(_safe_write_staged(cfg.comfy_input_dir, fn, req.last_frame))
            staged_names["last_frame"] = fn
        for idx, blob in enumerate(req.ref_images, 1):
            fn = f"{TEMP_PREFIX}{job_id}_img{idx}{_image_ext(blob)}"
            staged_paths.append(_safe_write_staged(cfg.comfy_input_dir, fn, blob))
            staged_names["ref_images"].append(fn)
        for idx, blob in enumerate(req.ref_videos, 1):
            fn = f"{TEMP_PREFIX}{job_id}_vid{idx}.mp4"
            staged_paths.append(_safe_write_staged(cfg.comfy_input_dir, fn, blob))
            staged_names["ref_videos"].append(fn)
        for idx, blob in enumerate(req.ref_audios, 1):
            fn = f"{TEMP_PREFIX}{job_id}_aud{idx}.wav"
            staged_paths.append(_safe_write_staged(cfg.comfy_input_dir, fn, blob))
            staged_names["ref_audios"].append(fn)

        def _att_prog(att_num: int):
            if on_progress is None:
                return None
            return lambda v, m, s: on_progress(v, m, s, att_num)

        if not req.quality_gate:
            mp4_bytes = _run_comfy_attempt(
                cfg,
                req,
                staged_names,
                job_id,
                req.seed,
                0,
                cancel_event=cancel_event,
                on_prompt_id=on_prompt_id,
                on_progress=_att_prog(1),
            )
            elapsed_s = round(time.perf_counter() - t0, METRICS_ROUND_DIGITS)
            metrics = {
                "ok": True,
                "job_id": job_id,
                "mode": req.mode,
                "profile": req.profile,
                "tier": req.tier,
                "width": req.width,
                "height": req.height,
                "length": req.length,
                "seed": req.seed,
                "wall_s": elapsed_s,
                "bytes": len(mp4_bytes),
                "quality_gate": {"enabled": False},
            }
            return mp4_bytes, metrics

        eval_fn = cfg.gate_eval_fn if cfg.gate_eval_fn is not None else _default_gate_eval_mp4
        attempts_hist: list[dict[str, Any]] = []
        best_mp4 = b""
        best_p16 = DEFAULT_FAIL_P16_SENTINEL
        best_seed = req.seed
        best_att: dict[str, Any] | None = None
        for idx in range(req.max_retries + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise _JobCancelledError("Job cancelled before retry attempt")
            seed_i = _derive_retry_seed(req.seed, idx)
            mp4_i = _run_comfy_attempt(
                cfg,
                req,
                staged_names,
                job_id,
                seed_i,
                idx,
                cancel_event=cancel_event,
                on_prompt_id=on_prompt_id,
                on_progress=_att_prog(idx + 1),
            )
            if on_progress is not None:
                on_progress(None, None, "Quality Gate", idx + 1)
            rep = eval_fn(mp4_i)
            passed = bool(rep.get("passed", False))
            p16 = float(rep.get("max_p16", DEFAULT_FAIL_P16_SENTINEL))
            att_rec = {
                "attempt": idx + 1,
                "seed": seed_i,
                "passed": passed,
                "max_p16": round(p16, GATE_METRIC_ROUND_DIGITS),
                "max_p8": round(float(rep.get("max_p8", 0.0)), GATE_METRIC_ROUND_DIGITS),
                "failures": list(rep.get("failures") or []),
            }
            attempts_hist.append(att_rec)
            audio_failed = any(str(f).startswith("audio") for f in att_rec["failures"])
            cand_rank = (1 if audio_failed else 0, len(att_rec["failures"]), p16)
            best_rank = (
                (1 if any(str(f).startswith("audio") for f in best_att["failures"]) else 0, len(best_att["failures"]), best_p16)
                if best_att is not None
                else (2, BEST_RANK_SENTINEL_FAILS, float("inf"))
            )
            if cand_rank < best_rank or not best_mp4:
                best_p16 = p16
                best_mp4 = mp4_i
                best_seed = seed_i
                best_att = att_rec
            if passed:
                elapsed_s = round(time.perf_counter() - t0, METRICS_ROUND_DIGITS)
                metrics = {
                    "ok": True,
                    "job_id": job_id,
                    "mode": req.mode,
                    "profile": req.profile,
                    "tier": req.tier,
                    "width": req.width,
                    "height": req.height,
                    "length": req.length,
                    "seed": seed_i,
                    "wall_s": elapsed_s,
                    "bytes": len(mp4_i),
                    "quality_gate": {
                        "enabled": True,
                        "passed": True,
                        "attempts": len(attempts_hist),
                        "chosen_seed": seed_i,
                        "max_p16": att_rec["max_p16"],
                        "max_p8": att_rec["max_p8"],
                        "failures": [],
                        "history": attempts_hist,
                    },
                }
                return mp4_i, metrics

        elapsed_s = round(time.perf_counter() - t0, METRICS_ROUND_DIGITS)
        rep_att = best_att if best_att is not None else (attempts_hist[-1] if attempts_hist else None)
        fail_metrics = {
            "ok": False,
            "job_id": job_id,
            "mode": req.mode,
            "profile": req.profile,
            "tier": req.tier,
            "width": req.width,
            "height": req.height,
            "length": req.length,
            "seed": best_seed,
            "wall_s": elapsed_s,
            "bytes": len(best_mp4),
            "quality_gate": {
                "enabled": True,
                "passed": False,
                "attempts": len(attempts_hist),
                "chosen_seed": None,
                "max_p16": rep_att["max_p16"] if rep_att is not None else 0.0,
                "max_p8": rep_att["max_p8"] if rep_att is not None else 0.0,
                "failures": list(rep_att["failures"]) if rep_att is not None else ["exhausted"],
                "history": attempts_hist,
            },
        }
        if req.reject_on_gate_fail:
            raise QualityGateFailedError(fail_metrics)
        return best_mp4, fail_metrics
    finally:
        for sp in staged_paths:
            try:
                sp.unlink()
            except OSError:
                pass


def _passive_max_bh_temp_c() -> float | None:
    mx: float | None = None
    for h in glob.glob("/sys/class/hwmon/hwmon*/name"):
        try:
            if Path(h).read_text(encoding="utf-8").strip() == "blackhole":
                tp = Path(h).parent / "temp1_input"
                if tp.is_file():
                    val = int(tp.read_text(encoding="utf-8").strip()) / MILLICELSIUS_DIV
                    mx = val if mx is None else max(mx, val)
        except OSError:
            pass
    return round(mx, TEMP_ROUND_DIGITS) if mx is not None else None


def _passive_edac_ue_total() -> int:
    total = 0
    for p in glob.glob("/sys/devices/system/edac/mc/mc*/ue_count"):
        try:
            total += int(Path(p).read_text(encoding="utf-8").strip())
        except OSError:
            pass
    return total


def _passive_pcie_and_nvme_telemetry() -> tuple[dict[str, Any], dict[str, Any]]:
    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    try:
        import h3_weight_cache as wc

        return wc.collect_passive_pcie_telemetry(), wc.summarize_ref_nvme_cache()
    except Exception as exc:
        print(f"[h3-video-api] WARN: passive telemetry helper unavailable ({exc})", flush=True)
        return (
            {
                "pcie_links": [],
                "degraded_links": 0,
                "aer_cor_total": 0,
                "aer_nonfatal_total": 0,
                "fan_rpms": {},
            },
            {"root": "", "entries": 0, "bytes": 0, "by_namespace": {}},
        )


def _read_server_stats_snapshot(ready_file: Path) -> dict[str, Any]:
    stats_path = ready_file.parent / DEFAULT_STATS_FILENAME
    if not stats_path.is_file():
        return {}
    try:
        obj = json.loads(stats_path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def sweep_orphan_api_temps(
    comfy_input_dir: Path,
    *,
    min_age_s: float = ORPHAN_TEMP_MIN_AGE_S,
    comfy_output_dir: Path | None = None,
    skip_prefixes: Sequence[str] = (),
) -> list[str]:
    """Safely sweep stale orphaned _h3api_* regular files in comfy_input_dir (and optional comfy_output_dir/video)."""
    dirs_to_sweep: list[Path] = [comfy_input_dir]
    if comfy_output_dir is not None:
        dirs_to_sweep.append(comfy_output_dir / "video")
    skip_tuple = tuple(str(p) for p in skip_prefixes if p)
    removed: list[str] = []
    dflags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    now = time.time()
    my_uid = os.getuid()
    for target_dir in dirs_to_sweep:
        if not target_dir.is_dir() or target_dir.is_symlink():
            continue
        dir_fd = -1
        try:
            dir_fd = os.open(str(target_dir), dflags)
            dst = os.fstat(dir_fd)
            if not stat.S_ISDIR(dst.st_mode):
                continue
            for name in sorted(os.listdir(dir_fd)):
                if not SAFE_ORPHAN_TEMP_RE.match(name):
                    continue
                if skip_tuple and name.startswith(skip_tuple):
                    continue
                try:
                    st = os.lstat(name, dir_fd=dir_fd)
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode) or st.st_uid != my_uid:
                    continue
                if (now - float(st.st_mtime)) <= float(min_age_s):
                    continue
                try:
                    os.unlink(name, dir_fd=dir_fd)
                    removed.append(name)
                except FileNotFoundError:
                    continue
                except OSError as exc:
                    print(f"[h3-video-api] WARN: orphan temp unlink failed for {name} ({exc})", flush=True)
        except OSError as exc:
            print(f"[h3-video-api] WARN: orphan temp sweep skipped for {target_dir} ({exc})", flush=True)
        finally:
            if dir_fd >= 0:
                try:
                    os.close(dir_fd)
                except OSError:
                    pass
    return removed


def get_capabilities_info(cfg: GatewayConfig) -> dict[str, Any]:
    return {
        "ok": True,
        "service": "h3-video-api",
        "modes": sorted(VALID_MODES),
        "profiles": sorted(VALID_PROFILES),
        "tiers": sorted(VALID_TIERS),
        "audio_modes": sorted(VALID_AUDIO_MODES),
        "ref_image_sizes": sorted(VALID_REF_IMAGE_SIZES),
        "canvas": {
            "min_px": MIN_DIM_PX,
            "max_px": MAX_DIM_PX,
            "multiple": CANVAS_MULTIPLE,
            "default_w": DEFAULT_W,
            "default_h": DEFAULT_H,
        },
        "length": {
            "min_frames": MIN_FRAMES,
            "max_frames": MAX_FRAMES,
            "default_frames": DEFAULT_FRAMES,
            "grid_base": FRAME_GRID_BASE,
            "grid_step": FRAME_GRID_STEP,
        },
        "limits": {
            "max_request_bytes": MAX_REQUEST_BYTES,
            "max_prompt_chars": MAX_PROMPT_CHARS,
            "max_ref_images": MAX_REF_IMAGES,
            "max_ref_videos": MAX_REF_VIDEOS,
            "max_ref_audios": MAX_REF_AUDIOS,
            "max_active_jobs": MAX_ACTIVE_JOBS,
            "max_quality_gate_retries": MAX_QUALITY_GATE_RETRIES,
        },
        "allow_ckpt_switch": cfg.allow_ckpt_switch,
    }


def get_health_info(cfg: GatewayConfig) -> dict[str, Any]:
    base = cfg.comfy_url.rstrip("/")
    comfy_ok = False
    q_run = 0
    q_pend = 0
    try:
        _http_get_json(f"{base}/api/system_stats", HEALTH_TIMEOUT_S)
        q = _http_get_json(f"{base}/api/queue", HEALTH_TIMEOUT_S)
        q_run = len(q.get("queue_running") or [])
        q_pend = len(q.get("queue_pending") or [])
        comfy_ok = True
    except Exception:
        comfy_ok = False

    ready: dict[str, Any] = {}
    if cfg.ready_file.is_file():
        try:
            ready = json.loads(cfg.ready_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            ready = {}

    return {
        "ok": comfy_ok and bool(ready),
        "comfy_ok": comfy_ok,
        "queue_running": q_run,
        "queue_pending": q_pend,
        "active_ckpt": Path(str(ready.get("ckpt", ""))).name if ready.get("ckpt") else None,
        "active_profile": ready.get("profile"),
        "hot_swap_ckpt": bool(ready.get("hot_swap_ckpt", False)),
        "dram_free_mib_per_card": ready.get("dram_free_mib_per_card"),
        "warmed_shapes": list(ready.get("warmed_shapes") or ()),
        "fabric_pkt_bytes": ready.get("fabric_pkt_bytes"),
        "alt_ckpt_materialized": bool(ready.get("alt_ckpt_materialized", False)),
        "alt_ckpt_materialize_s": ready.get("alt_ckpt_materialize_s"),
        "warmup_elapsed_s": ready.get("warmup_elapsed_s"),
        "modes": sorted(VALID_MODES),
        "allow_ckpt_switch": cfg.allow_ckpt_switch,
    }


def ensure_owner_token_file(token_path: Path) -> Path:
    """Create a 0o600 owner-only secret token file (0o700 dir, O_NOFOLLOW) if missing."""
    parent = token_path.parent
    if parent.is_symlink():
        raise ValueError(f"Unsafe symlink owner token dir: {parent}")
    parent.mkdir(mode=OWNER_DIR_MODE, parents=True, exist_ok=True)
    try:
        os.chmod(parent, OWNER_DIR_MODE)
    except OSError:
        pass
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(token_path), flags)
    except FileNotFoundError:
        fd = -1
    if fd >= 0:
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid():
                raise ValueError(f"Unsafe owner token file: {token_path}")
            raw = os.read(fd, MAX_OWNER_TOKEN_BYTES + 1).decode("utf-8", errors="ignore").strip()
            if len(raw) >= MIN_OWNER_TOKEN_CHARS:
                if (st.st_mode & OWNER_FORBIDDEN_MODE_MASK) != 0:
                    os.fchmod(fd, OWNER_FILE_MODE)
                return token_path
        finally:
            os.close(fd)
    token_val = (secrets.token_hex(OWNER_TOKEN_BYTES) + "\n").encode("utf-8")
    tmp_fd, tmp_name = tempfile.mkstemp(prefix=".owner_token_", dir=str(parent))
    try:
        os.fchmod(tmp_fd, OWNER_FILE_MODE)
        with os.fdopen(tmp_fd, "wb") as fh:
            fh.write(token_val)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, str(token_path))
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return token_path


def read_stack_lock_state(lock_file: Path) -> tuple[bool, str | None]:
    """Read h3_stack.lock safely via O_NOFOLLOW; fail closed on symlinks or corrupt JSON."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(lock_file), flags)
    except FileNotFoundError:
        return False, None
    except OSError:
        return True, "lock file unreadable or unsafe"
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_LOCK_FILE_BYTES:
            os.close(fd)
            return True, "lock file non-regular or oversized"
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            obj = json.loads(fh.read(MAX_LOCK_FILE_BYTES + 1))
        if not isinstance(obj, dict):
            return True, "lock file corrupt"
        if bool(obj.get("locked", True)):
            reason = str(obj.get("reason") or "operator lock").strip() or "operator lock"
            return True, reason
        return False, None
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        return True, "lock file corrupt"


def verify_owner_token(token_file: Path, presented: str | None) -> bool:
    """Verify X-H3-Owner-Token against a strict 0o600 regular file owned by current UID (constant-time)."""
    if not isinstance(presented, str):
        return False
    cand = presented.strip()
    if len(cand) < MIN_OWNER_TOKEN_CHARS or len(cand) > MAX_OWNER_TOKEN_BYTES:
        return False
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(token_file), flags)
    except OSError:
        return False
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or (st.st_mode & OWNER_FORBIDDEN_MODE_MASK) != 0:
            os.close(fd)
            return False
        if st.st_size > MAX_OWNER_TOKEN_BYTES:
            os.close(fd)
            return False
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            expected = fh.read(MAX_OWNER_TOKEN_BYTES + 1).strip()
        if len(expected) < MIN_OWNER_TOKEN_CHARS:
            return False
        return hmac.compare_digest(cand.encode("utf-8"), expected.encode("utf-8"))
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        return False


def _is_connection_refused(exc: BaseException) -> bool:
    cur: BaseException | None = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, ConnectionRefusedError):
            return True
        if isinstance(cur, urllib.error.URLError) and isinstance(cur.reason, ConnectionRefusedError):
            return True
        cur = getattr(cur, "reason", None) or cur.__cause__ or cur.__context__
    return False


def _probe_image_backend_state(image_backend_url: str) -> tuple[str, str, bool, bool]:
    """Return (active_stack, image_backend, port_8199_busy, probe_indeterminate) from :8199/health (+ /metrics)."""
    base = image_backend_url.rstrip("/")
    try:
        h = _http_get_json(f"{base}/health", STACK_HEALTH_PROBE_TIMEOUT_S)
    except Exception as exc:
        if _is_connection_refused(exc):
            return "unknown", "down", False, False
        return "unknown", "down", True, True
    if not isinstance(h, dict) or not h.get("ok"):
        return "unknown", "down", True, True
    svc = str(h.get("service") or "")
    stack = STACK_SERVICE_TO_STACK.get(svc, "unknown")
    backend = STACK_TO_IMAGE_BACKEND.get(stack, "down")
    busy = bool(h.get("busy")) or int(h.get("queue_depth") or 0) > 0
    if not busy and svc == "minimax-h3-image-4p150" and "queue_depth" not in h:
        try:
            m = _http_get_json(f"{base}/metrics", STACK_HEALTH_PROBE_TIMEOUT_S)
            if isinstance(m, dict) and (bool(m.get("busy")) or int(m.get("queue_depth") or 0) > 0):
                busy = True
        except Exception as exc:
            if not _is_connection_refused(exc):
                return stack, backend, True, True
    return stack, backend, busy, False


def _run_stack_script_subprocess(cfg: GatewayConfig, target: str, pass_force: bool) -> tuple[bool, str]:
    """Invoke ./scripts/h3-stack <target> [--force] in its own process group with bounded timeout + killpg cleanup."""
    if target not in VALID_STACKS:
        return False, f"invalid stack target {target!r}"
    script = cfg.stack_script
    if not script.is_file():
        return False, f"stack script missing: {script}"
    cmd = [str(script), target]
    if pass_force:
        cmd.append("--force")
    proc: subprocess.Popen[str] | None = None
    try:
        proc = subprocess.Popen(
            cmd,
            shell=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        stdout_s, stderr_s = proc.communicate(timeout=float(cfg.stack_switch_timeout_s))
    except subprocess.TimeoutExpired:
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                proc.communicate(timeout=SUBPROCESS_KILL_WAIT_S)
            except Exception:
                pass
        return False, f"h3-stack {target} timed out after {cfg.stack_switch_timeout_s:.0f}s"
    except OSError as exc:
        return False, f"failed to invoke {script}: {exc}"
    if proc.returncode != 0:
        detail = (stderr_s or stdout_s or "").strip()
        return False, f"h3-stack {target} failed (rc={proc.returncode}): {detail[:STACK_SCRIPT_DETAIL_MAX_CHARS]}"
    return True, (stdout_s or "").strip()[:STACK_SCRIPT_DETAIL_MAX_CHARS]


class _StackSwitchManager:
    """Thread-safe coordinator guarding h3image <-> flux3 switches against active renders, locks, and races."""

    def __init__(self, cfg: GatewayConfig, job_store: _AsyncJobStore) -> None:
        self._cfg = cfg
        self._job_store = job_store
        self._lock = threading.Lock()
        self._switching = False
        self._sync_generate_active = 0
        self._last_switch_mono: float | None = None

    def _cooldown_remaining_locked(self, now: float) -> float:
        if self._last_switch_mono is None or self._cfg.stack_switch_cooldown_s <= 0.0:
            return 0.0
        rem = float(self._cfg.stack_switch_cooldown_s) - (now - self._last_switch_mono)
        return round(max(0.0, rem), METRICS_ROUND_DIGITS)

    def try_enter_job_submission(self, submit_fn: Callable[[], tuple[str, dict[str, Any]]]) -> tuple[str, dict[str, Any]]:
        with self._lock:
            if self._switching:
                raise _StackSwitchingConflictError("Stack switch in progress; retry shortly")
            return submit_fn()

    def try_enter_sync_generate(self) -> None:
        with self._lock:
            if self._switching:
                raise _StackSwitchingConflictError("Stack switch in progress; retry shortly")
            self._sync_generate_active += 1

    def leave_sync_generate(self) -> None:
        with self._lock:
            self._sync_generate_active = max(0, self._sync_generate_active - 1)

    def get_stack_status(self) -> dict[str, Any]:
        active_stack, image_backend, port_8199_busy, _indet = _probe_image_backend_state(self._cfg.image_backend_url)
        locked, lock_reason = read_stack_lock_state(self._cfg.stack_lock_file)
        comfy_busy = False
        try:
            q = _http_get_json(f"{self._cfg.comfy_url.rstrip('/')}/api/queue", STACK_HEALTH_PROBE_TIMEOUT_S)
            comfy_busy = bool((q.get("queue_running") or []) or (q.get("queue_pending") or []))
        except Exception:
            comfy_busy = False
        now = time.monotonic()
        with self._lock:
            switching = bool(self._switching)
            cooldown_rem = self._cooldown_remaining_locked(now)
            video_busy = self._sync_generate_active > 0 or self._job_store.has_active_jobs()
        return {
            "ok": True,
            "active_stack": active_stack,
            "image_backend": image_backend,
            "locked": locked,
            "lock_reason": lock_reason,
            "switching": switching,
            "cooldown_remaining_s": cooldown_rem,
            "busy": {
                "comfy_main": comfy_busy,
                "video_api": video_busy,
                "port_8199": port_8199_busy,
            },
        }

    def request_switch(
        self,
        target: Any,
        *,
        owner_token: str | None = None,
        caller_prompt_id: Any = None,
    ) -> tuple[int, dict[str, Any]]:
        if not self._cfg.allow_stack_switch:
            return HTTP_FORBIDDEN, {"ok": False, "error": "Stack switching is disabled (--disable-stack-switch)"}
        if not isinstance(target, str) or target.strip() not in VALID_STACKS:
            return HTTP_BAD_REQUEST, {
                "ok": False,
                "error": f"Invalid stack {target!r}; expected one of {sorted(VALID_STACKS)}",
            }
        target_clean = target.strip()

        clean_pid: str | None = None
        if caller_prompt_id is not None:
            if not isinstance(caller_prompt_id, str) or not SAFE_PROMPT_ID_RE.match(caller_prompt_id.strip()):
                return HTTP_BAD_REQUEST, {"ok": False, "error": "Invalid caller_prompt_id format"}
            clean_pid = caller_prompt_id.strip()

        owner_authed = verify_owner_token(self._cfg.owner_token_file, owner_token)
        self_exempt = False
        locked = False
        t0 = time.monotonic()

        with self._lock:
            if self._switching:
                return HTTP_CONFLICT, {"ok": False, "error": "Stack switch already in progress"}

        # Fast non-blocking no-op check outside the lock when already healthy on target stack
        pre_stack, pre_backend, _pre_busy, _pre_indet = _probe_image_backend_state(self._cfg.image_backend_url)
        if self._cfg.ready_file.is_file() and pre_stack == target_clean and pre_backend != "down":
            with self._lock:
                if not self._switching:
                    return HTTP_OK, {
                        "ok": True,
                        "switched": False,
                        "active_stack": target_clean,
                        "image_backend": pre_backend,
                        "elapsed_s": 0.0,
                    }

        # Atomic reservation: check in-memory + file guards and claim _switching=True under lock (zero network I/O under lock)
        with self._lock:
            if self._switching:
                return HTTP_CONFLICT, {"ok": False, "error": "Stack switch already in progress"}

            locked, lock_reason = read_stack_lock_state(self._cfg.stack_lock_file)
            if locked and not owner_authed:
                return HTTP_LOCKED, {
                    "ok": False,
                    "error": f"Stack locked by operator: {lock_reason}",
                    "locked": True,
                    "lock_reason": lock_reason,
                }

            if not owner_authed:
                rem = self._cooldown_remaining_locked(time.monotonic())
                if rem > 0.0:
                    return HTTP_TOO_MANY_REQUESTS, {
                        "ok": False,
                        "error": f"Stack switch cooldown active; retry after {rem:.1f}s",
                        "retry_after_s": rem,
                    }

            if self._sync_generate_active > 0 or self._job_store.has_active_jobs():
                return HTTP_CONFLICT, {"ok": False, "error": "Video API (:8197) has active or queued jobs"}

            self._switching = True

        try:
            active_stack, image_backend, port_8199_busy, probe_indet = _probe_image_backend_state(
                self._cfg.image_backend_url
            )
            if self._cfg.ready_file.is_file() and active_stack == target_clean and image_backend != "down":
                return HTTP_OK, {
                    "ok": True,
                    "switched": False,
                    "active_stack": target_clean,
                    "image_backend": image_backend,
                    "elapsed_s": 0.0,
                }
            if probe_indet:
                return HTTP_CONFLICT, {
                    "ok": False,
                    "error": "Image backend (:8199) health probe timed out or unresponsive; refusing to interrupt",
                }
            if port_8199_busy:
                return HTTP_CONFLICT, {"ok": False, "error": "Image backend (:8199) is currently busy"}

            try:
                q = _http_get_json(f"{self._cfg.comfy_url.rstrip('/')}/api/queue", STACK_HEALTH_PROBE_TIMEOUT_S)
            except Exception as exc:
                return HTTP_CONFLICT, {
                    "ok": False,
                    "error": f"Cannot verify Main ComfyUI (:8188) queue is idle: {exc}",
                }

            running = q.get("queue_running") or []
            pending = q.get("queue_pending") or []
            if running or pending:
                if owner_authed and clean_pid and len(pending) == 0 and len(running) == 1:
                    item0 = running[0]
                    run_pid = item0[1] if isinstance(item0, (list, tuple)) and len(item0) >= 2 and isinstance(item0[1], str) else ""
                    if run_pid and hmac.compare_digest(run_pid, clean_pid):
                        self_exempt = True
                if not self_exempt:
                    return HTTP_CONFLICT, {
                        "ok": False,
                        "error": (
                            f"Main ComfyUI (:8188) has active/pending renders "
                            f"(running={len(running)}, pending={len(pending)})"
                        ),
                    }

            pass_force = bool(self_exempt or (owner_authed and locked))
            sw_fn = self._cfg.stack_switch_fn
            with self._lock:
                self._last_switch_mono = time.monotonic()
            if sw_fn is not None:
                ok, msg = sw_fn(target_clean, pass_force, float(self._cfg.stack_switch_timeout_s))
            else:
                ok, msg = _run_stack_script_subprocess(self._cfg, target_clean, pass_force)
            if not ok:
                code = HTTP_GATEWAY_TIMEOUT if "timed out" in msg.lower() else HTTP_BAD_GATEWAY
                return code, {"ok": False, "error": msg}

            deadline = max(t0 + float(self._cfg.stack_switch_timeout_s), time.monotonic() + STACK_VERIFY_MIN_GRACE_S)
            verified = False
            while True:
                cur_stack, cur_backend, _cur_busy, _cur_indet = _probe_image_backend_state(self._cfg.image_backend_url)
                if self._cfg.ready_file.is_file() and cur_stack == target_clean and cur_backend != "down":
                    verified = True
                    break
                if time.monotonic() >= deadline:
                    break
                time.sleep(STACK_READY_POLL_S)
            if not verified:
                return HTTP_GATEWAY_TIMEOUT, {
                    "ok": False,
                    "error": f"Timed out waiting for h6.ready and :8199/health to confirm {target_clean}",
                }

            elapsed = round(time.monotonic() - t0, METRICS_ROUND_DIGITS)
            with self._lock:
                self._last_switch_mono = time.monotonic()
            return HTTP_OK, {
                "ok": True,
                "switched": True,
                "active_stack": target_clean,
                "image_backend": STACK_TO_IMAGE_BACKEND[target_clean],
                "elapsed_s": elapsed,
            }
        finally:
            with self._lock:
                self._switching = False


class _StackSwitchingConflictError(RuntimeError):
    """Raised when /jobs or /generate arrives while a stack switch is in progress (HTTP 409)."""


def get_metrics_info(
    cfg: GatewayConfig,
    job_store: _AsyncJobStore,
    stack_manager: _StackSwitchManager | None = None,
) -> dict[str, Any]:
    h = get_health_info(cfg)
    jm = job_store.metrics_snapshot()
    pcie, nvme = _passive_pcie_and_nvme_telemetry()
    stats = _read_server_stats_snapshot(cfg.ready_file)
    st_info = stack_manager.get_stack_status() if stack_manager is not None else None
    out: dict[str, Any] = {
        "ok": h["ok"],
        "service": "h3-video-api",
        "comfy_ok": h["comfy_ok"],
        "active_ckpt": h["active_ckpt"],
        "active_profile": h["active_profile"],
        "warmed_shapes": h["warmed_shapes"],
        "dram_free_mib_per_card": h["dram_free_mib_per_card"],
        "fabric_pkt_bytes": h["fabric_pkt_bytes"],
        "alt_ckpt_materialized": h["alt_ckpt_materialized"],
        "alt_ckpt_materialize_s": h["alt_ckpt_materialize_s"],
        "warmup_elapsed_s": h["warmup_elapsed_s"],
        "max_temp_c": _passive_max_bh_temp_c(),
        "edac_ue": _passive_edac_ue_total(),
        **pcie,
        "nvme_cache": nvme,
        "uptime_s": stats.get("uptime_s"),
        "dit_steps": stats.get("dit_steps", stats.get("steps")),
        "mean_step_s": stats.get("mean_step_s"),
        "vae_tiles": stats.get("vae_tiles"),
        "ckpt_swaps": stats.get("ckpt_swaps"),
        "queue_running": h["queue_running"],
        "queue_pending": h["queue_pending"],
        **jm,
    }
    if st_info is not None:
        out["active_stack"] = st_info["active_stack"]
        out["image_backend"] = st_info["image_backend"]
        out["stack_locked"] = st_info["locked"]
        out["stack_lock_reason"] = st_info["lock_reason"]
        out["stack_switching"] = st_info["switching"]
        out["stack_cooldown_remaining_s"] = st_info["cooldown_remaining_s"]
        out["stack"] = st_info
    return out


def _compact_metrics_header(meta: dict[str, Any]) -> str:
    """Serialize X-H3-Metrics header capped <= METRICS_HEADER_MAX_BYTES so HTTP line limits never overflow."""
    raw = json.dumps(meta, separators=(",", ":"))
    if len(raw.encode("utf-8")) <= METRICS_HEADER_MAX_BYTES:
        return raw
    slim = dict(meta)
    qg = slim.get("quality_gate")
    if isinstance(qg, dict) and "history" in qg:
        qg_slim = dict(qg)
        qg_slim["history"] = []
        qg_slim["history_truncated"] = True
        slim["quality_gate"] = qg_slim
        raw = json.dumps(slim, separators=(",", ":"))
        if len(raw.encode("utf-8")) <= METRICS_HEADER_MAX_BYTES:
            return raw
    minimal = {
        "ok": bool(meta.get("ok", True)),
        "job_id": meta.get("job_id"),
        "seed": meta.get("seed"),
        "wall_s": meta.get("wall_s"),
        "bytes": meta.get("bytes"),
        "truncated": True,
    }
    return json.dumps(minimal, separators=(",", ":"))


ACTIVE_JOBS_STATE_MAX_BYTES = 65536


def _active_jobs_state_path(cfg: GatewayConfig) -> Path:
    parent = cfg.ready_file.parent
    if parent.is_dir() and not parent.is_symlink():
        try:
            st = parent.lstat()
            if stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid():
                return parent / f".h3_video_api_active_{os.getuid()}_{cfg.port}.json"
        except OSError:
            pass
    return Path(f"/tmp/h3_video_api_active_{os.getuid()}_{cfg.port}.json")


def _persist_active_prompts(state_path: Path, prompt_ids: list[str]) -> None:
    try:
        parent = state_path.parent
        fd, tmp = tempfile.mkstemp(prefix=".h3jobs_", suffix=".tmp", dir=str(parent))
        try:
            os.chmod(tmp, ACTIVE_JOBS_STATE_MODE)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump({"pid": os.getpid(), "prompt_ids": list(prompt_ids)}, fh)
                fh.flush()
            os.replace(tmp, str(state_path))
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    except OSError:
        pass


def reconcile_orphan_prompts_on_startup(cfg: GatewayConfig) -> list[str]:
    """Cancel any ComfyUI prompt_ids left active by a prior crashed gateway process (O_NOFOLLOW + UID check)."""
    state_path = _active_jobs_state_path(cfg)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    my_uid = os.getuid()
    cancelled: list[str] = []
    verified_own_reg = False
    fd = -1
    try:
        fd = os.open(str(state_path), flags)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != my_uid or st.st_size > ACTIVE_JOBS_STATE_MAX_BYTES:
            return []
        verified_own_reg = True
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            fd = -1
            data = json.load(fh)
        if isinstance(data, dict):
            for pid in data.get("prompt_ids") or ():
                pid_s = str(pid or "").strip()
                if pid_s and SAFE_PROMPT_ID_RE.match(pid_s):
                    _cancel_comfy_prompt(cfg.comfy_url, pid_s)
                    cancelled.append(pid_s)
    except Exception:
        pass
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if verified_own_reg:
            try:
                state_path.unlink()
            except OSError:
                pass
    return cancelled


class _AsyncJobStore:
    """Bounded thread-safe async job registry for live ComfyUI progress streaming and safe targeted cancellation."""

    def __init__(self, cfg: GatewayConfig) -> None:
        self._cfg = cfg
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._sync_jobs: dict[str, dict[str, Any]] = {}
        self._workers: set[threading.Thread] = set()
        self._state_path = _active_jobs_state_path(cfg)
        self._reaper_stop = threading.Event()
        self._jobs_submitted = 0
        self._jobs_completed = 0
        self._jobs_cancelled = 0
        self._errors_total = 0
        self._reaper_th = threading.Thread(target=self._reaper_loop, name="h3-job-reaper", daemon=True)
        self._reaper_th.start()

    def _reaper_loop(self) -> None:
        while not self._reaper_stop.wait(JOB_REAPER_INTERVAL_S):
            try:
                with self._lock:
                    self._prune_locked(time.monotonic())
                    active_prefixes = [
                        f"{TEMP_PREFIX}{jid}_"
                        for jid, rec in self._jobs.items()
                        if rec["status"] in ("queued", "running", "cancelling")
                    ]
                    has_sync = bool(self._sync_jobs)
                if not has_sync:
                    sweep_orphan_api_temps(
                        self._cfg.comfy_input_dir,
                        min_age_s=ORPHAN_TEMP_MIN_AGE_S,
                        comfy_output_dir=self._cfg.comfy_output_dir,
                        skip_prefixes=active_prefixes,
                    )
            except Exception:
                pass

    def _sync_state_file_locked(self) -> None:
        pids: list[str] = []
        for r in self._jobs.values():
            if r["status"] in ("queued", "running", "cancelling") and r.get("prompt_id"):
                pids.append(str(r["prompt_id"]))
        for r in self._sync_jobs.values():
            if r.get("prompt_id"):
                pids.append(str(r["prompt_id"]))
        _persist_active_prompts(self._state_path, pids)

    def register_sync_job(self) -> tuple[str, threading.Event, Callable[[str], None]]:
        sid = f"sync_{uuid.uuid4().hex[:JOB_ID_HEX_CHARS]}"
        ev = threading.Event()
        with self._lock:
            self._sync_jobs[sid] = {"cancel_event": ev, "prompt_id": None}

        def _on_pid(pid: str) -> None:
            with self._lock:
                rec = self._sync_jobs.get(sid)
                if rec is not None:
                    rec["prompt_id"] = pid
                    self._sync_state_file_locked()

        return sid, ev, _on_pid

    def unregister_sync_job(self, sid: str) -> None:
        with self._lock:
            if sid in self._sync_jobs:
                self._sync_jobs.pop(sid, None)
                self._sync_state_file_locked()

    def close(self) -> None:
        self._reaper_stop.set()
        with self._lock:
            workers = list(self._workers)
        deadline = time.monotonic() + WORKER_SHUTDOWN_JOIN_S
        for th in workers:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                break
            if th.is_alive():
                th.join(timeout=rem)
        with self._lock:
            self._sync_state_file_locked()

    def record_error(self) -> None:
        with self._lock:
            self._errors_total += 1

    def has_active_jobs(self) -> bool:
        with self._lock:
            self._prune_locked(time.monotonic())
            return bool(self._sync_jobs) or any(
                r["status"] in ("queued", "running", "cancelling") for r in self._jobs.values()
            )

    def metrics_snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._prune_locked(time.monotonic())
            active = [r for r in self._jobs.values() if r["status"] in ("queued", "running", "cancelling")]
            n_sync = len(self._sync_jobs)
            running = next((r for r in active if r["status"] in ("running", "cancelling")), None)
            if running is not None:
                stage = str(running["stage"])
            elif active:
                stage = "Queued"
            elif n_sync > 0:
                stage = "Sync Generate"
            else:
                stage = "idle"
            return {
                "active_jobs": len(active) + n_sync,
                "active_job_stage": stage,
                "jobs_submitted": int(self._jobs_submitted),
                "jobs_completed": int(self._jobs_completed),
                "jobs_cancelled": int(self._jobs_cancelled),
                "errors_total": int(self._errors_total),
            }

    def _prune_locked(self, now: float) -> None:
        expired = [
            jid
            for jid, rec in self._jobs.items()
            if rec["status"] in ("done", "cancelled", "failed")
            and (now - float(rec.get("finished_at") or rec["created_at"])) > JOB_TTL_S
        ]
        for jid in expired:
            self._jobs.pop(jid, None)
        for rec in self._jobs.values():
            if rec.get("mp4_bytes") is not None and rec.get("finished_at") is not None:
                if (now - float(rec["finished_at"])) > JOB_RESULT_TTL_S:
                    rec["mp4_bytes"] = None
        # Enforce global stored MP4 RAM cap (evict oldest completed payloads first)
        held = [
            (float(rec.get("finished_at") or rec["created_at"]), jid)
            for jid, rec in self._jobs.items()
            if rec.get("mp4_bytes") is not None
        ]
        total_b = sum(len(self._jobs[jid]["mp4_bytes"]) for _, jid in held)
        if total_b > JOB_STORE_MAX_RESULT_BYTES:
            held.sort()
            for _, jid in held:
                if total_b <= JOB_STORE_MAX_RESULT_BYTES:
                    break
                buf = self._jobs[jid].get("mp4_bytes")
                if buf is not None:
                    total_b -= len(buf)
                    self._jobs[jid]["mp4_bytes"] = None
        if len(self._jobs) > MAX_STORED_JOBS:
            done_ids = sorted(
                (jid for jid, rec in self._jobs.items() if rec["status"] in ("done", "cancelled", "failed")),
                key=lambda jid: float(self._jobs[jid]["created_at"]),
            )
            for jid in done_ids[: max(0, len(self._jobs) - MAX_STORED_JOBS)]:
                self._jobs.pop(jid, None)

    def submit(self, req: GenerateRequest) -> tuple[str, dict[str, Any]]:
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            active = sum(1 for rec in self._jobs.values() if rec["status"] in ("queued", "running", "cancelling"))
            if active >= MAX_ACTIVE_JOBS:
                raise RuntimeError(f"Too many active jobs ({active} >= {MAX_ACTIVE_JOBS})")
            job_id = uuid.uuid4().hex[:JOB_ID_HEX_CHARS]
            cancel_ev = threading.Event()
            rec: dict[str, Any] = {
                "job_id": job_id,
                "status": "queued",
                "step": 0,
                "max_steps": 1,
                "stage": "Queued",
                "attempt": 1,
                "max_attempts": (req.max_retries + 1) if req.quality_gate else 1,
                "prompt_id": None,
                "created_at": now,
                "finished_at": None,
                "error": None,
                "error_code": None,
                "metrics": None,
                "mp4_bytes": None,
                "cancel_event": cancel_ev,
            }
            self._jobs[job_id] = rec
            self._jobs_submitted += 1

        def _worker() -> None:
            def _on_pid(pid: str) -> None:
                with self._lock:
                    r = self._jobs.get(job_id)
                    if r is not None:
                        r["prompt_id"] = pid
                        if r["status"] == "queued":
                            r["status"] = "running"
                        self._sync_state_file_locked()

            def _on_prog(v: int | None, m: int | None, s: str | None, att: int) -> None:
                with self._lock:
                    r = self._jobs.get(job_id)
                    if r is None or r["status"] in ("cancelling", "cancelled", "done", "failed"):
                        return
                    if r["status"] == "queued":
                        r["status"] = "running"
                    if v is not None:
                        r["step"] = int(v)
                    if m is not None and int(m) > 0:
                        r["max_steps"] = int(m)
                    if s is not None:
                        r["stage"] = str(s)
                    r["attempt"] = int(att)

            with self._lock:
                r0 = self._jobs.get(job_id)
                if r0 is not None and r0["status"] == "queued":
                    r0["status"] = "running"
            try:
                mp4_bytes, metrics = execute_generate(
                    self._cfg,
                    req,
                    job_id=job_id,
                    cancel_event=cancel_ev,
                    on_prompt_id=_on_pid,
                    on_progress=_on_prog,
                )
                with self._lock:
                    r = self._jobs.get(job_id)
                    if r is not None:
                        if cancel_ev.is_set():
                            r["status"] = "cancelled"
                            r["stage"] = "Cancelled"
                            r["mp4_bytes"] = None
                            self._jobs_cancelled += 1
                        else:
                            r["status"] = "done"
                            r["stage"] = "Complete"
                            r["step"] = max(int(r["step"]), int(r["max_steps"]))
                            r["metrics"] = metrics
                            r["mp4_bytes"] = mp4_bytes
                            self._jobs_completed += 1
                        r["finished_at"] = time.monotonic()
                        self._prune_locked(r["finished_at"])
            except _JobCancelledError:
                with self._lock:
                    self._jobs_cancelled += 1
                    r = self._jobs.get(job_id)
                    if r is not None:
                        r["status"] = "cancelled"
                        r["stage"] = "Cancelled"
                        r["mp4_bytes"] = None
                        r["finished_at"] = time.monotonic()
            except QualityGateFailedError as exc:
                with self._lock:
                    self._errors_total += 1
                    r = self._jobs.get(job_id)
                    if r is not None:
                        r["status"] = "failed"
                        r["stage"] = "Quality Gate Failed"
                        r["error"] = str(exc)
                        r["error_code"] = HTTP_UNPROCESSABLE
                        r["metrics"] = exc.metrics
                        r["finished_at"] = time.monotonic()
            except Exception as exc:
                print(f"[h3-video-api] async job {job_id} ERROR: {exc}", flush=True)
                with self._lock:
                    if cancel_ev.is_set():
                        self._jobs_cancelled += 1
                    else:
                        self._errors_total += 1
                    r = self._jobs.get(job_id)
                    if r is not None:
                        r["status"] = "cancelled" if cancel_ev.is_set() else "failed"
                        r["error"] = str(exc)
                        r["error_code"] = HTTP_GATEWAY_TIMEOUT if isinstance(exc, TimeoutError) else HTTP_INTERNAL_ERROR
                        r["finished_at"] = time.monotonic()
            finally:
                with self._lock:
                    self._workers.discard(threading.current_thread())
                    self._sync_state_file_locked()

        th = threading.Thread(target=_worker, name=f"h3-job-{job_id}", daemon=True)
        with self._lock:
            self._workers.add(th)
        th.start()
        return job_id, self.status(job_id) or {"ok": True, "job_id": job_id, "status": "queued"}

    def status(self, job_id: str) -> dict[str, Any] | None:
        if not SAFE_JOB_ID_RE.match(job_id):
            return None
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            r = self._jobs.get(job_id)
            if r is None:
                return None
            elapsed = round((float(r["finished_at"]) if r["finished_at"] is not None else now) - float(r["created_at"]), METRICS_ROUND_DIGITS)
            return {
                "ok": True,
                "job_id": job_id,
                "status": r["status"],
                "step": int(r["step"]),
                "max_steps": int(r["max_steps"]),
                "stage": str(r["stage"]),
                "attempt": int(r["attempt"]),
                "max_attempts": int(r["max_attempts"]),
                "elapsed_s": elapsed,
                "error": r["error"],
                "metrics": r["metrics"],
            }

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        if not SAFE_JOB_ID_RE.match(job_id):
            return None
        pid_to_cancel: str | None = None
        with self._lock:
            r = self._jobs.get(job_id)
            if r is None:
                return None
            if r["status"] not in ("done", "failed", "cancelled"):
                r["cancel_event"].set()
                pid_to_cancel = r.get("prompt_id")
                if r["status"] in ("queued", "running"):
                    r["status"] = "cancelling"
                    r["stage"] = "Cancelling"
                r["mp4_bytes"] = None
        if pid_to_cancel:
            _cancel_comfy_prompt(self._cfg.comfy_url, pid_to_cancel)
        return self.status(job_id)

    def cancel_all_active(self) -> int:
        pids: list[str] = []
        cancelled = 0
        with self._lock:
            for r in self._jobs.values():
                if r["status"] not in ("done", "failed", "cancelled"):
                    r["cancel_event"].set()
                    if r.get("prompt_id"):
                        pids.append(str(r["prompt_id"]))
                    if r["status"] in ("queued", "running"):
                        r["status"] = "cancelling"
                        r["stage"] = "Cancelling"
                    r["mp4_bytes"] = None
                    cancelled += 1
            for srec in self._sync_jobs.values():
                srec["cancel_event"].set()
                if srec.get("prompt_id"):
                    pids.append(str(srec["prompt_id"]))
                cancelled += 1
            self._sync_state_file_locked()
        for pid in pids:
            _cancel_comfy_prompt(self._cfg.comfy_url, pid)
        return cancelled

    def peek_result(self, job_id: str) -> tuple[int, bytes | None, dict[str, Any]]:
        """Read completed MP4 result without clearing it until the HTTP response flush succeeds."""
        if not SAFE_JOB_ID_RE.match(job_id):
            return HTTP_BAD_REQUEST, None, {"ok": False, "error": "invalid job_id"}
        with self._lock:
            self._prune_locked(time.monotonic())
            r = self._jobs.get(job_id)
            if r is None:
                return HTTP_NOT_FOUND, None, {"ok": False, "error": "job not found"}
            st = r["status"]
            if st in ("queued", "running", "cancelling"):
                return HTTP_CONFLICT, None, {"ok": False, "error": f"job still {st}", "status": st}
            if st == "cancelled":
                return HTTP_GONE, None, {"ok": False, "error": "job was cancelled", "status": st}
            if st == "failed":
                code = int(r.get("error_code") or HTTP_INTERNAL_ERROR)
                return code, None, {"ok": False, "error": r.get("error") or "job failed", "metrics": r.get("metrics")}
            mp4 = r.get("mp4_bytes")
            metrics = r.get("metrics") or {"ok": True, "job_id": job_id}
            if mp4 is None:
                return HTTP_GONE, None, {"ok": False, "error": "result already consumed or expired"}
            return HTTP_OK, mp4, metrics

    def mark_result_consumed(self, job_id: str) -> None:
        with self._lock:
            r = self._jobs.get(job_id)
            if r is not None:
                r["mp4_bytes"] = None
            self._prune_locked(time.monotonic())

    def pop_result(self, job_id: str) -> tuple[int, bytes | None, dict[str, Any]]:
        code, mp4, metrics = self.peek_result(job_id)
        if code == HTTP_OK and mp4 is not None:
            self.mark_result_consumed(job_id)
        return code, mp4, metrics


class _ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def create_gateway_server(cfg: GatewayConfig) -> http.server.ThreadingHTTPServer:
    job_store = _AsyncJobStore(cfg)
    stack_manager = _StackSwitchManager(cfg, job_store)

    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = HTTP_CONN_TIMEOUT_S

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[h3-video-api] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, code: int, obj: dict[str, Any], *, close: bool = False) -> None:
            raw = json.dumps(obj).encode("utf-8")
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
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, TimeoutError, socket.timeout, OSError):
                self.close_connection = True

        def _send_mp4(self, mp4_bytes: bytes, meta: dict[str, Any]) -> bool:
            try:
                self.send_response(HTTP_OK)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(len(mp4_bytes)))
                self.send_header("X-H3-Metrics", _compact_metrics_header(meta))
                self.end_headers()
                self.wfile.write(mp4_bytes)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, TimeoutError, socket.timeout, OSError):
                self.close_connection = True
                return False

        def _parse_generate_request(self) -> GenerateRequest | None:
            if self.headers.get("Transfer-Encoding"):
                self._send_json(
                    HTTP_BAD_REQUEST,
                    {"ok": False, "error": "chunked Transfer-Encoding is not supported"},
                    close=True,
                )
                return None
            try:
                content_len = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": "invalid Content-Length"}, close=True)
                return None
            if content_len <= 0:
                self._send_json(
                    HTTP_BAD_REQUEST,
                    {"ok": False, "error": f"payload size {content_len} must be > 0"},
                    close=True,
                )
                return None
            if content_len > MAX_REQUEST_BYTES:
                self._send_json(
                    HTTP_PAYLOAD_TOO_LARGE,
                    {"ok": False, "error": f"payload size {content_len} out of bounds (max {MAX_REQUEST_BYTES})"},
                    close=True,
                )
                return None
            try:
                raw_body = self.rfile.read(content_len)
                if len(raw_body) != content_len:
                    self._send_json(
                        HTTP_BAD_REQUEST,
                        {"ok": False, "error": f"truncated request body ({len(raw_body)}/{content_len} bytes)"},
                        close=True,
                    )
                    return None
                payload = json.loads(raw_body.decode("utf-8"))
                return validate_generate_payload(payload)
            except BadRequestError as exc:
                self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": str(exc)})
                return None
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": f"invalid JSON: {exc}"})
                return None
            except (TimeoutError, socket.timeout, ConnectionResetError, BrokenPipeError, OSError):
                self.close_connection = True
                return None

        def _parse_json_object(self, max_bytes: int) -> dict[str, Any] | None:
            if self.headers.get("Transfer-Encoding"):
                self._send_json(
                    HTTP_BAD_REQUEST,
                    {"ok": False, "error": "chunked Transfer-Encoding is not supported"},
                    close=True,
                )
                return None
            try:
                content_len = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": "invalid Content-Length"}, close=True)
                return None
            if content_len <= 0 or content_len > max_bytes:
                self._send_json(
                    HTTP_PAYLOAD_TOO_LARGE if content_len > max_bytes else HTTP_BAD_REQUEST,
                    {"ok": False, "error": f"payload size {content_len} out of bounds (max {max_bytes})"},
                    close=True,
                )
                return None
            try:
                raw_body = self.rfile.read(content_len)
                if len(raw_body) != content_len:
                    self._send_json(
                        HTTP_BAD_REQUEST,
                        {"ok": False, "error": f"truncated request body ({len(raw_body)}/{content_len} bytes)"},
                        close=True,
                    )
                    return None
                payload = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": f"invalid JSON: {exc}"})
                return None
            except (TimeoutError, socket.timeout, ConnectionResetError, BrokenPipeError, OSError):
                self.close_connection = True
                return None
            if not isinstance(payload, dict):
                self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": "JSON body must be an object"})
                return None
            return payload

        def do_GET(self) -> None:
            req_path = urllib.parse.urlsplit(self.path).path
            if req_path == "/health":
                info = get_health_info(cfg)
                self._send_json(HTTP_OK if info["ok"] else HTTP_BAD_GATEWAY, info)
                return
            if req_path == "/stack":
                self._send_json(HTTP_OK, stack_manager.get_stack_status())
                return
            if req_path == "/metrics":
                info = get_metrics_info(cfg, job_store, stack_manager)
                self._send_json(HTTP_OK, info)
                return
            if req_path == "/capabilities":
                self._send_json(HTTP_OK, get_capabilities_info(cfg))
                return
            if req_path.startswith("/jobs/"):
                rest = req_path[len("/jobs/") :]
                if rest.endswith("/result"):
                    jid = rest[: -len("/result")]
                    if not SAFE_JOB_ID_RE.match(jid):
                        self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": "invalid job_id"})
                        return
                    code, mp4_bytes, meta = job_store.peek_result(jid)
                    if code != HTTP_OK or mp4_bytes is None:
                        self._send_json(code, meta)
                        return
                    if self._send_mp4(mp4_bytes, meta):
                        job_store.mark_result_consumed(jid)
                    return
                if not SAFE_JOB_ID_RE.match(rest):
                    self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": "invalid job_id"})
                    return
                st = job_store.status(rest)
                if st is None:
                    self._send_json(HTTP_NOT_FOUND, {"ok": False, "error": "job not found"})
                    return
                self._send_json(HTTP_OK, st)
                return
            self._send_json(HTTP_NOT_FOUND, {"ok": False, "error": "not found"})

        def do_POST(self) -> None:
            req_path = urllib.parse.urlsplit(self.path).path
            if req_path == "/stack":
                payload = self._parse_json_object(MAX_STACK_REQUEST_BYTES)
                if payload is None:
                    return
                owner_tok = self.headers.get(OWNER_TOKEN_HEADER)
                code, resp_obj = stack_manager.request_switch(
                    payload.get("stack"),
                    owner_token=owner_tok,
                    caller_prompt_id=payload.get("caller_prompt_id"),
                )
                self._send_json(code, resp_obj)
                return
            if req_path == "/jobs":
                req = self._parse_generate_request()
                if req is None:
                    return
                try:
                    _jid, st = stack_manager.try_enter_job_submission(lambda: job_store.submit(req))
                except _StackSwitchingConflictError as exc:
                    self._send_json(HTTP_CONFLICT, {"ok": False, "error": str(exc)})
                    return
                except RuntimeError as exc:
                    self._send_json(HTTP_TOO_MANY_REQUESTS, {"ok": False, "error": str(exc)})
                    return
                self._send_json(HTTP_ACCEPTED, st)
                return
            if req_path.startswith("/jobs/") and req_path.endswith("/cancel"):
                jid = req_path[len("/jobs/") : -len("/cancel")]
                if not SAFE_JOB_ID_RE.match(jid):
                    self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": "invalid job_id"})
                    return
                # Drain any small request body cleanly for HTTP/1.1 keep-alive safety
                try:
                    clen = int(self.headers.get("Content-Length", "0"))
                    if 0 < clen <= CANCEL_DRAIN_MAX_BYTES:
                        self.rfile.read(clen)
                    elif clen > CANCEL_DRAIN_MAX_BYTES:
                        self.close_connection = True
                except (ValueError, OSError):
                    self.close_connection = True
                st = job_store.cancel(jid)
                if st is None:
                    self._send_json(HTTP_NOT_FOUND, {"ok": False, "error": "job not found"})
                    return
                self._send_json(HTTP_OK, st)
                return
            if req_path != "/generate":
                self._send_json(HTTP_NOT_FOUND, {"ok": False, "error": "not found"})
                return
            req = self._parse_generate_request()
            if req is None:
                return

            try:
                stack_manager.try_enter_sync_generate()
            except _StackSwitchingConflictError as exc:
                self._send_json(HTTP_CONFLICT, {"ok": False, "error": str(exc)})
                return

            sync_id, sync_cancel, sync_on_pid = job_store.register_sync_job()
            try:
                mp4_bytes, metrics = execute_generate(
                    cfg,
                    req,
                    cancel_event=sync_cancel,
                    on_prompt_id=sync_on_pid,
                )
            except _JobCancelledError as exc:
                self._send_json(HTTP_GONE, {"ok": False, "error": str(exc)})
                return
            except QualityGateFailedError as exc:
                job_store.record_error()
                self._send_json(HTTP_UNPROCESSABLE, {"ok": False, "error": str(exc), "metrics": exc.metrics})
                return
            except TimeoutError as exc:
                job_store.record_error()
                self._send_json(HTTP_GATEWAY_TIMEOUT, {"ok": False, "error": str(exc)})
                return
            except Exception as exc:
                job_store.record_error()
                print(f"[h3-video-api] ERROR: {exc}", flush=True)
                self._send_json(HTTP_INTERNAL_ERROR, {"ok": False, "error": str(exc)})
                return
            finally:
                job_store.unregister_sync_job(sync_id)
                stack_manager.leave_sync_generate()

            self._send_mp4(mp4_bytes, metrics)

    server = _ReusableThreadingHTTPServer((cfg.host, cfg.port), _Handler)
    server.job_store = job_store  # type: ignore[attr-defined]
    server.stack_manager = stack_manager  # type: ignore[attr-defined]
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Guarded HTTP gateway for MiniMax H3 v3")
    parser.add_argument("--host", default=os.environ.get("H3_VIDEO_API_HOST", DEFAULT_BIND_HOST))
    parser.add_argument("--port", type=int, default=int(os.environ.get("H3_VIDEO_API_PORT", str(DEFAULT_BIND_PORT))))
    parser.add_argument("--comfy-url", default=os.environ.get("H3_COMFY_URL", DEFAULT_COMFY_URL))
    parser.add_argument("--comfy-input-dir", default=os.environ.get("H3_COMFY_INPUT_DIR", DEFAULT_COMFY_INPUT_DIR))
    parser.add_argument("--comfy-output-dir", default=os.environ.get("H3_COMFY_OUTPUT_DIR", DEFAULT_COMFY_OUTPUT_DIR))
    parser.add_argument("--ready-file", default=os.environ.get("H3_READY_FILE", DEFAULT_READY_FILE))
    parser.add_argument("--image-backend-url", default=os.environ.get("H3_IMAGE_BACKEND_URL", DEFAULT_IMAGE_BACKEND_URL))
    parser.add_argument("--stack-script", default=os.environ.get("H3_STACK_SCRIPT", DEFAULT_STACK_SCRIPT))
    parser.add_argument("--stack-lock-file", default=os.environ.get("H3_STACK_LOCK_FILE", DEFAULT_STACK_LOCK_FILE))
    parser.add_argument("--owner-token-file", default=os.environ.get("H3_OWNER_TOKEN_FILE", DEFAULT_OWNER_TOKEN_FILE))
    parser.add_argument(
        "--stack-cooldown-s",
        type=float,
        default=float(os.environ.get("H3_STACK_SWITCH_COOLDOWN_S", str(DEFAULT_STACK_SWITCH_COOLDOWN_S))),
    )
    parser.add_argument("--stack-timeout-s", type=float, default=DEFAULT_STACK_SWITCH_TIMEOUT_S)
    parser.add_argument("--timeout-s", type=float, default=DEFAULT_JOB_TIMEOUT_S)
    parser.add_argument("--no-ckpt-switch", action="store_true")
    parser.add_argument("--disable-stack-switch", action="store_true")
    args = parser.parse_args()

    owner_tok_path = Path(args.owner_token_file)
    try:
        ensure_owner_token_file(owner_tok_path)
    except Exception as exc:
        print(f"[h3-video-api] WARN: could not initialize owner token file {owner_tok_path} ({exc})", flush=True)

    cfg = GatewayConfig(
        host=args.host,
        port=args.port,
        comfy_url=args.comfy_url,
        comfy_input_dir=Path(args.comfy_input_dir),
        comfy_output_dir=Path(args.comfy_output_dir),
        ready_file=Path(args.ready_file),
        job_timeout_s=args.timeout_s,
        allow_ckpt_switch=not args.no_ckpt_switch,
        image_backend_url=args.image_backend_url,
        stack_script=Path(args.stack_script),
        stack_lock_file=Path(args.stack_lock_file),
        owner_token_file=owner_tok_path,
        allow_stack_switch=not args.disable_stack_switch,
        stack_switch_cooldown_s=max(0.0, float(args.stack_cooldown_s)),
        stack_switch_timeout_s=max(MIN_STACK_SWITCH_TIMEOUT_S, float(args.stack_timeout_s)),
    )
    reconciled = reconcile_orphan_prompts_on_startup(cfg)
    if reconciled:
        print(f"[h3-video-api] startup cancelled {len(reconciled)} orphaned ComfyUI prompt(s): {reconciled}", flush=True)
    swept = sweep_orphan_api_temps(cfg.comfy_input_dir, comfy_output_dir=cfg.comfy_output_dir)
    if swept:
        print(
            f"[h3-video-api] startup swept {len(swept)} orphan temp file(s): {swept[:ORPHAN_LOG_PREVIEW_MAX]}",
            flush=True,
        )

    srv = create_gateway_server(cfg)
    shutdown_started = threading.Event()

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        if shutdown_started.is_set():
            return
        shutdown_started.set()
        print("[h3-video-api] SIGTERM received; shutting down HTTP server and cancelling active jobs...", flush=True)
        threading.Thread(target=srv.shutdown, name="h3-video-api-shutdown", daemon=True).start()

    signal.signal(signal.SIGTERM, _on_sigterm)
    print(
        f"[h3-video-api] listening on http://{cfg.host}:{cfg.port} -> comfy={cfg.comfy_url} "
        f"(allow_ckpt_switch={cfg.allow_ckpt_switch})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        js = getattr(srv, "job_store", None)
        if js is not None:
            n_can = js.cancel_all_active()
            if n_can:
                print(f"[h3-video-api] shutdown cancelled {n_can} active job(s)", flush=True)
            js.close()
        srv.server_close()


if __name__ == "__main__":
    main()
