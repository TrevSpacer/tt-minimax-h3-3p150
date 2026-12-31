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
from collections import deque
from dataclasses import dataclass, field
import errno
import glob
import hashlib
import hmac
import http.server
import inspect
import json
import math
import os
import re
import secrets
import selectors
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
from typing import Any, Callable, Sequence
import urllib.error
import urllib.parse
import urllib.request
import uuid

_TOOLS_DIR_STR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR_STR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR_STR)
import h3_queue_scheduler as _sched  # noqa: E402

DEFAULT_BIND_HOST = "127.0.0.1"
DEFAULT_SCHEDULER_LOG_PATH = Path.home() / ".local" / "state" / "h3-scheduler" / "events.jsonl"
DEFAULT_QUEUE_WAIT_TIMEOUT_S = float(os.environ.get("H3_QUEUE_WAIT_TIMEOUT_S", str(_sched.DEFAULT_QUEUE_WAIT_TIMEOUT_S)))
SCHEDULER_WATCHDOG_POLL_S = 2.5
SCHEDULER_HOLD_LEASE_S = 10.0
SCHEDULER_HTTP_TIMEOUT_S = 5.0
SCHEDULER_BODY_MAX_BYTES = 16384
TELEMETRY_DEFAULT_LIMIT = 500
TELEMETRY_MAX_LIMIT = 2000
DEFAULT_LORA_NONE_LABEL = "None (Main Model)"
DEFAULT_LORA_SCALE = 1.0
LORA_SCALE_MIN = -4.0
LORA_SCALE_MAX = 4.0
LORA_SCAN_MAX_DEPTH = 3
LORA_MIB_DIV = float(1024 * 1024)
LORA_MIB_ROUND_DIGITS = 1
DEFAULT_LORA_DIRS: tuple[Path, ...] = (Path("$HOME/h3_lora"), Path("./models/loras"))
SAFE_LORA_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/\-]{0,127}$")


def parse_lora_dirs(raw: str | None = None) -> tuple[Path, ...]:
    """Parse os.pathsep-delimited H3_LORA_DIRS with env-var and tilde expansion (pure stdlib, TORCH_MAPS=0)."""
    val = os.environ.get("H3_LORA_DIRS") if raw is None else raw
    if not val or not str(val).strip():
        return DEFAULT_LORA_DIRS
    out: list[Path] = []
    for part in str(val).split(os.pathsep):
        cleaned = part.strip()
        if cleaned:
            out.append(Path(os.path.expanduser(os.path.expandvars(cleaned))))
    return tuple(out) if out else DEFAULT_LORA_DIRS


def _is_contained_lora_file(root_real: str, cand_path: str) -> bool:
    rel = os.path.relpath(cand_path, root_real)
    if rel == "." or rel.startswith("..") or os.path.isabs(rel):
        return False
    cur = root_real
    for part in rel.split(os.sep):
        if part in ("", ".", ".."):
            return False
        cur = os.path.join(cur, part)
        if os.path.islink(cur):
            return False
    real_c = os.path.realpath(cur)
    if not real_c.startswith(root_real + os.sep):
        return False
    try:
        st = os.lstat(cur)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode)


def _safe_ready_lora_scale(ready: dict[str, Any]) -> float:
    raw = ready.get("active_lora_scale", DEFAULT_LORA_SCALE)
    if raw is None or isinstance(raw, bool):
        return float(DEFAULT_LORA_SCALE)
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return float(DEFAULT_LORA_SCALE)
    return val if math.isfinite(val) else float(DEFAULT_LORA_SCALE)


MAX_READY_FILE_BYTES = 65536


def _read_ready_file_safe(ready_file: Path) -> tuple[int | None, dict[str, Any]]:
    """Read h6.ready via O_RDONLY|O_NOFOLLOW|O_NONBLOCK + fstat(S_ISREG, <= MAX_READY_FILE_BYTES)."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = -1
    try:
        fd = os.open(str(ready_file), flags)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_READY_FILE_BYTES:
            return None, {}
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw = fh.read(MAX_READY_FILE_BYTES + 1)
        if len(raw) > MAX_READY_FILE_BYTES:
            return None, {}
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            return None, {}
        return int(st.st_mtime_ns), parsed
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None, {}
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def _read_ready_dict(ready_file: Path) -> dict[str, Any]:
    return _read_ready_file_safe(ready_file)[1]


def discover_loras_catalog(cfg: GatewayConfig) -> dict[str, Any]:
    """Pure-stdlib LoRA catalog for GET/HEAD /v1/loras (TORCH_MAPS=0, zero raw host paths)."""
    seen: set[str] = set()
    items: list[dict[str, Any]] = []
    for raw_dir in cfg.lora_dirs:
        d_str = os.path.expanduser(os.path.expandvars(str(raw_dir)))
        if not d_str or os.path.islink(d_str) or not os.path.isdir(d_str):
            continue
        root_real = os.path.realpath(d_str)
        for cur_root, subdirs, files in os.walk(root_real, followlinks=False):
            rel_root = os.path.relpath(cur_root, root_real)
            depth = 0 if rel_root == "." else len(rel_root.split(os.sep))
            if depth >= LORA_SCAN_MAX_DEPTH:
                subdirs[:] = []
            else:
                subdirs[:] = sorted(sd for sd in subdirs if not os.path.islink(os.path.join(cur_root, sd)))
            for fn in sorted(files):
                if not fn.endswith(".safetensors"):
                    continue
                full = os.path.join(cur_root, fn)
                if not _is_contained_lora_file(root_real, full):
                    continue
                rel_p = os.path.relpath(full, root_real).replace(os.sep, "/")
                lid = rel_p[: -len(".safetensors")]
                if (
                    lid in seen
                    or any(seg in ("", ".", "..") for seg in lid.split("/"))
                    or not SAFE_LORA_ID_RE.match(lid)
                ):
                    continue
                try:
                    sz = int(os.lstat(full).st_size)
                except OSError:
                    continue
                if sz <= 0:
                    continue
                seen.add(lid)
                items.append({
                    "id": lid,
                    "label": lid.replace("/", " / "),
                    "size_mib": round(sz / LORA_MIB_DIV, LORA_MIB_ROUND_DIGITS),
                })
    items.sort(key=lambda x: x["id"])
    ready = _read_ready_dict(cfg.ready_file)
    return {
        "ok": True,
        "loras": items,
        "active_lora": str(ready.get("active_lora") or ""),
        "active_lora_scale": _safe_ready_lora_scale(ready),
        "lora_scale_bounds": {"min": LORA_SCALE_MIN, "max": LORA_SCALE_MAX, "default": DEFAULT_LORA_SCALE},
    }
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
AUTO_CARD_TASK_PREFIX = "auto-card-"
AUTO_CARD_HEARTBEAT_TTL_S = 180.0
FRIEND_COMFY_QUEUE_TIMEOUT_S = 1.0
KNOWN_INFERENCE_STACKS = frozenset({"h3image", "flux3"})
KNOWN_INFERENCE_PROC_NAMES = frozenset({"h6_server_fast.py", "h3_3card_fast.py", "h3_flux3_tp4.py", "h3_image_engine.py"})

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
MAX_SHIFT_VIDEO_OVERRIDE = 20.0
MIN_NORMALIZE_LUFS = -30.0
MAX_NORMALIZE_LUFS = 0.0
SEEDVR2_LOUDNORM_MAX_LUFS = -5.0
MAX_CUSTOM_AUDIO_PROMPT_CHARS = 1024
HTTP_PARTIAL_CONTENT = 206
HTTP_RANGE_NOT_SATISFIABLE = 416
SAFE_IDEMPOTENCY_KEY_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
IDEMPOTENCY_KEY_HEADER = "Idempotency-Key"
VIEW_STREAM_CHUNK_BYTES = 65536
RESULT_SPOOL_PREFIX = "_h3api_res_"
RESULT_SPOOL_MODE = 0o600
SSE_KEEPALIVE_S = 15.0
SYNC_EOF_POLL_S = 0.25
GATE_POLL_INTERVAL_S = 0.2
REF_MEDIA_NODE_ID_MIN = 20
DEFAULT_TIER_ESTIMATE_S = 60.0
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
MAX_STORED_JOBS = 128
MAX_ACTIVE_JOBS = max(8, int(os.environ.get("H3_MAX_ACTIVE_JOBS", str(_sched.DEFAULT_MAX_ACTIVE_JOBS))))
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
WS_EARLY_EVENT_BUFFER_MAX = 64
WS_RECONNECT_BASE_S = 0.5
WS_RECONNECT_MAX_S = 4.0
WS_RECONNECT_MAX_ATTEMPTS = 6
CANCEL_DRAIN_MAX_BYTES = 65536
WS_MAGIC_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
HTTP_ACCEPTED = 202
HTTP_CONFLICT = 409
HTTP_GONE = 410
HTTP_TOO_MANY_REQUESTS = 429
COMFY_NODE_STAGES: dict[str, str] = {
    "1": "Loading H3 Stack",
    "2": "Loading Source Video",
    "3": "Video USDU Tiled Refinement",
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
    "python3",
)

VALID_MODES = frozenset({"fl2va", "t2va", "ref2va", "video_usdu", "seedvr2_7b"})
SEEDVR2_MAX_W = 2560
SEEDVR2_MAX_H = 1440
SEEDVR2_MAX_SIDE = SEEDVR2_MAX_W
SEEDVR2_MAX_AREA = SEEDVR2_MAX_W * SEEDVR2_MAX_H
SEEDVR2_DEFAULT_W = 1920
SEEDVR2_DEFAULT_H = 1056
SEEDVR2_VALID_FUSIONS = frozenset({"adaptive", "tone-lock", "raw"})
SEEDVR2_DEFAULT_FUSION = "adaptive"
SEEDVR2_BIT_DEPTH_8 = 8
SEEDVR2_BIT_DEPTH_10 = 10
SEEDVR2_VALID_BIT_DEPTHS = frozenset({SEEDVR2_BIT_DEPTH_8, SEEDVR2_BIT_DEPTH_10})
SEEDVR2_DEFAULT_BIT_DEPTH = SEEDVR2_BIT_DEPTH_8
SEEDVR2_DEFAULT_SEED = 666
SEEDVR2_MAX_GRAIN_SIGMA = 6.0
VUSDU_MAX_W = 3840
VUSDU_MAX_H = 2176
VUSDU_MAX_SIDE = VUSDU_MAX_W
VUSDU_MAX_AREA = VUSDU_MAX_W * VUSDU_MAX_H
VUSDU_DEFAULT_W = 1920
VUSDU_DEFAULT_H = 1056
VUSDU_DEFAULT_TILE_W = 1024
VUSDU_DEFAULT_TILE_H = 576
VUSDU_DEFAULT_TILE_PADDING = 128
VUSDU_MIN_TILE_PADDING = 16
VUSDU_MAX_TILE_PADDING = 256
VUSDU_DEFAULT_DENOISE = 0.28
VUSDU_MIN_DENOISE = 0.05
VUSDU_MAX_DENOISE = 0.85
VUSDU_DEFAULT_STEPS = 5
VUSDU_MIN_STEPS = 2
VUSDU_MAX_STEPS = 16
VUSDU_DEFAULT_CFG_VIDEO = 1.0
VUSDU_MIN_CFG_VIDEO = 1.0
VUSDU_MAX_CFG_VIDEO = 4.0
VUSDU_DEFAULT_SHIFT_VIDEO = 5.0
VUSDU_MIN_SHIFT_VIDEO = 1.0
VUSDU_MAX_SHIFT_VIDEO = 15.0
UPSCALE_PRESET_TABLE: tuple[tuple[str, str, tuple[int, int] | None], ...] = (
    ("auto_1_5x", "Auto 1.5x Match Aspect (Zero Crop) [Default]", None),
    ("cinema_16_9", "2K Cinema 16:9 (1920x1056)", (1920, 1056)),
    ("portrait_9_16", "2K Portrait 9:16 (1056x1920)", (1056, 1920)),
    ("square_1_1", "2K Square 1:1 (1440x1440)", (1440, 1440)),
    ("custom", "Custom (width x height)", None),
)
UPSCALE_PRESET_KEY_TO_LABEL: dict[str, str] = {k: lbl for k, lbl, _d in UPSCALE_PRESET_TABLE}
UPSCALE_PRESET_LABEL_TO_KEY: dict[str, str] = {lbl: k for k, lbl, _d in UPSCALE_PRESET_TABLE}
UPSCALE_PRESET_FIXED_DIMS: dict[str, tuple[int, int] | None] = {k: d for k, _lbl, d in UPSCALE_PRESET_TABLE}
VALID_PROFILES = frozenset(
    {
        "bfp8_sparse",
        "bfp8_sparse_hi",
        "bfp8_fast",
        "bfp8_turbo",
        "pristine",
        "pristine_hifi4",
        "pristine_bf16",
        "pristine_bf16_hifi4",
    }
)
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
FL2VA_LAST_FRAME_PREFIX = (
    "For the target video, at the end of the target video, <Picture 1> (from [Shot 1]) is fully referenced."
)
FL2VA_FIRST_LAST_FRAME_PREFIX = (
    "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced, "
    "and at the end of the target video, <Picture 2> (from [Shot 1]) is fully referenced."
)
DEFAULT_SOUNDSCAPE = "Natural ambient room tone. No voices, no speech."
DIALOGUE_SOUNDSCAPE = "Natural cinematic ambient soundscape with clear spoken dialogue matching the scene."
MUSIC_SCORE_DEFAULT = "Cinematic musical score matching the prompt."
NEGATION_PREFIX_RE = re.compile(
    r"(?:^|[\s,.;:(])(?:no|without|silent|zero|not|never|neither|nor)\s+(?:\w+\s+){0,2}$",
    re.IGNORECASE,
)
SPEECH_CUE_RE = re.compile(
    r'\b(says?|speaks?|speaking|spoken|whispers?|shouts?|yells?|dialogue|dialog|voice|voices|narrat\w+|sings?|singing|speech|monologue|conversation)\b|"[^"]{2,}"',
    re.IGNORECASE,
)
MUSIC_CUE_RE = re.compile(
    r"\b(music|musical|orchestra\w*|symphon\w*|violin|cello|piano|guitar|drums?|soundtrack|score|melody|choir|choral|synth|strings|brass|song)\b",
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
    "pristine_hifi4": "pristine_hifi4 — HiFi4 Matmuls + BF16 Residuals (33.7 dB Co-Resident, 0 B DRAM)",
    "pristine_bf16": "pristine_bf16 — Pure BF16 Reference (Gold Master)",
    "pristine_bf16_hifi4": "pristine_bf16_hifi4 — Pure BF16 + HiFi4 Matmuls (35.3 dB Gold Master)",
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
HTTP_NOT_MODIFIED = 304
QUEUE_ETAG_BYTES = 12
HTTP_BAD_REQUEST = 400
HTTP_FORBIDDEN = 403
HTTP_PAYLOAD_TOO_LARGE = 413
HTTP_UNPROCESSABLE = 422
HTTP_LOCKED = 423
HTTP_NOT_FOUND = 404
HTTP_INTERNAL_ERROR = 500
HTTP_BAD_GATEWAY = 502
HTTP_SERVICE_UNAVAILABLE = 503
HTTP_GATEWAY_TIMEOUT = 504


class _ServiceShuttingDownError(RuntimeError):
    """Raised when a job is submitted after graceful shutdown has begun (maps to HTTP 503)."""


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
    tenant_uids: dict[int, str] = field(default_factory=lambda: _sched.parse_tenant_uids(os.environ.get("H3_TENANT_UIDS")))
    queue_wait_timeout_s: float = DEFAULT_QUEUE_WAIT_TIMEOUT_S
    max_active_jobs: int = MAX_ACTIVE_JOBS
    scheduler_log_path: Path | None = None
    telemetry_retention_s: float = _sched.DEFAULT_TELEMETRY_RETENTION_S
    trusted_operator_ips: frozenset[str] = field(
        default_factory=lambda: _sched.parse_trusted_ips(os.environ.get("H3_OPERATOR_IPS"))
    )
    friend_comfy_url: str | None = field(
        default_factory=lambda: (os.environ.get("H3_FRIEND_COMFY_URL") or "").strip() or None
    )
    seedvr2_exec_fn: Callable[..., tuple[bytes, dict[str, Any]]] | None = None
    lora_dirs: tuple[Path, ...] = field(default_factory=lambda: parse_lora_dirs(os.environ.get("H3_LORA_DIRS")))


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
    shift_video_override: float = 0.0
    soundscape: str | None = None
    music: str | None = None
    batch_id: str | None = None
    atomic_group: str | None = None
    source_video: bytes | None = None
    tile_w: int = VUSDU_DEFAULT_TILE_W
    tile_h: int = VUSDU_DEFAULT_TILE_H
    tile_padding: int = VUSDU_DEFAULT_TILE_PADDING
    denoise: float = VUSDU_DEFAULT_DENOISE
    usdu_steps: int = VUSDU_DEFAULT_STEPS
    usdu_cfg_video: float = VUSDU_DEFAULT_CFG_VIDEO
    usdu_shift_video: float = VUSDU_DEFAULT_SHIFT_VIDEO
    seam_fix: bool = False
    seedvr2_fusion: str = SEEDVR2_DEFAULT_FUSION
    seedvr2_bit_depth: int = SEEDVR2_DEFAULT_BIT_DEPTH
    seedvr2_grain_sigma: float = 0.0
    resolution_preset: str = "custom"
    caller_prompt_id: str | None = None
    lora_name: str = ""
    lora_scale: float = DEFAULT_LORA_SCALE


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


MAGIC_MIN_BYTES = 12
MAGIC_FOURCC_START = 4
MAGIC_FOURCC_END = 8
MP3_SYNC_BYTE0 = 0xFF
MP3_SYNC_MASK = 0xE0
NEGATION_LOOKBACK_CHARS = 48


def _check_video_magic(data: bytes, label: str) -> bytes:
    is_mp4_mov = len(data) >= MAGIC_MIN_BYTES and data[MAGIC_FOURCC_START:MAGIC_FOURCC_END] == b"ftyp"
    is_mkv_webm = data.startswith(b"\x1a\x45\xdf\xa3")
    is_avi = len(data) >= MAGIC_MIN_BYTES and data[:MAGIC_FOURCC_START] == b"RIFF" and data[MAGIC_FOURCC_END:MAGIC_MIN_BYTES] == b"AVI "
    if not (is_mp4_mov or is_mkv_webm or is_avi):
        raise BadRequestError(f"{label} is not a valid MP4/MOV/WebM/MKV/AVI video container")
    return data


def _video_ext(data: bytes) -> str:
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return ".mkv"
    if len(data) >= MAGIC_MIN_BYTES and data[:MAGIC_FOURCC_START] == b"RIFF" and data[MAGIC_FOURCC_END:MAGIC_MIN_BYTES] == b"AVI ":
        return ".avi"
    return ".mp4"


def _check_audio_magic(data: bytes, label: str) -> bytes:
    is_wav = len(data) >= MAGIC_MIN_BYTES and data[:MAGIC_FOURCC_START] == b"RIFF" and data[MAGIC_FOURCC_END:MAGIC_MIN_BYTES] == b"WAVE"
    is_flac = data.startswith(b"fLaC")
    is_ogg = data.startswith(b"OggS")
    is_mp3 = data.startswith(b"ID3") or (
        len(data) >= 2 and data[0] == MP3_SYNC_BYTE0 and (data[1] & MP3_SYNC_MASK) == MP3_SYNC_MASK
    )
    is_m4a = len(data) >= MAGIC_MIN_BYTES and data[MAGIC_FOURCC_START:MAGIC_FOURCC_END] == b"ftyp"
    if not (is_wav or is_flac or is_ogg or is_mp3 or is_m4a):
        raise BadRequestError(f"{label} is not a valid WAV/FLAC/OGG/MP3/M4A audio container")
    return data


def _audio_ext(data: bytes) -> str:
    if data.startswith(b"fLaC"):
        return ".flac"
    if data.startswith(b"OggS"):
        return ".ogg"
    if data.startswith(b"ID3") or (
        len(data) >= 2 and data[0] == MP3_SYNC_BYTE0 and (data[1] & MP3_SYNC_MASK) == MP3_SYNC_MASK
    ):
        return ".mp3"
    if len(data) >= MAGIC_MIN_BYTES and data[MAGIC_FOURCC_START:MAGIC_FOURCC_END] == b"ftyp":
        return ".m4a"
    return ".wav"


def _has_unnegated_cue(pattern: re.Pattern[str], text: str) -> bool:
    for match in pattern.finditer(text):
        prefix = text[max(0, match.start() - NEGATION_LOOKBACK_CHARS) : match.start()]
        if not NEGATION_PREFIX_RE.search(prefix):
            return True
    return False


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
    if mode == "seedvr2_7b":
        if pos is None:
            pos = ""
        elif not isinstance(pos, str):
            raise BadRequestError("positive_prompt must be a string")
    elif not isinstance(pos, str) or not pos.strip():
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

    seed_default = SEEDVR2_DEFAULT_SEED if mode == "seedvr2_7b" else DEFAULT_SEED
    seed = _parse_int_bounded(payload.get("seed"), seed_default, 0, MAX_SEED, "seed")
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
        if mode in ("seedvr2_7b", "video_usdu") and norm_lufs != 0.0 and norm_lufs > SEEDVR2_LOUDNORM_MAX_LUFS:
            raise BadRequestError(
                f"{mode} normalize_lufs must be 0.0 (off) or in [{MIN_NORMALIZE_LUFS}, {SEEDVR2_LOUDNORM_MAX_LUFS}] "
                f"(loudnorm requires target <= -5.0), got {raw_lufs!r}"
            )
    eta_ov = _parse_float_bounded(payload.get("eta_override"), -1.0, MIN_ETA_OVERRIDE, MAX_ETA_OVERRIDE, "eta_override")
    shift_v_ov = _parse_float_bounded(
        payload.get("shift_video_override"), 0.0, 0.0, MAX_SHIFT_VIDEO_OVERRIDE, "shift_video_override"
    )

    def _opt_audio_text(key: str) -> str | None:
        raw_v = payload.get(key)
        if raw_v is None:
            return None
        if not isinstance(raw_v, str):
            raise BadRequestError(f"{key} must be a string")
        cleaned = raw_v.strip()
        if not cleaned:
            return None
        if len(cleaned) > MAX_CUSTOM_AUDIO_PROMPT_CHARS:
            raise BadRequestError(f"{key} exceeds {MAX_CUSTOM_AUDIO_PROMPT_CHARS} chars")
        return cleaned

    soundscape_opt = _opt_audio_text("soundscape")
    music_opt = _opt_audio_text("music")

    width = _snap_dim(payload.get("width"), DEFAULT_W)
    height = _snap_dim(payload.get("height"), DEFAULT_H)
    resolution_preset = "custom"
    if mode in ("video_usdu", "seedvr2_7b"):
        raw_rp = payload.get("resolution_preset")
        if raw_rp is not None and str(raw_rp).strip():
            rp_s = str(raw_rp).strip()
            if rp_s in UPSCALE_PRESET_LABEL_TO_KEY:
                resolution_preset = UPSCALE_PRESET_LABEL_TO_KEY[rp_s]
            elif rp_s.lower() in UPSCALE_PRESET_KEY_TO_LABEL:
                resolution_preset = rp_s.lower()
            else:
                raise BadRequestError(
                    f"Unsupported resolution_preset {raw_rp!r}; expected one of {sorted(UPSCALE_PRESET_KEY_TO_LABEL)}"
                )

        def _parse_upscale_dim(raw: Any, default: int, max_side: int, label: str) -> int:
            if isinstance(raw, bool):
                raise BadRequestError(f"Invalid dimension {label}: {raw!r}")
            try:
                val = int(raw) if raw is not None else default
            except (TypeError, ValueError) as exc:
                raise BadRequestError(f"Invalid dimension {label}: {raw!r}") from exc
            if val < MIN_DIM_PX or val > max_side:
                raise BadRequestError(f"Dimension {label}={val} out of bounds [{MIN_DIM_PX}, {max_side}]")
            snapped = (val // CANVAS_MULTIPLE) * CANVAS_MULTIPLE
            if snapped < MIN_DIM_PX:
                raise BadRequestError(f"Dimension {label}={val} below minimum {MIN_DIM_PX} after {CANVAS_MULTIPLE}px alignment")
            return snapped

        max_side = VUSDU_MAX_SIDE if mode == "video_usdu" else SEEDVR2_MAX_SIDE
        max_area = VUSDU_MAX_AREA if mode == "video_usdu" else SEEDVR2_MAX_AREA
        def_w = VUSDU_DEFAULT_W if mode == "video_usdu" else SEEDVR2_DEFAULT_W
        def_h = VUSDU_DEFAULT_H if mode == "video_usdu" else SEEDVR2_DEFAULT_H
        if resolution_preset == "auto_1_5x":
            width, height = 0, 0
        elif UPSCALE_PRESET_FIXED_DIMS.get(resolution_preset) is not None:
            fixed_wh = UPSCALE_PRESET_FIXED_DIMS[resolution_preset]
            assert fixed_wh is not None
            width, height = fixed_wh
        else:
            width = _parse_upscale_dim(payload.get("width"), def_w, max_side, "width")
            height = _parse_upscale_dim(payload.get("height"), def_h, max_side, "height")
            if (width * height) > max_area:
                raise BadRequestError(
                    f"Upscale dimensions {width}x{height} ({width * height} px) exceed max area {max_area} px"
                )
    length = _snap_frames(payload.get("length"))

    raw_qg = payload.get("quality_gate")
    quality_gate = (
        False if mode in ("video_usdu", "seedvr2_7b") else (length >= QUALITY_GATE_MIN_FRAMES)
    ) if raw_qg is None else _parse_bool_flag(raw_qg, "quality_gate")
    raw_retries = payload.get("max_retries")
    if raw_retries is None:
        max_retries = 0 if mode == "video_usdu" else DEFAULT_QUALITY_GATE_RETRIES
    else:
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

    def _decode_list(key: str, max_count: int, max_bytes: int, kind: str) -> tuple[bytes, ...]:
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
            if kind == "image":
                _check_image_magic(blob, f"{key}[{idx}]")
            elif kind == "video":
                _check_video_magic(blob, f"{key}[{idx}]")
            elif kind == "audio":
                _check_audio_magic(blob, f"{key}[{idx}]")
            out.append(blob)
        return tuple(out)

    ref_images = _decode_list("ref_images_b64", MAX_REF_IMAGES, MAX_IMAGE_BYTES, "image")
    ref_videos = _decode_list("ref_videos_b64", MAX_REF_VIDEOS, MAX_VIDEO_BYTES, "video")
    ref_audios = _decode_list("ref_audios_b64", MAX_REF_AUDIOS, MAX_AUDIO_BYTES, "audio")

    source_video = (
        _check_video_magic(_decode_b64_blob(payload["source_video_b64"], "source_video_b64", MAX_VIDEO_BYTES), "source_video_b64")
        if payload.get("source_video_b64")
        else None
    )
    tile_w = _parse_int_bounded(payload.get("tile_w"), VUSDU_DEFAULT_TILE_W, MIN_DIM_PX, MAX_DIM_PX, "tile_w")
    tile_h = _parse_int_bounded(payload.get("tile_h"), VUSDU_DEFAULT_TILE_H, MIN_DIM_PX, MAX_DIM_PX, "tile_h")
    tile_w = max(MIN_DIM_PX, (tile_w // CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    tile_h = max(MIN_DIM_PX, (tile_h // CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    tile_padding = _parse_int_bounded(
        payload.get("tile_padding"), VUSDU_DEFAULT_TILE_PADDING, VUSDU_MIN_TILE_PADDING, VUSDU_MAX_TILE_PADDING, "tile_padding"
    )
    raw_den = payload.get("denoise")
    if raw_den is None:
        usdu_denoise = VUSDU_DEFAULT_DENOISE
    else:
        if isinstance(raw_den, bool):
            raise BadRequestError(f"Invalid denoise: {raw_den!r}")
        try:
            usdu_denoise = float(raw_den)
        except (TypeError, ValueError) as exc:
            raise BadRequestError(f"Invalid denoise: {raw_den!r}") from exc
        if not math.isfinite(usdu_denoise) or not (VUSDU_MIN_DENOISE <= usdu_denoise <= VUSDU_MAX_DENOISE):
            raise BadRequestError(f"denoise must be finite in [{VUSDU_MIN_DENOISE}, {VUSDU_MAX_DENOISE}], got {raw_den!r}")
    usdu_steps = _parse_int_bounded(payload.get("steps"), VUSDU_DEFAULT_STEPS, VUSDU_MIN_STEPS, VUSDU_MAX_STEPS, "steps")
    usdu_cfg_video = _parse_float_bounded(
        payload.get("cfg_video"), VUSDU_DEFAULT_CFG_VIDEO, VUSDU_MIN_CFG_VIDEO, VUSDU_MAX_CFG_VIDEO, "cfg_video"
    )
    usdu_shift_video = _parse_float_bounded(
        payload.get("shift_video"), VUSDU_DEFAULT_SHIFT_VIDEO, VUSDU_MIN_SHIFT_VIDEO, VUSDU_MAX_SHIFT_VIDEO, "shift_video"
    )
    seam_fix = _parse_bool_flag(payload.get("seam_fix", False), "seam_fix")
    sv2_fusion = str(payload.get("fusion", SEEDVR2_DEFAULT_FUSION)).strip().lower()
    if sv2_fusion not in SEEDVR2_VALID_FUSIONS:
        raise BadRequestError(f"Unsupported fusion {sv2_fusion!r}; expected one of {sorted(SEEDVR2_VALID_FUSIONS)}")
    raw_bd = payload.get("bit_depth", SEEDVR2_DEFAULT_BIT_DEPTH)
    if isinstance(raw_bd, bool):
        raise BadRequestError(f"Invalid bit_depth: {raw_bd!r}")
    try:
        sv2_bit_depth = int(raw_bd)
    except (TypeError, ValueError) as exc:
        raise BadRequestError(f"Invalid bit_depth: {raw_bd!r}") from exc
    if sv2_bit_depth not in SEEDVR2_VALID_BIT_DEPTHS:
        raise BadRequestError(f"Unsupported bit_depth {sv2_bit_depth!r}; expected one of {sorted(SEEDVR2_VALID_BIT_DEPTHS)}")
    sv2_grain = _parse_float_bounded(payload.get("grain_sigma"), 0.0, 0.0, SEEDVR2_MAX_GRAIN_SIGMA, "grain_sigma")
    raw_cpid = payload.get("caller_prompt_id")
    caller_pid: str | None = None
    if raw_cpid is not None and str(raw_cpid).strip():
        if not isinstance(raw_cpid, str) or not SAFE_PROMPT_ID_RE.match(raw_cpid.strip()):
            raise BadRequestError("Invalid caller_prompt_id format")
        caller_pid = raw_cpid.strip()

    if mode == "video_usdu":
        if source_video is None:
            raise BadRequestError("video_usdu mode requires source_video_b64")
        if first_frame is not None or last_frame is not None or ref_images or ref_videos or ref_audios:
            raise BadRequestError("video_usdu mode only accepts source_video_b64, not keyframes or ref media")
        if tile_padding >= (min(tile_w, tile_h) // 2):
            raise BadRequestError(f"tile_padding ({tile_padding}) must be < min(tile_w, tile_h)//2 ({min(tile_w, tile_h) // 2})")
    elif mode == "seedvr2_7b":
        if source_video is None:
            raise BadRequestError("seedvr2_7b mode requires source_video_b64")
        if first_frame is not None or last_frame is not None or ref_images or ref_videos or ref_audios:
            raise BadRequestError("seedvr2_7b mode only accepts source_video_b64, not keyframes or ref media")
    elif source_video is not None:
        raise BadRequestError("source_video_b64 is only supported for mode='video_usdu' or mode='seedvr2_7b'")

    if mode == "t2va" and (first_frame is not None or last_frame is not None or ref_images or ref_videos or ref_audios):
        raise BadRequestError("t2va mode does not accept first/last frames or reference media; use fl2va or ref2va")
    if mode == "fl2va" and (ref_images or ref_videos or ref_audios):
        raise BadRequestError("fl2va mode does not accept ref_images_b64/ref_videos_b64/ref_audios_b64; use ref2va")
    if mode == "ref2va" and (first_frame is not None or last_frame is not None):
        raise BadRequestError("ref2va mode does not accept first_frame_b64/last_frame_b64; use fl2va or ref_images_b64")

    raw_lora_scale = payload.get("lora_scale", DEFAULT_LORA_SCALE)
    if raw_lora_scale is None:
        lora_scale_val = float(DEFAULT_LORA_SCALE)
    elif isinstance(raw_lora_scale, bool) or not isinstance(raw_lora_scale, (int, float)):
        raise BadRequestError(f"Invalid lora_scale: {raw_lora_scale!r}")
    else:
        lora_scale_val = float(raw_lora_scale)
        if not math.isfinite(lora_scale_val) or lora_scale_val < LORA_SCALE_MIN or lora_scale_val > LORA_SCALE_MAX:
            raise BadRequestError(f"lora_scale must be finite in [{LORA_SCALE_MIN}, {LORA_SCALE_MAX}], got {raw_lora_scale!r}")

    raw_lora_name = payload.get("lora_name")
    if raw_lora_name is None:
        lora_name_clean = ""
    elif not isinstance(raw_lora_name, str):
        raise BadRequestError(f"lora_name must be a string, got {type(raw_lora_name).__name__}")
    else:
        stripped_ln = raw_lora_name.strip()
        if not stripped_ln or stripped_ln.lower() in ("none", DEFAULT_LORA_NONE_LABEL.lower()):
            lora_name_clean = ""
        else:
            if (
                "\x00" in stripped_ln
                or "\\" in stripped_ln
                or stripped_ln.startswith("/")
                or any(seg in ("", ".", "..") for seg in stripped_ln.split("/"))
            ):
                raise BadRequestError(f"Unsafe lora_name rejected: {raw_lora_name!r}")
            if not SAFE_LORA_ID_RE.match(stripped_ln):
                raise BadRequestError(f"Invalid lora_name format: {raw_lora_name!r}")
            lora_name_clean = stripped_ln

    if lora_name_clean and mode in ("seedvr2_7b", "video_usdu"):
        raise BadRequestError(f"{mode} mode does not support runtime LoRA adapters; pass lora_name='' or '{DEFAULT_LORA_NONE_LABEL}'")
    if not lora_name_clean:
        lora_scale_val = float(DEFAULT_LORA_SCALE)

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
        shift_video_override=shift_v_ov,
        soundscape=soundscape_opt,
        music=music_opt,
        batch_id=_parse_opt_sched_tag(payload.get("batch_id"), "batch_id"),
        atomic_group=_parse_opt_sched_tag(payload.get("atomic_group"), "atomic_group"),
        source_video=source_video,
        tile_w=tile_w,
        tile_h=tile_h,
        tile_padding=tile_padding,
        denoise=usdu_denoise,
        usdu_steps=usdu_steps,
        usdu_cfg_video=usdu_cfg_video,
        usdu_shift_video=usdu_shift_video,
        seam_fix=seam_fix,
        seedvr2_fusion=sv2_fusion,
        seedvr2_bit_depth=sv2_bit_depth,
        seedvr2_grain_sigma=sv2_grain,
        resolution_preset=resolution_preset,
        caller_prompt_id=caller_pid,
        lora_name=lora_name_clean,
        lora_scale=lora_scale_val,
    )


def _parse_opt_sched_tag(raw: Any, label: str) -> str | None:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    try:
        return _sched.validate_tag(raw, label)
    except _sched.BadSchedulerInputError as exc:
        raise BadRequestError(str(exc)) from exc


def format_h3_positive_prompt(
    prompt: str,
    *,
    mode: str,
    has_first_frame: bool,
    has_last_frame: bool,
    soundscape: str | None = None,
    music: str | None = None,
) -> str:
    """Wrap plain fl2va/t2va prompts in MiniMax H3's native multimodal schema (preserves structured prompts verbatim)."""
    body = prompt.strip()
    if STRUCTURED_PROMPT_MARKER in body:
        return body
    if mode == "ref2va":
        if soundscape is None and music is None:
            return body
        ref_sections: list[str] = [body]
        if soundscape is not None and "overall_soundscape:" not in body:
            ref_sections.append(f"overall_soundscape:\n{soundscape}")
        if music is not None and "non_diegetic_music:" not in body:
            ref_sections.append(f"non_diegetic_music:\n{music}")
        return "\n\n".join(ref_sections)
    shot_line = body if body.startswith("[Shot") else f"[Shot 1] {body}"
    sections: list[str] = []
    if mode == "fl2va" and "<Picture 1>" not in body:
        if has_first_frame and has_last_frame:
            sections.append(FL2VA_FIRST_LAST_FRAME_PREFIX)
        elif has_first_frame:
            sections.append(FL2VA_FIRST_FRAME_PREFIX)
        elif has_last_frame:
            sections.append(FL2VA_LAST_FRAME_PREFIX)
    sections.append(f"{STRUCTURED_PROMPT_MARKER}\n{shot_line}")
    if soundscape is not None:
        snd_line = soundscape
    else:
        has_speech = _has_unnegated_cue(SPEECH_CUE_RE, body)
        snd_line = DIALOGUE_SOUNDSCAPE if has_speech else DEFAULT_SOUNDSCAPE
    if music is not None:
        mus_line = music
    else:
        has_music = _has_unnegated_cue(MUSIC_CUE_RE, body)
        mus_line = MUSIC_SCORE_DEFAULT if has_music else "N/A"
    sections.append(f"overall_soundscape:\n{snd_line}")
    sections.append(f"non_diegetic_music:\n{mus_line}")
    return "\n\n".join(sections)


def build_comfy_graph(
    req: GenerateRequest,
    staged: dict[str, Any],
    output_prefix: str,
    allow_ckpt_switch: bool,
) -> dict[str, Any]:
    """Build a strictly hardcoded ComfyUI API graph targeting local TTMiniMaxH3 nodes."""
    if req.mode == "video_usdu":
        src_name = staged.get("source_video")
        if not src_name:
            raise BadRequestError("video_usdu graph requires staged source_video")
        return {
            "1": {
                "class_type": "TTMiniMaxH3StackLoader",
                "inputs": {
                    "mode": MODE_KEY_TO_LABEL["fl2va"],
                    "profile": PROFILE_KEY_TO_LABEL[req.profile],
                    "canvas": CUSTOM_CANVAS_LABEL,
                    "duration": CUSTOM_DURATION_LABEL,
                    "auto_switch_ckpt": bool(allow_ckpt_switch),
                    "custom_width": req.tile_w,
                    "custom_height": req.tile_h,
                    "custom_frames": req.length,
                    "lora_name": DEFAULT_LORA_NONE_LABEL,
                    "lora_scale": DEFAULT_LORA_SCALE,
                },
            },
            "2": {
                "class_type": "LoadVideo",
                "inputs": {"file": src_name},
            },
            "3": {
                "class_type": "TTMiniMaxH3VideoUltimateUpscale",
                "inputs": {
                    "video": ["2", 0],
                    "resolution_preset": UPSCALE_PRESET_KEY_TO_LABEL.get(req.resolution_preset, UPSCALE_PRESET_KEY_TO_LABEL["custom"]),
                    "width": (req.width if req.width > 0 else VUSDU_DEFAULT_W),
                    "height": (req.height if req.height > 0 else VUSDU_DEFAULT_H),
                    "tile_w": req.tile_w,
                    "tile_h": req.tile_h,
                    "tile_padding": req.tile_padding,
                    "denoise": req.denoise,
                    "steps": req.usdu_steps,
                    "cfg_video": req.usdu_cfg_video,
                    "seed": req.seed,
                    "prompt": req.positive_prompt,
                    "negative_prompt": req.negative_prompt,
                    "model": ["1", 0],
                    "clip": ["1", 1],
                    "video_vae": ["1", 2],
                    "shift_video": req.usdu_shift_video,
                    "seam_fix": bool(req.seam_fix),
                    "profile": PROFILE_KEY_TO_LABEL[req.profile],
                    "quality_gate": False,
                    "normalize_lufs": float(req.normalize_lufs),
                },
            },
            "11": {
                "class_type": "SaveVideo",
                "inputs": {"video": ["3", 0], "filename_prefix": output_prefix, "format": "auto", "codec": "auto"},
            },
        }
    is_unguided = req.tier == "fast_daily_unguided"
    sampler_inputs: dict[str, Any] = {
        "model": ["1", 0],
        "positive": ["4", 0],
        "tier": TIER_KEY_TO_LABEL[req.tier],
        "seed": req.seed,
        "steps_override": req.steps_override,
        "cfg_video_override": req.cfg_video_override,
        "cfg_audio_override": req.cfg_audio_override,
        "eta_override": req.eta_override,
        "audio_mode": req.audio_mode,
    }
    if not is_unguided:
        sampler_inputs["negative"] = ["5", 0]
    if req.shift_video_override > 0.0:
        sampler_inputs["shift_video_override"] = req.shift_video_override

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
                "lora_name": (req.lora_name or DEFAULT_LORA_NONE_LABEL),
                "lora_scale": (DEFAULT_LORA_SCALE if not req.lora_name else req.lora_scale),
            },
        },
        "6": {
            "class_type": "TTMiniMaxH3CinemaSampler",
            "inputs": sampler_inputs,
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

    next_id = REF_MEDIA_NODE_ID_MIN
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

        ref_pos_fmt = format_h3_positive_prompt(
            req.positive_prompt,
            mode=req.mode,
            has_first_frame=False,
            has_last_frame=False,
            soundscape=req.soundscape,
            music=req.music,
        )
        cond_nodes = (("4", ref_pos_fmt),) if is_unguided else (("4", ref_pos_fmt), ("5", req.negative_prompt))
        for nid, prompt_txt in cond_nodes:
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
            soundscape=req.soundscape,
            music=req.music,
        )
        cond_nodes = (("4", pos_prompt_fmt),) if is_unguided else (("4", pos_prompt_fmt), ("5", req.negative_prompt))
        for nid, prompt_txt in cond_nodes:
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
            fd = -1
            return None
        if not os.path.samefile(fd, resolved):
            os.close(fd)
            fd = -1
            return None
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            data = fh.read(MAX_RESPONSE_MP4_BYTES + 1)
            return data if len(data) <= MAX_RESPONSE_MP4_BYTES else None
    except OSError:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        return None


def _safe_unlink_under(root_dir: Path, subfolder: str, filename: str) -> None:
    if not filename or not filename.startswith(TEMP_PREFIX):
        return
    if "/" in filename or "\\" in filename or "\x00" in filename or "\x00" in subfolder:
        return
    sub_parts = Path(subfolder).parts if subfolder else ()
    if (
        (subfolder and Path(subfolder).is_absolute())
        or any(p in ("", ".", "..", "/") or "\\" in p for p in sub_parts)
    ):
        return
    root = root_dir.resolve()
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    nofollow_dir_flags = dir_flags | getattr(os, "O_NOFOLLOW", 0)
    cur_fd = -1
    try:
        cur_fd = os.open(root, dir_flags)
        for part in sub_parts:
            next_fd = os.open(part, nofollow_dir_flags, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = next_fd
        st = os.lstat(filename, dir_fd=cur_fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid():
            return
        os.unlink(filename, dir_fd=cur_fd)
    except OSError:
        return
    finally:
        if cur_fd >= 0:
            try:
                os.close(cur_fd)
            except OSError:
                pass


def _http_get_json(url: str, timeout_s: float) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            raise
        finally:
            exc.close()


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
        try:
            body = exc.read().decode("utf-8", errors="replace")
        finally:
            exc.close()
        raise RuntimeError(f"ComfyUI HTTP {exc.code} at {url}: {body}") from exc


def _resolve_gate_python() -> str:
    env_py = (os.environ.get("H3_GATE_PYTHON") or "").strip()
    if env_py and os.path.isfile(env_py):
        return env_py
    for cand in DEFAULT_GATE_PYTHON_CANDIDATES:
        if os.path.isfile(cand):
            return cand
    return sys.executable


def _cleanup_subprocess(proc: subprocess.Popen[Any] | None) -> None:
    """Kill/reap any still-running process group and close stdout/stderr pipes unconditionally."""
    if proc is None:
        return
    try:
        if proc.poll() is None:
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
                try:
                    proc.wait(timeout=SUBPROCESS_KILL_WAIT_S)
                except Exception:
                    pass
    finally:
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass


def _run_gate_script_json(
    script_name: str,
    mp4_path: Path,
    *,
    cancel_event: threading.Event | None = None,
    extra_args: Sequence[str] = (),
) -> dict[str, Any]:
    if cancel_event is not None and cancel_event.is_set():
        raise _JobCancelledError(f"Cancelled before {script_name}")
    gate_script = Path(__file__).resolve().parent / script_name
    if not gate_script.is_file():
        raise FileNotFoundError(f"Gate script missing: {gate_script}")
    gate_py = _resolve_gate_python()
    cmd = [gate_py, str(gate_script), str(mp4_path), "--json", *(str(a) for a in extra_args)]
    if cancel_event is None:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=GATE_SUBPROC_TIMEOUT_S, check=False)
        rc, stdout_s, stderr_s = cp.returncode, cp.stdout, cp.stderr
    else:
        proc: subprocess.Popen[str] | None = None
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            deadline = time.monotonic() + GATE_SUBPROC_TIMEOUT_S
            while True:
                if cancel_event.is_set():
                    raise _JobCancelledError(f"Cancelled during {script_name}")
                rem_s = deadline - time.monotonic()
                if rem_s <= 0.0:
                    raise TimeoutError(f"{script_name} subprocess timed out after {GATE_SUBPROC_TIMEOUT_S:.0f}s")
                try:
                    stdout_s, stderr_s = proc.communicate(timeout=min(GATE_POLL_INTERVAL_S, rem_s))
                    break
                except subprocess.TimeoutExpired:
                    continue
            rc = proc.returncode
        finally:
            _cleanup_subprocess(proc)
    if rc not in (0, 1):
        raise RuntimeError(f"{script_name} subprocess failed (rc={rc}): {stderr_s.strip()}")
    records = json.loads(stdout_s)
    if not isinstance(records, list) or not records or not isinstance(records[0], dict):
        raise RuntimeError(f"Unexpected {script_name} --json output: {stdout_s[:GATE_OUTPUT_PREVIEW_CHARS]}")
    return records[0]


AUDIO_PROBE_TIMEOUT_S = 15.0


def _probe_mp4_audio_stream(mp4_path: Path) -> tuple[bool, int | None]:
    """Return (has_audio, sample_rate_hz) via ffprobe; fails closed (True, None) on ffprobe errors."""
    try:
        cp = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=sample_rate", "-of", "json", str(mp4_path),
            ],
            capture_output=True, text=True, timeout=AUDIO_PROBE_TIMEOUT_S, check=False,
        )
        if cp.returncode != 0 or not cp.stdout.strip():
            return True, None
        streams = json.loads(cp.stdout).get("streams") or []
        if not streams:
            return False, None
        sr_raw = streams[0].get("sample_rate")
        return True, (int(sr_raw) if sr_raw and str(sr_raw).isdigit() else None)
    except (OSError, ValueError, subprocess.SubprocessError):
        return True, None


def _default_gate_eval_mp4(
    mp4_bytes: bytes,
    *,
    cancel_event: threading.Event | None = None,
    flexible_audio: bool = False,
) -> dict[str, Any]:
    """Evaluate every decoded frame + audio track of MP4 bytes with h3_frame_gate + h3_audio_gate."""
    if cancel_event is not None and cancel_event.is_set():
        raise _JobCancelledError("Cancelled before quality gate evaluation")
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
            result = _run_gate_script_json("h3_frame_gate.py", mp4_path, cancel_event=cancel_event)

        if cancel_event is not None and cancel_event.is_set():
            raise _JobCancelledError("Cancelled during quality gate evaluation")
        audio_summary: dict[str, Any] | None = None
        audio_error: str | None = None
        run_audio = True
        probed_sr: int | None = None
        if flexible_audio:
            run_audio, probed_sr = _probe_mp4_audio_stream(mp4_path)
        if run_audio:
            try:
                import dataclasses as _dc
                import h3_audio_gate as ag

                if flexible_audio and hasattr(ag, "DEFAULT_AUDIO_THRESHOLDS"):
                    a_thr = _dc.replace(
                        ag.DEFAULT_AUDIO_THRESHOLDS,
                        expected_sample_rate=(int(probed_sr) if probed_sr else ag.DEFAULT_AUDIO_THRESHOLDS.expected_sample_rate),
                        require_stereo=False,
                    )
                    a_rep, _wf = ag.evaluate_media_file(mp4_path, thresholds=a_thr)
                else:
                    a_rep, _wf = ag.evaluate_media_file(mp4_path)
                audio_summary = a_rep.to_summary_dict()
            except ImportError:
                audio_script = Path(__file__).resolve().parent / "h3_audio_gate.py"
                if audio_script.is_file():
                    try:
                        extra_audio_args: list[str] = (
                            ["--no-require-stereo", *(("--expected-sr", str(int(probed_sr))) if probed_sr else ())]
                            if flexible_audio
                            else []
                        )
                        audio_summary = _run_gate_script_json(
                            "h3_audio_gate.py",
                            mp4_path,
                            cancel_event=cancel_event,
                            extra_args=extra_audio_args,
                        )
                    except _JobCancelledError:
                        raise
                    except Exception as exc:
                        audio_error = f"audio_gate_error:{type(exc).__name__}:{exc}"
            except _JobCancelledError:
                raise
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


SAFE_CONTENT_LENGTH_TOKEN_RE = re.compile(r"^[0-9]+$")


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
        self._dispatch_lock = threading.Lock()
        self._lock = threading.Lock()
        self._prompt_id: str | None = None
        self._early_events: deque[tuple[str, dict[str, Any]]] = deque(maxlen=WS_EARLY_EVENT_BUFFER_MAX)
        self._stop = threading.Event()
        self._sock: socket.socket | None = None
        self._rx_buf = bytearray()
        self._thread: threading.Thread | None = None
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return bool(self._connected and self._thread is not None and self._thread.is_alive())

    def _dispatch_event(self, etype: str, data: dict[str, Any], target_pid: str) -> bool:
        ev_pid = data.get("prompt_id")
        if ev_pid is None or str(ev_pid) != target_pid:
            return False
        if etype == "progress":
            try:
                v = int(data.get("value", 0))
                m = int(data.get("max", 0))
            except (TypeError, ValueError):
                return False
            self._on_progress(v, m, None, False)
            return False
        if etype == "executing":
            node_id = data.get("node")
            if node_id is not None:
                nid_s = str(node_id)
                if nid_s in COMFY_NODE_STAGES:
                    stage = COMFY_NODE_STAGES[nid_s]
                elif nid_s.isdigit() and int(nid_s) >= REF_MEDIA_NODE_ID_MIN:
                    stage = "Loading Reference Media"
                else:
                    stage = f"Node {nid_s}"
                self._on_progress(None, None, stage, False)
            elif self._wakeup is not None:
                self._wakeup.set()
            return False
        if etype == "execution_error":
            self._on_progress(None, None, "Execution Error", False)
            if self._wakeup is not None:
                self._wakeup.set()
            return True
        if etype == "execution_interrupted":
            self._on_progress(None, None, "Cancelled", True)
            if self._wakeup is not None:
                self._wakeup.set()
            return True
        return False

    def set_prompt_id(self, prompt_id: str) -> None:
        pid = str(prompt_id)
        with self._dispatch_lock:
            with self._lock:
                self._prompt_id = pid
                buffered = list(self._early_events)
                self._early_events.clear()
            for etype, data in buffered:
                if self._dispatch_event(etype, data, pid):
                    self._stop.set()
                    break

    def _connect_once(self) -> tuple[socket.socket, bytearray] | None:
        parsed = urllib.parse.urlparse(self._comfy_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (WS_DEFAULT_HTTPS_PORT if parsed.scheme == "https" else WS_DEFAULT_HTTP_PORT)
        if parsed.scheme not in ("http", "ws"):
            return None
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
                return None
            hdr_bytes, leftover = resp.split(b"\r\n\r\n", 1)
            expected_accept = base64.b64encode(
                hashlib.sha1((key + WS_MAGIC_GUID).encode("ascii")).digest()
            ).decode("ascii")
            if b" 101 " not in hdr_bytes.split(b"\r\n", 1)[0] or expected_accept.encode("ascii") not in hdr_bytes:
                sock.close()
                return None
            sock.settimeout(WS_READ_TIMEOUT_S)
            return sock, bytearray(leftover)
        except Exception:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
            return None

    def start(self) -> None:
        conn = self._connect_once()
        if conn is None:
            self._connected = False
            return
        sock, rx_buf = conn
        with self._lock:
            self._sock = sock
            self._rx_buf = rx_buf
            self._connected = True
        self._thread = threading.Thread(target=self._loop, name=f"h3-ws-{self._client_id[:8]}", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        reconnect_attempts = 0
        backoff_s = WS_RECONNECT_BASE_S
        try:
            while not self._stop.is_set():
                with self._lock:
                    sock = self._sock
                    rx_buf = self._rx_buf
                if sock is None:
                    break
                frag_buf: bytearray | None = None
                frag_oversized = False
                terminal_event = False
                try:
                    while not self._stop.is_set():
                        frame = _ws_read_frame_ex(sock, self._stop, rx_buf)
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
                        if not isinstance(etype, str) or not isinstance(data, dict):
                            continue
                        with self._dispatch_lock:
                            with self._lock:
                                target_pid = self._prompt_id
                                if target_pid is None:
                                    self._early_events.append((etype, data))
                                    continue
                            reconnect_attempts = 0
                            backoff_s = WS_RECONNECT_BASE_S
                            if self._dispatch_event(etype, data, target_pid):
                                terminal_event = True
                                break
                finally:
                    with self._lock:
                        if self._sock is sock:
                            self._sock = None
                        self._connected = False
                    try:
                        sock.close()
                    except OSError:
                        pass
                if terminal_event or self._stop.is_set():
                    break
                reconnected = False
                while not self._stop.is_set() and reconnect_attempts < WS_RECONNECT_MAX_ATTEMPTS:
                    reconnect_attempts += 1
                    if self._stop.wait(backoff_s):
                        break
                    backoff_s = min(WS_RECONNECT_MAX_S, backoff_s * 2.0)
                    conn = self._connect_once()
                    if conn is None:
                        continue
                    new_sock, new_rx = conn
                    with self._lock:
                        if self._stop.is_set():
                            try:
                                new_sock.close()
                            except OSError:
                                pass
                            break
                        self._sock = new_sock
                        self._rx_buf = new_rx
                        self._connected = True
                    reconnected = True
                    break
                if not reconnected:
                    break
        finally:
            with self._lock:
                sock_left = self._sock
                self._sock = None
                self._connected = False
            if sock_left is not None:
                try:
                    sock_left.close()
                except OSError:
                    pass

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            sock = self._sock
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=WS_THREAD_JOIN_TIMEOUT_S)


def _cancel_comfy_prompt(base_url: str, prompt_id: str, *, interrupt_if_queue_unavailable: bool = False) -> None:
    """Check live presence before cancelling: delete if pending, targeted interrupt ONLY if THIS prompt is running."""
    pid = str(prompt_id or "").strip()
    if not pid:
        return
    base = base_url.rstrip("/")
    in_pending = False
    in_running = False
    queue_known = False
    try:
        q = _http_get_json(f"{base}/api/queue", HEALTH_TIMEOUT_S)
        queue_known = isinstance(q, dict)
        in_pending = any(
            isinstance(item, (list, tuple)) and len(item) >= 2 and str(item[1]) == pid
            for item in (q.get("queue_pending") or ())
        )
        in_running = any(
            isinstance(item, (list, tuple)) and len(item) >= 2 and str(item[1]) == pid
            for item in (q.get("queue_running") or ())
        )
    except Exception:
        queue_known = False
    if in_pending or in_running or not queue_known:
        try:
            _http_post_json(f"{base}/api/queue", {"delete": [pid]}, HTTP_CLIENT_TIMEOUT_S)
        except Exception as exc:
            print(f"[h3-video-api] WARN: comfy queue delete failed for {pid} ({exc})", flush=True)
    should_interrupt = in_running if queue_known else bool(interrupt_if_queue_unavailable)
    if should_interrupt:
        try:
            _http_post_json(f"{base}/api/interrupt", {"prompt_id": pid}, HTTP_CLIENT_TIMEOUT_S)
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


def _read_capped_stream(stream: Any, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = stream.read(VIEW_STREAM_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise RuntimeError(f"ComfyUI /api/view MP4 exceeds limit {max_bytes} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


def _stage_request_inputs(
    comfy_input_dir: Path,
    job_id: str,
    req: GenerateRequest,
) -> tuple[list[Path], dict[str, Any], GenerateRequest]:
    """Write all media blobs to comfy_input_dir up front and return a lightweight GenerateRequest holding 0 B media."""
    staged_paths: list[Path] = []
    staged_names: dict[str, Any] = {
        "first_frame": None,
        "last_frame": None,
        "source_video": None,
        "ref_images": [],
        "ref_videos": [],
        "ref_audios": [],
    }
    try:
        if req.source_video is not None:
            fn = f"{TEMP_PREFIX}{job_id}_src{_video_ext(req.source_video)}"
            staged_paths.append(_safe_write_staged(comfy_input_dir, fn, req.source_video))
            staged_names["source_video"] = fn
        if req.first_frame is not None:
            fn = f"{TEMP_PREFIX}{job_id}_kf1{_image_ext(req.first_frame)}"
            staged_paths.append(_safe_write_staged(comfy_input_dir, fn, req.first_frame))
            staged_names["first_frame"] = fn
        if req.last_frame is not None:
            fn = f"{TEMP_PREFIX}{job_id}_kf2{_image_ext(req.last_frame)}"
            staged_paths.append(_safe_write_staged(comfy_input_dir, fn, req.last_frame))
            staged_names["last_frame"] = fn
        for idx, blob in enumerate(req.ref_images, 1):
            fn = f"{TEMP_PREFIX}{job_id}_img{idx}{_image_ext(blob)}"
            staged_paths.append(_safe_write_staged(comfy_input_dir, fn, blob))
            staged_names["ref_images"].append(fn)
        for idx, blob in enumerate(req.ref_videos, 1):
            fn = f"{TEMP_PREFIX}{job_id}_vid{idx}{_video_ext(blob)}"
            staged_paths.append(_safe_write_staged(comfy_input_dir, fn, blob))
            staged_names["ref_videos"].append(fn)
        for idx, blob in enumerate(req.ref_audios, 1):
            fn = f"{TEMP_PREFIX}{job_id}_aud{idx}{_audio_ext(blob)}"
            staged_paths.append(_safe_write_staged(comfy_input_dir, fn, blob))
            staged_names["ref_audios"].append(fn)
    except BaseException:
        for sp in staged_paths:
            try:
                sp.unlink()
            except OSError:
                pass
        raise
    slim_req = GenerateRequest(
        mode=req.mode,
        stack_mode=req.stack_mode,
        profile=req.profile,
        tier=req.tier,
        width=req.width,
        height=req.height,
        length=req.length,
        seed=req.seed,
        positive_prompt=req.positive_prompt,
        negative_prompt=req.negative_prompt,
        ref_image_size=req.ref_image_size,
        steps_override=req.steps_override,
        cfg_video_override=req.cfg_video_override,
        cfg_audio_override=req.cfg_audio_override,
        audio_mode=req.audio_mode,
        normalize_lufs=req.normalize_lufs,
        eta_override=req.eta_override,
        first_frame=None,
        last_frame=None,
        ref_images=(),
        ref_videos=(),
        ref_audios=(),
        quality_gate=req.quality_gate,
        max_retries=req.max_retries,
        reject_on_gate_fail=req.reject_on_gate_fail,
        shift_video_override=req.shift_video_override,
        soundscape=req.soundscape,
        music=req.music,
        batch_id=req.batch_id,
        atomic_group=req.atomic_group,
        source_video=None,
        tile_w=req.tile_w,
        tile_h=req.tile_h,
        tile_padding=req.tile_padding,
        denoise=req.denoise,
        usdu_steps=req.usdu_steps,
        usdu_cfg_video=req.usdu_cfg_video,
        usdu_shift_video=req.usdu_shift_video,
        seam_fix=req.seam_fix,
        seedvr2_fusion=req.seedvr2_fusion,
        seedvr2_bit_depth=req.seedvr2_bit_depth,
        seedvr2_grain_sigma=req.seedvr2_grain_sigma,
        resolution_preset=req.resolution_preset,
        caller_prompt_id=req.caller_prompt_id,
        lora_name=req.lora_name,
        lora_scale=req.lora_scale,
    )
    return staged_paths, staged_names, slim_req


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
    deadline: float | None = None,
    owner: str = _sched.OPERATOR,
    source: str | None = None,
    render_time_out: list[float] | None = None,
    render_budget_override_s: float | None = None,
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
                shift_video_override=req.shift_video_override,
                soundscape=req.soundscape,
                music=req.music,
                batch_id=req.batch_id,
                atomic_group=req.atomic_group,
                source_video=None,
                tile_w=req.tile_w,
                tile_h=req.tile_h,
                tile_padding=req.tile_padding,
                denoise=req.denoise,
                usdu_steps=req.usdu_steps,
                usdu_cfg_video=req.usdu_cfg_video,
                usdu_shift_video=req.usdu_shift_video,
                seam_fix=req.seam_fix,
                seedvr2_fusion=req.seedvr2_fusion,
                seedvr2_bit_depth=req.seedvr2_bit_depth,
                seedvr2_grain_sigma=req.seedvr2_grain_sigma,
                resolution_preset=req.resolution_preset,
                caller_prompt_id=req.caller_prompt_id,
                lora_name=req.lora_name,
                lora_scale=req.lora_scale,
            )
        )
        suffix = "" if attempt_idx == 0 else f"_a{attempt_idx}"
        output_prefix = f"video/{TEMP_PREFIX}{job_id}{suffix}"
        graph = build_comfy_graph(att_req, staged_names, output_prefix, cfg.allow_ckpt_switch)
        base = cfg.comfy_url.rstrip("/")
        client_id = f"h3api_{job_id}_{attempt_idx}"
        ws_interrupted = [False]
        ws_started_render = [False]
        if on_progress is not None:
            def _ws_cb(val: int | None, mx: int | None, stg: str | None, intr: bool) -> None:
                if intr:
                    ws_interrupted[0] = True
                else:
                    ws_started_render[0] = True
                on_progress(val, mx, stg)

            ws_mon = _ComfyWsProgressMonitor(base, client_id, _ws_cb, wakeup_event=ws_wakeup)
            ws_mon.start()
        if att_req.mode == "video_usdu" and (att_req.width <= 0 or att_req.height <= 0):
            dim_lbl = str(att_req.resolution_preset or "auto_1_5x")
        else:
            dim_lbl = f"{att_req.width}x{att_req.height}"
        extra_data: dict[str, Any] = {
            _sched.H3_TENANT_KEY: owner,
            _sched.H3_SOURCE_KEY: source or ("friend-ui" if owner == _sched.DEFAULT_FRIEND else "video-api"),
            _sched.H3_SUMMARY_KEY: f"{att_req.mode} {att_req.length}f {dim_lbl}",
        }
        p_prev = _sched.clean_text(att_req.positive_prompt, _sched.MAX_PROMPT_PREVIEW_CHARS)
        if p_prev:
            extra_data[_sched.H3_PROMPT_PREVIEW_KEY] = p_prev
        if att_req.batch_id:
            extra_data[_sched.H3_BATCH_KEY] = att_req.batch_id
        if att_req.atomic_group:
            extra_data[_sched.H3_ATOMIC_GROUP_KEY] = att_req.atomic_group
        queued = _http_post_json(
            f"{base}/api/prompt",
            {"prompt": graph, "client_id": client_id, "extra_data": extra_data},
            HTTP_CLIENT_TIMEOUT_S,
        )
        prompt_id = str(queued.get("prompt_id") or "")
        if not prompt_id:
            raise RuntimeError(f"ComfyUI rejected prompt: {queued}")
        if ws_mon is not None:
            ws_mon.set_prompt_id(prompt_id)
        if on_prompt_id is not None:
            on_prompt_id(prompt_id)

        t_submit = time.perf_counter()
        render_budget_s = max(1.0, float(cfg.job_timeout_s if render_budget_override_s is None else render_budget_override_s))
        eff_deadline = deadline if deadline is not None else (t_submit + render_budget_s)
        wait_cap_deadline = t_submit + max(render_budget_s, float(cfg.queue_wait_timeout_s))
        render_started_at: float | None = None
        entry: dict[str, Any] | None = None
        first_poll_err_t: float | None = None
        last_queue_check_t = time.monotonic()
        missing_queue_probes = 0
        while True:
            now_pc = time.perf_counter()
            if render_started_at is None and ws_started_render[0]:
                render_started_at = now_pc
                eff_deadline = render_started_at + render_budget_s
            if now_pc >= eff_deadline:
                # Rush-safe timeout: queue_pending time uses wait_cap_deadline; first sighting in queue_running starts the render clock.
                if render_started_at is None and now_pc < wait_cap_deadline:
                    in_pending = False
                    in_running = False
                    q_check_failed = False
                    q_check_4xx = False
                    try:
                        q_chk = _http_get_json(f"{base}/api/queue", HEALTH_TIMEOUT_S)
                        first_poll_err_t = None
                        in_pending = any(
                            isinstance(it, (list, tuple)) and len(it) >= 2 and str(it[1]) == prompt_id
                            for it in (q_chk.get("queue_pending") or ())
                        )
                        in_running = any(
                            isinstance(it, (list, tuple)) and len(it) >= 2 and str(it[1]) == prompt_id
                            for it in (q_chk.get("queue_running") or ())
                        )
                    except urllib.error.HTTPError as exc:
                        q_check_failed = True
                        if HTTP_BAD_REQUEST <= exc.code < HTTP_INTERNAL_ERROR:
                            q_check_4xx = True
                    except Exception:
                        q_check_failed = True
                    if q_check_failed:
                        if cancel_event is not None and cancel_event.is_set():
                            _cancel_comfy_prompt(base, prompt_id)
                            raise _JobCancelledError(f"MiniMax H3 render cancelled (prompt_id={prompt_id})")
                        if q_check_4xx:
                            break
                        now_err = time.monotonic()
                        if first_poll_err_t is None:
                            first_poll_err_t = now_err
                        retry_cap_s = min(HISTORY_POLL_MAX_RETRY_S, max(0.0, render_budget_s))
                        rem_retry_s = retry_cap_s - (now_err - first_poll_err_t)
                        if rem_retry_s > 0.0:
                            sleep_s = min(HISTORY_POLL_RETRY_SLEEP_S, rem_retry_s)
                            if cancel_event is not None:
                                if cancel_event.wait(timeout=sleep_s):
                                    _cancel_comfy_prompt(base, prompt_id)
                                    raise _JobCancelledError(f"MiniMax H3 render cancelled (prompt_id={prompt_id})")
                            else:
                                time.sleep(sleep_s)
                            continue
                        break
                    if in_pending:
                        eff_deadline = min(wait_cap_deadline, now_pc + render_budget_s)
                    elif in_running:
                        render_started_at = now_pc
                        eff_deadline = render_started_at + render_budget_s
                    else:
                        try:
                            hist_end = _http_get_json(
                                f"{base}/api/history/{urllib.parse.quote(prompt_id)}", HEALTH_TIMEOUT_S
                            )
                            if prompt_id in hist_end:
                                entry = hist_end[prompt_id]
                                if render_time_out is not None:
                                    r0 = render_started_at if render_started_at is not None else t_submit
                                    render_time_out.append(max(0.0, time.perf_counter() - r0))
                        except Exception:
                            pass
                        break
                else:
                    try:
                        hist_end = _http_get_json(
                            f"{base}/api/history/{urllib.parse.quote(prompt_id)}", HEALTH_TIMEOUT_S
                        )
                        if prompt_id in hist_end:
                            entry = hist_end[prompt_id]
                            if render_time_out is not None:
                                r0 = render_started_at if render_started_at is not None else t_submit
                                render_time_out.append(max(0.0, time.perf_counter() - r0))
                    except Exception:
                        pass
                    break
            if cancel_event is not None and cancel_event.is_set():
                _cancel_comfy_prompt(base, prompt_id)
                raise _JobCancelledError(f"MiniMax H3 render cancelled (prompt_id={prompt_id})")
            if ws_interrupted[0]:
                raise _JobCancelledError(f"MiniMax H3 render interrupted on ComfyUI (prompt_id={prompt_id})")
            try:
                hist = _http_get_json(f"{base}/api/history/{urllib.parse.quote(prompt_id)}", HTTP_CLIENT_TIMEOUT_S)
                first_poll_err_t = None
            except Exception as poll_exc:
                if (
                    isinstance(poll_exc, urllib.error.HTTPError)
                    and HTTP_BAD_REQUEST <= poll_exc.code < HTTP_INTERNAL_ERROR
                ):
                    _cancel_comfy_prompt(base, prompt_id, interrupt_if_queue_unavailable=True)
                    raise RuntimeError(
                        f"ComfyUI /api/history returned HTTP {poll_exc.code} (prompt_id={prompt_id}): {poll_exc}"
                    ) from poll_exc
                retry_cap_s = min(HISTORY_POLL_MAX_RETRY_S, max(0.0, render_budget_s))
                now_err = time.monotonic()
                if first_poll_err_t is None:
                    first_poll_err_t = now_err
                rem_retry_s = retry_cap_s - (now_err - first_poll_err_t)
                if rem_retry_s <= 0.0:
                    _cancel_comfy_prompt(base, prompt_id, interrupt_if_queue_unavailable=True)
                    raise RuntimeError(
                        f"Lost contact with ComfyUI /api/history for {retry_cap_s:.0f}s "
                        f"(prompt_id={prompt_id}): {poll_exc}"
                    ) from poll_exc
                sleep_s = min(HISTORY_POLL_RETRY_SLEEP_S, rem_retry_s)
                if cancel_event is not None:
                    if cancel_event.wait(timeout=sleep_s):
                        _cancel_comfy_prompt(base, prompt_id)
                        raise _JobCancelledError(f"MiniMax H3 render cancelled (prompt_id={prompt_id})")
                else:
                    time.sleep(sleep_s)
                continue
            if prompt_id in hist:
                entry = hist[prompt_id]
                if render_time_out is not None:
                    r0 = render_started_at if render_started_at is not None else t_submit
                    render_time_out.append(max(0.0, time.perf_counter() - r0))
                break
            now_m = time.monotonic()
            if (now_m - last_queue_check_t) >= QUEUE_LIVENESS_CHECK_INTERVAL_S:
                last_queue_check_t = now_m
                try:
                    q_obj = _http_get_json(f"{base}/api/queue", HEALTH_TIMEOUT_S)
                    if _prompt_in_comfy_queue(q_obj, prompt_id):
                        missing_queue_probes = 0
                        if render_started_at is None and any(
                            isinstance(it, (list, tuple)) and len(it) >= 2 and str(it[1]) == prompt_id
                            for it in (q_obj.get("queue_running") or ())
                        ):
                            render_started_at = time.perf_counter()
                            eff_deadline = render_started_at + render_budget_s
                    else:
                        hist2 = _http_get_json(f"{base}/api/history/{urllib.parse.quote(prompt_id)}", HEALTH_TIMEOUT_S)
                        if prompt_id in hist2:
                            entry = hist2[prompt_id]
                            if render_time_out is not None:
                                r0 = render_started_at if render_started_at is not None else t_submit
                                render_time_out.append(max(0.0, time.perf_counter() - r0))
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
            eff_t = float(render_budget_override_s) if render_budget_override_s is not None else float(cfg.job_timeout_s)
            raise TimeoutError(f"MiniMax H3 render timed out after {eff_t:.0f}s active budget / {cfg.queue_wait_timeout_s:.0f}s queue limit (prompt_id={prompt_id})")

        status = entry.get("status", {})
        if status.get("status_str") != "success":
            msgs = status.get("messages")
            is_interrupted = status.get("status_str") == "interrupted" or (
                isinstance(msgs, list)
                and any(
                    isinstance(item, (list, tuple)) and len(item) >= 1 and item[0] == "execution_interrupted"
                    for item in msgs
                )
            )
            if is_interrupted or (cancel_event is not None and cancel_event.is_set()):
                raise _JobCancelledError(f"MiniMax H3 render cancelled (prompt_id={prompt_id})")
            raise RuntimeError(f"ComfyUI H3 execution failed: {_format_comfy_execution_error(msgs)}")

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
            try:
                with urllib.request.urlopen(f"{base}/api/view?{qs}", timeout=HTTP_CLIENT_TIMEOUT_S) as r:
                    mp4_bytes = _read_capped_stream(r, MAX_RESPONSE_MP4_BYTES)
            except urllib.error.HTTPError as exc:
                try:
                    raise
                finally:
                    exc.close()
        return mp4_bytes
    finally:
        if ws_mon is not None:
            ws_mon.stop()
        if out_filename:
            _safe_unlink_under(cfg.comfy_output_dir, out_subfolder, out_filename)


def _loopback_scheduler_url(host: str, port: int) -> str | None:
    """Resolve gateway bind host/port into a loopback http:// URL accepted by h3_seedvr2_job."""
    if int(port) <= 0:
        return None
    h = str(host or "").strip()
    if h in ("", "0.0.0.0", "::", "[::]"):
        h = DEFAULT_BIND_HOST
    return f"http://{h}:{int(port)}"


def execute_generate(
    cfg: GatewayConfig,
    req: GenerateRequest,
    *,
    job_id: str | None = None,
    cancel_event: threading.Event | None = None,
    on_prompt_id: Callable[[str], None] | None = None,
    on_progress: Callable[[int | None, int | None, str | None, int], None] | None = None,
    pre_staged: tuple[list[Path], dict[str, Any]] | None = None,
    owner: str = _sched.OPERATOR,
    source: str | None = None,
    owner_authed: bool = False,
    has_other_running_jobs_fn: Callable[[], bool] | None = None,
    is_stack_switching_fn: Callable[[], bool] | None = None,
    has_external_card_holder_fn: Callable[[], bool] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    t0 = time.perf_counter()
    overall_deadline = t0 + float(cfg.job_timeout_s)
    job_id = job_id if job_id and SAFE_JOB_ID_RE.match(job_id) else uuid.uuid4().hex[:JOB_ID_HEX_CHARS]
    if pre_staged is not None:
        staged_paths, staged_names = pre_staged
        work_req = req
    else:
        staged_paths, staged_names, work_req = _stage_request_inputs(cfg.comfy_input_dir, job_id, req)

    try:
        def _att_prog(att_num: int):
            if on_progress is None:
                return None
            return lambda v, m, s: on_progress(v, m, s, att_num)

        if work_req.mode == "seedvr2_7b":
            src_name = staged_names.get("source_video")
            if not src_name:
                raise BadRequestError("seedvr2_7b execution requires staged source_video")
            in_root = cfg.comfy_input_dir.resolve()
            raw_src_path = in_root / str(src_name)
            if raw_src_path.is_symlink():
                raise BadRequestError(f"Unsafe symlink source_video path: {src_name!r}")
            src_path = raw_src_path.resolve()
            if not src_path.is_relative_to(in_root):
                raise BadRequestError(f"Unsafe staged source_video path: {src_name!r}")
            eff_caller_pid = work_req.caller_prompt_id if owner_authed else None
            sv2_prog = _att_prog(1)
            other_jobs_fn = has_other_running_jobs_fn or (lambda: False)
            switching_fn = is_stack_switching_fn or (lambda: False)
            ext_holder_fn = has_external_card_holder_fn or (lambda: False)
            import h3_seedvr2_api as _sv2_api

            try:
                if cfg.seedvr2_exec_fn is not None:
                    exec_kw: dict[str, Any] = {
                        "source_mp4": src_path,
                        "job_id": job_id,
                        "width": work_req.width,
                        "height": work_req.height,
                        "fusion": work_req.seedvr2_fusion,
                        "bit_depth": work_req.seedvr2_bit_depth,
                        "grain_sigma": work_req.seedvr2_grain_sigma,
                        "seed": work_req.seed,
                        "owner": owner,
                        "owner_authed": owner_authed,
                        "caller_prompt_id": eff_caller_pid,
                        "comfy_url": cfg.comfy_url,
                        "image_backend_url": cfg.image_backend_url,
                        "stack_lock_file": cfg.stack_lock_file,
                        "has_other_running_jobs_fn": other_jobs_fn,
                        "is_stack_switching_fn": switching_fn,
                        "has_external_card_holder_fn": ext_holder_fn,
                        "cancel_event": cancel_event,
                        "on_progress": sv2_prog,
                        "timeout_s": float(cfg.job_timeout_s),
                    }
                    try:
                        esig = inspect.signature(cfg.seedvr2_exec_fn)
                        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in esig.parameters.values())
                        for ek, ev in (
                            ("resolution_preset", work_req.resolution_preset),
                            ("quality_gate", work_req.quality_gate),
                            ("normalize_lufs", work_req.normalize_lufs),
                        ):
                            if has_var_kw or ek in esig.parameters:
                                exec_kw[ek] = ev
                    except (TypeError, ValueError):
                        pass
                    return cfg.seedvr2_exec_fn(**exec_kw)
                return _sv2_api.run_seedvr2_api_job(
                    src_path,
                    job_id=job_id,
                    width=work_req.width,
                    height=work_req.height,
                    resolution_preset=work_req.resolution_preset,
                    fusion=work_req.seedvr2_fusion,
                    bit_depth=work_req.seedvr2_bit_depth,
                    grain_sigma=work_req.seedvr2_grain_sigma,
                    seed=work_req.seed,
                    quality_gate=work_req.quality_gate,
                    normalize_lufs=work_req.normalize_lufs,
                    owner=owner,
                    owner_authed=owner_authed,
                    caller_prompt_id=eff_caller_pid,
                    comfy_url=cfg.comfy_url,
                    image_backend_url=cfg.image_backend_url,
                    stack_lock_file=cfg.stack_lock_file,
                    scheduler_url=_loopback_scheduler_url(cfg.host, cfg.port),
                    has_other_running_jobs_fn=other_jobs_fn,
                    is_stack_switching_fn=switching_fn,
                    has_external_card_holder_fn=ext_holder_fn,
                    cancel_event=cancel_event,
                    on_progress=sv2_prog,
                    timeout_s=max(float(cfg.job_timeout_s), float(cfg.queue_wait_timeout_s)),
                )
            except _sv2_api.SeedVR2CancelledError as exc:
                raise _JobCancelledError(str(exc)) from exc

        if not work_req.quality_gate:
            mp4_bytes = _run_comfy_attempt(
                cfg,
                work_req,
                staged_names,
                job_id,
                work_req.seed,
                0,
                cancel_event=cancel_event,
                on_prompt_id=on_prompt_id,
                on_progress=_att_prog(1),
                deadline=overall_deadline,
                owner=owner,
                source=source,
            )
            elapsed_s = round(time.perf_counter() - t0, METRICS_ROUND_DIGITS)
            metrics = {
                "ok": True,
                "job_id": job_id,
                "mode": work_req.mode,
                "profile": work_req.profile,
                "tier": work_req.tier,
                "width": work_req.width,
                "height": work_req.height,
                "length": work_req.length,
                "seed": work_req.seed,
                "lora_name": work_req.lora_name,
                "lora_scale": work_req.lora_scale,
                "wall_s": elapsed_s,
                "bytes": len(mp4_bytes),
                "quality_gate": {"enabled": False},
            }
            return mp4_bytes, metrics

        eval_fn = cfg.gate_eval_fn if cfg.gate_eval_fn is not None else _default_gate_eval_mp4
        attempts_hist: list[dict[str, Any]] = []
        best_mp4 = b""
        best_p16 = DEFAULT_FAIL_P16_SENTINEL
        best_seed = work_req.seed
        best_att: dict[str, Any] | None = None
        active_render_s = 0.0
        for idx in range(work_req.max_retries + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise _JobCancelledError("Job cancelled before retry attempt")
            if idx > 0 and active_render_s >= float(cfg.job_timeout_s):
                raise TimeoutError(f"MiniMax H3 quality-gate render exceeded cumulative timeout {cfg.job_timeout_s:.0f}s")
            rem_render_budget = max(1.0, float(cfg.job_timeout_s) - active_render_s)
            seed_i = _derive_retry_seed(work_req.seed, idx)
            att_rtimes: list[float] = []
            t_att0 = time.perf_counter()
            mp4_i = _run_comfy_attempt(
                cfg,
                work_req,
                staged_names,
                job_id,
                seed_i,
                idx,
                cancel_event=cancel_event,
                on_prompt_id=on_prompt_id,
                on_progress=_att_prog(idx + 1),
                deadline=None,
                owner=owner,
                source=source,
                render_time_out=att_rtimes,
                render_budget_override_s=rem_render_budget,
            )
            active_render_s += att_rtimes[0] if att_rtimes else max(0.0, time.perf_counter() - t_att0)
            if cancel_event is not None and cancel_event.is_set():
                raise _JobCancelledError("Job cancelled before quality gate")
            if on_progress is not None:
                on_progress(None, None, "Quality Gate", idx + 1)
            rep = (
                _default_gate_eval_mp4(
                    mp4_i,
                    cancel_event=cancel_event,
                    flexible_audio=(work_req.mode == "video_usdu"),
                )
                if eval_fn is _default_gate_eval_mp4
                else eval_fn(mp4_i)
            )
            passed = bool(rep.get("passed", False))
            p16 = float(rep.get("max_p16", DEFAULT_FAIL_P16_SENTINEL))
            att_rec = {
                "attempt": idx + 1,
                "seed": seed_i,
                "passed": passed,
                "max_p16": round(p16, GATE_METRIC_ROUND_DIGITS),
                "max_p8": round(float(rep.get("max_p8", 0.0)), GATE_METRIC_ROUND_DIGITS),
                "failures": list(rep.get("failures") or []),
                "width": rep.get("width"),
                "height": rep.get("height"),
                "num_frames": rep.get("num_frames"),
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
                out_w_m = int(att_rec["width"]) if att_rec.get("width") else req.width
                out_h_m = int(att_rec["height"]) if att_rec.get("height") else req.height
                metrics = {
                    "ok": True,
                    "job_id": job_id,
                    "mode": req.mode,
                    "profile": req.profile,
                    "tier": req.tier,
                    "width": out_w_m,
                    "height": out_h_m,
                    "length": req.length,
                    "seed": seed_i,
                    "lora_name": work_req.lora_name,
                    "lora_scale": work_req.lora_scale,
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
                if req.mode == "video_usdu":
                    if out_w_m > 0 and out_h_m > 0:
                        metrics["out_size"] = f"{out_w_m}x{out_h_m}"
                    if att_rec.get("num_frames"):
                        metrics["orig_frames"] = int(att_rec["num_frames"])
                    metrics["qc_passed"] = True
                    metrics["frame_gate"] = {"passed": True, "max_p16": att_rec["max_p16"], "max_p8": att_rec["max_p8"]}
                return mp4_i, metrics

        elapsed_s = round(time.perf_counter() - t0, METRICS_ROUND_DIGITS)
        rep_att = best_att if best_att is not None else (attempts_hist[-1] if attempts_hist else None)
        fail_w_m = int(rep_att["width"]) if (rep_att and rep_att.get("width")) else req.width
        fail_h_m = int(rep_att["height"]) if (rep_att and rep_att.get("height")) else req.height
        fail_metrics = {
            "ok": False,
            "job_id": job_id,
            "mode": req.mode,
            "profile": req.profile,
            "tier": req.tier,
            "width": fail_w_m,
            "height": fail_h_m,
            "length": req.length,
            "seed": best_seed,
            "lora_name": work_req.lora_name,
            "lora_scale": work_req.lora_scale,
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
        if req.mode == "video_usdu":
            if fail_w_m > 0 and fail_h_m > 0:
                fail_metrics["out_size"] = f"{fail_w_m}x{fail_h_m}"
            if rep_att and rep_att.get("num_frames"):
                fail_metrics["orig_frames"] = int(rep_att["num_frames"])
            fail_metrics["qc_passed"] = False
            fail_metrics["frame_gate"] = {
                "passed": False,
                "max_p16": fail_metrics["quality_gate"]["max_p16"],
                "max_p8": fail_metrics["quality_gate"]["max_p8"],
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
    include_spool_dir: bool = False,
) -> list[str]:
    """Safely sweep stale orphaned _h3api_* regular files in comfy_input_dir (and optional output/spool dirs)."""
    dirs_to_sweep: list[Path] = [comfy_input_dir]
    if comfy_output_dir is not None:
        dirs_to_sweep.append(comfy_output_dir / "video")
    if include_spool_dir:
        dirs_to_sweep.append(Path(tempfile.gettempdir()))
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
        "overrides": {
            "steps_override": {"min": 0, "max": MAX_STEPS_OVERRIDE, "default": 0},
            "cfg_video_override": {"min": 0.0, "max": MAX_CFG_OVERRIDE, "default": 0.0},
            "cfg_audio_override": {"min": MIN_CFG_AUDIO_OVERRIDE, "max": MAX_CFG_OVERRIDE, "default": MIN_CFG_AUDIO_OVERRIDE},
            "eta_override": {"min": MIN_ETA_OVERRIDE, "max": MAX_ETA_OVERRIDE, "default": MIN_ETA_OVERRIDE},
            "shift_video_override": {"min": 0.0, "max": MAX_SHIFT_VIDEO_OVERRIDE, "default": 0.0},
            "normalize_lufs": {"min": MIN_NORMALIZE_LUFS, "max": MAX_NORMALIZE_LUFS, "default": 0.0},
            "lora_scale": {"min": LORA_SCALE_MIN, "max": LORA_SCALE_MAX, "default": DEFAULT_LORA_SCALE},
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

    ready = _read_ready_dict(cfg.ready_file)

    return {
        "ok": comfy_ok and bool(ready),
        "comfy_ok": comfy_ok,
        "queue_running": q_run,
        "queue_pending": q_pend,
        "active_ckpt": Path(str(ready.get("ckpt", ""))).name if ready.get("ckpt") else None,
        "active_profile": ready.get("profile"),
        "active_lora": str(ready.get("active_lora") or ""),
        "active_lora_scale": _safe_ready_lora_scale(ready),
        "pristine_hifi4": bool(ready.get("pristine_hifi4", False)),
        "image_profile": ready.get("image_profile"),
        "video_vae_hi_prec": bool(ready.get("video_vae_hi_prec", False)),
        "image_vae_hi_prec": bool(ready.get("image_vae_hi_prec", False)),
        "image_vae_bf16_act": bool(ready.get("image_vae_bf16_act", False)),
        "image_vae_hifi4": bool(ready.get("image_vae_hifi4", False)),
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
            fd = -1
            return True, "lock file non-regular or oversized"
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            fd = -1
            obj = json.loads(fh.read(MAX_LOCK_FILE_BYTES + 1))
        if not isinstance(obj, dict):
            return True, "lock file corrupt"
        if bool(obj.get("locked", True)):
            reason = str(obj.get("reason") or "operator lock").strip() or "operator lock"
            return True, reason
        return False, None
    except Exception:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        return True, "lock file corrupt"


def verify_owner_token(token_file: Path, presented: str | None) -> bool:
    """Verify X-H3-Owner-Token against a strict 0o600 regular file owned by current UID (constant-time)."""
    return bool(_sched.verify_owner_token(token_file, presented))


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
        sub_env = dict(os.environ)
        sub_env["H3_STACK_SKIP_ARCHIVE"] = "1"
        proc = subprocess.Popen(
            cmd,
            shell=False,
            env=sub_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        stdout_s, stderr_s = proc.communicate(timeout=float(cfg.stack_switch_timeout_s))
    except subprocess.TimeoutExpired:
        return False, f"h3-stack {target} timed out after {cfg.stack_switch_timeout_s:.0f}s"
    except OSError as exc:
        return False, f"failed to invoke {script}: {exc}"
    finally:
        _cleanup_subprocess(proc)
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
        self._submitting_jobs = 0
        self._last_switch_mono: float | None = None
        self._has_external_card_holder_fn: Callable[..., bool] | None = None

    def set_external_card_holder_fn(self, fn: Callable[..., bool]) -> None:
        self._has_external_card_holder_fn = fn

    def _cooldown_remaining_locked(self, now: float) -> float:
        if self._last_switch_mono is None or self._cfg.stack_switch_cooldown_s <= 0.0:
            return 0.0
        rem = float(self._cfg.stack_switch_cooldown_s) - (now - self._last_switch_mono)
        return round(max(0.0, rem), METRICS_ROUND_DIGITS)

    def try_enter_job_submission(self, submit_fn: Callable[[], tuple[str, dict[str, Any]]]) -> tuple[str, dict[str, Any]]:
        with self._lock:
            if self._switching:
                raise _StackSwitchingConflictError("Stack switch in progress; retry shortly")
            self._submitting_jobs += 1
        try:
            return submit_fn()
        finally:
            with self._lock:
                self._submitting_jobs = max(0, self._submitting_jobs - 1)

    def try_enter_sync_generate(self) -> None:
        with self._lock:
            if self._switching:
                raise _StackSwitchingConflictError("Stack switch in progress; retry shortly")
            self._sync_generate_active += 1

    def leave_sync_generate(self) -> None:
        with self._lock:
            self._sync_generate_active = max(0, self._sync_generate_active - 1)

    def is_switching(self) -> bool:
        with self._lock:
            return bool(self._switching)

    def get_stack_status(self, *, check_comfy: bool = True) -> dict[str, Any]:
        active_stack, image_backend, port_8199_busy, _indet = _probe_image_backend_state(self._cfg.image_backend_url)
        locked, lock_reason = read_stack_lock_state(self._cfg.stack_lock_file)
        comfy_busy = False
        if check_comfy:
            try:
                q = _http_get_json(f"{self._cfg.comfy_url.rstrip('/')}/api/queue", STACK_HEALTH_PROBE_TIMEOUT_S)
                comfy_busy = bool((q.get("queue_running") or []) or (q.get("queue_pending") or []))
            except Exception:
                comfy_busy = False
        now = time.monotonic()
        with self._lock:
            switching = bool(self._switching)
            cooldown_rem = self._cooldown_remaining_locked(now)
            video_busy = (
                self._sync_generate_active > 0
                or self._submitting_jobs > 0
                or self._job_store.has_active_jobs()
            )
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

            if (
                self._sync_generate_active > 0
                or self._submitting_jobs > 0
                or self._job_store.has_active_jobs()
            ):
                return HTTP_CONFLICT, {"ok": False, "error": "Video API (:8197) has active or queued jobs"}

            self._switching = True

        try:
            ext_fn = self._has_external_card_holder_fn
            if ext_fn is not None:
                try:
                    ext_busy = bool(ext_fn(allow_auto_card_lock=bool(owner_authed and locked)))
                except TypeError:
                    ext_busy = bool(ext_fn())
                if ext_busy:
                    return HTTP_CONFLICT, {
                        "ok": False,
                        "error": "Active external AI card task is currently running; pause or wait for it to finish",
                    }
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


class _IdempotencyConflictError(RuntimeError):
    """Raised when an Idempotency-Key is reused with a different request payload (HTTP 409)."""


def _request_idempotency_digest(req: GenerateRequest) -> str:
    """Compute a stable 128-bit BLAKE2b digest covering all scalar fields and media payloads of req."""
    h = hashlib.blake2b(digest_size=16)
    scalar_meta = {
        "mode": req.mode,
        "stack_mode": req.stack_mode,
        "profile": req.profile,
        "tier": req.tier,
        "width": req.width,
        "height": req.height,
        "length": req.length,
        "seed": req.seed,
        "positive_prompt": req.positive_prompt,
        "negative_prompt": req.negative_prompt,
        "ref_image_size": req.ref_image_size,
        "steps_override": req.steps_override,
        "cfg_video_override": req.cfg_video_override,
        "eta_override": req.eta_override,
        "cfg_audio_override": req.cfg_audio_override,
        "audio_mode": req.audio_mode,
        "normalize_lufs": req.normalize_lufs,
        "quality_gate": req.quality_gate,
        "max_retries": req.max_retries,
        "reject_on_gate_fail": req.reject_on_gate_fail,
        "shift_video_override": req.shift_video_override,
        "soundscape": req.soundscape,
        "music": req.music,
        "batch_id": req.batch_id,
        "atomic_group": req.atomic_group,
        "tile_w": req.tile_w,
        "tile_h": req.tile_h,
        "tile_padding": req.tile_padding,
        "denoise": req.denoise,
        "usdu_steps": req.usdu_steps,
        "usdu_cfg_video": req.usdu_cfg_video,
        "usdu_shift_video": req.usdu_shift_video,
        "seam_fix": req.seam_fix,
        "seedvr2_fusion": req.seedvr2_fusion,
        "seedvr2_bit_depth": req.seedvr2_bit_depth,
        "seedvr2_grain_sigma": req.seedvr2_grain_sigma,
        "resolution_preset": req.resolution_preset,
        "lora_name": req.lora_name,
        "lora_scale": req.lora_scale,
    }
    h.update(json.dumps(scalar_meta, sort_keys=True, separators=(",", ":")).encode("utf-8"))

    def _feed_blob(tag: bytes, blob: bytes | None) -> None:
        h.update(tag)
        if blob is None:
            h.update(b"N")
        else:
            h.update(f"B{len(blob)}:".encode("ascii"))
            h.update(blob)

    _feed_blob(b"|sv|", req.source_video)
    _feed_blob(b"|ff|", req.first_frame)
    _feed_blob(b"|lf|", req.last_frame)
    for tag, seq in ((b"|ri|", req.ref_images), (b"|rv|", req.ref_videos), (b"|ra|", req.ref_audios)):
        h.update(tag + f"L{len(seq)}".encode("ascii"))
        for item in seq:
            _feed_blob(b":", item)
    return h.hexdigest()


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
    cards_snap = _sched.sample_tt_cards_passive()
    edac_pair = _sched.read_edac_counts()
    edac_ce_val = edac_pair[0] if edac_pair is not None else None
    out: dict[str, Any] = {
        "ok": h["ok"],
        "service": "h3-video-api",
        "comfy_ok": h["comfy_ok"],
        "active_ckpt": h["active_ckpt"],
        "active_profile": h["active_profile"],
        "active_lora": h["active_lora"],
        "active_lora_scale": h["active_lora_scale"],
        "pristine_hifi4": h["pristine_hifi4"],
        "image_profile": h["image_profile"],
        "video_vae_hi_prec": h["video_vae_hi_prec"],
        "image_vae_hi_prec": h["image_vae_hi_prec"],
        "image_vae_bf16_act": h["image_vae_bf16_act"],
        "image_vae_hifi4": h["image_vae_hifi4"],
        "warmed_shapes": h["warmed_shapes"],
        "dram_free_mib_per_card": h["dram_free_mib_per_card"],
        "fabric_pkt_bytes": h["fabric_pkt_bytes"],
        "alt_ckpt_materialized": h["alt_ckpt_materialized"],
        "alt_ckpt_materialize_s": h["alt_ckpt_materialize_s"],
        "warmup_elapsed_s": h["warmup_elapsed_s"],
        "max_temp_c": (
            cards_snap.get("max_temp_c")
            if (isinstance(cards_snap, dict) and cards_snap.get("max_temp_c") is not None)
            else _passive_max_bh_temp_c()
        ),
        "edac_ce": edac_ce_val,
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
    if isinstance(cards_snap, dict) and cards_snap:
        out["cards"] = list(cards_snap.get("cards") or ())
        out["temp_spread_c"] = cards_snap.get("temp_spread_c")
        out["temp_spread_warn"] = bool(cards_snap.get("temp_spread_warn", False))
        out["total_power_w"] = cards_snap.get("total_power_w")
        out["over_warn_cards"] = list(cards_snap.get("over_warn_cards") or ())
        out["over_crit_cards"] = list(cards_snap.get("over_crit_cards") or ())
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


def _spool_mp4_to_disk(mp4_bytes: bytes, job_id: str) -> Path:
    """Write completed MP4 payload to an owner-only 0o600 temp file so async job results hold 0 MiB RAM."""
    fd, tmp_name = tempfile.mkstemp(prefix=f"{RESULT_SPOOL_PREFIX}{job_id}_", suffix=".mp4")
    try:
        os.fchmod(fd, RESULT_SPOOL_MODE)
        with os.fdopen(fd, "wb") as fh:
            fd = -1
            fh.write(mp4_bytes)
            fh.flush()
        return Path(tmp_name)
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _unlink_spool_path(p: Path | None) -> None:
    if p is None:
        return
    try:
        if p.is_file():
            p.unlink()
    except OSError:
        pass


def _parse_byte_range_header(range_hdr: str | None, total_size: int) -> tuple[int, int] | None | str:
    """Parse RFC 9110 single byte-Range header -> (start, end) inclusive, None if absent, or 'invalid'."""
    if not range_hdr:
        return None
    s = range_hdr.strip()
    if not s.lower().startswith("bytes="):
        return "invalid"
    spec = s[len("bytes=") :].strip()
    if "," in spec or "-" not in spec or total_size <= 0:
        return "invalid"
    lo_s, hi_s = spec.split("-", 1)
    lo_s, hi_s = lo_s.strip(), hi_s.strip()
    try:
        if lo_s == "":
            suffix_len = int(hi_s)
            if suffix_len <= 0:
                return "invalid"
            start = max(0, total_size - suffix_len)
            end = total_size - 1
        else:
            start = int(lo_s)
            end = (total_size - 1) if hi_s == "" else min(total_size - 1, int(hi_s))
    except ValueError:
        return "invalid"
    if start < 0 or start >= total_size or end < start:
        return "invalid"
    return start, end


class _AsyncJobStore:
    """Bounded thread-safe async job registry with 0o600 disk spooling, SSE events, and Idempotency-Key support."""

    def __init__(self, cfg: GatewayConfig) -> None:
        self._cfg = cfg
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._jobs: dict[str, dict[str, Any]] = {}
        self._idempotency_map: dict[str, str] = {}
        self._sync_jobs: dict[str, dict[str, Any]] = {}
        self._terminating_jobs: dict[str, dict[str, Any]] = {}
        self._seedvr2_caller_pids: dict[str, str] = {}
        self._is_stack_switching_fn: Callable[[], bool] = lambda: False
        self._has_external_card_holder_fn: Callable[[], bool] = lambda: False
        self._workers: set[threading.Thread] = set()
        self._state_path = _active_jobs_state_path(cfg)
        self._reaper_stop = threading.Event()
        self._jobs_submitted = 0
        self._jobs_completed = 0
        self._jobs_cancelled = 0
        self._errors_total = 0
        self._completed_wall_sum = 0.0
        self._completed_wall_n = 0
        self._reaper_th = threading.Thread(target=self._reaper_loop, name="h3-job-reaper", daemon=True)
        self._reaper_th.start()

    @staticmethod
    def _clear_result_locked(rec: dict[str, Any]) -> None:
        sp = rec.get("mp4_path")
        rec["mp4_path"] = None
        rec["mp4_size"] = 0
        rec["mp4_bytes"] = None
        if isinstance(sp, Path):
            _unlink_spool_path(sp)

    @staticmethod
    def _result_size_locked(rec: dict[str, Any]) -> int:
        if rec.get("mp4_path") is not None:
            return int(rec.get("mp4_size") or 0)
        buf = rec.get("mp4_bytes")
        return len(buf) if buf is not None else 0

    def _notify_locked(self, rec: dict[str, Any] | None = None) -> None:
        if rec is not None:
            rec["version"] = int(rec.get("version", 0)) + 1
        self._cond.notify_all()

    def is_shutting_down(self) -> bool:
        return self._reaper_stop.is_set()

    def _reaper_loop(self) -> None:
        while not self._reaper_stop.wait(JOB_REAPER_INTERVAL_S):
            try:
                with self._lock:
                    self._prune_locked(time.monotonic())
                    active_prefixes = [
                        f"{TEMP_PREFIX}{jid}_"
                        for jid, rec in self._jobs.items()
                        if rec["status"] in ("queued", "running", "cancelling")
                    ] + [f"{TEMP_PREFIX}{jid}_" for jid in self._terminating_jobs]
                    spool_prefixes = [
                        f"{RESULT_SPOOL_PREFIX}{jid}_"
                        for jid, rec in self._jobs.items()
                        if rec.get("mp4_path") is not None
                        or rec["status"] in ("queued", "running", "cancelling")
                    ] + [f"{RESULT_SPOOL_PREFIX}{jid}_" for jid in self._terminating_jobs]
                    has_sync = bool(self._sync_jobs)
                if not has_sync:
                    sweep_orphan_api_temps(
                        self._cfg.comfy_input_dir,
                        min_age_s=ORPHAN_TEMP_MIN_AGE_S,
                        comfy_output_dir=self._cfg.comfy_output_dir,
                        skip_prefixes=active_prefixes + spool_prefixes,
                        include_spool_dir=True,
                    )
            except Exception:
                pass

    def _sync_state_file_locked(self) -> None:
        pids: list[str] = []
        for r in self._jobs.values():
            if r["status"] in ("queued", "running", "cancelling") and r.get("prompt_id"):
                pids.append(str(r["prompt_id"]))
        for r in self._terminating_jobs.values():
            if r.get("prompt_id"):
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

    def cancel_sync_job(self, sid: str) -> None:
        pid_to_cancel: str | None = None
        with self._lock:
            rec = self._sync_jobs.get(sid)
            if rec is not None:
                rec["cancel_event"].set()
                pid_to_cancel = rec.get("prompt_id")
        if pid_to_cancel:
            _cancel_comfy_prompt(self._cfg.comfy_url, pid_to_cancel)

    def unregister_sync_job(self, sid: str) -> None:
        with self._lock:
            if sid in self._sync_jobs:
                self._sync_jobs.pop(sid, None)
                self._sync_state_file_locked()
                self._cond.notify_all()

    def close(self) -> None:
        self._reaper_stop.set()
        with self._lock:
            workers = list(self._workers)
            self._cond.notify_all()
        deadline = time.monotonic() + WORKER_SHUTDOWN_JOIN_S
        for th in workers:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                break
            if th.is_alive():
                th.join(timeout=rem)
        with self._lock:
            while self._sync_jobs:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                self._cond.wait(timeout=rem)
            for rec in self._jobs.values():
                self._clear_result_locked(rec)
            self._sync_state_file_locked()

    def record_error(self) -> None:
        with self._lock:
            self._errors_total += 1

    def set_stack_switching_fn(self, fn: Callable[[], bool]) -> None:
        self._is_stack_switching_fn = fn

    def set_external_card_holder_fn(self, fn: Callable[[], bool]) -> None:
        self._has_external_card_holder_fn = fn

    def active_seedvr2_caller_prompt_ids(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._seedvr2_caller_pids.values())

    def pending_external_jobs(self) -> list[dict[str, Any]]:
        """Return active seedvr2_7b async jobs still in pre-registration stages (Queued/Prep/Waiting*)."""
        out: list[dict[str, Any]] = []
        with self._lock:
            for jid, rec in self._jobs.items():
                if not isinstance(rec, dict) or rec.get("mode") != "seedvr2_7b":
                    continue
                st = str(rec.get("status") or "")
                stage = str(rec.get("stage") or "")
                if st not in ("queued", "running"):
                    continue
                if not (stage in ("Queued", "SeedVR2 Prep (CPU)") or stage.startswith("Waiting")):
                    continue
                out.append(
                    {
                        "work_id": f"seedvr2-{jid}",
                        "kind": "external",
                        "owner": str(rec.get("owner") or _sched.OPERATOR),
                        "source": str(rec.get("source") or "seedvr2"),
                        "model": "seedvr2_7b",
                        "summary": str(rec.get("summary") or f"SeedVR2-7B 2K ({stage})"),
                        "stage": stage,
                        "prompt_preview": None,
                        "batch_id": rec.get("batch_id"),
                        "created_ms": rec.get("created_ms"),
                        "starts_in_s": None,
                        "lasts_s": None,
                    }
                )
        return out

    def has_other_running_jobs(self, exclude_job_id: str) -> bool:
        with self._lock:
            if self._sync_jobs or self._terminating_jobs:
                return True
            return any(
                jid != exclude_job_id
                and r["status"] in ("running", "cancelling")
                and not str(r.get("stage") or "").startswith("Waiting")
                for jid, r in self._jobs.items()
            )

    def has_active_jobs(self) -> bool:
        with self._lock:
            self._prune_locked(time.monotonic())
            return (
                bool(self._sync_jobs)
                or bool(self._terminating_jobs)
                or any(r["status"] in ("queued", "running", "cancelling") for r in self._jobs.values())
            )

    def metrics_snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._prune_locked(time.monotonic())
            active = [r for r in self._jobs.values() if r["status"] in ("queued", "running", "cancelling")]
            n_sync = len(self._sync_jobs)
            n_term = len(self._terminating_jobs)
            running = next((r for r in active if r["status"] in ("running", "cancelling")), None)
            if running is not None:
                stage = str(running["stage"])
            elif active:
                stage = "Queued"
            elif n_sync > 0:
                stage = "Sync Generate"
            elif n_term > 0:
                stage = "Cancelling"
            else:
                stage = "idle"
            return {
                "active_jobs": len(active) + n_sync + n_term,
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
            rec_e = self._jobs.pop(jid, None)
            if rec_e is not None:
                self._clear_result_locked(rec_e)
        for rec in self._jobs.values():
            if self._result_size_locked(rec) > 0 and rec.get("finished_at") is not None:
                if (now - float(rec["finished_at"])) > JOB_RESULT_TTL_S:
                    self._clear_result_locked(rec)
        # Enforce global stored MP4 spool/RAM cap (evict oldest completed payloads first)
        held = [
            (float(rec.get("finished_at") or rec["created_at"]), jid)
            for jid, rec in self._jobs.items()
            if self._result_size_locked(rec) > 0
        ]
        total_b = sum(self._result_size_locked(self._jobs[jid]) for _, jid in held)
        if total_b > JOB_STORE_MAX_RESULT_BYTES:
            held.sort()
            for _, jid in held:
                if total_b <= JOB_STORE_MAX_RESULT_BYTES:
                    break
                sz = self._result_size_locked(self._jobs[jid])
                if sz > 0:
                    total_b -= sz
                    self._clear_result_locked(self._jobs[jid])
        if len(self._jobs) > MAX_STORED_JOBS:
            done_ids = sorted(
                (jid for jid, rec in self._jobs.items() if rec["status"] in ("done", "cancelled", "failed")),
                key=lambda jid: float(self._jobs[jid]["created_at"]),
            )
            for jid in done_ids[: max(0, len(self._jobs) - MAX_STORED_JOBS)]:
                rec_d = self._jobs.pop(jid, None)
                if rec_d is not None:
                    self._clear_result_locked(rec_d)
        for ik, jid in list(self._idempotency_map.items()):
            if jid not in self._jobs:
                self._idempotency_map.pop(ik, None)

    @staticmethod
    def _is_denoise_stage(stage: str) -> bool:
        low = str(stage or "").strip().lower()
        return "denois" in low or low in ("dit", "sampling")

    @staticmethod
    def _running_eta_locked(r: dict[str, Any], now: float, avg_wall: float) -> float:
        step = int(r["step"])
        mx = max(1, int(r["max_steps"]))
        started_at = float(r.get("started_at") or r["created_at"])
        run_dt = max(0.0, now - started_at)
        denoise_at = r.get("denoise_started_at")
        base_step = int(r.get("denoise_base_step") or 0)
        if (
            _AsyncJobStore._is_denoise_stage(str(r.get("stage") or ""))
            and denoise_at is not None
            and step > base_step
            and mx > 1
            and step < mx
        ):
            denoise_dt = max(0.0, now - float(denoise_at))
            steps_done = float(step - base_step)
            if denoise_dt > 0.0 and steps_done > 0.0:
                return round(max(1.0, (denoise_dt / steps_done) * float(mx - step)), METRICS_ROUND_DIGITS)
        return round(max(1.0, avg_wall - run_dt), METRICS_ROUND_DIGITS)

    def _status_dict_locked(self, job_id: str, r: dict[str, Any], now: float) -> dict[str, Any]:
        elapsed = round(
            (float(r["finished_at"]) if r["finished_at"] is not None else now) - float(r["created_at"]),
            METRICS_ROUND_DIGITS,
        )
        st = str(r["status"])
        q_pos = 0
        if st == "queued":
            queued_sorted = sorted(
                (
                    (float(rec["created_at"]), jid)
                    for jid, rec in self._jobs.items()
                    if rec["status"] == "queued"
                )
            )
            for idx_q, (_ct, jid_q) in enumerate(queued_sorted, 1):
                if jid_q == job_id:
                    q_pos = idx_q
                    break
        avg_wall = (
            (self._completed_wall_sum / self._completed_wall_n)
            if self._completed_wall_n > 0
            else DEFAULT_TIER_ESTIMATE_S
        )
        eta_s: float | None = None
        if st == "queued":
            running_rem = 0.0
            for jid_o, rec_o in self._jobs.items():
                if jid_o != job_id and rec_o["status"] == "running":
                    running_rem += self._running_eta_locked(rec_o, now, avg_wall)
            eta_s = round(max(1.0, running_rem + avg_wall * max(1, q_pos)), METRICS_ROUND_DIGITS)
        elif st == "running":
            eta_s = self._running_eta_locked(r, now, avg_wall)
        return {
            "ok": True,
            "job_id": job_id,
            "status": st,
            "step": int(r["step"]),
            "max_steps": int(r["max_steps"]),
            "stage": str(r["stage"]),
            "attempt": int(r["attempt"]),
            "max_attempts": int(r["max_attempts"]),
            "queue_position": q_pos,
            "eta_s": eta_s,
            "elapsed_s": elapsed,
            "lora_name": str(r.get("lora_name") or ""),
            "lora_scale": float(r.get("lora_scale", DEFAULT_LORA_SCALE)),
            "error": r["error"],
            "metrics": r["metrics"],
        }

    def submit(
        self,
        req: GenerateRequest,
        *,
        idempotency_key: str | None = None,
        owner: str = _sched.OPERATOR,
        source: str | None = None,
        owner_authed: bool = False,
    ) -> tuple[str, dict[str, Any]]:
        now = time.monotonic()
        clean_ikey: str | None = None
        if idempotency_key is not None and str(idempotency_key).strip():
            cand = str(idempotency_key).strip()
            if not SAFE_IDEMPOTENCY_KEY_RE.match(cand):
                raise BadRequestError("Invalid Idempotency-Key header format")
            clean_ikey = cand

        req_digest = _request_idempotency_digest(req) if clean_ikey is not None else None

        with self._lock:
            if self.is_shutting_down():
                raise _ServiceShuttingDownError("Video API gateway is shutting down")
            self._prune_locked(now)
            if clean_ikey is not None:
                existing_jid = self._idempotency_map.get(clean_ikey)
                if existing_jid is not None and existing_jid in self._jobs:
                    existing_rec = self._jobs[existing_jid]
                    prev_dig = str(existing_rec.get("idempotency_digest") or "")
                    if req_digest is not None and prev_dig and not hmac.compare_digest(prev_dig, req_digest):
                        raise _IdempotencyConflictError(
                            "Idempotency-Key was already used with a different request payload"
                        )
                    return existing_jid, self._status_dict_locked(existing_jid, existing_rec, now)
            active = (
                sum(1 for rec in self._jobs.values() if rec["status"] in ("queued", "running", "cancelling"))
                + len(self._terminating_jobs)
            )
            max_act = max(1, int(self._cfg.max_active_jobs))
            if active >= max_act:
                raise RuntimeError(f"Too many active jobs ({active} >= {max_act})")
            job_id = uuid.uuid4().hex[:JOB_ID_HEX_CHARS]

        # Stage input blobs before spawning worker so queued jobs hold 0 MiB of raw media RAM
        staged_paths, staged_names, slim_req = _stage_request_inputs(self._cfg.comfy_input_dir, job_id, req)

        with self._lock:
            if self.is_shutting_down():
                for sp in staged_paths:
                    try:
                        sp.unlink()
                    except OSError:
                        pass
                raise _ServiceShuttingDownError("Video API gateway is shutting down")
            now2 = time.monotonic()
            if clean_ikey is not None:
                existing_jid = self._idempotency_map.get(clean_ikey)
                if existing_jid is not None and existing_jid in self._jobs:
                    for sp in staged_paths:
                        try:
                            sp.unlink()
                        except OSError:
                            pass
                    existing_rec = self._jobs[existing_jid]
                    prev_dig = str(existing_rec.get("idempotency_digest") or "")
                    if req_digest is not None and prev_dig and not hmac.compare_digest(prev_dig, req_digest):
                        raise _IdempotencyConflictError(
                            "Idempotency-Key was already used with a different request payload"
                        )
                    return existing_jid, self._status_dict_locked(existing_jid, existing_rec, now2)
            active = (
                sum(1 for rec in self._jobs.values() if rec["status"] in ("queued", "running", "cancelling"))
                + len(self._terminating_jobs)
            )
            max_act = max(1, int(self._cfg.max_active_jobs))
            if active >= max_act:
                for sp in staged_paths:
                    try:
                        sp.unlink()
                    except OSError:
                        pass
                raise RuntimeError(f"Too many active jobs ({active} >= {max_act})")
            cancel_ev = threading.Event()
            if slim_req.mode == "seedvr2_7b":
                dim_s = (
                    str(slim_req.resolution_preset or "auto_1_5x")
                    if (slim_req.width <= 0 or slim_req.height <= 0)
                    else f"{slim_req.width}x{slim_req.height}"
                )
                job_summary = f"seedvr2_7b {slim_req.length}f {dim_s}"
            else:
                job_summary = f"{slim_req.mode} {slim_req.length}f {slim_req.width}x{slim_req.height}"
            rec: dict[str, Any] = {
                "job_id": job_id,
                "mode": slim_req.mode,
                "owner": owner,
                "source": source or ("friend-ui" if owner == _sched.DEFAULT_FRIEND else "video-api"),
                "summary": job_summary,
                "batch_id": slim_req.batch_id,
                "lora_name": slim_req.lora_name,
                "lora_scale": slim_req.lora_scale,
                "created_ms": int(time.time() * _sched.MS_PER_SEC),
                "status": "queued",
                "step": 0,
                "max_steps": 1,
                "stage": "Queued",
                "attempt": 1,
                "max_attempts": (
                    1
                    if slim_req.mode == "seedvr2_7b"
                    else ((slim_req.max_retries + 1) if slim_req.quality_gate else 1)
                ),
                "prompt_id": None,
                "created_at": now2,
                "started_at": None,
                "denoise_started_at": None,
                "denoise_base_step": 0,
                "finished_at": None,
                "error": None,
                "error_code": None,
                "metrics": None,
                "mp4_bytes": None,
                "mp4_path": None,
                "mp4_size": 0,
                "idempotency_digest": req_digest,
                "version": 1,
                "cancel_event": cancel_ev,
            }
            self._jobs[job_id] = rec
            if slim_req.mode == "seedvr2_7b" and owner_authed and slim_req.caller_prompt_id:
                self._seedvr2_caller_pids[job_id] = slim_req.caller_prompt_id
            if clean_ikey is not None:
                self._idempotency_map[clean_ikey] = job_id
            self._jobs_submitted += 1
            self._notify_locked(rec)
            init_st = self._status_dict_locked(job_id, rec, now2)

        def _worker() -> None:
            def _on_pid(pid: str) -> None:
                should_cancel_pid = False
                with self._lock:
                    r = self._jobs.get(job_id)
                    if r is not None:
                        r["prompt_id"] = pid
                        self._sync_state_file_locked()
                        self._notify_locked(r)
                    else:
                        trec = self._terminating_jobs.get(job_id)
                        if trec is not None:
                            trec["prompt_id"] = pid
                            self._sync_state_file_locked()
                            should_cancel_pid = bool(trec["cancel_event"].is_set())
                if should_cancel_pid:
                    _cancel_comfy_prompt(self._cfg.comfy_url, pid)

            def _on_prog(v: int | None, m: int | None, s: str | None, att: int) -> None:
                with self._lock:
                    r = self._jobs.get(job_id)
                    if r is None or r["status"] in ("cancelling", "cancelled", "done", "failed"):
                        return
                    now_p = time.monotonic()
                    is_waiting_stage = s is not None and str(s).startswith("Waiting")
                    if r["status"] == "queued" and not is_waiting_stage:
                        r["status"] = "running"
                        r["started_at"] = now_p
                    att_int = int(att)
                    if att_int != int(r["attempt"]):
                        r["attempt"] = att_int
                        r["step"] = 0
                        r["denoise_started_at"] = None
                        r["denoise_base_step"] = 0
                    if s is not None:
                        s_str = str(s)
                        r["stage"] = s_str
                        if self._is_denoise_stage(s_str):
                            if r["denoise_started_at"] is None:
                                r["denoise_started_at"] = now_p
                                r["denoise_base_step"] = 0
                        else:
                            r["denoise_started_at"] = None
                            r["denoise_base_step"] = 0
                    if m is not None and int(m) > 0:
                        r["max_steps"] = int(m)
                    if v is not None:
                        v_int = int(v)
                        if (
                            v_int > 0
                            and r["denoise_started_at"] is None
                            and self._is_denoise_stage(str(r.get("stage") or ""))
                        ):
                            r["denoise_started_at"] = now_p
                            r["denoise_base_step"] = v_int
                        r["step"] = v_int
                    self._notify_locked(r)

            try:
                exec_kw: dict[str, Any] = {
                    "job_id": job_id,
                    "cancel_event": cancel_ev,
                    "on_prompt_id": _on_pid,
                    "on_progress": _on_prog,
                }
                if owner != _sched.OPERATOR:
                    exec_kw["owner"] = owner
                if source is not None and source != "video-api":
                    exec_kw["source"] = source
                if staged_paths:
                    exec_kw["pre_staged"] = (staged_paths, staged_names)
                if slim_req.mode == "seedvr2_7b":
                    exec_kw["owner_authed"] = owner_authed
                    exec_kw["has_other_running_jobs_fn"] = lambda: self.has_other_running_jobs(job_id)
                    exec_kw["is_stack_switching_fn"] = self._is_stack_switching_fn
                    exec_kw["has_external_card_holder_fn"] = self._has_external_card_holder_fn
                mp4_bytes, metrics = execute_generate(self._cfg, slim_req, **exec_kw)
                spool_path: Path | None = None
                if not cancel_ev.is_set():
                    spool_path = _spool_mp4_to_disk(mp4_bytes, job_id)
                mp4_len = len(mp4_bytes)
                del mp4_bytes
                with self._lock:
                    r = self._jobs.get(job_id)
                    if r is not None:
                        if cancel_ev.is_set():
                            _unlink_spool_path(spool_path)
                            r["status"] = "cancelled"
                            r["stage"] = "Cancelled"
                            self._clear_result_locked(r)
                            self._jobs_cancelled += 1
                        else:
                            r["status"] = "done"
                            r["stage"] = "Complete"
                            r["step"] = max(int(r["step"]), int(r["max_steps"]))
                            r["metrics"] = metrics
                            r["mp4_path"] = spool_path
                            r["mp4_size"] = mp4_len
                            r["mp4_bytes"] = None
                            self._jobs_completed += 1
                            wall_v = float(metrics.get("wall_s") or 0.0)
                            if wall_v > 0.0:
                                self._completed_wall_sum += wall_v
                                self._completed_wall_n += 1
                        r["finished_at"] = time.monotonic()
                        self._prune_locked(r["finished_at"])
                        self._notify_locked(r)
                    else:
                        _unlink_spool_path(spool_path)
            except _JobCancelledError:
                with self._lock:
                    self._jobs_cancelled += 1
                    r = self._jobs.get(job_id)
                    if r is not None:
                        r["status"] = "cancelled"
                        r["stage"] = "Cancelled"
                        self._clear_result_locked(r)
                        r["finished_at"] = time.monotonic()
                        self._notify_locked(r)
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
                        self._notify_locked(r)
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
                        if isinstance(exc, TimeoutError):
                            r["error_code"] = HTTP_GATEWAY_TIMEOUT
                        elif isinstance(exc, BadRequestError):
                            r["error_code"] = HTTP_BAD_REQUEST
                        elif isinstance(getattr(exc, "status_code", None), int):
                            r["error_code"] = int(getattr(exc, "status_code"))
                        else:
                            r["error_code"] = HTTP_INTERNAL_ERROR
                        r["finished_at"] = time.monotonic()
                        self._notify_locked(r)
            finally:
                for sp in staged_paths:
                    try:
                        if sp.is_file():
                            sp.unlink()
                    except OSError:
                        pass
                with self._lock:
                    self._seedvr2_caller_pids.pop(job_id, None)
                    self._terminating_jobs.pop(job_id, None)
                    self._workers.discard(threading.current_thread())
                    self._sync_state_file_locked()
                    self._cond.notify_all()

        th = threading.Thread(target=_worker, name=f"h3-job-{job_id}", daemon=True)
        with self._lock:
            self._workers.add(th)
        th.start()
        return job_id, init_st

    def list_jobs(self) -> list[dict[str, Any]]:
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            ordered = sorted(self._jobs.items(), key=lambda kv: float(kv[1]["created_at"]), reverse=True)
            return [self._status_dict_locked(jid, rec, now) for jid, rec in ordered]

    def status(self, job_id: str) -> dict[str, Any] | None:
        _ver, st = self.status_with_version(job_id)
        return st

    def status_with_version(self, job_id: str) -> tuple[int, dict[str, Any] | None]:
        if not SAFE_JOB_ID_RE.match(job_id):
            return -1, None
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            r = self._jobs.get(job_id)
            if r is None:
                return -1, None
            return int(r.get("version", 0)), self._status_dict_locked(job_id, r, now)

    def wait_next_event(self, job_id: str, last_version: int, timeout_s: float = SSE_KEEPALIVE_S) -> tuple[int, dict[str, Any] | None]:
        """Block until job version changes, timeout expires (returns same version, None), or job disappears (-1, None)."""
        if not SAFE_JOB_ID_RE.match(job_id):
            return -1, None
        deadline = time.monotonic() + float(timeout_s)
        with self._lock:
            while True:
                r = self._jobs.get(job_id)
                if r is None:
                    return -1, None
                ver = int(r.get("version", 0))
                if ver != last_version:
                    return ver, self._status_dict_locked(job_id, r, time.monotonic())
                if r["status"] in ("done", "failed", "cancelled"):
                    return ver, None
                if self._reaper_stop.is_set():
                    return -1, None
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return ver, None
                self._cond.wait(timeout=rem)

    def delete_job(self, job_id: str) -> tuple[int, dict[str, Any]]:
        if not SAFE_JOB_ID_RE.match(job_id):
            return HTTP_BAD_REQUEST, {"ok": False, "error": "invalid job_id"}
        pid_to_cancel: str | None = None
        with self._lock:
            r = self._jobs.get(job_id)
            if r is None:
                return HTTP_NOT_FOUND, {"ok": False, "error": "job not found"}
            if r["status"] not in ("done", "failed", "cancelled"):
                r["cancel_event"].set()
                pid_to_cancel = r.get("prompt_id")
                self._terminating_jobs[job_id] = {
                    "prompt_id": pid_to_cancel,
                    "cancel_event": r["cancel_event"],
                }
                r["status"] = "cancelled"
                r["stage"] = "Cancelled"
                r["finished_at"] = time.monotonic()
            self._clear_result_locked(r)
            self._jobs.pop(job_id, None)
            for ik, jid in list(self._idempotency_map.items()):
                if jid == job_id:
                    self._idempotency_map.pop(ik, None)
            self._sync_state_file_locked()
            self._cond.notify_all()
        if pid_to_cancel:
            _cancel_comfy_prompt(self._cfg.comfy_url, pid_to_cancel)
        return HTTP_OK, {"ok": True, "deleted": True, "job_id": job_id}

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
                self._clear_result_locked(r)
                self._notify_locked(r)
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
                    self._clear_result_locked(r)
                    self._notify_locked(r)
                    cancelled += 1
            for srec in self._sync_jobs.values():
                srec["cancel_event"].set()
                if srec.get("prompt_id"):
                    pids.append(str(srec["prompt_id"]))
                cancelled += 1
            for trec in self._terminating_jobs.values():
                trec["cancel_event"].set()
                if trec.get("prompt_id"):
                    pids.append(str(trec["prompt_id"]))
            self._sync_state_file_locked()
        for pid in pids:
            _cancel_comfy_prompt(self._cfg.comfy_url, pid)
        return cancelled

    def peek_result_info(self, job_id: str) -> tuple[int, Any, int, dict[str, Any]]:
        """Return (status_code, open_binary_fh_or_bytes_or_None, total_size, metrics_or_err) without evicting.

        Opens disk-spooled results atomically under self._lock with O_NOFOLLOW + S_ISREG + UID check
        so concurrent reaper/DELETE/consume unlinks cannot cause TOCTOU FileNotFoundError mid-response.
        """
        if not SAFE_JOB_ID_RE.match(job_id):
            return HTTP_BAD_REQUEST, None, 0, {"ok": False, "error": "invalid job_id"}
        with self._lock:
            self._prune_locked(time.monotonic())
            r = self._jobs.get(job_id)
            if r is None:
                return HTTP_NOT_FOUND, None, 0, {"ok": False, "error": "job not found"}
            st = r["status"]
            if st in ("queued", "running", "cancelling"):
                return HTTP_CONFLICT, None, 0, {"ok": False, "error": f"job still {st}", "status": st}
            if st == "cancelled":
                return HTTP_GONE, None, 0, {"ok": False, "error": "job was cancelled", "status": st}
            if st == "failed":
                code = int(r.get("error_code") or HTTP_INTERNAL_ERROR)
                return code, None, 0, {"ok": False, "error": r.get("error") or "job failed", "metrics": r.get("metrics")}
            metrics = r.get("metrics") or {"ok": True, "job_id": job_id}
            sp = r.get("mp4_path")
            if isinstance(sp, Path):
                fd = -1
                try:
                    fd = os.open(str(sp), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
                    fst = os.fstat(fd)
                    if not stat.S_ISREG(fst.st_mode) or fst.st_uid != os.getuid():
                        os.close(fd)
                        fd = -1
                        return HTTP_GONE, None, 0, {"ok": False, "error": "result spool invalid"}
                    fh = os.fdopen(fd, "rb")
                    fd = -1
                    return HTTP_OK, fh, int(fst.st_size), metrics
                except OSError:
                    if fd >= 0:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                    return HTTP_GONE, None, 0, {"ok": False, "error": "result already consumed or expired"}
            mp4 = r.get("mp4_bytes")
            if mp4 is not None:
                return HTTP_OK, mp4, len(mp4), metrics
            return HTTP_GONE, None, 0, {"ok": False, "error": "result already consumed or expired"}

    def peek_result(self, job_id: str) -> tuple[int, bytes | None, dict[str, Any]]:
        """Read completed MP4 result bytes without clearing it (backward-compatible helper)."""
        code, src, _sz, meta = self.peek_result_info(job_id)
        if code != HTTP_OK or src is None:
            return code, None, meta
        if hasattr(src, "read"):
            try:
                return HTTP_OK, src.read(), meta
            except OSError:
                return HTTP_GONE, None, {"ok": False, "error": "result already consumed or expired"}
            finally:
                try:
                    src.close()
                except OSError:
                    pass
        return HTTP_OK, src, meta

    def mark_result_consumed(self, job_id: str) -> None:
        with self._lock:
            r = self._jobs.get(job_id)
            if r is not None:
                self._clear_result_locked(r)
            self._prune_locked(time.monotonic())

    def pop_result(self, job_id: str) -> tuple[int, bytes | None, dict[str, Any]]:
        code, mp4, metrics = self.peek_result(job_id)
        if code == HTTP_OK and mp4 is not None:
            self.mark_result_consumed(job_id)
        return code, mp4, metrics




COMFY_QUEUE_EXTRA_IDX = 3
COMFY_QUEUE_EXTRA_MIN_LEN = 4
ORDER_ID_HEX_CHARS = 10


def _etag_matches(if_none_match: str | None, etag: str) -> bool:
    if not if_none_match:
        return False
    target = etag.strip()
    if target.startswith("W/"):
        target = target[2:].strip()
    for part in if_none_match.split(","):
        tok = part.strip()
        if tok == "*":
            return True
        if tok.startswith("W/"):
            tok = tok[2:].strip()
        if tok == target:
            return True
    return False


def _read_local_owner_token(token_file: Path) -> str | None:
    return _sched.read_owner_token(token_file)


def _http_json_with_headers(
    method: str,
    url: str,
    payload: dict[str, Any] | None,
    timeout_s: float,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    hdrs = dict(headers or {})
    data: bytes | None = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read()
            obj = json.loads(raw.decode("utf-8")) if raw.strip() else {}
            return int(resp.status), obj if isinstance(obj, dict) else {}
    except urllib.error.HTTPError as exc:
        try:
            raw = exc.read()
        finally:
            exc.close()
        try:
            obj = json.loads(raw.decode("utf-8")) if raw.strip() else {}
        except Exception:
            obj = {"ok": False, "error": raw.decode("utf-8", errors="replace")[:COMFY_ERROR_MAX_CHARS]}
        return int(exc.code), obj if isinstance(obj, dict) else {"ok": False, "error": str(exc)}


def _short_ckpt_label(raw_ckpt: Any) -> str | None:
    if not isinstance(raw_ckpt, str) or not raw_ckpt.strip():
        return None
    name = Path(raw_ckpt.strip()).name.lower()
    if "fl2va" in name:
        return "fl2va"
    if "ref2va" in name:
        return "ref2va"
    if "t2va" in name:
        return "t2va"
    return Path(raw_ckpt.strip()).stem[:32]


class _SchedulerCoordinator:
    """Unified coordinator aggregating :8188 video gate, :8199 image scheduler, external AI tasks & 2-day telemetry."""

    def __init__(
        self,
        cfg: GatewayConfig,
        *,
        stack_manager: _StackSwitchManager | None = None,
        job_store: _AsyncJobStore | None = None,
    ) -> None:
        self._cfg = cfg
        self._stack_manager = stack_manager
        self._job_store = job_store
        self._telemetry = _sched.TelemetryLog(cfg.scheduler_log_path, retention_s=cfg.telemetry_retention_s)
        self._external = _sched.ExternalTaskRegistry(telemetry=self._telemetry)
        self._fallback_sched = _sched.FairQueueScheduler(kind="video", telemetry=self._telemetry)
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._hold_lock = threading.Lock()
        self._ready_lock = threading.Lock()
        self._last_ready_sig: tuple[int, Any] | None = None
        self._holding = False
        self._holding_image = False
        self._last_gate_ok = False
        self._last_image_ok = False
        self._comfy_sched_path = "/api/tt_h3/scheduler"
        self._auto_card_lock = threading.Lock()
        self._auto_card_task_id: str | None = None
        self._auto_card_label: str | None = None
        self._auto_card_source: str | None = None
        self._auto_card_started_mono: float = 0.0
        self._auto_card_peak_temp_c: float | None = None
        self._auto_card_peak_power_w: float | None = None
        self._auto_card_hottest_card: str | None = None
        self._auto_card_hot_warn: bool = False
        self._auto_card_hot_crit: bool = False
        self._auto_card_temps: dict[str, float] = {}
        self._auto_card_max_spread_c: float | None = None
        self._auto_card_start_edac: tuple[int, int] | None = None
        self._watch_th = threading.Thread(target=self._watchdog_loop, name="h3-sched-watchdog", daemon=True)
        self._watch_th.start()

    @property
    def telemetry(self) -> _sched.TelemetryLog:
        return self._telemetry

    @property
    def external_tasks(self) -> _sched.ExternalTaskRegistry:
        return self._external

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._watch_th.is_alive():
            self._watch_th.join(timeout=2.0)
        try:
            self._telemetry.close()
        except Exception:
            pass

    def _tok_headers(self) -> dict[str, str]:
        tok = _read_local_owner_token(self._cfg.owner_token_file)
        return {OWNER_TOKEN_HEADER: tok} if tok else {}

    def _comfy_sched_suffixes(self) -> tuple[str, str]:
        cur = self._comfy_sched_path
        alt = "/tt_h3/scheduler" if cur == "/api/tt_h3/scheduler" else "/api/tt_h3/scheduler"
        return (cur, alt)

    def _comfy_sched_get(self) -> dict[str, Any]:
        base = self._cfg.comfy_url.rstrip("/")
        for suffix in self._comfy_sched_suffixes():
            try:
                code, obj = _http_json_with_headers("GET", f"{base}{suffix}", None, SCHEDULER_HTTP_TIMEOUT_S, self._tok_headers())
                if code == HTTP_OK and isinstance(obj, dict) and obj.get("ok"):
                    self._comfy_sched_path = suffix
                    self._last_gate_ok = True
                    return obj
                if code != HTTP_NOT_FOUND:
                    break
            except Exception:
                break
        # Fallback to raw /api/queue + /api/history when queue_gate is not installed yet
        self._last_gate_ok = False
        q = _http_get_json(f"{base}/api/queue", SCHEDULER_HTTP_TIMEOUT_S)
        try:
            hist = _http_get_json(f"{base}/api/history?max_items=60", SCHEDULER_HTTP_TIMEOUT_S)
        except Exception:
            hist = {}
        def _to_w(it: Any) -> _sched.QueuedWork:
            num = float(it[0]) if len(it) >= 1 else 0.0
            pid = str(it[1]) if len(it) >= 2 else ""
            g = it[2] if len(it) >= 3 and isinstance(it[2], dict) else {}
            ex = it[3] if len(it) >= 4 and isinstance(it[3], dict) else {}
            tn = str(ex.get(_sched.H3_TENANT_KEY) or _sched.OPERATOR)
            bid = ex.get(_sched.H3_BATCH_KEY) or _sched.extract_graph_batch_id(g)
            ct = ex.get("create_time")
            return _sched.QueuedWork(work_id=pid, kind="video", tenant=tn, batch_id=bid, seq=self._fallback_sched.seq_for(pid), priority_num=num, created_ms=int(ct) if isinstance(ct, (int, float)) else None)
        run_raw = q.get("queue_running") or []
        pend_raw = q.get("queue_pending") or []
        pend_w = [_to_w(x) for x in pend_raw]
        run_w = [_to_w(x) for x in run_raw]
        self._fallback_sched.prune_stale_ids({w.work_id for w in pend_w} | {w.work_id for w in run_w})
        graphs = {str(it[1]): it[2] for it in list(run_raw) + list(pend_raw) if isinstance(it, (list, tuple)) and len(it) >= 3}
        ctimes = {str(it[1]): int(it[3]["create_time"]) for it in list(run_raw) + list(pend_raw) if isinstance(it, (list, tuple)) and len(it) >= 4 and isinstance(it[3], dict) and isinstance(it[3].get("create_time"), (int, float))}
        view = self._fallback_sched.view(pend_w, run_w, hist, int(time.time() * 1000), graphs_by_id=graphs, create_times_by_id=ctimes)
        view["ok"] = True
        view["gate_active"] = False
        return view

    def _comfy_sched_post(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        base = self._cfg.comfy_url.rstrip("/")
        first, second = self._comfy_sched_suffixes()
        code, obj = _http_json_with_headers("POST", f"{base}{first}", payload, SCHEDULER_HTTP_TIMEOUT_S, self._tok_headers())
        if code == HTTP_NOT_FOUND:
            code, obj = _http_json_with_headers("POST", f"{base}{second}", payload, SCHEDULER_HTTP_TIMEOUT_S, self._tok_headers())
            if code != HTTP_NOT_FOUND:
                self._comfy_sched_path = second
        return code, obj

    def _image_sched_get(self) -> dict[str, Any] | None:
        base = self._cfg.image_backend_url.rstrip("/")
        try:
            code, obj = _http_json_with_headers("GET", f"{base}/v1/images/scheduler", None, STACK_HEALTH_PROBE_TIMEOUT_S, self._tok_headers())
            if code == HTTP_OK and isinstance(obj, dict) and obj.get("ok"):
                self._last_image_ok = True
                return obj
        except Exception:
            pass
        self._last_image_ok = False
        return None

    def _image_sched_post(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]] | None:
        base = self._cfg.image_backend_url.rstrip("/")
        try:
            return _http_json_with_headers("POST", f"{base}/v1/images/scheduler", payload, STACK_HEALTH_PROBE_TIMEOUT_S, self._tok_headers())
        except Exception:
            return None

    def sync_external_holds(self) -> None:
        """Synchronously apply or release mode='all' holds across both :8188 video and :8199 image schedulers."""
        with self._hold_lock:
            ext_active = self._external.has_running_card_holder()
            if ext_active:
                hold_pl = {
                    "action": "hold",
                    "hold_s": SCHEDULER_HOLD_LEASE_S,
                    "mode": "all",
                    "reason": "external_ai_task_running",
                    "actor": "system",
                }
                try:
                    code, _ = self._comfy_sched_post(hold_pl)
                    if code == HTTP_OK:
                        self._holding = True
                except Exception:
                    pass
                img_res = self._image_sched_post(hold_pl)
                if img_res is not None and img_res[0] == HTTP_OK:
                    self._holding_image = True
                return
            rel_pl = {"action": "hold", "hold_s": 0.0, "mode": "all", "reason": "clear", "actor": "system"}
            if self._holding:
                try:
                    code, _ = self._comfy_sched_post(rel_pl)
                    if code == HTTP_OK:
                        self._holding = False
                except Exception:
                    pass
            if self._holding_image:
                img_res = self._image_sched_post(rel_pl)
                if img_res is None or img_res[0] == HTTP_OK:
                    self._holding_image = False

    def _read_ready_json(self) -> tuple[int | None, dict[str, Any]]:
        return _read_ready_file_safe(self._cfg.ready_file)

    def _observe_ready_file_restart(self, *, now_ms: int | None = None) -> bool:
        """Detect out-of-band engine restarts via ready_file mtime/pid/load_s changes and log deduplicated switch_events."""
        if self._stack_manager is not None and self._stack_manager.is_switching():
            return False
        mtime_ns, ready = self._read_ready_json()
        if mtime_ns is None:
            return False
        sig = (mtime_ns, ready.get("pid"))
        with self._ready_lock:
            prev = self._last_ready_sig
            self._last_ready_sig = sig
        if prev is None or sig == prev:
            return False
        dur_raw = ready.get("warmup_elapsed_s")
        if isinstance(dur_raw, bool) or not isinstance(dur_raw, (int, float)) or float(dur_raw) <= 0.0:
            dur_raw = ready.get("load_s")
        if isinstance(dur_raw, bool) or not isinstance(dur_raw, (int, float)) or float(dur_raw) <= 0.0:
            return False
        cur_ms = int(time.time() * _sched.MS_PER_SEC) if now_ms is None else int(now_ms)
        arch = self._telemetry.archive
        if arch is not None and arch.has_recent_switch(within_s=_sched.SWITCH_DEDUP_WINDOW_S, now_ms=cur_ms):
            return False
        to_stack = None
        if self._stack_manager is not None:
            try:
                to_stack = self._stack_manager.get_stack_status(check_comfy=False).get("active_stack")
            except Exception:
                to_stack = None
        to_lbl = str(to_stack or _short_ckpt_label(ready.get("ckpt")) or "engine")
        self._telemetry.record(
            "stack_switch",
            actor="system",
            target={"from_stack": "restart", "to_stack": to_lbl},
            detail=f"Engine restart ({to_lbl}, {float(dur_raw):.1f}s)",
            metrics={"switch_s": round(float(dur_raw), _sched.ROUND_S_DIGITS)},
            ts_ms=cur_ms,
        )
        return True

    def hardware_snapshot(
        self,
        *,
        hw_sample: dict[str, Any] | None = None,
        stack_status: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build strictly passive live card temp + active stack summary for Queue UI headers."""
        hw = hw_sample if hw_sample is not None else _sched.sample_tt_cards_passive()
        _, ready = self._read_ready_json()
        st = stack_status
        if st is None and self._stack_manager is not None:
            try:
                st = self._stack_manager.get_stack_status(check_comfy=False)
            except Exception:
                st = None
        max_t = hw.get("max_temp_c") if isinstance(hw, dict) else None
        max_tf = float(max_t) if isinstance(max_t, (int, float)) and not isinstance(max_t, bool) else None
        if max_tf is None:
            temp_status = "unknown"
        elif max_tf >= _sched.CARD_TEMP_CRIT_C:
            temp_status = "crit"
        elif max_tf >= _sched.CARD_TEMP_WARN_C:
            temp_status = "warn"
        else:
            temp_status = "ok"
        pow_raw = hw.get("total_power_w") if isinstance(hw, dict) else None
        pow_f = round(float(pow_raw), 1) if isinstance(pow_raw, (int, float)) and not isinstance(pow_raw, bool) else None
        cards = hw.get("cards") if isinstance(hw, dict) and isinstance(hw.get("cards"), list) else []
        dram_raw = ready.get("dram_free_mib_per_card")
        dram_f = round(float(dram_raw), 1) if isinstance(dram_raw, (int, float)) and not isinstance(dram_raw, bool) else None
        return {
            "active_stack": st.get("active_stack") if isinstance(st, dict) else None,
            "active_ckpt": _short_ckpt_label(ready.get("ckpt")),
            "active_profile": ready.get("profile") if isinstance(ready.get("profile"), str) else None,
            "active_lora": str(ready.get("active_lora") or ""),
            "active_lora_scale": _safe_ready_lora_scale(ready),
            "dram_free_mib": dram_f,
            "max_temp_c": round(max_tf, 1) if max_tf is not None else None,
            "temp_spread_c": hw.get("temp_spread_c") if isinstance(hw, dict) else None,
            "card_temps": hw.get("card_temps") if isinstance(hw, dict) and isinstance(hw.get("card_temps"), dict) else None,
            "hottest_card": str(hw.get("hottest_card")) if isinstance(hw, dict) and hw.get("hottest_card") else None,
            "total_power_w": pow_f,
            "card_count": len(cards),
            "temp_status": temp_status,
            "locked": bool(st.get("locked")) if isinstance(st, dict) else False,
            "lock_reason": str(st.get("lock_reason") or "").strip() or None if isinstance(st, dict) else None,
            "switching": bool(st.get("switching")) if isinstance(st, dict) else False,
        }

    def _reset_auto_card_peaks_locked(self) -> None:
        self._auto_card_peak_temp_c = None
        self._auto_card_peak_power_w = None
        self._auto_card_hottest_card = None
        self._auto_card_hot_warn = False
        self._auto_card_hot_crit = False
        self._auto_card_temps = {}
        self._auto_card_max_spread_c = None
        self._auto_card_start_edac = None

    def _auto_card_extra_metrics_locked(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self._auto_card_peak_temp_c is not None:
            out["peak_temp_c"] = round(self._auto_card_peak_temp_c, 1)
            out["hot_warn"] = self._auto_card_hot_warn
            out["hot_crit"] = self._auto_card_hot_crit
        if self._auto_card_peak_power_w is not None:
            out["peak_power_w"] = round(self._auto_card_peak_power_w, 1)
        if self._auto_card_hottest_card:
            out["hottest_card"] = self._auto_card_hottest_card
        if self._auto_card_max_spread_c is not None:
            out["temp_spread_c"] = round(self._auto_card_max_spread_c, 1)
        if self._auto_card_temps:
            out["card_temps"] = dict(self._auto_card_temps)
        if self._auto_card_start_edac is not None:
            end_edac = _sched.read_edac_counts()
            if end_edac is not None:
                out["edac_ce_delta"] = max(0, int(end_edac[0]) - int(self._auto_card_start_edac[0]))
                out["edac_ue_delta"] = max(0, int(end_edac[1]) - int(self._auto_card_start_edac[1]))
        return out

    def _observe_unregistered_card_activity(
        self,
        *,
        refcnt: int | None = None,
        active_stack: str | None = None,
    ) -> None:
        """Passively detect & log card-holding scripts and keep explicit lock-holding tasks alive with peak telemetry."""
        if self._stack_manager is not None and self._stack_manager.is_switching():
            return
        locked, lock_reason = read_stack_lock_state(self._cfg.stack_lock_file)
        cur_refcnt = _sched.read_tt_refcnt() if refcnt is None else refcnt
        cur_stack = active_stack
        if cur_stack is None:
            if self._stack_manager is not None:
                try:
                    cur_stack = str(self._stack_manager.get_stack_status(check_comfy=False).get("active_stack") or "unknown")
                except Exception:
                    cur_stack = "unknown"
            else:
                cur_stack = "unknown"

        cards_held_non_inf = bool(
            locked
            or (cur_refcnt is not None and cur_refcnt > 0 and cur_stack not in KNOWN_INFERENCE_STACKS and not self._last_image_ok)
        )
        has_explicit_raw = self._external.has_explicit_registered(ignore_prefix=AUTO_CARD_TASK_PREFIX)
        hw: dict[str, Any] | None = None
        if has_explicit_raw:
            hw = _sched.sample_tt_cards_passive()
            still_explicit = self._external.observe_card_activity(
                cards_held=cards_held_non_inf,
                lock_reason=lock_reason if locked else None,
                hw_sample=hw,
                ignore_prefix=AUTO_CARD_TASK_PREFIX,
            )
            if still_explicit:
                with self._auto_card_lock:
                    old_id = self._auto_card_task_id
                    self._auto_card_task_id = None
                    self._auto_card_label = None
                    self._auto_card_source = None
                    self._auto_card_started_mono = 0.0
                    self._reset_auto_card_peaks_locked()
                if old_id:
                    self._external.dismiss(old_id)
                return

        detected = False
        label = ""
        source = "card-lock"
        if locked:
            detected = True
            label = (lock_reason or "").strip() or "card-lock"
            source = "card-lock"
        elif cur_refcnt is not None and cur_refcnt > 0 and cur_stack not in KNOWN_INFERENCE_STACKS and not self._last_image_ok:
            holder = _sched.detect_tt_device_holder()
            if holder is not None:
                if holder[1] not in KNOWN_INFERENCE_PROC_NAMES:
                    detected = True
                    label = holder[1]
                    source = "card-proc"
            elif cur_stack == "none":
                detected = True
                label = f"unregistered-card-job (refcnt={cur_refcnt})"
                source = "card-proc"

        now_mono = time.monotonic()
        if hw is None and (detected or self._auto_card_task_id is not None):
            hw = _sched.sample_tt_cards_passive()
        with self._auto_card_lock:
            if isinstance(hw, dict):
                mt = hw.get("max_temp_c")
                if isinstance(mt, (int, float)) and not isinstance(mt, bool):
                    mt_f = float(mt)
                    if self._auto_card_peak_temp_c is None or mt_f > self._auto_card_peak_temp_c:
                        self._auto_card_peak_temp_c = mt_f
                        if hw.get("hottest_card"):
                            self._auto_card_hottest_card = str(hw["hottest_card"])
                    if mt_f >= _sched.CARD_TEMP_WARN_C:
                        self._auto_card_hot_warn = True
                    if mt_f >= _sched.CARD_TEMP_CRIT_C:
                        self._auto_card_hot_crit = True
                pw = hw.get("total_power_w")
                if isinstance(pw, (int, float)) and not isinstance(pw, bool):
                    pw_f = float(pw)
                    if self._auto_card_peak_power_w is None or pw_f > self._auto_card_peak_power_w:
                        self._auto_card_peak_power_w = pw_f
                sp = hw.get("temp_spread_c")
                if isinstance(sp, (int, float)) and not isinstance(sp, bool):
                    sp_f = float(sp)
                    if self._auto_card_max_spread_c is None or sp_f > self._auto_card_max_spread_c:
                        self._auto_card_max_spread_c = sp_f
                cm = hw.get("card_temps")
                if isinstance(cm, dict):
                    for cdev, cv in cm.items():
                        if isinstance(cv, (int, float)) and not isinstance(cv, bool):
                            cvf = round(float(cv), 1)
                            if str(cdev) not in self._auto_card_temps or cvf > self._auto_card_temps[str(cdev)]:
                                self._auto_card_temps[str(cdev)] = cvf

            if detected:
                if self._auto_card_task_id is not None and self._auto_card_label != label:
                    old_tid = self._auto_card_task_id
                    old_el = max(0.0, now_mono - self._auto_card_started_mono)
                    old_met = self._auto_card_extra_metrics_locked()
                    self._auto_card_task_id = None
                    self._auto_card_label = None
                    self._auto_card_source = None
                    self._reset_auto_card_peaks_locked()
                    try:
                        self._external.set_state(old_tid, "done", progress=f"Finished ({old_el:.0f}s)", extra_metrics=old_met)
                    except Exception:
                        pass
                if self._auto_card_task_id is None:
                    tid = f"{AUTO_CARD_TASK_PREFIX}{uuid.uuid4().hex[:8]}"
                    prog = f"Active ({source})"
                    if self._auto_card_peak_temp_c is not None:
                        prog += f" · {self._auto_card_peak_temp_c:.1f}°C"
                    self._external.register(
                        tid,
                        name=label,
                        tenant=_sched.OPERATOR,
                        resumable=False,
                        source=source,
                        heartbeat_ttl_s=AUTO_CARD_HEARTBEAT_TTL_S,
                        progress=prog,
                    )
                    self._auto_card_task_id = tid
                    self._auto_card_label = label
                    self._auto_card_source = source
                    self._auto_card_started_mono = now_mono
                    self._auto_card_start_edac = _sched.read_edac_counts()
                else:
                    el = max(0.0, now_mono - self._auto_card_started_mono)
                    prog = f"Running {el:.0f}s"
                    if self._auto_card_peak_temp_c is not None:
                        prog += f" · peak {self._auto_card_peak_temp_c:.1f}°C"
                    try:
                        self._external.heartbeat(self._auto_card_task_id, progress=prog)
                    except Exception:
                        self._auto_card_task_id = None
                        self._auto_card_label = None
                        self._auto_card_source = None
                        self._reset_auto_card_peaks_locked()
                return

            if self._auto_card_task_id is not None:
                cards_released = (cur_refcnt is None or cur_refcnt == 0 or cur_stack in KNOWN_INFERENCE_STACKS)
                if cards_released:
                    done_tid = self._auto_card_task_id
                    done_el = max(0.0, now_mono - self._auto_card_started_mono)
                    done_met = self._auto_card_extra_metrics_locked()
                    self._auto_card_task_id = None
                    self._auto_card_label = None
                    self._auto_card_source = None
                    self._auto_card_started_mono = 0.0
                    self._reset_auto_card_peaks_locked()
                    try:
                        self._external.set_state(done_tid, "done", progress=f"Finished ({done_el:.0f}s)", extra_metrics=done_met)
                    except Exception:
                        pass
                else:
                    el = max(0.0, now_mono - self._auto_card_started_mono)
                    try:
                        self._external.heartbeat(self._auto_card_task_id, progress=f"Releasing cards ({el:.0f}s)")
                    except Exception:
                        self._auto_card_task_id = None
                        self._auto_card_label = None
                        self._auto_card_source = None
                        self._reset_auto_card_peaks_locked()

    def _friend_comfy_pending(self) -> list[dict[str, Any]]:
        """Passively read pending workflows queued inside the optional secondary friend ComfyUI instance."""
        f_url = (self._cfg.friend_comfy_url or "").strip().rstrip("/")
        if not f_url:
            return []
        try:
            q = _http_get_json(f"{f_url}/api/queue", FRIEND_COMFY_QUEUE_TIMEOUT_S)
        except Exception:
            return []
        pend = q.get("queue_pending") if isinstance(q, dict) else None
        if not isinstance(pend, list):
            return []
        out: list[dict[str, Any]] = []
        for it in pend:
            if not isinstance(it, (list, tuple)) or len(it) < 2:
                continue
            wid = str(it[1] or "").strip()
            if not wid:
                continue
            g = it[2] if len(it) >= 3 and isinstance(it[2], dict) else {}
            ex = it[3] if len(it) >= 4 and isinstance(it[3], dict) else {}
            summary, preview = _sched.extract_graph_task_info(g)
            ct = ex.get("create_time")
            created_ms = int(ct) if isinstance(ct, (int, float)) and not isinstance(ct, bool) else None
            out.append(
                {
                    "work_id": wid,
                    "kind": "video",
                    "owner": _sched.DEFAULT_FRIEND,
                    "source": "friend-queue",
                    "model": _sched.classify_graph(g).get("model"),
                    "summary": summary or "friend workflow",
                    "prompt_preview": preview,
                    "batch_id": _sched.extract_graph_batch_id(g),
                    "created_ms": created_ms,
                    "starts_in_s": None,
                    "est_s": None,
                    "position": None,
                    "paused": False,
                }
            )
        return out

    def _watchdog_loop(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(timeout=SCHEDULER_WATCHDOG_POLL_S)
            self._wake.clear()
            if self._stop.is_set():
                break
            try:
                self._observe_ready_file_restart()
            except Exception:
                pass
            try:
                self._observe_unregistered_card_activity()
            except Exception:
                pass
            try:
                with self._hold_lock:
                    ext_active = self._external.has_running_card_holder()
                    if ext_active:
                        hold_pl = {
                            "action": "hold",
                            "hold_s": SCHEDULER_HOLD_LEASE_S,
                            "mode": "all",
                            "reason": "external_ai_task_running",
                            "actor": "system",
                        }
                        try:
                            code, _ = self._comfy_sched_post(hold_pl)
                            if code == HTTP_OK:
                                self._holding = True
                        except Exception:
                            pass
                        img_res = self._image_sched_post(hold_pl)
                        if img_res is not None and img_res[0] == HTTP_OK:
                            self._holding_image = True
                        continue
                    if self._holding_image:
                        img_rel = self._image_sched_post(
                            {"action": "hold", "hold_s": 0.0, "mode": "all", "reason": "clear", "actor": "system"}
                        )
                        if img_rel is not None and img_rel[0] == HTTP_OK:
                            self._holding_image = False
                    want_mode: str | None = None
                    want_reason = ""
                    img = self._image_sched_get()
                    if img is not None:
                        if img.get("has_priority_waiting"):
                            want_mode = "non_priority"
                            want_reason = "priority_images_waiting"
                        elif float(img.get("oldest_waiting_age_s") or 0.0) >= _sched.IMAGE_YIELD_WAIT_S:
                            want_mode = "non_priority"
                            want_reason = "image_yield_aging"
                    if want_mode is not None:
                        code, _ = self._comfy_sched_post({
                            "action": "hold",
                            "hold_s": SCHEDULER_HOLD_LEASE_S,
                            "mode": want_mode,
                            "reason": want_reason,
                            "actor": "system",
                        })
                        if code == HTTP_OK:
                            self._holding = True
                    elif self._holding:
                        code_rel, _ = self._comfy_sched_post({
                            "action": "hold",
                            "hold_s": 0.0,
                            "mode": "non_priority",
                            "reason": "clear",
                            "actor": "system",
                        })
                        if code_rel == HTTP_OK:
                            self._holding = False
            except Exception:
                pass

    def get_unified_queue(self, *, slim: bool = False) -> dict[str, Any]:
        vid = self._comfy_sched_get()
        img = self._image_sched_get()
        ext = self._external.snapshot()
        now_ms = int(time.time() * 1000)

        # Merge batches across video + image queues
        bmap: dict[str, dict[str, Any]] = {}
        for src_b in (vid.get("batches") or ()):
            bid = str(src_b["batch_id"])
            bmap[bid] = dict(src_b)
        if img is not None:
            for src_b in (img.get("batches") or ()):
                bid = str(src_b["batch_id"])
                if bid in bmap:
                    bmap[bid]["images"] = int(bmap[bid].get("images", 0)) + int(src_b.get("images", 0))
                    bmap[bid]["running"] = int(bmap[bid].get("running", 0)) + int(src_b.get("running", 0))
                    bmap[bid]["waiting"] = int(bmap[bid].get("waiting", 0)) + int(src_b.get("waiting", 0))
                else:
                    bmap[bid] = dict(src_b)

        # Merge recent press/activity events newest-first (skipped when slim=True for low-bandwidth badge polls)
        merged_ev: list[dict[str, Any]] = []
        if not slim:
            seen_keys: set[tuple[Any, ...]] = set()
            for src_list in (
                self._telemetry.recent(limit=_sched.RECENT_EVENTS_LIMIT, event_types=_sched.PRESS_EVENT_TYPES, now_ms=now_ms),
                vid.get("recent_events") or (),
                (img.get("recent_events") or ()) if img is not None else (),
            ):
                for ev in src_list:
                    if not isinstance(ev, dict):
                        continue
                    ev_type = str(ev.get("type", ""))
                    tgt = ev.get("target") if isinstance(ev.get("target"), dict) else {}
                    oid = tgt.get("order_id")
                    if isinstance(oid, str) and oid and ev_type in ("priority_push", "priority_clear"):
                        k: tuple[Any, ...] = ("oid", ev_type, oid)
                    else:
                        k = (int(ev.get("ts_ms", 0)), ev_type, str(ev.get("actor", "")), str(ev.get("detail", "")))
                    if k not in seen_keys:
                        seen_keys.add(k)
                        merged_ev.append(ev)
            merged_ev.sort(key=lambda e: int(e.get("ts_ms", 0)), reverse=True)

        # Merge priority_stack across video + image schedulers by order_id so image-only priorities stay visible
        merged_pstack: list[dict[str, Any]] = []
        seen_poids: set[str] = set()
        for p_item in list(vid.get("priority_stack") or ()) + list((img.get("priority_stack") or ()) if img is not None else ()):
            if not isinstance(p_item, dict):
                continue
            poid = str(p_item.get("order_id") or "")
            if poid and poid in seen_poids:
                continue
            if poid:
                seen_poids.add(poid)
            merged_pstack.append(p_item)

        v_tel = vid.get("telemetry") if isinstance(vid.get("telemetry"), dict) else None
        i_tel = img.get("telemetry") if isinstance(img, dict) and isinstance(img.get("telemetry"), dict) else None
        tel = _sched.merge_telemetry_summaries(self._telemetry.summary(now_ms=now_ms), v_tel, i_tel)
        tel["comfy_gate_active"] = bool(vid.get("gate_active", False))
        tel["image_scheduler_ok"] = img is not None
        tel["video_dispatched"] = (v_tel or {}).get("dispatched_by_kind_tenant", {})
        tel["image_dispatched"] = (i_tel or {}).get("dispatched_by_kind_tenant", {})
        tel["active_holds"] = (1 if vid.get("hold") else 0) + (1 if (img is not None and img.get("hold")) else 0)

        merged_tasks: list[dict[str, Any]] = []
        if not slim:
            arch_tasks = (
                self._telemetry.archive.recent_tasks(limit=_sched.RECENT_TASKS_LIMIT)
                if self._telemetry.archive is not None
                else None
            )
            merged_tasks = self._merge_recent_tasks(
                self._telemetry.recent_tasks(limit=_sched.RECENT_TASKS_LIMIT, now_ms=now_ms),
                vid.get("recent_tasks") if isinstance(vid, dict) else None,
                img.get("recent_tasks") if isinstance(img, dict) else None,
                arch_tasks,
            )

        now_vid = dict(vid["now"]) if isinstance(vid.get("now"), dict) else None
        if now_vid is not None and self._job_store is not None:
            wid = str(now_vid.get("work_id") or "")
            if wid:
                with self._job_store._lock:
                    for jrec in self._job_store._jobs.values():
                        if str(jrec.get("prompt_id") or "") == wid and jrec.get("status") in ("running", "cancelling"):
                            if jrec.get("max_steps"):
                                now_vid["step"] = int(jrec.get("step") or 0)
                                now_vid["max_steps"] = int(jrec.get("max_steps") or 0)
                            if jrec.get("stage"):
                                now_vid["stage"] = str(jrec["stage"])
                            break
        vid_waiting = list(vid.get("waiting") or [])
        vid_wait_total = int(vid.get("waiting_total") if vid.get("waiting_total") is not None else len(vid_waiting))
        if self._job_store is not None:
            active_ext_ids = {str(t.get("task_id") or "") for t in ext if isinstance(t, dict)}
            seen_wait_ids = {str(w.get("work_id") or "") for w in vid_waiting if isinstance(w, dict)}
            for p_ext in self._job_store.pending_external_jobs():
                p_wid = str(p_ext.get("work_id") or "")
                if p_wid and p_wid not in active_ext_ids and p_wid not in seen_wait_ids:
                    seen_wait_ids.add(p_wid)
                    vid_waiting.append(p_ext)
                    vid_wait_total += 1
        friend_pend = self._friend_comfy_pending()
        if friend_pend:
            seen_w = {str(w.get("work_id") or "") for w in vid_waiting if isinstance(w, dict)}
            if isinstance(now_vid, dict) and now_vid.get("work_id"):
                seen_w.add(str(now_vid["work_id"]))
            added = 0
            for fp in friend_pend:
                fwid = str(fp.get("work_id") or "")
                if fwid and fwid not in seen_w:
                    seen_w.add(fwid)
                    vid_waiting.append(fp)
                    added += 1
            vid_wait_total += added
        return {
            "ok": True,
            "now": now_vid,
            "now_image": img.get("now") if img is not None else None,
            "waiting": vid_waiting,
            "waiting_total": vid_wait_total,
            "waiting_images": (img.get("waiting") or []) if img is not None else [],
            "waiting_images_total": int(img.get("waiting_total") if (img is not None and img.get("waiting_total") is not None) else len((img.get("waiting") or []) if img is not None else [])),
            "batches": list(bmap.values()),
            "if_sent_now": vid.get("if_sent_now") or {},
            "priority_stack": merged_pstack,
            "paused_count": int(vid.get("paused_count") or 0) + int((img.get("paused_count") if img is not None else 0) or 0),
            "hold": vid.get("hold") or (img.get("hold") if img is not None else None),
            "external_tasks": ext,
            "recent_events": merged_ev[: _sched.RECENT_EVENTS_LIMIT],
            "recent_tasks": merged_tasks,
            "telemetry": tel,
            "hardware": self.hardware_snapshot(),
        }

    @staticmethod
    def _merge_recent_tasks(*lists: Any) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen: set[tuple[int, str, str]] = set()
        for src in lists:
            if not isinstance(src, list):
                continue
            for item in src:
                if not isinstance(item, dict):
                    continue
                k = (int(item.get("ts_ms") or 0), str(item.get("kind") or ""), str(item.get("work_id") or ""))
                if k in seen:
                    continue
                seen.add(k)
                out.append(dict(item))
        out.sort(key=lambda r: int(r.get("ts_ms") or 0), reverse=True)
        return out[: _sched.RECENT_TASKS_LIMIT]

    def get_telemetry(self, *, since_s: float | None = None, limit: int = TELEMETRY_DEFAULT_LIMIT) -> dict[str, Any]:
        now_ms = int(time.time() * 1000)
        since_ms = None if since_s is None else (now_ms - int(max(0.0, since_s) * 1000))
        cap = max(1, min(TELEMETRY_MAX_LIMIT, int(limit)))
        events = self._telemetry.recent(limit=cap, since_ms=since_ms, now_ms=now_ms)
        try:
            vid = self._comfy_sched_get()
            v_evs = vid.get("recent_events") or []
        except Exception:
            vid = None
            v_evs = []
        try:
            img = self._image_sched_get()
            i_evs = (img.get("recent_events") or []) if isinstance(img, dict) else []
        except Exception:
            img = None
            i_evs = []
        v_tel = vid.get("telemetry") if isinstance(vid, dict) and isinstance(vid.get("telemetry"), dict) else None
        i_tel = img.get("telemetry") if isinstance(img, dict) and isinstance(img.get("telemetry"), dict) else None
        tel = _sched.merge_telemetry_summaries(self._telemetry.summary(now_ms=now_ms), v_tel, i_tel)
        tel["comfy_gate_active"] = bool(vid.get("gate_active", False)) if isinstance(vid, dict) else False
        tel["image_scheduler_ok"] = img is not None
        arch_tasks = (
            self._telemetry.archive.recent_tasks(limit=_sched.RECENT_TASKS_LIMIT, since_ms=since_ms)
            if self._telemetry.archive is not None
            else None
        )
        recent_tasks = self._merge_recent_tasks(
            self._telemetry.recent_tasks(limit=_sched.RECENT_TASKS_LIMIT, since_ms=since_ms, now_ms=now_ms),
            vid.get("recent_tasks") if isinstance(vid, dict) else None,
            img.get("recent_tasks") if isinstance(img, dict) else None,
            arch_tasks,
        )
        return {
            "ok": True,
            "summary": tel,
            "events": events,
            "video_events": v_evs,
            "image_events": i_evs,
            "recent_tasks": recent_tasks,
        }

    def get_insights(self, *, days: int = _sched.DEFAULT_INSIGHTS_DAYS) -> dict[str, Any]:
        arch = self._telemetry.archive
        if arch is None:
            return {
                "ok": True,
                "window_days": max(1, min(_sched.MAX_INSIGHTS_DAYS, int(days))),
                "total_jobs": 0,
                "success_jobs": 0,
                "failed_jobs": 0,
                "cancelled_jobs": 0,
                "success_rate_pct": None,
                "busy_s": 0.0,
                "idle_s": 0.0,
                "switch_s": 0.0,
                "card_hours": 0.0,
                "utilization_pct": None,
                "switch_overhead_pct": 0.0,
                "wait_p50_s": None,
                "wait_p95_s": None,
                "wait_max_s": None,
                "est_median_abs_err_s": None,
                "by_tenant": {},
                "by_model": {},
                "thermal": {"max_temp_c": None, "avg_peak_power_w": None, "jobs_over_86c": 0, "jobs_over_90c": 0, "hottest_card": None},
                "stack_switches": {"count": 0, "total_switch_s": 0.0},
                "daily": [],
                "archive_rows_total": 0,
                "archive_bytes": 0,
            }
        return arch.insights(days=days)

    def apply_turn_action(self, actor: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        action = str(payload.get("action") or "").strip().lower()
        if action == "priority":
            t_tenant = _sched.validate_tag(payload.get("target_tenant"), "target_tenant")
            t_batch = _sched.validate_tag(payload.get("target_batch"), "target_batch")
            if t_tenant is None and t_batch is None:
                t_tenant = actor
            mode = str(payload.get("mode") or "cap").strip().lower()
            cap = payload.get("cap", _sched.DEFAULT_PRIORITY_CAP if mode == "cap" else None)
            ratio = payload.get("ratio", _sched.DEFAULT_RUSH_RATIO if mode == "rush" else None)
            if mode not in _sched.VALID_PRIORITY_MODES:
                raise _sched.BadSchedulerInputError(f"Invalid mode {mode!r}; expected 'cap', 'full', or 'rush'")
            if mode == "cap":
                cap = _sched.parse_int_range(cap, 1, _sched.MAX_PRIORITY_CAP, "cap")
            elif mode == "rush":
                ratio = _sched.parse_int_range(ratio, _sched.MIN_RUSH_RATIO, _sched.MAX_RUSH_RATIO, "ratio")
                if cap is not None:
                    cap = _sched.parse_int_range(cap, 1, _sched.MAX_PRIORITY_CAP, "cap")
            shared_oid = uuid.uuid4().hex[:ORDER_ID_HEX_CHARS]
            fwd: dict[str, Any] = {
                "action": "priority",
                "actor": actor,
                "target_tenant": t_tenant,
                "target_batch": t_batch,
                "mode": mode,
                "ratio": ratio,
                "order_id": shared_oid,
            }
            if cap is not None:
                fwd["cap"] = cap
            v_code, v_obj = self._comfy_sched_post(fwd)
            if v_code not in (HTTP_OK, HTTP_NOT_FOUND):
                return v_code, v_obj
            if v_code == HTTP_NOT_FOUND:
                fb_kw: dict[str, Any] = {
                    "target_tenant": t_tenant,
                    "target_batch": t_batch,
                    "mode": mode,
                    "ratio": ratio,
                    "order_id": shared_oid,
                }
                if cap is not None:
                    fb_kw["cap"] = cap
                self._fallback_sched.push_priority(actor, **fb_kw)
            self._image_sched_post(fwd)
            self._external.on_priority_pushed(actor=actor, reason=f"priority:{t_batch or t_tenant}")
            target_desc = f"batch={t_batch}" if t_batch else f"tenant={t_tenant}"
            mode_lbl = "full" if mode == "full" else (f"rush {ratio}:1" if mode == "rush" else f"cap={cap}")
            self._telemetry.record(
                "priority_push",
                actor=actor,
                target={
                    "order_id": shared_oid,
                    "target_tenant": t_tenant,
                    "target_batch": t_batch,
                    "mode": mode,
                    "cap": cap,
                    "ratio": ratio if mode == "rush" else None,
                },
                detail=f"Priority ({mode_lbl}) for {target_desc}",
            )
            self._wake.set()
            return HTTP_OK, self.get_unified_queue()

        if action == "clear":
            oid = _sched.validate_tag(payload.get("order_id"), "order_id")
            fwd = {"action": "clear", "actor": actor, "order_id": oid}
            v_code, v_obj = self._comfy_sched_post(fwd)
            if v_code not in (HTTP_OK, HTTP_NOT_FOUND):
                return v_code, v_obj
            if v_code == HTTP_NOT_FOUND:
                self._fallback_sched.clear_priority(actor, order_id=oid)
            self._image_sched_post(fwd)
            self._telemetry.record("priority_clear", actor=actor, target={"order_id": oid}, detail="Resumed normal turns")
            q_after = self.get_unified_queue()
            if not q_after.get("priority_stack"):
                if self._external.on_priority_cleared(actor=actor):
                    q_after["external_tasks"] = self._external.snapshot()
            self._wake.set()
            return HTTP_OK, q_after

        if action == "cancel":
            wid = _sched.validate_tag(payload.get("work_id"), "work_id", required=True)
            kind = str(payload.get("kind") or "video").strip().lower()
            if kind not in ("video", "image"):
                raise _sched.BadSchedulerInputError(f"Invalid kind {kind!r}")
            allowed = None if actor == _sched.OPERATOR else actor
            fwd = {"action": "cancel_if_present", "actor": actor, "work_id": wid, "allowed_tenant": allowed}
            if kind == "image":
                res = self._image_sched_post(fwd)
                if res is None:
                    return HTTP_BAD_GATEWAY, {"ok": False, "error": "Image scheduler is not answering"}
                code, obj = res
            else:
                code, obj = self._comfy_sched_post(fwd)
                if code == HTTP_NOT_FOUND:
                    q_fb = _http_get_json(f"{self._cfg.comfy_url.rstrip('/')}/api/queue", SCHEDULER_HTTP_TIMEOUT_S)
                    found_state: str | None = None
                    for bucket, is_running in ((q_fb.get("queue_pending") or (), False), (q_fb.get("queue_running") or (), True)):
                        for it in bucket:
                            if isinstance(it, (list, tuple)) and len(it) >= 2 and str(it[1]) == str(wid):
                                ex = it[COMFY_QUEUE_EXTRA_IDX] if len(it) >= COMFY_QUEUE_EXTRA_MIN_LEN and isinstance(it[COMFY_QUEUE_EXTRA_IDX], dict) else {}
                                item_tenant = str(ex.get(_sched.H3_TENANT_KEY) or _sched.OPERATOR)
                                if allowed is not None and item_tenant != allowed:
                                    raise _sched.SchedulerError("Cannot cancel another user's job")
                                if is_running and not bool(ex.get(_sched.H3_RESUMABLE_KEY, False)):
                                    raise _sched.SchedulerError("Cannot stop a non-resumable render in progress; waiting for it to finish")
                                found_state = "running" if is_running else "pending"
                    if found_state is None:
                        code, obj = HTTP_OK, {"cancel": {"outcome": "already_absent"}}
                    elif found_state == "pending":
                        _http_post_json(
                            f"{self._cfg.comfy_url.rstrip('/')}/api/queue",
                            {"delete": [str(wid)]},
                            SCHEDULER_HTTP_TIMEOUT_S,
                        )
                        code, obj = HTTP_OK, {"cancel": {"outcome": "deleted_pending"}}
                    else:
                        _cancel_comfy_prompt(self._cfg.comfy_url, str(wid))
                        code, obj = HTTP_OK, {"cancel": {"outcome": "interrupted_running"}}
            if code != HTTP_OK:
                return code, obj
            outcome = (obj.get("cancel") or {}).get("outcome", "ok")
            self._telemetry.record("cancel_job", actor=actor, target={"kind": kind, "work_id": wid}, detail=str(outcome))
            out = self.get_unified_queue()
            out["cancel"] = obj.get("cancel")
            return HTTP_OK, out

        if action == "pause_external_task":
            tid = _sched.validate_tag(payload.get("task_id"), "task_id", required=True)
            assert tid is not None
            task_info = self._external.request_pause(tid, actor=actor, reason=f"pause_requested_by:{actor}")
            self._wake.set()
            out = self.get_unified_queue()
            out["task"] = task_info
            return HTTP_OK, out

        if action == "resume_external_task":
            tid = _sched.validate_tag(payload.get("task_id"), "task_id", required=True)
            assert tid is not None
            task_info = self._external.resume_task(tid, actor=actor)
            self._wake.set()
            out = self.get_unified_queue()
            out["task"] = task_info
            return HTTP_OK, out

        raise _sched.BadSchedulerInputError(f"Unknown action {action!r}")

    def metrics_summary(self) -> dict[str, Any]:
        return {
            "comfy_gate_active": bool(self._last_gate_ok),
            "image_scheduler_ok": bool(self._last_image_ok),
            "external_tasks_active": len(self._external.snapshot()),
        }


_BENIGN_SOCKET_ERRORS = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError)
_BENIGN_SOCKET_ERRNOS = frozenset({errno.EPIPE, errno.ECONNRESET, errno.ECONNABORTED})


class _ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def server_close(self) -> None:
        if not getattr(self, "_stores_closed", False):
            self._stores_closed = True
            js = getattr(self, "job_store", None)
            if js is not None and callable(getattr(js, "close", None)):
                try:
                    js.close()
                except Exception:
                    pass
            sc = getattr(self, "scheduler_coord", None)
            if sc is not None and callable(getattr(sc, "close", None)):
                try:
                    sc.close()
                except Exception:
                    pass
        super().server_close()

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, _BENIGN_SOCKET_ERRORS):
            return
        if isinstance(exc, OSError) and getattr(exc, "errno", None) in _BENIGN_SOCKET_ERRNOS:
            return
        super().handle_error(request, client_address)


def create_gateway_server(cfg: GatewayConfig) -> http.server.ThreadingHTTPServer:
    job_store = _AsyncJobStore(cfg)
    stack_manager = _StackSwitchManager(cfg, job_store)
    job_store.set_stack_switching_fn(stack_manager.is_switching)
    sched_coord = _SchedulerCoordinator(cfg, stack_manager=stack_manager, job_store=job_store)
    job_store.set_external_card_holder_fn(sched_coord.external_tasks.has_running_card_holder)
    stack_manager.set_external_card_holder_fn(sched_coord.external_tasks.has_running_card_holder)

    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = HTTP_CONN_TIMEOUT_S

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[h3-video-api] {self.address_string()} - {fmt % args}", flush=True)

        def _caller_uid_and_role(self) -> tuple[int | None, str | None]:
            srv_addr = self.connection.getsockname()[:2] if self.connection is not None else self.server.server_address
            uid = _sched.peer_uid(self.client_address, srv_addr)
            role = _sched.resolve_tenant(uid, my_uid=os.getuid(), tenant_uids=cfg.tenant_uids)
            return uid, role

        def _caller_attribution(self) -> tuple[int | None, str, str]:
            srv_addr = self.connection.getsockname()[:2] if self.connection is not None else self.server.server_address
            uid = _sched.peer_uid(self.client_address, srv_addr)
            tok_ok = verify_owner_token(cfg.owner_token_file, self.headers.get(OWNER_TOKEN_HEADER))
            tenant, source = _sched.resolve_caller_attribution(
                uid=uid,
                my_uid=os.getuid(),
                tenant_uids=cfg.tenant_uids,
                owner_token_valid=tok_ok,
                client_ip=str(self.client_address[0]) if self.client_address else None,
                trusted_ips=cfg.trusted_operator_ips,
                hdr_tenant=self.headers.get(_sched.H3_TENANT_HEADER),
                hdr_source=self.headers.get(_sched.H3_SOURCE_HEADER),
                default_local_source="video-api",
                default_remote_source="lan-client",
            )
            return uid, tenant, source

        def _send_json(self, code: int, obj: dict[str, Any], *, close: bool = False, head_only: bool = False) -> None:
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
                if not head_only:
                    self.wfile.write(raw)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, TimeoutError, socket.timeout, OSError):
                self.close_connection = True

        def _send_mp4(
            self,
            src: Any,
            total_size: int,
            meta: dict[str, Any],
            *,
            job_id: str | None = None,
            head_only: bool = False,
            range_hdr: str | None = None,
        ) -> tuple[bool, bool]:
            try:
                rng = _parse_byte_range_header(range_hdr, total_size)
                if rng == "invalid":
                    try:
                        self.send_response(HTTP_RANGE_NOT_SATISFIABLE)
                        self.send_header("Content-Range", f"bytes */{total_size}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        self.wfile.flush()
                    except OSError:
                        self.close_connection = True
                    return False, False
                if rng is not None:
                    start, end = rng
                    code = HTTP_PARTIAL_CONTENT
                    send_len = end - start + 1
                    is_full_body = False
                else:
                    start, end = 0, max(0, total_size - 1)
                    code = HTTP_OK
                    send_len = total_size
                    is_full_body = not head_only
                fname = f"h3_{job_id}.mp4" if (job_id and SAFE_JOB_ID_RE.match(job_id)) else "h3_video.mp4"
                try:
                    self.send_response(code)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Length", str(send_len))
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                    if rng is not None:
                        self.send_header("Content-Range", f"bytes {start}-{end}/{total_size}")
                    self.send_header("X-H3-Metrics", _compact_metrics_header(meta))
                    self.end_headers()
                    if head_only or send_len == 0:
                        self.wfile.flush()
                        return True, is_full_body
                    if hasattr(src, "read"):
                        if start > 0:
                            src.seek(start)
                        rem = send_len
                        while rem > 0:
                            chunk = src.read(min(VIEW_STREAM_CHUNK_BYTES, rem))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            rem -= len(chunk)
                        if rem != 0:
                            self.close_connection = True
                            return False, False
                    elif isinstance(src, Path):
                        with open(src, "rb") as fh:
                            if start > 0:
                                fh.seek(start)
                            rem = send_len
                            while rem > 0:
                                chunk = fh.read(min(VIEW_STREAM_CHUNK_BYTES, rem))
                                if not chunk:
                                    break
                                self.wfile.write(chunk)
                                rem -= len(chunk)
                        if rem != 0:
                            self.close_connection = True
                            return False, False
                    else:
                        body_slice = src[start : start + send_len]
                        if len(body_slice) != send_len:
                            self.close_connection = True
                            return False, False
                        self.wfile.write(body_slice)
                    self.wfile.flush()
                    return True, is_full_body
                except (BrokenPipeError, ConnectionResetError, TimeoutError, socket.timeout, OSError):
                    self.close_connection = True
                    return False, False
            finally:
                if hasattr(src, "close"):
                    try:
                        src.close()
                    except OSError:
                        pass

        def _send_sse_events(self, jid: str) -> None:
            ver0, st0 = job_store.status_with_version(jid)
            if st0 is None:
                self._send_json(HTTP_NOT_FOUND, {"ok": False, "error": "job not found"})
                return
            client_last_id: int | None = None
            raw_last_id = self.headers.get("Last-Event-ID")
            if raw_last_id is not None:
                try:
                    client_last_id = int(str(raw_last_id).strip())
                except ValueError:
                    client_last_id = None
            self.close_connection = True
            try:
                self.send_response(HTTP_OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                last_ver = ver0
                last_emitted_ver: int | None = None
                cur_ver: int = ver0
                cur_st: dict[str, Any] | None = st0
                if (
                    client_last_id is not None
                    and client_last_id >= ver0
                    and st0.get("status") not in ("done", "failed", "cancelled")
                ):
                    cur_st = None
                while True:
                    if cur_st is not None and last_emitted_ver != cur_ver:
                        ev_bytes = (
                            f"id: {cur_ver}\nevent: status\n"
                            f"data: {json.dumps(cur_st, separators=(',', ':'))}\n\n"
                        ).encode("utf-8")
                        self.wfile.write(ev_bytes)
                        self.wfile.flush()
                        last_emitted_ver = cur_ver
                        if cur_st.get("status") in ("done", "failed", "cancelled"):
                            break
                    next_ver, next_st = job_store.wait_next_event(jid, last_ver, timeout_s=SSE_KEEPALIVE_S)
                    if next_ver < 0:
                        if not job_store.is_shutting_down():
                            del_ev = (
                                "event: deleted\n"
                                f"data: {json.dumps({'ok': False, 'job_id': jid, 'status': 'deleted'}, separators=(',', ':'))}\n\n"
                            ).encode("utf-8")
                            self.wfile.write(del_ev)
                            self.wfile.flush()
                        break
                    last_ver = next_ver
                    if next_st is None:
                        cur_v, cur_check = job_store.status_with_version(jid)
                        if cur_check is None or cur_check.get("status") in ("done", "failed", "cancelled"):
                            if cur_check is None and not job_store.is_shutting_down():
                                del_ev = (
                                    "event: deleted\n"
                                    f"data: {json.dumps({'ok': False, 'job_id': jid, 'status': 'deleted'}, separators=(',', ':'))}\n\n"
                                ).encode("utf-8")
                                self.wfile.write(del_ev)
                                self.wfile.flush()
                            elif cur_check is not None and last_emitted_ver != cur_v:
                                ev_bytes = (
                                    f"id: {cur_v}\nevent: status\n"
                                    f"data: {json.dumps(cur_check, separators=(',', ':'))}\n\n"
                                ).encode("utf-8")
                                self.wfile.write(ev_bytes)
                                self.wfile.flush()
                                last_emitted_ver = cur_v
                            break
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        cur_st = None
                    else:
                        cur_ver = next_ver
                        cur_st = next_st
            except (BrokenPipeError, ConnectionResetError, TimeoutError, socket.timeout, OSError):
                self.close_connection = True

        def _parse_strict_content_length(self, *, allow_zero: bool = False) -> int | None:
            raw_vals = self.headers.get_all("Content-Length") or []
            parsed: set[int] = set()
            for v in raw_vals:
                for tok in str(v).split(","):
                    tok_s = tok.strip()
                    if not SAFE_CONTENT_LENGTH_TOKEN_RE.fullmatch(tok_s):
                        self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": "invalid Content-Length"}, close=True)
                        return None
                    parsed.add(int(tok_s))
            if len(parsed) > 1:
                self._send_json(
                    HTTP_BAD_REQUEST,
                    {"ok": False, "error": "conflicting duplicate Content-Length headers"},
                    close=True,
                )
                return None
            length = next(iter(parsed)) if parsed else 0
            if not allow_zero and length <= 0:
                self._send_json(
                    HTTP_BAD_REQUEST,
                    {"ok": False, "error": f"payload size {length} must be > 0"},
                    close=True,
                )
                return None
            return length

        def _parse_generate_request(self) -> GenerateRequest | None:
            if self.headers.get("Transfer-Encoding"):
                self._send_json(
                    HTTP_BAD_REQUEST,
                    {"ok": False, "error": "chunked Transfer-Encoding is not supported"},
                    close=True,
                )
                return None
            content_len = self._parse_strict_content_length(allow_zero=False)
            if content_len is None:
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
            content_len = self._parse_strict_content_length(allow_zero=False)
            if content_len is None:
                return None
            if content_len > max_bytes:
                self._send_json(
                    HTTP_PAYLOAD_TOO_LARGE,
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

        def _drain_optional_small_body(self, max_bytes: int) -> bool:
            """Reject Transfer-Encoding, validate Content-Length <= max_bytes, and drain cleanly for keep-alive."""
            if self.headers.get("Transfer-Encoding"):
                self._send_json(
                    HTTP_BAD_REQUEST,
                    {"ok": False, "error": "chunked Transfer-Encoding is not supported"},
                    close=True,
                )
                return False
            clen = self._parse_strict_content_length(allow_zero=True)
            if clen is None:
                return False
            if clen > max_bytes:
                self._send_json(
                    HTTP_PAYLOAD_TOO_LARGE,
                    {"ok": False, "error": f"payload size {clen} out of bounds (max {max_bytes})"},
                    close=True,
                )
                return False
            if clen > 0:
                try:
                    raw = self.rfile.read(clen)
                    if len(raw) != clen:
                        self.close_connection = True
                except (TimeoutError, socket.timeout, ConnectionResetError, BrokenPipeError, OSError):
                    self.close_connection = True
            return True

        def _serve_queue(self, *, query: str, head_only: bool) -> None:
            qs = urllib.parse.parse_qs(query)
            slim_raw = (qs.get("slim") or ["0"])[0].strip().lower()
            slim = slim_raw in ("1", "true", "yes")
            try:
                payload = sched_coord.get_unified_queue(slim=slim)
            except Exception as exc:
                self._send_json(
                    HTTP_BAD_GATEWAY,
                    {"ok": False, "error": f"ComfyUI queue unreachable: {exc}"},
                    head_only=head_only,
                )
                return
            raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            etag = f'"{hashlib.blake2b(raw, digest_size=QUEUE_ETAG_BYTES).hexdigest()}"'
            if _etag_matches(self.headers.get("If-None-Match"), etag):
                try:
                    self.send_response(HTTP_NOT_MODIFIED)
                    self.send_header("ETag", etag)
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, TimeoutError, socket.timeout, OSError):
                    self.close_connection = True
                return
            try:
                self.send_response(HTTP_OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                if not head_only:
                    self.wfile.write(raw)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, TimeoutError, socket.timeout, OSError):
                self.close_connection = True

        def _build_metrics_payload(self) -> dict[str, Any]:
            info = get_metrics_info(cfg, job_store, stack_manager)
            info["scheduler"] = sched_coord.metrics_summary()
            return info

        def _send_control_ui(self, *, head_only: bool = False) -> None:
            try:
                import h3_control_ui as _ui
            except ImportError as exc:
                self._send_json(HTTP_SERVICE_UNAVAILABLE, {"ok": False, "error": f"Control Room UI unavailable: {exc}"}, head_only=head_only)
                return
            uid, _role = self._caller_uid_and_role()
            ui_role = "operator" if (uid is not None and uid == os.getuid()) else "friend"
            raw, hdrs = _ui.render_control_room_page(api_base="", role=ui_role)
            try:
                self.send_response(HTTP_OK)
                for hk, hv in hdrs.items():
                    self.send_header(hk, hv)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                if not head_only:
                    self.wfile.write(raw)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, TimeoutError, socket.timeout, OSError):
                self.close_connection = True

        def do_HEAD(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            req_path = parsed.path
            if req_path == "/ui":
                self._send_control_ui(head_only=True)
                return
            if req_path == "/health":
                info = get_health_info(cfg)
                self._send_json(HTTP_OK if info["ok"] else HTTP_BAD_GATEWAY, info, head_only=True)
                return
            if req_path == "/stack":
                self._send_json(HTTP_OK, stack_manager.get_stack_status(), head_only=True)
                return
            if req_path == "/metrics":
                self._send_json(HTTP_OK, self._build_metrics_payload(), head_only=True)
                return
            if req_path == "/queue":
                self._serve_queue(query=parsed.query, head_only=True)
                return
            if req_path == "/scheduler/tasks":
                self._send_json(HTTP_OK, {"ok": True, "tasks": sched_coord.external_tasks.snapshot()}, head_only=True)
                return
            if req_path == "/capabilities":
                self._send_json(HTTP_OK, get_capabilities_info(cfg), head_only=True)
                return
            if req_path in ("/v1/loras", "/loras"):
                self._send_json(HTTP_OK, discover_loras_catalog(cfg), head_only=True)
                return
            if req_path == "/jobs":
                self._send_json(HTTP_OK, {"ok": True, "jobs": job_store.list_jobs()}, head_only=True)
                return
            if req_path.startswith("/jobs/"):
                rest = req_path[len("/jobs/") :]
                if rest.endswith("/result"):
                    jid = rest[: -len("/result")]
                    if not SAFE_JOB_ID_RE.match(jid):
                        self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": "invalid job_id"}, head_only=True)
                        return
                    code, src, total_sz, meta = job_store.peek_result_info(jid)
                    if code != HTTP_OK or src is None:
                        self._send_json(code, meta, head_only=True)
                        return
                    self._send_mp4(src, total_sz, meta, job_id=jid, head_only=True, range_hdr=self.headers.get("Range"))
                    return
                if not SAFE_JOB_ID_RE.match(rest):
                    self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": "invalid job_id"}, head_only=True)
                    return
                st = job_store.status(rest)
                if st is None:
                    self._send_json(HTTP_NOT_FOUND, {"ok": False, "error": "job not found"}, head_only=True)
                    return
                self._send_json(HTTP_OK, st, head_only=True)
                return
            self._send_json(HTTP_NOT_FOUND, {"ok": False, "error": "not found"}, head_only=True)

        def do_DELETE(self) -> None:
            req_path = urllib.parse.urlsplit(self.path).path
            if req_path.startswith("/jobs/"):
                if not self._drain_optional_small_body(CANCEL_DRAIN_MAX_BYTES):
                    return
                jid = req_path[len("/jobs/") :]
                code, obj = job_store.delete_job(jid)
                self._send_json(code, obj, close=bool(self.close_connection))
                return
            self._send_json(HTTP_NOT_FOUND, {"ok": False, "error": "not found"})

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            req_path = parsed.path
            if req_path == "/ui":
                self._send_control_ui(head_only=False)
                return
            if req_path == "/health":
                info = get_health_info(cfg)
                self._send_json(HTTP_OK if info["ok"] else HTTP_BAD_GATEWAY, info)
                return
            if req_path == "/stack":
                self._send_json(HTTP_OK, stack_manager.get_stack_status())
                return
            if req_path == "/metrics":
                self._send_json(HTTP_OK, self._build_metrics_payload())
                return
            if req_path == "/queue":
                self._serve_queue(query=parsed.query, head_only=False)
                return
            if req_path == "/queue/telemetry":
                qs = urllib.parse.parse_qs(parsed.query)
                since_raw = (qs.get("since_s") or [None])[0]
                limit_raw = (qs.get("limit") or [str(TELEMETRY_DEFAULT_LIMIT)])[0]
                try:
                    since_s = _sched._require_finite_float(since_raw, "since_s") if since_raw is not None else None
                    if since_s is not None and since_s < 0.0:
                        raise _sched.BadSchedulerInputError("since_s must be >= 0")
                    limit_n = _sched.parse_int_range(limit_raw, 1, TELEMETRY_MAX_LIMIT, "limit")
                except (_sched.BadSchedulerInputError, ValueError) as exc:
                    self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": str(exc)})
                    return
                self._send_json(HTTP_OK, sched_coord.get_telemetry(since_s=since_s, limit=limit_n))
                return
            if req_path == "/queue/insights":
                qs = urllib.parse.parse_qs(parsed.query)
                days_raw = (qs.get("days") or [str(_sched.DEFAULT_INSIGHTS_DAYS)])[0]
                try:
                    days_n = _sched.parse_int_range(days_raw, 1, _sched.MAX_INSIGHTS_DAYS, "days")
                except (_sched.BadSchedulerInputError, ValueError) as exc:
                    self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": str(exc)})
                    return
                self._send_json(HTTP_OK, sched_coord.get_insights(days=days_n))
                return
            if req_path == "/scheduler/tasks":
                self._send_json(HTTP_OK, {"ok": True, "tasks": sched_coord.external_tasks.snapshot()})
                return
            if req_path == "/capabilities":
                self._send_json(HTTP_OK, get_capabilities_info(cfg))
                return
            if req_path in ("/v1/loras", "/loras"):
                self._send_json(HTTP_OK, discover_loras_catalog(cfg))
                return
            if req_path == "/jobs":
                self._send_json(HTTP_OK, {"ok": True, "jobs": job_store.list_jobs()})
                return
            if req_path.startswith("/jobs/"):
                rest = req_path[len("/jobs/") :]
                if rest.endswith("/events"):
                    jid = rest[: -len("/events")]
                    if not SAFE_JOB_ID_RE.match(jid):
                        self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": "invalid job_id"})
                        return
                    self._send_sse_events(jid)
                    return
                if rest.endswith("/result"):
                    jid = rest[: -len("/result")]
                    if not SAFE_JOB_ID_RE.match(jid):
                        self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": "invalid job_id"})
                        return
                    qs = urllib.parse.parse_qs(parsed.query)
                    consume_vals = qs.get("consume") or []
                    want_consume = any(v.strip().lower() in ("1", "true", "yes") for v in consume_vals)
                    code, src, total_sz, meta = job_store.peek_result_info(jid)
                    if code != HTTP_OK or src is None:
                        self._send_json(code, meta)
                        return
                    sent_ok, is_full_body = self._send_mp4(
                        src,
                        total_sz,
                        meta,
                        job_id=jid,
                        head_only=False,
                        range_hdr=self.headers.get("Range"),
                    )
                    if sent_ok and is_full_body and want_consume:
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
                req_stack = payload.get("stack")
                prev_stack: str | None = None
                if cfg.allow_stack_switch and isinstance(req_stack, str) and req_stack.strip() in VALID_STACKS:
                    prev_stack = stack_manager.get_stack_status().get("active_stack")
                code, resp_obj = stack_manager.request_switch(
                    req_stack,
                    owner_token=owner_tok,
                    caller_prompt_id=payload.get("caller_prompt_id"),
                )
                if code == HTTP_OK and resp_obj.get("switched"):
                    sched_coord._telemetry.record(
                        "stack_switch",
                        actor=_sched.OPERATOR,
                        target={"from_stack": prev_stack, "to_stack": resp_obj.get("active_stack")},
                        detail=f"Switched {prev_stack} -> {resp_obj.get('active_stack')}",
                        metrics={"switch_s": float(resp_obj.get("elapsed_s") or 0.0)},
                    )
                self._send_json(code, resp_obj)
                return
            if req_path == "/queue/turns":
                uid, role = self._caller_uid_and_role()
                if role is None:
                    self._send_json(HTTP_FORBIDDEN, {"ok": False, "error": "unrecognized local caller"}, close=True)
                    return
                payload = self._parse_json_object(SCHEDULER_BODY_MAX_BYTES)
                if payload is None:
                    return
                actor = role
                if uid == os.getuid() and payload.get("as") is not None:
                    try:
                        actor = _sched.validate_tag(payload.get("as"), "as", required=True) or role
                    except _sched.BadSchedulerInputError as exc:
                        self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": str(exc)})
                        return
                try:
                    code, resp_obj = sched_coord.apply_turn_action(actor, payload)
                except (_sched.BadSchedulerInputError, BadRequestError) as exc:
                    self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": str(exc)})
                    return
                except _sched.SchedulerError as exc:
                    self._send_json(HTTP_CONFLICT, {"ok": False, "error": str(exc)})
                    return
                except Exception as exc:
                    self._send_json(HTTP_BAD_GATEWAY, {"ok": False, "error": f"Scheduler unreachable: {exc}"})
                    return
                self._send_json(code, resp_obj)
                return
            if req_path == "/scheduler/tasks/register" or req_path.startswith("/scheduler/tasks/"):
                uid, _role = self._caller_uid_and_role()
                authed = (uid == os.getuid()) or verify_owner_token(cfg.owner_token_file, self.headers.get(OWNER_TOKEN_HEADER))
                if not authed:
                    self._send_json(HTTP_FORBIDDEN, {"ok": False, "error": "forbidden"}, close=True)
                    return
                payload = self._parse_json_object(SCHEDULER_BODY_MAX_BYTES)
                if payload is None:
                    return
                try:
                    if req_path == "/scheduler/tasks/register":
                        raw_tid = payload.get("task_id")
                        if not isinstance(raw_tid, str):
                            raise _sched.BadSchedulerInputError("task_id must be a string")
                        raw_name = payload.get("name", "")
                        if raw_name is None:
                            raw_name = ""
                        elif not isinstance(raw_name, str):
                            raise _sched.BadSchedulerInputError("name must be a string")
                        raw_tenant = payload.get("tenant", _sched.OPERATOR)
                        if raw_tenant is None:
                            raw_tenant = _sched.OPERATOR
                        elif not isinstance(raw_tenant, str):
                            raise _sched.BadSchedulerInputError("tenant must be a string")
                        raw_progress = payload.get("progress", "")
                        if raw_progress is None:
                            raw_progress = ""
                        elif not isinstance(raw_progress, str):
                            raise _sched.BadSchedulerInputError("progress must be a string")
                        raw_resumable = payload.get("resumable", True)
                        resumable_val = True if raw_resumable is None else _parse_bool_flag(raw_resumable, "resumable")
                        task_obj = sched_coord.external_tasks.register(
                            raw_tid,
                            name=raw_name,
                            tenant=raw_tenant or _sched.OPERATOR,
                            resumable=resumable_val,
                            batch_id=payload.get("batch_id"),
                            source=payload.get("source") or self.headers.get(_sched.H3_SOURCE_HEADER),
                            model=payload.get("model"),
                            heartbeat_ttl_s=payload.get("heartbeat_ttl_s", _sched.DEFAULT_TASK_HEARTBEAT_TTL_S),
                            progress=raw_progress,
                        )
                        sched_coord.sync_external_holds()
                        sched_coord._wake.set()
                        self._send_json(HTTP_OK, {"ok": True, "task": task_obj})
                        return
                    rest = req_path[len("/scheduler/tasks/") :]
                    if rest.endswith("/heartbeat"):
                        tid = rest[: -len("/heartbeat")]
                        try:
                            q_snap = sched_coord.get_unified_queue()
                            prio_act = bool(q_snap.get("priority_stack"))
                            now_vid = q_snap.get("now")
                            sv2_pids = job_store.active_seedvr2_caller_prompt_ids()
                            now_is_sv2_owner = (
                                isinstance(now_vid, dict)
                                and bool(sv2_pids)
                                and str(now_vid.get("work_id") or "") in sv2_pids
                            )
                            inf_waiting = [
                                w
                                for w in (q_snap.get("waiting") or [])
                                if not (isinstance(w, dict) and w.get("kind") == "external")
                            ]
                            cards_idle = (
                                (now_vid is None or now_is_sv2_owner)
                                and (q_snap.get("now_image") is None)
                                and not inf_waiting
                                and not (q_snap.get("waiting_images") or [])
                                and not prio_act
                            )
                        except Exception:
                            prio_act, cards_idle = False, False
                        hb = sched_coord.external_tasks.heartbeat(
                            tid,
                            progress=payload.get("progress"),
                            priority_active=prio_act,
                            cards_idle_for_resume=cards_idle,
                        )
                        self._send_json(HTTP_OK, hb)
                        return
                    if rest.endswith("/state"):
                        tid = rest[: -len("/state")]
                        task_obj = sched_coord.external_tasks.set_state(
                            tid,
                            str(payload.get("state") or ""),
                            progress=payload.get("progress"),
                            error=payload.get("error"),
                            stages=payload.get("stages"),
                        )
                        sched_coord.sync_external_holds()
                        sched_coord._wake.set()
                        self._send_json(HTTP_OK, {"ok": True, "task": task_obj})
                        return
                except (_sched.BadSchedulerInputError, BadRequestError) as exc:
                    self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": str(exc)})
                    return
                except _sched.SchedulerError as exc:
                    self._send_json(HTTP_CONFLICT, {"ok": False, "error": str(exc)})
                    return
                self._send_json(HTTP_NOT_FOUND, {"ok": False, "error": "not found"})
                return
            if req_path == "/jobs":
                req = self._parse_generate_request()
                if req is None:
                    return
                idem_key = self.headers.get(IDEMPOTENCY_KEY_HEADER)
                _uid, req_owner, req_source = self._caller_attribution()
                owner_authed = verify_owner_token(cfg.owner_token_file, self.headers.get(OWNER_TOKEN_HEADER))
                try:
                    _jid, st = stack_manager.try_enter_job_submission(
                        lambda: job_store.submit(
                            req,
                            idempotency_key=idem_key,
                            owner=req_owner,
                            source=req_source,
                            owner_authed=owner_authed,
                        )
                    )
                except BadRequestError as exc:
                    self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": str(exc)})
                    return
                except _ServiceShuttingDownError as exc:
                    self._send_json(HTTP_SERVICE_UNAVAILABLE, {"ok": False, "error": str(exc)}, close=True)
                    return
                except (_StackSwitchingConflictError, _IdempotencyConflictError) as exc:
                    self._send_json(HTTP_CONFLICT, {"ok": False, "error": str(exc)})
                    return
                except RuntimeError as exc:
                    self._send_json(HTTP_TOO_MANY_REQUESTS, {"ok": False, "error": str(exc)})
                    return
                self._send_json(HTTP_ACCEPTED, st)
                return
            if req_path.startswith("/jobs/") and req_path.endswith("/cancel"):
                if not self._drain_optional_small_body(CANCEL_DRAIN_MAX_BYTES):
                    return
                jid = req_path[len("/jobs/") : -len("/cancel")]
                if not SAFE_JOB_ID_RE.match(jid):
                    self._send_json(
                        HTTP_BAD_REQUEST,
                        {"ok": False, "error": "invalid job_id"},
                        close=bool(self.close_connection),
                    )
                    return
                st = job_store.cancel(jid)
                if st is None:
                    self._send_json(
                        HTTP_NOT_FOUND,
                        {"ok": False, "error": "job not found"},
                        close=bool(self.close_connection),
                    )
                    return
                self._send_json(HTTP_OK, st, close=bool(self.close_connection))
                return
            if req_path != "/generate":
                self._send_json(HTTP_NOT_FOUND, {"ok": False, "error": "not found"})
                return
            req = self._parse_generate_request()
            if req is None:
                return
            if req.mode == "seedvr2_7b":
                self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": "mode='seedvr2_7b' requires async POST /jobs"})
                return

            try:
                stack_manager.try_enter_sync_generate()
            except _StackSwitchingConflictError as exc:
                self._send_json(HTTP_CONFLICT, {"ok": False, "error": str(exc)})
                return

            sync_id, sync_cancel, sync_on_pid = job_store.register_sync_job()
            eof_stop = threading.Event()
            client_sock = self.connection

            def _watch_client_eof() -> None:
                sel = selectors.DefaultSelector()
                try:
                    sel.register(client_sock, selectors.EVENT_READ)
                except (OSError, ValueError):
                    sel.close()
                    return
                try:
                    while not eof_stop.is_set() and not sync_cancel.is_set():
                        try:
                            events = sel.select(timeout=SYNC_EOF_POLL_S)
                        except (OSError, ValueError):
                            job_store.cancel_sync_job(sync_id)
                            return
                        if events:
                            try:
                                peek = client_sock.recv(1, socket.MSG_PEEK)
                            except BlockingIOError:
                                continue
                            except OSError:
                                job_store.cancel_sync_job(sync_id)
                                return
                            if peek == b"":
                                job_store.cancel_sync_job(sync_id)
                                return
                            # Unexpected pipelined bytes while busy; stop peeking so next HTTP request stays intact
                            return
                finally:
                    sel.close()

            eof_th = threading.Thread(target=_watch_client_eof, name=f"h3-eof-{sync_id[:10]}", daemon=True)
            eof_th.start()
            _uid, sync_owner, sync_source = self._caller_attribution()
            try:
                mp4_bytes, metrics = execute_generate(
                    cfg,
                    req,
                    cancel_event=sync_cancel,
                    on_prompt_id=sync_on_pid,
                    owner=sync_owner,
                    source=sync_source,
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
                eof_stop.set()
                eof_th.join(timeout=SYNC_EOF_POLL_S * 2)
                job_store.unregister_sync_job(sync_id)
                stack_manager.leave_sync_generate()

            self._send_mp4(mp4_bytes, len(mp4_bytes), metrics, job_id=str(metrics.get("job_id") or ""))

    server = _ReusableThreadingHTTPServer((cfg.host, cfg.port), _Handler)
    server.job_store = job_store  # type: ignore[attr-defined]
    server.stack_manager = stack_manager  # type: ignore[attr-defined]
    server.scheduler_coord = sched_coord  # type: ignore[attr-defined]
    orig_close = job_store.close

    def _close_all() -> None:
        sched_coord.close()
        orig_close()

    job_store.close = _close_all  # type: ignore[method-assign]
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
    parser.add_argument("--friend-comfy-url", default=os.environ.get("H3_FRIEND_COMFY_URL", ""))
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
        scheduler_log_path=Path(os.environ.get("H3_SCHEDULER_LOG_PATH", str(DEFAULT_SCHEDULER_LOG_PATH))),
        friend_comfy_url=(args.friend_comfy_url.strip() or None),
        telemetry_retention_s=max(
            60.0,
            float(os.environ.get("H3_SCHEDULER_RETENTION_DAYS", str(_sched.DEFAULT_TELEMETRY_RETENTION_DAYS)))
            * _sched.SECONDS_PER_DAY,
        ),
    )
    reconciled = reconcile_orphan_prompts_on_startup(cfg)
    if reconciled:
        print(f"[h3-video-api] startup cancelled {len(reconciled)} orphaned ComfyUI prompt(s): {reconciled}", flush=True)
    swept = sweep_orphan_api_temps(cfg.comfy_input_dir, comfy_output_dir=cfg.comfy_output_dir, include_spool_dir=True)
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
