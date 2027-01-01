#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""ComfyUI WebSocket progress monitor, payload validation, and job execution client for h3_video_api (stdlib only)."""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass, field
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import stat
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
import h3_core_io as _core_io  # noqa: E402
import h3_queue_scheduler as _sched  # noqa: E402

_API_MOD: Any = None


def _bind_api_module(mod: Any) -> None:
    global _API_MOD
    _API_MOD = mod


def _api_attr(name: str, default: Any = None) -> Any:
    mod = _API_MOD if _API_MOD is not None else sys.modules.get("h3_video_api")
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    if default is not None:
        return default
    raise RuntimeError(f"h3_video_api facade attribute {name!r} is not bound")

DEFAULT_BIND_HOST = "127.0.0.1"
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
SAFE_LORA_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/\-]{0,127}$")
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
    lora_dirs: tuple[Path, ...] = field(default_factory=lambda: _api_attr("parse_lora_dirs")(os.environ.get("H3_LORA_DIRS")))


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


def _parse_opt_audio_text(payload: dict[str, Any], key: str) -> str | None:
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


def _validate_generate_core_fields(payload: dict[str, Any]) -> dict[str, Any]:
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
    return {
        "mode": mode,
        "profile": profile,
        "tier": tier,
        "positive_prompt": pos.strip(),
        "negative_prompt": neg.strip(),
        "ref_image_size": ref_img_size,
        "seed": seed,
        "steps_override": steps_ov,
        "cfg_video_override": cfg_ov,
        "cfg_audio_override": cfg_a_ov,
        "audio_mode": audio_mode,
        "normalize_lufs": norm_lufs,
        "eta_override": _parse_float_bounded(payload.get("eta_override"), -1.0, MIN_ETA_OVERRIDE, MAX_ETA_OVERRIDE, "eta_override"),
        "shift_video_override": _parse_float_bounded(
            payload.get("shift_video_override"), 0.0, 0.0, MAX_SHIFT_VIDEO_OVERRIDE, "shift_video_override"
        ),
        "soundscape": _parse_opt_audio_text(payload, "soundscape"),
        "music": _parse_opt_audio_text(payload, "music"),
    }


def _validate_generate_canvas_and_gate(payload: dict[str, Any], mode: str) -> dict[str, Any]:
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
    return {
        "width": width,
        "height": height,
        "resolution_preset": resolution_preset,
        "length": length,
        "quality_gate": quality_gate,
        "max_retries": max_retries,
        "reject_on_gate_fail": False if raw_rej is None else _parse_bool_flag(raw_rej, "reject_on_gate_fail"),
    }


def _decode_media_b64_list(payload: dict[str, Any], key: str, max_count: int, max_bytes: int, kind: str) -> tuple[bytes, ...]:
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


def _validate_generate_media_and_upscale(payload: dict[str, Any], mode: str) -> dict[str, Any]:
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
    ref_images = _decode_media_b64_list(payload, "ref_images_b64", MAX_REF_IMAGES, MAX_IMAGE_BYTES, "image")
    ref_videos = _decode_media_b64_list(payload, "ref_videos_b64", MAX_REF_VIDEOS, MAX_VIDEO_BYTES, "video")
    ref_audios = _decode_media_b64_list(payload, "ref_audios_b64", MAX_REF_AUDIOS, MAX_AUDIO_BYTES, "audio")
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

    has_key_or_ref = first_frame is not None or last_frame is not None or bool(ref_images or ref_videos or ref_audios)
    if mode == "video_usdu":
        if source_video is None:
            raise BadRequestError("video_usdu mode requires source_video_b64")
        if has_key_or_ref:
            raise BadRequestError("video_usdu mode only accepts source_video_b64, not keyframes or ref media")
        if tile_padding >= (min(tile_w, tile_h) // 2):
            raise BadRequestError(f"tile_padding ({tile_padding}) must be < min(tile_w, tile_h)//2 ({min(tile_w, tile_h) // 2})")
    elif mode == "seedvr2_7b":
        if source_video is None:
            raise BadRequestError("seedvr2_7b mode requires source_video_b64")
        if has_key_or_ref:
            raise BadRequestError("seedvr2_7b mode only accepts source_video_b64, not keyframes or ref media")
    elif source_video is not None:
        raise BadRequestError("source_video_b64 is only supported for mode='video_usdu' or mode='seedvr2_7b'")

    if mode == "t2va" and has_key_or_ref:
        raise BadRequestError("t2va mode does not accept first/last frames or reference media; use fl2va or ref2va")
    if mode == "fl2va" and (ref_images or ref_videos or ref_audios):
        raise BadRequestError("fl2va mode does not accept ref_images_b64/ref_videos_b64/ref_audios_b64; use ref2va")
    if mode == "ref2va" and (first_frame is not None or last_frame is not None):
        raise BadRequestError("ref2va mode does not accept first_frame_b64/last_frame_b64; use fl2va or ref_images_b64")
    return {
        "first_frame": first_frame,
        "last_frame": last_frame,
        "ref_images": ref_images,
        "ref_videos": ref_videos,
        "ref_audios": ref_audios,
        "source_video": source_video,
        "tile_w": tile_w,
        "tile_h": tile_h,
        "tile_padding": tile_padding,
        "denoise": usdu_denoise,
        "usdu_steps": usdu_steps,
        "usdu_cfg_video": usdu_cfg_video,
        "usdu_shift_video": usdu_shift_video,
        "seam_fix": seam_fix,
        "seedvr2_fusion": sv2_fusion,
        "seedvr2_bit_depth": sv2_bit_depth,
        "seedvr2_grain_sigma": sv2_grain,
        "caller_prompt_id": caller_pid,
    }


def _validate_generate_lora_fields(payload: dict[str, Any], mode: str) -> tuple[str, float]:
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
    return lora_name_clean, lora_scale_val


def validate_generate_payload(payload: dict[str, Any]) -> GenerateRequest:
    if not isinstance(payload, dict):
        raise BadRequestError("JSON body must be an object")
    core = _validate_generate_core_fields(payload)
    mode = core["mode"]
    canvas = _validate_generate_canvas_and_gate(payload, mode)
    media = _validate_generate_media_and_upscale(payload, mode)
    lora_name_clean, lora_scale_val = _validate_generate_lora_fields(payload, mode)
    return GenerateRequest(
        stack_mode="ref2va" if mode == "ref2va" else "fl2va",
        batch_id=_parse_opt_sched_tag(payload.get("batch_id"), "batch_id"),
        atomic_group=_parse_opt_sched_tag(payload.get("atomic_group"), "atomic_group"),
        lora_name=lora_name_clean,
        lora_scale=lora_scale_val,
        **core,
        **canvas,
        **media,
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
        if not stat.S_ISREG(st.st_mode) or st.st_size > _api_attr("MAX_RESPONSE_MP4_BYTES", MAX_RESPONSE_MP4_BYTES):
            os.close(fd)
            fd = -1
            return None
        if not os.path.samefile(fd, resolved):
            os.close(fd)
            fd = -1
            return None
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            data = fh.read(_api_attr("MAX_RESPONSE_MP4_BYTES", MAX_RESPONSE_MP4_BYTES) + 1)
            return data if len(data) <= _api_attr("MAX_RESPONSE_MP4_BYTES", MAX_RESPONSE_MP4_BYTES) else None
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
        data = _core_io.ffprobe_json(
            mp4_path,
            select_streams="a:0",
            show_entries="stream=sample_rate",
            timeout_s=AUDIO_PROBE_TIMEOUT_S,
        )
        streams = data.get("streams") or []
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
            result = _api_attr("_run_gate_script_json", _run_gate_script_json)("h3_frame_gate.py", mp4_path, cancel_event=cancel_event)

        if cancel_event is not None and cancel_event.is_set():
            raise _JobCancelledError("Cancelled during quality gate evaluation")
        audio_summary: dict[str, Any] | None = None
        audio_error: str | None = None
        run_audio = True
        probed_sr: int | None = None
        if flexible_audio:
            run_audio, probed_sr = _api_attr("_probe_mp4_audio_stream", _probe_mp4_audio_stream)(mp4_path)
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
                        audio_summary = _api_attr("_run_gate_script_json", _run_gate_script_json)(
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
    if plen > _api_attr("WS_MAX_FRAME_BYTES", WS_MAX_FRAME_BYTES):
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
    if plen > _api_attr("WS_MAX_FRAME_BYTES", WS_MAX_FRAME_BYTES):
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
    res = _api_attr("_ws_read_frame_ex", _ws_read_frame_ex)(sock, stop_event, rx_buf)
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
                        frame = _api_attr("_ws_read_frame_ex", _ws_read_frame_ex)(sock, self._stop, rx_buf)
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
                            if len(frag_buf) + len(payload) > _api_attr("WS_MAX_FRAME_BYTES", WS_MAX_FRAME_BYTES):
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
        q = _api_attr("_http_get_json")(f"{base}/api/queue", HEALTH_TIMEOUT_S)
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
            _api_attr("_http_post_json")(f"{base}/api/queue", {"delete": [pid]}, HTTP_CLIENT_TIMEOUT_S)
        except Exception as exc:
            print(f"[h3-video-api] WARN: comfy queue delete failed for {pid} ({exc})", flush=True)
    should_interrupt = in_running if queue_known else bool(interrupt_if_queue_unavailable)
    if should_interrupt:
        try:
            _api_attr("_http_post_json")(f"{base}/api/interrupt", {"prompt_id": pid}, HTTP_CLIENT_TIMEOUT_S)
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


def _clone_request_with_seed(req: GenerateRequest, seed: int) -> GenerateRequest:
    if int(seed) == int(req.seed):
        return req
    return GenerateRequest(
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


def _build_comfy_extra_data(att_req: GenerateRequest, owner: str, source: str | None) -> dict[str, Any]:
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
    return extra_data


def _record_render_elapsed(render_time_out: list[float] | None, render_started_at: float | None, t_submit: float) -> None:
    if render_time_out is not None:
        r0 = render_started_at if render_started_at is not None else t_submit
        render_time_out.append(max(0.0, time.perf_counter() - r0))


def _sleep_poll_retry_or_cancel(
    base: str,
    prompt_id: str,
    sleep_s: float,
    cancel_event: threading.Event | None,
) -> None:
    if cancel_event is not None:
        if cancel_event.wait(timeout=sleep_s):
            _api_attr("_cancel_comfy_prompt", _cancel_comfy_prompt)(base, prompt_id)
            raise _JobCancelledError(f"MiniMax H3 render cancelled (prompt_id={prompt_id})")
    else:
        time.sleep(sleep_s)


def _fetch_final_history_entry(
    base: str,
    prompt_id: str,
    render_time_out: list[float] | None,
    render_started_at: float | None,
    t_submit: float,
) -> dict[str, Any] | None:
    try:
        hist_end = _api_attr("_http_get_json")(f"{base}/api/history/{urllib.parse.quote(prompt_id)}", HEALTH_TIMEOUT_S)
        if prompt_id in hist_end:
            _record_render_elapsed(render_time_out, render_started_at, t_submit)
            return hist_end[prompt_id]
    except Exception:
        pass
    return None


def _handle_comfy_deadline_reached(
    base: str,
    prompt_id: str,
    now_pc: float,
    t_submit: float,
    render_started_at: float | None,
    render_budget_s: float,
    wait_cap_deadline: float,
    eff_deadline: float,
    first_poll_err_t: float | None,
    cancel_event: threading.Event | None,
    render_time_out: list[float] | None,
) -> tuple[str, dict[str, Any] | None, float | None, float, float | None]:
    """Handle rush-safe queue/render deadline check; returns (action='continue'|'proceed'|'break', entry, ...)."""
    if not (render_started_at is None and now_pc < wait_cap_deadline):
        entry = _fetch_final_history_entry(base, prompt_id, render_time_out, render_started_at, t_submit)
        return "break", entry, render_started_at, eff_deadline, first_poll_err_t

    in_pending = False
    in_running = False
    q_check_failed = False
    q_check_4xx = False
    try:
        q_chk = _api_attr("_http_get_json")(f"{base}/api/queue", HEALTH_TIMEOUT_S)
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
            _api_attr("_cancel_comfy_prompt", _cancel_comfy_prompt)(base, prompt_id)
            raise _JobCancelledError(f"MiniMax H3 render cancelled (prompt_id={prompt_id})")
        if q_check_4xx:
            return "break", None, render_started_at, eff_deadline, first_poll_err_t
        now_err = time.monotonic()
        if first_poll_err_t is None:
            first_poll_err_t = now_err
        retry_cap_s = min(HISTORY_POLL_MAX_RETRY_S, max(0.0, render_budget_s))
        rem_retry_s = retry_cap_s - (now_err - first_poll_err_t)
        if rem_retry_s > 0.0:
            _sleep_poll_retry_or_cancel(base, prompt_id, min(HISTORY_POLL_RETRY_SLEEP_S, rem_retry_s), cancel_event)
            return "continue", None, render_started_at, eff_deadline, first_poll_err_t
        return "break", None, render_started_at, eff_deadline, first_poll_err_t

    if in_pending:
        return "proceed", None, render_started_at, min(wait_cap_deadline, now_pc + render_budget_s), first_poll_err_t
    if in_running:
        return "proceed", None, now_pc, now_pc + render_budget_s, first_poll_err_t
    entry = _fetch_final_history_entry(base, prompt_id, render_time_out, render_started_at, t_submit)
    return "break", entry, render_started_at, eff_deadline, first_poll_err_t


def _poll_comfy_prompt_until_done(
    cfg: GatewayConfig,
    base: str,
    prompt_id: str,
    ws_mon: _ComfyWsProgressMonitor | None,
    ws_wakeup: threading.Event,
    ws_interrupted: list[bool],
    ws_started_render: list[bool],
    cancel_event: threading.Event | None,
    deadline: float | None,
    render_budget_override_s: float | None,
    render_time_out: list[float] | None,
) -> dict[str, Any] | None:
    t_submit = time.perf_counter()
    render_budget_s = max(1.0, float(cfg.job_timeout_s if render_budget_override_s is None else render_budget_override_s))
    eff_deadline = deadline if deadline is not None else (t_submit + render_budget_s)
    wait_cap_deadline = t_submit + max(render_budget_s, float(cfg.queue_wait_timeout_s))
    render_started_at: float | None = None
    first_poll_err_t: float | None = None
    last_queue_check_t = time.monotonic()
    missing_queue_probes = 0
    while True:
        now_pc = time.perf_counter()
        if render_started_at is None and ws_started_render[0]:
            render_started_at = now_pc
            eff_deadline = render_started_at + render_budget_s
        if now_pc >= eff_deadline:
            action, entry_end, render_started_at, eff_deadline, first_poll_err_t = _handle_comfy_deadline_reached(
                base, prompt_id, now_pc, t_submit, render_started_at, render_budget_s,
                wait_cap_deadline, eff_deadline, first_poll_err_t, cancel_event, render_time_out,
            )
            if action == "continue":
                continue
            if action == "break":
                return entry_end
        if cancel_event is not None and cancel_event.is_set():
            _api_attr("_cancel_comfy_prompt", _cancel_comfy_prompt)(base, prompt_id)
            raise _JobCancelledError(f"MiniMax H3 render cancelled (prompt_id={prompt_id})")
        if ws_interrupted[0]:
            raise _JobCancelledError(f"MiniMax H3 render interrupted on ComfyUI (prompt_id={prompt_id})")
        try:
            hist = _api_attr("_http_get_json")(f"{base}/api/history/{urllib.parse.quote(prompt_id)}", HTTP_CLIENT_TIMEOUT_S)
            first_poll_err_t = None
        except Exception as poll_exc:
            if isinstance(poll_exc, urllib.error.HTTPError) and HTTP_BAD_REQUEST <= poll_exc.code < HTTP_INTERNAL_ERROR:
                _api_attr("_cancel_comfy_prompt", _cancel_comfy_prompt)(base, prompt_id, interrupt_if_queue_unavailable=True)
                raise RuntimeError(
                    f"ComfyUI /api/history returned HTTP {poll_exc.code} (prompt_id={prompt_id}): {poll_exc}"
                ) from poll_exc
            retry_cap_s = min(HISTORY_POLL_MAX_RETRY_S, max(0.0, render_budget_s))
            now_err = time.monotonic()
            if first_poll_err_t is None:
                first_poll_err_t = now_err
            rem_retry_s = retry_cap_s - (now_err - first_poll_err_t)
            if rem_retry_s <= 0.0:
                _api_attr("_cancel_comfy_prompt", _cancel_comfy_prompt)(base, prompt_id, interrupt_if_queue_unavailable=True)
                raise RuntimeError(
                    f"Lost contact with ComfyUI /api/history for {retry_cap_s:.0f}s (prompt_id={prompt_id}): {poll_exc}"
                ) from poll_exc
            _sleep_poll_retry_or_cancel(base, prompt_id, min(HISTORY_POLL_RETRY_SLEEP_S, rem_retry_s), cancel_event)
            continue
        if prompt_id in hist:
            _record_render_elapsed(render_time_out, render_started_at, t_submit)
            return hist[prompt_id]

        now_m = time.monotonic()
        if (now_m - last_queue_check_t) >= QUEUE_LIVENESS_CHECK_INTERVAL_S:
            last_queue_check_t = now_m
            try:
                q_obj = _api_attr("_http_get_json")(f"{base}/api/queue", HEALTH_TIMEOUT_S)
                if _prompt_in_comfy_queue(q_obj, prompt_id):
                    missing_queue_probes = 0
                    if render_started_at is None and any(
                        isinstance(it, (list, tuple)) and len(it) >= 2 and str(it[1]) == prompt_id
                        for it in (q_obj.get("queue_running") or ())
                    ):
                        render_started_at = time.perf_counter()
                        eff_deadline = render_started_at + render_budget_s
                else:
                    hist2 = _api_attr("_http_get_json")(f"{base}/api/history/{urllib.parse.quote(prompt_id)}", HEALTH_TIMEOUT_S)
                    if prompt_id in hist2:
                        _record_render_elapsed(render_time_out, render_started_at, t_submit)
                        return hist2[prompt_id]
                    missing_queue_probes += 1
                    if missing_queue_probes >= QUEUE_MISSING_FAIL_PROBES:
                        raise RuntimeError(
                            f"ComfyUI lost prompt {prompt_id} (absent from /api/queue and /api/history; comfy.service may have restarted)"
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


def _extract_comfy_output_meta(entry: dict[str, Any], prompt_id: str, cancel_event: threading.Event | None) -> tuple[str, str, str]:
    status = entry.get("status", {})
    if status.get("status_str") != "success":
        msgs = status.get("messages")
        is_interrupted = status.get("status_str") == "interrupted" or (
            isinstance(msgs, list)
            and any(isinstance(item, (list, tuple)) and len(item) >= 1 and item[0] == "execution_interrupted" for item in msgs)
        )
        if is_interrupted or (cancel_event is not None and cancel_event.is_set()):
            raise _JobCancelledError(f"MiniMax H3 render cancelled (prompt_id={prompt_id})")
        raise RuntimeError(f"ComfyUI H3 execution failed: {_format_comfy_execution_error(msgs)}")
    save_out = entry.get("outputs", {}).get("11", {})
    items = save_out.get("images") or save_out.get("videos") or []
    if not items:
        raise RuntimeError(f"SaveVideo produced no output entry: {save_out}")
    meta = items[0]
    return str(meta["filename"]), str(meta.get("subfolder") or ""), str(meta.get("type") or "output")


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
    try:
        if cancel_event is not None and cancel_event.is_set():
            raise _JobCancelledError("Job cancelled before ComfyUI submission")
        att_req = _clone_request_with_seed(req, seed)
        suffix = "" if attempt_idx == 0 else f"_a{attempt_idx}"
        graph = build_comfy_graph(att_req, staged_names, f"video/{TEMP_PREFIX}{job_id}{suffix}", cfg.allow_ckpt_switch)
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
        extra_data = _build_comfy_extra_data(att_req, owner, source)
        queued = _api_attr("_http_post_json")(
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

        entry = _poll_comfy_prompt_until_done(
            cfg, base, prompt_id, ws_mon, ws_wakeup, ws_interrupted, ws_started_render,
            cancel_event, deadline, render_budget_override_s, render_time_out,
        )
        if entry is None:
            _api_attr("_cancel_comfy_prompt", _cancel_comfy_prompt)(base, prompt_id, interrupt_if_queue_unavailable=True)
            eff_t = float(render_budget_override_s) if render_budget_override_s is not None else float(cfg.job_timeout_s)
            raise TimeoutError(
                f"MiniMax H3 render timed out after {eff_t:.0f}s active budget / "
                f"{cfg.queue_wait_timeout_s:.0f}s queue limit (prompt_id={prompt_id})"
            )

        out_filename, out_subfolder, out_type = _extract_comfy_output_meta(entry, prompt_id, cancel_event)
        mp4_bytes = _safe_read_under(cfg.comfy_output_dir, out_subfolder, out_filename) if out_type == "output" else None
        if mp4_bytes is None:
            qs = urllib.parse.urlencode({"filename": out_filename, "subfolder": out_subfolder, "type": out_type})
            try:
                with urllib.request.urlopen(f"{base}/api/view?{qs}", timeout=HTTP_CLIENT_TIMEOUT_S) as r:
                    mp4_bytes = _read_capped_stream(r, _api_attr("MAX_RESPONSE_MP4_BYTES", MAX_RESPONSE_MP4_BYTES))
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
            mp4_bytes = _api_attr("_run_comfy_attempt", _run_comfy_attempt)(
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
            mp4_i = _api_attr("_run_comfy_attempt", _run_comfy_attempt)(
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
