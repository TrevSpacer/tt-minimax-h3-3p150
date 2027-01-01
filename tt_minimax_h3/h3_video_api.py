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
import errno
import glob
import hashlib
import http.server
import json
import math
import os
import secrets
import selectors
import signal
import socket
import stat
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Sequence
import urllib.error
import urllib.parse
import urllib.request

_TOOLS_DIR_STR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR_STR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR_STR)
import h3_core_io as _core_io  # noqa: E402
import h3_queue_scheduler as _sched  # noqa: E402
import h3_video_api_client as _vc  # noqa: E402
import h3_video_api_store as _vs  # noqa: E402

_vc._bind_api_module(sys.modules[__name__])
_vs._bind_api_module(sys.modules[__name__])

DEFAULT_QUEUE_WAIT_TIMEOUT_S = _vc.DEFAULT_QUEUE_WAIT_TIMEOUT_S
SCHEDULER_WATCHDOG_POLL_S = _vc.SCHEDULER_WATCHDOG_POLL_S
SCHEDULER_HOLD_LEASE_S = _vc.SCHEDULER_HOLD_LEASE_S
SCHEDULER_HTTP_TIMEOUT_S = _vc.SCHEDULER_HTTP_TIMEOUT_S
SCHEDULER_BODY_MAX_BYTES = _vc.SCHEDULER_BODY_MAX_BYTES
TELEMETRY_DEFAULT_LIMIT = _vc.TELEMETRY_DEFAULT_LIMIT
TELEMETRY_MAX_LIMIT = _vc.TELEMETRY_MAX_LIMIT
DEFAULT_LORA_NONE_LABEL = _vc.DEFAULT_LORA_NONE_LABEL
DEFAULT_LORA_SCALE = _vc.DEFAULT_LORA_SCALE
LORA_SCALE_MIN = _vc.LORA_SCALE_MIN
LORA_SCALE_MAX = _vc.LORA_SCALE_MAX
SAFE_LORA_ID_RE = _vc.SAFE_LORA_ID_RE
DEFAULT_BIND_PORT = _vc.DEFAULT_BIND_PORT
DEFAULT_COMFY_URL = _vc.DEFAULT_COMFY_URL
DEFAULT_COMFY_INPUT_DIR = _vc.DEFAULT_COMFY_INPUT_DIR
DEFAULT_COMFY_OUTPUT_DIR = _vc.DEFAULT_COMFY_OUTPUT_DIR
DEFAULT_READY_FILE = _vc.DEFAULT_READY_FILE
DEFAULT_IMAGE_BACKEND_URL = _vc.DEFAULT_IMAGE_BACKEND_URL
DEFAULT_STACK_SCRIPT = _vc.DEFAULT_STACK_SCRIPT
DEFAULT_STACK_LOCK_FILE = _vc.DEFAULT_STACK_LOCK_FILE
DEFAULT_OWNER_TOKEN_FILE = _vc.DEFAULT_OWNER_TOKEN_FILE
DEFAULT_STACK_SWITCH_COOLDOWN_S = _vc.DEFAULT_STACK_SWITCH_COOLDOWN_S
DEFAULT_STACK_SWITCH_TIMEOUT_S = _vc.DEFAULT_STACK_SWITCH_TIMEOUT_S
STACK_HEALTH_PROBE_TIMEOUT_S = _vc.STACK_HEALTH_PROBE_TIMEOUT_S
STACK_READY_POLL_S = _vc.STACK_READY_POLL_S
MAX_STACK_REQUEST_BYTES = _vc.MAX_STACK_REQUEST_BYTES
MAX_LOCK_FILE_BYTES = _vc.MAX_LOCK_FILE_BYTES
MAX_OWNER_TOKEN_BYTES = _vc.MAX_OWNER_TOKEN_BYTES
MIN_OWNER_TOKEN_CHARS = _vc.MIN_OWNER_TOKEN_CHARS
OWNER_TOKEN_BYTES = _vc.OWNER_TOKEN_BYTES
OWNER_DIR_MODE = _vc.OWNER_DIR_MODE
OWNER_FILE_MODE = _vc.OWNER_FILE_MODE
OWNER_FORBIDDEN_MODE_MASK = _vc.OWNER_FORBIDDEN_MODE_MASK
STACK_SCRIPT_DETAIL_MAX_CHARS = _vc.STACK_SCRIPT_DETAIL_MAX_CHARS
MIN_STACK_SWITCH_TIMEOUT_S = _vc.MIN_STACK_SWITCH_TIMEOUT_S
OWNER_TOKEN_HEADER = _vc.OWNER_TOKEN_HEADER
SAFE_PROMPT_ID_RE = _vc.SAFE_PROMPT_ID_RE
VALID_STACKS = _vc.VALID_STACKS
STACK_SERVICE_TO_STACK = _vc.STACK_SERVICE_TO_STACK
STACK_TO_SERVICE = _vc.STACK_TO_SERVICE
STACK_TO_IMAGE_BACKEND = _vc.STACK_TO_IMAGE_BACKEND
AUTO_CARD_TASK_PREFIX = _vc.AUTO_CARD_TASK_PREFIX
AUTO_CARD_HEARTBEAT_TTL_S = _vc.AUTO_CARD_HEARTBEAT_TTL_S
FRIEND_COMFY_QUEUE_TIMEOUT_S = _vc.FRIEND_COMFY_QUEUE_TIMEOUT_S
KNOWN_INFERENCE_STACKS = _vc.KNOWN_INFERENCE_STACKS
KNOWN_INFERENCE_PROC_NAMES = _vc.KNOWN_INFERENCE_PROC_NAMES
POLL_INTERVAL_S = _vc.POLL_INTERVAL_S
WS_ACTIVE_POLL_INTERVAL_S = _vc.WS_ACTIVE_POLL_INTERVAL_S
HISTORY_POLL_MAX_RETRY_S = _vc.HISTORY_POLL_MAX_RETRY_S
HISTORY_POLL_RETRY_SLEEP_S = _vc.HISTORY_POLL_RETRY_SLEEP_S
QUEUE_LIVENESS_CHECK_INTERVAL_S = _vc.QUEUE_LIVENESS_CHECK_INTERVAL_S
QUEUE_MISSING_FAIL_PROBES = _vc.QUEUE_MISSING_FAIL_PROBES
COMFY_ERROR_MAX_CHARS = _vc.COMFY_ERROR_MAX_CHARS
METRICS_HEADER_MAX_BYTES = _vc.METRICS_HEADER_MAX_BYTES
JOB_REAPER_INTERVAL_S = _vc.JOB_REAPER_INTERVAL_S
JOB_STORE_MAX_RESULT_BYTES = _vc.JOB_STORE_MAX_RESULT_BYTES
WORKER_SHUTDOWN_JOIN_S = _vc.WORKER_SHUTDOWN_JOIN_S
STACK_VERIFY_MIN_GRACE_S = _vc.STACK_VERIFY_MIN_GRACE_S
WS_OPCODE_CONT = _vc.WS_OPCODE_CONT
WS_DRAIN_CHUNK_BYTES = _vc.WS_DRAIN_CHUNK_BYTES
WS_MAX_DISCARD_BYTES = _vc.WS_MAX_DISCARD_BYTES
ACTIVE_JOBS_STATE_MODE = _vc.ACTIVE_JOBS_STATE_MODE
BEST_RANK_SENTINEL_FAILS = _vc.BEST_RANK_SENTINEL_FAILS
SUBPROCESS_KILL_WAIT_S = _vc.SUBPROCESS_KILL_WAIT_S
DEFAULT_JOB_TIMEOUT_S = _vc.DEFAULT_JOB_TIMEOUT_S
HTTP_CLIENT_TIMEOUT_S = _vc.HTTP_CLIENT_TIMEOUT_S
HEALTH_TIMEOUT_S = _vc.HEALTH_TIMEOUT_S
HTTP_CONN_TIMEOUT_S = _vc.HTTP_CONN_TIMEOUT_S
ORPHAN_TEMP_MIN_AGE_S = _vc.ORPHAN_TEMP_MIN_AGE_S
ORPHAN_LOG_PREVIEW_MAX = _vc.ORPHAN_LOG_PREVIEW_MAX
SAFE_ORPHAN_TEMP_RE = _vc.SAFE_ORPHAN_TEMP_RE
DEFAULT_STATS_FILENAME = _vc.DEFAULT_STATS_FILENAME
MAX_REQUEST_BYTES = _vc.MAX_REQUEST_BYTES
MAX_RESPONSE_MP4_BYTES = _vc.MAX_RESPONSE_MP4_BYTES
MAX_PROMPT_CHARS = _vc.MAX_PROMPT_CHARS
MAX_IMAGE_BYTES = _vc.MAX_IMAGE_BYTES
MAX_VIDEO_BYTES = _vc.MAX_VIDEO_BYTES
MAX_AUDIO_BYTES = _vc.MAX_AUDIO_BYTES
MAX_REF_IMAGES = _vc.MAX_REF_IMAGES
MAX_REF_VIDEOS = _vc.MAX_REF_VIDEOS
MAX_REF_AUDIOS = _vc.MAX_REF_AUDIOS
CANVAS_MULTIPLE = _vc.CANVAS_MULTIPLE
MIN_DIM_PX = _vc.MIN_DIM_PX
MAX_DIM_PX = _vc.MAX_DIM_PX
DEFAULT_W = _vc.DEFAULT_W
DEFAULT_H = _vc.DEFAULT_H
FRAME_GRID_BASE = _vc.FRAME_GRID_BASE
FRAME_GRID_STEP = _vc.FRAME_GRID_STEP
MIN_FRAMES = _vc.MIN_FRAMES
MAX_FRAMES = _vc.MAX_FRAMES
DEFAULT_FRAMES = _vc.DEFAULT_FRAMES
DEFAULT_SEED = _vc.DEFAULT_SEED
MAX_SEED = _vc.MAX_SEED
DEFAULT_FPS = _vc.DEFAULT_FPS
MAX_STEPS_OVERRIDE = _vc.MAX_STEPS_OVERRIDE
MAX_CFG_OVERRIDE = _vc.MAX_CFG_OVERRIDE
MIN_CFG_AUDIO_OVERRIDE = _vc.MIN_CFG_AUDIO_OVERRIDE
MIN_ETA_OVERRIDE = _vc.MIN_ETA_OVERRIDE
MAX_ETA_OVERRIDE = _vc.MAX_ETA_OVERRIDE
MAX_SHIFT_VIDEO_OVERRIDE = _vc.MAX_SHIFT_VIDEO_OVERRIDE
MIN_NORMALIZE_LUFS = _vc.MIN_NORMALIZE_LUFS
MAX_NORMALIZE_LUFS = _vc.MAX_NORMALIZE_LUFS
SEEDVR2_LOUDNORM_MAX_LUFS = _vc.SEEDVR2_LOUDNORM_MAX_LUFS
MAX_CUSTOM_AUDIO_PROMPT_CHARS = _vc.MAX_CUSTOM_AUDIO_PROMPT_CHARS
HTTP_PARTIAL_CONTENT = _vc.HTTP_PARTIAL_CONTENT
HTTP_RANGE_NOT_SATISFIABLE = _vc.HTTP_RANGE_NOT_SATISFIABLE
SAFE_IDEMPOTENCY_KEY_RE = _vc.SAFE_IDEMPOTENCY_KEY_RE
IDEMPOTENCY_KEY_HEADER = _vc.IDEMPOTENCY_KEY_HEADER
VIEW_STREAM_CHUNK_BYTES = _vc.VIEW_STREAM_CHUNK_BYTES
RESULT_SPOOL_PREFIX = _vc.RESULT_SPOOL_PREFIX
RESULT_SPOOL_MODE = _vc.RESULT_SPOOL_MODE
SSE_KEEPALIVE_S = _vc.SSE_KEEPALIVE_S
SYNC_EOF_POLL_S = _vc.SYNC_EOF_POLL_S
GATE_POLL_INTERVAL_S = _vc.GATE_POLL_INTERVAL_S
REF_MEDIA_NODE_ID_MIN = _vc.REF_MEDIA_NODE_ID_MIN
DEFAULT_TIER_ESTIMATE_S = _vc.DEFAULT_TIER_ESTIMATE_S
VALID_AUDIO_MODES = _vc.VALID_AUDIO_MODES
DEFAULT_AUDIO_MODE = _vc.DEFAULT_AUDIO_MODE
QUALITY_GATE_MIN_FRAMES = _vc.QUALITY_GATE_MIN_FRAMES
DEFAULT_QUALITY_GATE_RETRIES = _vc.DEFAULT_QUALITY_GATE_RETRIES
MAX_QUALITY_GATE_RETRIES = _vc.MAX_QUALITY_GATE_RETRIES
RETRY_SEED_STRIDE = _vc.RETRY_SEED_STRIDE
SEED_MODULUS = _vc.SEED_MODULUS
METRICS_ROUND_DIGITS = _vc.METRICS_ROUND_DIGITS
TEMP_ROUND_DIGITS = _vc.TEMP_ROUND_DIGITS
MILLICELSIUS_DIV = _vc.MILLICELSIUS_DIV
GATE_METRIC_ROUND_DIGITS = _vc.GATE_METRIC_ROUND_DIGITS
DEFAULT_FAIL_P16_SENTINEL = _vc.DEFAULT_FAIL_P16_SENTINEL
JOB_ID_HEX_CHARS = _vc.JOB_ID_HEX_CHARS
SAFE_JOB_ID_RE = _vc.SAFE_JOB_ID_RE
MAX_STORED_JOBS = _vc.MAX_STORED_JOBS
MAX_ACTIVE_JOBS = _vc.MAX_ACTIVE_JOBS
JOB_TTL_S = _vc.JOB_TTL_S
JOB_RESULT_TTL_S = _vc.JOB_RESULT_TTL_S
WS_MAX_FRAME_BYTES = _vc.WS_MAX_FRAME_BYTES
WS_READ_TIMEOUT_S = _vc.WS_READ_TIMEOUT_S
WS_CONNECT_TIMEOUT_S = _vc.WS_CONNECT_TIMEOUT_S
WS_OPCODE_TEXT = _vc.WS_OPCODE_TEXT
WS_OPCODE_CLOSE = _vc.WS_OPCODE_CLOSE
WS_OPCODE_PING = _vc.WS_OPCODE_PING
WS_OPCODE_PONG = _vc.WS_OPCODE_PONG
WS_FIN_MASK = _vc.WS_FIN_MASK
WS_OP_MASK = _vc.WS_OP_MASK
WS_MASK_BIT = _vc.WS_MASK_BIT
WS_LEN_MASK = _vc.WS_LEN_MASK
WS_LEN_EXT16 = _vc.WS_LEN_EXT16
WS_LEN_EXT64 = _vc.WS_LEN_EXT64
WS_EXT64_BYTES = _vc.WS_EXT64_BYTES
WS_MASK_KEY_BYTES = _vc.WS_MASK_KEY_BYTES
WS_MASK_INDEX_MASK = _vc.WS_MASK_INDEX_MASK
WS_KEY_NONCE_BYTES = _vc.WS_KEY_NONCE_BYTES
WS_HANDSHAKE_MAX_BYTES = _vc.WS_HANDSHAKE_MAX_BYTES
WS_HANDSHAKE_CHUNK_BYTES = _vc.WS_HANDSHAKE_CHUNK_BYTES
WS_PONG_MAX_PAYLOAD = _vc.WS_PONG_MAX_PAYLOAD
WS_DEFAULT_HTTP_PORT = _vc.WS_DEFAULT_HTTP_PORT
WS_DEFAULT_HTTPS_PORT = _vc.WS_DEFAULT_HTTPS_PORT
WS_THREAD_JOIN_TIMEOUT_S = _vc.WS_THREAD_JOIN_TIMEOUT_S
WS_EARLY_EVENT_BUFFER_MAX = _vc.WS_EARLY_EVENT_BUFFER_MAX
WS_RECONNECT_BASE_S = _vc.WS_RECONNECT_BASE_S
WS_RECONNECT_MAX_S = _vc.WS_RECONNECT_MAX_S
WS_RECONNECT_MAX_ATTEMPTS = _vc.WS_RECONNECT_MAX_ATTEMPTS
CANCEL_DRAIN_MAX_BYTES = _vc.CANCEL_DRAIN_MAX_BYTES
WS_MAGIC_GUID = _vc.WS_MAGIC_GUID
HTTP_ACCEPTED = _vc.HTTP_ACCEPTED
HTTP_CONFLICT = _vc.HTTP_CONFLICT
HTTP_GONE = _vc.HTTP_GONE
HTTP_TOO_MANY_REQUESTS = _vc.HTTP_TOO_MANY_REQUESTS
COMFY_NODE_STAGES = _vc.COMFY_NODE_STAGES
GATE_SUBPROC_TIMEOUT_S = _vc.GATE_SUBPROC_TIMEOUT_S
GATE_OUTPUT_PREVIEW_CHARS = _vc.GATE_OUTPUT_PREVIEW_CHARS
DEFAULT_GATE_PYTHON_CANDIDATES = _vc.DEFAULT_GATE_PYTHON_CANDIDATES
VALID_MODES = _vc.VALID_MODES
SEEDVR2_MAX_W = _vc.SEEDVR2_MAX_W
SEEDVR2_MAX_H = _vc.SEEDVR2_MAX_H
SEEDVR2_MAX_SIDE = _vc.SEEDVR2_MAX_SIDE
SEEDVR2_MAX_AREA = _vc.SEEDVR2_MAX_AREA
SEEDVR2_DEFAULT_W = _vc.SEEDVR2_DEFAULT_W
SEEDVR2_DEFAULT_H = _vc.SEEDVR2_DEFAULT_H
SEEDVR2_VALID_FUSIONS = _vc.SEEDVR2_VALID_FUSIONS
SEEDVR2_DEFAULT_FUSION = _vc.SEEDVR2_DEFAULT_FUSION
SEEDVR2_BIT_DEPTH_8 = _vc.SEEDVR2_BIT_DEPTH_8
SEEDVR2_BIT_DEPTH_10 = _vc.SEEDVR2_BIT_DEPTH_10
SEEDVR2_VALID_BIT_DEPTHS = _vc.SEEDVR2_VALID_BIT_DEPTHS
SEEDVR2_DEFAULT_BIT_DEPTH = _vc.SEEDVR2_DEFAULT_BIT_DEPTH
SEEDVR2_DEFAULT_SEED = _vc.SEEDVR2_DEFAULT_SEED
SEEDVR2_MAX_GRAIN_SIGMA = _vc.SEEDVR2_MAX_GRAIN_SIGMA
VUSDU_MAX_W = _vc.VUSDU_MAX_W
VUSDU_MAX_H = _vc.VUSDU_MAX_H
VUSDU_MAX_SIDE = _vc.VUSDU_MAX_SIDE
VUSDU_MAX_AREA = _vc.VUSDU_MAX_AREA
VUSDU_DEFAULT_W = _vc.VUSDU_DEFAULT_W
VUSDU_DEFAULT_H = _vc.VUSDU_DEFAULT_H
VUSDU_DEFAULT_TILE_W = _vc.VUSDU_DEFAULT_TILE_W
VUSDU_DEFAULT_TILE_H = _vc.VUSDU_DEFAULT_TILE_H
VUSDU_DEFAULT_TILE_PADDING = _vc.VUSDU_DEFAULT_TILE_PADDING
VUSDU_MIN_TILE_PADDING = _vc.VUSDU_MIN_TILE_PADDING
VUSDU_MAX_TILE_PADDING = _vc.VUSDU_MAX_TILE_PADDING
VUSDU_DEFAULT_DENOISE = _vc.VUSDU_DEFAULT_DENOISE
VUSDU_MIN_DENOISE = _vc.VUSDU_MIN_DENOISE
VUSDU_MAX_DENOISE = _vc.VUSDU_MAX_DENOISE
VUSDU_DEFAULT_STEPS = _vc.VUSDU_DEFAULT_STEPS
VUSDU_MIN_STEPS = _vc.VUSDU_MIN_STEPS
VUSDU_MAX_STEPS = _vc.VUSDU_MAX_STEPS
VUSDU_DEFAULT_CFG_VIDEO = _vc.VUSDU_DEFAULT_CFG_VIDEO
VUSDU_MIN_CFG_VIDEO = _vc.VUSDU_MIN_CFG_VIDEO
VUSDU_MAX_CFG_VIDEO = _vc.VUSDU_MAX_CFG_VIDEO
VUSDU_DEFAULT_SHIFT_VIDEO = _vc.VUSDU_DEFAULT_SHIFT_VIDEO
VUSDU_MIN_SHIFT_VIDEO = _vc.VUSDU_MIN_SHIFT_VIDEO
VUSDU_MAX_SHIFT_VIDEO = _vc.VUSDU_MAX_SHIFT_VIDEO
UPSCALE_PRESET_TABLE = _vc.UPSCALE_PRESET_TABLE
UPSCALE_PRESET_KEY_TO_LABEL = _vc.UPSCALE_PRESET_KEY_TO_LABEL
UPSCALE_PRESET_LABEL_TO_KEY = _vc.UPSCALE_PRESET_LABEL_TO_KEY
UPSCALE_PRESET_FIXED_DIMS = _vc.UPSCALE_PRESET_FIXED_DIMS
VALID_PROFILES = _vc.VALID_PROFILES
VALID_TIERS = _vc.VALID_TIERS
VALID_REF_IMAGE_SIZES = _vc.VALID_REF_IMAGE_SIZES
DEFAULT_PROFILE = _vc.DEFAULT_PROFILE
DEFAULT_TIER = _vc.DEFAULT_TIER
DEFAULT_REF_IMAGE_SIZE = _vc.DEFAULT_REF_IMAGE_SIZE
DEFAULT_NEGATIVE_PROMPT = _vc.DEFAULT_NEGATIVE_PROMPT
FL2VA_FIRST_FRAME_PREFIX = _vc.FL2VA_FIRST_FRAME_PREFIX
FL2VA_LAST_FRAME_PREFIX = _vc.FL2VA_LAST_FRAME_PREFIX
FL2VA_FIRST_LAST_FRAME_PREFIX = _vc.FL2VA_FIRST_LAST_FRAME_PREFIX
DEFAULT_SOUNDSCAPE = _vc.DEFAULT_SOUNDSCAPE
DIALOGUE_SOUNDSCAPE = _vc.DIALOGUE_SOUNDSCAPE
MUSIC_SCORE_DEFAULT = _vc.MUSIC_SCORE_DEFAULT
NEGATION_PREFIX_RE = _vc.NEGATION_PREFIX_RE
SPEECH_CUE_RE = _vc.SPEECH_CUE_RE
MUSIC_CUE_RE = _vc.MUSIC_CUE_RE
STRUCTURED_PROMPT_MARKER = _vc.STRUCTURED_PROMPT_MARKER
MODE_KEY_TO_LABEL = _vc.MODE_KEY_TO_LABEL
PROFILE_KEY_TO_LABEL = _vc.PROFILE_KEY_TO_LABEL
TIER_KEY_TO_LABEL = _vc.TIER_KEY_TO_LABEL
CUSTOM_CANVAS_LABEL = _vc.CUSTOM_CANVAS_LABEL
CUSTOM_DURATION_LABEL = _vc.CUSTOM_DURATION_LABEL
TEMP_PREFIX = _vc.TEMP_PREFIX
HTTP_OK = _vc.HTTP_OK
HTTP_NOT_MODIFIED = _vc.HTTP_NOT_MODIFIED
QUEUE_ETAG_BYTES = _vc.QUEUE_ETAG_BYTES
HTTP_BAD_REQUEST = _vc.HTTP_BAD_REQUEST
HTTP_FORBIDDEN = _vc.HTTP_FORBIDDEN
HTTP_PAYLOAD_TOO_LARGE = _vc.HTTP_PAYLOAD_TOO_LARGE
HTTP_UNPROCESSABLE = _vc.HTTP_UNPROCESSABLE
HTTP_LOCKED = _vc.HTTP_LOCKED
HTTP_NOT_FOUND = _vc.HTTP_NOT_FOUND
HTTP_INTERNAL_ERROR = _vc.HTTP_INTERNAL_ERROR
HTTP_BAD_GATEWAY = _vc.HTTP_BAD_GATEWAY
HTTP_SERVICE_UNAVAILABLE = _vc.HTTP_SERVICE_UNAVAILABLE
HTTP_GATEWAY_TIMEOUT = _vc.HTTP_GATEWAY_TIMEOUT
_ServiceShuttingDownError = _vc._ServiceShuttingDownError
BadRequestError = _vc.BadRequestError
QualityGateFailedError = _vc.QualityGateFailedError
GatewayConfig = _vc.GatewayConfig
GenerateRequest = _vc.GenerateRequest
_parse_int_bounded = _vc._parse_int_bounded
_parse_float_bounded = _vc._parse_float_bounded
_snap_dim = _vc._snap_dim
_snap_frames = _vc._snap_frames
_decode_b64_blob = _vc._decode_b64_blob
_check_image_magic = _vc._check_image_magic
_image_ext = _vc._image_ext
MAGIC_MIN_BYTES = _vc.MAGIC_MIN_BYTES
MAGIC_FOURCC_START = _vc.MAGIC_FOURCC_START
MAGIC_FOURCC_END = _vc.MAGIC_FOURCC_END
MP3_SYNC_BYTE0 = _vc.MP3_SYNC_BYTE0
MP3_SYNC_MASK = _vc.MP3_SYNC_MASK
NEGATION_LOOKBACK_CHARS = _vc.NEGATION_LOOKBACK_CHARS
_check_video_magic = _vc._check_video_magic
_video_ext = _vc._video_ext
_check_audio_magic = _vc._check_audio_magic
_audio_ext = _vc._audio_ext
_has_unnegated_cue = _vc._has_unnegated_cue
_parse_bool_flag = _vc._parse_bool_flag
validate_generate_payload = _vc.validate_generate_payload
_parse_opt_sched_tag = _vc._parse_opt_sched_tag
format_h3_positive_prompt = _vc.format_h3_positive_prompt
build_comfy_graph = _vc.build_comfy_graph
_safe_write_staged = _vc._safe_write_staged
_safe_read_under = _vc._safe_read_under
_safe_unlink_under = _vc._safe_unlink_under
_resolve_gate_python = _vc._resolve_gate_python
_cleanup_subprocess = _vc._cleanup_subprocess
_run_gate_script_json = _vc._run_gate_script_json
AUDIO_PROBE_TIMEOUT_S = _vc.AUDIO_PROBE_TIMEOUT_S
_probe_mp4_audio_stream = _vc._probe_mp4_audio_stream
_default_gate_eval_mp4 = _vc._default_gate_eval_mp4
_derive_retry_seed = _vc._derive_retry_seed
_JobCancelledError = _vc._JobCancelledError
_decode_ws_frame_from_bytes = _vc._decode_ws_frame_from_bytes
_ws_read_exact = _vc._ws_read_exact
_ws_drain_exact = _vc._ws_drain_exact
_ws_read_frame_ex = _vc._ws_read_frame_ex
_ws_read_frame = _vc._ws_read_frame
_ComfyWsProgressMonitor = _vc._ComfyWsProgressMonitor
_cancel_comfy_prompt = _vc._cancel_comfy_prompt
_format_comfy_execution_error = _vc._format_comfy_execution_error
_prompt_in_comfy_queue = _vc._prompt_in_comfy_queue
_read_capped_stream = _vc._read_capped_stream
_stage_request_inputs = _vc._stage_request_inputs
_run_comfy_attempt = _vc._run_comfy_attempt
_loopback_scheduler_url = _vc._loopback_scheduler_url
execute_generate = _vc.execute_generate
_StackSwitchManager = _vs._StackSwitchManager
_StackSwitchingConflictError = _vs._StackSwitchingConflictError
_IdempotencyConflictError = _vs._IdempotencyConflictError
_request_idempotency_digest = _vs._request_idempotency_digest
ACTIVE_JOBS_STATE_MAX_BYTES = _vs.ACTIVE_JOBS_STATE_MAX_BYTES
_active_jobs_state_path = _vs._active_jobs_state_path
_persist_active_prompts = _vs._persist_active_prompts
reconcile_orphan_prompts_on_startup = _vs.reconcile_orphan_prompts_on_startup
_spool_mp4_to_disk = _vs._spool_mp4_to_disk
_unlink_spool_path = _vs._unlink_spool_path
_parse_byte_range_header = _vs._parse_byte_range_header
_AsyncJobStore = _vs._AsyncJobStore
COMFY_QUEUE_EXTRA_IDX = _vs.COMFY_QUEUE_EXTRA_IDX
COMFY_QUEUE_EXTRA_MIN_LEN = _vs.COMFY_QUEUE_EXTRA_MIN_LEN
ORDER_ID_HEX_CHARS = _vs.ORDER_ID_HEX_CHARS
_read_local_owner_token = _vs._read_local_owner_token
_http_json_with_headers = _vs._http_json_with_headers
_short_ckpt_label = _vs._short_ckpt_label
_SchedulerCoordinator = _vs._SchedulerCoordinator


DEFAULT_BIND_HOST = _vc.DEFAULT_BIND_HOST
DEFAULT_SCHEDULER_LOG_PATH = Path.home() / ".local" / "state" / "h3-scheduler" / "events.jsonl"
LORA_SCAN_MAX_DEPTH = 3
LORA_MIB_DIV = float(1024 * 1024)
LORA_MIB_ROUND_DIGITS = 1
DEFAULT_LORA_DIRS: tuple[Path, ...] = (Path("$HOME/h3_lora"), Path("./models/loras"))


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
    mtime, parsed = _core_io.read_json_file_safe(
        ready_file,
        max_bytes=MAX_READY_FILE_BYTES,
        nonblock=True,
    )
    return (mtime, parsed) if parsed is not None else (None, {})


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


def _http_get_json(url: str, timeout_s: float) -> dict[str, Any]:
    return _core_io.http_get_json_safe(url, timeout_s=timeout_s)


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
        body = _core_io.read_http_error_body_and_close(exc).decode("utf-8", errors="replace")
        raise RuntimeError(f"ComfyUI HTTP {exc.code} at {url}: {body}") from exc


SAFE_CONTENT_LENGTH_TOKEN_RE = _core_io.SAFE_CONTENT_LENGTH_TOKEN_RE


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
    _core_io.write_bytes_atomic(
        token_path,
        token_val,
        mode=OWNER_FILE_MODE,
        prefix=".owner_token_",
        suffix="",
        fsync=True,
    )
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
            length, err = _core_io.parse_strict_content_length(self.headers, allow_zero=allow_zero)
            if length is None:
                msg = err or "invalid Content-Length"
                if not allow_zero and msg == "invalid Content-Length 0":
                    msg = "payload size 0 must be > 0"
                self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": msg}, close=True)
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
