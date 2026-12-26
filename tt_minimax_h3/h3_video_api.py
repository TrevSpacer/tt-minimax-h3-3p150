#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Guarded loopback HTTP gateway for MiniMax H3 v3 (127.0.0.1:8197).

Exposes MiniMax H3 v3 (fl2va, t2va, ref2va) to sandboxed local clients
without exposing h6.sock, Card 2 :8198, or arbitrary ComfyUI graph execution:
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
import http.server
import json
import math
import os
import re
import stat
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request
import uuid

DEFAULT_BIND_HOST = "127.0.0.1"
DEFAULT_BIND_PORT = 8197
DEFAULT_COMFY_URL = os.environ.get("H3_COMFY_URL", "http://127.0.0.1:8188")
DEFAULT_COMFY_INPUT_DIR = os.environ.get("H3_COMFY_INPUT_DIR", "./input")
DEFAULT_COMFY_OUTPUT_DIR = os.environ.get("H3_COMFY_OUTPUT_DIR", "./output")
DEFAULT_READY_FILE = os.environ.get("H3_READY_FILE", "/tmp/tt_minimax_h3_h6.ready")

POLL_INTERVAL_S = 0.03
DEFAULT_JOB_TIMEOUT_S = 900.0
HTTP_CLIENT_TIMEOUT_S = 30.0
HEALTH_TIMEOUT_S = 5.0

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
GATE_METRIC_ROUND_DIGITS = 3
DEFAULT_FAIL_P16_SENTINEL = 999.0
JOB_ID_HEX_CHARS = 12
GATE_SUBPROC_TIMEOUT_S = 120.0
GATE_OUTPUT_PREVIEW_CHARS = 200
DEFAULT_GATE_PYTHON_CANDIDATES = ()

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
HTTP_PAYLOAD_TOO_LARGE = 413
HTTP_UNPROCESSABLE = 422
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
            return json.loads(resp.read().decode("utf-8"))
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
        try:
            import h3_audio_gate as ag

            a_rep, _wf = ag.evaluate_media_file(mp4_path)
            audio_summary = a_rep.to_summary_dict()
        except ImportError:
            audio_script = Path(__file__).resolve().parent / "h3_audio_gate.py"
            if audio_script.is_file():
                try:
                    audio_summary = _run_gate_script_json("h3_audio_gate.py", mp4_path)
                except Exception:
                    audio_summary = None
        except Exception:
            audio_summary = None

        if audio_summary is not None:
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


def _run_comfy_attempt(
    cfg: GatewayConfig,
    req: GenerateRequest,
    staged_names: dict[str, Any],
    job_id: str,
    seed: int,
    attempt_idx: int,
) -> bytes:
    """Dispatch one ComfyUI render attempt, read MP4 bytes safely, and unlink its temp output immediately."""
    out_subfolder = ""
    out_filename = ""
    try:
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
        queued = _http_post_json(f"{base}/prompt", {"prompt": graph}, HTTP_CLIENT_TIMEOUT_S)
        prompt_id = queued.get("prompt_id")
        if not prompt_id:
            raise RuntimeError(f"ComfyUI rejected prompt: {queued}")

        deadline = time.perf_counter() + cfg.job_timeout_s
        entry: dict[str, Any] | None = None
        while time.perf_counter() < deadline:
            hist = _http_get_json(f"{base}/history/{urllib.parse.quote(str(prompt_id))}", HTTP_CLIENT_TIMEOUT_S)
            if prompt_id in hist:
                entry = hist[prompt_id]
                break
            time.sleep(cfg.poll_interval_s)

        if entry is None:
            try:
                _http_post_json(f"{base}/queue", {"delete": [str(prompt_id)]}, HTTP_CLIENT_TIMEOUT_S)
            except Exception:
                pass
            try:
                _http_post_json(f"{base}/interrupt", {}, HTTP_CLIENT_TIMEOUT_S)
            except Exception:
                pass
            raise TimeoutError(f"MiniMax H3 render timed out after {cfg.job_timeout_s:.0f}s (prompt_id={prompt_id})")

        status = entry.get("status", {})
        if status.get("status_str") != "success":
            raise RuntimeError(f"ComfyUI H3 execution failed: {status.get('messages')}")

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
            with urllib.request.urlopen(f"{base}/view?{qs}", timeout=HTTP_CLIENT_TIMEOUT_S) as r:
                mp4_bytes = r.read()
        return mp4_bytes
    finally:
        if out_filename:
            _safe_unlink_under(cfg.comfy_output_dir, out_subfolder, out_filename)


def execute_generate(cfg: GatewayConfig, req: GenerateRequest) -> tuple[bytes, dict[str, Any]]:
    t0 = time.perf_counter()
    job_id = uuid.uuid4().hex[:JOB_ID_HEX_CHARS]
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

        if not req.quality_gate:
            mp4_bytes = _run_comfy_attempt(cfg, req, staged_names, job_id, req.seed, 0)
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
            seed_i = _derive_retry_seed(req.seed, idx)
            mp4_i = _run_comfy_attempt(cfg, req, staged_names, job_id, seed_i, idx)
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
            if p16 < best_p16 or not best_mp4:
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


def get_health_info(cfg: GatewayConfig) -> dict[str, Any]:
    base = cfg.comfy_url.rstrip("/")
    comfy_ok = False
    q_run = 0
    q_pend = 0
    try:
        _http_get_json(f"{base}/system_stats", HEALTH_TIMEOUT_S)
        q = _http_get_json(f"{base}/queue", HEALTH_TIMEOUT_S)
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
        "modes": sorted(VALID_MODES),
        "allow_ckpt_switch": cfg.allow_ckpt_switch,
    }


def create_gateway_server(cfg: GatewayConfig) -> http.server.ThreadingHTTPServer:
    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[h3-video-api] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                info = get_health_info(cfg)
                self._send_json(HTTP_OK if info["ok"] else HTTP_BAD_GATEWAY, info)
                return
            self._send_json(HTTP_NOT_FOUND, {"ok": False, "error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/generate":
                self._send_json(HTTP_NOT_FOUND, {"ok": False, "error": "not found"})
                return
            try:
                content_len = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": "invalid Content-Length"})
                return
            if content_len <= 0 or content_len > MAX_REQUEST_BYTES:
                self._send_json(
                    HTTP_PAYLOAD_TOO_LARGE,
                    {"ok": False, "error": f"payload size {content_len} out of bounds (max {MAX_REQUEST_BYTES})"},
                )
                return
            try:
                raw_body = self.rfile.read(content_len)
                payload = json.loads(raw_body.decode("utf-8"))
                req = validate_generate_payload(payload)
            except BadRequestError as exc:
                self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": str(exc)})
                return
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": f"invalid JSON: {exc}"})
                return

            try:
                mp4_bytes, metrics = execute_generate(cfg, req)
            except QualityGateFailedError as exc:
                self._send_json(HTTP_UNPROCESSABLE, {"ok": False, "error": str(exc), "metrics": exc.metrics})
                return
            except TimeoutError as exc:
                self._send_json(HTTP_GATEWAY_TIMEOUT, {"ok": False, "error": str(exc)})
                return
            except Exception as exc:
                print(f"[h3-video-api] ERROR: {exc}", flush=True)
                self._send_json(HTTP_INTERNAL_ERROR, {"ok": False, "error": str(exc)})
                return

            self.send_response(HTTP_OK)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(len(mp4_bytes)))
            self.send_header("X-H3-Metrics", json.dumps(metrics, separators=(",", ":")))
            self.end_headers()
            self.wfile.write(mp4_bytes)

    server = http.server.ThreadingHTTPServer((cfg.host, cfg.port), _Handler)
    server.daemon_threads = True
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Guarded HTTP gateway for MiniMax H3 v3")
    parser.add_argument("--host", default=os.environ.get("H3_VIDEO_API_HOST", DEFAULT_BIND_HOST))
    parser.add_argument("--port", type=int, default=int(os.environ.get("H3_VIDEO_API_PORT", str(DEFAULT_BIND_PORT))))
    parser.add_argument("--comfy-url", default=os.environ.get("H3_COMFY_URL", DEFAULT_COMFY_URL))
    parser.add_argument("--comfy-input-dir", default=os.environ.get("H3_COMFY_INPUT_DIR", DEFAULT_COMFY_INPUT_DIR))
    parser.add_argument("--comfy-output-dir", default=os.environ.get("H3_COMFY_OUTPUT_DIR", DEFAULT_COMFY_OUTPUT_DIR))
    parser.add_argument("--ready-file", default=os.environ.get("H3_READY_FILE", DEFAULT_READY_FILE))
    parser.add_argument("--timeout-s", type=float, default=DEFAULT_JOB_TIMEOUT_S)
    parser.add_argument("--no-ckpt-switch", action="store_true")
    args = parser.parse_args()

    cfg = GatewayConfig(
        host=args.host,
        port=args.port,
        comfy_url=args.comfy_url,
        comfy_input_dir=Path(args.comfy_input_dir),
        comfy_output_dir=Path(args.comfy_output_dir),
        ready_file=Path(args.ready_file),
        job_timeout_s=args.timeout_s,
        allow_ckpt_switch=not args.no_ckpt_switch,
    )
    srv = create_gateway_server(cfg)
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
        srv.server_close()


if __name__ == "__main__":
    main()
