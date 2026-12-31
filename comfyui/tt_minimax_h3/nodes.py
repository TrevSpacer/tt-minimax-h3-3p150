# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Ergonomic ComfyUI custom nodes for the 4-Card Blackhole P150 K4 MiniMax H3-Family stack.

Provides composable high-level nodes (zero duplication with h3_3card_nodes.py / h6_nodes.py):
  1. TTMiniMaxH3StackLoader
       Replaces 8 boilerplate loader/patch nodes with one clean node: scopes H3_BLOCK_WEIGHTS=skip
       (saving ~36 GiB host RAM under comfy.service --cache-none), caches the lightweight host shell,
       verifies or auto-switches the 4-Card P150 K4 daemon between fl2va and ref2va (0.57 s DMA hot-swap),
       hot-switches the active precision profile (default: bfp8_sparse, plus instant 0 B pristine_hifi4),
       connects TP=4 Qwen3-VL-32B (0 host RAM), and emits /32-legal width/height and 17k+5-legal length
       so positive & negative never drift.
  2. TTMiniMaxH3PromptBuilder
       Formats MiniMax H3's structured multimodal prompt schema (integrated_multimodal_description,
       mid-motion opening lead, optional <Picture 1> anchor prefix, optional Blender anti-clay guard,
       overall_soundscape, non_diegetic_music) plus matched cinema / Blender negative presets.
  3. TTMiniMaxH3CinemaSampler
       Packages locked 24fps sampling tiers (beta57 + ClownSampler_Beta multistep/res_2m eta=0.25
       + TTMiniMaxH3AVGuider APG + RandomNoise) for direct wiring into SamplerCustomAdvanced.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import contextlib
import ipaddress
import json
import math
import os
from pathlib import Path
import socket
import stat
import struct
import subprocess
import base64
import io
import sys
import tempfile
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave

# --- Named Constants & Data-Driven Tables (Rule 2) ---
DEFAULT_H6_SOCK = "/tmp/tt_minimax_h3_h6.sock"
DEFAULT_CARD2_URL = "http://127.0.0.1:8198"
DEFAULT_SWITCH_SCRIPT = "h3-ckpt"
DEFAULT_VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"
DEFAULT_AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
DEFAULT_SHIFT_VIDEO = 8.0
SHIFT_VIDEO_LEGACY_12 = 12.0
DEFAULT_SHIFT_AUDIO = 3.0
MIN_SHIFT = 0.01
MAX_SHIFT = 100.0
SHIFT_STEP = 0.1
DEFAULT_VAE_TILE_SIZE = 256
MIN_TILE_SIZE = 0
MAX_TILE_SIZE = 4096
TILE_STEP = 16
DEFAULT_HTTP_TIMEOUT_S = 180
MIN_HTTP_TIMEOUT_S = 10
MAX_HTTP_TIMEOUT_S = 600
CKPT_SWITCH_TIMEOUT_S = 360

CANVAS_MULTIPLE = 32
MIN_DIM_PX = 256
MAX_DIM_PX = 2560
DEFAULT_CUSTOM_W = 1280
DEFAULT_CUSTOM_H = 704

FRAME_GRID_BASE = 5
FRAME_GRID_STEP = 17
MIN_FRAMES = 5
MAX_FRAMES = 362
DEFAULT_CUSTOM_FRAMES = 141

DEFAULT_SEED = 7919
MAX_SEED = 0xFFFFFFFFFFFFFFFF

DEFAULT_SCHEDULER = "beta57"
DEFAULT_SAMPLER_NAME = "multistep/res_2m"
DEFAULT_ETA = 0.25
DEFAULT_CFG_VIDEO = 1.6
DEFAULT_CFG_AUDIO = 2.5
DEFAULT_APG_ETA = 0.0
DEFAULT_APG_NORM_THRESH = 0.0
MIN_OVERRIDE_DISABLE = 0.0
ETA_OVERRIDE_DISABLE = -1.0
MAX_STEPS = 64
MAX_CFG = 10.0
CFG_STEP = 0.1
ETA_MIN = -1.0
ETA_MAX = 1.0
ETA_STEP = 0.05

MODE_CKPT_FILES: dict[str, str] = {
    "fl2va": "minimax_h3_fl2va_pruned_bf16.safetensors",
    "ref2va": "minimax_h3_ref2va_pruned_bf16.safetensors",
}

MODE_TABLE: tuple[tuple[str, str], ...] = (
    ("fl2va", "fl2va — Image / Text / First+Last to Video (Sub-90s) [Default]"),
    ("ref2va", "ref2va — Multi-Ref (<=9 pics, <=3 vids, <=3 audios) + Blender"),
)
MODE_LABELS = [label for _, label in MODE_TABLE]
MODE_LABEL_TO_KEY = {label: key for key, label in MODE_TABLE}
MODE_VALID_KEYS = frozenset(MODE_CKPT_FILES.keys())
DEFAULT_MODE_LABEL = MODE_LABELS[0]

PROFILE_TABLE: tuple[tuple[str, str], ...] = (
    ("bfp8_sparse", "bfp8_sparse — Sub-90s Cinema Master v3 (1.5m 141f / 2.8m 243f) [Default]"),
    ("bfp8_sparse_hi", "bfp8_sparse_hi — Higher-Density Sparse HiFi2 (K=56)"),
    ("bfp8_fast", "bfp8_fast — 100% Dense HiFi2 (Extreme Fast Action)"),
    ("bfp8_turbo", "bfp8_turbo — Fast Guided Dense LoFi"),
    ("pristine", "pristine — HiFi2 Matmul + BF16 Residuals (Co-Resident Final)"),
    ("pristine_hifi4", "pristine_hifi4 — HiFi4 Matmuls + BF16 Residuals (33.7 dB Co-Resident, 0 B DRAM)"),
    ("pristine_bf16", "pristine_bf16 — Pure BF16 Reference (Gold Master)"),
    ("pristine_bf16_hifi4", "pristine_bf16_hifi4 — Pure BF16 + HiFi4 Matmuls (35.3 dB Gold Master)"),
)
PROFILE_LABELS = [label for _, label in PROFILE_TABLE]
PROFILE_LABEL_TO_KEY = {label: key for key, label in PROFILE_TABLE}
PROFILE_VALID_KEYS = frozenset(key for key, _ in PROFILE_TABLE)
BF16_WEIGHT_PROFILE_KEYS = frozenset({"pristine_bf16", "pristine_bf16_hifi4"})
DEFAULT_PROFILE_LABEL = PROFILE_LABELS[0]

CUSTOM_CANVAS_LABEL = "Custom (use custom_width & custom_height — snapped /32)"
CANVAS_PRESETS: dict[str, tuple[int, int] | None] = {
    "HD Widescreen 16:9 (1280x704) [Default]": (1280, 704),
    "HD Portrait 9:16 (704x1280)": (704, 1280),
    "HD Square 1:1 (960x960)": (960, 960),
    "Native 1080p 16:9 (1920x1088)": (1920, 1088),
    "Native 1080p Portrait 9:16 (1088x1920)": (1088, 1920),
    CUSTOM_CANVAS_LABEL: None,
}
CANVAS_LABELS = list(CANVAS_PRESETS.keys())
DEFAULT_CANVAS_LABEL = CANVAS_LABELS[0]

CUSTOM_DURATION_LABEL = "Custom (use custom_frames — snapped to 17k+5)"
DURATION_PRESETS: dict[str, int | None] = {
    "5.9s Standard Cinema (141 frames, ~90s) [Default]": 141,
    "10.1s Long Cinema (243 frames, ~166s)": 243,
    "3.0s Short Clip (73 frames, ~50s)": 73,
    "1.6s Motion Check (39 frames, ~30s)": 39,
    "0.2s Look-Dev Still (5 frames, ~20s)": 5,
    CUSTOM_DURATION_LABEL: None,
}
DURATION_LABELS = list(DURATION_PRESETS.keys())
DEFAULT_DURATION_LABEL = DURATION_LABELS[0]


@dataclass(frozen=True)
class SamplerTierSpec:
    key: str
    label: str
    steps: int
    eta: float
    guider: str
    cfg_video: float
    cfg_audio: float
    sigma_min: float
    sigma_max: float
    uncond_reuse_stride: int
    shift_video: float = DEFAULT_SHIFT_VIDEO


SAMPLER_TIER_TABLE: tuple[SamplerTierSpec, ...] = (
    SamplerTierSpec(
        key="fast48_pristine",
        label="Fast-48s Pristine (10st res_2m, sh=8.0, APG [0.75,0.96] stride=1) [Default]",
        steps=10,
        eta=0.25,
        guider="apg",
        cfg_video=1.6,
        cfg_audio=DEFAULT_CFG_AUDIO,
        sigma_min=0.75,
        sigma_max=0.96,
        uncond_reuse_stride=1,
        shift_video=DEFAULT_SHIFT_VIDEO,
    ),
    SamplerTierSpec(
        key="smart12_cinema",
        label="Smart-12 Cinema Master (12st res_2m, sh=12.0, APG s>=0.75 stride=1)",
        steps=12,
        eta=0.25,
        guider="apg",
        cfg_video=1.6,
        cfg_audio=DEFAULT_CFG_AUDIO,
        sigma_min=0.75,
        sigma_max=1.0,
        uncond_reuse_stride=1,
        shift_video=SHIFT_VIDEO_LEGACY_12,
    ),
    SamplerTierSpec(
        key="sub90_cinema_v3",
        label="Legacy Draft 10st (10st res_2m, sh=12.0, APG s>=0.98 stride=2)",
        steps=10,
        eta=0.25,
        guider="apg",
        cfg_video=1.6,
        cfg_audio=DEFAULT_CFG_AUDIO,
        sigma_min=0.98,
        sigma_max=1.0,
        uncond_reuse_stride=2,
        shift_video=SHIFT_VIDEO_LEGACY_12,
    ),
    SamplerTierSpec(
        key="sub90_exact_action",
        label="Sub-90s Exact Action (10st res_2m, sh=12.0, APG s>=0.98 stride=1)",
        steps=10,
        eta=0.25,
        guider="apg",
        cfg_video=1.6,
        cfg_audio=DEFAULT_CFG_AUDIO,
        sigma_min=0.98,
        sigma_max=1.0,
        uncond_reuse_stride=1,
        shift_video=SHIFT_VIDEO_LEGACY_12,
    ),
    SamplerTierSpec(
        key="fast_guided_12",
        label="Fast Guided Cinema (12st res_2m, sh=12.0, APG s>=0.82 stride=2)",
        steps=12,
        eta=0.25,
        guider="apg",
        cfg_video=1.6,
        cfg_audio=DEFAULT_CFG_AUDIO,
        sigma_min=0.82,
        sigma_max=1.0,
        uncond_reuse_stride=2,
        shift_video=SHIFT_VIDEO_LEGACY_12,
    ),
    SamplerTierSpec(
        key="cinema_16_extreme",
        label="Cinema Master 16st Extreme Action (16st res_2m, sh=12.0, APG s>=0.82 stride=1)",
        steps=16,
        eta=0.25,
        guider="apg",
        cfg_video=1.6,
        cfg_audio=DEFAULT_CFG_AUDIO,
        sigma_min=0.82,
        sigma_max=1.0,
        uncond_reuse_stride=1,
        shift_video=SHIFT_VIDEO_LEGACY_12,
    ),
    SamplerTierSpec(
        key="fast_daily_unguided",
        label="Fast Daily Unguided (10st res_2m, BasicGuider — No Negative)",
        steps=10,
        eta=0.25,
        guider="basic",
        cfg_video=1.0,
        cfg_audio=1.0,
        sigma_min=1.0,
        sigma_max=1.0,
        uncond_reuse_stride=1,
        shift_video=DEFAULT_SHIFT_VIDEO,
    ),
    SamplerTierSpec(
        key="ref2va_5f_lookdev",
        label="Ref2VA 5f Rapid Look-Dev (10st res_2m, sh=8.0, APG [0.75,0.96] stride=1)",
        steps=10,
        eta=0.25,
        guider="apg",
        cfg_video=1.6,
        cfg_audio=DEFAULT_CFG_AUDIO,
        sigma_min=0.75,
        sigma_max=0.96,
        uncond_reuse_stride=1,
        shift_video=DEFAULT_SHIFT_VIDEO,
    ),
    SamplerTierSpec(
        key="final_16_full",
        label="Final Pristine 16st Full Guidance (16st res_2m, sh=12.0, APG s>=0.00 stride=1)",
        steps=16,
        eta=0.25,
        guider="apg",
        cfg_video=1.6,
        cfg_audio=DEFAULT_CFG_AUDIO,
        sigma_min=0.0,
        sigma_max=1.0,
        uncond_reuse_stride=1,
        shift_video=SHIFT_VIDEO_LEGACY_12,
    ),
)
TIER_LABELS = [spec.label for spec in SAMPLER_TIER_TABLE]
TIER_BY_LABEL = {spec.label: spec for spec in SAMPLER_TIER_TABLE}
TIER_BY_KEY = {spec.key: spec for spec in SAMPLER_TIER_TABLE}
LEGACY_TIER_LABEL_ALIASES: dict[str, str] = {
    "draft": "fast48_pristine",
    "default": "fast48_pristine",
    "option_a": "smart12_cinema",
    "final": "final_16_full",
    "Sub-90s Cinema Master v3 (10st res_2m, APG s>=0.98 stride=2) [Default]": "fast48_pristine",
    "Sub-90s Exact Action (10st res_2m, APG s>=0.98 stride=1)": "sub90_exact_action",
    "Fast Guided Cinema (12st res_2m, APG s>=0.82 stride=2)": "fast_guided_12",
    "Cinema Master 16st Extreme Action (16st res_2m, APG s>=0.82 stride=1)": "cinema_16_extreme",
    "Ref2VA 5f Rapid Look-Dev (10st res_2m, APG s>=0.98 stride=2)": "ref2va_5f_lookdev",
    "Final Pristine 16st Full Guidance (16st res_2m, APG s>=0.00 stride=1)": "final_16_full",
}
DEFAULT_TIER_LABEL = TIER_BY_KEY["fast48_pristine"].label
EXTREME_ACTION_TIER_LABEL = TIER_BY_KEY["cinema_16_extreme"].label
UNGUIDED_TIER_LABEL = TIER_BY_KEY["fast_daily_unguided"].label
FINAL_TIER_LABEL = TIER_BY_KEY["final_16_full"].label

FIRST_FRAME_PREFIX = (
    "For the target video, at 0.00 seconds into the target video, "
    "<Picture 1> (from [Shot 1]) is fully referenced."
)
LAST_FRAME_PREFIX = (
    "For the target video, at the end of the target video, "
    "<Picture 1> (from [Shot 1]) is fully referenced."
)
FIRST_LAST_FRAME_PREFIX = (
    "For the target video, at 0.00 seconds into the target video, "
    "<Picture 1> (from [Shot 1]) is fully referenced, and at the end of the target video, "
    "<Picture 2> (from [Shot 1]) is fully referenced."
)
H6_SOCK_TRANSIENT_WAIT_S = 15.0
H6_SOCK_WAIT_POLL_S = 0.5
SHIFT_DIFF_EPS = 1e-6
GATE_CONCURRENT_WORKERS = 2
REMOTE_MAX_PAYLOAD_BYTES = 128 * 1024 * 1024
EXTRACT_VIDEO_TAIL_SEEK_S = 2.0
AV_TIME_BASE_FALLBACK = 1_000_000
STACK_SWITCH_PROGRESS_STEPS = 2
MID_MOTION_LEAD = "Already in continuous motion at 0.00 seconds,"
BLENDER_ANTI_CLAY_GUARD = (
    "Strictly follow the exact 3D camera orbit, timing, staging, and body choreography of <Video 1>. "
    "Do NOT render grey clay, flat shading, untextured 3D meshes, or viewport wireframe grids from <Video 1> — "
    "re-render every matte surface into photorealistic live-action materials matching <Picture 1>."
)

CINEMA_NEGATIVE_BASE = (
    "blurry, distorted face, extra fingers, morphing limbs, flickering, temporal jitter, "
    "static frozen frame, compression artifacts, text, watermark"
)
BLENDER_CLAY_NEGATIVE = (
    "gray clay render, untextured 3d mesh, viewport wireframe, cgi plastic skin, flat grey shading"
)

DEFAULT_NEGATIVE_LABEL = "Cinema Default (Anti-Artifact + Anti-Freeze)"
BLENDER_NEGATIVE_LABEL = "Blender Ref2VA (Anti-Clay + Cinema Default)"
CUSTOM_NEGATIVE_LABEL = "Custom Only (use extra_negative below)"
NEGATIVE_PRESET_TABLE: dict[str, str] = {
    DEFAULT_NEGATIVE_LABEL: CINEMA_NEGATIVE_BASE,
    BLENDER_NEGATIVE_LABEL: f"{BLENDER_CLAY_NEGATIVE}, {CINEMA_NEGATIVE_BASE}",
    CUSTOM_NEGATIVE_LABEL: "",
}
NEGATIVE_LABELS = list(NEGATIVE_PRESET_TABLE.keys())


def resolve_mode_key(mode: str) -> str:
    if mode in MODE_LABEL_TO_KEY:
        return MODE_LABEL_TO_KEY[mode]
    if mode in MODE_VALID_KEYS:
        return mode
    raise ValueError(f"Unsupported mode {mode!r}; expected one of {sorted(MODE_VALID_KEYS)}")


def resolve_profile_key(profile: str) -> str:
    if profile in PROFILE_LABEL_TO_KEY:
        return PROFILE_LABEL_TO_KEY[profile]
    if profile in PROFILE_VALID_KEYS:
        return profile
    raise ValueError(f"Unsupported profile {profile!r}; expected one of {sorted(PROFILE_VALID_KEYS)}")


def snap_multiple(val: int, mult: int, low: int, high: int) -> int:
    clamped = max(low, min(high, int(val)))
    return max(low, round(clamped / mult) * mult)


def resolve_canvas(canvas: str, custom_width: int, custom_height: int) -> tuple[int, int]:
    if canvas in CANVAS_PRESETS:
        dims = CANVAS_PRESETS[canvas]
        if dims is not None:
            return dims
    return (
        snap_multiple(custom_width, CANVAS_MULTIPLE, MIN_DIM_PX, MAX_DIM_PX),
        snap_multiple(custom_height, CANVAS_MULTIPLE, MIN_DIM_PX, MAX_DIM_PX),
    )


def align_frame_count(n: int) -> int:
    v = max(MIN_FRAMES, min(MAX_FRAMES, int(n)))
    rem = (v - FRAME_GRID_BASE) % FRAME_GRID_STEP
    if rem != 0:
        v += FRAME_GRID_STEP - rem
    return min(MAX_FRAMES, v)


def resolve_duration(duration: str, custom_frames: int) -> int:
    if duration in DURATION_PRESETS:
        frames = DURATION_PRESETS[duration]
        if frames is not None:
            return frames
    return align_frame_count(custom_frames)


def resolve_tier(tier: str) -> SamplerTierSpec:
    if tier in TIER_BY_LABEL:
        return TIER_BY_LABEL[tier]
    if tier in TIER_BY_KEY:
        return TIER_BY_KEY[tier]
    alias_key = LEGACY_TIER_LABEL_ALIASES.get(tier)
    if alias_key is not None:
        return TIER_BY_KEY[alias_key]
    raise ValueError(f"Unsupported sampler tier {tier!r}; expected one of {list(TIER_BY_KEY)}")


def unwrap_node_output(out: Any) -> tuple[Any, ...]:
    """Unwrap both ComfyUI V3 io.NodeOutput (.result) and V1 tuple returns."""
    if hasattr(out, "result"):
        return tuple(out.result)
    if isinstance(out, tuple):
        return out
    return (out,)


def _validate_local_path(raw: str, label: str) -> str:
    clean = raw.strip()
    if not clean or ".." in Path(clean).parts:
        raise ValueError(f"Invalid {label} path: {raw!r}")
    return str(Path(clean).resolve())


def _dp_card_vae_ready(sock_path: str) -> bool:
    """Return True only when h6.ready confirms DP Video VAE decode + encode are active on the Blackhole cards."""
    ready_file = Path(sock_path).with_suffix(".ready")
    if not ready_file.is_file():
        return False
    try:
        info = json.loads(ready_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(info, dict):
        return False
    vae_tag = str(info.get("vae") or "").strip().lower()
    enc_tag = str(info.get("vae_enc") or "").strip().lower()
    return vae_tag.startswith("dp") and enc_tag.startswith("dp")


def _detect_server_mode(stat_info: dict[str, Any], sock_path: str) -> str | None:
    ckpt = str(stat_info.get("ckpt") or "")
    if not ckpt:
        ready_file = Path(sock_path).with_suffix(".ready")
        if ready_file.is_file():
            try:
                ckpt = str(json.loads(ready_file.read_text(encoding="utf-8")).get("ckpt") or "")
            except (OSError, json.JSONDecodeError):
                ckpt = ""
    low = ckpt.lower()
    if "ref2va" in low:
        return "ref2va"
    if "fl2va" in low:
        return "fl2va"
    return None


def _ensure_custom_nodes_importable() -> None:
    here = Path(__file__).resolve().parent
    parent = str(here.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)


@dataclass
class _StackHooks:
    load_unet: Callable[[str], Any]
    load_vae: Callable[[str], Any]
    wrap_dit: Callable[[Any, str], Any]
    switch_profile: Callable[[Any, str, str], Any]
    sigma_shift: Callable[[Any, float, float], Any]
    wrap_vae: Callable[[Any, str, int], Any]
    load_clip: Callable[[str, int], Any]
    server_stat: Callable[[str], dict[str, Any]]
    switch_ckpt: Callable[[str, str], None]
    reset_sock_pool: Callable[[str], None]
    arm_fast_paths: Callable[[], None] = lambda: None
    hot_swap_ckpt: Callable[[str, str], bool] | None = None
    set_lora: Callable[[str, str, float], dict[str, Any]] | None = None


DEFAULT_LORA_NONE_LABEL = "None (Main Model)"
DEFAULT_LORA_SCALE = 1.0
LORA_SCALE_MIN = -4.0
LORA_SCALE_MAX = 4.0
LORA_SCALE_STEP = 0.05
LORA_DISCOVER_TIMEOUT_S = 1.0
LORA_DISCOVER_HDR_STRUCT = "<IQ"
LORA_DISCOVER_HDR_BYTES = 12
LORA_DISCOVER_MAX_HDR = 1024 * 1024
LORA_DISCOVER_MAX_HTTP_BYTES = 1024 * 1024


def _discover_local_lora_choices(sock_path: str = DEFAULT_H6_SOCK) -> list[str]:
    """Fail-open, short-timeout query of resident h6.sock list_loras for ComfyUI COMBO choices."""
    choices = [DEFAULT_LORA_NONE_LABEL]
    if not sock_path or not os.path.exists(sock_path):
        return choices
    try:
        hb = json.dumps({"op": "list_loras"}).encode("utf-8")
        frame = struct.pack(LORA_DISCOVER_HDR_STRUCT, len(hb), 0) + hb
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(LORA_DISCOVER_TIMEOUT_S)
            conn.connect(sock_path)
            conn.sendall(frame)
            raw_prefix = bytearray()
            while len(raw_prefix) < LORA_DISCOVER_HDR_BYTES:
                chunk = conn.recv(LORA_DISCOVER_HDR_BYTES - len(raw_prefix))
                if not chunk:
                    return choices
                raw_prefix.extend(chunk)
            hl, _bl = struct.unpack(LORA_DISCOVER_HDR_STRUCT, bytes(raw_prefix))
            if hl == 0 or hl > LORA_DISCOVER_MAX_HDR:
                return choices
            raw_hdr = bytearray()
            while len(raw_hdr) < hl:
                chunk = conn.recv(hl - len(raw_hdr))
                if not chunk:
                    return choices
                raw_hdr.extend(chunk)
        parsed = json.loads(raw_hdr.decode("utf-8"))
        if isinstance(parsed, dict) and parsed.get("ok"):
            for item in parsed.get("loras") or ():
                lid = str(item.get("id") or "").strip() if isinstance(item, dict) else ""
                if lid and lid not in choices:
                    choices.append(lid)
    except Exception:
        pass
    return choices


def _discover_remote_lora_choices(server_url: str | None = None) -> list[str]:
    """Fail-open, short-timeout GET /v1/loras query for Remote ComfyUI COMBO choices."""
    choices = [DEFAULT_LORA_NONE_LABEL]
    base = str(DEFAULT_REMOTE_API_URL if server_url is None else server_url).strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        return choices
    req = urllib.request.Request(f"{base}/v1/loras", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=LORA_DISCOVER_TIMEOUT_S) as resp:
            raw = resp.read(LORA_DISCOVER_MAX_HTTP_BYTES)
        parsed = json.loads(raw.decode("utf-8"))
        if isinstance(parsed, dict) and parsed.get("ok"):
            for item in parsed.get("loras") or ():
                lid = str(item.get("id") or "").strip() if isinstance(item, dict) else ""
                if lid and lid not in choices:
                    choices.append(lid)
    except urllib.error.HTTPError as exc:
        try:
            exc.close()
        except Exception:
            pass
    except Exception:
        pass
    return choices


def _validate_lora_name_input(lora_name: Any) -> bool | str:
    """Allow freshly trained LoRA IDs not in boot-time COMBO list while rejecting unsafe values."""
    if lora_name is None:
        return True
    if not isinstance(lora_name, str):
        return f"lora_name must be a string, got {type(lora_name).__name__}"
    clean = lora_name.strip()
    if not clean or clean.lower() in ("none", DEFAULT_LORA_NONE_LABEL.lower()):
        return True
    if (
        "\x00" in clean
        or "\\" in clean
        or clean.startswith("/")
        or any(seg in ("", ".", "..") for seg in clean.split("/"))
    ):
        return f"Unsafe lora_name rejected: {lora_name!r}"
    return True


def _normalize_lora_name(raw: Any) -> str:
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise ValueError(f"lora_name must be a string, got {type(raw).__name__}")
    clean = raw.strip()
    if not clean or clean.lower() in ("none", DEFAULT_LORA_NONE_LABEL.lower()):
        return ""
    return clean


def _validate_lora_scale(raw: Any) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"lora_scale must be finite and in [{LORA_SCALE_MIN}, {LORA_SCALE_MAX}], got {raw!r}")
    val = float(raw)
    if not math.isfinite(val) or val < LORA_SCALE_MIN or val > LORA_SCALE_MAX:
        raise ValueError(f"lora_scale must be finite and in [{LORA_SCALE_MIN}, {LORA_SCALE_MAX}], got {raw!r}")
    return val


@dataclass
class _SamplerHooks:
    build_noise: Callable[[int], Any]
    build_sigmas: Callable[[Any, str, int], Any]
    build_sampler: Callable[[float, str, int], Any]
    build_av_guider: Callable[..., Any]
    build_basic_guider: Callable[[Any, Any], Any]
    zero_out_cond: Callable[[Any], Any]
    sigma_shift: Callable[[Any, float, float], Any] | None = None


def _default_stack_hooks() -> _StackHooks:
    _ensure_custom_nodes_importable()
    import nodes as comfy_nodes  # type: ignore
    from comfy_extras import nodes_minimax_h3  # type: ignore
    import h3_3card_nodes  # type: ignore
    import h6_nodes  # type: ignore

    def _load_unet(ckpt_name: str):
        return unwrap_node_output(comfy_nodes.UNETLoader().load_unet(ckpt_name, "default"))[0]

    def _load_vae(vae_name: str):
        return unwrap_node_output(comfy_nodes.VAELoader().load_vae(vae_name))[0]

    def _wrap_dit(model, sock: str):
        return unwrap_node_output(h6_nodes.MiniMaxH3TTCard().run(model, sock))[0]

    def _switch_profile(model, sock: str, profile: str):
        return unwrap_node_output(h3_3card_nodes.TTMiniMaxH3ProfileSwitch().switch(model, sock, profile))[0]

    def _sigma_shift(model, shift_v: float, shift_a: float):
        return unwrap_node_output(
            nodes_minimax_h3.MiniMaxH3SigmaShift.execute(model, shift_v, shift_a)
        )[0]

    def _wrap_vae(vae, sock: str, tile_size: int):
        return unwrap_node_output(h3_3card_nodes.TTMiniMaxH3FastVAE().run(vae, sock, tile_size))[0]

    def _load_clip(url: str, timeout_s: int):
        return unwrap_node_output(h3_3card_nodes.TTMiniMaxH3Qwen3VLCard2().load(url, timeout_s))[0]

    def _server_stat(sock: str) -> dict[str, Any]:
        deadline = time.monotonic() + H6_SOCK_TRANSIENT_WAIT_S
        last_exc: Exception | None = None
        while True:
            try:
                hdr, _ = h3_3card_nodes._call_h6_pickle(sock, "stat")
                return hdr
            except (FileNotFoundError, ConnectionRefusedError, ConnectionResetError, BrokenPipeError, OSError) as exc:
                last_exc = exc
                chk_intr = getattr(h3_3card_nodes, "_check_comfy_interrupted", None)
                if callable(chk_intr):
                    chk_intr()
                if time.monotonic() >= deadline:
                    raise last_exc
                time.sleep(H6_SOCK_WAIT_POLL_S)

    def _hot_swap_ckpt(sock: str, mode: str) -> bool:
        try:
            hdr, _ = h3_3card_nodes._call_h6_pickle(sock, "switch_ckpt", extra_hdr={"target": mode})
            return bool(hdr.get("ok"))
        except Exception as exc:
            print(f"[tt-h3] In-process switch_ckpt RPC unavailable ({exc}); falling back to h3-ckpt", flush=True)
            return False

    def _switch_ckpt(mode: str, profile: str) -> None:
        script = _validate_local_path(DEFAULT_SWITCH_SCRIPT, "h3-ckpt script")
        res = subprocess.run(
            [script, mode, profile, "--force"],
            capture_output=True,
            text=True,
            timeout=CKPT_SWITCH_TIMEOUT_S,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"Auto checkpoint switch ({script} {mode} {profile} --force) failed "
                f"(rc={res.returncode}): {res.stderr.strip() or res.stdout.strip()}"
            )

    def _reset_sock_pool(sock: str) -> None:
        reset_all = getattr(h3_3card_nodes, "reset_all_card_client_state", None)
        if callable(reset_all):
            reset_all(sock)
            return
        if hasattr(h3_3card_nodes, "_H6SockPool"):
            h3_3card_nodes._H6SockPool.drop(sock)
        if hasattr(h6_nodes, "_Card"):
            card = h6_nodes._Card
            if getattr(card, "sock", None) is not None:
                try:
                    card.sock.close()
                except Exception:
                    pass
                card.sock = None
            card.ident = None
            if hasattr(card, "ctx_lru"):
                card.ctx_lru = []

    def _set_lora(sock: str, lora_id: str, scale: float) -> dict[str, Any]:
        return h3_3card_nodes.set_server_lora(sock, lora_id, scale)

    return _StackHooks(
        load_unet=_load_unet,
        load_vae=_load_vae,
        wrap_dit=_wrap_dit,
        switch_profile=_switch_profile,
        sigma_shift=_sigma_shift,
        wrap_vae=_wrap_vae,
        load_clip=_load_clip,
        server_stat=_server_stat,
        switch_ckpt=_switch_ckpt,
        reset_sock_pool=_reset_sock_pool,
        arm_fast_paths=lambda: h3_3card_nodes.arm_all_runtime_fast_paths(),
        hot_swap_ckpt=_hot_swap_ckpt,
        set_lora=_set_lora,
    )


def _default_sampler_hooks() -> _SamplerHooks:
    _ensure_custom_nodes_importable()
    import nodes as comfy_nodes  # type: ignore
    from comfy_extras import nodes_custom_sampler, nodes_minimax_h3  # type: ignore
    import h3_3card_nodes  # type: ignore

    def _build_noise(seed: int):
        return unwrap_node_output(nodes_custom_sampler.RandomNoise.execute(seed))[0]

    def _sigma_shift(model, shift_v: float, shift_a: float):
        return unwrap_node_output(
            nodes_minimax_h3.MiniMaxH3SigmaShift.execute(model, shift_v, shift_a)
        )[0]

    def _build_sigmas(model, scheduler: str, steps: int):
        return unwrap_node_output(nodes_custom_sampler.BasicScheduler.execute(model, scheduler, steps, 1.0))[0]

    def _build_sampler(eta: float, sampler_name: str, seed: int):
        csb = comfy_nodes.NODE_CLASS_MAPPINGS.get("ClownSampler_Beta")
        if csb is None:
            raise RuntimeError(
                "RES4LYF ClownSampler_Beta is not loaded in ComfyUI. "
                "Install RES4LYF in custom_nodes/ — stock res_multistep corrupts MiniMax H3 flow-matching."
            )
        if hasattr(csb, "execute"):
            return unwrap_node_output(csb.execute(eta=eta, sampler_name=sampler_name, seed=seed, bongmath=True))[0]
        fn = getattr(csb(), csb.FUNCTION)
        return unwrap_node_output(fn(eta=eta, sampler_name=sampler_name, seed=seed, bongmath=True))[0]

    def _build_av_guider(
        model, pos, neg, mode, cfg_v, cfg_a, smin, smax, apg_eta, apg_norm, stride, audio_mode: str = "inherit"
    ):
        am_req = str(audio_mode or "inherit").strip().lower()
        if am_req in ("apg", "cfg"):
            a_mode = am_req
        else:
            a_mode = os.environ.get("H3_AUDIO_GUIDANCE_MODE", "inherit").strip().lower()
            if a_mode not in ("inherit", "apg", "cfg"):
                a_mode = "inherit"
        return unwrap_node_output(
            h3_3card_nodes.TTMiniMaxH3AVGuider().get_guider(
                model, pos, neg, mode, cfg_v, cfg_a, smin, smax, apg_eta, apg_norm, stride, audio_mode=a_mode
            )
        )[0]

    def _build_basic_guider(model, pos):
        return unwrap_node_output(nodes_custom_sampler.BasicGuider.execute(model, pos))[0]

    def _zero_out_cond(pos):
        return unwrap_node_output(comfy_nodes.ConditioningZeroOut().zero_out(pos))[0]

    return _SamplerHooks(
        build_noise=_build_noise,
        build_sigmas=_build_sigmas,
        build_sampler=_build_sampler,
        build_av_guider=_build_av_guider,
        build_basic_guider=_build_basic_guider,
        zero_out_cond=_zero_out_cond,
        sigma_shift=_sigma_shift,
    )


_RUNTIME_HOOKS: _StackHooks | None = None
_SAMPLER_HOOKS: _SamplerHooks | None = None
_ENV_SCOPE_LOCK = threading.Lock()
_STACK_SHELL_CACHE: dict[str, Any] = {
    "key": None,
    "base_model": None,
    "video_vae": None,
    "video_vae_skipped": None,
    "audio_vae": None,
}
_STACK_SHELL_CACHE_BY_KEY: dict[tuple[str, str, str], Any] = {}
STACK_SHELL_CACHE_MAX = 2
CFG_AUDIO_OVERRIDE_DISABLE = -1.0
AUDIO_MODE_OPTIONS = ["inherit", "apg", "cfg"]
VALID_AUDIO_MODES = frozenset(AUDIO_MODE_OPTIONS)
REMOTE_DEFAULT_LUFS = 0.0
REMOTE_MIN_LUFS = -30.0
REMOTE_MAX_LUFS = 0.0
REMOTE_LUFS_STEP = 1.0
REMOTE_MAX_VIDEOS = 3
REMOTE_MAX_AUDIOS = 3
REMOTE_ASYNC_POLL_S = 0.4
REMOTE_HTTP_OP_TIMEOUT_S = 30
REMOTE_HTTP_CANCEL_TIMEOUT_S = 10
REMOTE_TRANSIENT_RETRY_MAX = 5
REMOTE_TRANSIENT_RETRY_DEADLINE_S = 15.0
REMOTE_TRANSIENT_RETRY_BASE_S = 0.5
REMOTE_TRANSIENT_RETRY_MAX_S = 2.0
REMOTE_TRANSIENT_HTTP_CODES = frozenset({502, 503, 504})
AUDIO_NORM_STD_SCALE = 5.0
HTTP_STATUS_OK = 200
HTTP_STATUS_ACCEPTED = 202
HTTP_STATUS_NOT_FOUND = 404
IMAGE_MIN_BATCH_COUNT = 1
IMAGE_MAX_BATCH_COUNT = 4
IMAGE_DEFAULT_BATCH_COUNT = 1
PNG_B64_WORKERS = 8


def _iter_h3_3card_modules() -> list[Any]:
    """Return all loaded h3_3card_nodes module objects (including full-path ComfyUI custom_nodes keys)."""
    found: list[Any] = []
    seen_ids: set[int] = set()
    for mod_name in ("h3_3card_nodes", "custom_nodes.h3_3card_nodes"):
        mod = sys.modules.get(mod_name)
        if mod is not None and id(mod) not in seen_ids:
            seen_ids.add(id(mod))
            found.append(mod)
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or id(mod) in seen_ids:
            continue
        if (
            mod_name.endswith(".h3_3card_nodes")
            or mod_name.endswith("/h3_3card_nodes")
            or os.path.basename(str(getattr(mod, "__file__", "") or "")) == "h3_3card_nodes.py"
        ):
            seen_ids.add(id(mod))
            found.append(mod)
    return found


def _reset_local_card_client_state(sock_path: str | None = None) -> None:
    """Clear pooled Unix sockets, VAE SHM mappings, and Qwen delta state across loaded h3_3card_nodes modules."""
    for mod in _iter_h3_3card_modules():
        fn = getattr(mod, "reset_all_card_client_state", None)
        if callable(fn):
            try:
                fn(sock_path)
            except Exception as exc:
                print(f"[tt-h3] WARN: card client state reset failed ({exc})", flush=True)


@contextlib.contextmanager
def _vae_weight_mode_scope(mode: str | None):
    """Apply thread-local h3_3card_nodes.vae_weight_mode_override across all loaded copies (no-op in isolated tests)."""
    with contextlib.ExitStack() as stack:
        for mod in _iter_h3_3card_modules():
            fn = getattr(mod, "vae_weight_mode_override", None)
            if callable(fn):
                stack.enter_context(fn(mode))
        yield


def clear_stack_cache() -> None:
    _STACK_SHELL_CACHE["key"] = None
    _STACK_SHELL_CACHE["base_model"] = None
    _STACK_SHELL_CACHE["video_vae"] = None
    _STACK_SHELL_CACHE["video_vae_skipped"] = None
    _STACK_SHELL_CACHE["audio_vae"] = None
    _STACK_SHELL_CACHE_BY_KEY.clear()


def _get_stack_hooks() -> _StackHooks:
    return _RUNTIME_HOOKS if _RUNTIME_HOOKS is not None else _default_stack_hooks()


def _get_sampler_hooks() -> _SamplerHooks:
    return _SAMPLER_HOOKS if _SAMPLER_HOOKS is not None else _default_sampler_hooks()


class TTMiniMaxH3StackLoader:
    """All-in-one 4-Card Blackhole P150 K4 loader for MiniMax H3 (replaces 8 raw wiring nodes)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": (MODE_LABELS, {"default": DEFAULT_MODE_LABEL}),
                "profile": (PROFILE_LABELS, {"default": DEFAULT_PROFILE_LABEL}),
                "canvas": (CANVAS_LABELS, {"default": DEFAULT_CANVAS_LABEL}),
                "duration": (DURATION_LABELS, {"default": DEFAULT_DURATION_LABEL}),
                "auto_switch_ckpt": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Automatically switch the 4-Card P150 K4 daemon between fl2va and ref2va "
                            "(0.57 s DMA hot-swap within the same weight dtype, or h3-ckpt on dtype change)."
                        ),
                    },
                ),
            },
            "optional": {
                "custom_width": (
                    "INT",
                    {"default": DEFAULT_CUSTOM_W, "min": MIN_DIM_PX, "max": MAX_DIM_PX, "step": CANVAS_MULTIPLE},
                ),
                "custom_height": (
                    "INT",
                    {"default": DEFAULT_CUSTOM_H, "min": MIN_DIM_PX, "max": MAX_DIM_PX, "step": CANVAS_MULTIPLE},
                ),
                "custom_frames": (
                    "INT",
                    {"default": DEFAULT_CUSTOM_FRAMES, "min": MIN_FRAMES, "max": MAX_FRAMES, "step": FRAME_GRID_STEP},
                ),
                "shift_video": (
                    "FLOAT",
                    {"default": DEFAULT_SHIFT_VIDEO, "min": MIN_SHIFT, "max": MAX_SHIFT, "step": SHIFT_STEP},
                ),
                "shift_audio": (
                    "FLOAT",
                    {"default": DEFAULT_SHIFT_AUDIO, "min": MIN_SHIFT, "max": MAX_SHIFT, "step": SHIFT_STEP},
                ),
                "vae_tile_size": (
                    "INT",
                    {"default": DEFAULT_VAE_TILE_SIZE, "min": MIN_TILE_SIZE, "max": MAX_TILE_SIZE, "step": TILE_STEP},
                ),
                "h6_sock": ("STRING", {"default": DEFAULT_H6_SOCK}),
                "card2_url": ("STRING", {"default": DEFAULT_CARD2_URL}),
                "timeout_s": (
                    "INT",
                    {"default": DEFAULT_HTTP_TIMEOUT_S, "min": MIN_HTTP_TIMEOUT_S, "max": MAX_HTTP_TIMEOUT_S},
                ),
                "batch_id": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional batch tag shared across videos and images for one-click Priority targeting.",
                    },
                ),
                "lora_name": (
                    _discover_local_lora_choices(),
                    {
                        "default": DEFAULT_LORA_NONE_LABEL,
                        "tooltip": "Optional runtime project LoRA ID from $HOME/h3_lora (or 'None (Main Model)' for clean Main weights).",
                    },
                ),
                "lora_scale": (
                    "FLOAT",
                    {
                        "default": DEFAULT_LORA_SCALE,
                        "min": LORA_SCALE_MIN,
                        "max": LORA_SCALE_MAX,
                        "step": LORA_SCALE_STEP,
                        "tooltip": "Runtime LoRA merge scale in [-4.0, 4.0] (1.0 default).",
                    },
                ),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, lora_name: Any = DEFAULT_LORA_NONE_LABEL, **_kwargs: Any) -> bool | str:
        return _validate_lora_name_input(lora_name)

    @classmethod
    def IS_CHANGED(cls, **_kwargs: Any) -> float:
        return float("nan")

    RETURN_TYPES = ("MODEL", "CLIP", "VAE", "VAE", "INT", "INT", "INT", "STRING")
    RETURN_NAMES = ("model", "clip", "video_vae", "audio_vae", "width", "height", "length", "status_info")
    FUNCTION = "load"
    CATEGORY = "Tenstorrent/MiniMaxH3"

    def load(
        self,
        mode: str,
        profile: str,
        canvas: str,
        duration: str,
        auto_switch_ckpt: bool = True,
        custom_width: int = DEFAULT_CUSTOM_W,
        custom_height: int = DEFAULT_CUSTOM_H,
        custom_frames: int = DEFAULT_CUSTOM_FRAMES,
        shift_video: float = DEFAULT_SHIFT_VIDEO,
        shift_audio: float = DEFAULT_SHIFT_AUDIO,
        vae_tile_size: int = DEFAULT_VAE_TILE_SIZE,
        h6_sock: str = DEFAULT_H6_SOCK,
        card2_url: str = DEFAULT_CARD2_URL,
        timeout_s: int = DEFAULT_HTTP_TIMEOUT_S,
        batch_id: str = "",
        lora_name: str = DEFAULT_LORA_NONE_LABEL,
        lora_scale: float = DEFAULT_LORA_SCALE,
    ):
        lora_id = _normalize_lora_name(lora_name)
        lora_scale_val = _validate_lora_scale(lora_scale)
        mode_key = resolve_mode_key(mode)
        profile_key = resolve_profile_key(profile)
        width, height = resolve_canvas(canvas, custom_width, custom_height)
        length = resolve_duration(duration, custom_frames)
        sock_clean = _validate_local_path(h6_sock, "h6_sock")
        hooks = _get_stack_hooks()
        hooks.arm_fast_paths()

        stat_info = hooks.server_stat(sock_clean)
        active_mode = _detect_server_mode(stat_info, sock_clean)
        active_profile = str(stat_info.get("profile") or "")
        needs_mode_restart = active_mode is not None and active_mode != mode_key
        needs_weight_restart = bool(active_profile) and (
            (active_profile in BF16_WEIGHT_PROFILE_KEYS) != (profile_key in BF16_WEIGHT_PROFILE_KEYS)
        )
        if needs_mode_restart or needs_weight_restart:
            if not auto_switch_ckpt:
                raise RuntimeError(
                    f"4-Card P150 H3 daemon is currently serving {active_mode!r}/{active_profile!r}, "
                    f"but this workflow requires {mode_key!r}/{profile_key!r} (requires daemon switch). "
                    f"Enable auto_switch_ckpt or run `h3-ckpt {mode_key} {profile_key}`."
                )
            swapped_fast = False
            if needs_mode_restart and not needs_weight_restart and hooks.hot_swap_ckpt is not None:
                print(
                    f"[tt-h3] Instant DMA hot-swapping DiT checkpoint: {active_mode} -> {mode_key}...",
                    flush=True,
                )
                swapped_fast = bool(hooks.hot_swap_ckpt(sock_clean, mode_key))
            if not swapped_fast:
                print(
                    f"[tt-h3] Auto-switching 4-Card P150 K4 daemon: {active_mode}/{active_profile} -> {mode_key}/{profile_key}...",
                    flush=True,
                )
                hooks.switch_ckpt(mode_key, profile_key)
            hooks.reset_sock_pool(sock_clean)
            stat_info = hooks.server_stat(sock_clean)

        prev_vw = os.environ.get("H3_VAE_WEIGHTS")
        if prev_vw is not None and prev_vw.strip():
            effective_skip_vae = prev_vw.strip().lower() == "skip"
            want_temp_env_skip = False
        else:
            effective_skip_vae = _dp_card_vae_ready(sock_clean)
            want_temp_env_skip = effective_skip_vae
        ckpt_file = MODE_CKPT_FILES[mode_key]
        cache_key = (ckpt_file, DEFAULT_VIDEO_VAE, DEFAULT_AUDIO_VAE, effective_skip_vae)
        if _STACK_SHELL_CACHE["key"] != cache_key:
            base_model = _STACK_SHELL_CACHE_BY_KEY.get((ckpt_file, DEFAULT_VIDEO_VAE, DEFAULT_AUDIO_VAE))
            if base_model is None:
                with _ENV_SCOPE_LOCK:
                    prev_bw = os.environ.get("H3_BLOCK_WEIGHTS")
                    os.environ["H3_BLOCK_WEIGHTS"] = "skip"
                    try:
                        base_model = hooks.load_unet(ckpt_file)
                    finally:
                        if prev_bw is None:
                            os.environ.pop("H3_BLOCK_WEIGHTS", None)
                        else:
                            os.environ["H3_BLOCK_WEIGHTS"] = prev_bw
                if len(_STACK_SHELL_CACHE_BY_KEY) >= STACK_SHELL_CACHE_MAX:
                    _STACK_SHELL_CACHE_BY_KEY.pop(next(iter(_STACK_SHELL_CACHE_BY_KEY)))
                _STACK_SHELL_CACHE_BY_KEY[(ckpt_file, DEFAULT_VIDEO_VAE, DEFAULT_AUDIO_VAE)] = base_model
            vae_mode_changed = _STACK_SHELL_CACHE.get("video_vae_skipped") != effective_skip_vae
            video_vae = None if vae_mode_changed else _STACK_SHELL_CACHE["video_vae"]
            if video_vae is None:
                mode_override = "skip" if effective_skip_vae else "load"
                with _ENV_SCOPE_LOCK, _vae_weight_mode_scope(mode_override):
                    if want_temp_env_skip:
                        os.environ["H3_VAE_WEIGHTS"] = "skip"
                    try:
                        video_vae = hooks.load_vae(DEFAULT_VIDEO_VAE)
                    finally:
                        if want_temp_env_skip:
                            os.environ.pop("H3_VAE_WEIGHTS", None)
            audio_vae = _STACK_SHELL_CACHE["audio_vae"]
            if audio_vae is None:
                audio_vae = hooks.load_vae(DEFAULT_AUDIO_VAE)
            _STACK_SHELL_CACHE["key"] = cache_key
            _STACK_SHELL_CACHE["base_model"] = base_model
            _STACK_SHELL_CACHE["video_vae"] = video_vae
            _STACK_SHELL_CACHE["video_vae_skipped"] = effective_skip_vae
            _STACK_SHELL_CACHE["audio_vae"] = audio_vae

        model = hooks.wrap_dit(_STACK_SHELL_CACHE["base_model"], sock_clean)
        model = hooks.switch_profile(model, sock_clean, profile_key)
        if hooks.set_lora is not None:
            hooks.set_lora(sock_clean, lora_id, lora_scale_val)
        model = hooks.sigma_shift(model, float(shift_video), float(shift_audio))
        fast_video_vae = hooks.wrap_vae(_STACK_SHELL_CACHE["video_vae"], sock_clean, int(vae_tile_size))
        audio_vae = _STACK_SHELL_CACHE["audio_vae"]
        opts = getattr(model, "model_options", None)
        batch_id_clean = batch_id.strip() if isinstance(batch_id, str) else ""
        if isinstance(opts, dict):
            topts = opts.setdefault("transformer_options", {})
            if isinstance(topts, dict):
                topts["_h3_gate_vaes"] = (fast_video_vae, audio_vae)
                if batch_id_clean:
                    topts["_h3_batch_id"] = batch_id_clean
                else:
                    topts.pop("_h3_batch_id", None)
                if abs(float(shift_video) - DEFAULT_SHIFT_VIDEO) > SHIFT_DIFF_EPS:
                    topts["_h3_explicit_shift_video"] = float(shift_video)
                else:
                    topts.pop("_h3_explicit_shift_video", None)
        inner_model = getattr(model, "model", None)
        if inner_model is not None:
            try:
                setattr(inner_model, "_h3_gate_vaes", (fast_video_vae, audio_vae))
                if abs(float(shift_video) - DEFAULT_SHIFT_VIDEO) > SHIFT_DIFF_EPS:
                    setattr(inner_model, "_h3_explicit_shift_video", float(shift_video))
                elif hasattr(inner_model, "_h3_explicit_shift_video"):
                    delattr(inner_model, "_h3_explicit_shift_video")
            except Exception:
                pass
        clip = hooks.load_clip(card2_url, int(timeout_s))

        dram_free = stat_info.get("dram_free_mib_per_card", "?")
        hifi4_active = profile_key in ("pristine_hifi4", "pristine_bf16_hifi4")
        img_prof = stat_info.get("image_profile") or "off"
        status_info = (
            f"MiniMax H3 4-Card P150 K4 Ready | mode={mode_key} | profile={profile_key} | "
            f"hifi4={hifi4_active} | img_profile={img_prof} | lora={lora_id or 'main'} | "
            f"{width}x{height}x{length}f (24fps) | free_dram={dram_free} MiB/card"
        )
        return (model, clip, fast_video_vae, audio_vae, width, height, length, status_info)


class TTMiniMaxH3PromptBuilder:
    """Structured MiniMax H3 prompt & negative builder encoding Stage 6B/6C/v3 steering laws."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "action_and_scene": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": (
                            "From 0.0 to 2.0 seconds, <Picture 1> turns smoothly toward the camera as wind "
                            "lifts dust and clothing folds.\n"
                            "From 2.0 to 4.0 seconds, steady continuous forward step with natural breathing.\n"
                            "From 4.0 to 5.9 seconds, settles into a composed hero gaze with subtle eye glint."
                        ),
                    },
                ),
                "camera_and_style": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": (
                            "The camera dollies slowly forward on anamorphic 35mm cinema film, shallow depth "
                            "of field, natural skin texture, soft film grain. Nobody speaks. "
                            "No readable text, signs or lettering anywhere in the frame."
                        ),
                    },
                ),
                "soundscape": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "Soft wind ambiance, subtle cloth rustle, natural room tone. No voices, no speech.",
                    },
                ),
                "music": ("STRING", {"default": "N/A"}),
                "first_frame_anchor": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Prepend H3's official <Picture 1> 0.00s anchor header (enable for fl2va I2V; disable for T2VA/Ref2VA).",
                    },
                ),
                "auto_mid_motion": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Open [Shot 1] with 'Already in continuous motion at 0.00 seconds' (8.6x flow boost; prevents opening freeze).",
                    },
                ),
                "blender_anti_clay": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Append the verified 0% clay-leakage material-transformation guard for <Video 1> Blender playblasts.",
                    },
                ),
                "negative_preset": (NEGATIVE_LABELS, {"default": DEFAULT_NEGATIVE_LABEL}),
            },
            "optional": {
                "extra_negative": ("STRING", {"multiline": True, "default": ""}),
                "last_frame_anchor": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Append H3's official end-frame anchor (<Picture 2> when paired with first_frame_anchor, or <Picture 1> when last-frame-only).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("positive_prompt", "negative_prompt")
    FUNCTION = "build"
    CATEGORY = "Tenstorrent/MiniMaxH3"

    def build(
        self,
        action_and_scene: str,
        camera_and_style: str = "",
        soundscape: str = "",
        music: str = "N/A",
        first_frame_anchor: bool = True,
        auto_mid_motion: bool = True,
        blender_anti_clay: bool = False,
        negative_preset: str = DEFAULT_NEGATIVE_LABEL,
        extra_negative: str = "",
        last_frame_anchor: bool = False,
    ) -> tuple[str, str]:
        body = action_and_scene.strip()
        cam = camera_and_style.strip()
        snd = soundscape.strip()
        mus = (music or "N/A").strip() or "N/A"

        if "integrated_multimodal_description:" in body:
            pos = body
            if blender_anti_clay and "Do NOT render grey clay" not in pos:
                snd_marker = "\n\noverall_soundscape:"
                if snd_marker in pos:
                    head_p, tail_p = pos.split(snd_marker, 1)
                    pos = f"{head_p}\n{BLENDER_ANTI_CLAY_GUARD}{snd_marker}{tail_p}"
                else:
                    pos = f"{pos}\n{BLENDER_ANTI_CLAY_GUARD}"
        else:
            shot_parts: list[str] = []
            if auto_mid_motion and "already in continuous motion" not in body.lower():
                shot_parts.append(f"[Shot 1] {MID_MOTION_LEAD} {body}" if body else f"[Shot 1] {MID_MOTION_LEAD}")
            elif body:
                shot_parts.append(body if body.startswith("[Shot") else f"[Shot 1] {body}")
            if cam:
                shot_parts.append(cam)
            if blender_anti_clay and "Do NOT render grey clay" not in body:
                shot_parts.append(BLENDER_ANTI_CLAY_GUARD)

            sections: list[str] = []
            if "<Picture 1> (from [Shot 1])" not in body:
                if first_frame_anchor and last_frame_anchor:
                    sections.append(FIRST_LAST_FRAME_PREFIX)
                elif first_frame_anchor:
                    sections.append(FIRST_FRAME_PREFIX)
                elif last_frame_anchor:
                    sections.append(LAST_FRAME_PREFIX)
            sections.append("integrated_multimodal_description:\n" + "\n".join(shot_parts))
            sections.append("overall_soundscape:\n" + (snd or "Natural ambient room tone. No voices, no speech."))
            sections.append(f"non_diegetic_music:\n{mus}")
            pos = "\n\n".join(sections)

        base_neg = NEGATIVE_PRESET_TABLE.get(negative_preset, CINEMA_NEGATIVE_BASE)
        neg_parts: list[str] = []
        if blender_anti_clay and "gray clay render" not in base_neg:
            neg_parts.append(BLENDER_CLAY_NEGATIVE)
        if base_neg:
            neg_parts.append(base_neg)
        extra_clean = extra_negative.strip()
        if extra_clean:
            neg_parts.append(extra_clean)
        neg = ", ".join(neg_parts)
        return (pos, neg)


def _resolve_model_shift_audio(model, default_shift: float = DEFAULT_SHIFT_AUDIO) -> float:
    """Preserve any custom minimax_h3_sigma_shift_audio configured on the model (e.g. via StackLoader)."""
    opts = getattr(model, "model_options", None)
    if isinstance(opts, dict):
        topts = opts.get("transformer_options")
        if isinstance(topts, dict) and "minimax_h3_sigma_shift_audio" in topts:
            try:
                val = float(topts["minimax_h3_sigma_shift_audio"])
                if math.isfinite(val) and val > 0.0:
                    return val
            except (TypeError, ValueError):
                pass
    inner = getattr(model, "model", None)
    ms = getattr(inner, "model_sampling", None)
    if ms is not None and hasattr(ms, "audio_shift"):
        try:
            val = float(ms.audio_shift)
            if math.isfinite(val) and val > 0.0:
                return val
        except (TypeError, ValueError):
            pass
    return float(default_shift)


def _ensure_h3_tools_on_sys_path() -> None:
    pack_dir = str(Path(__file__).resolve().parent)
    tools_root = str(Path(__file__).resolve().parent.parent)
    for cand in (pack_dir, tools_root):
        if cand not in sys.path:
            sys.path.insert(0, cand)
    h3_card_dir = "./tt_minimax_h3"
    if os.path.isdir(h3_card_dir) and h3_card_dir not in sys.path:
        sys.path.append(h3_card_dir)


class _QualityGateRetryingGuider:
    """Wraps a ComfyUI guider to auto-retry sampling with derived seeds when frame or audio quality gates fail."""

    def __init__(
        self,
        inner_guider: Any,
        *,
        model: Any,
        hooks: _SamplerHooks,
        eta: float,
        base_seed: int,
        retries: int,
    ) -> None:
        self._inner = inner_guider
        self._model = model
        self._hooks = hooks
        self._eta = float(eta)
        self._base_seed = int(base_seed)
        self._retries = int(retries)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    @staticmethod
    def _check_comfy_interrupted() -> None:
        try:
            import comfy.model_management as mm  # type: ignore

            fn = getattr(mm, "throw_exception_if_processing_interrupted", None)
            if callable(fn):
                fn()
        except ImportError:
            pass

    def _get_gate_vaes(self) -> tuple[Any, Any] | None:
        opts = getattr(self._model, "model_options", None)
        if isinstance(opts, dict):
            topts = opts.get("transformer_options")
            if isinstance(topts, dict):
                pair = topts.get("_h3_gate_vaes")
                if isinstance(pair, tuple) and len(pair) == 2 and pair[0] is not None:
                    return pair
        for obj in (getattr(self._model, "model", None), self._model):
            pair = getattr(obj, "_h3_gate_vaes", None)
            if isinstance(pair, tuple) and len(pair) == 2 and pair[0] is not None:
                return pair
        if _STACK_SHELL_CACHE.get("video_vae_skipped"):
            return None
        v_vae = _STACK_SHELL_CACHE.get("video_vae")
        a_vae = _STACK_SHELL_CACHE.get("audio_vae")
        if v_vae is not None:
            return (v_vae, a_vae)
        return None

    def _evaluate_latent(
        self, out_lat: Any, video_vae: Any, audio_vae: Any
    ) -> tuple[bool, float, list[str], Any, dict[str, Any] | None]:
        from concurrent.futures import ThreadPoolExecutor
        import numpy as np
        import torch

        _ensure_h3_tools_on_sys_path()
        import h3_frame_gate as fg

        c3_mods = _iter_h3_3card_modules()
        if not c3_mods:
            try:
                import h3_3card_nodes as _c3_mod  # type: ignore[import-not-found]

                c3_mods = [_c3_mod]
            except Exception:
                c3_mods = []

        v_lat = out_lat.unbind()[0] if getattr(out_lat, "is_nested", False) else out_lat
        a_lat = None
        if audio_vae is not None:
            if getattr(out_lat, "is_nested", False):
                parts = out_lat.unbind()
                if len(parts) >= 2:
                    a_lat = parts[-1]
            elif isinstance(out_lat, dict):
                a_lat = out_lat

        in_inf = torch.is_inference_mode_enabled()

        def _dec_video():
            with torch.inference_mode(in_inf), torch.no_grad():
                im = video_vae.decode(v_lat)
                if getattr(im, "ndim", 0) == VIDEO_NDIM_BATCHED:
                    im = im[0] if im.shape[0] == 1 else im.reshape(-1, im.shape[VIDEO_H_AXIS_FROM_END], im.shape[-2], im.shape[-1])
                return im

        def _dec_audio():
            if audio_vae is None or a_lat is None:
                return None, None, GATE_DEFAULT_SAMPLE_RATE
            av_states = [
                getattr(c3_m, "_CONCURRENT_AV_STATE", None)
                for c3_m in c3_mods
                if getattr(c3_m, "_CONCURRENT_AV_STATE", None) is not None
            ]
            for st_obj in av_states:
                st_obj.active = True
            try:
                with torch.inference_mode(in_inf), torch.no_grad():
                    wf = audio_vae.decode(a_lat)
                    if hasattr(wf, "movedim") and getattr(wf, "ndim", 0) == AUDIO_NDIM_BATCHED and int(wf.shape[-1]) in (1, 2) and int(wf.shape[1]) > 2:
                        wf = wf.movedim(-1, 1)
                    wf_np = wf.detach().cpu().numpy() if hasattr(wf, "detach") else np.asarray(wf)
                    if wf_np.ndim == AUDIO_NDIM_BATCHED and int(wf_np.shape[-1]) in (1, 2) and int(wf_np.shape[1]) > 2:
                        wf_np = np.swapaxes(wf_np, 1, 2)
                    if wf_np.ndim == AUDIO_NDIM_BATCHED and wf_np.size > 1:
                        std_val = np.std(wf_np.astype(np.float64), axis=(1, 2), keepdims=True, ddof=1) * AUDIO_NORM_STD_SCALE
                        std_val = np.maximum(std_val, 1.0)
                        wf_np = (wf_np / std_val).astype(np.float32, copy=False)
                    fsm = getattr(audio_vae, "first_stage_model", None)
                    sr_cand = (
                        getattr(audio_vae, "audio_sample_rate_output", None)
                        or getattr(audio_vae, "audio_sample_rate", None)
                        or getattr(fsm, "output_sample_rate", None)
                        or GATE_DEFAULT_SAMPLE_RATE
                    )
                    sr = int(sr_cand)
                    aud_dict = {"waveform": torch.from_numpy(wf_np.copy()), "sample_rate": sr}
                    return wf_np, aud_dict, sr
            finally:
                for st_obj in av_states:
                    st_obj.active = False

        for c3_m in c3_mods:
            set_sup = getattr(c3_m, "set_suppress_stream_pipe", None)
            if callable(set_sup):
                set_sup(True)
        try:
            with contextlib.ExitStack() as cap_stack:
                if audio_vae is not None and a_lat is not None:
                    for c3_m in c3_mods:
                        cap_cls = getattr(c3_m, "_CpuThreadCap", None)
                        cap_n = getattr(c3_m, "VAE_DECODE_CONCURRENT_THREADS", None)
                        if callable(cap_cls) and cap_n is not None:
                            cap_stack.enter_context(cap_cls(int(cap_n)))
                            break
                    with ThreadPoolExecutor(max_workers=GATE_CONCURRENT_WORKERS, thread_name_prefix="h3-qg-av") as pool:
                        f_aud = pool.submit(_dec_audio)
                        imgs = _dec_video()
                        wf_np, aud_dict, sr = f_aud.result()
                else:
                    imgs = _dec_video()
                    wf_np, aud_dict, sr = None, None, GATE_DEFAULT_SAMPLE_RATE
        finally:
            for c3_m in c3_mods:
                set_sup = getattr(c3_m, "set_suppress_stream_pipe", None)
                if callable(set_sup):
                    set_sup(False)

        arr = imgs.detach().cpu().numpy() if hasattr(imgs, "detach") else np.asarray(imgs)
        if arr.ndim == VIDEO_NDIM_BATCHED:
            arr = arr[0] if arr.shape[0] == 1 else arr.reshape(-1, arr.shape[VIDEO_H_AXIS_FROM_END], arr.shape[-2], arr.shape[-1])
        if arr.ndim == IMAGE_NDIM_SINGLE:
            arr = arr[None, ...]
        frames_u8 = np.clip(arr[..., :RGB_CHANNELS] * UINT8_MAX_F, 0.0, UINT8_MAX_F).round().astype(np.uint8)
        v_rep = fg.evaluate_frames(frames_u8)
        passed = bool(v_rep.passed)
        failures = list(v_rep.failures)

        if wf_np is not None:
            import h3_audio_gate as ag

            vid_dur_s = float(frames_u8.shape[0]) / GATE_DEFAULT_FPS
            a_rep = ag.evaluate_waveform(wf_np, sample_rate=sr, video_duration_s=vid_dur_s)
            if not a_rep.passed:
                passed = False
                failures.extend(f"audio:{f}" for f in a_rep.failures)

        if not passed:
            for c3_m in c3_mods:
                discard_fn = getattr(c3_m, "discard_preencoded_streams", None)
                if callable(discard_fn):
                    try:
                        discard_fn()
                    except Exception:
                        pass
        return passed, float(v_rep.max_p16), failures, imgs, aud_dict

    def sample(
        self,
        noise,
        latent_image,
        sampler,
        sigmas,
        denoise_mask=None,
        callback=None,
        disable_pbar: bool = False,
        seed=None,
    ):
        _ensure_h3_tools_on_sys_path()
        import h3_frame_gate as fg

        vaes = self._get_gate_vaes()
        if vaes is None:
            print("[tt-h3] WARN: quality_gate_retries requested but Video VAE not attached; skipping gate retry.", flush=True)
            return self._inner.sample(
                noise,
                latent_image,
                sampler,
                sigmas,
                denoise_mask=denoise_mask,
                callback=callback,
                disable_pbar=disable_pbar,
                seed=seed,
            )
        video_vae, audio_vae = vaes
        base_seed = int(self._base_seed if seed is None else seed)
        best_lat = None
        best_decoded: tuple[Any, dict[str, Any] | None] | None = None
        best_rank: tuple[int, int, float] = (2, sys.maxsize, float("inf"))

        def _stash_if_ready(lat_val: Any, decoded_pair: tuple[Any, dict[str, Any] | None] | None) -> None:
            if decoded_pair is None or decoded_pair[0] is None or decoded_pair[1] is None:
                return
            mods = _iter_h3_3card_modules()
            if not mods:
                try:
                    import h3_3card_nodes as _c3

                    mods = [_c3]
                except Exception:
                    mods = []
            for c3_m in mods:
                stash_fn = getattr(c3_m, "stash_decoded_av", None)
                if callable(stash_fn):
                    try:
                        stash_fn(lat_val, decoded_pair[0], decoded_pair[1])
                    except Exception:
                        pass

        for idx in range(self._retries + 1):
            self._check_comfy_interrupted()
            seed_i = base_seed if idx == 0 else fg.derive_retry_seed(base_seed, idx)
            if idx == 0:
                cur_noise, cur_sampler = noise, sampler
            else:
                cur_noise = self._hooks.build_noise(seed_i).generate_noise({"samples": latent_image})
                cur_sampler = self._hooks.build_sampler(self._eta, DEFAULT_SAMPLER_NAME, seed_i)
            out_lat = self._inner.sample(
                cur_noise,
                latent_image,
                cur_sampler,
                sigmas,
                denoise_mask=denoise_mask,
                callback=callback,
                disable_pbar=disable_pbar,
                seed=seed_i,
            )
            self._check_comfy_interrupted()
            passed, max_p16, failures, dec_imgs, dec_aud = self._evaluate_latent(out_lat, video_vae, audio_vae)
            audio_fail = 1 if any(f.startswith("audio:") for f in failures) else 0
            rank = (audio_fail, len(failures), max_p16)
            if best_lat is None or rank < best_rank:
                best_lat = out_lat
                best_decoded = (dec_imgs, dec_aud)
                best_rank = rank
            if passed:
                _stash_if_ready(out_lat, (dec_imgs, dec_aud))
                print(
                    f"[tt-h3] CinemaSampler quality gate PASS on attempt {idx + 1}/{self._retries + 1} "
                    f"(seed={seed_i}, max_p16={max_p16:.3f})",
                    flush=True,
                )
                return out_lat
            print(
                f"[tt-h3] CinemaSampler quality gate FAIL on attempt {idx + 1}/{self._retries + 1} "
                f"(seed={seed_i}, max_p16={max_p16:.3f}, failures={failures})",
                flush=True,
            )
        _stash_if_ready(best_lat, best_decoded)
        print(
            f"[tt-h3] WARN: CinemaSampler quality gate failed all {self._retries + 1} attempts; returning best candidate.",
            flush=True,
        )
        return best_lat


class TTMiniMaxH3CinemaSampler:
    """Locked 24fps v3 sampler + beta57 sigmas + APG/Basic guider preset for SamplerCustomAdvanced."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "tier": (TIER_LABELS, {"default": DEFAULT_TIER_LABEL}),
                "seed": (
                    "INT",
                    {"default": DEFAULT_SEED, "min": 0, "max": MAX_SEED, "control_after_generate": True},
                ),
            },
            "optional": {
                "negative": ("CONDITIONING",),
                "steps_override": (
                    "INT",
                    {"default": 0, "min": 0, "max": MAX_STEPS, "tooltip": "0 = use locked tier steps."},
                ),
                "cfg_video_override": (
                    "FLOAT",
                    {
                        "default": MIN_OVERRIDE_DISABLE,
                        "min": MIN_OVERRIDE_DISABLE,
                        "max": MAX_CFG,
                        "step": CFG_STEP,
                        "tooltip": "0.0 = use locked tier cfg_video (1.6 APG).",
                    },
                ),
                "cfg_audio_override": (
                    "FLOAT",
                    {
                        "default": CFG_AUDIO_OVERRIDE_DISABLE,
                        "min": CFG_AUDIO_OVERRIDE_DISABLE,
                        "max": MAX_CFG,
                        "step": CFG_STEP,
                        "tooltip": "-1.0 (or 0.0) = use locked tier cfg_audio (2.5 APG).",
                    },
                ),
                "eta_override": (
                    "FLOAT",
                    {
                        "default": ETA_OVERRIDE_DISABLE,
                        "min": ETA_MIN,
                        "max": ETA_MAX,
                        "step": ETA_STEP,
                        "tooltip": "-1.0 = use locked tier eta (0.25).",
                    },
                ),
                "shift_video_override": (
                    "FLOAT",
                    {
                        "default": MIN_OVERRIDE_DISABLE,
                        "min": MIN_OVERRIDE_DISABLE,
                        "max": MAX_SHIFT,
                        "step": SHIFT_STEP,
                        "tooltip": "0.0 = use locked tier shift_video (8.0 for Fast-48s 10st; 12.0 for 12st/16st).",
                    },
                ),
                "audio_mode": (
                    AUDIO_MODE_OPTIONS,
                    {
                        "default": "inherit",
                        "tooltip": "Audio guidance mode: inherit (follows video guider), apg, or cfg.",
                    },
                ),
                "quality_gate_retries": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": QUALITY_GATE_MAX_RETRIES,
                        "tooltip": "0 = off. 1..3 = auto-decode & gate video+audio after sampling; bumps seed on failure.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("NOISE", "GUIDER", "SAMPLER", "SIGMAS")
    RETURN_NAMES = ("noise", "guider", "sampler", "sigmas")
    FUNCTION = "setup"
    CATEGORY = "Tenstorrent/MiniMaxH3"

    def setup(
        self,
        model,
        positive,
        tier: str,
        seed: int = DEFAULT_SEED,
        negative=None,
        steps_override: int = 0,
        cfg_video_override: float = MIN_OVERRIDE_DISABLE,
        cfg_audio_override: float = CFG_AUDIO_OVERRIDE_DISABLE,
        eta_override: float = ETA_OVERRIDE_DISABLE,
        shift_video_override: float = MIN_OVERRIDE_DISABLE,
        audio_mode: str = "inherit",
        quality_gate_retries: int = 0,
    ):
        spec = resolve_tier(tier)
        hooks = _get_sampler_hooks()
        steps = int(steps_override) if int(steps_override) > 0 else spec.steps
        eta = float(eta_override) if float(eta_override) >= 0.0 else spec.eta
        cfg_v = float(cfg_video_override) if float(cfg_video_override) > 0.0 else spec.cfg_video
        ca_raw = float(cfg_audio_override)
        if not math.isfinite(ca_raw) or ca_raw < CFG_AUDIO_OVERRIDE_DISABLE or ca_raw > MAX_CFG:
            raise ValueError(
                f"cfg_audio_override must be finite and in [{CFG_AUDIO_OVERRIDE_DISABLE}, {MAX_CFG}], got {cfg_audio_override!r}"
            )
        cfg_a = ca_raw if ca_raw > 0.0 else spec.cfg_audio
        am = str(audio_mode or "inherit").strip().lower()
        if am not in VALID_AUDIO_MODES:
            raise ValueError(f"audio_mode must be one of {sorted(VALID_AUDIO_MODES)}, got {audio_mode!r}")
        sv_raw = float(shift_video_override)
        if not math.isfinite(sv_raw) or sv_raw < 0.0 or sv_raw > MAX_SHIFT:
            raise ValueError(f"shift_video_override must be finite and in [0.0, {MAX_SHIFT}], got {shift_video_override!r}")
        explicit_sv = None
        m_opts = getattr(model, "model_options", None)
        if isinstance(m_opts, dict):
            topts = m_opts.get("transformer_options")
            if isinstance(topts, dict):
                explicit_sv = topts.get("_h3_explicit_shift_video")
        if explicit_sv is None:
            explicit_sv = getattr(getattr(model, "model", None), "_h3_explicit_shift_video", None)
        if sv_raw > 0.0:
            eff_shift_v = sv_raw
        elif explicit_sv is not None and math.isfinite(float(explicit_sv)) and float(explicit_sv) > 0.0:
            eff_shift_v = float(explicit_sv)
        else:
            eff_shift_v = spec.shift_video
        eff_shift_a = _resolve_model_shift_audio(model, DEFAULT_SHIFT_AUDIO)
        model_s = hooks.sigma_shift(model, eff_shift_v, eff_shift_a) if hooks.sigma_shift is not None else model

        noise = hooks.build_noise(int(seed))
        sigmas = hooks.build_sigmas(model_s, DEFAULT_SCHEDULER, steps)
        sampler = hooks.build_sampler(eta, DEFAULT_SAMPLER_NAME, int(seed))
        if spec.guider == "basic":
            guider = hooks.build_basic_guider(model_s, positive)
        else:
            neg_cond = negative if negative is not None else hooks.zero_out_cond(positive)
            av_args = (
                model_s,
                positive,
                neg_cond,
                spec.guider,
                cfg_v,
                cfg_a,
                spec.sigma_min,
                spec.sigma_max,
                DEFAULT_APG_ETA,
                DEFAULT_APG_NORM_THRESH,
                spec.uncond_reuse_stride,
            )
            if am != "inherit":
                guider = hooks.build_av_guider(*av_args, audio_mode=am)
            else:
                guider = hooks.build_av_guider(*av_args)
        if isinstance(quality_gate_retries, bool):
            raise ValueError(f"quality_gate_retries must be an int in [0..{QUALITY_GATE_MAX_RETRIES}], got {quality_gate_retries!r}")
        qgr = int(quality_gate_retries)
        if qgr < 0 or qgr > QUALITY_GATE_MAX_RETRIES:
            raise ValueError(f"quality_gate_retries must be in [0..{QUALITY_GATE_MAX_RETRIES}], got {quality_gate_retries!r}")
        if qgr > 0:
            guider = _QualityGateRetryingGuider(
                guider,
                model=model_s,
                hooks=hooks,
                eta=eta,
                base_seed=int(seed),
                retries=qgr,
            )
        return (noise, guider, sampler, sigmas)


DEFAULT_REMOTE_API_URL = os.environ.get("H3_VIDEO_SERVER_URL", "http://127.0.0.1:8197")
DEFAULT_REMOTE_TIMEOUT_S = 900
MIN_REMOTE_TIMEOUT_S = 30
MAX_REMOTE_TIMEOUT_S = 1800
MAX_REMOTE_QUEUE_WAIT_S = 21600
REMOTE_TIMEOUT_STEP_S = 30
MAX_REMOTE_REFS = 9
UINT8_MAX_F = 255.0
PCM16_MAX = 32767.0
PCM16_SAMPLE_WIDTH = 2
VIDEO_NDIM_BATCHED = 5
VIDEO_H_AXIS_FROM_END = -3
AUDIO_NDIM_BATCHED = 3
AUDIO_NDIM_STEREO = 2
IMAGE_NDIM_BATCHED = 4
IMAGE_NDIM_SINGLE = 3
RGB_CHANNELS = 3
QUALITY_GATE_REMOTE_MIN_FRAMES = 39
QUALITY_GATE_MAX_RETRIES = 3

REMOTE_MODE_TABLE: tuple[tuple[str, str], ...] = (
    ("fl2va", "fl2va — First / Last Frame to Video (Sub-90s) [Default]"),
    ("t2va", "t2va — Text to Video + Synced Audio (Sub-90s)"),
    ("ref2va", "ref2va — Multi-Ref (<=9 pics + Blender video + audio)"),
)
REMOTE_MODE_LABELS = [label for _, label in REMOTE_MODE_TABLE]
REMOTE_MODE_LABEL_TO_KEY = {label: key for key, label in REMOTE_MODE_TABLE}
REMOTE_MODE_VALID_KEYS = frozenset(key for key, _ in REMOTE_MODE_TABLE)
DEFAULT_REMOTE_MODE_LABEL = REMOTE_MODE_LABELS[0]
REF_IMAGE_SIZE_OPTIONS = ["match", "max"]


def resolve_remote_mode_key(mode: str) -> str:
    if mode in REMOTE_MODE_LABEL_TO_KEY:
        return REMOTE_MODE_LABEL_TO_KEY[mode]
    if mode in REMOTE_MODE_VALID_KEYS:
        return mode
    raise ValueError(f"Unsupported remote mode {mode!r}; expected one of {sorted(REMOTE_MODE_VALID_KEYS)}")


def _tensor_frames_to_png_b64_list(img_tensor: Any, max_items: int = 1) -> list[str]:
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    from PIL import Image

    arr = img_tensor.detach().cpu().numpy() if hasattr(img_tensor, "detach") else np.asarray(img_tensor)
    if arr.ndim == IMAGE_NDIM_SINGLE:
        arr = arr[None, ...]
    if arr.ndim != IMAGE_NDIM_BATCHED:
        raise ValueError(f"Expected IMAGE tensor with 3 or 4 dims, got shape {arr.shape}")
    n_items = min(int(arr.shape[0]), int(max_items))
    if n_items <= 0:
        return []
    fast_enc = None
    try:
        import h3_fast_media as _fm  # type: ignore[import-not-found]

        fn = getattr(_fm, "encode_png_rgb_ptr", None)
        if callable(fn):
            fast_enc = fn
    except Exception:
        fast_enc = None

    def _encode_one(idx: int) -> str:
        frame = np.ascontiguousarray(np.clip(arr[idx][..., :RGB_CHANNELS] * UINT8_MAX_F, 0.0, UINT8_MAX_F), dtype=np.uint8)
        if fast_enc is not None:
            raw_png = bytes(fast_enc(int(frame.ctypes.data), int(frame.nbytes), int(frame.shape[1]), int(frame.shape[0]), True))
        else:
            buf = io.BytesIO()
            Image.fromarray(frame, mode="RGB").save(buf, format="PNG", compress_level=1)
            raw_png = buf.getvalue()
        return base64.b64encode(raw_png).decode("ascii")

    if n_items > 1:
        with ThreadPoolExecutor(max_workers=min(PNG_B64_WORKERS, n_items)) as pool:
            return list(pool.map(_encode_one, range(n_items)))
    return [_encode_one(0)]


def _save_video_to_bytes(obj: Any) -> bytes:
    with tempfile.TemporaryDirectory(prefix="h3_vref_") as td:
        tmp_mp4 = Path(td) / "clip.mp4"
        try:
            obj.save_to(str(tmp_mp4))
            if tmp_mp4.is_file() and tmp_mp4.stat().st_size > 0:
                return tmp_mp4.read_bytes()
        except (AttributeError, TypeError):
            pass
        buf = io.BytesIO()
        obj.save_to(buf)
        return buf.getvalue()


def _video_input_to_b64(video_obj: Any) -> str:
    src = video_obj.get_stream_source() if hasattr(video_obj, "get_stream_source") else video_obj
    if src is None and callable(getattr(video_obj, "save_to", None)):
        raw = _save_video_to_bytes(video_obj)
    elif isinstance(src, io.BytesIO):
        src.seek(0)
        raw = src.read()
        src.seek(0)
    elif isinstance(src, (bytes, bytearray)):
        raw = bytes(src)
    elif callable(getattr(src, "save_to", None)):
        raw = _save_video_to_bytes(src)
    else:
        raw = Path(str(src)).read_bytes()
    return base64.b64encode(raw).decode("ascii")


def _audio_input_to_wav_b64(audio_obj: dict[str, Any]) -> str:
    import numpy as np

    wf = audio_obj["waveform"]
    sr = int(audio_obj["sample_rate"])
    arr = wf.detach().cpu().numpy() if hasattr(wf, "detach") else np.asarray(wf)
    if arr.ndim == AUDIO_NDIM_BATCHED:
        arr = arr[0]
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != AUDIO_NDIM_STEREO:
        raise ValueError(f"Expected AUDIO waveform [C, L] or [B, C, L], got shape {arr.shape}")
    channels = int(arr.shape[0])
    interleaved = np.clip(arr.T, -1.0, 1.0)
    pcm = (interleaved * PCM16_MAX).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wfh:
        wfh.setnchannels(channels)
        wfh.setsampwidth(PCM16_SAMPLE_WIDTH)
        wfh.setframerate(sr)
        wfh.writeframes(pcm)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _mp4_bytes_to_comfy_video(mp4_bytes: bytes) -> Any:
    from comfy_api.latest._input_impl.video_types import VideoFromFile  # type: ignore

    return VideoFromFile(io.BytesIO(mp4_bytes))


def _std_http_call(
    method: str,
    url: str,
    body: bytes | None = None,
    timeout_s: int = REMOTE_HTTP_OP_TIMEOUT_S,
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, bytes, dict[str, str]]:
    headers = {"Content-Type": "application/json"} if body is not None else {}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=int(timeout_s)) as resp:
            return int(resp.status), resp.read(), {k.lower(): v for k, v in resp.headers.items()}
    except urllib.error.HTTPError as exc:
        try:
            body_err = exc.read()
            hdrs_err = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else ())}
        finally:
            exc.close()
        return int(exc.code), body_err, hdrs_err


def _post_jobs_with_idempotency_retry(
    http_fn: Callable[..., tuple[int, bytes, dict[str, str]]] | None,
    url: str,
    body_bytes: bytes,
    timeout_s: int,
    *,
    idempotency_key: str,
    extra_headers: dict[str, str] | None = None,
    interrupt_check_fn: Callable[[], None] | None = None,
    overall_deadline: float,
) -> tuple[int, bytes, dict[str, str]]:
    """Submit POST /jobs with an Idempotency-Key and bounded transient retry (safe against duplicate renders)."""
    retry_deadline = min(overall_deadline, time.monotonic() + REMOTE_TRANSIENT_RETRY_DEADLINE_S)
    backoff = REMOTE_TRANSIENT_RETRY_BASE_S
    last_exc: Exception | None = None
    idem_hdrs = {"Idempotency-Key": idempotency_key}
    if extra_headers:
        idem_hdrs.update(extra_headers)
    for attempt in range(REMOTE_TRANSIENT_RETRY_MAX):
        if interrupt_check_fn is not None:
            interrupt_check_fn()
        try:
            if http_fn is None:
                sc, sraw, sh = _std_http_call("POST", url, body_bytes, timeout_s, extra_headers=idem_hdrs)
            else:
                try:
                    sc, sraw, sh = http_fn("POST", url, body_bytes, timeout_s, idem_hdrs)
                except TypeError:
                    sc, sraw, sh = http_fn("POST", url, body_bytes, timeout_s)
            if sc not in REMOTE_TRANSIENT_HTTP_CODES or attempt + 1 >= REMOTE_TRANSIENT_RETRY_MAX:
                return sc, sraw, sh
            last_exc = RuntimeError(f"Transient HTTP {sc} submitting {url}")
        except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
            last_exc = exc
            if attempt + 1 >= REMOTE_TRANSIENT_RETRY_MAX:
                raise
        rem = retry_deadline - time.monotonic()
        if rem <= 0.0:
            if last_exc is not None:
                raise last_exc
            break
        time.sleep(min(backoff, rem))
        backoff = min(REMOTE_TRANSIENT_RETRY_MAX_S, backoff * 2.0)
    assert last_exc is not None
    raise last_exc


def _poll_get_with_transient_retry(
    call: Callable[[str, str, bytes | None, int], tuple[int, bytes, dict[str, str]]],
    url: str,
    timeout_s: int,
    *,
    interrupt_check_fn: Callable[[], None] | None = None,
    overall_deadline: float,
) -> tuple[int, bytes, dict[str, str]]:
    """Retry transient network/502/503/504 errors on async job status polls up to 5x / 15s."""
    retry_deadline = min(overall_deadline, time.monotonic() + REMOTE_TRANSIENT_RETRY_DEADLINE_S)
    backoff = REMOTE_TRANSIENT_RETRY_BASE_S
    last_exc: Exception | None = None
    for attempt in range(REMOTE_TRANSIENT_RETRY_MAX):
        if interrupt_check_fn is not None:
            interrupt_check_fn()
        try:
            sc, sraw, sh = call("GET", url, None, timeout_s)
            if sc not in REMOTE_TRANSIENT_HTTP_CODES or attempt + 1 >= REMOTE_TRANSIENT_RETRY_MAX:
                return sc, sraw, sh
            last_exc = RuntimeError(f"Transient HTTP {sc} polling {url}")
        except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
            last_exc = exc
            if attempt + 1 >= REMOTE_TRANSIENT_RETRY_MAX:
                raise
        rem = retry_deadline - time.monotonic()
        if rem <= 0.0:
            if last_exc is not None:
                raise last_exc
            break
        time.sleep(min(backoff, rem))
        backoff = min(REMOTE_TRANSIENT_RETRY_MAX_S, backoff * 2.0)
    assert last_exc is not None
    raise last_exc


def _remote_post_via_async_jobs(
    url: str,
    payload: dict[str, Any],
    timeout_s: int,
    *,
    http_fn: Callable[[str, str, bytes | None, int], tuple[int, bytes, dict[str, str]]] | None = None,
    progress_fn: Callable[[int, int], None] | None = None,
    interrupt_check_fn: Callable[[], None] | None = None,
    poll_interval_s: float = REMOTE_ASYNC_POLL_S,
    payload_bytes: bytes | None = None,
    extra_headers: dict[str, str] | None = None,
) -> tuple[bytes, str]:
    """Submit via async /jobs with live ComfyUI ProgressBar + safe interrupt->/cancel forwarding (falls back to /generate)."""
    base = url.strip().rstrip("/")
    call = http_fn if http_fn is not None else _std_http_call
    if interrupt_check_fn is not None:
        interrupt_check_fn()
    body_bytes = payload_bytes if payload_bytes is not None else json.dumps(payload).encode("utf-8")
    t_poll0 = time.monotonic()
    deadline = t_poll0 + float(timeout_s)
    wait_cap_deadline = t_poll0 + max(float(timeout_s), float(MAX_REMOTE_QUEUE_WAIT_S))
    idem_key = f"comfy-{uuid.uuid4().hex}"
    code, raw, _hdrs = _post_jobs_with_idempotency_retry(
        http_fn,
        f"{base}/jobs",
        body_bytes,
        REMOTE_HTTP_OP_TIMEOUT_S,
        idempotency_key=idem_key,
        extra_headers=extra_headers,
        interrupt_check_fn=interrupt_check_fn,
        overall_deadline=deadline,
    )
    if code == HTTP_STATUS_NOT_FOUND:
        if http_fn is not None:
            sc, sraw, sh = call("POST", f"{base}/generate", body_bytes, int(timeout_s))
            if sc != HTTP_STATUS_OK:
                raise RuntimeError(
                    f"MiniMax H3 Video API HTTP {sc} at {base}/generate: {sraw.decode('utf-8', errors='replace')}"
                )
            return sraw, sh.get("x-h3-metrics") or "{}"
        return _sync_remote_post(base, payload, timeout_s, payload_bytes=body_bytes)
    if code not in (HTTP_STATUS_OK, HTTP_STATUS_ACCEPTED):
        raise RuntimeError(f"MiniMax H3 Video API HTTP {code} at {base}/jobs: {raw.decode('utf-8', errors='replace')}")
    job_id = str(json.loads(raw.decode("utf-8")).get("job_id") or "")
    if not job_id:
        raise RuntimeError(f"MiniMax H3 Video API /jobs missing job_id: {raw.decode('utf-8', errors='replace')}")

    last_step = -1
    last_max = 0
    last_log_sig: tuple[str, int, int, int] | None = None
    terminal = False
    try:
        while time.monotonic() < deadline:
            if interrupt_check_fn is not None:
                interrupt_check_fn()
            sc, sraw, _sh = _poll_get_with_transient_retry(
                call,
                f"{base}/jobs/{job_id}",
                REMOTE_HTTP_OP_TIMEOUT_S,
                interrupt_check_fn=interrupt_check_fn,
                overall_deadline=deadline,
            )
            if sc != HTTP_STATUS_OK:
                raise RuntimeError(f"MiniMax H3 Video API HTTP {sc} polling /jobs/{job_id}: {sraw.decode('utf-8', errors='replace')}")
            st_obj = json.loads(sraw.decode("utf-8"))
            status = str(st_obj.get("status") or "")
            step = int(st_obj.get("step") or 0)
            max_steps = max(1, int(st_obj.get("max_steps") or 1))
            attempt = int(st_obj.get("attempt") or 1)
            max_attempts = max(1, int(st_obj.get("max_attempts") or 1))
            stage = str(st_obj.get("stage") or status or "Working")
            if status == "queued" or stage.startswith(("Waiting", "SeedVR2 Paused")):
                deadline = min(wait_cap_deadline, time.monotonic() + float(timeout_s))
            log_sig = (stage, attempt, step, max_steps)
            if log_sig != last_log_sig:
                print(
                    f"[h3-remote] job={job_id} att {attempt}/{max_attempts} step {step}/{max_steps} ({stage})",
                    flush=True,
                )
                last_log_sig = log_sig
            if progress_fn is not None and (step != last_step or max_steps != last_max):
                progress_fn(step, max_steps)
                last_step, last_max = step, max_steps
            if status == "done":
                terminal = True
                res_deadline = max(deadline, time.monotonic() + REMOTE_TRANSIENT_RETRY_DEADLINE_S)
                rc, mp4_bytes, rhdrs = _poll_get_with_transient_retry(
                    call,
                    f"{base}/jobs/{job_id}/result?consume=1",
                    max(REMOTE_HTTP_OP_TIMEOUT_S, int(timeout_s)),
                    interrupt_check_fn=interrupt_check_fn,
                    overall_deadline=res_deadline,
                )
                if rc != HTTP_STATUS_OK:
                    raise RuntimeError(
                        f"MiniMax H3 Video API HTTP {rc} fetching /jobs/{job_id}/result: {mp4_bytes.decode('utf-8', errors='replace')}"
                    )
                return mp4_bytes, rhdrs.get("x-h3-metrics") or "{}"
            if status == "cancelled":
                terminal = True
                raise RuntimeError(f"MiniMax H3 Video job {job_id} was cancelled.")
            if status == "failed":
                terminal = True
                raise RuntimeError(f"MiniMax H3 Video job {job_id} failed: {st_obj.get('error')}")
            if poll_interval_s > 0.0:
                time.sleep(poll_interval_s)
        raise RuntimeError(f"MiniMax H3 Video job {job_id} timed out after {timeout_s}s")
    except BaseException:
        if not terminal:
            try:
                call("POST", f"{base}/jobs/{job_id}/cancel", b"{}", REMOTE_HTTP_CANCEL_TIMEOUT_S)
            except Exception as exc:
                print(f"[h3-remote] WARN: cancel request for job {job_id} failed ({exc})", flush=True)
        raise


def _sync_remote_post(
    base: str,
    payload: dict[str, Any],
    timeout_s: int,
    *,
    payload_bytes: bytes | None = None,
) -> tuple[bytes, str]:
    endpoint = base + "/generate"
    body_bytes = payload_bytes if payload_bytes is not None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=body_bytes,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=int(timeout_s)) as resp:
            mp4_bytes = resp.read()
            metrics = resp.headers.get("X-H3-Metrics") or "{}"
            return mp4_bytes, metrics
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", errors="replace")
        finally:
            exc.close()
        raise RuntimeError(f"MiniMax H3 Video API HTTP {exc.code} at {endpoint}: {body}") from exc
    except Exception as exc:
        raise RuntimeError(f"MiniMax H3 Video API request failed at {endpoint}: {exc}") from exc


def _default_remote_post(
    url: str,
    payload: dict[str, Any],
    timeout_s: int,
    *,
    payload_bytes: bytes | None = None,
    extra_headers: dict[str, str] | None = None,
) -> tuple[bytes, str]:
    pbar_box: list[Any] = [None]
    pbar_max: list[int] = [0]

    def _prog(step: int, max_steps: int) -> None:
        try:
            import comfy.utils  # type: ignore

            if pbar_box[0] is None or pbar_max[0] != max_steps:
                pbar_box[0] = comfy.utils.ProgressBar(max_steps)
                pbar_max[0] = max_steps
            pbar_box[0].update_absolute(min(step, max_steps), max_steps)
        except ImportError:
            pass
        except Exception as exc:
            print(f"[h3-remote] WARN: progress bar update failed ({exc})", flush=True)

    def _check_intr() -> None:
        try:
            import comfy.model_management as mm  # type: ignore

            fn = getattr(mm, "throw_exception_if_processing_interrupted", None)
            if callable(fn):
                fn()
        except ImportError:
            pass

    return _remote_post_via_async_jobs(
        url,
        payload,
        timeout_s,
        progress_fn=_prog,
        interrupt_check_fn=_check_intr,
        payload_bytes=payload_bytes,
        extra_headers=extra_headers,
    )


_REMOTE_POST_FN: Callable[[str, dict[str, Any], int], tuple[bytes, str]] | None = None
_REMOTE_VIDEO_WRAP_FN: Callable[[bytes], Any] | None = None


class TTMiniMaxH3GenerateRemote:
    """Pure-HTTP MiniMax H3 v3 video generator for sandboxed/remote ComfyUI instances (zero local weights)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": (REMOTE_MODE_LABELS, {"default": DEFAULT_REMOTE_MODE_LABEL}),
                "profile": (PROFILE_LABELS, {"default": DEFAULT_PROFILE_LABEL}),
                "tier": (TIER_LABELS, {"default": DEFAULT_TIER_LABEL}),
                "canvas": (CANVAS_LABELS, {"default": DEFAULT_CANVAS_LABEL}),
                "duration": (DURATION_LABELS, {"default": DEFAULT_DURATION_LABEL}),
                "seed": (
                    "INT",
                    {"default": DEFAULT_SEED, "min": 0, "max": MAX_SEED, "control_after_generate": True},
                ),
                "positive_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": (
                            "integrated_multimodal_description:\n"
                            "[Shot 1] Already in continuous motion at 0.00 seconds, cinematic 35mm film footage.\n\n"
                            "overall_soundscape:\nNatural ambient room tone. No voices, no speech.\n\n"
                            "non_diegetic_music:\nN/A"
                        ),
                    },
                ),
            },
            "optional": {
                "negative_prompt": ("STRING", {"multiline": True, "default": CINEMA_NEGATIVE_BASE}),
                "first_frame": ("IMAGE", {"tooltip": "First keyframe (<Picture 1>) for fl2va mode."}),
                "last_frame": ("IMAGE", {"tooltip": "Optional ending keyframe (<Picture 2>) for fl2va mode."}),
                "ref_image_1": ("IMAGE", {"tooltip": "Primary Hero Face (<Picture 1>) for ref2va mode (accepts ImageBatch)."}),
                "ref_image_2": ("IMAGE", {"tooltip": "Optional Ref 2 (<Picture 2>) for ref2va mode."}),
                "ref_image_3": ("IMAGE", {"tooltip": "Optional Ref 3 (<Picture 3>) for ref2va mode."}),
                "ref_image_4": ("IMAGE", {"tooltip": "Optional Ref 4 (<Picture 4>) for ref2va mode."}),
                "ref_image_5": ("IMAGE", {"tooltip": "Optional Ref 5 (<Picture 5>) for ref2va mode."}),
                "ref_image_6": ("IMAGE", {"tooltip": "Optional Ref 6 (<Picture 6>) for ref2va mode."}),
                "ref_image_7": ("IMAGE", {"tooltip": "Optional Ref 7 (<Picture 7>) for ref2va mode."}),
                "ref_image_8": ("IMAGE", {"tooltip": "Optional Ref 8 (<Picture 8>) for ref2va mode."}),
                "ref_image_9": ("IMAGE", {"tooltip": "Optional Ref 9 (<Picture 9>) for ref2va mode."}),
                "ref_video_1": ("VIDEO", {"tooltip": "Optional Blender/reference video (<Video 1>, 17k+5 frames) for ref2va."}),
                "ref_video_2": ("VIDEO", {"tooltip": "Optional Blender/reference video (<Video 2>, 17k+5 frames) for ref2va."}),
                "ref_video_3": ("VIDEO", {"tooltip": "Optional Blender/reference video (<Video 3>, 17k+5 frames) for ref2va."}),
                "ref_audio_1": ("AUDIO", {"tooltip": "Optional reference audio (<Audio 1>) for ref2va."}),
                "ref_audio_2": ("AUDIO", {"tooltip": "Optional reference audio (<Audio 2>) for ref2va."}),
                "ref_audio_3": ("AUDIO", {"tooltip": "Optional reference audio (<Audio 3>) for ref2va."}),
                "ref_image_size": (REF_IMAGE_SIZE_OPTIONS, {"default": "match"}),
                "custom_width": (
                    "INT",
                    {"default": DEFAULT_CUSTOM_W, "min": MIN_DIM_PX, "max": MAX_DIM_PX, "step": CANVAS_MULTIPLE},
                ),
                "custom_height": (
                    "INT",
                    {"default": DEFAULT_CUSTOM_H, "min": MIN_DIM_PX, "max": MAX_DIM_PX, "step": CANVAS_MULTIPLE},
                ),
                "custom_frames": (
                    "INT",
                    {"default": DEFAULT_CUSTOM_FRAMES, "min": MIN_FRAMES, "max": MAX_FRAMES, "step": FRAME_GRID_STEP},
                ),
                "steps_override": ("INT", {"default": 0, "min": 0, "max": MAX_STEPS}),
                "cfg_video_override": (
                    "FLOAT",
                    {"default": MIN_OVERRIDE_DISABLE, "min": MIN_OVERRIDE_DISABLE, "max": MAX_CFG, "step": CFG_STEP},
                ),
                "eta_override": (
                    "FLOAT",
                    {"default": ETA_OVERRIDE_DISABLE, "min": ETA_MIN, "max": ETA_MAX, "step": ETA_STEP},
                ),
                "server_url": ("STRING", {"default": DEFAULT_REMOTE_API_URL}),
                "timeout_s": (
                    "INT",
                    {
                        "default": DEFAULT_REMOTE_TIMEOUT_S,
                        "min": MIN_REMOTE_TIMEOUT_S,
                        "max": MAX_REMOTE_TIMEOUT_S,
                        "step": REMOTE_TIMEOUT_STEP_S,
                    },
                ),
                "quality_gate": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Per-frame quality gate on >=39f clips: auto-retries bad seeds up to max_retries times.",
                    },
                ),
                "max_retries": (
                    "INT",
                    {
                        "default": QUALITY_GATE_MAX_RETRIES,
                        "min": 0,
                        "max": QUALITY_GATE_MAX_RETRIES,
                        "tooltip": "Maximum new-seed retries when quality_gate detects a defect (0..3).",
                    },
                ),
                "cfg_audio_override": (
                    "FLOAT",
                    {
                        "default": CFG_AUDIO_OVERRIDE_DISABLE,
                        "min": CFG_AUDIO_OVERRIDE_DISABLE,
                        "max": MAX_CFG,
                        "step": CFG_STEP,
                        "tooltip": "-1.0 (or 0.0) uses tier default (2.5 APG). Positive values override audio guidance scale.",
                    },
                ),
                "audio_mode": (
                    AUDIO_MODE_OPTIONS,
                    {
                        "default": AUDIO_MODE_OPTIONS[0],
                        "tooltip": "inherit uses the video guider (APG default); apg or cfg overrides audio guidance mode.",
                    },
                ),
                "normalize_lufs": (
                    "FLOAT",
                    {
                        "default": REMOTE_DEFAULT_LUFS,
                        "min": REMOTE_MIN_LUFS,
                        "max": REMOTE_MAX_LUFS,
                        "step": REMOTE_LUFS_STEP,
                        "tooltip": "Optional ITU-R BS.1770-4 loudness normalization (0.0 = off, -16.0 = broadcast stereo with -1 dBTP ceiling).",
                    },
                ),
                "shift_video_override": (
                    "FLOAT",
                    {
                        "default": MIN_OVERRIDE_DISABLE,
                        "min": MIN_OVERRIDE_DISABLE,
                        "max": MAX_SHIFT,
                        "step": SHIFT_STEP,
                        "tooltip": "0.0 = use locked tier shift_video (8.0 for Fast-48s 10st; 12.0 for 12st/16st).",
                    },
                ),
                "batch_id": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional batch tag shared across videos and images for one-click Priority targeting.",
                    },
                ),
                "lora_name": (
                    _discover_remote_lora_choices(),
                    {
                        "default": DEFAULT_LORA_NONE_LABEL,
                        "tooltip": "Optional runtime project LoRA ID from GET /v1/loras (or 'None (Main Model)' for Main weights).",
                    },
                ),
                "lora_scale": (
                    "FLOAT",
                    {
                        "default": DEFAULT_LORA_SCALE,
                        "min": LORA_SCALE_MIN,
                        "max": LORA_SCALE_MAX,
                        "step": LORA_SCALE_STEP,
                        "tooltip": "Runtime LoRA merge scale in [-4.0, 4.0] (1.0 default).",
                    },
                ),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, lora_name: Any = DEFAULT_LORA_NONE_LABEL, **_kwargs: Any) -> bool | str:
        return _validate_lora_name_input(lora_name)

    RETURN_TYPES = ("VIDEO", "STRING")
    RETURN_NAMES = ("video", "metrics_json")
    FUNCTION = "generate"
    CATEGORY = "Tenstorrent/MiniMaxH3"

    def generate(
        self,
        mode: str,
        profile: str,
        tier: str,
        canvas: str,
        duration: str,
        seed: int,
        positive_prompt: str,
        negative_prompt: str = CINEMA_NEGATIVE_BASE,
        first_frame=None,
        last_frame=None,
        ref_image_1=None,
        ref_image_2=None,
        ref_image_3=None,
        ref_image_4=None,
        ref_image_5=None,
        ref_image_6=None,
        ref_image_7=None,
        ref_image_8=None,
        ref_image_9=None,
        ref_video_1=None,
        ref_video_2=None,
        ref_video_3=None,
        ref_audio_1=None,
        ref_audio_2=None,
        ref_audio_3=None,
        ref_image_size: str = "match",
        custom_width: int = DEFAULT_CUSTOM_W,
        custom_height: int = DEFAULT_CUSTOM_H,
        custom_frames: int = DEFAULT_CUSTOM_FRAMES,
        steps_override: int = 0,
        cfg_video_override: float = MIN_OVERRIDE_DISABLE,
        eta_override: float = ETA_OVERRIDE_DISABLE,
        server_url: str = DEFAULT_REMOTE_API_URL,
        timeout_s: int = DEFAULT_REMOTE_TIMEOUT_S,
        quality_gate: bool = True,
        max_retries: int = QUALITY_GATE_MAX_RETRIES,
        cfg_audio_override: float = CFG_AUDIO_OVERRIDE_DISABLE,
        audio_mode: str = "inherit",
        normalize_lufs: float = REMOTE_DEFAULT_LUFS,
        shift_video_override: float = MIN_OVERRIDE_DISABLE,
        batch_id: str = "",
        lora_name: str = DEFAULT_LORA_NONE_LABEL,
        lora_scale: float = DEFAULT_LORA_SCALE,
    ):
        lora_id = _normalize_lora_name(lora_name)
        lora_scale_val = _validate_lora_scale(lora_scale)
        mode_key = resolve_remote_mode_key(mode)
        profile_key = resolve_profile_key(profile)
        tier_spec = resolve_tier(tier)
        width, height = resolve_canvas(canvas, custom_width, custom_height)
        length = resolve_duration(duration, custom_frames)

        has_kf = first_frame is not None or last_frame is not None
        has_refs = any(
            x is not None
            for x in (
                ref_image_1, ref_image_2, ref_image_3, ref_image_4, ref_image_5,
                ref_image_6, ref_image_7, ref_image_8, ref_image_9,
                ref_video_1, ref_video_2, ref_video_3,
                ref_audio_1, ref_audio_2, ref_audio_3,
            )
        )
        if mode_key == "t2va" and (has_kf or has_refs):
            raise ValueError("t2va mode does not use keyframes or reference media; switch mode to fl2va or ref2va.")
        if mode_key == "fl2va" and has_refs:
            raise ValueError("fl2va mode uses first_frame/last_frame, not ref_image_*/ref_video_*/ref_audio_*; switch mode to ref2va.")
        if mode_key == "ref2va" and has_kf:
            raise ValueError("ref2va mode uses ref_image_1..9, not first_frame/last_frame; switch mode to fl2va or wire into ref_image_1.")

        ca_raw = float(cfg_audio_override)
        if not math.isfinite(ca_raw) or ca_raw < CFG_AUDIO_OVERRIDE_DISABLE or ca_raw > MAX_CFG:
            raise ValueError(
                f"cfg_audio_override must be finite and in [{CFG_AUDIO_OVERRIDE_DISABLE}, {MAX_CFG}], got {cfg_audio_override!r}"
            )
        am = str(audio_mode).strip().lower()
        if am not in VALID_AUDIO_MODES:
            raise ValueError(f"audio_mode must be one of {sorted(VALID_AUDIO_MODES)}, got {audio_mode!r}")
        lufs_val = float(normalize_lufs)
        if not math.isfinite(lufs_val) or lufs_val < REMOTE_MIN_LUFS or lufs_val > REMOTE_MAX_LUFS:
            raise ValueError(
                f"normalize_lufs must be finite and in [{REMOTE_MIN_LUFS}, {REMOTE_MAX_LUFS}], got {normalize_lufs!r}"
            )
        sv_raw = float(shift_video_override)
        if not math.isfinite(sv_raw) or sv_raw < 0.0 or sv_raw > MAX_SHIFT:
            raise ValueError(
                f"shift_video_override must be finite and in [0.0, {MAX_SHIFT}], got {shift_video_override!r}"
            )

        payload: dict[str, Any] = {
            "mode": mode_key,
            "profile": profile_key,
            "tier": tier_spec.key,
            "width": width,
            "height": height,
            "length": length,
            "seed": int(seed),
            "positive_prompt": positive_prompt,
            "negative_prompt": negative_prompt,
            "ref_image_size": ref_image_size,
            "steps_override": int(steps_override),
            "cfg_video_override": float(cfg_video_override),
            "eta_override": float(eta_override),
            "quality_gate": bool(quality_gate) if length >= QUALITY_GATE_REMOTE_MIN_FRAMES else False,
            "max_retries": max(0, min(QUALITY_GATE_MAX_RETRIES, int(max_retries))),
            "cfg_audio_override": ca_raw,
            "audio_mode": am,
            "normalize_lufs": lufs_val,
            "lora_name": lora_id,
            "lora_scale": (DEFAULT_LORA_SCALE if not lora_id else lora_scale_val),
        }
        if sv_raw > 0.0:
            payload["shift_video_override"] = sv_raw
        if isinstance(batch_id, str) and batch_id.strip():
            payload["batch_id"] = batch_id.strip()

        if mode_key == "fl2va":
            if first_frame is not None:
                ff_list = _tensor_frames_to_png_b64_list(first_frame, max_items=1)
                if not ff_list:
                    raise ValueError("first_frame IMAGE tensor batch is empty")
                payload["first_frame_b64"] = ff_list[0]
            if last_frame is not None:
                lf_list = _tensor_frames_to_png_b64_list(last_frame, max_items=1)
                if not lf_list:
                    raise ValueError("last_frame IMAGE tensor batch is empty")
                payload["last_frame_b64"] = lf_list[0]
        elif mode_key == "ref2va":
            ref_imgs: list[str] = []
            for img in (
                ref_image_1,
                ref_image_2,
                ref_image_3,
                ref_image_4,
                ref_image_5,
                ref_image_6,
                ref_image_7,
                ref_image_8,
                ref_image_9,
            ):
                if img is not None and len(ref_imgs) < MAX_REMOTE_REFS:
                    ref_imgs.extend(_tensor_frames_to_png_b64_list(img, max_items=MAX_REMOTE_REFS - len(ref_imgs)))
            if ref_imgs:
                payload["ref_images_b64"] = ref_imgs
            ref_vids = [_video_input_to_b64(v) for v in (ref_video_1, ref_video_2, ref_video_3) if v is not None]
            if ref_vids:
                payload["ref_videos_b64"] = ref_vids[:REMOTE_MAX_VIDEOS]
            ref_auds = [_audio_input_to_wav_b64(a) for a in (ref_audio_1, ref_audio_2, ref_audio_3) if a is not None]
            if ref_auds:
                payload["ref_audios_b64"] = ref_auds[:REMOTE_MAX_AUDIOS]

        body_bytes = json.dumps(payload).encode("utf-8")
        est_bytes = len(body_bytes)
        if est_bytes > REMOTE_MAX_PAYLOAD_BYTES:
            raise ValueError(
                f"Encoded remote video payload ({est_bytes} B) exceeds gateway limit {REMOTE_MAX_PAYLOAD_BYTES} B; "
                "trim reference video length or reduce ref image resolution."
            )

        wrap_fn = _REMOTE_VIDEO_WRAP_FN if _REMOTE_VIDEO_WRAP_FN is not None else _mp4_bytes_to_comfy_video
        if _REMOTE_POST_FN is not None:
            mp4_bytes, metrics_json = _REMOTE_POST_FN(server_url, payload, int(timeout_s))
        else:
            mp4_bytes, metrics_json = _default_remote_post(
                server_url, payload, int(timeout_s), payload_bytes=body_bytes
            )
        return (wrap_fn(mp4_bytes), metrics_json)


# --- MiniMax-H3-Image (16-Ref, 4-16 MP, :8199) Constants & Node ---
DEFAULT_IMAGE_API_URL = "http://127.0.0.1:8199"
MAX_IMAGE_REFS = 16
IMAGE_MIN_DIM_PX = 512
IMAGE_MAX_DIM_PX = 5472
IMAGE_DEFAULT_DIM_PX = 2048
IMAGE_DEFAULT_STEPS = 6
IMAGE_MIN_STEPS = 1
IMAGE_MAX_STEPS = 12
IMAGE_DEFAULT_TIMEOUT_S = 300
IMAGE_MIN_TIMEOUT_S = 15
IMAGE_MAX_TIMEOUT_S = 900
IMAGE_TIMEOUT_STEP_S = 15

IMAGE_SIZE_TABLE: tuple[tuple[str | None, str], ...] = (
    ("2048x2048", "2048x2048 · 4 MP Square (1:1 · ~2s) [Default]"),
    ("4096x4096", "4096x4096 · 16 MP Ultra Square (1:1 · ~7s)"),
    ("2048x1120", "2048x1120 · 2.3 MP Cinema 16:9 (~2.5s)"),
    ("2752x1536", "2752x1536 · 4 MP Cinema 16:9"),
    ("5472x3072", "5472x3072 · 16 MP Cinema 16:9"),
    ("1536x2752", "1536x2752 · 4 MP Portrait 9:16"),
    ("3072x5472", "3072x5472 · 16 MP Portrait 9:16"),
    (None, "Auto (Match Ref 1 Aspect)"),
    ("custom", "Custom (use custom_width & custom_height below)"),
)
IMAGE_SIZE_LABELS = [label for _, label in IMAGE_SIZE_TABLE]
IMAGE_SIZE_LABEL_TO_VAL = {label: val for val, label in IMAGE_SIZE_TABLE}
DEFAULT_IMAGE_SIZE_LABEL = IMAGE_SIZE_LABELS[0]

IMAGE_DEFAULT_MIN_AREA = 2048 * 2048
IMAGE_MIN_AREA_TABLE: tuple[tuple[int, str], ...] = (
    (IMAGE_DEFAULT_MIN_AREA, "4 MP (2048x2048) [Default]"),
    (4096 * 4096, "16 MP (4096x4096)"),
    (1024 * 1024, "1 MP (1024x1024)"),
)
IMAGE_MIN_AREA_LABELS = [label for _, label in IMAGE_MIN_AREA_TABLE]
IMAGE_MIN_AREA_LABEL_TO_VAL = {label: val for val, label in IMAGE_MIN_AREA_TABLE}
DEFAULT_IMAGE_MIN_AREA_LABEL = IMAGE_MIN_AREA_LABELS[0]


def resolve_image_size(size_preset: str, custom_width: int, custom_height: int) -> str | None:
    val = IMAGE_SIZE_LABEL_TO_VAL.get(size_preset, size_preset)
    if val is None or val == "auto":
        return None
    if val == "custom":
        w = max(IMAGE_MIN_DIM_PX, min(IMAGE_MAX_DIM_PX, int(round(int(custom_width) / CANVAS_MULTIPLE)) * CANVAS_MULTIPLE))
        h = max(IMAGE_MIN_DIM_PX, min(IMAGE_MAX_DIM_PX, int(round(int(custom_height) / CANVAS_MULTIPLE)) * CANVAS_MULTIPLE))
        return f"{w}x{h}"
    return str(val)


IMAGE_ASYNC_POLL_INIT_S = 0.15
IMAGE_ASYNC_POLL_MAX_S = 0.35
IMAGE_ASYNC_POLL_STEP_S = 0.05
IMAGE_ASYNC_POLL_S = IMAGE_ASYNC_POLL_INIT_S
POLL_FLOAT_EPS = 1e-9
IMAGE_REF_MAX_SHORT_EDGE_TABLE: tuple[tuple[int, str], ...] = (
    (0, "Auto"),
    (1024, "1024"),
    (1536, "1536"),
    (2048, "2048"),
)
IMAGE_REF_MAX_SHORT_EDGE_LABELS = [label for _, label in IMAGE_REF_MAX_SHORT_EDGE_TABLE]
IMAGE_REF_MAX_SHORT_EDGE_LABEL_TO_VAL = {label: val for val, label in IMAGE_REF_MAX_SHORT_EDGE_TABLE}
DEFAULT_IMAGE_REF_MAX_SHORT_EDGE_LABEL = IMAGE_REF_MAX_SHORT_EDGE_LABELS[0]


def resolve_image_ref_max_short_edge(val: Any) -> int:
    if isinstance(val, bool):
        raise ValueError(f"Invalid ref_max_short_edge: {val!r}")
    if val is None:
        return 0
    s = str(val).strip()
    if s in IMAGE_REF_MAX_SHORT_EDGE_LABEL_TO_VAL:
        return IMAGE_REF_MAX_SHORT_EDGE_LABEL_TO_VAL[s]
    if s.lower() == "auto" or s == "":
        return 0
    return int(s)


def _sync_image_post(endpoint: str, payload: dict[str, Any], timeout_s: int) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(endpoint)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"MiniMax-H3-Image server_url must use http:// or https://, got {endpoint!r}")
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=int(timeout_s)) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", errors="replace")
        finally:
            exc.close()
        raise RuntimeError(f"MiniMax-H3-Image HTTP {exc.code} at {endpoint}: {body}") from exc
    except Exception as exc:
        raise RuntimeError(f"MiniMax-H3-Image request failed at {endpoint}: {exc}") from exc


IMAGE_SUBMIT_RETRY_HTTP_CODES = frozenset({503})


def _post_image_jobs_with_transient_retry(
    call: Callable[[str, str, bytes | None, int], tuple[int, bytes, dict[str, str]]],
    url: str,
    body_bytes: bytes,
    timeout_s: int,
    *,
    interrupt_check_fn: Callable[[], None] | None = None,
    overall_deadline: float,
) -> tuple[int, bytes, dict[str, str]]:
    """Retry ONLY pre-acceptance errors (HTTP 503 or ConnectionRefusedError) on POST /v1/images/jobs."""
    retry_deadline = min(overall_deadline, time.monotonic() + REMOTE_TRANSIENT_RETRY_DEADLINE_S)
    backoff = REMOTE_TRANSIENT_RETRY_BASE_S
    last_exc: Exception | None = None
    for attempt in range(REMOTE_TRANSIENT_RETRY_MAX):
        if interrupt_check_fn is not None:
            interrupt_check_fn()
        try:
            sc, sraw, sh = call("POST", url, body_bytes, timeout_s)
            if sc not in IMAGE_SUBMIT_RETRY_HTTP_CODES or attempt + 1 >= REMOTE_TRANSIENT_RETRY_MAX:
                return sc, sraw, sh
            last_exc = RuntimeError(f"Transient HTTP {sc} submitting {url}")
        except (ConnectionRefusedError, urllib.error.URLError) as exc:
            if isinstance(exc, urllib.error.URLError) and not isinstance(getattr(exc, "reason", None), ConnectionRefusedError):
                raise
            last_exc = exc
            if attempt + 1 >= REMOTE_TRANSIENT_RETRY_MAX:
                raise
        rem = retry_deadline - time.monotonic()
        if rem <= 0.0:
            if last_exc is not None:
                raise last_exc
            break
        time.sleep(min(backoff, rem))
        backoff = min(REMOTE_TRANSIENT_RETRY_MAX_S, backoff * 2.0)
    assert last_exc is not None
    raise last_exc


def _image_post_via_async_jobs(
    endpoint: str,
    payload: dict[str, Any],
    timeout_s: int,
    *,
    http_fn: Callable[[str, str, bytes | None, int], tuple[int, bytes, dict[str, str]]] | None = None,
    progress_fn: Callable[[int, int], None] | None = None,
    interrupt_check_fn: Callable[[], None] | None = None,
    poll_interval_s: float = IMAGE_ASYNC_POLL_S,
) -> dict[str, Any]:
    """Submit :8199 image job via /v1/images/jobs with live ProgressBar + interrupt->cancel (404 falls back to sync)."""
    parsed = urllib.parse.urlparse(endpoint)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"MiniMax-H3-Image server_url must use http:// or https://, got {endpoint!r}")
    base = f"{parsed.scheme}://{parsed.netloc}"
    call = http_fn if http_fn is not None else _std_http_call
    if interrupt_check_fn is not None:
        interrupt_check_fn()
    t_sub0 = time.monotonic()
    body_bytes = json.dumps(payload).encode("utf-8")
    code, raw, _hdrs = _post_image_jobs_with_transient_retry(
        call,
        f"{base}/v1/images/jobs",
        body_bytes,
        REMOTE_HTTP_OP_TIMEOUT_S,
        interrupt_check_fn=interrupt_check_fn,
        overall_deadline=t_sub0 + float(timeout_s),
    )
    if code == HTTP_STATUS_NOT_FOUND:
        if http_fn is not None:
            sc, sraw, _sh = call("POST", endpoint, body_bytes, int(timeout_s))
            if sc != HTTP_STATUS_OK:
                raise RuntimeError(f"MiniMax-H3-Image HTTP {sc} at {endpoint}: {sraw.decode('utf-8', errors='replace')}")
            return json.loads(sraw.decode("utf-8"))
        return _sync_image_post(endpoint, payload, timeout_s)
    if code not in (HTTP_STATUS_OK, HTTP_STATUS_ACCEPTED):
        raise RuntimeError(f"MiniMax-H3-Image HTTP {code} at {base}/v1/images/jobs: {raw.decode('utf-8', errors='replace')}")
    job_id = str(json.loads(raw.decode("utf-8")).get("job_id") or "")
    if not job_id:
        raise RuntimeError(f"MiniMax-H3-Image /v1/images/jobs missing job_id: {raw.decode('utf-8', errors='replace')}")

    t_ipoll0 = time.monotonic()
    deadline = t_ipoll0 + float(timeout_s)
    wait_cap_deadline = t_ipoll0 + max(float(timeout_s), float(MAX_REMOTE_QUEUE_WAIT_S))
    last_step = -1
    last_max = 0
    last_log_sig: tuple[str, int, int] | None = None
    cur_poll_s = float(poll_interval_s)
    ramp_poll = abs(cur_poll_s - IMAGE_ASYNC_POLL_INIT_S) < POLL_FLOAT_EPS
    terminal = False
    try:
        while time.monotonic() < deadline:
            if interrupt_check_fn is not None:
                interrupt_check_fn()
            sc, sraw, _sh = _poll_get_with_transient_retry(
                call,
                f"{base}/v1/images/jobs/{job_id}",
                REMOTE_HTTP_OP_TIMEOUT_S,
                interrupt_check_fn=interrupt_check_fn,
                overall_deadline=deadline,
            )
            if sc != HTTP_STATUS_OK:
                raise RuntimeError(
                    f"MiniMax-H3-Image HTTP {sc} polling /v1/images/jobs/{job_id}: {sraw.decode('utf-8', errors='replace')}"
                )
            st_obj = json.loads(sraw.decode("utf-8"))
            status = str(st_obj.get("status") or "")
            if status == "queued":
                deadline = min(wait_cap_deadline, time.monotonic() + float(timeout_s))
            step = int(st_obj.get("overall_step", st_obj.get("step", 0)) or 0)
            max_steps = max(1, int(st_obj.get("overall_max_steps", st_obj.get("max_steps", 1)) or 1))
            img_i = int(st_obj.get("image_index", 1) or 1)
            batch_n = int(st_obj.get("batch_count", 1) or 1)
            local_step = int(st_obj.get("step", step) or 0)
            local_max = max(1, int(st_obj.get("max_steps", max_steps) or 1))
            stage = str(st_obj.get("stage") or status or "Working")
            log_sig = (stage, img_i, local_step)
            if log_sig != last_log_sig:
                print(
                    f"[h3-image] job={job_id} img {img_i}/{batch_n} step {local_step}/{local_max} ({stage})",
                    flush=True,
                )
                last_log_sig = log_sig
            if progress_fn is not None and (step != last_step or max_steps != last_max):
                progress_fn(step, max_steps)
                last_step, last_max = step, max_steps
            if status == "done":
                terminal = True
                res_deadline = max(deadline, time.monotonic() + REMOTE_TRANSIENT_RETRY_DEADLINE_S)
                rc, rraw, _rh = _poll_get_with_transient_retry(
                    call,
                    f"{base}/v1/images/jobs/{job_id}/result",
                    max(REMOTE_HTTP_OP_TIMEOUT_S, int(timeout_s)),
                    interrupt_check_fn=interrupt_check_fn,
                    overall_deadline=res_deadline,
                )
                if rc != HTTP_STATUS_OK:
                    raise RuntimeError(
                        f"MiniMax-H3-Image HTTP {rc} fetching /v1/images/jobs/{job_id}/result: {rraw.decode('utf-8', errors='replace')}"
                    )
                return json.loads(rraw.decode("utf-8"))
            if status == "cancelled":
                terminal = True
                raise RuntimeError(f"MiniMax-H3-Image job {job_id} was cancelled.")
            if status == "failed":
                terminal = True
                raise RuntimeError(f"MiniMax-H3-Image job {job_id} failed: {st_obj.get('error')}")
            if cur_poll_s > 0.0:
                time.sleep(cur_poll_s)
                if ramp_poll and cur_poll_s < IMAGE_ASYNC_POLL_MAX_S:
                    cur_poll_s = min(IMAGE_ASYNC_POLL_MAX_S, cur_poll_s + IMAGE_ASYNC_POLL_STEP_S)
        raise RuntimeError(f"MiniMax-H3-Image job {job_id} timed out after {timeout_s}s")
    except BaseException:
        if not terminal:
            try:
                call("POST", f"{base}/v1/images/jobs/{job_id}/cancel", b"{}", REMOTE_HTTP_CANCEL_TIMEOUT_S)
            except Exception as exc:
                print(f"[h3-image] WARN: cancel request for job {job_id} failed ({exc})", flush=True)
        raise


DEFAULT_OWNER_TOKEN_FILE = str(Path.home() / ".config" / "h3-video-api" / "owner.token")
OWNER_TOKEN_HEADER = "X-H3-Owner-Token"
MAX_OWNER_TOKEN_BYTES = 256
STACK_HEALTH_PROBE_TIMEOUT_S = 2.0
STACK_SWITCH_DEFAULT_TIMEOUT_S = 180
STACK_SWITCH_CLIENT_MARGIN_S = 15
STACK_SWITCH_INTR_POLL_S = 0.25
STACK_SWITCH_MIN_TIMEOUT_S = 15
STACK_SWITCH_MAX_TIMEOUT_S = 600
STACK_SWITCH_TIMEOUT_STEP_S = 15
LOCAL_IMAGE_BACKEND_PORT = 8199
LOCAL_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
H3_IMAGE_HEALTH_SERVICE = "minimax-h3-image-4p150"
STACK_SWITCH_TARGETS = ["status", "h3image", "flux3"]
VALID_STACK_SWITCH_TARGETS = frozenset(STACK_SWITCH_TARGETS)
STACK_ERROR_PREVIEW_CHARS = 300
_STACK_HTTP_FN: Callable[..., tuple[int, bytes, dict[str, str]]] | None = None


def _std_stack_http_call(
    method: str,
    url: str,
    body: bytes | None = None,
    timeout_s: float = REMOTE_HTTP_OP_TIMEOUT_S,
    headers: dict[str, str] | None = None,
) -> tuple[int, bytes, dict[str, str]]:
    hdrs: dict[str, str] = {}
    if body is not None:
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=body, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            return int(resp.status), resp.read(), {k.lower(): v for k, v in resp.headers.items()}
    except urllib.error.HTTPError as exc:
        try:
            body_err = exc.read()
            hdrs_err = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else ())}
        finally:
            exc.close()
        return int(exc.code), body_err, hdrs_err


def _is_local_8199_url(server_url: str) -> bool:
    parsed = urllib.parse.urlparse(server_url.strip())
    if parsed.scheme != "http" or parsed.port != LOCAL_IMAGE_BACKEND_PORT:
        return False
    host = (parsed.hostname or "").strip().lower()
    if not host or host in ("0.0.0.0", "::"):
        return False
    if host in LOCAL_LOOPBACK_HOSTS:
        return True
    env_hosts: set[str] = set()
    comfy_listen = (os.environ.get("COMFY_LISTEN") or "").strip().lower()
    if comfy_listen and comfy_listen not in ("0.0.0.0", "::"):
        env_hosts.add(comfy_listen)
    for item in (os.environ.get("H3_STACK_LOCAL_HOSTS") or "").split(","):
        cleaned = item.strip().lower()
        if cleaned and cleaned not in ("0.0.0.0", "::"):
            env_hosts.add(cleaned)
    if host in env_hosts:
        return True
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        return False
    if ip_obj.is_unspecified or ip_obj.is_multicast:
        return False
    fam = socket.AF_INET6 if isinstance(ip_obj, ipaddress.IPv6Address) else socket.AF_INET
    s = socket.socket(fam, socket.SOCK_DGRAM)
    try:
        s.bind((str(ip_obj), 0))
        return True
    except OSError:
        return False
    finally:
        s.close()


def _get_current_comfy_prompt_id() -> str | None:
    try:
        from comfy_execution.utils import current_prompt_id, get_executing_context  # type: ignore

        pid = current_prompt_id.get()
        if pid:
            return str(pid)
        ctx = get_executing_context()
        if ctx is not None and getattr(ctx, "prompt_id", None):
            return str(ctx.prompt_id)
    except Exception:
        pass
    try:
        import server  # type: ignore

        inst = getattr(server, "PromptServer", None)
        inst = getattr(inst, "instance", None) if inst is not None else None
        pid = getattr(inst, "last_prompt_id", None) if inst is not None else None
        if pid:
            return str(pid)
    except Exception:
        pass
    return None


def _read_owner_token() -> str | None:
    tok_path = (os.environ.get("H3_OWNER_TOKEN_FILE") or DEFAULT_OWNER_TOKEN_FILE).strip()
    if not tok_path:
        return None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(tok_path, flags)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_OWNER_TOKEN_BYTES:
            os.close(fd)
            fd = -1
            return None
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            fd = -1
            tok = fh.read(MAX_OWNER_TOKEN_BYTES + 1).strip()
        return tok or None
    except OSError:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        return None


def _format_stack_http_error(code: int, raw: bytes, target: str) -> str:
    txt = raw.decode("utf-8", errors="replace").strip()
    detail = txt[:STACK_ERROR_PREVIEW_CHARS]
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            detail = str(obj.get("error") or detail)
            if obj.get("retry_after_s") is not None and "retry" not in detail.lower():
                detail = f"{detail} (retry_after_s={obj['retry_after_s']})"
    except Exception:
        pass
    return f"Cannot switch host stack to {target!r} (HTTP {code}): {detail}"


def _is_loopback_http_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url.strip())
    host = (parsed.hostname or "").strip().lower()
    return parsed.scheme == "http" and host in LOCAL_LOOPBACK_HOSTS


def _build_stack_switch_request(target_stack: str, api_base: str) -> tuple[dict[str, Any], dict[str, str]]:
    payload: dict[str, Any] = {"stack": target_stack}
    headers: dict[str, str] = {}
    if _is_loopback_http_url(api_base):
        tok = _read_owner_token()
        if tok:
            headers[OWNER_TOKEN_HEADER] = tok
            pid = _get_current_comfy_prompt_id()
            if pid:
                payload["caller_prompt_id"] = pid
    return payload, headers


def _is_probe_timeout_exc(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, (TimeoutError, socket.timeout)):
        return True
    return False


def _ensure_local_image_stack(
    server_url: str,
    *,
    stack_api_url: str | None = None,
    switch_timeout_s: int = STACK_SWITCH_DEFAULT_TIMEOUT_S,
    http_fn: Callable[..., tuple[int, bytes, dict[str, str]]] | None = None,
) -> None:
    """Auto-switch local :8199 to h3image via :8197/stack when serving FLUX 3 or down (no-op for remote URLs)."""
    if not _is_local_8199_url(server_url):
        return
    parsed = urllib.parse.urlparse(server_url.strip())
    base_8199 = f"{parsed.scheme}://{parsed.netloc}"
    call = http_fn if http_fn is not None else (_STACK_HTTP_FN if _STACK_HTTP_FN is not None else _std_stack_http_call)
    try:
        code, raw, _hdrs = call("GET", f"{base_8199}/health", None, STACK_HEALTH_PROBE_TIMEOUT_S, None)
        if code == HTTP_STATUS_OK:
            obj = json.loads(raw.decode("utf-8"))
            if isinstance(obj, dict) and obj.get("ok") is True and obj.get("service") == H3_IMAGE_HEALTH_SERVICE:
                return
    except Exception as exc:
        if _is_probe_timeout_exc(exc):
            raise RuntimeError(
                f"Timed out probing {base_8199}/health (backend may be busy); refusing automatic stack switch."
            ) from exc

    api_base = (stack_api_url or os.environ.get("H3_VIDEO_SERVER_URL") or DEFAULT_REMOTE_API_URL).strip().rstrip("/")
    print("[tt-h3-stack] Switching host stack -> h3image (~25-60s)...", flush=True)
    payload, headers = _build_stack_switch_request("h3image", api_base)
    try:
        sc, sraw, _sh = call(
            "POST",
            f"{api_base}/stack",
            json.dumps(payload).encode("utf-8"),
            int(switch_timeout_s) + STACK_SWITCH_CLIENT_MARGIN_S,
            headers,
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to contact stack switch gateway at {api_base}/stack: {exc}") from exc
    if sc != HTTP_STATUS_OK:
        raise RuntimeError(_format_stack_http_error(sc, sraw, "h3image"))
    try:
        resp = json.loads(sraw.decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Invalid JSON from {api_base}/stack: {exc}") from exc
    if not isinstance(resp, dict) or not resp.get("ok"):
        raise RuntimeError(_format_stack_http_error(sc, sraw, "h3image"))
    if resp.get("switched"):
        _reset_local_card_client_state()
    print(f"[tt-h3-stack] Stack ready: h3image ({resp.get('elapsed_s', 0.0)}s)", flush=True)


def _default_image_post(endpoint: str, payload: dict[str, Any], timeout_s: int) -> dict[str, Any]:
    _ensure_local_image_stack(endpoint, switch_timeout_s=max(STACK_SWITCH_DEFAULT_TIMEOUT_S, int(timeout_s)))
    pbar_box: list[Any] = [None]
    pbar_max: list[int] = [0]

    def _prog(step: int, max_steps: int) -> None:
        try:
            import comfy.utils  # type: ignore

            if pbar_box[0] is None or pbar_max[0] != max_steps:
                pbar_box[0] = comfy.utils.ProgressBar(max_steps)
                pbar_max[0] = max_steps
            pbar_box[0].update_absolute(min(step, max_steps), max_steps)
        except ImportError:
            pass
        except Exception as exc:
            print(f"[h3-remote] WARN: progress bar update failed ({exc})", flush=True)

    def _check_intr() -> None:
        try:
            import comfy.model_management as mm  # type: ignore

            fn = getattr(mm, "throw_exception_if_processing_interrupted", None)
            if callable(fn):
                fn()
        except ImportError:
            pass

    return _image_post_via_async_jobs(
        endpoint,
        payload,
        timeout_s,
        progress_fn=_prog,
        interrupt_check_fn=_check_intr,
    )


def _png_b64_to_comfy_image(b64_str: str) -> Any:
    import numpy as np
    from PIL import Image
    import torch

    raw = base64.b64decode(b64_str)
    with Image.open(io.BytesIO(raw)) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / UINT8_MAX_F
    return torch.from_numpy(arr[None, ...].copy())


_IMAGE_POST_FN: Callable[[str, dict[str, Any], int], dict[str, Any]] | None = None


class TTMiniMaxH3ImageGenerate:
    """MiniMax-H3-Image 4x P150 Generator & 16-Reference Editor (4-16 MP, PDD 6-step, :8199)."""

    @classmethod
    def INPUT_TYPES(cls):
        opt: dict[str, Any] = {
            "ref_images_batch": (
                "IMAGE",
                {"tooltip": "Optional batched IMAGE tensor of up to 16 references (Picture 1..16)."},
            ),
        }
        for idx in range(1, MAX_IMAGE_REFS + 1):
            opt[f"ref_image_{idx}"] = (
                "IMAGE",
                {"tooltip": f"Optional reference image slot {idx} (Picture {idx}, up to 16 total)."},
            )
        opt.update(
            {
                "custom_width": (
                    "INT",
                    {"default": IMAGE_DEFAULT_DIM_PX, "min": IMAGE_MIN_DIM_PX, "max": IMAGE_MAX_DIM_PX, "step": CANVAS_MULTIPLE},
                ),
                "custom_height": (
                    "INT",
                    {"default": IMAGE_DEFAULT_DIM_PX, "min": IMAGE_MIN_DIM_PX, "max": IMAGE_MAX_DIM_PX, "step": CANVAS_MULTIPLE},
                ),
                "min_generation_area": (IMAGE_MIN_AREA_LABELS, {"default": DEFAULT_IMAGE_MIN_AREA_LABEL}),
                "server_url": ("STRING", {"default": DEFAULT_IMAGE_API_URL}),
                "timeout_s": (
                    "INT",
                    {
                        "default": IMAGE_DEFAULT_TIMEOUT_S,
                        "min": IMAGE_MIN_TIMEOUT_S,
                        "max": IMAGE_MAX_TIMEOUT_S,
                        "step": IMAGE_TIMEOUT_STEP_S,
                    },
                ),
                "quality_gate": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Optional per-image dot/artifact gate on :8199 with automatic new-seed retries.",
                    },
                ),
                "max_retries": (
                    "INT",
                    {
                        "default": QUALITY_GATE_MAX_RETRIES,
                        "min": 0,
                        "max": QUALITY_GATE_MAX_RETRIES,
                        "tooltip": "Maximum new-seed retries when quality_gate is enabled (0..3).",
                    },
                ),
                "batch_count": (
                    "INT",
                    {
                        "default": IMAGE_DEFAULT_BATCH_COUNT,
                        "min": IMAGE_MIN_BATCH_COUNT,
                        "max": IMAGE_MAX_BATCH_COUNT,
                        "tooltip": "Generate 1..4 sequential seeds (seed..seed+n-1) in one call reusing cached 16-ref encodings.",
                    },
                ),
                "ref_max_short_edge": (
                    IMAGE_REF_MAX_SHORT_EDGE_LABELS,
                    {
                        "default": DEFAULT_IMAGE_REF_MAX_SHORT_EDGE_LABEL,
                        "tooltip": "Optional cap on reference image short edge (Auto=2048px 1-4 refs / 1MP 5-16 refs, or explicit 1024/1536/2048).",
                    },
                ),
                "batch_id": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional batch tag shared across videos and images for one-click Priority targeting.",
                    },
                ),
            }
        )
        return {
            "required": {
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": (
                            "A cinematic medium shot photographed on 35mm film, crisp natural lighting, "
                            "rich surface textures, ultra-detailed 16 MP clarity."
                        ),
                    },
                ),
                "size_preset": (IMAGE_SIZE_LABELS, {"default": DEFAULT_IMAGE_SIZE_LABEL}),
                "seed": (
                    "INT",
                    {"default": DEFAULT_SEED, "min": 0, "max": MAX_SEED, "control_after_generate": True},
                ),
                "steps": (
                    "INT",
                    {"default": IMAGE_DEFAULT_STEPS, "min": IMAGE_MIN_STEPS, "max": IMAGE_MAX_STEPS},
                ),
            },
            "optional": opt,
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "metrics_json")
    FUNCTION = "generate"
    CATEGORY = "Tenstorrent/MiniMaxH3"

    def generate(
        self,
        prompt: str,
        size_preset: str,
        seed: int,
        steps: int,
        ref_images_batch=None,
        custom_width: int = IMAGE_DEFAULT_DIM_PX,
        custom_height: int = IMAGE_DEFAULT_DIM_PX,
        min_generation_area: str = DEFAULT_IMAGE_MIN_AREA_LABEL,
        server_url: str = DEFAULT_IMAGE_API_URL,
        timeout_s: int = IMAGE_DEFAULT_TIMEOUT_S,
        quality_gate: bool = False,
        max_retries: int = QUALITY_GATE_MAX_RETRIES,
        batch_count: int = IMAGE_DEFAULT_BATCH_COUNT,
        ref_max_short_edge: str = DEFAULT_IMAGE_REF_MAX_SHORT_EDGE_LABEL,
        batch_id: str = "",
        **ref_slots: Any,
    ):
        from concurrent.futures import ThreadPoolExecutor
        import torch

        if isinstance(batch_count, bool):
            raise ValueError(f"batch_count must be an int in [{IMAGE_MIN_BATCH_COUNT}..{IMAGE_MAX_BATCH_COUNT}], got {batch_count!r}")
        n_batch = int(batch_count)
        if n_batch < IMAGE_MIN_BATCH_COUNT or n_batch > IMAGE_MAX_BATCH_COUNT:
            raise ValueError(f"batch_count must be in [{IMAGE_MIN_BATCH_COUNT}..{IMAGE_MAX_BATCH_COUNT}], got {batch_count!r}")
        ref_max_px = resolve_image_ref_max_short_edge(ref_max_short_edge)
        ref_b64s: list[str] = []
        ordered_inputs = [ref_images_batch] + [ref_slots.get(f"ref_image_{i}") for i in range(1, MAX_IMAGE_REFS + 1)]
        for img_t in ordered_inputs:
            if img_t is None:
                continue
            batch_b64 = _tensor_frames_to_png_b64_list(img_t, max_items=MAX_IMAGE_REFS + 1)
            ref_b64s.extend(batch_b64)
            if len(ref_b64s) > MAX_IMAGE_REFS:
                raise ValueError(
                    f"MiniMax-H3-Image supports at most {MAX_IMAGE_REFS} reference images, got {len(ref_b64s)}"
                )

        size_str = resolve_image_size(size_preset, custom_width, custom_height)
        min_area = IMAGE_MIN_AREA_LABEL_TO_VAL.get(min_generation_area, IMAGE_DEFAULT_MIN_AREA)
        if size_str is not None and min_generation_area == DEFAULT_IMAGE_MIN_AREA_LABEL and "x" in size_str:
            parts_sz = size_str.lower().split("x", 1)
            try:
                req_area = int(parts_sz[0]) * int(parts_sz[1])
                if req_area > 0:
                    min_area = min(min_area, req_area)
            except ValueError:
                pass
        payload: dict[str, Any] = {
            "prompt": prompt,
            "seed": int(seed),
            "num_inference_steps": int(steps),
            "min_generation_area": int(min_area),
        }
        if ref_max_px > 0:
            payload["ref_max_short_edge"] = ref_max_px
        if n_batch > 1:
            payload["n"] = n_batch
        if quality_gate:
            payload["quality_gate"] = True
            payload["max_retries"] = max(0, min(QUALITY_GATE_MAX_RETRIES, int(max_retries)))
        if size_str is not None:
            payload["size"] = size_str
        if isinstance(batch_id, str) and batch_id.strip():
            payload["batch_id"] = batch_id.strip()
        base_url = server_url.strip().rstrip("/")
        if ref_b64s:
            payload["images"] = ref_b64s
            endpoint = f"{base_url}/v1/images/edits"
        else:
            endpoint = f"{base_url}/v1/images/generations"

        post_fn = _IMAGE_POST_FN if _IMAGE_POST_FN is not None else _default_image_post
        resp = post_fn(endpoint, payload, int(timeout_s))
        data = resp.get("data") or []
        if not data or "b64_json" not in data[0]:
            raise RuntimeError(f"MiniMax-H3-Image response missing data[0].b64_json: {resp}")
        b64_items = [str(item["b64_json"]) for item in data]
        if len(b64_items) > 1:
            with ThreadPoolExecutor(max_workers=min(IMAGE_MAX_BATCH_COUNT, len(b64_items))) as pool:
                decoded = list(pool.map(_png_b64_to_comfy_image, b64_items))
        else:
            decoded = [_png_b64_to_comfy_image(b64_items[0])]
        img_out = decoded[0] if len(decoded) == 1 else torch.cat(decoded, dim=0)
        metrics_json = json.dumps(resp.get("timing", {}))
        return (img_out, metrics_json)


DEFAULT_GATE_MAX_P16 = 2.2
DEFAULT_GATE_MAX_P8 = 1.9
GATE_THRESHOLD_MIN = 0.5
GATE_THRESHOLD_MAX = 10.0
GATE_THRESHOLD_STEP = 0.05
GATE_DEFAULT_FPS = 24.0
GATE_MIN_FPS = 1.0
GATE_MAX_FPS = 120.0
GATE_FPS_STEP = 0.5
GATE_DEFAULT_SAMPLE_RATE = 32000


class TTMiniMaxH3QualityGate:
    """In-memory per-frame video + audio quality gate (dot-grid, detail, flicker, clipping, silence, AV sync)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
            },
            "optional": {
                "max_p16": (
                    "FLOAT",
                    {
                        "default": DEFAULT_GATE_MAX_P16,
                        "min": GATE_THRESHOLD_MIN,
                        "max": GATE_THRESHOLD_MAX,
                        "step": GATE_THRESHOLD_STEP,
                    },
                ),
                "max_p8": (
                    "FLOAT",
                    {
                        "default": DEFAULT_GATE_MAX_P8,
                        "min": GATE_THRESHOLD_MIN,
                        "max": GATE_THRESHOLD_MAX,
                        "step": GATE_THRESHOLD_STEP,
                    },
                ),
                "strict_raise": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "When true, raises RuntimeError on gate failure instead of passing through.",
                    },
                ),
                "audio": ("AUDIO",),
                "fps": (
                    "FLOAT",
                    {
                        "default": GATE_DEFAULT_FPS,
                        "min": GATE_MIN_FPS,
                        "max": GATE_MAX_FPS,
                        "step": GATE_FPS_STEP,
                        "tooltip": "Video FPS used to verify AV duration sync when audio is connected.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "BOOLEAN", "STRING", "IMAGE")
    RETURN_NAMES = ("images", "passed", "report_json", "worst_frame")
    FUNCTION = "check"
    OUTPUT_NODE = True
    CATEGORY = "Tenstorrent/MiniMaxH3"

    def check(
        self,
        images,
        max_p16: float = DEFAULT_GATE_MAX_P16,
        max_p8: float = DEFAULT_GATE_MAX_P8,
        strict_raise: bool = False,
        audio=None,
        fps: float = GATE_DEFAULT_FPS,
    ):
        import numpy as np
        import torch

        pack_dir = str(Path(__file__).resolve().parent)
        tools_root = str(Path(__file__).resolve().parent.parent)
        for cand in (pack_dir, tools_root):
            if cand not in sys.path:
                sys.path.insert(0, cand)
        h3_card_dir = "./tt_minimax_h3"
        if os.path.isdir(h3_card_dir) and h3_card_dir not in sys.path:
            sys.path.append(h3_card_dir)
        import h3_frame_gate as fg

        arr = images.detach().cpu().numpy() if hasattr(images, "detach") else np.asarray(images)
        if arr.ndim == IMAGE_NDIM_SINGLE:
            arr = arr[None, ...]
        if arr.ndim != IMAGE_NDIM_BATCHED or int(arr.shape[0]) < 1 or int(arr.shape[-1]) < RGB_CHANNELS:
            raise ValueError(f"images must have shape [B>=1, H, W, C>=3], got {tuple(arr.shape)}")
        frames_u8 = np.clip(arr[..., :RGB_CHANNELS] * UINT8_MAX_F, 0.0, UINT8_MAX_F).round().astype(np.uint8)
        thr = fg.GateThresholds(max_p16=float(max_p16), max_p8=float(max_p8))
        rep = fg.evaluate_frames(frames_u8, thresholds=thr)
        summary = rep.to_summary_dict()
        all_passed = bool(rep.passed)
        all_failures = list(rep.failures)

        if audio is not None and isinstance(audio, dict) and "waveform" in audio:
            import h3_audio_gate as ag

            wf = audio["waveform"]
            wf_np = wf.detach().cpu().numpy() if hasattr(wf, "detach") else np.asarray(wf)
            sr = int(audio.get("sample_rate", GATE_DEFAULT_SAMPLE_RATE))
            eff_fps = float(fps) if (math.isfinite(float(fps)) and float(fps) > 0.0) else GATE_DEFAULT_FPS
            vid_dur_s = float(arr.shape[0]) / eff_fps
            a_rep = ag.evaluate_waveform(wf_np, sample_rate=sr, video_duration_s=vid_dur_s)
            summary["audio_gate"] = a_rep.to_summary_dict()
            if not a_rep.passed:
                all_passed = False
                all_failures.extend(f"audio:{f}" for f in a_rep.failures)
            summary["passed"] = all_passed
            summary["failures"] = all_failures

        rep_json = json.dumps(summary)
        worst_idx = int(rep.worst_frames[0]) if rep.worst_frames else 0
        worst_idx = max(0, min(int(arr.shape[0]) - 1, worst_idx))
        if hasattr(images, "ndim") and images.ndim == IMAGE_NDIM_BATCHED:
            sliced_w = images[worst_idx : worst_idx + 1]
            worst_t = sliced_w.clone().contiguous() if hasattr(sliced_w, "clone") else sliced_w
        else:
            worst_t = torch.from_numpy(arr[worst_idx : worst_idx + 1].copy())
        if strict_raise and not all_passed:
            c3_mods = _iter_h3_3card_modules()
            if not c3_mods:
                try:
                    import h3_3card_nodes as c3  # type: ignore[import-not-found]

                    c3_mods = [c3]
                except Exception:
                    c3_mods = []
            for c3_m in c3_mods:
                discard_fn = getattr(c3_m, "discard_preencoded_streams", None)
                if callable(discard_fn):
                    try:
                        discard_fn()
                    except Exception:
                        pass
            raise RuntimeError(f"MiniMax H3 Quality Gate FAILED: {'; '.join(all_failures)}")
        badge = (
            f"PASS | p16={rep.max_p16:.2f} p8={rep.max_p8:.2f}"
            if all_passed
            else f"FAIL | {'; '.join(all_failures)}"
        )
        return {"ui": {"text": [badge]}, "result": (images, all_passed, rep_json, worst_t)}


class TTMiniMaxH3StackSwitch:
    """Inspect or safely switch host between h3image and flux3 via the idle-guarded :8197/stack API."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "target_stack": (
                    STACK_SWITCH_TARGETS,
                    {
                        "default": "status",
                        "tooltip": "status = inspect active stack/lock/busy state; h3image or flux3 = idle-guarded switch (~25-60s).",
                    },
                ),
            },
            "optional": {
                "video_api_url": (
                    "STRING",
                    {
                        "default": DEFAULT_REMOTE_API_URL,
                        "tooltip": "Guarded h3-video-api URL (default http://127.0.0.1:8197).",
                    },
                ),
                "timeout_s": (
                    "INT",
                    {
                        "default": STACK_SWITCH_DEFAULT_TIMEOUT_S,
                        "min": STACK_SWITCH_MIN_TIMEOUT_S,
                        "max": STACK_SWITCH_MAX_TIMEOUT_S,
                        "step": STACK_SWITCH_TIMEOUT_STEP_S,
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("active_stack", "status_json")
    FUNCTION = "switch"
    OUTPUT_NODE = True
    CATEGORY = "Tenstorrent/MiniMaxH3"

    @classmethod
    def IS_CHANGED(cls, **_kwargs: Any) -> float:
        return float("nan")

    def switch(
        self,
        target_stack: str = "status",
        video_api_url: str = DEFAULT_REMOTE_API_URL,
        timeout_s: int = STACK_SWITCH_DEFAULT_TIMEOUT_S,
    ) -> dict[str, Any]:
        target = str(target_stack or "status").strip().lower()
        if target not in VALID_STACK_SWITCH_TARGETS:
            raise ValueError(f"Unsupported target_stack {target_stack!r}; expected one of {STACK_SWITCH_TARGETS}")
        base = str(video_api_url or DEFAULT_REMOTE_API_URL).strip().rstrip("/")
        parsed = urllib.parse.urlparse(base)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"video_api_url must use http:// or https://, got {video_api_url!r}")
        call = _STACK_HTTP_FN if _STACK_HTTP_FN is not None else _std_stack_http_call
        if target == "status":
            try:
                code, raw, _hdrs = call("GET", f"{base}/stack", None, min(int(timeout_s), REMOTE_HTTP_OP_TIMEOUT_S), None)
            except Exception as exc:
                raise RuntimeError(f"Failed to reach MiniMax H3 stack API at {base}/stack: {exc}") from exc
            if code != HTTP_STATUS_OK:
                raise RuntimeError(_format_stack_http_error(code, raw, "status"))
            data = json.loads(raw.decode("utf-8"))
            active = str(data.get("active_stack") or "unknown")
            pretty = json.dumps(data, indent=2)
            return {"ui": {"active_stack": [active], "status_json": [pretty]}, "result": (active, pretty)}

        print(f"[tt-h3-stack] Switching host stack -> {target} (~25-60s)...", flush=True)
        try:
            import comfy.model_management as mm  # type: ignore

            intr_fn = getattr(mm, "throw_exception_if_processing_interrupted", None)
            if callable(intr_fn):
                intr_fn()
        except ImportError:
            intr_fn = None
        pbar = None
        try:
            import comfy.utils  # type: ignore

            pbar = comfy.utils.ProgressBar(STACK_SWITCH_PROGRESS_STEPS)
            pbar.update_absolute(1, STACK_SWITCH_PROGRESS_STEPS)
        except Exception:
            pbar = None
        payload, headers = _build_stack_switch_request(target, base)
        req_body = json.dumps(payload).encode("utf-8")
        req_timeout = int(timeout_s) + STACK_SWITCH_CLIENT_MARGIN_S
        if callable(intr_fn):
            done_ev = threading.Event()
            res_box: list[tuple[int, bytes, dict[str, str]]] = []
            err_box: list[BaseException] = []

            def _do_switch_http() -> None:
                try:
                    res_box.append(call("POST", f"{base}/stack", req_body, req_timeout, headers))
                except BaseException as exc:
                    err_box.append(exc)
                finally:
                    done_ev.set()

            th = threading.Thread(target=_do_switch_http, name="h3-stack-switch", daemon=True)
            th.start()
            while not done_ev.wait(timeout=STACK_SWITCH_INTR_POLL_S):
                intr_fn()
            intr_fn()
            if err_box:
                raise RuntimeError(
                    f"Failed to switch MiniMax H3 stack to {target!r} via {base}/stack: {err_box[0]}"
                ) from err_box[0]
            code, raw, _hdrs = res_box[0]
        else:
            try:
                code, raw, _hdrs = call("POST", f"{base}/stack", req_body, req_timeout, headers)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to switch MiniMax H3 stack to {target!r} via {base}/stack: {exc}"
                ) from exc
        if code != HTTP_STATUS_OK:
            raise RuntimeError(_format_stack_http_error(code, raw, target))
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict) or not data.get("ok"):
            raise RuntimeError(_format_stack_http_error(code, raw, target))
        if data.get("switched"):
            _reset_local_card_client_state()
        if pbar is not None:
            try:
                pbar.update_absolute(STACK_SWITCH_PROGRESS_STEPS, STACK_SWITCH_PROGRESS_STEPS)
            except Exception:
                pass
        active = str(data.get("active_stack") or target)
        pretty = json.dumps(data, indent=2)
        print(f"[tt-h3-stack] Stack ready: {active} ({data.get('elapsed_s', 0.0)}s)", flush=True)
        return {"ui": {"active_stack": [active], "status_json": [pretty]}, "result": (active, pretty)}


EXTRACT_FRAME_MODES = ["last", "first", "index"]
VALID_EXTRACT_FRAME_MODES = frozenset(EXTRACT_FRAME_MODES)
EXTRACT_FRAME_INDEX_MIN = -10000
EXTRACT_FRAME_INDEX_MAX = 10000


class TTMiniMaxH3ExtractFrame:
    """Zero-dependency one-wire continuity node extracting [1, H, W, C] frame from a video IMAGE batch."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "mode": (
                    EXTRACT_FRAME_MODES,
                    {
                        "default": "last",
                        "tooltip": "Extract the last frame (shot-to-shot continuity), first frame, or an explicit frame_index.",
                    },
                ),
            },
            "optional": {
                "frame_index": (
                    "INT",
                    {
                        "default": 0,
                        "min": EXTRACT_FRAME_INDEX_MIN,
                        "max": EXTRACT_FRAME_INDEX_MAX,
                        "step": 1,
                        "tooltip": "0-based frame index used when mode='index' (negative indices count from the end; clamped).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("frame",)
    FUNCTION = "extract"
    CATEGORY = "Tenstorrent/MiniMaxH3"

    def extract(self, images, mode: str = "last", frame_index: int = 0):
        mode_clean = str(mode or "").strip().lower()
        if mode_clean not in VALID_EXTRACT_FRAME_MODES:
            raise ValueError(f"Unsupported extract mode {mode!r}; expected one of {EXTRACT_FRAME_MODES}")
        if isinstance(frame_index, bool):
            raise ValueError(f"frame_index must be an int, got {frame_index!r}")
        idx_req = int(frame_index)

        ndim = getattr(images, "ndim", None)
        if ndim == IMAGE_NDIM_SINGLE:
            batch = images[None, ...]
        elif ndim == IMAGE_NDIM_BATCHED:
            batch = images
        else:
            raise ValueError(f"Expected IMAGE tensor with 3 or 4 dims, got shape {getattr(images, 'shape', None)!r}")

        n_frames = int(batch.shape[0])
        if n_frames < 1:
            raise ValueError("Cannot extract frame from an empty IMAGE batch")

        if mode_clean == "first":
            idx = 0
        elif mode_clean == "last":
            idx = n_frames - 1
        else:
            idx = (n_frames + idx_req) if idx_req < 0 else idx_req
            idx = max(0, min(n_frames - 1, idx))

        sliced = batch[idx : idx + 1]
        if hasattr(sliced, "clone"):
            out = sliced.clone().contiguous()
        elif hasattr(sliced, "copy"):
            out = sliced.copy()
        else:
            out = sliced
        return (out,)


class TTMiniMaxH3ExtractVideoFrame:
    """Direct-seek VIDEO -> [1, H, W, 3] IMAGE continuity node (works on both local :8188 & remote :8196)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("VIDEO",),
                "mode": (
                    EXTRACT_FRAME_MODES,
                    {
                        "default": "last",
                        "tooltip": "Extract last frame (shot-to-shot continuity), first frame, or an explicit frame_index directly from VIDEO.",
                    },
                ),
            },
            "optional": {
                "frame_index": (
                    "INT",
                    {
                        "default": 0,
                        "min": EXTRACT_FRAME_INDEX_MIN,
                        "max": EXTRACT_FRAME_INDEX_MAX,
                        "step": 1,
                        "tooltip": "0-based frame index used when mode='index' (negative indices count from the end; clamped).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("frame",)
    FUNCTION = "extract"
    CATEGORY = "Tenstorrent/MiniMaxH3"

    @staticmethod
    def _extract_via_pyav(source: Any, mode_clean: str, idx_req: int):
        import av  # type: ignore[import-not-found]
        import numpy as np
        import torch

        orig_pos: int | None = None
        if hasattr(source, "tell") and hasattr(source, "seek"):
            try:
                orig_pos = int(source.tell())
            except Exception:
                orig_pos = None
            source.seek(0)
        try:
            with av.open(source) as container:
                if not container.streams.video:
                    raise ValueError("VIDEO contains no video streams")
                vstream = container.streams.video[0]
                picked_frame: Any = None
                if mode_clean == "first":
                    for frame in container.decode(vstream):
                        picked_frame = frame
                        break
                elif mode_clean == "last":
                    dur_sec = None
                    if vstream.duration is not None and vstream.time_base is not None:
                        dur_sec = float(vstream.duration * vstream.time_base)
                    elif container.duration is not None:
                        dur_sec = float(container.duration) / float(AV_TIME_BASE_FALLBACK)
                    start_sec = (
                        float(vstream.start_time * vstream.time_base)
                        if (vstream.start_time is not None and vstream.time_base is not None)
                        else 0.0
                    )
                    if dur_sec is not None and dur_sec > EXTRACT_VIDEO_TAIL_SEEK_S:
                        try:
                            target_sec = max(start_sec, start_sec + dur_sec - EXTRACT_VIDEO_TAIL_SEEK_S)
                            target_ts = int(target_sec * AV_TIME_BASE_FALLBACK)
                            container.seek(target_ts, backward=True)
                        except Exception:
                            pass
                    for frame in container.decode(vstream):
                        picked_frame = frame
                    if picked_frame is None:
                        container.seek(0)
                        for frame in container.decode(vstream):
                            picked_frame = frame
                else:
                    if idx_req >= 0:
                        last_frame: Any = None
                        for i, frame in enumerate(container.decode(vstream)):
                            last_frame = frame
                            if i == idx_req:
                                picked_frame = frame
                                break
                        if picked_frame is None:
                            picked_frame = last_frame
                    else:
                        ring: deque[Any] = deque(maxlen=abs(idx_req))
                        for frame in container.decode(vstream):
                            ring.append(frame)
                        if ring:
                            picked_frame = ring[0]
                if picked_frame is None:
                    raise ValueError("VIDEO contains no decodable video frames")
                picked_rgb = picked_frame.to_ndarray(format="rgb24")
                arr_f = picked_rgb.astype(np.float32) / UINT8_MAX_F
                return torch.from_numpy(arr_f).unsqueeze(0).contiguous()
        finally:
            if orig_pos is not None and hasattr(source, "seek"):
                try:
                    source.seek(orig_pos)
                except Exception:
                    pass

    def extract(self, video, mode: str = "last", frame_index: int = 0):
        mode_clean = str(mode or "").strip().lower()
        if mode_clean not in VALID_EXTRACT_FRAME_MODES:
            raise ValueError(f"Unsupported extract mode {mode!r}; expected one of {EXTRACT_FRAME_MODES}")
        if isinstance(frame_index, bool):
            raise ValueError(f"frame_index must be an int, got {frame_index!r}")
        idx_req = int(frame_index)

        # Fast path: seek directly on underlying file/BytesIO stream via PyAV (avoids decoding all 243 frames!)
        stream_src = None
        if isinstance(video, (str, Path)):
            stream_src = str(video)
        elif isinstance(video, (bytes, bytearray)):
            stream_src = io.BytesIO(bytes(video))
        elif callable(getattr(video, "get_stream_source", None)):
            try:
                stream_src = video.get_stream_source()
                if isinstance(stream_src, (bytes, bytearray)):
                    stream_src = io.BytesIO(bytes(stream_src))
            except Exception:
                stream_src = None
        if stream_src is not None:
            try:
                return (self._extract_via_pyav(stream_src, mode_clean, idx_req),)
            except ImportError:
                pass
            except Exception:
                if isinstance(video, (str, Path)):
                    raise

        if callable(getattr(video, "get_components", None)):
            comp = video.get_components()
            imgs = getattr(comp, "images", None)
            if imgs is not None:
                return TTMiniMaxH3ExtractFrame().extract(imgs, mode=mode_clean, frame_index=idx_req)

        if callable(getattr(video, "save_to", None)):
            with tempfile.TemporaryDirectory(prefix="h3_vframe_") as td:
                tmp_mp4 = os.path.join(td, "clip.mp4")
                video.save_to(tmp_mp4)
                return (self._extract_via_pyav(tmp_mp4, mode_clean, idx_req),)

        raise TypeError(f"Unsupported VIDEO object for TTMiniMaxH3ExtractVideoFrame: {type(video).__name__}")


USDU_MIN_SCALE = 1.0
USDU_MAX_SCALE = 4.0
USDU_DEFAULT_SCALE = 2.0
USDU_SCALE_STEP = 0.25
USDU_MIN_TILE_SIZE = 256
USDU_MAX_TILE_SIZE = 2048
USDU_DEFAULT_TILE_SIZE = 1152
USDU_TILE_STEP = 64
USDU_MIN_PADDING = 16
USDU_MAX_PADDING = 256
USDU_DEFAULT_PADDING = 96
USDU_PADDING_STEP = 16
USDU_MIN_DENOISE = 0.05
USDU_MAX_DENOISE = 0.95
USDU_DEFAULT_DENOISE = 0.5328
USDU_DENOISE_STEP = 0.0001
USDU_SEAM_DENOISE_RATIO = 0.70
USDU_MAX_OUT_DIM = 8192
USDU_MAX_OUT_AREA = 8192 * 8192
USDU_MAX_TILE_PIXELS = 4096 * 4096
USDU_MASK_EPS = 1e-6
USDU_COSINE_HALF = 0.5
USDU_DEFAULT_SEED = 42
USDU_SEED_MODULUS = 1 << 32
USDU_SEED_BATCH_STRIDE = 1000
USDU_TIMEOUT_STEP = 10
USDU_ROUND_DIGITS = 3
USDU_DEFAULT_STEPS = 6
USDU_MIN_STEPS = 1
USDU_MAX_STEPS = 12


def _usdu_axis_starts(length: int, tile_len: int, padding: int) -> list[int]:
    if tile_len >= length:
        return [0]
    stride = tile_len - padding
    n_tiles = max(2, math.ceil((length - padding) / float(stride)))
    span = length - tile_len
    return [round(i * span / float(n_tiles - 1)) for i in range(n_tiles)]


def plan_usdu_tiles(
    canvas_w: int,
    canvas_h: int,
    *,
    tile_size: int = USDU_DEFAULT_TILE_SIZE,
    tile_padding: int = USDU_DEFAULT_PADDING,
    seam_fix: bool = False,
) -> list[dict[str, Any]]:
    """Plan 32-aligned overlapping USDU tile boxes covering [0..canvas_w) x [0..canvas_h)."""
    for label, val in (("canvas_w", canvas_w), ("canvas_h", canvas_h), ("tile_size", tile_size), ("tile_padding", tile_padding)):
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"{label} must be an integer, got {val!r}")
    if canvas_w < CANVAS_MULTIPLE or canvas_h < CANVAS_MULTIPLE or (canvas_w % CANVAS_MULTIPLE) != 0 or (canvas_h % CANVAS_MULTIPLE) != 0:
        raise ValueError(f"canvas dimensions must be positive multiples of {CANVAS_MULTIPLE}, got {canvas_w}x{canvas_h}")
    if canvas_w > USDU_MAX_OUT_DIM or canvas_h > USDU_MAX_OUT_DIM or (canvas_w * canvas_h) > USDU_MAX_OUT_AREA:
        raise ValueError(f"canvas {canvas_w}x{canvas_h} exceeds USDU limit {USDU_MAX_OUT_DIM}px / {USDU_MAX_OUT_AREA}px^2")
    if tile_size < USDU_MIN_TILE_SIZE or tile_size > USDU_MAX_TILE_SIZE or (tile_size % CANVAS_MULTIPLE) != 0:
        raise ValueError(f"tile_size must be a multiple of {CANVAS_MULTIPLE} in [{USDU_MIN_TILE_SIZE}..{USDU_MAX_TILE_SIZE}], got {tile_size}")
    if tile_padding < USDU_MIN_PADDING or tile_padding >= (tile_size // 2):
        raise ValueError(f"tile_padding must be in [{USDU_MIN_PADDING}..{tile_size // 2 - 1}], got {tile_padding}")

    tw = min(tile_size, canvas_w)
    th = min(tile_size, canvas_h)
    eff_pad_x = min(tile_padding, max(USDU_MIN_PADDING, tw // 2 - 1)) if tw < canvas_w else 0
    eff_pad_y = min(tile_padding, max(USDU_MIN_PADDING, th // 2 - 1)) if th < canvas_h else 0
    xs = _usdu_axis_starts(canvas_w, tw, eff_pad_x) if eff_pad_x > 0 else [0]
    ys = _usdu_axis_starts(canvas_h, th, eff_pad_y) if eff_pad_y > 0 else [0]

    tiles: list[dict[str, Any]] = []
    for y in ys:
        for x in xs:
            tiles.append({"x": int(x), "y": int(y), "w": int(tw), "h": int(th), "pass": "grid"})

    if seam_fix:
        for i in range(len(xs) - 1):
            mid_x = (xs[i] + tw + xs[i + 1]) // 2
            sx = max(0, min(canvas_w - tw, mid_x - tw // 2))
            for y in ys:
                tiles.append({"x": int(sx), "y": int(y), "w": int(tw), "h": int(th), "pass": "seam"})
        for j in range(len(ys) - 1):
            mid_y = (ys[j] + th + ys[j + 1]) // 2
            sy = max(0, min(canvas_h - th, mid_y - th // 2))
            for x in xs:
                tiles.append({"x": int(x), "y": int(sy), "w": int(tw), "h": int(th), "pass": "seam"})
    return tiles


def make_feather_mask(
    height: int,
    width: int,
    pad_top: int,
    pad_bottom: int,
    pad_left: int,
    pad_right: int,
) -> Any:
    """Create 2D raised-cosine feather mask [height, width] float32 with full weight on canvas outer borders."""
    import numpy as np

    def _ramp_1d(length: int, pad_a: int, pad_b: int) -> np.ndarray:
        w1 = np.ones((length,), dtype=np.float32)
        pa = max(0, min(int(pad_a), length // 2))
        pb = max(0, min(int(pad_b), length // 2))
        if pa > 0:
            idx = np.arange(1, pa + 1, dtype=np.float32)
            w1[:pa] = USDU_COSINE_HALF * (1.0 - np.cos(math.pi * idx / float(pa + 1)))
        if pb > 0:
            idx = np.arange(1, pb + 1, dtype=np.float32)
            ramp = USDU_COSINE_HALF * (1.0 - np.cos(math.pi * idx / float(pb + 1)))
            w1[length - pb :] = np.minimum(w1[length - pb :], ramp[::-1])
        return w1

    wy = _ramp_1d(int(height), pad_top, pad_bottom)
    wx = _ramp_1d(int(width), pad_left, pad_right)
    mask = wy[:, None] * wx[None, :]
    return np.maximum(mask, USDU_MASK_EPS).astype(np.float32, copy=False)


def blend_usdu_tiles(
    canvas_w: int,
    canvas_h: int,
    tile_pairs: list[tuple[dict[str, Any], Any]],
    *,
    feather_px: int = USDU_DEFAULT_PADDING,
) -> Any:
    """Partition-of-unity weighted cosine feather blend of overlapping RGB uint8 tiles."""
    import numpy as np

    if not tile_pairs:
        raise ValueError("blend_usdu_tiles requires at least one tile")
    acc = np.zeros((int(canvas_h), int(canvas_w), RGB_CHANNELS), dtype=np.float32)
    wsum = np.zeros((int(canvas_h), int(canvas_w), 1), dtype=np.float32)
    fpx = max(0, int(feather_px))
    for spec, tile_rgb in tile_pairs:
        x, y, w, h = int(spec["x"]), int(spec["y"]), int(spec["w"]), int(spec["h"])
        arr = np.asarray(tile_rgb, dtype=np.float32)
        if arr.shape != (h, w, RGB_CHANNELS):
            raise ValueError(f"tile shape mismatch at ({x},{y}): got {arr.shape}, expected {(h, w, RGB_CHANNELS)}")
        pt = fpx if y > 0 else 0
        pb = fpx if (y + h) < canvas_h else 0
        pl = fpx if x > 0 else 0
        pr = fpx if (x + w) < canvas_w else 0
        mask = make_feather_mask(h, w, pt, pb, pl, pr)[..., None]
        acc[y : y + h, x : x + w] += arr * mask
        wsum[y : y + h, x : x + w] += mask
    if float(wsum.min()) <= 0.0:
        raise ValueError("USDU tiles do not cover entire canvas")
    return np.clip(np.rint(acc / np.maximum(wsum, USDU_MASK_EPS)), 0.0, UINT8_MAX_F).astype(np.uint8)


def _composite_seam_tiles(
    base_rgb: Any,
    seam_pairs: list[tuple[dict[str, Any], Any]],
    *,
    feather_px: int,
) -> Any:
    import numpy as np

    out = base_rgb.astype(np.float32, copy=True)
    ch, cw = int(out.shape[0]), int(out.shape[1])
    fpx = max(USDU_MIN_PADDING, int(feather_px))
    for spec, tile_rgb in seam_pairs:
        x, y, w, h = int(spec["x"]), int(spec["y"]), int(spec["w"]), int(spec["h"])
        arr = np.asarray(tile_rgb, dtype=np.float32)
        pt = fpx if y > 0 else 0
        pb = fpx if (y + h) < ch else 0
        pl = fpx if x > 0 else 0
        pr = fpx if (x + w) < cw else 0
        alpha = make_feather_mask(h, w, pt, pb, pl, pr)[..., None]
        out[y : y + h, x : x + w] = (1.0 - alpha) * out[y : y + h, x : x + w] + alpha * arr
    return np.clip(np.rint(out), 0.0, UINT8_MAX_F).astype(np.uint8)


def _decode_usdu_tile_b64(b64_str: str, expect_w: int, expect_h: int) -> Any:
    import numpy as np
    from PIL import Image

    raw_out = base64.b64decode(str(b64_str))
    with Image.open(io.BytesIO(raw_out)) as out_im:
        ow, oh = out_im.size
        if ow <= 0 or oh <= 0 or (ow * oh) > USDU_MAX_TILE_PIXELS:
            raise ValueError(f"TT-USDU tile response {ow}x{oh} ({ow * oh} pixels) exceeds max {USDU_MAX_TILE_PIXELS} pixels")
        rgb_im = out_im.convert("RGB")
        if rgb_im.size != (expect_w, expect_h):
            rgb_im = rgb_im.resize((expect_w, expect_h), Image.Resampling.LANCZOS)
        return np.asarray(rgb_im, dtype=np.uint8)


class TTMiniMaxH3UltimateUpscale:
    """Native Tenstorrent 4x P150 Ultimate SD Upscale (zero CUDA) via :8199 Rectified-Flow tiled refinement."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "ultra detailed crisp natural photography, fine micro texture, sharp focus",
                    },
                ),
                "scale_by": (
                    "FLOAT",
                    {
                        "default": USDU_DEFAULT_SCALE,
                        "min": USDU_MIN_SCALE,
                        "max": USDU_MAX_SCALE,
                        "step": USDU_SCALE_STEP,
                    },
                ),
                "tile_size": (
                    "INT",
                    {
                        "default": USDU_DEFAULT_TILE_SIZE,
                        "min": USDU_MIN_TILE_SIZE,
                        "max": USDU_MAX_TILE_SIZE,
                        "step": USDU_TILE_STEP,
                    },
                ),
                "tile_padding": (
                    "INT",
                    {
                        "default": USDU_DEFAULT_PADDING,
                        "min": USDU_MIN_PADDING,
                        "max": USDU_MAX_PADDING,
                        "step": USDU_PADDING_STEP,
                    },
                ),
                "denoise": (
                    "FLOAT",
                    {
                        "default": USDU_DEFAULT_DENOISE,
                        "min": USDU_MIN_DENOISE,
                        "max": USDU_MAX_DENOISE,
                        "step": USDU_DENOISE_STEP,
                    },
                ),
                "steps": (
                    "INT",
                    {
                        "default": USDU_DEFAULT_STEPS,
                        "min": USDU_MIN_STEPS,
                        "max": USDU_MAX_STEPS,
                        "step": 1,
                    },
                ),
                "seed": ("INT", {"default": USDU_DEFAULT_SEED, "min": 0, "max": USDU_SEED_MODULUS - 1}),
                "seam_fix": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "server_url": ("STRING", {"default": DEFAULT_IMAGE_API_URL}),
                "timeout_s": (
                    "INT",
                    {
                        "default": IMAGE_DEFAULT_TIMEOUT_S,
                        "min": IMAGE_MIN_TIMEOUT_S,
                        "max": IMAGE_MAX_TIMEOUT_S,
                        "step": USDU_TIMEOUT_STEP,
                    },
                ),
                "tile_prompt_prefix": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "metrics_json")
    FUNCTION = "upscale"
    CATEGORY = "MiniMax H3 / Image"

    def upscale(
        self,
        image,
        prompt: str,
        scale_by: float = USDU_DEFAULT_SCALE,
        tile_size: int = USDU_DEFAULT_TILE_SIZE,
        tile_padding: int = USDU_DEFAULT_PADDING,
        denoise: float = USDU_DEFAULT_DENOISE,
        steps: int = USDU_DEFAULT_STEPS,
        seed: int = USDU_DEFAULT_SEED,
        seam_fix: bool = False,
        server_url: str = DEFAULT_IMAGE_API_URL,
        timeout_s: int = IMAGE_DEFAULT_TIMEOUT_S,
        tile_prompt_prefix: str = "",
    ):
        import numpy as np
        from PIL import Image

        if isinstance(scale_by, bool) or not math.isfinite(float(scale_by)) or not (USDU_MIN_SCALE <= float(scale_by) <= USDU_MAX_SCALE):
            raise ValueError(f"scale_by must be in [{USDU_MIN_SCALE}..{USDU_MAX_SCALE}], got {scale_by!r}")
        if isinstance(denoise, bool) or not math.isfinite(float(denoise)) or not (USDU_MIN_DENOISE <= float(denoise) <= USDU_MAX_DENOISE):
            raise ValueError(f"denoise must be in [{USDU_MIN_DENOISE}..{USDU_MAX_DENOISE}], got {denoise!r}")
        if isinstance(steps, bool) or not isinstance(steps, int) or not (USDU_MIN_STEPS <= steps <= USDU_MAX_STEPS):
            raise ValueError(f"steps must be an int in [{USDU_MIN_STEPS}..{USDU_MAX_STEPS}], got {steps!r}")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"seed must be an int, got {seed!r}")
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, int) or not (1 <= timeout_s <= IMAGE_MAX_TIMEOUT_S):
            raise ValueError(f"timeout_s must be an int in [1..{IMAGE_MAX_TIMEOUT_S}], got {timeout_s!r}")
        base_url = str(server_url or DEFAULT_IMAGE_API_URL).strip().rstrip("/")
        parsed_u = urllib.parse.urlparse(base_url)
        if parsed_u.scheme not in ("http", "https") or not parsed_u.netloc:
            raise ValueError(f"server_url must use http:// or https://, got {server_url!r}")
        endpoint = f"{base_url}/v1/images/edits"
        full_prompt = f"{tile_prompt_prefix.strip()} {prompt.strip()}".strip() if str(tile_prompt_prefix).strip() else str(prompt).strip()
        if not full_prompt:
            raise ValueError("prompt must be non-empty")

        arr = image.detach().cpu().numpy() if hasattr(image, "detach") else np.asarray(image)
        if arr.ndim == IMAGE_NDIM_SINGLE:
            arr = arr[None, ...]
        if arr.ndim != IMAGE_NDIM_BATCHED or int(arr.shape[0]) < 1 or int(arr.shape[-1]) < RGB_CHANNELS:
            raise ValueError(f"image must have shape [B>=1, H, W, C>=3], got {tuple(arr.shape)}")

        post_fn = _IMAGE_POST_FN if _IMAGE_POST_FN is not None else _default_image_post
        out_frames: list[np.ndarray] = []
        total_tiles = 0
        out_w = 0
        out_h = 0
        t0 = time.monotonic()

        for b_idx in range(int(arr.shape[0])):
            usdu_tag = f"usdu_{uuid.uuid4().hex[:USDU_TAG_HEX_CHARS]}"
            src_u8 = np.clip(np.rint(arr[b_idx, ..., :RGB_CHANNELS] * UINT8_MAX_F), 0.0, UINT8_MAX_F).astype(np.uint8)
            src_h, src_w = int(src_u8.shape[0]), int(src_u8.shape[1])
            out_w = max(CANVAS_MULTIPLE, round(src_w * float(scale_by) / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            out_h = max(CANVAS_MULTIPLE, round(src_h * float(scale_by) / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            tiles = plan_usdu_tiles(out_w, out_h, tile_size=int(tile_size), tile_padding=int(tile_padding), seam_fix=bool(seam_fix))
            base_im = Image.fromarray(src_u8, mode="RGB").resize((out_w, out_h), Image.Resampling.LANCZOS)
            base_rgb = np.asarray(base_im, dtype=np.uint8)

            def _run_tile(spec: dict[str, Any], canvas_rgb: np.ndarray, tile_den: float, tile_seed: int) -> np.ndarray:
                x, y, w, h = int(spec["x"]), int(spec["y"]), int(spec["w"]), int(spec["h"])
                crop = canvas_rgb[y : y + h, x : x + w]
                buf = io.BytesIO()
                Image.fromarray(crop, mode="RGB").save(buf, format="PNG")
                payload = {
                    "prompt": full_prompt,
                    "model": "tt_usdu_stills",
                    "batch_id": usdu_tag,
                    "atomic_group": usdu_tag,
                    "init_image_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                    "denoise": float(tile_den),
                    "size": f"{w}x{h}",
                    "min_generation_area": int(w * h),
                    "num_inference_steps": int(steps),
                    "seed": int(tile_seed) % USDU_SEED_MODULUS,
                }
                resp = post_fn(endpoint, payload, int(timeout_s))
                data = resp.get("data") or []
                if not data or "b64_json" not in data[0]:
                    raise RuntimeError(f"TT-USDU tile response missing data[0].b64_json: {resp}")
                return _decode_usdu_tile_b64(str(data[0]["b64_json"]), w, h)

            grid_specs = [t for t in tiles if t["pass"] == "grid"]
            seam_specs = [t for t in tiles if t["pass"] == "seam"]
            grid_pairs: list[tuple[dict[str, Any], np.ndarray]] = []
            for idx, sp in enumerate(grid_specs):
                tile_rgb = _run_tile(sp, base_rgb, float(denoise), int(seed) + b_idx * USDU_SEED_BATCH_STRIDE + idx)
                grid_pairs.append((sp, tile_rgb))
                total_tiles += 1
            merged = blend_usdu_tiles(out_w, out_h, grid_pairs, feather_px=int(tile_padding))
            if seam_specs:
                seam_den = max(USDU_MIN_DENOISE, round(float(denoise) * USDU_SEAM_DENOISE_RATIO, USDU_ROUND_DIGITS))
                seam_pairs: list[tuple[dict[str, Any], np.ndarray]] = []
                for idx, sp in enumerate(seam_specs):
                    tile_rgb = _run_tile(sp, merged, seam_den, int(seed) + b_idx * USDU_SEED_BATCH_STRIDE + len(grid_specs) + idx)
                    seam_pairs.append((sp, tile_rgb))
                    total_tiles += 1
                merged = _composite_seam_tiles(merged, seam_pairs, feather_px=int(tile_padding))
            out_frames.append(merged.astype(np.float32) / UINT8_MAX_F)

        out_np = np.stack(out_frames, axis=0).astype(np.float32, copy=False)
        try:
            import torch

            out_tensor: Any = torch.from_numpy(out_np.copy())
        except ImportError:
            out_tensor = out_np
        metrics = {
            "backend": "tt-usdu",
            "out_size": f"{out_w}x{out_h}",
            "tiles": total_tiles,
            "denoise": float(denoise),
            "seam_fix": bool(seam_fix),
            "elapsed_s": round(time.monotonic() - t0, USDU_ROUND_DIGITS),
        }
        return (out_tensor, json.dumps(metrics))


USDU_TAG_HEX_CHARS = 8
VUSDU_DEFAULT_W = 1920
VUSDU_DEFAULT_H = 1056
VUSDU_MAX_W = 3840
VUSDU_MAX_H = 2176
VUSDU_MAX_SIDE = VUSDU_MAX_W
VUSDU_MAX_AREA = VUSDU_MAX_W * VUSDU_MAX_H
VUSDU_DEFAULT_TILE_W = 1024
VUSDU_DEFAULT_TILE_H = 576
VUSDU_DEFAULT_PADDING = 128
VUSDU_DEFAULT_DENOISE = 0.28
VUSDU_MIN_DENOISE = 0.05
VUSDU_MAX_DENOISE = 0.85
VUSDU_DENOISE_STEP = 0.01
VUSDU_DEFAULT_STEPS = 5
VUSDU_MIN_STEPS = 2
VUSDU_MAX_STEPS = 16
VUSDU_DEFAULT_CFG = 1.0
VUSDU_MIN_CFG = 1.0
VUSDU_MAX_CFG = 4.0
VUSDU_CFG_STEP = 0.1
VUSDU_DEFAULT_SHIFT = 5.0
VUSDU_MIN_SHIFT = 1.0
VUSDU_MAX_SHIFT = 15.0
VUSDU_SHIFT_STEP = 0.5
VUSDU_SEED_MAX = (1 << 31) - 1
VUSDU_MAX_FRAMES = 243
VUSDU_MAX_PIXELS = VUSDU_MAX_W * VUSDU_MAX_H
UPSCALE_PRESET_AUTO_SCALE = 1.5
UPSCALE_PRESET_TABLE = (
    ("auto_1_5x", "Auto 1.5x Match Aspect (Zero Crop) [Default]", None),
    ("cinema_16_9", "2K Cinema 16:9 (1920x1056)", (1920, 1056)),
    ("portrait_9_16", "2K Portrait 9:16 (1056x1920)", (1056, 1920)),
    ("square_1_1", "2K Square 1:1 (1440x1440)", (1440, 1440)),
    ("custom", "Custom (width x height)", None),
)
UPSCALE_PRESET_LABELS = [lbl for _k, lbl, _d in UPSCALE_PRESET_TABLE]
UPSCALE_DEFAULT_PRESET_LABEL = UPSCALE_PRESET_LABELS[0]
UPSCALE_PRESET_LABEL_TO_KEY = {lbl: k for k, lbl, _d in UPSCALE_PRESET_TABLE}
UPSCALE_PRESET_KEY_TO_FIXED = {k: d for k, _lbl, d in UPSCALE_PRESET_TABLE}
SEEDVR2_MIN_LUFS = -30.0
SEEDVR2_MAX_LUFS = 0.0
SEEDVR2_LUFS_STEP = 1.0
SEEDVR2_BATCH_DEFAULT_IN = "./output/video"
SEEDVR2_BATCH_DEFAULT_OUT = "./output/video_2k_seedvr2"
SEEDVR2_BATCH_DEFAULT_TIMEOUT_S = 3600
SEEDVR2_BATCH_INTERRUPT_POLL_S = 0.5
SEEDVR2_BATCH_WATCH_JOIN_S = 1.0
UPSCALE_LOUDNORM_MAX_LUFS = -5.0
UPSCALE_QC_ROUND_DIGITS = 3
UPSCALE_QC_MAX_FAILURES = 4
BATCH_BACKEND_TABLE: tuple[tuple[str, str], ...] = (
    ("seedvr2_7b", "seedvr2_7b — SeedVR2-7B Hero 2K (4x P150) [Default]"),
    ("tt_usdu_video", "tt_usdu_video — TT-USDU Fast 2K (Zero Service Stop)"),
)
BATCH_BACKEND_LABELS = [lbl for _k, lbl in BATCH_BACKEND_TABLE]
BATCH_DEFAULT_BACKEND_LABEL = BATCH_BACKEND_LABELS[0]
BATCH_BACKEND_LABEL_TO_KEY = {lbl: k for k, lbl in BATCH_BACKEND_TABLE}
SEEDVR2_BATCH_MAX_TIMEOUT_S = 14400
LOCAL_H3_3CARD_DIR = "./tt_minimax_h3"
VUSDU_DEFAULT_PROMPT = (
    "integrated_multimodal_description:\n"
    "[Shot 1] Ultra-detailed crisp 35mm cinema footage, fine micro texture, natural film grain, sharp focus.\n\n"
    "overall_soundscape:\nNatural ambient room tone. No voices, no speech.\n\n"
    "non_diegetic_music:\nN/A"
)
VUSDU_DEFAULT_NEGATIVE = (
    "blurry, muddy texture, plastic skin, flickering, temporal shimmer, ghosting, compression artifacts, watermark"
)


def _has_local_h3_cards() -> bool:
    return (Path(__file__).resolve().parent.parent / "h3_3card_nodes.py").is_file()


def _resolve_upscale_preset_key(raw: str) -> str:
    txt = str(raw or "").strip()
    if txt in UPSCALE_PRESET_LABEL_TO_KEY:
        return UPSCALE_PRESET_LABEL_TO_KEY[txt]
    low = txt.lower()
    if low in UPSCALE_PRESET_KEY_TO_FIXED:
        return low
    return "custom"


def _resolve_local_upscale_dims(
    src_w: int,
    src_h: int,
    preset_label: str,
    width: int,
    height: int,
    *,
    max_side: int,
    max_area: int,
) -> tuple[int, int]:
    key = _resolve_upscale_preset_key(preset_label)
    if key == "auto_1_5x":
        fw = float(src_w) * UPSCALE_PRESET_AUTO_SCALE
        fh = float(src_h) * UPSCALE_PRESET_AUTO_SCALE
        scale = 1.0
        if max(fw, fh) > float(max_side):
            scale = min(scale, float(max_side) / max(fw, fh))
        if (fw * fh * scale * scale) > float(max_area):
            scale = min(scale, math.sqrt(float(max_area) / (fw * fh)))
        rw = max(MIN_DIM_PX, int(round((fw * scale) / float(CANVAS_MULTIPLE))) * CANVAS_MULTIPLE)
        rh = max(MIN_DIM_PX, int(round((fh * scale) / float(CANVAS_MULTIPLE))) * CANVAS_MULTIPLE)
        while rw > max_side or rh > max_side or (rw * rh) > max_area:
            if rw >= rh and rw > MIN_DIM_PX:
                rw -= CANVAS_MULTIPLE
            elif rh > MIN_DIM_PX:
                rh -= CANVAS_MULTIPLE
            else:
                break
        return rw, rh
    fixed = UPSCALE_PRESET_KEY_TO_FIXED.get(key)
    if fixed is not None:
        return fixed
    w = int(width)
    h = int(height)
    if w < MIN_DIM_PX or h < MIN_DIM_PX or w > max_side or h > max_side or (w * h) > max_area:
        raise ValueError(f"Upscale dimensions {w}x{h} exceed bounds (max_side={max_side}, max_area={max_area})")
    return w, h


def _format_upscale_ui_badge(title: str, metrics_obj: dict[str, Any] | str) -> str:
    obj: dict[str, Any] = {}
    if isinstance(metrics_obj, dict):
        obj = metrics_obj
    elif isinstance(metrics_obj, str) and metrics_obj.strip():
        try:
            parsed = json.loads(metrics_obj)
            if isinstance(parsed, dict):
                obj = parsed
        except ValueError:
            obj = {}
    sz = str(obj.get("out_size") or "")
    if not sz and obj.get("width") and obj.get("height"):
        sz = f"{obj['width']}x{obj['height']}"
    parts = [title]
    if sz:
        parts.append(sz)
    fr = obj.get("orig_frames") or obj.get("frames") or obj.get("written_frames")
    if fr:
        chunks = obj.get("chunks")
        parts.append(f"{fr}f ({chunks}c)" if chunks else f"{fr}f")
    wall = obj.get("wall_s")
    if wall is None:
        wall = obj.get("total_s")
    if wall is None:
        wall = obj.get("elapsed_s")
    if wall is not None:
        parts.append(f"{float(wall):.1f}s")
    if "qc_passed" in obj and obj["qc_passed"] is not None:
        fg = obj.get("frame_gate") or {}
        qc_tag = "QC PASS" if obj["qc_passed"] else "QC WARN"
        if "max_p16" in fg and "max_p8" in fg:
            qc_tag += f" (p16={fg['max_p16']:.2f} p8={fg['max_p8']:.2f})"
        parts.append(qc_tag)
    elif isinstance(obj.get("quality_gate"), dict) and obj["quality_gate"].get("enabled") is True and "passed" in obj["quality_gate"]:
        qg = obj["quality_gate"]
        qc_tag = "QC PASS" if qg.get("passed") else "QC WARN"
        if "max_p16" in qg and "max_p8" in qg:
            qc_tag += f" (p16={float(qg['max_p16']):.2f} p8={float(qg['max_p8']):.2f})"
        parts.append(qc_tag)
    elif obj.get("qc_error"):
        parts.append(f"QC SKIP ({obj['qc_error']})")
    return " | ".join(parts)


def _validate_upscale_normalize_lufs(normalize_lufs: Any) -> float:
    if isinstance(normalize_lufs, bool):
        raise ValueError(f"normalize_lufs must be numeric, got {normalize_lufs!r}")
    val = float(normalize_lufs)
    if not math.isfinite(val) or (val != 0.0 and not (SEEDVR2_MIN_LUFS <= val <= UPSCALE_LOUDNORM_MAX_LUFS)):
        raise ValueError(
            f"normalize_lufs must be 0.0 (off) or finite in [{SEEDVR2_MIN_LUFS}, {UPSCALE_LOUDNORM_MAX_LUFS}], got {normalize_lufs!r}"
        )
    return val


def _ensure_local_upscale_tools_path() -> None:
    """Lazily expose MinimaxH3/tools and ./tt_minimax_h3 on :8188 without touching :8196 imports."""
    _ensure_h3_tools_on_sys_path()
    if os.path.isdir(LOCAL_H3_3CARD_DIR) and LOCAL_H3_3CARD_DIR not in sys.path:
        sys.path.insert(0, LOCAL_H3_3CARD_DIR)


def _decode_comfy_video_components(video: Any) -> tuple[Any, Any, float]:
    """Extract (frames_u8 [F, H, W, 3], audio_dict_or_none, fps) from a ComfyUI VIDEO input with strict frame/pixel bounds."""
    import numpy as np

    get_fc = getattr(video, "get_frame_count", None)
    if callable(get_fc):
        try:
            fc_est = int(get_fc())
        except Exception:
            fc_est = 0
        if fc_est > VUSDU_MAX_FRAMES:
            raise ValueError(f"Input VIDEO has {fc_est} frames, exceeding Video USDU limit {VUSDU_MAX_FRAMES}")

    if callable(getattr(video, "get_components", None)):
        comp = video.get_components()
        imgs = getattr(comp, "images", None)
        if imgs is not None:
            arr = imgs.detach().cpu().numpy() if hasattr(imgs, "detach") else np.asarray(imgs)
            if int(arr.shape[0]) > VUSDU_MAX_FRAMES:
                raise ValueError(f"Input VIDEO has {arr.shape[0]} frames, exceeding Video USDU limit {VUSDU_MAX_FRAMES}")
            if int(arr.shape[1]) * int(arr.shape[2]) > VUSDU_MAX_PIXELS:
                raise ValueError(f"Input VIDEO frame {arr.shape[2]}x{arr.shape[1]} exceeds max {VUSDU_MAX_W}x{VUSDU_MAX_H}")
            if arr.dtype != np.uint8:
                arr = np.clip(np.rint(arr[..., :RGB_CHANNELS] * UINT8_MAX_F), 0.0, UINT8_MAX_F).astype(np.uint8)
            fps_v = float(getattr(comp, "frame_rate", 24.0) or 24.0)
            return arr, getattr(comp, "audio", None), fps_v

    import av

    src = video.get_stream_source() if callable(getattr(video, "get_stream_source", None)) else video
    if isinstance(src, (bytes, bytearray)):
        src = io.BytesIO(bytes(src))
    frames: list[Any] = []
    with av.open(src) as cont:
        vs = cont.streams.video[0]
        if getattr(vs, "frames", 0) and int(vs.frames) > VUSDU_MAX_FRAMES:
            raise ValueError(f"Input VIDEO stream has {vs.frames} frames, exceeding Video USDU limit {VUSDU_MAX_FRAMES}")
        fps_v = float(vs.average_rate or 24.0)
        for fr in cont.decode(vs):
            if len(frames) >= VUSDU_MAX_FRAMES:
                raise ValueError(f"Input VIDEO exceeds Video USDU limit {VUSDU_MAX_FRAMES} frames")
            if int(fr.width) * int(fr.height) > VUSDU_MAX_PIXELS:
                raise ValueError(f"Input VIDEO frame {fr.width}x{fr.height} exceeds max {VUSDU_MAX_W}x{VUSDU_MAX_H}")
            frames.append(fr.to_ndarray(format="rgb24"))
    if not frames:
        raise ValueError("Input VIDEO contains no decodable video frames")
    return np.stack(frames, axis=0), None, fps_v


class TTMiniMaxH3VideoUltimateUpscale:
    """Native 4x P150 3D Video-DiT Ultimate SD Upscale (in-process on :8188; :8197 HTTP client on :8196)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("VIDEO",),
                "resolution_preset": (UPSCALE_PRESET_LABELS, {"default": UPSCALE_DEFAULT_PRESET_LABEL}),
                "width": ("INT", {"default": VUSDU_DEFAULT_W, "min": MIN_DIM_PX, "max": VUSDU_MAX_SIDE, "step": CANVAS_MULTIPLE}),
                "height": ("INT", {"default": VUSDU_DEFAULT_H, "min": MIN_DIM_PX, "max": VUSDU_MAX_SIDE, "step": CANVAS_MULTIPLE}),
                "tile_w": ("INT", {"default": VUSDU_DEFAULT_TILE_W, "min": MIN_DIM_PX, "max": MAX_DIM_PX, "step": CANVAS_MULTIPLE}),
                "tile_h": ("INT", {"default": VUSDU_DEFAULT_TILE_H, "min": MIN_DIM_PX, "max": MAX_DIM_PX, "step": CANVAS_MULTIPLE}),
                "tile_padding": ("INT", {"default": VUSDU_DEFAULT_PADDING, "min": USDU_MIN_PADDING, "max": USDU_MAX_PADDING, "step": USDU_PADDING_STEP}),
                "denoise": ("FLOAT", {"default": VUSDU_DEFAULT_DENOISE, "min": VUSDU_MIN_DENOISE, "max": VUSDU_MAX_DENOISE, "step": VUSDU_DENOISE_STEP}),
                "steps": ("INT", {"default": VUSDU_DEFAULT_STEPS, "min": VUSDU_MIN_STEPS, "max": VUSDU_MAX_STEPS, "step": 1}),
                "cfg_video": ("FLOAT", {"default": VUSDU_DEFAULT_CFG, "min": VUSDU_MIN_CFG, "max": VUSDU_MAX_CFG, "step": VUSDU_CFG_STEP}),
                "seed": ("INT", {"default": USDU_DEFAULT_SEED, "min": 0, "max": VUSDU_SEED_MAX, "control_after_generate": True}),
                "prompt": ("STRING", {"multiline": True, "default": VUSDU_DEFAULT_PROMPT}),
            },
            "optional": {
                "negative_prompt": ("STRING", {"multiline": True, "default": VUSDU_DEFAULT_NEGATIVE}),
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "video_vae": ("VAE",),
                "shift_video": ("FLOAT", {"default": VUSDU_DEFAULT_SHIFT, "min": VUSDU_MIN_SHIFT, "max": VUSDU_MAX_SHIFT, "step": VUSDU_SHIFT_STEP}),
                "seam_fix": ("BOOLEAN", {"default": False}),
                "profile": (PROFILE_LABELS, {"default": DEFAULT_PROFILE_LABEL}),
                "server_url": ("STRING", {"default": DEFAULT_REMOTE_API_URL}),
                "timeout_s": (
                    "INT",
                    {"default": DEFAULT_REMOTE_TIMEOUT_S, "min": MIN_REMOTE_TIMEOUT_S, "max": MAX_REMOTE_TIMEOUT_S, "step": REMOTE_TIMEOUT_STEP_S},
                ),
                "quality_gate": ("BOOLEAN", {"default": True}),
                "normalize_lufs": ("FLOAT", {"default": 0.0, "min": SEEDVR2_MIN_LUFS, "max": SEEDVR2_MAX_LUFS, "step": SEEDVR2_LUFS_STEP}),
            },
        }

    RETURN_TYPES = ("VIDEO", "STRING")
    RETURN_NAMES = ("video", "metrics_json")
    FUNCTION = "upscale"
    OUTPUT_NODE = True
    CATEGORY = "MiniMax H3 / Video"

    def upscale(
        self,
        video,
        resolution_preset: str = UPSCALE_DEFAULT_PRESET_LABEL,
        width: int = VUSDU_DEFAULT_W,
        height: int = VUSDU_DEFAULT_H,
        tile_w: int = VUSDU_DEFAULT_TILE_W,
        tile_h: int = VUSDU_DEFAULT_TILE_H,
        tile_padding: int = VUSDU_DEFAULT_PADDING,
        denoise: float = VUSDU_DEFAULT_DENOISE,
        steps: int = VUSDU_DEFAULT_STEPS,
        cfg_video: float = VUSDU_DEFAULT_CFG,
        seed: int = USDU_DEFAULT_SEED,
        prompt: str = "",
        negative_prompt: str = "",
        model=None,
        clip=None,
        video_vae=None,
        shift_video: float = VUSDU_DEFAULT_SHIFT,
        seam_fix: bool = False,
        profile: str = DEFAULT_PROFILE_LABEL,
        server_url: str = DEFAULT_REMOTE_API_URL,
        timeout_s: int = DEFAULT_REMOTE_TIMEOUT_S,
        quality_gate: bool = True,
        normalize_lufs: float = 0.0,
    ):
        eff_lufs = _validate_upscale_normalize_lufs(normalize_lufs)
        run_local = (model is not None and clip is not None and video_vae is not None) or _has_local_h3_cards()

        if run_local:
            from . import video_usdu as _vu

            frames_u8, audio_obj, fps_v = _decode_comfy_video_components(video)
            src_h, src_w = int(frames_u8.shape[1]), int(frames_u8.shape[2])
            eff_w, eff_h = _resolve_local_upscale_dims(
                src_w, src_h, resolution_preset, int(width), int(height),
                max_side=VUSDU_MAX_SIDE, max_area=VUSDU_MAX_AREA,
            )
            eff_tw, eff_th = int(tile_w), int(tile_h)
            if eff_h > eff_w and eff_tw > eff_th:
                eff_tw, eff_th = eff_th, eff_tw
            if model is None or clip is None or video_vae is None:
                loader = TTMiniMaxH3StackLoader()
                loaded = loader.load(
                    mode=DEFAULT_MODE_LABEL,
                    profile=profile,
                    canvas=CUSTOM_CANVAS_LABEL,
                    duration=CUSTOM_DURATION_LABEL,
                    auto_switch_ckpt=True,
                    custom_width=eff_tw,
                    custom_height=eff_th,
                    custom_frames=int(_vu.pad_video_frames_17k5(frames_u8)[0].shape[0]),
                )
                model = model if model is not None else loaded[0]
                clip = clip if clip is not None else loaded[1]
                video_vae = video_vae if video_vae is not None else loaded[2]
            out_u8, metrics = _vu.run_local_video_usdu(
                frames_u8,
                model=model,
                clip=clip,
                video_vae=video_vae,
                width=eff_w,
                height=eff_h,
                prompt=prompt or VUSDU_DEFAULT_PROMPT,
                negative_prompt=negative_prompt or VUSDU_DEFAULT_NEGATIVE,
                tile_w=eff_tw,
                tile_h=eff_th,
                tile_padding=int(tile_padding),
                denoise=float(denoise),
                steps=int(steps),
                cfg_video=float(cfg_video),
                shift_video=float(shift_video),
                seed=int(seed),
                fps=fps_v,
                seam_fix=bool(seam_fix),
            )
            import torch

            if eff_lufs < 0.0 and isinstance(audio_obj, dict) and audio_obj.get("waveform") is not None:
                _ensure_local_upscale_tools_path()
                import h3_audio_gate as _ag

                wf_t = audio_obj["waveform"]
                sr_a = int(audio_obj.get("sample_rate") or AUDIO_SAMPLE_RATE_HZ)
                wf_np = wf_t.detach().cpu().float().numpy() if hasattr(wf_t, "detach") else wf_t
                norm_np, _lufs_meta = _ag.normalize_waveform_lufs_dynamic(wf_np, sample_rate=sr_a, target_lufs=eff_lufs)
                audio_obj = dict(audio_obj, waveform=torch.from_numpy(norm_np).to(dtype=wf_t.dtype if hasattr(wf_t, "dtype") else torch.float32))
            metrics["normalize_lufs"] = eff_lufs

            if quality_gate:
                try:
                    import dataclasses as _dc

                    _ensure_local_upscale_tools_path()
                    import h3_frame_gate as _fg

                    fg_rep = _fg.evaluate_frames(out_u8)
                    fg_d = fg_rep.to_summary_dict()
                    fg_slim = {
                        "passed": bool(fg_d.get("passed")),
                        "max_p16": round(float(fg_d.get("max_p16") or 0.0), UPSCALE_QC_ROUND_DIGITS),
                        "max_p8": round(float(fg_d.get("max_p8") or 0.0), UPSCALE_QC_ROUND_DIGITS),
                        "failures": list(fg_d.get("failures") or ())[:UPSCALE_QC_MAX_FAILURES],
                    }
                    ag_slim = None
                    if isinstance(audio_obj, dict) and audio_obj.get("waveform") is not None:
                        import h3_audio_gate as _ag

                        wf_t = audio_obj["waveform"]
                        sr_a = int(audio_obj.get("sample_rate") or AUDIO_SAMPLE_RATE_HZ)
                        wf_np = wf_t.detach().cpu().float().numpy() if hasattr(wf_t, "detach") else wf_t
                        a_thr = _dc.replace(_ag.DEFAULT_AUDIO_THRESHOLDS, expected_sample_rate=sr_a, require_stereo=False)
                        vd_s = float(out_u8.shape[0]) / float(fps_v) if float(fps_v) > 0.0 else None
                        ag_rep = _ag.evaluate_waveform(wf_np, sample_rate=sr_a, video_duration_s=vd_s, thresholds=a_thr)
                        ag_d = ag_rep.to_summary_dict()
                        ag_slim = {
                            "passed": bool(ag_d.get("passed")),
                            "sample_rate": sr_a,
                            "failures": list(ag_d.get("failures") or ())[:UPSCALE_QC_MAX_FAILURES],
                        }
                    metrics["qc_passed"] = bool(fg_slim["passed"]) and (ag_slim is None or bool(ag_slim["passed"]))
                    metrics["frame_gate"] = fg_slim
                    if ag_slim is not None:
                        metrics["audio_gate"] = ag_slim
                except Exception as exc:
                    metrics["qc_passed"] = None
                    metrics["qc_error"] = f"{type(exc).__name__}: {exc}"

            imgs_t = torch.from_numpy(out_u8).to(dtype=torch.float32).div_(UINT8_MAX_F).contiguous()
            vid_out = None
            for c3_m in _iter_h3_3card_modules():
                bld = getattr(c3_m, "_build_comfy_video_from_components", None)
                if callable(bld):
                    vid_out = bld(imgs_t, audio_obj, float(fps_v))
                    if vid_out is not None:
                        break
            if vid_out is None:
                from fractions import Fraction
                from comfy_api.latest import InputImpl, Types

                vid_out = InputImpl.VideoFromComponents(
                    Types.VideoComponents(images=imgs_t, audio=audio_obj, frame_rate=Fraction(round(float(fps_v) * 1000), 1000)),
                    bit_depth=8,
                )
            metrics_s = json.dumps(metrics)
            badge = _format_upscale_ui_badge("TT-USDU-Video", metrics)
            return {"ui": {"text": [badge]}, "result": (vid_out, metrics_s)}

        # Sandboxed remote ComfyUI (:8196) -> guarded loopback gateway (:8197/jobs, mode="video_usdu")
        src_b64 = _video_input_to_b64(video)
        preset_key = _resolve_upscale_preset_key(resolution_preset)
        payload = {
            "mode": "video_usdu",
            "profile": resolve_profile_key(profile),
            "resolution_preset": preset_key,
            "width": (0 if preset_key == "auto_1_5x" else int(width)),
            "height": (0 if preset_key == "auto_1_5x" else int(height)),
            "tile_w": int(tile_w),
            "tile_h": int(tile_h),
            "tile_padding": int(tile_padding),
            "denoise": float(denoise),
            "steps": int(steps),
            "cfg_video": float(cfg_video),
            "shift_video": float(shift_video),
            "seam_fix": bool(seam_fix),
            "seed": int(seed),
            "quality_gate": bool(quality_gate),
            "max_retries": 0,
            "normalize_lufs": eff_lufs,
            "positive_prompt": (prompt or VUSDU_DEFAULT_PROMPT).strip(),
            "negative_prompt": (negative_prompt or VUSDU_DEFAULT_NEGATIVE).strip(),
            "source_video_b64": src_b64,
        }
        body_bytes = json.dumps(payload).encode("utf-8")
        if len(body_bytes) > REMOTE_MAX_PAYLOAD_BYTES:
            raise ValueError(f"Encoded video_usdu payload ({len(body_bytes)} B) exceeds limit {REMOTE_MAX_PAYLOAD_BYTES} B")
        wrap_fn = _REMOTE_VIDEO_WRAP_FN if _REMOTE_VIDEO_WRAP_FN is not None else _mp4_bytes_to_comfy_video
        if _REMOTE_POST_FN is not None:
            mp4_bytes, metrics_json = _REMOTE_POST_FN(server_url, payload, int(timeout_s))
        else:
            mp4_bytes, metrics_json = _default_remote_post(server_url, payload, int(timeout_s), payload_bytes=body_bytes)
        badge = _format_upscale_ui_badge("TT-USDU-Video", metrics_json)
        return {"ui": {"text": [badge]}, "result": (wrap_fn(mp4_bytes), metrics_json)}


SEEDVR2_DEFAULT_W = 1920
SEEDVR2_DEFAULT_H = 1056
SEEDVR2_MAX_W = 2560
SEEDVR2_MAX_H = 1440
SEEDVR2_MAX_SIDE = SEEDVR2_MAX_W
SEEDVR2_MAX_AREA = SEEDVR2_MAX_W * SEEDVR2_MAX_H
SEEDVR2_DEFAULT_SEED = 666
SEEDVR2_DEFAULT_TIMEOUT_S = 1200
SEEDVR2_MIN_TIMEOUT_S = 120
SEEDVR2_MAX_TIMEOUT_S = 3600
SEEDVR2_MAX_GRAIN_SIGMA = 6.0
SEEDVR2_GRAIN_STEP = 0.1
SEEDVR2_FUSION_TABLE = (
    ("adaptive", "adaptive — Smart Detail Preserve (Hero Default)"),
    ("tone-lock", "tone-lock — Color-Locked Film Blend"),
    ("raw", "raw — Pure SeedVR2-7B Output"),
)
SEEDVR2_FUSION_LABELS = [lbl for _k, lbl in SEEDVR2_FUSION_TABLE]
SEEDVR2_DEFAULT_FUSION_LABEL = SEEDVR2_FUSION_LABELS[0]
SEEDVR2_FUSION_LABEL_TO_KEY = {lbl: k for k, lbl in SEEDVR2_FUSION_TABLE}
SEEDVR2_BIT_DEPTH_8 = 8
SEEDVR2_BIT_DEPTH_10 = 10
SEEDVR2_BIT_DEPTH_TABLE = (
    (SEEDVR2_BIT_DEPTH_8, "8-bit H.264 (ComfyUI Preview + Universal) [Default]"),
    (SEEDVR2_BIT_DEPTH_10, "10-bit High10 (Archival Master)"),
)
SEEDVR2_BIT_DEPTH_LABELS = [lbl for _k, lbl in SEEDVR2_BIT_DEPTH_TABLE]
SEEDVR2_DEFAULT_BIT_DEPTH_LABEL = SEEDVR2_BIT_DEPTH_LABELS[0]
SEEDVR2_BIT_DEPTH_LABEL_TO_VAL = {lbl: k for k, lbl in SEEDVR2_BIT_DEPTH_TABLE}


class TTMiniMaxH3SeedVR2Upscale:
    """Standalone end-of-pipeline 4x P150 SeedVR2-7B Hero 2K video upscaler via guarded :8197 gateway."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("VIDEO",),
                "resolution_preset": (UPSCALE_PRESET_LABELS, {"default": UPSCALE_DEFAULT_PRESET_LABEL}),
                "width": ("INT", {"default": SEEDVR2_DEFAULT_W, "min": MIN_DIM_PX, "max": SEEDVR2_MAX_SIDE, "step": CANVAS_MULTIPLE}),
                "height": ("INT", {"default": SEEDVR2_DEFAULT_H, "min": MIN_DIM_PX, "max": SEEDVR2_MAX_SIDE, "step": CANVAS_MULTIPLE}),
                "fusion": (SEEDVR2_FUSION_LABELS, {"default": SEEDVR2_DEFAULT_FUSION_LABEL}),
                "bit_depth": (SEEDVR2_BIT_DEPTH_LABELS, {"default": SEEDVR2_DEFAULT_BIT_DEPTH_LABEL}),
                "seed": ("INT", {"default": SEEDVR2_DEFAULT_SEED, "min": 0, "max": VUSDU_SEED_MAX, "control_after_generate": True}),
            },
            "optional": {
                "grain_sigma": ("FLOAT", {"default": 0.0, "min": 0.0, "max": SEEDVR2_MAX_GRAIN_SIGMA, "step": SEEDVR2_GRAIN_STEP}),
                "quality_gate": ("BOOLEAN", {"default": True}),
                "normalize_lufs": ("FLOAT", {"default": 0.0, "min": SEEDVR2_MIN_LUFS, "max": SEEDVR2_MAX_LUFS, "step": SEEDVR2_LUFS_STEP}),
                "server_url": ("STRING", {"default": DEFAULT_REMOTE_API_URL}),
                "timeout_s": (
                    "INT",
                    {"default": SEEDVR2_DEFAULT_TIMEOUT_S, "min": SEEDVR2_MIN_TIMEOUT_S, "max": SEEDVR2_MAX_TIMEOUT_S, "step": REMOTE_TIMEOUT_STEP_S},
                ),
            },
        }

    RETURN_TYPES = ("VIDEO", "STRING")
    RETURN_NAMES = ("video", "metrics_json")
    FUNCTION = "upscale"
    OUTPUT_NODE = True
    CATEGORY = "MiniMax H3 / Video"

    def upscale(
        self,
        video,
        resolution_preset: str = UPSCALE_DEFAULT_PRESET_LABEL,
        width: int = SEEDVR2_DEFAULT_W,
        height: int = SEEDVR2_DEFAULT_H,
        fusion: str = SEEDVR2_DEFAULT_FUSION_LABEL,
        bit_depth: str = SEEDVR2_DEFAULT_BIT_DEPTH_LABEL,
        seed: int = SEEDVR2_DEFAULT_SEED,
        grain_sigma: float = 0.0,
        quality_gate: bool = True,
        normalize_lufs: float = 0.0,
        server_url: str = DEFAULT_REMOTE_API_URL,
        timeout_s: int = SEEDVR2_DEFAULT_TIMEOUT_S,
    ):
        eff_lufs = _validate_upscale_normalize_lufs(normalize_lufs)
        src_b64 = _video_input_to_b64(video)
        preset_key = _resolve_upscale_preset_key(resolution_preset)
        fusion_key = SEEDVR2_FUSION_LABEL_TO_KEY.get(str(fusion), str(fusion).strip().lower())
        if isinstance(bit_depth, int) and not isinstance(bit_depth, bool):
            bit_depth_val = bit_depth
        else:
            bit_depth_val = SEEDVR2_BIT_DEPTH_LABEL_TO_VAL.get(
                str(bit_depth),
                SEEDVR2_BIT_DEPTH_10 if str(bit_depth).strip().startswith("10") else SEEDVR2_BIT_DEPTH_8,
            )
        payload: dict[str, Any] = {
            "mode": "seedvr2_7b",
            "resolution_preset": preset_key,
            "width": (0 if preset_key == "auto_1_5x" else int(width)),
            "height": (0 if preset_key == "auto_1_5x" else int(height)),
            "fusion": fusion_key,
            "bit_depth": int(bit_depth_val),
            "grain_sigma": float(grain_sigma),
            "seed": int(seed),
            "quality_gate": bool(quality_gate),
            "normalize_lufs": eff_lufs,
            "source_video_b64": src_b64,
        }
        extra_headers: dict[str, str] | None = None
        if _is_loopback_http_url(server_url):
            tok = _read_owner_token()
            if tok:
                extra_headers = {OWNER_TOKEN_HEADER: tok}
                pid = _get_current_comfy_prompt_id()
                if pid:
                    payload["caller_prompt_id"] = pid
        body_bytes = json.dumps(payload).encode("utf-8")
        if len(body_bytes) > REMOTE_MAX_PAYLOAD_BYTES:
            raise ValueError(f"Encoded seedvr2_7b payload ({len(body_bytes)} B) exceeds limit {REMOTE_MAX_PAYLOAD_BYTES} B")
        wrap_fn = _REMOTE_VIDEO_WRAP_FN if _REMOTE_VIDEO_WRAP_FN is not None else _mp4_bytes_to_comfy_video
        if _REMOTE_POST_FN is not None:
            mp4_bytes, metrics_json = _REMOTE_POST_FN(server_url, payload, int(timeout_s))
        else:
            mp4_bytes, metrics_json = _default_remote_post(
                server_url,
                payload,
                int(timeout_s),
                payload_bytes=body_bytes,
                extra_headers=extra_headers,
            )
        badge = _format_upscale_ui_badge("SeedVR2-7B", metrics_json)
        return {"ui": {"text": [badge]}, "result": (wrap_fn(mp4_bytes), metrics_json)}


class TTMiniMaxH3SeedVR2BatchUpscale:
    """TrevSpacer :8188-only standalone folder batch SeedVR2-7B 2K upscaler (NEVER in REMOTE_NODE_KEYS)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "input_folder": ("STRING", {"default": SEEDVR2_BATCH_DEFAULT_IN}),
                "output_folder": ("STRING", {"default": SEEDVR2_BATCH_DEFAULT_OUT}),
                "resolution_preset": (UPSCALE_PRESET_LABELS, {"default": UPSCALE_DEFAULT_PRESET_LABEL}),
                "width": ("INT", {"default": SEEDVR2_DEFAULT_W, "min": MIN_DIM_PX, "max": SEEDVR2_MAX_SIDE, "step": CANVAS_MULTIPLE}),
                "height": ("INT", {"default": SEEDVR2_DEFAULT_H, "min": MIN_DIM_PX, "max": SEEDVR2_MAX_SIDE, "step": CANVAS_MULTIPLE}),
                "fusion": (SEEDVR2_FUSION_LABELS, {"default": SEEDVR2_DEFAULT_FUSION_LABEL}),
                "bit_depth": (SEEDVR2_BIT_DEPTH_LABELS, {"default": SEEDVR2_DEFAULT_BIT_DEPTH_LABEL}),
                "seed": ("INT", {"default": SEEDVR2_DEFAULT_SEED, "min": 0, "max": VUSDU_SEED_MAX, "control_after_generate": True}),
            },
            "optional": {
                "grain_sigma": ("FLOAT", {"default": 0.0, "min": 0.0, "max": SEEDVR2_MAX_GRAIN_SIGMA, "step": SEEDVR2_GRAIN_STEP}),
                "quality_gate": ("BOOLEAN", {"default": True}),
                "normalize_lufs": ("FLOAT", {"default": 0.0, "min": SEEDVR2_MIN_LUFS, "max": SEEDVR2_MAX_LUFS, "step": SEEDVR2_LUFS_STEP}),
                "timeout_s": (
                    "INT",
                    {"default": SEEDVR2_BATCH_DEFAULT_TIMEOUT_S, "min": SEEDVR2_MIN_TIMEOUT_S, "max": SEEDVR2_BATCH_MAX_TIMEOUT_S, "step": REMOTE_TIMEOUT_STEP_S},
                ),
                "backend": (BATCH_BACKEND_LABELS, {"default": BATCH_DEFAULT_BACKEND_LABEL}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("output_folder", "batch_report_json")
    FUNCTION = "upscale_folder"
    OUTPUT_NODE = True
    CATEGORY = "MiniMax H3 / Video"

    def upscale_folder(
        self,
        input_folder: str = SEEDVR2_BATCH_DEFAULT_IN,
        output_folder: str = SEEDVR2_BATCH_DEFAULT_OUT,
        resolution_preset: str = UPSCALE_DEFAULT_PRESET_LABEL,
        width: int = SEEDVR2_DEFAULT_W,
        height: int = SEEDVR2_DEFAULT_H,
        fusion: str = SEEDVR2_DEFAULT_FUSION_LABEL,
        bit_depth: str = SEEDVR2_DEFAULT_BIT_DEPTH_LABEL,
        seed: int = SEEDVR2_DEFAULT_SEED,
        grain_sigma: float = 0.0,
        quality_gate: bool = True,
        normalize_lufs: float = 0.0,
        timeout_s: int = SEEDVR2_BATCH_DEFAULT_TIMEOUT_S,
        backend: str = BATCH_DEFAULT_BACKEND_LABEL,
    ):
        eff_lufs = _validate_upscale_normalize_lufs(normalize_lufs)
        _ensure_local_upscale_tools_path()
        import h3_seedvr2_api as sv2_api

        backend_key = BATCH_BACKEND_LABEL_TO_KEY.get(str(backend), str(backend).strip().lower())
        if backend_key not in ("seedvr2_7b", "tt_usdu_video"):
            raise ValueError(f"Unsupported batch backend {backend!r}; expected seedvr2_7b or tt_usdu_video")
        preset_key = _resolve_upscale_preset_key(resolution_preset)
        fusion_key = SEEDVR2_FUSION_LABEL_TO_KEY.get(str(fusion), str(fusion).strip().lower())
        if isinstance(bit_depth, int) and not isinstance(bit_depth, bool):
            bit_depth_val = bit_depth
        else:
            bit_depth_val = SEEDVR2_BIT_DEPTH_LABEL_TO_VAL.get(
                str(bit_depth),
                SEEDVR2_BIT_DEPTH_10 if str(bit_depth).strip().startswith("10") else SEEDVR2_BIT_DEPTH_8,
            )
        cancel_event = threading.Event()
        stop_watch = threading.Event()
        pbar_box: list[Any] = [None]

        def _watch_interrupt() -> None:
            while not stop_watch.wait(SEEDVR2_BATCH_INTERRUPT_POLL_S):
                try:
                    import comfy.model_management as mm  # type: ignore

                    chk = getattr(mm, "processing_interrupted", None)
                    if callable(chk) and chk():
                        cancel_event.set()
                        return
                except Exception:
                    return

        def _on_progress(step: int | None, max_steps: int | None, stage: str | None) -> None:
            if step is None or not max_steps:
                return
            try:
                import comfy.utils  # type: ignore

                if pbar_box[0] is None:
                    pbar_box[0] = comfy.utils.ProgressBar(int(max_steps))
                pbar_box[0].update_absolute(int(step), int(max_steps))
            except Exception:
                pass
            if stage:
                print(f"[h3-upscale-batch] step {step}/{max_steps} ({stage})", flush=True)

        watch_thr = threading.Thread(target=_watch_interrupt, daemon=True)
        watch_thr.start()
        try:
            if backend_key == "seedvr2_7b":
                rep = sv2_api.run_seedvr2_batch_folder(
                    input_folder,
                    output_folder,
                    width=int(width),
                    height=int(height),
                    resolution_preset=preset_key,
                    fusion=fusion_key,
                    bit_depth=int(bit_depth_val),
                    grain_sigma=float(grain_sigma),
                    seed=int(seed),
                    quality_gate=bool(quality_gate),
                    normalize_lufs=eff_lufs,
                    caller_prompt_id=_get_current_comfy_prompt_id(),
                    cancel_event=cancel_event,
                    on_progress=_on_progress,
                    timeout_s=float(timeout_s),
                )
                title_lbl = "SeedVR2-7B Batch"
            else:
                from . import video_usdu as _vu

                def _load_stack(tw: int, th: int, pf: int):
                    loaded = TTMiniMaxH3StackLoader().load(
                        mode=DEFAULT_MODE_LABEL,
                        profile=DEFAULT_PROFILE_LABEL,
                        canvas=CUSTOM_CANVAS_LABEL,
                        duration=CUSTOM_DURATION_LABEL,
                        auto_switch_ckpt=True,
                        custom_width=int(tw),
                        custom_height=int(th),
                        custom_frames=int(pf),
                    )
                    return loaded[0], loaded[1], loaded[2]

                def _run_usdu(frames_u8, **kw):
                    return _vu.run_local_video_usdu(
                        frames_u8,
                        prompt=VUSDU_DEFAULT_PROMPT,
                        negative_prompt=VUSDU_DEFAULT_NEGATIVE,
                        **kw,
                    )

                rep = sv2_api.run_tt_usdu_batch_folder(
                    input_folder,
                    output_folder,
                    load_stack_fn=_load_stack,
                    run_video_usdu_fn=_run_usdu,
                    width=int(width),
                    height=int(height),
                    resolution_preset=preset_key,
                    seed=int(seed),
                    quality_gate=bool(quality_gate),
                    normalize_lufs=eff_lufs,
                    cancel_event=cancel_event,
                    on_progress=_on_progress,
                )
                title_lbl = "TT-USDU-Video Batch"
        finally:
            stop_watch.set()
            watch_thr.join(timeout=SEEDVR2_BATCH_WATCH_JOIN_S)
        qc_val = rep.get("qc_all_passed")
        if not quality_gate:
            qc_tag = "QC OFF"
        elif qc_val is True:
            qc_tag = "QC PASS"
        elif qc_val is False:
            qc_tag = "QC WARN"
        else:
            qc_tag = "QC SKIP"
        badge = f"{title_lbl} | {rep['count']} clips | {rep['wall_s']}s | {qc_tag}"
        return {"ui": {"text": [badge]}, "result": (str(rep["output_folder"]), json.dumps(rep))}


REMOTE_NODE_KEYS = (
    "TTMiniMaxH3PromptBuilder",
    "TTMiniMaxH3GenerateRemote",
    "TTMiniMaxH3ImageGenerate",
    "TTMiniMaxH3UltimateUpscale",
    "TTMiniMaxH3VideoUltimateUpscale",
    "TTMiniMaxH3SeedVR2Upscale",
    "TTMiniMaxH3QualityGate",
    "TTMiniMaxH3StackSwitch",
    "TTMiniMaxH3ExtractFrame",
    "TTMiniMaxH3ExtractVideoFrame",
)

NODE_CLASS_MAPPINGS = {
    "TTMiniMaxH3StackLoader": TTMiniMaxH3StackLoader,
    "TTMiniMaxH3PromptBuilder": TTMiniMaxH3PromptBuilder,
    "TTMiniMaxH3CinemaSampler": TTMiniMaxH3CinemaSampler,
    "TTMiniMaxH3GenerateRemote": TTMiniMaxH3GenerateRemote,
    "TTMiniMaxH3ImageGenerate": TTMiniMaxH3ImageGenerate,
    "TTMiniMaxH3UltimateUpscale": TTMiniMaxH3UltimateUpscale,
    "TTMiniMaxH3VideoUltimateUpscale": TTMiniMaxH3VideoUltimateUpscale,
    "TTMiniMaxH3SeedVR2Upscale": TTMiniMaxH3SeedVR2Upscale,
    "TTMiniMaxH3SeedVR2BatchUpscale": TTMiniMaxH3SeedVR2BatchUpscale,
    "TTMiniMaxH3QualityGate": TTMiniMaxH3QualityGate,
    "TTMiniMaxH3StackSwitch": TTMiniMaxH3StackSwitch,
    "TTMiniMaxH3ExtractFrame": TTMiniMaxH3ExtractFrame,
    "TTMiniMaxH3ExtractVideoFrame": TTMiniMaxH3ExtractVideoFrame,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TTMiniMaxH3StackLoader": "TT MiniMax H3 · 4-Card All-In-One Stack (P150 K4)",
    "TTMiniMaxH3PromptBuilder": "TT MiniMax H3 · Structured Cinema Prompt Builder",
    "TTMiniMaxH3CinemaSampler": "TT MiniMax H3 · 24fps Cinema Sampler Setup",
    "TTMiniMaxH3GenerateRemote": "TT MiniMax H3 · 4-Card Video Generator (Remote API)",
    "TTMiniMaxH3ImageGenerate": "TT MiniMax H3 · 4-Card Image Generator & 16-Ref Editor (16 MP)",
    "TTMiniMaxH3UltimateUpscale": "TT MiniMax H3 Ultimate Upscale (4K Tiled)",
    "TTMiniMaxH3VideoUltimateUpscale": "TT MiniMax H3 · 3D Video Ultimate Upscale (2K/4K, Zero Service Stop)",
    "TTMiniMaxH3SeedVR2Upscale": "TT MiniMax H3 · SeedVR2-7B Hero 2K Video Upscaler (4x P150)",
    "TTMiniMaxH3SeedVR2BatchUpscale": "TT MiniMax H3 · SeedVR2-7B Batch Folder 2K Upscaler (:8188 Only)",
    "TTMiniMaxH3QualityGate": "TT MiniMax H3 · Per-Frame Quality Gate (Zero-Dot Guard)",
    "TTMiniMaxH3StackSwitch": "TT MiniMax H3 · Stack Switch (h3image <-> flux3)",
    "TTMiniMaxH3ExtractFrame": "TT MiniMax H3 · Extract Continuity Frame (Shot -> Shot)",
    "TTMiniMaxH3ExtractVideoFrame": "TT MiniMax H3 · Extract Video Frame (Direct VIDEO -> Shot 2)",
}
