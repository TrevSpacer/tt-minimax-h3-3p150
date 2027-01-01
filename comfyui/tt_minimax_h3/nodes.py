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

from dataclasses import dataclass
import contextlib
import json
import math
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.request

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


# --- MiniMax-H3-Image (16-Ref, 4-16 MP, :8199) Constants & Node ---



# --- Modularized Submodule Re-Exports (loaded after core constants/nodes; zero circular imports) ---
QUALITY_GATE_MAX_RETRIES = 3

from . import nodes_image as _nodes_image

DEFAULT_IMAGE_API_URL = _nodes_image.DEFAULT_IMAGE_API_URL
MAX_IMAGE_REFS = _nodes_image.MAX_IMAGE_REFS
IMAGE_MIN_DIM_PX = _nodes_image.IMAGE_MIN_DIM_PX
IMAGE_MAX_DIM_PX = _nodes_image.IMAGE_MAX_DIM_PX
IMAGE_DEFAULT_DIM_PX = _nodes_image.IMAGE_DEFAULT_DIM_PX
IMAGE_DEFAULT_STEPS = _nodes_image.IMAGE_DEFAULT_STEPS
IMAGE_MIN_STEPS = _nodes_image.IMAGE_MIN_STEPS
IMAGE_MAX_STEPS = _nodes_image.IMAGE_MAX_STEPS
IMAGE_DEFAULT_TIMEOUT_S = _nodes_image.IMAGE_DEFAULT_TIMEOUT_S
IMAGE_MIN_TIMEOUT_S = _nodes_image.IMAGE_MIN_TIMEOUT_S
IMAGE_MAX_TIMEOUT_S = _nodes_image.IMAGE_MAX_TIMEOUT_S
IMAGE_TIMEOUT_STEP_S = _nodes_image.IMAGE_TIMEOUT_STEP_S
IMAGE_SIZE_TABLE = _nodes_image.IMAGE_SIZE_TABLE
IMAGE_SIZE_LABELS = _nodes_image.IMAGE_SIZE_LABELS
IMAGE_SIZE_LABEL_TO_VAL = _nodes_image.IMAGE_SIZE_LABEL_TO_VAL
DEFAULT_IMAGE_SIZE_LABEL = _nodes_image.DEFAULT_IMAGE_SIZE_LABEL
IMAGE_DEFAULT_MIN_AREA = _nodes_image.IMAGE_DEFAULT_MIN_AREA
IMAGE_MIN_AREA_TABLE = _nodes_image.IMAGE_MIN_AREA_TABLE
IMAGE_MIN_AREA_LABELS = _nodes_image.IMAGE_MIN_AREA_LABELS
IMAGE_MIN_AREA_LABEL_TO_VAL = _nodes_image.IMAGE_MIN_AREA_LABEL_TO_VAL
DEFAULT_IMAGE_MIN_AREA_LABEL = _nodes_image.DEFAULT_IMAGE_MIN_AREA_LABEL
resolve_image_size = _nodes_image.resolve_image_size
IMAGE_ASYNC_POLL_INIT_S = _nodes_image.IMAGE_ASYNC_POLL_INIT_S
IMAGE_ASYNC_POLL_MAX_S = _nodes_image.IMAGE_ASYNC_POLL_MAX_S
IMAGE_ASYNC_POLL_STEP_S = _nodes_image.IMAGE_ASYNC_POLL_STEP_S
IMAGE_ASYNC_POLL_S = _nodes_image.IMAGE_ASYNC_POLL_S
POLL_FLOAT_EPS = _nodes_image.POLL_FLOAT_EPS
IMAGE_REF_MAX_SHORT_EDGE_TABLE = _nodes_image.IMAGE_REF_MAX_SHORT_EDGE_TABLE
IMAGE_REF_MAX_SHORT_EDGE_LABELS = _nodes_image.IMAGE_REF_MAX_SHORT_EDGE_LABELS
IMAGE_REF_MAX_SHORT_EDGE_LABEL_TO_VAL = _nodes_image.IMAGE_REF_MAX_SHORT_EDGE_LABEL_TO_VAL
DEFAULT_IMAGE_REF_MAX_SHORT_EDGE_LABEL = _nodes_image.DEFAULT_IMAGE_REF_MAX_SHORT_EDGE_LABEL
resolve_image_ref_max_short_edge = _nodes_image.resolve_image_ref_max_short_edge
_sync_image_post = _nodes_image._sync_image_post
IMAGE_SUBMIT_RETRY_HTTP_CODES = _nodes_image.IMAGE_SUBMIT_RETRY_HTTP_CODES
_post_image_jobs_with_transient_retry = _nodes_image._post_image_jobs_with_transient_retry
_image_post_via_async_jobs = _nodes_image._image_post_via_async_jobs
DEFAULT_OWNER_TOKEN_FILE = _nodes_image.DEFAULT_OWNER_TOKEN_FILE
OWNER_TOKEN_HEADER = _nodes_image.OWNER_TOKEN_HEADER
MAX_OWNER_TOKEN_BYTES = _nodes_image.MAX_OWNER_TOKEN_BYTES
STACK_HEALTH_PROBE_TIMEOUT_S = _nodes_image.STACK_HEALTH_PROBE_TIMEOUT_S
STACK_SWITCH_DEFAULT_TIMEOUT_S = _nodes_image.STACK_SWITCH_DEFAULT_TIMEOUT_S
STACK_SWITCH_CLIENT_MARGIN_S = _nodes_image.STACK_SWITCH_CLIENT_MARGIN_S
STACK_SWITCH_INTR_POLL_S = _nodes_image.STACK_SWITCH_INTR_POLL_S
STACK_SWITCH_MIN_TIMEOUT_S = _nodes_image.STACK_SWITCH_MIN_TIMEOUT_S
STACK_SWITCH_MAX_TIMEOUT_S = _nodes_image.STACK_SWITCH_MAX_TIMEOUT_S
STACK_SWITCH_TIMEOUT_STEP_S = _nodes_image.STACK_SWITCH_TIMEOUT_STEP_S
LOCAL_IMAGE_BACKEND_PORT = _nodes_image.LOCAL_IMAGE_BACKEND_PORT
LOCAL_LOOPBACK_HOSTS = _nodes_image.LOCAL_LOOPBACK_HOSTS
H3_IMAGE_HEALTH_SERVICE = _nodes_image.H3_IMAGE_HEALTH_SERVICE
STACK_SWITCH_TARGETS = _nodes_image.STACK_SWITCH_TARGETS
VALID_STACK_SWITCH_TARGETS = _nodes_image.VALID_STACK_SWITCH_TARGETS
STACK_ERROR_PREVIEW_CHARS = _nodes_image.STACK_ERROR_PREVIEW_CHARS
_STACK_HTTP_FN = _nodes_image._STACK_HTTP_FN
_std_stack_http_call = _nodes_image._std_stack_http_call
_is_local_8199_url = _nodes_image._is_local_8199_url
_get_current_comfy_prompt_id = _nodes_image._get_current_comfy_prompt_id
_read_owner_token = _nodes_image._read_owner_token
_format_stack_http_error = _nodes_image._format_stack_http_error
_is_loopback_http_url = _nodes_image._is_loopback_http_url
_build_stack_switch_request = _nodes_image._build_stack_switch_request
_is_probe_timeout_exc = _nodes_image._is_probe_timeout_exc
_ensure_local_image_stack = _nodes_image._ensure_local_image_stack
_default_image_post = _nodes_image._default_image_post
_png_b64_to_comfy_image = _nodes_image._png_b64_to_comfy_image
_IMAGE_POST_FN = _nodes_image._IMAGE_POST_FN
TTMiniMaxH3ImageGenerate = _nodes_image.TTMiniMaxH3ImageGenerate

from . import nodes_remote as _nodes_remote

DEFAULT_REMOTE_API_URL = _nodes_remote.DEFAULT_REMOTE_API_URL
DEFAULT_REMOTE_TIMEOUT_S = _nodes_remote.DEFAULT_REMOTE_TIMEOUT_S
MIN_REMOTE_TIMEOUT_S = _nodes_remote.MIN_REMOTE_TIMEOUT_S
MAX_REMOTE_TIMEOUT_S = _nodes_remote.MAX_REMOTE_TIMEOUT_S
MAX_REMOTE_QUEUE_WAIT_S = _nodes_remote.MAX_REMOTE_QUEUE_WAIT_S
REMOTE_TIMEOUT_STEP_S = _nodes_remote.REMOTE_TIMEOUT_STEP_S
MAX_REMOTE_REFS = _nodes_remote.MAX_REMOTE_REFS
UINT8_MAX_F = _nodes_remote.UINT8_MAX_F
PCM16_MAX = _nodes_remote.PCM16_MAX
PCM16_SAMPLE_WIDTH = _nodes_remote.PCM16_SAMPLE_WIDTH
VIDEO_NDIM_BATCHED = _nodes_remote.VIDEO_NDIM_BATCHED
VIDEO_H_AXIS_FROM_END = _nodes_remote.VIDEO_H_AXIS_FROM_END
AUDIO_NDIM_BATCHED = _nodes_remote.AUDIO_NDIM_BATCHED
AUDIO_NDIM_STEREO = _nodes_remote.AUDIO_NDIM_STEREO
IMAGE_NDIM_BATCHED = _nodes_remote.IMAGE_NDIM_BATCHED
IMAGE_NDIM_SINGLE = _nodes_remote.IMAGE_NDIM_SINGLE
RGB_CHANNELS = _nodes_remote.RGB_CHANNELS
QUALITY_GATE_REMOTE_MIN_FRAMES = _nodes_remote.QUALITY_GATE_REMOTE_MIN_FRAMES
REMOTE_MODE_TABLE = _nodes_remote.REMOTE_MODE_TABLE
REMOTE_MODE_LABELS = _nodes_remote.REMOTE_MODE_LABELS
REMOTE_MODE_LABEL_TO_KEY = _nodes_remote.REMOTE_MODE_LABEL_TO_KEY
REMOTE_MODE_VALID_KEYS = _nodes_remote.REMOTE_MODE_VALID_KEYS
DEFAULT_REMOTE_MODE_LABEL = _nodes_remote.DEFAULT_REMOTE_MODE_LABEL
REF_IMAGE_SIZE_OPTIONS = _nodes_remote.REF_IMAGE_SIZE_OPTIONS
resolve_remote_mode_key = _nodes_remote.resolve_remote_mode_key
_tensor_frames_to_png_b64_list = _nodes_remote._tensor_frames_to_png_b64_list
_save_video_to_bytes = _nodes_remote._save_video_to_bytes
_video_input_to_b64 = _nodes_remote._video_input_to_b64
_audio_input_to_wav_b64 = _nodes_remote._audio_input_to_wav_b64
_mp4_bytes_to_comfy_video = _nodes_remote._mp4_bytes_to_comfy_video
_std_http_call = _nodes_remote._std_http_call
_post_jobs_with_idempotency_retry = _nodes_remote._post_jobs_with_idempotency_retry
_poll_get_with_transient_retry = _nodes_remote._poll_get_with_transient_retry
_remote_post_via_async_jobs = _nodes_remote._remote_post_via_async_jobs
_sync_remote_post = _nodes_remote._sync_remote_post
_default_remote_post = _nodes_remote._default_remote_post
_REMOTE_POST_FN = _nodes_remote._REMOTE_POST_FN
_REMOTE_VIDEO_WRAP_FN = _nodes_remote._REMOTE_VIDEO_WRAP_FN
TTMiniMaxH3GenerateRemote = _nodes_remote.TTMiniMaxH3GenerateRemote
DEFAULT_GATE_MAX_P16 = _nodes_remote.DEFAULT_GATE_MAX_P16
DEFAULT_GATE_MAX_P8 = _nodes_remote.DEFAULT_GATE_MAX_P8
GATE_THRESHOLD_MIN = _nodes_remote.GATE_THRESHOLD_MIN
GATE_THRESHOLD_MAX = _nodes_remote.GATE_THRESHOLD_MAX
GATE_THRESHOLD_STEP = _nodes_remote.GATE_THRESHOLD_STEP
GATE_DEFAULT_FPS = _nodes_remote.GATE_DEFAULT_FPS
GATE_MIN_FPS = _nodes_remote.GATE_MIN_FPS
GATE_MAX_FPS = _nodes_remote.GATE_MAX_FPS
GATE_FPS_STEP = _nodes_remote.GATE_FPS_STEP
GATE_DEFAULT_SAMPLE_RATE = _nodes_remote.GATE_DEFAULT_SAMPLE_RATE
TTMiniMaxH3QualityGate = _nodes_remote.TTMiniMaxH3QualityGate
TTMiniMaxH3StackSwitch = _nodes_remote.TTMiniMaxH3StackSwitch
EXTRACT_FRAME_MODES = _nodes_remote.EXTRACT_FRAME_MODES
VALID_EXTRACT_FRAME_MODES = _nodes_remote.VALID_EXTRACT_FRAME_MODES
EXTRACT_FRAME_INDEX_MIN = _nodes_remote.EXTRACT_FRAME_INDEX_MIN
EXTRACT_FRAME_INDEX_MAX = _nodes_remote.EXTRACT_FRAME_INDEX_MAX
TTMiniMaxH3ExtractFrame = _nodes_remote.TTMiniMaxH3ExtractFrame
TTMiniMaxH3ExtractVideoFrame = _nodes_remote.TTMiniMaxH3ExtractVideoFrame

from . import nodes_upscale as _nodes_upscale

USDU_MIN_SCALE = _nodes_upscale.USDU_MIN_SCALE
USDU_MAX_SCALE = _nodes_upscale.USDU_MAX_SCALE
USDU_DEFAULT_SCALE = _nodes_upscale.USDU_DEFAULT_SCALE
USDU_SCALE_STEP = _nodes_upscale.USDU_SCALE_STEP
USDU_MIN_TILE_SIZE = _nodes_upscale.USDU_MIN_TILE_SIZE
USDU_MAX_TILE_SIZE = _nodes_upscale.USDU_MAX_TILE_SIZE
USDU_DEFAULT_TILE_SIZE = _nodes_upscale.USDU_DEFAULT_TILE_SIZE
USDU_TILE_STEP = _nodes_upscale.USDU_TILE_STEP
USDU_MIN_PADDING = _nodes_upscale.USDU_MIN_PADDING
USDU_MAX_PADDING = _nodes_upscale.USDU_MAX_PADDING
USDU_DEFAULT_PADDING = _nodes_upscale.USDU_DEFAULT_PADDING
USDU_PADDING_STEP = _nodes_upscale.USDU_PADDING_STEP
USDU_MIN_DENOISE = _nodes_upscale.USDU_MIN_DENOISE
USDU_MAX_DENOISE = _nodes_upscale.USDU_MAX_DENOISE
USDU_DEFAULT_DENOISE = _nodes_upscale.USDU_DEFAULT_DENOISE
USDU_DENOISE_STEP = _nodes_upscale.USDU_DENOISE_STEP
USDU_SEAM_DENOISE_RATIO = _nodes_upscale.USDU_SEAM_DENOISE_RATIO
USDU_MAX_OUT_DIM = _nodes_upscale.USDU_MAX_OUT_DIM
USDU_MAX_OUT_AREA = _nodes_upscale.USDU_MAX_OUT_AREA
USDU_MAX_TILE_PIXELS = _nodes_upscale.USDU_MAX_TILE_PIXELS
USDU_MASK_EPS = _nodes_upscale.USDU_MASK_EPS
USDU_COSINE_HALF = _nodes_upscale.USDU_COSINE_HALF
USDU_DEFAULT_SEED = _nodes_upscale.USDU_DEFAULT_SEED
USDU_SEED_MODULUS = _nodes_upscale.USDU_SEED_MODULUS
USDU_SEED_BATCH_STRIDE = _nodes_upscale.USDU_SEED_BATCH_STRIDE
USDU_TIMEOUT_STEP = _nodes_upscale.USDU_TIMEOUT_STEP
USDU_ROUND_DIGITS = _nodes_upscale.USDU_ROUND_DIGITS
USDU_DEFAULT_STEPS = _nodes_upscale.USDU_DEFAULT_STEPS
USDU_MIN_STEPS = _nodes_upscale.USDU_MIN_STEPS
USDU_MAX_STEPS = _nodes_upscale.USDU_MAX_STEPS
_usdu_axis_starts = _nodes_upscale._usdu_axis_starts
plan_usdu_tiles = _nodes_upscale.plan_usdu_tiles
make_feather_mask = _nodes_upscale.make_feather_mask
blend_usdu_tiles = _nodes_upscale.blend_usdu_tiles
_composite_seam_tiles = _nodes_upscale._composite_seam_tiles
_decode_usdu_tile_b64 = _nodes_upscale._decode_usdu_tile_b64
_encode_usdu_tile_png_bytes = _nodes_upscale._encode_usdu_tile_png_bytes
TTMiniMaxH3UltimateUpscale = _nodes_upscale.TTMiniMaxH3UltimateUpscale
USDU_TAG_HEX_CHARS = _nodes_upscale.USDU_TAG_HEX_CHARS
VUSDU_DEFAULT_W = _nodes_upscale.VUSDU_DEFAULT_W
VUSDU_DEFAULT_H = _nodes_upscale.VUSDU_DEFAULT_H
VUSDU_MAX_W = _nodes_upscale.VUSDU_MAX_W
VUSDU_MAX_H = _nodes_upscale.VUSDU_MAX_H
VUSDU_MAX_SIDE = _nodes_upscale.VUSDU_MAX_SIDE
VUSDU_MAX_AREA = _nodes_upscale.VUSDU_MAX_AREA
VUSDU_DEFAULT_TILE_W = _nodes_upscale.VUSDU_DEFAULT_TILE_W
VUSDU_DEFAULT_TILE_H = _nodes_upscale.VUSDU_DEFAULT_TILE_H
VUSDU_DEFAULT_PADDING = _nodes_upscale.VUSDU_DEFAULT_PADDING
VUSDU_DEFAULT_DENOISE = _nodes_upscale.VUSDU_DEFAULT_DENOISE
VUSDU_MIN_DENOISE = _nodes_upscale.VUSDU_MIN_DENOISE
VUSDU_MAX_DENOISE = _nodes_upscale.VUSDU_MAX_DENOISE
VUSDU_DENOISE_STEP = _nodes_upscale.VUSDU_DENOISE_STEP
VUSDU_DEFAULT_STEPS = _nodes_upscale.VUSDU_DEFAULT_STEPS
VUSDU_MIN_STEPS = _nodes_upscale.VUSDU_MIN_STEPS
VUSDU_MAX_STEPS = _nodes_upscale.VUSDU_MAX_STEPS
VUSDU_DEFAULT_CFG = _nodes_upscale.VUSDU_DEFAULT_CFG
VUSDU_MIN_CFG = _nodes_upscale.VUSDU_MIN_CFG
VUSDU_MAX_CFG = _nodes_upscale.VUSDU_MAX_CFG
VUSDU_CFG_STEP = _nodes_upscale.VUSDU_CFG_STEP
VUSDU_DEFAULT_SHIFT = _nodes_upscale.VUSDU_DEFAULT_SHIFT
VUSDU_MIN_SHIFT = _nodes_upscale.VUSDU_MIN_SHIFT
VUSDU_MAX_SHIFT = _nodes_upscale.VUSDU_MAX_SHIFT
VUSDU_SHIFT_STEP = _nodes_upscale.VUSDU_SHIFT_STEP
VUSDU_SEED_MAX = _nodes_upscale.VUSDU_SEED_MAX
VUSDU_MAX_FRAMES = _nodes_upscale.VUSDU_MAX_FRAMES
VUSDU_MAX_PIXELS = _nodes_upscale.VUSDU_MAX_PIXELS
UPSCALE_PRESET_AUTO_SCALE = _nodes_upscale.UPSCALE_PRESET_AUTO_SCALE
UPSCALE_PRESET_TABLE = _nodes_upscale.UPSCALE_PRESET_TABLE
UPSCALE_PRESET_LABELS = _nodes_upscale.UPSCALE_PRESET_LABELS
UPSCALE_DEFAULT_PRESET_LABEL = _nodes_upscale.UPSCALE_DEFAULT_PRESET_LABEL
UPSCALE_PRESET_LABEL_TO_KEY = _nodes_upscale.UPSCALE_PRESET_LABEL_TO_KEY
UPSCALE_PRESET_KEY_TO_FIXED = _nodes_upscale.UPSCALE_PRESET_KEY_TO_FIXED
SEEDVR2_MIN_LUFS = _nodes_upscale.SEEDVR2_MIN_LUFS
SEEDVR2_MAX_LUFS = _nodes_upscale.SEEDVR2_MAX_LUFS
SEEDVR2_LUFS_STEP = _nodes_upscale.SEEDVR2_LUFS_STEP
SEEDVR2_BATCH_DEFAULT_IN = _nodes_upscale.SEEDVR2_BATCH_DEFAULT_IN
SEEDVR2_BATCH_DEFAULT_OUT = _nodes_upscale.SEEDVR2_BATCH_DEFAULT_OUT
SEEDVR2_BATCH_DEFAULT_TIMEOUT_S = _nodes_upscale.SEEDVR2_BATCH_DEFAULT_TIMEOUT_S
SEEDVR2_BATCH_INTERRUPT_POLL_S = _nodes_upscale.SEEDVR2_BATCH_INTERRUPT_POLL_S
SEEDVR2_BATCH_WATCH_JOIN_S = _nodes_upscale.SEEDVR2_BATCH_WATCH_JOIN_S
UPSCALE_LOUDNORM_MAX_LUFS = _nodes_upscale.UPSCALE_LOUDNORM_MAX_LUFS
UPSCALE_QC_ROUND_DIGITS = _nodes_upscale.UPSCALE_QC_ROUND_DIGITS
UPSCALE_QC_MAX_FAILURES = _nodes_upscale.UPSCALE_QC_MAX_FAILURES
BATCH_BACKEND_TABLE = _nodes_upscale.BATCH_BACKEND_TABLE
BATCH_BACKEND_LABELS = _nodes_upscale.BATCH_BACKEND_LABELS
BATCH_DEFAULT_BACKEND_LABEL = _nodes_upscale.BATCH_DEFAULT_BACKEND_LABEL
BATCH_BACKEND_LABEL_TO_KEY = _nodes_upscale.BATCH_BACKEND_LABEL_TO_KEY
SEEDVR2_BATCH_MAX_TIMEOUT_S = _nodes_upscale.SEEDVR2_BATCH_MAX_TIMEOUT_S
LOCAL_H3_3CARD_DIR = _nodes_upscale.LOCAL_H3_3CARD_DIR
VUSDU_DEFAULT_PROMPT = _nodes_upscale.VUSDU_DEFAULT_PROMPT
VUSDU_DEFAULT_NEGATIVE = _nodes_upscale.VUSDU_DEFAULT_NEGATIVE
_has_local_h3_cards = _nodes_upscale._has_local_h3_cards
_resolve_upscale_preset_key = _nodes_upscale._resolve_upscale_preset_key
_resolve_local_upscale_dims = _nodes_upscale._resolve_local_upscale_dims
_format_upscale_ui_badge = _nodes_upscale._format_upscale_ui_badge
_validate_upscale_normalize_lufs = _nodes_upscale._validate_upscale_normalize_lufs
_ensure_local_upscale_tools_path = _nodes_upscale._ensure_local_upscale_tools_path
_decode_comfy_video_components = _nodes_upscale._decode_comfy_video_components
TTMiniMaxH3VideoUltimateUpscale = _nodes_upscale.TTMiniMaxH3VideoUltimateUpscale
SEEDVR2_DEFAULT_W = _nodes_upscale.SEEDVR2_DEFAULT_W
SEEDVR2_DEFAULT_H = _nodes_upscale.SEEDVR2_DEFAULT_H
SEEDVR2_MAX_W = _nodes_upscale.SEEDVR2_MAX_W
SEEDVR2_MAX_H = _nodes_upscale.SEEDVR2_MAX_H
SEEDVR2_MAX_SIDE = _nodes_upscale.SEEDVR2_MAX_SIDE
SEEDVR2_MAX_AREA = _nodes_upscale.SEEDVR2_MAX_AREA
SEEDVR2_DEFAULT_SEED = _nodes_upscale.SEEDVR2_DEFAULT_SEED
SEEDVR2_DEFAULT_TIMEOUT_S = _nodes_upscale.SEEDVR2_DEFAULT_TIMEOUT_S
SEEDVR2_MIN_TIMEOUT_S = _nodes_upscale.SEEDVR2_MIN_TIMEOUT_S
SEEDVR2_MAX_TIMEOUT_S = _nodes_upscale.SEEDVR2_MAX_TIMEOUT_S
SEEDVR2_MAX_GRAIN_SIGMA = _nodes_upscale.SEEDVR2_MAX_GRAIN_SIGMA
SEEDVR2_GRAIN_STEP = _nodes_upscale.SEEDVR2_GRAIN_STEP
SEEDVR2_FUSION_TABLE = _nodes_upscale.SEEDVR2_FUSION_TABLE
SEEDVR2_FUSION_LABELS = _nodes_upscale.SEEDVR2_FUSION_LABELS
SEEDVR2_DEFAULT_FUSION_LABEL = _nodes_upscale.SEEDVR2_DEFAULT_FUSION_LABEL
SEEDVR2_FUSION_LABEL_TO_KEY = _nodes_upscale.SEEDVR2_FUSION_LABEL_TO_KEY
SEEDVR2_BIT_DEPTH_8 = _nodes_upscale.SEEDVR2_BIT_DEPTH_8
SEEDVR2_BIT_DEPTH_10 = _nodes_upscale.SEEDVR2_BIT_DEPTH_10
SEEDVR2_BIT_DEPTH_TABLE = _nodes_upscale.SEEDVR2_BIT_DEPTH_TABLE
SEEDVR2_BIT_DEPTH_LABELS = _nodes_upscale.SEEDVR2_BIT_DEPTH_LABELS
SEEDVR2_DEFAULT_BIT_DEPTH_LABEL = _nodes_upscale.SEEDVR2_DEFAULT_BIT_DEPTH_LABEL
SEEDVR2_BIT_DEPTH_LABEL_TO_VAL = _nodes_upscale.SEEDVR2_BIT_DEPTH_LABEL_TO_VAL
TTMiniMaxH3SeedVR2Upscale = _nodes_upscale.TTMiniMaxH3SeedVR2Upscale
TTMiniMaxH3SeedVR2BatchUpscale = _nodes_upscale.TTMiniMaxH3SeedVR2BatchUpscale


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
