# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Co-resident 4x Blackhole P150 MiniMax-H3-Image Engine & OpenAI-Compatible HTTP Server.

Shares ONE unified MeshDevice(1, 4) with MiniMax H3 Video:
  - DiT       : H3FastStack (50-block TP=4, audio_enabled=False, 6-head PDD) + on-card TP=4 TokenRefiner
  - Encoder   : Shared TP=4 Qwen3-VL-32B (27L exact FP32 ViT + 50L LM, picture_label="Picture %d: ")
  - Image VAE : DP=4 24L 2D ViT Decoder (dim=1024, 16h x 64, rot=0.5) + Shared DP=4 1f VAE Encoder
  - Host I/O  : Host-RAM BLAKE2b ref-latent LRU + Rust h3_fast_media tile stitch & fdeflate PNG

HTTP API (matching upstream MiniMax-H3-Image examples/t2i.py & examples/edit.py):
  - GET  /health
  - POST /v1/images/generations  (JSON -> {"data": [{"b64_json": ...}], "timing": ...})
  - POST /v1/images/edits        (multipart/form-data OR JSON with base64 images, 1..16 refs)
"""

from __future__ import annotations

import base64
import binascii
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from email.parser import BytesParser
from email.policy import default as email_policy_default
import glob
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
import urllib.parse
import uuid

import numpy as np
from PIL import Image, ImageOps, PngImagePlugin, UnidentifiedImageError
import torch

# --- Model & API Constants (Rule 2a) ---
CANVAS_MULTIPLE = 32
VAE_RATIO = 16
VAE_TILE_SIZE = 256
VAE_TILE_OVERLAP_MIN = 64
PATCH_SIZE = (1, 2, 2)
LATENT_CHANNELS = 24
IMAGE_REF_SHORT_EDGE = 1024
IMAGE_REF_VAE_MAX_SHORT_EDGE = 2048
MIN_REF_SHORT_EDGE = 256
MULTIREF_COMPACT_THRESHOLD = 5
MAX_QUALITY_GATE_RETRIES = 3
IMAGE_GATE_MAX_P16 = 2.0
IMAGE_GATE_MAX_P8 = 3.2
DEFAULT_IMAGE_SIZE = 2048
DEFAULT_MIN_GENERATION_AREA = 2048 * 2048
MIN_ALLOWED_AREA = 1024
MAX_GENERATION_AREA = 17_000_000
MAX_REF_IMAGES = 16
MAX_PROMPT_TOKENS = 4096
MAX_PROMPT_CHARS = 65536
MIN_PDD_STEPS = 1
MAX_PDD_STEPS = 12
MIN_DENOISE = 0.01
MAX_DENOISE = 1.0
DENOISE_KNOT_MIN_GAP = 0.05
MIN_BATCH_COUNT = 1
MAX_BATCH_COUNT = 4
DEFAULT_BATCH_COUNT = 1
SEED_MODULUS = 1 << 32
MAX_REF_INPUT_PIXELS = 33_554_432
VISUAL_COND_TIMESTEP = 0.999
IMAGE_ENCODE_SEED = 42
LOGVAR_CLAMP_LO = -30.0
LOGVAR_CLAMP_HI = 20.0
LATENT_STD_HALF = 0.5
MOD_ROWS_PER_TIMESTEP = 3
SEG_TAG_VIDEO = 0
SEG_TAG_TEXT = 1
FRAME_COORD_SCALE = 32.0
ROPE_TWO_PI = 2.0 * math.pi
ROPE_THETA_VAE = 100.0
ROPE_DIM_RATIO_VAE = 0.5
VAE_HEAD_DIM = 64
VAE_NUM_SUFFIX_TOKENS = 5
VAE_ROPE_NDIM = 2
POS_AXES = 3
RGB_CHANNELS = 3
PACKED_TILES_NDIM = 3
DIT_ROPE_CACHE_MAX = 8
UNPATCH_PERMUTE_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)
PIXEL_U8_MAX = 255.0
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_PICTURE_LABEL = "Picture %d: "
PDD_DEFAULT_SIGMAS = (
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
)
DEFAULT_IMAGE_HOST = "0.0.0.0"
DEFAULT_IMAGE_PORT = 8199
DEFAULT_SEED = 1234
MAX_HTTP_BODY_BYTES = 256 * 1024 * 1024
HTTP_MAX_CONCURRENT_DECODES = 4
REF_LATENT_LRU_MAX = 64
REF_PREP_LRU_MAX = 64
QWEN_ENCODE_LRU_MAX = 8
REF_HASH_BYTES = 16
REF_PREP_WORKERS = 4
IMAGE_MULTIREF_MAX_AREA = 1024 * 1024
HTTP_OK = 200
HTTP_ACCEPTED = 202
HTTP_BAD_REQUEST = 400
SAFE_CONTENT_LENGTH_TOKEN_RE = re.compile(r"^[0-9]+$")
HTTP_FORBIDDEN = 403
HTTP_NOT_FOUND = 404
HTTP_CONFLICT = 409
HTTP_GONE = 410
HTTP_PAYLOAD_TOO_LARGE = 413
HTTP_TOO_MANY_REQUESTS = 429
HTTP_INTERNAL_ERROR = 500
ROUND_TIMING_DIGITS = 4
MIN_TILE_DIM = 256
MAX_SIDE_PX = 8192
JOB_ID_HEX_CHARS = 12
SAFE_IMAGE_JOB_ID_RE = re.compile(r"^[0-9a-f]{12}$")
MAX_ACTIVE_IMAGE_JOBS = max(8, int(os.environ.get("H3_MAX_ACTIVE_IMAGE_JOBS", "64")))
MAX_STORED_IMAGE_JOBS = 128
IMAGE_OWNER_TOKEN_HEADER = "X-H3-Owner-Token"
DEFAULT_IMAGE_OWNER_TOKEN_FILE = Path.home() / ".config" / "h3-video-api" / "owner.token"
IMAGE_SCHEDULER_BODY_MAX_BYTES = 16384
IMAGE_OWNER_TOKEN_MAX_BYTES = 256
IMAGE_OWNER_TOKEN_MIN_CHARS = 16
IMAGE_OWNER_FORBIDDEN_MODE = 0o077
IMAGE_JOB_TTL_S = 600.0
IMAGE_JOB_RESULT_TTL_S = 180.0
MAX_STORED_IMAGE_RESULT_BYTES = 256 * 1024 * 1024
CANCEL_DRAIN_MAX_BYTES = 65536
PNG_OVERLAP_WORKERS = 1
MILLICELSIUS_DIV = 1000.0
TEMP_ROUND_DIGITS = 1
WH_LE_BYTES = 2
HTTP_CONN_TIMEOUT_S = 60.0
IMAGE_DISPATCHER_CLOSE_TIMEOUT_S = 5.0
PNG_META_MAX_PROMPT_CHARS = 4096
PNG_META_MAX_VALUE_CHARS = 16384
PNG_META_MAX_CHUNKS = 16
PNG_META_MAX_KEY_LEN = 79
PNG_META_MAX_SIZE_CHARS = 64
PNG_META_MAX_MODEL_CHARS = 128
PNG_META_MODEL_NAME = "MiniMax-H3-Image"
MODEL_CREATED_EPOCH = 1735171200
VALID_OUTPUT_FORMATS = frozenset({"png", "webp", "jpeg"})
VALID_IMAGE_MODELS = frozenset({"h3image", "tt_usdu_stills"})
IMAGE_MODEL_ALIASES = {
    "tt_usdu_stills": "tt_usdu_stills",
    "tt_usdu": "tt_usdu_stills",
}
DEFAULT_IMAGE_MODEL = "h3image"
DEFAULT_OUTPUT_FORMAT = "png"
MIN_OUTPUT_QUALITY = 50
MAX_OUTPUT_QUALITY = 100
DEFAULT_OUTPUT_QUALITY = 95
WEBP_ENCODE_METHOD = 4
JPEG_HIGH_QUALITY_SUBSAMPLING_THRESH = 95
JPEG_SUBSAMPLING_444 = 0
JPEG_SUBSAMPLING_420 = 2
_PNG_KW_BAD_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\xa0]+")
_PNG_KW_MULTI_SPACE_RE = re.compile(r" {2,}")


class ImageJobCancelledError(RuntimeError):
    """Raised when an in-flight MiniMax-H3-Image job is cancelled between steps or batch items."""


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


def _raw_ref_digest(pil_img: Image.Image, raw_bytes: bytes | None = None) -> bytes:
    """Compute a 128-bit BLAKE2b digest for one reference image (preferring raw encoded bytes when available)."""
    if raw_bytes is not None:
        return hashlib.blake2b(raw_bytes, digest_size=REF_HASH_BYTES).digest()
    rgb_src = pil_img if pil_img.mode == "RGB" else pil_img.convert("RGB")
    w_s, h_s = rgb_src.size
    h = hashlib.blake2b(digest_size=REF_HASH_BYTES)
    h.update(w_s.to_bytes(WH_LE_BYTES, "little") + h_s.to_bytes(WH_LE_BYTES, "little"))
    h.update(rgb_src.tobytes())
    return h.digest()

_FAST_MEDIA_MOD = None
_FAST_MEDIA_TRIED = False


def _try_fast_media():
    global _FAST_MEDIA_MOD, _FAST_MEDIA_TRIED
    if not _FAST_MEDIA_TRIED:
        _FAST_MEDIA_TRIED = True
        try:
            import h3_fast_media as _fm  # type: ignore[import-not-found]
            _FAST_MEDIA_MOD = _fm
        except Exception:
            _FAST_MEDIA_MOD = None
    return _FAST_MEDIA_MOD


def size_short_edge(width: int, height: int, low: int, high: int) -> tuple[int, int]:
    """Exact mirror of ComfyUI nodes_minimax_h3._size_short_edge, clamped safely to <= MAX_SIDE_PX and MAX_GENERATION_AREA."""
    w_i, h_i = int(width), int(height)
    short = min(w_i, h_i)
    if short <= 0:
        raise ValueError(f"image dimensions must be positive, got {width}x{height}")
    scale = min(max(short, int(low)), int(high)) / float(short)
    max_side_scale = min(MAX_SIDE_PX / float(w_i), MAX_SIDE_PX / float(h_i))
    max_area_scale = math.sqrt(float(MAX_GENERATION_AREA) / float(w_i * h_i))
    scale = min(scale, max_side_scale, max_area_scale)
    out_w = max(CANVAS_MULTIPLE, min(MAX_SIDE_PX, round(w_i * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE))
    out_h = max(CANVAS_MULTIPLE, min(MAX_SIDE_PX, round(h_i * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE))
    while out_w * out_h > MAX_GENERATION_AREA and (out_w > CANVAS_MULTIPLE or out_h > CANVAS_MULTIPLE):
        if out_w >= out_h and out_w > CANVAS_MULTIPLE:
            out_w -= CANVAS_MULTIPLE
        elif out_h > CANVAS_MULTIPLE:
            out_h -= CANVAS_MULTIPLE
        else:
            break
    return int(out_w), int(out_h)


def size_within_area(width: int, height: int, max_pixels: int = IMAGE_MULTIREF_MAX_AREA) -> tuple[int, int]:
    """Cap reference area to <= max_pixels (/32 snapped, min side >= VAE_TILE_SIZE) without upscaling large images."""
    w_i, h_i = int(width), int(height)
    if w_i <= 0 or h_i <= 0:
        raise ValueError(f"image dimensions must be positive, got {width}x{height}")
    scale = min(1.0, math.sqrt(float(max_pixels) / float(w_i * h_i)))
    out_w = max(VAE_TILE_SIZE, round(w_i * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    out_h = max(VAE_TILE_SIZE, round(h_i * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    return int(out_w), int(out_h)


def resolve_ref_target_wh(
    width: int,
    height: int,
    n_refs: int,
    *,
    ref_max_short_edge: int = 0,
) -> tuple[int, int]:
    """Choose target (W, H) for a reference image: 1..4 refs keep short-edge up to 2048; 5..16 refs cap area to 1 MP unless overridden."""
    validate_ref_count(n_refs)
    ov = int(ref_max_short_edge)
    if ov > 0:
        eff_max = resolve_ref_vae_max_short_edge(n_refs, ov)
        return size_short_edge(width, height, IMAGE_REF_SHORT_EDGE, eff_max)
    if int(n_refs) >= MULTIREF_COMPACT_THRESHOLD:
        return size_within_area(width, height, IMAGE_MULTIREF_MAX_AREA)
    return size_short_edge(width, height, IMAGE_REF_SHORT_EDGE, IMAGE_REF_VAE_MAX_SHORT_EDGE)


def resolve_generation_size(
    size: str | None,
    *,
    fallback_size: tuple[int, int] | None = None,
    min_generation_area: int = DEFAULT_MIN_GENERATION_AREA,
) -> tuple[int, int, int, int]:
    """Parse 'WIDTHxHEIGHT', validate bounds (<=16.8 MP), and apply min_generation_area upscaling.

    Returns (gen_w, gen_h, target_w, target_h).
    """
    if not size:
        tw, th = fallback_size if fallback_size is not None else (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)
    else:
        parts = str(size).lower().strip().split("x")
        if len(parts) != 2:
            raise ValueError(f"size must be WIDTHxHEIGHT, got {size!r}")
        try:
            tw, th = int(parts[0]), int(parts[1])
        except ValueError as exc:
            raise ValueError(f"invalid size {size!r}") from exc
    if tw <= 0 or th <= 0 or tw > MAX_SIDE_PX or th > MAX_SIDE_PX:
        raise ValueError(f"size {tw}x{th} out of valid range [1..{MAX_SIDE_PX}]")
    if tw * th > MAX_GENERATION_AREA:
        raise ValueError(f"size {tw}x{th} ({tw * th} px) exceeds max area {MAX_GENERATION_AREA}")

    min_area = max(MIN_ALLOWED_AREA, min(MAX_GENERATION_AREA, int(min_generation_area)))
    if tw * th < min_area:
        scale = min(
            math.sqrt(min_area / float(tw * th)),
            MAX_SIDE_PX / float(tw),
            MAX_SIDE_PX / float(th),
        )
        gen_w = max(CANVAS_MULTIPLE, min(MAX_SIDE_PX, round(tw * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE))
        gen_h = max(CANVAS_MULTIPLE, min(MAX_SIDE_PX, round(th * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE))
        while gen_w * gen_h > MAX_GENERATION_AREA and (gen_w > CANVAS_MULTIPLE or gen_h > CANVAS_MULTIPLE):
            if gen_w >= gen_h and gen_w > CANVAS_MULTIPLE:
                gen_w -= CANVAS_MULTIPLE
            elif gen_h > CANVAS_MULTIPLE:
                gen_h -= CANVAS_MULTIPLE
            else:
                break
    else:
        gen_w = max(CANVAS_MULTIPLE, min(MAX_SIDE_PX, round(tw / CANVAS_MULTIPLE) * CANVAS_MULTIPLE))
        gen_h = max(CANVAS_MULTIPLE, min(MAX_SIDE_PX, round(th / CANVAS_MULTIPLE) * CANVAS_MULTIPLE))
        if gen_w * gen_h > MAX_GENERATION_AREA:
            gen_w = max(CANVAS_MULTIPLE, min(MAX_SIDE_PX, (tw // CANVAS_MULTIPLE) * CANVAS_MULTIPLE))
            gen_h = max(CANVAS_MULTIPLE, min(MAX_SIDE_PX, (th // CANVAS_MULTIPLE) * CANVAS_MULTIPLE))
    return int(gen_w), int(gen_h), int(tw), int(th)


def validate_ref_count(n_refs: int) -> None:
    if int(n_refs) < 0 or int(n_refs) > MAX_REF_IMAGES:
        raise ValueError(f"MiniMax-H3-Image supports 0..{MAX_REF_IMAGES} reference images, got {n_refs}")


def _passive_pcie_and_nvme_telemetry() -> tuple[dict[str, Any], dict[str, Any]]:
    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    try:
        import h3_weight_cache as wc

        return wc.collect_passive_pcie_telemetry(), wc.summarize_ref_nvme_cache()
    except Exception as exc:
        print(f"[h3-image-http] WARN: passive telemetry helper unavailable ({exc})", flush=True)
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


def _sanitize_png_text_value(raw: str, max_chars: int = PNG_META_MAX_VALUE_CHARS) -> str:
    cleaned = str(raw).replace("\x00", "")[:max_chars]
    return cleaned.encode("latin-1", errors="replace").decode("latin-1")


def _sanitize_png_text_keyword(raw: str) -> str:
    lat = str(raw).encode("latin-1", errors="replace").decode("latin-1")
    lat = _PNG_KW_BAD_CHARS_RE.sub(" ", lat)
    lat = _PNG_KW_MULTI_SPACE_RE.sub(" ", lat).strip()
    out_chars: list[str] = []
    utf8_len = 0
    for ch in lat:
        cb = len(ch.encode("utf-8"))
        if utf8_len + cb > PNG_META_MAX_KEY_LEN:
            break
        out_chars.append(ch)
        utf8_len += cb
    return "".join(out_chars).strip()


def _sanitize_png_text_chunks(text_chunks: list[tuple[str, str]] | None) -> list[tuple[str, str]]:
    if not text_chunks:
        return []
    out: list[tuple[str, str]] = []
    for k, v in list(text_chunks)[:PNG_META_MAX_CHUNKS]:
        ks = _sanitize_png_text_keyword(k)
        if ks:
            out.append((ks, _sanitize_png_text_value(v)))
    return out


def build_png_metadata_chunks(
    *,
    prompt: str,
    seed: int,
    size: str,
    steps: int,
    n_refs: int,
    model: str = PNG_META_MODEL_NAME,
) -> list[tuple[str, str]]:
    """Build PNG tEXt provenance metadata chunks (key/value + compact JSON, strict Latin-1 & length bounds)."""
    prompt_s = _sanitize_png_text_value(prompt, max_chars=PNG_META_MAX_PROMPT_CHARS)
    size_s = _sanitize_png_text_value(size, max_chars=PNG_META_MAX_SIZE_CHARS)
    model_s = _sanitize_png_text_value(model, max_chars=PNG_META_MAX_MODEL_CHARS)
    meta_obj = {
        "model": model_s,
        "prompt": prompt_s,
        "seed": int(seed),
        "size": size_s,
        "steps": int(steps),
        "n_refs": int(n_refs),
    }
    return [
        ("model", model_s),
        ("prompt", prompt_s),
        ("seed", str(int(seed))),
        ("size", size_s),
        ("steps", str(int(steps))),
        ("n_refs", str(int(n_refs))),
        ("minimax_h3", _sanitize_png_text_value(json.dumps(meta_obj, separators=(",", ":")))),
    ]


def _parse_strict_int(raw: Any, default: int, label: str) -> int:
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        return int(default)
    if isinstance(raw, bool):
        raise ValueError(f"Invalid {label}: expected integer, got bool {raw!r}")
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {label}: {raw!r}") from exc


def validate_pdd_steps(steps: int) -> int:
    if isinstance(steps, bool):
        raise ValueError(f"num_inference_steps must be an integer, got bool {steps!r}")
    val = int(steps)
    if val < MIN_PDD_STEPS or val > MAX_PDD_STEPS:
        raise ValueError(f"num_inference_steps must be in [{MIN_PDD_STEPS}..{MAX_PDD_STEPS}], got {val}")
    return val


def resolve_ref_vae_max_short_edge(n_refs: int, override: int = 0) -> int:
    """Adaptive VAE ref short-edge cap: 2048px for 1..4 refs, 1024px for 5..16 refs (override 0 = auto)."""
    validate_ref_count(n_refs)
    ov = int(override)
    if ov == 0:
        return IMAGE_REF_VAE_MAX_SHORT_EDGE if int(n_refs) < MULTIREF_COMPACT_THRESHOLD else IMAGE_REF_SHORT_EDGE
    if ov < MIN_REF_SHORT_EDGE or ov > IMAGE_REF_VAE_MAX_SHORT_EDGE:
        raise ValueError(
            f"ref_max_short_edge must be 0 or in [{MIN_REF_SHORT_EDGE}, {IMAGE_REF_VAE_MAX_SHORT_EDGE}], got {override!r}"
        )
    return ov


def validate_batch_count(n: Any) -> int:
    if isinstance(n, bool):
        raise ValueError(f"n must be an integer in [{MIN_BATCH_COUNT}..{MAX_BATCH_COUNT}], got bool {n!r}")
    try:
        val = int(n)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid n={n!r}; expected integer in [{MIN_BATCH_COUNT}..{MAX_BATCH_COUNT}]") from exc
    if val < MIN_BATCH_COUNT or val > MAX_BATCH_COUNT:
        raise ValueError(f"n must be in [{MIN_BATCH_COUNT}..{MAX_BATCH_COUNT}], got {val}")
    return val


def validate_quality_gate_retries(max_retries: int) -> int:
    val = int(max_retries)
    if val < 0 or val > MAX_QUALITY_GATE_RETRIES:
        raise ValueError(f"max_retries must be in [0, {MAX_QUALITY_GATE_RETRIES}], got {max_retries!r}")
    return val


def validate_output_format(raw: Any) -> str:
    """Validate optional output_format strictly against {'png', 'webp', 'jpeg'} (default 'png')."""
    if raw is None:
        return DEFAULT_OUTPUT_FORMAT
    if isinstance(raw, bool) or not isinstance(raw, str):
        raise ValueError(f"output_format must be one of {sorted(VALID_OUTPUT_FORMATS)}, got {raw!r}")
    clean = raw.strip().lower()
    if not clean:
        return DEFAULT_OUTPUT_FORMAT
    if clean not in VALID_OUTPUT_FORMATS:
        raise ValueError(f"output_format must be one of {sorted(VALID_OUTPUT_FORMATS)}, got {raw!r}")
    return clean


def validate_output_quality(raw: Any) -> int:
    """Validate optional output_quality strictly as a non-bool int in [50..100] (default 95)."""
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        return DEFAULT_OUTPUT_QUALITY
    if isinstance(raw, (bool, float)):
        raise ValueError(
            f"output_quality must be an integer in [{MIN_OUTPUT_QUALITY}..{MAX_OUTPUT_QUALITY}], got {raw!r}"
        )
    try:
        val = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"output_quality must be an integer in [{MIN_OUTPUT_QUALITY}..{MAX_OUTPUT_QUALITY}], got {raw!r}"
        ) from exc
    if val < MIN_OUTPUT_QUALITY or val > MAX_OUTPUT_QUALITY:
        raise ValueError(
            f"output_quality must be in [{MIN_OUTPUT_QUALITY}..{MAX_OUTPUT_QUALITY}], got {val}"
        )
    return val


EXIF_IMAGE_DESCRIPTION_TAG = 0x010E
HTTP_SERVICE_UNAVAILABLE = 503
UINT16_MAX_F32 = 65535.0
WHITE_BG_RGBA = (255, 255, 255, 255)


class ImageStoreClosedError(RuntimeError):
    """Raised when submitting to an _AsyncImageJobStore that is shutting down."""


def _normalize_pil_to_rgb(img: Image.Image) -> Image.Image:
    """Normalize any PIL mode (incl. I;16, I, F HDR, RGBA/LA/PA/transparency) to crisp 8-bit RGB."""
    mode = img.mode
    if mode == "RGB" and "transparency" not in img.info:
        return img
    if mode in ("I;16", "I;16L", "I;16B", "I;16N"):
        arr16 = np.asarray(img, dtype=np.float32)
        u8 = np.clip(np.rint(arr16 * (PIXEL_U8_MAX / UINT16_MAX_F32)), 0.0, PIXEL_U8_MAX).astype(np.uint8)
        return Image.fromarray(np.stack((u8, u8, u8), axis=-1), mode="RGB")
    if mode == "I":
        arr_i = np.asarray(img, dtype=np.float32)
        hi = float(np.max(arr_i)) if arr_i.size else 0.0
        lo = float(np.min(arr_i)) if arr_i.size else 0.0
        if lo >= 0.0 and hi <= UINT16_MAX_F32 and hi > PIXEL_U8_MAX:
            u8 = np.clip(np.rint(arr_i * (PIXEL_U8_MAX / UINT16_MAX_F32)), 0.0, PIXEL_U8_MAX).astype(np.uint8)
        elif hi > lo and (hi > PIXEL_U8_MAX or lo < 0.0):
            u8 = np.clip(np.rint((arr_i - lo) * (PIXEL_U8_MAX / (hi - lo))), 0.0, PIXEL_U8_MAX).astype(np.uint8)
        else:
            u8 = np.clip(np.rint(arr_i), 0.0, PIXEL_U8_MAX).astype(np.uint8)
        return Image.fromarray(np.stack((u8, u8, u8), axis=-1), mode="RGB")
    if mode == "F":
        arr_f = np.asarray(img, dtype=np.float32)
        arr_f = np.nan_to_num(arr_f, nan=0.0, posinf=1.0, neginf=0.0)
        hi = float(np.max(arr_f)) if arr_f.size else 0.0
        lo = float(np.min(arr_f)) if arr_f.size else 0.0
        if lo >= 0.0 and hi <= 1.0:
            u8 = np.clip(np.rint(arr_f * PIXEL_U8_MAX), 0.0, PIXEL_U8_MAX).astype(np.uint8)
        else:
            u8 = np.clip(np.rint(arr_f), 0.0, PIXEL_U8_MAX).astype(np.uint8)
        return Image.fromarray(np.stack((u8, u8, u8), axis=-1), mode="RGB")
    if mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, WHITE_BG_RGBA)
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return img.convert("RGB")


def _image_gate_rank(rep: Any) -> tuple[int, float]:
    """Rank failed image-gate candidates: penalize non-finite/blank collapse first, then worst normalized p16/p8."""
    fails = list(getattr(rep, "failures", ()) or ())
    catastrophic = 1 if any(
        str(f).startswith(("non_finite", "flat_frame_collapse", "empty_")) for f in fails
    ) else 0
    p16_r = float(getattr(rep, "max_p16", 0.0)) / IMAGE_GATE_MAX_P16
    p8_r = float(getattr(rep, "max_p8", 0.0)) / IMAGE_GATE_MAX_P8
    worst_r = max(p16_r, p8_r)
    if not math.isfinite(worst_r):
        catastrophic = 1
        worst_r = float("inf")
    return (catastrophic, worst_r)


def run_image_with_quality_gate(
    render_fn: Any,
    *,
    initial_seed: int,
    max_retries: int = MAX_QUALITY_GATE_RETRIES,
) -> tuple[bytes, dict[str, Any]]:
    """Run MiniMax-H3-Image render with per-frame dot/artifact gate + deterministic seed retries."""
    import h3_frame_gate as fg

    retries = validate_quality_gate_retries(max_retries)
    img_thresholds = fg.GateThresholds(max_p16=IMAGE_GATE_MAX_P16, max_p8=IMAGE_GATE_MAX_P8)
    attempts: list[dict[str, Any]] = []
    best_png = b""
    best_timing: dict[str, Any] = {}
    best_att: dict[str, Any] | None = None
    best_rank: tuple[int, float] = (2, float("inf"))
    for idx in range(retries + 1):
        seed_i = fg.derive_retry_seed(int(initial_seed), idx)
        png_bytes, rgb_u8, timing = render_fn(seed_i)
        rep = fg.evaluate_frames(rgb_u8[None, ...], thresholds=img_thresholds)
        p16_f = float(rep.max_p16)
        rank = _image_gate_rank(rep)
        att = {
            "attempt": idx + 1,
            "seed": seed_i,
            "passed": bool(rep.passed),
            "max_p16": round(p16_f, ROUND_TIMING_DIGITS),
            "max_p8": round(float(rep.max_p8), ROUND_TIMING_DIGITS),
            "failures": list(rep.failures),
        }
        attempts.append(att)
        if rank < best_rank or not best_png:
            best_rank = rank
            best_png, best_timing, best_att = png_bytes, timing, att
        if rep.passed:
            timing["quality_gate"] = {
                "enabled": True,
                "passed": True,
                "attempts": len(attempts),
                "chosen_seed": seed_i,
                "effective_seed": seed_i,
                "max_p16": att["max_p16"],
                "max_p8": att["max_p8"],
                "failures": [],
                "history": attempts,
            }
            return png_bytes, timing

    rep_att = best_att if best_att is not None else (attempts[-1] if attempts else None)
    best_timing["quality_gate"] = {
        "enabled": True,
        "passed": False,
        "attempts": len(attempts),
        "chosen_seed": None,
        "effective_seed": int(rep_att["seed"]) if rep_att is not None else int(initial_seed),
        "max_p16": rep_att["max_p16"] if rep_att is not None else 0.0,
        "max_p8": rep_att["max_p8"] if rep_att is not None else 0.0,
        "failures": list(rep_att["failures"]) if rep_att is not None else ["unknown"],
        "history": attempts,
    }
    return best_png, best_timing


def pdd_euler_step(
    x: torch.Tensor,
    model_output: torch.Tensor,
    sigma: float,
    sigma_next: float,
) -> torch.Tensor:
    """Exact CONST flow-matching Euler step matching ComfyUI ModelSamplingDiscreteFlow + CONST.

    In ComfyUI CONST: denoised = x - sigma * model_output -> d = (x - denoised)/sigma = model_output,
    so x_next = x + (sigma_next - sigma) * model_output.
    """
    return x + (float(sigma_next) - float(sigma)) * model_output


def validate_denoise(denoise: Any) -> float:
    """Validate Rectified-Flow denoise strength in [MIN_DENOISE, MAX_DENOISE] (rejects bool/NaN/Inf/<=0)."""
    if denoise is None:
        return MAX_DENOISE
    if isinstance(denoise, bool):
        raise ValueError(f"denoise must be a float in [{MIN_DENOISE}, {MAX_DENOISE}], got {denoise!r}")
    try:
        d = float(denoise)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"denoise must be a float in [{MIN_DENOISE}, {MAX_DENOISE}], got {denoise!r}") from exc
    if not math.isfinite(d) or d < MIN_DENOISE or d > MAX_DENOISE:
        raise ValueError(f"denoise must be finite in [{MIN_DENOISE}, {MAX_DENOISE}], got {denoise!r}")
    return d


def build_denoise_sigmas(full_sigmas: tuple[float, ...] | list[float], denoise: Any) -> tuple[float, ...]:
    """Slice a decreasing PDD sigma schedule for partial Rectified-Flow denoising (compatible with resolve_pdd_head_interval)."""
    d = validate_denoise(denoise)
    base = tuple(float(s) for s in full_sigmas)
    if len(base) < 2:
        raise ValueError(f"full_sigmas must have at least 2 knots, got {full_sigmas!r}")
    if d >= MAX_DENOISE:
        return base
    tail = [s for s in base if s < d - DENOISE_KNOT_MIN_GAP]
    if not tail or tail[-1] != 0.0:
        tail.append(0.0)
    return (d, *tail)


def split_vae_tiles(
    input_len: int,
    tile_size: int = VAE_TILE_SIZE,
    tile_overlap_min: int = VAE_TILE_OVERLAP_MIN,
    vae_ratio: int = VAE_RATIO,
) -> tuple[list[int], list[int], list[int]]:
    """Exact mirror of ComfyUI MiniMaxH3VideoVAE.split_tiles."""
    if tile_size >= input_len:
        return [0], [input_len], []
    n_tiles = math.ceil(input_len / tile_size)
    while True:
        overlaps = [tile_overlap_min] * (n_tiles - 1)
        remaining = tile_size * n_tiles - sum(overlaps) - input_len
        if remaining < 0:
            n_tiles += 1
        else:
            break
    remaining_units = remaining // vae_ratio
    for i in range(remaining_units):
        overlaps[i % (n_tiles - 1)] += vae_ratio
    starts = [0]
    for i in range(n_tiles - 1):
        starts.append(starts[-1] + tile_size - overlaps[i])
    return starts, [tile_size] * n_tiles, overlaps


def patchify_image(latent: torch.Tensor) -> torch.Tensor:
    """[1, 24, 1, H, W] -> [(H/2)*(W/2), 96] exact mirror of ComfyUI patchify_video."""
    b, c, t_full, h_full, w_full = latent.shape
    pt, ph, pw = PATCH_SIZE
    t, h, w = t_full // pt, h_full // ph, w_full // pw
    x = latent.reshape(b, c, t, pt, h, ph, w, pw)
    x = torch.einsum("nctrhpwq->nthwcrpq", x)
    return x.reshape(b * t * h * w, c * pt * ph * pw)


def unpatchify_image(rows: torch.Tensor, lat_h: int, lat_w: int) -> torch.Tensor:
    """[(H/2)*(W/2), 96] -> [1, 24, 1, H, W] exact mirror of ComfyUI unpatchify_video."""
    pt, ph, pw = PATCH_SIZE
    h, w = lat_h // ph, lat_w // pw
    x = rows.reshape(1, 1, h, w, LATENT_CHANNELS, pt, ph, pw)
    x = torch.einsum("nthwcrpq->nctrhpwq", x)
    return x.reshape(1, LATENT_CHANNELS, pt, lat_h, lat_w)


def _axis_from_sqrt_area(dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
    ratio = dim / sqrt_area
    n = dim // patch
    return (torch.arange(n, dtype=torch.float64) * (ratio / n) + (1.0 - ratio) / 2.0) * FRAME_COORD_SCALE


def _frame_grid(h: int, w: int) -> torch.Tensor:
    area = math.sqrt(h * w)
    hh, ww = torch.meshgrid(_axis_from_sqrt_area(h, 2, area), _axis_from_sqrt_area(w, 2, area), indexing="ij")
    return torch.stack([hh.reshape(-1), ww.reshape(-1)], dim=-1)


def build_image_packed_layout(
    text_len: int,
    lat_h: int,
    lat_w: int,
    ref_shapes: list[tuple[int, int]] | None = None,
) -> tuple[list[tuple[int, int, str]], torch.Tensor, list[dict[str, Any]]]:
    """Exact mirror of ComfyUI PackedLayout for MiniMaxH3ImageModel ([text | ref_img* | video])."""
    segments: list[tuple[int, int, str]] = [(0, text_len, "text")]
    ref_meta: list[dict[str, Any]] = [{"start": 0, "end": text_len, "role": "text"}]
    g_txt = torch.zeros(text_len, POS_AXES, dtype=torch.float64)
    g_txt[:, 0] = torch.arange(text_len, dtype=torch.float64)
    pos_list: list[torch.Tensor] = [g_txt]
    row = text_len
    cursor = float(text_len)

    for rh, rw in ref_shapes or ():
        r_frame = _frame_grid(rh, rw)
        n = int(r_frame.shape[0])
        g = torch.empty(n, POS_AXES, dtype=torch.float64)
        g[:, 0] = cursor
        g[:, 1:] = r_frame
        segments.append((row, row + n, "ref_img"))
        ref_meta.append({"start": row, "end": row + n, "role": "ref_image", "latent_t": 1})
        pos_list.append(g)
        row += n
        cursor += 1.0

    t_frame = _frame_grid(lat_h, lat_w)
    n_t = int(t_frame.shape[0])
    g_t = torch.empty(n_t, POS_AXES, dtype=torch.float64)
    g_t[:, 0] = cursor
    g_t[:, 1:] = t_frame
    segments.append((row, row + n_t, "video"))
    ref_meta.append({"start": row, "end": row + n_t, "role": "video"})
    pos_list.append(g_t)
    return segments, torch.cat(pos_list, dim=0), ref_meta


def build_dit_rope_table(position_ids: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Exact mirror of ComfyUI MiniMaxH3Model.rope_freqs + rope_rotation_table -> [1, S, 1, 48, 2, 2]."""
    pos = position_ids.to(torch.float32)
    per_axis = pos.unsqueeze(-1) * inv_freq.float().view(1, 1, -1)
    t_f, h_f, w_f = per_axis.unbind(dim=1)
    half = torch.cat((t_f, h_f, w_f), dim=-1)  # [S, 48]
    c = torch.cos(half)
    s = torch.sin(half)
    return torch.stack([c, -s, s, c], dim=-1).reshape(1, int(pos.shape[0]), 1, int(half.shape[-1]), 2, 2)


def build_image_vae_2d_rope(lat_h: int, lat_w: int) -> torch.Tensor:
    """Exact mirror of ComfyUI MiniMaxH3ImageVAE.decoder.pos_embed -> [1, H*W + 5, 1, 16, 2, 2]."""
    coords_list = []
    for dim_size in (lat_h, lat_w):
        coords = (torch.arange(0.5, dim_size, dtype=torch.float32) / float(dim_size)) * 2.0 - 1.0
        coords_list.append(coords)
    grid = torch.stack(torch.meshgrid(*coords_list, indexing="ij"), dim=-1).flatten(0, 1).unsqueeze(0)
    suffix = torch.zeros((1, VAE_NUM_SUFFIX_TOKENS, VAE_ROPE_NDIM), dtype=torch.float32)
    ids = torch.cat([grid, suffix], dim=1)  # [1, S, 2]
    dim_rot = int(VAE_HEAD_DIM * ROPE_DIM_RATIO_VAE)
    inv_freq = 1.0 / (ROPE_THETA_VAE ** torch.arange(0, 1, 2 * VAE_ROPE_NDIM / dim_rot, dtype=torch.float32))
    angles = (ROPE_TWO_PI * ids[:, :, :, None] * inv_freq[None, None, None, :]).flatten(2, POS_AXES)  # [1, S, 16]
    c, s = torch.cos(angles), torch.sin(angles)
    return torch.stack([c, -s, s, c], dim=-1).reshape(1, int(ids.shape[1]), 1, int(angles.shape[-1]), 2, 2)


def build_mod_segments(
    segments: list[tuple[int, int, str]],
    t_row: dict[float, int],
    seg_t: dict[str, float],
    text_tags: torch.Tensor | None,
) -> list[tuple[int, int, int]]:
    """Exact mirror of ComfyUI MiniMaxH3ImageModel._forward mod_segments construction."""
    out: list[tuple[int, int, int]] = []
    for a, b, kind in segments:
        row_base = t_row[seg_t[kind]] * MOD_ROWS_PER_TIMESTEP
        if kind == "text" and text_tags is not None:
            tags = text_tags.view(-1).tolist()
            n_tok = b - a
            run_start = 0
            for i in range(1, n_tok + 1):
                if i == n_tok or tags[i] != tags[run_start]:
                    out.append((a + run_start, a + i, row_base + int(tags[run_start])))
                    run_start = i
        else:
            tag = SEG_TAG_TEXT if kind == "text" else SEG_TAG_VIDEO
            out.append((a, b, row_base + tag))
    return out


def interpolate_adaln_t(adaln_t_table: torch.Tensor, unique_t: list[float]) -> torch.Tensor:
    """Exact mirror of ComfyUI MiniMaxH3Model._time_embedding (use_adaln_curves=True)."""
    t_vals = torch.tensor(unique_t, dtype=torch.float32)
    n_grid = int(adaln_t_table.shape[0])
    pos = t_vals.clamp(0.0, 1.0) * (n_grid - 1)
    i0 = pos.floor().long().clamp(max=n_grid - 2)
    return torch.lerp(adaln_t_table[i0], adaln_t_table[i0 + 1], (pos - i0).unsqueeze(1))


def encode_png_fast(
    rgb_u8: np.ndarray,
    *,
    fast: bool = True,
    text_chunks: list[tuple[str, str]] | None = None,
) -> bytes:
    """Encode HxWx3 uint8 RGB via Rust h3_fast_media fdeflate (15x faster) with optional lossless PNG tEXt chunks."""
    arr = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    h, w, _c = arr.shape
    sanitized = _sanitize_png_text_chunks(text_chunks) or None
    fm = _try_fast_media()
    if fm is not None and callable(getattr(fm, "encode_png_rgb_ptr", None)):
        if sanitized is None:
            return bytes(fm.encode_png_rgb_ptr(int(arr.ctypes.data), int(arr.nbytes), int(w), int(h), bool(fast)))
        try:
            return bytes(
                fm.encode_png_rgb_ptr(int(arr.ctypes.data), int(arr.nbytes), int(w), int(h), bool(fast), sanitized)
            )
        except TypeError:
            pass
    buf = io.BytesIO()
    pnginfo = None
    if sanitized:
        pnginfo = PngImagePlugin.PngInfo()
        for ks, vs in sanitized:
            pnginfo.add_text(ks, vs)
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG", compress_level=1 if fast else 6, pnginfo=pnginfo)
    return buf.getvalue()


def encode_image_output(
    rgb_u8: np.ndarray,
    *,
    output_format: str = DEFAULT_OUTPUT_FORMAT,
    output_quality: int = DEFAULT_OUTPUT_QUALITY,
    fast_png: bool = True,
    text_chunks: list[tuple[str, str]] | None = None,
) -> bytes:
    """Encode HxWx3 uint8 RGB in lossless png (default, Rust fdeflate + tEXt), webp, or jpeg."""
    fmt = validate_output_format(output_format)
    qual = validate_output_quality(output_quality)
    if fmt == "png":
        return encode_png_fast(rgb_u8, fast=fast_png, text_chunks=text_chunks)
    arr = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    buf = io.BytesIO()
    exif_bytes: bytes | None = None
    if text_chunks:
        sanitized = _sanitize_png_text_chunks(text_chunks)
        if sanitized:
            exif = Image.Exif()
            exif[EXIF_IMAGE_DESCRIPTION_TAG] = json.dumps(dict(sanitized), separators=(",", ":"))
            exif_bytes = exif.tobytes()
    save_kw: dict[str, Any] = {}
    if exif_bytes is not None:
        save_kw["exif"] = exif_bytes
    if fmt == "webp":
        Image.fromarray(arr, mode="RGB").save(buf, format="WEBP", quality=qual, method=WEBP_ENCODE_METHOD, **save_kw)
    else:
        subsampling = JPEG_SUBSAMPLING_444 if qual >= JPEG_HIGH_QUALITY_SUBSAMPLING_THRESH else JPEG_SUBSAMPLING_420
        Image.fromarray(arr, mode="RGB").save(
            buf, format="JPEG", quality=qual, optimize=True, subsampling=subsampling, **save_kw
        )
    return buf.getvalue()


def _pil_resize_rgb(img: Image.Image, target_wh: tuple[int, int]) -> Image.Image:
    rgb = _normalize_pil_to_rgb(img)
    if rgb.size == target_wh:
        return rgb
    return rgb.resize(target_wh, Image.LANCZOS)


def _blend_axis(a: torch.Tensor, b: torch.Tensor, overlap: int, dim: int) -> torch.Tensor:
    ov = min(int(a.shape[dim]), int(b.shape[dim]), int(overlap))
    pos = torch.arange(ov, dtype=b.dtype)
    wa = 1.0 - pos / float(ov)
    wb = pos / float(ov)
    shape = [1] * a.ndim
    shape[dim] = ov
    wa = wa.view(shape)
    wb = wb.view(shape)
    sa = [slice(None)] * a.ndim
    sa[dim] = slice(-ov, None)
    sb = [slice(None)] * b.ndim
    sb[dim] = slice(0, ov)
    blended = a[tuple(sa)] * wa + b[tuple(sb)] * wb
    if ov < b.shape[dim]:
        srest = [slice(None)] * b.ndim
        srest[dim] = slice(ov, None)
        return torch.cat([blended, b[tuple(srest)]], dim=dim)
    return blended


def _stitch_grid_2d_separable(
    rows: list[list[torch.Tensor]],
    y_overlap: list[int],
    x_overlap: list[int],
) -> torch.Tensor:
    """Separable 2D bilinear tile stitch: horizontal blend per row strip first, then vertical blend across strips."""
    n_rows = len(rows)
    n_cols = len(rows[0]) if n_rows else 0
    row_strips: list[torch.Tensor] = []
    for row in rows:
        res_row: list[torch.Tensor] = []
        for j, tile in enumerate(row):
            if j > 0 and x_overlap[j - 1] > 0:
                tile = _blend_axis(row[j - 1], tile, x_overlap[j - 1], dim=-1)
            if j < n_cols - 1 and x_overlap[j] > 0:
                tile = tile[..., :, : -x_overlap[j]]
            res_row.append(tile)
        row_strips.append(torch.cat(res_row, dim=-1))
    res_rows: list[torch.Tensor] = []
    for i, strip in enumerate(row_strips):
        out_s = (
            _blend_axis(row_strips[i - 1], strip, y_overlap[i - 1], dim=-2)
            if (i > 0 and y_overlap[i - 1] > 0)
            else strip
        )
        if i < n_rows - 1 and y_overlap[i] > 0:
            out_s = out_s[..., : -y_overlap[i], :]
        res_rows.append(out_s)
    return torch.cat(res_rows, dim=-2)


def stitch_image_vae_tiles(
    outs_packed: torch.Tensor,
    y_idx: list[int],
    y_overlap: list[int],
    x_idx: list[int],
    x_overlap: list[int],
    height: int,
    width: int,
    tile_lat_hw: int = VAE_TILE_SIZE // VAE_RATIO,
    tile_lat_w: int | None = None,
) -> torch.Tensor:
    """Unpatchify + exact overlap-blend decoded Image VAE tiles -> [3, height, width] FP32 raw pixels."""
    tile_lh = int(tile_lat_hw)
    tile_lw = int(tile_lat_hw if tile_lat_w is None else tile_lat_w)
    n_rows, n_cols = len(y_idx), len(x_idx)
    n_tiles = n_rows * n_cols
    canvas = torch.empty((1, RGB_CHANNELS, 1, height, width), dtype=torch.float32)
    fm = _try_fast_media()
    if (
        fm is not None
        and callable(getattr(fm, "unpatchify_and_stitch_ptr", None))
        and outs_packed.ndim == PACKED_TILES_NDIM
        and int(outs_packed.shape[0]) == n_tiles
        and outs_packed.dtype in (torch.bfloat16, torch.float32)
    ):
        outs_c = outs_packed if outs_packed.is_contiguous() else outs_packed.contiguous()
        fm.unpatchify_and_stitch_ptr(
            int(outs_c.data_ptr()),
            int(outs_c.numel() * outs_c.element_size()),
            int(canvas.data_ptr()),
            int(canvas.numel()),
            outs_c.dtype == torch.bfloat16,
            n_tiles,
            int(outs_c.shape[1]),
            1,
            tile_lh,
            tile_lw,
            RGB_CHANNELS,
            1,
            VAE_RATIO,
            VAE_RATIO,
            [int(v) for v in y_idx],
            [int(v) for v in y_overlap],
            [int(v) for v in x_idx],
            [int(v) for v in x_overlap],
            int(height),
            int(width),
        )
        return canvas[0, :, 0]

    # Exact separable 2D bilinear PyTorch fallback matching Rust unpatchify_and_stitch_impl
    rows = []
    for i in range(n_rows):
        row = []
        for j in range(n_cols):
            raw_t = outs_packed[i * n_cols + j, : tile_lh * tile_lw].float()
            tile = (
                raw_t.view(1, 1, tile_lh, tile_lw, RGB_CHANNELS, 1, VAE_RATIO, VAE_RATIO)
                .permute(*UNPATCH_PERMUTE_ORDER)
                .reshape(1, RGB_CHANNELS, 1, tile_lh * VAE_RATIO, tile_lw * VAE_RATIO)
            )
            row.append(tile)
        rows.append(row)
    return _stitch_grid_2d_separable(rows, y_overlap, x_overlap)[0, :, 0]


class MiniMaxH3ImageEngine:
    """Co-resident 4x P150 MiniMax-H3-Image pipeline sharing Qwen3-VL, VAE Encoder, and MeshDevice."""

    def __init__(
        self,
        dit_stack,
        image_vae_dec,
        vae_enc,
        qwen_enc,
        *,
        on_before_dit=None,
    ) -> None:
        self.dit = dit_stack
        self.vae_dec = image_vae_dec
        self.vae_enc = vae_enc
        self.qwen = qwen_enc
        self._on_before_dit = on_before_dit
        self.pdd_sigmas: list[float] = list(dit_stack.pdd_sigmas or PDD_DEFAULT_SIGMAS)
        self.adaln_t_table: torch.Tensor = dit_stack.adaln_t_table
        self.rope_inv_freq: torch.Tensor = dit_stack.rope_inv_freq
        self.latents_mean = image_vae_dec.latents_mean.view(1, LATENT_CHANNELS, 1, 1, 1).float()
        self.latents_std = image_vae_dec.latents_std.view(1, LATENT_CHANNELS, 1, 1, 1).float()
        self.pixel_mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(RGB_CHANNELS, 1, 1)
        self.pixel_std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(RGB_CHANNELS, 1, 1)
        self._ref_latent_lru: OrderedDict[tuple[bytes, int, int], torch.Tensor] = OrderedDict()
        self._ref_prep_lru: OrderedDict[tuple[bytes, tuple[int, int], tuple[int, int]], dict[str, Any]] = OrderedDict()
        self._qwen_encode_lru: OrderedDict[bytes, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
        self._vae_rope_cache: dict[tuple[int, int], torch.Tensor] = {}
        self._dit_rope_cache: OrderedDict[tuple, tuple[torch.Tensor, str]] = OrderedDict()
        self._ref_nvme_cache = self._init_ref_nvme_cache()
        self._vae_ckpt_basename = os.path.basename(
            str(getattr(vae_enc, "ckpt", "") or getattr(image_vae_dec, "ckpt", "") or "unknown")
        )
        self._stats = {
            "requests": 0,
            "last_s": 0.0,
            "ref_cache_hits": 0,
            "ref_cache_misses": 0,
            "ref_nvme_hits": 0,
            "ref_nvme_writes": 0,
        }
        self._last_ref_cache_stats = {"hits": 0, "misses": 0}
        self._last_ref_nvme_hits = 0

    @staticmethod
    def _init_ref_nvme_cache():
        tools_dir = str(Path(__file__).resolve().parent)
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        try:
            import h3_weight_cache as wc
        except Exception:
            return None
        if not wc.ref_nvme_cache_enabled():
            return None
        return wc.NvmeTensorDiskCache(
            wc.get_ref_nvme_cache_root(),
            namespace="img_ref",
            max_total_bytes=wc.get_ref_nvme_max_bytes("img_ref"),
        )

    def _img_ref_nvme_key(self, raw_digest: bytes, target_w: int, target_h: int) -> str:
        vae_base = getattr(self, "_vae_ckpt_basename", "unknown")
        h = hashlib.blake2b(digest_size=REF_HASH_BYTES)
        h.update(f"img_ref_v1|{vae_base}|{int(target_w)}|{int(target_h)}|".encode("utf-8"))
        h.update(raw_digest)
        return h.hexdigest()

    def _get_vae_rope(self, lat_h: int, lat_w: int) -> torch.Tensor:
        key = (int(lat_h), int(lat_w))
        rp = self._vae_rope_cache.get(key)
        if rp is None:
            rp = build_image_vae_2d_rope(lat_h, lat_w)
            self._vae_rope_cache[key] = rp
        return rp

    def _prepare_ref_images(
        self,
        pil_images: list[Image.Image],
        *,
        ref_max_short_edge: int = 0,
        raw_ref_bytes: list[bytes | None] | None = None,
    ) -> list[dict[str, Any]]:
        """Single-pass parallel ref prep with per-ref (blake2b_raw_bytes, target_w, target_h) LRU keying."""
        n_refs = len(pil_images)
        if not n_refs:
            return []
        validate_ref_count(n_refs)
        ov = int(ref_max_short_edge)
        compact_area = (ov == 0) and (n_refs >= MULTIREF_COMPACT_THRESHOLD)
        prep_lru = getattr(self, "_ref_prep_lru", None)
        if prep_lru is None:
            prep_lru = OrderedDict()
            self._ref_prep_lru = prep_lru
        raw_list = list(raw_ref_bytes) if raw_ref_bytes is not None and len(raw_ref_bytes) == n_refs else [None] * n_refs

        def _prep_one(item: tuple[int, Image.Image, bytes | None]) -> tuple[tuple[bytes, tuple[int, int], tuple[int, int]], dict[str, Any], bool]:
            idx_i, img_i, raw_b = item
            w_s, h_s = img_i.size
            vae_wh = resolve_ref_target_wh(w_s, h_s, n_refs, ref_max_short_edge=ov)
            vis_wh = vae_wh if compact_area else size_short_edge(w_s, h_s, IMAGE_REF_SHORT_EDGE, IMAGE_REF_SHORT_EDGE)
            raw_digest = _raw_ref_digest(img_i, raw_b)
            vae_key = (raw_digest, int(vae_wh[0]), int(vae_wh[1]))
            cache_k = (raw_digest, vis_wh, vae_wh)
            hit = prep_lru.get(cache_k)
            if hit is not None:
                return cache_k, {"idx": idx_i, "pil_img": img_i, **hit}, True
            rgb_src = _normalize_pil_to_rgb(img_i)
            vis_arr = np.asarray(_pil_resize_rgb(rgb_src, vis_wh), dtype=np.uint8)
            vis_key = (
                hashlib.blake2b(vis_arr.tobytes(), digest_size=REF_HASH_BYTES).digest()
                + vis_wh[0].to_bytes(WH_LE_BYTES, "little")
                + vis_wh[1].to_bytes(WH_LE_BYTES, "little")
            )
            meta_payload = {
                "vis_wh": vis_wh,
                "vae_wh": vae_wh,
                "vis_key": vis_key,
                "vae_key": vae_key,
            }
            return cache_k, {"idx": idx_i, "pil_img": img_i, "vis_arr": vis_arr, **meta_payload}, False

        work_items = [(i, pil_images[i], raw_list[i]) for i in range(n_refs)]
        if n_refs > 1:
            with ThreadPoolExecutor(max_workers=min(REF_PREP_WORKERS, n_refs)) as pool:
                raw_results = list(pool.map(_prep_one, work_items))
        else:
            raw_results = [_prep_one(work_items[0])]

        out: list[dict[str, Any]] = []
        for cache_k, entry, was_hit in raw_results:
            if was_hit and cache_k in prep_lru:
                prep_lru.move_to_end(cache_k)
            else:
                prep_lru[cache_k] = {
                    "vis_wh": entry["vis_wh"],
                    "vae_wh": entry["vae_wh"],
                    "vis_key": entry["vis_key"],
                    "vae_key": entry["vae_key"],
                }
                while len(prep_lru) > REF_PREP_LRU_MAX:
                    prep_lru.popitem(last=False)
            out.append(entry)
        return out

    def encode_ref_images_batched(
        self,
        pil_images: list[Image.Image],
        *,
        ref_max_short_edge: int = 0,
        raw_ref_bytes: list[bytes | None] | None = None,
        _prepped: list[dict[str, Any]] | None = None,
    ) -> list[torch.Tensor]:
        """Encode 1..16 reference images via shared DP=4 H3FastVAEEncoder with per-ref (blake2b_raw_bytes, target_w, target_h) LRU."""
        if not pil_images:
            self._last_ref_cache_stats = {"hits": 0, "misses": 0}
            return []
        validate_ref_count(len(pil_images))
        results: list[torch.Tensor | None] = [None] * len(pil_images)
        miss_specs: list[dict[str, Any]] = []
        all_tiles: list[torch.Tensor] = []

        mean_5d = self.pixel_mean.view(1, RGB_CHANNELS, 1, 1, 1)
        std_5d = self.pixel_std.view(1, RGB_CHANNELS, 1, 1, 1)

        prepped = (
            _prepped
            if _prepped is not None
            else self._prepare_ref_images(
                pil_images, ref_max_short_edge=ref_max_short_edge, raw_ref_bytes=raw_ref_bytes
            )
        )

        hits = 0
        nvme_hits = 0
        misses = 0
        nvme_cache = getattr(self, "_ref_nvme_cache", None)
        pending_by_key: dict[tuple[bytes, int, int], dict[str, Any]] = {}
        for entry in prepped:
            idx = entry["idx"]
            h_key = entry["vae_key"]
            cached = self._ref_latent_lru.get(h_key)
            if cached is not None:
                self._ref_latent_lru.move_to_end(h_key)
                self._stats["ref_cache_hits"] = self._stats.get("ref_cache_hits", 0) + 1
                hits += 1
                results[idx] = cached
                continue
            n_key = self._img_ref_nvme_key(h_key[0], h_key[1], h_key[2]) if nvme_cache is not None else None
            if n_key is not None and nvme_cache is not None:
                disk_hit = nvme_cache.get(n_key)
                if disk_hit is not None and "z" in disk_hit[0]:
                    z_disk = disk_hit[0]["z"]
                    self._ref_latent_lru[h_key] = z_disk
                    while len(self._ref_latent_lru) > REF_LATENT_LRU_MAX:
                        self._ref_latent_lru.popitem(last=False)
                    self._stats["ref_cache_hits"] = self._stats.get("ref_cache_hits", 0) + 1
                    self._stats["ref_nvme_hits"] = self._stats.get("ref_nvme_hits", 0) + 1
                    hits += 1
                    nvme_hits += 1
                    results[idx] = z_disk
                    continue
            if h_key in pending_by_key:
                pending_by_key[h_key]["idxs"].append(idx)
                self._stats["ref_cache_hits"] = self._stats.get("ref_cache_hits", 0) + 1
                hits += 1
                continue
            misses += 1
            self._stats["ref_cache_misses"] = self._stats.get("ref_cache_misses", 0) + 1
            vae_arr = entry.get("vae_arr")
            if vae_arr is None:
                if entry.get("vis_arr") is not None and entry["vae_wh"] == entry["vis_wh"]:
                    vae_arr = entry["vis_arr"]
                else:
                    src_im = entry.get("pil_img") if entry.get("pil_img") is not None else pil_images[idx]
                    rgb_src = _normalize_pil_to_rgb(src_im)
                    vae_arr = np.asarray(_pil_resize_rgb(rgb_src, entry["vae_wh"]), dtype=np.uint8)
            pix = torch.tensor(vae_arr, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).unsqueeze(2) / PIXEL_U8_MAX
            x_norm = (pix - mean_5d) / std_5d  # [1, 3, 1, H, W]
            h_px, w_px = int(x_norm.shape[-2]), int(x_norm.shape[-1])
            y_idx, y_len, y_ov = split_vae_tiles(h_px)
            x_idx, x_len, x_ov = split_vae_tiles(w_px)
            t_start = len(all_tiles)
            for i_pos, i_len in zip(y_idx, y_len):
                for j_pos, j_len in zip(x_idx, x_len):
                    all_tiles.append(x_norm[..., i_pos : i_pos + i_len, j_pos : j_pos + j_len].to(torch.bfloat16).contiguous())
            spec = {
                "idxs": [idx],
                "h_key": h_key,
                "n_key": n_key,
                "t_start": t_start,
                "t_end": len(all_tiles),
                "y_idx": y_idx,
                "y_ov": y_ov,
                "x_idx": x_idx,
                "x_ov": x_ov,
            }
            miss_specs.append(spec)
            pending_by_key[h_key] = spec

        self._last_ref_cache_stats = {"hits": hits, "misses": misses}
        self._last_ref_nvme_hits = nvme_hits
        if all_tiles:
            self.release_all_traces(include_dit=True, drop_large_kv=False)
            moments_all = self.vae_enc.encode_tiles_batch(all_tiles)
            for sp in miss_specs:
                m_slice = moments_all[sp["t_start"] : sp["t_end"]]
                n_rows = len(sp["y_idx"])
                n_cols = len(sp["x_idx"])
                lat_y_ov = [o // VAE_RATIO for o in sp["y_ov"]]
                lat_x_ov = [o // VAE_RATIO for o in sp["x_ov"]]
                rows = [[m_slice[i * n_cols + j] for j in range(n_cols)] for i in range(n_rows)]
                moments = _stitch_grid_2d_separable(rows, lat_y_ov, lat_x_ov)
                mean, logvar = moments.float().chunk(2, dim=1)
                gen = torch.Generator().manual_seed(IMAGE_ENCODE_SEED)
                noise = torch.randn(mean.shape, generator=gen, dtype=torch.float32)
                lat = torch.addcmul(mean, torch.exp(LATENT_STD_HALF * logvar.clamp(LOGVAR_CLAMP_LO, LOGVAR_CLAMP_HI)), noise)
                z_norm = ((lat - self.latents_mean) / self.latents_std).contiguous()
                self._ref_latent_lru[sp["h_key"]] = z_norm
                while len(self._ref_latent_lru) > REF_LATENT_LRU_MAX:
                    self._ref_latent_lru.popitem(last=False)
                if sp["n_key"] is not None and nvme_cache is not None:
                    try:
                        nvme_cache.put(sp["n_key"], {"z": z_norm})
                        self._stats["ref_nvme_writes"] = self._stats.get("ref_nvme_writes", 0) + 1
                    except Exception as exc:
                        print(f"[h3-image] WARN: img_ref NVMe cache write failed ({exc})", flush=True)
                for dst_idx in sp["idxs"]:
                    results[dst_idx] = z_norm

        return [r for r in results if r is not None]

    def encode_init_image_latent(self, init_image: Image.Image, target_wh: tuple[int, int]) -> torch.Tensor:
        """Deterministically encode an init_image (VAE posterior mean) via shared DP=4 H3FastVAEEncoder."""
        tw, th = int(target_wh[0]), int(target_wh[1])
        rgb_src = _normalize_pil_to_rgb(init_image)
        vae_arr = np.asarray(_pil_resize_rgb(rgb_src, (tw, th)), dtype=np.uint8)
        mean_5d = self.pixel_mean.view(1, RGB_CHANNELS, 1, 1, 1)
        std_5d = self.pixel_std.view(1, RGB_CHANNELS, 1, 1, 1)
        pix = torch.tensor(vae_arr, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).unsqueeze(2) / PIXEL_U8_MAX
        x_norm = (pix - mean_5d) / std_5d
        y_idx, y_len, y_ov = split_vae_tiles(th)
        x_idx, x_len, x_ov = split_vae_tiles(tw)
        tiles: list[torch.Tensor] = []
        for i_pos, i_len in zip(y_idx, y_len):
            for j_pos, j_len in zip(x_idx, x_len):
                tiles.append(x_norm[..., i_pos : i_pos + i_len, j_pos : j_pos + j_len].to(torch.bfloat16).contiguous())
        self.release_all_traces(include_dit=True, drop_large_kv=False)
        moments_all = self.vae_enc.encode_tiles_batch(tiles)
        n_rows, n_cols = len(y_idx), len(x_idx)
        lat_y_ov = [o // VAE_RATIO for o in y_ov]
        lat_x_ov = [o // VAE_RATIO for o in x_ov]
        rows = [[moments_all[i * n_cols + j] for j in range(n_cols)] for i in range(n_rows)]
        moments = _stitch_grid_2d_separable(rows, lat_y_ov, lat_x_ov)
        mean, _logvar = moments.float().chunk(2, dim=1)
        return ((mean - self.latents_mean) / self.latents_std).contiguous()

    def release_all_traces(self, *, include_dit: bool = True, drop_large_kv: bool = True) -> None:
        """Atomically release active VAE/Qwen/DiT traces before cross-engine allocations (0 allocator.cpp:142).

        Uses drop_large_kv=True so Qwen retains <=H3_QWEN_PREFIX_KV_RETAIN_MAX (default 16384, covering
        16 full-res 1280x704 refs) under healthy DRAM while honoring the 5,500 MiB/card DRAM floor.
        """
        comps = (self.dit, self.vae_dec, self.qwen) if include_dit else (self.vae_dec, self.qwen)
        for comp in comps:
            rel = getattr(comp, "release_traces", None)
            if callable(rel):
                if comp is self.qwen:
                    try:
                        rel(drop_large_kv=drop_large_kv)
                    except TypeError:
                        rel()
                else:
                    rel()

    def decode_image_latent(self, z_norm: torch.Tensor, *, release_qwen_kv: bool = True) -> np.ndarray:
        """Decode [1, 24, 1, lat_h, lat_w] normalized latent via DP=4 24L 2D Image VAE -> HxWx3 uint8 RGB."""
        rel_dit = getattr(self.dit, "release_traces", None)
        if callable(rel_dit):
            rel_dit()
        rel_q = getattr(self.qwen, "release_traces", None)
        if callable(rel_q):
            try:
                rel_q(drop_large_kv=bool(release_qwen_kv))
            except TypeError:
                rel_q()
        z_unnorm = (z_norm.float() * self.latents_std + self.latents_mean).contiguous()
        lat_h, lat_w = int(z_unnorm.shape[-2]), int(z_unnorm.shape[-1])
        height, width = lat_h * VAE_RATIO, lat_w * VAE_RATIO
        y_idx, y_len, y_ov = split_vae_tiles(height)
        x_idx, x_len, x_ov = split_vae_tiles(width)
        tile_lh = y_len[0] // VAE_RATIO
        tile_lw = x_len[0] // VAE_RATIO
        r_shared = self._get_vae_rope(tile_lh, tile_lw)
        z_tiles = []
        for i_pos in y_idx:
            zi = i_pos // VAE_RATIO
            for j_pos in x_idx:
                zj = j_pos // VAE_RATIO
                z_tiles.append(z_unnorm[0, :, :, zi : zi + tile_lh, zj : zj + tile_lw].flatten(1).transpose(0, 1))
        z_packed = torch.stack(z_tiles, dim=0).contiguous()
        outs_packed = self.vae_dec.run_batch_z(z_packed, r_shared)
        fm = _try_fast_media()
        n_tiles = len(y_idx) * len(x_idx)
        if (
            fm is not None
            and callable(getattr(fm, "unpatchify_stitch_image_rgb_u8_ptr", None))
            and outs_packed.ndim == PACKED_TILES_NDIM
            and int(outs_packed.shape[0]) == n_tiles
            and outs_packed.dtype in (torch.bfloat16, torch.float32)
        ):
            outs_c = outs_packed if outs_packed.is_contiguous() else outs_packed.contiguous()
            rgb_u8 = np.empty((height, width, RGB_CHANNELS), dtype=np.uint8)
            fm.unpatchify_stitch_image_rgb_u8_ptr(
                int(outs_c.data_ptr()),
                int(outs_c.numel() * outs_c.element_size()),
                int(rgb_u8.ctypes.data),
                int(rgb_u8.nbytes),
                outs_c.dtype == torch.bfloat16,
                n_tiles,
                int(outs_c.shape[1]),
                tile_lh,
                tile_lw,
                VAE_RATIO,
                VAE_RATIO,
                [int(v) for v in y_idx],
                [int(v) for v in y_ov],
                [int(v) for v in x_idx],
                [int(v) for v in x_ov],
                int(height),
                int(width),
                list(IMAGENET_MEAN),
                list(IMAGENET_STD),
            )
            return rgb_u8
        raw_chw = stitch_image_vae_tiles(
            outs_packed, y_idx, y_ov, x_idx, x_ov, height, width, tile_lat_hw=tile_lh, tile_lat_w=tile_lw
        )
        pix_chw = (raw_chw * self.pixel_std + self.pixel_mean).clamp_(0.0, 1.0)
        return (pix_chw.permute(1, 2, 0).mul_(PIXEL_U8_MAX).round_().to(torch.uint8).contiguous().numpy())

    def generate_rgb(
        self,
        prompt: str,
        *,
        size: str | None = None,
        ref_images: list[Image.Image] | None = None,
        raw_ref_bytes: list[bytes | None] | None = None,
        seed: int = DEFAULT_SEED,
        steps: int | None = None,
        min_generation_area: int = DEFAULT_MIN_GENERATION_AREA,
        ref_max_short_edge: int = 0,
        quality_gate: bool = False,
        max_retries: int = MAX_QUALITY_GATE_RETRIES,
        init_image: Image.Image | None = None,
        denoise: float = MAX_DENOISE,
        on_progress: Callable[[int, int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run full 4x P150 MiniMax-H3-Image generation returning (rgb_u8, timing_dict) for overlapped PNG batching."""
        if quality_gate:
            import h3_frame_gate as fg

            retries = validate_quality_gate_retries(max_retries)
            img_thresholds = fg.GateThresholds(max_p16=IMAGE_GATE_MAX_P16, max_p8=IMAGE_GATE_MAX_P8)
            attempts: list[dict[str, Any]] = []
            best_rgb: np.ndarray | None = None
            best_timing: dict[str, Any] = {}
            best_att: dict[str, Any] | None = None
            best_rank: tuple[int, float] = (2, float("inf"))
            for idx in range(retries + 1):
                if cancel_event is not None and cancel_event.is_set():
                    raise ImageJobCancelledError("Cancelled before quality-gate attempt")
                seed_i = fg.derive_retry_seed(int(seed), idx)
                att_progress = None
                if on_progress is not None:
                    if idx == 0:
                        att_progress = on_progress
                    else:
                        def _retry_prog(st: int, mx: int, stage: str, _i: int = idx, _r: int = retries) -> None:
                            on_progress(st, mx, f"Retry {_i}/{_r}: {stage}")
                        att_progress = _retry_prog
                _png, rgb_u8, timing = self._generate_once(
                    prompt,
                    size=size,
                    ref_images=ref_images,
                    raw_ref_bytes=raw_ref_bytes,
                    seed=seed_i,
                    steps=steps,
                    min_generation_area=min_generation_area,
                    fast_png=True,
                    encode_png=False,
                    ref_max_short_edge=ref_max_short_edge,
                    init_image=init_image,
                    denoise=denoise,
                    on_progress=att_progress,
                    cancel_event=cancel_event,
                )
                rep = fg.evaluate_frames(rgb_u8[None, ...], thresholds=img_thresholds)
                p16_f = float(rep.max_p16)
                rank = _image_gate_rank(rep)
                att = {
                    "attempt": idx + 1,
                    "seed": seed_i,
                    "passed": bool(rep.passed),
                    "max_p16": round(p16_f, ROUND_TIMING_DIGITS),
                    "max_p8": round(float(rep.max_p8), ROUND_TIMING_DIGITS),
                    "failures": list(rep.failures),
                }
                attempts.append(att)
                if rank < best_rank or best_rgb is None:
                    best_rank = rank
                    best_rgb, best_timing, best_att = rgb_u8, timing, att
                if rep.passed:
                    timing["quality_gate"] = {
                        "enabled": True,
                        "passed": True,
                        "attempts": len(attempts),
                        "chosen_seed": seed_i,
                        "effective_seed": seed_i,
                        "max_p16": att["max_p16"],
                        "max_p8": att["max_p8"],
                        "failures": [],
                        "history": attempts,
                    }
                    return rgb_u8, timing
            rep_att = best_att if best_att is not None else (attempts[-1] if attempts else None)
            best_timing["quality_gate"] = {
                "enabled": True,
                "passed": False,
                "attempts": len(attempts),
                "chosen_seed": None,
                "effective_seed": int(rep_att["seed"]) if rep_att is not None else int(seed),
                "max_p16": rep_att["max_p16"] if rep_att is not None else 0.0,
                "max_p8": rep_att["max_p8"] if rep_att is not None else 0.0,
                "failures": list(rep_att["failures"]) if rep_att is not None else ["unknown"],
                "history": attempts,
            }
            assert best_rgb is not None
            return best_rgb, best_timing

        _png, rgb_u8, timing = self._generate_once(
            prompt,
            size=size,
            ref_images=ref_images,
            raw_ref_bytes=raw_ref_bytes,
            seed=seed,
            steps=steps,
            min_generation_area=min_generation_area,
            fast_png=True,
            encode_png=False,
            ref_max_short_edge=ref_max_short_edge,
            init_image=init_image,
            denoise=denoise,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )
        return rgb_u8, timing

    def generate(
        self,
        prompt: str,
        *,
        size: str | None = None,
        ref_images: list[Image.Image] | None = None,
        raw_ref_bytes: list[bytes | None] | None = None,
        seed: int = DEFAULT_SEED,
        steps: int | None = None,
        min_generation_area: int = DEFAULT_MIN_GENERATION_AREA,
        fast_png: bool = True,
        ref_max_short_edge: int = 0,
        quality_gate: bool = False,
        max_retries: int = MAX_QUALITY_GATE_RETRIES,
        embed_metadata: bool = True,
        output_format: str = DEFAULT_OUTPUT_FORMAT,
        output_quality: int = DEFAULT_OUTPUT_QUALITY,
        init_image: Image.Image | None = None,
        denoise: float = MAX_DENOISE,
        on_progress: Callable[[int, int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
        is_warmup: bool = False,
    ) -> tuple[bytes, dict[str, Any]]:
        """Run full 4x P150 MiniMax-H3-Image generation (T2I or 1..16-ref edit) -> (image_bytes, timing_dict)."""
        out_fmt = validate_output_format(output_format)
        out_qual = validate_output_quality(output_quality)
        if quality_gate:
            rgb_u8, timing = self.generate_rgb(
                prompt,
                size=size,
                ref_images=ref_images,
                raw_ref_bytes=raw_ref_bytes,
                seed=seed,
                steps=steps,
                min_generation_area=min_generation_area,
                ref_max_short_edge=ref_max_short_edge,
                quality_gate=True,
                max_retries=max_retries,
                init_image=init_image,
                denoise=denoise,
                on_progress=on_progress,
                cancel_event=cancel_event,
            )
            qg_info = timing.get("quality_gate") or {}
            win_seed = qg_info.get("effective_seed")
            if win_seed is None:
                win_seed = qg_info.get("chosen_seed")
            eff_seed = int(seed if win_seed is None else win_seed)
            eff_steps = int(steps if steps is not None else max(1, len(getattr(self, "pdd_sigmas", PDD_DEFAULT_SIGMAS)) - 1))
            chunks = (
                build_png_metadata_chunks(
                    prompt=prompt,
                    seed=eff_seed,
                    size=str(timing.get("out_size") or f"{rgb_u8.shape[1]}x{rgb_u8.shape[0]}"),
                    steps=eff_steps,
                    n_refs=int(timing.get("n_refs", len(ref_images or ()))),
                )
                if embed_metadata
                else None
            )
            t_png0 = time.perf_counter()
            out_bytes = encode_image_output(
                rgb_u8,
                output_format=out_fmt,
                output_quality=out_qual,
                fast_png=fast_png,
                text_chunks=chunks,
            )
            t_png = time.perf_counter() - t_png0
            timing["png_s"] = round(t_png, ROUND_TIMING_DIGITS)
            timing["png_bytes"] = len(out_bytes)
            timing["output_format"] = out_fmt
            timing["total_s"] = round(float(timing.get("total_s", 0.0)) + t_png, ROUND_TIMING_DIGITS)
            return out_bytes, timing
        out_bytes, _rgb, timing = self._generate_once(
            prompt,
            size=size,
            ref_images=ref_images,
            raw_ref_bytes=raw_ref_bytes,
            seed=seed,
            steps=steps,
            min_generation_area=min_generation_area,
            fast_png=fast_png,
            ref_max_short_edge=ref_max_short_edge,
            embed_metadata=embed_metadata,
            output_format=out_fmt,
            output_quality=out_qual,
            init_image=init_image,
            denoise=denoise,
            on_progress=on_progress,
            cancel_event=cancel_event,
            is_warmup=is_warmup,
        )
        return out_bytes, timing

    def _generate_once(
        self,
        prompt: str,
        *,
        size: str | None = None,
        ref_images: list[Image.Image] | None = None,
        raw_ref_bytes: list[bytes | None] | None = None,
        seed: int = DEFAULT_SEED,
        steps: int | None = None,
        min_generation_area: int = DEFAULT_MIN_GENERATION_AREA,
        fast_png: bool = True,
        encode_png: bool = True,
        decode_vae: bool = True,
        ref_max_short_edge: int = 0,
        embed_metadata: bool = True,
        output_format: str = DEFAULT_OUTPUT_FORMAT,
        output_quality: int = DEFAULT_OUTPUT_QUALITY,
        init_image: Image.Image | None = None,
        denoise: float = MAX_DENOISE,
        on_progress: Callable[[int, int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
        is_warmup: bool = False,
    ) -> tuple[bytes, np.ndarray | torch.Tensor, dict[str, Any]]:
        """Single-seed MiniMax-H3-Image pass returning (png_bytes, rgb_u8_or_latent, timing_dict)."""
        def _check_cancel(where: str) -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise ImageJobCancelledError(f"Cancelled during {where}")

        t_all0 = time.perf_counter()
        _check_cancel("startup")
        refs_in = list(ref_images or ())
        validate_ref_count(len(refs_in))
        eff_denoise = validate_denoise(denoise)
        eff_ref_max = resolve_ref_vae_max_short_edge(len(refs_in), ref_max_short_edge)

        fallback_sz = None
        if not size:
            if refs_in:
                fallback_sz = size_short_edge(refs_in[0].width, refs_in[0].height, IMAGE_REF_SHORT_EDGE, eff_ref_max)
            elif init_image is not None:
                fallback_sz = init_image.size
        gen_w, gen_h, target_w, target_h = resolve_generation_size(
            size, fallback_size=fallback_sz, min_generation_area=min_generation_area
        )

        sigmas = list(self.pdd_sigmas)
        if steps is not None:
            n_st = validate_pdd_steps(steps)
            if n_st != len(sigmas) - 1:
                src_x = np.linspace(0.0, 1.0, len(sigmas))
                dst_x = np.linspace(0.0, 1.0, n_st + 1)
                sigmas = [float(v) for v in np.interp(dst_x, src_x, sigmas)]
                sigmas[0] = float(self.pdd_sigmas[0])
                sigmas[-1] = 0.0
        if eff_denoise < MAX_DENOISE:
            sigmas = list(build_denoise_sigmas(sigmas, eff_denoise))
        n_steps = len(sigmas) - 1

        # 1. Single-pass parallel ref prep + Qwen3-VL-32B conditioning (with media_key ViT hit reuse!)
        if on_progress is not None:
            on_progress(0, n_steps, "Encoding Prompt & Refs")
        _check_cancel("qwen_encode")
        t_q0 = time.perf_counter()
        q_hasher = hashlib.blake2b(digest_size=REF_HASH_BYTES)
        q_hasher.update(IMAGE_PICTURE_LABEL.encode("utf-8"))
        q_hasher.update(b"\x00")
        q_hasher.update(prompt.encode("utf-8"))
        prepped_refs = (
            self._prepare_ref_images(refs_in, ref_max_short_edge=ref_max_short_edge, raw_ref_bytes=raw_ref_bytes)
            if refs_in
            else []
        )
        for entry in prepped_refs:
            q_hasher.update(entry["vis_key"])
        q_key = q_hasher.digest()
        q_cached = self._qwen_encode_lru.get(q_key)
        txt_refined_cached: torch.Tensor | None = None
        if q_cached is not None:
            self._qwen_encode_lru.move_to_end(q_key)
            cond_raw, text_tags, txt_refined_cached = q_cached
        else:
            # Defer trace release until an actual card-allocating Qwen encode miss
            self.release_all_traces(include_dit=True, drop_large_kv=True)
            q_res = None
            if prepped_refs and hasattr(self.qwen, "_vit_media_cache"):
                try:
                    key_only_imgs = [{"media_key": entry["vis_key"], "data": None} for entry in prepped_refs]
                    try:
                        q_res = self.qwen.encode(
                            prompt, images=key_only_imgs, picture_label=IMAGE_PICTURE_LABEL, allow_neg_trace=False
                        )
                    except TypeError:
                        q_res = self.qwen.encode(prompt, images=key_only_imgs, picture_label=IMAGE_PICTURE_LABEL)
                except KeyError as kexc:
                    if not (kexc.args and kexc.args[0] == "vit_cache_miss"):
                        raise
                    q_res = None
            if q_res is None:
                def _entry_vis_arr(entry: dict[str, Any]) -> np.ndarray:
                    va = entry.get("vis_arr")
                    if va is not None:
                        return va
                    src_im = entry.get("pil_img") if entry.get("pil_img") is not None else refs_in[entry["idx"]]
                    rgb_src = _normalize_pil_to_rgb(src_im)
                    va = np.asarray(_pil_resize_rgb(rgb_src, entry["vis_wh"]), dtype=np.uint8)
                    entry["vis_arr"] = va
                    return va

                if prepped_refs and hasattr(self.qwen, "_vit_media_cache"):
                    vision_items: Any = [
                        {"media_key": entry["vis_key"], "data": torch.from_numpy(_entry_vis_arr(entry).copy()).unsqueeze(0)}
                        for entry in prepped_refs
                    ]
                elif prepped_refs:
                    vision_items = [torch.from_numpy(_entry_vis_arr(entry).copy()).unsqueeze(0) for entry in prepped_refs]
                else:
                    vision_items = None
                try:
                    q_res = self.qwen.encode(
                        prompt, images=vision_items, picture_label=IMAGE_PICTURE_LABEL, allow_neg_trace=False
                    )
                except TypeError:
                    q_res = self.qwen.encode(prompt, images=vision_items, picture_label=IMAGE_PICTURE_LABEL)
            cond_raw = q_res["cond"].detach().cpu().contiguous()  # [1, L_txt, 5120] bf16
            text_tags = q_res["minimax_token_tags"].detach().cpu().contiguous()  # [L_txt] long
        t_qwen = time.perf_counter() - t_q0

        # 2. DP=4 VAE Encode of 1..16 reference images (per-ref (blake2b_raw_bytes, target_w, target_h) LRU!)
        _check_cancel("ref_vae_encode")
        t_enc0 = time.perf_counter()
        ref_latents = self.encode_ref_images_batched(
            refs_in, ref_max_short_edge=ref_max_short_edge, raw_ref_bytes=raw_ref_bytes, _prepped=prepped_refs
        )
        t_ref_enc = time.perf_counter() - t_enc0
        ref_cache_snap = dict(getattr(self, "_last_ref_cache_stats", {"hits": 0, "misses": 0}))

        # Ensure Image DiT weights are resident (Mode B swap hook if active, 0.00s in Mode A)
        _check_cancel("before_dit")
        t_swap0 = time.perf_counter()
        if self._on_before_dit is not None:
            self._on_before_dit()
        t_swap = time.perf_counter() - t_swap0

        # 3. Card TP=4 BF16 TokenRefiner (cached alongside Qwen output in host-RAM LRU -> 0.000s warm!)
        t_tr0 = time.perf_counter()
        if txt_refined_cached is not None:
            txt_refined = txt_refined_cached
        else:
            txt_refined = self.dit.refine_text(cond_raw[0])  # [L_txt, 5376] bf16
            if not is_warmup:
                self._qwen_encode_lru[q_key] = (cond_raw, text_tags, txt_refined.detach().cpu().contiguous())
                while len(self._qwen_encode_lru) > QWEN_ENCODE_LRU_MAX:
                    self._qwen_encode_lru.popitem(last=False)
        t_refiner = time.perf_counter() - t_tr0

        # 4. Build PackedLayout, condition rows (noise_aug=0.999), and initial Gaussian noise (CPU generator!)
        lat_h = gen_h // VAE_RATIO
        lat_w = gen_w // VAE_RATIO
        pad_h = ((lat_h + 1) // 2) * 2
        pad_w = ((lat_w + 1) // 2) * 2
        text_len = int(txt_refined.shape[0])
        ref_shapes = [(int(z.shape[-2]), int(z.shape[-1])) for z in ref_latents]
        segments, pos_ids, ref_meta = build_image_packed_layout(text_len, pad_h, pad_w, ref_shapes)
        s_tot = segments[-1][1]

        cond_rows_list: list[torch.Tensor] = []
        for z_ref in ref_latents:
            r = patchify_image(z_ref.float())
            gen_r = torch.Generator("cpu").manual_seed(int(seed))
            r = VISUAL_COND_TIMESTEP * r + (1.0 - VISUAL_COND_TIMESTEP) * torch.randn(r.shape, generator=gen_r, dtype=torch.float32)
            cond_rows_list.append(r)
        cond_rows = torch.cat(cond_rows_list, dim=0) if cond_rows_list else None

        gen_x = torch.Generator("cpu").manual_seed(int(seed))
        noise_x = torch.randn((1, LATENT_CHANNELS, 1, lat_h, lat_w), generator=gen_x, dtype=torch.float32)
        t_init_enc = 0.0
        if init_image is not None and eff_denoise < MAX_DENOISE:
            _check_cancel("init_vae_encode")
            t_ie0 = time.perf_counter()
            z_init = self.encode_init_image_latent(init_image, (gen_w, gen_h))
            t_init_enc = time.perf_counter() - t_ie0
            sig0 = float(sigmas[0])
            x = (1.0 - sig0) * z_init.float() + sig0 * noise_x
        else:
            x = noise_x

        rope_key = (text_len, pad_h, pad_w, tuple(ref_shapes))
        rc = self._dit_rope_cache.get(rope_key)
        if rc is None:
            rope_table = build_dit_rope_table(pos_ids, self.rope_inv_freq)
            r_hash = hashlib.blake2b(pos_ids.contiguous().view(torch.uint8).numpy().tobytes(), digest_size=REF_HASH_BYTES).hexdigest()
            self._dit_rope_cache[rope_key] = (rope_table, r_hash)
            while len(self._dit_rope_cache) > DIT_ROPE_CACHE_MAX:
                self._dit_rope_cache.popitem(last=False)
        else:
            self._dit_rope_cache.move_to_end(rope_key)
            rope_table, r_hash = rc

        txt_digest = hashlib.blake2b(txt_refined.contiguous().view(torch.uint8).numpy().tobytes(), digest_size=REF_HASH_BYTES).hexdigest()
        va, vb, _ = segments[-1]

        # 5. 6-Step PDD Denoising Loop (guidance_scale=1, no CFG!)
        _check_cancel("dit_start")
        rel_vae = getattr(self.vae_dec, "release_traces", None)
        if callable(rel_vae):
            rel_vae()
        dit_shape_sig = (s_tot, pad_h, pad_w)
        if getattr(self, "_last_dit_shape_sig", None) not in (None, dit_shape_sig):
            self.release_all_traces(include_dit=True, drop_large_kv=False)
        self._last_dit_shape_sig = dit_shape_sig
        if on_progress is not None:
            on_progress(0, n_steps, f"Denoising DiT 0/{n_steps}")
        t_dit0 = time.perf_counter()
        step_times: list[float] = []
        step_mod_segs: list[list[tuple[int, int, int]]] = []
        step_t_embs: list[torch.Tensor] = []
        step_v_rows: list[int] = []
        for s_idx in range(n_steps):
            t_val = 1.0 - float(sigmas[s_idx])
            seg_t = {"text": t_val, "video": t_val, "ref_img": max(t_val, VISUAL_COND_TIMESTEP)}
            unique_t = sorted({seg_t[k] for _, _, k in segments})
            t_row = {v: i for i, v in enumerate(unique_t)}
            step_mod_segs.append(build_mod_segments(segments, t_row, seg_t, text_tags))
            step_t_embs.append(interpolate_adaln_t(self.adaln_t_table, unique_t))
            step_v_rows.append(t_row[t_val])

        def _on_dit_step(done_step: int, tot_steps: int) -> None:
            if on_progress is not None:
                on_progress(done_step, tot_steps, f"Denoising DiT {done_step}/{tot_steps}")

        uniform_layout = (
            n_steps > 0
            and all(ms == step_mod_segs[0] for ms in step_mod_segs)
            and all(vr == step_v_rows[0] for vr in step_v_rows)
            and all(int(te.shape[0]) == int(step_t_embs[0].shape[0]) for te in step_t_embs)
            and callable(getattr(self.dit, "run_image_pdd_loop", None))
        )
        try:
            if uniform_layout:
                n_rows = int(step_t_embs[0].shape[0]) * MOD_ROWS_PER_TIMESTEP
                self.dit.set_context(rope_table, step_mod_segs[0], n_rows, s_tot, rope_hash=r_hash)
                self.dit.set_oncard({"kinds": segments, "final": [[va, vb, step_v_rows[0]]], "ref_meta": ref_meta}, s_tot)
                x_pad = torch.nn.functional.pad(x, (0, pad_w - lat_w, 0, pad_h - lat_h)) if (pad_h > lat_h or pad_w > lat_w) else x
                pdd_kw: dict[str, Any] = {"cond_rows": cond_rows, "txt_key": txt_digest}
                if on_progress is not None:
                    pdd_kw["on_step"] = _on_dit_step
                if cancel_event is not None:
                    pdd_kw["cancel_event"] = cancel_event
                v_final, step_times = self.dit.run_image_pdd_loop(
                    txt_refined,
                    patchify_image(x_pad),
                    sigmas,
                    step_t_embs,
                    **pdd_kw,
                )
                x = unpatchify_image(v_final, pad_h, pad_w)[:, :, :, :lat_h, :lat_w]
            else:
                for s_idx in range(n_steps):
                    _check_cancel(f"dit_step_{s_idx + 1}")
                    ts0 = time.perf_counter()
                    sig = float(sigmas[s_idx])
                    sig_next = float(sigmas[s_idx + 1])
                    t_emb = step_t_embs[s_idx]
                    n_rows = int(t_emb.shape[0]) * MOD_ROWS_PER_TIMESTEP

                    self.dit.set_context(rope_table, step_mod_segs[s_idx], n_rows, s_tot, rope_hash=r_hash)
                    self.dit.set_oncard({"kinds": segments, "final": [[va, vb, step_v_rows[s_idx]]], "ref_meta": ref_meta}, s_tot)

                    x_pad = x
                    if pad_h > lat_h or pad_w > lat_w:
                        x_pad = torch.nn.functional.pad(x, (0, pad_w - lat_w, 0, pad_h - lat_h))
                    v_cur = patchify_image(x_pad)
                    v_all = torch.cat([cond_rows, v_cur], dim=0) if cond_rows is not None else v_cur

                    io_d: dict[str, torch.Tensor] = {"v": v_all, "t_emb": t_emb}
                    if s_idx == 0:
                        io_d["txt"] = txt_refined
                    out_d = self.dit.run_io(io_d, "both", sigma_v=sig, txt_key=txt_digest, sample_sigmas=sigmas)
                    pred_lat = -unpatchify_image(out_d["v"], pad_h, pad_w)[:, :, :, :lat_h, :lat_w]
                    x = pdd_euler_step(x, pred_lat, sig, sig_next)
                    step_times.append(round(time.perf_counter() - ts0, ROUND_TIMING_DIGITS))
                    _on_dit_step(s_idx + 1, n_steps)
                    _check_cancel(f"dit_step_{s_idx + 1}_post")
        except RuntimeError as exc:
            if type(exc).__name__ == "ImageStepCancelledError":
                raise ImageJobCancelledError(str(exc)) from exc
            raise
        finally:
            if is_warmup:
                self._last_dit_shape_sig = None
        t_dit = time.perf_counter() - t_dit0

        # 6. DP=4 24L Image VAE Decode + Optional LANCZOS resize + Optional Rust fdeflate PNG
        if not decode_vae:
            t_total = time.perf_counter() - t_all0
            out_fmt = validate_output_format(output_format)
            timing = {
                "total_s": round(t_total, ROUND_TIMING_DIGITS),
                "qwen_s": round(t_qwen, ROUND_TIMING_DIGITS),
                "ref_enc_s": round(t_ref_enc, ROUND_TIMING_DIGITS),
                "ref_cache_hits": ref_cache_snap["hits"],
                "ref_cache_misses": ref_cache_snap["misses"],
                "ref_nvme_hits": int(getattr(self, "_last_ref_nvme_hits", 0)),
                "swap_s": round(t_swap, ROUND_TIMING_DIGITS),
                "refiner_s": round(t_refiner, ROUND_TIMING_DIGITS),
                "dit_s": round(t_dit, ROUND_TIMING_DIGITS),
                "vae_s": 0.0,
                "png_s": 0.0,
                "steps_s": step_times,
                "S": s_tot,
                "gen_size": f"{gen_w}x{gen_h}",
                "out_size": f"{target_w}x{target_h}",
                "n_refs": len(refs_in),
                "ref_max_short_edge": eff_ref_max,
                "png_bytes": 0,
                "output_format": out_fmt,
                "_gen_wh": (gen_w, gen_h),
                "_target_wh": (target_w, target_h),
            }
            if init_image is not None or eff_denoise < MAX_DENOISE:
                timing["init_enc_s"] = round(t_init_enc, ROUND_TIMING_DIGITS)
                timing["denoise"] = round(eff_denoise, ROUND_TIMING_DIGITS)
            return b"", x, timing

        _check_cancel("vae_decode")
        if on_progress is not None:
            on_progress(n_steps, n_steps, "Decoding Image VAE")
        t_vae0 = time.perf_counter()
        rgb_u8 = self.decode_image_latent(x)
        t_vae = time.perf_counter() - t_vae0

        t_png0 = time.perf_counter()
        out_fmt = validate_output_format(output_format)
        out_qual = validate_output_quality(output_quality)
        if (gen_w, gen_h) != (target_w, target_h):
            rgb_u8 = np.asarray(Image.fromarray(rgb_u8, mode="RGB").resize((target_w, target_h), Image.LANCZOS), dtype=np.uint8)
        if encode_png:
            meta_chunks = (
                build_png_metadata_chunks(
                    prompt=prompt,
                    seed=int(seed),
                    size=f"{target_w}x{target_h}",
                    steps=int(n_steps),
                    n_refs=len(refs_in),
                )
                if embed_metadata
                else None
            )
            png_bytes = encode_image_output(
                rgb_u8,
                output_format=out_fmt,
                output_quality=out_qual,
                fast_png=fast_png,
                text_chunks=meta_chunks,
            )
        else:
            png_bytes = b""
        t_png = time.perf_counter() - t_png0

        t_total = time.perf_counter() - t_all0
        if not is_warmup:
            self._stats["requests"] += 1
            self._stats["last_s"] = round(t_total, ROUND_TIMING_DIGITS)
        timing = {
            "total_s": round(t_total, ROUND_TIMING_DIGITS),
            "qwen_s": round(t_qwen, ROUND_TIMING_DIGITS),
            "ref_enc_s": round(t_ref_enc, ROUND_TIMING_DIGITS),
            "ref_cache_hits": ref_cache_snap["hits"],
            "ref_cache_misses": ref_cache_snap["misses"],
            "ref_nvme_hits": int(getattr(self, "_last_ref_nvme_hits", 0)),
            "swap_s": round(t_swap, ROUND_TIMING_DIGITS),
            "refiner_s": round(t_refiner, ROUND_TIMING_DIGITS),
            "dit_s": round(t_dit, ROUND_TIMING_DIGITS),
            "vae_s": round(t_vae, ROUND_TIMING_DIGITS),
            "png_s": round(t_png, ROUND_TIMING_DIGITS),
            "steps_s": step_times,
            "S": s_tot,
            "gen_size": f"{gen_w}x{gen_h}",
            "out_size": f"{target_w}x{target_h}",
            "n_refs": len(refs_in),
            "ref_max_short_edge": eff_ref_max,
            "png_bytes": len(png_bytes),
            "output_format": out_fmt,
        }
        if init_image is not None or eff_denoise < MAX_DENOISE:
            timing["init_enc_s"] = round(t_init_enc, ROUND_TIMING_DIGITS)
            timing["denoise"] = round(eff_denoise, ROUND_TIMING_DIGITS)
        return png_bytes, rgb_u8, timing


def _parse_multipart_form(content_type: str, body: bytes) -> tuple[dict[str, str], list[bytes]]:
    """Parse multipart/form-data fields and repeated 'image' files using Python stdlib email.parser."""
    if "\r" in content_type or "\n" in content_type:
        raise ValueError("invalid Content-Type header")
    raw_msg = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
    msg = BytesParser(policy=email_policy_default).parsebytes(raw_msg)
    if not msg.is_multipart():
        raise ValueError("expected multipart/form-data body")
    fields: dict[str, str] = {}
    images: list[bytes] = []
    for part in msg.iter_parts():
        raw_name = part.get_param("name", header="content-disposition")
        if isinstance(raw_name, tuple):
            name = str(raw_name[-1]) if raw_name and raw_name[-1] is not None else ""
        else:
            name = str(raw_name) if raw_name else ""
        if not name:
            continue
        payload = part.get_payload(decode=True) or b""
        if name in ("image", "image[]") or name.startswith("image_"):
            images.append(payload)
        elif name == "init_image":
            fields["init_image_b64"] = base64.b64encode(payload).decode("ascii")
        else:
            fields[name] = payload.decode("utf-8", errors="replace")
    return fields, images


def _decode_image_bytes(raw: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(raw)) as im:
            w, h = im.size
            if w <= 0 or h <= 0 or (w * h) > MAX_REF_INPUT_PIXELS:
                raise ValueError(f"reference image {w}x{h} ({w * h} pixels) exceeds max {MAX_REF_INPUT_PIXELS} pixels")
            im.load()
            im_t = ImageOps.exif_transpose(im)
            return _normalize_pil_to_rgb(im_t)
    except ValueError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise ValueError(f"invalid reference image: {exc}") from exc


def _decode_b64_image_with_raw(item: str) -> tuple[Image.Image, bytes]:
    s = item.strip()
    if s.startswith("data:") and "," in s:
        s = s.split(",", 1)[1]
    cleaned = "".join(s.split())
    if not cleaned:
        raise ValueError("empty base64 image payload")
    try:
        raw = base64.b64decode(cleaned, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError(f"invalid base64 image payload: {exc}") from exc
    return _decode_image_bytes(raw), raw


def _normalize_image_model(raw: Any) -> str:
    """Validate and normalize untrusted LAN :8199 model field into VALID_IMAGE_MODELS."""
    if raw is None:
        return DEFAULT_IMAGE_MODEL
    if not isinstance(raw, str):
        raise ValueError("model must be a string")
    tok = raw.strip().lower().replace("-", "_")
    return IMAGE_MODEL_ALIASES.get(tok, DEFAULT_IMAGE_MODEL)


def _decode_b64_image(item: str) -> Image.Image:
    return _decode_b64_image_with_raw(item)[0]


def _parse_image_http_request(ct: str, body: bytes, path: str) -> dict[str, Any]:
    """Validate and decode JSON or multipart/form-data image request (preserves raw ref bytes for per-ref BLAKE2b LRU)."""
    ref_imgs: list[Image.Image] = []
    raw_ref_bytes: list[bytes] = []
    init_img: Image.Image | None = None
    denoise = MAX_DENOISE

    if "multipart/form-data" in ct.lower():
        fields, img_blobs = _parse_multipart_form(ct, body)
        validate_ref_count(len(img_blobs))
        if len(img_blobs) > 1:
            with ThreadPoolExecutor(max_workers=min(REF_PREP_WORKERS, len(img_blobs))) as pool:
                ref_imgs = list(pool.map(_decode_image_bytes, img_blobs))
            raw_ref_bytes = list(img_blobs)
        else:
            for b in img_blobs:
                ref_imgs.append(_decode_image_bytes(b))
                raw_ref_bytes.append(b)
        prompt = fields.get("prompt", "")
        size = fields.get("size") or None
        seed = _parse_strict_int(fields.get("seed"), DEFAULT_SEED, "seed")
        steps_f = fields.get("num_inference_steps") or fields.get("steps")
        steps = _parse_strict_int(steps_f, 0, "num_inference_steps") if steps_f else None
        min_area = _parse_strict_int(fields.get("min_generation_area"), DEFAULT_MIN_GENERATION_AREA, "min_generation_area")
        ref_max_short = _parse_strict_int(fields.get("ref_max_short_edge"), 0, "ref_max_short_edge")
        denoise = validate_denoise(fields.get("denoise")) if fields.get("denoise") not in (None, "") else MAX_DENOISE
        raw_init_f = fields.get("init_image_b64") or fields.get("init_image")
        if raw_init_f:
            init_img = _decode_b64_image(str(raw_init_f))
        q_gate = str(fields.get("quality_gate", "false")).strip().lower() in ("1", "true", "yes", "on")
        q_retries = _parse_strict_int(fields.get("max_retries"), MAX_QUALITY_GATE_RETRIES, "max_retries")
        batch_n = validate_batch_count(fields.get("n", str(DEFAULT_BATCH_COUNT)) or str(DEFAULT_BATCH_COUNT))
        embed_meta = str(fields.get("embed_metadata", "true")).strip().lower() not in ("0", "false", "no", "off")
        out_fmt = validate_output_format(fields.get("output_format"))
        out_qual = validate_output_quality(fields.get("output_quality"))
        raw_batch_id = fields.get("batch_id")
        raw_atomic_grp = fields.get("atomic_group")
        raw_model = fields.get("model")
    else:
        req = json.loads(body.decode("utf-8"))
        if not isinstance(req, dict):
            raise ValueError("JSON request body must be an object")
        prompt = str(req.get("prompt", ""))
        size = req.get("size") or None
        seed = _parse_strict_int(req.get("seed"), DEFAULT_SEED, "seed")
        steps_raw = req.get("num_inference_steps")
        if steps_raw is None:
            steps_raw = req.get("steps")
        if isinstance(steps_raw, bool):
            raise ValueError(f"Invalid num_inference_steps: {steps_raw!r}")
        steps = validate_pdd_steps(steps_raw) if steps_raw is not None and str(steps_raw).strip() != "" else None
        min_area = _parse_strict_int(req.get("min_generation_area"), DEFAULT_MIN_GENERATION_AREA, "min_generation_area")
        ref_max_short = _parse_strict_int(req.get("ref_max_short_edge"), 0, "ref_max_short_edge")
        denoise = validate_denoise(req.get("denoise")) if req.get("denoise") is not None else MAX_DENOISE
        raw_init = req.get("init_image_b64")
        if raw_init is None:
            raw_init = req.get("init_image")
        if raw_init is not None:
            if not isinstance(raw_init, str):
                raise ValueError("init_image / init_image_b64 must be a base64 string")
            init_img = _decode_b64_image(raw_init)
        raw_qg = req.get("quality_gate", False)
        if isinstance(raw_qg, str):
            q_gate = raw_qg.strip().lower() in ("1", "true", "yes", "on")
        else:
            q_gate = bool(raw_qg)
        raw_em = req.get("embed_metadata", True)
        if isinstance(raw_em, str):
            embed_meta = raw_em.strip().lower() not in ("0", "false", "no", "off")
        else:
            embed_meta = bool(raw_em)
        q_retries = _parse_strict_int(req.get("max_retries"), MAX_QUALITY_GATE_RETRIES, "max_retries")
        batch_n = validate_batch_count(req.get("n", DEFAULT_BATCH_COUNT))
        out_fmt = validate_output_format(req.get("output_format"))
        out_qual = validate_output_quality(req.get("output_quality"))
        raw_batch_id = req.get("batch_id")
        raw_atomic_grp = req.get("atomic_group")
        raw_model = req.get("model")
        raw_imgs = req.get("images") or req.get("images_b64") or req.get("image") or []
        if isinstance(raw_imgs, str):
            raw_imgs = [raw_imgs]
        if not isinstance(raw_imgs, list):
            raise ValueError("images must be a list or base64 string")
        validate_ref_count(len(raw_imgs))
        srcs: list[str] = []
        for item in raw_imgs:
            if isinstance(item, dict):
                if "image_url" in item:
                    iu = item["image_url"]
                    srcs.append(str(iu["url"]) if isinstance(iu, dict) and "url" in iu else str(iu))
                elif "b64_json" in item:
                    srcs.append(str(item["b64_json"]))
                else:
                    raise ValueError("image dict must contain 'image_url' or 'b64_json'")
            else:
                srcs.append(str(item))
        if len(srcs) > 1:
            with ThreadPoolExecutor(max_workers=min(REF_PREP_WORKERS, len(srcs))) as pool:
                decoded_pairs = list(pool.map(_decode_b64_image_with_raw, srcs))
            for im, rb in decoded_pairs:
                ref_imgs.append(im)
                raw_ref_bytes.append(rb)
        else:
            for src in srcs:
                im, rb = _decode_b64_image_with_raw(src)
                ref_imgs.append(im)
                raw_ref_bytes.append(rb)

    if not prompt.strip():
        raise ValueError("prompt is required")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise ValueError(f"prompt length exceeds {MAX_PROMPT_CHARS}")
    if steps is not None:
        steps = validate_pdd_steps(steps)
    resolve_generation_size(
        size,
        fallback_size=ref_imgs[0].size if ref_imgs else (init_img.size if init_img is not None else None),
        min_generation_area=min_area,
    )
    resolve_ref_vae_max_short_edge(len(ref_imgs), ref_max_short)
    if q_gate:
        q_retries = validate_quality_gate_retries(q_retries)
    if path == "/v1/images/edits" and not ref_imgs and init_img is None:
        raise ValueError("at least one reference image or init_image is required")

    return {
        "prompt": prompt,
        "size": size,
        "ref_imgs": ref_imgs,
        "raw_ref_bytes": raw_ref_bytes,
        "init_image": init_img,
        "denoise": denoise,
        "seed": seed,
        "steps": steps,
        "min_area": min_area,
        "ref_max_short": ref_max_short,
        "q_gate": q_gate,
        "q_retries": q_retries,
        "batch_n": batch_n,
        "embed_metadata": embed_meta,
        "output_format": out_fmt,
        "output_quality": out_qual,
        "batch_id": _validate_optional_sched_tag(raw_batch_id, "batch_id"),
        "atomic_group": _validate_optional_sched_tag(raw_atomic_grp, "atomic_group"),
        "model": _normalize_image_model(raw_model),
    }


def _run_image_batch_with_overlapped_png(
    engine: Any,
    req: dict[str, Any],
    *,
    on_progress: Callable[[int, int, str, int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run n=1..4 image batch, overlapping CPU image encoding of image k with card DiT step k+1 when n >= 2."""
    batch_n = int(req["batch_n"])
    seed = int(req["seed"])
    t_batch0 = time.perf_counter()
    data_items: list[dict[str, Any]] = []
    per_image_timings: list[dict[str, Any]] = []

    use_overlap = batch_n >= 2 and callable(getattr(engine, "generate_rgb", None))
    embed_meta = bool(req.get("embed_metadata", True))
    out_fmt = validate_output_format(req.get("output_format"))
    out_qual = validate_output_quality(req.get("output_quality"))
    default_sigmas = getattr(engine, "pdd_sigmas", PDD_DEFAULT_SIGMAS)
    default_steps = max(1, len(default_sigmas) - 1)
    eff_steps = int(req["steps"] if req.get("steps") is not None else default_steps)
    req_init_img = req.get("init_image")
    req_denoise = float(req.get("denoise", MAX_DENOISE))
    use_init_kw = req_init_img is not None or req_denoise < MAX_DENOISE
    if req_denoise < MAX_DENOISE:
        eff_steps = max(1, len(build_denoise_sigmas(default_sigmas, req_denoise)) - 1)
    n_refs = len(req.get("ref_imgs") or ())

    def _enc_item(
        rgb_arr: np.ndarray,
        seed_val: int,
        out_size: str,
        resize_wh: tuple[int, int] | None = None,
    ) -> tuple[dict[str, Any], float, int]:
        tp0 = time.perf_counter()
        if resize_wh is not None and (int(rgb_arr.shape[1]), int(rgb_arr.shape[0])) != resize_wh:
            rgb_arr = np.asarray(Image.fromarray(rgb_arr, mode="RGB").resize(resize_wh, Image.LANCZOS), dtype=np.uint8)
        chunks = (
            build_png_metadata_chunks(
                prompt=str(req["prompt"]),
                seed=seed_val,
                size=out_size,
                steps=eff_steps,
                n_refs=n_refs,
            )
            if embed_meta
            else None
        )
        if out_fmt == "png":
            try:
                pb = encode_png_fast(rgb_arr, fast=True, text_chunks=chunks)
            except TypeError:
                pb = encode_png_fast(rgb_arr, fast=True)
        else:
            pb = encode_image_output(rgb_arr, output_format=out_fmt, output_quality=out_qual, text_chunks=chunks)
        b64 = base64.b64encode(pb).decode("ascii")
        return {"b64_json": b64, "seed": seed_val}, round(time.perf_counter() - tp0, ROUND_TIMING_DIGITS), len(pb)

    if use_overlap:
        png_pool = ThreadPoolExecutor(max_workers=PNG_OVERLAP_WORKERS, thread_name_prefix="h3-img-png")
        pending_futs: list[tuple[int, Any]] = []
        can_batch_dit_then_vae = (
            not bool(req.get("q_gate"))
            and isinstance(engine, MiniMaxH3ImageEngine)
            and callable(getattr(engine, "decode_image_latent", None))
        )
        try:
            if can_batch_dit_then_vae:
                staged_latents: list[tuple[int, int, torch.Tensor, dict[str, Any]]] = []
                for b_idx in range(batch_n):
                    if cancel_event is not None and cancel_event.is_set():
                        raise ImageJobCancelledError(f"Cancelled before batch image {b_idx + 1}/{batch_n}")
                    seed_i = int((seed + b_idx) % SEED_MODULUS)

                    def _cb(st: int, mx: int, stage: str, _bi: int = b_idx + 1) -> None:
                        if on_progress is not None:
                            on_progress(st, mx, stage, _bi, batch_n)

                    _empty, x_lat, timing_i = engine._generate_once(
                        req["prompt"],
                        size=req["size"],
                        ref_images=req["ref_imgs"],
                        raw_ref_bytes=req["raw_ref_bytes"],
                        seed=seed_i,
                        steps=req["steps"],
                        min_generation_area=req["min_area"],
                        fast_png=True,
                        encode_png=False,
                        decode_vae=False,
                        ref_max_short_edge=req["ref_max_short"],
                        init_image=req_init_img,
                        denoise=req_denoise,
                        on_progress=_cb if on_progress is not None else None,
                        cancel_event=cancel_event,
                    )
                    staged_latents.append((b_idx, seed_i, x_lat, timing_i))
                # Release DiT traces once after all n DiT passes, then run all n Image VAE decodes back-to-back
                engine.release_all_traces(include_dit=True, drop_large_kv=False)
                for b_idx, seed_i, x_lat, timing_i in staged_latents:
                    if cancel_event is not None and cancel_event.is_set():
                        raise ImageJobCancelledError(f"Cancelled before batch VAE decode {b_idx + 1}/{batch_n}")
                    if on_progress is not None:
                        on_progress(eff_steps, eff_steps, f"Decoding Image VAE ({b_idx + 1}/{batch_n})", batch_n, batch_n)
                    tv0 = time.perf_counter()
                    rgb_u8 = engine.decode_image_latent(x_lat, release_qwen_kv=(b_idx == 0))
                    t_vae = time.perf_counter() - tv0
                    gen_wh = timing_i.pop("_gen_wh", None)
                    tgt_wh = timing_i.pop("_target_wh", None)
                    need_resize = tuple(tgt_wh) if (gen_wh and tgt_wh and gen_wh != tgt_wh) else None
                    timing_i["vae_s"] = round(t_vae, ROUND_TIMING_DIGITS)
                    timing_i["total_s"] = round(float(timing_i.get("total_s", 0.0)) + t_vae, ROUND_TIMING_DIGITS)
                    engine._stats["requests"] += 1
                    engine._stats["last_s"] = timing_i["total_s"]
                    per_image_timings.append(timing_i)
                    out_sz = str(
                        timing_i.get("out_size")
                        or (f"{need_resize[0]}x{need_resize[1]}" if need_resize else f"{rgb_u8.shape[1]}x{rgb_u8.shape[0]}")
                    )
                    pending_futs.append((b_idx, png_pool.submit(_enc_item, rgb_u8, seed_i, out_sz, need_resize)))
            else:
                for b_idx in range(batch_n):
                    if cancel_event is not None and cancel_event.is_set():
                        raise ImageJobCancelledError(f"Cancelled before batch image {b_idx + 1}/{batch_n}")
                    seed_i = int((seed + b_idx) % SEED_MODULUS)

                    def _cb(st: int, mx: int, stage: str, _bi: int = b_idx + 1) -> None:
                        if on_progress is not None:
                            on_progress(st, mx, stage, _bi, batch_n)

                    rgb_kw: dict[str, Any] = {
                        "size": req["size"],
                        "ref_images": req["ref_imgs"],
                        "raw_ref_bytes": req["raw_ref_bytes"],
                        "seed": seed_i,
                        "steps": req["steps"],
                        "min_generation_area": req["min_area"],
                        "ref_max_short_edge": req["ref_max_short"],
                        "quality_gate": req["q_gate"],
                        "max_retries": req["q_retries"],
                        "on_progress": _cb if on_progress is not None else None,
                        "cancel_event": cancel_event,
                    }
                    if use_init_kw:
                        rgb_kw["init_image"] = req_init_img
                        rgb_kw["denoise"] = req_denoise
                    rgb_u8, timing_i = engine.generate_rgb(req["prompt"], **rgb_kw)
                    per_image_timings.append(timing_i)
                    qg_i = timing_i.get("quality_gate") or {}
                    eff_seed_i = qg_i.get("effective_seed")
                    if eff_seed_i is None:
                        eff_seed_i = qg_i.get("chosen_seed")
                    final_seed_i = int(seed_i if eff_seed_i is None else eff_seed_i)
                    out_sz = str(timing_i.get("out_size") or f"{rgb_u8.shape[1]}x{rgb_u8.shape[0]}")
                    pending_futs.append((b_idx, png_pool.submit(_enc_item, rgb_u8, final_seed_i, out_sz)))
            for b_idx, fut in pending_futs:
                item_d, png_dt, png_nb = fut.result()
                data_items.append(item_d)
                per_image_timings[b_idx]["png_s"] = png_dt
                per_image_timings[b_idx]["png_bytes"] = png_nb
                per_image_timings[b_idx]["output_format"] = out_fmt
                per_image_timings[b_idx]["total_s"] = round(
                    float(per_image_timings[b_idx].get("total_s", 0.0)) + float(png_dt), ROUND_TIMING_DIGITS
                )
        except BaseException:
            for _bi, fut in pending_futs:
                fut.cancel()
            png_pool.shutdown(wait=False, cancel_futures=True)
            raise
        png_pool.shutdown(wait=True)
    else:
        for b_idx in range(batch_n):
            if cancel_event is not None and cancel_event.is_set():
                raise ImageJobCancelledError(f"Cancelled before batch image {b_idx + 1}/{batch_n}")
            seed_i = int((seed + b_idx) % SEED_MODULUS)
            gen_kw: dict[str, Any] = {
                "size": req["size"],
                "ref_images": req["ref_imgs"],
                "seed": seed_i,
                "steps": req["steps"],
                "min_generation_area": req["min_area"],
                "ref_max_short_edge": req["ref_max_short"],
                "quality_gate": req["q_gate"],
                "max_retries": req["q_retries"],
            }
            if isinstance(engine, MiniMaxH3ImageEngine):
                gen_kw["raw_ref_bytes"] = req["raw_ref_bytes"]
                gen_kw["embed_metadata"] = embed_meta
                gen_kw["output_format"] = out_fmt
                gen_kw["output_quality"] = out_qual
                if use_init_kw:
                    gen_kw["init_image"] = req_init_img
                    gen_kw["denoise"] = req_denoise
            elif use_init_kw:
                gen_kw["init_image"] = req_init_img
                gen_kw["denoise"] = req_denoise
            try:
                import inspect

                sig_params = inspect.signature(engine.generate).parameters
                has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
                if on_progress is not None and (has_varkw or "on_progress" in sig_params):
                    gen_kw["on_progress"] = lambda st, mx, stage, _bi=b_idx + 1: on_progress(st, mx, stage, _bi, batch_n)
                if cancel_event is not None and (has_varkw or "cancel_event" in sig_params):
                    gen_kw["cancel_event"] = cancel_event
            except (TypeError, ValueError):
                pass
            png_bytes, timing_i = engine.generate(req["prompt"], **gen_kw)
            qg_i = timing_i.get("quality_gate") or {}
            eff_seed_i = qg_i.get("effective_seed")
            if eff_seed_i is None:
                eff_seed_i = qg_i.get("chosen_seed")
            final_seed_i = int(seed_i if eff_seed_i is None else eff_seed_i)
            data_items.append({"b64_json": base64.b64encode(png_bytes).decode("ascii"), "seed": final_seed_i})
            per_image_timings.append(timing_i)

    timing = dict(per_image_timings[-1])
    timing.setdefault("output_format", out_fmt)
    if batch_n > 1:
        timing["n"] = batch_n
        timing["total_s"] = round(time.perf_counter() - t_batch0, ROUND_TIMING_DIGITS)
        timing["per_image_s"] = [t["total_s"] for t in per_image_timings]
        timing["png_overlapped"] = bool(use_overlap)
        for sum_k in ("qwen_s", "ref_enc_s", "refiner_s", "dit_s", "vae_s", "png_s"):
            if any(sum_k in t for t in per_image_timings):
                timing[sum_k] = round(sum(float(t.get(sum_k, 0.0)) for t in per_image_timings), ROUND_TIMING_DIGITS)
        for cnt_k in ("ref_cache_hits", "ref_cache_misses"):
            if any(cnt_k in t for t in per_image_timings):
                timing[cnt_k] = sum(int(t.get(cnt_k, 0)) for t in per_image_timings)
        qg_list = [t["quality_gate"] for t in per_image_timings if isinstance(t.get("quality_gate"), dict)]
        if qg_list:
            timing["quality_gate"] = {
                "enabled": True,
                "passed": all(bool(q.get("passed")) for q in qg_list),
                "attempts": sum(int(q.get("attempts", 1)) for q in qg_list),
                "max_p16": round(max(float(q.get("max_p16", 0.0)) for q in qg_list), ROUND_TIMING_DIGITS),
                "max_p8": round(max(float(q.get("max_p8", 0.0)) for q in qg_list), ROUND_TIMING_DIGITS),
                "failures": [f for q in qg_list for f in (q.get("failures") or ())],
                "per_image": qg_list,
            }
    return data_items, timing



def _import_image_scheduler():
    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import h3_queue_scheduler as sched  # type: ignore[import-not-found]

    return sched


def _validate_optional_sched_tag(raw: Any, label: str) -> str | None:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    s = _import_image_scheduler()
    return s.validate_tag(raw, label)


def _verify_image_owner_token(token_file: Path, presented: str | None) -> bool:
    return bool(_import_image_scheduler().verify_owner_token(token_file, presented))


def _image_timing_to_stages(timing: dict[str, Any] | None) -> dict[str, float] | None:
    if not isinstance(timing, dict):
        return None
    qwen_s = float(timing.get("qwen_s") or 0.0) + float(timing.get("refiner_s") or 0.0)
    dit_s = float(timing.get("dit_s") or 0.0)
    vae_s = float(timing.get("vae_s") or 0.0) + float(timing.get("ref_enc_s") or 0.0) + float(timing.get("init_enc_s") or 0.0)
    io_s = float(timing.get("png_s") or 0.0)
    if qwen_s <= 0.0 and dit_s <= 0.0 and vae_s <= 0.0 and io_s <= 0.0:
        return None
    return {
        "qwen_s": round(qwen_s, 1),
        "dit_s": round(dit_s, 1),
        "vae_s": round(vae_s, 1),
        "io_s": round(io_s, 1),
    }


class _SyncImageRunTracker:
    """Context manager tracking direct sync /v1/images/{generations,edits} calls in the scheduler."""

    def __init__(
        self,
        store: "_AsyncImageJobStore",
        req: dict[str, Any],
        *,
        tenant: str | None,
        source: str | None,
        defer_dispatch: bool = False,
    ) -> None:
        self._store = store
        self._req = req
        self._tenant = tenant
        self._source = source
        self._defer_dispatch = bool(defer_dispatch)
        self._sync_id = ""
        self._work: Any = None
        self._dispatched = False
        self._status = "error"
        self._timing: dict[str, Any] | None = None

    def set_timing(self, timing: dict[str, Any] | None) -> None:
        if isinstance(timing, dict):
            self._timing = dict(timing)

    def mark_dispatched(self) -> None:
        if not self._dispatched and self._work is not None:
            self._dispatched = True
            self._store._mark_sync_dispatched(self._work)

    def __enter__(self) -> "_SyncImageRunTracker":
        self._sync_id, self._est_s, self._work = self._store._begin_sync_run(
            self._req,
            tenant=self._tenant,
            source=self._source,
            defer_dispatch=self._defer_dispatch,
        )
        self._dispatched = not self._defer_dispatch
        return self

    def __exit__(self, exc_type: Any, exc: Any, _tb: Any) -> None:
        st = "success" if exc_type is None else "error"
        err_s = f"{exc_type.__name__}: {exc}" if exc_type is not None else None
        stages = _image_timing_to_stages(self._timing)
        self._store._end_sync_run(self._sync_id, status=st, est_s=self._est_s, error=err_s, stages=stages)


class _AsyncImageJobStore:
    """Bounded thread-safe serial-dispatcher async job registry for :8199 live step ProgressBar & safe cancel."""

    def __init__(self, engine: Any, dev_ctx_fn: Callable[[], Any], *, telemetry: Any = None) -> None:
        self._engine = engine
        self._dev_ctx_fn = dev_ctx_fn
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._sched_mod = _import_image_scheduler()
        img_state = (
            self._sched_mod.DEFAULT_SCHEDULER_STATE_DIR / "image_priority.json"
            if telemetry is not None and getattr(telemetry, "_path", None) is not None
            else None
        )
        self._sched = self._sched_mod.FairQueueScheduler(
            kind="image",
            telemetry=telemetry,
            arm_grace_s=self._sched_mod.DEFAULT_IMAGE_ARM_GRACE_S,
            handoff_grace_s=self._sched_mod.DEFAULT_IMAGE_HANDOFF_GRACE_S,
            state_path=img_state,
        )
        self._jobs: dict[str, dict[str, Any]] = {}
        self._sync_running: dict[str, Any] = {}
        self._sync_waiting: dict[str, Any] = {}
        self._sync_granted: set[str] = set()
        self._sync_cancel_events: dict[str, threading.Event] = {}
        self._errors_total = 0
        self._closed = False
        self._worker_th = threading.Thread(
            target=self._dispatch_loop, name="h3-img-dispatcher", daemon=True
        )
        self._worker_th.start()

    @property
    def scheduler(self) -> Any:
        return self._sched

    def _task_meta(self, req: dict[str, Any], max_steps: int) -> tuple[str, str | None]:
        sz = str(req.get("size") or "auto").strip()
        n = int(req.get("batch_n") or 1)
        refs = len(req.get("ref_imgs") or ())
        model_name = _normalize_image_model(req.get("model"))
        prefix = "tt-usdu-stills" if model_name == "tt_usdu_stills" else "image"
        parts = [prefix, sz, f"{max_steps}st"]
        if n > 1:
            parts.append(f"x{n}")
        if refs > 0:
            parts.append(f"{refs}ref")
        summary = self._sched_mod.clean_text(" ".join(parts), self._sched_mod.MAX_SUMMARY_CHARS) or prefix
        preview = self._sched_mod.clean_text(req.get("prompt"), self._sched_mod.MAX_PROMPT_PREVIEW_CHARS)
        return summary, preview

    def _task_recipe(self, req: dict[str, Any], max_steps: int) -> dict[str, Any]:
        raw_m = req.get("model")
        model_name = (
            _normalize_image_model(raw_m)
            if raw_m is not None
            else _normalize_image_model(getattr(self._engine, "model_name", None))
        )
        rec: dict[str, Any] = {
            "model": model_name,
            "steps": int(max_steps),
            "refs": len(req.get("ref_imgs") or ()),
            "batch_n": int(req.get("batch_n") or 1),
        }
        sz = str(req.get("size") or "")
        if "x" in sz:
            parts = sz.lower().split("x", 1)
            try:
                rec["width"], rec["height"] = int(parts[0]), int(parts[1])
            except ValueError:
                pass
        elif isinstance(req.get("width"), int) and isinstance(req.get("height"), int):
            rec["width"], rec["height"] = int(req["width"]), int(req["height"])
        return rec

    def _rec_to_work_locked(self, rec: dict[str, Any]) -> Any:
        return self._sched_mod.QueuedWork(
            work_id=str(rec["job_id"]),
            kind="image",
            tenant=str(rec.get("tenant") or self._sched_mod.OPERATOR),
            batch_id=rec.get("batch_id"),
            seq=int(rec.get("seq") or self._sched.seq_for(str(rec["job_id"]))),
            priority_num=float(rec.get("seq") or 0),
            atomic_group=rec.get("atomic_group"),
            resumable=False,
            created_ms=int(rec.get("created_ms") or 0) or None,
            source=rec.get("source"),
            summary=rec.get("summary"),
            prompt_preview=rec.get("prompt_preview"),
        )

    def track_sync_run(
        self,
        req: dict[str, Any],
        *,
        tenant: str | None = None,
        source: str | None = None,
        defer_dispatch: bool = False,
    ) -> _SyncImageRunTracker:
        return _SyncImageRunTracker(self, req, tenant=tenant, source=source, defer_dispatch=defer_dispatch)

    def _current_est_s(self, recipe: dict[str, Any] | None = None) -> float | None:
        if recipe is not None and hasattr(self._sched, "estimate_for_recipe"):
            return self._sched.estimate_for_recipe(recipe)
        return None

    def _mark_sync_dispatched(self, work: Any) -> None:
        # _dispatch_loop grants sync runs via FairQueueScheduler.pick_next(), which records dispatch once.
        _ = work

    def _begin_sync_run(
        self,
        req: dict[str, Any],
        *,
        tenant: str | None,
        source: str | None,
        defer_dispatch: bool = False,
    ) -> tuple[str, float | None, Any]:
        _ = defer_dispatch
        default_sigmas = getattr(self._engine, "pdd_sigmas", PDD_DEFAULT_SIGMAS)
        default_steps = max(1, len(default_sigmas) - 1)
        req_den = float(req.get("denoise", MAX_DENOISE))
        max_steps = (
            max(1, len(build_denoise_sigmas(default_sigmas, req_den)) - 1)
            if req_den < MAX_DENOISE
            else int(req.get("steps") or default_steps)
        )
        tn = self._sched_mod.validate_tag(tenant, "tenant") or self._sched_mod.OPERATOR
        src = self._sched_mod.validate_tag(source, "source") if isinstance(source, str) else "image-api"
        bid = req.get("batch_id")
        agrp = req.get("atomic_group")
        summary, preview = self._task_meta(req, max_steps)
        sync_id = f"sync_{uuid.uuid4().hex[:10]}"
        recipe = self._task_recipe(req, max_steps)
        aborted_closed = False
        aborted_cancelled = False
        need_exc_cancel = False
        exc_raised: BaseException | None = None
        with self._lock:
            if self._closed:
                raise ImageStoreClosedError("Image job store is closed / shutting down")
            est_s = self._current_est_s(recipe)
            now_ms = int(time.time() * 1000)
            q_depth = (
                sum(1 for r in self._jobs.values() if r["status"] in ("queued", "running", "cancelling"))
                + len(self._sync_running)
                + len(self._sync_waiting)
                + 1
            )
            seq = self._sched.note_enqueued(
                sync_id,
                tenant=tn,
                batch_id=bid,
                priority_num=float(q_depth),
                atomic_group=agrp,
                queue_depth=q_depth,
                source=src,
                summary=summary,
                prompt_preview=preview,
                created_ms=now_ms,
                recipe=recipe,
            )
            w = self._sched_mod.QueuedWork(
                work_id=sync_id,
                kind="image",
                tenant=tn,
                batch_id=bid,
                seq=seq,
                priority_num=float(seq),
                atomic_group=agrp,
                resumable=False,
                created_ms=now_ms,
                source=src,
                summary=summary,
                prompt_preview=preview,
            )
            cancel_ev = threading.Event()
            self._sync_waiting[sync_id] = w
            self._sync_cancel_events[sync_id] = cancel_ev
            self._cond.notify_all()
            try:
                while sync_id not in self._sync_granted and not self._closed and not cancel_ev.is_set():
                    self._cond.wait()
            except BaseException as exc:
                was_waiting = self._sync_waiting.pop(sync_id, None) is not None
                was_granted = sync_id in self._sync_granted
                if was_granted:
                    self._sync_granted.discard(sync_id)
                    self._sync_running.pop(sync_id, None)
                self._sync_cancel_events.pop(sync_id, None)
                self._cond.notify_all()
                need_exc_cancel = (was_waiting or was_granted) and not self._closed and not cancel_ev.is_set()
                exc_raised = exc
            if exc_raised is None:
                if sync_id in self._sync_granted:
                    self._sync_granted.discard(sync_id)
                    self._sync_waiting.pop(sync_id, None)
                elif self._closed:
                    self._sync_waiting.pop(sync_id, None)
                    self._sync_cancel_events.pop(sync_id, None)
                    aborted_closed = True
                elif cancel_ev.is_set():
                    self._sync_waiting.pop(sync_id, None)
                    self._sync_cancel_events.pop(sync_id, None)
                    aborted_cancelled = True
        if exc_raised is not None:
            if need_exc_cancel:
                self._sched.note_finished(sync_id, status="cancelled", est_s=est_s)
            raise exc_raised
        if aborted_closed:
            raise ImageStoreClosedError("Image job store is closed / shutting down")
        if aborted_cancelled:
            raise ImageJobCancelledError("Cancelled while queued")
        return sync_id, est_s, w

    def _end_sync_run(
        self,
        sync_id: str,
        *,
        status: str,
        est_s: float | None = None,
        error: str | None = None,
        stages: dict[str, float] | None = None,
    ) -> None:
        try:
            dram_mib = self._sched_mod.read_ready_dram_free_mib() if hasattr(self._sched_mod, "read_ready_dram_free_mib") else None
            self._sched.note_finished(sync_id, status=status, est_s=est_s, error=error, stages=stages, dram_free_mib=dram_mib)
        finally:
            with self._lock:
                self._sync_running.pop(sync_id, None)
                self._sync_granted.discard(sync_id)
                self._sync_cancel_events.pop(sync_id, None)
                self._cond.notify_all()

    def _dispatch_loop(self) -> None:
        while True:
            job_id: str | None = None
            with self._lock:
                while True:
                    if self._closed:
                        return
                    if self._sync_running:
                        self._cond.wait()
                        continue
                    pending_async = [
                        self._rec_to_work_locked(r)
                        for r in self._jobs.values()
                        if r["status"] == "queued" and r.get("req") is not None and not r["cancel_event"].is_set()
                    ]
                    pending_sync = [
                        w
                        for wid, w in self._sync_waiting.items()
                        if (ev := self._sync_cancel_events.get(wid)) is None or not ev.is_set()
                    ]
                    pending_w = pending_async + pending_sync
                    running_w = [
                        self._rec_to_work_locked(r)
                        for r in self._jobs.values()
                        if r["status"] in ("running", "cancelling")
                    ] + list(self._sync_running.values())
                    chosen, wake_s = self._sched.pick_next(pending_w, running_w)
                    if chosen is not None:
                        cid = chosen.work_id
                        if cid in self._sync_waiting:
                            w_sync = self._sync_waiting.pop(cid)
                            self._sync_running[cid] = w_sync
                            self._sync_granted.add(cid)
                            self._cond.notify_all()
                            continue
                        job_id = cid
                        rec = self._jobs.get(job_id)
                        if rec is not None and rec["status"] == "queued":
                            rec["status"] = "running"
                            rec["stage"] = "Waiting for cards"
                        break
                    self._cond.wait(timeout=wake_s)
            if job_id is not None:
                self._execute_one(job_id)
                with self._lock:
                    self._cond.notify_all()

    def _execute_one(self, job_id: str) -> None:
        est_s: float | None = None
        should_abort = False
        need_note_cancel = False
        with self._lock:
            r0 = self._jobs.get(job_id)
            if r0 is None:
                return
            est_s = self._current_est_s(r0.get("recipe"))
            cancel_ev: threading.Event = r0["cancel_event"]
            req: dict[str, Any] = r0["req"]
            if self._closed or cancel_ev.is_set() or r0["status"] in ("cancelled", "done", "failed") or req is None:
                should_abort = True
                was_live = r0["status"] in ("queued", "running", "cancelling")
                if was_live:
                    r0["status"] = "cancelled"
                    r0["stage"] = "Cancelled"
                    r0["finished_at"] = time.monotonic()
                    need_note_cancel = True
                r0["req"] = None
        if should_abort:
            if need_note_cancel:
                self._sched.note_finished(job_id, status="cancelled")
            return

        def _on_prog(st: int, mx: int, stage: str, img_i: int, n_tot: int) -> None:
            with self._lock:
                r = self._jobs.get(job_id)
                if r is None or r["status"] in ("cancelling", "cancelled", "done", "failed"):
                    return
                if r["status"] == "queued":
                    r["status"] = "running"
                eff_mx = max(1, int(mx))
                r["step"] = int(st)
                r["max_steps"] = eff_mx
                r["image_index"] = int(img_i)
                r["batch_count"] = int(n_tot)
                r["overall_max_steps"] = eff_mx * int(n_tot)
                new_overall = min(eff_mx * int(n_tot), (int(img_i) - 1) * eff_mx + int(st))
                r["overall_step"] = max(int(r.get("overall_step", 0)), new_overall)
                r["stage"] = str(stage)

        final_status = "error"
        final_error: str | None = None
        final_stages: dict[str, float] | None = None
        try:
            if cancel_ev.is_set():
                raise ImageJobCancelledError("Cancelled while queued")
            with self._dev_ctx_fn():
                if cancel_ev.is_set():
                    raise ImageJobCancelledError("Cancelled after lock acquisition")
                with self._lock:
                    r_run = self._jobs.get(job_id)
                    if r_run is not None and r_run["status"] == "queued":
                        r_run["status"] = "running"
                        r_run["stage"] = "Starting"
                data_items, timing = _run_image_batch_with_overlapped_png(
                    self._engine, req, on_progress=_on_prog, cancel_event=cancel_ev
                )
            payload_obj = {
                "created": int(time.time()),
                "data": data_items,
                "timing": timing,
            }
            approx_bytes = sum(len(d.get("b64_json", "")) for d in data_items)
            with self._lock:
                r = self._jobs.get(job_id)
                if r is not None:
                    if cancel_ev.is_set():
                        r["status"] = "cancelled"
                        r["stage"] = "Cancelled"
                        r["result_payload"] = None
                        r["result_bytes"] = 0
                    else:
                        final_status = "success"
                        final_stages = _image_timing_to_stages(timing)
                        r["status"] = "done"
                        r["stage"] = "Complete"
                        r["step"] = r["max_steps"]
                        r["image_index"] = r["batch_count"]
                        r["overall_step"] = r["overall_max_steps"]
                        r["timing"] = timing
                        r["result_payload"] = payload_obj
                        r["result_bytes"] = approx_bytes
                    r["req"] = None
                    r["finished_at"] = time.monotonic()
                    self._prune_locked(r["finished_at"], protect_job_id=job_id)
        except ImageJobCancelledError:
            final_status = "cancelled"
            with self._lock:
                r = self._jobs.get(job_id)
                if r is not None:
                    r["status"] = "cancelled"
                    r["stage"] = "Cancelled"
                    r["result_payload"] = None
                    r["result_bytes"] = 0
                    r["req"] = None
                    r["finished_at"] = time.monotonic()
                    self._prune_locked(r["finished_at"], protect_job_id=job_id)
        except Exception as exc:
            final_error = f"{type(exc).__name__}: {exc}"
            print(f"[h3-image-http] async job {job_id} ERROR: {exc}", flush=True)
            with self._lock:
                self._errors_total += 1
                r = self._jobs.get(job_id)
                if r is not None:
                    r["status"] = "cancelled" if cancel_ev.is_set() else "failed"
                    r["stage"] = "Cancelled" if cancel_ev.is_set() else "Failed"
                    r["error"] = f"{type(exc).__name__}: {exc}"
                    r["result_payload"] = None
                    r["result_bytes"] = 0
                    r["req"] = None
                    r["finished_at"] = time.monotonic()
                    self._prune_locked(r["finished_at"], protect_job_id=job_id)
        finally:
            dram_mib = self._sched_mod.read_ready_dram_free_mib() if hasattr(self._sched_mod, "read_ready_dram_free_mib") else None
            self._sched.note_finished(job_id, status=final_status, est_s=est_s, error=final_error, stages=final_stages, dram_free_mib=dram_mib)

    def close(self, timeout_s: float = IMAGE_DISPATCHER_CLOSE_TIMEOUT_S) -> None:
        drained_cancel_ids: list[str] = []
        with self._lock:
            if self._closed:
                return
            self._closed = True
            now = time.monotonic()
            for jid, r in self._jobs.items():
                if r["status"] not in ("done", "failed", "cancelled"):
                    r["cancel_event"].set()
                    if r["status"] == "queued":
                        r["status"] = "cancelled"
                        r["stage"] = "Cancelled"
                        r["finished_at"] = now
                        r["req"] = None
                        drained_cancel_ids.append(jid)
                    else:
                        r["status"] = "cancelling"
                        r["stage"] = "Cancelling"
                    r["result_payload"] = None
                    r["result_bytes"] = 0
            for sid in list(self._sync_waiting):
                self._sync_waiting.pop(sid, None)
                ev = self._sync_cancel_events.pop(sid, None)
                if ev is not None:
                    ev.set()
                drained_cancel_ids.append(sid)
            for sid in list(self._sync_granted):
                self._sync_granted.discard(sid)
                self._sync_running.pop(sid, None)
                ev = self._sync_cancel_events.pop(sid, None)
                if ev is not None:
                    ev.set()
                drained_cancel_ids.append(sid)
            self._cond.notify_all()
        if self._worker_th.is_alive():
            self._worker_th.join(timeout=float(timeout_s))
        for cid in drained_cancel_ids:
            try:
                self._sched.note_finished(cid, status="cancelled")
            except Exception:
                pass
        try:
            self._sched.telemetry.close()
        except Exception:
            pass

    def _prune_locked(self, now: float, *, protect_job_id: str | None = None) -> None:
        expired = [
            jid
            for jid, rec in self._jobs.items()
            if rec["status"] in ("done", "cancelled", "failed")
            and (now - float(rec.get("finished_at") or rec["created_at"])) > IMAGE_JOB_TTL_S
        ]
        for jid in expired:
            self._jobs.pop(jid, None)
        for rec in self._jobs.values():
            if rec.get("result_payload") is not None and rec.get("finished_at") is not None:
                if (now - float(rec["finished_at"])) > IMAGE_JOB_RESULT_TTL_S:
                    rec["result_payload"] = None
                    rec["result_bytes"] = 0
        # Enforce bounded total stored result bytes across completed jobs (never self-evict protect_job_id)
        total_res_bytes = sum(int(rec.get("result_bytes", 0)) for rec in self._jobs.values())
        if total_res_bytes > MAX_STORED_IMAGE_RESULT_BYTES:
            res_ids = sorted(
                (
                    jid
                    for jid, rec in self._jobs.items()
                    if jid != protect_job_id and rec.get("result_payload") is not None
                ),
                key=lambda jid: float(self._jobs[jid].get("finished_at") or self._jobs[jid]["created_at"]),
            )
            for jid in res_ids:
                if total_res_bytes <= MAX_STORED_IMAGE_RESULT_BYTES:
                    break
                r = self._jobs[jid]
                total_res_bytes -= int(r.get("result_bytes", 0))
                r["result_payload"] = None
                r["result_bytes"] = 0
        if len(self._jobs) > MAX_STORED_IMAGE_JOBS:
            done_ids = sorted(
                (
                    jid
                    for jid, rec in self._jobs.items()
                    if jid != protect_job_id and rec["status"] in ("done", "cancelled", "failed")
                ),
                key=lambda jid: float(self._jobs[jid]["created_at"]),
            )
            for jid in done_ids[: max(0, len(self._jobs) - MAX_STORED_IMAGE_JOBS)]:
                self._jobs.pop(jid, None)

    def metrics_snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._prune_locked(time.monotonic())
            active = [r for r in self._jobs.values() if r["status"] in ("queued", "running", "cancelling")]
            running = next((r for r in active if r["status"] in ("running", "cancelling")), None)
            sync_run_n = len(self._sync_running)
            sync_wait_n = sum(
                1
                for wid in self._sync_waiting
                if (ev := self._sync_cancel_events.get(wid)) is None or not ev.is_set()
            )
            if running is not None:
                stage = str(running["stage"])
            elif sync_run_n > 0:
                stage = "Sync render"
            elif active or sync_wait_n > 0:
                stage = "Queued"
            else:
                stage = "idle"
            return {
                "queue_depth": len(active) + sync_run_n + sync_wait_n,
                "active_job_stage": stage,
                "errors_total": int(self._errors_total),
            }

    def record_error(self) -> None:
        with self._lock:
            self._errors_total += 1

    def submit(self, req: dict[str, Any], *, tenant: str | None = None, source: str | None = None) -> tuple[str, dict[str, Any]]:
        now = time.monotonic()
        now_ms = int(time.time() * 1000)
        default_sigmas = getattr(self._engine, "pdd_sigmas", PDD_DEFAULT_SIGMAS)
        default_steps = max(1, len(default_sigmas) - 1)
        req_den = float(req.get("denoise", MAX_DENOISE))
        max_steps = (
            max(1, len(build_denoise_sigmas(default_sigmas, req_den)) - 1)
            if req_den < MAX_DENOISE
            else int(req["steps"] or default_steps)
        )
        batch_n = int(req["batch_n"])
        tn = self._sched_mod.validate_tag(tenant, "tenant") or self._sched_mod.OPERATOR
        src = self._sched_mod.validate_tag(source, "source") if isinstance(source, str) else "image-api"
        bid = req.get("batch_id")
        agrp = req.get("atomic_group")
        summary, preview = self._task_meta(req, max_steps)
        recipe = self._task_recipe(req, max_steps)
        with self._lock:
            if self._closed:
                raise ImageStoreClosedError("Image job store is closed / shutting down")
            self._prune_locked(now)
            active = sum(1 for rec in self._jobs.values() if rec["status"] in ("queued", "running", "cancelling"))
            if active >= MAX_ACTIVE_IMAGE_JOBS:
                raise RuntimeError(f"Too many active image jobs ({active} >= {MAX_ACTIVE_IMAGE_JOBS})")
            job_id = uuid.uuid4().hex[:JOB_ID_HEX_CHARS]
            cancel_ev = threading.Event()
            seq = self._sched.note_enqueued(
                job_id,
                tenant=tn,
                batch_id=bid,
                priority_num=float(active + 1),
                atomic_group=agrp,
                queue_depth=active + 1,
                source=src,
                summary=summary,
                prompt_preview=preview,
                created_ms=now_ms,
                recipe=recipe,
            )
            rec: dict[str, Any] = {
                "job_id": job_id,
                "status": "queued",
                "tenant": tn,
                "source": src,
                "summary": summary,
                "prompt_preview": preview,
                "recipe": recipe,
                "batch_id": bid,
                "atomic_group": agrp,
                "seq": seq,
                "step": 0,
                "max_steps": max_steps,
                "image_index": 1,
                "batch_count": batch_n,
                "overall_step": 0,
                "overall_max_steps": max_steps * batch_n,
                "stage": "Queued",
                "created_at": now,
                "created_ms": now_ms,
                "finished_at": None,
                "error": None,
                "timing": None,
                "result_payload": None,
                "result_bytes": 0,
                "cancel_event": cancel_ev,
                "req": req,
            }
            self._jobs[job_id] = rec
            self._cond.notify_all()
        return job_id, self.status(job_id) or {"ok": True, "job_id": job_id, "status": "queued"}

    def wake_dispatcher(self) -> None:
        with self._lock:
            self._cond.notify_all()

    def scheduler_snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        now_ms = int(time.time() * 1000)
        with self._lock:
            self._prune_locked(now)
            pending_recs = [r for r in self._jobs.values() if r["status"] == "queued" and not r["cancel_event"].is_set()]
            running_recs = [r for r in self._jobs.values() if r["status"] in ("running", "cancelling")]
            sync_wait_list = list(self._sync_waiting.values())
            pending_w = [self._rec_to_work_locked(r) for r in pending_recs] + sync_wait_list
            running_w = [self._rec_to_work_locked(r) for r in running_recs] + list(self._sync_running.values())
            wait_ages = [max(0.0, now - float(r["created_at"])) for r in pending_recs]
            wait_ages.extend(max(0.0, (now_ms - int(w.created_ms)) / 1000.0) for w in sync_wait_list if w.created_ms)
            oldest_age = max(wait_ages, default=0.0)
            has_prio_wait = self._sched.has_matching_priority(pending_w)
            est_s = float(getattr(self._engine, "_stats", {}).get("last_s") or 0.0)
        run_prog: dict[str, tuple[int, int, str]] = {}
        with self._lock:
            for r in self._jobs.values():
                if r["status"] in ("running", "cancelling"):
                    run_prog[str(r["job_id"])] = (
                        int(r.get("overall_step") or r.get("step") or 0),
                        int(r.get("overall_max_steps") or r.get("max_steps") or 0),
                        str(r.get("stage") or ""),
                    )
        view = self._sched.view(pending_w, running_w, {}, now_ms)
        if isinstance(view.get("now"), dict):
            rp = run_prog.get(str(view["now"].get("work_id") or ""))
            if rp is not None:
                st_i, mx_i, stg = rp
                if mx_i > 0:
                    view["now"]["step"] = st_i
                    view["now"]["max_steps"] = mx_i
                if stg:
                    view["now"]["stage"] = stg
        view["ok"] = True
        view["oldest_waiting_age_s"] = round(oldest_age, 1)
        view["has_priority_waiting"] = bool(has_prio_wait)
        view["last_image_s"] = round(est_s, 1) if est_s > 0 else None
        return view

    def cancel_if_present(self, job_id: str, *, actor: str, allowed_tenant: str | None = None) -> dict[str, Any]:
        jid = self._sched_mod.validate_tag(job_id, "work_id", required=True)
        act = self._sched_mod.validate_tag(actor, "actor", required=True)
        assert jid is not None and act is not None
        outcome = "already_absent"
        with self._lock:
            r = self._jobs.get(jid)
            if r is not None and r["status"] not in ("done", "failed", "cancelled"):
                if allowed_tenant is not None and r.get("tenant") != allowed_tenant:
                    raise self._sched_mod.SchedulerError("Cannot cancel another user's image job")
                if r["status"] == "queued":
                    r["cancel_event"].set()
                    r["status"] = "cancelled"
                    r["stage"] = "Cancelled"
                    r["finished_at"] = time.monotonic()
                    r["req"] = None
                    r["result_payload"] = None
                    r["result_bytes"] = 0
                    self._cond.notify_all()
                    outcome = "deleted_pending"
                else:
                    raise self._sched_mod.SchedulerError("Cannot stop a non-resumable image render in progress; waiting for it to finish")
            elif jid in self._sync_waiting:
                sw = self._sync_waiting[jid]
                if allowed_tenant is not None and sw.tenant != allowed_tenant:
                    raise self._sched_mod.SchedulerError("Cannot cancel another user's image job")
                self._sync_waiting.pop(jid, None)
                ev = self._sync_cancel_events.pop(jid, None)
                if ev is not None:
                    ev.set()
                self._cond.notify_all()
                outcome = "deleted_pending"
            elif jid in self._sync_running:
                sw = self._sync_running[jid]
                if allowed_tenant is not None and sw.tenant != allowed_tenant:
                    raise self._sched_mod.SchedulerError("Cannot cancel another user's image job")
                raise self._sched_mod.SchedulerError("Cannot stop a non-resumable image render in progress; waiting for it to finish")
        if outcome == "deleted_pending":
            self._sched.note_finished(jid, status="cancelled")
        self._sched.telemetry.record("cancel_job", actor=act, target={"kind": "image", "work_id": jid}, detail=outcome)
        return {"ok": True, "work_id": jid, "outcome": outcome}

    def status(self, job_id: str) -> dict[str, Any] | None:
        if not SAFE_IMAGE_JOB_ID_RE.match(job_id):
            return None
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now, protect_job_id=job_id)
            r = self._jobs.get(job_id)
            if r is None:
                return None
            elapsed = round((float(r["finished_at"]) if r["finished_at"] is not None else now) - float(r["created_at"]), ROUND_TIMING_DIGITS)
            return {
                "ok": True,
                "job_id": job_id,
                "status": r["status"],
                "step": int(r["step"]),
                "max_steps": int(r["max_steps"]),
                "image_index": int(r["image_index"]),
                "batch_count": int(r["batch_count"]),
                "overall_step": int(r["overall_step"]),
                "overall_max_steps": int(r["overall_max_steps"]),
                "stage": str(r["stage"]),
                "elapsed_s": elapsed,
                "error": r["error"],
                "timing": r["timing"],
            }

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        if not SAFE_IMAGE_JOB_ID_RE.match(job_id):
            return None
        cancelled_queued = False
        with self._lock:
            r = self._jobs.get(job_id)
            if r is None:
                return None
            if r["status"] not in ("done", "failed", "cancelled"):
                r["cancel_event"].set()
                if r["status"] == "queued":
                    r["status"] = "cancelled"
                    r["stage"] = "Cancelled"
                    r["finished_at"] = time.monotonic()
                    r["req"] = None
                    cancelled_queued = True
                    self._cond.notify_all()
                elif r["status"] == "running":
                    r["status"] = "cancelling"
                    r["stage"] = "Cancelling"
                r["result_payload"] = None
                r["result_bytes"] = 0
        if cancelled_queued:
            self._sched.note_finished(job_id, status="cancelled")
        return self.status(job_id)

    def peek_result(self, job_id: str) -> tuple[int, dict[str, Any]]:
        if not SAFE_IMAGE_JOB_ID_RE.match(job_id):
            return HTTP_BAD_REQUEST, {"ok": False, "error": "invalid job_id"}
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now, protect_job_id=job_id)
            r = self._jobs.get(job_id)
            if r is None:
                return HTTP_NOT_FOUND, {"ok": False, "error": "job not found"}
            st = r["status"]
            if st in ("queued", "running", "cancelling"):
                return HTTP_CONFLICT, {"ok": False, "error": f"job still {st}", "status": st}
            if st == "cancelled":
                return HTTP_GONE, {"ok": False, "error": "job was cancelled", "status": st}
            if st == "failed":
                return HTTP_INTERNAL_ERROR, {"ok": False, "error": r.get("error") or "job failed"}
            payload = r.get("result_payload")
            if payload is None:
                return HTTP_GONE, {"ok": False, "error": "result already consumed or expired"}
            return HTTP_OK, payload

    def consume_result(self, job_id: str) -> None:
        with self._lock:
            r = self._jobs.get(job_id)
            if r is not None:
                r["result_payload"] = None
                r["result_bytes"] = 0

    def pop_result(self, job_id: str) -> tuple[int, dict[str, Any]]:
        code, obj = self.peek_result(job_id)
        if code == HTTP_OK:
            self.consume_result(job_id)
        return code, obj


class _ReusableImageHTTPServer(ThreadingHTTPServer):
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


def start_image_http_background(
    engine: MiniMaxH3ImageEngine,
    host: str,
    port: int,
    device_lock: Any,
    *,
    prio: int = 1,
    dram_mode: str = "all_resident",
    metrics_provider: Callable[[], dict[str, Any]] | None = None,
) -> tuple[ThreadingHTTPServer, threading.Thread]:
    """Start OpenAI-compatible MiniMax-H3-Image HTTP server with async /v1/images/jobs, /v1/models & /metrics."""

    def _dev_ctx():
        if getattr(device_lock, "is_priority_lock", False):
            return device_lock.acquire(prio)
        return device_lock

    _sched_mod = _import_image_scheduler()
    _img_log_path = Path(os.environ.get("H3_IMAGE_EVENTS_LOG", str(_sched_mod.DEFAULT_SCHEDULER_STATE_DIR / "image_events.jsonl")))
    job_store = _AsyncImageJobStore(engine, _dev_ctx, telemetry=_sched_mod.TelemetryLog(_img_log_path))
    decode_sem = threading.BoundedSemaphore(HTTP_MAX_CONCURRENT_DECODES)
    _tenant_uids = _sched_mod.parse_tenant_uids(os.environ.get("H3_TENANT_UIDS"))
    _trusted_ips = _sched_mod.parse_trusted_ips(os.environ.get("H3_OPERATOR_IPS"))
    _owner_tok_path = Path(os.environ.get("H3_OWNER_TOKEN_FILE", str(DEFAULT_IMAGE_OWNER_TOKEN_FILE)))

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = HTTP_CONN_TIMEOUT_S

        def log_message(self, fmt, *args):
            # Suppress 200-OK journal spam from high-frequency /v1/images/scheduler & /health polling
            if len(args) >= 2 and str(args[1]) == str(HTTP_OK):
                req_line = str(args[0])
                if req_line.startswith(("GET /v1/images/scheduler ", "GET /v1/images/scheduler?", "GET /health ", "GET /health?")):
                    return
            print(f"[h3-image-http] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, code: int, payload: dict[str, Any], *, close: bool = False) -> bool:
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
                return True
            except (BrokenPipeError, ConnectionResetError, TimeoutError, socket.timeout, OSError):
                self.close_connection = True
                return False

        def _parse_content_length(self, *, allow_zero: bool = False) -> int | None:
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
                    HTTP_BAD_REQUEST, {"ok": False, "error": "conflicting duplicate Content-Length headers"}, close=True
                )
                return None
            length = next(iter(parsed)) if parsed else 0
            if (allow_zero and length < 0) or (not allow_zero and (length <= 0 or length > MAX_HTTP_BODY_BYTES)):
                self._send_json(
                    HTTP_BAD_REQUEST, {"ok": False, "error": f"invalid Content-Length {length}"}, close=True
                )
                return None
            return length

        def _read_request_body(self, max_bytes: int = MAX_HTTP_BODY_BYTES) -> tuple[bytes | None, str]:
            if self.headers.get("Transfer-Encoding"):
                self._send_json(
                    HTTP_BAD_REQUEST,
                    {"ok": False, "error": "chunked Transfer-Encoding is not supported; send Content-Length"},
                    close=True,
                )
                return None, ""
            length = self._parse_content_length(allow_zero=False)
            if length is None:
                return None, ""
            if length > max_bytes:
                self._send_json(
                    HTTP_PAYLOAD_TOO_LARGE,
                    {"ok": False, "error": f"payload too large ({length} > {max_bytes})"},
                    close=True,
                )
                return None, ""
            try:
                body = self.rfile.read(length)
            except (TimeoutError, socket.timeout, ConnectionResetError, BrokenPipeError, OSError):
                self.close_connection = True
                return None, ""
            if len(body) != length:
                self._send_json(
                    HTTP_BAD_REQUEST,
                    {"ok": False, "error": f"truncated request body ({len(body)}/{length} bytes)"},
                    close=True,
                )
                return None, ""
            return body, self.headers.get("Content-Type", "")

        def _engine_precision_fields(self) -> dict[str, Any]:
            dit = getattr(engine, "dit", None)
            vae_d = getattr(engine, "vae_dec", None)
            if callable(getattr(vae_d, "precision_summary", None)):
                vp = vae_d.precision_summary()
            else:
                vp = {
                    "hi_prec": bool(getattr(vae_d, "hi_prec", False)),
                    "bf16_act": bool(getattr(vae_d, "bf16_act", False)),
                    "hifi4": bool(getattr(vae_d, "hifi4_prec", False)),
                }
            return {
                "image_profile": getattr(dit, "profile", None) if dit is not None else None,
                "image_vae_hi_prec": vp["hi_prec"],
                "image_vae_bf16_act": vp["bf16_act"],
                "image_vae_hifi4": vp["hifi4"],
                "super_trace_enabled": bool(getattr(dit, "use_image_step_trace", False)) if dit is not None else False,
            }

        def do_GET(self):
            req_path = urllib.parse.urlsplit(self.path).path
            if req_path == "/health":
                self._send_json(
                    HTTP_OK,
                    {
                        "ok": True,
                        "service": "minimax-h3-image-4p150",
                        "model": PNG_META_MODEL_NAME,
                        "dram_mode": dram_mode,
                        "max_refs": MAX_REF_IMAGES,
                        "max_area": MAX_GENERATION_AREA,
                        "pdd_steps": len(engine.pdd_sigmas) - 1,
                        "requests": engine._stats["requests"],
                        "last_s": engine._stats["last_s"],
                        "ref_cache_entries": len(engine._ref_latent_lru),
                        "ref_cache_hits": engine._stats.get("ref_cache_hits", 0),
                        "ref_cache_misses": engine._stats.get("ref_cache_misses", 0),
                        "ref_nvme_hits": engine._stats.get("ref_nvme_hits", 0),
                        "busy": device_lock.locked(),
                        "queue_depth": job_store.metrics_snapshot()["queue_depth"],
                        **self._engine_precision_fields(),
                    },
                )
                return
            if req_path == "/v1/models":
                self._send_json(
                    HTTP_OK,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": PNG_META_MODEL_NAME,
                                "object": "model",
                                "created": MODEL_CREATED_EPOCH,
                                "owned_by": "minimax-h3-tt",
                                "max_refs": MAX_REF_IMAGES,
                                "max_area": MAX_GENERATION_AREA,
                                "pdd_steps": len(engine.pdd_sigmas) - 1,
                                "supports_batch": True,
                                "max_batch": MAX_BATCH_COUNT,
                                **self._engine_precision_fields(),
                            }
                        ],
                    },
                )
                return
            if req_path == "/metrics":
                extra = metrics_provider() if metrics_provider is not None else {}
                jm = job_store.metrics_snapshot()
                pcie, nvme = _passive_pcie_and_nvme_telemetry()
                eng_prec = self._engine_precision_fields()
                self._send_json(
                    HTTP_OK,
                    {
                        "ok": True,
                        "service": "minimax-h3-image-4p150",
                        "model": PNG_META_MODEL_NAME,
                        "dram_mode": dram_mode,
                        "active_ckpt": extra.get("active_ckpt"),
                        "active_profile": extra.get("active_profile"),
                        "pristine_hifi4": extra.get("pristine_hifi4"),
                        "video_vae_hi_prec": extra.get("video_vae_hi_prec"),
                        "image_profile": extra.get("image_profile") if extra.get("image_profile") is not None else eng_prec["image_profile"],
                        "image_vae_hi_prec": extra.get("image_vae_hi_prec") if extra.get("image_vae_hi_prec") is not None else eng_prec["image_vae_hi_prec"],
                        "image_vae_bf16_act": extra.get("image_vae_bf16_act") if extra.get("image_vae_bf16_act") is not None else eng_prec["image_vae_bf16_act"],
                        "image_vae_hifi4": extra.get("image_vae_hifi4") if extra.get("image_vae_hifi4") is not None else eng_prec["image_vae_hifi4"],
                        "super_trace_enabled": eng_prec["super_trace_enabled"],
                        "warmed_shapes": list(extra.get("warmed_shapes") or ()),
                        "dram_free_mib_per_card": extra.get("dram_free_mib_per_card"),
                        "fabric_pkt_bytes": extra.get("fabric_pkt_bytes"),
                        "alt_ckpt_materialized": extra.get("alt_ckpt_materialized"),
                        "alt_ckpt_materialize_s": extra.get("alt_ckpt_materialize_s"),
                        "warmup_elapsed_s": extra.get("warmup_elapsed_s"),
                        "uptime_s": extra.get("uptime_s"),
                        "dit_steps": extra.get("dit_steps"),
                        "mean_step_s": extra.get("mean_step_s"),
                        "vae_tiles": extra.get("vae_tiles"),
                        "ckpt_swaps": extra.get("ckpt_swaps"),
                        "max_temp_c": _passive_max_bh_temp_c(),
                        "edac_ue": _passive_edac_ue_total(),
                        **pcie,
                        "nvme_cache": nvme,
                        "busy": device_lock.locked(),
                        "queue_depth": jm["queue_depth"],
                        "active_job_stage": jm["active_job_stage"],
                        "requests": engine._stats["requests"],
                        "last_s": engine._stats["last_s"],
                        "ref_cache_entries": len(engine._ref_latent_lru),
                        "ref_cache_hits": engine._stats.get("ref_cache_hits", 0),
                        "ref_cache_misses": engine._stats.get("ref_cache_misses", 0),
                        "ref_nvme_hits": engine._stats.get("ref_nvme_hits", 0),
                        "errors_total": jm["errors_total"],
                    },
                )
                return
            if req_path == "/v1/images/scheduler":
                uid = _sched_mod.peer_uid(self.client_address, self.connection.getsockname()[:2])
                if uid != os.getuid() and not _verify_image_owner_token(_owner_tok_path, self.headers.get(IMAGE_OWNER_TOKEN_HEADER)):
                    self._send_json(HTTP_FORBIDDEN, {"ok": False, "error": "forbidden"})
                    return
                self._send_json(HTTP_OK, job_store.scheduler_snapshot())
                return
            if req_path.startswith("/v1/images/jobs/"):
                rest = req_path[len("/v1/images/jobs/") :]
                if rest.endswith("/result"):
                    jid = rest[: -len("/result")]
                    code, obj = job_store.peek_result(jid)
                    sent_ok = self._send_json(code, obj)
                    if sent_ok and code == HTTP_OK:
                        job_store.consume_result(jid)
                    return
                if not SAFE_IMAGE_JOB_ID_RE.match(rest):
                    self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": "invalid job_id"})
                    return
                st = job_store.status(rest)
                if st is None:
                    self._send_json(HTTP_NOT_FOUND, {"ok": False, "error": "job not found"})
                    return
                self._send_json(HTTP_OK, st)
                return
            self._send_json(HTTP_NOT_FOUND, {"ok": False, "error": f"unknown path {req_path}"})

        def do_POST(self):
            req_path = urllib.parse.urlsplit(self.path).path
            if req_path.startswith("/v1/images/jobs/") and req_path.endswith("/cancel"):
                jid = req_path[len("/v1/images/jobs/") : -len("/cancel")]
                if not SAFE_IMAGE_JOB_ID_RE.match(jid):
                    self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": "invalid job_id"}, close=True)
                    return
                if self.headers.get("Transfer-Encoding"):
                    self._send_json(
                        HTTP_BAD_REQUEST,
                        {"ok": False, "error": "chunked Transfer-Encoding is not supported"},
                        close=True,
                    )
                    return
                clen = self._parse_content_length(allow_zero=True)
                if clen is None:
                    return
                try:
                    if 0 < clen <= CANCEL_DRAIN_MAX_BYTES:
                        self.rfile.read(clen)
                    elif clen > CANCEL_DRAIN_MAX_BYTES:
                        self.close_connection = True
                except OSError:
                    self.close_connection = True
                st = job_store.cancel(jid)
                if st is None:
                    self._send_json(HTTP_NOT_FOUND, {"ok": False, "error": "job not found"}, close=bool(self.close_connection))
                    return
                self._send_json(HTTP_OK, st, close=bool(self.close_connection))
                return

            if req_path == "/v1/images/scheduler":
                uid = _sched_mod.peer_uid(self.client_address, self.connection.getsockname()[:2])
                if uid != os.getuid() and not _verify_image_owner_token(_owner_tok_path, self.headers.get(IMAGE_OWNER_TOKEN_HEADER)):
                    self._send_json(HTTP_FORBIDDEN, {"ok": False, "error": "forbidden"}, close=True)
                    return
                raw_b, _ct = self._read_request_body(max_bytes=IMAGE_SCHEDULER_BODY_MAX_BYTES)
                if raw_b is None:
                    return
                try:
                    payload = json.loads(raw_b.decode("utf-8"))
                    if not isinstance(payload, dict):
                        raise _sched_mod.BadSchedulerInputError("body must be JSON object")
                    action = str(payload.get("action") or "").strip().lower()
                    actor = str(payload.get("actor") or _sched_mod.OPERATOR)
                    if action == "priority":
                        prio_kw: dict[str, Any] = {
                            "target_tenant": payload.get("target_tenant"),
                            "target_batch": payload.get("target_batch"),
                            "mode": str(payload.get("mode") or "cap"),
                            "ratio": payload.get("ratio"),
                            "arm_grace_s": payload.get("arm_grace_s"),
                            "handoff_grace_s": payload.get("handoff_grace_s"),
                            "order_id": payload.get("order_id"),
                        }
                        if "cap" in payload:
                            prio_kw["cap"] = payload["cap"]
                        job_store.scheduler.push_priority(actor, **prio_kw)
                        job_store.wake_dispatcher()
                    elif action == "clear":
                        job_store.scheduler.clear_priority(actor, order_id=payload.get("order_id"))
                        job_store.wake_dispatcher()
                    elif action == "hold":
                        job_store.scheduler.set_external_hold(
                            payload.get("hold_s", 0.0),
                            mode=str(payload.get("mode") or "non_priority"),
                            reason=str(payload.get("reason") or ""),
                            actor=actor,
                        )
                        job_store.wake_dispatcher()
                    elif action == "cancel_if_present":
                        res = job_store.cancel_if_present(
                            str(payload.get("work_id") or ""),
                            actor=actor,
                            allowed_tenant=payload.get("allowed_tenant"),
                        )
                        snap = job_store.scheduler_snapshot()
                        snap["cancel"] = res
                        self._send_json(HTTP_OK, snap)
                        return
                    else:
                        raise _sched_mod.BadSchedulerInputError(f"unknown action {action!r}")
                except (_sched_mod.BadSchedulerInputError, ValueError) as exc:
                    code = HTTP_CONFLICT if isinstance(exc, _sched_mod.SchedulerError) else HTTP_BAD_REQUEST
                    self._send_json(code, {"ok": False, "error": str(exc)})
                    return
                self._send_json(HTTP_OK, job_store.scheduler_snapshot())
                return

            if req_path == "/v1/images/jobs":
                if not decode_sem.acquire(blocking=False):
                    self._send_json(
                        HTTP_TOO_MANY_REQUESTS,
                        {"ok": False, "error": "too many concurrent image decode requests; retry shortly"},
                        close=True,
                    )
                    return
                try:
                    body, ct = self._read_request_body()
                    if body is None:
                        return
                    req = _parse_image_http_request(ct, body, req_path)
                    uid = _sched_mod.peer_uid(self.client_address, self.connection.getsockname()[:2])
                    tok_ok = _verify_image_owner_token(_owner_tok_path, self.headers.get(IMAGE_OWNER_TOKEN_HEADER))
                    req_tenant, req_source = _sched_mod.resolve_caller_attribution(
                        uid=uid,
                        my_uid=os.getuid(),
                        tenant_uids=_tenant_uids,
                        owner_token_valid=tok_ok,
                        client_ip=str(self.client_address[0]) if self.client_address else None,
                        trusted_ips=_trusted_ips,
                        hdr_tenant=self.headers.get(_sched_mod.H3_TENANT_HEADER),
                        hdr_source=self.headers.get(_sched_mod.H3_SOURCE_HEADER),
                        default_local_source="image-api",
                        default_remote_source="lan-client",
                    )
                    _jid, st = job_store.submit(req, tenant=req_tenant, source=req_source)
                except ValueError as exc:
                    self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": str(exc)})
                    return
                except ImageStoreClosedError as exc:
                    self._send_json(HTTP_SERVICE_UNAVAILABLE, {"ok": False, "error": str(exc)}, close=True)
                    return
                except RuntimeError as exc:
                    self._send_json(HTTP_TOO_MANY_REQUESTS, {"ok": False, "error": str(exc)})
                    return
                except Exception as exc:
                    job_store.record_error()
                    self._send_json(HTTP_INTERNAL_ERROR, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
                    return
                finally:
                    decode_sem.release()
                self._send_json(HTTP_ACCEPTED, st)
                return

            if req_path not in ("/v1/images/generations", "/v1/images/edits"):
                self._send_json(HTTP_NOT_FOUND, {"ok": False, "error": f"unknown path {req_path}"}, close=True)
                return
            if not decode_sem.acquire(blocking=False):
                self._send_json(
                    HTTP_TOO_MANY_REQUESTS,
                    {"ok": False, "error": "too many concurrent image decode requests; retry shortly"},
                    close=True,
                )
                return
            try:
                body, ct = self._read_request_body()
                if body is None:
                    return
                req = _parse_image_http_request(ct, body, req_path)
            except ImageStoreClosedError as exc:
                self._send_json(HTTP_SERVICE_UNAVAILABLE, {"ok": False, "error": str(exc)}, close=True)
                return
            except ValueError as exc:
                self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": str(exc)})
                return
            except Exception as exc:
                job_store.record_error()
                self._send_json(HTTP_INTERNAL_ERROR, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
                return
            finally:
                decode_sem.release()
            uid_s = _sched_mod.peer_uid(self.client_address, self.connection.getsockname()[:2])
            tok_s = _verify_image_owner_token(_owner_tok_path, self.headers.get(IMAGE_OWNER_TOKEN_HEADER))
            sync_tenant, sync_source = _sched_mod.resolve_caller_attribution(
                uid=uid_s,
                my_uid=os.getuid(),
                tenant_uids=_tenant_uids,
                owner_token_valid=tok_s,
                client_ip=str(self.client_address[0]) if self.client_address else None,
                trusted_ips=_trusted_ips,
                hdr_tenant=self.headers.get(_sched_mod.H3_TENANT_HEADER),
                hdr_source=self.headers.get(_sched_mod.H3_SOURCE_HEADER),
                default_local_source="image-api",
                default_remote_source="lan-client",
            )
            try:
                with job_store.track_sync_run(req, tenant=sync_tenant, source=sync_source, defer_dispatch=True) as sync_tr:
                    with _dev_ctx():
                        sync_tr.mark_dispatched()
                        data_items, timing = _run_image_batch_with_overlapped_png(engine, req)
                        sync_tr.set_timing(timing)
                print(
                    f"[h3-image-http] {req_path} {timing['out_size']} n={req['batch_n']} refs={timing['n_refs']} "
                    f"S={timing['S']} total={timing['total_s']:.2f}s "
                    f"(qwen={timing['qwen_s']:.2f} ref_enc={timing['ref_enc_s']:.2f} "
                    f"tr={timing['refiner_s']:.2f} dit={timing['dit_s']:.2f} "
                    f"vae={timing['vae_s']:.2f} png={timing['png_s']:.2f})",
                    flush=True,
                )
                self._send_json(
                    HTTP_OK,
                    {
                        "created": int(time.time()),
                        "data": data_items,
                        "timing": timing,
                    },
                )
            except ImageStoreClosedError as exc:
                self._send_json(HTTP_SERVICE_UNAVAILABLE, {"ok": False, "error": str(exc)}, close=True)
                return
            except ImageJobCancelledError as exc:
                self._send_json(HTTP_CONFLICT, {"ok": False, "error": str(exc)})
                return
            except ValueError as exc:
                self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": str(exc)})
            except Exception as exc:
                job_store.record_error()
                self._send_json(HTTP_INTERNAL_ERROR, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    srv = _ReusableImageHTTPServer((host, port), Handler)
    srv.job_store = job_store  # type: ignore[attr-defined]
    th = threading.Thread(target=srv.serve_forever, name="h3-image-http", daemon=True)
    th.start()
    return srv, th
