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
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from email.parser import BytesParser
from email.policy import default as email_policy_default
import hashlib
import io
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
from PIL import Image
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
REF_LATENT_LRU_MAX = 64
REF_PREP_LRU_MAX = 64
QWEN_ENCODE_LRU_MAX = 8
REF_HASH_BYTES = 16
REF_PREP_WORKERS = 4
IMAGE_MULTIREF_MAX_AREA = 1024 * 1024
HTTP_OK = 200
HTTP_BAD_REQUEST = 400
HTTP_NOT_FOUND = 404
HTTP_INTERNAL_ERROR = 500
ROUND_TIMING_DIGITS = 4
MIN_TILE_DIM = 256
MAX_SIDE_PX = 8192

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
    """Exact mirror of ComfyUI nodes_minimax_h3._size_short_edge."""
    short = min(int(width), int(height))
    if short <= 0:
        raise ValueError(f"image dimensions must be positive, got {width}x{height}")
    scale = min(max(short, int(low)), int(high)) / float(short)
    out_w = max(CANVAS_MULTIPLE, round(width * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    out_h = max(CANVAS_MULTIPLE, round(height * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    return int(out_w), int(out_h)


def size_within_area(width: int, height: int, max_pixels: int = IMAGE_MULTIREF_MAX_AREA) -> tuple[int, int]:
    """Cap reference area to <= max_pixels (/32 snapped) without upscaling smaller images (matches upstream 1 MP vision budget)."""
    w_i, h_i = int(width), int(height)
    if w_i <= 0 or h_i <= 0:
        raise ValueError(f"image dimensions must be positive, got {width}x{height}")
    scale = min(1.0, math.sqrt(float(max_pixels) / float(w_i * h_i)))
    out_w = max(CANVAS_MULTIPLE, round(w_i * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    out_h = max(CANVAS_MULTIPLE, round(h_i * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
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
        scale = math.sqrt(min_area / float(tw * th))
        gen_w = max(CANVAS_MULTIPLE, round(tw * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        gen_h = max(CANVAS_MULTIPLE, round(th * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        while gen_w * gen_h > MAX_GENERATION_AREA and gen_w > CANVAS_MULTIPLE and gen_h > CANVAS_MULTIPLE:
            gen_w = max(CANVAS_MULTIPLE, gen_w - CANVAS_MULTIPLE)
            gen_h = max(CANVAS_MULTIPLE, gen_h - CANVAS_MULTIPLE)
    else:
        gen_w = max(CANVAS_MULTIPLE, round(tw / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        gen_h = max(CANVAS_MULTIPLE, round(th / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        if gen_w * gen_h > MAX_GENERATION_AREA:
            gen_w = max(CANVAS_MULTIPLE, (tw // CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            gen_h = max(CANVAS_MULTIPLE, (th // CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    return int(gen_w), int(gen_h), int(tw), int(th)


def validate_ref_count(n_refs: int) -> None:
    if int(n_refs) < 0 or int(n_refs) > MAX_REF_IMAGES:
        raise ValueError(f"MiniMax-H3-Image supports 0..{MAX_REF_IMAGES} reference images, got {n_refs}")


def validate_pdd_steps(steps: int) -> int:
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
    best_p16 = float("inf")
    for idx in range(retries + 1):
        seed_i = fg.derive_retry_seed(int(initial_seed), idx)
        png_bytes, rgb_u8, timing = render_fn(seed_i)
        rep = fg.evaluate_frames(rgb_u8[None, ...], thresholds=img_thresholds)
        p16_f = float(rep.max_p16)
        att = {
            "attempt": idx + 1,
            "seed": seed_i,
            "passed": bool(rep.passed),
            "max_p16": round(p16_f, ROUND_TIMING_DIGITS),
            "max_p8": round(float(rep.max_p8), ROUND_TIMING_DIGITS),
            "failures": list(rep.failures),
        }
        attempts.append(att)
        if p16_f < best_p16 or not best_png:
            best_p16 = p16_f
            best_png, best_timing, best_att = png_bytes, timing, att
        if rep.passed:
            timing["quality_gate"] = {
                "enabled": True,
                "passed": True,
                "attempts": len(attempts),
                "chosen_seed": seed_i,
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


def encode_png_fast(rgb_u8: np.ndarray, *, fast: bool = True) -> bytes:
    """Encode HxWx3 uint8 RGB via Rust h3_fast_media fdeflate (15x faster) with PIL fallback."""
    arr = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    h, w, _c = arr.shape
    fm = _try_fast_media()
    if fm is not None and callable(getattr(fm, "encode_png_rgb_ptr", None)):
        return bytes(fm.encode_png_rgb_ptr(int(arr.ctypes.data), int(arr.nbytes), int(w), int(h), bool(fast)))
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG", compress_level=1 if fast else 6)
    return buf.getvalue()


def _pil_resize_rgb(img: Image.Image, target_wh: tuple[int, int]) -> Image.Image:
    rgb = img.convert("RGB")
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
) -> torch.Tensor:
    """Unpatchify + exact overlap-blend decoded Image VAE tiles -> [3, height, width] FP32 raw pixels."""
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
            tile_lat_hw,
            tile_lat_hw,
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
            raw_t = outs_packed[i * n_cols + j, : tile_lat_hw * tile_lat_hw].float()
            tile = (
                raw_t.view(1, 1, tile_lat_hw, tile_lat_hw, RGB_CHANNELS, 1, VAE_RATIO, VAE_RATIO)
                .permute(*UNPATCH_PERMUTE_ORDER)
                .reshape(1, RGB_CHANNELS, 1, tile_lat_hw * VAE_RATIO, tile_lat_hw * VAE_RATIO)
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
        self._ref_latent_lru: OrderedDict[bytes, torch.Tensor] = OrderedDict()
        self._ref_prep_lru: OrderedDict[tuple[bytes, tuple[int, int], tuple[int, int]], dict[str, Any]] = OrderedDict()
        self._qwen_encode_lru: OrderedDict[bytes, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self._vae_rope_cache: dict[tuple[int, int], torch.Tensor] = {}
        self._dit_rope_cache: OrderedDict[tuple, tuple[torch.Tensor, str]] = OrderedDict()
        self._stats = {"requests": 0, "last_s": 0.0, "ref_cache_hits": 0}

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
    ) -> list[dict[str, Any]]:
        """Single-pass parallel ref prep with raw-bytes LRU: 0 warm PIL resizes & shared vision/VAE arrays when shapes match."""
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

        def _prep_one(item: tuple[int, Image.Image]) -> tuple[tuple[bytes, tuple[int, int], tuple[int, int]], dict[str, Any], bool]:
            idx_i, img_i = item
            rgb_src = img_i if img_i.mode == "RGB" else img_i.convert("RGB")
            w_s, h_s = rgb_src.size
            vae_wh = resolve_ref_target_wh(w_s, h_s, n_refs, ref_max_short_edge=ov)
            vis_wh = vae_wh if compact_area else size_short_edge(w_s, h_s, IMAGE_REF_SHORT_EDGE, IMAGE_REF_SHORT_EDGE)
            raw_h = hashlib.blake2b(digest_size=REF_HASH_BYTES)
            raw_h.update(w_s.to_bytes(2, "little") + h_s.to_bytes(2, "little"))
            raw_h.update(rgb_src.tobytes())
            cache_k = (raw_h.digest(), vis_wh, vae_wh)
            hit = prep_lru.get(cache_k)
            if hit is not None:
                return cache_k, {"idx": idx_i, **hit}, True
            vis_arr = np.asarray(_pil_resize_rgb(rgb_src, vis_wh), dtype=np.uint8)
            vis_key = (
                hashlib.blake2b(vis_arr.tobytes(), digest_size=REF_HASH_BYTES).digest()
                + vis_wh[0].to_bytes(2, "little")
                + vis_wh[1].to_bytes(2, "little")
            )
            if vae_wh == vis_wh:
                vae_arr, vae_key = vis_arr, vis_key
            else:
                vae_arr = np.asarray(_pil_resize_rgb(rgb_src, vae_wh), dtype=np.uint8)
                vae_key = (
                    hashlib.blake2b(vae_arr.tobytes(), digest_size=REF_HASH_BYTES).digest()
                    + vae_wh[0].to_bytes(2, "little")
                    + vae_wh[1].to_bytes(2, "little")
                )
            payload = {
                "vis_wh": vis_wh,
                "vae_wh": vae_wh,
                "vis_arr": vis_arr,
                "vae_arr": vae_arr,
                "vis_key": vis_key,
                "vae_key": vae_key,
            }
            return cache_k, {"idx": idx_i, **payload}, False

        if n_refs > 1:
            with ThreadPoolExecutor(max_workers=min(REF_PREP_WORKERS, n_refs)) as pool:
                raw_results = list(pool.map(_prep_one, enumerate(pil_images)))
        else:
            raw_results = [_prep_one((0, pil_images[0]))]

        out: list[dict[str, Any]] = []
        for cache_k, entry, was_hit in raw_results:
            if was_hit and cache_k in prep_lru:
                prep_lru.move_to_end(cache_k)
            else:
                prep_lru[cache_k] = {k: v for k, v in entry.items() if k != "idx"}
                while len(prep_lru) > REF_PREP_LRU_MAX:
                    prep_lru.popitem(last=False)
            out.append(entry)
        return out

    def encode_ref_images_batched(
        self,
        pil_images: list[Image.Image],
        *,
        ref_max_short_edge: int = 0,
        _prepped: list[dict[str, Any]] | None = None,
    ) -> list[torch.Tensor]:
        """Encode 1..16 reference images via shared DP=4 H3FastVAEEncoder with host-RAM BLAKE2b LRU."""
        if not pil_images:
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
            else self._prepare_ref_images(pil_images, ref_max_short_edge=ref_max_short_edge)
        )

        for entry in prepped:
            idx = entry["idx"]
            h_key = entry["vae_key"]
            cached = self._ref_latent_lru.get(h_key)
            if cached is not None:
                self._ref_latent_lru.move_to_end(h_key)
                self._stats["ref_cache_hits"] += 1
                results[idx] = cached
                continue
            pix = torch.from_numpy(entry["vae_arr"].copy()).float().permute(2, 0, 1).unsqueeze(0).unsqueeze(2) / PIXEL_U8_MAX
            x_norm = (pix - mean_5d) / std_5d  # [1, 3, 1, H, W]
            h_px, w_px = int(x_norm.shape[-2]), int(x_norm.shape[-1])
            y_idx, y_len, y_ov = split_vae_tiles(h_px)
            x_idx, x_len, x_ov = split_vae_tiles(w_px)
            t_start = len(all_tiles)
            for i_pos, i_len in zip(y_idx, y_len):
                for j_pos, j_len in zip(x_idx, x_len):
                    all_tiles.append(x_norm[..., i_pos : i_pos + i_len, j_pos : j_pos + j_len].to(torch.bfloat16).contiguous())
            miss_specs.append({
                "idx": idx,
                "h_key": h_key,
                "t_start": t_start,
                "t_end": len(all_tiles),
                "y_idx": y_idx,
                "y_ov": y_ov,
                "x_idx": x_idx,
                "x_ov": x_ov,
            })

        if all_tiles:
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
                results[sp["idx"]] = z_norm

        return [r for r in results if r is not None]

    def release_all_traces(self, *, include_dit: bool = True) -> None:
        """Atomically release active VAE/Qwen/DiT traces before cross-engine allocations (0 allocator.cpp:142)."""
        comps = (self.dit, self.vae_dec, self.qwen) if include_dit else (self.vae_dec, self.qwen)
        for comp in comps:
            rel = getattr(comp, "release_traces", None)
            if callable(rel):
                rel()

    def decode_image_latent(self, z_norm: torch.Tensor) -> np.ndarray:
        """Decode [1, 24, 1, lat_h, lat_w] normalized latent via DP=4 24L 2D Image VAE -> HxWx3 uint8 RGB."""
        rel_q = getattr(self.qwen, "release_traces", None)
        if callable(rel_q):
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
        raw_chw = stitch_image_vae_tiles(outs_packed, y_idx, y_ov, x_idx, x_ov, height, width, tile_lat_hw=tile_lh)
        pix_chw = (raw_chw * self.pixel_std + self.pixel_mean).clamp_(0.0, 1.0)
        return (pix_chw.permute(1, 2, 0).mul_(PIXEL_U8_MAX).round_().to(torch.uint8).contiguous().numpy())

    def generate(
        self,
        prompt: str,
        *,
        size: str | None = None,
        ref_images: list[Image.Image] | None = None,
        seed: int = DEFAULT_SEED,
        steps: int | None = None,
        min_generation_area: int = DEFAULT_MIN_GENERATION_AREA,
        fast_png: bool = True,
        ref_max_short_edge: int = 0,
        quality_gate: bool = False,
        max_retries: int = MAX_QUALITY_GATE_RETRIES,
    ) -> tuple[bytes, dict[str, Any]]:
        """Run full 4x P150 MiniMax-H3-Image generation (T2I or 1..16-ref edit) -> (png_bytes, timing_dict)."""
        if quality_gate:
            return run_image_with_quality_gate(
                lambda s_i: self._generate_once(
                    prompt,
                    size=size,
                    ref_images=ref_images,
                    seed=s_i,
                    steps=steps,
                    min_generation_area=min_generation_area,
                    fast_png=fast_png,
                    ref_max_short_edge=ref_max_short_edge,
                ),
                initial_seed=int(seed),
                max_retries=max_retries,
            )
        png_bytes, _rgb, timing = self._generate_once(
            prompt,
            size=size,
            ref_images=ref_images,
            seed=seed,
            steps=steps,
            min_generation_area=min_generation_area,
            fast_png=fast_png,
            ref_max_short_edge=ref_max_short_edge,
        )
        return png_bytes, timing

    def _generate_once(
        self,
        prompt: str,
        *,
        size: str | None = None,
        ref_images: list[Image.Image] | None = None,
        seed: int = DEFAULT_SEED,
        steps: int | None = None,
        min_generation_area: int = DEFAULT_MIN_GENERATION_AREA,
        fast_png: bool = True,
        ref_max_short_edge: int = 0,
    ) -> tuple[bytes, np.ndarray, dict[str, Any]]:
        """Single-seed MiniMax-H3-Image pass returning (png_bytes, rgb_u8, timing_dict)."""
        t_all0 = time.perf_counter()
        self.release_all_traces()
        refs_in = list(ref_images or ())
        validate_ref_count(len(refs_in))
        eff_ref_max = resolve_ref_vae_max_short_edge(len(refs_in), ref_max_short_edge)

        fallback_sz = None
        if refs_in and not size:
            fallback_sz = size_short_edge(refs_in[0].width, refs_in[0].height, IMAGE_REF_SHORT_EDGE, eff_ref_max)
        gen_w, gen_h, target_w, target_h = resolve_generation_size(
            size, fallback_size=fallback_sz, min_generation_area=min_generation_area
        )

        # 1. Single-pass parallel ref prep + Qwen3-VL-32B conditioning (0 warm PIL resizes!)
        t_q0 = time.perf_counter()
        q_hasher = hashlib.blake2b(digest_size=REF_HASH_BYTES)
        q_hasher.update(IMAGE_PICTURE_LABEL.encode("utf-8"))
        q_hasher.update(b"\x00")
        q_hasher.update(prompt.encode("utf-8"))
        prepped_refs = self._prepare_ref_images(refs_in, ref_max_short_edge=ref_max_short_edge) if refs_in else []
        for entry in prepped_refs:
            q_hasher.update(entry["vis_key"])
        q_key = q_hasher.digest()
        q_cached = self._qwen_encode_lru.get(q_key)
        txt_refined_cached: torch.Tensor | None = None
        if q_cached is not None:
            self._qwen_encode_lru.move_to_end(q_key)
            cond_raw, text_tags, txt_refined_cached = q_cached
        else:
            vision_tensors = (
                [torch.from_numpy(entry["vis_arr"].copy()).unsqueeze(0) for entry in prepped_refs]
                if prepped_refs
                else None
            )
            q_res = self.qwen.encode(prompt, images=vision_tensors, picture_label=IMAGE_PICTURE_LABEL)
            cond_raw = q_res["cond"].detach().cpu().contiguous()  # [1, L_txt, 5120] bf16
            text_tags = q_res["minimax_token_tags"].detach().cpu().contiguous()  # [L_txt] long
        t_qwen = time.perf_counter() - t_q0

        # 2. DP=4 VAE Encode of 1..16 reference images (reuses prepped arrays -> 0 duplicate PIL resize!)
        t_enc0 = time.perf_counter()
        ref_latents = self.encode_ref_images_batched(
            refs_in, ref_max_short_edge=ref_max_short_edge, _prepped=prepped_refs
        )
        t_ref_enc = time.perf_counter() - t_enc0

        # Ensure Image DiT weights are resident (Mode B swap hook if active, 0.00s in Mode A)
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
        x = torch.randn((1, LATENT_CHANNELS, 1, lat_h, lat_w), generator=gen_x, dtype=torch.float32)

        sigmas = list(self.pdd_sigmas)
        if steps is not None:
            n_st = validate_pdd_steps(steps)
            if n_st != len(sigmas) - 1:
                sigmas = [float(sigmas[round(i * (len(sigmas) - 1) / n_st)]) for i in range(n_st)] + [0.0]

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
        t_dit0 = time.perf_counter()
        step_times: list[float] = []
        n_steps = len(sigmas) - 1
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

        uniform_layout = (
            n_steps > 0
            and all(ms == step_mod_segs[0] for ms in step_mod_segs)
            and all(vr == step_v_rows[0] for vr in step_v_rows)
            and all(int(te.shape[0]) == int(step_t_embs[0].shape[0]) for te in step_t_embs)
            and callable(getattr(self.dit, "run_image_pdd_loop", None))
        )
        if uniform_layout:
            n_rows = int(step_t_embs[0].shape[0]) * MOD_ROWS_PER_TIMESTEP
            self.dit.set_context(rope_table, step_mod_segs[0], n_rows, s_tot, rope_hash=r_hash)
            self.dit.set_oncard({"kinds": segments, "final": [[va, vb, step_v_rows[0]]], "ref_meta": ref_meta}, s_tot)
            x_pad = torch.nn.functional.pad(x, (0, pad_w - lat_w, 0, pad_h - lat_h)) if (pad_h > lat_h or pad_w > lat_w) else x
            v_final, step_times = self.dit.run_image_pdd_loop(
                txt_refined,
                patchify_image(x_pad),
                sigmas,
                step_t_embs,
                cond_rows=cond_rows,
                txt_key=txt_digest,
            )
            x = unpatchify_image(v_final, pad_h, pad_w)[:, :, :, :lat_h, :lat_w]
        else:
            for s_idx in range(n_steps):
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
        t_dit = time.perf_counter() - t_dit0

        # 6. DP=4 24L Image VAE Decode + Optional LANCZOS resize + Rust fdeflate PNG
        t_vae0 = time.perf_counter()
        rgb_u8 = self.decode_image_latent(x)
        t_vae = time.perf_counter() - t_vae0

        t_png0 = time.perf_counter()
        if (gen_w, gen_h) != (target_w, target_h):
            rgb_u8 = np.asarray(Image.fromarray(rgb_u8, mode="RGB").resize((target_w, target_h), Image.LANCZOS), dtype=np.uint8)
        png_bytes = encode_png_fast(rgb_u8, fast=fast_png)
        t_png = time.perf_counter() - t_png0

        t_total = time.perf_counter() - t_all0
        self._stats["requests"] += 1
        self._stats["last_s"] = round(t_total, ROUND_TIMING_DIGITS)
        timing = {
            "total_s": round(t_total, ROUND_TIMING_DIGITS),
            "qwen_s": round(t_qwen, ROUND_TIMING_DIGITS),
            "ref_enc_s": round(t_ref_enc, ROUND_TIMING_DIGITS),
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
        }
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
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        payload = part.get_payload(decode=True) or b""
        if name in ("image", "image[]") or name.startswith("image_"):
            images.append(payload)
        else:
            fields[name] = payload.decode("utf-8", errors="replace")
    return fields, images


def _decode_image_bytes(raw: bytes) -> Image.Image:
    with Image.open(io.BytesIO(raw)) as im:
        w, h = im.size
        if w <= 0 or h <= 0 or (w * h) > MAX_REF_INPUT_PIXELS:
            raise ValueError(f"reference image {w}x{h} ({w * h} pixels) exceeds max {MAX_REF_INPUT_PIXELS} pixels")
        im.load()
        return im.convert("RGB")


def _decode_b64_image(item: str) -> Image.Image:
    s = item.strip()
    if s.startswith("data:") and "," in s:
        s = s.split(",", 1)[1]
    return _decode_image_bytes(base64.b64decode(s))


def start_image_http_background(
    engine: MiniMaxH3ImageEngine,
    host: str,
    port: int,
    device_lock: Any,
    *,
    prio: int = 1,
    dram_mode: str = "all_resident",
) -> tuple[ThreadingHTTPServer, threading.Thread]:
    """Start OpenAI-compatible MiniMax-H3-Image HTTP server on a background thread."""

    def _dev_ctx():
        if getattr(device_lock, "is_priority_lock", False):
            return device_lock.acquire(prio)
        return device_lock

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            print(f"[h3-image-http] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            if self.path == "/health":
                self._send_json(
                    HTTP_OK,
                    {
                        "ok": True,
                        "service": "minimax-h3-image-4p150",
                        "model": "MiniMax-H3-Image",
                        "dram_mode": dram_mode,
                        "max_refs": MAX_REF_IMAGES,
                        "max_area": MAX_GENERATION_AREA,
                        "pdd_steps": len(engine.pdd_sigmas) - 1,
                        "requests": engine._stats["requests"],
                        "last_s": engine._stats["last_s"],
                        "ref_cache_entries": len(engine._ref_latent_lru),
                        "ref_cache_hits": engine._stats["ref_cache_hits"],
                        "busy": device_lock.locked(),
                    },
                )
                return
            self._send_json(HTTP_NOT_FOUND, {"ok": False, "error": f"unknown path {self.path}"})

        def do_POST(self):
            if self.path not in ("/v1/images/generations", "/v1/images/edits"):
                self._send_json(HTTP_NOT_FOUND, {"ok": False, "error": f"unknown path {self.path}"})
                return
            try:
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": "invalid Content-Length"})
                    return
                if length <= 0 or length > MAX_HTTP_BODY_BYTES:
                    self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": f"invalid Content-Length {length}"})
                    return
                body = self.rfile.read(length)
                ct = self.headers.get("Content-Type", "")
                ref_imgs: list[Image.Image] = []

                if "multipart/form-data" in ct:
                    fields, img_blobs = _parse_multipart_form(ct, body)
                    validate_ref_count(len(img_blobs))
                    ref_imgs = [_decode_image_bytes(b) for b in img_blobs]
                    prompt = fields.get("prompt", "")
                    size = fields.get("size") or None
                    seed = int(fields.get("seed", str(DEFAULT_SEED)))
                    steps = int(fields["num_inference_steps"]) if fields.get("num_inference_steps") else None
                    min_area = int(fields.get("min_generation_area", str(DEFAULT_MIN_GENERATION_AREA)))
                    ref_max_short = int(fields.get("ref_max_short_edge", "0") or "0")
                    q_gate = str(fields.get("quality_gate", "false")).strip().lower() in ("1", "true", "yes", "on")
                    q_retries = int(fields.get("max_retries", str(MAX_QUALITY_GATE_RETRIES)) or str(MAX_QUALITY_GATE_RETRIES))
                    batch_n = validate_batch_count(fields.get("n", str(DEFAULT_BATCH_COUNT)) or str(DEFAULT_BATCH_COUNT))
                else:
                    req = json.loads(body.decode("utf-8"))
                    if not isinstance(req, dict):
                        raise ValueError("JSON request body must be an object")
                    prompt = str(req.get("prompt", ""))
                    size = req.get("size") or None
                    seed = int(req.get("seed", DEFAULT_SEED))
                    steps_raw = req.get("num_inference_steps", req.get("steps"))
                    steps = validate_pdd_steps(steps_raw) if steps_raw is not None and str(steps_raw).strip() != "" else None
                    min_area = int(req.get("min_generation_area", DEFAULT_MIN_GENERATION_AREA))
                    ref_max_short = int(req.get("ref_max_short_edge", 0) or 0)
                    raw_qg = req.get("quality_gate", False)
                    if isinstance(raw_qg, str):
                        q_gate = raw_qg.strip().lower() in ("1", "true", "yes", "on")
                    else:
                        q_gate = bool(raw_qg)
                    raw_qr = req.get("max_retries", MAX_QUALITY_GATE_RETRIES)
                    if isinstance(raw_qr, bool):
                        raise ValueError(f"Invalid max_retries: {raw_qr!r}")
                    q_retries = int(raw_qr)
                    batch_n = validate_batch_count(req.get("n", DEFAULT_BATCH_COUNT))
                    raw_imgs = req.get("images") or req.get("images_b64") or req.get("image") or []
                    if isinstance(raw_imgs, str):
                        raw_imgs = [raw_imgs]
                    if not isinstance(raw_imgs, list):
                        raise ValueError("images must be a list or base64 string")
                    validate_ref_count(len(raw_imgs))
                    for item in raw_imgs:
                        if isinstance(item, dict) and "image_url" in item:
                            ref_imgs.append(_decode_b64_image(str(item["image_url"])))
                        else:
                            ref_imgs.append(_decode_b64_image(str(item)))

                if not prompt.strip():
                    self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": "prompt is required"})
                    return
                if len(prompt) > MAX_PROMPT_CHARS:
                    self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": f"prompt length exceeds {MAX_PROMPT_CHARS}"})
                    return
                if steps is not None:
                    steps = validate_pdd_steps(steps)
                resolve_ref_vae_max_short_edge(len(ref_imgs), ref_max_short)
                if q_gate:
                    q_retries = validate_quality_gate_retries(q_retries)
                if self.path == "/v1/images/edits" and not ref_imgs:
                    self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": "at least one reference image is required"})
                    return

                t_batch0 = time.perf_counter()
                data_items: list[dict[str, Any]] = []
                per_image_timings: list[dict[str, Any]] = []
                with _dev_ctx():
                    for b_idx in range(batch_n):
                        seed_i = int((int(seed) + b_idx) % SEED_MODULUS)
                        png_bytes, timing_i = engine.generate(
                            prompt,
                            size=size,
                            ref_images=ref_imgs,
                            seed=seed_i,
                            steps=steps,
                            min_generation_area=min_area,
                            ref_max_short_edge=ref_max_short,
                            quality_gate=q_gate,
                            max_retries=q_retries,
                        )
                        data_items.append({"b64_json": base64.b64encode(png_bytes).decode("ascii"), "seed": seed_i})
                        per_image_timings.append(timing_i)
                timing = dict(per_image_timings[-1])
                if batch_n > 1:
                    timing["n"] = batch_n
                    timing["total_s"] = round(time.perf_counter() - t_batch0, ROUND_TIMING_DIGITS)
                    timing["per_image_s"] = [t["total_s"] for t in per_image_timings]
                print(
                    f"[h3-image-http] {self.path} {timing['out_size']} n={batch_n} refs={timing['n_refs']} "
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
            except ValueError as exc:
                self._send_json(HTTP_BAD_REQUEST, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(HTTP_INTERNAL_ERROR, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    srv = ThreadingHTTPServer((host, port), Handler)
    th = threading.Thread(target=srv.serve_forever, name="h3-image-http", daemon=True)
    th.start()
    return srv, th
