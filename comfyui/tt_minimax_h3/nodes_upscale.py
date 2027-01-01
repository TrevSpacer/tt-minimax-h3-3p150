# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""TT-USDU stills/video and SeedVR2-7B 2K upscale ComfyUI nodes (lazy .video_usdu import inside local-card branch only)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any
import base64
import importlib
import io
import json
import math
import os
import sys
import threading
import time
import urllib.parse
import uuid

if TYPE_CHECKING:
    import numpy as np

from . import nodes as _facade

LOCAL_H3_3CARD_DIR = "./tt_minimax_h3"
FAST_MEDIA_FALLBACK_DIRS: tuple[str, ...] = (LOCAL_H3_3CARD_DIR,)
USDU_PIL_PNG_COMPRESS_LEVEL = 1
_FAST_PNG_LOCK = threading.Lock()
_FAST_PNG_TRIED = False
_FAST_PNG_FN: Any = None


def _try_fast_png_encoder() -> Any:
    """Thread-safe lazy loader for Rust h3_fast_media.encode_png_rgb_ptr with PEP-420 namespace recovery."""
    global _FAST_PNG_TRIED, _FAST_PNG_FN
    if _FAST_PNG_TRIED:
        return _FAST_PNG_FN
    with _FAST_PNG_LOCK:
        if _FAST_PNG_TRIED:
            return _FAST_PNG_FN
        enc_fn = None
        try:
            import h3_fast_media as _fm  # type: ignore[import-not-found]

            cand = getattr(_fm, "encode_png_rgb_ptr", None)
            if callable(cand):
                enc_fn = cand
        except Exception:
            enc_fn = None
        if enc_fn is None:
            existing = sys.modules.get("h3_fast_media")
            popped_ns = False
            if existing is not None and getattr(existing, "__file__", None) is None:
                sys.modules.pop("h3_fast_media", None)
                popped_ns = True
            added = False
            for d in FAST_MEDIA_FALLBACK_DIRS:
                if d and os.path.isdir(d) and os.access(d, os.R_OK | os.X_OK) and d not in sys.path:
                    sys.path.insert(0, d)
                    added = True
            if added or popped_ns:
                importlib.invalidate_caches()
                try:
                    import h3_fast_media as _fm2  # type: ignore[import-not-found]

                    cand2 = getattr(_fm2, "encode_png_rgb_ptr", None)
                    if callable(cand2):
                        enc_fn = cand2
                    elif getattr(_fm2, "__file__", None) is None:
                        sys.modules.pop("h3_fast_media", None)
                except Exception:
                    bad_mod = sys.modules.get("h3_fast_media")
                    if bad_mod is not None and getattr(bad_mod, "__file__", None) is None:
                        sys.modules.pop("h3_fast_media", None)
                    enc_fn = None
        _FAST_PNG_FN = enc_fn
        _FAST_PNG_TRIED = True
        return _FAST_PNG_FN


def _encode_usdu_tile_png_bytes(rgb_u8: np.ndarray) -> bytes:
    """Encode an HxWx3 uint8 RGB tile to PNG via Rust h3_fast_media (zero-GIL fdeflate) with PIL fallback."""
    import numpy as np

    raw_arr = np.asarray(rgb_u8)
    if (
        raw_arr.ndim != _facade.RGB_CHANNELS
        or int(raw_arr.shape[0]) <= 0
        or int(raw_arr.shape[1]) <= 0
        or int(raw_arr.shape[2]) != _facade.RGB_CHANNELS
    ):
        raise ValueError(f"Expected HxWx3 RGB tile with positive dims, got shape {tuple(raw_arr.shape)}")
    if raw_arr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGB tile, got dtype {raw_arr.dtype}")
    arr = np.ascontiguousarray(raw_arr, dtype=np.uint8)
    h, w, _c = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
    fast_enc = _try_fast_png_encoder()
    if fast_enc is not None:
        return bytes(fast_enc(int(arr.ctypes.data), int(arr.nbytes), w, h, True))
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG", compress_level=USDU_PIL_PNG_COMPRESS_LEVEL)
    return buf.getvalue()

AUDIO_SAMPLE_RATE_HZ = 32000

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
    if canvas_w < _facade.CANVAS_MULTIPLE or canvas_h < _facade.CANVAS_MULTIPLE or (canvas_w % _facade.CANVAS_MULTIPLE) != 0 or (canvas_h % _facade.CANVAS_MULTIPLE) != 0:
        raise ValueError(f"canvas dimensions must be positive multiples of {_facade.CANVAS_MULTIPLE}, got {canvas_w}x{canvas_h}")
    if canvas_w > USDU_MAX_OUT_DIM or canvas_h > USDU_MAX_OUT_DIM or (canvas_w * canvas_h) > USDU_MAX_OUT_AREA:
        raise ValueError(f"canvas {canvas_w}x{canvas_h} exceeds USDU limit {USDU_MAX_OUT_DIM}px / {USDU_MAX_OUT_AREA}px^2")
    if tile_size < USDU_MIN_TILE_SIZE or tile_size > USDU_MAX_TILE_SIZE or (tile_size % _facade.CANVAS_MULTIPLE) != 0:
        raise ValueError(f"tile_size must be a multiple of {_facade.CANVAS_MULTIPLE} in [{USDU_MIN_TILE_SIZE}..{USDU_MAX_TILE_SIZE}], got {tile_size}")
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
    acc = np.zeros((int(canvas_h), int(canvas_w), _facade.RGB_CHANNELS), dtype=np.float32)
    wsum = np.zeros((int(canvas_h), int(canvas_w), 1), dtype=np.float32)
    fpx = max(0, int(feather_px))
    for spec, tile_rgb in tile_pairs:
        x, y, w, h = int(spec["x"]), int(spec["y"]), int(spec["w"]), int(spec["h"])
        arr = np.asarray(tile_rgb, dtype=np.float32)
        if arr.shape != (h, w, _facade.RGB_CHANNELS):
            raise ValueError(f"tile shape mismatch at ({x},{y}): got {arr.shape}, expected {(h, w, _facade.RGB_CHANNELS)}")
        pt = fpx if y > 0 else 0
        pb = fpx if (y + h) < canvas_h else 0
        pl = fpx if x > 0 else 0
        pr = fpx if (x + w) < canvas_w else 0
        mask = make_feather_mask(h, w, pt, pb, pl, pr)[..., None]
        acc[y : y + h, x : x + w] += arr * mask
        wsum[y : y + h, x : x + w] += mask
    if float(wsum.min()) <= 0.0:
        raise ValueError("USDU tiles do not cover entire canvas")
    return np.clip(np.rint(acc / np.maximum(wsum, USDU_MASK_EPS)), 0.0, _facade.UINT8_MAX_F).astype(np.uint8)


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
    return np.clip(np.rint(out), 0.0, _facade.UINT8_MAX_F).astype(np.uint8)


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
                "server_url": ("STRING", {"default": _facade.DEFAULT_IMAGE_API_URL}),
                "timeout_s": (
                    "INT",
                    {
                        "default": _facade.IMAGE_DEFAULT_TIMEOUT_S,
                        "min": _facade.IMAGE_MIN_TIMEOUT_S,
                        "max": _facade.IMAGE_MAX_TIMEOUT_S,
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
        server_url: str = _facade.DEFAULT_IMAGE_API_URL,
        timeout_s: int = _facade.IMAGE_DEFAULT_TIMEOUT_S,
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
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, int) or not (1 <= timeout_s <= _facade.IMAGE_MAX_TIMEOUT_S):
            raise ValueError(f"timeout_s must be an int in [1..{_facade.IMAGE_MAX_TIMEOUT_S}], got {timeout_s!r}")
        base_url = str(server_url or _facade.DEFAULT_IMAGE_API_URL).strip().rstrip("/")
        parsed_u = urllib.parse.urlparse(base_url)
        if parsed_u.scheme not in ("http", "https") or not parsed_u.netloc:
            raise ValueError(f"server_url must use http:// or https://, got {server_url!r}")
        endpoint = f"{base_url}/v1/images/edits"
        full_prompt = f"{tile_prompt_prefix.strip()} {prompt.strip()}".strip() if str(tile_prompt_prefix).strip() else str(prompt).strip()
        if not full_prompt:
            raise ValueError("prompt must be non-empty")

        arr = image.detach().cpu().numpy() if hasattr(image, "detach") else np.asarray(image)
        if arr.ndim == _facade.IMAGE_NDIM_SINGLE:
            arr = arr[None, ...]
        if arr.ndim != _facade.IMAGE_NDIM_BATCHED or int(arr.shape[0]) < 1 or int(arr.shape[-1]) < _facade.RGB_CHANNELS:
            raise ValueError(f"image must have shape [B>=1, H, W, C>=3], got {tuple(arr.shape)}")

        post_fn = _facade._IMAGE_POST_FN if _facade._IMAGE_POST_FN is not None else _facade._default_image_post
        out_frames: list[np.ndarray] = []
        total_tiles = 0
        out_w = 0
        out_h = 0
        t0 = time.monotonic()

        for b_idx in range(int(arr.shape[0])):
            usdu_tag = f"usdu_{uuid.uuid4().hex[:USDU_TAG_HEX_CHARS]}"
            src_u8 = np.clip(np.rint(arr[b_idx, ..., :_facade.RGB_CHANNELS] * _facade.UINT8_MAX_F), 0.0, _facade.UINT8_MAX_F).astype(np.uint8)
            src_h, src_w = int(src_u8.shape[0]), int(src_u8.shape[1])
            out_w = max(_facade.CANVAS_MULTIPLE, round(src_w * float(scale_by) / _facade.CANVAS_MULTIPLE) * _facade.CANVAS_MULTIPLE)
            out_h = max(_facade.CANVAS_MULTIPLE, round(src_h * float(scale_by) / _facade.CANVAS_MULTIPLE) * _facade.CANVAS_MULTIPLE)
            tiles = plan_usdu_tiles(out_w, out_h, tile_size=int(tile_size), tile_padding=int(tile_padding), seam_fix=bool(seam_fix))
            base_im = Image.fromarray(src_u8, mode="RGB").resize((out_w, out_h), Image.Resampling.LANCZOS)
            base_rgb = np.asarray(base_im, dtype=np.uint8)

            def _run_tile(
                spec: dict[str, Any],
                canvas_rgb: np.ndarray,
                tile_den: float,
                tile_seed: int,
                _usdu_tag: str = usdu_tag,
            ) -> np.ndarray:
                x, y, w, h = int(spec["x"]), int(spec["y"]), int(spec["w"]), int(spec["h"])
                crop = canvas_rgb[y : y + h, x : x + w]
                png_bytes = _encode_usdu_tile_png_bytes(crop)
                payload = {
                    "prompt": full_prompt,
                    "model": "tt_usdu_stills",
                    "batch_id": _usdu_tag,
                    "atomic_group": _usdu_tag,
                    "init_image_b64": base64.b64encode(png_bytes).decode("ascii"),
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
            out_frames.append(merged.astype(np.float32) / _facade.UINT8_MAX_F)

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
        rw = max(_facade.MIN_DIM_PX, int(round((fw * scale) / float(_facade.CANVAS_MULTIPLE))) * _facade.CANVAS_MULTIPLE)
        rh = max(_facade.MIN_DIM_PX, int(round((fh * scale) / float(_facade.CANVAS_MULTIPLE))) * _facade.CANVAS_MULTIPLE)
        while rw > max_side or rh > max_side or (rw * rh) > max_area:
            if rw >= rh and rw > _facade.MIN_DIM_PX:
                rw -= _facade.CANVAS_MULTIPLE
            elif rh > _facade.MIN_DIM_PX:
                rh -= _facade.CANVAS_MULTIPLE
            else:
                break
        return rw, rh
    fixed = UPSCALE_PRESET_KEY_TO_FIXED.get(key)
    if fixed is not None:
        return fixed
    w = int(width)
    h = int(height)
    if w < _facade.MIN_DIM_PX or h < _facade.MIN_DIM_PX or w > max_side or h > max_side or (w * h) > max_area:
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
    _facade._ensure_h3_tools_on_sys_path()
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
                arr = np.clip(np.rint(arr[..., :_facade.RGB_CHANNELS] * _facade.UINT8_MAX_F), 0.0, _facade.UINT8_MAX_F).astype(np.uint8)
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
                "width": ("INT", {"default": VUSDU_DEFAULT_W, "min": _facade.MIN_DIM_PX, "max": VUSDU_MAX_SIDE, "step": _facade.CANVAS_MULTIPLE}),
                "height": ("INT", {"default": VUSDU_DEFAULT_H, "min": _facade.MIN_DIM_PX, "max": VUSDU_MAX_SIDE, "step": _facade.CANVAS_MULTIPLE}),
                "tile_w": ("INT", {"default": VUSDU_DEFAULT_TILE_W, "min": _facade.MIN_DIM_PX, "max": _facade.MAX_DIM_PX, "step": _facade.CANVAS_MULTIPLE}),
                "tile_h": ("INT", {"default": VUSDU_DEFAULT_TILE_H, "min": _facade.MIN_DIM_PX, "max": _facade.MAX_DIM_PX, "step": _facade.CANVAS_MULTIPLE}),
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
                "profile": (_facade.PROFILE_LABELS, {"default": _facade.DEFAULT_PROFILE_LABEL}),
                "server_url": ("STRING", {"default": _facade.DEFAULT_REMOTE_API_URL}),
                "timeout_s": (
                    "INT",
                    {"default": _facade.DEFAULT_REMOTE_TIMEOUT_S, "min": _facade.MIN_REMOTE_TIMEOUT_S, "max": _facade.MAX_REMOTE_TIMEOUT_S, "step": _facade.REMOTE_TIMEOUT_STEP_S},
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
        profile: str = _facade.DEFAULT_PROFILE_LABEL,
        server_url: str = _facade.DEFAULT_REMOTE_API_URL,
        timeout_s: int = _facade.DEFAULT_REMOTE_TIMEOUT_S,
        quality_gate: bool = True,
        normalize_lufs: float = 0.0,
    ):
        eff_lufs = _validate_upscale_normalize_lufs(normalize_lufs)
        run_local = (model is not None and clip is not None and video_vae is not None) or _facade._has_local_h3_cards()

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
                loader = _facade.TTMiniMaxH3StackLoader()
                loaded = loader.load(
                    mode=_facade.DEFAULT_MODE_LABEL,
                    profile=profile,
                    canvas=_facade.CUSTOM_CANVAS_LABEL,
                    duration=_facade.CUSTOM_DURATION_LABEL,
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

            imgs_t = torch.from_numpy(out_u8).to(dtype=torch.float32).div_(_facade.UINT8_MAX_F).contiguous()
            vid_out = None
            for c3_m in _facade._iter_h3_3card_modules():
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
        src_b64 = _facade._video_input_to_b64(video)
        preset_key = _resolve_upscale_preset_key(resolution_preset)
        payload = {
            "mode": "video_usdu",
            "profile": _facade.resolve_profile_key(profile),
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
        if len(body_bytes) > _facade.REMOTE_MAX_PAYLOAD_BYTES:
            raise ValueError(f"Encoded video_usdu payload ({len(body_bytes)} B) exceeds limit {_facade.REMOTE_MAX_PAYLOAD_BYTES} B")
        wrap_fn = _facade._REMOTE_VIDEO_WRAP_FN if _facade._REMOTE_VIDEO_WRAP_FN is not None else _facade._mp4_bytes_to_comfy_video
        if _facade._REMOTE_POST_FN is not None:
            mp4_bytes, metrics_json = _facade._REMOTE_POST_FN(server_url, payload, int(timeout_s))
        else:
            mp4_bytes, metrics_json = _facade._default_remote_post(server_url, payload, int(timeout_s), payload_bytes=body_bytes)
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
                "width": ("INT", {"default": SEEDVR2_DEFAULT_W, "min": _facade.MIN_DIM_PX, "max": SEEDVR2_MAX_SIDE, "step": _facade.CANVAS_MULTIPLE}),
                "height": ("INT", {"default": SEEDVR2_DEFAULT_H, "min": _facade.MIN_DIM_PX, "max": SEEDVR2_MAX_SIDE, "step": _facade.CANVAS_MULTIPLE}),
                "fusion": (SEEDVR2_FUSION_LABELS, {"default": SEEDVR2_DEFAULT_FUSION_LABEL}),
                "bit_depth": (SEEDVR2_BIT_DEPTH_LABELS, {"default": SEEDVR2_DEFAULT_BIT_DEPTH_LABEL}),
                "seed": ("INT", {"default": SEEDVR2_DEFAULT_SEED, "min": 0, "max": VUSDU_SEED_MAX, "control_after_generate": True}),
            },
            "optional": {
                "grain_sigma": ("FLOAT", {"default": 0.0, "min": 0.0, "max": SEEDVR2_MAX_GRAIN_SIGMA, "step": SEEDVR2_GRAIN_STEP}),
                "quality_gate": ("BOOLEAN", {"default": True}),
                "normalize_lufs": ("FLOAT", {"default": 0.0, "min": SEEDVR2_MIN_LUFS, "max": SEEDVR2_MAX_LUFS, "step": SEEDVR2_LUFS_STEP}),
                "server_url": ("STRING", {"default": _facade.DEFAULT_REMOTE_API_URL}),
                "timeout_s": (
                    "INT",
                    {"default": SEEDVR2_DEFAULT_TIMEOUT_S, "min": SEEDVR2_MIN_TIMEOUT_S, "max": SEEDVR2_MAX_TIMEOUT_S, "step": _facade.REMOTE_TIMEOUT_STEP_S},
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
        server_url: str = _facade.DEFAULT_REMOTE_API_URL,
        timeout_s: int = SEEDVR2_DEFAULT_TIMEOUT_S,
    ):
        eff_lufs = _validate_upscale_normalize_lufs(normalize_lufs)
        src_b64 = _facade._video_input_to_b64(video)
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
        if _facade._is_loopback_http_url(server_url):
            tok = _facade._read_owner_token()
            if tok:
                extra_headers = {_facade.OWNER_TOKEN_HEADER: tok}
                pid = _facade._get_current_comfy_prompt_id()
                if pid:
                    payload["caller_prompt_id"] = pid
        body_bytes = json.dumps(payload).encode("utf-8")
        if len(body_bytes) > _facade.REMOTE_MAX_PAYLOAD_BYTES:
            raise ValueError(f"Encoded seedvr2_7b payload ({len(body_bytes)} B) exceeds limit {_facade.REMOTE_MAX_PAYLOAD_BYTES} B")
        wrap_fn = _facade._REMOTE_VIDEO_WRAP_FN if _facade._REMOTE_VIDEO_WRAP_FN is not None else _facade._mp4_bytes_to_comfy_video
        if _facade._REMOTE_POST_FN is not None:
            mp4_bytes, metrics_json = _facade._REMOTE_POST_FN(server_url, payload, int(timeout_s))
        else:
            mp4_bytes, metrics_json = _facade._default_remote_post(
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
                "width": ("INT", {"default": SEEDVR2_DEFAULT_W, "min": _facade.MIN_DIM_PX, "max": SEEDVR2_MAX_SIDE, "step": _facade.CANVAS_MULTIPLE}),
                "height": ("INT", {"default": SEEDVR2_DEFAULT_H, "min": _facade.MIN_DIM_PX, "max": SEEDVR2_MAX_SIDE, "step": _facade.CANVAS_MULTIPLE}),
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
                    {"default": SEEDVR2_BATCH_DEFAULT_TIMEOUT_S, "min": SEEDVR2_MIN_TIMEOUT_S, "max": SEEDVR2_BATCH_MAX_TIMEOUT_S, "step": _facade.REMOTE_TIMEOUT_STEP_S},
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
                    caller_prompt_id=_facade._get_current_comfy_prompt_id(),
                    cancel_event=cancel_event,
                    on_progress=_on_progress,
                    timeout_s=float(timeout_s),
                )
                title_lbl = "SeedVR2-7B Batch"
            else:
                from . import video_usdu as _vu

                def _load_stack(tw: int, th: int, pf: int):
                    loaded = _facade.TTMiniMaxH3StackLoader().load(
                        mode=_facade.DEFAULT_MODE_LABEL,
                        profile=_facade.DEFAULT_PROFILE_LABEL,
                        canvas=_facade.CUSTOM_CANVAS_LABEL,
                        duration=_facade.CUSTOM_DURATION_LABEL,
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
