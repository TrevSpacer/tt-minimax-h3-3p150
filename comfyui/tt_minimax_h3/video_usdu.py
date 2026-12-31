#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""video_usdu.py -- Native 3D Video-DiT Ultimate SD Upscale (TT-USDU-Video) on 4x Blackhole P150 MiniMax-H3.

Runs low-denoise spatially-tiled 3D V2V refinement directly on the already-resident 4x P150
MiniMax-H3 stack (zero service stop, full :8197 queue sharing with remote clients), keeping all T
frames intact inside every uniform 32-aligned tile (temporal attention eliminates frame-to-frame
shimmer), using MultiDiffusion shared full-canvas latent noise cropping (bit-identical initial
noise in overlap bands), and decoding video only while preserving original source audio untouched.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import time
from typing import Any, Sequence

import numpy as np

# ---- Named Constants (Rule 2a) -------------------------------------------------------------------
CANVAS_MULTIPLE = 32
LATENT_SPATIAL_STRIDE = 16
MIN_CANVAS_DIM = 256
MAX_CANVAS_W = 3840
MAX_CANVAS_H = 2176
MAX_CANVAS_SIDE = MAX_CANVAS_W
MAX_CANVAS_AREA = MAX_CANVAS_W * MAX_CANVAS_H
MIN_TILE_DIM = 256
MAX_TILE_DIM = 1920
DEFAULT_TILE_W = 1024
DEFAULT_TILE_H = 576
DEFAULT_TILE_PADDING = 128
MIN_TILE_PADDING = 16
MAX_TILE_PADDING = 256
MAX_OVERLAP_FRAC_DEN = 2
MAX_PAD_FRAC_DEN = 4
IMG_DIM_H = -3
RESIZE_WORKERS = 8
BLEND_WORKERS = 8
BLEND_SPACE_LATENT = "latent"
BLEND_SPACE_PIXEL = "pixel"
VALID_BLEND_SPACES = (BLEND_SPACE_LATENT, BLEND_SPACE_PIXEL)
DEFAULT_BLEND_SPACE = BLEND_SPACE_LATENT
MIN_LATENT_FEATHER = 1
MIN_PAR_FRAMES = 4

FRAME_GRID_BASE = 5
FRAME_GRID_STEP = 17
MIN_VIDEO_FRAMES = 1
MAX_VIDEO_FRAMES = 243
DEFAULT_FPS = 24.0
AUDIO_LATENT_RATE_HZ = 40.0
AUDIO_LATENT_CHANNELS = 32
AUDIO_LATENT_STEREO = 2
RGB_CHANNELS = 3
VIDEO_NDIM_4D = 4
VIDEO_NDIM_5D = 5
UINT8_MAX_F = 255.0
COSINE_HALF = 0.5
MASK_EPS = 1e-6

DEFAULT_DENOISE = 0.28
MIN_DENOISE = 0.05
MAX_DENOISE = 0.85
DEFAULT_STEPS = 5
MIN_STEPS = 2
MAX_STEPS = 16
DEFAULT_CFG_VIDEO = 1.0
MIN_CFG_VIDEO = 1.0
MAX_CFG_VIDEO = 4.0
DEFAULT_SHIFT_VIDEO = 5.0
DEFAULT_SHIFT_AUDIO = 4.0
DEFAULT_ETA = 0.25
DEFAULT_APG_ETA = 0.0
DEFAULT_APG_NORM_THRESH = 27.0
SEAM_DENOISE_RATIO = 0.70
DEFAULT_SEED = 42
SEED_MODULUS = (1 << 31) - 1
ROUND_DIGITS = 3
DEFAULT_PROMPT = (
    "integrated_multimodal_description:\n"
    "[Shot 1] Ultra-detailed crisp 35mm cinema footage, fine micro texture, natural film grain, sharp focus.\n\n"
    "overall_soundscape:\nNatural ambient room tone. No voices, no speech.\n\n"
    "non_diegetic_music:\nN/A"
)
DEFAULT_NEGATIVE = (
    "blurry, muddy texture, plastic skin, flickering, temporal shimmer, ghosting, compression artifacts, watermark"
)


class VideoUSDUError(Exception):
    """Domain error for Video USDU tile planning, frame padding, or local 4x P150 execution."""


def _ceil_mult(val: int, mult: int) -> int:
    return ((int(val) + mult - 1) // mult) * mult


def _check_int(val: Any, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise VideoUSDUError(f"{label} must be an integer, got {val!r}")
    return int(val)


def pad_video_frames_17k5(frames: Any) -> tuple[Any, int, int]:
    """Pad [F, H, W, 3] frames to the next legal MiniMax-H3 17k+5 count by repeating the tail frame."""
    if getattr(frames, "ndim", 0) != VIDEO_NDIM_4D or int(frames.shape[-1]) != RGB_CHANNELS:
        raise VideoUSDUError(f"frames must have shape [F, H, W, 3], got {getattr(frames, 'shape', None)!r}")
    orig_f = int(frames.shape[0])
    if orig_f < MIN_VIDEO_FRAMES or orig_f > MAX_VIDEO_FRAMES:
        raise VideoUSDUError(f"frame count must be in [{MIN_VIDEO_FRAMES}..{MAX_VIDEO_FRAMES}], got {orig_f}")
    if orig_f <= FRAME_GRID_BASE:
        target_f = FRAME_GRID_BASE
    else:
        k = math.ceil((orig_f - FRAME_GRID_BASE) / float(FRAME_GRID_STEP))
        target_f = FRAME_GRID_BASE + k * FRAME_GRID_STEP
    if target_f > MAX_VIDEO_FRAMES:
        raise VideoUSDUError(f"padded frame count {target_f} exceeds max {MAX_VIDEO_FRAMES}")
    pad_n = target_f - orig_f
    if pad_n == 0:
        return frames, orig_f, 0
    if isinstance(frames, np.ndarray):
        tail = np.repeat(frames[-1:], pad_n, axis=0)
        return np.concatenate([frames, tail], axis=0), orig_f, pad_n
    import torch

    tail_t = frames[-1:].repeat(pad_n, 1, 1, 1)
    return torch.cat([frames, tail_t], dim=0), orig_f, pad_n


def compute_audio_latent_t(padded_frames: int, fps: float = DEFAULT_FPS) -> int:
    """Return non-zero dummy audio latent length so H3FastStack _run_final_dev never sees audio_t=0."""
    pf = _check_int(padded_frames, "padded_frames")
    if pf < MIN_VIDEO_FRAMES:
        raise VideoUSDUError(f"padded_frames must be >= {MIN_VIDEO_FRAMES}, got {pf}")
    if isinstance(fps, bool) or not math.isfinite(float(fps)) or float(fps) <= 0.0:
        raise VideoUSDUError(f"fps must be positive finite, got {fps!r}")
    return max(1, round(float(pf) / float(fps) * AUDIO_LATENT_RATE_HZ))


def _axis_plan_16(length: int, req_tile: int, req_pad: int) -> tuple[int, list[int]]:
    """Compute effective 32-aligned tile length + 16-aligned start offsets with overlap <= 50% and zero gaps."""
    eff_t = min(req_tile, length)
    if eff_t >= length:
        return eff_t, [0]

    def _starts_for_count(t_len: int, n_tiles: int) -> list[int]:
        if n_tiles <= 1:
            return [0]
        span = length - t_len
        pts = [0]
        for i in range(1, n_tiles - 1):
            raw = round(i * span / float(n_tiles - 1))
            snapped = round(raw / float(LATENT_SPATIAL_STRIDE)) * LATENT_SPATIAL_STRIDE
            pts.append(max(0, min(span, int(snapped))))
        pts.append(span)
        dedup = [pts[0]]
        for p in pts[1:]:
            if p > dedup[-1]:
                dedup.append(p)
        return dedup

    def _starts_for(t_len: int, pad: int) -> list[int]:
        eff_p = min(pad, max(MIN_TILE_PADDING, t_len // MAX_OVERLAP_FRAC_DEN - LATENT_SPATIAL_STRIDE))
        stride = max(LATENT_SPATIAL_STRIDE, t_len - eff_p)
        n_tiles = max(2, math.ceil((length - eff_p) / float(stride)))
        pts = _starts_for_count(t_len, n_tiles)
        max_ov = max((pts[i] + t_len - pts[i + 1] for i in range(len(pts) - 1)), default=0)
        if max_ov > (t_len // MAX_OVERLAP_FRAC_DEN) and n_tiles > 2:
            # Prefer fewer tiles at the caller's exact tile size if they still cover with >= MIN_TILE_PADDING overlap
            fewer = _starts_for_count(t_len, n_tiles - 1)
            min_ov_f = min((fewer[i] + t_len - fewer[i + 1] for i in range(len(fewer) - 1)), default=0)
            max_ov_f = max((fewer[i] + t_len - fewer[i + 1] for i in range(len(fewer) - 1)), default=0)
            if min_ov_f >= MIN_TILE_PADDING and max_ov_f <= (t_len // MAX_OVERLAP_FRAC_DEN):
                return fewer
        return pts

    starts = _starts_for(eff_t, req_pad)
    max_ov_cur = max((starts[i] + eff_t - starts[i + 1] for i in range(len(starts) - 1)), default=0)
    if len(starts) >= 2 and max_ov_cur > (eff_t // MAX_OVERLAP_FRAC_DEN):
        # Prevent >50% overlap softening (LESSONS.md 2026-12-28): split cleanly into two 32-aligned tiles
        cand = _ceil_mult((length + min(req_pad, length // MAX_PAD_FRAC_DEN)) // MAX_OVERLAP_FRAC_DEN, CANVAS_MULTIPLE)
        eff_t = max(MIN_TILE_DIM, min(length, cand))
        if eff_t >= length:
            return length, [0]
        starts = _starts_for(eff_t, req_pad)

    for i in range(len(starts) - 1):
        if starts[i + 1] > starts[i] + eff_t:
            raise VideoUSDUError(f"tile axis gap detected on length={length}, eff_t={eff_t}: {starts}")
    return eff_t, starts


def plan_video_usdu_tiles(
    canvas_w: int,
    canvas_h: int,
    *,
    tile_w: int = DEFAULT_TILE_W,
    tile_h: int = DEFAULT_TILE_H,
    tile_padding: int = DEFAULT_TILE_PADDING,
    seam_fix: bool = False,
) -> list[dict[str, Any]]:
    """Plan uniform 32-aligned tiles with 16-aligned origins, <=50% overlap cap, and 100% canvas coverage."""
    cw = _check_int(canvas_w, "canvas_w")
    ch = _check_int(canvas_h, "canvas_h")
    tw = _check_int(tile_w, "tile_w")
    th = _check_int(tile_h, "tile_h")
    pad = _check_int(tile_padding, "tile_padding")

    if cw < MIN_CANVAS_DIM or ch < MIN_CANVAS_DIM or cw > MAX_CANVAS_SIDE or ch > MAX_CANVAS_SIDE or (cw * ch) > MAX_CANVAS_AREA:
        raise VideoUSDUError(
            f"canvas {cw}x{ch} exceeds area/side bounds (min={MIN_CANVAS_DIM}, max_side={MAX_CANVAS_SIDE}, max_area={MAX_CANVAS_AREA})"
        )
    if (cw % CANVAS_MULTIPLE) != 0 or (ch % CANVAS_MULTIPLE) != 0:
        raise VideoUSDUError(f"canvas dimensions must be multiples of {CANVAS_MULTIPLE}, got {cw}x{ch}")
    if tw < MIN_TILE_DIM or th < MIN_TILE_DIM or tw > MAX_TILE_DIM or th > MAX_TILE_DIM:
        raise VideoUSDUError(f"tile size {tw}x{th} out of bounds [{MIN_TILE_DIM}..{MAX_TILE_DIM}]")
    if (tw % CANVAS_MULTIPLE) != 0 or (th % CANVAS_MULTIPLE) != 0:
        raise VideoUSDUError(f"tile dimensions must be multiples of {CANVAS_MULTIPLE}, got {tw}x{th}")
    if pad < MIN_TILE_PADDING or pad > MAX_TILE_PADDING or pad >= (min(tw, th) // MAX_OVERLAP_FRAC_DEN):
        raise VideoUSDUError(f"tile_padding {pad} invalid for tile {tw}x{th}")
    if ch > cw and tw > th:
        tw, th = th, tw

    eff_tw, xs = _axis_plan_16(cw, tw, pad)
    eff_th, ys = _axis_plan_16(ch, th, pad)
    tiles: list[dict[str, Any]] = []
    for y in ys:
        for x in xs:
            tiles.append({"x": int(x), "y": int(y), "w": int(eff_tw), "h": int(eff_th), "pass": "grid"})

    if seam_fix:
        for i in range(len(xs) - 1):
            mid_x = (xs[i] + eff_tw + xs[i + 1]) // 2
            sx_raw = max(0, min(cw - eff_tw, mid_x - eff_tw // 2))
            sx = max(0, min(cw - eff_tw, round(sx_raw / float(LATENT_SPATIAL_STRIDE)) * LATENT_SPATIAL_STRIDE))
            for y in ys:
                tiles.append({"x": int(sx), "y": int(y), "w": int(eff_tw), "h": int(eff_th), "pass": "seam"})
        for j in range(len(ys) - 1):
            mid_y = (ys[j] + eff_th + ys[j + 1]) // 2
            sy_raw = max(0, min(ch - eff_th, mid_y - eff_th // 2))
            sy = max(0, min(ch - eff_th, round(sy_raw / float(LATENT_SPATIAL_STRIDE)) * LATENT_SPATIAL_STRIDE))
            for x in xs:
                tiles.append({"x": int(x), "y": int(sy), "w": int(eff_tw), "h": int(eff_th), "pass": "seam"})
    return tiles


def slice_shared_latent_noise(full_noise: Any, tile_spec: dict[str, Any]) -> Any:
    """Slice exact 16-aligned tile window from shared full-canvas video latent noise [1, C, T_lat, H/16, W/16]."""
    x, y, w, h = int(tile_spec["x"]), int(tile_spec["y"]), int(tile_spec["w"]), int(tile_spec["h"])
    if (x % LATENT_SPATIAL_STRIDE) != 0 or (y % LATENT_SPATIAL_STRIDE) != 0 or (w % LATENT_SPATIAL_STRIDE) != 0 or (h % LATENT_SPATIAL_STRIDE) != 0:
        raise VideoUSDUError(f"tile_spec {tile_spec} not aligned to latent stride {LATENT_SPATIAL_STRIDE}")
    lx0, lx1 = x // LATENT_SPATIAL_STRIDE, (x + w) // LATENT_SPATIAL_STRIDE
    ly0, ly1 = y // LATENT_SPATIAL_STRIDE, (y + h) // LATENT_SPATIAL_STRIDE
    lh, lw = int(full_noise.shape[-2]), int(full_noise.shape[-1])
    if lx0 < 0 or ly0 < 0 or lx1 > lw or ly1 > lh:
        raise VideoUSDUError(f"latent slice [{ly0}:{ly1}, {lx0}:{lx1}] out of bounds for {lh}x{lw}")
    sub = full_noise[..., ly0:ly1, lx0:lx1]
    return np.ascontiguousarray(sub.copy()) if isinstance(sub, np.ndarray) else sub.clone().contiguous()


def _make_feather_mask_2d(height: int, width: int, pt: int, pb: int, pl: int, pr: int) -> np.ndarray:
    def _ramp(length: int, pa: int, pb_: int) -> np.ndarray:
        w1 = np.ones((length,), dtype=np.float32)
        a = max(0, min(int(pa), length // MAX_OVERLAP_FRAC_DEN))
        b = max(0, min(int(pb_), length // MAX_OVERLAP_FRAC_DEN))
        if a > 0:
            idx = np.arange(1, a + 1, dtype=np.float32)
            w1[:a] = COSINE_HALF * (1.0 - np.cos(math.pi * idx / float(a + 1)))
        if b > 0:
            idx = np.arange(1, b + 1, dtype=np.float32)
            r = COSINE_HALF * (1.0 - np.cos(math.pi * idx / float(b + 1)))
            w1[length - b :] = np.minimum(w1[length - b :], r[::-1])
        return w1

    m = _ramp(height, pt, pb)[:, None] * _ramp(width, pl, pr)[None, :]
    return np.maximum(m, MASK_EPS).astype(np.float32, copy=False)


def _resize_frames_lanczos(src_frames_u8: np.ndarray, width: int, height: int) -> np.ndarray:
    """Multi-threaded PIL Lanczos3 resize of [F, H, W, 3] uint8 frames (releases GIL in C)."""
    from PIL import Image

    if not isinstance(src_frames_u8, np.ndarray) or src_frames_u8.ndim != VIDEO_NDIM_4D or int(src_frames_u8.shape[-1]) != RGB_CHANNELS or src_frames_u8.dtype != np.uint8:
        raise VideoUSDUError(f"expected uint8 [F, H, W, 3] frames, got shape={getattr(src_frames_u8, 'shape', None)!r} dtype={getattr(src_frames_u8, 'dtype', None)!r}")
    src_f = int(src_frames_u8.shape[0])
    if src_f < MIN_VIDEO_FRAMES:
        raise VideoUSDUError(f"expected >= {MIN_VIDEO_FRAMES} frame, got {src_f}")
    if int(src_frames_u8.shape[1]) == height and int(src_frames_u8.shape[2]) == width:
        return np.ascontiguousarray(src_frames_u8)
    out = np.empty((src_f, height, width, RGB_CHANNELS), dtype=np.uint8)

    def _resize_one(fi: int) -> None:
        im = Image.fromarray(src_frames_u8[fi], mode="RGB")
        out[fi] = np.asarray(im.resize((width, height), Image.Resampling.LANCZOS), dtype=np.uint8)

    workers = min(RESIZE_WORKERS, src_f)
    if workers >= MIN_PAR_FRAMES:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="vusdu-rz") as pool:
            list(pool.map(_resize_one, range(src_f)))
    else:
        for fi in range(src_f):
            _resize_one(fi)
    return out


def blend_video_usdu_latents(
    canvas_w: int,
    canvas_h: int,
    latent_pairs: Sequence[tuple[dict[str, Any], Any]],
    *,
    feather_px: int = DEFAULT_TILE_PADDING,
) -> Any:
    """Partition-of-unity 2D cosine feather blend directly on 5D [1, C, T_lat, H/16, W/16] tile latents."""
    if not latent_pairs:
        raise VideoUSDUError("blend_video_usdu_latents requires at least one tile")
    cw = _check_int(canvas_w, "canvas_w")
    ch = _check_int(canvas_h, "canvas_h")
    if cw <= 0 or ch <= 0 or (cw % LATENT_SPATIAL_STRIDE) != 0 or (ch % LATENT_SPATIAL_STRIDE) != 0:
        raise VideoUSDUError(f"canvas {cw}x{ch} must be positive multiples of latent stride {LATENT_SPATIAL_STRIDE}")
    lw_full = cw // LATENT_SPATIAL_STRIDE
    lh_full = ch // LATENT_SPATIAL_STRIDE
    first = latent_pairs[0][1]
    is_np = isinstance(first, np.ndarray)
    if getattr(first, "ndim", 0) != VIDEO_NDIM_5D:
        raise VideoUSDUError(f"expected 5D video latent [B, C, T, H, W], got shape {getattr(first, 'shape', None)!r}")
    bsz, lch, ltime = int(first.shape[0]), int(first.shape[1]), int(first.shape[2])
    f_lat = max(MIN_LATENT_FEATHER, int(feather_px) // LATENT_SPATIAL_STRIDE) if int(feather_px) > 0 else 0

    wsum = np.zeros((lh_full, lw_full), dtype=np.float32)
    acc = np.zeros((bsz, lch, ltime, lh_full, lw_full), dtype=np.float32)
    for spec, lat in latent_pairs:
        x, y, w, h = int(spec["x"]), int(spec["y"]), int(spec["w"]), int(spec["h"])
        if x < 0 or y < 0 or w <= 0 or h <= 0 or (x + w) > cw or (y + h) > ch:
            raise VideoUSDUError(f"latent tile_spec {spec} out of canvas bounds {cw}x{ch}")
        if (x % LATENT_SPATIAL_STRIDE) != 0 or (y % LATENT_SPATIAL_STRIDE) != 0 or (w % LATENT_SPATIAL_STRIDE) != 0 or (h % LATENT_SPATIAL_STRIDE) != 0:
            raise VideoUSDUError(f"tile_spec {spec} not aligned to latent stride {LATENT_SPATIAL_STRIDE}")
        lx, ly, lw, lh = x // LATENT_SPATIAL_STRIDE, y // LATENT_SPATIAL_STRIDE, w // LATENT_SPATIAL_STRIDE, h // LATENT_SPATIAL_STRIDE
        arr = lat.astype(np.float32, copy=False) if is_np else lat.detach().cpu().float().numpy()
        if arr.ndim != VIDEO_NDIM_5D or tuple(arr.shape) != (bsz, lch, ltime, lh, lw):
            raise VideoUSDUError(f"latent tile shape mismatch at ({lx},{ly}): got {arr.shape}, expected {(bsz, lch, ltime, lh, lw)}")
        pt = f_lat if ly > 0 else 0
        pb = f_lat if (ly + lh) < lh_full else 0
        pl = f_lat if lx > 0 else 0
        pr = f_lat if (lx + lw) < lw_full else 0
        m2 = _make_feather_mask_2d(lh, lw, pt, pb, pl, pr)
        wsum[ly : ly + lh, lx : lx + lw] += m2
        acc[..., ly : ly + lh, lx : lx + lw] += arr * m2[None, None, None, :, :]

    if float(wsum.min()) <= 0.0:
        raise VideoUSDUError("Video USDU latent tiles do not cover entire canvas")
    merged = acc / np.maximum(wsum, MASK_EPS)[None, None, None, :, :]
    if is_np:
        return np.ascontiguousarray(merged)
    import torch

    return torch.from_numpy(np.ascontiguousarray(merged)).to(dtype=first.dtype, device=first.device)


def blend_video_usdu_tiles(
    canvas_w: int,
    canvas_h: int,
    tile_pairs: Sequence[tuple[dict[str, Any], np.ndarray]],
    *,
    feather_px: int = DEFAULT_TILE_PADDING,
    frame_limit: int | None = None,
) -> np.ndarray:
    """Memory-bounded parallel partition-of-unity 2D cosine feather blend of [F, th, tw, 3] tiles."""
    if not tile_pairs:
        raise VideoUSDUError("blend_video_usdu_tiles requires at least one tile")
    cw = _check_int(canvas_w, "canvas_w")
    ch = _check_int(canvas_h, "canvas_h")
    if cw <= 0 or ch <= 0:
        raise VideoUSDUError(f"canvas dimensions must be positive, got {cw}x{ch}")
    f_all = int(tile_pairs[0][1].shape[0])
    f_out = min(f_all, int(frame_limit)) if frame_limit is not None else f_all
    if f_out < 1:
        raise VideoUSDUError(f"invalid frame_limit {frame_limit!r} for {f_all} frames")
    fpx = max(0, int(feather_px))

    masks: list[tuple[int, int, int, int, np.ndarray]] = []
    wsum = np.zeros((ch, cw, 1), dtype=np.float32)
    for spec, arr in tile_pairs:
        x, y, w, h = int(spec["x"]), int(spec["y"]), int(spec["w"]), int(spec["h"])
        if x < 0 or y < 0 or w <= 0 or h <= 0 or (x + w) > cw or (y + h) > ch:
            raise VideoUSDUError(f"tile_spec {spec} out of canvas bounds {cw}x{ch}")
        if arr.ndim != VIDEO_NDIM_4D or int(arr.shape[0]) < f_out or tuple(arr.shape[1:]) != (h, w, RGB_CHANNELS):
            raise VideoUSDUError(f"tile shape mismatch at ({x},{y}): got {arr.shape}, expected (>={f_out}, {h}, {w}, 3)")
        pt = fpx if y > 0 else 0
        pb = fpx if (y + h) < ch else 0
        pl = fpx if x > 0 else 0
        pr = fpx if (x + w) < cw else 0
        m3 = _make_feather_mask_2d(h, w, pt, pb, pl, pr)[..., None]
        masks.append((x, y, w, h, m3))
        wsum[y : y + h, x : x + w] += m3
    if float(wsum.min()) <= 0.0:
        raise VideoUSDUError("Video USDU tiles do not cover entire canvas")
    inv_wsum = 1.0 / np.maximum(wsum, MASK_EPS)

    out = np.empty((f_out, ch, cw, RGB_CHANNELS), dtype=np.uint8)

    def _blend_range(lo: int, hi: int) -> None:
        acc = np.empty((ch, cw, RGB_CHANNELS), dtype=np.float32)
        for fi in range(lo, hi):
            acc.fill(0.0)
            for (x, y, w, h, m3), (_sp, arr) in zip(masks, tile_pairs):
                acc[y : y + h, x : x + w] += arr[fi].astype(np.float32, copy=False) * m3
            out[fi] = np.clip(np.rint(acc * inv_wsum), 0.0, UINT8_MAX_F).astype(np.uint8)

    workers = min(BLEND_WORKERS, f_out)
    if workers >= MIN_PAR_FRAMES:
        chunk = (f_out + workers - 1) // workers
        spans = [(i, min(f_out, i + chunk)) for i in range(0, f_out, chunk)]
        with ThreadPoolExecutor(max_workers=len(spans), thread_name_prefix="vusdu-bl") as pool:
            list(pool.map(lambda s: _blend_range(s[0], s[1]), spans))
    else:
        _blend_range(0, f_out)
    return out


def _composite_video_seam_tiles(
    base_u8: np.ndarray,
    seam_pairs: Sequence[tuple[dict[str, Any], np.ndarray]],
    *,
    feather_px: int,
) -> np.ndarray:
    if base_u8.ndim != VIDEO_NDIM_4D or int(base_u8.shape[-1]) != RGB_CHANNELS:
        raise VideoUSDUError(f"base_u8 must have shape [F, H, W, 3], got {base_u8.shape}")
    f_out, ch, cw, _ = (int(d) for d in base_u8.shape)
    out = base_u8.copy()
    fpx = max(MIN_TILE_PADDING, int(feather_px))
    for spec, arr in seam_pairs:
        x, y, w, h = int(spec["x"]), int(spec["y"]), int(spec["w"]), int(spec["h"])
        if x < 0 or y < 0 or w <= 0 or h <= 0 or (x + w) > cw or (y + h) > ch:
            raise VideoUSDUError(f"seam tile_spec {spec} out of canvas bounds {cw}x{ch}")
        if arr.ndim != VIDEO_NDIM_4D or int(arr.shape[0]) < f_out or tuple(arr.shape[1:]) != (h, w, RGB_CHANNELS):
            raise VideoUSDUError(
                f"seam tile shape mismatch at ({x},{y}): got {arr.shape}, expected (>={f_out}, {h}, {w}, {RGB_CHANNELS})"
            )
        pt = fpx if y > 0 else 0
        pb = fpx if (y + h) < ch else 0
        pl = fpx if x > 0 else 0
        pr = fpx if (x + w) < cw else 0
        alpha = _make_feather_mask_2d(h, w, pt, pb, pl, pr)[..., None]
        for fi in range(f_out):
            dst_f = out[fi, y : y + h, x : x + w].astype(np.float32)
            src_f = arr[fi].astype(np.float32)
            out[fi, y : y + h, x : x + w] = np.clip(np.rint((1.0 - alpha) * dst_f + alpha * src_f), 0.0, UINT8_MAX_F).astype(np.uint8)
    return out


class _SharedTileAVNoise:
    """Deterministic ComfyUI Noise adapter injecting a cropped shared video latent noise + silent audio noise."""

    def __init__(self, v_noise: Any, a_shape: tuple[int, ...], seed: int) -> None:
        self._v_noise = v_noise
        self._a_shape = tuple(int(d) for d in a_shape)
        self.seed = int(seed) % SEED_MODULUS

    def generate_noise(self, input_latent: dict[str, Any]) -> Any:
        import torch
        import comfy.nested_tensor

        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        a_noise = torch.randn(self._a_shape, dtype=torch.float32, generator=gen, device="cpu")
        return comfy.nested_tensor.NestedTensor((self._v_noise.to(dtype=torch.float32, device="cpu"), a_noise))


def _resolve_h3_3card_modules() -> list[Any]:
    """Return all loaded copies of h3_3card_nodes.py (handles ComfyUI custom_nodes dual-copy loading)."""
    from . import nodes as h3_nodes

    mods = list(h3_nodes._iter_h3_3card_modules())
    if not mods:
        try:
            import h3_3card_nodes as _h3c

            mods.append(_h3c)
        except Exception:
            pass
    return mods


def run_local_video_usdu(
    src_frames_u8: np.ndarray,
    *,
    model: Any,
    clip: Any,
    video_vae: Any,
    width: int,
    height: int,
    prompt: str = DEFAULT_PROMPT,
    negative_prompt: str = DEFAULT_NEGATIVE,
    tile_w: int = DEFAULT_TILE_W,
    tile_h: int = DEFAULT_TILE_H,
    tile_padding: int = DEFAULT_TILE_PADDING,
    denoise: float = DEFAULT_DENOISE,
    steps: int = DEFAULT_STEPS,
    cfg_video: float = DEFAULT_CFG_VIDEO,
    shift_video: float = DEFAULT_SHIFT_VIDEO,
    seed: int = DEFAULT_SEED,
    fps: float = DEFAULT_FPS,
    seam_fix: bool = False,
    blend_space: str = DEFAULT_BLEND_SPACE,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run resident 4x P150 3D Video-DiT tiled V2V upscale in-process on ComfyUI (:8188)."""
    if blend_space not in VALID_BLEND_SPACES:
        raise VideoUSDUError(f"blend_space must be one of {VALID_BLEND_SPACES}, got {blend_space!r}")
    if isinstance(denoise, bool) or not math.isfinite(float(denoise)) or not (MIN_DENOISE <= float(denoise) <= MAX_DENOISE):
        raise VideoUSDUError(f"denoise must be in [{MIN_DENOISE}..{MAX_DENOISE}], got {denoise!r}")
    steps_i = _check_int(steps, "steps")
    if not (MIN_STEPS <= steps_i <= MAX_STEPS):
        raise VideoUSDUError(f"steps must be in [{MIN_STEPS}..{MAX_STEPS}], got {steps_i}")
    if isinstance(cfg_video, bool) or not math.isfinite(float(cfg_video)) or not (MIN_CFG_VIDEO <= float(cfg_video) <= MAX_CFG_VIDEO):
        raise VideoUSDUError(f"cfg_video must be in [{MIN_CFG_VIDEO}..{MAX_CFG_VIDEO}], got {cfg_video!r}")
    if (
        isinstance(shift_video, bool)
        or not isinstance(shift_video, (int, float))
        or not math.isfinite(float(shift_video))
        or float(shift_video) <= 0.0
    ):
        raise VideoUSDUError(f"shift_video must be a finite positive number, got {shift_video!r}")
    seed_i = _check_int(seed, "seed")

    import torch
    import comfy.nested_tensor
    from comfy_extras.nodes_custom_sampler import BasicScheduler, SamplerCustomAdvanced
    from . import nodes as h3_nodes

    t0 = time.perf_counter()
    stage_s = {"resize_s": 0.0, "encode_s": 0.0, "sample_s": 0.0, "decode_s": 0.0, "blend_s": 0.0}
    tiles = plan_video_usdu_tiles(width, height, tile_w=tile_w, tile_h=tile_h, tile_padding=tile_padding, seam_fix=seam_fix)
    grid_specs = [t for t in tiles if t["pass"] == "grid"]
    seam_specs = [t for t in tiles if t["pass"] == "seam"]

    # 1. Parallel Lanczos3 resize to target canvas + pad to legal 17k+5 video length
    tr0 = time.perf_counter()
    base_u8 = _resize_frames_lanczos(src_frames_u8, width, height)
    padded_u8, orig_f, pad_n = pad_video_frames_17k5(base_u8)
    padded_f = int(padded_u8.shape[0])
    del base_u8
    stage_s["resize_s"] = round(time.perf_counter() - tr0, ROUND_DIGITS)

    # 2. Text conditioning ONCE (TokenRefiner LRU hits on tiles 2..N)
    clean_pos = str(prompt or DEFAULT_PROMPT).strip() or DEFAULT_PROMPT
    clean_neg = str(negative_prompt or DEFAULT_NEGATIVE).strip() or DEFAULT_NEGATIVE
    pos_cond = clip.encode_from_tokens_scheduled(clip.tokenize(clean_pos))
    neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(clean_neg)) if float(cfg_video) > MIN_CFG_VIDEO else None

    hooks = h3_nodes._get_sampler_hooks()
    model_s = hooks.sigma_shift(model, float(shift_video), DEFAULT_SHIFT_AUDIO) if hooks.sigma_shift is not None else model
    if float(cfg_video) <= MIN_CFG_VIDEO:
        guider = hooks.build_basic_guider(model_s, pos_cond)
    else:
        guider = hooks.build_av_guider(
            model_s,
            pos_cond,
            neg_cond,
            "apg",
            float(cfg_video),
            1.0,
            0.0,
            1.0,
            DEFAULT_APG_ETA,
            DEFAULT_APG_NORM_THRESH,
            1,
        )

    # Locate all loaded copies of h3_3card_nodes (ComfyUI custom_nodes dual-copy safe, LESSONS.md 2026-12-23)
    c3_mods = _resolve_h3_3card_modules()
    batch_enc_fn = None
    for c3_m in c3_mods:
        cand = getattr(c3_m, "_batch_encode_ref_videos", None)
        if callable(cand):
            batch_enc_fn = cand
            break

    def _encode_tiles_single_pass(canvas_padded_u8: np.ndarray, specs: Sequence[dict[str, Any]]) -> list[torch.Tensor]:
        """Encode full padded canvas ONCE (single uint8->f32 pass, zero overlap padding drift) and slice 16-aligned tile latents."""
        te0 = time.perf_counter()
        full_t = torch.from_numpy(canvas_padded_u8).to(dtype=torch.float32).div_(UINT8_MAX_F).contiguous()
        if callable(batch_enc_fn):
            full_lat = batch_enc_fn(video_vae, [full_t])[0]
        else:
            full_lat = video_vae.encode(full_t)
        del full_t
        exp_lh = height // LATENT_SPATIAL_STRIDE
        exp_lw = width // LATENT_SPATIAL_STRIDE
        if int(full_lat.shape[-2]) == exp_lh and int(full_lat.shape[-1]) == exp_lw:
            res = [slice_shared_latent_noise(full_lat, sp) for sp in specs]
        else:
            t_list = [
                torch.from_numpy(
                    canvas_padded_u8[:, sp["y"] : sp["y"] + sp["h"], sp["x"] : sp["x"] + sp["w"], :]
                ).to(dtype=torch.float32).div_(UINT8_MAX_F).contiguous()
                for sp in specs
            ]
            res = list(batch_enc_fn(video_vae, t_list)) if callable(batch_enc_fn) else [video_vae.encode(t) for t in t_list]
        stage_s["encode_s"] = round(stage_s["encode_s"] + (time.perf_counter() - te0), ROUND_DIGITS)
        return res

    def _decode_video_only(v_lat: torch.Tensor) -> np.ndarray:
        td0 = time.perf_counter()
        with torch.no_grad():
            imgs = video_vae.decode(v_lat)
        if imgs.ndim == VIDEO_NDIM_5D:
            imgs = imgs[0] if imgs.shape[0] == 1 else imgs.reshape(-1, imgs.shape[IMG_DIM_H], imgs.shape[-2], imgs.shape[-1])
        arr = imgs.detach().cpu().float().numpy()
        out_u8 = np.clip(np.rint(arr * UINT8_MAX_F), 0.0, UINT8_MAX_F).astype(np.uint8)
        stage_s["decode_s"] = round(stage_s["decode_s"] + (time.perf_counter() - td0), ROUND_DIGITS)
        return out_u8

    audio_t = compute_audio_latent_t(padded_f, fps=fps)
    a_lat = torch.zeros((1, AUDIO_LATENT_CHANNELS, AUDIO_LATENT_STEREO, audio_t), dtype=torch.float32)

    def _sample_tiles(canvas_padded_u8: np.ndarray, specs: Sequence[dict[str, Any]], pass_denoise: float, pass_seed: int) -> list[tuple[dict[str, Any], torch.Tensor]]:
        v_lats = _encode_tiles_single_pass(canvas_padded_u8, specs)
        lat_ch = int(v_lats[0].shape[1])
        lat_t = int(v_lats[0].shape[2])
        gen_full = torch.Generator(device="cpu").manual_seed(int(pass_seed) % SEED_MODULUS)
        full_noise = torch.randn(
            (1, lat_ch, lat_t, height // LATENT_SPATIAL_STRIDE, width // LATENT_SPATIAL_STRIDE),
            dtype=torch.float32,
            generator=gen_full,
        )
        sigmas = BasicScheduler.execute(model_s, "beta57", steps_i, float(pass_denoise))[0]
        sampler = hooks.build_sampler(DEFAULT_ETA, "multistep/res_2m", int(pass_seed) % SEED_MODULUS)
        ts0 = time.perf_counter()
        lat_pairs: list[tuple[dict[str, Any], torch.Tensor]] = []
        for idx, (sp, v_lat) in enumerate(zip(specs, v_lats)):
            v_noise_t = slice_shared_latent_noise(full_noise, sp)
            noise_obj = _SharedTileAVNoise(v_noise_t, tuple(a_lat.shape), int(pass_seed) + idx)
            latent_in = {"samples": comfy.nested_tensor.NestedTensor((v_lat.to(dtype=torch.float32, device="cpu"), a_lat))}
            out_lat = SamplerCustomAdvanced.execute(noise_obj, guider, sampler, sigmas, latent_in)[0]
            out_samples = out_lat["samples"]
            out_v = out_samples.unbind()[0] if getattr(out_samples, "is_nested", False) else out_samples
            lat_pairs.append((sp, out_v))
        stage_s["sample_s"] = round(stage_s["sample_s"] + (time.perf_counter() - ts0), ROUND_DIGITS)
        return lat_pairs

    # HARDEN-1 + VULN-2: suppress h3_3card_nodes's streaming MP4 pipe across ALL loaded copies
    sup_fns = [getattr(c3_m, "set_suppress_stream_pipe", None) for c3_m in c3_mods]
    for fn in sup_fns:
        if callable(fn):
            fn(True)
    try:
        grid_lat_pairs = _sample_tiles(padded_u8, grid_specs, float(denoise), seed_i)
        del padded_u8
        if blend_space == BLEND_SPACE_LATENT:
            tb0 = time.perf_counter()
            merged_lat = blend_video_usdu_latents(width, height, grid_lat_pairs, feather_px=tile_padding)
            stage_s["blend_s"] = round(stage_s["blend_s"] + (time.perf_counter() - tb0), ROUND_DIGITS)
            merged_pad = _decode_video_only(merged_lat)
            if merged_pad.ndim != VIDEO_NDIM_4D or int(merged_pad.shape[0]) < orig_f or (int(merged_pad.shape[1]), int(merged_pad.shape[2])) != (height, width):
                raise VideoUSDUError(f"decoded full-canvas shape {merged_pad.shape} incompatible with ({orig_f}, {height}, {width}, {RGB_CHANNELS})")
            merged = np.ascontiguousarray(merged_pad[:orig_f])
            del merged_pad
        else:
            grid_pairs = [(sp, _decode_video_only(ov)) for sp, ov in grid_lat_pairs]
            tb0 = time.perf_counter()
            merged = blend_video_usdu_tiles(width, height, grid_pairs, feather_px=tile_padding, frame_limit=orig_f)
            stage_s["blend_s"] = round(stage_s["blend_s"] + (time.perf_counter() - tb0), ROUND_DIGITS)
        if seam_specs:
            seam_pad, _, _ = pad_video_frames_17k5(merged)
            seam_den = max(MIN_DENOISE, round(float(denoise) * SEAM_DENOISE_RATIO, ROUND_DIGITS))
            seam_lat_pairs = _sample_tiles(seam_pad, seam_specs, seam_den, seed_i + len(grid_specs) + 1)
            del seam_pad
            seam_pairs = [(sp, _decode_video_only(ov)) for sp, ov in seam_lat_pairs]
            tb1 = time.perf_counter()
            merged = _composite_video_seam_tiles(merged, seam_pairs, feather_px=tile_padding)
            stage_s["blend_s"] = round(stage_s["blend_s"] + (time.perf_counter() - tb1), ROUND_DIGITS)
    finally:
        for fn in sup_fns:
            if callable(fn):
                fn(False)

    elapsed_s = round(time.perf_counter() - t0, ROUND_DIGITS)
    metrics = {
        "backend": "tt-usdu-video",
        "out_size": f"{width}x{height}",
        "orig_frames": orig_f,
        "padded_frames": padded_f,
        "pad_frames": pad_n,
        "tiles": len(tiles),
        "tile_size": f"{grid_specs[0]['w']}x{grid_specs[0]['h']}",
        "denoise": float(denoise),
        "steps": steps_i,
        "cfg_video": float(cfg_video),
        "seam_fix": bool(seam_fix),
        "blend_space": str(blend_space),
        "stage_s": stage_s,
        "elapsed_s": elapsed_s,
    }
    return merged, metrics
