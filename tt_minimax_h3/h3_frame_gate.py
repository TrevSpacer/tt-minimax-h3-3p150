# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Permanent per-frame quality gate & auto-retry wrapper for MiniMax H3 Video + Image.

Checks EVERY frame individually (worst-frame extremum, NEVER an average):
  1. 16 px dot/grid pattern (`p16` 1D power-spectrum peak ratio + `s16` boundary seam ratio).
  2. 8 px dot/grid pattern (`p8` 1D power-spectrum peak ratio + `s8` boundary seam ratio).
  3. Loss of detail after frame 0 (per-frame & 3-frame sustained Laplacian HF ratio vs frame 0).
  4. Temporal flicker (worst 2nd-order luminance & HF texture oscillation).
  5. Sudden jumps (worst inter-frame MAD & spike ratio).
  6. Broken faces, hands, or rope (isolated dark-dot scatter spike + injectable visual/VLM defect hook).

Also exports the 5 worst frames at 1:1 native resolution for visual review and provides
`render_with_gate_retry` (up to 3 new seeds on failure; never marks a failed clip as good).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Callable, Sequence

import numpy as np
from PIL import Image, ImageOps

_FG_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _FG_TOOLS_DIR not in sys.path:
    sys.path.insert(0, _FG_TOOLS_DIR)
import h3_core_io as _core_io  # noqa: E402

LUMA_R = 0.299
LUMA_G = 0.587
LUMA_B = 0.114
CHROMA_CB_R = -0.168736
CHROMA_CB_G = -0.331264
CHROMA_CB_B = 0.500000
CHROMA_CR_R = 0.500000
CHROMA_CR_G = -0.418688
CHROMA_CR_B = -0.081312
EPS = 1e-6
HF_FLICKER_DENOM_FLOOR = 1.0
FFT_BG_RADIUS = 6
FFT_PEAK_EXCLUDE = 1
STRIDE_16 = 16
STRIDE_8 = 8
EDGE_MOD_16 = 15
EDGE_MOD_8 = 7
DARK_DOT_DROP_THRESH = 18.0
DARK_DOT_PCT_SCALE = 100.0
FLASH_MIN_STD = 12.0
FLASH_MAX_MEAN = 235.0
MAX_FLASH_CONSECUTIVE_FRAMES = 2
MAX_FLAT_POST_FRAME_FRAC = 0.15
ROLLING_DETAIL_WINDOW = 3
MEDIA_SUBPROC_TIMEOUT_S = 60.0
NSH_STD_OFFSET = 4.0
JUMP_RATIO_MIN_MAD = 28.0
JUMP_RATIO_FLOOR = 1.0
WORST_FRAME_COUNT = 5
DEFAULT_MAX_RETRIES = 3
RETRY_SEED_STRIDE = 1009
SEED_MODULUS = 2**31 - 1
RGB_CHANNELS = 3
MIN_FRAME_SIDE = 3
UINT16_MAX_F32 = 65535.0
WHITE_BG_RGBA = (255, 255, 255, 255)
RGB_IMAGE_NDIM = 3
RGB_VIDEO_NDIM = 4
MIN_INTERIOR_FRAMES = 3
MIN_FFT_SIDE = 32
DEFAULT_VLM_TIMEOUT_S = 120
PIXEL_U8_MAX = 255.0
UNIT_FLOAT_MAX = 1.5
UNIT_FLOAT_PCTL = 99.0
SINGLE_FRAME_MIN_STD = 1.0
LAP_CENTER_WEIGHT = 4.0
NEIGHBOR8_COUNT = 8.0
RANK_W_DETAIL = 2.5
RANK_W_P16 = 1.4
RANK_W_P8 = 1.2
RANK_W_HFLK = 2.5
RANK_W_CFLK = 0.25
RANK_W_DOT = 2.0
RANK_NORM_LFLK = 10.0
RANK_NORM_JMP = 30.0
RANK_NORM_CJMP = 25.0
RANK_FLAT_COLLAPSE_SCORE = 50.0
SAFE_PREFIX_RE = re.compile(r"^[A-Za-z0-9._-]+$")
UNSAFE_PREFIX_CHARS_RE = re.compile(r"[^A-Za-z0-9._-]+")

# Calibrated against 12 pristine_bf16 gold clips (PASS) vs broken Floor 6 V1/V2/V3 (FAIL)
DEFAULT_MAX_P16_POWER = 2.05
DEFAULT_MAX_P8_POWER = 1.80
DEFAULT_MIN_DETAIL_RATIO = 0.15
DEFAULT_MAX_LUMA_FLICKER = 12.0
DEFAULT_MAX_HF_FLICKER = 0.35
DEFAULT_MAX_JUMP_MAD = 72.0
DEFAULT_MAX_JUMP_RATIO = 6.5
DEFAULT_MAX_DARK_DOT_DELTA_PCT = 1.20
DEFAULT_MAX_CHROMA_FLICKER = 12.0
DEFAULT_MAX_CHROMA_JUMP = 45.0
DEFAULT_IMAGE_MAX_P16_POWER = 2.05
DEFAULT_IMAGE_MAX_P8_POWER = 1.80


@dataclass(frozen=True)
class GateThresholds:
    max_p16: float = DEFAULT_MAX_P16_POWER
    max_p8: float = DEFAULT_MAX_P8_POWER
    min_detail_ratio: float = DEFAULT_MIN_DETAIL_RATIO
    max_luma_flicker: float = DEFAULT_MAX_LUMA_FLICKER
    max_hf_flicker: float = DEFAULT_MAX_HF_FLICKER
    max_jump_mad: float = DEFAULT_MAX_JUMP_MAD
    max_jump_ratio: float = DEFAULT_MAX_JUMP_RATIO
    max_dark_dot_delta_pct: float = DEFAULT_MAX_DARK_DOT_DELTA_PCT
    max_chroma_flicker: float = DEFAULT_MAX_CHROMA_FLICKER
    max_chroma_jump: float = DEFAULT_MAX_CHROMA_JUMP


DEFAULT_THRESHOLDS = GateThresholds()


@dataclass
class FrameMetrics:
    frame_idx: int
    p16: float
    p8: float
    s16: float
    s8: float
    lap_hf: float
    detail_ratio: float
    dark_dot_pct: float
    luma_mean: float
    luma_std: float
    jump_mad: float = 0.0
    luma_flicker: float = 0.0
    hf_flicker: float = 0.0
    cb_mean: float = 0.0
    cr_mean: float = 0.0
    chroma_jump: float = 0.0
    chroma_flicker: float = 0.0


@dataclass
class GateReport:
    passed: bool
    num_frames: int
    width: int
    height: int
    max_p16: float
    worst_p16_frame: int
    max_p8: float
    worst_p8_frame: int
    max_s16: float
    worst_s16_frame: int
    max_s8: float
    worst_s8_frame: int
    min_detail_ratio: float
    min_detail_3f: float
    worst_detail_frame: int
    max_luma_flicker: float
    worst_luma_flicker_frame: int
    max_hf_flicker: float
    worst_hf_flicker_frame: int
    max_jump_mad: float
    max_jump_ratio: float
    worst_jump_frame: int
    max_dark_dot_delta_pct: float
    worst_dark_dot_frame: int
    worst_frames: list[int]
    failures: list[str]
    per_frame: list[FrameMetrics] = field(default_factory=list, repr=False)
    max_chroma_flicker: float = 0.0
    worst_chroma_flicker_frame: int = 0
    max_chroma_jump: float = 0.0
    worst_chroma_jump_frame: int = 0

    def to_summary_dict(self) -> dict:
        d = asdict(self)
        d.pop("per_frame", None)
        return d


@dataclass
class RetryAttempt:
    attempt: int
    seed: int
    path: str
    passed: bool
    failures: list[str]
    summary: dict


@dataclass
class RetryGateResult:
    passed: bool
    chosen_path: str | None
    chosen_seed: int | None
    chosen_report: GateReport | None
    attempts: list[RetryAttempt]
    failure_summary: str


def _fft_peak_ratio_1d(spectrum: np.ndarray, bin_k: int) -> float:
    n = int(spectrum.shape[0])
    if bin_k <= 1 or bin_k >= n - 1:
        return 1.0
    lo = max(1, bin_k - FFT_BG_RADIUS)
    hi = min(n, bin_k + FFT_BG_RADIUS + 1)
    left = spectrum[lo : max(lo, bin_k - FFT_PEAK_EXCLUDE)]
    right = spectrum[min(hi, bin_k + FFT_PEAK_EXCLUDE + 1) : hi]
    bg_vals = np.concatenate([left, right])
    if bg_vals.size == 0:
        return 1.0
    bg = float(np.median(bg_vals)) + EPS
    return float(spectrum[bin_k] / bg)


def _seam_ratio_1d(diffs: np.ndarray, stride: int, offset: int, exclude_stride: int | None = None) -> float:
    n = int(diffs.shape[0])
    if n <= stride:
        return 1.0
    sel = np.zeros(n, dtype=bool)
    sel[offset::stride] = True
    if not sel.any():
        return 1.0
    if exclude_stride is not None:
        excl = np.zeros(n, dtype=bool)
        excl[(exclude_stride - 1) :: exclude_stride] = True
        bg = diffs[~excl]
    else:
        bg = diffs[~sel]
    if bg.size == 0:
        return 1.0
    return float(diffs[sel].mean() / (float(bg.mean()) + EPS))


def _measure_single_luma(lum: np.ndarray, frame_idx: int) -> FrameMetrics:
    h, w = lum.shape
    dx = np.abs(lum[:, 1:] - lum[:, :-1]).mean(axis=0)
    dy = np.abs(lum[1:, :] - lum[:-1, :]).mean(axis=1)
    s16 = max(
        _seam_ratio_1d(dx, STRIDE_16, EDGE_MOD_16),
        _seam_ratio_1d(dy, STRIDE_16, EDGE_MOD_16),
    )
    s8 = max(
        _seam_ratio_1d(dx, STRIDE_16, EDGE_MOD_8, exclude_stride=STRIDE_8),
        _seam_ratio_1d(dy, STRIDE_16, EDGE_MOD_8, exclude_stride=STRIDE_8),
    )

    p16 = 1.0
    p8 = 1.0
    w16 = (w // STRIDE_16) * STRIDE_16
    h16 = (h // STRIDE_16) * STRIDE_16
    if w16 >= MIN_FFT_SIDE and h16 >= MIN_FFT_SIDE:
        lum_x = lum if w16 == w else lum[:, :w16]
        lum_y = lum if h16 == h else lum[:h16, :]
        row_c = lum_x - lum_x.mean(axis=1, keepdims=True)
        col_c = lum_y - lum_y.mean(axis=0, keepdims=True)
        fx = (np.abs(np.fft.rfft(row_c, axis=1)) ** 2).mean(axis=0)
        fy = (np.abs(np.fft.rfft(col_c, axis=0)) ** 2).mean(axis=1)
        p16 = max(_fft_peak_ratio_1d(fx, w16 // STRIDE_16), _fft_peak_ratio_1d(fy, h16 // STRIDE_16))
        p8 = max(_fft_peak_ratio_1d(fx, w16 // STRIDE_8), _fft_peak_ratio_1d(fy, h16 // STRIDE_8))

    lap = float(
        np.abs(
            LAP_CENTER_WEIGHT * lum[1:-1, 1:-1]
            - lum[:-2, 1:-1]
            - lum[2:, 1:-1]
            - lum[1:-1, :-2]
            - lum[1:-1, 2:]
        ).mean()
    )
    nb8 = (
        lum[:-2, :-2] + lum[:-2, 1:-1] + lum[:-2, 2:]
        + lum[1:-1, :-2] + lum[1:-1, 2:]
        + lum[2:, :-2] + lum[2:, 1:-1] + lum[2:, 2:]
    ) / NEIGHBOR8_COUNT
    dark_dot_pct = float(((nb8 - lum[1:-1, 1:-1]) > DARK_DOT_DROP_THRESH).mean() * DARK_DOT_PCT_SCALE)
    return FrameMetrics(
        frame_idx=frame_idx,
        p16=p16,
        p8=p8,
        s16=s16,
        s8=s8,
        lap_hf=lap,
        detail_ratio=1.0,
        dark_dot_pct=dark_dot_pct,
        luma_mean=float(lum.mean()),
        luma_std=float(lum.std()),
    )


def _rank_worst_frames(
    metrics: Sequence[FrameMetrics],
    k: int = WORST_FRAME_COUNT,
    *,
    dot0: float = 0.0,
    brief_flash_indices: set[int] | None = None,
    pinned_frames: Sequence[int] = (),
) -> list[int]:
    if not metrics:
        return []
    n = len(metrics)
    take = min(k, n)
    brief = brief_flash_indices or set()
    scores: list[tuple[float, int]] = []
    for fm in metrics:
        is_flat = fm.luma_std < FLASH_MIN_STD or fm.luma_mean > FLASH_MAX_MEAN
        is_brief_flash = is_flat and (fm.frame_idx in brief)
        det_pen = 0.0 if (fm.frame_idx == 0 or is_brief_flash) else max(0.0, 1.0 - fm.detail_ratio) * RANK_W_DETAIL
        flat_pen = RANK_FLAT_COLLAPSE_SCORE if (is_flat and not is_brief_flash and (n == 1 or fm.frame_idx > 0)) else 0.0
        sc = (
            max(0.0, fm.p16 - 1.0) * RANK_W_P16
            + max(0.0, fm.p8 - 1.0) * RANK_W_P8
            + max(0.0, fm.s16 - 1.0)
            + det_pen
            + flat_pen
            + fm.luma_flicker / RANK_NORM_LFLK
            + fm.hf_flicker * RANK_W_HFLK
            + fm.chroma_flicker * RANK_W_CFLK
            + fm.chroma_jump / RANK_NORM_CJMP
            + fm.jump_mad / RANK_NORM_JMP
            + max(0.0, fm.dark_dot_pct - dot0) * RANK_W_DOT
        )
        scores.append((sc, fm.frame_idx))
    scores.sort(key=lambda item: (-item[0], item[1]))
    chosen: list[int] = []
    for pf in pinned_frames:
        pi = int(pf)
        if 0 <= pi < n and pi not in chosen and len(chosen) < take:
            chosen.append(pi)
    for _, idx in scores:
        if idx not in chosen and len(chosen) < take:
            chosen.append(idx)
    return chosen


def evaluate_frames(
    frames_rgb: np.ndarray,
    *,
    thresholds: GateThresholds = DEFAULT_THRESHOLDS,
    visual_defect_fn: Callable[[np.ndarray, list[int]], list[str]] | None = None,
) -> GateReport:
    """Evaluate EVERY frame of [T, H, W, 3] RGB uint8/float32 array (never averages away bad frames)."""
    if frames_rgb.ndim == RGB_IMAGE_NDIM:
        frames_rgb = frames_rgb[None, ...]
    if frames_rgb.ndim != RGB_VIDEO_NDIM or frames_rgb.shape[-1] != RGB_CHANNELS:
        raise ValueError(f"Expected [T, H, W, 3] RGB array, got {frames_rgb.shape}")
    n_frames, height, width, _ = [int(v) for v in frames_rgb.shape]
    if n_frames <= 0:
        raise ValueError("Cannot evaluate empty frame sequence")
    if height < MIN_FRAME_SIDE or width < MIN_FRAME_SIDE:
        raise ValueError(
            f"Frame dimensions {height}x{width} smaller than minimum {MIN_FRAME_SIDE}x{MIN_FRAME_SIDE}"
        )

    is_u16 = frames_rgb.dtype == np.uint16
    is_float = np.issubdtype(frames_rgb.dtype, np.floating)
    scale = (PIXEL_U8_MAX / UINT16_MAX_F32) if is_u16 else 1.0
    if is_float:
        p99_max = float("-inf")
        bad_n = 0
        bad_frames: list[int] = []
        for t in range(n_frames):
            fr_t = frames_rgb[t]
            fin = np.isfinite(fr_t)
            if not np.all(fin):
                bad_n += int(np.count_nonzero(~fin))
                bad_frames.append(t)
            elif p99_max <= UNIT_FLOAT_MAX:
                v_max = float(fr_t.max())
                if v_max <= UNIT_FLOAT_MAX:
                    if v_max > p99_max:
                        p99_max = v_max
                else:
                    v_p99 = float(np.percentile(fr_t, UNIT_FLOAT_PCTL))
                    if v_p99 > p99_max:
                        p99_max = v_p99
        if bad_n > 0:
            first_bad = bad_frames[0] if bad_frames else 0
            return GateReport(
                passed=False,
                num_frames=n_frames,
                width=width,
                height=height,
                max_p16=0.0,
                worst_p16_frame=first_bad,
                max_p8=0.0,
                worst_p8_frame=first_bad,
                max_s16=0.0,
                worst_s16_frame=first_bad,
                max_s8=0.0,
                worst_s8_frame=first_bad,
                min_detail_ratio=0.0,
                min_detail_3f=0.0,
                worst_detail_frame=first_bad,
                max_luma_flicker=0.0,
                worst_luma_flicker_frame=first_bad,
                max_hf_flicker=0.0,
                worst_hf_flicker_frame=first_bad,
                max_jump_mad=0.0,
                max_jump_ratio=0.0,
                worst_jump_frame=first_bad,
                max_dark_dot_delta_pct=0.0,
                worst_dark_dot_frame=first_bad,
                worst_frames=bad_frames[:WORST_FRAME_COUNT],
                failures=[f"non_finite_frames: {bad_n} NaN/Inf pixel value(s)"],
                per_frame=[],
            )
        if p99_max <= UNIT_FLOAT_MAX:
            scale = PIXEL_U8_MAX

    per_frame: list[FrameMetrics] = []
    chroma_stds: list[float] = []
    h_px, w_px = int(frames_rgb.shape[1]), int(frames_rgb.shape[2])
    r_f = np.empty((h_px, w_px), dtype=np.float32)
    g_f = np.empty((h_px, w_px), dtype=np.float32)
    b_f = np.empty((h_px, w_px), dtype=np.float32)
    lum_pair = (np.empty((h_px, w_px), dtype=np.float32), np.empty((h_px, w_px), dtype=np.float32))
    cb_pair = (np.empty((h_px, w_px), dtype=np.float32), np.empty((h_px, w_px), dtype=np.float32))
    cr_pair = (np.empty((h_px, w_px), dtype=np.float32), np.empty((h_px, w_px), dtype=np.float32))
    scratch = np.empty((h_px, w_px), dtype=np.float32)
    prev_lum: np.ndarray | None = None
    prev_cb: np.ndarray | None = None
    prev_cr: np.ndarray | None = None
    for t in range(n_frames):
        fr_t = frames_rgb[t]
        np.copyto(r_f, fr_t[..., 0], casting="unsafe")
        np.copyto(g_f, fr_t[..., 1], casting="unsafe")
        np.copyto(b_f, fr_t[..., 2], casting="unsafe")
        if scale != 1.0:
            r_f *= scale
            g_f *= scale
            b_f *= scale
        slot = t & 1
        cur_lum, cur_cb, cur_cr = lum_pair[slot], cb_pair[slot], cr_pair[slot]
        np.multiply(r_f, LUMA_R, out=cur_lum)
        np.multiply(g_f, LUMA_G, out=scratch)
        cur_lum += scratch
        np.multiply(b_f, LUMA_B, out=scratch)
        cur_lum += scratch
        np.multiply(r_f, CHROMA_CB_R, out=cur_cb)
        np.multiply(g_f, CHROMA_CB_G, out=scratch)
        cur_cb += scratch
        np.multiply(b_f, CHROMA_CB_B, out=scratch)
        cur_cb += scratch
        np.multiply(r_f, CHROMA_CR_R, out=cur_cr)
        np.multiply(g_f, CHROMA_CR_G, out=scratch)
        cur_cr += scratch
        np.multiply(b_f, CHROMA_CR_B, out=scratch)
        cur_cr += scratch
        fm = _measure_single_luma(cur_lum, t)
        fm.cb_mean = float(cur_cb.mean())
        fm.cr_mean = float(cur_cr.mean())
        chroma_stds.append(float(max(cur_cb.std(), cur_cr.std())))
        if prev_lum is not None and prev_cb is not None and prev_cr is not None:
            np.subtract(cur_lum, prev_lum, out=scratch)
            np.abs(scratch, out=scratch)
            fm.jump_mad = float(scratch.mean())
            np.subtract(cur_cb, prev_cb, out=scratch)
            np.abs(scratch, out=scratch)
            cb_jump = float(scratch.mean())
            np.subtract(cur_cr, prev_cr, out=scratch)
            np.abs(scratch, out=scratch)
            fm.chroma_jump = float(max(cb_jump, float(scratch.mean())))
        prev_lum, prev_cb, prev_cr = cur_lum, cur_cb, cur_cr
        per_frame.append(fm)

    anchor_fm = next(
        (m for m in per_frame if not (m.luma_std < FLASH_MIN_STD or m.luma_mean > FLASH_MAX_MEAN)),
        per_frame[0],
    )
    hf0 = max(anchor_fm.lap_hf, EPS)
    nsh0 = max(anchor_fm.lap_hf / (anchor_fm.luma_std + NSH_STD_OFFSET), EPS)
    dot0 = anchor_fm.dark_dot_pct

    for t in range(n_frames):
        nsh_t = per_frame[t].lap_hf / (per_frame[t].luma_std + NSH_STD_OFFSET)
        per_frame[t].detail_ratio = nsh_t / nsh0
    for t in range(1, n_frames - 1):
        mid_mean = 0.5 * (per_frame[t - 1].luma_mean + per_frame[t + 1].luma_mean)
        per_frame[t].luma_flicker = float(abs(per_frame[t].luma_mean - mid_mean))
        mid_hf = 0.5 * (per_frame[t - 1].lap_hf + per_frame[t + 1].lap_hf)
        hf_denom = max(mid_hf, hf0, HF_FLICKER_DENOM_FLOOR)
        per_frame[t].hf_flicker = float(abs(per_frame[t].lap_hf - mid_hf) / hf_denom)
        mid_cb = 0.5 * (per_frame[t - 1].cb_mean + per_frame[t + 1].cb_mean)
        mid_cr = 0.5 * (per_frame[t - 1].cr_mean + per_frame[t + 1].cr_mean)
        per_frame[t].chroma_flicker = float(
            max(abs(per_frame[t].cb_mean - mid_cb), abs(per_frame[t].cr_mean - mid_cr))
        )

    worst_p16_fm = max(per_frame, key=lambda m: m.p16)
    worst_p8_fm = max(per_frame, key=lambda m: m.p8)
    worst_s16_fm = max(per_frame, key=lambda m: m.s16)
    worst_s8_fm = max(per_frame, key=lambda m: m.s8)
    worst_dot_fm = max(per_frame, key=lambda m: m.dark_dot_pct - dot0)

    # Detail loss after frame 0: only exclude brief <=2-frame flash bursts; fail on sustained flat/blank collapse
    flat_flags = [
        (m.luma_std < FLASH_MIN_STD or m.luma_mean > FLASH_MAX_MEAN) for m in per_frame[1:]
    ]
    max_flat_run = 0
    cur_flat_run = 0
    brief_flash_indices: set[int] = set()
    run_start = 0
    for idx_rel, is_flat in enumerate(flat_flags):
        if is_flat:
            if cur_flat_run == 0:
                run_start = idx_rel
            cur_flat_run += 1
            if cur_flat_run > max_flat_run:
                max_flat_run = cur_flat_run
        else:
            if 0 < cur_flat_run <= MAX_FLASH_CONSECUTIVE_FRAMES:
                for j in range(run_start, run_start + cur_flat_run):
                    brief_flash_indices.add(j + 1)
            cur_flat_run = 0
    if 0 < cur_flat_run <= MAX_FLASH_CONSECUTIVE_FRAMES:
        for j in range(run_start, run_start + cur_flat_run):
            brief_flash_indices.add(j + 1)
    flat_count = sum(1 for fl in flat_flags if fl)
    flat_frac = (float(flat_count) / float(len(flat_flags))) if flat_flags else 0.0
    single_frame_flat = (
        n_frames == 1
        and per_frame[0].luma_std < SINGLE_FRAME_MIN_STD
        and chroma_stds[0] < SINGLE_FRAME_MIN_STD
    )
    all_frames_flat = n_frames > 1 and all(
        (m.luma_std < FLASH_MIN_STD or m.luma_mean > FLASH_MAX_MEAN) for m in per_frame
    )
    flat_collapse = single_frame_flat or all_frames_flat or (
        n_frames > 1
        and (max_flat_run > MAX_FLASH_CONSECUTIVE_FRAMES or flat_frac > MAX_FLAT_POST_FRAME_FRAC)
    )

    post_frames = [m for m in per_frame[1:] if m.frame_idx not in brief_flash_indices]
    if post_frames:
        worst_det_fm = min(post_frames, key=lambda m: m.detail_ratio)
        min_detail_ratio = worst_det_fm.detail_ratio
        worst_detail_frame = worst_det_fm.frame_idx
        if len(post_frames) >= ROLLING_DETAIL_WINDOW:
            ratios = [m.detail_ratio for m in post_frames]
            min_detail_3f = min(
                sum(ratios[i : i + ROLLING_DETAIL_WINDOW]) / float(ROLLING_DETAIL_WINDOW)
                for i in range(len(ratios) - ROLLING_DETAIL_WINDOW + 1)
            )
        else:
            min_detail_3f = min_detail_ratio
    else:
        min_detail_ratio = 0.0 if flat_collapse else 1.0
        min_detail_3f = min_detail_ratio
        worst_detail_frame = 1 if (flat_collapse and n_frames > 1) else 0

    interior = per_frame[1:-1] if n_frames >= MIN_INTERIOR_FRAMES else per_frame
    worst_lflk_fm = max(interior, key=lambda m: m.luma_flicker)
    worst_hflk_fm = max(interior, key=lambda m: m.hf_flicker)
    worst_cflk_fm = max(interior, key=lambda m: m.chroma_flicker)
    worst_jmp_fm = max(per_frame[1:], key=lambda m: m.jump_mad) if n_frames >= 2 else per_frame[0]
    worst_cjmp_fm = max(per_frame[1:], key=lambda m: m.chroma_jump) if n_frames >= 2 else per_frame[0]
    med_jmp = float(np.median([m.jump_mad for m in per_frame[1:]])) if n_frames >= 2 else 0.0
    max_jump_ratio = float(worst_jmp_fm.jump_mad / (med_jmp + JUMP_RATIO_FLOOR)) if n_frames >= 2 else 0.0
    max_dark_dot_delta = float(worst_dot_fm.dark_dot_pct - dot0)

    failures: list[str] = []
    pinned_fail_frames: list[int] = []

    if worst_p16_fm.p16 > thresholds.max_p16:
        failures.append(
            f"p16_dot_pattern: {worst_p16_fm.p16:.2f} > {thresholds.max_p16:.2f} at frame {worst_p16_fm.frame_idx}"
        )
        pinned_fail_frames.append(worst_p16_fm.frame_idx)
    if worst_p8_fm.p8 > thresholds.max_p8:
        failures.append(
            f"p8_dot_pattern: {worst_p8_fm.p8:.2f} > {thresholds.max_p8:.2f} at frame {worst_p8_fm.frame_idx}"
        )
        pinned_fail_frames.append(worst_p8_fm.frame_idx)
    if flat_collapse:
        if single_frame_flat:
            failures.append(
                f"flat_frame_collapse: single frame solid/blank (luma_std={per_frame[0].luma_std:.2f}, chroma_std={chroma_stds[0]:.2f})"
            )
            pinned_fail_frames.append(0)
        else:
            failures.append(
                f"flat_frame_collapse: max_run={max_flat_run} frames ({flat_count}/{len(flat_flags)} post-frames flat/blank)"
            )
            flat_first = next(
                (m.frame_idx for m in per_frame if (m.luma_std < FLASH_MIN_STD or m.luma_mean > FLASH_MAX_MEAN) and m.frame_idx not in brief_flash_indices),
                0,
            )
            pinned_fail_frames.append(flat_first)
    if n_frames > 1 and min_detail_ratio < thresholds.min_detail_ratio:
        failures.append(
            f"detail_loss: ratio={min_detail_ratio:.3f} < {thresholds.min_detail_ratio:.2f} at frame {worst_detail_frame}"
        )
        pinned_fail_frames.append(worst_detail_frame)
    if n_frames >= MIN_INTERIOR_FRAMES and worst_lflk_fm.luma_flicker > thresholds.max_luma_flicker:
        failures.append(
            f"luma_flicker: {worst_lflk_fm.luma_flicker:.2f} > {thresholds.max_luma_flicker:.2f} at frame {worst_lflk_fm.frame_idx}"
        )
        pinned_fail_frames.append(worst_lflk_fm.frame_idx)
    if n_frames >= MIN_INTERIOR_FRAMES and worst_hflk_fm.hf_flicker > thresholds.max_hf_flicker:
        failures.append(
            f"hf_texture_flicker: {worst_hflk_fm.hf_flicker:.3f} > {thresholds.max_hf_flicker:.2f} at frame {worst_hflk_fm.frame_idx}"
        )
        pinned_fail_frames.append(worst_hflk_fm.frame_idx)
    if n_frames >= MIN_INTERIOR_FRAMES and worst_cflk_fm.chroma_flicker > thresholds.max_chroma_flicker:
        failures.append(
            f"chroma_flicker: {worst_cflk_fm.chroma_flicker:.2f} > {thresholds.max_chroma_flicker:.2f} at frame {worst_cflk_fm.frame_idx}"
        )
        pinned_fail_frames.append(worst_cflk_fm.frame_idx)
    if n_frames >= 2 and worst_cjmp_fm.chroma_jump > thresholds.max_chroma_jump:
        failures.append(
            f"chroma_jump: {worst_cjmp_fm.chroma_jump:.2f} > {thresholds.max_chroma_jump:.2f} at frame {worst_cjmp_fm.frame_idx}"
        )
        pinned_fail_frames.append(worst_cjmp_fm.frame_idx)
    if n_frames >= 2 and (
        worst_jmp_fm.jump_mad > thresholds.max_jump_mad
        or (worst_jmp_fm.jump_mad > JUMP_RATIO_MIN_MAD and max_jump_ratio > thresholds.max_jump_ratio)
    ):
        failures.append(
            f"sudden_jump: mad={worst_jmp_fm.jump_mad:.1f} (ratio={max_jump_ratio:.1f}x) at frame {worst_jmp_fm.frame_idx}"
        )
        pinned_fail_frames.append(worst_jmp_fm.frame_idx)
    if n_frames > 1 and max_dark_dot_delta > thresholds.max_dark_dot_delta_pct:
        failures.append(
            f"dark_dot_scatter: +{max_dark_dot_delta:.2f}% > {thresholds.max_dark_dot_delta_pct:.2f}% at frame {worst_dot_fm.frame_idx}"
        )
        pinned_fail_frames.append(worst_dot_fm.frame_idx)
    worst_frames = _rank_worst_frames(
        per_frame,
        WORST_FRAME_COUNT,
        dot0=dot0,
        brief_flash_indices=brief_flash_indices,
        pinned_frames=pinned_fail_frames,
    )
    if visual_defect_fn is not None:
        v_issues = visual_defect_fn(frames_rgb, worst_frames)
        for msg in v_issues:
            if msg:
                failures.append(str(msg))

    return GateReport(
        passed=(len(failures) == 0),
        num_frames=n_frames,
        width=width,
        height=height,
        max_p16=worst_p16_fm.p16,
        worst_p16_frame=worst_p16_fm.frame_idx,
        max_p8=worst_p8_fm.p8,
        worst_p8_frame=worst_p8_fm.frame_idx,
        max_s16=worst_s16_fm.s16,
        worst_s16_frame=worst_s16_fm.frame_idx,
        max_s8=worst_s8_fm.s8,
        worst_s8_frame=worst_s8_fm.frame_idx,
        min_detail_ratio=min_detail_ratio,
        min_detail_3f=min_detail_3f,
        worst_detail_frame=worst_detail_frame,
        max_luma_flicker=worst_lflk_fm.luma_flicker,
        worst_luma_flicker_frame=worst_lflk_fm.frame_idx,
        max_hf_flicker=worst_hflk_fm.hf_flicker,
        worst_hf_flicker_frame=worst_hflk_fm.frame_idx,
        max_jump_mad=worst_jmp_fm.jump_mad,
        max_jump_ratio=max_jump_ratio,
        worst_jump_frame=worst_jmp_fm.frame_idx,
        max_dark_dot_delta_pct=max_dark_dot_delta,
        worst_dark_dot_frame=worst_dot_fm.frame_idx,
        worst_frames=worst_frames,
        failures=failures,
        per_frame=per_frame,
        max_chroma_flicker=worst_cflk_fm.chroma_flicker,
        worst_chroma_flicker_frame=worst_cflk_fm.frame_idx,
        max_chroma_jump=worst_cjmp_fm.chroma_jump,
        worst_chroma_jump_frame=worst_cjmp_fm.frame_idx,
    )


def _normalize_pil_rgb_u8(im: Image.Image) -> np.ndarray:
    im = ImageOps.exif_transpose(im)
    mode = im.mode
    if mode in ("I;16", "I;16L", "I;16B", "I;16N"):
        arr16 = np.asarray(im, dtype=np.float32)
        u8 = np.clip(np.rint(arr16 * (PIXEL_U8_MAX / UINT16_MAX_F32)), 0.0, PIXEL_U8_MAX).astype(np.uint8)
        return np.stack((u8, u8, u8), axis=-1)
    if mode == "I":
        arr_i = np.asarray(im, dtype=np.float32)
        hi = float(np.max(arr_i)) if arr_i.size else 0.0
        lo = float(np.min(arr_i)) if arr_i.size else 0.0
        if lo >= 0.0 and hi <= UINT16_MAX_F32 and hi > PIXEL_U8_MAX:
            u8 = np.clip(np.rint(arr_i * (PIXEL_U8_MAX / UINT16_MAX_F32)), 0.0, PIXEL_U8_MAX).astype(np.uint8)
        else:
            u8 = np.clip(np.rint(arr_i), 0.0, PIXEL_U8_MAX).astype(np.uint8)
        return np.stack((u8, u8, u8), axis=-1)
    if mode == "F":
        arr_f = np.nan_to_num(np.asarray(im, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
        hi = float(np.max(arr_f)) if arr_f.size else 0.0
        lo = float(np.min(arr_f)) if arr_f.size else 0.0
        scale_f = PIXEL_U8_MAX if (lo >= 0.0 and hi <= 1.0) else 1.0
        u8 = np.clip(np.rint(arr_f * scale_f), 0.0, PIXEL_U8_MAX).astype(np.uint8)
        return np.stack((u8, u8, u8), axis=-1)
    if mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, WHITE_BG_RGBA)
        return np.asarray(Image.alpha_composite(bg, rgba).convert("RGB"), dtype=np.uint8)
    return np.asarray(im.convert("RGB"), dtype=np.uint8)


MAX_PREALLOC_BYTES = 1024 * 1024 * 1024
MAX_PREALLOC_FRAMES = 4096


def load_media_frames_rgb(path: str | Path) -> np.ndarray:
    """Load an MP4 video or PNG/JPG image into uint8 [T, H, W, 3] RGB."""
    p = Path(path)
    if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
        with Image.open(p) as im:
            arr = _normalize_pil_rgb_u8(im)
        return arr[None, ...]
    try:
        import av  # type: ignore[import-not-found]

        with av.open(str(p)) as container:
            if not container.streams.video:
                raise ValueError(f"No video stream found in {p}")
            vstream = container.streams.video[0]
            est_n = int(getattr(vstream, "frames", 0) or 0)
            est_w = int(getattr(vstream, "width", 0) or 0)
            est_h = int(getattr(vstream, "height", 0) or 0)
            est_bytes = est_n * est_h * est_w * RGB_CHANNELS if (est_n > 0 and est_h > 0 and est_w > 0) else 0
            can_prealloc = (
                0 < est_n <= MAX_PREALLOC_FRAMES
                and est_h > 0
                and est_w > 0
                and 0 < est_bytes <= MAX_PREALLOC_BYTES
            )
            prealloc = np.empty((est_n, est_h, est_w, RGB_CHANNELS), dtype=np.uint8) if can_prealloc else None
            written = 0
            overflow: list[np.ndarray] = []
            for fr in container.decode(video=0):
                rgb = fr.to_ndarray(format="rgb24")
                if prealloc is not None and written < est_n and rgb.shape == (est_h, est_w, RGB_CHANNELS):
                    prealloc[written] = rgb
                    written += 1
                else:
                    if prealloc is not None:
                        if written > 0 and not overflow:
                            overflow = [prealloc[i] for i in range(written)]
                        prealloc = None
                    overflow.append(rgb)
            if prealloc is not None:
                if written == 0:
                    raise ValueError(f"No video frames decoded from {p}")
                return prealloc[:written]
            if not overflow:
                raise ValueError(f"No video frames decoded from {p}")
            return np.stack(overflow, axis=0)
    except ImportError:
        p = Path(path).resolve()
        probe = _core_io.ffprobe_json(
            p,
            select_streams="v:0",
            show_entries="stream=width,height",
            timeout_s=MEDIA_SUBPROC_TIMEOUT_S,
            check_output_fn=subprocess.check_output,
        )
        streams = probe.get("streams") or []
        if not streams:
            raise ValueError(f"No video stream found in {p}")
        w = int(streams[0].get("width", 0))
        h = int(streams[0].get("height", 0))
        if w <= 0 or h <= 0:
            raise ValueError(f"Invalid video dimensions {w}x{h} in {p}")
        raw = subprocess.check_output(
            [
                "ffmpeg", "-nostdin", "-v", "error", "-noautorotate", "-i", str(p),
                "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
            ],
            stdin=subprocess.DEVNULL,
            timeout=MEDIA_SUBPROC_TIMEOUT_S,
        )
        frame_bytes = h * w * RGB_CHANNELS
        if not raw or (len(raw) % frame_bytes) != 0:
            raise ValueError(f"Decoded truncated or empty RGB24 stream ({len(raw)} B) from {p}")
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, h, w, RGB_CHANNELS)
        return arr.copy()


def evaluate_media_file(
    path: str | Path,
    *,
    thresholds: GateThresholds = DEFAULT_THRESHOLDS,
    visual_defect_fn: Callable[[np.ndarray, list[int]], list[str]] | None = None,
) -> tuple[GateReport, np.ndarray]:
    frames = load_media_frames_rgb(path)
    rep = evaluate_frames(frames, thresholds=thresholds, visual_defect_fn=visual_defect_fn)
    return rep, frames


def export_worst_frames(
    frames_rgb: np.ndarray,
    report: GateReport,
    out_dir: str | Path,
    *,
    prefix: str = "worst",
) -> list[Path]:
    """Save the worst 5 frames at exact 1:1 native resolution (no downscaling)."""
    if not SAFE_PREFIX_RE.fullmatch(prefix):
        raise ValueError(f"Unsafe export prefix {prefix!r}")
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    if frames_rgb.ndim == RGB_IMAGE_NDIM:
        frames_rgb = frames_rgb[None, ...]
    saved: list[Path] = []
    for rank, fidx in enumerate(report.worst_frames, start=1):
        dst = (out_p / f"{prefix}_rank{rank}_f{fidx:04d}.png").resolve()
        if not dst.is_relative_to(out_p):
            raise ValueError(f"Export path escapes output directory: {dst}")
        arr = frames_rgb[fidx]
        if arr.dtype == np.uint16:
            arr = np.clip(np.rint(arr.astype(np.float32) * (PIXEL_U8_MAX / UINT16_MAX_F32)), 0.0, PIXEL_U8_MAX).astype(np.uint8)
        elif arr.dtype != np.uint8:
            fin_vals = arr[np.isfinite(arr)]
            is_unit = bool(fin_vals.size > 0 and float(np.percentile(fin_vals, UNIT_FLOAT_PCTL)) <= UNIT_FLOAT_MAX)
            clean = np.nan_to_num(arr, nan=0.0, posinf=(1.0 if is_unit else PIXEL_U8_MAX), neginf=0.0)
            arr = np.clip(clean * (PIXEL_U8_MAX if is_unit else 1.0), 0.0, PIXEL_U8_MAX).astype(np.uint8)
        Image.fromarray(arr).save(dst)
        saved.append(dst)
    return saved


def derive_retry_seed(initial_seed: int, attempt_idx: int) -> int:
    """Deterministic distinct seed for retry attempt 0..max_retries."""
    if attempt_idx == 0:
        return int(initial_seed)
    return int((int(initial_seed) + attempt_idx * RETRY_SEED_STRIDE) % SEED_MODULUS)


def render_with_gate_retry(
    render_fn: Callable[[int], tuple[str, np.ndarray | None]],
    *,
    initial_seed: int,
    max_retries: int = DEFAULT_MAX_RETRIES,
    thresholds: GateThresholds = DEFAULT_THRESHOLDS,
    visual_defect_fn: Callable[[np.ndarray, list[int]], list[str]] | None = None,
    worst_out_dir: str | Path | None = None,
) -> RetryGateResult:
    """Render a clip and re-render with a new seed up to `max_retries` times on failure.

    Never returns a failed clip as passing.
    """
    if max_retries < 0:
        raise ValueError(f"max_retries must be >= 0, got {max_retries}")
    attempts: list[RetryAttempt] = []
    for idx in range(max_retries + 1):
        seed = derive_retry_seed(initial_seed, idx)
        media_path, frames_opt = render_fn(seed)
        frames = load_media_frames_rgb(media_path) if frames_opt is None else frames_opt
        rep = evaluate_frames(frames, thresholds=thresholds, visual_defect_fn=visual_defect_fn)
        if worst_out_dir is not None:
            export_worst_frames(frames, rep, worst_out_dir, prefix=f"att{idx}_s{seed}")
        attempts.append(
            RetryAttempt(
                attempt=idx + 1,
                seed=seed,
                path=str(media_path),
                passed=rep.passed,
                failures=list(rep.failures),
                summary=rep.to_summary_dict(),
            )
        )
        if rep.passed:
            return RetryGateResult(
                passed=True,
                chosen_path=str(media_path),
                chosen_seed=seed,
                chosen_report=rep,
                attempts=attempts,
                failure_summary="",
            )
    reasons = "; ".join(f"att{a.attempt}(seed={a.seed}): {', '.join(a.failures)}" for a in attempts)
    return RetryGateResult(
        passed=False,
        chosen_path=None,
        chosen_seed=None,
        chosen_report=None,
        attempts=attempts,
        failure_summary=f"FAILED after {len(attempts)} attempts ({max_retries} retries): {reasons}",
    )


FRAME_GATE_MEDIA_EXTENSIONS = frozenset({".mp4", ".png", ".jpg", ".jpeg", ".webp"})


def expand_media_paths(inputs: Sequence[str], *, recursive: bool = False) -> list[Path]:
    """Expand file/directory arguments into sorted regular media file paths (skipping symlinks & hidden entries)."""
    out: list[Path] = []
    seen: set[Path] = set()
    for raw in inputs:
        p = Path(raw)
        if p.is_dir() and not p.is_symlink():
            base_real = p.resolve()
            it = p.rglob("*") if recursive else p.iterdir()
            for child in sorted(it):
                if child.is_symlink() or not child.is_file() or any(part.startswith(".") for part in child.relative_to(p).parts):
                    continue
                if child.suffix.lower() in FRAME_GATE_MEDIA_EXTENSIONS:
                    rp = child.resolve()
                    if not rp.is_relative_to(base_real):
                        continue
                    if rp not in seen:
                        seen.add(rp)
                        out.append(child)
        else:
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                out.append(p)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Per-frame quality gate for MiniMax H3 Video + Image")
    ap.add_argument("media", nargs="+", help="MP4 video(s), PNG image(s), or directory path(s) to scan")
    ap.add_argument("--recursive", action="store_true", help="Recurse into subdirectories when scanning directories")
    ap.add_argument("--export-worst", default="", help="Optional directory to save 1:1 worst 5 frames")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Emit deterministic JSON report")
    args = ap.parse_args(argv)

    paths = expand_media_paths(args.media, recursive=bool(args.recursive))
    if not paths:
        if args.as_json:
            print("[]")
        else:
            print("[FAIL] No matching media files found.")
        return 1

    all_ok = True
    out_records = []
    used_prefixes: set[str] = set()
    for p_idx, path in enumerate(paths):
        try:
            rep, frames = evaluate_media_file(path)
            if args.export_worst:
                safe_stem = UNSAFE_PREFIX_CHARS_RE.sub("_", path.stem).strip("._-") or f"media_{p_idx:03d}"
                pref = safe_stem if safe_stem not in used_prefixes else f"{safe_stem}_{p_idx:03d}"
                used_prefixes.add(pref)
                export_worst_frames(frames, rep, args.export_worst, prefix=pref)
        except Exception as exc:
            all_ok = False
            err_msg = f"decode_error: {type(exc).__name__}: {exc}"
            out_records.append(
                {"file": path.name, "path": str(path), "passed": False, "failures": [err_msg]}
            )
            if not args.as_json:
                print(f"[FAIL] {path.name:38s} | {err_msg}")
            continue
        all_ok = all_ok and rep.passed
        rec = {"file": path.name, "path": str(path), **rep.to_summary_dict()}
        out_records.append(rec)
        if not args.as_json:
            status = "PASS" if rep.passed else "FAIL"
            print(
                f"[{status}] {path.name:38s} "
                f"p16={rep.max_p16:5.2f}@f{rep.worst_p16_frame:<3d} "
                f"p8={rep.max_p8:5.2f}@f{rep.worst_p8_frame:<3d} "
                f"det3f={rep.min_detail_3f:.3f} lflk={rep.max_luma_flicker:4.1f} "
                f"hflk={rep.max_hf_flicker:.3f} jmp={rep.max_jump_mad:4.1f} "
                f"dot+={rep.max_dark_dot_delta_pct:4.2f}% worst5={rep.worst_frames}"
                + (f" | {'; '.join(rep.failures)}" if rep.failures else "")
            )
    if args.as_json:
        print(json.dumps(out_records, indent=2, sort_keys=True))
    return 0 if all_ok else 1


NODE_CLASS_MAPPINGS: dict = {}
NODE_DISPLAY_NAME_MAPPINGS: dict = {}

if __name__ == "__main__":
    raise SystemExit(main())
