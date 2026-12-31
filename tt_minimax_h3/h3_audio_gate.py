# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Permanent Audio Quality Gate for MiniMax H3 Video + Audio (companion to h3_frame_gate.py).

Pure-logic audio evaluator + ffprobe/ffmpeg MP4/WAV reader checking every track for:
  1. NaN / Inf non-finite samples.
  2. Exact sample rate (`32000 Hz` default for MiniMax H3 BigVGAN).
  3. Dead audio / silence (RMS floor & sustained zero-dropout check).
  4. Clipping (peak saturation percentage & sustained hard-clip runs).
  5. DC offset bias.
  6. High-frequency hiss / noise-floor spikes (`>8 kHz` spectral energy & flatness).
  7. Stereo integrity (channel count, dead single channel / L-R imbalance, exact mono collapse).
  8. Boundary clicks / pops at track start/end.
  9. AV duration sync against the video stream (`|dur_a - dur_v| <= 0.15 s`).

Also provides `compare_waveforms` (SI-SDR, Log-Spectral Distance, envelope PCC, envelope lag ms)
for same-seed parity audits against `pristine_bf16` / golden baselines.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Sequence

import numpy as np

EXPECTED_SAMPLE_RATE = 32000
REQUIRED_STEREO_CHANNELS = 2
MIN_WAVEFORM_SAMPLES = 64
MIN_STFT_N_FFT = 64
STFT_HOP_DIVISOR = 4
EPS = 1e-12
POWER_EPS = 1e-10
SILENT_CHANNEL_RMS_EPS = 1e-6
DB_AMPLITUDE_FACTOR = 20.0
DB_POWER_FACTOR = 10.0
PCT_SCALE = 100.0
MS_PER_SEC = 1000.0
MIN_ENV_FRAMES = 4
LAG_SEARCH_DIVISOR = 4
INIT_BEST_CORR = -2.0
STFT_N_FFT = 1024
STFT_HOP = 256
BAND_SUB_MAX_HZ = 120.0
BAND_VOICE_MIN_HZ = 250.0
BAND_VOICE_MAX_HZ = 3500.0
BAND_MIDHI_MAX_HZ = 8000.0
CLIP_ABS_THRESH = 0.995
BOUNDARY_WINDOW_SAMPLES = 32
ENV_FRAME_MS = 10.0
MAX_LAG_FRAMES = 50
DB_FLOOR = -120.0
PCM_MAX_VAL = 1.0
AUDIO_2D_NDIM = 2
AUDIO_3D_NDIM = 3

# Calibrated against real MiniMax H3 pristine_bf16 / pristine / bfp8_sparse clips
# (-62 dBFS keeps quiet candle/lantern interior scenes passing while catching dead silence)
DEFAULT_MIN_RMS_DB = -62.0
DEFAULT_MAX_CLIP_PCT = 0.50
DEFAULT_MAX_CLIP_RUN = 16
DEFAULT_MAX_DC_OFFSET = 0.02
DEFAULT_MAX_HF8K_PCT = 35.0
DEFAULT_HF_FLATNESS_THRESH = 0.55
DEFAULT_HARD_HF8K_PCT = 55.0
DEFAULT_MAX_LR_IMBALANCE_DB = 24.0
DEFAULT_MIN_LR_DIFF_DB = -80.0
DEFAULT_MAX_BOUNDARY_STEP = 0.65
DEFAULT_MAX_BOUNDARY_STEP_RMS_MULT = 6.0
DEFAULT_MAX_AV_DURATION_DIFF_S = 0.15
ZERO_DROPOUT_ABS_EPS = 1e-6
DEFAULT_MAX_ZERO_DROPOUT_S = 0.25
ROUND_DIGITS = 4
ROUND_LSD_DIGITS = 3
ROUND_DB_DIGITS = 2
ROUND_PCT_DIGITS = 1
ROUND_DC_DIGITS = 6
SUBPROC_TIMEOUT_S = 60.0

# ITU-R BS.1770-4 / EBU R128 K-weighting & integrated loudness constants (pure NumPy, any sample rate)
LUFS_OFFSET_DB = -0.691
LUFS_ABS_GATE_DB = -70.0
LUFS_REL_GATE_OFFSET_DB = -10.0
LUFS_BLOCK_S = 0.400
LUFS_HOP_S = 0.100
LUFS_SILENCE_FLOOR_DB = -120.0
LUFS_DEFAULT_TARGET_DB = -16.0
LUFS_DEFAULT_PEAK_CEILING_DB = -1.0
LUFS_DEFAULT_MAX_GAIN_DB = 18.0
LUFS_MIN_VALID_TARGET_DB = -30.0
LUFS_MAX_ACTIVE_TARGET_DB = -5.0
LUFS_DYNAMIC_DEFAULT_TP_DB = -1.5
LUFS_DYNAMIC_MIN_TP_DB = -9.0
LUFS_DYNAMIC_DEFAULT_LRA_DB = 11.0
LUFS_DYNAMIC_MIN_LRA_DB = 1.0
LUFS_DYNAMIC_MAX_LRA_DB = 50.0
LUFS_DYNAMIC_SPOOL_MAX_BYTES = 1024 * 1024
LUFS_DYNAMIC_TIMEOUT_S = 120.0
LUFS_PEAK_LIMIT_RATIO = 0.99
LUFS_IR_PAD_SAMPLES = 4096
# Exact ITU-R BS.1770-4 Stage 1 (pre-filter high-shelf) & Stage 2 (RLB high-pass) analog prototypes
KWEIGHT_S1_F0_HZ = 1681.974450955533
KWEIGHT_MIN_SAMPLE_RATE_HZ = 2.0 * KWEIGHT_S1_F0_HZ
KWEIGHT_S1_GAIN_DB = 3.999843853973347
KWEIGHT_S1_Q = 0.7071752369554196
KWEIGHT_S1_VB_EXP = 0.4996667741545416
KWEIGHT_S2_F0_HZ = 38.13547087602444
KWEIGHT_S2_Q = 0.5003270373238773
LUFS_SILENCE_PEAK_EPS = 1e-6
TRUE_PEAK_OVERSAMPLE = 4
TRUE_PEAK_TAPS_PER_PHASE = 12
TRUE_PEAK_KAISER_BETA = 6.8
TRUE_PEAK_BLOCK_SAMPLES = 4096
TRUE_PEAK_PAD_SAMPLES = 256
INTERIOR_CLICK_QUIET_FLOOR = 0.50
INTERIOR_CLICK_MEDIAN_MULT = 20.0
PCM_F32_BYTES = 4
DEFAULT_MIN_STEREO_CORR = -0.5
INTERIOR_CLICK_WIN_SAMPLES = 256
DEFAULT_MAX_INTERIOR_CLICK_STEP = 1.15
DEFAULT_MAX_INTERIOR_CLICK_RMS_MULT = 12.0
DEFAULT_MAX_AV_START_SKEW_S = 0.15


LUFS_IR_PAD_S = 0.15
LUFS_OLA_TRIGGER_SAMPLES = 262_144
LUFS_OLA_BLOCK_LEN = 65_536
LUFS_OLA_N_FFT = 131_072
STFT_CHUNK_FRAMES = 512


def _kweight_biquads(sample_rate: int) -> tuple[tuple[float, float, float, float, float], tuple[float, float, float, float, float]]:
    """Compute exact bilinear-transformed ITU-R BS.1770-4 Stage 1 + Stage 2 biquad coeffs for any fs."""
    fs = float(sample_rate)
    if not math.isfinite(fs) or fs <= KWEIGHT_MIN_SAMPLE_RATE_HZ:
        raise ValueError(
            f"sample_rate must be > {KWEIGHT_MIN_SAMPLE_RATE_HZ:.1f} Hz (Nyquist for K-weighting), got {sample_rate}"
        )
    # Stage 1: pre-filter high-shelf
    vh = 10.0 ** (KWEIGHT_S1_GAIN_DB / DB_AMPLITUDE_FACTOR)
    vb = vh ** KWEIGHT_S1_VB_EXP
    k1 = math.tan(math.pi * KWEIGHT_S1_F0_HZ / fs)
    a0_1 = 1.0 + k1 / KWEIGHT_S1_Q + k1 * k1
    b0_1 = (vh + vb * k1 / KWEIGHT_S1_Q + k1 * k1) / a0_1
    b1_1 = 2.0 * (k1 * k1 - vh) / a0_1
    b2_1 = (vh - vb * k1 / KWEIGHT_S1_Q + k1 * k1) / a0_1
    a1_1 = 2.0 * (k1 * k1 - 1.0) / a0_1
    a2_1 = (1.0 - k1 / KWEIGHT_S1_Q + k1 * k1) / a0_1

    # Stage 2: RLB 2nd-order high-pass
    k2 = math.tan(math.pi * KWEIGHT_S2_F0_HZ / fs)
    a0_2 = 1.0 + k2 / KWEIGHT_S2_Q + k2 * k2
    b0_2 = 1.0 / a0_2
    b1_2 = -2.0 / a0_2
    b2_2 = 1.0 / a0_2
    a1_2 = 2.0 * (k2 * k2 - 1.0) / a0_2
    a2_2 = (1.0 - k2 / KWEIGHT_S2_Q + k2 * k2) / a0_2
    return (b0_1, b1_1, b2_1, a1_1, a2_1), (b0_2, b1_2, b2_2, a1_2, a2_2)


def _apply_kweight_fft(arr_2d: np.ndarray, sample_rate: int) -> np.ndarray:
    """Apply cascaded ITU-R BS.1770-4 K-weighting via analytical FFT (overlap-add for long clips)."""
    n = int(arr_2d.shape[1])
    ir_pad = max(LUFS_IR_PAD_SAMPLES, int(math.ceil(LUFS_IR_PAD_S * float(sample_rate))))
    (b0_1, b1_1, b2_1, a1_1, a2_1), (b0_2, b1_2, b2_2, a1_2, a2_2) = _kweight_biquads(sample_rate)

    def _transfer(n_fft: int) -> np.ndarray:
        omega = 2.0 * np.pi * np.fft.rfftfreq(n_fft, d=1.0)
        z1 = np.exp(-1j * omega)
        z2 = z1 * z1
        h1 = (b0_1 + b1_1 * z1 + b2_1 * z2) / (1.0 + a1_1 * z1 + a2_1 * z2)
        h2 = (b0_2 + b1_2 * z1 + b2_2 * z2) / (1.0 + a1_2 * z1 + a2_2 * z2)
        return h1 * h2

    if n <= LUFS_OLA_TRIGGER_SAMPLES:
        n_fft = 1 << (n + ir_pad - 1).bit_length()
        h_tot = _transfer(n_fft)
        spec = np.fft.rfft(arr_2d, n=n_fft, axis=1)
        return np.fft.irfft(spec * h_tot[None, :], n=n_fft, axis=1)[:, :n]

    block_len = LUFS_OLA_BLOCK_LEN
    n_fft = max(LUFS_OLA_N_FFT, 1 << (block_len + ir_pad - 1).bit_length())
    h_tot = _transfer(n_fft)
    out = np.zeros((arr_2d.shape[0], n), dtype=np.float64)
    for pos in range(0, n, block_len):
        blk = arr_2d[:, pos : min(pos + block_len, n)]
        conv = np.fft.irfft(np.fft.rfft(blk, n=n_fft, axis=1) * h_tot[None, :], n=n_fft, axis=1)
        valid = min(n - pos, n_fft)
        out[:, pos : pos + valid] += conv[:, :valid]
    return out


def measure_integrated_lufs(waveform: np.ndarray, sample_rate: int = EXPECTED_SAMPLE_RATE) -> float:
    """Measure ITU-R BS.1770-4 integrated loudness (LUFS / LKFS) of a [C, L] or [B, C, L] waveform."""
    arr = _normalize_waveform_2d(waveform)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Cannot measure LUFS on non-finite waveform")
    if float(np.max(np.abs(arr))) <= LUFS_SILENCE_PEAK_EPS:
        return LUFS_SILENCE_FLOOR_DB
    kw = _apply_kweight_fft(arr, int(sample_rate))
    ch_energy = kw * kw  # [C, L], channel weights G_c = 1.0 for L/R/C
    summed = np.sum(ch_energy, axis=0)  # [L]
    n = int(summed.shape[0])
    blk = max(1, int(round(LUFS_BLOCK_S * float(sample_rate))))
    hop = max(1, int(round(LUFS_HOP_S * float(sample_rate))))
    if n < blk:
        mean_pow = float(np.mean(summed))
        return LUFS_SILENCE_FLOOR_DB if mean_pow <= EPS else float(LUFS_OFFSET_DB + DB_POWER_FACTOR * math.log10(mean_pow))
    csum = np.concatenate(([0.0], np.cumsum(summed, dtype=np.float64)))
    starts = np.arange(0, n - blk + 1, hop)
    blk_pow = (csum[starts + blk] - csum[starts]) / float(blk)
    blk_lufs = np.where(blk_pow > EPS, LUFS_OFFSET_DB + DB_POWER_FACTOR * np.log10(np.maximum(blk_pow, EPS)), LUFS_SILENCE_FLOOR_DB)
    abs_mask = blk_lufs > LUFS_ABS_GATE_DB
    if not np.any(abs_mask):
        return LUFS_SILENCE_FLOOR_DB
    mean_abs = float(np.mean(blk_pow[abs_mask]))
    rel_thresh = LUFS_OFFSET_DB + DB_POWER_FACTOR * math.log10(max(mean_abs, EPS)) + LUFS_REL_GATE_OFFSET_DB
    rel_mask = abs_mask & (blk_lufs > rel_thresh)
    final_pow = float(np.mean(blk_pow[rel_mask])) if np.any(rel_mask) else mean_abs
    if final_pow <= EPS:
        return LUFS_SILENCE_FLOOR_DB
    return float(LUFS_OFFSET_DB + DB_POWER_FACTOR * math.log10(final_pow))


_TRUE_PEAK_POLYPHASE_PHASES: np.ndarray | None = None


def _get_true_peak_polyphase_filters() -> np.ndarray:
    """Build 4-phase x 12-tap Kaiser-windowed sinc polyphase bank (exact unit DC gain per phase, phase 0 = delta)."""
    global _TRUE_PEAK_POLYPHASE_PHASES
    if _TRUE_PEAK_POLYPHASE_PHASES is not None:
        return _TRUE_PEAK_POLYPHASE_PHASES
    os_fac = TRUE_PEAK_OVERSAMPLE
    taps_per_phase = TRUE_PEAK_TAPS_PER_PHASE
    half = taps_per_phase // 2
    n_idx = np.arange(-half + 1, half + 1, dtype=np.float64)
    phases = np.zeros((os_fac, taps_per_phase), dtype=np.float64)
    # Phase 0 is exact input samples (0.000 dB error on sample-aligned peaks & flat DC)
    phases[0, half - 1] = 1.0
    win_half = float(half)
    for ph in range(1, os_fac):
        frac = float(ph) / float(os_fac)
        x = n_idx - frac
        t_norm = np.clip(x / win_half, -1.0, 1.0)
        win = np.i0(TRUE_PEAK_KAISER_BETA * np.sqrt(np.maximum(0.0, 1.0 - t_norm * t_norm))) / np.i0(TRUE_PEAK_KAISER_BETA)
        h = np.sinc(x) * win
        h /= float(np.sum(h))
        phases[ph] = h
    _TRUE_PEAK_POLYPHASE_PHASES = phases
    return phases


def _measure_true_peak_4x(arr_2d: np.ndarray) -> float:
    """Measure ITU-R BS.1770-4 style 4x oversampled inter-sample true peak (linear) via 48-tap polyphase FIR."""
    if arr_2d.size and not bool(np.all(np.isfinite(arr_2d))):
        raise ValueError("waveform contains non-finite (NaN/Inf) samples")
    n = int(arr_2d.shape[1])
    sample_pk = float(np.max(np.abs(arr_2d))) if arr_2d.size else 0.0
    if n < MIN_WAVEFORM_SAMPLES or sample_pk <= LUFS_SILENCE_PEAK_EPS:
        return sample_pk
    phases = _get_true_peak_polyphase_filters()
    taps = TRUE_PEAK_TAPS_PER_PHASE
    pad_l = taps // 2 - 1
    pad_r = taps - 1 - pad_l
    padded = np.pad(arr_2d.astype(np.float64, copy=False), ((0, 0), (pad_l, pad_r)), mode="edge")
    best = sample_pk
    for ch in range(int(padded.shape[0])):
        row = padded[ch]
        for ph in range(1, TRUE_PEAK_OVERSAMPLE):
            y_ph = np.convolve(row, phases[ph][::-1], mode="valid")
            ph_pk = float(np.max(np.abs(y_ph)))
            if ph_pk > best:
                best = ph_pk
    return best


def normalize_waveform_lufs(
    waveform: np.ndarray,
    sample_rate: int = EXPECTED_SAMPLE_RATE,
    *,
    target_lufs: float = LUFS_DEFAULT_TARGET_DB,
    peak_ceiling_db: float = LUFS_DEFAULT_PEAK_CEILING_DB,
    max_gain_db: float = LUFS_DEFAULT_MAX_GAIN_DB,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Normalize audio loudness to target_lufs (e.g. -16.0) with 4x true-peak ceiling (-1 dBTP) and silence guard."""
    orig = np.asarray(waveform)
    if not np.issubdtype(orig.dtype, np.floating):
        raise ValueError(f"normalize_waveform_lufs requires floating-point waveform in [-1, 1], got dtype {orig.dtype}")
    if orig.size and not bool(np.all(np.isfinite(orig))):
        raise ValueError("normalize_waveform_lufs received non-finite (NaN/Inf) samples")
    tgt = float(target_lufs)
    if not math.isfinite(tgt):
        raise ValueError(f"target_lufs must be finite, got {target_lufs!r}")
    pk_ceil = float(peak_ceiling_db)
    if not math.isfinite(pk_ceil) or pk_ceil > 0.0:
        raise ValueError(f"peak_ceiling_db must be finite and <= 0.0, got {peak_ceiling_db!r}")
    mx_gain = float(max_gain_db)
    if not math.isfinite(mx_gain) or mx_gain < 0.0:
        raise ValueError(f"max_gain_db must be finite and >= 0.0, got {max_gain_db!r}")
    if orig.ndim == AUDIO_3D_NDIM and orig.shape[0] > 1:
        outs: list[np.ndarray] = []
        items_meta: list[dict[str, Any]] = []
        for b_i in range(int(orig.shape[0])):
            ob, mb = normalize_waveform_lufs(
                orig[b_i],
                sample_rate=sample_rate,
                target_lufs=tgt,
                peak_ceiling_db=pk_ceil,
                max_gain_db=mx_gain,
            )
            outs.append(ob)
            items_meta.append(mb)
        stacked = np.stack(outs, axis=0)
        summary = dict(items_meta[0])
        summary["batch_size"] = len(items_meta)
        summary["peak_limited"] = any(bool(m.get("peak_limited")) for m in items_meta)
        summary["batch_items"] = items_meta
        return stacked, summary
    arr_2d = _normalize_waveform_2d(orig)
    in_lufs = measure_integrated_lufs(orig, sample_rate)
    pk = float(np.max(np.abs(arr_2d))) if arr_2d.size else 0.0
    tp = _measure_true_peak_4x(arr_2d)
    if tgt >= 0.0:
        return orig.copy(), {
            "enabled": False,
            "target_lufs": tgt,
            "input_lufs": round(in_lufs, ROUND_DB_DIGITS),
            "output_lufs": round(in_lufs, ROUND_DB_DIGITS),
            "applied_gain_db": 0.0,
            "peak_limited": False,
            "peak_db": round(DB_AMPLITUDE_FACTOR * math.log10(max(pk, EPS)), ROUND_DB_DIGITS),
            "true_peak_db": round(DB_AMPLITUDE_FACTOR * math.log10(max(tp, EPS)), ROUND_DB_DIGITS),
        }
    if tgt < LUFS_MIN_VALID_TARGET_DB:
        raise ValueError(f"target_lufs must be in [{LUFS_MIN_VALID_TARGET_DB}, 0.0], got {target_lufs!r}")
    if in_lufs <= LUFS_ABS_GATE_DB or tp <= LUFS_SILENCE_PEAK_EPS:
        return orig.copy(), {
            "enabled": True,
            "target_lufs": tgt,
            "input_lufs": round(in_lufs, ROUND_DB_DIGITS),
            "output_lufs": round(in_lufs, ROUND_DB_DIGITS),
            "applied_gain_db": 0.0,
            "peak_limited": False,
            "peak_db": round(DB_AMPLITUDE_FACTOR * math.log10(max(pk, EPS)), ROUND_DB_DIGITS),
            "true_peak_db": round(DB_AMPLITUDE_FACTOR * math.log10(max(tp, EPS)), ROUND_DB_DIGITS),
        }
    want_gain_db = min(float(max_gain_db), tgt - in_lufs)
    ceiling_lin = 10.0 ** (float(peak_ceiling_db) / DB_AMPLITUDE_FACTOR)
    max_safe_gain_db = DB_AMPLITUDE_FACTOR * math.log10(max(ceiling_lin / tp, EPS))
    peak_limited = want_gain_db > max_safe_gain_db
    eff_gain_db = min(want_gain_db, max_safe_gain_db)
    scale = 10.0 ** (eff_gain_db / DB_AMPLITUDE_FACTOR)
    out = (orig.astype(np.float64) * scale).astype(orig.dtype, copy=False)
    out_lufs = in_lufs + eff_gain_db
    out_pk = float(np.max(np.abs(out))) if out.size else 0.0
    out_tp = tp * scale
    return out, {
        "enabled": True,
        "target_lufs": tgt,
        "input_lufs": round(in_lufs, ROUND_DB_DIGITS),
        "output_lufs": round(out_lufs, ROUND_DB_DIGITS),
        "applied_gain_db": round(eff_gain_db, ROUND_DB_DIGITS),
        "peak_limited": bool(peak_limited),
        "peak_db": round(DB_AMPLITUDE_FACTOR * math.log10(max(out_pk, EPS)), ROUND_DB_DIGITS),
        "true_peak_db": round(DB_AMPLITUDE_FACTOR * math.log10(max(out_tp, EPS)), ROUND_DB_DIGITS),
    }


def normalize_waveform_lufs_dynamic(
    waveform: np.ndarray,
    sample_rate: int = EXPECTED_SAMPLE_RATE,
    *,
    target_lufs: float = LUFS_DEFAULT_TARGET_DB,
    true_peak_db: float = LUFS_DYNAMIC_DEFAULT_TP_DB,
    lra_db: float = LUFS_DYNAMIC_DEFAULT_LRA_DB,
    timeout_s: float = LUFS_DYNAMIC_TIMEOUT_S,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Normalize loudness to exact target_lufs via zero-temp-file piped ffmpeg loudnorm + aresample.

    Delegates silence and clips shorter than LUFS_BLOCK_S (0.400 s) to linear normalize_waveform_lufs
    to avoid ffmpeg loudnorm's short-clip gain blowup, and falls back to linear if ffmpeg is absent.
    """
    orig = np.asarray(waveform)
    if not np.issubdtype(orig.dtype, np.floating):
        raise ValueError(f"normalize_waveform_lufs_dynamic requires floating-point waveform, got dtype {orig.dtype}")
    if orig.size and not bool(np.all(np.isfinite(orig))):
        raise ValueError("normalize_waveform_lufs_dynamic received non-finite (NaN/Inf) samples")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError(f"sample_rate must be a positive int, got {sample_rate!r}")
    if isinstance(target_lufs, bool) or not isinstance(target_lufs, (int, float)):
        raise ValueError(f"target_lufs must be a finite number, got {target_lufs!r}")
    tgt = float(target_lufs)
    if not math.isfinite(tgt):
        raise ValueError(f"target_lufs must be finite, got {target_lufs!r}")
    if isinstance(true_peak_db, bool) or not isinstance(true_peak_db, (int, float)):
        raise ValueError(f"true_peak_db must be a finite number, got {true_peak_db!r}")
    tp_db = float(true_peak_db)
    if not math.isfinite(tp_db) or not (LUFS_DYNAMIC_MIN_TP_DB <= tp_db <= 0.0):
        raise ValueError(f"true_peak_db must be in [{LUFS_DYNAMIC_MIN_TP_DB}, 0.0], got {true_peak_db!r}")
    if isinstance(lra_db, bool) or not isinstance(lra_db, (int, float)):
        raise ValueError(f"lra_db must be a finite number, got {lra_db!r}")
    lra = float(lra_db)
    if not math.isfinite(lra) or not (LUFS_DYNAMIC_MIN_LRA_DB <= lra <= LUFS_DYNAMIC_MAX_LRA_DB):
        raise ValueError(f"lra_db must be in [{LUFS_DYNAMIC_MIN_LRA_DB}, {LUFS_DYNAMIC_MAX_LRA_DB}], got {lra_db!r}")
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0.0:
        raise ValueError(f"timeout_s must be finite and > 0, got {timeout_s!r}")

    if orig.ndim == AUDIO_3D_NDIM and orig.shape[0] > 1:
        outs: list[np.ndarray] = []
        items_meta: list[dict[str, Any]] = []
        for b_i in range(int(orig.shape[0])):
            ob, mb = normalize_waveform_lufs_dynamic(
                orig[b_i],
                sample_rate=sample_rate,
                target_lufs=tgt,
                true_peak_db=tp_db,
                lra_db=lra,
                timeout_s=float(timeout_s),
            )
            outs.append(ob)
            items_meta.append(mb)
        stacked = np.stack(outs, axis=0)
        summary = dict(items_meta[0])
        summary["batch_size"] = len(items_meta)
        summary["peak_limited"] = any(bool(m.get("peak_limited")) for m in items_meta)
        summary["batch_items"] = items_meta
        return stacked, summary

    arr_2d = _normalize_waveform_2d(orig)
    ch, n_samples = int(arr_2d.shape[0]), int(arr_2d.shape[1])
    in_lufs = measure_integrated_lufs(orig, sample_rate)
    pk = float(np.max(np.abs(arr_2d))) if arr_2d.size else 0.0
    tp = _measure_true_peak_4x(arr_2d)

    if tgt >= 0.0:
        return orig.copy(), {
            "enabled": False,
            "mode": "disabled",
            "target_lufs": tgt,
            "input_lufs": round(in_lufs, ROUND_DB_DIGITS),
            "output_lufs": round(in_lufs, ROUND_DB_DIGITS),
            "applied_gain_db": 0.0,
            "peak_limited": False,
            "peak_db": round(DB_AMPLITUDE_FACTOR * math.log10(max(pk, EPS)), ROUND_DB_DIGITS),
            "true_peak_db": round(DB_AMPLITUDE_FACTOR * math.log10(max(tp, EPS)), ROUND_DB_DIGITS),
        }
    if tgt < LUFS_MIN_VALID_TARGET_DB or tgt > LUFS_MAX_ACTIVE_TARGET_DB:
        raise ValueError(
            f"target_lufs must be 0.0 (disabled) or in [{LUFS_MIN_VALID_TARGET_DB}, {LUFS_MAX_ACTIVE_TARGET_DB}], got {target_lufs!r}"
        )
    if in_lufs <= LUFS_ABS_GATE_DB or tp <= LUFS_SILENCE_PEAK_EPS:
        return orig.copy(), {
            "enabled": True,
            "mode": "silence_noop",
            "target_lufs": tgt,
            "input_lufs": round(in_lufs, ROUND_DB_DIGITS),
            "output_lufs": round(in_lufs, ROUND_DB_DIGITS),
            "applied_gain_db": 0.0,
            "peak_limited": False,
            "peak_db": round(DB_AMPLITUDE_FACTOR * math.log10(max(pk, EPS)), ROUND_DB_DIGITS),
            "true_peak_db": round(DB_AMPLITUDE_FACTOR * math.log10(max(tp, EPS)), ROUND_DB_DIGITS),
        }

    min_loudnorm_samples = int(math.ceil(LUFS_BLOCK_S * float(sample_rate)))
    if n_samples < min_loudnorm_samples:
        lin_out, lin_meta = normalize_waveform_lufs(orig, sample_rate=sample_rate, target_lufs=tgt, peak_ceiling_db=tp_db)
        lin_meta["mode"] = "linear_short_clip"
        return lin_out, lin_meta

    raw_pcm = np.ascontiguousarray(arr_2d.T, dtype="<f4").tobytes()
    af = f"loudnorm=I={tgt:.2f}:TP={tp_db:.2f}:LRA={lra:.2f},aresample={sample_rate}"
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-v",
        "error",
        "-f",
        "f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(ch),
        "-i",
        "pipe:0",
        "-af",
        af,
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(ch),
        "pipe:1",
    ]
    with tempfile.SpooledTemporaryFile(max_size=LUFS_DYNAMIC_SPOOL_MAX_BYTES) as err_f:
        try:
            proc_cm = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_f)
        except FileNotFoundError:
            lin_out, lin_meta = normalize_waveform_lufs(orig, sample_rate=sample_rate, target_lufs=tgt, peak_ceiling_db=tp_db)
            lin_meta["mode"] = "linear_ffmpeg_missing"
            return lin_out, lin_meta
        with proc_cm as proc:
            try:
                out_bytes, _ = proc.communicate(input=raw_pcm, timeout=float(timeout_s))
            except subprocess.TimeoutExpired as exc:
                proc.kill()
                proc.communicate()
                raise RuntimeError(f"ffmpeg loudnorm timed out after {timeout_s}s") from exc
            except BaseException:
                proc.kill()
                proc.wait()
                raise
            if proc.returncode != 0:
                err_f.seek(0)
                err_txt = err_f.read().decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"ffmpeg loudnorm failed (rc={proc.returncode}): {err_txt}")

    frame_bytes = ch * PCM_F32_BYTES
    if not out_bytes or (len(out_bytes) % frame_bytes) != 0:
        raise RuntimeError(f"ffmpeg loudnorm produced invalid PCM length ({len(out_bytes)} B for {ch} ch)")
    out_2d = np.frombuffer(out_bytes, dtype="<f4").reshape(-1, ch).T.copy()
    if out_2d.shape[1] > n_samples:
        out_2d = out_2d[:, :n_samples]
    elif out_2d.shape[1] < n_samples:
        out_2d = np.pad(out_2d, ((0, 0), (0, n_samples - int(out_2d.shape[1]))))
    if not bool(np.all(np.isfinite(out_2d))):
        raise RuntimeError("ffmpeg loudnorm produced non-finite samples")

    out_cast = out_2d.astype(orig.dtype, copy=False)
    if orig.ndim == AUDIO_3D_NDIM:
        out_shaped = out_cast.reshape((1, ch, n_samples))
    elif orig.ndim == 1:
        out_shaped = out_cast.reshape((n_samples,))
    else:
        out_shaped = out_cast
    out_lufs = measure_integrated_lufs(out_2d, sample_rate)
    out_pk = float(np.max(np.abs(out_2d))) if out_2d.size else 0.0
    out_tp = _measure_true_peak_4x(out_2d)
    ceiling_lin = 10.0 ** (tp_db / DB_AMPLITUDE_FACTOR)
    return out_shaped, {
        "enabled": True,
        "mode": "ffmpeg_loudnorm",
        "target_lufs": tgt,
        "input_lufs": round(in_lufs, ROUND_DB_DIGITS),
        "output_lufs": round(out_lufs, ROUND_DB_DIGITS),
        "applied_gain_db": round(out_lufs - in_lufs, ROUND_DB_DIGITS),
        "peak_limited": bool(out_tp >= ceiling_lin * LUFS_PEAK_LIMIT_RATIO),
        "peak_db": round(DB_AMPLITUDE_FACTOR * math.log10(max(out_pk, EPS)), ROUND_DB_DIGITS),
        "true_peak_db": round(DB_AMPLITUDE_FACTOR * math.log10(max(out_tp, EPS)), ROUND_DB_DIGITS),
    }


@dataclass(frozen=True)
class AudioGateThresholds:
    expected_sample_rate: int = EXPECTED_SAMPLE_RATE
    require_stereo: bool = True
    allow_silence: bool = False
    min_rms_db: float = DEFAULT_MIN_RMS_DB
    max_clip_pct: float = DEFAULT_MAX_CLIP_PCT
    max_clip_run: int = DEFAULT_MAX_CLIP_RUN
    max_dc_offset: float = DEFAULT_MAX_DC_OFFSET
    max_hf8k_pct: float = DEFAULT_MAX_HF8K_PCT
    hf_flatness_thresh: float = DEFAULT_HF_FLATNESS_THRESH
    hard_hf8k_pct: float = DEFAULT_HARD_HF8K_PCT
    max_lr_imbalance_db: float = DEFAULT_MAX_LR_IMBALANCE_DB
    min_lr_diff_db: float = DEFAULT_MIN_LR_DIFF_DB
    max_boundary_step: float = DEFAULT_MAX_BOUNDARY_STEP
    max_boundary_step_rms_mult: float = DEFAULT_MAX_BOUNDARY_STEP_RMS_MULT
    max_av_duration_diff_s: float = DEFAULT_MAX_AV_DURATION_DIFF_S
    max_zero_dropout_s: float = DEFAULT_MAX_ZERO_DROPOUT_S
    min_stereo_corr: float = DEFAULT_MIN_STEREO_CORR
    max_interior_click_step: float = DEFAULT_MAX_INTERIOR_CLICK_STEP
    max_interior_click_rms_mult: float = DEFAULT_MAX_INTERIOR_CLICK_RMS_MULT
    max_av_start_skew_s: float = DEFAULT_MAX_AV_START_SKEW_S


DEFAULT_AUDIO_THRESHOLDS = AudioGateThresholds()


@dataclass
class AudioGateReport:
    passed: bool
    sample_rate: int
    channels: int
    num_samples: int
    duration_s: float
    video_duration_s: float | None
    av_duration_diff_s: float | None
    rms_db: float
    peak_db: float
    clip_pct: float
    max_clip_run: int
    dc_offset: float
    stereo_corr: float
    lr_diff_db: float
    lr_imbalance_db: float
    band_sub_pct: float
    band_voice_pct: float
    band_3k5_8k_pct: float
    band_hf8k_pct: float
    hf_flatness: float
    start_step_max: float
    end_step_max: float
    failures: list[str]
    max_zero_dropout_s: float = 0.0
    integrated_lufs: float = LUFS_SILENCE_FLOOR_DB
    interior_click_max: float = 0.0
    av_start_skew_s: float | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_waveform_2d(waveform: np.ndarray) -> np.ndarray:
    arr = np.asarray(waveform, dtype=np.float64)
    if arr.ndim == AUDIO_3D_NDIM:
        if arr.shape[0] < 1:
            raise ValueError(f"Empty audio batch shape {tuple(arr.shape)}")
        arr = arr[0]
    elif arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != AUDIO_2D_NDIM or arr.shape[0] < 1 or arr.shape[1] < MIN_WAVEFORM_SAMPLES:
        raise ValueError(
            f"Expected audio waveform [C>=1, L>={MIN_WAVEFORM_SAMPLES}], got shape {tuple(arr.shape)}"
        )
    return arr


def _longest_true_run(mask_2d: np.ndarray) -> int:
    best = 0
    for row in mask_2d:
        if not np.any(row):
            continue
        padded = np.concatenate(([False], row, [False]))
        edges = np.flatnonzero(padded[1:] != padded[:-1])
        runs = edges[1::2] - edges[0::2]
        if runs.size:
            best = max(best, int(runs.max()))
    return best


def _spectral_summary(mono: np.ndarray, sample_rate: int) -> tuple[float, float, float, float, float]:
    n = int(mono.shape[0])
    n_fft = min(STFT_N_FFT, max(MIN_STFT_N_FFT, 1 << (n.bit_length() - 1))) if n < STFT_N_FFT else STFT_N_FFT
    hop = max(1, min(STFT_HOP, n_fft // STFT_HOP_DIVISOR))
    win = np.hanning(n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))
    sub_mask = freqs < BAND_SUB_MAX_HZ
    voice_mask = (freqs >= BAND_VOICE_MIN_HZ) & (freqs <= BAND_VOICE_MAX_HZ)
    midhi_mask = (freqs > BAND_VOICE_MAX_HZ) & (freqs <= BAND_MIDHI_MAX_HZ)
    hf_mask = freqs > BAND_MIDHI_MAX_HZ
    has_hf = bool(np.any(hf_mask))
    tot = 0.0
    sub_sum = 0.0
    voice_sum = 0.0
    midhi_sum = 0.0
    hf_spec_sum = np.zeros(int(np.count_nonzero(hf_mask)), dtype=np.float64) if has_hf else None
    n_frames_acc = 0

    if n < n_fft:
        view = np.pad(mono, (0, n_fft - n))[None, :]
    else:
        view = np.lib.stride_tricks.sliding_window_view(mono, n_fft)[::hop]
    total_frames = int(view.shape[0])
    for start in range(0, total_frames, STFT_CHUNK_FRAMES):
        chunk = view[start : start + STFT_CHUNK_FRAMES]
        power = np.abs(np.fft.rfft(chunk * win[None, :], axis=1)) ** 2
        tot += float(power.sum())
        sub_sum += float(power[:, sub_mask].sum())
        voice_sum += float(power[:, voice_mask].sum())
        midhi_sum += float(power[:, midhi_mask].sum())
        if hf_spec_sum is not None:
            hf_spec_sum += power[:, hf_mask].sum(axis=0)
        n_frames_acc += int(chunk.shape[0])

    tot_eps = tot + EPS
    sub_pct = sub_sum / tot_eps * PCT_SCALE
    voice_pct = voice_sum / tot_eps * PCT_SCALE
    midhi_pct = midhi_sum / tot_eps * PCT_SCALE
    if hf_spec_sum is not None and hf_spec_sum.size and n_frames_acc > 0:
        hf8k_pct = float(hf_spec_sum.sum()) / tot_eps * PCT_SCALE
        hf_mean_spec = (hf_spec_sum / float(n_frames_acc)) + EPS
        geo_mean = float(np.exp(np.mean(np.log(hf_mean_spec))))
        arith_mean = float(np.mean(hf_mean_spec))
        hf_flatness = min(1.0, max(0.0, geo_mean / (arith_mean + EPS)))
    else:
        hf8k_pct = 0.0
        hf_flatness = 0.0
    return sub_pct, voice_pct, midhi_pct, hf8k_pct, hf_flatness


def evaluate_waveform(
    waveform: np.ndarray,
    *,
    sample_rate: int,
    video_duration_s: float | None = None,
    av_start_skew_s: float | None = None,
    thresholds: AudioGateThresholds = DEFAULT_AUDIO_THRESHOLDS,
) -> AudioGateReport:
    """Evaluate a stereo/mono float waveform [C, L] (or [B, C, L]) against every audio quality gate."""
    wf = _normalize_waveform_2d(waveform)
    channels, n_samples = int(wf.shape[0]), int(wf.shape[1])
    sr = int(sample_rate)
    if sr <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate!r}")
    dur_s = float(n_samples) / float(sr)
    if video_duration_s is not None:
        vd_f = float(video_duration_s)
        if not math.isfinite(vd_f) or vd_f < 0.0:
            raise ValueError(f"video_duration_s must be finite and >= 0, got {video_duration_s!r}")
        av_diff = abs(dur_s - vd_f)
    else:
        av_diff = None
    start_skew = abs(float(av_start_skew_s)) if av_start_skew_s is not None and math.isfinite(float(av_start_skew_s)) else None

    failures: list[str] = []
    if sr != thresholds.expected_sample_rate:
        failures.append(f"sample_rate_mismatch: {sr} Hz != {thresholds.expected_sample_rate} Hz")
    if av_diff is not None and av_diff > thresholds.max_av_duration_diff_s:
        failures.append(
            f"av_duration_mismatch: |{dur_s:.3f}s - {float(video_duration_s):.3f}s| = "
            f"{av_diff:.3f}s > {thresholds.max_av_duration_diff_s:.2f}s"
        )
    if start_skew is not None and start_skew > thresholds.max_av_start_skew_s:
        failures.append(
            f"av_start_time_skew: {start_skew:.3f}s > {thresholds.max_av_start_skew_s:.2f}s"
        )

    non_finite = int(np.count_nonzero(~np.isfinite(wf)))
    if non_finite > 0:
        failures.append(f"non_finite_samples: {non_finite} NaN/Inf sample(s)")
        return AudioGateReport(
            passed=False,
            sample_rate=sr,
            channels=channels,
            num_samples=n_samples,
            duration_s=round(dur_s, ROUND_DIGITS),
            video_duration_s=round(float(video_duration_s), ROUND_DIGITS) if video_duration_s is not None else None,
            av_duration_diff_s=round(av_diff, ROUND_DIGITS) if av_diff is not None else None,
            rms_db=DB_FLOOR,
            peak_db=DB_FLOOR,
            clip_pct=100.0,
            max_clip_run=n_samples,
            dc_offset=0.0,
            stereo_corr=0.0,
            lr_diff_db=DB_FLOOR,
            lr_imbalance_db=0.0,
            band_sub_pct=0.0,
            band_voice_pct=0.0,
            band_3k5_8k_pct=0.0,
            band_hf8k_pct=0.0,
            hf_flatness=0.0,
            start_step_max=0.0,
            end_step_max=0.0,
            failures=failures,
            av_start_skew_s=round(start_skew, ROUND_DIGITS) if start_skew is not None else None,
        )

    rms = float(np.sqrt(np.mean(wf ** 2)))
    rms_db = max(DB_FLOOR, DB_AMPLITUDE_FACTOR * math.log10(max(rms, EPS)))
    peak = float(np.max(np.abs(wf)))
    peak_db = max(DB_FLOOR, DB_AMPLITUDE_FACTOR * math.log10(max(peak, EPS)))

    clip_mask = np.abs(wf) >= CLIP_ABS_THRESH
    clip_pct = float(np.mean(clip_mask) * PCT_SCALE)
    max_clip_run = _longest_true_run(clip_mask)
    dc_offset = float(np.max(np.abs(np.mean(wf, axis=-1))))

    if not thresholds.allow_silence and rms_db < thresholds.min_rms_db:
        failures.append(f"dead_audio_silence: rms={rms_db:.2f} dBFS < {thresholds.min_rms_db:.1f} dBFS")
    zero_per_ch = np.abs(wf) <= ZERO_DROPOUT_ABS_EPS
    max_zero_run = _longest_true_run(zero_per_ch)
    max_zero_dropout_s = float(max_zero_run) / float(sr)
    if (
        not thresholds.allow_silence
        and rms_db >= thresholds.min_rms_db
        and thresholds.max_zero_dropout_s > 0.0
        and max_zero_dropout_s > thresholds.max_zero_dropout_s
    ):
        failures.append(
            f"digital_zero_dropout: {max_zero_dropout_s:.3f}s ({max_zero_run} samples) > "
            f"{thresholds.max_zero_dropout_s:.2f}s"
        )
    if clip_pct > thresholds.max_clip_pct or max_clip_run > thresholds.max_clip_run:
        failures.append(
            f"clipping: {clip_pct:.3f}% (max_run={max_clip_run}) exceeds "
            f"{thresholds.max_clip_pct:.2f}% / {thresholds.max_clip_run}"
        )
    if dc_offset > thresholds.max_dc_offset:
        failures.append(f"dc_offset: {dc_offset:.4f} > {thresholds.max_dc_offset:.3f}")

    # Stereo integrity
    stereo_corr = 1.0
    lr_diff_db = DB_FLOOR
    lr_imbalance_db = 0.0
    if thresholds.require_stereo and channels < REQUIRED_STEREO_CHANNELS:
        failures.append(f"stereo_channels_missing: got {channels} channel(s), expected {REQUIRED_STEREO_CHANNELS}")
    elif channels >= REQUIRED_STEREO_CHANNELS:
        l_ch, r_ch = wf[0], wf[1]
        l_rms = float(np.sqrt(np.mean(l_ch ** 2)))
        r_rms = float(np.sqrt(np.mean(r_ch ** 2)))
        hi_rms = max(l_rms, r_rms)
        lo_rms = min(l_rms, r_rms)
        if hi_rms > SILENT_CHANNEL_RMS_EPS:
            lr_imbalance_db = DB_AMPLITUDE_FACTOR * math.log10((hi_rms + EPS) / (lo_rms + EPS))
            lr_diff_rms = float(np.sqrt(np.mean((l_ch - r_ch) ** 2)))
            lr_diff_db = max(DB_FLOOR, DB_AMPLITUDE_FACTOR * math.log10((lr_diff_rms + EPS) / (rms + EPS)))
            lc, rc = l_ch - l_ch.mean(), r_ch - r_ch.mean()
            denom = float(np.linalg.norm(lc) * np.linalg.norm(rc)) + EPS
            stereo_corr = float(np.dot(lc, rc) / denom)
            if lr_imbalance_db > thresholds.max_lr_imbalance_db:
                failures.append(
                    f"dead_channel_imbalance: L/R imbalance {lr_imbalance_db:.1f} dB > "
                    f"{thresholds.max_lr_imbalance_db:.1f} dB"
                )
            elif thresholds.require_stereo and lr_diff_db < thresholds.min_lr_diff_db:
                failures.append(
                    f"stereo_collapse: identical L/R channels (diff={lr_diff_db:.1f} dB < "
                    f"{thresholds.min_lr_diff_db:.1f} dB)"
                )
            elif stereo_corr < thresholds.min_stereo_corr:
                failures.append(
                    f"stereo_phase_inversion: corr={stereo_corr:.3f} < {thresholds.min_stereo_corr:.2f}"
                )

    def _is_hf_hiss(hf_v: float, fl_v: float) -> bool:
        return bool(
            hf_v > thresholds.hard_hf8k_pct
            or (hf_v > thresholds.max_hf8k_pct and fl_v > thresholds.hf_flatness_thresh)
        )

    mono = wf.mean(axis=0)
    sub_pct, voice_pct, midhi_pct, hf8k_pct, hf_flatness = _spectral_summary(mono, sr)
    worst_hf8k_pct, worst_hf_flat = hf8k_pct, hf_flatness
    worst_hf_fail = _is_hf_hiss(hf8k_pct, hf_flatness)
    if channels > 1:
        for ch_idx in range(channels):
            ch_rms = float(np.sqrt(np.mean(wf[ch_idx] ** 2)))
            if ch_rms <= SILENT_CHANNEL_RMS_EPS:
                continue
            _, _, _, ch_hf, ch_flat = _spectral_summary(wf[ch_idx], sr)
            ch_fail = _is_hf_hiss(ch_hf, ch_flat)
            if (ch_fail and not worst_hf_fail) or (ch_fail == worst_hf_fail and ch_hf > worst_hf8k_pct):
                worst_hf8k_pct, worst_hf_flat, worst_hf_fail = ch_hf, ch_flat, ch_fail
    if rms_db >= thresholds.min_rms_db and worst_hf_fail:
        failures.append(
            f"hf_hiss_noise_floor: hf8k={worst_hf8k_pct:.1f}% (flatness={worst_hf_flat:.2f}) > "
            f"{thresholds.max_hf8k_pct:.1f}%"
        )

    # Boundary & interior clicks/pops (reuses diffs for PAR-3RES seam pop detection)
    win_n = min(BOUNDARY_WINDOW_SAMPLES, n_samples - 1)
    diffs = np.abs(np.diff(wf, axis=-1))
    start_step = float(max(np.max(np.abs(wf[:, 0])), np.max(diffs[:, :win_n]))) if win_n > 0 else 0.0
    end_step = float(max(np.max(np.abs(wf[:, -1])), np.max(diffs[:, -win_n:]))) if win_n > 0 else 0.0
    click_gate = max(thresholds.max_boundary_step, rms * thresholds.max_boundary_step_rms_mult)
    if start_step > click_gate:
        failures.append(f"start_boundary_click: step={start_step:.3f} > {click_gate:.3f}")
    if end_step > click_gate:
        failures.append(f"end_boundary_click: step={end_step:.3f} > {click_gate:.3f}")

    interior_click_max = 0.0
    if n_samples > (2 * win_n + 2):
        in_diffs = diffs[:, win_n : n_samples - 1 - win_n]
        in_wf = wf[:, win_n : n_samples - 1 - win_n]
        n_in = int(in_diffs.shape[1])
        n_blk = n_in // INTERIOR_CLICK_WIN_SAMPLES
        worst_ex = 0.0
        has_exceed = False
        if n_blk > 0:
            trim_n = n_blk * INTERIOR_CLICK_WIN_SAMPLES
            blk_d = in_diffs[:, :trim_n].reshape(channels, n_blk, INTERIOR_CLICK_WIN_SAMPLES)
            blk_step = blk_d.max(axis=-1)
            blk_med = np.median(blk_d, axis=-1)
            blk_sig = in_wf[:, :trim_n].reshape(channels, n_blk, INTERIOR_CLICK_WIN_SAMPLES)
            blk_rms = np.sqrt(np.mean(blk_sig * blk_sig, axis=-1))
            hard_gate = np.maximum(
                thresholds.max_interior_click_step,
                blk_rms * thresholds.max_interior_click_rms_mult,
            )
            quiet_floor = (
                INTERIOR_CLICK_QUIET_FLOOR
                if thresholds.max_interior_click_step <= DEFAULT_MAX_INTERIOR_CLICK_STEP
                else max(
                    INTERIOR_CLICK_QUIET_FLOOR,
                    INTERIOR_CLICK_QUIET_FLOOR * (thresholds.max_interior_click_step / DEFAULT_MAX_INTERIOR_CLICK_STEP),
                )
            )
            quiet_gate = np.maximum(
                min(quiet_floor, thresholds.max_interior_click_step),
                blk_rms * thresholds.max_interior_click_rms_mult,
            )
            med_gate = np.maximum(blk_med, ZERO_DROPOUT_ABS_EPS) * INTERIOR_CLICK_MEDIAN_MULT
            exceed = (blk_step > hard_gate) | ((blk_step > quiet_gate) & (blk_step > med_gate))
            interior_click_max = max(interior_click_max, float(blk_step.max()))
            if np.any(exceed):
                has_exceed = True
                worst_ex = max(worst_ex, float(blk_step[exceed].max()))
        else:
            trim_n = 0
        if n_in > trim_n:
            tail_d = in_diffs[:, trim_n:]
            tail_sig = in_wf[:, trim_n:]
            t_step = tail_d.max(axis=-1)
            t_med = np.median(tail_d, axis=-1)
            t_rms = np.sqrt(np.mean(tail_sig * tail_sig, axis=-1))
            t_hard = np.maximum(thresholds.max_interior_click_step, t_rms * thresholds.max_interior_click_rms_mult)
            t_quiet_floor = (
                INTERIOR_CLICK_QUIET_FLOOR
                if thresholds.max_interior_click_step <= DEFAULT_MAX_INTERIOR_CLICK_STEP
                else max(
                    INTERIOR_CLICK_QUIET_FLOOR,
                    INTERIOR_CLICK_QUIET_FLOOR * (thresholds.max_interior_click_step / DEFAULT_MAX_INTERIOR_CLICK_STEP),
                )
            )
            t_quiet = np.maximum(
                min(t_quiet_floor, thresholds.max_interior_click_step),
                t_rms * thresholds.max_interior_click_rms_mult,
            )
            t_med_g = np.maximum(t_med, ZERO_DROPOUT_ABS_EPS) * INTERIOR_CLICK_MEDIAN_MULT
            t_exceed = (t_step > t_hard) | ((t_step > t_quiet) & (t_step > t_med_g))
            interior_click_max = max(interior_click_max, float(t_step.max()))
            if np.any(t_exceed):
                has_exceed = True
                worst_ex = max(worst_ex, float(t_step[t_exceed].max()))
        if has_exceed:
            failures.append(
                f"interior_click_pop: step={worst_ex:.3f} > {thresholds.max_interior_click_step:.2f}"
            )

    int_lufs = measure_integrated_lufs(wf, sr) if float(sr) > KWEIGHT_MIN_SAMPLE_RATE_HZ else LUFS_SILENCE_FLOOR_DB

    return AudioGateReport(
        passed=(len(failures) == 0),
        sample_rate=sr,
        channels=channels,
        num_samples=n_samples,
        duration_s=round(dur_s, ROUND_DIGITS),
        video_duration_s=round(float(video_duration_s), ROUND_DIGITS) if video_duration_s is not None else None,
        av_duration_diff_s=round(av_diff, ROUND_DIGITS) if av_diff is not None else None,
        rms_db=round(rms_db, ROUND_DB_DIGITS),
        peak_db=round(peak_db, ROUND_DB_DIGITS),
        clip_pct=round(clip_pct, ROUND_DIGITS),
        max_clip_run=max_clip_run,
        dc_offset=round(dc_offset, ROUND_DC_DIGITS),
        stereo_corr=round(stereo_corr, ROUND_DIGITS),
        lr_diff_db=round(lr_diff_db, ROUND_DB_DIGITS),
        lr_imbalance_db=round(lr_imbalance_db, ROUND_DB_DIGITS),
        band_sub_pct=round(sub_pct, ROUND_PCT_DIGITS),
        band_voice_pct=round(voice_pct, ROUND_PCT_DIGITS),
        band_3k5_8k_pct=round(midhi_pct, ROUND_PCT_DIGITS),
        band_hf8k_pct=round(worst_hf8k_pct, ROUND_PCT_DIGITS),
        hf_flatness=round(worst_hf_flat, ROUND_DIGITS),
        start_step_max=round(start_step, ROUND_DIGITS),
        end_step_max=round(end_step, ROUND_DIGITS),
        failures=failures,
        max_zero_dropout_s=round(max_zero_dropout_s, ROUND_DIGITS),
        integrated_lufs=round(int_lufs, ROUND_DB_DIGITS),
        interior_click_max=round(interior_click_max, ROUND_DIGITS),
        av_start_skew_s=round(start_skew, ROUND_DIGITS) if start_skew is not None else None,
    )


def compare_waveforms(
    ref_waveform: np.ndarray,
    cand_waveform: np.ndarray,
    *,
    sample_rate: int = EXPECTED_SAMPLE_RATE,
) -> dict[str, float]:
    """Compute SI-SDR (dB), Log-Spectral Distance (dB), envelope PCC, and envelope lag (ms)."""
    ref = _normalize_waveform_2d(ref_waveform)
    cand = _normalize_waveform_2d(cand_waveform)
    if (ref.size and not bool(np.all(np.isfinite(ref)))) or (cand.size and not bool(np.all(np.isfinite(cand)))):
        raise ValueError("compare_waveforms received non-finite (NaN/Inf) samples")
    n = min(int(ref.shape[1]), int(cand.shape[1]))
    c = min(int(ref.shape[0]), int(cand.shape[0]))
    a = ref[:c, :n].reshape(-1)
    b = cand[:c, :n].reshape(-1)

    alpha = float(np.dot(b, a) / (np.dot(a, a) + EPS))
    target = alpha * a
    noise = b - target
    si_sdr = DB_POWER_FACTOR * math.log10((float(np.dot(target, target)) + EPS) / (float(np.dot(noise, noise)) + EPS))

    am = ref[:c, :n].mean(axis=0)
    bm = cand[:c, :n].mean(axis=0)
    n_fft = min(STFT_N_FFT, max(MIN_STFT_N_FFT, 1 << (n.bit_length() - 1))) if n < STFT_N_FFT else STFT_N_FFT
    hop = max(1, min(STFT_HOP, n_fft // STFT_HOP_DIVISOR))
    win = np.hanning(n_fft)
    if n < n_fft:
        va = np.pad(am, (0, n_fft - n))[None, :]
        vb = np.pad(bm, (0, n_fft - n))[None, :]
    else:
        va = np.lib.stride_tricks.sliding_window_view(am, n_fft)[::hop]
        vb = np.lib.stride_tricks.sliding_window_view(bm, n_fft)[::hop]
    lsd_sum = 0.0
    n_fr_tot = int(va.shape[0])
    for start in range(0, n_fr_tot, STFT_CHUNK_FRAMES):
        fa = va[start : start + STFT_CHUNK_FRAMES]
        fb = vb[start : start + STFT_CHUNK_FRAMES]
        sa = np.abs(np.fft.rfft(fa * win[None, :], axis=1)) ** 2 + POWER_EPS
        sb = np.abs(np.fft.rfft(fb * win[None, :], axis=1)) ** 2 + POWER_EPS
        lsd_sum += float(np.sum(np.sqrt(np.mean((DB_POWER_FACTOR * np.log10(sa / sb)) ** 2, axis=1))))
    lsd = lsd_sum / float(max(1, n_fr_tot))

    step = max(1, int(round(float(sample_rate) * ENV_FRAME_MS / MS_PER_SEC)))
    n_env = n // step
    if n_env >= MIN_ENV_FRAMES:
        ea = np.sqrt(np.mean(am[: n_env * step].reshape(n_env, step) ** 2, axis=1))
        eb = np.sqrt(np.mean(bm[: n_env * step].reshape(n_env, step) ** 2, axis=1))
        eac = ea - ea.mean()
        ebc = eb - eb.mean()
        na = float(np.linalg.norm(eac))
        nb = float(np.linalg.norm(ebc))
        if na <= EPS or nb <= EPS:
            env_pcc = 1.0 if (na <= EPS and nb <= EPS) else 0.0
            lag_ms = 0.0
        else:
            env_pcc = float(np.dot(eac, ebc) / (na * nb))
            max_lag = min(MAX_LAG_FRAMES, max(1, n_env // LAG_SEARCH_DIVISOR))
            best_lag = 0
            best_c = INIT_BEST_CORR
            for lag in range(-max_lag, max_lag + 1):
                if lag < 0:
                    x, y = eac[-lag:], ebc[: n_env + lag]
                elif lag > 0:
                    x, y = eac[: n_env - lag], ebc[lag:]
                else:
                    x, y = eac, ebc
                nx = float(np.linalg.norm(x))
                ny = float(np.linalg.norm(y))
                corr = 0.0 if (nx <= EPS or ny <= EPS) else float(np.dot(x, y) / (nx * ny))
                if (corr > best_c + EPS) or (abs(corr - best_c) <= EPS and abs(lag) < abs(best_lag)):
                    best_c = corr
                    best_lag = lag
            lag_ms = float(best_lag) * ENV_FRAME_MS
    else:
        env_pcc = 1.0
        lag_ms = 0.0

    return {
        "si_sdr_db": round(si_sdr, ROUND_DB_DIGITS),
        "lsd_db": round(lsd, ROUND_LSD_DIGITS),
        "env_pcc": round(env_pcc, ROUND_DIGITS),
        "env_lag_ms": round(lag_ms, ROUND_PCT_DIGITS),
    }


def probe_media_audio(path: str | Path) -> tuple[np.ndarray, int, float | None, dict[str, Any]]:
    """Decode audio stream from an MP4/WAV/FLAC file via ffprobe + ffmpeg into [C, L] float32."""
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Audio/media file not found: {p}")
    probe_raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=index,codec_type,codec_name,sample_rate,channels,bit_rate,duration,start_time:stream_disposition=attached_pic:format=duration",
            "-of",
            "json",
            str(p),
        ],
        stdin=subprocess.DEVNULL,
        text=True,
        timeout=SUBPROC_TIMEOUT_S,
    )
    probe_obj = json.loads(probe_raw)
    streams = probe_obj.get("streams") or []
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    v_streams = [
        s
        for s in streams
        if s.get("codec_type") == "video" and int((s.get("disposition") or {}).get("attached_pic", 0)) != 1
    ]
    if not a_streams:
        raise ValueError(f"No audio stream found in {p}")
    a_info = a_streams[0]
    try:
        sr = int(a_info.get("sample_rate", 0))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid audio sample_rate in {p}: {a_info.get('sample_rate')!r}") from exc
    if sr < 1:
        raise ValueError(f"Invalid audio sample_rate in {p}: {sr}")
    try:
        ch = int(a_info.get("channels", 0))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid audio channels in {p}: {a_info.get('channels')!r}") from exc
    if ch < 1:
        raise ValueError(f"Invalid audio channels in {p}: {ch}")
    v_dur = None
    av_start_skew = None
    if v_streams:
        for cand_dur in (
            v_streams[0].get("duration"),
            (probe_obj.get("format") or {}).get("duration"),
        ):
            if cand_dur in (None, "", "N/A"):
                continue
            try:
                v_dur_raw = float(cand_dur)
            except (TypeError, ValueError):
                continue
            if math.isfinite(v_dur_raw) and v_dur_raw >= 0.0:
                v_dur = v_dur_raw
                break
        a_st_raw = a_info.get("start_time")
        v_st_raw = v_streams[0].get("start_time")
        if a_st_raw not in (None, "", "N/A") and v_st_raw not in (None, "", "N/A"):
            try:
                a_st = float(a_st_raw)
                v_st = float(v_st_raw)
                if math.isfinite(a_st) and math.isfinite(v_st):
                    av_start_skew = abs(a_st - v_st)
            except (TypeError, ValueError):
                pass
    a_info = dict(a_info)
    a_info["_av_start_skew_s"] = av_start_skew
    raw_pcm = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(p),
            "-map",
            "0:a:0",
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-",
        ],
        stdin=subprocess.DEVNULL,
        timeout=SUBPROC_TIMEOUT_S,
    )
    if len(raw_pcm) == 0:
        raise ValueError(f"Decoded empty PCM audio stream from {p}")
    frame_bytes = ch * PCM_F32_BYTES
    if (len(raw_pcm) % frame_bytes) != 0:
        raise ValueError(
            f"Decoded truncated PCM audio stream ({len(raw_pcm)} B, not divisible by {frame_bytes}) from {p}"
        )
    arr = np.frombuffer(raw_pcm, dtype=np.float32)
    wf = arr.reshape(-1, ch).T.copy()
    return wf, sr, v_dur, a_info


def evaluate_media_file(
    path: str | Path,
    *,
    thresholds: AudioGateThresholds = DEFAULT_AUDIO_THRESHOLDS,
) -> tuple[AudioGateReport, np.ndarray]:
    wf, sr, v_dur, info = probe_media_audio(path)
    rep = evaluate_waveform(
        wf,
        sample_rate=sr,
        video_duration_s=v_dur,
        av_start_skew_s=info.get("_av_start_skew_s") if isinstance(info, dict) else None,
        thresholds=thresholds,
    )
    return rep, wf


AUDIO_GATE_MEDIA_EXTENSIONS = frozenset({".mp4", ".wav", ".flac", ".m4a", ".aac"})


def expand_audio_media_paths(inputs: Sequence[str], *, recursive: bool = False) -> list[Path]:
    """Expand file/directory arguments into sorted regular audio/media file paths (skipping symlinks & hidden entries)."""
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
                if child.suffix.lower() in AUDIO_GATE_MEDIA_EXTENSIONS:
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
    ap = argparse.ArgumentParser(description="Permanent Audio Quality Gate for MiniMax H3 Video + Audio")
    ap.add_argument("media", nargs="+", help="MP4/WAV/FLAC file(s) or directory path(s) to scan")
    ap.add_argument("--recursive", action="store_true", help="Recurse into subdirectories when scanning directories")
    ap.add_argument("--expected-sr", type=int, default=EXPECTED_SAMPLE_RATE)
    ap.add_argument("--allow-silence", action="store_true")
    ap.add_argument("--no-require-stereo", action="store_true", help="Allow mono tracks without failing stereo check")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Emit deterministic JSON report")
    args = ap.parse_args(argv)

    paths = expand_audio_media_paths(args.media, recursive=bool(args.recursive))
    if not paths:
        if args.as_json:
            print("[]")
        else:
            print("[FAIL] No matching audio/media files found.")
        return 1

    thr = AudioGateThresholds(
        expected_sample_rate=int(args.expected_sr),
        allow_silence=bool(args.allow_silence),
        require_stereo=not bool(args.no_require_stereo),
    )
    all_ok = True
    records = []
    for mpath in paths:
        try:
            rep, _wf = evaluate_media_file(mpath, thresholds=thr)
        except Exception as exc:
            all_ok = False
            err_msg = f"decode_error: {type(exc).__name__}: {exc}"
            records.append(
                {"file": mpath.name, "path": str(mpath), "passed": False, "failures": [err_msg]}
            )
            if not args.as_json:
                print(f"[FAIL] {mpath.name:38s} | {err_msg}")
            continue
        all_ok = all_ok and rep.passed
        rec = {"file": mpath.name, "path": str(mpath), **rep.to_summary_dict()}
        records.append(rec)
        if not args.as_json:
            st = "PASS" if rep.passed else "FAIL"
            av_s = f" av_diff={rep.av_duration_diff_s:.3f}s" if rep.av_duration_diff_s is not None else ""
            print(
                f"[{st}] {mpath.name:38s} "
                f"sr={rep.sample_rate}Hz ch={rep.channels} dur={rep.duration_s:.3f}s{av_s} "
                f"rms={rep.rms_db:6.2f}dB pk={rep.peak_db:6.2f}dB clip={rep.clip_pct:.3f}% "
                f"dc={rep.dc_offset:.4f} corr={rep.stereo_corr:.3f} hf8k={rep.band_hf8k_pct:.1f}%"
                + (f" | {'; '.join(rep.failures)}" if rep.failures else "")
            )
    if args.as_json:
        print(json.dumps(records, indent=2, sort_keys=True))
    return 0 if all_ok else 1


NODE_CLASS_MAPPINGS: dict = {}
NODE_DISPLAY_NAME_MAPPINGS: dict = {}

if __name__ == "__main__":
    raise SystemExit(main())
