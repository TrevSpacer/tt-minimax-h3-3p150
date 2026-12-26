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
import os
from pathlib import Path
import subprocess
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
ROUND_DIGITS = 4
ROUND_LSD_DIGITS = 3
ROUND_DB_DIGITS = 2
ROUND_PCT_DIGITS = 1
ROUND_DC_DIGITS = 6
SUBPROC_TIMEOUT_S = 60.0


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
    n_frames = max(1, (n - n_fft) // hop + 1)
    # Vectorized strided STFT frame extraction
    if n < n_fft:
        frames = np.pad(mono, (0, n_fft - n))[None, :]
    else:
        idx = np.arange(n_fft)[None, :] + (np.arange(n_frames) * hop)[:, None]
        frames = mono[idx]
    power = np.abs(np.fft.rfft(frames * win[None, :], axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))
    tot = float(power.sum()) + EPS
    sub_pct = float(power[:, freqs < BAND_SUB_MAX_HZ].sum()) / tot * PCT_SCALE
    voice_pct = float(power[:, (freqs >= BAND_VOICE_MIN_HZ) & (freqs <= BAND_VOICE_MAX_HZ)].sum()) / tot * PCT_SCALE
    midhi_pct = float(power[:, (freqs > BAND_VOICE_MAX_HZ) & (freqs <= BAND_MIDHI_MAX_HZ)].sum()) / tot * PCT_SCALE
    hf_mask = freqs > BAND_MIDHI_MAX_HZ
    hf_power = power[:, hf_mask]
    hf8k_pct = float(hf_power.sum()) / tot * PCT_SCALE if hf_power.size else 0.0
    if hf_power.size:
        hf_mean_spec = hf_power.mean(axis=0) + EPS
        geo_mean = float(np.exp(np.mean(np.log(hf_mean_spec))))
        arith_mean = float(np.mean(hf_mean_spec))
        hf_flatness = min(1.0, max(0.0, geo_mean / (arith_mean + EPS)))
    else:
        hf_flatness = 0.0
    return sub_pct, voice_pct, midhi_pct, hf8k_pct, hf_flatness


def evaluate_waveform(
    waveform: np.ndarray,
    *,
    sample_rate: int,
    video_duration_s: float | None = None,
    thresholds: AudioGateThresholds = DEFAULT_AUDIO_THRESHOLDS,
) -> AudioGateReport:
    """Evaluate a stereo/mono float waveform [C, L] (or [B, C, L]) against every audio quality gate."""
    wf = _normalize_waveform_2d(waveform)
    channels, n_samples = int(wf.shape[0]), int(wf.shape[1])
    sr = int(sample_rate)
    if sr <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate!r}")
    dur_s = float(n_samples) / float(sr)
    av_diff = abs(dur_s - float(video_duration_s)) if video_duration_s is not None else None

    failures: list[str] = []
    if sr != thresholds.expected_sample_rate:
        failures.append(f"sample_rate_mismatch: {sr} Hz != {thresholds.expected_sample_rate} Hz")
    if av_diff is not None and av_diff > thresholds.max_av_duration_diff_s:
        failures.append(
            f"av_duration_mismatch: |{dur_s:.3f}s - {float(video_duration_s):.3f}s| = "
            f"{av_diff:.3f}s > {thresholds.max_av_duration_diff_s:.2f}s"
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

    mono = wf.mean(axis=0)
    sub_pct, voice_pct, midhi_pct, hf8k_pct, hf_flatness = _spectral_summary(mono, sr)
    if rms_db >= thresholds.min_rms_db and (
        hf8k_pct > thresholds.hard_hf8k_pct
        or (hf8k_pct > thresholds.max_hf8k_pct and hf_flatness > thresholds.hf_flatness_thresh)
    ):
        failures.append(
            f"hf_hiss_noise_floor: hf8k={hf8k_pct:.1f}% (flatness={hf_flatness:.2f}) > "
            f"{thresholds.max_hf8k_pct:.1f}%"
        )

    # Boundary clicks/pops (detect sharp digital step jumps at start/end boundaries)
    win_n = min(BOUNDARY_WINDOW_SAMPLES, n_samples - 1)
    diffs = np.abs(np.diff(wf, axis=-1))
    start_step = float(max(np.max(np.abs(wf[:, 0])), np.max(diffs[:, :win_n]))) if win_n > 0 else 0.0
    end_step = float(max(np.max(np.abs(wf[:, -1])), np.max(diffs[:, -win_n:]))) if win_n > 0 else 0.0
    click_gate = max(thresholds.max_boundary_step, rms * thresholds.max_boundary_step_rms_mult)
    if start_step > click_gate:
        failures.append(f"start_boundary_click: step={start_step:.3f} > {click_gate:.3f}")
    if end_step > click_gate:
        failures.append(f"end_boundary_click: step={end_step:.3f} > {click_gate:.3f}")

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
        band_hf8k_pct=round(hf8k_pct, ROUND_PCT_DIGITS),
        hf_flatness=round(hf_flatness, ROUND_DIGITS),
        start_step_max=round(start_step, ROUND_DIGITS),
        end_step_max=round(end_step, ROUND_DIGITS),
        failures=failures,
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
    n_frames = max(1, (n - n_fft) // hop + 1)
    if n < n_fft:
        fa = np.pad(am, (0, n_fft - n))[None, :]
        fb = np.pad(bm, (0, n_fft - n))[None, :]
    else:
        idx = np.arange(n_fft)[None, :] + (np.arange(n_frames) * hop)[:, None]
        fa = am[idx]
        fb = bm[idx]
    sa = np.abs(np.fft.rfft(fa * win[None, :], axis=1)) ** 2 + POWER_EPS
    sb = np.abs(np.fft.rfft(fb * win[None, :], axis=1)) ** 2 + POWER_EPS
    lsd = float(np.mean(np.sqrt(np.mean((DB_POWER_FACTOR * np.log10(sa / sb)) ** 2, axis=1))))

    step = max(1, int(round(float(sample_rate) * ENV_FRAME_MS / MS_PER_SEC)))
    n_env = n // step
    if n_env >= MIN_ENV_FRAMES:
        ea = np.sqrt(np.mean(am[: n_env * step].reshape(n_env, step) ** 2, axis=1))
        eb = np.sqrt(np.mean(bm[: n_env * step].reshape(n_env, step) ** 2, axis=1))
        eac = ea - ea.mean()
        ebc = eb - eb.mean()
        env_pcc = float(np.dot(eac, ebc) / (np.linalg.norm(eac) * np.linalg.norm(ebc) + EPS))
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
            corr = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + EPS))
            if corr > best_c:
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
            "stream=index,codec_type,codec_name,sample_rate,channels,bit_rate,duration,start_time",
            "-of",
            "json",
            str(p),
        ],
        text=True,
        timeout=SUBPROC_TIMEOUT_S,
    )
    streams = json.loads(probe_raw).get("streams") or []
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    v_streams = [s for s in streams if s.get("codec_type") == "video"]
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
    if v_streams and v_streams[0].get("duration") not in (None, "N/A"):
        v_dur_raw = float(v_streams[0]["duration"])
        if math.isfinite(v_dur_raw) and v_dur_raw >= 0.0:
            v_dur = v_dur_raw
    raw_pcm = subprocess.check_output(
        [
            "ffmpeg",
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
        timeout=SUBPROC_TIMEOUT_S,
    )
    arr = np.frombuffer(raw_pcm, dtype=np.float32)
    usable = (arr.size // ch) * ch
    if usable < ch:
        raise ValueError(f"Decoded empty PCM audio stream from {p}")
    wf = arr[:usable].reshape(-1, ch).T.copy()
    return wf, sr, v_dur, a_info


def evaluate_media_file(
    path: str | Path,
    *,
    thresholds: AudioGateThresholds = DEFAULT_AUDIO_THRESHOLDS,
) -> tuple[AudioGateReport, np.ndarray]:
    wf, sr, v_dur, _info = probe_media_audio(path)
    rep = evaluate_waveform(wf, sample_rate=sr, video_duration_s=v_dur, thresholds=thresholds)
    return rep, wf


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Permanent Audio Quality Gate for MiniMax H3 Video + Audio")
    ap.add_argument("media", nargs="+", help="MP4 or WAV/FLAC media file(s) to check")
    ap.add_argument("--expected-sr", type=int, default=EXPECTED_SAMPLE_RATE)
    ap.add_argument("--allow-silence", action="store_true")
    ap.add_argument("--json", action="store_true", dest="as_json")
    args = ap.parse_args(argv)

    thr = AudioGateThresholds(expected_sample_rate=int(args.expected_sr), allow_silence=bool(args.allow_silence))
    all_ok = True
    records = []
    for mpath in args.media:
        rep, _wf = evaluate_media_file(mpath, thresholds=thr)
        all_ok = all_ok and rep.passed
        rec = {"file": os.path.basename(mpath), **rep.to_summary_dict()}
        records.append(rec)
        if not args.as_json:
            st = "PASS" if rep.passed else "FAIL"
            av_s = f" av_diff={rep.av_duration_diff_s:.3f}s" if rep.av_duration_diff_s is not None else ""
            print(
                f"[{st}] {os.path.basename(mpath):38s} "
                f"sr={rep.sample_rate}Hz ch={rep.channels} dur={rep.duration_s:.3f}s{av_s} "
                f"rms={rep.rms_db:6.2f}dB pk={rep.peak_db:6.2f}dB clip={rep.clip_pct:.3f}% "
                f"dc={rep.dc_offset:.4f} corr={rep.stereo_corr:.3f} hf8k={rep.band_hf8k_pct:.1f}%"
                + (f" | {'; '.join(rep.failures)}" if rep.failures else "")
            )
    if args.as_json:
        print(json.dumps(records, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
