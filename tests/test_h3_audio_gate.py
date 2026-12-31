# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Red-first unit tests for permanent Audio Quality Gate (MinimaxH3/tools/h3_audio_gate.py)."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tt_minimax_h3"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import h3_audio_gate as ag  # noqa: E402

SR_32K = 32000
DUR_S = 2.0


def _make_clean_stereo(dur_s: float = DUR_S, sr: int = SR_32K) -> np.ndarray:
    """Create clean dynamic stereo audio [2, N] at 32 kHz (smooth fade-in/out, distinct L/R ambience)."""
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    env = np.sin(math.pi * np.clip(t / dur_s, 0.0, 1.0)) ** 0.5
    left = env * (0.22 * np.sin(2 * math.pi * 220.0 * t) + 0.12 * np.sin(2 * math.pi * 660.0 * t + 0.3))
    right = env * (0.20 * np.sin(2 * math.pi * 220.0 * t + 0.25) + 0.14 * np.sin(2 * math.pi * 440.0 * t + 0.7))
    return np.stack([left, right], axis=0).astype(np.float32)


def test_clean_stereo_audio_passes_all_gates() -> None:
    wf = _make_clean_stereo()
    rep = ag.evaluate_waveform(wf, sample_rate=SR_32K, video_duration_s=DUR_S)
    assert rep.passed, f"Expected clean stereo audio to pass, got failures: {rep.failures}"
    assert rep.sample_rate == SR_32K
    assert rep.channels == 2
    assert rep.clip_pct == 0.0
    assert abs(rep.dc_offset) < 1e-3
    assert rep.av_duration_diff_s is not None and rep.av_duration_diff_s <= 0.01
    summary = rep.to_summary_dict()
    assert summary["passed"] is True
    assert "rms_db" in summary and "stereo_corr" in summary


def test_nan_inf_and_silence_fail_loudly() -> None:
    wf_nan = _make_clean_stereo()
    wf_nan[0, 1000] = float("nan")
    rep_nan = ag.evaluate_waveform(wf_nan, sample_rate=SR_32K)
    assert not rep_nan.passed
    assert any("non_finite" in f for f in rep_nan.failures)

    wf_inf = _make_clean_stereo()
    wf_inf[1, 500] = float("inf")
    rep_inf = ag.evaluate_waveform(wf_inf, sample_rate=SR_32K)
    assert not rep_inf.passed
    assert any("non_finite" in f for f in rep_inf.failures)

    wf_silent = np.zeros((2, SR_32K * 2), dtype=np.float32)
    rep_sil = ag.evaluate_waveform(wf_silent, sample_rate=SR_32K)
    assert not rep_sil.passed
    assert any("silence" in f for f in rep_sil.failures)


def test_clipping_dc_offset_and_hf_hiss_fail() -> None:
    # Hard clipping (> 2% clipped samples)
    wf_clip = np.clip(_make_clean_stereo() * 8.0, -1.0, 1.0)
    rep_clip = ag.evaluate_waveform(wf_clip, sample_rate=SR_32K)
    assert not rep_clip.passed
    assert any("clip" in f for f in rep_clip.failures)

    # DC offset (+0.08)
    wf_dc = _make_clean_stereo() + 0.08
    rep_dc = ag.evaluate_waveform(wf_dc, sample_rate=SR_32K)
    assert not rep_dc.passed
    assert any("dc_offset" in f for f in rep_dc.failures)

    # High-frequency white-noise hiss above 8 kHz (modulated random carrier at 12 kHz)
    rng = np.random.default_rng(123)
    n = SR_32K * 2
    t = np.arange(n, dtype=np.float32) / float(SR_32K)
    raw_noise = rng.normal(0.0, 1.0, size=(2, n)).astype(np.float32)
    # High-pass via alternating-sign modulation (pushes bulk energy to 8..16 kHz)
    alt = np.where((np.arange(n) % 2) == 0, 1.0, -1.0).astype(np.float32)
    hiss = 0.25 * (raw_noise * alt[None, :]) + 0.02 * np.sin(2 * math.pi * 440.0 * t)[None, :]
    rep_hiss = ag.evaluate_waveform(hiss.astype(np.float32), sample_rate=SR_32K)
    assert not rep_hiss.passed
    assert any("hf_hiss" in f for f in rep_hiss.failures)


def test_stereo_collapse_dead_channel_sr_mismatch_and_av_desync_fail() -> None:
    # Mono input when stereo is required
    wf_mono = _make_clean_stereo()[:1, :]
    rep_mono = ag.evaluate_waveform(wf_mono, sample_rate=SR_32K)
    assert not rep_mono.passed
    assert any("stereo" in f or "channels" in f for f in rep_mono.failures)

    # Dead right channel (L active, R silent)
    wf_dead_r = _make_clean_stereo()
    wf_dead_r[1, :] = 0.0
    rep_dead_r = ag.evaluate_waveform(wf_dead_r, sample_rate=SR_32K)
    assert not rep_dead_r.passed
    assert any("dead_channel" in f or "imbalance" in f for f in rep_dead_r.failures)

    # Exact bit-identical mono duplication (stereo collapse)
    wf_dup = _make_clean_stereo()
    wf_dup[1, :] = wf_dup[0, :]
    rep_dup = ag.evaluate_waveform(wf_dup, sample_rate=SR_32K)
    assert not rep_dup.passed
    assert any("stereo_collapse" in f for f in rep_dup.failures)

    # Wrong sample rate (44100 instead of 32000)
    wf_ok = _make_clean_stereo()
    rep_sr = ag.evaluate_waveform(wf_ok, sample_rate=44100)
    assert not rep_sr.passed
    assert any("sample_rate" in f for f in rep_sr.failures)

    # AV duration desync (audio 2.0s vs video 2.5s -> 0.50s > 0.15s)
    rep_sync = ag.evaluate_waveform(wf_ok, sample_rate=SR_32K, video_duration_s=2.5)
    assert not rep_sync.passed
    assert any("av_duration" in f for f in rep_sync.failures)


def test_boundary_click_detection_and_comparative_parity() -> None:
    # Abrupt digital step click at end boundary
    wf_click = _make_clean_stereo()
    wf_click[:, -4:] = 0.95
    rep_click = ag.evaluate_waveform(wf_click, sample_rate=SR_32K)
    assert not rep_click.passed
    assert any("click" in f for f in rep_click.failures)

    # Comparative metrics: identical pair vs 50ms shifted pair
    ref = _make_clean_stereo(dur_s=2.0, sr=SR_32K)
    # Add sharp envelope burst at 0.5s so lag detection is unambiguous
    ref[:, 16000:16640] += 0.35
    same = ag.compare_waveforms(ref, ref.copy(), sample_rate=SR_32K)
    assert same["si_sdr_db"] > 60.0
    assert same["lsd_db"] < 1e-4
    assert same["env_pcc"] > 0.999
    assert abs(same["env_lag_ms"]) <= 1.0

    shift_samples = int(0.050 * SR_32K)  # +50 ms delay
    delayed = np.zeros_like(ref)
    delayed[:, shift_samples:] = ref[:, :-shift_samples]
    diff_m = ag.compare_waveforms(ref, delayed, sample_rate=SR_32K)
    assert 40.0 <= diff_m["env_lag_ms"] <= 60.0


def test_malformed_inputs_raise_clean_value_error() -> None:
    with pytest.raises(ValueError, match="audio waveform"):
        ag.evaluate_waveform(np.zeros((2, 10), dtype=np.float32), sample_rate=SR_32K)
    with pytest.raises(ValueError, match="sample_rate"):
        ag.evaluate_waveform(_make_clean_stereo(), sample_rate=0)


def test_saudit_probe_media_audio_rejects_zero_channels_and_zero_sr(tmp_path, monkeypatch) -> None:
    """/saudit VULN-2 red-first: corrupt ffprobe metadata (channels=0 / sample_rate=0 / empty PCM) raises ValueError, never ZeroDivisionError."""
    dummy = tmp_path / "corrupt.mp4"
    dummy.write_bytes(b"FAKE")

    # 1. channels == 0 must raise ValueError (not ZeroDivisionError in arr.size // ch)
    monkeypatch.setattr(
        ag.subprocess,
        "check_output",
        lambda cmd, **kw: '{"streams":[{"codec_type":"audio","sample_rate":"32000","channels":0}]}'
        if cmd[0] == "ffprobe"
        else b"\x00" * 32,
    )
    with pytest.raises(ValueError, match="channels"):
        ag.probe_media_audio(dummy)

    # 2. sample_rate == 0 must raise ValueError
    monkeypatch.setattr(
        ag.subprocess,
        "check_output",
        lambda cmd, **kw: '{"streams":[{"codec_type":"audio","sample_rate":"0","channels":2}]}'
        if cmd[0] == "ffprobe"
        else b"\x00" * 32,
    )
    with pytest.raises(ValueError, match="sample_rate"):
        ag.probe_media_audio(dummy)

    # 3. Empty PCM payload must raise ValueError cleanly
    monkeypatch.setattr(
        ag.subprocess,
        "check_output",
        lambda cmd, **kw: '{"streams":[{"codec_type":"audio","sample_rate":"32000","channels":2}]}'
        if cmd[0] == "ffprobe"
        else b"",
    )
    with pytest.raises(ValueError, match="empty PCM"):
        ag.probe_media_audio(dummy)


def test_floor9_lufs_measurement_and_normalize_minus16() -> None:
    """Track 4 red-first: ITU-R BS.1770-4 LUFS measurement & -16 LUFS normalization with -1 dBTP ceiling."""
    sr = 32000
    t = np.arange(sr * 2, dtype=np.float64) / float(sr)
    # Quiet stereo 1 kHz sine (~-32 LUFS) -> should boost to ~-16 LUFS without clipping
    quiet = np.stack([0.025 * np.sin(2.0 * np.pi * 1000.0 * t), 0.025 * np.sin(2.0 * np.pi * 1001.0 * t)], axis=0)
    in_lufs = ag.measure_integrated_lufs(quiet, sr)
    assert -34.0 <= in_lufs <= -30.0, f"Unexpected input LUFS: {in_lufs}"

    norm, info = ag.normalize_waveform_lufs(quiet, sr, target_lufs=-16.0)
    assert norm.shape == quiet.shape
    assert abs(info["output_lufs"] - (-16.0)) <= 0.35, f"LUFS miss: {info}"
    assert float(np.max(np.abs(norm))) <= 0.892, f"Exceeded -1 dBTP ceiling: {np.max(np.abs(norm))}"
    rep = ag.evaluate_waveform(norm, sample_rate=sr)
    assert rep.passed, f"Normalized audio failed audio gate: {rep.failures}"

    # target_lufs == 0.0 -> exact no-op
    noop, noop_info = ag.normalize_waveform_lufs(quiet, sr, target_lufs=0.0)
    assert np.array_equal(noop, quiet)
    assert noop_info["applied_gain_db"] == 0.0

    # Dead silence must NEVER be amplified
    zeros = np.zeros((2, sr), dtype=np.float32)
    z_out, z_info = ag.normalize_waveform_lufs(zeros, sr, target_lufs=-16.0)
    assert float(np.max(np.abs(z_out))) == 0.0
    assert z_info["applied_gain_db"] == 0.0

    # High-crest-factor pulse: peak ceiling -1.0 dBTP must clamp gain to prevent clipping
    spiky = quiet.copy()
    spiky[:, sr // 2] = 0.7
    s_out, s_info = ag.normalize_waveform_lufs(spiky, sr, target_lufs=-16.0, peak_ceiling_db=-1.0)
    assert s_info["peak_limited"] is True
    assert float(np.max(np.abs(s_out))) <= 0.892


def test_floor12_audio_gate_directory_batch_scan_and_json(tmp_path: Path, capsys) -> None:
    """Floor 12 Item 27 red-first: directory batch-scan emits deterministic JSON and non-zero exit on bad WAV."""
    import json
    import wave

    scan_dir = tmp_path / "batch_audio"
    scan_dir.mkdir()

    def _write_wav(path: Path, wf: np.ndarray, sr: int = SR_32K) -> None:
        pcm = np.clip(wf.T * 32767.0, -32768, 32767).astype("<i2")
        with wave.open(str(path), "wb") as w:
            w.setnchannels(int(wf.shape[0]))
            w.setsampwidth(2)
            w.setframerate(int(sr))
            w.writeframes(pcm.tobytes())

    _write_wav(scan_dir / "a_ok.wav", _make_clean_stereo(dur_s=1.0))
    _write_wav(scan_dir / "b_ok.wav", _make_clean_stereo(dur_s=1.0))
    rc_ok = ag.main([str(scan_dir), "--json"])
    assert rc_ok == 0
    recs = json.loads(capsys.readouterr().out)
    assert [r["file"] for r in recs] == ["a_ok.wav", "b_ok.wav"]
    assert all(r["passed"] is True for r in recs)

    _write_wav(scan_dir / "c_silent.wav", np.zeros((2, SR_32K), dtype=np.float32))
    rc_bad = ag.main([str(scan_dir), "--json"])
    assert rc_bad == 1
    recs_bad = json.loads(capsys.readouterr().out)
    assert [r["file"] for r in recs_bad] == ["a_ok.wav", "b_ok.wav", "c_silent.wav"]
    assert recs_bad[2]["passed"] is False


def test_floor14_audio_gate_zero_dropout_and_format_duration_fallback(tmp_path: Path, monkeypatch) -> None:
    """Floor 14 #12/#25: detect contiguous digital-zero dropouts, fallback to format.duration, and export empty ComfyUI mappings."""
    import json

    assert ag.NODE_CLASS_MAPPINGS == {} and ag.NODE_DISPLAY_NAME_MAPPINGS == {}

    # 1. Contiguous 0.4s digital-zero dropout mid-clip fails despite healthy overall RMS
    wf = _make_clean_stereo(dur_s=2.0)
    wf[:, 16000 : 16000 + int(0.4 * SR_32K)] = 0.0
    rep = ag.evaluate_waveform(wf, sample_rate=SR_32K)
    assert rep.passed is False
    assert any("digital_zero_dropout" in f for f in rep.failures)
    assert rep.max_zero_dropout_s >= 0.39

    # 2. probe_media_audio falls back to format.duration when video stream duration is N/A
    dummy = tmp_path / "dummy.mp4"
    dummy.write_bytes(b"fake")
    pcm = np.zeros((2, 128), dtype=np.float32).T.tobytes()

    def _fake_check_output(cmd, **kwargs):
        assert kwargs.get("stdin") == ag.subprocess.DEVNULL
        if cmd[0] == "ffprobe":
            return json.dumps({
                "streams": [
                    {"codec_type": "video", "duration": "N/A"},
                    {"codec_type": "audio", "sample_rate": "32000", "channels": 2},
                ],
                "format": {"duration": "5.875"},
            })
        assert "-nostdin" in cmd
        return pcm

    monkeypatch.setattr(ag.subprocess, "check_output", _fake_check_output)
    _wf, sr, v_dur, _info = ag.probe_media_audio(dummy)
    assert sr == 32000 and v_dur == pytest.approx(5.875)


def test_floor15_audio_gate_true_peak_4x_phase_inversion_clicks_and_start_skew(tmp_path: Path, capsys) -> None:
    """Floor 15 #25b/#29/#30: 4x oversampled true peak, stereo phase inversion, interior click, integrated_lufs, start skew, resilient CLI."""
    import json

    # 1. Inter-sample peak (Fs/4 cosine at +45 deg phase, sample peak 0.707, true peak ~1.0) exceeds sample peak in 4x measurement
    n = SR_32K
    idx = np.arange(n, dtype=np.float32)
    isp = np.cos(0.5 * np.pi * idx + 0.25 * np.pi) * 0.99  # sample peak ~0.70, true peak ~0.99 (> sample peak!)
    tp4 = ag._measure_true_peak_4x(np.stack([isp, isp], axis=0))
    sp = float(np.max(np.abs(isp)))
    assert tp4 > sp * 1.35, f"Expected 4x true peak ({tp4:.4f}) >> sample peak ({sp:.4f})"

    # 2. Stereo phase inversion (R == -L) fails stereo_phase_inverted & report carries integrated_lufs
    clean = _make_clean_stereo(dur_s=2.0)
    inverted = np.stack([clean[0], -clean[0]], axis=0)
    rep_inv = ag.evaluate_waveform(inverted, sample_rate=SR_32K)
    assert rep_inv.passed is False
    assert rep_inv.stereo_corr < -0.95
    assert any("stereo_phase_inversion" in f for f in rep_inv.failures)
    assert rep_inv.integrated_lufs > -40.0

    # 3. Single-channel digital-zero dropout (only R drops out for 0.4s) MUST still be caught!
    one_ch_drop = clean.copy()
    one_ch_drop[1, 16000 : 16000 + int(0.4 * SR_32K)] = 0.0
    rep_drop = ag.evaluate_waveform(one_ch_drop, sample_rate=SR_32K)
    assert rep_drop.passed is False and any("digital_zero_dropout" in f for f in rep_drop.failures)

    # 4. Large A/V start_time skew fails av_start_skew
    rep_skew = ag.evaluate_waveform(clean, sample_rate=SR_32K, av_start_skew_s=0.45)
    assert rep_skew.passed is False and any("av_start_time_skew" in f for f in rep_skew.failures)

    # 5. Corrupt file in main() produces structured failure JSON instead of crashing the batch
    corrupt = tmp_path / "broken.wav"
    corrupt.write_bytes(b"NOT_A_WAV")
    rc = ag.main([str(corrupt), "--json"])
    assert rc == 1
    recs = json.loads(capsys.readouterr().out)
    assert len(recs) == 1 and recs[0]["passed"] is False and recs[0]["failures"]








def test_floor16_polyphase_true_peak_stereo_hiss_and_nan_guards() -> None:
    """Floor 16 #24: 4x Kaiser-sinc polyphase true-peak, finite normalize bounds, stereo non-masking hiss, interior tail click, NaN compare guard."""
    sr = 32000
    # 1. Polyphase filters have exact unit DC gain on every phase
    filters = ag._get_true_peak_polyphase_filters()
    assert len(filters) == 4
    for flt in filters:
        assert abs(float(np.sum(flt)) - 1.0) < 1e-6

    # 2. Inter-sample true peak of Nyquist/2 sine sampled at +/-0.7071 reaches ~1.0 (not 0.7071)
    n = 4096
    t = np.arange(n, dtype=np.float64)
    sig = (np.sin(0.5 * np.pi * t + 0.25 * np.pi) * np.hanning(n)).astype(np.float32)[None, :]
    tp_lin = ag._measure_true_peak_4x(sig)
    assert tp_lin > 0.96 and tp_lin <= 1.02

    # 3. normalize_waveform_lufs rejects non-finite / positive peak_ceiling_db / negative max_gain_db
    with pytest.raises(ValueError):
        ag.normalize_waveform_lufs(sig, sample_rate=sr, peak_ceiling_db=1.0)
    with pytest.raises(ValueError):
        ag.normalize_waveform_lufs(sig, sample_rate=sr, max_gain_db=-1.0)
    with pytest.raises(ValueError):
        ag.normalize_waveform_lufs(sig, sample_rate=sr, target_lufs=float("nan"))

    # 4. Stereo HF hiss on ONE channel must NOT be masked by clean other channel
    rng = np.random.default_rng(123)
    tt = np.arange(sr * 2, dtype=np.float32) / float(sr)
    clean_ch = (0.15 * np.sin(2.0 * np.pi * 440.0 * tt)).astype(np.float32)
    hiss_ch = (rng.standard_normal(sr * 2).astype(np.float32) * 0.08)
    # High-pass hiss by first difference so energy concentrates >8 kHz
    hiss_hp = np.diff(hiss_ch, prepend=hiss_ch[0]).astype(np.float32)
    stereo = np.stack([clean_ch, hiss_hp], axis=0)
    rep_st = ag.evaluate_waveform(stereo, sample_rate=sr)
    assert rep_st.passed is False
    assert any("hf_hiss" in f for f in rep_st.failures)

    # 5. compare_waveforms rejects NaN inputs
    nan_sig = sig.copy()
    nan_sig[0, 10] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        ag.compare_waveforms(nan_sig, sig)


def test_floor17_audio_gate_batch_lufs_stft_chunk_and_validation(tmp_path: Path) -> None:
    """Floor 17 #22-#24: per-item [B>1] LUFS norm, scaled quiet_gate, video_duration_s guard, low-SR guard, hidden dirs."""
    sr = 32000
    t = np.arange(sr, dtype=np.float32) / float(sr)
    loud = np.stack([0.4 * np.sin(2.0 * np.pi * 440.0 * t)] * 2, axis=0)
    quiet = np.stack([0.04 * np.sin(2.0 * np.pi * 440.0 * t)] * 2, axis=0)
    batch = np.stack([loud, quiet], axis=0)  # [2, 2, L]
    normed, _info = ag.normalize_waveform_lufs(batch, sample_rate=sr, target_lufs=-16.0)
    assert normed.shape == batch.shape
    l0 = ag.measure_integrated_lufs(normed[0], sr)
    l1 = ag.measure_integrated_lufs(normed[1], sr)
    assert abs(l0 - (-16.0)) < 1.5 and abs(l1 - (-16.0)) < 1.5

    with pytest.raises(ValueError, match="video_duration_s"):
        ag.evaluate_waveform(loud, sample_rate=sr, video_duration_s=-1.0)
    with pytest.raises(ValueError, match="video_duration_s"):
        ag.evaluate_waveform(loud, sample_rate=sr, video_duration_s=float("nan"))

    # Low sample rate below 2 * KWEIGHT_S1_F0_HZ fails cleanly with Nyquist ValueError
    low_t = np.arange(3000, dtype=np.float32) / 3000.0
    low_sig = np.stack([0.2 * np.sin(2.0 * np.pi * 220.0 * low_t)] * 2, axis=0)
    with pytest.raises(ValueError, match="Nyquist"):
        ag.measure_integrated_lufs(low_sig, sample_rate=3000)

    # Hidden subdirs excluded in expand_audio_media_paths
    vis = tmp_path / "vis.wav"
    hid_dir = tmp_path / ".hidden"
    hid_dir.mkdir()
    hid = hid_dir / "secret.wav"
    vis.write_bytes(b"RIFF")
    hid.write_bytes(b"RIFF")
    found = ag.expand_audio_media_paths([tmp_path])
    assert vis in found and hid not in found


def test_floor19_audio_gate_ola_kweight_and_constant_envelope_lag() -> None:
    """Floor 19 #38/#39: OLA K-weighting matches direct FFT to <1e-5 dB on long clips; constant envelopes report lag_ms=0.0."""
    sr = 32000
    n_long = ag.LUFS_OLA_TRIGGER_SAMPLES + 40_000  # triggers OLA block FFT path
    t = np.arange(n_long, dtype=np.float64) / float(sr)
    sig = np.stack([
        (0.25 * np.sin(2.0 * np.pi * 440.0 * t) + 0.08 * np.sin(2.0 * np.pi * 1760.0 * t)).astype(np.float32),
        (0.20 * np.sin(2.0 * np.pi * 660.0 * t)).astype(np.float32),
    ], axis=0)
    kw_ola = ag._apply_kweight_fft(sig.astype(np.float64), sr)
    # Compare against direct full-length FFT reference
    ir_pad = max(ag.LUFS_IR_PAD_SAMPLES, int(np.ceil(ag.LUFS_IR_PAD_S * float(sr))))
    n_fft_full = 1 << (n_long + ir_pad - 1).bit_length()
    (b0_1, b1_1, b2_1, a1_1, a2_1), (b0_2, b1_2, b2_2, a1_2, a2_2) = ag._kweight_biquads(sr)
    om = 2.0 * np.pi * np.fft.rfftfreq(n_fft_full, d=1.0)
    z1 = np.exp(-1j * om)
    z2 = z1 * z1
    h_tot = ((b0_1 + b1_1 * z1 + b2_1 * z2) / (1.0 + a1_1 * z1 + a2_1 * z2)) * (
        (b0_2 + b1_2 * z1 + b2_2 * z2) / (1.0 + a1_2 * z1 + a2_2 * z2)
    )
    kw_ref = np.fft.irfft(np.fft.rfft(sig.astype(np.float64), n=n_fft_full, axis=1) * h_tot[None, :], n=n_fft_full, axis=1)[:, :n_long]
    assert float(np.max(np.abs(kw_ola - kw_ref))) < 1e-6

    # Constant-envelope pure sine must yield env_lag_ms == 0.0 (not -max_lag*10ms)
    t2 = np.arange(sr * 2, dtype=np.float32) / float(sr)
    tone = np.stack([0.3 * np.sin(2.0 * np.pi * 500.0 * t2)] * 2, axis=0)
    cmp_tone = ag.compare_waveforms(tone, tone, sample_rate=sr)
    assert cmp_tone["env_lag_ms"] == 0.0 and cmp_tone["env_pcc"] == 1.0


def test_wave8_normalize_waveform_lufs_dynamic(monkeypatch) -> None:
    """Wave 8 A3 red-first: piped ffmpeg loudnorm hits -16 LUFS on quiet 73f audio, guards <0.400s short clips & bools."""
    sr = SR_32K
    # 1. Quiet -46.5 LUFS 73f (3.0417s = 97333 samples) [1, 2, N] stereo -> exact -16.0 LUFS (+/-1.0 dB), exact shape/dtype
    n_73f = int(round((73.0 / 24.0) * sr))
    t = np.arange(n_73f, dtype=np.float64) / float(sr)
    env = np.sin(math.pi * np.clip(t / (n_73f / float(sr)), 0.0, 1.0)) ** 0.5
    quiet_l = (env * (0.004 * np.sin(2.0 * math.pi * 260.0 * t) + 0.002 * np.sin(2.0 * math.pi * 780.0 * t))).astype(np.float32)
    quiet_r = (env * (0.0038 * np.sin(2.0 * math.pi * 260.0 * t + 0.3) + 0.0022 * np.sin(2.0 * math.pi * 520.0 * t))).astype(np.float32)
    quiet_3d = np.stack([quiet_l, quiet_r], axis=0)[None, :, :]  # [1, 2, N]
    in_lufs = ag.measure_integrated_lufs(quiet_3d, sr)
    assert -52.0 <= in_lufs <= -42.0, f"expected quiet test clip around -46.5 LUFS, got {in_lufs}"

    out_3d, meta = ag.normalize_waveform_lufs_dynamic(quiet_3d, sample_rate=sr, target_lufs=-16.0)
    assert out_3d.shape == quiet_3d.shape
    assert out_3d.dtype == np.float32
    assert meta["enabled"] is True and meta["mode"] == "ffmpeg_loudnorm"
    out_lufs = ag.measure_integrated_lufs(out_3d, sr)
    assert abs(out_lufs - (-16.0)) <= 1.0, f"expected -16.0 +/-1.0 LUFS, got {out_lufs:.2f} ({meta})"
    rep = ag.evaluate_waveform(out_3d, sample_rate=sr, video_duration_s=73.0 / 24.0)
    assert rep.passed, f"normalized dynamic audio failed audio gate: {rep.failures}"

    # 2. Short clip (< 0.400s LUFS_BLOCK_S, e.g. 5f = 0.208s) delegates to linear normalizer (NO -2.23 LUFS ffmpeg blowup!)
    n_5f = int(round((5.0 / 24.0) * sr))
    t5 = np.arange(n_5f, dtype=np.float64) / float(sr)
    short_wf = np.stack([0.025 * np.sin(2.0 * math.pi * 440.0 * t5), 0.025 * np.sin(2.0 * math.pi * 445.0 * t5)], axis=0).astype(np.float32)
    short_out, short_meta = ag.normalize_waveform_lufs_dynamic(short_wf, sample_rate=sr, target_lufs=-16.0)
    assert short_out.shape == short_wf.shape
    assert short_meta["mode"] == "linear_short_clip"
    short_lufs = ag.measure_integrated_lufs(short_out, sr)
    assert abs(short_lufs - (-16.0)) <= 1.0, f"short clip blew up to {short_lufs:.2f} LUFS!"

    # 3. Dead silence must never be amplified; target_lufs == 0.0 is an exact no-op
    zeros = np.zeros((1, 2, sr), dtype=np.float32)
    z_out, z_meta = ag.normalize_waveform_lufs_dynamic(zeros, sample_rate=sr, target_lufs=-16.0)
    assert float(np.max(np.abs(z_out))) == 0.0 and z_meta["applied_gain_db"] == 0.0
    noop, noop_meta = ag.normalize_waveform_lufs_dynamic(quiet_3d, sample_rate=sr, target_lufs=0.0)
    assert np.array_equal(noop, quiet_3d) and noop_meta["enabled"] is False

    # 4. Reject (-5.0, 0.0), <-30.0, NaN, and bool targets
    for bad_tgt in (-2.0, -4.9, -31.0, float("nan"), True, False):
        with pytest.raises(ValueError):
            ag.normalize_waveform_lufs_dynamic(quiet_3d, sample_rate=sr, target_lufs=bad_tgt)  # type: ignore[arg-type]

    # 5. Missing ffmpeg falls back cleanly to linear normalizer
    monkeypatch.setattr(ag.subprocess, "Popen", lambda *a, **kw: (_ for _ in ()).throw(FileNotFoundError("no ffmpeg")))
    fb_out, fb_meta = ag.normalize_waveform_lufs_dynamic(quiet_3d, sample_rate=sr, target_lufs=-16.0)
    assert fb_out.shape == quiet_3d.shape
    assert fb_meta["mode"] == "linear_ffmpeg_missing"
    assert fb_meta["applied_gain_db"] > 0.0


def test_saudit_wave8_vuln1_lufs_dynamic_interrupt_kills_and_closes(monkeypatch) -> None:
    """/saudit VULN-1 red-first: BaseException during ffmpeg communicate() must kill/wait child and close pipes."""
    sr = SR_32K
    wf = _make_clean_stereo(dur_s=1.0, sr=sr)
    events: list[str] = []

    class _FakeInterruptPopen:
        def __init__(self, *a, **kw):
            self.returncode = None

        def __enter__(self):
            events.append("enter")
            return self

        def __exit__(self, *exc):
            events.append("exit")
            return False

        def communicate(self, input=None, timeout=None):
            raise KeyboardInterrupt("simulated cancel")

        def kill(self):
            events.append("kill")

        def wait(self, timeout=None):
            events.append("wait")
            self.returncode = -9
            return -9

    monkeypatch.setattr(ag.subprocess, "Popen", _FakeInterruptPopen)
    with pytest.raises(KeyboardInterrupt):
        ag.normalize_waveform_lufs_dynamic(wf, sample_rate=sr, target_lufs=-16.0)
    assert "kill" in events and "wait" in events and "exit" in events


def test_wave3_no_require_stereo_cli_and_low_sr_lufs_fallback(tmp_path: Path, monkeypatch, capsys) -> None:
    """Wave 3 #35: --no-require-stereo CLI flag wires AudioGateThresholds(require_stereo=False) & low sr <= 2*f0 returns LUFS_SILENCE_FLOOR_DB."""
    import json as _json

    # 1. Low sample rate <= 2 * KWEIGHT_S1_F0_HZ (~3363.9 Hz) must not raise ValueError in evaluate_waveform
    for low_sr in (2000, 3363):
        t = np.arange(low_sr, dtype=np.float32) / float(low_sr)
        env = np.sin(math.pi * np.clip(t, 0.0, 1.0)) ** 0.5
        mono_low = (env * 0.25 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)[None, :]
        thr_low = ag.AudioGateThresholds(expected_sample_rate=low_sr, require_stereo=False)
        rep_low = ag.evaluate_waveform(mono_low, sample_rate=low_sr, thresholds=thr_low)
        assert rep_low.passed, f"Expected low-sr report to pass, got failures={rep_low.failures}"
        assert rep_low.integrated_lufs == ag.LUFS_SILENCE_FLOOR_DB

    # 2. main() --no-require-stereo allows mono track (passes with flag, fails without flag)
    mono_wf = _make_clean_stereo(dur_s=1.0, sr=16000)[:1, :]
    dummy_clip = tmp_path / "mono_16k.mp4"
    dummy_clip.write_bytes(b"FAKE")

    def _fake_probe(_path):
        return mono_wf, 16000, 1.0, {"audio_start_time": 0.0, "video_start_time": 0.0}

    monkeypatch.setattr(ag, "probe_media_audio", _fake_probe)
    rc_strict = ag.main([str(dummy_clip), "--expected-sr", "16000", "--json"])
    out_strict = _json.loads(capsys.readouterr().out)
    assert rc_strict == 1 and out_strict[0]["passed"] is False

    rc_flex = ag.main([str(dummy_clip), "--expected-sr", "16000", "--no-require-stereo", "--json"])
    out_flex = _json.loads(capsys.readouterr().out)
    assert rc_flex == 0 and out_flex[0]["passed"] is True





