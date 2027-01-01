#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""h3_upscale_fusion.py -- Pure fusion math, Filmic 2K argv, temporal chunk blend, ffprobe/LUFS/QC, and streaming frame fusion."""
from __future__ import annotations

from collections import deque
import contextlib
import dataclasses
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
import h3_core_io as _core_io  # noqa: E402


class UpscaleError(RuntimeError):
    pass


def _box_blur3(up_mod: Any, img, passes) -> np.ndarray:
    """Separable [1, 2, 1]/4 x [1, 2, 1]/4 edge-replicated binomial blur (bit-identical to 2D 3x3, 2.66x faster)."""
    out = up_mod.np.array(img, dtype=up_mod.np.float32, copy=True)
    tmp = up_mod.np.empty_like(out)
    c2 = up_mod.np.float32(up_mod.SEP_BLUR_CENTER_W)
    c3 = up_mod.np.float32(up_mod.SEP_BLUR_EDGE_W)
    cn = up_mod.np.float32(up_mod.SEP_BLUR_NORM)
    for _ in range(passes):
        if out.shape[0] == 1:
            tmp[...] = out
        else:
            up_mod.np.add(out[:-2], out[2:], out=tmp[1:-1])
            tmp[1:-1] += c2 * out[1:-1]
            tmp[0] = c3 * out[0] + out[1]
            tmp[-1] = out[-2] + c3 * out[-1]
            tmp *= cn
        if out.shape[1] == 1:
            out[...] = tmp
        else:
            up_mod.np.add(tmp[:, :-2], tmp[:, 2:], out=out[:, 1:-1])
            out[:, 1:-1] += c2 * tmp[:, 1:-1]
            out[:, 0] = c3 * tmp[:, 0] + tmp[:, 1]
            out[:, -1] = tmp[:, -2] + c3 * tmp[:, -1]
            out *= cn
    return out


def _luma_bt709(up_mod: Any, img) -> np.ndarray:
    return up_mod.np.float32(up_mod.LUMA_R) * img[..., 0] + up_mod.np.float32(up_mod.LUMA_G) * img[..., 1] + up_mod.np.float32(up_mod.LUMA_B) * img[..., 2]


def adaptive_detail_fuse(up_mod: Any, base_rgb, sr_rgb, *, delta_clamp, w_flat, w_edge_max, grain_sigma, seed) -> np.ndarray:
    """Skin-Safe Frequency-Separated Adaptive Detail Fusion (Lanczos LP + edge-gated clamped SR HF)."""
    if base_rgb.shape != sr_rgb.shape or base_rgb.ndim != up_mod.RGB_NDIM or base_rgb.shape[2] != up_mod.RGB_CHANNELS:
        raise UpscaleError(f"adaptive_detail_fuse requires matching [H, W, 3] RGB arrays, got {base_rgb.shape} vs {sr_rgb.shape}")
    if delta_clamp <= 0.0 or not up_mod.math.isfinite(delta_clamp):
        raise UpscaleError(f"delta_clamp must be positive finite, got {delta_clamp!r}")
    base = base_rgb.astype(up_mod.np.float32, copy=False)
    diff = sr_rgb.astype(up_mod.np.float32, copy=False) - base
    # By linearity of convolution: (sr - sr_lp) - (base - base_lp) == (sr - base) - lp(sr - base) (2x fewer blurs!)
    delta_hf = diff - up_mod._box_blur3(diff, up_mod.ADAPTIVE_LP_PASSES)
    dc_f = up_mod.np.float32(delta_clamp)
    delta_clamped = dc_f * up_mod.np.tanh(delta_hf * up_mod.np.float32(1.0 / float(delta_clamp)))
    y_base = up_mod._luma_bt709(base)
    gx = up_mod.np.empty_like(y_base)
    gx[:, 0] = 0.0
    up_mod.np.subtract(y_base[:, 1:], y_base[:, :-1], out=gx[:, 1:])
    gy = up_mod.np.empty_like(y_base)
    gy[0, :] = 0.0
    up_mod.np.subtract(y_base[1:, :], y_base[:-1, :], out=gy[1:, :])
    grad_s = up_mod._box_blur3(up_mod.np.hypot(gx, gy), up_mod.ADAPTIVE_GRAD_PASSES)
    w_edge = up_mod.np.clip((grad_s - up_mod.np.float32(up_mod.ADAPTIVE_GRAD_LO)) * up_mod.np.float32(1.0 / up_mod.ADAPTIVE_GRAD_SPAN), 0.0, 1.0)
    weight = (up_mod.np.float32(w_flat) + up_mod.np.float32(w_edge_max) * w_edge)[..., None]
    out = base + weight * delta_clamped
    if grain_sigma > 0.0:
        rng = up_mod.np.random.default_rng(int(seed))
        out = out + rng.normal(0.0, float(grain_sigma), size=(base.shape[0], base.shape[1], 1)).astype(up_mod.np.float32)
    return up_mod.np.clip(up_mod.np.rint(out), 0.0, up_mod.PIXEL_MAX).astype(up_mod.np.uint8)


def blend_with_tone_lock(up_mod: Any, base_rgb, sr_rgb, *, alpha, grain_sigma, seed) -> np.ndarray:
    """Keep SR micro-detail & optical depth while anchoring low-pass color/exposure to base_rgb."""
    if base_rgb.shape != sr_rgb.shape or base_rgb.ndim != up_mod.RGB_NDIM or base_rgb.shape[2] != up_mod.RGB_CHANNELS:
        raise UpscaleError(f"blend_with_tone_lock requires matching [H, W, 3] RGB arrays, got {base_rgb.shape} vs {sr_rgb.shape}")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not up_mod.math.isfinite(alpha) or not (0.0 <= float(alpha) <= 1.0):
        raise UpscaleError(f"alpha must be in [0.0, 1.0], got {alpha!r}")
    base = base_rgb.astype(up_mod.np.float32, copy=False)
    sr = sr_rgb.astype(up_mod.np.float32, copy=False)
    base_lp = up_mod._box_blur3(base, up_mod.TONE_LOCK_LP_PASSES)
    sr_lp = up_mod._box_blur3(sr, up_mod.TONE_LOCK_LP_PASSES)
    sr_hf = sr - sr_lp
    # Anchor 85% of low-pass tone to base and blend SR high-frequency + partial local tone at alpha
    tone_anchored_sr = base_lp + (1.0 - float(alpha)) * (sr_lp - base_lp) + sr_hf
    out = (1.0 - float(alpha)) * base + float(alpha) * tone_anchored_sr
    if grain_sigma > 0.0:
        rng = up_mod.np.random.default_rng(int(seed))
        out = out + rng.normal(0.0, float(grain_sigma), size=(base.shape[0], base.shape[1], 1)).astype(up_mod.np.float32)
    return up_mod.np.clip(up_mod.np.rint(out), 0.0, up_mod.PIXEL_MAX).astype(up_mod.np.uint8)


def _ffv1_slices(up_mod: Any, width, height) -> int:
    area = width * height
    if area >= up_mod.FFV1_AREA_LARGE:
        return up_mod.FFV1_SLICES_LARGE
    if area >= up_mod.FFV1_AREA_MED:
        return up_mod.FFV1_SLICES_MED
    return up_mod.FFV1_SLICES_SMALL


def build_filmic_2k_argv(up_mod: Any, input_path, output_path, *, width, height, has_audio, bit_depth, crf, grain_sigma, cas_strength, master_ffv1) -> list[str]:
    """Build shell-free ffmpeg argv for 0-card filmic-2k upscaling & mastering."""
    w, h = up_mod.validate_dims(width, height)
    in_p = Path(up_mod._reject_bad_path_chars(input_path, "input_path"))
    out_p = Path(up_mod._reject_bad_path_chars(output_path, "output_path"))
    if master_ffv1 and out_p.suffix.lower() != ".mkv":
        raise UpscaleError(f"--master-ffv1 requires an .mkv output path, got {out_p.name!r}")
    if bit_depth not in up_mod.VALID_BIT_DEPTHS:
        raise UpscaleError(f"bit_depth must be one of {up_mod.VALID_BIT_DEPTHS}, got {bit_depth!r}")
    if isinstance(cas_strength, bool) or not (0.0 <= float(cas_strength) <= up_mod.MAX_CAS_STRENGTH):
        raise UpscaleError(f"cas_strength must be in [0.0, {up_mod.MAX_CAS_STRENGTH}], got {cas_strength!r}")
    if isinstance(grain_sigma, bool) or not (0.0 <= float(grain_sigma) <= up_mod.MAX_GRAIN_SIGMA):
        raise UpscaleError(f"grain_sigma must be in [0.0, {up_mod.MAX_GRAIN_SIGMA}], got {grain_sigma!r}")
    eff_crf = (up_mod.DEFAULT_CRF_10BIT if bit_depth == 10 else up_mod.DEFAULT_CRF_8BIT) if crf is None else int(crf)
    if isinstance(crf, bool) or not (0 <= eff_crf <= up_mod.MAX_CRF):
        raise UpscaleError(f"crf must be in [0, {up_mod.MAX_CRF}], got {crf!r}")

    pix_fmt = "gbrp16le" if master_ffv1 else ("yuv420p10le" if bit_depth == 10 else "yuv420p")
    vf_parts = [
        f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos+accurate_rnd+full_chroma_int",
        f"crop={w}:{h}",
        "setsar=1",
        f"format={pix_fmt}",
        up_mod.DEFAULT_DEBAND_FILTER,
    ]
    if float(cas_strength) > 0.0:
        vf_parts.append(f"cas=strength={float(cas_strength):.3f}")
    vf_parts.append(up_mod.DEFAULT_FILMIC_CURVE)
    if float(grain_sigma) > 0.0:
        vf_parts.append(f"noise=c0s={float(grain_sigma):.2f}:c0f=t+u")

    argv = ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y", "-i", str(in_p), "-vf", ",".join(vf_parts)]
    if master_ffv1:
        argv.extend([
            "-c:v", "ffv1", "-level", "3", "-coder", "1", "-context", "1", "-g", "1",
            "-slices", str(up_mod._ffv1_slices(w, h)), "-slicecrc", "1",
            "-pix_fmt", "gbrp16le", "-color_range", "pc",
        ])
        if has_audio:
            argv.extend(["-map", "0:v:0", "-map", "0:a:0", "-c:a", "flac", "-compression_level", "8"])
        else:
            argv.extend(["-map", "0:v:0", "-an"])
    else:
        argv.extend([
            "-c:v", "libx264", "-preset", "medium", "-crf", str(eff_crf),
            "-pix_fmt", pix_fmt,
            *(["-profile:v", "high10"] if bit_depth == 10 else []),
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            "-movflags", "+faststart",
        ])
        if has_audio:
            argv.extend(["-map", "0:v:0", "-map", "0:a:0", "-c:a", "aac", "-b:a", up_mod.DEFAULT_AUDIO_BITRATE])
        else:
            argv.extend(["-map", "0:v:0", "-an"])
    argv.append(str(out_p))
    return argv


def plan_temporal_chunks(up_mod: Any, total_frames, num_cards, *, overlap) -> list[tuple[int, int]]:
    """Partition total_frames (1 mod 4) into <= num_cards overlapping (start%4==0, len%4==1) chunks."""
    if isinstance(total_frames, bool) or not isinstance(total_frames, int) or total_frames < 1 or (total_frames % up_mod.SEEDVR2_FRAME_MOD) != up_mod.SEEDVR2_FRAME_REM:
        raise UpscaleError(f"SeedVR2 requires frames == 1 (mod 4) (R-HLEN-8), got {total_frames!r}")
    if isinstance(num_cards, bool) or not isinstance(num_cards, int) or num_cards not in up_mod.SEEDVR2_VALID_CARDS:
        raise UpscaleError(f"cards must be one of {up_mod.SEEDVR2_VALID_CARDS}, got {num_cards!r}")
    if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 1 or (overlap % up_mod.SEEDVR2_FRAME_MOD) != up_mod.SEEDVR2_FRAME_REM or overlap >= up_mod.SEEDVR2_MIN_CHUNK_FRAMES:
        raise UpscaleError(f"overlap must be 1 (mod 4) in [1, {up_mod.SEEDVR2_MIN_CHUNK_FRAMES - 1}], got {overlap!r}")

    if num_cards == 1 or total_frames < up_mod.SEEDVR2_MIN_FRAMES_FOR_SPLIT:
        return [(0, total_frames)]

    total_blocks = (total_frames - up_mod.SEEDVR2_FRAME_REM) // up_mod.SEEDVR2_FRAME_MOD
    ov_blocks = (overlap - up_mod.SEEDVR2_FRAME_REM) // up_mod.SEEDVR2_FRAME_MOD
    min_blocks = (up_mod.SEEDVR2_MIN_CHUNK_FRAMES - up_mod.SEEDVR2_FRAME_REM) // up_mod.SEEDVR2_FRAME_MOD
    min_step = max(1, min_blocks - ov_blocks)
    max_k = (total_blocks - min_blocks) // min_step + 1
    k = min(num_cards, max(1, max_k))
    if k <= 1:
        return [(0, total_frames)]

    starts_b: list[int] = [0]
    span_b = total_blocks - ov_blocks
    for j in range(1, k):
        raw_b = round(float(j * span_b) / float(k))
        lo = starts_b[-1] + min_step
        rem_after = k - 1 - j
        hi = total_blocks - min_blocks - rem_after * min_step
        starts_b.append(max(lo, min(hi, raw_b)))

    chunks: list[tuple[int, int]] = []
    for i in range(k):
        s_f = starts_b[i] * up_mod.SEEDVR2_FRAME_MOD
        e_f = total_frames if i == k - 1 else (starts_b[i + 1] + ov_blocks) * up_mod.SEEDVR2_FRAME_MOD + up_mod.SEEDVR2_FRAME_REM
        chunks.append((s_f, e_f))
    return chunks


def blend_temporal_chunks(up_mod: Any, chunk_paths, chunks, width, height, out_raw_path) -> int:
    """Stream overlapping RGB24 chunk files into one seamless RGB24 file via raised-cosine overlap blending."""
    if not chunk_paths or len(chunk_paths) != len(chunks):
        raise UpscaleError("chunk_paths and chunks must be non-empty and equal length")
    if out_raw_path.is_symlink():
        raise UpscaleError(f"refusing symlink output path: {out_raw_path}")
    up_mod.validate_dims(width, height)
    frame_bytes = int(width) * int(height) * up_mod.RGB_CHANNELS
    for p, (s_f, e_f) in zip(chunk_paths, chunks):
        if p.is_symlink():
            raise UpscaleError(f"refusing symlink chunk path: {p}")
        expected_sz = (e_f - s_f) * frame_bytes
        if not p.is_file() or p.stat().st_size != expected_sz:
            got_sz = p.stat().st_size if p.is_file() else -1
            raise UpscaleError(f"chunk raw file truncated or wrong size {p}: got {got_sz} B, expected {expected_sz} B")

    total_frames = int(chunks[-1][1])
    written = 0
    with contextlib.ExitStack() as stack:
        files = [stack.enter_context(open(p, "rb")) for p in chunk_paths]
        out_f = stack.enter_context(open(out_raw_path, "wb"))
        for f_idx in range(total_frames):
            active: list[tuple[int, int]] = []
            for c_idx, (s_f, e_f) in enumerate(chunks):
                if s_f <= f_idx < e_f:
                    active.append((c_idx, f_idx - s_f))
            if not active:
                raise UpscaleError(f"frame {f_idx} uncovered by chunks {chunks}")
            if len(active) == 1:
                c_idx, rel = active[0]
                files[c_idx].seek(rel * frame_bytes)
                buf = files[c_idx].read(frame_bytes)
                if len(buf) != frame_bytes:
                    raise UpscaleError(f"truncated read on chunk {c_idx} frame {rel}")
                out_f.write(buf)
            else:
                (c_prev, rel_prev), (c_next, rel_next) = active[0], active[-1]
                ov_len = int(chunks[c_prev][1] - chunks[c_next][0])
                ov_off = int(f_idx - chunks[c_next][0])
                w_next = up_mod.COSINE_HALF * (up_mod.BLEND_PROGRESS_ONE - up_mod.math.cos(up_mod.math.pi * float(ov_off + 1) / float(ov_len + 1)))
                files[c_prev].seek(rel_prev * frame_bytes)
                files[c_next].seek(rel_next * frame_bytes)
                b_prev = files[c_prev].read(frame_bytes)
                b_next = files[c_next].read(frame_bytes)
                if len(b_prev) != frame_bytes or len(b_next) != frame_bytes:
                    raise UpscaleError(f"truncated overlap read at frame {f_idx}")
                a_prev = up_mod.np.frombuffer(b_prev, dtype=up_mod.np.uint8).astype(up_mod.np.float32)
                a_next = up_mod.np.frombuffer(b_next, dtype=up_mod.np.uint8).astype(up_mod.np.float32)
                blended = up_mod.np.clip(up_mod.np.rint((up_mod.BLEND_PROGRESS_ONE - w_next) * a_prev + w_next * a_next), 0.0, up_mod.PIXEL_MAX).astype(up_mod.np.uint8)
                out_f.write(blended.tobytes())
            written += 1
    return written


def probe_video_meta(up_mod: Any, clip_path) -> dict[str, Any]:
    try:
        info = _core_io.ffprobe_json(
            clip_path,
            show_entries="stream=codec_type,codec_name,width,height,r_frame_rate,nb_frames,sample_rate:format=duration",
            timeout_s=up_mod.PROBE_TIMEOUT_S,
        )
    except subprocess.CalledProcessError as exc:
        err_s = (exc.stderr or "").strip() if isinstance(exc.stderr, str) else ""
        raise UpscaleError(f"ffprobe failed on {clip_path}: {err_s}") from exc
    except (OSError, ValueError, json.JSONDecodeError, subprocess.SubprocessError) as exc:
        raise UpscaleError(f"ffprobe failed on {clip_path}: {exc}") from exc
    streams = info.get("streams") or []
    vids = [s for s in streams if s.get("codec_type") == "video"]
    if not vids:
        raise UpscaleError(f"no video stream in {clip_path}")
    v0 = vids[0]
    w, h = int(v0["width"]), int(v0["height"])
    rate_txt = str(v0.get("r_frame_rate") or "24/1")
    num, den = (int(p) for p in rate_txt.split("/", 1)) if "/" in rate_txt else (int(float(rate_txt)), 1)
    fps = float(num) / float(max(den, 1))
    nb_raw = str(v0.get("nb_frames") or "")
    if nb_raw.isdigit():
        frames = int(nb_raw)
    else:
        dur = float((info.get("format") or {}).get("duration") or 0.0)
        frames = max(1, round(dur * fps))
    auds = [s for s in streams if s.get("codec_type") == "audio"]
    has_audio = bool(auds)
    sr_raw = str(auds[0].get("sample_rate") or "") if auds else ""
    audio_sample_rate = int(sr_raw) if sr_raw.isdigit() else None
    audio_codec = (str(auds[0].get("codec_name") or "").strip().lower() or None) if auds else None
    return {"width": w, "height": h, "frames": frames, "fps": fps, "has_audio": has_audio, "audio_sample_rate": audio_sample_rate, "audio_codec": audio_codec}


def _md5_file(up_mod: Any, path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(up_mod.MD5_CHUNK_BYTES), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_qc_gates(up_mod: Any, out_path, *, expect_audio, expected_sample_rate) -> tuple[dict[str, Any], dict[str, Any] | None]:
    import h3_audio_gate as ag
    import h3_frame_gate as fg

    f_rep, f_arr = fg.evaluate_media_file(out_path)
    del f_arr
    fg_dict = dataclasses.asdict(f_rep)
    ag_dict: dict[str, Any] | None = None
    if expect_audio:
        a_thr = ag.DEFAULT_AUDIO_THRESHOLDS
        if expected_sample_rate is not None and expected_sample_rate > 0:
            a_thr = dataclasses.replace(a_thr, expected_sample_rate=int(expected_sample_rate))
        a_rep, a_wf = ag.evaluate_media_file(out_path, thresholds=a_thr)
        del a_wf
        ag_dict = dataclasses.asdict(a_rep)
    return fg_dict, ag_dict


def build_lufs_audio_filter(up_mod: Any, audio_source, *, target_lufs, eff_sr, frames, fps) -> str:
    """Return ffmpeg -af chain for target_lufs, guarding <0.400s clips from loudnorm blowup."""
    clip_dur_s = (
        float(frames) / float(fps)
        if (frames > 0 and up_mod.math.isfinite(float(fps)) and float(fps) > 0.0)
        else 0.0
    )
    if clip_dur_s >= up_mod.LUFS_SHORT_CLIP_S:
        return (
            f"loudnorm=I={float(target_lufs):.2f}:TP={up_mod.LOUDNORM_TRUE_PEAK_DB}:LRA={up_mod.LOUDNORM_LRA},"
            f"aresample={int(eff_sr)}"
        )
    gain_db = 0.0
    try:
        import h3_audio_gate as ag

        wf, src_sr, _vdur, _meta = ag.probe_media_audio(audio_source)
        _norm, norm_meta = ag.normalize_waveform_lufs(
            wf,
            sample_rate=int(src_sr),
            target_lufs=float(target_lufs),
            peak_ceiling_db=up_mod.LOUDNORM_TRUE_PEAK_DB,
        )
        raw_gain = float(norm_meta.get("applied_gain_db", 0.0))
        if up_mod.math.isfinite(raw_gain):
            gain_db = raw_gain
    except Exception:
        gain_db = 0.0
    return f"volume={gain_db:.2f}dB,aresample={int(eff_sr)}"


def fuse_video_files(up_mod: Any, base_video, sr_raw_rgb24, out_path, *, width, height, fps, frames, audio_source, fusion, bit_depth, crf, grain_sigma, master_ffv1, cancel_event, normalize_lufs, audio_sample_rate, fuse_workers) -> int:
    """Stream-fuse Lanczos-scaled base video + raw RGB24 SR output in bounded frame RAM, preserving audio."""
    if fusion not in up_mod.FUSION_MODES:
        raise UpscaleError(f"invalid fusion mode {fusion!r}; expected {sorted(up_mod.FUSION_MODES)}")
    if isinstance(fuse_workers, bool) or not isinstance(fuse_workers, int) or fuse_workers < 1 or fuse_workers > up_mod.FUSE_MAX_WORKERS:
        raise UpscaleError(f"fuse_workers must be int in [1, {up_mod.FUSE_MAX_WORKERS}], got {fuse_workers!r}")
    if (
        isinstance(normalize_lufs, bool)
        or not up_mod.math.isfinite(float(normalize_lufs))
        or (
            float(normalize_lufs) != 0.0
            and not (up_mod.MIN_NORMALIZE_LUFS <= float(normalize_lufs) <= up_mod.LOUDNORM_MAX_LUFS)
        )
    ):
        raise UpscaleError(
            f"normalize_lufs must be 0.0 (off) or finite in [{up_mod.MIN_NORMALIZE_LUFS}, {up_mod.LOUDNORM_MAX_LUFS}], got {normalize_lufs!r}"
        )
    eff_lufs = float(normalize_lufs)
    eff_sr = up_mod.DEFAULT_LOUDNORM_SAMPLE_RATE
    if audio_sample_rate is not None:
        if (
            isinstance(audio_sample_rate, bool)
            or not isinstance(audio_sample_rate, int)
            or not (up_mod.MIN_AUDIO_SAMPLE_RATE <= audio_sample_rate <= up_mod.MAX_AUDIO_SAMPLE_RATE)
        ):
            raise UpscaleError(f"invalid audio_sample_rate: {audio_sample_rate!r}")
        eff_sr = int(audio_sample_rate)
    af_loudnorm = (
        [
            "-af",
            up_mod.build_lufs_audio_filter(
                audio_source,
                target_lufs=eff_lufs,
                eff_sr=eff_sr,
                frames=frames,
                fps=fps,
            ),
            "-ar",
            str(eff_sr),
        ]
        if (audio_source is not None and eff_lufs < 0.0)
        else []
    )
    up_mod.validate_dims(width, height)
    frame_bytes = width * height * up_mod.RGB_CHANNELS
    eff_crf = (up_mod.DEFAULT_CRF_10BIT if bit_depth == 10 else up_mod.DEFAULT_CRF_8BIT) if crf is None else int(crf)
    pix_fmt = "gbrp16le" if master_ffv1 else ("yuv420p10le" if bit_depth == 10 else "yuv420p")

    dec_cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-i", str(base_video),
        "-vf", f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos+accurate_rnd+full_chroma_int,crop={width}:{height},setsar=1",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    enc_cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "-",
    ]
    if audio_source is not None:
        enc_cmd.extend(["-i", str(audio_source)])
    if master_ffv1:
        enc_cmd.extend([
            "-c:v", "ffv1", "-level", "3", "-coder", "1", "-context", "1", "-g", "1",
            "-slices", str(up_mod._ffv1_slices(width, height)), "-slicecrc", "1",
            "-pix_fmt", "gbrp16le", "-color_range", "pc",
        ])
        if audio_source is not None:
            enc_cmd.extend(["-map", "0:v:0", "-map", "1:a:0", *af_loudnorm, "-c:a", "flac", "-compression_level", "8"])
        else:
            enc_cmd.extend(["-map", "0:v:0", "-an"])
    else:
        enc_cmd.extend([
            "-c:v", "libx264", "-preset", "medium", "-crf", str(eff_crf), "-pix_fmt", pix_fmt,
            *(["-profile:v", "high10"] if bit_depth == 10 else []),
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            "-movflags", "+faststart",
        ])
        if audio_source is not None:
            enc_cmd.extend(["-map", "0:v:0", "-map", "1:a:0", *af_loudnorm, "-c:a", "aac", "-b:a", up_mod.DEFAULT_AUDIO_BITRATE])
        else:
            enc_cmd.extend(["-map", "0:v:0", "-an"])
    enc_cmd.append(str(out_path))

    dec_err_f = up_mod.tempfile.SpooledTemporaryFile(max_size=up_mod.STDERR_SPOOL_BYTES)
    enc_err_f = up_mod.tempfile.SpooledTemporaryFile(max_size=up_mod.STDERR_SPOOL_BYTES)
    need_base = not (fusion == "raw" and grain_sigma <= 0.0)

    def _fuse_one_frame(sr_b: bytes, base_b: bytes, f_idx: int) -> bytes:
        sr_arr = up_mod.np.frombuffer(sr_b, dtype=up_mod.np.uint8).reshape(height, width, up_mod.RGB_CHANNELS)
        base_arr = up_mod.np.frombuffer(base_b, dtype=up_mod.np.uint8).reshape(height, width, up_mod.RGB_CHANNELS)
        if fusion == "adaptive":
            out_arr = up_mod.adaptive_detail_fuse(base_arr, sr_arr, grain_sigma=grain_sigma, seed=f_idx + 1)
        elif fusion == "tone-lock":
            out_arr = up_mod.blend_with_tone_lock(base_arr, sr_arr, grain_sigma=grain_sigma, seed=f_idx + 1)
        else:
            out_arr = up_mod.blend_with_tone_lock(sr_arr, sr_arr, alpha=1.0, grain_sigma=grain_sigma, seed=f_idx + 1)
        return up_mod.np.ascontiguousarray(out_arr).tobytes()

    use_par_fuse = bool(need_base and fuse_workers > 1 and frames >= up_mod.FUSE_MIN_PAR_FRAMES)
    p_dec: up_mod.subprocess.Popen[bytes] | None = None
    p_enc: up_mod.subprocess.Popen[bytes] | None = None
    pool: up_mod.ThreadPoolExecutor | None = None
    written = 0
    try:
        p_dec = up_mod.subprocess.Popen(dec_cmd, stdout=up_mod.subprocess.PIPE, stderr=dec_err_f) if need_base else None
        p_enc = up_mod.subprocess.Popen(enc_cmd, stdin=up_mod.subprocess.PIPE, stdout=up_mod.subprocess.DEVNULL, stderr=enc_err_f)
        if use_par_fuse:
            pool = up_mod.ThreadPoolExecutor(max_workers=int(fuse_workers), thread_name_prefix="h3-fuse")
        assert p_enc.stdin is not None
        broken_pipe = False
        try:
            with open(sr_raw_rgb24, "rb") as f_sr:
                if pool is None:
                    for idx in range(frames):
                        if cancel_event is not None and cancel_event.is_set():
                            raise UpscaleError("fusion cancelled")
                        sr_buf = f_sr.read(frame_bytes)
                        if len(sr_buf) < frame_bytes:
                            break
                        if not need_base:
                            p_enc.stdin.write(sr_buf)
                            written += 1
                            continue
                        assert p_dec is not None and p_dec.stdout is not None
                        base_buf = p_dec.stdout.read(frame_bytes)
                        if len(base_buf) < frame_bytes:
                            break
                        p_enc.stdin.write(_fuse_one_frame(sr_buf, base_buf, idx))
                        written += 1
                else:
                    assert p_dec is not None and p_dec.stdout is not None
                    inflight: deque[Any] = deque()
                    for idx in range(frames):
                        if cancel_event is not None and cancel_event.is_set():
                            raise UpscaleError("fusion cancelled")
                        sr_buf = f_sr.read(frame_bytes)
                        if len(sr_buf) < frame_bytes:
                            break
                        base_buf = p_dec.stdout.read(frame_bytes)
                        if len(base_buf) < frame_bytes:
                            break
                        inflight.append(pool.submit(_fuse_one_frame, sr_buf, base_buf, idx))
                        while len(inflight) >= up_mod.FUSE_PREFETCH_FRAMES:
                            if cancel_event is not None and cancel_event.is_set():
                                raise UpscaleError("fusion cancelled")
                            p_enc.stdin.write(inflight.popleft().result())
                            written += 1
                    while inflight:
                        if cancel_event is not None and cancel_event.is_set():
                            raise UpscaleError("fusion cancelled")
                        p_enc.stdin.write(inflight.popleft().result())
                        written += 1
        except BrokenPipeError:
            broken_pipe = True
        try:
            p_enc.stdin.close()
        except OSError:
            pass
        p_enc.stdin = None
        if broken_pipe and p_dec is not None:
            if p_dec.stdout is not None:
                try:
                    p_dec.stdout.close()
                except OSError:
                    pass
                p_dec.stdout = None
            if p_dec.poll() is None:
                p_dec.terminate()
                try:
                    p_dec.wait(timeout=up_mod.SUBPROCESS_WAIT_KILL_S)
                except up_mod.subprocess.TimeoutExpired:
                    p_dec.kill()
                    p_dec.wait()
        rc_enc = p_enc.wait(timeout=up_mod.ENCODE_TIMEOUT_S)
        rc_dec = p_dec.wait(timeout=up_mod.PROBE_TIMEOUT_S) if (p_dec is not None and not broken_pipe) else 0
        enc_err_f.seek(0)
        dec_err_f.seek(0)
        enc_err = enc_err_f.read().decode(errors="replace")
        dec_err = dec_err_f.read().decode(errors="replace")
        if broken_pipe or rc_enc != 0 or rc_dec != 0 or written == 0:
            raise UpscaleError(
                f"streaming fusion failed (broken_pipe={broken_pipe}, written={written}, enc_rc={rc_enc}, dec_rc={rc_dec}): "
                f"{(enc_err or dec_err)[-up_mod.STDERR_TAIL_CHARS:]}"
            )
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        for proc in (p_enc, p_dec):
            if proc is None:
                continue
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
                proc.stdout = None
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=up_mod.SUBPROCESS_WAIT_KILL_S)
                except up_mod.subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=up_mod.SUBPROCESS_WAIT_KILL_S)
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
                proc.stdin = None
        for spf in (enc_err_f, dec_err_f):
            try:
                spf.close()
            except OSError:
                pass
    return written
