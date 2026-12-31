# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Red-first unit tests for permanent per-frame quality gate & auto-retry (MinimaxH3/tools/h3_frame_gate.py)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from PIL import Image

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tt_minimax_h3"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import h3_frame_gate as fg


def _make_clean_frames(n_frames: int = 12, height: int = 128, width: int = 160, seed: int = 7) -> np.ndarray:
    """Create realistic smooth natural-textured RGB frames [T, H, W, 3] in uint8 with gentle camera drift."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    # Multi-frequency smooth organic texture (not periodic at 8 or 16 px)
    base = (
        115.0
        + 35.0 * np.sin(xx / 19.3 + 0.4) * np.cos(yy / 23.7)
        + 18.0 * np.sin((xx + yy) / 11.7)
        + 10.0 * np.cos((xx - 0.7 * yy) / 5.3)
    )
    grain = rng.normal(0.0, 3.0, size=(height, width)).astype(np.float32)
    frames = np.empty((n_frames, height, width, 3), dtype=np.uint8)
    for t in range(n_frames):
        # Smooth 1-px drift per frame
        shifted = np.roll(base + grain, shift=t, axis=1)
        r = np.clip(shifted + 6.0, 0, 255)
        g = np.clip(shifted, 0, 255)
        b = np.clip(shifted - 6.0, 0, 255)
        frames[t] = np.stack([r, g, b], axis=-1).astype(np.uint8)
    return frames


def test_clean_clip_passes_every_per_frame_check():
    frames = _make_clean_frames()
    rep = fg.evaluate_frames(frames)
    assert rep.passed, f"Expected clean synthetic clip to pass, got failures: {rep.failures}"
    assert rep.num_frames == 12
    assert len(rep.worst_frames) == 5
    assert rep.max_p16 < fg.DEFAULT_THRESHOLDS.max_p16
    assert rep.max_p8 < fg.DEFAULT_THRESHOLDS.max_p8


def test_single_bad_frame_16px_and_8px_dots_never_hidden_by_averaging():
    """Even ONE defective frame in a clean clip must fail the gate (never averaged away)."""
    # 16 px dot grid on frame 7 only
    f16 = _make_clean_frames()
    yy, xx = np.mgrid[0 : f16.shape[1], 0 : f16.shape[2]]
    dot16 = ((yy % 16 == 0) & (xx % 16 == 0)).astype(np.float32) * 85.0
    for c in range(3):
        f16[7, :, :, c] = np.clip(f16[7, :, :, c].astype(np.float32) - dot16, 0, 255).astype(np.uint8)
    # Add faint 16-px horizontal/vertical grid line on frame 7 (matches VAE 16x16 patch dot artifact)
    grid16 = ((yy % 16 == 0).astype(np.float32) + (xx % 16 == 0).astype(np.float32)) * 22.0
    for c in range(3):
        f16[7, :, :, c] = np.clip(f16[7, :, :, c].astype(np.float32) - grid16, 0, 255).astype(np.uint8)
    rep16 = fg.evaluate_frames(f16)
    assert not rep16.passed
    assert any("p16" in msg for msg in rep16.failures)
    assert rep16.worst_p16_frame == 7
    assert 7 in rep16.worst_frames

    # 8 px dot grid on frame 4 only
    f8 = _make_clean_frames()
    grid8 = ((yy % 8 == 0).astype(np.float32) + (xx % 8 == 0).astype(np.float32)) * 20.0
    for c in range(3):
        f8[4, :, :, c] = np.clip(f8[4, :, :, c].astype(np.float32) - grid8, 0, 255).astype(np.uint8)
    rep8 = fg.evaluate_frames(f8)
    assert not rep8.passed
    assert any("p8" in msg for msg in rep8.failures)
    assert rep8.worst_p8_frame == 4


def test_detail_loss_flicker_jump_and_anatomy_rope_hook_fail_cleanly():
    # 1. Detail loss after frame 0 (even ONE single blurred frame t=6 must fail; never averaged!)
    f_blur = _make_clean_frames()
    arr = f_blur[6].astype(np.float32)
    for _ in range(30):
        arr = (
            arr
            + np.roll(arr, 1, 0)
            + np.roll(arr, -1, 0)
            + np.roll(arr, 1, 1)
            + np.roll(arr, -1, 1)
        ) / 5.0
    f_blur[6] = np.clip(arr, 0, 255).astype(np.uint8)
    rep_blur = fg.evaluate_frames(f_blur)
    assert not rep_blur.passed
    assert any("detail" in msg for msg in rep_blur.failures)
    assert rep_blur.worst_detail_frame == 6

    # 2. Flicker (single-frame brightness strobe on frame 6)
    f_flk = _make_clean_frames()
    f_flk[6] = np.clip(f_flk[6].astype(np.float32) + 55.0, 0, 255).astype(np.uint8)
    rep_flk = fg.evaluate_frames(f_flk)
    assert not rep_flk.passed
    assert any("flicker" in msg for msg in rep_flk.failures)

    # 3. Sudden jump (abrupt scene cut starting at frame 6)
    f_jmp = _make_clean_frames()
    f_jmp[6:] = 255 - f_jmp[6:]
    rep_jmp = fg.evaluate_frames(f_jmp)
    assert not rep_jmp.passed
    assert any("jump" in msg for msg in rep_jmp.failures)

    # 4. Anatomy / rope defect hook (broken face, hands, or rope)
    f_ok = _make_clean_frames()

    def _broken_rope_check(frames_rgb: np.ndarray, worst_indices: list[int]) -> list[str]:
        assert len(worst_indices) == 5
        return ["broken_rope: twisted cord splits into disconnected floating strands on frame 6"]

    rep_rope = fg.evaluate_frames(f_ok, visual_defect_fn=_broken_rope_check)
    assert not rep_rope.passed
    assert any("broken_rope" in msg for msg in rep_rope.failures)


def test_export_worst_5_frames_preserves_native_1_to_1_resolution(tmp_path: Path):
    frames = _make_clean_frames(n_frames=10, height=112, width=144)
    rep = fg.evaluate_frames(frames)
    saved = fg.export_worst_frames(frames, rep, tmp_path, prefix="sample")
    assert len(saved) == 5
    for p in saved:
        assert p.is_file()
        with Image.open(p) as im:
            assert im.size == (144, 112)


def test_auto_retry_up_to_3_new_seeds_and_never_marks_failed_as_good(tmp_path: Path):
    clean = _make_clean_frames()
    bad = _make_clean_frames()
    yy, xx = np.mgrid[0 : bad.shape[1], 0 : bad.shape[2]]
    grid16 = ((yy % 16 == 0).astype(np.float32) + (xx % 16 == 0).astype(np.float32)) * 25.0
    for c in range(3):
        bad[5, :, :, c] = np.clip(bad[5, :, :, c].astype(np.float32) - grid16, 0, 255).astype(np.uint8)

    # Case A: fails first 2 seeds, passes on retry #2 (3rd attempt total)
    seen_seeds: list[int] = []

    def render_pass_on_3rd(seed: int) -> tuple[str, np.ndarray]:
        seen_seeds.append(seed)
        arr = clean if len(seen_seeds) == 3 else bad
        return str(tmp_path / f"clip_s{seed}.mp4"), arr

    res_ok = fg.render_with_gate_retry(render_pass_on_3rd, initial_seed=7919, max_retries=3)
    assert res_ok.passed is True
    assert len(res_ok.attempts) == 3
    assert len(set(seen_seeds)) == 3
    assert res_ok.chosen_seed == seen_seeds[2]

    # Case B: fails all 4 attempts (initial + 3 retries) -> MUST return passed=False!
    seen_fail: list[int] = []

    def render_always_bad(seed: int) -> tuple[str, np.ndarray]:
        seen_fail.append(seed)
        return str(tmp_path / f"fail_s{seed}.mp4"), bad

    res_fail = fg.render_with_gate_retry(render_always_bad, initial_seed=7919, max_retries=3)
    assert res_fail.passed is False
    assert len(res_fail.attempts) == 4
    assert len(set(seen_fail)) == 4
    assert res_fail.chosen_path is None
    assert res_fail.failure_summary


def test_floor12_frame_gate_directory_batch_scan_and_json(tmp_path: Path, capsys) -> None:
    """Floor 12 Item 27 red-first: directory batch-scan emits deterministic JSON and non-zero exit on any bad image."""
    import json

    scan_dir = tmp_path / "batch_frames"
    scan_dir.mkdir()
    clean = _make_clean_frames(n_frames=1)[0]
    Image.fromarray(clean).save(scan_dir / "a_clean.png")
    Image.fromarray(clean).save(scan_dir / "b_clean.png")

    rc_ok = fg.main([str(scan_dir), "--json"])
    assert rc_ok == 0
    recs = json.loads(capsys.readouterr().out)
    assert [r["file"] for r in recs] == ["a_clean.png", "b_clean.png"]
    assert all(r["passed"] is True for r in recs)

    bad = clean.copy()
    yy, xx = np.mgrid[0 : bad.shape[0], 0 : bad.shape[1]]
    grid16 = ((yy % 16 == 0).astype(np.float32) + (xx % 16 == 0).astype(np.float32)) * 28.0
    for c in range(3):
        bad[:, :, c] = np.clip(bad[:, :, c].astype(np.float32) - grid16, 0, 255).astype(np.uint8)
    Image.fromarray(bad).save(scan_dir / "c_bad.png")

    rc_bad = fg.main([str(scan_dir), "--json"])
    assert rc_bad == 1
    recs_bad = json.loads(capsys.readouterr().out)
    assert [r["file"] for r in recs_bad] == ["a_clean.png", "b_clean.png", "c_bad.png"]
    assert recs_bad[2]["passed"] is False


def test_floor14_frame_gate_rejects_nan_and_sustained_flat_collapse() -> None:
    """Floor 14 #12/#25: reject NaN/Inf frames, allow <=2f flash bursts, fail >=3f flat collapse, and export empty ComfyUI mappings."""
    assert fg.NODE_CLASS_MAPPINGS == {} and fg.NODE_DISPLAY_NAME_MAPPINGS == {}

    # 1. NaN/Inf float32 frame fails cleanly
    nan_frames = _make_clean_frames(n_frames=4).astype(np.float32) / 255.0
    nan_frames[2, 10, 10, 0] = np.nan
    rep_nan = fg.evaluate_frames(nan_frames)
    assert rep_nan.passed is False
    assert any("non_finite_frames" in f for f in rep_nan.failures)

    # 2. Sustained >=3 consecutive black/flat post-frames must fail with flat_frame_collapse
    flat_frames = _make_clean_frames(n_frames=10)
    flat_frames[3:7] = 0
    rep_flat = fg.evaluate_frames(flat_frames)
    assert rep_flat.passed is False
    assert any("flat_frame_collapse" in f for f in rep_flat.failures)
    assert rep_flat.min_detail_3f < rep_flat.min_detail_ratio + 1.0

    # 3. Single 1-frame flash burst in a 10-frame clip stays excluded from detail_loss (not flat_frame_collapse)
    flash_frames = _make_clean_frames(n_frames=10)
    flash_frames[5] = 250
    rep_flash = fg.evaluate_frames(flash_frames)
    assert not any("flat_frame_collapse" in f for f in rep_flash.failures)


def test_floor15_frame_gate_1080p_fft_chroma_flicker_nan_export_and_batch_resilience(tmp_path: Path, capsys) -> None:
    """Floor 15 #25a/#31: non-/16 1080p grid detection, Cb/Cr chroma flicker & jump, NaN export guard, and resilient batch CLI."""
    import json

    # 1. Non-/16 height (1080 = 67*16 + 8) MUST still catch exact 16px dot grid via cropped 1D FFT bins
    h1080, w256 = 264, 256  # 264 = 16*16 + 8 (not divisible by 16!)
    frames_non16 = np.full((3, h1080, w256, 3), 128, dtype=np.uint8)
    frames_non16[1, ::16, ::16, :] = 10
    rep_n16 = fg.evaluate_frames(frames_non16)
    assert rep_n16.passed is False and rep_n16.max_p16 > fg.DEFAULT_MAX_P16_POWER

    # 2. Pure chroma (Cb/Cr) alternating tint strobe at constant luma MUST fail chroma_flicker / chroma_jump
    chroma_bad = _make_clean_frames(n_frames=10, height=128, width=128)
    for fi in range(10):
        if fi % 2 == 0:
            chroma_bad[fi, :, :, 0] = np.clip(chroma_bad[fi, :, :, 0].astype(np.int32) + 55, 0, 255).astype(np.uint8)
            chroma_bad[fi, :, :, 2] = np.clip(chroma_bad[fi, :, :, 2].astype(np.int32) - 55, 0, 255).astype(np.uint8)
        else:
            chroma_bad[fi, :, :, 0] = np.clip(chroma_bad[fi, :, :, 0].astype(np.int32) - 55, 0, 255).astype(np.uint8)
            chroma_bad[fi, :, :, 2] = np.clip(chroma_bad[fi, :, :, 2].astype(np.int32) + 55, 0, 255).astype(np.uint8)
    rep_ch = fg.evaluate_frames(chroma_bad)
    assert rep_ch.passed is False
    assert rep_ch.max_chroma_jump > fg.DEFAULT_MAX_CHROMA_JUMP
    assert any("chroma" in f for f in rep_ch.failures)

    # 3. export_worst_frames handles NaN/Inf float frames without raising
    f_nan = _make_clean_frames(n_frames=3).astype(np.float32) / 255.0
    f_nan[1, 0, 0, 0] = np.nan
    rep_nan = fg.evaluate_frames(f_nan)
    exported = fg.export_worst_frames(f_nan, rep_nan, tmp_path / "worst")
    assert exported and all(p.is_file() for p in exported)

    # 4. main() continues scanning remaining files after a corrupt MP4
    bad_mp4 = tmp_path / "01_corrupt.mp4"
    bad_mp4.write_bytes(b"NOT_AN_MP4")
    rc = fg.main([str(bad_mp4), "--json"])
    assert rc == 1
    recs = json.loads(capsys.readouterr().out)
    assert len(recs) == 1 and recs[0]["passed"] is False and recs[0]["failures"]





def test_floor16_single_frame_collapse_flat_anchor_and_float_scale(tmp_path: Path) -> None:
    """Floor 16 #22-#23: single-frame blank collapse detection, flat Frame-0 anchor fallback, float outlier scaling, worst-frame ranking."""
    import math
    # 1. Solid blank single image MUST fail single-frame collapse gate
    solid_img = np.full((1, 128, 128, 3), 128, dtype=np.uint8)
    rep_solid = fg.evaluate_frames(solid_img)
    assert rep_solid.passed is False
    assert any("flat" in f or "blank" in f or "collapse" in f for f in rep_solid.failures)

    # 2. Multi-frame clip with black Frame 0 + textured Frames 1..30 must NOT divide-by-zero / miss detail collapse
    rng = np.random.default_rng(7)
    tex = rng.integers(40, 215, size=(12, 128, 128, 3), dtype=np.uint8)
    tex[0] = 0
    rep_f0 = fg.evaluate_frames(tex)
    assert math.isfinite(rep_f0.min_detail_3f) and rep_f0.min_detail_3f > 0.0

    # 3. Float [0, 1] frames with one >1.0 HDR overshoot pixel still scale as [0..1] -> [0..255] in export_worst_frames
    from PIL import Image
    f_arr = np.full((2, 64, 64, 3), 0.5, dtype=np.float32)
    f_arr[0, 0, 0, 0] = 1.4
    rep_fl = fg.evaluate_frames(f_arr)
    out_fl = fg.export_worst_frames(f_arr, rep_fl, tmp_path / "worst_float", prefix="hdr")
    assert out_fl
    with Image.open(out_fl[0]) as im_fl:
        arr_saved = np.asarray(im_fl, dtype=np.uint8)
    assert int(arr_saved[32, 32, 0]) in (127, 128)

    # 4. export_worst_frames rejects traversal characters in prefix
    import pytest
    with pytest.raises(ValueError, match="Unsafe export prefix"):
        fg.export_worst_frames(tex, rep_f0, tmp_path / "worst_out", prefix="../bad/name")


def test_floor17_frame_gate_small_uint16_nan_3d_and_hidden_dirs(tmp_path: Path) -> None:
    """Floor 17 #24: H/W<3 guard, uint16 scaling, NaN worst_frames, 3D export unsqueeze, hidden subdir exclusion."""
    import pytest
    from PIL import Image

    with pytest.raises(ValueError, match="minimum 3x3"):
        fg.evaluate_frames(np.zeros((1, 2, 2, 3), dtype=np.uint8))

    u16 = np.full((2, 64, 64, 3), 32768, dtype=np.uint16)
    rep_u16 = fg.evaluate_frames(u16)
    assert rep_u16.num_frames == 2

    nan_fr = np.full((3, 64, 64, 3), 0.5, dtype=np.float32)
    nan_fr[2, 5, 5, 0] = float("nan")
    rep_nan = fg.evaluate_frames(nan_fr)
    assert rep_nan.passed is False and 2 in rep_nan.worst_frames

    single_3d = np.full((64, 64, 3), 120, dtype=np.uint8)
    rep_3d = fg.evaluate_frames(single_3d)
    exported = fg.export_worst_frames(single_3d, rep_3d, tmp_path / "exp3d", prefix="ok3d")
    assert len(exported) == 1
    with Image.open(exported[0]) as im_3d:
        assert im_3d.size == (64, 64)

    vis = tmp_path / "ok.png"
    hid_d = tmp_path / ".secret"
    hid_d.mkdir()
    hid = hid_d / "hidden.png"
    Image.new("RGB", (16, 16), (10, 20, 30)).save(vis)
    Image.new("RGB", (16, 16), (10, 20, 30)).save(hid)
    found = fg.expand_media_paths([tmp_path])
    assert vis in found and hid not in found


def test_floor19_frame_gate_scratch_buffers_and_ffmpeg_flags() -> None:
    """Floor 19 #37: pre-allocated float32 scratch buffers preserve exact metrics; ffmpeg fallback maps 0:v:0 + -noautorotate."""
    rng = np.random.default_rng(19)
    fr = rng.integers(0, 255, size=(5, 48, 64, 3), dtype=np.uint8)
    rep = fg.evaluate_frames(fr)
    assert rep.num_frames == 5 and len(rep.per_frame) == 5
    # Verify exact BT.601 luma mean & frame-to-frame MAD on frame 0 -> 1 against independent reference
    f0 = fr[0].astype(np.float32)
    f1 = fr[1].astype(np.float32)
    l0 = fg.LUMA_R * f0[..., 0] + fg.LUMA_G * f0[..., 1] + fg.LUMA_B * f0[..., 2]
    l1 = fg.LUMA_R * f1[..., 0] + fg.LUMA_G * f1[..., 1] + fg.LUMA_B * f1[..., 2]
    assert abs(rep.per_frame[0].luma_mean - float(l0.mean())) < 1e-4
    assert abs(rep.per_frame[1].jump_mad - float(np.abs(l1 - l0).mean())) < 1e-4

    src = Path(fg.__file__).read_text(encoding="utf-8")
    assert '"-noautorotate"' in src and '"-map", "0:v:0"' in src


def test_wave4_f20_frame_gate_resolve_ffmpeg_fallback_and_skip_percentile_after_255(
    tmp_path: Path, monkeypatch
) -> None:
    """Wave 4 (#61): ffmpeg fallback resolves path; evaluate_frames skips np.percentile once p99_max > UNIT_FLOAT_MAX while checking isfinite."""
    import builtins
    import json

    # 1. Float32 [0..255] clip calls np.percentile only until p99_max > UNIT_FLOAT_MAX (1 call, not N!), yet still catches NaN on final frame
    rng = np.random.default_rng(61)
    fr = rng.uniform(20.0, 230.0, size=(8, 32, 32, 3)).astype(np.float32)
    orig_pctl = fg.np.percentile
    pctl_calls = [0]

    def _spy_pctl(*a, **kw):
        pctl_calls[0] += 1
        return orig_pctl(*a, **kw)

    monkeypatch.setattr(fg.np, "percentile", _spy_pctl)
    rep_ok = fg.evaluate_frames(fr)
    assert rep_ok.num_frames == 8 and pctl_calls[0] == 1, f"#61: expected 1 percentile call, got {pctl_calls[0]}"

    fr_nan = fr.copy()
    fr_nan[-1, 5, 5, 1] = np.nan
    pctl_calls[0] = 0
    rep_nan = fg.evaluate_frames(fr_nan)
    assert rep_nan.passed is False and any("non_finite" in f for f in rep_nan.failures)
    assert pctl_calls[0] == 1
    monkeypatch.setattr(fg.np, "percentile", orig_pctl)

    # 2. load_media_frames_rgb ffmpeg fallback resolves Path(path).resolve() before passing to ffprobe/ffmpeg
    monkeypatch.chdir(tmp_path)
    dash_mp4 = tmp_path / "-clip.mp4"
    dash_mp4.write_bytes(b"fake")
    orig_import = builtins.__import__

    def _no_av(name, *a, **kw):
        if name == "av":
            raise ImportError("no av")
        return orig_import(name, *a, **kw)

    seen_cmds: list[list[str]] = []

    def _fake_check_output(cmd, **kw):
        seen_cmds.append(list(cmd))
        if cmd[0] == "ffprobe":
            return json.dumps({"streams": [{"width": 4, "height": 4}]})
        return b"\x80" * (4 * 4 * 3)

    monkeypatch.setattr(builtins, "__import__", _no_av)
    monkeypatch.setattr(fg.subprocess, "check_output", _fake_check_output)
    arr = fg.load_media_frames_rgb("-clip.mp4")
    assert arr.shape == (1, 4, 4, 3)
    assert len(seen_cmds) == 2
    assert seen_cmds[0][-1] == str(dash_mp4.resolve())
    assert seen_cmds[1][seen_cmds[1].index("-i") + 1] == str(dash_mp4.resolve())



