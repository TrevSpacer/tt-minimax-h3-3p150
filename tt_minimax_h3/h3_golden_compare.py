#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Permanent golden regression harness for MiniMax H3 Video + Image.

Compares current candidate renders (Fast-48s 141f, 243f Long Cinema, ref2va, MiniMax-H3-Image)
against archived long-generation pristine goldens (`final_16_full` / `pristine_bf16` / `243f`) using
every-frame `h3_frame_gate.py` metrics + pixel-exact 3x nearest-neighbor visual comparison strips.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import datetime
import glob
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Sequence
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image, ImageDraw

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import h3_frame_gate as fg  # noqa: E402

DEFAULT_MAX_P16_REGRESSION = 0.25
DEFAULT_MAX_P8_REGRESSION = 0.25
DEFAULT_MAX_FLICKER_REGRESSION = 5.0
DEFAULT_MAX_DARK_DOT_REGRESSION = 0.25
DEFAULT_MIN_DETAIL_RATIO = 0.90
DEFAULT_CROP_PX = 192
DEFAULT_ZOOM_FACTOR = 3
STRIP_HEADER_PX = 26
STRIP_LABEL_PAD_X = 8
STRIP_LABEL_PAD_Y = 5
STRIP_BG_RGB = (16, 16, 16)
STRIP_FG_RGB = (240, 240, 240)
ROUND_DIGITS = 3
DARK_DOT_ROUND_DIGITS = 5
MEDIA_EXTENSIONS = frozenset({".mp4", ".png", ".jpg", ".jpeg", ".webp"})
DEFAULT_COMFY_URL = "http://127.0.0.1:8188"
DEFAULT_COMFY_OUTPUT_DIR = "./output"
DEFAULT_THERMAL_COOL_C = 68.0
DEFAULT_THERMAL_HYST_C = 4.0
DEFAULT_THERMAL_POLL_S = 2.0
DEFAULT_THERMAL_MAX_POLLS = 90
DEFAULT_SEED = 7919
DEFAULT_W = 1280
DEFAULT_H = 704
DEFAULT_FRAMES = 141
POLL_SLEEP_S = 0.1
HTTP_TIMEOUT_S = 30
DEFAULT_JOB_TIMEOUT_S = 900.0
DEFAULT_LIVE_PROFILE = "bfp8_sparse"
DEFAULT_PROFILE_SWITCH_MAX_S = 0.5
BEAT_FRACTIONS = (0.0, 0.33, 0.67, 1.0)
DEFAULT_IMAGE_API_URL = "http://127.0.0.1:8199"
DEFAULT_VIDEO_API_URL = "http://127.0.0.1:8197"
DEFAULT_H6_SOCK = "/tmp/tt_minimax_h3_h6.sock"
DEFAULT_COMFY_INPUT_DIR = "./input"
DEFAULT_HW_MAX_TEMP_C = 82.0
DEFAULT_HOTSWAP_MAX_S = 5.0
DEFAULT_HOTSWAP_MAX_DRAM_DRIFT_MIB = 64.0
DEFAULT_IMAGE16_MAX_P16 = 2.0
DEFAULT_IMAGE16_MAX_P8 = 3.2
DEFAULT_IMAGE16_SIZE = "2048x2048"
DEFAULT_IMAGE16_STEPS = 6
DEFAULT_IMAGE16_REFS = 16
DEFAULT_IMAGE_BATCH2_N = 2
DEFAULT_IMAGE_BATCH2_PROMPT = (
    "A dramatic sunlit bronze astrolabe resting on a dark carved oak library table, 35mm cinema film, crisp detail."
)
DEFAULT_CANCEL_POLL_TIMEOUT_S = 30.0
DEFAULT_CANCEL_DRAIN_MAX_S = 20.0
DEFAULT_CANCEL_RECOVERY_TIMEOUT_S = 120.0
DEFAULT_CANCEL_RECOVERY_FRAMES = 5
DEFAULT_REF2VA_FRAMES = 39
DEFAULT_REF2VA_PROMPT = (
    "A cinematic continuous medium shot featuring <Picture 1> walking calmly across a sunlit stone terrace "
    "at golden hour, natural breeze in clothing, photographed on 35mm cinema film with soft ambient wind."
)
DEFAULT_IMAGE16_PROMPT = (
    "A grand cinematic museum diorama uniting the traveler from Picture 1 with visual elements from "
    "Picture 2 through Picture 16, photographed on medium-format 35mm cinema film, crisp natural light."
)
DEFAULT_IMAGE16_EDIT2_PROMPT = (
    "A twilight golden-hour museum diorama uniting the traveler from Picture 1 with visual elements from "
    "Picture 2 through Picture 16, warm lantern reflections on stone, 35mm cinema film."
)
DEFAULT_IMAGE_CANCEL_SIZE = "4096x4096"
DEFAULT_IMAGE_CANCEL_STEPS = 12
DEFAULT_STREAM_TMP_GLOB = "/tmp/h3_stream_*.mp4"
DEFAULT_VIDEO_API_TEMP_PREFIX = "_h3api_"
FAMILY_GATE_PILLARS = (
    "fl2va",
    "hotswap",
    "pristine_hifi4",
    "ref2va",
    "image16",
    "video_api_cancel",
    "image_api_cancel",
    "image_batch2",
    "hw_safety",
)


@dataclass(frozen=True)
class FamilyGateHooks:
    fl2va: Callable[[], dict[str, Any]]
    hotswap: Callable[[], dict[str, Any]]
    ref2va: Callable[[], dict[str, Any]]
    image16: Callable[[], dict[str, Any]]
    hw_safety: Callable[[], dict[str, Any]]
    pristine_hifi4: Callable[[], dict[str, Any]] | None = None
    video_api_cancel: Callable[[], dict[str, Any]] | None = None
    image_api_cancel: Callable[[], dict[str, Any]] | None = None
    image_batch2: Callable[[], dict[str, Any]] | None = None


@dataclass(frozen=True)
class GoldenSceneSpec:
    name: str
    anchor: str
    prompt: str
    focus_xy: tuple[float, float]


CANONICAL_SCENES: dict[str, GoldenSceneSpec] = {
    "S1_face": GoldenSceneSpec(
        name="S1_face",
        anchor="bakeoff_bible_face_closeup.png",
        prompt=(
            "Intimate 35mm anamorphic close-up portrait of the bearded middle-aged man outdoors at golden dusk. "
            "He breathes calmly, slowly shifts his gaze across the horizon, blinks naturally, and slightly furrows "
            "his brow as a soft cool evening breeze moves strands of his beard and hair. Rich skin pores, subtle "
            "sweat sheen, shallow depth of field over blurred olive hills. Quiet natural wind and distant evening "
            "birds. One continuous shot, no cut."
        ),
        focus_xy=(0.50, 0.42),
    ),
    "S2_wool_jacket": GoldenSceneSpec(
        name="S2_wool_jacket",
        anchor="bakeoff_bible_face_closeup.png",
        prompt=(
            "Already in smooth motion from the opening frame, the bearded man grips the heavy coarse-woven wool "
            "shawl collar of his brown rustic jacket with his weathered hand, pulling the thick wool fabric snugly "
            "across his chest against the chilly dusk breeze as the camera gently arcs around the textured wool "
            "weave and his bearded chin. Natural crisp fabric fibers, soft golden dusk backlight, ambient coastal "
            "wind and rustling wool. One continuous shot, no cut."
        ),
        focus_xy=(0.50, 0.72),
    ),
    "S3_anime_fight": GoldenSceneSpec(
        name="S3_anime_fight",
        anchor="bakeoff_anime_action_duel.png",
        prompt=(
            "High-budget Japanese 2D cel-shaded anime sword duel on a rain-slicked medieval stone bridge under "
            "dramatic storm clouds. The red-coated swordsman and silver-haired swordswoman clash glowing cyan "
            "energy blades in fluid continuous combat, trading fierce parries and slashes as sparks, rain droplets, "
            "and wind-whipped coats sweep across the bridge. Crisp black ink outlines, dynamic sakuga animation, "
            "ringing steel clangs and falling rain. One continuous shot, no cut."
        ),
        focus_xy=(0.52, 0.48),
    ),
    "S4_rope_at_sea": GoldenSceneSpec(
        name="S4_rope_at_sea",
        anchor="rope_closeup_cand3_s303.png",
        prompt=(
            "Medium close-up 35mm film shot of a fisherman's two weathered hands firmly holding the single taut "
            "braided tan hemp nautical rope over the blue wooden boat rail, smoothly pulling the rope steadily "
            "inward hand over hand while keeping all five fingers naturally wrapped around the thick rope. Soft "
            "golden sunrise over calm sea in background. Natural sound of gentle waves and taut hemp rope. One "
            "continuous shot, no cut."
        ),
        focus_xy=(0.50, 0.52),
    ),
    "S5_night_torches": GoldenSceneSpec(
        name="S5_night_torches",
        anchor="bakeoff_bible_night_torches.png",
        prompt=(
            "Atmospheric 35mm night cinema shot on a rocky Mediterranean hillside at deep blue twilight. The group "
            "of bearded men in heavy woven wool cloaks stand watch holding crackling wooden torches aloft; warm "
            "orange firelight flickers naturally across their weathered faces and fabric folds while glowing embers "
            "and thin woodsmoke drift slowly upward into the dark dusk sky. Gentle camera drift, crackling flames "
            "and night wind. One continuous shot, no cut."
        ),
        focus_xy=(0.50, 0.48),
    ),
    "S6_fast_action": GoldenSceneSpec(
        name="S6_fast_action",
        anchor="bakeoff_anime_scifi_mech.png",
        prompt=(
            "Dynamic high-speed Japanese 2D anime sci-fi action shot in a dusty neon-lit ruined city street at "
            "sunset. The giant white-and-orange mecha ignites its blazing cyan chest reactor, crouches with "
            "explosive power, and surges forward in a sweeping kinetic charge as shockwaves kick up billowing dust "
            "clouds, flying concrete rubble, and flickering neon reflections. Crisp cel-shaded linework, roaring "
            "thruster rumble and metallic footsteps. One continuous shot, no cut."
        ),
        focus_xy=(0.50, 0.48),
    ),
}


def compare_against_golden(
    cand: dict[str, Any],
    golden: dict[str, Any],
    *,
    max_p16_regression: float = DEFAULT_MAX_P16_REGRESSION,
    max_p8_regression: float = DEFAULT_MAX_P8_REGRESSION,
    max_flicker_regression: float = DEFAULT_MAX_FLICKER_REGRESSION,
    max_dark_dot_regression: float = DEFAULT_MAX_DARK_DOT_REGRESSION,
    min_detail_ratio: float = DEFAULT_MIN_DETAIL_RATIO,
    max_hf_flicker_regression: float | None = None,
    max_chroma_flicker_regression: float | None = None,
) -> dict[str, Any]:
    """Compare candidate per-frame metrics against its long-generation golden baseline (pure logic)."""
    c_p16 = float(cand.get("max_p16", 0.0))
    g_p16 = float(golden.get("max_p16", 0.0))
    c_p8 = float(cand.get("max_p8", 0.0))
    g_p8 = float(golden.get("max_p8", 0.0))
    c_det = float(cand.get("min_detail_3f", 1.0))
    g_det = float(golden.get("min_detail_3f", 1.0))
    c_wall = float(cand.get("wall_s", 0.0) or 0.0)
    g_wall = float(golden.get("wall_s", 0.0) or 0.0)
    c_flick = cand.get("max_luma_flicker") if "max_luma_flicker" in cand else cand.get("max_flicker")
    g_flick = golden.get("max_luma_flicker") if "max_luma_flicker" in golden else golden.get("max_flicker")
    c_hf = cand.get("max_hf_flicker")
    g_hf = golden.get("max_hf_flicker")
    c_ch = cand.get("max_chroma_flicker")
    g_ch = golden.get("max_chroma_flicker")
    c_dd = cand.get("max_dark_dot_delta_pct") if "max_dark_dot_delta_pct" in cand else cand.get("max_dark_dot")
    g_dd = golden.get("max_dark_dot_delta_pct") if "max_dark_dot_delta_pct" in golden else golden.get("max_dark_dot")

    delta_p16 = c_p16 - g_p16
    delta_p8 = c_p8 - g_p8
    delta_flicker = (
        float(c_flick) - float(g_flick)
        if (c_flick is not None and g_flick is not None)
        else None
    )
    delta_hf_flicker = (
        float(c_hf) - float(g_hf)
        if (c_hf is not None and g_hf is not None)
        else None
    )
    delta_chroma_flicker = (
        float(c_ch) - float(g_ch)
        if (c_ch is not None and g_ch is not None)
        else None
    )
    delta_dark_dot = (
        float(c_dd) - float(g_dd)
        if (c_dd is not None and g_dd is not None)
        else None
    )
    detail_ratio = (c_det / g_det) if g_det > 0.0 else 1.0
    speedup_x = (g_wall / c_wall) if (c_wall > 0.0 and g_wall > 0.0) else None

    reasons: list[str] = []
    c_passed = bool(cand.get("passed", False))
    g_passed = bool(golden.get("passed", True))
    c_fails = [str(x) for x in (cand.get("failures") or ())]
    g_fail_kinds = {str(x).split(":", 1)[0].strip() for x in (golden.get("failures") or ())}
    c_dot_fails = [f for f in c_fails if f.startswith(("p16_dot_pattern", "p8_dot_pattern"))]
    c_new_fails = [f for f in c_fails if f.split(":", 1)[0].strip() not in g_fail_kinds]
    if not c_passed:
        if g_passed:
            reasons.append(f"gate_fail({'; '.join(c_fails or ['frame_gate_failed'])})")
        elif c_dot_fails:
            reasons.append(f"dot_gate_fail({'; '.join(c_dot_fails)})")
        elif c_new_fails:
            reasons.append(f"new_gate_fail({'; '.join(c_new_fails)})")
    if cand.get("audio_passed") is False and golden.get("audio_passed") is not False:
        a_fails = [str(x) for x in (cand.get("audio_failures") or ())]
        reasons.append(f"audio_gate_fail({'; '.join(a_fails or ['audio_failed'])})")
    if delta_p16 > float(max_p16_regression):
        reasons.append(f"p16_regression(+{delta_p16:.3f} > +{max_p16_regression:.2f}: {g_p16:.2f} -> {c_p16:.2f})")
    if delta_p8 > float(max_p8_regression):
        reasons.append(f"p8_regression(+{delta_p8:.3f} > +{max_p8_regression:.2f}: {g_p8:.2f} -> {c_p8:.2f})")
    if delta_flicker is not None and delta_flicker > float(max_flicker_regression):
        reasons.append(
            f"flicker_regression(+{delta_flicker:.3f} > +{max_flicker_regression:.2f}: "
            f"{float(g_flick):.2f} -> {float(c_flick):.2f})"
        )
    if (
        max_hf_flicker_regression is not None
        and delta_hf_flicker is not None
        and delta_hf_flicker > float(max_hf_flicker_regression)
    ):
        reasons.append(
            f"hf_flicker_regression(+{delta_hf_flicker:.3f} > +{float(max_hf_flicker_regression):.2f}: "
            f"{float(g_hf):.2f} -> {float(c_hf):.2f})"
        )
    if (
        max_chroma_flicker_regression is not None
        and delta_chroma_flicker is not None
        and delta_chroma_flicker > float(max_chroma_flicker_regression)
    ):
        reasons.append(
            f"chroma_flicker_regression(+{delta_chroma_flicker:.3f} > +{float(max_chroma_flicker_regression):.2f}: "
            f"{float(g_ch):.2f} -> {float(c_ch):.2f})"
        )
    if delta_dark_dot is not None and delta_dark_dot > float(max_dark_dot_regression):
        reasons.append(
            f"dark_dot_regression(+{delta_dark_dot:.4f} > +{max_dark_dot_regression:.4f}: "
            f"{float(g_dd):.4f} -> {float(c_dd):.4f})"
        )
    if detail_ratio < float(min_detail_ratio):
        reasons.append(f"detail_regression(ratio={detail_ratio:.3f} < {min_detail_ratio:.2f}: {g_det:.3f} -> {c_det:.3f})")

    return {
        "regressed": bool(reasons),
        "regression_reasons": reasons,
        "delta_p16": round(delta_p16, ROUND_DIGITS),
        "delta_p8": round(delta_p8, ROUND_DIGITS),
        "delta_flicker": round(delta_flicker, ROUND_DIGITS) if delta_flicker is not None else None,
        "delta_hf_flicker": round(delta_hf_flicker, ROUND_DIGITS) if delta_hf_flicker is not None else None,
        "delta_chroma_flicker": round(delta_chroma_flicker, ROUND_DIGITS) if delta_chroma_flicker is not None else None,
        "delta_dark_dot": round(delta_dark_dot, DARK_DOT_ROUND_DIGITS) if delta_dark_dot is not None else None,
        "detail_ratio": round(detail_ratio, ROUND_DIGITS),
        "speedup_x": round(speedup_x, ROUND_DIGITS) if speedup_x is not None else None,
    }


def _http_read_bytes(req_or_url: str | urllib.request.Request, *, timeout_s: float = HTTP_TIMEOUT_S) -> bytes:
    with urllib.request.urlopen(req_or_url, timeout=float(timeout_s)) as resp:
        return resp.read()


def _http_read_json(req_or_url: str | urllib.request.Request, *, timeout_s: float = HTTP_TIMEOUT_S) -> Any:
    return json.loads(_http_read_bytes(req_or_url, timeout_s=timeout_s).decode("utf-8"))


def _write_text_atomic(dst: Path, text: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, dst)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _copy_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    os.close(fd)
    try:
        shutil.copy2(src, tmp_name)
        os.replace(tmp_name, dst)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def build_3x_comparison_strip(
    golden_frames: np.ndarray,
    cand_frames: np.ndarray,
    frame_indices: Sequence[int],
    dst_path: str | Path,
    *,
    labels: tuple[str, str] = ("Long-Gen Golden", "Candidate"),
    focus_xy: tuple[float, float] = (0.5, 0.5),
    crop_px: int = DEFAULT_CROP_PX,
    zoom: int = DEFAULT_ZOOM_FACTOR,
) -> Path:
    """Save stacked 2-row pixel-exact nearest-neighbor micro-zoom comparison (top=Golden, bottom=Candidate)."""
    out_p = Path(dst_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    h = min(int(golden_frames.shape[1]), int(cand_frames.shape[1]))
    w = min(int(golden_frames.shape[2]), int(cand_frames.shape[2]))
    cw = max(1, min(int(crop_px), w))
    ch = max(1, min(int(crop_px), h))
    cx = int(round(w * float(focus_xy[0])))
    cy = int(round(h * float(focus_xy[1])))
    x0 = max(0, min(w - cw, cx - cw // 2))
    y0 = max(0, min(h - ch, cy - ch // 2))

    tw = cw * int(zoom)
    th = ch * int(zoom)
    n_cols = max(1, len(frame_indices))
    row_h = th + STRIP_HEADER_PX
    canvas = Image.new("RGB", (n_cols * tw, 2 * row_h), STRIP_BG_RGB)
    draw = ImageDraw.Draw(canvas)

    for row_i, (arr, tag) in enumerate(((golden_frames, labels[0]), (cand_frames, labels[1]))):
        n_fr = int(arr.shape[0])
        y_base = row_i * row_h
        for col_i, fidx in enumerate(frame_indices):
            fi = max(0, min(n_fr - 1, int(fidx)))
            sub = arr[fi, y0 : y0 + ch, x0 : x0 + cw]
            crop = Image.fromarray(sub).resize((tw, th), Image.NEAREST)
            canvas.paste(crop, (col_i * tw, y_base + STRIP_HEADER_PX))
            draw.text((col_i * tw + STRIP_LABEL_PAD_X, y_base + STRIP_LABEL_PAD_Y), f"{tag} · f={fi}", fill=STRIP_FG_RGB)

    canvas.save(out_p)
    return out_p


def format_markdown_report(
    pairs: Sequence[dict[str, Any]],
    *,
    missing_in_cand: Sequence[str] = (),
    ok: bool | None = None,
) -> str:
    overall_ok = (not any(rec["comparison"]["regressed"] for rec in pairs)) if ok is None else bool(ok)
    lines = [
        "# MiniMax H3 Golden Regression Report",
        "",
        f"**Overall:** {'PASS' if overall_ok else 'FAIL'}",
        "",
    ]
    if missing_in_cand:
        miss_str = ", ".join(f"`{m}`" for m in missing_in_cand)
        lines.append(f"**Missing in candidate:** {miss_str}")
        lines.append("")
    lines.extend([
        "| Clip | Golden `p16/p8` | Candidate `p16/p8` | `det3f` Ratio | Speedup | Status |",
        "|---|---:|---:|---:|---:|---|",
    ])
    for rec in pairs:
        g = rec["golden"]
        c = rec["candidate"]
        cmp = rec["comparison"]
        sp = f"{cmp['speedup_x']:.2f}x" if cmp.get("speedup_x") else "-"
        st = "REGRESSED: " + "; ".join(cmp["regression_reasons"]) if cmp["regressed"] else "PASS"
        lines.append(
            f"| `{rec['name']}` | `{g['max_p16']:.2f} / {g['max_p8']:.2f}` | "
            f"`{c['max_p16']:.2f} / {c['max_p8']:.2f}` | `{cmp['detail_ratio']:.3f}` | `{sp}` | {st} |"
        )
    lines.append("")
    return "\n".join(lines)


def _load_wall_s_by_filename(media_dir: Path) -> dict[str, float]:
    lr_path = media_dir / "live_results.json"
    if not lr_path.is_file():
        return {}
    try:
        raw = json.loads(lr_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, float] = {}
    for key, rec in raw.items():
        if not isinstance(rec, dict):
            continue
        w = rec.get("wall_s")
        if w is None or isinstance(w, bool):
            continue
        try:
            wf = float(w)
        except (TypeError, ValueError):
            continue
        if wf <= 0.0:
            continue
        p_str = str(rec.get("path") or "")
        if p_str:
            out[Path(p_str).name] = wf
        out[str(key)] = wf
    return out


def run_offline_compare(
    golden_dir: Path,
    cand_dir: Path,
    out_dir: Path,
    *,
    strict_complete: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Evaluate every matching media file across golden_dir & cand_dir, writing JSON, MD, and 3x strips."""
    out_dir.mkdir(parents=True, exist_ok=True)
    strips_dir = out_dir / "strips_3x"
    strips_dir.mkdir(parents=True, exist_ok=True)

    gold_map = {
        p.name: p for p in sorted(golden_dir.iterdir()) if p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS
    }
    cand_map = {
        p.name: p for p in sorted(cand_dir.iterdir()) if p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS
    }
    missing_in_cand = sorted(set(gold_map.keys()) - set(cand_map.keys()))
    common = sorted(set(gold_map.keys()) & set(cand_map.keys()))
    if not common:
        raise ValueError(f"No matching media files found between {golden_dir} and {cand_dir}")

    g_walls = _load_wall_s_by_filename(golden_dir)
    c_walls = _load_wall_s_by_filename(cand_dir)
    ag_mod = None
    try:
        import h3_audio_gate as ag_mod  # type: ignore[no-redef]
    except Exception:
        ag_mod = None

    pairs: list[dict[str, Any]] = []
    any_regressed = bool(strict_complete and missing_in_cand)
    for fname in common:
        g_rep, g_fr = fg.evaluate_media_file(gold_map[fname])
        c_rep, c_fr = fg.evaluate_media_file(cand_map[fname])
        g_sum = g_rep.to_summary_dict()
        c_sum = c_rep.to_summary_dict()
        if fname in g_walls:
            g_sum["wall_s"] = g_walls[fname]
        if fname in c_walls:
            c_sum["wall_s"] = c_walls[fname]
        if ag_mod is not None and gold_map[fname].suffix.lower() == ".mp4":
            gold_has_audio = False
            try:
                ga_rep, _ = ag_mod.evaluate_media_file(gold_map[fname])
                g_sum["audio_passed"] = bool(ga_rep.passed)
                g_sum["audio_failures"] = list(ga_rep.failures)
                g_sum["audio_rms_db"] = ga_rep.rms_db
                gold_has_audio = True
            except Exception as gexc:
                g_sum["audio_passed"] = None
                g_sum["audio_failures"] = [f"no_audio:{gexc}"]
            try:
                ca_rep, _ = ag_mod.evaluate_media_file(cand_map[fname])
                c_sum["audio_passed"] = bool(ca_rep.passed)
                c_sum["audio_failures"] = list(ca_rep.failures)
                c_sum["audio_rms_db"] = ca_rep.rms_db
            except Exception as exc:
                c_sum["audio_passed"] = False if gold_has_audio else None
                c_sum["audio_failures"] = [f"probe_error:{exc}"]
        cmp = compare_against_golden(c_sum, g_sum)
        any_regressed = any_regressed or bool(cmp["regressed"])

        n_fr = min(int(g_fr.shape[0]), int(c_fr.shape[0]))
        if n_fr <= 1:
            idxs = [0]
        else:
            worst_set = {
                int(getattr(c_rep, attr, -1))
                for attr in (
                    "worst_p16_frame",
                    "worst_p8_frame",
                    "worst_luma_flicker_frame",
                    "worst_hf_flicker_frame",
                    "worst_chroma_flicker_frame",
                    "worst_dark_dot_frame",
                    "worst_detail_frame",
                )
                if int(getattr(c_rep, attr, -1)) >= 0
            }
            idxs = sorted({int(round(frac * (n_fr - 1))) for frac in BEAT_FRACTIONS} | worst_set)
        focus = (0.5, 0.5)
        for s_key, spec in CANONICAL_SCENES.items():
            if s_key in fname:
                focus = spec.focus_xy
                break
        strip_path = build_3x_comparison_strip(
            g_fr,
            c_fr,
            idxs,
            strips_dir / f"{Path(fname).stem}_golden_vs_cand_3x.png",
            focus_xy=focus,
        )
        pairs.append({
            "name": fname,
            "golden": g_sum,
            "candidate": c_sum,
            "comparison": cmp,
            "strip_3x": str(strip_path),
        })

    report = {
        "ok": not any_regressed,
        "count": len(pairs),
        "missing_in_cand": missing_in_cand,
        "pairs": pairs,
    }
    _write_text_atomic(out_dir / "golden_compare.json", json.dumps(report, indent=2))
    _write_text_atomic(
        out_dir / "GOLDEN_COMPARE.md",
        format_markdown_report(pairs, missing_in_cand=missing_in_cand, ok=not any_regressed),
    )
    return (1 if any_regressed else 0), report


def _max_bh_temp_c() -> float:
    mx = 0.0
    for h in glob.glob("/sys/class/hwmon/hwmon*/name"):
        try:
            if Path(h).read_text(encoding="utf-8").strip() == "blackhole":
                tp = Path(h).parent / "temp1_input"
                if tp.is_file():
                    mx = max(mx, int(tp.read_text(encoding="utf-8").strip()) / 1000.0)
        except OSError:
            pass
    return mx


def _cool_if_warm(thresh_c: float = DEFAULT_THERMAL_COOL_C) -> None:
    t = _max_bh_temp_c()
    if t < thresh_c:
        return
    for _ in range(DEFAULT_THERMAL_MAX_POLLS):
        time.sleep(DEFAULT_THERMAL_POLL_S)
        if _max_bh_temp_c() < thresh_c - DEFAULT_THERMAL_HYST_C:
            break


def run_live_suite(
    scenes: Sequence[str],
    *,
    tier: str,
    frames: int,
    seed: int,
    comfy_url: str,
    comfy_output_dir: Path,
    out_dir: Path,
    profile: str = DEFAULT_LIVE_PROFILE,
    job_timeout_s: float = DEFAULT_JOB_TIMEOUT_S,
) -> dict[str, Any]:
    """Render selected canonical scenes live on ComfyUI and run h3_frame_gate on every clip."""
    import h3_video_api as api

    out_dir.mkdir(parents=True, exist_ok=True)
    rendered: dict[str, Any] = {}
    base = comfy_url.rstrip("/")
    for sc_name in scenes:
        if sc_name not in CANONICAL_SCENES:
            raise ValueError(f"Unknown scene {sc_name!r}; expected {sorted(CANONICAL_SCENES.keys())}")
        spec = CANONICAL_SCENES[sc_name]
        _cool_if_warm()
        req = api.validate_generate_payload({
            "mode": "fl2va",
            "profile": profile,
            "tier": tier,
            "width": DEFAULT_W,
            "height": DEFAULT_H,
            "length": int(frames),
            "seed": int(seed),
            "positive_prompt": spec.prompt,
            "quality_gate": False,
        })
        prefix = f"video/_h3gold_{sc_name}_{frames}f"
        graph = api.build_comfy_graph(req, {"first_frame": spec.anchor}, prefix, False)
        t0 = time.perf_counter()
        post = urllib.request.Request(
            f"{base}/api/prompt",
            data=json.dumps({"prompt": graph}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        pid = _http_read_json(post, timeout_s=HTTP_TIMEOUT_S)["prompt_id"]
        deadline = time.perf_counter() + float(job_timeout_s)
        entry = None
        while time.perf_counter() < deadline:
            hist = _http_read_json(
                f"{base}/api/history/{urllib.parse.quote(str(pid))}",
                timeout_s=HTTP_TIMEOUT_S,
            )
            if pid in hist:
                entry = hist[pid]
                break
            time.sleep(POLL_SLEEP_S)
        if entry is None:
            try:
                api._cancel_comfy_prompt(base, str(pid))
            except Exception:
                pass
            raise TimeoutError(f"Live golden render timed out after {job_timeout_s:.0f}s for {sc_name} (pid={pid})")
        wall = time.perf_counter() - t0
        if entry.get("status", {}).get("status_str") != "success":
            raise RuntimeError(f"Live golden render failed for {sc_name}: {entry.get('status')}")
        out_n11 = (entry.get("outputs") or {}).get("11") or {}
        out_items = out_n11.get("images") or out_n11.get("videos") or []
        if not out_items:
            raise RuntimeError(f"Live golden render produced no SaveVideo output on node 11 for {sc_name}")
        meta = out_items[0]
        base_out = comfy_output_dir.resolve()
        src = (base_out / str(meta.get("subfolder") or "") / str(meta["filename"])).resolve()
        if not src.is_relative_to(base_out):
            raise ValueError(f"ComfyUI output path escapes base output dir: {src}")
        dst = out_dir / f"{frames}f_{sc_name}.mp4"
        _copy_atomic(src, dst)
        try:
            src.unlink()
        except OSError:
            pass
        rep, _fr = fg.evaluate_media_file(dst)
        rec = rep.to_summary_dict()
        try:
            import h3_audio_gate as ag

            a_rep, _ = ag.evaluate_media_file(dst)
            rec["audio_passed"] = bool(a_rep.passed)
            rec["audio_rms_db"] = a_rep.rms_db
            rec["av_duration_diff_s"] = a_rep.av_duration_diff_s
            if not a_rep.passed:
                rec["passed"] = False
                rec["failures"] = list(rec.get("failures") or ()) + [f"audio:{f}" for f in a_rep.failures]
        except Exception as exc:
            rec["audio_passed"] = False
            rec["passed"] = False
            rec["failures"] = list(rec.get("failures") or ()) + [f"audio:probe_error:{exc}"]
        rec["wall_s"] = round(wall, ROUND_DIGITS)
        rec["path"] = str(dst)
        rendered[sc_name] = rec
    _write_text_atomic(out_dir / "live_results.json", json.dumps(rendered, indent=2))
    return rendered


def _edac_ue_total() -> int:
    total = 0
    for p in glob.glob("/sys/devices/system/edac/mc/mc*/ue_count"):
        try:
            total += int(Path(p).read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            pass
    return total


def _journal_allocator_142_hits(since: str = "15 minutes ago") -> int:
    """Count allocator.cpp:142 hits across both card stack units; returns -1 (fail-closed) if journalctl fails."""
    try:
        out = subprocess.check_output(
            [
                "journalctl",
                "--user",
                "-u",
                "h6-card-h3family.service",
                "-u",
                "h6-card-fast.service",
                "--since",
                since,
                "--no-pager",
            ],
            stdin=subprocess.DEVNULL,
            text=True,
            timeout=HTTP_TIMEOUT_S,
            stderr=subprocess.DEVNULL,
        )
        return out.count("allocator.cpp:142")
    except Exception:
        return -1


DEFAULT_HW_HEARTBEAT_SAMPLE_S = 0.6
DEFAULT_EXPECTED_CARDS = 4
DEFAULT_AER_BASELINE_FILENAME = ".h3_aer_baseline.json"
AER_BASELINE_MAX_BYTES = 65536


def _load_aer_baseline(h6_sock: str) -> dict[str, Any] | None:
    import stat as _stat

    base_path = Path(h6_sock).resolve().parent / DEFAULT_AER_BASELINE_FILENAME
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = -1
    try:
        fd = os.open(str(base_path), flags)
        st = os.fstat(fd)
        if not _stat.S_ISREG(st.st_mode) or st.st_size > AER_BASELINE_MAX_BYTES:
            return None
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            fd = -1
            obj = json.load(fh)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def evaluate_hw_safety(
    *,
    temp_c: float,
    ue: int,
    a142: int,
    leaked: int,
    pcie: dict[str, Any] | None = None,
    prev_pcie: dict[str, Any] | None = None,
    aer_baseline: dict[str, Any] | None = None,
    edac_ce_delta: int = 0,
    expected_cards: int = 0,
    max_temp_c: float = DEFAULT_HW_MAX_TEMP_C,
) -> dict[str, Any]:
    """Pure-logic hardware safety gate aligned with h3-stack check-cards (baseline AER, 2-sample heartbeat, expected cards)."""
    import h3_weight_cache as wc

    pcie_info = pcie or {
        "pcie_links": [],
        "degraded_links": 0,
        "aer_cor_total": 0,
        "aer_nonfatal_total": 0,
        "aer_fatal_total": 0,
        "therm_trip_total": 0,
        "fan_rpms": {},
    }
    degraded = int(pcie_info.get("degraded_links", 0) or 0)
    aer_cor = int(pcie_info.get("aer_cor_total", 0) or 0)
    aer_nf = int(pcie_info.get("aer_nonfatal_total", 0) or 0)
    aer_fat = int(pcie_info.get("aer_fatal_total", 0) or 0)
    therm_trips = int(pcie_info.get("therm_trip_total", 0) or 0)
    failures: list[str] = []
    warnings: list[str] = []
    if float(temp_c) > float(max_temp_c):
        failures.append(f"temp_c={float(temp_c):.1f}>{float(max_temp_c):.1f}")
    if int(ue) > 0:
        failures.append(f"edac_ue={int(ue)}")
    if int(a142) < 0:
        failures.append("allocator_142_journal_unreadable")
    elif int(a142) > 0:
        failures.append(f"allocator_142_hits={int(a142)}")
    if int(leaked) > 0:
        failures.append(f"leaked_stream_tmp={int(leaked)}")
    if degraded > 0:
        failures.append(f"degraded_links={degraded}")
    if therm_trips > 0:
        failures.append(f"therm_trip_total={therm_trips}")
    if aer_baseline is None:
        if aer_nf > 0:
            failures.append(f"aer_nonfatal_total={aer_nf}")
        if aer_fat > 0:
            failures.append(f"aer_fatal_total={aer_fat}")
    if pcie is not None and (pcie_info.get("pcie_links") or int(expected_cards) > 0):
        card_v = wc.evaluate_passive_card_faults(
            pcie_info,
            prev_telemetry=prev_pcie,
            edac_ue=0,
            edac_ce_delta=int(edac_ce_delta),
            max_temp_c=max_temp_c,
            aer_baseline=aer_baseline,
            expected_cards=int(expected_cards),
        )
        for cw in card_v.get("warnings") or ():
            if cw not in warnings:
                warnings.append(cw)
        for cf in card_v.get("faults") or ():
            if cf not in failures and not (
                ("therm_trip_count=" in cf and therm_trips > 0)
                or (aer_baseline is None and "aer_nonfatal=" in cf and aer_nf > 0)
                or (aer_baseline is None and "aer_fatal=" in cf and aer_fat > 0)
                or ("degraded_pcie=" in cf and degraded > 0)
            ):
                failures.append(cf)
    return {
        "passed": not failures,
        "max_temp_c": round(float(temp_c), 1),
        "edac_ue": int(ue),
        "edac_ce_delta": int(edac_ce_delta),
        "allocator_142_hits": int(a142),
        "leaked_stream_tmp": int(leaked),
        "degraded_links": degraded,
        "aer_cor_total": aer_cor,
        "aer_nonfatal_total": aer_nf,
        "aer_fatal_total": aer_fat,
        "therm_trip_total": therm_trips,
        "fan_rpms": pcie_info.get("fan_rpms", {}),
        "pcie_links": pcie_info.get("pcie_links", []),
        "warnings": warnings,
        "failures": failures,
    }


def _default_family_gate_hooks(
    *,
    out_dir: Path,
    comfy_url: str,
    comfy_input_dir: Path,
    comfy_output_dir: Path,
    image_api_url: str,
    video_api_url: str,
    h6_sock: str,
    tier: str,
    frames: int,
    ref2va_frames: int,
    seed: int,
    profile: str = DEFAULT_LIVE_PROFILE,
    job_timeout_s: float = DEFAULT_JOB_TIMEOUT_S,
    gate_started_since: str | None = None,
) -> FamilyGateHooks:
    import h3_audio_gate as ag
    import h3_video_api as api
    import h3_3card_nodes as c3

    def _run_comfy_clip(mode: str, scene_tag: str, prompt: str, staged: dict[str, Any], length: int) -> dict[str, Any]:
        _cool_if_warm()
        req = api.validate_generate_payload({
            "mode": mode,
            "profile": profile,
            "tier": tier,
            "width": DEFAULT_W,
            "height": DEFAULT_H,
            "length": int(length),
            "seed": int(seed),
            "positive_prompt": prompt,
            "quality_gate": False,
        })
        prefix = f"video/_h3fg_{scene_tag}_{length}f"
        graph = api.build_comfy_graph(req, staged, prefix, True)
        base = comfy_url.rstrip("/")
        t0 = time.perf_counter()
        post = urllib.request.Request(
            f"{base}/api/prompt",
            data=json.dumps({"prompt": graph}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        pid = _http_read_json(post, timeout_s=HTTP_TIMEOUT_S)["prompt_id"]
        deadline = time.perf_counter() + float(job_timeout_s)
        entry = None
        while time.perf_counter() < deadline:
            hist = _http_read_json(f"{base}/api/history/{urllib.parse.quote(str(pid))}", timeout_s=HTTP_TIMEOUT_S)
            if pid in hist:
                entry = hist[pid]
                break
            time.sleep(POLL_SLEEP_S)
        if entry is None:
            try:
                api._cancel_comfy_prompt(base, str(pid))
            except Exception:
                pass
            raise TimeoutError(f"Family gate ComfyUI render timed out ({scene_tag}, pid={pid})")
        wall = time.perf_counter() - t0
        if entry.get("status", {}).get("status_str") != "success":
            raise RuntimeError(f"Family gate ComfyUI render failed ({scene_tag}): {entry.get('status')}")
        out_n11 = (entry.get("outputs") or {}).get("11") or {}
        out_items = out_n11.get("images") or out_n11.get("videos") or []
        if not out_items:
            raise RuntimeError(f"Family gate ComfyUI render produced no SaveVideo output on node 11 ({scene_tag})")
        meta = out_items[0]
        base_out = comfy_output_dir.resolve()
        src = (base_out / str(meta.get("subfolder") or "") / str(meta["filename"])).resolve()
        if not src.is_relative_to(base_out):
            raise ValueError(f"ComfyUI output path escapes base output dir: {src}")
        dst = out_dir / f"{scene_tag}_{length}f.mp4"
        _copy_atomic(src, dst)
        try:
            src.unlink()
        except OSError:
            pass
        v_rep, _ = fg.evaluate_media_file(dst)
        a_rep, _ = ag.evaluate_media_file(dst)
        passed = bool(v_rep.passed and a_rep.passed)
        failures = list(v_rep.failures) + [f"audio:{f}" for f in a_rep.failures]
        return {
            "passed": passed,
            "wall_s": round(wall, ROUND_DIGITS),
            "path": str(dst),
            "max_p16": round(v_rep.max_p16, ROUND_DIGITS),
            "max_p8": round(v_rep.max_p8, ROUND_DIGITS),
            "audio_passed": bool(a_rep.passed),
            "audio_rms_db": a_rep.rms_db,
            "av_duration_diff_s": a_rep.av_duration_diff_s,
            "failures": failures,
        }

    def _fl2va() -> dict[str, Any]:
        spec = CANONICAL_SCENES["S1_face"]
        return _run_comfy_clip("fl2va", "fl2va_S1_face", spec.prompt, {"first_frame": spec.anchor}, frames)

    def _hotswap() -> dict[str, Any]:
        t0 = time.perf_counter()
        sw1, _ = c3._call_h6_pickle(h6_sock, "switch_ckpt", extra_hdr={"target": "ref2va"})
        dt1 = time.perf_counter() - t0
        st1, _ = c3._call_h6_pickle(h6_sock, "stat")
        dram1 = float(st1.get("dram_free_mib_per_card") or 0.0)
        t1 = time.perf_counter()
        sw2, _ = c3._call_h6_pickle(h6_sock, "switch_ckpt", extra_hdr={"target": "fl2va"})
        dt2 = time.perf_counter() - t1
        # Warm repeat swap timing & DRAM leak check
        t2 = time.perf_counter()
        sw3, _ = c3._call_h6_pickle(h6_sock, "switch_ckpt", extra_hdr={"target": "ref2va"})
        dt3 = time.perf_counter() - t2
        st3, _ = c3._call_h6_pickle(h6_sock, "stat")
        dram3 = float(st3.get("dram_free_mib_per_card") or 0.0)
        dram_loss = max(0.0, dram1 - dram3)
        ok = bool(sw1.get("ok") and sw2.get("ok") and sw3.get("ok"))
        passed = ok and dt2 <= DEFAULT_HOTSWAP_MAX_S and dt3 <= DEFAULT_HOTSWAP_MAX_S and dram_loss <= DEFAULT_HOTSWAP_MAX_DRAM_DRIFT_MIB
        return {
            "passed": passed,
            "first_to_ref2va_s": round(dt1, ROUND_DIGITS),
            "warm_to_fl2va_s": round(dt2, ROUND_DIGITS),
            "warm_to_ref2va_s": round(dt3, ROUND_DIGITS),
            "dram_after_sw1_mib": round(dram1, 1),
            "dram_after_sw3_mib": round(dram3, 1),
            "dram_loss_mib": round(dram_loss, 1),
            "failures": [] if passed else [f"hotswap_check_failed(dt2={dt2:.2f}s,dt3={dt3:.2f}s,loss={dram_loss:.1f}MiB)"],
        }

    def _pristine_hifi4() -> dict[str, Any]:
        st0, _ = c3._call_h6_pickle(h6_sock, "stat")
        dram0 = float(st0.get("dram_free_mib_per_card") or 0.0)
        t0 = time.perf_counter()
        sw1, _ = c3._call_h6_pickle(h6_sock, "set_profile", extra_hdr={"profile": "pristine_hifi4"})
        dt1 = time.perf_counter() - t0
        st1, _ = c3._call_h6_pickle(h6_sock, "stat")
        t1 = time.perf_counter()
        sw2, _ = c3._call_h6_pickle(h6_sock, "set_profile", extra_hdr={"profile": profile})
        dt2 = time.perf_counter() - t1
        st2, _ = c3._call_h6_pickle(h6_sock, "stat")
        dram2 = float(st2.get("dram_free_mib_per_card") or 0.0)
        dram_loss = max(0.0, dram0 - dram2)
        failures: list[str] = []
        if not sw1.get("ok") or st1.get("profile") != "pristine_hifi4" or not bool(st1.get("pristine_hifi4", False)):
            failures.append(f"enter_pristine_hifi4_failed(sw1={sw1},prof={st1.get('profile')},hifi4={st1.get('pristine_hifi4')})")
        if not sw2.get("ok") or st2.get("profile") != profile:
            failures.append(f"exit_pristine_hifi4_failed(sw2={sw2},prof={st2.get('profile')})")
        if dt1 > DEFAULT_PROFILE_SWITCH_MAX_S or dt2 > DEFAULT_PROFILE_SWITCH_MAX_S:
            failures.append(f"profile_switch_slow(dt1={dt1:.3f}s,dt2={dt2:.3f}s>{DEFAULT_PROFILE_SWITCH_MAX_S}s)")
        if dram_loss > DEFAULT_HOTSWAP_MAX_DRAM_DRIFT_MIB:
            failures.append(f"profile_switch_dram_loss={dram_loss:.1f}MiB")
        return {
            "passed": not failures,
            "to_hifi4_s": round(dt1, ROUND_DIGITS),
            "to_back_s": round(dt2, ROUND_DIGITS),
            "dram_loss_mib": round(dram_loss, 1),
            "failures": failures,
        }

    def _ref2va() -> dict[str, Any]:
        spec = CANONICAL_SCENES["S1_face"]
        return _run_comfy_clip(
            "ref2va", "ref2va_S1_face", DEFAULT_REF2VA_PROMPT, {"ref_images": [spec.anchor]}, ref2va_frames
        )

    def _image16() -> dict[str, Any]:
        _cool_if_warm()
        img_health = _http_read_json(f"{image_api_url.rstrip('/')}/health", timeout_s=HTTP_TIMEOUT_S)
        prec_failures: list[str] = []
        if img_health.get("image_profile") != "pristine":
            prec_failures.append(f"image_profile={img_health.get('image_profile')!r}(want 'pristine')")
        for k in ("image_vae_hi_prec", "image_vae_bf16_act", "image_vae_hifi4"):
            if img_health.get(k) is not True:
                prec_failures.append(f"{k}={img_health.get(k)!r}(want True)")
        cand_pngs = sorted(p for p in comfy_input_dir.glob("*.png") if p.is_file() and not p.name.startswith("_h3api_"))
        if not cand_pngs:
            raise FileNotFoundError(f"No anchor PNGs found in {comfy_input_dir}")
        chosen = [cand_pngs[i % len(cand_pngs)] for i in range(DEFAULT_IMAGE16_REFS)]
        b64s = [base64.b64encode(p.read_bytes()).decode("ascii") for p in chosen]
        payload = {
            "prompt": DEFAULT_IMAGE16_PROMPT,
            "images": b64s,
            "size": DEFAULT_IMAGE16_SIZE,
            "seed": int(seed),
            "num_inference_steps": DEFAULT_IMAGE16_STEPS,
        }
        t0 = time.perf_counter()
        req = urllib.request.Request(
            f"{image_api_url.rstrip('/')}/v1/images/edits",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        resp = _http_read_json(req, timeout_s=float(job_timeout_s))
        wall = time.perf_counter() - t0
        raw_png = base64.b64decode(resp["data"][0]["b64_json"])
        dst = out_dir / "image_16ref_4mp.png"
        dst.write_bytes(raw_png)
        with Image.open(io.BytesIO(raw_png)) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        rep = fg.evaluate_frames(
            rgb[None, ...],
            thresholds=fg.GateThresholds(max_p16=DEFAULT_IMAGE16_MAX_P16, max_p8=DEFAULT_IMAGE16_MAX_P8),
        )
        # Pass 2: prompt-edit reusing the exact same 16 refs -> assert 16/16 ref cache HIT!
        payload2 = dict(payload, prompt=DEFAULT_IMAGE16_EDIT2_PROMPT, seed=int(seed) + 1)
        t1 = time.perf_counter()
        req2 = urllib.request.Request(
            f"{image_api_url.rstrip('/')}/v1/images/edits",
            data=json.dumps(payload2).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        resp2 = _http_read_json(req2, timeout_s=float(job_timeout_s))
        wall2 = time.perf_counter() - t1
        raw_png2 = base64.b64decode(resp2["data"][0]["b64_json"])
        dst2 = out_dir / "image_16ref_4mp_edit2.png"
        dst2.write_bytes(raw_png2)
        with Image.open(io.BytesIO(raw_png2)) as im2:
            rgb2 = np.asarray(im2.convert("RGB"), dtype=np.uint8)
        rep2 = fg.evaluate_frames(
            rgb2[None, ...],
            thresholds=fg.GateThresholds(max_p16=DEFAULT_IMAGE16_MAX_P16, max_p8=DEFAULT_IMAGE16_MAX_P8),
        )
        t2_map = resp2.get("timing") or {}
        e2_hits = int(t2_map.get("ref_cache_hits", 0) or 0)
        e2_misses = int(t2_map.get("ref_cache_misses", -1))
        failures = list(prec_failures) + list(rep.failures) + [f"edit2:{f}" for f in rep2.failures]
        if e2_hits != DEFAULT_IMAGE16_REFS or e2_misses != 0:
            failures.append(f"edit2_ref_cache_miss(hits={e2_hits},misses={e2_misses})")
        return {
            "passed": not failures,
            "wall_s": round(wall, ROUND_DIGITS),
            "edit2_wall_s": round(wall2, ROUND_DIGITS),
            "edit2_ref_cache_hits": e2_hits,
            "edit2_ref_cache_misses": e2_misses,
            "image_profile": img_health.get("image_profile"),
            "image_vae_hi_prec": img_health.get("image_vae_hi_prec"),
            "image_vae_bf16_act": img_health.get("image_vae_bf16_act"),
            "image_vae_hifi4": img_health.get("image_vae_hifi4"),
            "n_refs": len(b64s),
            "size": f"{rgb.shape[1]}x{rgb.shape[0]}",
            "max_p16": round(max(rep.max_p16, rep2.max_p16), ROUND_DIGITS),
            "max_p8": round(max(rep.max_p8, rep2.max_p8), ROUND_DIGITS),
            "path": str(dst),
            "timing": resp.get("timing", {}),
            "failures": failures,
        }

    def _image_api_cancel() -> dict[str, Any]:
        _cool_if_warm()
        base = image_api_url.rstrip("/")
        st_before, _ = c3._call_h6_pickle(h6_sock, "stat")
        dram_before = float(st_before.get("dram_free_mib_per_card") or 0.0)
        sub = urllib.request.Request(
            f"{base}/v1/images/jobs",
            data=json.dumps(
                {
                    "prompt": DEFAULT_IMAGE_BATCH2_PROMPT,
                    "size": DEFAULT_IMAGE_CANCEL_SIZE,
                    "seed": int(seed) + 2,
                    "num_inference_steps": DEFAULT_IMAGE_CANCEL_STEPS,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        jid = str(_http_read_json(sub, timeout_s=HTTP_TIMEOUT_S)["job_id"])
        wait_end = time.perf_counter() + DEFAULT_CANCEL_POLL_TIMEOUT_S
        while time.perf_counter() < wait_end:
            cur = _http_read_json(f"{base}/v1/images/jobs/{jid}", timeout_s=HTTP_TIMEOUT_S)
            cur_st = str(cur.get("status") or "")
            if cur_st in ("done", "failed", "cancelled"):
                break
            if cur_st == "running" and int(cur.get("step", 0)) >= 1:
                break
            time.sleep(POLL_SLEEP_S)
        t_c0 = time.perf_counter()
        creq = urllib.request.Request(f"{base}/v1/images/jobs/{jid}/cancel", data=b"{}", headers={"Content-Type": "application/json"})
        _http_read_bytes(creq, timeout_s=HTTP_TIMEOUT_S)
        drain_end = time.perf_counter() + DEFAULT_CANCEL_DRAIN_MAX_S
        final_st = "cancelling"
        while time.perf_counter() < drain_end:
            cur = _http_read_json(f"{base}/v1/images/jobs/{jid}", timeout_s=HTTP_TIMEOUT_S)
            final_st = str(cur.get("status") or "")
            if final_st in ("cancelled", "done", "failed"):
                break
            time.sleep(POLL_SLEEP_S)
        cancel_s = time.perf_counter() - t_c0
        st_after, _ = c3._call_h6_pickle(h6_sock, "stat")
        dram_after = float(st_after.get("dram_free_mib_per_card") or 0.0)
        dram_loss = max(0.0, dram_before - dram_after)
        failures: list[str] = []
        if final_st != "cancelled":
            failures.append(f"image_cancel_status={final_st}")
        if dram_loss > DEFAULT_HOTSWAP_MAX_DRAM_DRIFT_MIB:
            failures.append(f"image_cancel_dram_loss={dram_loss:.1f}MiB")
        return {
            "passed": not failures,
            "cancel_s": round(cancel_s, ROUND_DIGITS),
            "dram_before_mib": round(dram_before, 1),
            "dram_after_mib": round(dram_after, 1),
            "dram_loss_mib": round(dram_loss, 1),
            "failures": failures,
        }

    def _video_api_cancel() -> dict[str, Any]:
        _cool_if_warm()
        base = video_api_url.rstrip("/")
        # 1. Start a 39f t2va job via :8197 /jobs and cancel it mid-flight
        req_c = urllib.request.Request(
            f"{base}/jobs",
            data=json.dumps(
                {
                    "mode": "t2va",
                    "profile": "bfp8_sparse",
                    "tier": tier,
                    "width": DEFAULT_W,
                    "height": DEFAULT_H,
                    "length": DEFAULT_REF2VA_FRAMES,
                    "seed": int(seed),
                    "positive_prompt": "Slow dolly across sunlit stone courtyard in golden breeze.",
                    "quality_gate": False,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        j_sub = _http_read_json(req_c, timeout_s=HTTP_TIMEOUT_S)
        jid = str(j_sub["job_id"])
        wait_end = time.perf_counter() + DEFAULT_CANCEL_POLL_TIMEOUT_S
        while time.perf_counter() < wait_end:
            st = _http_read_json(f"{base}/jobs/{jid}", timeout_s=HTTP_TIMEOUT_S)
            cur_st = str(st.get("status") or "")
            if cur_st in ("done", "failed", "cancelled"):
                break
            if cur_st == "running" and (int(st.get("step", 0)) >= 1 or st.get("stage") in ("Denoising DiT", "Encoding Conditioning")):
                break
            time.sleep(POLL_SLEEP_S)
        t_c0 = time.perf_counter()
        creq = urllib.request.Request(f"{base}/jobs/{jid}/cancel", data=b"{}", headers={"Content-Type": "application/json"})
        _http_read_bytes(creq, timeout_s=HTTP_TIMEOUT_S)
        drain_end = time.perf_counter() + DEFAULT_CANCEL_DRAIN_MAX_S
        final_st = "cancelling"
        while time.perf_counter() < drain_end:
            st = _http_read_json(f"{base}/jobs/{jid}", timeout_s=HTTP_TIMEOUT_S)
            final_st = str(st.get("status") or "")
            if final_st in ("cancelled", "done", "failed"):
                break
            time.sleep(POLL_SLEEP_S)
        cancel_s = time.perf_counter() - t_c0

        # 2. Immediate recovery 5f t2va job via :8197 /jobs -> /result
        t_r0 = time.perf_counter()
        req_r = urllib.request.Request(
            f"{base}/jobs",
            data=json.dumps(
                {
                    "mode": "t2va",
                    "profile": "bfp8_sparse",
                    "tier": tier,
                    "width": DEFAULT_W,
                    "height": DEFAULT_H,
                    "length": DEFAULT_CANCEL_RECOVERY_FRAMES,
                    "seed": int(seed) + 1,
                    "positive_prompt": "Calm waves at sunrise, 35mm cinema film.",
                    "quality_gate": False,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        rid = str(_http_read_json(req_r, timeout_s=HTTP_TIMEOUT_S)["job_id"])
        rec_end = time.perf_counter() + DEFAULT_CANCEL_RECOVERY_TIMEOUT_S
        rec_st = ""
        while time.perf_counter() < rec_end:
            rst = _http_read_json(f"{base}/jobs/{rid}", timeout_s=HTTP_TIMEOUT_S)
            rec_st = str(rst.get("status") or "")
            if rec_st in ("done", "failed", "cancelled"):
                break
            time.sleep(POLL_SLEEP_S)
        mp4_bytes = b""
        if rec_st == "done":
            mp4_bytes = _http_read_bytes(f"{base}/jobs/{rid}/result", timeout_s=HTTP_TIMEOUT_S)
        recovery_s = time.perf_counter() - t_r0
        leaked_api = len(list(comfy_input_dir.glob(f"{DEFAULT_VIDEO_API_TEMP_PREFIX}*"))) if comfy_input_dir.is_dir() else 0
        failures: list[str] = []
        if final_st != "cancelled":
            failures.append(f"cancel_status={final_st}")
        if rec_st != "done" or len(mp4_bytes) < 1024:
            failures.append(f"recovery_failed(status={rec_st},bytes={len(mp4_bytes)})")
        if leaked_api > 0:
            failures.append(f"leaked_h3api_inputs={leaked_api}")
        return {
            "passed": not failures,
            "cancel_s": round(cancel_s, ROUND_DIGITS),
            "recovery_s": round(recovery_s, ROUND_DIGITS),
            "recovery_bytes": len(mp4_bytes),
            "leaked_h3api_inputs": leaked_api,
            "failures": failures,
        }

    def _image_batch2() -> dict[str, Any]:
        _cool_if_warm()
        base = image_api_url.rstrip("/")
        payload = {
            "prompt": DEFAULT_IMAGE_BATCH2_PROMPT,
            "size": DEFAULT_IMAGE16_SIZE,
            "seed": int(seed),
            "num_inference_steps": DEFAULT_IMAGE16_STEPS,
            "n": DEFAULT_IMAGE_BATCH2_N,
        }
        t0 = time.perf_counter()
        sub = urllib.request.Request(
            f"{base}/v1/images/jobs",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        jid = str(_http_read_json(sub, timeout_s=HTTP_TIMEOUT_S)["job_id"])
        deadline = time.perf_counter() + float(job_timeout_s)
        st = ""
        while time.perf_counter() < deadline:
            cur = _http_read_json(f"{base}/v1/images/jobs/{jid}", timeout_s=HTTP_TIMEOUT_S)
            st = str(cur.get("status") or "")
            if st in ("done", "failed", "cancelled"):
                break
            time.sleep(POLL_SLEEP_S)
        if st != "done":
            if st not in ("failed", "cancelled"):
                try:
                    c_req = urllib.request.Request(
                        f"{base}/v1/images/jobs/{jid}/cancel",
                        data=b"{}",
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    _http_read_bytes(c_req, timeout_s=HTTP_TIMEOUT_S)
                except Exception:
                    pass
            return {"passed": False, "wall_s": round(time.perf_counter() - t0, ROUND_DIGITS), "failures": [f"image_batch2_status={st or 'timeout'}"]}
        resp = _http_read_json(f"{base}/v1/images/jobs/{jid}/result", timeout_s=HTTP_TIMEOUT_S)
        wall = time.perf_counter() - t0
        items = resp.get("data") or []
        p16s: list[float] = []
        p8s: list[float] = []
        raw_blobs: list[bytes] = []
        failures: list[str] = []
        if len(items) != DEFAULT_IMAGE_BATCH2_N:
            failures.append(f"expected_n={DEFAULT_IMAGE_BATCH2_N}_got={len(items)}")
        for idx_i, item in enumerate(items):
            raw_png = base64.b64decode(item["b64_json"])
            raw_blobs.append(raw_png)
            with Image.open(io.BytesIO(raw_png)) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            rep = fg.evaluate_frames(
                rgb[None, ...],
                thresholds=fg.GateThresholds(max_p16=DEFAULT_IMAGE16_MAX_P16, max_p8=DEFAULT_IMAGE16_MAX_P8),
            )
            p16s.append(round(rep.max_p16, ROUND_DIGITS))
            p8s.append(round(rep.max_p8, ROUND_DIGITS))
            if not rep.passed:
                failures.extend([f"img{idx_i}:{f}" for f in rep.failures])
        if len(raw_blobs) >= 2 and raw_blobs[0] == raw_blobs[1]:
            failures.append("batch_images_identical")
        return {
            "passed": not failures,
            "wall_s": round(wall, ROUND_DIGITS),
            "n": len(items),
            "max_p16": max(p16s) if p16s else 0.0,
            "max_p8": max(p8s) if p8s else 0.0,
            "failures": failures,
        }

    def _hw_safety() -> dict[str, Any]:
        import h3_weight_cache as wc

        p0 = wc.collect_passive_pcie_telemetry()
        if p0.get("pcie_links"):
            time.sleep(DEFAULT_HW_HEARTBEAT_SAMPLE_S)
            p1 = wc.collect_passive_pcie_telemetry()
            prev_p = p0
        else:
            p1 = p0
            prev_p = None
        aer_base = _load_aer_baseline(h6_sock)
        edac_info = wc.collect_edac_counts()
        ce_total = int(edac_info.get("ce_total", 0) or 0)
        base_ce = int(aer_base.get("edac_ce_total", ce_total) or 0) if isinstance(aer_base, dict) else ce_total
        ce_delta = max(0, ce_total - base_ce) if ce_total >= base_ce else ce_total
        exp_cards = DEFAULT_EXPECTED_CARDS if os.path.isdir("/sys/class/tenstorrent") else 0
        since_arg = gate_started_since or "15 minutes ago"
        return evaluate_hw_safety(
            temp_c=_max_bh_temp_c(),
            ue=_edac_ue_total(),
            a142=_journal_allocator_142_hits(since=since_arg),
            leaked=len(glob.glob(DEFAULT_STREAM_TMP_GLOB)),
            pcie=p1,
            prev_pcie=prev_p,
            aer_baseline=aer_base,
            edac_ce_delta=ce_delta,
            expected_cards=exp_cards,
        )

    return FamilyGateHooks(
        fl2va=_fl2va,
        hotswap=_hotswap,
        pristine_hifi4=_pristine_hifi4,
        ref2va=_ref2va,
        image16=_image16,
        video_api_cancel=_video_api_cancel,
        image_api_cancel=_image_api_cancel,
        image_batch2=_image_batch2,
        hw_safety=_hw_safety,
    )


def _format_pcie_links_compact(links: Any) -> str:
    if not isinstance(links, list) or not links:
        return "none"
    specs = []
    for item in links:
        if isinstance(item, dict):
            spd = str(item.get("current_link_speed") or item.get("speed") or item.get("cur_speed") or "?")
            wid = str(item.get("current_link_width") or item.get("width") or item.get("cur_width") or "?")
            specs.append(f"{spd} x{wid}" if not wid.startswith("x") else f"{spd} {wid}")
        else:
            specs.append(str(item))
    unique = sorted(set(specs))
    if len(unique) == 1:
        return f"{len(specs)}/{len(specs)} {unique[0]}"
    return f"{len(specs)} links ({', '.join(unique)})"


def format_family_gate_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# MiniMax H3-Family Hardware Regression Gate",
        "",
        f"**Overall:** {'PASS' if report.get('passed') else 'FAIL'}",
        "",
        "| Pillar | Status | Key Metrics | Failures |",
        "|---|---|---|---|",
    ]
    pillars = report.get("pillars") or {}
    for name in FAMILY_GATE_PILLARS:
        if name not in pillars:
            continue
        rec = pillars.get(name) or {}
        st = "PASS" if rec.get("passed") else "FAIL"
        metric_parts: list[str] = []
        for k, v in rec.items():
            if k in ("passed", "failures", "path", "timing"):
                continue
            if k == "pcie_links":
                metric_parts.append(f"pcie_links={_format_pcie_links_compact(v)}")
            else:
                metric_parts.append(f"{k}={v}")
        metrics = ", ".join(metric_parts)
        fails = "; ".join(rec.get("failures") or ()) or "-"
        lines.append(f"| `{name}` | **{st}** | {metrics} | {fails} |")
    lines.append("")
    return "\n".join(lines)


def _detect_ckpt_mode_from_stat(stat_hdr: dict[str, Any]) -> str | None:
    ck = str(stat_hdr.get("ckpt") or "").lower()
    if "ref2va" in ck:
        return "ref2va"
    if "fl2va" in ck:
        return "fl2va"
    return None


def run_h3_family_gate(
    *,
    out_dir: Path,
    hooks: FamilyGateHooks | None = None,
    comfy_url: str = DEFAULT_COMFY_URL,
    comfy_input_dir: Path = Path(DEFAULT_COMFY_INPUT_DIR),
    comfy_output_dir: Path = Path(DEFAULT_COMFY_OUTPUT_DIR),
    image_api_url: str = DEFAULT_IMAGE_API_URL,
    video_api_url: str = DEFAULT_VIDEO_API_URL,
    h6_sock: str = DEFAULT_H6_SOCK,
    tier: str = "fast48_pristine",
    profile: str = DEFAULT_LIVE_PROFILE,
    job_timeout_s: float = DEFAULT_JOB_TIMEOUT_S,
    frames: int = DEFAULT_FRAMES,
    ref2va_frames: int = DEFAULT_REF2VA_FRAMES,
    seed: int = DEFAULT_SEED,
    pillars: Sequence[str] | None = None,
    fail_fast: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Permanent 1-command H3-Family hardware regression gate (fl2va+audio, hot-swap, pristine_hifi4, ref2va, 16-ref 4MP, cancel, batch2, HW safety)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    selected_set: set[str] | None = None
    if pillars is not None:
        cleaned = [str(p).strip() for p in pillars if str(p).strip()]
        if not cleaned:
            raise ValueError(f"No family gate pillars selected; valid: {list(FAMILY_GATE_PILLARS)}")
        unknown = [p for p in cleaned if p not in FAMILY_GATE_PILLARS]
        if unknown:
            raise ValueError(f"Unknown family gate pillar(s): {unknown}; valid: {list(FAMILY_GATE_PILLARS)}")
        selected_set = set(cleaned)

    gate_started_since = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    active = hooks or _default_family_gate_hooks(
        out_dir=out_dir,
        comfy_url=comfy_url,
        comfy_input_dir=comfy_input_dir,
        comfy_output_dir=comfy_output_dir,
        image_api_url=image_api_url,
        video_api_url=video_api_url,
        h6_sock=h6_sock,
        tier=tier,
        profile=profile,
        job_timeout_s=job_timeout_s,
        frames=frames,
        ref2va_frames=ref2va_frames,
        seed=seed,
        gate_started_since=gate_started_since,
    )
    pillar_fns: list[tuple[str, Callable[[], dict[str, Any]]]] = [
        ("fl2va", active.fl2va),
        ("hotswap", active.hotswap),
    ]
    if active.pristine_hifi4 is not None:
        pillar_fns.append(("pristine_hifi4", active.pristine_hifi4))
    pillar_fns.extend([
        ("ref2va", active.ref2va),
        ("image16", active.image16),
    ])
    if active.video_api_cancel is not None:
        pillar_fns.append(("video_api_cancel", active.video_api_cancel))
    if active.image_api_cancel is not None:
        pillar_fns.append(("image_api_cancel", active.image_api_cancel))
    if active.image_batch2 is not None:
        pillar_fns.append(("image_batch2", active.image_batch2))
    pillar_fns.append(("hw_safety", active.hw_safety))
    if selected_set is not None:
        pillar_fns = [(pn, fn) for pn, fn in pillar_fns if pn in selected_set]
        if not pillar_fns:
            raise ValueError(f"Selected pillars {sorted(selected_set)} have no configured hooks to execute")

    initial_ckpt_mode: str | None = None
    initial_profile: str | None = None
    if hooks is None and os.path.exists(h6_sock):
        try:
            import h3_3card_nodes as c3

            st0, _ = c3._call_h6_pickle(h6_sock, "stat")
            initial_ckpt_mode = _detect_ckpt_mode_from_stat(st0)
            initial_profile = str(st0.get("profile") or "").strip() or None
        except Exception:
            initial_ckpt_mode = None
            initial_profile = None

    results: dict[str, dict[str, Any]] = {}
    failed: list[str] = []
    t0 = time.perf_counter()
    ckpt_restore_ok: bool | None = None
    profile_restore_ok: bool | None = None
    try:
        for pname, fn in pillar_fns:
            try:
                rec = dict(fn())
            except Exception as exc:
                rec = {"passed": False, "failures": [f"exception:{exc}"]}
            results[pname] = rec
            if not rec.get("passed"):
                failed.append(pname)
                if fail_fast:
                    break
    finally:
        if hooks is None and os.path.exists(h6_sock) and (initial_ckpt_mode is not None or initial_profile is not None):
            try:
                import h3_3card_nodes as c3

                st_end, _ = c3._call_h6_pickle(h6_sock, "stat")
                if initial_ckpt_mode is not None:
                    cur_mode = _detect_ckpt_mode_from_stat(st_end)
                    if cur_mode != initial_ckpt_mode:
                        sw_res, _ = c3._call_h6_pickle(h6_sock, "switch_ckpt", extra_hdr={"target": initial_ckpt_mode})
                        ckpt_restore_ok = bool(sw_res.get("ok"))
                    else:
                        ckpt_restore_ok = True
                if initial_profile is not None:
                    cur_prof = str(st_end.get("profile") or "").strip()
                    if cur_prof != initial_profile:
                        pr_res, _ = c3._call_h6_pickle(h6_sock, "set_profile", extra_hdr={"profile": initial_profile})
                        profile_restore_ok = bool(pr_res.get("ok"))
                    else:
                        profile_restore_ok = True
            except Exception as exc:
                if initial_ckpt_mode is not None and ckpt_restore_ok is None:
                    ckpt_restore_ok = False
                if initial_profile is not None and profile_restore_ok is None:
                    profile_restore_ok = False
                print(
                    f"[h3-family-gate] WARN: failed to restore initial state ({initial_ckpt_mode}/{initial_profile}): {exc}",
                    flush=True,
                )
            if ckpt_restore_ok is False:
                failed.append("ckpt_restore")
            if profile_restore_ok is False:
                failed.append("profile_restore")

    report = {
        "passed": not failed,
        "failed_pillars": failed,
        "ckpt_restore_ok": ckpt_restore_ok,
        "profile_restore_ok": profile_restore_ok,
        "total_wall_s": round(time.perf_counter() - t0, ROUND_DIGITS),
        "pillars": results,
    }
    _write_text_atomic(out_dir / "h3_family_gate.json", json.dumps(report, indent=2))
    _write_text_atomic(out_dir / "H3_FAMILY_GATE.md", format_family_gate_markdown(report))
    return (0 if not failed else 1), report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Permanent golden regression harness for MiniMax H3 Video + Image")
    ap.add_argument("--offline-compare", nargs=2, metavar=("GOLDEN_DIR", "CAND_DIR"), help="Compare matching files offline")
    ap.add_argument("--strict-complete", action="store_true", help="Fail --offline-compare when golden clips are missing in CAND_DIR")
    ap.add_argument("--live", action="store_true", help="Render canonical scenes live on ComfyUI")
    ap.add_argument("--h3-family-gate", action="store_true", help="Run 1-command H3-Family hardware regression gate")
    ap.add_argument("--pillars", default=None, help="Optional comma-separated subset of --h3-family-gate pillars to run")
    ap.add_argument("--fail-fast", action="store_true", help="Stop --h3-family-gate immediately after the first failed pillar")
    ap.add_argument("--scenes", default="S1_face,S2_wool_jacket,S3_anime_fight,S4_rope_at_sea,S5_night_torches,S6_fast_action")
    ap.add_argument("--tier", default="fast48_pristine")
    ap.add_argument("--profile", default=DEFAULT_LIVE_PROFILE, help="Precision profile for --live / --h3-family-gate")
    ap.add_argument("--job-timeout", type=float, default=DEFAULT_JOB_TIMEOUT_S, help="Per-job timeout seconds")
    ap.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    ap.add_argument("--ref2va-frames", type=int, default=DEFAULT_REF2VA_FRAMES)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--comfy-url", default=DEFAULT_COMFY_URL)
    ap.add_argument("--comfy-input-dir", default=DEFAULT_COMFY_INPUT_DIR)
    ap.add_argument("--comfy-output-dir", default=DEFAULT_COMFY_OUTPUT_DIR)
    ap.add_argument("--image-api-url", default=DEFAULT_IMAGE_API_URL)
    ap.add_argument("--video-api-url", default=DEFAULT_VIDEO_API_URL)
    ap.add_argument("--h6-sock", default=DEFAULT_H6_SOCK)
    ap.add_argument("--out", required=True, help="Output report directory")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    if args.offline_compare:
        rc, rep = run_offline_compare(
            Path(args.offline_compare[0]),
            Path(args.offline_compare[1]),
            out_dir,
            strict_complete=bool(args.strict_complete),
        )
        print(
            format_markdown_report(
                rep["pairs"],
                missing_in_cand=rep.get("missing_in_cand") or (),
                ok=rep.get("ok"),
            )
        )
        return rc
    if args.h3_family_gate:
        pillar_list = [p.strip() for p in args.pillars.split(",") if p.strip()] if args.pillars is not None else None
        rc, rep = run_h3_family_gate(
            out_dir=out_dir,
            comfy_url=args.comfy_url,
            comfy_input_dir=Path(args.comfy_input_dir),
            comfy_output_dir=Path(args.comfy_output_dir),
            image_api_url=args.image_api_url,
            video_api_url=args.video_api_url,
            h6_sock=args.h6_sock,
            tier=args.tier,
            profile=args.profile,
            job_timeout_s=float(args.job_timeout),
            frames=args.frames,
            ref2va_frames=args.ref2va_frames,
            seed=args.seed,
            pillars=pillar_list,
            fail_fast=bool(args.fail_fast),
        )
        print(format_family_gate_markdown(rep))
        return rc
    if args.live:
        scene_list = [s.strip() for s in args.scenes.split(",") if s.strip()]
        res = run_live_suite(
            scene_list,
            tier=args.tier,
            frames=args.frames,
            seed=args.seed,
            comfy_url=args.comfy_url,
            comfy_output_dir=Path(args.comfy_output_dir),
            out_dir=out_dir,
            profile=args.profile,
            job_timeout_s=float(args.job_timeout),
        )
        print(json.dumps(res, indent=2))
        return 0 if all(v.get("passed") for v in res.values()) else 1
    ap.error("Pass --offline-compare GOLDEN_DIR CAND_DIR, --live, or --h3-family-gate")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
