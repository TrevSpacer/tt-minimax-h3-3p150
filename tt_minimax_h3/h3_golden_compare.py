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
from dataclasses import dataclass
import glob
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Sequence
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
DEFAULT_MIN_DETAIL_RATIO = 0.90
DEFAULT_CROP_PX = 192
DEFAULT_ZOOM_FACTOR = 3
STRIP_HEADER_PX = 26
STRIP_LABEL_PAD_X = 8
STRIP_LABEL_PAD_Y = 5
STRIP_BG_RGB = (16, 16, 16)
STRIP_FG_RGB = (240, 240, 240)
ROUND_DIGITS = 3
MEDIA_EXTENSIONS = frozenset({".mp4", ".png", ".jpg", ".jpeg", ".webp"})
DEFAULT_COMFY_URL = os.environ.get("H3_COMFY_URL", "http://127.0.0.1:8188")
DEFAULT_COMFY_OUTPUT_DIR = os.environ.get("H3_COMFY_OUTPUT_DIR", "/tmp/h3_comfy_output")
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
BEAT_FRACTIONS = (0.0, 0.33, 0.67, 1.0)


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
    min_detail_ratio: float = DEFAULT_MIN_DETAIL_RATIO,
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

    delta_p16 = c_p16 - g_p16
    delta_p8 = c_p8 - g_p8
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
    if delta_p16 > float(max_p16_regression):
        reasons.append(f"p16_regression(+{delta_p16:.3f} > +{max_p16_regression:.2f}: {g_p16:.2f} -> {c_p16:.2f})")
    if delta_p8 > float(max_p8_regression):
        reasons.append(f"p8_regression(+{delta_p8:.3f} > +{max_p8_regression:.2f}: {g_p8:.2f} -> {c_p8:.2f})")
    if detail_ratio < float(min_detail_ratio):
        reasons.append(f"detail_regression(ratio={detail_ratio:.3f} < {min_detail_ratio:.2f}: {g_det:.3f} -> {c_det:.3f})")

    return {
        "regressed": bool(reasons),
        "regression_reasons": reasons,
        "delta_p16": round(delta_p16, ROUND_DIGITS),
        "delta_p8": round(delta_p8, ROUND_DIGITS),
        "detail_ratio": round(detail_ratio, ROUND_DIGITS),
        "speedup_x": round(speedup_x, ROUND_DIGITS) if speedup_x is not None else None,
    }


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
    h, w = int(golden_frames.shape[1]), int(golden_frames.shape[2])
    cw = min(int(crop_px), w)
    ch = min(int(crop_px), h)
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


def format_markdown_report(pairs: Sequence[dict[str, Any]]) -> str:
    lines = [
        "# MiniMax H3 Golden Regression Report",
        "",
        "| Clip | Golden `p16/p8` | Candidate `p16/p8` | `det3f` Ratio | Speedup | Status |",
        "|---|---:|---:|---:|---:|---|",
    ]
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


def run_offline_compare(golden_dir: Path, cand_dir: Path, out_dir: Path) -> tuple[int, dict[str, Any]]:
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
    common = sorted(set(gold_map.keys()) & set(cand_map.keys()))
    if not common:
        raise ValueError(f"No matching media files found between {golden_dir} and {cand_dir}")

    pairs: list[dict[str, Any]] = []
    any_regressed = False
    for fname in common:
        g_rep, g_fr = fg.evaluate_media_file(gold_map[fname])
        c_rep, c_fr = fg.evaluate_media_file(cand_map[fname])
        g_sum = g_rep.to_summary_dict()
        c_sum = c_rep.to_summary_dict()
        cmp = compare_against_golden(c_sum, g_sum)
        any_regressed = any_regressed or bool(cmp["regressed"])

        n_fr = min(int(g_fr.shape[0]), int(c_fr.shape[0]))
        if n_fr <= 1:
            idxs = [0]
        else:
            idxs = sorted({int(round(frac * (n_fr - 1))) for frac in BEAT_FRACTIONS} | {int(c_rep.worst_p16_frame)})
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

    report = {"ok": not any_regressed, "count": len(pairs), "pairs": pairs}
    (out_dir / "golden_compare.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "GOLDEN_COMPARE.md").write_text(format_markdown_report(pairs), encoding="utf-8")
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
            "profile": "bfp8_sparse",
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
            f"{base}/prompt",
            data=json.dumps({"prompt": graph}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        pid = json.loads(urllib.request.urlopen(post, timeout=HTTP_TIMEOUT_S).read())["prompt_id"]
        deadline = time.perf_counter() + float(job_timeout_s)
        entry = None
        while time.perf_counter() < deadline:
            hist = json.loads(
                urllib.request.urlopen(
                    f"{base}/history/{urllib.parse.quote(str(pid))}",
                    timeout=HTTP_TIMEOUT_S,
                ).read()
            )
            if pid in hist:
                entry = hist[pid]
                break
            time.sleep(POLL_SLEEP_S)
        if entry is None:
            raise TimeoutError(f"Live golden render timed out after {job_timeout_s:.0f}s for {sc_name} (pid={pid})")
        wall = time.perf_counter() - t0
        if entry.get("status", {}).get("status_str") != "success":
            raise RuntimeError(f"Live golden render failed for {sc_name}: {entry.get('status')}")
        meta = (entry["outputs"]["11"].get("images") or entry["outputs"]["11"].get("videos"))[0]
        base_out = comfy_output_dir.resolve()
        src = (base_out / str(meta.get("subfolder") or "") / str(meta["filename"])).resolve()
        if not src.is_relative_to(base_out):
            raise ValueError(f"ComfyUI output path escapes base output dir: {src}")
        dst = out_dir / f"{frames}f_{sc_name}.mp4"
        shutil.copy2(src, dst)
        try:
            src.unlink()
        except OSError:
            pass
        rep, _fr = fg.evaluate_media_file(dst)
        rec = rep.to_summary_dict()
        rec["wall_s"] = round(wall, ROUND_DIGITS)
        rec["path"] = str(dst)
        rendered[sc_name] = rec
    (out_dir / "live_results.json").write_text(json.dumps(rendered, indent=2), encoding="utf-8")
    return rendered


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Permanent golden regression harness for MiniMax H3 Video + Image")
    ap.add_argument("--offline-compare", nargs=2, metavar=("GOLDEN_DIR", "CAND_DIR"), help="Compare matching files offline")
    ap.add_argument("--live", action="store_true", help="Render canonical scenes live on ComfyUI")
    ap.add_argument("--scenes", default="S1_face,S2_wool_jacket,S3_anime_fight,S4_rope_at_sea,S5_night_torches,S6_fast_action")
    ap.add_argument("--tier", default="fast48_pristine")
    ap.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--comfy-url", default=DEFAULT_COMFY_URL)
    ap.add_argument("--comfy-output-dir", default=DEFAULT_COMFY_OUTPUT_DIR)
    ap.add_argument("--out", required=True, help="Output report directory")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    if args.offline_compare:
        rc, rep = run_offline_compare(Path(args.offline_compare[0]), Path(args.offline_compare[1]), out_dir)
        print(format_markdown_report(rep["pairs"]))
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
        )
        print(json.dumps(res, indent=2))
        return 0 if all(v.get("passed") for v in res.values()) else 1
    ap.error("Pass either --offline-compare GOLDEN_DIR CAND_DIR or --live")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
