# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Pure sizing, PNG/JPEG/WebP codecs, quality gate, PDD math, tile stitch, and RoPE/AdaLN helpers for h3_image_engine."""

from __future__ import annotations

import glob
import hashlib
import io
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image, PngImagePlugin
import torch


class ImageJobCancelledError(RuntimeError):
    """Raised when an async image generation job is cancelled by the operator or tenant."""


class ImageStoreClosedError(RuntimeError):
    """Raised when submitting to an already shut-down _AsyncImageJobStore (HTTP 503)."""


def _passive_max_bh_temp_c(eng_mod: Any) -> float | None:
    mx: float | None = None
    for h in glob.glob("/sys/class/hwmon/hwmon*/name"):
        try:
            if Path(h).read_text(encoding="utf-8").strip() == "blackhole":
                tp = Path(h).parent / "temp1_input"
                if tp.is_file():
                    val = int(tp.read_text(encoding="utf-8").strip()) / eng_mod.MILLICELSIUS_DIV
                    mx = val if mx is None else max(mx, val)
        except OSError:
            pass
    return round(mx, eng_mod.TEMP_ROUND_DIGITS) if mx is not None else None


def _passive_edac_ue_total(eng_mod: Any) -> int:
    total = 0
    for p in glob.glob("/sys/devices/system/edac/mc/mc*/ue_count"):
        try:
            total += int(Path(p).read_text(encoding="utf-8").strip())
        except OSError:
            pass
    return total


def _raw_ref_digest(eng_mod: Any, pil_img, raw_bytes) -> bytes:
    """Compute a 128-bit BLAKE2b digest for one reference image (preferring raw encoded bytes when available)."""
    if raw_bytes is not None:
        return hashlib.blake2b(raw_bytes, digest_size=eng_mod.REF_HASH_BYTES).digest()
    rgb_src = pil_img if pil_img.mode == "RGB" else pil_img.convert("RGB")
    w_s, h_s = rgb_src.size
    h = hashlib.blake2b(digest_size=eng_mod.REF_HASH_BYTES)
    h.update(w_s.to_bytes(eng_mod.WH_LE_BYTES, "little") + h_s.to_bytes(eng_mod.WH_LE_BYTES, "little"))
    h.update(rgb_src.tobytes())
    return h.digest()


def size_short_edge(eng_mod: Any, width, height, low, high) -> tuple[int, int]:
    """Exact mirror of ComfyUI nodes_minimax_h3._size_short_edge, clamped safely to <= MAX_SIDE_PX and MAX_GENERATION_AREA."""
    w_i, h_i = int(width), int(height)
    short = min(w_i, h_i)
    if short <= 0:
        raise ValueError(f"image dimensions must be positive, got {width}x{height}")
    scale = min(max(short, int(low)), int(high)) / float(short)
    max_side_scale = min(eng_mod.MAX_SIDE_PX / float(w_i), eng_mod.MAX_SIDE_PX / float(h_i))
    max_area_scale = math.sqrt(float(eng_mod.MAX_GENERATION_AREA) / float(w_i * h_i))
    scale = min(scale, max_side_scale, max_area_scale)
    out_w = max(eng_mod.CANVAS_MULTIPLE, min(eng_mod.MAX_SIDE_PX, round(w_i * scale / eng_mod.CANVAS_MULTIPLE) * eng_mod.CANVAS_MULTIPLE))
    out_h = max(eng_mod.CANVAS_MULTIPLE, min(eng_mod.MAX_SIDE_PX, round(h_i * scale / eng_mod.CANVAS_MULTIPLE) * eng_mod.CANVAS_MULTIPLE))
    while out_w * out_h > eng_mod.MAX_GENERATION_AREA and (out_w > eng_mod.CANVAS_MULTIPLE or out_h > eng_mod.CANVAS_MULTIPLE):
        if out_w >= out_h and out_w > eng_mod.CANVAS_MULTIPLE:
            out_w -= eng_mod.CANVAS_MULTIPLE
        elif out_h > eng_mod.CANVAS_MULTIPLE:
            out_h -= eng_mod.CANVAS_MULTIPLE
        else:
            break
    return int(out_w), int(out_h)


def size_within_area(eng_mod: Any, width, height, max_pixels) -> tuple[int, int]:
    """Cap reference area to <= max_pixels (/32 snapped, min side >= VAE_TILE_SIZE) without upscaling large images."""
    w_i, h_i = int(width), int(height)
    if w_i <= 0 or h_i <= 0:
        raise ValueError(f"image dimensions must be positive, got {width}x{height}")
    scale = min(1.0, math.sqrt(float(max_pixels) / float(w_i * h_i)))
    out_w = max(eng_mod.VAE_TILE_SIZE, round(w_i * scale / eng_mod.CANVAS_MULTIPLE) * eng_mod.CANVAS_MULTIPLE)
    out_h = max(eng_mod.VAE_TILE_SIZE, round(h_i * scale / eng_mod.CANVAS_MULTIPLE) * eng_mod.CANVAS_MULTIPLE)
    return int(out_w), int(out_h)


def resolve_ref_target_wh(eng_mod: Any, width, height, n_refs, *, ref_max_short_edge) -> tuple[int, int]:
    """Choose target (W, H) for a reference image: 1..4 refs keep short-edge up to 2048; 5..16 refs cap area to 1 MP unless overridden."""
    eng_mod.validate_ref_count(n_refs)
    ov = int(ref_max_short_edge)
    if ov > 0:
        eff_max = eng_mod.resolve_ref_vae_max_short_edge(n_refs, ov)
        return eng_mod.size_short_edge(width, height, eng_mod.IMAGE_REF_SHORT_EDGE, eff_max)
    if int(n_refs) >= eng_mod.MULTIREF_COMPACT_THRESHOLD:
        return eng_mod.size_within_area(width, height, eng_mod.IMAGE_MULTIREF_MAX_AREA)
    return eng_mod.size_short_edge(width, height, eng_mod.IMAGE_REF_SHORT_EDGE, eng_mod.IMAGE_REF_VAE_MAX_SHORT_EDGE)


def resolve_generation_size(eng_mod: Any, size, *, fallback_size, min_generation_area) -> tuple[int, int, int, int]:
    """Parse 'WIDTHxHEIGHT', validate bounds (<=16.8 MP), and apply min_generation_area upscaling.

    Returns (gen_w, gen_h, target_w, target_h).
    """
    if not size:
        tw, th = fallback_size if fallback_size is not None else (eng_mod.DEFAULT_IMAGE_SIZE, eng_mod.DEFAULT_IMAGE_SIZE)
    else:
        parts = str(size).lower().strip().split("x")
        if len(parts) != 2:
            raise ValueError(f"size must be WIDTHxHEIGHT, got {size!r}")
        try:
            tw, th = int(parts[0]), int(parts[1])
        except ValueError as exc:
            raise ValueError(f"invalid size {size!r}") from exc
    if tw <= 0 or th <= 0 or tw > eng_mod.MAX_SIDE_PX or th > eng_mod.MAX_SIDE_PX:
        raise ValueError(f"size {tw}x{th} out of valid range [1..{eng_mod.MAX_SIDE_PX}]")
    if tw * th > eng_mod.MAX_GENERATION_AREA:
        raise ValueError(f"size {tw}x{th} ({tw * th} px) exceeds max area {eng_mod.MAX_GENERATION_AREA}")

    min_area = max(eng_mod.MIN_ALLOWED_AREA, min(eng_mod.MAX_GENERATION_AREA, int(min_generation_area)))
    if tw * th < min_area:
        scale = min(
            math.sqrt(min_area / float(tw * th)),
            eng_mod.MAX_SIDE_PX / float(tw),
            eng_mod.MAX_SIDE_PX / float(th),
        )
        gen_w = max(eng_mod.CANVAS_MULTIPLE, min(eng_mod.MAX_SIDE_PX, round(tw * scale / eng_mod.CANVAS_MULTIPLE) * eng_mod.CANVAS_MULTIPLE))
        gen_h = max(eng_mod.CANVAS_MULTIPLE, min(eng_mod.MAX_SIDE_PX, round(th * scale / eng_mod.CANVAS_MULTIPLE) * eng_mod.CANVAS_MULTIPLE))
        while gen_w * gen_h > eng_mod.MAX_GENERATION_AREA and (gen_w > eng_mod.CANVAS_MULTIPLE or gen_h > eng_mod.CANVAS_MULTIPLE):
            if gen_w >= gen_h and gen_w > eng_mod.CANVAS_MULTIPLE:
                gen_w -= eng_mod.CANVAS_MULTIPLE
            elif gen_h > eng_mod.CANVAS_MULTIPLE:
                gen_h -= eng_mod.CANVAS_MULTIPLE
            else:
                break
    else:
        gen_w = max(eng_mod.CANVAS_MULTIPLE, min(eng_mod.MAX_SIDE_PX, round(tw / eng_mod.CANVAS_MULTIPLE) * eng_mod.CANVAS_MULTIPLE))
        gen_h = max(eng_mod.CANVAS_MULTIPLE, min(eng_mod.MAX_SIDE_PX, round(th / eng_mod.CANVAS_MULTIPLE) * eng_mod.CANVAS_MULTIPLE))
        if gen_w * gen_h > eng_mod.MAX_GENERATION_AREA:
            gen_w = max(eng_mod.CANVAS_MULTIPLE, min(eng_mod.MAX_SIDE_PX, (tw // eng_mod.CANVAS_MULTIPLE) * eng_mod.CANVAS_MULTIPLE))
            gen_h = max(eng_mod.CANVAS_MULTIPLE, min(eng_mod.MAX_SIDE_PX, (th // eng_mod.CANVAS_MULTIPLE) * eng_mod.CANVAS_MULTIPLE))
    return int(gen_w), int(gen_h), int(tw), int(th)


def validate_ref_count(eng_mod: Any, n_refs) -> None:
    if int(n_refs) < 0 or int(n_refs) > eng_mod.MAX_REF_IMAGES:
        raise ValueError(f"MiniMax-H3-Image supports 0..{eng_mod.MAX_REF_IMAGES} reference images, got {n_refs}")


def _passive_pcie_and_nvme_telemetry(eng_mod: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    try:
        import h3_weight_cache as wc

        return wc.collect_passive_pcie_telemetry(), wc.summarize_ref_nvme_cache()
    except Exception as exc:
        print(f"[h3-image-http] WARN: passive telemetry helper unavailable ({exc})", flush=True)
        return (
            {
                "pcie_links": [],
                "degraded_links": 0,
                "aer_cor_total": 0,
                "aer_nonfatal_total": 0,
                "fan_rpms": {},
            },
            {"root": "", "entries": 0, "bytes": 0, "by_namespace": {}},
        )


def _sanitize_png_text_value(eng_mod: Any, raw, max_chars) -> str:
    cleaned = str(raw).replace("\x00", "")[:max_chars]
    return cleaned.encode("latin-1", errors="replace").decode("latin-1")


def _sanitize_png_text_keyword(eng_mod: Any, raw) -> str:
    lat = str(raw).encode("latin-1", errors="replace").decode("latin-1")
    lat = eng_mod._PNG_KW_BAD_CHARS_RE.sub(" ", lat)
    lat = eng_mod._PNG_KW_MULTI_SPACE_RE.sub(" ", lat).strip()
    out_chars: list[str] = []
    utf8_len = 0
    for ch in lat:
        cb = len(ch.encode("utf-8"))
        if utf8_len + cb > eng_mod.PNG_META_MAX_KEY_LEN:
            break
        out_chars.append(ch)
        utf8_len += cb
    return "".join(out_chars).strip()


def _sanitize_png_text_chunks(eng_mod: Any, text_chunks) -> list[tuple[str, str]]:
    if not text_chunks:
        return []
    out: list[tuple[str, str]] = []
    for k, v in list(text_chunks)[:eng_mod.PNG_META_MAX_CHUNKS]:
        ks = eng_mod._sanitize_png_text_keyword(k)
        if ks:
            out.append((ks, eng_mod._sanitize_png_text_value(v)))
    return out


def build_png_metadata_chunks(eng_mod: Any, *, prompt, seed, size, steps, n_refs, model) -> list[tuple[str, str]]:
    """Build PNG tEXt provenance metadata chunks (key/value + compact JSON, strict Latin-1 & length bounds)."""
    prompt_s = eng_mod._sanitize_png_text_value(prompt, max_chars=eng_mod.PNG_META_MAX_PROMPT_CHARS)
    size_s = eng_mod._sanitize_png_text_value(size, max_chars=eng_mod.PNG_META_MAX_SIZE_CHARS)
    model_s = eng_mod._sanitize_png_text_value(model, max_chars=eng_mod.PNG_META_MAX_MODEL_CHARS)
    meta_obj = {
        "model": model_s,
        "prompt": prompt_s,
        "seed": int(seed),
        "size": size_s,
        "steps": int(steps),
        "n_refs": int(n_refs),
    }
    return [
        ("model", model_s),
        ("prompt", prompt_s),
        ("seed", str(int(seed))),
        ("size", size_s),
        ("steps", str(int(steps))),
        ("n_refs", str(int(n_refs))),
        ("minimax_h3", eng_mod._sanitize_png_text_value(json.dumps(meta_obj, separators=(",", ":")))),
    ]


def _parse_strict_int(eng_mod: Any, raw, default, label) -> int:
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        return int(default)
    if isinstance(raw, bool):
        raise ValueError(f"Invalid {label}: expected integer, got bool {raw!r}")
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {label}: {raw!r}") from exc


def validate_pdd_steps(eng_mod: Any, steps) -> int:
    if isinstance(steps, bool):
        raise ValueError(f"num_inference_steps must be an integer, got bool {steps!r}")
    val = int(steps)
    if val < eng_mod.MIN_PDD_STEPS or val > eng_mod.MAX_PDD_STEPS:
        raise ValueError(f"num_inference_steps must be in [{eng_mod.MIN_PDD_STEPS}..{eng_mod.MAX_PDD_STEPS}], got {val}")
    return val


def resolve_ref_vae_max_short_edge(eng_mod: Any, n_refs, override) -> int:
    """Adaptive VAE ref short-edge cap: 2048px for 1..4 refs, 1024px for 5..16 refs (override 0 = auto)."""
    eng_mod.validate_ref_count(n_refs)
    ov = int(override)
    if ov == 0:
        return eng_mod.IMAGE_REF_VAE_MAX_SHORT_EDGE if int(n_refs) < eng_mod.MULTIREF_COMPACT_THRESHOLD else eng_mod.IMAGE_REF_SHORT_EDGE
    if ov < eng_mod.MIN_REF_SHORT_EDGE or ov > eng_mod.IMAGE_REF_VAE_MAX_SHORT_EDGE:
        raise ValueError(
            f"ref_max_short_edge must be 0 or in [{eng_mod.MIN_REF_SHORT_EDGE}, {eng_mod.IMAGE_REF_VAE_MAX_SHORT_EDGE}], got {override!r}"
        )
    return ov


def validate_batch_count(eng_mod: Any, n) -> int:
    if isinstance(n, bool):
        raise ValueError(f"n must be an integer in [{eng_mod.MIN_BATCH_COUNT}..{eng_mod.MAX_BATCH_COUNT}], got bool {n!r}")
    try:
        val = int(n)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid n={n!r}; expected integer in [{eng_mod.MIN_BATCH_COUNT}..{eng_mod.MAX_BATCH_COUNT}]") from exc
    if val < eng_mod.MIN_BATCH_COUNT or val > eng_mod.MAX_BATCH_COUNT:
        raise ValueError(f"n must be in [{eng_mod.MIN_BATCH_COUNT}..{eng_mod.MAX_BATCH_COUNT}], got {val}")
    return val


def validate_quality_gate_retries(eng_mod: Any, max_retries) -> int:
    val = int(max_retries)
    if val < 0 or val > eng_mod.MAX_QUALITY_GATE_RETRIES:
        raise ValueError(f"max_retries must be in [0, {eng_mod.MAX_QUALITY_GATE_RETRIES}], got {max_retries!r}")
    return val


def validate_output_format(eng_mod: Any, raw) -> str:
    """Validate optional output_format strictly against {'png', 'webp', 'jpeg'} (default 'png')."""
    if raw is None:
        return eng_mod.DEFAULT_OUTPUT_FORMAT
    if isinstance(raw, bool) or not isinstance(raw, str):
        raise ValueError(f"output_format must be one of {sorted(eng_mod.VALID_OUTPUT_FORMATS)}, got {raw!r}")
    clean = raw.strip().lower()
    if not clean:
        return eng_mod.DEFAULT_OUTPUT_FORMAT
    if clean not in eng_mod.VALID_OUTPUT_FORMATS:
        raise ValueError(f"output_format must be one of {sorted(eng_mod.VALID_OUTPUT_FORMATS)}, got {raw!r}")
    return clean


def validate_output_quality(eng_mod: Any, raw) -> int:
    """Validate optional output_quality strictly as a non-bool int in [50..100] (default 95)."""
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        return eng_mod.DEFAULT_OUTPUT_QUALITY
    if isinstance(raw, (bool, float)):
        raise ValueError(
            f"output_quality must be an integer in [{eng_mod.MIN_OUTPUT_QUALITY}..{eng_mod.MAX_OUTPUT_QUALITY}], got {raw!r}"
        )
    try:
        val = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"output_quality must be an integer in [{eng_mod.MIN_OUTPUT_QUALITY}..{eng_mod.MAX_OUTPUT_QUALITY}], got {raw!r}"
        ) from exc
    if val < eng_mod.MIN_OUTPUT_QUALITY or val > eng_mod.MAX_OUTPUT_QUALITY:
        raise ValueError(
            f"output_quality must be in [{eng_mod.MIN_OUTPUT_QUALITY}..{eng_mod.MAX_OUTPUT_QUALITY}], got {val}"
        )
    return val


def _normalize_pil_to_rgb(eng_mod: Any, img) -> Image.Image:
    """Normalize any PIL mode (incl. I;16, I, F HDR, RGBA/LA/PA/transparency) to crisp 8-bit RGB."""
    mode = img.mode
    if mode == "RGB" and "transparency" not in img.info:
        return img
    if mode in ("I;16", "I;16L", "I;16B", "I;16N"):
        arr16 = np.asarray(img, dtype=np.float32)
        u8 = np.clip(np.rint(arr16 * (eng_mod.PIXEL_U8_MAX / eng_mod.UINT16_MAX_F32)), 0.0, eng_mod.PIXEL_U8_MAX).astype(np.uint8)
        return Image.fromarray(np.stack((u8, u8, u8), axis=-1), mode="RGB")
    if mode == "I":
        arr_i = np.asarray(img, dtype=np.float32)
        hi = float(np.max(arr_i)) if arr_i.size else 0.0
        lo = float(np.min(arr_i)) if arr_i.size else 0.0
        if lo >= 0.0 and hi <= eng_mod.UINT16_MAX_F32 and hi > eng_mod.PIXEL_U8_MAX:
            u8 = np.clip(np.rint(arr_i * (eng_mod.PIXEL_U8_MAX / eng_mod.UINT16_MAX_F32)), 0.0, eng_mod.PIXEL_U8_MAX).astype(np.uint8)
        elif hi > lo and (hi > eng_mod.PIXEL_U8_MAX or lo < 0.0):
            u8 = np.clip(np.rint((arr_i - lo) * (eng_mod.PIXEL_U8_MAX / (hi - lo))), 0.0, eng_mod.PIXEL_U8_MAX).astype(np.uint8)
        else:
            u8 = np.clip(np.rint(arr_i), 0.0, eng_mod.PIXEL_U8_MAX).astype(np.uint8)
        return Image.fromarray(np.stack((u8, u8, u8), axis=-1), mode="RGB")
    if mode == "F":
        arr_f = np.asarray(img, dtype=np.float32)
        arr_f = np.nan_to_num(arr_f, nan=0.0, posinf=1.0, neginf=0.0)
        hi = float(np.max(arr_f)) if arr_f.size else 0.0
        lo = float(np.min(arr_f)) if arr_f.size else 0.0
        if lo >= 0.0 and hi <= 1.0:
            u8 = np.clip(np.rint(arr_f * eng_mod.PIXEL_U8_MAX), 0.0, eng_mod.PIXEL_U8_MAX).astype(np.uint8)
        else:
            u8 = np.clip(np.rint(arr_f), 0.0, eng_mod.PIXEL_U8_MAX).astype(np.uint8)
        return Image.fromarray(np.stack((u8, u8, u8), axis=-1), mode="RGB")
    if mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, eng_mod.WHITE_BG_RGBA)
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return img.convert("RGB")


def _image_gate_rank(eng_mod: Any, rep) -> tuple[int, float]:
    """Rank failed image-gate candidates: penalize non-finite/blank collapse first, then worst normalized p16/p8."""
    fails = list(getattr(rep, "failures", ()) or ())
    catastrophic = 1 if any(
        str(f).startswith(("non_finite", "flat_frame_collapse", "empty_")) for f in fails
    ) else 0
    p16_r = float(getattr(rep, "max_p16", 0.0)) / eng_mod.IMAGE_GATE_MAX_P16
    p8_r = float(getattr(rep, "max_p8", 0.0)) / eng_mod.IMAGE_GATE_MAX_P8
    worst_r = max(p16_r, p8_r)
    if not math.isfinite(worst_r):
        catastrophic = 1
        worst_r = float("inf")
    return (catastrophic, worst_r)


def run_image_with_quality_gate(eng_mod: Any, render_fn, *, initial_seed, max_retries) -> tuple[bytes, dict[str, Any]]:
    """Run MiniMax-H3-Image render with per-frame dot/artifact gate + deterministic seed retries."""
    import h3_frame_gate as fg

    retries = eng_mod.validate_quality_gate_retries(max_retries)
    img_thresholds = fg.GateThresholds(max_p16=eng_mod.IMAGE_GATE_MAX_P16, max_p8=eng_mod.IMAGE_GATE_MAX_P8)
    attempts: list[dict[str, Any]] = []
    best_png = b""
    best_timing: dict[str, Any] = {}
    best_att: dict[str, Any] | None = None
    best_rank: tuple[int, float] = (2, float("inf"))
    for idx in range(retries + 1):
        seed_i = fg.derive_retry_seed(int(initial_seed), idx)
        png_bytes, rgb_u8, timing = render_fn(seed_i)
        rep = fg.evaluate_frames(rgb_u8[None, ...], thresholds=img_thresholds)
        p16_f = float(rep.max_p16)
        rank = eng_mod._image_gate_rank(rep)
        att = {
            "attempt": idx + 1,
            "seed": seed_i,
            "passed": bool(rep.passed),
            "max_p16": round(p16_f, eng_mod.ROUND_TIMING_DIGITS),
            "max_p8": round(float(rep.max_p8), eng_mod.ROUND_TIMING_DIGITS),
            "failures": list(rep.failures),
        }
        attempts.append(att)
        if rank < best_rank or not best_png:
            best_rank = rank
            best_png, best_timing, best_att = png_bytes, timing, att
        if rep.passed:
            timing["quality_gate"] = {
                "enabled": True,
                "passed": True,
                "attempts": len(attempts),
                "chosen_seed": seed_i,
                "effective_seed": seed_i,
                "max_p16": att["max_p16"],
                "max_p8": att["max_p8"],
                "failures": [],
                "history": attempts,
            }
            return png_bytes, timing

    rep_att = best_att if best_att is not None else (attempts[-1] if attempts else None)
    best_timing["quality_gate"] = {
        "enabled": True,
        "passed": False,
        "attempts": len(attempts),
        "chosen_seed": None,
        "effective_seed": int(rep_att["seed"]) if rep_att is not None else int(initial_seed),
        "max_p16": rep_att["max_p16"] if rep_att is not None else 0.0,
        "max_p8": rep_att["max_p8"] if rep_att is not None else 0.0,
        "failures": list(rep_att["failures"]) if rep_att is not None else ["unknown"],
        "history": attempts,
    }
    return best_png, best_timing


def pdd_euler_step(eng_mod: Any, x, model_output, sigma, sigma_next) -> torch.Tensor:
    """Exact CONST flow-matching Euler step matching ComfyUI ModelSamplingDiscreteFlow + CONST.

    In ComfyUI CONST: denoised = x - sigma * model_output -> d = (x - denoised)/sigma = model_output,
    so x_next = x + (sigma_next - sigma) * model_output.
    """
    return x + (float(sigma_next) - float(sigma)) * model_output


def validate_denoise(eng_mod: Any, denoise) -> float:
    """Validate Rectified-Flow denoise strength in [MIN_DENOISE, MAX_DENOISE] (rejects bool/NaN/Inf/<=0)."""
    if denoise is None:
        return eng_mod.MAX_DENOISE
    if isinstance(denoise, bool):
        raise ValueError(f"denoise must be a float in [{eng_mod.MIN_DENOISE}, {eng_mod.MAX_DENOISE}], got {denoise!r}")
    try:
        d = float(denoise)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"denoise must be a float in [{eng_mod.MIN_DENOISE}, {eng_mod.MAX_DENOISE}], got {denoise!r}") from exc
    if not math.isfinite(d) or d < eng_mod.MIN_DENOISE or d > eng_mod.MAX_DENOISE:
        raise ValueError(f"denoise must be finite in [{eng_mod.MIN_DENOISE}, {eng_mod.MAX_DENOISE}], got {denoise!r}")
    return d


def build_denoise_sigmas(eng_mod: Any, full_sigmas, denoise) -> tuple[float, ...]:
    """Slice a decreasing PDD sigma schedule for partial Rectified-Flow denoising (compatible with resolve_pdd_head_interval)."""
    d = eng_mod.validate_denoise(denoise)
    base = tuple(float(s) for s in full_sigmas)
    if len(base) < 2:
        raise ValueError(f"full_sigmas must have at least 2 knots, got {full_sigmas!r}")
    if d >= eng_mod.MAX_DENOISE:
        return base
    tail = [s for s in base if s < d - eng_mod.DENOISE_KNOT_MIN_GAP]
    if not tail or tail[-1] != 0.0:
        tail.append(0.0)
    return (d, *tail)


def split_vae_tiles(eng_mod: Any, input_len, tile_size, tile_overlap_min, vae_ratio) -> tuple[list[int], list[int], list[int]]:
    """Exact mirror of ComfyUI MiniMaxH3VideoVAE.split_tiles."""
    if tile_size >= input_len:
        return [0], [input_len], []
    n_tiles = math.ceil(input_len / tile_size)
    while True:
        overlaps = [tile_overlap_min] * (n_tiles - 1)
        remaining = tile_size * n_tiles - sum(overlaps) - input_len
        if remaining < 0:
            n_tiles += 1
        else:
            break
    remaining_units = remaining // vae_ratio
    for i in range(remaining_units):
        overlaps[i % (n_tiles - 1)] += vae_ratio
    starts = [0]
    for i in range(n_tiles - 1):
        starts.append(starts[-1] + tile_size - overlaps[i])
    return starts, [tile_size] * n_tiles, overlaps


def patchify_image(eng_mod: Any, latent) -> torch.Tensor:
    """[1, 24, 1, H, W] -> [(H/2)*(W/2), 96] exact mirror of ComfyUI patchify_video."""
    b, c, t_full, h_full, w_full = latent.shape
    pt, ph, pw = eng_mod.PATCH_SIZE
    t, h, w = t_full // pt, h_full // ph, w_full // pw
    x = latent.reshape(b, c, t, pt, h, ph, w, pw)
    x = torch.einsum("nctrhpwq->nthwcrpq", x)
    return x.reshape(b * t * h * w, c * pt * ph * pw)


def unpatchify_image(eng_mod: Any, rows, lat_h, lat_w) -> torch.Tensor:
    """[(H/2)*(W/2), 96] -> [1, 24, 1, H, W] exact mirror of ComfyUI unpatchify_video."""
    pt, ph, pw = eng_mod.PATCH_SIZE
    h, w = lat_h // ph, lat_w // pw
    x = rows.reshape(1, 1, h, w, eng_mod.LATENT_CHANNELS, pt, ph, pw)
    x = torch.einsum("nthwcrpq->nctrhpwq", x)
    return x.reshape(1, eng_mod.LATENT_CHANNELS, pt, lat_h, lat_w)


def _axis_from_sqrt_area(eng_mod: Any, dim, patch, sqrt_area) -> torch.Tensor:
    ratio = dim / sqrt_area
    n = dim // patch
    return (torch.arange(n, dtype=torch.float64) * (ratio / n) + (1.0 - ratio) / 2.0) * eng_mod.FRAME_COORD_SCALE


def _frame_grid(eng_mod: Any, h, w) -> torch.Tensor:
    area = math.sqrt(h * w)
    hh, ww = torch.meshgrid(eng_mod._axis_from_sqrt_area(h, 2, area), eng_mod._axis_from_sqrt_area(w, 2, area), indexing="ij")
    return torch.stack([hh.reshape(-1), ww.reshape(-1)], dim=-1)


def build_image_packed_layout(eng_mod: Any, text_len, lat_h, lat_w, ref_shapes) -> tuple[list[tuple[int, int, str]], torch.Tensor, list[dict[str, Any]]]:
    """Exact mirror of ComfyUI PackedLayout for MiniMaxH3ImageModel ([text | ref_img* | video])."""
    segments: list[tuple[int, int, str]] = [(0, text_len, "text")]
    ref_meta: list[dict[str, Any]] = [{"start": 0, "end": text_len, "role": "text"}]
    g_txt = torch.zeros(text_len, eng_mod.POS_AXES, dtype=torch.float64)
    g_txt[:, 0] = torch.arange(text_len, dtype=torch.float64)
    pos_list: list[torch.Tensor] = [g_txt]
    row = text_len
    cursor = float(text_len)

    for rh, rw in ref_shapes or ():
        r_frame = eng_mod._frame_grid(rh, rw)
        n = int(r_frame.shape[0])
        g = torch.empty(n, eng_mod.POS_AXES, dtype=torch.float64)
        g[:, 0] = cursor
        g[:, 1:] = r_frame
        segments.append((row, row + n, "ref_img"))
        ref_meta.append({"start": row, "end": row + n, "role": "ref_image", "latent_t": 1})
        pos_list.append(g)
        row += n
        cursor += 1.0

    t_frame = eng_mod._frame_grid(lat_h, lat_w)
    n_t = int(t_frame.shape[0])
    g_t = torch.empty(n_t, eng_mod.POS_AXES, dtype=torch.float64)
    g_t[:, 0] = cursor
    g_t[:, 1:] = t_frame
    segments.append((row, row + n_t, "video"))
    ref_meta.append({"start": row, "end": row + n_t, "role": "video"})
    pos_list.append(g_t)
    return segments, torch.cat(pos_list, dim=0), ref_meta


def build_dit_rope_table(eng_mod: Any, position_ids, inv_freq) -> torch.Tensor:
    """Exact mirror of ComfyUI MiniMaxH3Model.rope_freqs + rope_rotation_table -> [1, S, 1, 48, 2, 2]."""
    pos = position_ids.to(torch.float32)
    per_axis = pos.unsqueeze(-1) * inv_freq.float().view(1, 1, -1)
    t_f, h_f, w_f = per_axis.unbind(dim=1)
    half = torch.cat((t_f, h_f, w_f), dim=-1)  # [S, 48]
    c = torch.cos(half)
    s = torch.sin(half)
    return torch.stack([c, -s, s, c], dim=-1).reshape(1, int(pos.shape[0]), 1, int(half.shape[-1]), 2, 2)


def build_image_vae_2d_rope(eng_mod: Any, lat_h, lat_w) -> torch.Tensor:
    """Exact mirror of ComfyUI MiniMaxH3ImageVAE.decoder.pos_embed -> [1, H*W + 5, 1, 16, 2, 2]."""
    coords_list = []
    for dim_size in (lat_h, lat_w):
        coords = (torch.arange(0.5, dim_size, dtype=torch.float32) / float(dim_size)) * 2.0 - 1.0
        coords_list.append(coords)
    grid = torch.stack(torch.meshgrid(*coords_list, indexing="ij"), dim=-1).flatten(0, 1).unsqueeze(0)
    suffix = torch.zeros((1, eng_mod.VAE_NUM_SUFFIX_TOKENS, eng_mod.VAE_ROPE_NDIM), dtype=torch.float32)
    ids = torch.cat([grid, suffix], dim=1)  # [1, S, 2]
    dim_rot = int(eng_mod.VAE_HEAD_DIM * eng_mod.ROPE_DIM_RATIO_VAE)
    inv_freq = 1.0 / (eng_mod.ROPE_THETA_VAE ** torch.arange(0, 1, 2 * eng_mod.VAE_ROPE_NDIM / dim_rot, dtype=torch.float32))
    angles = (eng_mod.ROPE_TWO_PI * ids[:, :, :, None] * inv_freq[None, None, None, :]).flatten(2, eng_mod.POS_AXES)  # [1, S, 16]
    c, s = torch.cos(angles), torch.sin(angles)
    return torch.stack([c, -s, s, c], dim=-1).reshape(1, int(ids.shape[1]), 1, int(angles.shape[-1]), 2, 2)


def build_mod_segments(eng_mod: Any, segments, t_row, seg_t, text_tags) -> list[tuple[int, int, int]]:
    """Exact mirror of ComfyUI MiniMaxH3ImageModel._forward mod_segments construction."""
    out: list[tuple[int, int, int]] = []
    for a, b, kind in segments:
        row_base = t_row[seg_t[kind]] * eng_mod.MOD_ROWS_PER_TIMESTEP
        if kind == "text" and text_tags is not None:
            tags = text_tags.view(-1).tolist()
            n_tok = b - a
            run_start = 0
            for i in range(1, n_tok + 1):
                if i == n_tok or tags[i] != tags[run_start]:
                    out.append((a + run_start, a + i, row_base + int(tags[run_start])))
                    run_start = i
        else:
            tag = eng_mod.SEG_TAG_TEXT if kind == "text" else eng_mod.SEG_TAG_VIDEO
            out.append((a, b, row_base + tag))
    return out


def interpolate_adaln_t(eng_mod: Any, adaln_t_table, unique_t) -> torch.Tensor:
    """Exact mirror of ComfyUI MiniMaxH3Model._time_embedding (use_adaln_curves=True)."""
    t_vals = torch.tensor(unique_t, dtype=torch.float32)
    n_grid = int(adaln_t_table.shape[0])
    pos = t_vals.clamp(0.0, 1.0) * (n_grid - 1)
    i0 = pos.floor().long().clamp(max=n_grid - 2)
    return torch.lerp(adaln_t_table[i0], adaln_t_table[i0 + 1], (pos - i0).unsqueeze(1))


def encode_png_fast(eng_mod: Any, rgb_u8, *, fast, text_chunks) -> bytes:
    """Encode HxWx3 uint8 RGB via Rust h3_fast_media fdeflate (15x faster) with optional lossless PNG tEXt chunks."""
    arr = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    h, w, _c = arr.shape
    sanitized = eng_mod._sanitize_png_text_chunks(text_chunks) or None
    fm = eng_mod._try_fast_media()
    if fm is not None and callable(getattr(fm, "encode_png_rgb_ptr", None)):
        if sanitized is None:
            return bytes(fm.encode_png_rgb_ptr(int(arr.ctypes.data), int(arr.nbytes), int(w), int(h), bool(fast)))
        try:
            return bytes(
                fm.encode_png_rgb_ptr(int(arr.ctypes.data), int(arr.nbytes), int(w), int(h), bool(fast), sanitized)
            )
        except TypeError:
            pass
    buf = io.BytesIO()
    pnginfo = None
    if sanitized:
        pnginfo = PngImagePlugin.PngInfo()
        for ks, vs in sanitized:
            pnginfo.add_text(ks, vs)
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG", compress_level=1 if fast else 6, pnginfo=pnginfo)
    return buf.getvalue()


def encode_image_output(eng_mod: Any, rgb_u8, *, output_format, output_quality, fast_png, text_chunks) -> bytes:
    """Encode HxWx3 uint8 RGB in lossless png (default, Rust fdeflate + tEXt), webp, or jpeg."""
    fmt = eng_mod.validate_output_format(output_format)
    qual = eng_mod.validate_output_quality(output_quality)
    if fmt == "png":
        return eng_mod.encode_png_fast(rgb_u8, fast=fast_png, text_chunks=text_chunks)
    arr = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    buf = io.BytesIO()
    exif_bytes: bytes | None = None
    if text_chunks:
        sanitized = eng_mod._sanitize_png_text_chunks(text_chunks)
        if sanitized:
            exif = Image.Exif()
            exif[eng_mod.EXIF_IMAGE_DESCRIPTION_TAG] = json.dumps(dict(sanitized), separators=(",", ":"))
            exif_bytes = exif.tobytes()
    save_kw: dict[str, Any] = {}
    if exif_bytes is not None:
        save_kw["exif"] = exif_bytes
    if fmt == "webp":
        Image.fromarray(arr, mode="RGB").save(buf, format="WEBP", quality=qual, method=eng_mod.WEBP_ENCODE_METHOD, **save_kw)
    else:
        subsampling = eng_mod.JPEG_SUBSAMPLING_444 if qual >= eng_mod.JPEG_HIGH_QUALITY_SUBSAMPLING_THRESH else eng_mod.JPEG_SUBSAMPLING_420
        Image.fromarray(arr, mode="RGB").save(
            buf, format="JPEG", quality=qual, optimize=True, subsampling=subsampling, **save_kw
        )
    return buf.getvalue()


def _pil_resize_rgb(eng_mod: Any, img, target_wh) -> Image.Image:
    rgb = eng_mod._normalize_pil_to_rgb(img)
    if rgb.size == target_wh:
        return rgb
    return rgb.resize(target_wh, Image.LANCZOS)


def _blend_axis(eng_mod: Any, a, b, overlap, dim) -> torch.Tensor:
    ov = min(int(a.shape[dim]), int(b.shape[dim]), int(overlap))
    pos = torch.arange(ov, dtype=b.dtype)
    wa = 1.0 - pos / float(ov)
    wb = pos / float(ov)
    shape = [1] * a.ndim
    shape[dim] = ov
    wa = wa.view(shape)
    wb = wb.view(shape)
    sa = [slice(None)] * a.ndim
    sa[dim] = slice(-ov, None)
    sb = [slice(None)] * b.ndim
    sb[dim] = slice(0, ov)
    blended = a[tuple(sa)] * wa + b[tuple(sb)] * wb
    if ov < b.shape[dim]:
        srest = [slice(None)] * b.ndim
        srest[dim] = slice(ov, None)
        return torch.cat([blended, b[tuple(srest)]], dim=dim)
    return blended


def _stitch_grid_2d_separable(eng_mod: Any, rows, y_overlap, x_overlap) -> torch.Tensor:
    """Separable 2D bilinear tile stitch: horizontal blend per row strip first, then vertical blend across strips."""
    n_rows = len(rows)
    n_cols = len(rows[0]) if n_rows else 0
    row_strips: list[torch.Tensor] = []
    for row in rows:
        res_row: list[torch.Tensor] = []
        for j, tile in enumerate(row):
            if j > 0 and x_overlap[j - 1] > 0:
                tile = eng_mod._blend_axis(row[j - 1], tile, x_overlap[j - 1], dim=-1)
            if j < n_cols - 1 and x_overlap[j] > 0:
                tile = tile[..., :, : -x_overlap[j]]
            res_row.append(tile)
        row_strips.append(torch.cat(res_row, dim=-1))
    res_rows: list[torch.Tensor] = []
    for i, strip in enumerate(row_strips):
        out_s = (
            eng_mod._blend_axis(row_strips[i - 1], strip, y_overlap[i - 1], dim=-2)
            if (i > 0 and y_overlap[i - 1] > 0)
            else strip
        )
        if i < n_rows - 1 and y_overlap[i] > 0:
            out_s = out_s[..., : -y_overlap[i], :]
        res_rows.append(out_s)
    return torch.cat(res_rows, dim=-2)


def stitch_image_vae_tiles(eng_mod: Any, outs_packed, y_idx, y_overlap, x_idx, x_overlap, height, width, tile_lat_hw, tile_lat_w) -> torch.Tensor:
    """Unpatchify + exact overlap-blend decoded Image VAE tiles -> [3, height, width] FP32 raw pixels."""
    tile_lh = int(tile_lat_hw)
    tile_lw = int(tile_lat_hw if tile_lat_w is None else tile_lat_w)
    n_rows, n_cols = len(y_idx), len(x_idx)
    n_tiles = n_rows * n_cols
    canvas = torch.empty((1, eng_mod.RGB_CHANNELS, 1, height, width), dtype=torch.float32)
    fm = eng_mod._try_fast_media()
    if (
        fm is not None
        and callable(getattr(fm, "unpatchify_and_stitch_ptr", None))
        and outs_packed.ndim == eng_mod.PACKED_TILES_NDIM
        and int(outs_packed.shape[0]) == n_tiles
        and outs_packed.dtype in (torch.bfloat16, torch.float32)
    ):
        outs_c = outs_packed if outs_packed.is_contiguous() else outs_packed.contiguous()
        fm.unpatchify_and_stitch_ptr(
            int(outs_c.data_ptr()),
            int(outs_c.numel() * outs_c.element_size()),
            int(canvas.data_ptr()),
            int(canvas.numel()),
            outs_c.dtype == torch.bfloat16,
            n_tiles,
            int(outs_c.shape[1]),
            1,
            tile_lh,
            tile_lw,
            eng_mod.RGB_CHANNELS,
            1,
            eng_mod.VAE_RATIO,
            eng_mod.VAE_RATIO,
            [int(v) for v in y_idx],
            [int(v) for v in y_overlap],
            [int(v) for v in x_idx],
            [int(v) for v in x_overlap],
            int(height),
            int(width),
        )
        return canvas[0, :, 0]

    # Exact separable 2D bilinear PyTorch fallback matching Rust unpatchify_and_stitch_impl
    rows = []
    for i in range(n_rows):
        row = []
        for j in range(n_cols):
            raw_t = outs_packed[i * n_cols + j, : tile_lh * tile_lw].float()
            tile = (
                raw_t.view(1, 1, tile_lh, tile_lw, eng_mod.RGB_CHANNELS, 1, eng_mod.VAE_RATIO, eng_mod.VAE_RATIO)
                .permute(*eng_mod.UNPATCH_PERMUTE_ORDER)
                .reshape(1, eng_mod.RGB_CHANNELS, 1, tile_lh * eng_mod.VAE_RATIO, tile_lw * eng_mod.VAE_RATIO)
            )
            row.append(tile)
        rows.append(row)
    return eng_mod._stitch_grid_2d_separable(rows, y_overlap, x_overlap)[0, :, 0]
