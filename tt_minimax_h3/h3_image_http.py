# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible :8199 HTTP server, multipart/b64 parser, overlapped PNG batch pipeline, and job store for h3_image_engine."""

from __future__ import annotations

import base64
import binascii
from concurrent.futures import ThreadPoolExecutor
from email.parser import BytesParser
from email.policy import default as email_policy_default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
from typing import Any, Callable
import urllib.parse
import uuid

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import torch

_IMG_HTTP_DIR = str(Path(__file__).resolve().parent)
if _IMG_HTTP_DIR not in sys.path:
    sys.path.insert(0, _IMG_HTTP_DIR)
import h3_core_io as _core_io  # noqa: E402
from h3_image_codec import ImageJobCancelledError, ImageStoreClosedError  # noqa: E402


def _parse_multipart_form(eng_mod: Any, content_type, body) -> tuple[dict[str, str], list[bytes]]:
    """Parse multipart/form-data fields and repeated 'image' files using Python stdlib email.parser."""
    if "\r" in content_type or "\n" in content_type:
        raise ValueError("invalid Content-Type header")
    raw_msg = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
    msg = BytesParser(policy=email_policy_default).parsebytes(raw_msg)
    if not msg.is_multipart():
        raise ValueError("expected multipart/form-data body")
    fields: dict[str, str] = {}
    images: list[bytes] = []
    for part in msg.iter_parts():
        raw_name = part.get_param("name", header="content-disposition")
        if isinstance(raw_name, tuple):
            name = str(raw_name[-1]) if raw_name and raw_name[-1] is not None else ""
        else:
            name = str(raw_name) if raw_name else ""
        if not name:
            continue
        payload = part.get_payload(decode=True) or b""
        if name in ("image", "image[]") or name.startswith("image_"):
            images.append(payload)
        elif name == "init_image":
            fields["init_image_b64"] = base64.b64encode(payload).decode("ascii")
        else:
            fields[name] = payload.decode("utf-8", errors="replace")
    return fields, images


def _decode_image_bytes(eng_mod: Any, raw) -> Image.Image:
    try:
        with Image.open(io.BytesIO(raw)) as im:
            w, h = im.size
            if w <= 0 or h <= 0 or (w * h) > eng_mod.MAX_REF_INPUT_PIXELS:
                raise ValueError(f"reference image {w}x{h} ({w * h} pixels) exceeds max {eng_mod.MAX_REF_INPUT_PIXELS} pixels")
            im.load()
            im_t = ImageOps.exif_transpose(im)
            return eng_mod._normalize_pil_to_rgb(im_t)
    except ValueError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise ValueError(f"invalid reference image: {exc}") from exc


def _decode_b64_image_with_raw(eng_mod: Any, item) -> tuple[Image.Image, bytes]:
    s = item.strip()
    if s.startswith("data:") and "," in s:
        s = s.split(",", 1)[1]
    cleaned = "".join(s.split())
    if not cleaned:
        raise ValueError("empty base64 image payload")
    try:
        raw = base64.b64decode(cleaned, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError(f"invalid base64 image payload: {exc}") from exc
    return eng_mod._decode_image_bytes(raw), raw


def _normalize_image_model(eng_mod: Any, raw) -> str:
    """Validate and normalize untrusted LAN :8199 model field into VALID_IMAGE_MODELS."""
    if raw is None:
        return eng_mod.DEFAULT_IMAGE_MODEL
    if not isinstance(raw, str):
        raise ValueError("model must be a string")
    tok = raw.strip().lower().replace("-", "_")
    return eng_mod.IMAGE_MODEL_ALIASES.get(tok, eng_mod.DEFAULT_IMAGE_MODEL)


def _decode_b64_image(eng_mod: Any, item) -> Image.Image:
    return eng_mod._decode_b64_image_with_raw(item)[0]


def _parse_image_http_request(eng_mod: Any, ct, body, path) -> dict[str, Any]:
    """Validate and decode JSON or multipart/form-data image request (preserves raw ref bytes for per-ref BLAKE2b LRU)."""
    ref_imgs: list[Image.Image] = []
    raw_ref_bytes: list[bytes] = []
    init_img: Image.Image | None = None
    denoise = eng_mod.MAX_DENOISE

    if "multipart/form-data" in ct.lower():
        fields, img_blobs = eng_mod._parse_multipart_form(ct, body)
        eng_mod.validate_ref_count(len(img_blobs))
        if len(img_blobs) > 1:
            with ThreadPoolExecutor(max_workers=min(eng_mod.REF_PREP_WORKERS, len(img_blobs))) as pool:
                ref_imgs = list(pool.map(eng_mod._decode_image_bytes, img_blobs))
            raw_ref_bytes = list(img_blobs)
        else:
            for b in img_blobs:
                ref_imgs.append(eng_mod._decode_image_bytes(b))
                raw_ref_bytes.append(b)
        prompt = fields.get("prompt", "")
        size = fields.get("size") or None
        seed = eng_mod._parse_strict_int(fields.get("seed"), eng_mod.DEFAULT_SEED, "seed")
        steps_f = fields.get("num_inference_steps") or fields.get("steps")
        steps = eng_mod._parse_strict_int(steps_f, 0, "num_inference_steps") if steps_f else None
        min_area = eng_mod._parse_strict_int(fields.get("min_generation_area"), eng_mod.DEFAULT_MIN_GENERATION_AREA, "min_generation_area")
        ref_max_short = eng_mod._parse_strict_int(fields.get("ref_max_short_edge"), 0, "ref_max_short_edge")
        denoise = eng_mod.validate_denoise(fields.get("denoise")) if fields.get("denoise") not in (None, "") else eng_mod.MAX_DENOISE
        raw_init_f = fields.get("init_image_b64") or fields.get("init_image")
        if raw_init_f:
            init_img = eng_mod._decode_b64_image(str(raw_init_f))
        q_gate = str(fields.get("quality_gate", "false")).strip().lower() in ("1", "true", "yes", "on")
        q_retries = eng_mod._parse_strict_int(fields.get("max_retries"), eng_mod.MAX_QUALITY_GATE_RETRIES, "max_retries")
        batch_n = eng_mod.validate_batch_count(fields.get("n", str(eng_mod.DEFAULT_BATCH_COUNT)) or str(eng_mod.DEFAULT_BATCH_COUNT))
        embed_meta = str(fields.get("embed_metadata", "true")).strip().lower() not in ("0", "false", "no", "off")
        out_fmt = eng_mod.validate_output_format(fields.get("output_format"))
        out_qual = eng_mod.validate_output_quality(fields.get("output_quality"))
        raw_batch_id = fields.get("batch_id")
        raw_atomic_grp = fields.get("atomic_group")
        raw_model = fields.get("model")
    else:
        req = json.loads(body.decode("utf-8"))
        if not isinstance(req, dict):
            raise ValueError("JSON request body must be an object")
        prompt = str(req.get("prompt", ""))
        size = req.get("size") or None
        seed = eng_mod._parse_strict_int(req.get("seed"), eng_mod.DEFAULT_SEED, "seed")
        steps_raw = req.get("num_inference_steps")
        if steps_raw is None:
            steps_raw = req.get("steps")
        if isinstance(steps_raw, bool):
            raise ValueError(f"Invalid num_inference_steps: {steps_raw!r}")
        steps = eng_mod.validate_pdd_steps(steps_raw) if steps_raw is not None and str(steps_raw).strip() != "" else None
        min_area = eng_mod._parse_strict_int(req.get("min_generation_area"), eng_mod.DEFAULT_MIN_GENERATION_AREA, "min_generation_area")
        ref_max_short = eng_mod._parse_strict_int(req.get("ref_max_short_edge"), 0, "ref_max_short_edge")
        denoise = eng_mod.validate_denoise(req.get("denoise")) if req.get("denoise") is not None else eng_mod.MAX_DENOISE
        raw_init = req.get("init_image_b64")
        if raw_init is None:
            raw_init = req.get("init_image")
        if raw_init is not None:
            if not isinstance(raw_init, str):
                raise ValueError("init_image / init_image_b64 must be a base64 string")
            init_img = eng_mod._decode_b64_image(raw_init)
        raw_qg = req.get("quality_gate", False)
        if isinstance(raw_qg, str):
            q_gate = raw_qg.strip().lower() in ("1", "true", "yes", "on")
        else:
            q_gate = bool(raw_qg)
        raw_em = req.get("embed_metadata", True)
        if isinstance(raw_em, str):
            embed_meta = raw_em.strip().lower() not in ("0", "false", "no", "off")
        else:
            embed_meta = bool(raw_em)
        q_retries = eng_mod._parse_strict_int(req.get("max_retries"), eng_mod.MAX_QUALITY_GATE_RETRIES, "max_retries")
        batch_n = eng_mod.validate_batch_count(req.get("n", eng_mod.DEFAULT_BATCH_COUNT))
        out_fmt = eng_mod.validate_output_format(req.get("output_format"))
        out_qual = eng_mod.validate_output_quality(req.get("output_quality"))
        raw_batch_id = req.get("batch_id")
        raw_atomic_grp = req.get("atomic_group")
        raw_model = req.get("model")
        raw_imgs = req.get("images") or req.get("images_b64") or req.get("image") or []
        if isinstance(raw_imgs, str):
            raw_imgs = [raw_imgs]
        if not isinstance(raw_imgs, list):
            raise ValueError("images must be a list or base64 string")
        eng_mod.validate_ref_count(len(raw_imgs))
        srcs: list[str] = []
        for item in raw_imgs:
            if isinstance(item, dict):
                if "image_url" in item:
                    iu = item["image_url"]
                    srcs.append(str(iu["url"]) if isinstance(iu, dict) and "url" in iu else str(iu))
                elif "b64_json" in item:
                    srcs.append(str(item["b64_json"]))
                else:
                    raise ValueError("image dict must contain 'image_url' or 'b64_json'")
            else:
                srcs.append(str(item))
        if len(srcs) > 1:
            with ThreadPoolExecutor(max_workers=min(eng_mod.REF_PREP_WORKERS, len(srcs))) as pool:
                decoded_pairs = list(pool.map(eng_mod._decode_b64_image_with_raw, srcs))
            for im, rb in decoded_pairs:
                ref_imgs.append(im)
                raw_ref_bytes.append(rb)
        else:
            for src in srcs:
                im, rb = eng_mod._decode_b64_image_with_raw(src)
                ref_imgs.append(im)
                raw_ref_bytes.append(rb)

    if not prompt.strip():
        raise ValueError("prompt is required")
    if len(prompt) > eng_mod.MAX_PROMPT_CHARS:
        raise ValueError(f"prompt length exceeds {eng_mod.MAX_PROMPT_CHARS}")
    if steps is not None:
        steps = eng_mod.validate_pdd_steps(steps)
    eng_mod.resolve_generation_size(
        size,
        fallback_size=ref_imgs[0].size if ref_imgs else (init_img.size if init_img is not None else None),
        min_generation_area=min_area,
    )
    eng_mod.resolve_ref_vae_max_short_edge(len(ref_imgs), ref_max_short)
    if q_gate:
        q_retries = eng_mod.validate_quality_gate_retries(q_retries)
    if path == "/v1/images/edits" and not ref_imgs and init_img is None:
        raise ValueError("at least one reference image or init_image is required")

    return {
        "prompt": prompt,
        "size": size,
        "ref_imgs": ref_imgs,
        "raw_ref_bytes": raw_ref_bytes,
        "init_image": init_img,
        "denoise": denoise,
        "seed": seed,
        "steps": steps,
        "min_area": min_area,
        "ref_max_short": ref_max_short,
        "q_gate": q_gate,
        "q_retries": q_retries,
        "batch_n": batch_n,
        "embed_metadata": embed_meta,
        "output_format": out_fmt,
        "output_quality": out_qual,
        "batch_id": eng_mod._validate_optional_sched_tag(raw_batch_id, "batch_id"),
        "atomic_group": eng_mod._validate_optional_sched_tag(raw_atomic_grp, "atomic_group"),
        "model": eng_mod._normalize_image_model(raw_model),
    }


def _run_image_batch_with_overlapped_png(eng_mod: Any, engine, req, *, on_progress, cancel_event) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run n=1..4 image batch, overlapping CPU image encoding of image k with card DiT step k+1 when n >= 2."""
    batch_n = int(req["batch_n"])
    seed = int(req["seed"])
    t_batch0 = time.perf_counter()
    data_items: list[dict[str, Any]] = []
    per_image_timings: list[dict[str, Any]] = []

    use_overlap = batch_n >= 2 and callable(getattr(engine, "generate_rgb", None))
    embed_meta = bool(req.get("embed_metadata", True))
    out_fmt = eng_mod.validate_output_format(req.get("output_format"))
    out_qual = eng_mod.validate_output_quality(req.get("output_quality"))
    default_sigmas = getattr(engine, "pdd_sigmas", eng_mod.PDD_DEFAULT_SIGMAS)
    default_steps = max(1, len(default_sigmas) - 1)
    eff_steps = int(req["steps"] if req.get("steps") is not None else default_steps)
    req_init_img = req.get("init_image")
    req_denoise = float(req.get("denoise", eng_mod.MAX_DENOISE))
    use_init_kw = req_init_img is not None or req_denoise < eng_mod.MAX_DENOISE
    if req_denoise < eng_mod.MAX_DENOISE:
        eff_steps = max(1, len(eng_mod.build_denoise_sigmas(default_sigmas, req_denoise)) - 1)
    n_refs = len(req.get("ref_imgs") or ())

    def _enc_item(
        rgb_arr: np.ndarray,
        seed_val: int,
        out_size: str,
        resize_wh: tuple[int, int] | None = None,
    ) -> tuple[dict[str, Any], float, int]:
        tp0 = time.perf_counter()
        if resize_wh is not None and (int(rgb_arr.shape[1]), int(rgb_arr.shape[0])) != resize_wh:
            rgb_arr = np.asarray(Image.fromarray(rgb_arr, mode="RGB").resize(resize_wh, Image.LANCZOS), dtype=np.uint8)
        chunks = (
            eng_mod.build_png_metadata_chunks(
                prompt=str(req["prompt"]),
                seed=seed_val,
                size=out_size,
                steps=eff_steps,
                n_refs=n_refs,
            )
            if embed_meta
            else None
        )
        if out_fmt == "png":
            try:
                pb = eng_mod.encode_png_fast(rgb_arr, fast=True, text_chunks=chunks)
            except TypeError:
                pb = eng_mod.encode_png_fast(rgb_arr, fast=True)
        else:
            pb = eng_mod.encode_image_output(rgb_arr, output_format=out_fmt, output_quality=out_qual, text_chunks=chunks)
        b64 = base64.b64encode(pb).decode("ascii")
        return {"b64_json": b64, "seed": seed_val}, round(time.perf_counter() - tp0, eng_mod.ROUND_TIMING_DIGITS), len(pb)

    if use_overlap:
        png_pool = ThreadPoolExecutor(max_workers=eng_mod.PNG_OVERLAP_WORKERS, thread_name_prefix="h3-img-png")
        pending_futs: list[tuple[int, Any]] = []
        can_batch_dit_then_vae = (
            not bool(req.get("q_gate"))
            and isinstance(engine, eng_mod.MiniMaxH3ImageEngine)
            and callable(getattr(engine, "decode_image_latent", None))
        )
        try:
            if can_batch_dit_then_vae:
                staged_latents: list[tuple[int, int, torch.Tensor, dict[str, Any]]] = []
                for b_idx in range(batch_n):
                    if cancel_event is not None and cancel_event.is_set():
                        raise ImageJobCancelledError(f"Cancelled before batch image {b_idx + 1}/{batch_n}")
                    seed_i = int((seed + b_idx) % eng_mod.SEED_MODULUS)

                    def _cb(st: int, mx: int, stage: str, _bi: int = b_idx + 1) -> None:
                        if on_progress is not None:
                            on_progress(st, mx, stage, _bi, batch_n)

                    _empty, x_lat, timing_i = engine._generate_once(
                        req["prompt"],
                        size=req["size"],
                        ref_images=req["ref_imgs"],
                        raw_ref_bytes=req["raw_ref_bytes"],
                        seed=seed_i,
                        steps=req["steps"],
                        min_generation_area=req["min_area"],
                        fast_png=True,
                        encode_png=False,
                        decode_vae=False,
                        ref_max_short_edge=req["ref_max_short"],
                        init_image=req_init_img,
                        denoise=req_denoise,
                        on_progress=_cb if on_progress is not None else None,
                        cancel_event=cancel_event,
                    )
                    staged_latents.append((b_idx, seed_i, x_lat, timing_i))
                # Release DiT traces once after all n DiT passes, then run all n Image VAE decodes back-to-back
                engine.release_all_traces(include_dit=True, drop_large_kv=False)
                for b_idx, seed_i, x_lat, timing_i in staged_latents:
                    if cancel_event is not None and cancel_event.is_set():
                        raise ImageJobCancelledError(f"Cancelled before batch VAE decode {b_idx + 1}/{batch_n}")
                    if on_progress is not None:
                        on_progress(eff_steps, eff_steps, f"Decoding Image VAE ({b_idx + 1}/{batch_n})", batch_n, batch_n)
                    tv0 = time.perf_counter()
                    rgb_u8 = engine.decode_image_latent(x_lat, release_qwen_kv=(b_idx == 0))
                    t_vae = time.perf_counter() - tv0
                    gen_wh = timing_i.pop("_gen_wh", None)
                    tgt_wh = timing_i.pop("_target_wh", None)
                    need_resize = tuple(tgt_wh) if (gen_wh and tgt_wh and gen_wh != tgt_wh) else None
                    timing_i["vae_s"] = round(t_vae, eng_mod.ROUND_TIMING_DIGITS)
                    timing_i["total_s"] = round(float(timing_i.get("total_s", 0.0)) + t_vae, eng_mod.ROUND_TIMING_DIGITS)
                    engine._stats["requests"] += 1
                    engine._stats["last_s"] = timing_i["total_s"]
                    per_image_timings.append(timing_i)
                    out_sz = str(
                        timing_i.get("out_size")
                        or (f"{need_resize[0]}x{need_resize[1]}" if need_resize else f"{rgb_u8.shape[1]}x{rgb_u8.shape[0]}")
                    )
                    pending_futs.append((b_idx, png_pool.submit(_enc_item, rgb_u8, seed_i, out_sz, need_resize)))
            else:
                for b_idx in range(batch_n):
                    if cancel_event is not None and cancel_event.is_set():
                        raise ImageJobCancelledError(f"Cancelled before batch image {b_idx + 1}/{batch_n}")
                    seed_i = int((seed + b_idx) % eng_mod.SEED_MODULUS)

                    def _cb(st: int, mx: int, stage: str, _bi: int = b_idx + 1) -> None:
                        if on_progress is not None:
                            on_progress(st, mx, stage, _bi, batch_n)

                    rgb_kw: dict[str, Any] = {
                        "size": req["size"],
                        "ref_images": req["ref_imgs"],
                        "raw_ref_bytes": req["raw_ref_bytes"],
                        "seed": seed_i,
                        "steps": req["steps"],
                        "min_generation_area": req["min_area"],
                        "ref_max_short_edge": req["ref_max_short"],
                        "quality_gate": req["q_gate"],
                        "max_retries": req["q_retries"],
                        "on_progress": _cb if on_progress is not None else None,
                        "cancel_event": cancel_event,
                    }
                    if use_init_kw:
                        rgb_kw["init_image"] = req_init_img
                        rgb_kw["denoise"] = req_denoise
                    rgb_u8, timing_i = engine.generate_rgb(req["prompt"], **rgb_kw)
                    per_image_timings.append(timing_i)
                    qg_i = timing_i.get("quality_gate") or {}
                    eff_seed_i = qg_i.get("effective_seed")
                    if eff_seed_i is None:
                        eff_seed_i = qg_i.get("chosen_seed")
                    final_seed_i = int(seed_i if eff_seed_i is None else eff_seed_i)
                    out_sz = str(timing_i.get("out_size") or f"{rgb_u8.shape[1]}x{rgb_u8.shape[0]}")
                    pending_futs.append((b_idx, png_pool.submit(_enc_item, rgb_u8, final_seed_i, out_sz)))
            for b_idx, fut in pending_futs:
                item_d, png_dt, png_nb = fut.result()
                data_items.append(item_d)
                per_image_timings[b_idx]["png_s"] = png_dt
                per_image_timings[b_idx]["png_bytes"] = png_nb
                per_image_timings[b_idx]["output_format"] = out_fmt
                per_image_timings[b_idx]["total_s"] = round(
                    float(per_image_timings[b_idx].get("total_s", 0.0)) + float(png_dt), eng_mod.ROUND_TIMING_DIGITS
                )
        except BaseException:
            for _bi, fut in pending_futs:
                fut.cancel()
            png_pool.shutdown(wait=False, cancel_futures=True)
            raise
        png_pool.shutdown(wait=True)
    else:
        for b_idx in range(batch_n):
            if cancel_event is not None and cancel_event.is_set():
                raise ImageJobCancelledError(f"Cancelled before batch image {b_idx + 1}/{batch_n}")
            seed_i = int((seed + b_idx) % eng_mod.SEED_MODULUS)
            gen_kw: dict[str, Any] = {
                "size": req["size"],
                "ref_images": req["ref_imgs"],
                "seed": seed_i,
                "steps": req["steps"],
                "min_generation_area": req["min_area"],
                "ref_max_short_edge": req["ref_max_short"],
                "quality_gate": req["q_gate"],
                "max_retries": req["q_retries"],
            }
            if isinstance(engine, eng_mod.MiniMaxH3ImageEngine):
                gen_kw["raw_ref_bytes"] = req["raw_ref_bytes"]
                gen_kw["embed_metadata"] = embed_meta
                gen_kw["output_format"] = out_fmt
                gen_kw["output_quality"] = out_qual
                if use_init_kw:
                    gen_kw["init_image"] = req_init_img
                    gen_kw["denoise"] = req_denoise
            elif use_init_kw:
                gen_kw["init_image"] = req_init_img
                gen_kw["denoise"] = req_denoise
            try:
                import inspect

                sig_params = inspect.signature(engine.generate).parameters
                has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
                if on_progress is not None and (has_varkw or "on_progress" in sig_params):
                    gen_kw["on_progress"] = lambda st, mx, stage, _bi=b_idx + 1: on_progress(st, mx, stage, _bi, batch_n)
                if cancel_event is not None and (has_varkw or "cancel_event" in sig_params):
                    gen_kw["cancel_event"] = cancel_event
            except (TypeError, ValueError):
                pass
            png_bytes, timing_i = engine.generate(req["prompt"], **gen_kw)
            qg_i = timing_i.get("quality_gate") or {}
            eff_seed_i = qg_i.get("effective_seed")
            if eff_seed_i is None:
                eff_seed_i = qg_i.get("chosen_seed")
            final_seed_i = int(seed_i if eff_seed_i is None else eff_seed_i)
            data_items.append({"b64_json": base64.b64encode(png_bytes).decode("ascii"), "seed": final_seed_i})
            per_image_timings.append(timing_i)

    timing = dict(per_image_timings[-1])
    timing.setdefault("output_format", out_fmt)
    if batch_n > 1:
        timing["n"] = batch_n
        timing["total_s"] = round(time.perf_counter() - t_batch0, eng_mod.ROUND_TIMING_DIGITS)
        timing["per_image_s"] = [t["total_s"] for t in per_image_timings]
        timing["png_overlapped"] = bool(use_overlap)
        for sum_k in ("qwen_s", "ref_enc_s", "refiner_s", "dit_s", "vae_s", "png_s"):
            if any(sum_k in t for t in per_image_timings):
                timing[sum_k] = round(sum(float(t.get(sum_k, 0.0)) for t in per_image_timings), eng_mod.ROUND_TIMING_DIGITS)
        for cnt_k in ("ref_cache_hits", "ref_cache_misses"):
            if any(cnt_k in t for t in per_image_timings):
                timing[cnt_k] = sum(int(t.get(cnt_k, 0)) for t in per_image_timings)
        qg_list = [t["quality_gate"] for t in per_image_timings if isinstance(t.get("quality_gate"), dict)]
        if qg_list:
            timing["quality_gate"] = {
                "enabled": True,
                "passed": all(bool(q.get("passed")) for q in qg_list),
                "attempts": sum(int(q.get("attempts", 1)) for q in qg_list),
                "max_p16": round(max(float(q.get("max_p16", 0.0)) for q in qg_list), eng_mod.ROUND_TIMING_DIGITS),
                "max_p8": round(max(float(q.get("max_p8", 0.0)) for q in qg_list), eng_mod.ROUND_TIMING_DIGITS),
                "failures": [f for q in qg_list for f in (q.get("failures") or ())],
                "per_image": qg_list,
            }
    return data_items, timing


def _import_image_scheduler(eng_mod: Any):
    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import h3_queue_scheduler as sched  # type: ignore[import-not-found]

    return sched


def _validate_optional_sched_tag(eng_mod: Any, raw, label) -> str | None:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    s = eng_mod._import_image_scheduler()
    return s.validate_tag(raw, label)


def _verify_image_owner_token(eng_mod: Any, token_file, presented) -> bool:
    return bool(eng_mod._import_image_scheduler().verify_owner_token(token_file, presented))


def _image_timing_to_stages(eng_mod: Any, timing) -> dict[str, float] | None:
    if not isinstance(timing, dict):
        return None
    qwen_s = float(timing.get("qwen_s") or 0.0) + float(timing.get("refiner_s") or 0.0)
    dit_s = float(timing.get("dit_s") or 0.0)
    vae_s = float(timing.get("vae_s") or 0.0) + float(timing.get("ref_enc_s") or 0.0) + float(timing.get("init_enc_s") or 0.0)
    io_s = float(timing.get("png_s") or 0.0)
    if qwen_s <= 0.0 and dit_s <= 0.0 and vae_s <= 0.0 and io_s <= 0.0:
        return None
    return {
        "qwen_s": round(qwen_s, 1),
        "dit_s": round(dit_s, 1),
        "vae_s": round(vae_s, 1),
        "io_s": round(io_s, 1),
    }


class _SyncImageRunTracker:
    """Context manager tracking direct sync /v1/images/{generations,edits} calls in the scheduler."""
    _ENG_MOD: Any = None

    def __init__(
        self,
        store: "_AsyncImageJobStore",
        req: dict[str, Any],
        *,
        tenant: str | None,
        source: str | None,
        defer_dispatch: bool = False,
    ) -> None:
        self._store = store
        self._req = req
        self._tenant = tenant
        self._source = source
        self._defer_dispatch = bool(defer_dispatch)
        self._sync_id = ""
        self._work: Any = None
        self._dispatched = False
        self._status = "error"
        self._timing: dict[str, Any] | None = None

    def set_timing(self, timing: dict[str, Any] | None) -> None:
        if isinstance(timing, dict):
            self._timing = dict(timing)

    def mark_dispatched(self) -> None:
        if not self._dispatched and self._work is not None:
            self._dispatched = True
            self._store._mark_sync_dispatched(self._work)

    def __enter__(self) -> "_SyncImageRunTracker":
        self._sync_id, self._est_s, self._work = self._store._begin_sync_run(
            self._req,
            tenant=self._tenant,
            source=self._source,
            defer_dispatch=self._defer_dispatch,
        )
        self._dispatched = not self._defer_dispatch
        return self

    def __exit__(self, exc_type: Any, exc: Any, _tb: Any) -> None:
        st = "success" if exc_type is None else "error"
        err_s = f"{exc_type.__name__}: {exc}" if exc_type is not None else None
        stages = self._ENG_MOD._image_timing_to_stages(self._timing)
        self._store._end_sync_run(self._sync_id, status=st, est_s=self._est_s, error=err_s, stages=stages)


class _AsyncImageJobStore:
    """Bounded thread-safe serial-dispatcher async job registry for :8199 live step ProgressBar & safe cancel."""
    _ENG_MOD: Any = None

    def __init__(self, engine: Any, dev_ctx_fn: Callable[[], Any], *, telemetry: Any = None) -> None:
        self._engine = engine
        self._dev_ctx_fn = dev_ctx_fn
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._sched_mod = self._ENG_MOD._import_image_scheduler()
        img_state = (
            self._sched_mod.DEFAULT_SCHEDULER_STATE_DIR / "image_priority.json"
            if telemetry is not None and getattr(telemetry, "_path", None) is not None
            else None
        )
        self._sched = self._sched_mod.FairQueueScheduler(
            kind="image",
            telemetry=telemetry,
            arm_grace_s=self._sched_mod.DEFAULT_IMAGE_ARM_GRACE_S,
            handoff_grace_s=self._sched_mod.DEFAULT_IMAGE_HANDOFF_GRACE_S,
            state_path=img_state,
        )
        self._jobs: dict[str, dict[str, Any]] = {}
        self._sync_running: dict[str, Any] = {}
        self._sync_waiting: dict[str, Any] = {}
        self._sync_granted: set[str] = set()
        self._sync_cancel_events: dict[str, threading.Event] = {}
        self._errors_total = 0
        self._closed = False
        self._worker_th = threading.Thread(
            target=self._dispatch_loop, name="h3-img-dispatcher", daemon=True
        )
        self._worker_th.start()

    @property
    def scheduler(self) -> Any:
        return self._sched

    def _task_meta(self, req: dict[str, Any], max_steps: int) -> tuple[str, str | None]:
        sz = str(req.get("size") or "auto").strip()
        n = int(req.get("batch_n") or 1)
        refs = len(req.get("ref_imgs") or ())
        model_name = self._ENG_MOD._normalize_image_model(req.get("model"))
        prefix = "tt-usdu-stills" if model_name == "tt_usdu_stills" else "image"
        parts = [prefix, sz, f"{max_steps}st"]
        if n > 1:
            parts.append(f"x{n}")
        if refs > 0:
            parts.append(f"{refs}ref")
        summary = self._sched_mod.clean_text(" ".join(parts), self._sched_mod.MAX_SUMMARY_CHARS) or prefix
        preview = self._sched_mod.clean_text(req.get("prompt"), self._sched_mod.MAX_PROMPT_PREVIEW_CHARS)
        return summary, preview

    def _task_recipe(self, req: dict[str, Any], max_steps: int) -> dict[str, Any]:
        raw_m = req.get("model")
        model_name = (
            self._ENG_MOD._normalize_image_model(raw_m)
            if raw_m is not None
            else self._ENG_MOD._normalize_image_model(getattr(self._engine, "model_name", None))
        )
        rec: dict[str, Any] = {
            "model": model_name,
            "steps": int(max_steps),
            "refs": len(req.get("ref_imgs") or ()),
            "batch_n": int(req.get("batch_n") or 1),
        }
        sz = str(req.get("size") or "")
        if "x" in sz:
            parts = sz.lower().split("x", 1)
            try:
                rec["width"], rec["height"] = int(parts[0]), int(parts[1])
            except ValueError:
                pass
        elif isinstance(req.get("width"), int) and isinstance(req.get("height"), int):
            rec["width"], rec["height"] = int(req["width"]), int(req["height"])
        return rec

    def _rec_to_work_locked(self, rec: dict[str, Any]) -> Any:
        return self._sched_mod.QueuedWork(
            work_id=str(rec["job_id"]),
            kind="image",
            tenant=str(rec.get("tenant") or self._sched_mod.OPERATOR),
            batch_id=rec.get("batch_id"),
            seq=int(rec.get("seq") or self._sched.seq_for(str(rec["job_id"]))),
            priority_num=float(rec.get("seq") or 0),
            atomic_group=rec.get("atomic_group"),
            resumable=False,
            created_ms=int(rec.get("created_ms") or 0) or None,
            source=rec.get("source"),
            summary=rec.get("summary"),
            prompt_preview=rec.get("prompt_preview"),
        )

    def track_sync_run(
        self,
        req: dict[str, Any],
        *,
        tenant: str | None = None,
        source: str | None = None,
        defer_dispatch: bool = False,
    ) -> _SyncImageRunTracker:
        return self._ENG_MOD._SyncImageRunTracker(self, req, tenant=tenant, source=source, defer_dispatch=defer_dispatch)

    def _current_est_s(self, recipe: dict[str, Any] | None = None) -> float | None:
        if recipe is not None and hasattr(self._sched, "estimate_for_recipe"):
            return self._sched.estimate_for_recipe(recipe)
        return None

    def _mark_sync_dispatched(self, work: Any) -> None:
        # _dispatch_loop grants sync runs via FairQueueScheduler.pick_next(), which records dispatch once.
        _ = work

    def _begin_sync_run(
        self,
        req: dict[str, Any],
        *,
        tenant: str | None,
        source: str | None,
        defer_dispatch: bool = False,
    ) -> tuple[str, float | None, Any]:
        _ = defer_dispatch
        default_sigmas = getattr(self._engine, "pdd_sigmas", self._ENG_MOD.PDD_DEFAULT_SIGMAS)
        default_steps = max(1, len(default_sigmas) - 1)
        req_den = float(req.get("denoise", self._ENG_MOD.MAX_DENOISE))
        max_steps = (
            max(1, len(self._ENG_MOD.build_denoise_sigmas(default_sigmas, req_den)) - 1)
            if req_den < self._ENG_MOD.MAX_DENOISE
            else int(req.get("steps") or default_steps)
        )
        tn = self._sched_mod.validate_tag(tenant, "tenant") or self._sched_mod.OPERATOR
        src = self._sched_mod.validate_tag(source, "source") if isinstance(source, str) else "image-api"
        bid = req.get("batch_id")
        agrp = req.get("atomic_group")
        summary, preview = self._task_meta(req, max_steps)
        sync_id = f"sync_{uuid.uuid4().hex[:10]}"
        recipe = self._task_recipe(req, max_steps)
        aborted_closed = False
        aborted_cancelled = False
        need_exc_cancel = False
        exc_raised: BaseException | None = None
        with self._lock:
            if self._closed:
                raise ImageStoreClosedError("Image job store is closed / shutting down")
            est_s = self._current_est_s(recipe)
            now_ms = int(time.time() * 1000)
            q_depth = (
                sum(1 for r in self._jobs.values() if r["status"] in ("queued", "running", "cancelling"))
                + len(self._sync_running)
                + len(self._sync_waiting)
                + 1
            )
            seq = self._sched.note_enqueued(
                sync_id,
                tenant=tn,
                batch_id=bid,
                priority_num=float(q_depth),
                atomic_group=agrp,
                queue_depth=q_depth,
                source=src,
                summary=summary,
                prompt_preview=preview,
                created_ms=now_ms,
                recipe=recipe,
            )
            w = self._sched_mod.QueuedWork(
                work_id=sync_id,
                kind="image",
                tenant=tn,
                batch_id=bid,
                seq=seq,
                priority_num=float(seq),
                atomic_group=agrp,
                resumable=False,
                created_ms=now_ms,
                source=src,
                summary=summary,
                prompt_preview=preview,
            )
            cancel_ev = threading.Event()
            self._sync_waiting[sync_id] = w
            self._sync_cancel_events[sync_id] = cancel_ev
            self._cond.notify_all()
            try:
                while sync_id not in self._sync_granted and not self._closed and not cancel_ev.is_set():
                    self._cond.wait()
            except BaseException as exc:
                was_waiting = self._sync_waiting.pop(sync_id, None) is not None
                was_granted = sync_id in self._sync_granted
                if was_granted:
                    self._sync_granted.discard(sync_id)
                    self._sync_running.pop(sync_id, None)
                self._sync_cancel_events.pop(sync_id, None)
                self._cond.notify_all()
                need_exc_cancel = (was_waiting or was_granted) and not self._closed and not cancel_ev.is_set()
                exc_raised = exc
            if exc_raised is None:
                if sync_id in self._sync_granted:
                    self._sync_granted.discard(sync_id)
                    self._sync_waiting.pop(sync_id, None)
                elif self._closed:
                    self._sync_waiting.pop(sync_id, None)
                    self._sync_cancel_events.pop(sync_id, None)
                    aborted_closed = True
                elif cancel_ev.is_set():
                    self._sync_waiting.pop(sync_id, None)
                    self._sync_cancel_events.pop(sync_id, None)
                    aborted_cancelled = True
        if exc_raised is not None:
            if need_exc_cancel:
                self._sched.note_finished(sync_id, status="cancelled", est_s=est_s)
            raise exc_raised
        if aborted_closed:
            raise ImageStoreClosedError("Image job store is closed / shutting down")
        if aborted_cancelled:
            raise ImageJobCancelledError("Cancelled while queued")
        return sync_id, est_s, w

    def _end_sync_run(
        self,
        sync_id: str,
        *,
        status: str,
        est_s: float | None = None,
        error: str | None = None,
        stages: dict[str, float] | None = None,
    ) -> None:
        try:
            dram_mib = self._sched_mod.read_ready_dram_free_mib() if hasattr(self._sched_mod, "read_ready_dram_free_mib") else None
            self._sched.note_finished(sync_id, status=status, est_s=est_s, error=error, stages=stages, dram_free_mib=dram_mib)
        finally:
            with self._lock:
                self._sync_running.pop(sync_id, None)
                self._sync_granted.discard(sync_id)
                self._sync_cancel_events.pop(sync_id, None)
                self._cond.notify_all()

    def _dispatch_loop(self) -> None:
        while True:
            job_id: str | None = None
            with self._lock:
                while True:
                    if self._closed:
                        return
                    if self._sync_running:
                        self._cond.wait()
                        continue
                    pending_async = [
                        self._rec_to_work_locked(r)
                        for r in self._jobs.values()
                        if r["status"] == "queued" and r.get("req") is not None and not r["cancel_event"].is_set()
                    ]
                    pending_sync = [
                        w
                        for wid, w in self._sync_waiting.items()
                        if (ev := self._sync_cancel_events.get(wid)) is None or not ev.is_set()
                    ]
                    pending_w = pending_async + pending_sync
                    running_w = [
                        self._rec_to_work_locked(r)
                        for r in self._jobs.values()
                        if r["status"] in ("running", "cancelling")
                    ] + list(self._sync_running.values())
                    chosen, wake_s = self._sched.pick_next(pending_w, running_w)
                    if chosen is not None:
                        cid = chosen.work_id
                        if cid in self._sync_waiting:
                            w_sync = self._sync_waiting.pop(cid)
                            self._sync_running[cid] = w_sync
                            self._sync_granted.add(cid)
                            self._cond.notify_all()
                            continue
                        job_id = cid
                        rec = self._jobs.get(job_id)
                        if rec is not None and rec["status"] == "queued":
                            rec["status"] = "running"
                            rec["stage"] = "Waiting for cards"
                        break
                    self._cond.wait(timeout=wake_s)
            if job_id is not None:
                self._execute_one(job_id)
                with self._lock:
                    self._cond.notify_all()

    def _execute_one(self, job_id: str) -> None:
        est_s: float | None = None
        should_abort = False
        need_note_cancel = False
        with self._lock:
            r0 = self._jobs.get(job_id)
            if r0 is None:
                return
            est_s = self._current_est_s(r0.get("recipe"))
            cancel_ev: threading.Event = r0["cancel_event"]
            req: dict[str, Any] = r0["req"]
            if self._closed or cancel_ev.is_set() or r0["status"] in ("cancelled", "done", "failed") or req is None:
                should_abort = True
                was_live = r0["status"] in ("queued", "running", "cancelling")
                if was_live:
                    r0["status"] = "cancelled"
                    r0["stage"] = "Cancelled"
                    r0["finished_at"] = time.monotonic()
                    need_note_cancel = True
                r0["req"] = None
        if should_abort:
            if need_note_cancel:
                self._sched.note_finished(job_id, status="cancelled")
            return

        def _on_prog(st: int, mx: int, stage: str, img_i: int, n_tot: int) -> None:
            with self._lock:
                r = self._jobs.get(job_id)
                if r is None or r["status"] in ("cancelling", "cancelled", "done", "failed"):
                    return
                if r["status"] == "queued":
                    r["status"] = "running"
                eff_mx = max(1, int(mx))
                r["step"] = int(st)
                r["max_steps"] = eff_mx
                r["image_index"] = int(img_i)
                r["batch_count"] = int(n_tot)
                r["overall_max_steps"] = eff_mx * int(n_tot)
                new_overall = min(eff_mx * int(n_tot), (int(img_i) - 1) * eff_mx + int(st))
                r["overall_step"] = max(int(r.get("overall_step", 0)), new_overall)
                r["stage"] = str(stage)

        final_status = "error"
        final_error: str | None = None
        final_stages: dict[str, float] | None = None
        try:
            if cancel_ev.is_set():
                raise ImageJobCancelledError("Cancelled while queued")
            with self._dev_ctx_fn():
                if cancel_ev.is_set():
                    raise ImageJobCancelledError("Cancelled after lock acquisition")
                with self._lock:
                    r_run = self._jobs.get(job_id)
                    if r_run is not None and r_run["status"] == "queued":
                        r_run["status"] = "running"
                        r_run["stage"] = "Starting"
                data_items, timing = self._ENG_MOD._run_image_batch_with_overlapped_png(
                    self._engine, req, on_progress=_on_prog, cancel_event=cancel_ev
                )
            payload_obj = {
                "created": int(time.time()),
                "data": data_items,
                "timing": timing,
            }
            approx_bytes = sum(len(d.get("b64_json", "")) for d in data_items)
            with self._lock:
                r = self._jobs.get(job_id)
                if r is not None:
                    if cancel_ev.is_set():
                        r["status"] = "cancelled"
                        r["stage"] = "Cancelled"
                        r["result_payload"] = None
                        r["result_bytes"] = 0
                    else:
                        final_status = "success"
                        final_stages = self._ENG_MOD._image_timing_to_stages(timing)
                        r["status"] = "done"
                        r["stage"] = "Complete"
                        r["step"] = r["max_steps"]
                        r["image_index"] = r["batch_count"]
                        r["overall_step"] = r["overall_max_steps"]
                        r["timing"] = timing
                        r["result_payload"] = payload_obj
                        r["result_bytes"] = approx_bytes
                    r["req"] = None
                    r["finished_at"] = time.monotonic()
                    self._prune_locked(r["finished_at"], protect_job_id=job_id)
        except ImageJobCancelledError:
            final_status = "cancelled"
            with self._lock:
                r = self._jobs.get(job_id)
                if r is not None:
                    r["status"] = "cancelled"
                    r["stage"] = "Cancelled"
                    r["result_payload"] = None
                    r["result_bytes"] = 0
                    r["req"] = None
                    r["finished_at"] = time.monotonic()
                    self._prune_locked(r["finished_at"], protect_job_id=job_id)
        except Exception as exc:
            final_error = f"{type(exc).__name__}: {exc}"
            print(f"[h3-image-http] async job {job_id} ERROR: {exc}", flush=True)
            with self._lock:
                self._errors_total += 1
                r = self._jobs.get(job_id)
                if r is not None:
                    r["status"] = "cancelled" if cancel_ev.is_set() else "failed"
                    r["stage"] = "Cancelled" if cancel_ev.is_set() else "Failed"
                    r["error"] = f"{type(exc).__name__}: {exc}"
                    r["result_payload"] = None
                    r["result_bytes"] = 0
                    r["req"] = None
                    r["finished_at"] = time.monotonic()
                    self._prune_locked(r["finished_at"], protect_job_id=job_id)
        finally:
            dram_mib = self._sched_mod.read_ready_dram_free_mib() if hasattr(self._sched_mod, "read_ready_dram_free_mib") else None
            self._sched.note_finished(job_id, status=final_status, est_s=est_s, error=final_error, stages=final_stages, dram_free_mib=dram_mib)

    def close(self, timeout_s: float | None = None) -> None:
        if timeout_s is None:
            timeout_s = self._ENG_MOD.IMAGE_DISPATCHER_CLOSE_TIMEOUT_S
        drained_cancel_ids: list[str] = []
        with self._lock:
            if self._closed:
                return
            self._closed = True
            now = time.monotonic()
            for jid, r in self._jobs.items():
                if r["status"] not in ("done", "failed", "cancelled"):
                    r["cancel_event"].set()
                    if r["status"] == "queued":
                        r["status"] = "cancelled"
                        r["stage"] = "Cancelled"
                        r["finished_at"] = now
                        r["req"] = None
                        drained_cancel_ids.append(jid)
                    else:
                        r["status"] = "cancelling"
                        r["stage"] = "Cancelling"
                    r["result_payload"] = None
                    r["result_bytes"] = 0
            for sid in list(self._sync_waiting):
                self._sync_waiting.pop(sid, None)
                ev = self._sync_cancel_events.pop(sid, None)
                if ev is not None:
                    ev.set()
                drained_cancel_ids.append(sid)
            for sid in list(self._sync_granted):
                self._sync_granted.discard(sid)
                self._sync_running.pop(sid, None)
                ev = self._sync_cancel_events.pop(sid, None)
                if ev is not None:
                    ev.set()
                drained_cancel_ids.append(sid)
            self._cond.notify_all()
        if self._worker_th.is_alive():
            self._worker_th.join(timeout=float(timeout_s))
        for cid in drained_cancel_ids:
            try:
                self._sched.note_finished(cid, status="cancelled")
            except Exception:
                pass
        try:
            self._sched.telemetry.close()
        except Exception:
            pass

    def _prune_locked(self, now: float, *, protect_job_id: str | None = None) -> None:
        expired = [
            jid
            for jid, rec in self._jobs.items()
            if rec["status"] in ("done", "cancelled", "failed")
            and (now - float(rec.get("finished_at") or rec["created_at"])) > self._ENG_MOD.IMAGE_JOB_TTL_S
        ]
        for jid in expired:
            self._jobs.pop(jid, None)
        for rec in self._jobs.values():
            if rec.get("result_payload") is not None and rec.get("finished_at") is not None:
                if (now - float(rec["finished_at"])) > self._ENG_MOD.IMAGE_JOB_RESULT_TTL_S:
                    rec["result_payload"] = None
                    rec["result_bytes"] = 0
        # Enforce bounded total stored result bytes across completed jobs (never self-evict protect_job_id)
        total_res_bytes = sum(int(rec.get("result_bytes", 0)) for rec in self._jobs.values())
        if total_res_bytes > self._ENG_MOD.MAX_STORED_IMAGE_RESULT_BYTES:
            res_ids = sorted(
                (
                    jid
                    for jid, rec in self._jobs.items()
                    if jid != protect_job_id and rec.get("result_payload") is not None
                ),
                key=lambda jid: float(self._jobs[jid].get("finished_at") or self._jobs[jid]["created_at"]),
            )
            for jid in res_ids:
                if total_res_bytes <= self._ENG_MOD.MAX_STORED_IMAGE_RESULT_BYTES:
                    break
                r = self._jobs[jid]
                total_res_bytes -= int(r.get("result_bytes", 0))
                r["result_payload"] = None
                r["result_bytes"] = 0
        if len(self._jobs) > self._ENG_MOD.MAX_STORED_IMAGE_JOBS:
            done_ids = sorted(
                (
                    jid
                    for jid, rec in self._jobs.items()
                    if jid != protect_job_id and rec["status"] in ("done", "cancelled", "failed")
                ),
                key=lambda jid: float(self._jobs[jid]["created_at"]),
            )
            for jid in done_ids[: max(0, len(self._jobs) - self._ENG_MOD.MAX_STORED_IMAGE_JOBS)]:
                self._jobs.pop(jid, None)

    def metrics_snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._prune_locked(time.monotonic())
            active = [r for r in self._jobs.values() if r["status"] in ("queued", "running", "cancelling")]
            running = next((r for r in active if r["status"] in ("running", "cancelling")), None)
            sync_run_n = len(self._sync_running)
            sync_wait_n = sum(
                1
                for wid in self._sync_waiting
                if (ev := self._sync_cancel_events.get(wid)) is None or not ev.is_set()
            )
            if running is not None:
                stage = str(running["stage"])
            elif sync_run_n > 0:
                stage = "Sync render"
            elif active or sync_wait_n > 0:
                stage = "Queued"
            else:
                stage = "idle"
            return {
                "queue_depth": len(active) + sync_run_n + sync_wait_n,
                "active_job_stage": stage,
                "errors_total": int(self._errors_total),
            }

    def record_error(self) -> None:
        with self._lock:
            self._errors_total += 1

    def submit(self, req: dict[str, Any], *, tenant: str | None = None, source: str | None = None) -> tuple[str, dict[str, Any]]:
        now = time.monotonic()
        now_ms = int(time.time() * 1000)
        default_sigmas = getattr(self._engine, "pdd_sigmas", self._ENG_MOD.PDD_DEFAULT_SIGMAS)
        default_steps = max(1, len(default_sigmas) - 1)
        req_den = float(req.get("denoise", self._ENG_MOD.MAX_DENOISE))
        max_steps = (
            max(1, len(self._ENG_MOD.build_denoise_sigmas(default_sigmas, req_den)) - 1)
            if req_den < self._ENG_MOD.MAX_DENOISE
            else int(req["steps"] or default_steps)
        )
        batch_n = int(req["batch_n"])
        tn = self._sched_mod.validate_tag(tenant, "tenant") or self._sched_mod.OPERATOR
        src = self._sched_mod.validate_tag(source, "source") if isinstance(source, str) else "image-api"
        bid = req.get("batch_id")
        agrp = req.get("atomic_group")
        summary, preview = self._task_meta(req, max_steps)
        recipe = self._task_recipe(req, max_steps)
        with self._lock:
            if self._closed:
                raise ImageStoreClosedError("Image job store is closed / shutting down")
            self._prune_locked(now)
            active = sum(1 for rec in self._jobs.values() if rec["status"] in ("queued", "running", "cancelling"))
            if active >= self._ENG_MOD.MAX_ACTIVE_IMAGE_JOBS:
                raise RuntimeError(f"Too many active image jobs ({active} >= {self._ENG_MOD.MAX_ACTIVE_IMAGE_JOBS})")
            job_id = uuid.uuid4().hex[:self._ENG_MOD.JOB_ID_HEX_CHARS]
            cancel_ev = threading.Event()
            seq = self._sched.note_enqueued(
                job_id,
                tenant=tn,
                batch_id=bid,
                priority_num=float(active + 1),
                atomic_group=agrp,
                queue_depth=active + 1,
                source=src,
                summary=summary,
                prompt_preview=preview,
                created_ms=now_ms,
                recipe=recipe,
            )
            rec: dict[str, Any] = {
                "job_id": job_id,
                "status": "queued",
                "tenant": tn,
                "source": src,
                "summary": summary,
                "prompt_preview": preview,
                "recipe": recipe,
                "batch_id": bid,
                "atomic_group": agrp,
                "seq": seq,
                "step": 0,
                "max_steps": max_steps,
                "image_index": 1,
                "batch_count": batch_n,
                "overall_step": 0,
                "overall_max_steps": max_steps * batch_n,
                "stage": "Queued",
                "created_at": now,
                "created_ms": now_ms,
                "finished_at": None,
                "error": None,
                "timing": None,
                "result_payload": None,
                "result_bytes": 0,
                "cancel_event": cancel_ev,
                "req": req,
            }
            self._jobs[job_id] = rec
            self._cond.notify_all()
        return job_id, self.status(job_id) or {"ok": True, "job_id": job_id, "status": "queued"}

    def wake_dispatcher(self) -> None:
        with self._lock:
            self._cond.notify_all()

    def scheduler_snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        now_ms = int(time.time() * 1000)
        with self._lock:
            self._prune_locked(now)
            pending_recs = [r for r in self._jobs.values() if r["status"] == "queued" and not r["cancel_event"].is_set()]
            running_recs = [r for r in self._jobs.values() if r["status"] in ("running", "cancelling")]
            sync_wait_list = list(self._sync_waiting.values())
            pending_w = [self._rec_to_work_locked(r) for r in pending_recs] + sync_wait_list
            running_w = [self._rec_to_work_locked(r) for r in running_recs] + list(self._sync_running.values())
            wait_ages = [max(0.0, now - float(r["created_at"])) for r in pending_recs]
            wait_ages.extend(max(0.0, (now_ms - int(w.created_ms)) / 1000.0) for w in sync_wait_list if w.created_ms)
            oldest_age = max(wait_ages, default=0.0)
            has_prio_wait = self._sched.has_matching_priority(pending_w)
            est_s = float(getattr(self._engine, "_stats", {}).get("last_s") or 0.0)
        run_prog: dict[str, tuple[int, int, str]] = {}
        with self._lock:
            for r in self._jobs.values():
                if r["status"] in ("running", "cancelling"):
                    run_prog[str(r["job_id"])] = (
                        int(r.get("overall_step") or r.get("step") or 0),
                        int(r.get("overall_max_steps") or r.get("max_steps") or 0),
                        str(r.get("stage") or ""),
                    )
        view = self._sched.view(pending_w, running_w, {}, now_ms)
        if isinstance(view.get("now"), dict):
            rp = run_prog.get(str(view["now"].get("work_id") or ""))
            if rp is not None:
                st_i, mx_i, stg = rp
                if mx_i > 0:
                    view["now"]["step"] = st_i
                    view["now"]["max_steps"] = mx_i
                if stg:
                    view["now"]["stage"] = stg
        view["ok"] = True
        view["oldest_waiting_age_s"] = round(oldest_age, 1)
        view["has_priority_waiting"] = bool(has_prio_wait)
        view["last_image_s"] = round(est_s, 1) if est_s > 0 else None
        return view

    def cancel_if_present(self, job_id: str, *, actor: str, allowed_tenant: str | None = None) -> dict[str, Any]:
        jid = self._sched_mod.validate_tag(job_id, "work_id", required=True)
        act = self._sched_mod.validate_tag(actor, "actor", required=True)
        assert jid is not None and act is not None
        outcome = "already_absent"
        with self._lock:
            r = self._jobs.get(jid)
            if r is not None and r["status"] not in ("done", "failed", "cancelled"):
                if allowed_tenant is not None and r.get("tenant") != allowed_tenant:
                    raise self._sched_mod.SchedulerError("Cannot cancel another user's image job")
                if r["status"] == "queued":
                    r["cancel_event"].set()
                    r["status"] = "cancelled"
                    r["stage"] = "Cancelled"
                    r["finished_at"] = time.monotonic()
                    r["req"] = None
                    r["result_payload"] = None
                    r["result_bytes"] = 0
                    self._cond.notify_all()
                    outcome = "deleted_pending"
                else:
                    raise self._sched_mod.SchedulerError("Cannot stop a non-resumable image render in progress; waiting for it to finish")
            elif jid in self._sync_waiting:
                sw = self._sync_waiting[jid]
                if allowed_tenant is not None and sw.tenant != allowed_tenant:
                    raise self._sched_mod.SchedulerError("Cannot cancel another user's image job")
                self._sync_waiting.pop(jid, None)
                ev = self._sync_cancel_events.pop(jid, None)
                if ev is not None:
                    ev.set()
                self._cond.notify_all()
                outcome = "deleted_pending"
            elif jid in self._sync_running:
                sw = self._sync_running[jid]
                if allowed_tenant is not None and sw.tenant != allowed_tenant:
                    raise self._sched_mod.SchedulerError("Cannot cancel another user's image job")
                raise self._sched_mod.SchedulerError("Cannot stop a non-resumable image render in progress; waiting for it to finish")
        if outcome == "deleted_pending":
            self._sched.note_finished(jid, status="cancelled")
        self._sched.telemetry.record("cancel_job", actor=act, target={"kind": "image", "work_id": jid}, detail=outcome)
        return {"ok": True, "work_id": jid, "outcome": outcome}

    def status(self, job_id: str) -> dict[str, Any] | None:
        if not self._ENG_MOD.SAFE_IMAGE_JOB_ID_RE.match(job_id):
            return None
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now, protect_job_id=job_id)
            r = self._jobs.get(job_id)
            if r is None:
                return None
            elapsed = round((float(r["finished_at"]) if r["finished_at"] is not None else now) - float(r["created_at"]), self._ENG_MOD.ROUND_TIMING_DIGITS)
            return {
                "ok": True,
                "job_id": job_id,
                "status": r["status"],
                "step": int(r["step"]),
                "max_steps": int(r["max_steps"]),
                "image_index": int(r["image_index"]),
                "batch_count": int(r["batch_count"]),
                "overall_step": int(r["overall_step"]),
                "overall_max_steps": int(r["overall_max_steps"]),
                "stage": str(r["stage"]),
                "elapsed_s": elapsed,
                "error": r["error"],
                "timing": r["timing"],
            }

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        if not self._ENG_MOD.SAFE_IMAGE_JOB_ID_RE.match(job_id):
            return None
        cancelled_queued = False
        with self._lock:
            r = self._jobs.get(job_id)
            if r is None:
                return None
            if r["status"] not in ("done", "failed", "cancelled"):
                r["cancel_event"].set()
                if r["status"] == "queued":
                    r["status"] = "cancelled"
                    r["stage"] = "Cancelled"
                    r["finished_at"] = time.monotonic()
                    r["req"] = None
                    cancelled_queued = True
                    self._cond.notify_all()
                elif r["status"] == "running":
                    r["status"] = "cancelling"
                    r["stage"] = "Cancelling"
                r["result_payload"] = None
                r["result_bytes"] = 0
        if cancelled_queued:
            self._sched.note_finished(job_id, status="cancelled")
        return self.status(job_id)

    def peek_result(self, job_id: str) -> tuple[int, dict[str, Any]]:
        if not self._ENG_MOD.SAFE_IMAGE_JOB_ID_RE.match(job_id):
            return self._ENG_MOD.HTTP_BAD_REQUEST, {"ok": False, "error": "invalid job_id"}
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now, protect_job_id=job_id)
            r = self._jobs.get(job_id)
            if r is None:
                return self._ENG_MOD.HTTP_NOT_FOUND, {"ok": False, "error": "job not found"}
            st = r["status"]
            if st in ("queued", "running", "cancelling"):
                return self._ENG_MOD.HTTP_CONFLICT, {"ok": False, "error": f"job still {st}", "status": st}
            if st == "cancelled":
                return self._ENG_MOD.HTTP_GONE, {"ok": False, "error": "job was cancelled", "status": st}
            if st == "failed":
                return self._ENG_MOD.HTTP_INTERNAL_ERROR, {"ok": False, "error": r.get("error") or "job failed"}
            payload = r.get("result_payload")
            if payload is None:
                return self._ENG_MOD.HTTP_GONE, {"ok": False, "error": "result already consumed or expired"}
            return self._ENG_MOD.HTTP_OK, payload

    def consume_result(self, job_id: str) -> None:
        with self._lock:
            r = self._jobs.get(job_id)
            if r is not None:
                r["result_payload"] = None
                r["result_bytes"] = 0

    def pop_result(self, job_id: str) -> tuple[int, dict[str, Any]]:
        code, obj = self.peek_result(job_id)
        if code == self._ENG_MOD.HTTP_OK:
            self.consume_result(job_id)
        return code, obj


class _ReusableImageHTTPServer(ThreadingHTTPServer):
    _ENG_MOD: Any = None
    allow_reuse_address = True
    daemon_threads = True

    def server_close(self) -> None:
        js = getattr(self, "job_store", None)
        if js is not None and callable(getattr(js, "close", None)):
            try:
                js.close()
            except Exception:
                pass
        super().server_close()


def start_image_http_background(eng_mod: Any, engine, host, port, device_lock, *, prio, dram_mode, metrics_provider) -> tuple[ThreadingHTTPServer, threading.Thread]:
    """Start OpenAI-compatible MiniMax-H3-Image HTTP server with async /v1/images/jobs, /v1/models & /metrics."""

    def _dev_ctx():
        if getattr(device_lock, "is_priority_lock", False):
            return device_lock.acquire(prio)
        return device_lock

    _sched_mod = eng_mod._import_image_scheduler()
    _img_log_path = Path(os.environ.get("H3_IMAGE_EVENTS_LOG", str(_sched_mod.DEFAULT_SCHEDULER_STATE_DIR / "image_events.jsonl")))
    job_store = eng_mod._AsyncImageJobStore(engine, _dev_ctx, telemetry=_sched_mod.TelemetryLog(_img_log_path))
    decode_sem = threading.BoundedSemaphore(eng_mod.HTTP_MAX_CONCURRENT_DECODES)
    _tenant_uids = _sched_mod.parse_tenant_uids(os.environ.get("H3_TENANT_UIDS"))
    _trusted_ips = _sched_mod.parse_trusted_ips(os.environ.get("H3_OPERATOR_IPS"))
    _owner_tok_path = Path(os.environ.get("H3_OWNER_TOKEN_FILE", str(eng_mod.DEFAULT_IMAGE_OWNER_TOKEN_FILE)))

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = eng_mod.HTTP_CONN_TIMEOUT_S

        def log_message(self, fmt, *args):
            # Suppress 200-OK journal spam from high-frequency /v1/images/scheduler & /health polling
            if len(args) >= 2 and str(args[1]) == str(eng_mod.HTTP_OK):
                req_line = str(args[0])
                if req_line.startswith(("GET /v1/images/scheduler ", "GET /v1/images/scheduler?", "GET /health ", "GET /health?")):
                    return
            print(f"[h3-image-http] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, code: int, payload: dict[str, Any], *, close: bool = False) -> bool:
            raw = json.dumps(payload).encode("utf-8")
            if close:
                self.close_connection = True
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                if close:
                    self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                return True
            except (BrokenPipeError, ConnectionResetError, TimeoutError, socket.timeout, OSError):
                self.close_connection = True
                return False

        def _parse_content_length(self, *, allow_zero: bool = False) -> int | None:
            length, err = _core_io.parse_strict_content_length(
                self.headers,
                allow_zero=allow_zero,
                max_bytes=None if allow_zero else eng_mod.MAX_HTTP_BODY_BYTES,
            )
            if length is None:
                self._send_json(eng_mod.HTTP_BAD_REQUEST, {"ok": False, "error": err or "invalid Content-Length"}, close=True)
                return None
            return length

        def _read_request_body(self, max_bytes: int = eng_mod.MAX_HTTP_BODY_BYTES) -> tuple[bytes | None, str]:
            if self.headers.get("Transfer-Encoding"):
                self._send_json(
                    eng_mod.HTTP_BAD_REQUEST,
                    {"ok": False, "error": "chunked Transfer-Encoding is not supported; send Content-Length"},
                    close=True,
                )
                return None, ""
            length = self._parse_content_length(allow_zero=False)
            if length is None:
                return None, ""
            if length > max_bytes:
                self._send_json(
                    eng_mod.HTTP_PAYLOAD_TOO_LARGE,
                    {"ok": False, "error": f"payload too large ({length} > {max_bytes})"},
                    close=True,
                )
                return None, ""
            try:
                body = self.rfile.read(length)
            except (TimeoutError, socket.timeout, ConnectionResetError, BrokenPipeError, OSError):
                self.close_connection = True
                return None, ""
            if len(body) != length:
                self._send_json(
                    eng_mod.HTTP_BAD_REQUEST,
                    {"ok": False, "error": f"truncated request body ({len(body)}/{length} bytes)"},
                    close=True,
                )
                return None, ""
            return body, self.headers.get("Content-Type", "")

        def _engine_precision_fields(self) -> dict[str, Any]:
            dit = getattr(engine, "dit", None)
            vae_d = getattr(engine, "vae_dec", None)
            if callable(getattr(vae_d, "precision_summary", None)):
                vp = vae_d.precision_summary()
            else:
                vp = {
                    "hi_prec": bool(getattr(vae_d, "hi_prec", False)),
                    "bf16_act": bool(getattr(vae_d, "bf16_act", False)),
                    "hifi4": bool(getattr(vae_d, "hifi4_prec", False)),
                }
            return {
                "image_profile": getattr(dit, "profile", None) if dit is not None else None,
                "image_vae_hi_prec": vp["hi_prec"],
                "image_vae_bf16_act": vp["bf16_act"],
                "image_vae_hifi4": vp["hifi4"],
                "super_trace_enabled": bool(getattr(dit, "use_image_step_trace", False)) if dit is not None else False,
            }

        def do_GET(self):
            req_path = urllib.parse.urlsplit(self.path).path
            if req_path == "/health":
                self._send_json(
                    eng_mod.HTTP_OK,
                    {
                        "ok": True,
                        "service": "minimax-h3-image-4p150",
                        "model": eng_mod.PNG_META_MODEL_NAME,
                        "dram_mode": dram_mode,
                        "max_refs": eng_mod.MAX_REF_IMAGES,
                        "max_area": eng_mod.MAX_GENERATION_AREA,
                        "pdd_steps": len(engine.pdd_sigmas) - 1,
                        "requests": engine._stats["requests"],
                        "last_s": engine._stats["last_s"],
                        "ref_cache_entries": len(engine._ref_latent_lru),
                        "ref_cache_hits": engine._stats.get("ref_cache_hits", 0),
                        "ref_cache_misses": engine._stats.get("ref_cache_misses", 0),
                        "ref_nvme_hits": engine._stats.get("ref_nvme_hits", 0),
                        "busy": device_lock.locked(),
                        "queue_depth": job_store.metrics_snapshot()["queue_depth"],
                        **self._engine_precision_fields(),
                    },
                )
                return
            if req_path == "/v1/models":
                self._send_json(
                    eng_mod.HTTP_OK,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": eng_mod.PNG_META_MODEL_NAME,
                                "object": "model",
                                "created": eng_mod.MODEL_CREATED_EPOCH,
                                "owned_by": "minimax-h3-tt",
                                "max_refs": eng_mod.MAX_REF_IMAGES,
                                "max_area": eng_mod.MAX_GENERATION_AREA,
                                "pdd_steps": len(engine.pdd_sigmas) - 1,
                                "supports_batch": True,
                                "max_batch": eng_mod.MAX_BATCH_COUNT,
                                **self._engine_precision_fields(),
                            }
                        ],
                    },
                )
                return
            if req_path == "/metrics":
                extra = metrics_provider() if metrics_provider is not None else {}
                jm = job_store.metrics_snapshot()
                pcie, nvme = eng_mod._passive_pcie_and_nvme_telemetry()
                eng_prec = self._engine_precision_fields()
                self._send_json(
                    eng_mod.HTTP_OK,
                    {
                        "ok": True,
                        "service": "minimax-h3-image-4p150",
                        "model": eng_mod.PNG_META_MODEL_NAME,
                        "dram_mode": dram_mode,
                        "active_ckpt": extra.get("active_ckpt"),
                        "active_profile": extra.get("active_profile"),
                        "pristine_hifi4": extra.get("pristine_hifi4"),
                        "video_vae_hi_prec": extra.get("video_vae_hi_prec"),
                        "image_profile": extra.get("image_profile") if extra.get("image_profile") is not None else eng_prec["image_profile"],
                        "image_vae_hi_prec": extra.get("image_vae_hi_prec") if extra.get("image_vae_hi_prec") is not None else eng_prec["image_vae_hi_prec"],
                        "image_vae_bf16_act": extra.get("image_vae_bf16_act") if extra.get("image_vae_bf16_act") is not None else eng_prec["image_vae_bf16_act"],
                        "image_vae_hifi4": extra.get("image_vae_hifi4") if extra.get("image_vae_hifi4") is not None else eng_prec["image_vae_hifi4"],
                        "super_trace_enabled": eng_prec["super_trace_enabled"],
                        "warmed_shapes": list(extra.get("warmed_shapes") or ()),
                        "dram_free_mib_per_card": extra.get("dram_free_mib_per_card"),
                        "fabric_pkt_bytes": extra.get("fabric_pkt_bytes"),
                        "alt_ckpt_materialized": extra.get("alt_ckpt_materialized"),
                        "alt_ckpt_materialize_s": extra.get("alt_ckpt_materialize_s"),
                        "warmup_elapsed_s": extra.get("warmup_elapsed_s"),
                        "uptime_s": extra.get("uptime_s"),
                        "dit_steps": extra.get("dit_steps"),
                        "mean_step_s": extra.get("mean_step_s"),
                        "vae_tiles": extra.get("vae_tiles"),
                        "ckpt_swaps": extra.get("ckpt_swaps"),
                        "max_temp_c": eng_mod._passive_max_bh_temp_c(),
                        "edac_ue": eng_mod._passive_edac_ue_total(),
                        **pcie,
                        "nvme_cache": nvme,
                        "busy": device_lock.locked(),
                        "queue_depth": jm["queue_depth"],
                        "active_job_stage": jm["active_job_stage"],
                        "requests": engine._stats["requests"],
                        "last_s": engine._stats["last_s"],
                        "ref_cache_entries": len(engine._ref_latent_lru),
                        "ref_cache_hits": engine._stats.get("ref_cache_hits", 0),
                        "ref_cache_misses": engine._stats.get("ref_cache_misses", 0),
                        "ref_nvme_hits": engine._stats.get("ref_nvme_hits", 0),
                        "errors_total": jm["errors_total"],
                    },
                )
                return
            if req_path == "/v1/images/scheduler":
                uid = _sched_mod.peer_uid(self.client_address, self.connection.getsockname()[:2])
                if uid != os.getuid() and not eng_mod._verify_image_owner_token(_owner_tok_path, self.headers.get(eng_mod.IMAGE_OWNER_TOKEN_HEADER)):
                    self._send_json(eng_mod.HTTP_FORBIDDEN, {"ok": False, "error": "forbidden"})
                    return
                self._send_json(eng_mod.HTTP_OK, job_store.scheduler_snapshot())
                return
            if req_path.startswith("/v1/images/jobs/"):
                rest = req_path[len("/v1/images/jobs/") :]
                if rest.endswith("/result"):
                    jid = rest[: -len("/result")]
                    code, obj = job_store.peek_result(jid)
                    sent_ok = self._send_json(code, obj)
                    if sent_ok and code == eng_mod.HTTP_OK:
                        job_store.consume_result(jid)
                    return
                if not eng_mod.SAFE_IMAGE_JOB_ID_RE.match(rest):
                    self._send_json(eng_mod.HTTP_BAD_REQUEST, {"ok": False, "error": "invalid job_id"})
                    return
                st = job_store.status(rest)
                if st is None:
                    self._send_json(eng_mod.HTTP_NOT_FOUND, {"ok": False, "error": "job not found"})
                    return
                self._send_json(eng_mod.HTTP_OK, st)
                return
            self._send_json(eng_mod.HTTP_NOT_FOUND, {"ok": False, "error": f"unknown path {req_path}"})

        def do_POST(self):
            req_path = urllib.parse.urlsplit(self.path).path
            if req_path.startswith("/v1/images/jobs/") and req_path.endswith("/cancel"):
                jid = req_path[len("/v1/images/jobs/") : -len("/cancel")]
                if not eng_mod.SAFE_IMAGE_JOB_ID_RE.match(jid):
                    self._send_json(eng_mod.HTTP_BAD_REQUEST, {"ok": False, "error": "invalid job_id"}, close=True)
                    return
                if self.headers.get("Transfer-Encoding"):
                    self._send_json(
                        eng_mod.HTTP_BAD_REQUEST,
                        {"ok": False, "error": "chunked Transfer-Encoding is not supported"},
                        close=True,
                    )
                    return
                clen = self._parse_content_length(allow_zero=True)
                if clen is None:
                    return
                try:
                    if 0 < clen <= eng_mod.CANCEL_DRAIN_MAX_BYTES:
                        self.rfile.read(clen)
                    elif clen > eng_mod.CANCEL_DRAIN_MAX_BYTES:
                        self.close_connection = True
                except OSError:
                    self.close_connection = True
                st = job_store.cancel(jid)
                if st is None:
                    self._send_json(eng_mod.HTTP_NOT_FOUND, {"ok": False, "error": "job not found"}, close=bool(self.close_connection))
                    return
                self._send_json(eng_mod.HTTP_OK, st, close=bool(self.close_connection))
                return

            if req_path == "/v1/images/scheduler":
                uid = _sched_mod.peer_uid(self.client_address, self.connection.getsockname()[:2])
                if uid != os.getuid() and not eng_mod._verify_image_owner_token(_owner_tok_path, self.headers.get(eng_mod.IMAGE_OWNER_TOKEN_HEADER)):
                    self._send_json(eng_mod.HTTP_FORBIDDEN, {"ok": False, "error": "forbidden"}, close=True)
                    return
                raw_b, _ct = self._read_request_body(max_bytes=eng_mod.IMAGE_SCHEDULER_BODY_MAX_BYTES)
                if raw_b is None:
                    return
                try:
                    payload = json.loads(raw_b.decode("utf-8"))
                    if not isinstance(payload, dict):
                        raise _sched_mod.BadSchedulerInputError("body must be JSON object")
                    action = str(payload.get("action") or "").strip().lower()
                    actor = str(payload.get("actor") or _sched_mod.OPERATOR)
                    if action == "priority":
                        prio_kw: dict[str, Any] = {
                            "target_tenant": payload.get("target_tenant"),
                            "target_batch": payload.get("target_batch"),
                            "mode": str(payload.get("mode") or "cap"),
                            "ratio": payload.get("ratio"),
                            "arm_grace_s": payload.get("arm_grace_s"),
                            "handoff_grace_s": payload.get("handoff_grace_s"),
                            "order_id": payload.get("order_id"),
                        }
                        if "cap" in payload:
                            prio_kw["cap"] = payload["cap"]
                        job_store.scheduler.push_priority(actor, **prio_kw)
                        job_store.wake_dispatcher()
                    elif action == "clear":
                        job_store.scheduler.clear_priority(actor, order_id=payload.get("order_id"))
                        job_store.wake_dispatcher()
                    elif action == "hold":
                        job_store.scheduler.set_external_hold(
                            payload.get("hold_s", 0.0),
                            mode=str(payload.get("mode") or "non_priority"),
                            reason=str(payload.get("reason") or ""),
                            actor=actor,
                        )
                        job_store.wake_dispatcher()
                    elif action == "cancel_if_present":
                        res = job_store.cancel_if_present(
                            str(payload.get("work_id") or ""),
                            actor=actor,
                            allowed_tenant=payload.get("allowed_tenant"),
                        )
                        snap = job_store.scheduler_snapshot()
                        snap["cancel"] = res
                        self._send_json(eng_mod.HTTP_OK, snap)
                        return
                    else:
                        raise _sched_mod.BadSchedulerInputError(f"unknown action {action!r}")
                except (_sched_mod.BadSchedulerInputError, ValueError) as exc:
                    code = eng_mod.HTTP_CONFLICT if isinstance(exc, _sched_mod.SchedulerError) else eng_mod.HTTP_BAD_REQUEST
                    self._send_json(code, {"ok": False, "error": str(exc)})
                    return
                self._send_json(eng_mod.HTTP_OK, job_store.scheduler_snapshot())
                return

            if req_path == "/v1/images/jobs":
                if not decode_sem.acquire(blocking=False):
                    self._send_json(
                        eng_mod.HTTP_TOO_MANY_REQUESTS,
                        {"ok": False, "error": "too many concurrent image decode requests; retry shortly"},
                        close=True,
                    )
                    return
                try:
                    body, ct = self._read_request_body()
                    if body is None:
                        return
                    req = eng_mod._parse_image_http_request(ct, body, req_path)
                    uid = _sched_mod.peer_uid(self.client_address, self.connection.getsockname()[:2])
                    tok_ok = eng_mod._verify_image_owner_token(_owner_tok_path, self.headers.get(eng_mod.IMAGE_OWNER_TOKEN_HEADER))
                    req_tenant, req_source = _sched_mod.resolve_caller_attribution(
                        uid=uid,
                        my_uid=os.getuid(),
                        tenant_uids=_tenant_uids,
                        owner_token_valid=tok_ok,
                        client_ip=str(self.client_address[0]) if self.client_address else None,
                        trusted_ips=_trusted_ips,
                        hdr_tenant=self.headers.get(_sched_mod.H3_TENANT_HEADER),
                        hdr_source=self.headers.get(_sched_mod.H3_SOURCE_HEADER),
                        default_local_source="image-api",
                        default_remote_source="lan-client",
                    )
                    _jid, st = job_store.submit(req, tenant=req_tenant, source=req_source)
                except ValueError as exc:
                    self._send_json(eng_mod.HTTP_BAD_REQUEST, {"ok": False, "error": str(exc)})
                    return
                except ImageStoreClosedError as exc:
                    self._send_json(eng_mod.HTTP_SERVICE_UNAVAILABLE, {"ok": False, "error": str(exc)}, close=True)
                    return
                except RuntimeError as exc:
                    self._send_json(eng_mod.HTTP_TOO_MANY_REQUESTS, {"ok": False, "error": str(exc)})
                    return
                except Exception as exc:
                    job_store.record_error()
                    self._send_json(eng_mod.HTTP_INTERNAL_ERROR, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
                    return
                finally:
                    decode_sem.release()
                self._send_json(eng_mod.HTTP_ACCEPTED, st)
                return

            if req_path not in ("/v1/images/generations", "/v1/images/edits"):
                self._send_json(eng_mod.HTTP_NOT_FOUND, {"ok": False, "error": f"unknown path {req_path}"}, close=True)
                return
            if not decode_sem.acquire(blocking=False):
                self._send_json(
                    eng_mod.HTTP_TOO_MANY_REQUESTS,
                    {"ok": False, "error": "too many concurrent image decode requests; retry shortly"},
                    close=True,
                )
                return
            try:
                body, ct = self._read_request_body()
                if body is None:
                    return
                req = eng_mod._parse_image_http_request(ct, body, req_path)
            except ImageStoreClosedError as exc:
                self._send_json(eng_mod.HTTP_SERVICE_UNAVAILABLE, {"ok": False, "error": str(exc)}, close=True)
                return
            except ValueError as exc:
                self._send_json(eng_mod.HTTP_BAD_REQUEST, {"ok": False, "error": str(exc)})
                return
            except Exception as exc:
                job_store.record_error()
                self._send_json(eng_mod.HTTP_INTERNAL_ERROR, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
                return
            finally:
                decode_sem.release()
            uid_s = _sched_mod.peer_uid(self.client_address, self.connection.getsockname()[:2])
            tok_s = eng_mod._verify_image_owner_token(_owner_tok_path, self.headers.get(eng_mod.IMAGE_OWNER_TOKEN_HEADER))
            sync_tenant, sync_source = _sched_mod.resolve_caller_attribution(
                uid=uid_s,
                my_uid=os.getuid(),
                tenant_uids=_tenant_uids,
                owner_token_valid=tok_s,
                client_ip=str(self.client_address[0]) if self.client_address else None,
                trusted_ips=_trusted_ips,
                hdr_tenant=self.headers.get(_sched_mod.H3_TENANT_HEADER),
                hdr_source=self.headers.get(_sched_mod.H3_SOURCE_HEADER),
                default_local_source="image-api",
                default_remote_source="lan-client",
            )
            try:
                with job_store.track_sync_run(req, tenant=sync_tenant, source=sync_source, defer_dispatch=True) as sync_tr:
                    with _dev_ctx():
                        sync_tr.mark_dispatched()
                        data_items, timing = eng_mod._run_image_batch_with_overlapped_png(engine, req)
                        sync_tr.set_timing(timing)
                print(
                    f"[h3-image-http] {req_path} {timing['out_size']} n={req['batch_n']} refs={timing['n_refs']} "
                    f"S={timing['S']} total={timing['total_s']:.2f}s "
                    f"(qwen={timing['qwen_s']:.2f} ref_enc={timing['ref_enc_s']:.2f} "
                    f"tr={timing['refiner_s']:.2f} dit={timing['dit_s']:.2f} "
                    f"vae={timing['vae_s']:.2f} png={timing['png_s']:.2f})",
                    flush=True,
                )
                self._send_json(
                    eng_mod.HTTP_OK,
                    {
                        "created": int(time.time()),
                        "data": data_items,
                        "timing": timing,
                    },
                )
            except ImageStoreClosedError as exc:
                self._send_json(eng_mod.HTTP_SERVICE_UNAVAILABLE, {"ok": False, "error": str(exc)}, close=True)
                return
            except ImageJobCancelledError as exc:
                self._send_json(eng_mod.HTTP_CONFLICT, {"ok": False, "error": str(exc)})
                return
            except ValueError as exc:
                self._send_json(eng_mod.HTTP_BAD_REQUEST, {"ok": False, "error": str(exc)})
            except Exception as exc:
                job_store.record_error()
                self._send_json(eng_mod.HTTP_INTERNAL_ERROR, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    srv = eng_mod._ReusableImageHTTPServer((host, port), Handler)
    srv.job_store = job_store  # type: ignore[attr-defined]
    th = threading.Thread(target=srv.serve_forever, name="h3-image-http", daemon=True)
    th.start()
    return srv, th
