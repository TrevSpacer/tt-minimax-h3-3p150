# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Extracted parallel ref-conditioning (image/video/audio + NVMe ref cache) and async Gaussian noise prefetch for h3_3card_nodes.

Zero direct imports of h3_3card_vae_fast; all cross-leaf and facade hooks route through `n3_mod`.
"""

from __future__ import annotations

import hashlib
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch

VAE_SPATIAL_DOWNSAMPLE = 16


def _stitch_encoded_tiles(
    n3_mod: Any,
    model,
    moments: list[torch.Tensor],
    y_idx: list[int],
    y_overlap: list[int],
    x_idx: list[int],
    x_overlap: list[int],
    dtype: torch.dtype,
    device,
) -> torch.Tensor:
    n_cols = len(x_idx)
    rows = [
        [moments[i * n_cols + j].to(dtype=dtype, device=device) for j in range(n_cols)]
        for i in range(len(y_idx))
    ]
    latent_y_overlap = [o // model.vae_ratio for o in y_overlap]
    latent_x_overlap = [o // model.vae_ratio for o in x_overlap]

    row_strips = []
    for row in rows:
        result_row = []
        for j, tile in enumerate(row):
            if j > 0 and latent_x_overlap[j - 1] > 0:
                tile = model.blend(row[j - 1], tile, latent_x_overlap[j - 1], dim=-1)
            if j < len(row) - 1 and latent_x_overlap[j] > 0:
                tile = tile[..., :, : -latent_x_overlap[j]]
            result_row.append(tile)
        row_strips.append(torch.cat(result_row, dim=-1))
    result_rows = []
    for i, strip in enumerate(row_strips):
        out_s = (
            model.blend(row_strips[i - 1], strip, latent_y_overlap[i - 1], dim=-2)
            if (i > 0 and latent_y_overlap[i - 1] > 0)
            else strip
        )
        if i < len(row_strips) - 1 and latent_y_overlap[i] > 0:
            out_s = out_s[..., : -latent_y_overlap[i], :]
        result_rows.append(out_s)
    return torch.cat(result_rows, dim=-2)


def _finalize_encoded_moments(n3_mod: Any, vae, model, moments: torch.Tensor) -> torch.Tensor:
    mean = torch.chunk(moments.float(), 2, dim=1)[0]
    latents_mean = model.latents_mean.view(1, -1, 1, 1, 1).to(mean)
    latents_std = model.latents_std.view(1, -1, 1, 1, 1).to(mean)
    out = (mean - latents_mean) / latents_std
    out_dev = getattr(vae, "output_device", out.device)
    out_dt_fn = getattr(vae, "vae_output_dtype", None)
    out_dt = out_dt_fn() if callable(out_dt_fn) else out.dtype
    out = out.to(device=out_dev, dtype=out_dt)
    fmt_fn = getattr(vae, "format_encoded", None)
    if callable(fmt_fn):
        out = fmt_fn(out)
    return out


def _call_vae_encode_chunks(n3_mod: Any, sock_path: str, tiles: list[torch.Tensor], max_batch_tiles: int) -> list[torch.Tensor]:
    if not tiles:
        return []
    out: list[torch.Tensor] = []
    t_fr = int(tiles[0].shape[2])
    t0 = time.perf_counter()
    n_batches = (len(tiles) + max_batch_tiles - 1) // max_batch_tiles
    pbar = n3_mod._make_progress_bar(n_batches) if n_batches > 1 else None
    for pos in range(0, len(tiles), max_batch_tiles):
        n3_mod._check_comfy_interrupted()
        chunk = tiles[pos : pos + max_batch_tiles]
        same_shape = all(t.shape == chunk[0].shape and t.dtype == chunk[0].dtype for t in chunk)
        if same_shape:
            raw_enc = {"t_packed": torch.cat(chunk, dim=0).contiguous()}
        else:
            raw_enc = {f"t{i}": t for i, t in enumerate(chunk)}
        _, resp = n3_mod._call_h6_raw(sock_path, "vae_encode_batch", raw_enc, extra_hdr={"n": len(chunk)})
        if "m_packed" in resp:
            mp = resp["m_packed"]
            moms = [mp[i : i + 1] for i in range(len(chunk))]
        elif "m0" in resp:
            moms = [resp[f"m{i}"] for i in range(len(chunk))]
        else:
            moms = resp["moments"]
        out.extend(moms)
        if pbar is not None:
            pbar.update(1)
    dt = time.perf_counter() - t0
    print(
        f"[h3-3card] DP=2 batched ref VAE encode: {len(tiles)}x{t_fr}f tiles in {dt:.2f}s "
        f"({dt * 1000.0 / max(1, len(tiles)):.1f} ms/tile eff)",
        flush=True,
    )
    return out


def _get_ref_nvme_cache(n3_mod: Any, namespace: str):
    """Return optional security-hardened 0o700 O_NOFOLLOW zero-pickle NVMe cache for ref2va clips/images."""
    for d in (os.path.dirname(os.path.abspath(__file__)), *n3_mod.FAST_MEDIA_FALLBACK_DIRS):
        if d and os.path.isdir(d) and d not in sys.path:
            sys.path.append(d)
    try:
        import h3_weight_cache as wc
    except Exception:
        return None
    if not wc.ref_nvme_cache_enabled():
        return None
    root = wc.get_ref_nvme_cache_root()
    caches = getattr(n3_mod._SHARED_RT, "nvme_ref_caches", None)
    if caches is None:
        caches = {}
        n3_mod._SHARED_RT.nvme_ref_caches = caches
    key = (namespace, str(root))
    c = caches.get(key)
    if c is None:
        c = wc.NvmeTensorDiskCache(root, namespace=namespace)
        caches[key] = c
    return c


def _ref_nvme_key(n3_mod: Any, kind: str, content_hash: bytes, vae=None, model=None) -> str:
    h = hashlib.blake2b(digest_size=n3_mod.CONTENT_HASH_BYTES)
    h.update(f"h3_ref_v1|{kind}|".encode("ascii"))
    if vae is not None:
        out_dt_fn = getattr(vae, "vae_output_dtype", None)
        out_dt = out_dt_fn() if callable(out_dt_fn) else getattr(vae, "vae_dtype", "")
        h.update(f"{out_dt}|".encode("ascii"))
    if model is not None:
        h.update(f"{getattr(model, 'clip_length', '')}|{getattr(model, 'token_drop', '')}|".encode("ascii"))
        lm = getattr(model, "latents_mean", None)
        ls = getattr(model, "latents_std", None)
        if torch.is_tensor(lm):
            h.update(lm.detach().cpu().float().contiguous().view(torch.uint8).numpy().tobytes())
        if torch.is_tensor(ls):
            h.update(ls.detach().cpu().float().contiguous().view(torch.uint8).numpy().tobytes())
    h.update(content_hash)
    return h.hexdigest()


def _batch_encode_ref_images(n3_mod: Any, vae, img_list: list[torch.Tensor]) -> list[torch.Tensor]:
    """Encode 1..N resized [1, H, W, 3] reference images via content-hashed LRU + optional NVMe cache + single batched DP=4 RPC."""
    if not img_list:
        return []
    use_cache = n3_mod._ref_cache_enabled()
    nvme_cache = n3_mod._get_ref_nvme_cache("ref_img") if use_cache else None
    model = getattr(vae, "first_stage_model", None)
    vae_id = id(model) if model is not None else id(vae)
    results: list[torch.Tensor | None] = [None] * len(img_list)
    misses: list[tuple[int, torch.Tensor, tuple | None, str | None]] = []
    nvme_hits = 0

    for idx, img in enumerate(img_list):
        chash = n3_mod._tensor_content_hash(img) if use_cache else None
        ckey = ("img", vae_id, chash) if chash is not None else None
        nkey = n3_mod._ref_nvme_key("img", chash, vae, model) if (chash is not None and nvme_cache is not None) else None
        hit = n3_mod._REF_IMG_LATENT_CACHE.get(ckey) if ckey is not None else None
        if hit is None and nkey is not None and nvme_cache is not None:
            disk_hit = nvme_cache.get(nkey)
            if disk_hit is not None and "z" in disk_hit[0]:
                hit = disk_hit[0]["z"]
                if ckey is not None:
                    n3_mod._REF_IMG_LATENT_CACHE.put(ckey, hit)
                nvme_hits += 1
        if hit is not None:
            results[idx] = hit
        else:
            misses.append((idx, img, ckey, nkey))

    if not misses:
        src_tag = f"NVMe={nvme_hits}" if nvme_hits else "RAM"
        print(f"[h3-3card] Ref image VAE cache HIT ({len(img_list)}/{len(img_list)}, {src_tag}, 0.00s)", flush=True)
        return [r for r in results if r is not None]

    can_batch = (
        model is not None
        and getattr(model, "_h3_fast_patched", False)
        and getattr(model, "tiling", True)
        and bool(getattr(model, "_h3_fast_sock", ""))
    )

    if not can_batch:
        for idx, img, ckey, nkey in misses:
            z = vae.encode(img)
            results[idx] = z
            if ckey is not None:
                n3_mod._REF_IMG_LATENT_CACHE.put(ckey, z)
            if nkey is not None and nvme_cache is not None:
                try:
                    nvme_cache.put(nkey, {"z": z})
                except Exception as exc:
                    print(f"[h3-3card] WARN: ref_img NVMe cache write failed ({exc})", flush=True)
        return [r for r in results if r is not None]

    sock_path = model._h3_fast_sock
    vae_dtype = getattr(vae, "vae_dtype", torch.float32)
    vae_dev = getattr(vae, "device", torch.device("cpu"))
    all_tiles: list[torch.Tensor] = []
    batch_meta: list[tuple[int, tuple | None, str | None, int, int, list, list, list, list, torch.dtype]] = []
    fallback_misses: list[tuple[int, torch.Tensor, tuple | None, str | None]] = []

    for idx, img, ckey, nkey in misses:
        pix = img
        crop_fn = getattr(vae, "vae_encode_crop_pixels", None)
        if callable(crop_fn):
            pix = crop_fn(pix)
        x = pix.movedim(-1, 1).movedim(1, 0).unsqueeze(0)
        x = vae.process_input(x).to(vae_dtype)
        x = model._normalize_pixels(x.to(vae_dev))
        height, width = int(x.shape[-2]), int(x.shape[-1])
        y_idx, y_len, y_ov = model.split_tiles(height)
        x_idx, x_len, x_ov = model.split_tiles(width)
        if any(yl != n3_mod.VAE_ENC_TILE_HW for yl in y_len) or any(xl != n3_mod.VAE_ENC_TILE_HW for xl in x_len):
            fallback_misses.append((idx, img, ckey, nkey))
            continue
        start_off = len(all_tiles)
        for i_pos, i_len in zip(y_idx, y_len):
            for j_pos, j_len in zip(x_idx, x_len):
                all_tiles.append(
                    x[..., i_pos : i_pos + i_len, j_pos : j_pos + j_len].detach().cpu().to(torch.bfloat16).contiguous()
                )
        batch_meta.append((idx, ckey, nkey, start_off, len(all_tiles) - start_off, y_idx, y_ov, x_idx, x_ov, x.dtype))

    if all_tiles:
        all_moments = n3_mod._call_vae_encode_chunks(sock_path, all_tiles, n3_mod.REF_ENC_IMG_MAX_BATCH_TILES)
        for idx, ckey, nkey, start_off, count, y_idx, y_ov, x_idx, x_ov, x_dt in batch_meta:
            moms = all_moments[start_off : start_off + count]
            stitched = n3_mod._stitch_encoded_tiles(model, moms, y_idx, y_ov, x_idx, x_ov, x_dt, vae_dev)
            stitched = stitched[:, :, -1:, :, :]
            z = n3_mod._finalize_encoded_moments(vae, model, stitched)
            results[idx] = z
            if ckey is not None:
                n3_mod._REF_IMG_LATENT_CACHE.put(ckey, z)
            if nkey is not None and nvme_cache is not None:
                try:
                    nvme_cache.put(nkey, {"z": z})
                except Exception as exc:
                    print(f"[h3-3card] WARN: ref_img NVMe cache write failed ({exc})", flush=True)

    for idx, img, ckey, nkey in fallback_misses:
        z = vae.encode(img)
        results[idx] = z
        if ckey is not None:
            n3_mod._REF_IMG_LATENT_CACHE.put(ckey, z)
        if nkey is not None and nvme_cache is not None:
            try:
                nvme_cache.put(nkey, {"z": z})
            except Exception as exc:
                print(f"[h3-3card] WARN: ref_img NVMe cache write failed ({exc})", flush=True)

    return [r for r in results if r is not None]


def _batch_encode_ref_videos(n3_mod: Any, vae, vid_list: list[torch.Tensor]) -> list[torch.Tensor]:
    """Encode 1..N frame-snapped [N, H, W, 3] reference videos via LRU + optional NVMe cache + single batched 17f DP=4 RPC."""
    if not vid_list:
        return []
    use_cache = n3_mod._ref_cache_enabled()
    nvme_cache = n3_mod._get_ref_nvme_cache("ref_vid") if use_cache else None
    model = getattr(vae, "first_stage_model", None)
    vae_id = id(model) if model is not None else id(vae)
    results: list[torch.Tensor | None] = [None] * len(vid_list)
    misses: list[tuple[int, torch.Tensor, tuple | None, str | None]] = []
    nvme_hits = 0

    for idx, frames in enumerate(vid_list):
        chash = n3_mod._tensor_content_hash(frames) if use_cache else None
        ckey = ("vid", vae_id, chash) if chash is not None else None
        nkey = n3_mod._ref_nvme_key("vid", chash, vae, model) if (chash is not None and nvme_cache is not None) else None
        hit = n3_mod._REF_VID_LATENT_CACHE.get(ckey) if ckey is not None else None
        if hit is None and nkey is not None and nvme_cache is not None:
            disk_hit = nvme_cache.get(nkey)
            if disk_hit is not None and "z" in disk_hit[0]:
                hit = disk_hit[0]["z"]
                if ckey is not None:
                    n3_mod._REF_VID_LATENT_CACHE.put(ckey, hit)
                nvme_hits += 1
        if hit is not None:
            results[idx] = hit
        else:
            misses.append((idx, frames, ckey, nkey))

    if not misses:
        src_tag = f"NVMe={nvme_hits}" if nvme_hits else "RAM"
        print(f"[h3-3card] Ref video VAE cache HIT ({len(vid_list)}/{len(vid_list)}, {src_tag}, 0.00s)", flush=True)
        return [r for r in results if r is not None]

    clip_len = int(getattr(model, "clip_length", 0)) if model is not None else 0
    can_batch = (
        model is not None
        and getattr(model, "_h3_fast_patched", False)
        and getattr(model, "tiling", True)
        and bool(getattr(model, "_h3_fast_sock", ""))
        and clip_len in n3_mod.VAE_ENC_FRAMES
    )

    if not can_batch:
        for idx, frames, ckey, nkey in misses:
            z = vae.encode(frames)
            results[idx] = z
            if ckey is not None:
                n3_mod._REF_VID_LATENT_CACHE.put(ckey, z)
            if nkey is not None and nvme_cache is not None:
                try:
                    nvme_cache.put(nkey, {"z": z})
                except Exception as exc:
                    print(f"[h3-3card] WARN: ref_vid NVMe cache write failed ({exc})", flush=True)
        return [r for r in results if r is not None]

    sock_path = model._h3_fast_sock
    vae_dtype = getattr(vae, "vae_dtype", torch.float32)
    vae_dev = getattr(vae, "device", torch.device("cpu"))
    all_tiles: list[torch.Tensor] = []
    vid_meta: list[tuple[int, tuple | None, str | None, list[tuple[int, int]], list, list, list, list, torch.dtype]] = []
    fallback_misses: list[tuple[int, torch.Tensor, tuple | None, str | None]] = []

    for idx, frames, ckey, nkey in misses:
        pix = frames
        crop_fn = getattr(vae, "vae_encode_crop_pixels", None)
        if callable(crop_fn):
            pix = crop_fn(pix)
        x_full = pix.movedim(-1, 1).movedim(1, 0).unsqueeze(0)
        x_full = vae.process_input(x_full).to(vae_dtype)
        height, width = int(x_full.shape[-2]), int(x_full.shape[-1])
        y_idx, y_len, y_ov = model.split_tiles(height)
        x_idx, x_len, x_ov = model.split_tiles(width)
        if any(yl != n3_mod.VAE_ENC_TILE_HW for yl in y_len) or any(xl != n3_mod.VAE_ENC_TILE_HW for xl in x_len):
            fallback_misses.append((idx, frames, ckey, nkey))
            continue
        clip_spans: list[tuple[int, int]] = []
        n_clips = math.ceil(int(x_full.shape[2]) / clip_len)
        for ci in range(n_clips):
            clip_x = x_full[:, :, ci * clip_len : (ci + 1) * clip_len, :, :].to(vae_dev)
            if clip_x.shape[2] < clip_len:
                pad_f = clip_x[:, :, -1:].repeat(1, 1, clip_len - clip_x.shape[2], 1, 1)
                clip_x = torch.cat([clip_x, pad_f], dim=2)
            clip_x = model._normalize_pixels(clip_x)
            start_off = len(all_tiles)
            for i_pos, i_len in zip(y_idx, y_len):
                for j_pos, j_len in zip(x_idx, x_len):
                    all_tiles.append(
                        clip_x[..., i_pos : i_pos + i_len, j_pos : j_pos + j_len]
                        .detach()
                        .cpu()
                        .to(torch.bfloat16)
                        .contiguous()
                    )
            clip_spans.append((start_off, len(all_tiles) - start_off))
        vid_meta.append((idx, ckey, nkey, clip_spans, y_idx, y_ov, x_idx, x_ov, x_full.dtype))

    if all_tiles:
        all_moments = n3_mod._call_vae_encode_chunks(sock_path, all_tiles, n3_mod.REF_ENC_VID_MAX_BATCH_TILES)
        token_drop = int(getattr(model, "token_drop", 0))
        for idx, ckey, nkey, clip_spans, y_idx, y_ov, x_idx, x_ov, x_dt in vid_meta:
            z_clips = []
            for start_off, count in clip_spans:
                moms = all_moments[start_off : start_off + count]
                z_clips.append(n3_mod._stitch_encoded_tiles(model, moms, y_idx, y_ov, x_idx, x_ov, x_dt, vae_dev))
            moments = torch.cat(z_clips, dim=2)
            if token_drop > 0:
                moments = moments[:, :, :-token_drop]
            z = n3_mod._finalize_encoded_moments(vae, model, moments)
            results[idx] = z
            if ckey is not None:
                n3_mod._REF_VID_LATENT_CACHE.put(ckey, z)
            if nkey is not None and nvme_cache is not None:
                try:
                    nvme_cache.put(nkey, {"z": z})
                except Exception as exc:
                    print(f"[h3-3card] WARN: ref_vid NVMe cache write failed ({exc})", flush=True)

    for idx, frames, ckey, nkey in fallback_misses:
        z = vae.encode(frames)
        results[idx] = z
        if ckey is not None:
            n3_mod._REF_VID_LATENT_CACHE.put(ckey, z)
        if nkey is not None and nvme_cache is not None:
            try:
                nvme_cache.put(nkey, {"z": z})
            except Exception as exc:
                print(f"[h3-3card] WARN: ref_vid NVMe cache write failed ({exc})", flush=True)

    return [r for r in results if r is not None]


def _normalize_ref_audio_stereo(n3_mod: Any, waveform: torch.Tensor) -> torch.Tensor:
    """Normalize [L], [C, L], or [B, C, L] reference audio to stereo [1, 2, L]."""
    if waveform.ndim == 1:
        wav = waveform.unsqueeze(0).unsqueeze(0)
    elif waveform.ndim == n3_mod.STEREO_CHANNELS:
        wav = waveform.unsqueeze(0)
    elif waveform.ndim == n3_mod.REF_AUDIO_BATCH_NDIM:
        if int(waveform.shape[0]) < 1:
            raise ValueError(f"Empty audio waveform batch shape {tuple(waveform.shape)}")
        wav = waveform[:1]
    else:
        raise ValueError(f"Unsupported audio waveform rank {waveform.ndim} (shape {tuple(waveform.shape)})")
    ch = int(wav.shape[1])
    if ch < 1 or int(wav.shape[2]) < 1:
        raise ValueError(f"Empty audio waveform shape {tuple(waveform.shape)}")
    if ch == 1:
        return wav.repeat(1, n3_mod.STEREO_CHANNELS, 1)
    if ch > n3_mod.STEREO_CHANNELS:
        return wav[:, :n3_mod.STEREO_CHANNELS, :]
    return wav


def _resample_ref_audio(n3_mod: Any, wav: torch.Tensor, sr: int, target_sr: int) -> torch.Tensor:
    if sr == target_sr:
        return wav
    try:
        import comfy.audio as comfy_audio

        return comfy_audio.resample(wav, sr, target_sr)
    except Exception:
        import torchaudio

        return torchaudio.functional.resample(wav, sr, target_sr)


def _ref_aud_nvme_key(n3_mod: Any, sr: int, vae_sr: int, content_hash: bytes, audio_vae=None) -> str:
    h = hashlib.blake2b(digest_size=n3_mod.CONTENT_HASH_BYTES)
    vae_tag = type(audio_vae).__name__ if audio_vae is not None else ""
    h.update(f"h3_ref_aud_v1|{sr}|{vae_sr}|{vae_tag}|".encode("ascii"))
    h.update(content_hash)
    return h.hexdigest()


def _encode_ref_audio_cached(n3_mod: Any, audio_vae, audio: dict) -> tuple[torch.Tensor, int]:
    waveform = n3_mod._normalize_ref_audio_stereo(audio["waveform"])
    sr = int(audio["sample_rate"])
    vae_sr = int(getattr(audio_vae, "audio_sample_rate", n3_mod.DEFAULT_REF_AUDIO_SR))
    use_cache = n3_mod._ref_cache_enabled()
    chash = n3_mod._tensor_content_hash(waveform) if use_cache else None
    ckey = ("aud", id(audio_vae), sr, chash) if chash is not None else None
    nvme_cache = n3_mod._get_ref_nvme_cache("ref_aud") if use_cache else None
    nkey = n3_mod._ref_aud_nvme_key(sr, vae_sr, chash, audio_vae) if (chash is not None and nvme_cache is not None) else None
    if ckey is not None:
        hit = n3_mod._REF_AUD_LATENT_CACHE.get(ckey)
        if hit is not None:
            return hit
    if nkey is not None and nvme_cache is not None:
        disk_hit = nvme_cache.get(nkey)
        if disk_hit is not None and "z" in disk_hit[0]:
            z = disk_hit[0]["z"]
            res = (z, int(z.shape[-1]))
            if ckey is not None:
                n3_mod._REF_AUD_LATENT_CACHE.put(ckey, res)
            print("[h3-3card] Ref audio VAE cache HIT (NVMe, 0.00s)", flush=True)
            return res
    wav = n3_mod._resample_ref_audio(waveform, sr, vae_sr)
    with n3_mod._CpuThreadCap(n3_mod.AUDIO_VAE_CPU_THREADS):
        z = audio_vae.encode(wav.movedim(1, -1))
    res = (z, int(z.shape[-1]))
    if ckey is not None:
        n3_mod._REF_AUD_LATENT_CACHE.put(ckey, res)
    if nkey is not None and nvme_cache is not None:
        try:
            nvme_cache.put(nkey, {"z": z})
        except Exception as exc:
            print(f"[h3-3card] WARN: ref_aud NVMe cache write failed ({exc})", flush=True)
    return res


def _run_ref2va_conditioning_parallel(
    n3_mod: Any,
    clip,
    vae,
    audio_vae,
    prompt: str,
    ref_items: list[dict],
    img_specs: list[tuple[torch.Tensor, int, int]],
    vid_specs: list[tuple[torch.Tensor, int, int, dict | None]],
    aud_specs: list[dict],
) -> tuple[list, list[dict]]:
    """Overlap Card 2 Qwen3-VL, Cards 0+1 DP=2 batched Video VAE Enc, and CPU Audio VAE Enc (bit-exact)."""
    in_inf_mode = torch.is_inference_mode_enabled()

    def _run_qwen():
        with torch.inference_mode(in_inf_mode), torch.no_grad():
            tokens = clip.tokenize(prompt, minimax_ref_items=ref_items)
            return clip.encode_from_tokens_scheduled(tokens)

    def _run_video_vae():
        if vae is None:
            return [], []
        with torch.inference_mode(in_inf_mode), torch.no_grad():
            img_zs = n3_mod._batch_encode_ref_images(vae, [sp[0] for sp in img_specs])
            vid_zs = n3_mod._batch_encode_ref_videos(vae, [sp[0] for sp in vid_specs])
            return img_zs, vid_zs

    def _run_audio_vae():
        if audio_vae is None:
            return [(None, 0)] * len(vid_specs), []
        with torch.inference_mode(in_inf_mode), torch.no_grad():
            vid_auds = [
                n3_mod._encode_ref_audio_cached(audio_vae, sp[n3_mod.VID_SPEC_SOUNDTRACK_IDX])
                if (vae is not None and sp[n3_mod.VID_SPEC_SOUNDTRACK_IDX] is not None)
                else (None, 0)
                for sp in vid_specs
            ]
            standalone_auds = [n3_mod._encode_ref_audio_cached(audio_vae, aud) for aud in aud_specs]
            return vid_auds, standalone_auds

    t0 = time.perf_counter()
    can_parallel_qwen = isinstance(clip, n3_mod._TTCard2CLIP) or bool(getattr(clip, "_h3_card2_clip", False))
    has_video_work = vae is not None and bool(img_specs or vid_specs)
    has_audio_work = audio_vae is not None and bool(
        aud_specs or (vae is not None and any(sp[n3_mod.VID_SPEC_SOUNDTRACK_IDX] is not None for sp in vid_specs))
    )

    if can_parallel_qwen and (has_video_work or has_audio_work):
        with ThreadPoolExecutor(max_workers=n3_mod.REF_COND_WORKERS) as pool:
            f_qwen = pool.submit(_run_qwen)
            f_vid = pool.submit(_run_video_vae) if has_video_work else None
            f_aud = pool.submit(_run_audio_vae) if has_audio_work else None
            cond = f_qwen.result()
            img_zs, vid_zs = f_vid.result() if f_vid is not None else ([], [])
            vid_auds, standalone_auds = (
                f_aud.result() if f_aud is not None else ([(None, 0)] * len(vid_specs), [])
            )
    else:
        img_zs, vid_zs = _run_video_vae() if has_video_work else ([], [])
        vid_auds, standalone_auds = (
            _run_audio_vae() if has_audio_work else ([(None, 0)] * len(vid_specs), [])
        )
        cond = _run_qwen()

    ref_blocks: list[dict] = []
    for (_, th, tw), z in zip(img_specs, img_zs):
        ref_blocks.append({"kind": "image", "latent_h": th // VAE_SPATIAL_DOWNSAMPLE, "latent_w": tw // VAE_SPATIAL_DOWNSAMPLE, "latent": z})
    for (_, ch, cw, _st), z, (audio_latent, ref_audio_t) in zip(vid_specs, vid_zs, vid_auds):
        ref_blocks.append(
            {
                "kind": "video_audio" if ref_audio_t else "video",
                "latent_t": int(z.shape[2]),
                "latent_h": ch // VAE_SPATIAL_DOWNSAMPLE,
                "latent_w": cw // VAE_SPATIAL_DOWNSAMPLE,
                "ref_audio_t": ref_audio_t,
                "latent": z,
                "audio_latent": audio_latent,
            }
        )
    for audio_latent, ref_audio_t in standalone_auds:
        ref_blocks.append({"kind": "audio", "ref_audio_t": ref_audio_t, "audio_latent": audio_latent})

    dt = time.perf_counter() - t0
    if img_specs or vid_specs or aud_specs:
        print(
            f"[h3-3card] Parallel ref2va conditioning ({len(img_specs)} img, {len(vid_specs)} vid, "
            f"{sum(1 for sp in vid_specs if sp[n3_mod.VID_SPEC_SOUNDTRACK_IDX] is not None) + len(aud_specs)} aud): {dt:.2f}s total",
            flush=True,
        )
    return cond, ref_blocks


def _install_parallel_ref_conditioning(n3_mod: Any) -> bool:
    """Idempotently upgrade MiniMaxH3ReferenceToVideo & MiniMaxH3ImageToVideo (incl. ComfyUI 0.50.0 NODE_CLASS_MAPPINGS)."""
    try:
        import node_helpers
        from comfy_api.latest import io as comfy_io
    except Exception:
        return False

    # Collect EVERY loaded module copy of nodes_minimax_h3: ComfyUI 0.50.0 loads comfy_extras/nodes_minimax_h3.py
    # under its full path key in sys.modules (used by nodes.NODE_CLASS_MAPPINGS), distinct from comfy_extras.nodes_minimax_h3!
    target_mods: list = []
    seen_ids: set[int] = set()

    def _add_mod(m) -> None:
        if m is not None and id(m) not in seen_ids:
            seen_ids.add(id(m))
            target_mods.append(m)

    nodes_mod = sys.modules.get("nodes")
    if nodes_mod is not None:
        ncm = getattr(nodes_mod, "NODE_CLASS_MAPPINGS", None)
        if isinstance(ncm, dict):
            for cname in ("MiniMaxH3ReferenceToVideo", "MiniMaxH3ImageToVideo"):
                cls_reg = ncm.get(cname)
                if cls_reg is not None:
                    _add_mod(sys.modules.get(getattr(cls_reg, "__module__", "")))
    try:
        from comfy_extras import nodes_minimax_h3 as _nmh3_std

        _add_mod(_nmh3_std)
    except Exception:
        pass
    if not target_mods:
        return False

    patched_any = False
    for nmh3 in target_mods:
        ref_cls = getattr(nmh3, "MiniMaxH3ReferenceToVideo", None)
        if ref_cls is not None and not getattr(ref_cls.execute, "_h3_parallel_cond", False):
            patched_any = True

            def _make_fast_ref_execute(mod_ref):
                @classmethod
                def fast_ref_execute(
                    cls,
                    clip,
                    prompt,
                    width,
                    height,
                    length,
                    ref_image_size="match",
                    vae=None,
                    audio_vae=None,
                    ref_images=None,
                    ref_videos=None,
                    ref_video_audios=None,
                    ref_audios=None,
                ):
                    latent, frame_count = mod_ref._empty_av_latent(width, height, length)
                    ref_items: list[dict] = []
                    img_specs: list[tuple[torch.Tensor, int, int]] = []
                    vid_specs: list[tuple[torch.Tensor, int, int, dict | None]] = []
                    aud_specs: list[dict] = []

                    for img in (ref_images or {}).values():
                        if img is None:
                            continue
                        h, w = img.shape[1], img.shape[2]
                        if ref_image_size == "match":
                            scale = min(1.0, math.sqrt((width * height) / (w * h)))
                        else:
                            scale = min(1.0, mod_ref.REF_IMAGE_SHORT_EDGE / min(w, h))
                        tw = max(mod_ref.CANVAS_MULTIPLE, round(w * scale / mod_ref.CANVAS_MULTIPLE) * mod_ref.CANVAS_MULTIPLE)
                        th = max(mod_ref.CANVAS_MULTIPLE, round(h * scale / mod_ref.CANVAS_MULTIPLE) * mod_ref.CANVAS_MULTIPLE)
                        resized = mod_ref._resize(img[:1], tw, th, "disabled")
                        ref_items.append({"type": "image", "data": resized})
                        img_specs.append((resized, th, tw))

                    ref_video_audios = ref_video_audios or {}
                    for name, video_frames in (ref_videos or {}).items():
                        if video_frames is None:
                            continue
                        soundtrack = ref_video_audios.get("ref_video_audio_" + name.rsplit("_", 1)[-1])
                        vh, vw = video_frames.shape[1], video_frames.shape[2]
                        cw, ch = mod_ref.adapt_canvas(vw, vh)
                        if vw * vh < cw * ch:
                            cw = max(mod_ref.CANVAS_MULTIPLE, round(vw / mod_ref.CANVAS_MULTIPLE) * mod_ref.CANVAS_MULTIPLE)
                            ch = max(mod_ref.CANVAS_MULTIPLE, round(vh / mod_ref.CANVAS_MULTIPLE) * mod_ref.CANVAS_MULTIPLE)
                        frames = mod_ref._resize(video_frames, cw, ch, "disabled")
                        if frames.shape[0] > frame_count:
                            frames = frames[:frame_count]
                        n = frames.shape[0]
                        if n < n3_mod.REF_VIDEO_MIN_FRAMES:
                            raise ValueError("MiniMax H3 reference videos need at least 5 frames (~0.2s at 24 fps)")
                        while n % n3_mod.REF_VIDEO_FRAME_STEP != n3_mod.REF_VIDEO_MIN_FRAMES:
                            n -= 1
                        frames = frames[:n]
                        if soundtrack is not None:
                            ref_items.append({"type": "audio"})
                        sample_idx = list(range(0, frames.shape[0], mod_ref.FPS // 2))
                        qwen_frames = frames[sample_idx]
                        ref_items.append(
                            {
                                "type": "video",
                                "data": qwen_frames,
                                "timestamps": [i / 2.0 for i in range(len(sample_idx))],
                            }
                        )
                        vid_specs.append((frames, ch, cw, soundtrack))

                    for audio in (ref_audios or {}).values():
                        if audio is None:
                            continue
                        ref_items.append({"type": "audio"})
                        aud_specs.append(audio)

                    cond, ref_blocks = n3_mod._run_ref2va_conditioning_parallel(
                        clip, vae, audio_vae, prompt, ref_items, img_specs, vid_specs, aud_specs
                    )
                    if ref_blocks:
                        cond = node_helpers.conditioning_set_values(cond, {"minimax_refs": ref_blocks})
                    return comfy_io.NodeOutput(cond, latent)

                fast_ref_execute.__func__._h3_parallel_cond = True
                return fast_ref_execute

            ref_cls.execute = _make_fast_ref_execute(nmh3)

        img_cls = getattr(nmh3, "MiniMaxH3ImageToVideo", None)
        if img_cls is not None and not getattr(img_cls.execute, "_h3_parallel_cond", False):
            patched_any = True

            def _make_fast_i2v_execute(mod_ref):
                @classmethod
                def fast_i2v_execute(cls, clip, vae, prompt, width, height, length, first_frame=None, last_frame=None):
                    latent, frame_count = mod_ref._empty_av_latent(width, height, length)
                    images = []
                    keyframes = []
                    if first_frame is not None:
                        img = mod_ref._resize(first_frame[:1], width, height, "disabled")
                        images.append(img)
                        keyframes.append({"resolved_frame_index": 0, "image": img})
                    if last_frame is not None:
                        img = mod_ref._resize(last_frame[:1], width, height, "center")
                        images.append(img)
                        keyframes.append({"resolved_frame_index": frame_count - 1, "image": img})

                    in_inf_mode = torch.is_inference_mode_enabled()

                    def _run_qwen():
                        with torch.inference_mode(in_inf_mode), torch.no_grad():
                            tokens = clip.tokenize(prompt, images=images)
                            return clip.encode_from_tokens_scheduled(tokens)

                    def _run_kfs():
                        with torch.inference_mode(in_inf_mode), torch.no_grad():
                            return n3_mod._batch_encode_ref_images(vae, [kf["image"] for kf in keyframes])

                    if keyframes and (isinstance(clip, n3_mod._TTCard2CLIP) or bool(getattr(clip, "_h3_card2_clip", False))):
                        with ThreadPoolExecutor(max_workers=2) as pool:
                            f_q = pool.submit(_run_qwen)
                            f_v = pool.submit(_run_kfs)
                            cond = f_q.result()
                            kf_zs = f_v.result()
                    else:
                        cond = _run_qwen()
                        kf_zs = _run_kfs() if keyframes else []

                    if keyframes:
                        for kf, z in zip(keyframes, kf_zs):
                            kf.pop("image", None)
                            kf["latent"] = z
                        cond = node_helpers.conditioning_set_values(
                            cond,
                            {
                                "minimax_keyframes": keyframes,
                                "minimax_frame_count": frame_count,
                            },
                        )
                    return comfy_io.NodeOutput(cond, latent)

                fast_i2v_execute.__func__._h3_parallel_cond = True
                return fast_i2v_execute

            img_cls.execute = _make_fast_i2v_execute(nmh3)

    if patched_any:
        print(
            f"[h3-3card] Parallel 3-way ref2va/fl2va conditioning + batched VAE + LRU/NVMe cache ARMED ({len(target_mods)} mod(s))",
            flush=True,
        )
    return True


def _get_noise_prefetch_pool(n3_mod: Any) -> ThreadPoolExecutor:
    with n3_mod._SHARED_RT.noise_prefetch_pool_lock:
        if n3_mod._SHARED_RT.noise_prefetch_pool is None:
            n3_mod._SHARED_RT.noise_prefetch_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3-noise-pf")
        return n3_mod._SHARED_RT.noise_prefetch_pool


def _patch_noise_generator_module(n3_mod: Any, mod) -> bool:
    """Idempotently patch GaussianNoiseGenerator & PackedNoiseGenerator on a RES4LYF noise_classes module."""
    gng_cls = getattr(mod, "GaussianNoiseGenerator", None)
    png_cls = getattr(mod, "PackedNoiseGenerator", None)
    if gng_cls is None:
        return False
    patched_any = False

    def _get_noise_gen_lock(gen) -> threading.Lock:
        gid = id(gen)
        with n3_mod._SHARED_RT.noise_gen_locks_lock:
            lk = n3_mod._SHARED_RT.noise_gen_locks.get(gid)
            if lk is None:
                lk = threading.Lock()
                n3_mod._SHARED_RT.noise_gen_locks[gid] = lk
                while len(n3_mod._SHARED_RT.noise_gen_locks) > n3_mod.NOISE_GEN_LOCK_CACHE_MAX:
                    n3_mod._SHARED_RT.noise_gen_locks.popitem(last=False)
            else:
                n3_mod._SHARED_RT.noise_gen_locks.move_to_end(gid)
            return lk

    def _produce_one_cloned(size, dtype, layout, device, pre_state):
        tmp_gen = torch.Generator(device=device)
        tmp_gen.set_state(pre_state)
        n = torch.randn(size, dtype=dtype, layout=layout, device=device, generator=tmp_gen)
        return (n - n.mean()) / n.std(), tmp_gen.get_state().clone()

    def _produce_packed_cloned(stream_specs, b_sz, device, pre_state):
        tmp_gen = torch.Generator(device=device)
        tmp_gen.set_state(pre_state)
        parts = []
        for sz, dt, lay, dev in stream_specs:
            n = torch.randn(sz, dtype=dt, layout=lay, device=dev, generator=tmp_gen)
            parts.append(((n - n.mean()) / n.std()).reshape(b_sz, 1, -1))
        return torch.cat(parts, dim=-1), tmp_gen.get_state().clone()

    if not getattr(gng_cls.generate, "_h3_async_pf", False):
        orig_gen = gng_cls.generate

        def fast_gaussian_generate(self, *, mean=None, std=None, **kwargs):
            if os.environ.get("H3_ASYNC_NOISE", "1").strip() == "0" or getattr(self, "_h3_in_packed", False):
                return orig_gen(self, mean=mean, std=std, **kwargs)
            dev = getattr(self, "device", None)
            gen = getattr(self, "generator", None)
            can_pf = (
                mean is None
                and std is None
                and not kwargs
                and dev is not None
                and getattr(dev, "type", "") == "cpu"
                and gen is not None
            )
            pending = getattr(self, "_h3_pf_state", None)
            gen_lock = _get_noise_gen_lock(gen) if gen is not None else None
            if not can_pf:
                self._h3_pf_state = None
                return orig_gen(self, mean=mean, std=std, **kwargs)

            sig = (tuple(self.size), self.dtype, self.layout, self.device, id(gen), int(self.last_seed))
            hit = False
            if pending is not None and pending[0] == sig:
                with gen_lock:
                    cur_state = gen.get_state()
                if torch.equal(cur_state, pending[2]):
                    out_cand, post_state = pending[1].result()
                    with gen_lock:
                        if torch.equal(gen.get_state(), pending[2]):
                            gen.set_state(post_state)
                            out = out_cand
                            self.last_seed += 1
                            hit = True
            if not hit:
                self._h3_pf_state = None
                with gen_lock:
                    out = orig_gen(self, mean=mean, std=std, **kwargs)

            next_sig = (tuple(self.size), self.dtype, self.layout, self.device, id(gen), int(self.last_seed))
            with gen_lock:
                pre_state = gen.get_state().clone()
            fut = n3_mod._get_noise_prefetch_pool().submit(
                _produce_one_cloned, self.size, self.dtype, self.layout, self.device, pre_state
            )
            self._h3_pf_state = (next_sig, fut, pre_state)
            return out

        fast_gaussian_generate._h3_async_pf = True
        gng_cls.generate = fast_gaussian_generate
        patched_any = True

    if png_cls is not None and not getattr(png_cls.__call__, "_h3_async_pf", False):
        orig_packed_call = png_cls.__call__

        def fast_packed_call(self, **kwargs):
            streams = getattr(self, "streams", ())
            for s in streams:
                s._h3_in_packed = True
            gen = getattr(self, "generator", None)
            dev = getattr(self, "device", None)
            can_pf = (
                os.environ.get("H3_ASYNC_NOISE", "1").strip() != "0"
                and (not kwargs or set(kwargs.keys()) <= n3_mod.PACKED_NOISE_ALLOWED_KWARGS)
                and bool(streams)
                and gen is not None
                and dev is not None
                and getattr(dev, "type", "") == "cpu"
                and all(type(s) is gng_cls and getattr(s, "generator", None) is gen for s in streams)
            )
            pending = getattr(self, "_h3_pf_state", None)
            gen_lock = _get_noise_gen_lock(gen) if gen is not None else None
            if not can_pf:
                self._h3_pf_state = None
                return orig_packed_call(self, **kwargs)

            specs = tuple((tuple(s.size), s.dtype, s.layout, s.device) for s in streams)
            seeds = tuple(int(s.last_seed) for s in streams)
            sig = (specs, id(gen), seeds)
            hit = False
            if pending is not None and pending[0] == sig:
                with gen_lock:
                    cur_state = gen.get_state()
                if torch.equal(cur_state, pending[2]):
                    out_cand, post_state = pending[1].result()
                    with gen_lock:
                        if torch.equal(gen.get_state(), pending[2]):
                            gen.set_state(post_state)
                            out = out_cand
                            for s in streams:
                                s.last_seed += 1
                            hit = True
            if not hit:
                self._h3_pf_state = None
                with gen_lock:
                    out = orig_packed_call(self, **kwargs)

            next_sig = (specs, id(gen), tuple(int(s.last_seed) for s in streams))
            with gen_lock:
                pre_state = gen.get_state().clone()
            fut = n3_mod._get_noise_prefetch_pool().submit(
                _produce_packed_cloned, specs, int(self.size[0]), dev, pre_state
            )
            self._h3_pf_state = (next_sig, fut, pre_state)
            return out

        fast_packed_call._h3_async_pf = True
        png_cls.__call__ = fast_packed_call
        patched_any = True

    return patched_any


def _install_async_gaussian_noise_prefetch(n3_mod: Any) -> bool:
    """Idempotently prefetch RES4LYF Gaussian/PackedNoiseGenerator CPU torch.randn on a background thread.

    Overlaps ~65 ms/step CPU PRNG behind the 2.0-2.9s P150 DiT eval with bit-exact generator parity.
    """
    import sys

    mod_found = None
    for mod_name, mod in list(sys.modules.items()):
        if mod is not None and mod_name.endswith("noise_classes") and hasattr(mod, "GaussianNoiseGenerator"):
            mod_found = mod
            break
    if mod_found is None:
        for pkg in ("RES4LYF.beta.noise_classes", "custom_nodes.RES4LYF.beta.noise_classes"):
            try:
                mod = __import__(pkg, fromlist=["GaussianNoiseGenerator"])
                if hasattr(mod, "GaussianNoiseGenerator"):
                    mod_found = mod
                    break
            except Exception:
                continue
    if mod_found is None:
        return False
    if n3_mod._patch_noise_generator_module(mod_found):
        print("[h3-3card] Async bit-exact Gaussian+PackedNoiseGenerator CPU prefetch ARMED", flush=True)
    return True
