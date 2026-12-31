#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""h3_lora_data.py -- R0c of LORA-PLAN: photo -> latent (CPU or live DP=4 h6.sock), caption bank -> cached text rows,
and the packed block-0 input proof.

Pure-Python helpers import cleanly without torch (testable on Main).
On host, `--vae-backend card` (or default `auto` when h6.sock is live) encodes 1280x704 photos on the resident DP=4
Video VAE in <= 1.5 s/photo (vs 11m 55s CPU) with zero service stop.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import socket
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

# ---- Named Constants (Rule 2a) -------------------------------------------------------------------
DEFAULT_CKPT = os.environ.get(
    "H3_DIT_CKPT",
    "./models/diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors",
)
DEFAULT_VAE = os.environ.get(
    "H3_VAE_CKPT",
    "./models/vae/minimax_h3_video_vae_fp16.safetensors",
)
DEFAULT_H6_SOCK = os.environ.get("H3_H6_SOCK", "/tmp/tt_minimax_h3_h6.sock")
VALID_VAE_BACKENDS = ("auto", "card", "cpu")
PSNR_FLOOR_DB = 26.0
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 704
DEFAULT_THREADS = 2
CANVAS_ALIGN = 32
VAE_ENC_TILE_HW = 256
VAE_TILE_OVERLAP_MIN = 64
VAE_RATIO = 16
VAE_PATCH_SIZE_T = 4
VAE_OUT_CHANNELS = 3
VAE_LATENT_CHANNELS = 24
VAE_FRAME_PRE_PADDING = 3
VAE_ENC_17F_FRAMES = 17
VAE_STILL_FRAMES = 1
VAE_CLIP_FRAMES = 5
VALID_CLIP_FRAMES = (VAE_STILL_FRAMES, VAE_CLIP_FRAMES)
VAE_F5_CAUSAL_T_LAT = 2
VAE_TOKENS_CHUNK_SIZE = 5
VAE_TOKEN_OVERLAP = 2
VAE_DECODE_CLIP_TOKENS = VAE_TOKENS_CHUNK_SIZE + VAE_TOKEN_OVERLAP
PIXEL_U8_SCALE = 255.0
PERM_5D_TO_FHW3 = (1, 2, 3, 0)
PERM_HWC_TO_CHW_5D = (3, 0, 1, 2)
BLOCK0_MIN_ARGS = 4
SELFTEST_ROLL_SIGMA = 0.3
VAE_DIM_HEAD = 64
VAE_ROPE_THETA = 100.0
VAE_ROPE_DIM_RATIO = 0.75
VAE_ROPE_NDIM = 3
VAE_NUM_SUFFIX_TOKENS = 5
UNPATCHIFY_PERM = (0, 4, 1, 5, 2, 6, 3, 7)
HDR_LEN_STRUCT = "<I"
BLOB_LEN_STRUCT = "<Q"
HDR_LEN_BYTES = 4
BLOB_LEN_BYTES = 8
RAW_ALIGN_BYTES = 64
RPC_TIMEOUT_S = 120.0
RPC_MAX_HDR_BYTES = 16 * 1024 * 1024
RPC_MAX_BLOB_BYTES = 2 * 1024 * 1024 * 1024
RPC_ALLOWED_DTYPES = frozenset({"float32", "bfloat16", "float16", "float64", "uint8", "int32", "int64"})
MAX_LATENT_STATS_BYTES = 4096
SAFEHEADER_MAX_BYTES = 64 * 1024 * 1024
PSNR_IDENTICAL_CAP_DB = 200.0
SIGMA_TIMESTEP_SCALE = 1000.0
MD5_CHUNK_BYTES = 1 << 22
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
H3_LATENTS_MEAN = (
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
    -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
    -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
)
H3_LATENTS_STD = (
    1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
    0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
    2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
    3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523,
)


def _require_torch() -> Any:
    import torch  # type: ignore[import-not-found]

    return torch


def _require_ref() -> Any:
    import h3_lora_ref as ref_mod

    return ref_mod


# ---- Pure-Python File, Path & Manifest Helpers (torch-free) --------------------------------------
def _reject_symlink_chain(path: str | Path, label: str) -> Path:
    raw = Path(os.path.abspath(str(path)))
    cur = raw
    while True:
        if cur.is_symlink():
            raise ValueError(f"Refusing symlink {label} path component: {cur}")
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    return raw


def validate_output_dir(path: str | Path | None) -> Path:
    """Validate an output directory path is non-empty and has no symlink components (CWE-22/59)."""
    if path is None or not str(path).strip():
        raise ValueError("--out is required and must be a non-empty path")
    return _reject_symlink_chain(path, "out_dir")


def iter_batch_photos(photo_dir: str | Path) -> list[Path]:
    """Return sorted regular image files inside photo_dir, rejecting symlinks and duplicate stems (CWE-22/59)."""
    root = _reject_symlink_chain(photo_dir, "photo_dir")
    if not root.is_dir():
        raise ValueError(f"Batch photo directory not found: {root}")
    out: list[Path] = []
    seen_stems: dict[str, Path] = {}
    for entry in sorted(root.iterdir()):
        if entry.is_symlink():
            raise ValueError(f"Refusing symlink photo inside batch dir: {entry}")
        if entry.is_file() and entry.suffix.lower() in IMAGE_EXTS:
            prev = seen_stems.get(entry.stem)
            if prev is not None:
                raise ValueError(
                    f"Duplicate photo stem {entry.stem!r} in {root}: {prev.name} and {entry.name}"
                )
            seen_stems[entry.stem] = entry
            out.append(entry)
    return out


def _latent_record_matches(
    rec: Any, *, photo_md5: str, frames: int, width: int, height: int
) -> bool:
    """Return True iff loaded .latent.pt record matches expected photo_md5, frames, width, height, and shape."""
    if not isinstance(rec, dict) or rec.get("latent") is None:
        return False
    if (
        rec.get("photo_md5") != photo_md5
        or rec.get("frames") != frames
        or rec.get("width") != width
        or rec.get("height") != height
    ):
        return False
    lat = rec["latent"]
    if hasattr(lat, "shape"):
        exp_t = VAE_STILL_FRAMES if frames == VAE_STILL_FRAMES else VAE_F5_CAUSAL_T_LAT
        exp_sh = (1, VAE_LATENT_CHANNELS, exp_t, height // VAE_RATIO, width // VAE_RATIO)
        if tuple(int(d) for d in lat.shape) != exp_sh:
            return False
    return True


def _get_cached_vae_latent_stats(
    vae_path: str | Path | None, batch_cache: dict[str, Any] | None
) -> tuple[Any, Any]:
    """Read and optionally cache (latents_mean, latents_std) across a batch."""
    if batch_cache is None:
        return _read_vae_latent_stats(vae_path)
    stats_cache: dict[Any, tuple[Any, Any]] = batch_cache.setdefault("latent_stats", {})
    key = str(vae_path) if vae_path is not None else None
    hit = stats_cache.get(key)
    if hit is not None:
        return hit
    val = _read_vae_latent_stats(vae_path)
    stats_cache[key] = val
    return val


def _get_cached_video_vae_rope(
    lt: int, zl0: int, zw0: int, batch_cache: dict[str, Any] | None
) -> Any:
    """Build and optionally cache the 3D Video VAE RoPE tensor keyed by (lt, zl0, zw0)."""
    if batch_cache is None:
        return _build_video_vae_rope_shared(lt, zl0, zw0)
    rope_cache: dict[tuple[int, int, int], Any] = batch_cache.setdefault("rope", {})
    key = (int(lt), int(zl0), int(zw0))
    hit = rope_cache.get(key)
    if hit is not None:
        return hit
    val = _build_video_vae_rope_shared(lt, zl0, zw0)
    rope_cache[key] = val
    return val


def vae_file_stat(path: str | Path) -> dict[str, int]:
    """Fast O(1) stat fingerprint replacing per-photo 9.7 GiB md5_file(a.vae)."""
    st = os.stat(str(path))
    return {"size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}


def md5_file(path: str | Path, chunk: int = MD5_CHUNK_BYTES) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def write_manifest(path: str | Path, entries: dict[str, str]) -> None:
    payload = {k: {"path": p, "md5": md5_file(p)} for k, p in entries.items()}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)


def verify_manifest(path: str | Path) -> list[str]:
    with open(path, "r", encoding="utf-8") as fh:
        m = json.load(fh)
    return [k for k, v in m.items() if md5_file(v["path"]) != v["md5"]]


def split_vae_tiles(
    input_len: int,
    tile_size: int = VAE_ENC_TILE_HW,
    tile_overlap_min: int = VAE_TILE_OVERLAP_MIN,
    vae_ratio: int = VAE_RATIO,
) -> tuple[list[int], list[int], list[int]]:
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


# ---- Torch & Live h6.sock On-Card DP=4 VAE Helpers (lazy torch import) --------------------------
def psnr(a: Any, b: Any) -> float:
    """dB between two tensors in [0, 1]; 200 for identical."""
    mse = float(((a.double() - b.double()) ** 2).mean())
    return PSNR_IDENTICAL_CAP_DB if mse == 0.0 else 10.0 * math.log10(1.0 / mse)


def _load_rgb_array_01(png: str | Path) -> Any:
    """Load an image file applying EXIF orientation transpose -> float32 [H, W, 3] in [0, 1]."""
    from PIL import Image, ImageOps
    import numpy as np

    with Image.open(png) as raw_im:
        transposed = ImageOps.exif_transpose(raw_im)
        try:
            return np.asarray(transposed.convert("RGB")).astype("float32") / PIXEL_U8_SCALE
        finally:
            if transposed is not raw_im:
                transposed.close()


def crop_photo(png: str | Path, width: int, height: int) -> Any:
    """PNG -> [1, H, W, 3] float32 in [0, 1], through the stock `_resize` (lanczos, center cover-crop)."""
    torch = _require_torch()
    from comfy_extras.nodes_minimax_h3 import _resize

    if width % CANVAS_ALIGN or height % CANVAS_ALIGN:
        raise ValueError(f"canvas {width}x{height} is not a multiple of {CANVAS_ALIGN}")
    arr = _load_rgb_array_01(png)
    im = torch.from_numpy(arr)[None]
    return _resize(im, width, height, "center").clamp(0.0, 1.0).contiguous()


def _save_pt_atomic(path: Path, payload: dict[str, Any]) -> Path:
    """Atomically write a torch .pt file via same-dir .tmp_{pid} + os.replace, refusing symlinks."""
    torch = _require_torch()
    dst = _reject_symlink_chain(path, "out_file")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp_{os.getpid()}")
    try:
        torch.save(payload, str(tmp))
        os.replace(tmp, dst)
    except BaseException:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise
    return dst


def _can_resume_latent(
    out_path: Path, *, photo_md5: str, frames: int, width: int, height: int
) -> bool:
    """Return True iff out_path is a valid regular .latent.pt matching photo_md5/frames/width/height."""
    if not out_path.is_file() or out_path.is_symlink():
        return False
    torch = _require_torch()
    try:
        rec = torch.load(str(out_path), map_location="cpu", weights_only=False)
    except Exception:
        return False
    return _latent_record_matches(rec, photo_md5=photo_md5, frames=frames, width=width, height=height)


def tensor_md5(t: Any) -> str:
    torch = _require_torch()
    return hashlib.md5(t.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() if t.numel() else "empty"


def _recvn(conn: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        k = conn.recv_into(mv[got:])
        if k == 0:
            raise EOFError(f"h6.sock closed after {got}/{n} bytes")
        got += k
    return bytes(buf)


def _validate_rpc_raw_entry(
    dt_name: Any, shape: Any, roff: Any, rnb: Any, *, blob_len: int
) -> tuple[str, list[int], int, int]:
    """Validate untrusted h6.sock raw tensor descriptor before slicing raw_buf or resolving torch dtype."""
    if not isinstance(dt_name, str) or dt_name not in RPC_ALLOWED_DTYPES:
        raise ValueError(f"Disallowed h6.sock tensor dtype: {dt_name!r}")
    if not isinstance(shape, (list, tuple)) or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape):
        raise ValueError(f"Invalid h6.sock tensor shape: {shape!r}")
    if isinstance(roff, bool) or not isinstance(roff, int) or isinstance(rnb, bool) or not isinstance(rnb, int):
        raise ValueError(f"Invalid h6.sock tensor slice offsets: roff={roff!r} rnb={rnb!r}")
    if roff < 0 or rnb < 0 or (roff + rnb) > int(blob_len):
        raise ValueError(f"Out-of-bounds h6.sock tensor slice [{roff}:{roff + rnb}] for blob_len={blob_len}")
    return (dt_name, [int(d) for d in shape], int(roff), int(rnb))


def _validate_vae_stats_span(a: Any, b: Any, *, d0: int, file_size: int) -> tuple[int, int]:
    """Validate safetensors data_offsets [a, b] for latents_mean/latents_std before fh.read(b - a)."""
    if isinstance(a, bool) or not isinstance(a, int) or isinstance(b, bool) or not isinstance(b, int):
        raise ValueError(f"Invalid safetensors offsets: [{a!r}, {b!r}]")
    nbytes = b - a
    if a < 0 or nbytes <= 0 or nbytes > MAX_LATENT_STATS_BYTES or (d0 + b) > int(file_size):
        raise ValueError(f"Out-of-bounds latent stats span [{a}, {b}] (d0={d0}, file_size={file_size})")
    return (int(a), int(b))


def _call_h6_raw_rpc(
    sock_path: str, op: str, tensors: dict[str, Any], extra_hdr: dict[str, Any] | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Standalone raw 64B-aligned Unix socket RPC matching h6_server_fast.py (zero leaked sockets)."""
    torch = _require_torch()
    clean = {k: t.detach().contiguous() for k, t in tensors.items()}
    spec: list[list[Any]] = []
    off = 0
    for k, t in clean.items():
        nb = t.numel() * t.element_size()
        spec.append([k, str(t.dtype).replace("torch.", ""), list(t.shape), off, nb])
        off += -(-nb // RAW_ALIGN_BYTES) * RAW_ALIGN_BYTES
    hdr_dict: dict[str, Any] = {"op": op, "raw": spec}
    if extra_hdr:
        hdr_dict.update(extra_hdr)
    hb = json.dumps(hdr_dict).encode("utf-8")
    frame = struct.pack(HDR_LEN_STRUCT, len(hb)) + struct.pack(BLOB_LEN_STRUCT, off) + hb

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(RPC_TIMEOUT_S)
        conn.connect(sock_path)
        conn.sendall(frame)
        for (_k, _dt, _sh, _off, nb), t in zip(spec, clean.values()):
            if nb:
                conn.sendall(t.reshape(-1).view(torch.uint8).numpy().tobytes())
            pad = -nb % RAW_ALIGN_BYTES
            if pad:
                conn.sendall(bytes(pad))
        hl = struct.unpack(HDR_LEN_STRUCT, _recvn(conn, HDR_LEN_BYTES))[0]
        bl = struct.unpack(BLOB_LEN_STRUCT, _recvn(conn, BLOB_LEN_BYTES))[0]
        if hl == 0 or hl > RPC_MAX_HDR_BYTES:
            raise ValueError(f"h6.sock response header length {hl} exceeds limit {RPC_MAX_HDR_BYTES}")
        if bl > RPC_MAX_BLOB_BYTES:
            raise ValueError(f"h6.sock response blob length {bl} exceeds limit {RPC_MAX_BLOB_BYTES}")
        hdr = json.loads(_recvn(conn, hl).decode("utf-8"))
        if not isinstance(hdr, dict) or not hdr.get("ok"):
            raise RuntimeError(f"h6.sock error on {op}: {hdr}")
        if not bl:
            return hdr, {}
        raw_buf = _recvn(conn, bl)
        out: dict[str, Any] = {}
        for k, dt_name, shape, roff, rnb in hdr.get("raw") or ():
            safe_dt, safe_sh, safe_off, safe_nb = _validate_rpc_raw_entry(dt_name, shape, roff, rnb, blob_len=len(raw_buf))
            dt = getattr(torch, safe_dt)
            if safe_nb:
                arr = torch.frombuffer(bytearray(raw_buf[safe_off : safe_off + safe_nb]), dtype=torch.uint8)
                out[k] = arr.view(dt).reshape(safe_sh).clone()
            else:
                out[k] = torch.empty(safe_sh, dtype=dt)
        return hdr, out


def _read_vae_latent_stats(vae_path: str | Path | None) -> tuple[Any, Any]:
    """Read latents_mean/latents_std from safetensors header if present, else canonical H3_LATENTS_MEAN/STD."""
    torch = _require_torch()
    if vae_path and os.path.isfile(str(vae_path)):
        try:
            with open(str(vae_path), "rb") as fh:
                file_size = int(os.fstat(fh.fileno()).st_size)
                n_raw = fh.read(BLOB_LEN_BYTES)
                if len(n_raw) == BLOB_LEN_BYTES:
                    hdr_len = struct.unpack(BLOB_LEN_STRUCT, n_raw)[0]
                    if 0 < hdr_len <= SAFEHEADER_MAX_BYTES and (BLOB_LEN_BYTES + hdr_len) <= file_size:
                        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
                        d0 = BLOB_LEN_BYTES + hdr_len
                        if isinstance(hdr, dict) and "latents_mean" in hdr and "latents_std" in hdr:
                            vals = []
                            dt_map = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
                            for key in ("latents_mean", "latents_std"):
                                entry = hdr[key]
                                if not isinstance(entry, dict) or entry.get("dtype") not in dt_map:
                                    raise ValueError(f"invalid latent stats entry {key!r}")
                                offs = entry.get("data_offsets")
                                if not isinstance(offs, list) or len(offs) != 2:
                                    raise ValueError(f"invalid data_offsets for {key!r}")
                                a, b = _validate_vae_stats_span(offs[0], offs[1], d0=d0, file_size=file_size)
                                fh.seek(d0 + a)
                                raw_b = fh.read(b - a)
                                if len(raw_b) != (b - a):
                                    raise ValueError(f"short read for {key!r}")
                                dt = dt_map[entry["dtype"]]
                                t = torch.frombuffer(bytearray(raw_b), dtype=dt).reshape(entry["shape"]).float()
                                vals.append(t.view(1, VAE_LATENT_CHANNELS, 1, 1, 1))
                            return vals[0], vals[1]
        except Exception:
            pass
    mean_t = torch.tensor(H3_LATENTS_MEAN, dtype=torch.float32).view(1, VAE_LATENT_CHANNELS, 1, 1, 1)
    std_t = torch.tensor(H3_LATENTS_STD, dtype=torch.float32).view(1, VAE_LATENT_CHANNELS, 1, 1, 1)
    return mean_t, std_t


def _build_video_vae_rope_shared(lt: int, zl0: int, zw0: int) -> Any:
    """Build exact 3D Video VAE RoPE (ROPE_NDIM=3, 5 suffix tokens) without hydrating 9.7 GiB CPU weights."""
    torch = _require_torch()
    R = _require_ref()
    R.comfy_mods()
    from comfy.ldm.minimax.vae import RotaryEmbeddingND, create_token_ids

    pos_embed = RotaryEmbeddingND(int(VAE_DIM_HEAD * VAE_ROPE_DIM_RATIO), VAE_ROPE_THETA, n_dim=VAE_ROPE_NDIM)
    ids = create_token_ids((lt, zl0, zw0), torch.device("cpu"), torch.float32)
    suf = torch.zeros((1, VAE_NUM_SUFFIX_TOKENS, VAE_ROPE_NDIM), dtype=torch.float32)
    return pos_embed(torch.cat([ids, suf], dim=1)).detach().cpu().float().contiguous()


def _linear_blend_5d(prev_t: Any, cur_t: Any, overlap: int, dim: int) -> Any:
    """Exact mirror of ComfyUI MiniMaxH3VideoVAE.blend on 5D [B, C, T, H, W]."""
    torch = _require_torch()
    ramp = torch.arange(overlap, dtype=cur_t.dtype, device=cur_t.device) / float(overlap)
    shape = [1] * cur_t.ndim
    shape[dim] = overlap
    w = ramp.view(*shape)
    out = cur_t.clone()
    if dim == -1:
        out[..., :, :overlap] = prev_t[..., :, -overlap:] * (1.0 - w) + cur_t[..., :, :overlap] * w
    else:
        out[..., :overlap, :] = prev_t[..., -overlap:, :] * (1.0 - w) + cur_t[..., :overlap, :] * w
    return out


def _stitch_5d_tiles(
    tiles: list[Any], y_idx: list[int], y_overlap: list[int], x_idx: list[int], x_overlap: list[int]
) -> Any:
    torch = _require_torch()
    n_cols = len(x_idx)
    row_strips: list[Any] = []
    for i in range(len(y_idx)):
        row = [tiles[i * n_cols + j] for j in range(n_cols)]
        segs = []
        for j, tile in enumerate(row):
            if j > 0 and x_overlap[j - 1] > 0:
                tile = _linear_blend_5d(row[j - 1], tile, x_overlap[j - 1], dim=-1)
            if j < n_cols - 1 and x_overlap[j] > 0:
                tile = tile[..., :, : -x_overlap[j]]
            segs.append(tile)
        row_strips.append(torch.cat(segs, dim=-1))
    out_rows = []
    for i, strip in enumerate(row_strips):
        out_s = _linear_blend_5d(row_strips[i - 1], strip, y_overlap[i - 1], dim=-2) if (i > 0 and y_overlap[i - 1] > 0) else strip
        if i < len(row_strips) - 1 and y_overlap[i] > 0:
            out_s = out_s[..., : -y_overlap[i], :]
        out_rows.append(out_s)
    return torch.cat(out_rows, dim=-2)


def _decode_via_h6_batch_z(
    lat_norm: Any,
    latents_mean: Any,
    latents_std: Any,
    sock_path: str,
    y_idx: list[int],
    y_len: list[int],
    y_overlap: list[int],
    x_idx: list[int],
    x_len: list[int],
    x_overlap: list[int],
    *,
    batch_cache: dict[str, Any] | None = None,
) -> Any:
    """Unnormalize latent -> h6.sock vae_batch_z (3D RoPE, shm=False) -> unpatchify -> stitch -> drop pre_pad=3 -> [F,H,W,3] [0,1]."""
    torch = _require_torch()
    # Caller MUST unnormalize before vae_batch_z (H3FastVAEDecoder.run_batch_z does NOT invert latent norm)
    z_unnorm = lat_norm.float() * latents_std + latents_mean
    lt_orig = int(z_unnorm.shape[2])
    if lt_orig == VAE_STILL_FRAMES:
        z_dec = z_unnorm.repeat(1, 1, VAE_TOKENS_CHUNK_SIZE, 1, 1)
    elif lt_orig < VAE_DECODE_CLIP_TOKENS:
        pad_z = z_unnorm[:, :, -1:, :, :].repeat(1, 1, VAE_DECODE_CLIP_TOKENS - lt_orig, 1, 1)
        z_dec = torch.cat([z_unnorm, pad_z], dim=2)
    else:
        z_dec = z_unnorm
    lt = int(z_dec.shape[2])
    zl0 = y_len[0] // VAE_RATIO
    zw0 = x_len[0] // VAE_RATIO
    n_patch = lt * zl0 * zw0
    r_shared = _get_cached_video_vae_rope(lt, zl0, zw0, batch_cache)
    z_tiles = []
    for i_pos in y_idx:
        zi = i_pos // VAE_RATIO
        for j_pos in x_idx:
            zj = j_pos // VAE_RATIO
            z_tiles.append(z_dec[0, :, :, zi : zi + zl0, zj : zj + zw0].flatten(1).transpose(0, 1))
    z_packed = torch.stack(z_tiles, dim=0).contiguous()
    _hdr, resp = _call_h6_raw_rpc(
        sock_path,
        "vae_batch_z",
        {"z_packed": z_packed, "r_shared": r_shared},
        extra_hdr={"n": len(z_tiles), "shm": False},
    )
    o_packed = resp["o_packed"].float()
    px_tiles = []
    for idx in range(len(z_tiles)):
        o = o_packed[idx, :n_patch].view(1, lt, zl0, zw0, VAE_OUT_CHANNELS, VAE_PATCH_SIZE_T, VAE_RATIO, VAE_RATIO)
        o = o.permute(*UNPATCHIFY_PERM).contiguous()
        px_tiles.append(o.reshape(1, VAE_OUT_CHANNELS, lt * VAE_PATCH_SIZE_T, zl0 * VAE_RATIO, zw0 * VAE_RATIO))
    canvas = _stitch_5d_tiles(px_tiles, y_idx, y_overlap, x_idx, x_overlap)
    # Match MiniMaxH3VideoVAE.decode / decode_temporal frame slicing & invert ImageNet normalization
    chunk_dec_frames = VAE_TOKENS_CHUNK_SIZE * VAE_PATCH_SIZE_T
    if lt_orig == VAE_STILL_FRAMES and int(canvas.shape[2]) > VAE_FRAME_PRE_PADDING:
        canvas = canvas[:, :, VAE_FRAME_PRE_PADDING : VAE_FRAME_PRE_PADDING + 1, :, :]
    elif int(canvas.shape[2]) > VAE_FRAME_PRE_PADDING:
        canvas = canvas[:, :, VAE_FRAME_PRE_PADDING : min(chunk_dec_frames, int(canvas.shape[2])), :, :]
    im_mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 1, 1, VAE_OUT_CHANNELS)
    im_std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 1, 1, VAE_OUT_CHANNELS)
    px_hwc = canvas[0].permute(*PERM_5D_TO_FHW3).contiguous()
    return (px_hwc * im_std + im_mean).clamp(0.0, 1.0)


def encode_via_h6_card(
    px_01: Any,
    sock_path: str,
    *,
    frames: int,
    width: int,
    height: int,
    vae_path: str | Path | None = None,
    skip_decode_check: bool = False,
    batch_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Encode cropped photo [1, H, W, 3] in [0,1] on live DP=4 h6.sock (enc_1f for F=1, causal 5->17f enc_17f slice [:2] for F=5)."""
    torch = _require_torch()
    if frames not in VALID_CLIP_FRAMES:
        raise ValueError(f"frames must be in {VALID_CLIP_FRAMES}, got {frames!r}")
    if width < VAE_ENC_TILE_HW or height < VAE_ENC_TILE_HW:
        raise ValueError(
            f"On-card VAE encoder requires canvas >= {VAE_ENC_TILE_HW}x{VAE_ENC_TILE_HW}, got {width}x{height}"
        )
    if width % CANVAS_ALIGN or height % CANVAS_ALIGN:
        raise ValueError(f"canvas {width}x{height} is not a multiple of {CANVAS_ALIGN}")

    eff_cache = batch_cache if batch_cache is not None else {}
    im_mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 1, 1, VAE_OUT_CHANNELS)
    im_std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 1, 1, VAE_OUT_CHANNELS)
    px_norm = (px_01.float() - im_mean) / im_std  # [1, H, W, 3]
    px_5d = px_norm.permute(*PERM_HWC_TO_CHW_5D).unsqueeze(0).contiguous()  # [1, 3, 1, H, W]
    if frames == VAE_CLIP_FRAMES:
        px_5d = px_5d.repeat(1, 1, VAE_ENC_17F_FRAMES, 1, 1).contiguous()  # repeat still across 17f causal window

    y_idx, y_len, y_overlap = split_vae_tiles(height, VAE_ENC_TILE_HW, VAE_TILE_OVERLAP_MIN, VAE_RATIO)
    x_idx, x_len, x_overlap = split_vae_tiles(width, VAE_ENC_TILE_HW, VAE_TILE_OVERLAP_MIN, VAE_RATIO)
    tiles = []
    for yi, yl in zip(y_idx, y_len):
        for xi, xl in zip(x_idx, x_len):
            tiles.append(px_5d[0, :, :, yi : yi + yl, xi : xi + xl])
    t_packed = torch.stack(tiles, dim=0).to(torch.bfloat16).contiguous()  # [n_tiles, 3, 1|17, 256, 256]

    _hdr, resp = _call_h6_raw_rpc(
        sock_path,
        "vae_encode_batch",
        {"t_packed": t_packed},
        extra_hdr={"n": len(tiles)},
    )
    m_packed = resp["m_packed"].float()
    lat_y_ov = [o // VAE_RATIO for o in y_overlap]
    lat_x_ov = [o // VAE_RATIO for o in x_overlap]
    m_tiles = [m_packed[i : i + 1] for i in range(len(tiles))]
    moments = _stitch_5d_tiles(m_tiles, y_idx, lat_y_ov, x_idx, lat_x_ov)
    if frames == VAE_CLIP_FRAMES:
        moments = moments[:, :, :VAE_F5_CAUSAL_T_LAT, :, :]

    mean_m = torch.chunk(moments.float(), 2, dim=1)[0]
    latents_mean, latents_std = _get_cached_vae_latent_stats(vae_path, eff_cache)
    lat = ((mean_m - latents_mean) / latents_std).float().cpu().contiguous()

    p_ok: float | None = None
    p_red: float | None = None
    if not skip_decode_check:
        dec = _decode_via_h6_batch_z(
            lat, latents_mean, latents_std, sock_path, y_idx, y_len, y_overlap, x_idx, x_len, x_overlap,
            batch_cache=eff_cache,
        )
        ref = px_01.repeat(frames, 1, 1, 1) if frames > VAE_STILL_FRAMES else px_01
        n_cmp = min(int(ref.shape[0]), int(dec.shape[0]))
        p_ok = psnr(ref[:n_cmp], dec[:n_cmp])
        if frames > VAE_STILL_FRAMES:
            dec_flip = _decode_via_h6_batch_z(
                lat.flip(-1), latents_mean, latents_std, sock_path, y_idx, y_len, y_overlap, x_idx, x_len, x_overlap,
                batch_cache=eff_cache,
            )
            p_red = psnr(ref[:n_cmp], dec_flip[:n_cmp])
    return {"latent": lat, "psnr": p_ok, "psnr_red": p_red}


# ---- Block-0 Operands & Selftest -----------------------------------------------------------------
class _Stop(Exception):
    pass


def block0_operands(forward: Any, model: Any) -> dict[str, Any]:
    """Run `forward()` with a pre-hook on block 0 that records (h, t_emb, mod_segments, rope_freqs) and stops."""
    got: dict[str, Any] = {}

    def hook(_mod: Any, args: Any, _kwargs: Any) -> None:
        if len(args) < BLOCK0_MIN_ARGS:
            raise RuntimeError(f"block 0 called with {len(args)} positional args; expected {BLOCK0_MIN_ARGS}")
        got["h"] = args[0].detach().clone()
        got["t_emb"] = args[1].detach().clone()
        got["mod"] = list(args[2])
        got["rope"] = args[BLOCK0_MIN_ARGS - 1].detach().clone()
        raise _Stop()

    hd = model.blocks[0].register_forward_pre_hook(hook, with_kwargs=True)
    try:
        forward()
    except _Stop:
        pass
    finally:
        hd.remove()
    if not got:
        raise RuntimeError("block 0 never ran")
    return got


def operands_equal(a: dict[str, Any], b: dict[str, Any]) -> bool:
    torch = _require_torch()
    return (
        torch.equal(a["h"], b["h"])
        and torch.equal(a["t_emb"], b["t_emb"])
        and a["mod"] == b["mod"]
        and torch.equal(a["rope"], b["rope"])
    )


def stock_vs_replica(model: Any, x0: Any, raw: Any, rows: Any, tags: Any, sigma: float, seed: int, audio_t: int, dtype: Any) -> tuple[bool, Any, Any]:
    torch = _require_torch()
    R = _require_ref()
    C = R.comfy_mods()
    xt, aud, _, _ = R.make_noisy(x0, seed, sigma, audio_t)
    ts = torch.tensor([sigma * SIGMA_TIMESTEP_SCALE])
    payload = {"text_token_tags": tags}
    with torch.no_grad():
        with R.shims(on=False, in_training=False):
            s = block0_operands(lambda: C["m"].MiniMaxH3Model._forward(model, [xt, aud], ts, raw.to(dtype), minimax_payload=payload), model)
        with R.shims():
            r = block0_operands(lambda: R.ref_forward(model, [xt, aud], ts, rows.to(dtype), payload=payload, n_blocks=1), model)
    return operands_equal(s, r), s, r


def selftest(threads: int = DEFAULT_THREADS) -> bool:
    import tempfile

    torch = _require_torch()
    R = _require_ref()
    torch.set_num_threads(threads)
    R.comfy_mods()
    ck = R.Checks()
    try:
        from PIL import Image
        import numpy as np

        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "x.png")
            Image.fromarray((np.random.RandomState(0).rand(70, 100, 3) * 255).astype("uint8")).save(p)
            c = crop_photo(p, 128, 64)
            ck.add("crop: cover-crop to 128x64 gives [1,64,128,3] in [0,1]", tuple(c.shape) == (1, 64, 128, 3) and 0.0 <= float(c.min()) and float(c.max()) <= 1.0, f"shape={tuple(c.shape)}")
            try:
                crop_photo(p, 100, 64)
                bad = False
            except ValueError:
                bad = True
            ck.red("non-multiple-of-32 canvas is refused", bad)
    except ImportError:
        print("  [SKIP] crop test: no PIL in this interpreter")
    g = torch.Generator().manual_seed(1)
    img = torch.rand(1, 32, 32, 3, generator=g)
    ck.add("psnr(x, x) is identical-capped", psnr(img, img) == PSNR_IDENTICAL_CAP_DB)
    near = (img + 0.01 * torch.randn(img.shape, generator=g)).clamp(0, 1)
    ck.add(f"psnr(x, x+0.01 noise) above the {PSNR_FLOOR_DB} dB floor", psnr(img, near) > PSNR_FLOOR_DB, f"{psnr(img, near):.1f} dB")
    ck.red("psnr(x, mirrored x) falls below the floor", psnr(img, img.flip(2)) < PSNR_FLOOR_DB, f"{psnr(img, img.flip(2)):.1f} dB")
    with tempfile.TemporaryDirectory() as td:
        f = os.path.join(td, "a.bin")
        with open(f, "wb") as fh:
            fh.write(b"hello world" * 100)
        mf = os.path.join(td, "m.json")
        write_manifest(mf, {"a": f})
        ck.add("manifest: clean file verifies", verify_manifest(mf) == [])
        with open(f, "r+b") as fh:
            fh.write(b"J")
        ck.red("manifest: one flipped byte is caught", verify_manifest(mf) == ["a"])
    for dt in (torch.bfloat16, torch.float32):
        model = R.toy_model(3, dt)
        vx, ax, ts, ctx = R.toy_inputs(5, text_len=7, T=1, H=4, W=4, audio_t=0)
        tags = torch.tensor([[0, 0, 1, 1, 1, 0, 1]])
        with torch.no_grad():
            rows = model.preprocess_text_embeds(ctx.to(dt))
        for sg, sd in ((0.3, 0), (0.9, 1)):
            eq, s, _r = stock_vs_replica(model, vx, ctx, rows, tags, sg, sd, 0, dt)
            ck.add(f"block-0 operands stock(raw) == replica(cached rows)  {str(dt)[6:]} sigma={sg}", eq, f"h={tuple(s['h'].shape)} mod={len(s['mod'])} segs")
        eq, s, _r = stock_vs_replica(model, vx, ctx, rows.roll(1, dims=1), tags, SELFTEST_ROLL_SIGMA, 0, 0, dt)
        ck.red(f"rows rolled by one row break the equality  {str(dt)[6:]}", not eq)
        lay = R.comfy_mods()["m"].PackedLayout(7, 1, 4, 4, 0)
        ck.add(f"block-0 input row count == PackedLayout.seq_len  {str(dt)[6:]}", s["h"].shape[0] == lay.seq_len == 7 + 4, f"S={s['h'].shape[0]}")
    return ck.done()


# ---- Real CLI Commands ---------------------------------------------------------------------------
def _vae(path: str) -> Any:
    import comfy.sd
    import comfy.utils

    return comfy.sd.VAE(sd=comfy.utils.load_torch_file(path))


def _encode_one_photo(
    photo_path: str | Path,
    a: argparse.Namespace,
    cpu_vae_box: list[Any],
    *,
    batch_cache: dict[str, Any] | None = None,
) -> int:
    torch = _require_torch()
    R = _require_ref()
    R.comfy_mods()
    out_dir = validate_output_dir(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(photo_path).stem
    out_path = (out_dir / f"{stem}.f{a.frames}.latent.pt").resolve()
    if not out_path.is_relative_to(out_dir.resolve()):
        raise ValueError(f"Output path escapes --out directory: {out_path}")
    photo_md5 = md5_file(photo_path)
    if bool(getattr(a, "resume", False)) and _can_resume_latent(
        out_path, photo_md5=photo_md5, frames=a.frames, width=a.width, height=a.height
    ):
        print(f"[resume] skip valid {out_path}", flush=True)
        return 0

    img = crop_photo(photo_path, a.width, a.height)
    backend = str(getattr(a, "vae_backend", "auto") or "auto").strip().lower()
    h6_sock = str(getattr(a, "h6_sock", DEFAULT_H6_SOCK) or DEFAULT_H6_SOCK)
    skip_dec = bool(getattr(a, "skip_decode_check", False))
    use_card = False
    if backend == "card":
        use_card = True
    elif backend == "auto" and os.path.exists(h6_sock) and a.width >= VAE_ENC_TILE_HW and a.height >= VAE_ENC_TILE_HW:
        use_card = True

    p_ok: float | None = None
    p_red: float | None = None
    lat: Any = None
    used_backend = "cpu"
    if use_card:
        try:
            res = encode_via_h6_card(
                img,
                h6_sock,
                frames=a.frames,
                width=a.width,
                height=a.height,
                vae_path=a.vae,
                skip_decode_check=skip_dec,
                batch_cache=batch_cache,
            )
            lat, p_ok, p_red = res["latent"], res["psnr"], res["psnr_red"]
            used_backend = "card"
        except Exception as exc:
            if backend == "card":
                raise
            print(
                f"[h3_lora_data] WARN: card VAE failed ({exc}); falling back to CPU VAE",
                file=sys.stderr,
                flush=True,
            )
            use_card = False

    if not use_card:
        if not cpu_vae_box:
            cpu_vae_box.append(_vae(a.vae))
        vae = cpu_vae_box[0]
        px = img.repeat(a.frames, 1, 1, 1) if a.frames > VAE_STILL_FRAMES else img
        with torch.no_grad():
            lat = vae.encode(px).float().cpu()
            if not skip_dec:
                dec = vae.decode(lat).float().cpu().reshape(-1, a.height, a.width, VAE_OUT_CHANNELS).clamp(0, 1)
                ref = px.reshape(-1, a.height, a.width, VAE_OUT_CHANNELS)
                n_cmp = min(int(ref.shape[0]), int(dec.shape[0]))
                p_ok = psnr(ref[:n_cmp], dec[:n_cmp])
                if a.frames > VAE_STILL_FRAMES:
                    dec_flip = vae.decode(lat.flip(-1)).float().cpu().reshape(-1, a.height, a.width, VAE_OUT_CHANNELS).clamp(0, 1)
                    p_red = psnr(ref[:n_cmp], dec_flip[:n_cmp])

    v_stat = vae_file_stat(a.vae) if os.path.isfile(a.vae) else None
    t_lat = int(lat.shape[2])
    _save_pt_atomic(
        out_path,
        {
            "latent": lat,
            "photo": str(photo_path),
            "photo_md5": photo_md5,
            "frames": a.frames,
            "t_lat": t_lat,
            "width": a.width,
            "height": a.height,
            "vae": a.vae,
            "vae_stat": v_stat,
            "vae_backend": used_backend,
            "psnr": p_ok,
            "psnr_red": p_red,
        },
    )
    ck = R.Checks()
    exp_t = VAE_STILL_FRAMES if a.frames == VAE_STILL_FRAMES else VAE_F5_CAUSAL_T_LAT
    exp_sh = (1, VAE_LATENT_CHANNELS, exp_t, a.height // VAE_RATIO, a.width // VAE_RATIO)
    ck.add(f"latent shape {list(exp_sh)}", tuple(lat.shape) == exp_sh, str(tuple(lat.shape)))
    if not skip_dec and a.frames == VAE_CLIP_FRAMES and p_ok is not None and p_red is not None:
        ck.add(f"VAE round trip PSNR >= declared floor {a.psnr_floor} dB", p_ok >= a.psnr_floor, f"{p_ok:.2f} dB")
        ck.red("mirrored latent decodes below the floor", p_red < a.psnr_floor, f"{p_red:.2f} dB")
    print(f"[{used_backend}] latent mean={lat.mean():.4f} std={lat.std():.4f} absmax={lat.abs().max():.3f} psnr={p_ok} -> {out_path}")
    return 0 if ck.done() else 1


def cmd_encode(a: argparse.Namespace) -> int:
    validate_output_dir(a.out)
    torch = _require_torch()
    torch.set_num_threads(a.threads)
    cpu_vae_box: list[Any] = []
    batch_cache: dict[str, Any] = {}
    if getattr(a, "batch_encode", None):
        photos = iter_batch_photos(a.batch_encode)
        if not photos:
            raise ValueError(f"No photos found in {a.batch_encode}")
        total = len(photos)
        rc = 0
        for idx, p in enumerate(photos, start=1):
            print(f"[h3_lora_data] [{idx}/{total}] {p.name}", flush=True)
            try:
                step_rc = _encode_one_photo(p, a, cpu_vae_box, batch_cache=batch_cache)
            except Exception as exc:
                print(f"[h3_lora_data] FAIL [{idx}/{total}] {p.name}: {exc}", file=sys.stderr, flush=True)
                raise
            if step_rc != 0:
                print(f"[h3_lora_data] FAIL [{idx}/{total}] {p.name} (rc={step_rc})", file=sys.stderr, flush=True)
            rc = max(rc, step_rc)
        return rc
    return _encode_one_photo(a.photo, a, cpu_vae_box, batch_cache=batch_cache)


def cmd_assemble(a: argparse.Namespace) -> int:
    validate_output_dir(a.out)
    torch = _require_torch()
    R = _require_ref()
    torch.set_num_threads(a.threads)
    L = torch.load(a.latent, map_location="cpu", weights_only=False)
    bank = torch.load(a.bank, map_location="cpu", weights_only=False)
    emb, meta = bank["conditioning"][0]
    tags = meta.get("minimax_token_tags")
    model, st, _cfg, _info = R.build_real_model(a.ckpt, block_keep=set())
    with st:
        try:
            with torch.no_grad():
                rows = model.preprocess_text_embeds(emb.to(torch.bfloat16))
        finally:
            del model
    x0 = L["latent"].float()
    batch = {
        "latent": x0,
        "text_rows": rows.contiguous(),
        "text_tags": tags,
        "text_raw": emb.to(torch.bfloat16).contiguous(),
        "meta": {
            "photo": L["photo"],
            "photo_md5": L["photo_md5"],
            "frames": L["frames"],
            "bank": a.bank,
            "ckpt": a.ckpt,
            "text_len": int(rows.shape[1]),
            "audio_t": a.audio_t,
            "psnr": L.get("psnr"),
        },
    }
    torch.save(batch, a.out)
    import comfy.nested_tensor

    aud = torch.zeros(1, CANVAS_ALIGN, 2, a.audio_t)
    pb = a.out + ".bank.pt"
    torch.save({"conditioning": bank["conditioning"], "latent": {"samples": comfy.nested_tensor.NestedTensor((x0, aud))}}, pb)
    write_manifest(a.out + ".manifest.json", {"photo": L["photo"], "latent": a.latent, "src_bank": a.bank, "batch": a.out, "photo_bank": pb, "tool": os.path.abspath(__file__)})
    print(f"rows {tuple(rows.shape)} dtype={rows.dtype}  latent {tuple(x0.shape)}  tags {None if tags is None else tuple(tags.shape)}  -> {a.out}, {pb}")
    return 0


def bank_S(path: str) -> tuple[int, str]:
    here = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run([sys.executable, os.path.join(here, "h3ss_bank_stats.py"), path], capture_output=True, text=True, check=True).stdout
    m = re.search(r"\bS=(\d+)", out)
    return int(m.group(1)), out.strip()


def cmd_pack_check(a: argparse.Namespace) -> int:
    torch = _require_torch()
    R = _require_ref()
    torch.set_num_threads(a.threads)
    b = torch.load(a.batch, map_location="cpu", weights_only=False)
    model, st, _cfg, _info = R.build_real_model(a.ckpt, block_keep={0})
    with st:
        try:
            dt = torch.bfloat16
            x0, rows, raw, tags = b["latent"], b["text_rows"], b["text_raw"], b["text_tags"]
            at = b["meta"]["audio_t"]
            ck = R.Checks()
            Sbank, line = bank_S(a.batch + ".bank.pt")
            print("h3ss_bank_stats:", line)
            for sg in a.sigmas:
                eq, s, _r = stock_vs_replica(model, x0, raw, rows, tags, sg, a.seed, at, dt)
                ck.add(f"block-0 operands (h, t_emb, mod_segments, rope) stock(raw states) torch.equal replica(cached rows)  sigma={sg} seed={a.seed}", eq, f"h={tuple(s['h'].shape)} dtype={s['h'].dtype} |h|max={s['h'].float().abs().max():.3g}")
            ck.add("block-0 input rows == S read off the bank by h3ss_bank_stats.py", s["h"].shape[0] == Sbank, f"{s['h'].shape[0]} vs {Sbank}")
            eq, _, _ = stock_vs_replica(model, x0, raw, rows.roll(1, dims=1), tags, a.sigmas[0], a.seed, at, dt)
            ck.red("cached rows rolled by one row break the equality", not eq)
            return 0 if ck.done() else 1
        finally:
            del model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--encode", dest="photo")
    ap.add_argument("--batch-encode", metavar="PHOTO_DIR", help="Encode all images in PHOTO_DIR into --out")
    ap.add_argument("--vae-backend", default="auto", choices=VALID_VAE_BACKENDS, help="VAE backend: auto (h6.sock card if live), card (fail-closed), or cpu")
    ap.add_argument("--h6-sock", default=DEFAULT_H6_SOCK, help="Path to live h6_server_fast Unix socket")
    ap.add_argument("--skip-decode-check", action="store_true", help="Skip round-trip decode PSNR check (sets psnr=None)")
    ap.add_argument("--resume", action="store_true", help="Skip existing valid .latent.pt files whose photo_md5/frames/width/height match")
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--pack-check", action="store_true")
    ap.add_argument("--vae", default=DEFAULT_VAE)
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--out")
    ap.add_argument("--latent")
    ap.add_argument("--bank")
    ap.add_argument("--batch")
    ap.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    ap.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    ap.add_argument("--frames", type=int, default=VAE_CLIP_FRAMES, choices=VALID_CLIP_FRAMES)
    ap.add_argument("--audio-t", type=int, default=0)
    ap.add_argument("--psnr-floor", type=float, default=PSNR_FLOOR_DB)
    ap.add_argument("--sigmas", type=float, nargs="*", default=[0.3, 0.6, 0.9])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest(a.threads) else 1)
    if a.photo or a.batch_encode:
        sys.exit(cmd_encode(a))
    if a.assemble:
        sys.exit(cmd_assemble(a))
    if a.pack_check:
        sys.exit(cmd_pack_check(a))
    ap.print_help()


if __name__ == "__main__":
    main()
