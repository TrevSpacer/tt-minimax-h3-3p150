#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""h3_seedvr2_tp4.py -- On-card resident TP=4 SeedVR2-7B DiT engine for 4x Blackhole P150 K4 Ring.

Eliminates per-block PCIe weight streaming (~3.80 GiB/card BF16 or ~2.02 GiB/card BFP8_b resident
across 36 dual-stream blocks), inter-block activation round-trips (x_v/x_t stay on-card across
blocks 0..35), and host-gather window permutations (static uint32 ttnn.embedding gather + single
argsort inverse scatter). Caches pre-sharded .tensorbin weights via h3_weight_cache.py.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Sequence

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import h3_weight_cache as wc  # noqa: E402

# ---- SeedVR2-7B & K4 Ring Silicon Constants (Rule 2a) --------------------------------------------
SEEDVR2_7B_DIM = 3072
SEEDVR2_7B_HEADS = 24
SEEDVR2_7B_HEAD_DIM = 128
SEEDVR2_7B_LAYERS = 36
SEEDVR2_7B_EXPAND = 4
SEEDVR2_7B_MLP_HIDDEN = SEEDVR2_7B_DIM * SEEDVR2_7B_EXPAND
SEEDVR2_7B_ROPE_DIM = 64
SEEDVR2_7B_ROTATED_DIMS = 60
SEEDVR2_7B_NORM_EPS = 1e-5
SEEDVR2_7B_VID_IN_CH = 33
SEEDVR2_7B_VID_OUT_CH = 16
SEEDVR2_7B_TXT_IN_DIM = 5120
SEEDVR2_7B_PATCH = (1, 2, 2)
SEEDVR2_7B_NUM_WINDOWS = (4, 3, 3)

K4_RING_TP = 4
K4_RING_NUM_LINKS = 2
K4_RING_FABRIC_PKT_BYTES = 8192
K4_RING_L1_SMALL_BYTES = 16384
IO_ASYNC_WORKERS = 2
TILE_ALIGN = 32
SDPA_MAX_CHUNK = 256
# Blackhole ttnn 0.81.1 SDPA corrupts outputs (up to 3.9e35 OOB reads) when span > 2048 and k_chunk > 32.
SDPA_SAFE_MAX_SPAN_LARGE_K = 2048
SDPA_LONG_SPAN_Q_CHUNK = 128
SDPA_LONG_SPAN_K_CHUNK = 32
# Blackhole FP32-dest (fp32_dest_acc_en=True, subblock_h * subblock_w <= 4) minimal_matmul configs
MM_CFG_BF16_QKV = (8, 8, 8, 4, 1)
MM_CFG_BF16_OUT = (8, 6, 8, 2, 2)
MM_CFG_BF16_FC1 = (8, 8, 8, 1, 4)
MM_CFG_BF16_FC2 = (8, 8, 8, 1, 4)
MM_MIN_ROWS_FOR_CFG = 256
QKV_PARTS = 3
ADA_LAYERS = 2
ADA_GATES = 3
ADA_TOTAL_CHUNKS = ADA_LAYERS * ADA_GATES
VALID_WEIGHT_DTYPES = ("bf16", "bfp8_b")
CACHE_COMPONENT = "seedvr2_7b_tp4"
HOST_META_COMPONENT = "seedvr2_7b_host"
HOST_META_FILENAME = "host_meta.safetensors"
HOST_META_NON_BLOCK_KEYS = (
    "emb_in.proj_in.weight",
    "emb_in.proj_in.bias",
    "emb_in.proj_hid.weight",
    "emb_in.proj_hid.bias",
    "emb_in.proj_out.weight",
    "emb_in.proj_out.bias",
    "txt_in.weight",
    "txt_in.bias",
    "vid_in.proj.weight",
    "vid_in.proj.bias",
    "vid_out.proj.weight",
    "vid_out.proj.bias",
)
DEFAULT_SEED = 666
DEFAULT_PARITY_MIN_PCC = 0.999
MANIFEST_MAX_ITEMS = 1024
MANIFEST_MAX_BYTES = 4 * 1024 * 1024
BAD_ARG_EXIT_CODE = 2
PARITY_EXIT_CODE = 3
STOP_EXIT_CODE = 4
ROUND_TIMING_DIGITS = 3
PCC_ROUND_DIGITS = 6
LATENT_NDIM_5D = 5
TENSOR_RANK_4D = 4
LOG_MID_LAYER = 17
STATUS_UPDATE_STRIDE = 6
MAX_PLAN_CACHE_ENTRIES = 8
PERM_NHLD = (0, 2, 1, 3)
PERM_AH_HOST = (0, 1, 3, 2, 4)
GIB_BYTES = 1024 ** 3

ADA_KEYS = (
    "attn_shift",
    "attn_scale",
    "attn_gate",
    "mlp_shift",
    "mlp_scale",
    "mlp_gate",
)
STREAM_TAGS = ("v", "t")
BLOCK_TENSOR_SUFFIXES = ("qkv", "out", "out_b", "qn", "kn", "mi", "mi_b", "mo", "mo_b")
SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class SeedVR2TP4Error(Exception):
    """Domain error for SeedVR2-7B TP=4 sharding, cache validation, or device execution."""


def select_sdpa_chunks(span: int) -> tuple[int, int]:
    """Choose Blackhole-safe (q_chunk_size, k_chunk_size) for ttnn SDPA (avoids >2048 k_chunk>32 corruption)."""
    sp = int(span)
    if sp > SDPA_SAFE_MAX_SPAN_LARGE_K:
        return (SDPA_LONG_SPAN_Q_CHUNK, SDPA_LONG_SPAN_K_CHUNK)
    ch = max(TILE_ALIGN, (min(SDPA_MAX_CHUNK, sp) // TILE_ALIGN) * TILE_ALIGN)
    return (ch, ch)


# ---- Pure Sharding, AdaLN 4-Trap & Window-Bijection Core (Card-Free / Torch-Free) ----------------
def seedvr2_7b_tp4_spec(tp: int = K4_RING_TP) -> dict[str, Any]:
    """Return validated SeedVR2-7B TP sharding geometry."""
    if isinstance(tp, bool) or not isinstance(tp, int) or tp != K4_RING_TP:
        raise SeedVR2TP4Error(f"SeedVR2-7B resident TP engine requires tp={K4_RING_TP}, got {tp!r}")
    hc = SEEDVR2_7B_HEADS // tp
    inner_c = hc * SEEDVR2_7B_HEAD_DIM
    mlp_c = SEEDVR2_7B_MLP_HIDDEN // tp
    return {
        "variant": "7B",
        "tp": tp,
        "dim": SEEDVR2_7B_DIM,
        "heads": SEEDVR2_7B_HEADS,
        "head_dim": SEEDVR2_7B_HEAD_DIM,
        "hc": hc,
        "inner_c": inner_c,
        "mlp_hidden": SEEDVR2_7B_MLP_HIDDEN,
        "mlp_c": mlp_c,
        "num_layers": SEEDVR2_7B_LAYERS,
        "rope_dim": SEEDVR2_7B_ROPE_DIM,
        "rotated_dims": SEEDVR2_7B_ROTATED_DIMS,
        "on_text": False,
        "mlp_type": "normal",
        "norm_eps": SEEDVR2_7B_NORM_EPS,
    }


def validate_weight_dtype(weight_dtype: str) -> str:
    clean = str(weight_dtype or "").strip().lower()
    if clean not in VALID_WEIGHT_DTYPES:
        raise SeedVR2TP4Error(f"unsupported weight_dtype {weight_dtype!r}; expected one of {VALID_WEIGHT_DTYPES}")
    return clean


def select_matmul_path(*, rows: int, weight_dtype: str, minimal_matmul: bool) -> str:
    """Choose minimal_matmul (tuned config vs auto) for lossless bf16 weights, or linear fallback."""
    if not minimal_matmul or validate_weight_dtype(weight_dtype) != "bf16":
        return "linear"
    return "minimal_matmul_cfg" if int(rows) >= MM_MIN_ROWS_FOR_CFG else "minimal_matmul_auto"


def aligned_reduce_rows(rows: int) -> int:
    """Round row count up to a 32-row tile multiple for tile-aligned fused video+text Ring AllReduce."""
    r = int(rows)
    if r <= 0:
        raise SeedVR2TP4Error(f"aligned_reduce_rows expects positive rows, got {rows!r}")
    return ((r + TILE_ALIGN - 1) // TILE_ALIGN) * TILE_ALIGN


def build_minimal_matmul_cfg(ttnn_mod: Any, grid: Any, tup: tuple[int, int, int, int, int]) -> Any:
    mb, kb, nb, sh, sw = tup
    return ttnn_mod.MinimalMatmulConfig(
        M_block_size=mb,
        K_block_size=kb,
        N_block_size=nb,
        subblock_h=sh,
        subblock_w=sw,
        compute_with_storage_grid_size=grid,
    )


def validate_parity_min_pcc(val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise SeedVR2TP4Error(f"parity_min_pcc must be a finite float in (0.0, 1.0], got {val!r}")
    f = float(val)
    if not math.isfinite(f) or not (0.0 < f <= 1.0):
        raise SeedVR2TP4Error(f"parity_min_pcc must be finite in (0.0, 1.0], got {val!r}")
    return f


def validate_output_paths(out_path: str | Path) -> tuple[Path, Path]:
    """Validate .pt output and .json sidecar paths against symlinks (CWE-59/22) and return absolute paths."""
    out_raw = Path(os.path.abspath(str(out_path)))
    json_raw = out_raw.with_suffix(".json")
    for label, p in (("output", out_raw), ("json sidecar", json_raw)):
        if p.is_symlink() or (p.parent.exists() and p.parent.is_symlink()):
            raise SeedVR2TP4Error(f"refusing symlink {label} path: {p}")
    return out_raw, json_raw


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp_{os.getpid()}_{threading.get_ident()}")
    if tmp.is_symlink():
        raise SeedVR2TP4Error(f"refusing symlink temp path: {tmp}")
    try:
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_save_torch(torch_mod: Any, obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp_{os.getpid()}_{threading.get_ident()}")
    if tmp.is_symlink():
        raise SeedVR2TP4Error(f"refusing symlink temp path: {tmp}")
    try:
        torch_mod.save(obj, str(tmp))
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _as_np_or_torch_cat(parts: Sequence[Any], axis: int) -> Any:
    if isinstance(parts[0], np.ndarray):
        return np.ascontiguousarray(np.concatenate(parts, axis=axis))
    import torch

    return torch.cat(list(parts), dim=axis).contiguous()


def _transpose_2d(mat: Any) -> Any:
    if isinstance(mat, np.ndarray):
        return np.ascontiguousarray(mat.T)
    return mat.t().contiguous()


def shard_qkv_weight(w: Any, *, heads: int, head_dim: int, tp: int = K4_RING_TP) -> list[Any]:
    """Head-interleaved QKV sharding: [3*inner, dim] -> tp x [dim, 3*inner_c] (Q[c]||K[c]||V[c])."""
    if heads % tp != 0:
        raise SeedVR2TP4Error(f"heads={heads} not divisible by tp={tp}")
    inner = heads * head_dim
    inner_c = (heads // tp) * head_dim
    if int(w.shape[0]) != QKV_PARTS * inner:
        raise SeedVR2TP4Error(f"qkv weight rows {w.shape[0]} != 3*{inner}")
    shards: list[Any] = []
    for c in range(tp):
        lo = c * inner_c
        hi = (c + 1) * inner_c
        cat = _as_np_or_torch_cat(
            (w[lo:hi], w[inner + lo : inner + hi], w[2 * inner + lo : 2 * inner + hi]),
            axis=0,
        )
        shards.append(_transpose_2d(cat))
    return shards


def shard_col_weight(w: Any, *, tp: int = K4_RING_TP) -> list[Any]:
    """Column-parallel linear shard: [out, in] -> tp x [in, out/tp]."""
    out_d = int(w.shape[0])
    if out_d % tp != 0:
        raise SeedVR2TP4Error(f"col weight out={out_d} not divisible by tp={tp}")
    step = out_d // tp
    return [_transpose_2d(w[c * step : (c + 1) * step]) for c in range(tp)]


def shard_col_bias(b: Any, *, tp: int = K4_RING_TP) -> list[Any]:
    """Column-parallel bias shard: [out] -> tp x [1, out/tp]."""
    out_d = int(b.shape[0])
    if out_d % tp != 0:
        raise SeedVR2TP4Error(f"col bias out={out_d} not divisible by tp={tp}")
    step = out_d // tp
    if isinstance(b, np.ndarray):
        return [np.ascontiguousarray(b[c * step : (c + 1) * step].reshape(1, step)) for c in range(tp)]
    return [b[c * step : (c + 1) * step].reshape(1, step).contiguous() for c in range(tp)]


def shard_row_weight(w: Any, *, tp: int = K4_RING_TP) -> list[Any]:
    """Row-parallel linear shard: [out, in] -> tp x [in/tp, out]."""
    in_d = int(w.shape[1])
    if in_d % tp != 0:
        raise SeedVR2TP4Error(f"row weight in={in_d} not divisible by tp={tp}")
    step = in_d // tp
    return [_transpose_2d(w[:, c * step : (c + 1) * step]) for c in range(tp)]


def split_ada_strided(emb: Any, dim: int) -> dict[str, Any]:
    """Exact T1 AdaSingle strided split: rearrange(emb, 'b (d l g) -> b d l g', l=2, g=3)."""
    if int(emb.shape[-1]) != ADA_TOTAL_CHUNKS * dim:
        raise SeedVR2TP4Error(f"emb width {emb.shape[-1]} != {ADA_TOTAL_CHUNKS}*{dim}")
    bsz = int(emb.shape[0])
    e4 = emb.reshape(bsz, dim, ADA_LAYERS, ADA_GATES)
    return {
        "attn_shift": e4[:, :, 0, 0],
        "attn_scale": e4[:, :, 0, 1],
        "attn_gate": e4[:, :, 0, 2],
        "mlp_shift": e4[:, :, 1, 0],
        "mlp_scale": e4[:, :, 1, 1],
        "mlp_gate": e4[:, :, 1, 2],
    }


def fold_ada_vectors(emb: Any, params: dict[str, Any], dim: int) -> dict[str, Any]:
    """Exact T2 AdaSingle fold: shiftA+shiftB, scaleA+scaleB (NO +1), gateA+gateB."""
    base = split_ada_strided(emb, dim)
    return {k: base[k] + params[f"ada_{k}"] for k in ADA_KEYS}


def build_window_gather_plan(
    tgt: Any,
    shapes: Sequence[tuple[int, int, int]],
    *,
    txt_len: int,
) -> dict[str, Any]:
    """Build deterministic on-card ttnn.embedding bucket gather + single-argsort inverse scatter plan."""
    tgt_np = np.asarray(tgt, dtype=np.int64).reshape(-1)
    s_tot = int(tgt_np.shape[0])
    offs: list[int] = []
    cur = 0
    by_shape: dict[tuple[int, int, int], list[int]] = {}
    for w_idx, sh in enumerate(shapes):
        sh_t = (int(sh[0]), int(sh[1]), int(sh[2]))
        offs.append(cur)
        cur += sh_t[0] * sh_t[1] * sh_t[2]
        by_shape.setdefault(sh_t, []).append(w_idx)
    if cur != s_tot:
        raise SeedVR2TP4Error(f"window shapes sum {cur} != S {s_tot}")

    buckets: list[dict[str, Any]] = []
    flat_parts: list[np.ndarray] = []
    txt_idx_u32 = np.arange(s_tot, s_tot + int(txt_len), dtype=np.uint32)
    for sh_t, idxs in by_shape.items():
        q_len = sh_t[0] * sh_t[1] * sh_t[2]
        rows = np.concatenate([tgt_np[offs[i] : offs[i] + q_len] for i in idxs]).astype(np.uint32, copy=False)
        rows_wt = np.concatenate([
            np.concatenate((tgt_np[offs[i] : offs[i] + q_len].astype(np.uint32, copy=False), txt_idx_u32))
            for i in idxs
        ])
        flat_parts.append(rows)
        buckets.append(
            {
                "shape": sh_t,
                "q_len": int(q_len),
                "k_len": int(q_len + int(txt_len)),
                "idxs": list(idxs),
                "n_win": len(idxs),
                "rows_u32": np.ascontiguousarray(rows),
                "rows_with_txt_u32": np.ascontiguousarray(rows_wt),
            }
        )
    bucket_flat = np.concatenate(flat_parts, axis=0)
    final_src_u32 = np.ascontiguousarray(np.argsort(bucket_flat).astype(np.uint32))
    return {
        "S": s_tot,
        "txt_len": int(txt_len),
        "n_windows": len(shapes),
        "buckets": buckets,
        "final_src_u32": final_src_u32,
    }


# ---- Cache Key, Manifest & K4 Ring Mesh Helpers --------------------------------------------------
def expected_tp4_tensor_files(num_layers: int = SEEDVR2_7B_LAYERS) -> list[str]:
    files: list[str] = []
    for i in range(num_layers):
        for s in STREAM_TAGS:
            for suf in BLOCK_TENSOR_SUFFIXES:
                files.append(f"b{i:02d}_{s}_{suf}.tensorbin")
    return files


def expected_tp4_host_meta_keys(
    num_layers: int,
    keys_dual: dict[str, dict[str, str]],
) -> list[str]:
    """Return the exact 516 tiny host/head + per-block AdaLN/bias keys needed when 36 TP4 blocks hit NVMe cache."""
    keys: list[str] = list(HOST_META_NON_BLOCK_KEYS)
    for i in range(int(num_layers)):
        for s_long in ("vid", "txt"):
            for k in ADA_KEYS:
                keys.append(f"blocks.{i}.{keys_dual[s_long][f'ada_{k}']}")
        keys.append(f"blocks.{i}.{keys_dual['vid']['out_b']}")
        keys.append(f"blocks.{i}.{keys_dual['vid']['mlp_proj_out_bias']}")
    return keys


def _try_load_host_meta_fast(
    *,
    dit: Any,
    host_cdir: Path,
    ckpt_path: Path,
    n_layers: int,
    keys_dual: dict[str, dict[str, str]],
    meta_init_fn: Any,
) -> tuple[list[dict[str, dict[str, Any]]], dict[str, Any]] | None:
    """Load 516 tiny host/head + AdaLN/bias tensors from NVMe safetensors, avoiding 31 GiB ColdStore torch.load."""
    sig = wc.safetensors_ckpt_cache_sig(HOST_META_COMPONENT)
    if not wc.validate_cache_dir(host_cdir, ckpt_path, expected_files=[HOST_META_FILENAME], sig=sig):
        return None
    try:
        from safetensors.torch import load_file

        host_sd = load_file(str(wc.safe_tensor_path(host_cdir, HOST_META_FILENAME)), device="cpu")
        exp_keys = expected_tp4_host_meta_keys(n_layers, keys_dual)
        missing_keys = [k for k in exp_keys if k not in host_sd]
        if missing_keys:
            raise KeyError(f"host_meta missing {len(missing_keys)} key(s), first={missing_keys[0]!r}")
        non_block_sd = {k: host_sd[k] for k in HOST_META_NON_BLOCK_KEYS}
        miss, unexp = dit.load_state_dict(non_block_sd, strict=False, assign=True)
        bad_miss = [m for m in miss if not m.startswith("blocks.") and not m.endswith("rope.freqs")]
        if bad_miss or unexp:
            raise SeedVR2TP4Error(f"host_meta non-block mismatch: missing={bad_miss}, unexpected={unexp}")
        dit.eval()
        for child_name, child_mod in dit.named_children():
            if child_name != "blocks":
                meta_init_fn(child_mod)
        ada_cpu: list[dict[str, dict[str, Any]]] = []
        for i in range(n_layers):
            ada_blk: dict[str, dict[str, Any]] = {}
            for s_long, s_short in (("vid", "v"), ("txt", "t")):
                ada_blk[s_short] = {
                    f"ada_{k}": host_sd[f"blocks.{i}.{keys_dual[s_long][f'ada_{k}']}"].float().contiguous()
                    for k in ADA_KEYS
                }
            ada_cpu.append(ada_blk)
        return ada_cpu, host_sd
    except Exception as exc:
        print(f"[tp4] WARN: NVMe host_meta cache load failed ({exc}); invalidating and falling back to full ckpt", flush=True)
        wc.invalidate_manifest(host_cdir)
        return None


def tp4_cache_signature(*, weight_dtype: str, ttnn_version: str) -> dict[str, Any]:
    return {
        "component": CACHE_COMPONENT,
        "variant": "7B",
        "tp": K4_RING_TP,
        "weight_dtype": validate_weight_dtype(weight_dtype),
        "ttnn_version": str(ttnn_version or "unknown"),
    }


def compute_tp4_cache_dir(
    cache_root: str | Path,
    ckpt_path: str | Path,
    *,
    weight_dtype: str,
    ttnn_version: str,
) -> Path:
    root_raw = Path(str(cache_root))
    if root_raw.is_symlink():
        raise SeedVR2TP4Error(f"refusing symlink cache_root: {root_raw}")
    ckpt_raw = Path(str(ckpt_path))
    if not ckpt_raw.is_file():
        raise SeedVR2TP4Error(f"checkpoint not found: {ckpt_raw}")
    sig = tp4_cache_signature(weight_dtype=weight_dtype, ttnn_version=ttnn_version)
    return wc.resolve_cache_dir(root_raw, ckpt_raw, component=CACHE_COMPONENT, sig=sig)


def load_batch_manifest(manifest_path: str | Path) -> list[dict[str, Any]]:
    raw_p = Path(str(manifest_path))
    if raw_p.is_symlink():
        raise SeedVR2TP4Error(f"refusing symlink batch manifest: {raw_p}")
    if not raw_p.is_file():
        raise SeedVR2TP4Error(f"batch manifest not found: {raw_p}")
    if raw_p.stat().st_size > MANIFEST_MAX_BYTES:
        raise SeedVR2TP4Error(f"batch manifest exceeds {MANIFEST_MAX_BYTES} bytes: {raw_p}")
    try:
        items = json.loads(raw_p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SeedVR2TP4Error(f"invalid JSON in batch manifest {raw_p}: {exc}") from exc
    if not isinstance(items, list) or not items or len(items) > MANIFEST_MAX_ITEMS:
        raise SeedVR2TP4Error(f"batch manifest must be a JSON list of 1..{MANIFEST_MAX_ITEMS} items")
    cleaned: list[dict[str, Any]] = []
    seen_outs: set[str] = set()
    seen_jids: set[str] = set()
    for idx, row in enumerate(items):
        if not isinstance(row, dict) or not row.get("input") or not row.get("out"):
            raise SeedVR2TP4Error(f"batch manifest item {idx} requires 'input' and 'out'")
        in_raw = Path(str(row["input"]))
        if in_raw.is_symlink():
            raise SeedVR2TP4Error(f"refusing symlink input in manifest item {idx}: {in_raw}")
        in_p = Path(os.path.abspath(str(in_raw)))
        out_p, _ = validate_output_paths(row["out"])
        out_key = str(out_p)
        if out_key in seen_outs:
            raise SeedVR2TP4Error(f"duplicate output path in batch manifest item {idx}: {out_p}")
        seen_outs.add(out_key)
        seed_v = row.get("seed", DEFAULT_SEED)
        if isinstance(seed_v, bool) or not isinstance(seed_v, int):
            raise SeedVR2TP4Error(f"invalid seed in manifest item {idx}: {seed_v!r}")
        item: dict[str, Any] = {"input": str(in_p), "out": out_key, "seed": int(seed_v)}
        if row.get("job_id"):
            jid = str(row["job_id"])
            if not SAFE_JOB_ID_RE.fullmatch(jid):
                raise SeedVR2TP4Error(f"unsafe job_id in manifest item {idx}: {jid!r}")
            if jid in seen_jids:
                raise SeedVR2TP4Error(f"duplicate job_id in batch manifest item {idx}: {jid!r}")
            seen_jids.add(jid)
            item["job_id"] = jid
        cleaned.append(item)
    return cleaned


def open_k4_ring_mesh(ttnn_mod: Any, *, tp: int = K4_RING_TP) -> Any:
    """Open MeshShape(1, 4) with verified 4x P150 K4 Ring fabric config (8192 B packets for BF16 AllReduce, L1=16384)."""
    seedvr2_7b_tp4_spec(tp=tp)
    rc = ttnn_mod.FabricRouterConfig()
    rc.max_packet_payload_size_bytes = K4_RING_FABRIC_PKT_BYTES
    ttnn_mod.set_fabric_config(ttnn_mod.FabricConfig.FABRIC_1D_RING, router_config=rc)
    return ttnn_mod.open_mesh_device(ttnn_mod.MeshShape(1, tp), l1_small_size=K4_RING_L1_SMALL_BYTES)


def close_k4_ring_mesh(ttnn_mod: Any, mesh: Any) -> None:
    if mesh is not None:
        ttnn_mod.close_mesh_device(mesh)


def _stop_requested(stop_file: str | None) -> str | None:
    if not stop_file:
        return None
    p = Path(stop_file)
    return str(p) if p.exists() else None


def _rotate_half_matrix(head_dim: int, rot_dim: int) -> Any:
    import torch

    mat = torch.zeros(head_dim, head_dim, dtype=torch.float32)
    for k in range(0, rot_dim, 2):
        mat[k, k + 1] = 1.0
        mat[k + 1, k] = -1.0
    return mat


def _rope_tables(freqs: Any, head_dim: int) -> tuple[Any, Any]:
    import torch

    cos = torch.ones(freqs.shape[0], head_dim, dtype=torch.float32)
    sin = torch.zeros(freqs.shape[0], head_dim, dtype=torch.float32)
    r = int(freqs.shape[1])
    cos[:, :r] = freqs.float().cos()
    sin[:, :r] = freqs.float().sin()
    return cos, sin


def _safe_dealloc(ttnn_mod: Any, tensors: Sequence[Any]) -> int:
    seen: set[int] = set()
    freed = 0
    for t in tensors:
        if t is None or id(t) in seen:
            continue
        seen.add(id(t))
        if hasattr(t, "is_allocated") and not t.is_allocated():
            continue
        ttnn_mod.deallocate(t)
        freed += 1
    return freed


def _compute_pcc(a: Any, b: Any) -> float:
    af = a.detach().cpu().float().reshape(-1)
    bf = b.detach().cpu().float().reshape(-1)
    am = af - af.mean()
    bm = bf - bf.mean()
    denom = float(am.norm() * bm.norm())
    if denom <= 0.0 or not math.isfinite(denom):
        return 0.0
    return float((am @ bm) / denom)


class SeedVR2TP4ResidentEngine:
    """On-card resident TP=4 SeedVR2-7B DiT engine (36 blocks resident, K4 Ring FABRIC_1D_RING)."""

    def __init__(
        self,
        *,
        ckpt_path: str | Path,
        pos_emb_path: str | Path,
        repo_dir: str | Path,
        shim_dir: str | Path,
        tools_dir: str | Path,
        models_dir: str | Path,
        extra_path: str | Path,
        weight_dtype: str = "bf16",
        cache_root: str | Path | None = None,
        oncard_gather: bool = True,
        minimal_matmul: bool = True,
        fp32_rms_act: bool = True,
        num_links: int = K4_RING_NUM_LINKS,
    ) -> None:
        self.spec = seedvr2_7b_tp4_spec(tp=K4_RING_TP)
        self.weight_dtype = validate_weight_dtype(weight_dtype)
        self.oncard_gather = bool(oncard_gather)
        self.minimal_matmul = bool(minimal_matmul)
        self.fp32_rms_act = bool(fp32_rms_act)
        if isinstance(num_links, bool) or not isinstance(num_links, int) or num_links != K4_RING_NUM_LINKS:
            raise SeedVR2TP4Error(f"K4 Ring requires num_links={K4_RING_NUM_LINKS}, got {num_links!r}")
        self.num_links = int(num_links)
        self.ckpt_path = Path(str(ckpt_path))
        self.pos_emb_path = Path(str(pos_emb_path))
        if not self.ckpt_path.is_file():
            raise SeedVR2TP4Error(f"checkpoint not found: {self.ckpt_path}")
        if not self.pos_emb_path.is_file():
            raise SeedVR2TP4Error(f"pos_emb not found: {self.pos_emb_path}")

        self._blocks: list[dict[str, dict[str, Any]]] = []
        self._ada_cpu: list[dict[str, dict[str, Any]]] = []
        self._static_dev: list[Any] = []
        self._plan_cache: dict[tuple[tuple[int, int, int], int], tuple[dict[str, dict[str, Any]], list[Any]]] = {}
        self._ones_dim = None
        self._tJ = None
        self._dit_kernels = None
        self._vid_in_w = None
        self._vid_in_b = None
        self._vid_out_w = None
        self._vid_out_b = None
        self._v_out_b_32: list[Any] = []
        self._v_mo_b_32: list[Any] = []
        self.mesh = None
        self._ttnn = None
        self._closed = False
        self._active_run_meta: dict[str, Any] = {}

        # Configure ColdStore vendor paths (drop regular models/ packages shadowing namespace models.dit)
        for p in list(sys.path):
            if p and os.path.isfile(os.path.join(p, "models", "__init__.py")):
                sys.path.remove(p)
        for p in (str(extra_path), str(models_dir), str(tools_dir), os.path.abspath(str(shim_dir)), os.path.abspath(str(repo_dir))):
            if p not in sys.path:
                sys.path.insert(0, p)
        os.chdir(os.path.abspath(str(repo_dir)))

        import torch
        import ttnn

        torch.set_grad_enabled(False)
        import flash_attn  # noqa: F401
        import apex.normalization  # noqa: F401
        import dit_rope
        import dit_spec
        import tt_dit_block as B
        import models.dit.nadit as dit_tree
        from models.dit_v2 import na
        import projects.video_diffusion_sr.infer as infer_mod
        from common.config import load_config
        from common.distributed.meta_init_utils import meta_non_persistent_buffer_init_fn
        from omegaconf import OmegaConf

        self._torch = torch
        self._ttnn = ttnn
        self._dit_rope = dit_rope
        self._dit_spec = dit_spec
        self._B = B
        self._na = na
        self._meta_non_persistent_buffer_init_fn = meta_non_persistent_buffer_init_fn

        infer_mod.get_device = lambda: torch.device("cpu")
        cfg = load_config(os.path.join(str(repo_dir), "configs_7b", "main.yaml"))
        OmegaConf.set_readonly(cfg, False)
        cfg.diffusion.cfg.scale = 1.0
        cfg.diffusion.cfg.rescale = 0.0
        cfg.diffusion.timesteps.sampling.steps = 1
        self._runner = infer_mod.VideoDiffusionInfer(cfg)
        self._runner.configure_diffusion()

        dim = self.spec["dim"]
        n_layers = self.spec["num_layers"]
        dit_cfg = dict(
            vid_in_channels=SEEDVR2_7B_VID_IN_CH,
            vid_out_channels=SEEDVR2_7B_VID_OUT_CH,
            vid_dim=dim,
            txt_in_dim=SEEDVR2_7B_TXT_IN_DIM,
            txt_dim=dim,
            emb_dim=ADA_TOTAL_CHUNKS * dim,
            heads=self.spec["heads"],
            head_dim=self.spec["head_dim"],
            expand_ratio=SEEDVR2_7B_EXPAND,
            norm="fusedrms",
            norm_eps=self.spec["norm_eps"],
            ada="single",
            qk_bias=False,
            qk_norm="fusedrms",
            patch_size=list(SEEDVR2_7B_PATCH),
            num_layers=n_layers,
            mlp_type="normal",
            block_type=n_layers * ["mmdit_sr"],
            window=n_layers * [tuple(SEEDVR2_7B_NUM_WINDOWS)],
            window_method=(n_layers // 2) * ["720pwin_by_size_bysize", "720pswin_by_size_bysize"],
            qk_rope=True,
            shared_qkv=False,
            shared_mlp=False,
        )
        t_ld0 = time.perf_counter()
        keys_dual = B.block_weight_keys(False, "normal")
        ttnn_ver = str(getattr(ttnn, "__version__", "0.81.1"))
        tp4_cache_ready = False
        host_cdir: Path | None = None
        if cache_root is not None:
            tp4_sig = tp4_cache_signature(weight_dtype=self.weight_dtype, ttnn_version=ttnn_ver)
            tp4_cdir = compute_tp4_cache_dir(cache_root, self.ckpt_path, weight_dtype=self.weight_dtype, ttnn_version=ttnn_ver)
            tp4_cache_ready = wc.validate_cache_dir(
                tp4_cdir,
                self.ckpt_path,
                expected_files=expected_tp4_tensor_files(n_layers),
                sig=tp4_sig,
            )
            host_cdir = wc.resolve_cache_dir(
                cache_root,
                self.ckpt_path,
                component=HOST_META_COMPONENT,
                sig=wc.safetensors_ckpt_cache_sig(HOST_META_COMPONENT),
            )

        with torch.device("meta"):
            self._dit = dit_tree.NaDiT(**dit_cfg)
        host_sd_fast: dict[str, Any] | None = None
        self.host_meta_cache_hit = False
        if tp4_cache_ready and host_cdir is not None:
            fast_res = _try_load_host_meta_fast(
                dit=self._dit,
                host_cdir=host_cdir,
                ckpt_path=self.ckpt_path,
                n_layers=n_layers,
                keys_dual=keys_dual,
                meta_init_fn=meta_non_persistent_buffer_init_fn,
            )
            if fast_res is not None:
                self._ada_cpu, host_sd_fast = fast_res
                self.host_meta_cache_hit = True
                print(
                    f"[tp4] NVMe host_meta cache HIT: {host_cdir} ({len(host_sd_fast)} tiny tensors, 0 ColdStore read) "
                    f"in {time.perf_counter() - t_ld0:.2f} s",
                    flush=True,
                )
            else:
                with torch.device("meta"):
                    self._dit = dit_tree.NaDiT(**dit_cfg)

        if host_sd_fast is None:
            sd = torch.load(str(self.ckpt_path), map_location="cpu", weights_only=False, mmap=True)
            sd = sd.get("state_dict", sd)
            miss, unexp = self._dit.load_state_dict(sd, strict=False, assign=True)
            miss = [m for m in miss if not m.endswith("rope.freqs")]
            if miss or unexp:
                raise SeedVR2TP4Error(f"7B state_dict mismatch: missing={miss}, unexpected={unexp}")
            self._dit.eval()
            meta_non_persistent_buffer_init_fn(self._dit)
            for i in range(n_layers):
                bsd = self._dit.blocks[i].state_dict()
                ada_blk: dict[str, dict[str, Any]] = {}
                for s_long, s_short in (("vid", "v"), ("txt", "t")):
                    ada_blk[s_short] = {
                        f"ada_{k}": bsd[keys_dual[s_long][f"ada_{k}"]].float().contiguous()
                        for k in ADA_KEYS
                    }
                self._ada_cpu.append(ada_blk)
            if cache_root is not None:
                try:
                    exp_host_keys = expected_tp4_host_meta_keys(n_layers, keys_dual)
                    host_subset = {k: sd[k] for k in exp_host_keys if k in sd}
                    if len(host_subset) == len(exp_host_keys):
                        saved_hm = wc.save_safetensors_ckpt_cache(
                            host_subset,
                            self.ckpt_path,
                            cache_root=cache_root,
                            component=HOST_META_COMPONENT,
                            filename=HOST_META_FILENAME,
                        )
                        print(f"[tp4] saved NVMe host_meta cache -> {saved_hm} ({len(host_subset)} keys)", flush=True)
                except Exception as exc:
                    print(f"[tp4] WARN: NVMe host_meta cache save failed ({exc}); continuing", flush=True)

        self._pos_emb = torch.load(str(self.pos_emb_path), map_location="cpu", weights_only=False).float()

        # Open MeshShape(1, 4) with K4 Ring fabric config and upload/load resident weights
        try:
            self.mesh = open_k4_ring_mesh(ttnn, tp=K4_RING_TP)
            self._core_grid = self.mesh.compute_with_storage_grid_size()
            self._ck_hifi2 = ttnn.init_device_compute_kernel_config(
                self.mesh.arch(),
                math_fidelity=ttnn.MathFidelity.HiFi2,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=True,
            )
            self._ck_hifi4 = ttnn.init_device_compute_kernel_config(
                self.mesh.arch(),
                math_fidelity=ttnn.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=True,
            )
            self._mm_cfgs: dict[str, Any] = {}
            if (
                self.minimal_matmul
                and hasattr(ttnn, "MinimalMatmulConfig")
                and hasattr(getattr(ttnn, "experimental", None), "minimal_matmul")
            ):
                self._mm_cfgs = {
                    "qkv": build_minimal_matmul_cfg(ttnn, self._core_grid, MM_CFG_BF16_QKV),
                    "out": build_minimal_matmul_cfg(ttnn, self._core_grid, MM_CFG_BF16_OUT),
                    "fc1": build_minimal_matmul_cfg(ttnn, self._core_grid, MM_CFG_BF16_FC1),
                    "fc2": build_minimal_matmul_cfg(ttnn, self._core_grid, MM_CFG_BF16_FC2),
                }
            ones_torch_dt = torch.float32 if self.fp32_rms_act else torch.bfloat16
            ones_tt_dt = ttnn.float32 if self.fp32_rms_act else ttnn.bfloat16
            self._ones_dim = self._rep(torch.ones(1, 1, 1, dim, dtype=ones_torch_dt), dt=ones_tt_dt)
            self._tJ = self._rep(
                _rotate_half_matrix(self.spec["head_dim"], self.spec["rotated_dims"]).reshape(
                    1, 1, self.spec["head_dim"], self.spec["head_dim"]
                ),
                dt=ttnn.bfloat16,
            )
            self._static_dev.extend([self._ones_dim, self._tJ])
            # On-card vid_in.proj (132->3072) and vid_out.proj (3072->64): shrinks H2D 23x and D2H 192x (-2.9s/clip, PCC=1.0)!
            vin_w = self._dit.vid_in.proj.weight.detach().bfloat16().t().contiguous().reshape(1, 1, -1, dim)
            vin_b = self._dit.vid_in.proj.bias.detach().bfloat16().contiguous().reshape(1, 1, 1, dim)
            vout_w = self._dit.vid_out.proj.weight.detach().bfloat16().t().contiguous().reshape(1, 1, dim, -1)
            vout_b = self._dit.vid_out.proj.bias.detach().bfloat16().contiguous().reshape(1, 1, 1, -1)
            self._vid_in_w = self._rep(vin_w, dt=ttnn.bfloat16)
            self._vid_in_b = self._rep(vin_b, dt=ttnn.bfloat16)
            self._vid_out_w = self._rep(vout_w, dt=ttnn.bfloat16)
            self._vid_out_b = self._rep(vout_b, dt=ttnn.bfloat16)
            self._static_dev.extend([self._vid_in_w, self._vid_in_b, self._vid_out_w, self._vid_out_b])
            self._vid_out_dim = int(self._dit.vid_out.proj.out_features)
            self._vid_in_dim = int(self._dit.vid_in.proj.in_features)

            # L1-pinned Full-FP32 Blackhole C++ Bias+AddCMul+RMSNorm+AdaLN kernels (fuses 6 DRAM ops -> 9.74ms/pass!)
            use_bh_dit = os.environ.get("H3_SEEDVR2_BH_KERNELS", "1").strip().lower() not in ("0", "false", "no", "off")
            if use_bh_dit and callable(getattr(ttnn, "generic_op", None)) and hasattr(ttnn, "MeshProgramDescriptor"):
                try:
                    import h3_seedvr2_kernels as _ks

                    self._dit_kernels = _ks.SeedVRDiTBlackholeKernels(
                        self.mesh, ttnn, torch, dim=dim, eps=self.spec["norm_eps"]
                    )
                    for i in range(n_layers):
                        if host_sd_fast is not None:
                            ob_src = host_sd_fast[f"blocks.{i}.{keys_dual['vid']['out_b']}"]
                            mb_src = host_sd_fast[f"blocks.{i}.{keys_dual['vid']['mlp_proj_out_bias']}"]
                        else:
                            bsd_i = self._dit.blocks[i].state_dict()
                            ob_src = bsd_i[keys_dual["vid"]["out_b"]]
                            mb_src = bsd_i[keys_dual["vid"]["mlp_proj_out_bias"]]
                        ob32 = ob_src.detach().bfloat16().reshape(1, 1, 1, dim).expand(1, 1, TILE_ALIGN, dim).contiguous()
                        mb32 = mb_src.detach().bfloat16().reshape(1, 1, 1, dim).expand(1, 1, TILE_ALIGN, dim).contiguous()
                        ob_d = self._rep(ob32, dt=ttnn.bfloat16)
                        mb_d = self._rep(mb32, dt=ttnn.bfloat16)
                        self._v_out_b_32.append(ob_d)
                        self._v_mo_b_32.append(mb_d)
                        self._static_dev.extend([ob_d, mb_d])
                    print("[tp4] Blackhole C++ L1-pinned DiT kernels active (bias_acmrms_ada)", flush=True)
                except Exception as exc:
                    print(f"[tp4] WARN: Blackhole C++ DiT kernels unavailable ({exc}); using ttnn path", flush=True)
                    if self._dit_kernels is not None:
                        try:
                            self._dit_kernels.close()
                        except Exception:
                            pass
                    self._dit_kernels = None

            self.weight_load_s, self.weight_cache_hit = self._load_or_build_resident_weights(cache_root, keys_dual)
            if not self.fp32_rms_act:
                for blk_d in self._blocks:
                    for s in STREAM_TAGS:
                        for nk in ("qn", "kn"):
                            w_cur = blk_d[s][nk]
                            if getattr(w_cur, "dtype", None) != ttnn.bfloat16:
                                blk_d[s][nk] = ttnn.typecast(w_cur, ttnn.bfloat16)
                                _safe_dealloc(ttnn, (w_cur,))
            self.host_load_s = round(time.perf_counter() - t_ld0, ROUND_TIMING_DIGITS)
        except BaseException:
            self.close()
            raise

        # Hook vid_in (skip CPU proj -> runs on-card!), block 0..35, and vid_out (skip CPU proj -> runs on-card!)
        orig_vid_out_fwd = self._dit.vid_out.forward

        def _vid_in_oncard_hook(vid_in_t, vid_shape_t):
            pt, ph, pw = self._dit.vid_in.patch_size
            if not (pt == ph == pw == 1):
                vid_in_t, vid_shape_t = self._na.rearrange(
                    vid_in_t, vid_shape_t, "(T t) (H h) (W w) c -> T H W (t h w c)", t=pt, h=ph, w=pw
                )
            return vid_in_t, vid_shape_t

        def _vid_out_oncard_hook(vid_out_t, vid_shape_t, cache=None):
            if int(vid_out_t.shape[-1]) != self._vid_out_dim:
                return orig_vid_out_fwd(vid_out_t, vid_shape_t, cache)
            pt, ph, pw = self._dit.vid_out.patch_size
            if not (pt == ph == pw == 1):
                vid_out_t, vid_shape_t = self._na.rearrange(
                    vid_out_t, vid_shape_t, "T H W (t h w c) -> (T t) (H h) (W w) c", t=pt, h=ph, w=pw
                )
            return vid_out_t, vid_shape_t

        self._dit.vid_in.forward = _vid_in_oncard_hook
        self._dit.vid_out.forward = _vid_out_oncard_hook
        self._dit.blocks[0].forward = self._blocks_0_to_35_forward
        for i in range(1, n_layers):
            self._dit.blocks[i].forward = self._passthrough_block

    def __enter__(self) -> "SeedVR2TP4ResidentEngine":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def _rep(self, t: Any, dt: Any = None, layout: Any = None) -> Any:
        ttnn = self._ttnn
        return ttnn.from_torch(
            t,
            dtype=dt or ttnn.bfloat16,
            layout=layout or ttnn.TILE_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )

    def _shard(self, parts: Sequence[Any], dt: Any = None, layout: Any = None) -> Any:
        """Shard tp 4D per-card tensors [b, ...] across MeshShape(1,4) via cat(dim=0) so rank stays 4D."""
        torch = self._torch
        ttnn = self._ttnn
        if len(parts) != K4_RING_TP or any(len(p.shape) != TENSOR_RANK_4D for p in parts):
            raise SeedVR2TP4Error(f"_shard expects {K4_RING_TP} 4D tensors, got {[tuple(p.shape) for p in parts]}")
        return ttnn.from_torch(
            torch.cat(list(parts), dim=0).contiguous(),
            dtype=dt or ttnn.bfloat16,
            layout=layout or ttnn.TILE_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
        )

    def _back_card0(self, t: Any, width: int, rows: int) -> Any:
        ttnn = self._ttnn
        if hasattr(ttnn, "get_device_tensors"):
            dev0 = ttnn.get_device_tensors(t)[0]
            return ttnn.to_torch(dev0).reshape(-1, width)[:rows].float()
        return ttnn.to_torch(
            t, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)
        ).reshape(K4_RING_TP, -1, width)[0][:rows].float()

    def _load_or_build_resident_weights(
        self,
        cache_root: str | Path | None,
        keys_dual: dict[str, dict[str, str]],
    ) -> tuple[float, bool]:
        ttnn = self._ttnn
        n_layers = self.spec["num_layers"]
        heads = self.spec["heads"]
        hd = self.spec["head_dim"]
        w_dt = ttnn.bfloat8_b if self.weight_dtype == "bfp8_b" else ttnn.bfloat16
        exp_files = expected_tp4_tensor_files(n_layers)
        ttnn_ver = str(getattr(ttnn, "__version__", "0.81.1"))

        cdir: Path | None = None
        sig = tp4_cache_signature(weight_dtype=self.weight_dtype, ttnn_version=ttnn_ver)
        if cache_root is not None:
            cdir = compute_tp4_cache_dir(cache_root, self.ckpt_path, weight_dtype=self.weight_dtype, ttnn_version=ttnn_ver)

        t0 = time.perf_counter()
        if cdir is not None and wc.validate_cache_dir(cdir, self.ckpt_path, expected_files=exp_files, sig=sig):
            print(f"[tp4] NVMe weight cache HIT: {cdir} ({len(exp_files)} tensors)", flush=True)
            for i in range(n_layers):
                blk_d: dict[str, dict[str, Any]] = {}
                for s in STREAM_TAGS:
                    sd_t: dict[str, Any] = {}
                    for suf in BLOCK_TENSOR_SUFFIXES:
                        fname = f"b{i:02d}_{s}_{suf}.tensorbin"
                        sd_t[suf] = ttnn.load_tensor(str(wc.safe_tensor_path(cdir, fname)), device=self.mesh)
                    blk_d[s] = sd_t
                self._blocks.append(blk_d)
            dt = round(time.perf_counter() - t0, ROUND_TIMING_DIGITS)
            print(f"[tp4] 36 resident blocks loaded from NVMe in {dt:.2f} s", flush=True)
            return dt, True

        print(f"[tp4] sharding 36 7B blocks onto MeshShape(1,4) ({self.weight_dtype})...", flush=True)
        if getattr(self, "host_meta_cache_hit", False):
            print("[tp4] WARN: TP4 block cache invalidated mid-init; hydrating full ckpt on CPU before sharding", flush=True)
            sd_hyd = self._torch.load(str(self.ckpt_path), map_location="cpu", weights_only=False, mmap=True)
            sd_hyd = sd_hyd.get("state_dict", sd_hyd)
            self._dit.load_state_dict(sd_hyd, strict=False, assign=True)
            if callable(getattr(self, "_meta_non_persistent_buffer_init_fn", None)):
                self._meta_non_persistent_buffer_init_fn(self._dit)
            self.host_meta_cache_hit = False
        for i in range(n_layers):
            bsd = self._dit.blocks[i].state_dict()
            blk_d = {}
            for s_long, s_short in (("vid", "v"), ("txt", "t")):
                km = keys_dual[s_long]
                qkv_s = shard_qkv_weight(bsd[km["qkv_w"]].bfloat16(), heads=heads, head_dim=hd, tp=K4_RING_TP)
                out_s = shard_row_weight(bsd[km["out_w"]].bfloat16(), tp=K4_RING_TP)
                mi_s = shard_col_weight(bsd[km["mlp_proj_in_weight"]].bfloat16(), tp=K4_RING_TP)
                mi_bs = shard_col_bias(bsd[km["mlp_proj_in_bias"]].bfloat16(), tp=K4_RING_TP)
                mo_s = shard_row_weight(bsd[km["mlp_proj_out_weight"]].bfloat16(), tp=K4_RING_TP)
                blk_d[s_short] = {
                    "qkv": self._shard([p.unsqueeze(0).unsqueeze(0) for p in qkv_s], dt=w_dt),
                    "out": self._shard([p.unsqueeze(0).unsqueeze(0) for p in out_s], dt=w_dt),
                    "out_b": self._rep(bsd[km["out_b"]].bfloat16().reshape(1, 1, 1, -1), dt=ttnn.bfloat16),
                    "qn": self._rep(bsd[km["qn_w"]].float().reshape(1, 1, 1, -1), dt=ttnn.float32),
                    "kn": self._rep(bsd[km["kn_w"]].float().reshape(1, 1, 1, -1), dt=ttnn.float32),
                    "mi": self._shard([p.unsqueeze(0).unsqueeze(0) for p in mi_s], dt=w_dt),
                    "mi_b": self._shard([p.unsqueeze(0).unsqueeze(0) for p in mi_bs], dt=ttnn.bfloat16),
                    "mo": self._shard([p.unsqueeze(0).unsqueeze(0) for p in mo_s], dt=w_dt),
                    "mo_b": self._rep(bsd[km["mlp_proj_out_bias"]].bfloat16().reshape(1, 1, 1, -1), dt=ttnn.bfloat16),
                }
            self._blocks.append(blk_d)

        if cdir is not None:
            try:
                wc.ensure_private_cache_dir(cdir)
                for i, blk_d in enumerate(self._blocks):
                    for s in STREAM_TAGS:
                        for suf in BLOCK_TENSOR_SUFFIXES:
                            fname = f"b{i:02d}_{s}_{suf}.tensorbin"
                            ttnn.dump_tensor(str(wc.safe_tensor_path(cdir, fname)), blk_d[s][suf])
                wc.write_manifest_atomic(cdir, self.ckpt_path, files=exp_files, sig=sig)
                print(f"[tp4] saved NVMe weight cache -> {cdir}", flush=True)
            except Exception as exc:
                print(f"[tp4] WARN: NVMe weight cache save failed ({exc}); continuing", flush=True)
                try:
                    wc.invalidate_manifest(cdir)
                except Exception:
                    pass
        dt = round(time.perf_counter() - t0, ROUND_TIMING_DIGITS)
        print(f"[tp4] 36 resident blocks ready on-card in {dt:.2f} s", flush=True)
        return dt, False

    def _rms32(self, t: Any, w_norm: Any) -> Any:
        ttnn = self._ttnn
        if self.fp32_rms_act:
            t32 = ttnn.typecast(t, ttnn.float32)
            y32 = ttnn.rms_norm(t32, weight=w_norm, epsilon=self.spec["norm_eps"], compute_kernel_config=self._ck_hifi4)
            y = ttnn.typecast(y32, ttnn.bfloat16)
            _safe_dealloc(ttnn, (t32, y32))
            return y
        return ttnn.rms_norm(t, weight=w_norm, epsilon=self.spec["norm_eps"], compute_kernel_config=self._ck_hifi4)

    def _lin(self, x: Any, w: Any, bias: Any = None, *, role: str = "qkv") -> Any:
        ttnn = self._ttnn
        rows = int(x.shape[-2])
        mode = select_matmul_path(rows=rows, weight_dtype=self.weight_dtype, minimal_matmul=self.minimal_matmul)
        if mode != "linear" and self._mm_cfgs:
            cfg = self._mm_cfgs.get(role) if mode == "minimal_matmul_cfg" else None
            return ttnn.experimental.minimal_matmul(
                x,
                w,
                bias_tensor=bias,
                config=cfg,
                compute_kernel_config=self._ck_hifi2,
            )
        return ttnn.linear(x, w, bias=bias, compute_kernel_config=self._ck_hifi2)

    def _reduce(self, t: Any) -> Any:
        ttnn = self._ttnn
        out = ttnn.all_reduce(t, cluster_axis=1, num_links=self.num_links, topology=ttnn.Topology.Ring)
        _safe_dealloc(ttnn, (t,))
        return out

    def _reduce_pair(self, v_raw: Any, t_raw: Any, s_tot: int, txt_len: int) -> tuple[Any, Any]:
        """Fuse video+text Ring AllReduce into ONE CCL launch (144 -> 72 barriers/clip, bit-identical)."""
        ttnn = self._ttnn
        if int(v_raw.shape[-2]) != int(s_tot) or int(t_raw.shape[-2]) != int(txt_len):
            raise SeedVR2TP4Error(
                f"_reduce_pair row mismatch: v={tuple(v_raw.shape)} (exp {s_tot}), t={tuple(t_raw.shape)} (exp {txt_len})"
            )
        dim = int(v_raw.shape[-1])
        s_pad = aligned_reduce_rows(s_tot)
        t_pad = aligned_reduce_rows(txt_len)
        vp = v_raw
        tp = t_raw
        cat = red = v_out = None
        v_alive = t_alive = True
        try:
            if s_pad > s_tot:
                vp = ttnn.pad(v_raw, ((0, 0), (0, 0), (0, s_pad - s_tot), (0, 0)), value=0.0)
            if t_pad > txt_len:
                tp = ttnn.pad(t_raw, ((0, 0), (0, 0), (0, t_pad - txt_len), (0, 0)), value=0.0)
            cat = ttnn.concat([vp, tp], dim=2)
            if vp is not v_raw:
                _safe_dealloc(ttnn, (vp,))
                vp = None
            if tp is not t_raw:
                _safe_dealloc(ttnn, (tp,))
                tp = None
            _safe_dealloc(ttnn, (v_raw, t_raw))
            v_alive = t_alive = False
            red = ttnn.all_reduce(cat, cluster_axis=1, num_links=self.num_links, topology=ttnn.Topology.Ring)
            _safe_dealloc(ttnn, (cat,))
            cat = None
            v_out = ttnn.slice(red, [0, 0, 0, 0], [1, 1, s_tot, dim])
            t_out = ttnn.slice(red, [0, 0, s_pad, 0], [1, 1, s_pad + txt_len, dim])
            _safe_dealloc(ttnn, (red,))
            return v_out, t_out
        except RuntimeError:
            _safe_dealloc(ttnn, (cat, red, v_out))
            if vp is not None and vp is not v_raw:
                _safe_dealloc(ttnn, (vp,))
            if tp is not None and tp is not t_raw:
                _safe_dealloc(ttnn, (tp,))
            if v_alive and t_alive:
                return self._reduce(v_raw), self._reduce(t_raw)
            raise
        except BaseException:
            _safe_dealloc(ttnn, (cat, red, v_out))
            if vp is not None and vp is not v_raw:
                _safe_dealloc(ttnn, (vp,))
            if tp is not None and tp is not t_raw:
                _safe_dealloc(ttnn, (tp,))
            if v_alive:
                _safe_dealloc(ttnn, (v_raw,))
            if t_alive:
                _safe_dealloc(ttnn, (t_raw,))
            raise

    def _rope_dev(self, t: Any, cosd: Any, sind: Any) -> Any:
        ttnn = self._ttnn
        rot = ttnn.matmul(t, self._tJ, compute_kernel_config=self._ck_hifi2)
        p1 = ttnn.mul(t, cosd)
        p2 = ttnn.mul(rot, sind)
        out = ttnn.add(p1, p2)
        _safe_dealloc(ttnn, (rot, p1, p2))
        if getattr(out, "dtype", ttnn.bfloat16) != ttnn.bfloat16:
            out_bf16 = ttnn.typecast(out, ttnn.bfloat16)
            _safe_dealloc(ttnn, (out,))
            return out_bf16
        return out

    def _passthrough_block(self, vid, txt, vid_shape, txt_shape, emb, cache):
        return (vid, txt, vid_shape, txt_shape)

    def _prepare_clip_plans(self, grid: tuple[int, int, int], txt_len: int) -> dict[str, dict[str, Any]]:
        cache_key = (grid, int(txt_len))
        cached = self._plan_cache.get(cache_key)
        if cached is not None:
            return cached[0]
        torch = self._torch
        ttnn = self._ttnn
        hd = self.spec["head_dim"]
        rope_dim = self.spec["rope_dim"]
        while len(self._plan_cache) >= MAX_PLAN_CACHE_ENTRIES:
            oldest_k = next(iter(self._plan_cache))
            _, old_dev = self._plan_cache.pop(oldest_k)
            _safe_dealloc(ttnn, old_dev)
        clip_dev: list[Any] = []
        plans: dict[str, dict[str, Any]] = {}
        try:
            for method in ("unshifted", "shifted"):
                wins = self._dit_spec.windows_unshifted(grid) if method == "unshifted" else self._dit_spec.windows_shifted(grid)
                tgt, src, shapes = self._B.window_index(grid, wins)
                plan = build_window_gather_plan(tgt, shapes, txt_len=txt_len)
                plan["tgt"] = tgt
                plan["src"] = src
                plan["shapes"] = shapes
                offs = []
                o = 0
                for t_w, h_w, w_w in shapes:
                    offs.append(o)
                    o += t_w * h_w * w_w
                plan["offs"] = offs
                rope_d: dict[tuple[int, int, int], tuple[Any, Any]] = {}
                rope_h: dict[tuple[int, int, int], tuple[Any, Any]] = {}
                for b in plan["buckets"]:
                    sh = b["shape"]
                    if sh not in rope_h:
                        f = self._dit_rope.vid_freqs_7b(*sh, rope_dim=rope_dim)
                        cos_h, sin_h = _rope_tables(f, hd)
                        rope_h[sh] = (cos_h, sin_h)
                        if not self.oncard_gather:
                            cosd = self._rep(cos_h.reshape(1, 1, b["q_len"], hd), dt=ttnn.float32)
                            sind = self._rep(sin_h.reshape(1, 1, b["q_len"], hd), dt=ttnn.float32)
                            clip_dev.extend([cosd, sind])
                            rope_d[sh] = (cosd, sind)
                    if self.oncard_gather:
                        rows_wt_t = torch.from_numpy(b["rows_with_txt_u32"].astype(np.int64)).to(torch.uint32).reshape(1, -1)
                        rows_wt_d = self._rep(rows_wt_t, dt=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
                        clip_dev.append(rows_wt_d)
                        b["rows_with_txt_d"] = rows_wt_d
                if self.oncard_gather:
                    s_tot_p = int(plan["S"])
                    cos_all = torch.ones(s_tot_p, hd, dtype=torch.float32)
                    sin_all = torch.zeros(s_tot_p, hd, dtype=torch.float32)
                    for b in plan["buckets"]:
                        c_sh, s_sh = rope_h[b["shape"]]
                        ql = b["q_len"]
                        for wi in b["idxs"]:
                            tok_ids = tgt[offs[wi] : offs[wi] + ql]
                            cos_all[tok_ids] = c_sh
                            sin_all[tok_ids] = s_sh
                    cos_all_d = self._rep(cos_all.reshape(1, 1, s_tot_p, hd), dt=ttnn.float32)
                    sin_all_d = self._rep(sin_all.reshape(1, 1, s_tot_p, hd), dt=ttnn.float32)
                    src_t = torch.from_numpy(plan["final_src_u32"].astype(np.int64)).to(torch.uint32).reshape(1, -1)
                    src_d = self._rep(src_t, dt=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
                    clip_dev.extend([cos_all_d, sin_all_d, src_d])
                    plan["cos_all_d"] = cos_all_d
                    plan["sin_all_d"] = sin_all_d
                    plan["final_src_d"] = src_d
                plan["rope_d"] = rope_d
                plans[method] = plan
        except BaseException:
            _safe_dealloc(ttnn, clip_dev)
            raise
        self._plan_cache[cache_key] = (plans, clip_dev)
        return plans

    def _run_attention_oncard(self, qkv_v: Any, qkv_t: Any, blk_w: dict[str, dict[str, Any]], plan: dict[str, Any], txt_len: int) -> tuple[Any, Any]:
        ttnn = self._ttnn
        hc = self.spec["hc"]
        hd = self.spec["head_dim"]
        inner_c = self.spec["inner_c"]
        s_tot = plan["S"]
        n_win_tot = plan["n_windows"]

        # Text stream Q/K/V -> [txt_len, inner_c] ROW_MAJOR (7B on_text=False -> Q/K rms32 only, no RoPE, zero permute!)
        qkv_t_rm = ttnn.to_layout(qkv_t, ttnn.ROW_MAJOR_LAYOUT)
        tq_s = ttnn.slice(qkv_t_rm, [0, 0, 0, 0], [1, 1, txt_len, inner_c])
        tk_s = ttnn.slice(qkv_t_rm, [0, 0, 0, inner_c], [1, 1, txt_len, 2 * inner_c])
        tv_s = ttnn.slice(qkv_t_rm, [0, 0, 0, 2 * inner_c], [1, 1, txt_len, QKV_PARTS * inner_c])
        tqh = ttnn.reshape(tq_s, (1, 1, txt_len * hc, hd))
        tkh = ttnn.reshape(tk_s, (1, 1, txt_len * hc, hd))
        tqh_t = ttnn.to_layout(tqh, ttnn.TILE_LAYOUT)
        tkh_t = ttnn.to_layout(tkh, ttnn.TILE_LAYOUT)
        tqn_t = self._rms32(tqh_t, blk_w["t"]["qn"])
        tkn_t = self._rms32(tkh_t, blk_w["t"]["kn"])
        tqn_rm = ttnn.to_layout(tqn_t, ttnn.ROW_MAJOR_LAYOUT)
        tkn_rm = ttnn.to_layout(tkn_t, ttnn.ROW_MAJOR_LAYOUT)
        tq_2d = ttnn.reshape(tqn_rm, (txt_len, inner_c))
        tk_2d = ttnn.reshape(tkn_rm, (txt_len, inner_c))
        tv_2d = ttnn.reshape(tv_s, (txt_len, inner_c))
        _safe_dealloc(ttnn, (qkv_t_rm, tq_s, tk_s, tqh, tkh, tqh_t, tkh_t, tqn_t, tkn_t))

        # Hoist BOTH video Q/K _rms32 AND flat window-local FP32 RoPE ONCE before the 13-bucket loop (26 -> 2 RoPEs/blk)!
        qkv_v_rm = ttnn.to_layout(qkv_v, ttnn.ROW_MAJOR_LAYOUT)
        qv_s = ttnn.slice(qkv_v_rm, [0, 0, 0, 0], [1, 1, s_tot, inner_c])
        kv_s = ttnn.slice(qkv_v_rm, [0, 0, 0, inner_c], [1, 1, s_tot, 2 * inner_c])
        vv_s = ttnn.slice(qkv_v_rm, [0, 0, 0, 2 * inner_c], [1, 1, s_tot, QKV_PARTS * inner_c])
        _safe_dealloc(ttnn, (qkv_v_rm,))

        qv_4 = ttnn.reshape(qv_s, (1, s_tot, hc, hd))
        kv_4 = ttnn.reshape(kv_s, (1, s_tot, hc, hd))
        qv_p = ttnn.permute(qv_4, PERM_NHLD)
        kv_p = ttnn.permute(kv_4, PERM_NHLD)
        has_aligned_s = (s_tot % TILE_ALIGN) == 0
        qh_t = ttnn.tilize_with_zero_padding(qv_p, use_multicore=True) if has_aligned_s else ttnn.to_layout(qv_p, ttnn.TILE_LAYOUT)
        kh_t = ttnn.tilize_with_zero_padding(kv_p, use_multicore=True) if has_aligned_s else ttnn.to_layout(kv_p, ttnn.TILE_LAYOUT)
        _safe_dealloc(ttnn, (qv_s, kv_s, qv_4, kv_4, qv_p, kv_p))
        qn_t = self._rms32(qh_t, blk_w["v"]["qn"])
        kn_t = self._rms32(kh_t, blk_w["v"]["kn"])
        _safe_dealloc(ttnn, (qh_t, kh_t))
        qr_t = self._rope_dev(qn_t, plan["cos_all_d"], plan["sin_all_d"])
        kr_t = self._rope_dev(kn_t, plan["cos_all_d"], plan["sin_all_d"])
        _safe_dealloc(ttnn, (qn_t, kn_t))
        has_u = (s_tot % TILE_ALIGN) == 0 and callable(getattr(ttnn, "untilize", None))
        qr_rm_pad = ttnn.untilize(qr_t, use_multicore=True) if has_u else ttnn.to_layout(qr_t, ttnn.ROW_MAJOR_LAYOUT)
        kr_rm_pad = ttnn.untilize(kr_t, use_multicore=True) if has_u else ttnn.to_layout(kr_t, ttnn.ROW_MAJOR_LAYOUT)
        _safe_dealloc(ttnn, (qr_t, kr_t))
        if int(qr_rm_pad.shape[-2]) > s_tot:
            qr_rm = ttnn.slice(qr_rm_pad, [0, 0, 0, 0], [1, hc, s_tot, hd])
            kr_rm = ttnn.slice(kr_rm_pad, [0, 0, 0, 0], [1, hc, s_tot, hd])
            _safe_dealloc(ttnn, (qr_rm_pad, kr_rm_pad))
        else:
            qr_rm, kr_rm = qr_rm_pad, kr_rm_pad
        qr_back = ttnn.permute(qr_rm, PERM_NHLD)
        kr_back = ttnn.permute(kr_rm, PERM_NHLD)
        _safe_dealloc(ttnn, (qr_rm, kr_rm))
        q_2d = ttnn.reshape(qr_back, (s_tot, inner_c))
        k_2d = ttnn.reshape(kr_back, (s_tot, inner_c))
        v_2d = ttnn.reshape(vv_s, (s_tot, inner_c))

        # Append 58 text tokens ONCE -> embedding(rows_with_txt_d) gathers video+text in ONE op (78 -> 3 concats/blk!)
        q_ext = ttnn.concat([q_2d, tq_2d], dim=0)
        k_ext = ttnn.concat([k_2d, tk_2d], dim=0)
        v_ext = ttnn.concat([v_2d, tv_2d], dim=0)
        _safe_dealloc(ttnn, (qr_back, kr_back, vv_s, q_2d, k_2d, v_2d, tqn_rm, tkn_rm, tv_s, tq_2d, tk_2d, tv_2d))

        bucket_vids: list[Any] = []
        bucket_keep: list[Any] = []
        txt_acc_f32 = None
        used_concat_heads = True
        for b in plan["buckets"]:
            n = b["n_win"]
            q_len = b["q_len"]
            span = b["k_len"]
            r_idx = b["rows_with_txt_d"]
            qf = ttnn.embedding(r_idx, q_ext)
            kf = ttnn.embedding(r_idx, k_ext)
            vf = ttnn.embedding(r_idx, v_ext)
            qr = ttnn.reshape(qf, (n, span, hc, hd))
            kr = ttnn.reshape(kf, (n, span, hc, hd))
            vr = ttnn.reshape(vf, (n, span, hc, hd))
            qp = ttnn.permute(qr, PERM_NHLD)
            kp = ttnn.permute(kr, PERM_NHLD)
            vp = ttnn.permute(vr, PERM_NHLD)
            qd = ttnn.to_layout(qp, ttnn.TILE_LAYOUT)
            kd = ttnn.to_layout(kp, ttnn.TILE_LAYOUT)
            vd = ttnn.to_layout(vp, ttnn.TILE_LAYOUT)
            _safe_dealloc(ttnn, (qf, kf, vf, qr, kr, vr, qp, kp, vp))

            q_ch, k_ch = select_sdpa_chunks(span)
            pc = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=self._core_grid,
                q_chunk_size=q_ch,
                k_chunk_size=k_ch,
                exp_approx_mode=False,
            )
            try:
                ad = ttnn.transformer.scaled_dot_product_attention(
                    qd,
                    kd,
                    vd,
                    is_causal=False,
                    program_config=pc,
                    compute_kernel_config=self._ck_hifi2,
                    output_concat_heads=True,
                )
            except TypeError:
                used_concat_heads = False
                ad = ttnn.transformer.scaled_dot_product_attention(
                    qd, kd, vd, is_causal=False, program_config=pc, compute_kernel_config=self._ck_hifi2
                )
            ad_rm = ttnn.to_layout(ad, ttnn.ROW_MAJOR_LAYOUT)
            _safe_dealloc(ttnn, (qd, kd, vd, ad))

            ad_v_free = None
            if used_concat_heads:
                ad_v = ttnn.slice(ad_rm, [0, 0, 0, 0], [n, 1, q_len, inner_c])
                bucket_keep.append(ad_v)
                bucket_vids.append(ttnn.reshape(ad_v, (n * q_len, inner_c)))
                ad_t = ttnn.slice(ad_rm, [0, 0, q_len, 0], [n, 1, span, inner_c])
            else:
                ad_v = ttnn.slice(ad_rm, [0, 0, 0, 0], [n, hc, q_len, hd])
                ad_vp = ttnn.permute(ad_v, PERM_NHLD)
                bucket_keep.append(ad_vp)
                bucket_vids.append(ttnn.reshape(ad_vp, (n * q_len, inner_c)))
                ad_t = ttnn.slice(ad_rm, [0, 0, q_len, 0], [n, hc, span, hd])
                ad_v_free = ad_v
            ad_t_tile = ttnn.to_layout(ad_t, ttnn.TILE_LAYOUT)
            ad_t_f32 = ttnn.typecast(ad_t_tile, ttnn.float32)
            ad_t_sum = ttnn.sum(ad_t_f32, dim=0, keepdim=True) if n > 1 else ad_t_f32
            if txt_acc_f32 is None:
                txt_acc_f32 = ad_t_sum
            else:
                new_acc = ttnn.add(txt_acc_f32, ad_t_sum)
                _safe_dealloc(ttnn, (txt_acc_f32, ad_t_sum))
                txt_acc_f32 = new_acc
            _safe_dealloc(ttnn, (ad_rm, ad_v_free, ad_t, ad_t_tile))
            if n > 1:
                _safe_dealloc(ttnn, (ad_t_f32,))

        _safe_dealloc(ttnn, (q_ext, k_ext, v_ext))
        all_b_rm = ttnn.concat(bucket_vids, dim=0) if len(bucket_vids) > 1 else bucket_vids[0]
        v_pre_rm = ttnn.embedding(plan["final_src_d"], all_b_rm)
        _safe_dealloc(ttnn, (*bucket_vids, *bucket_keep, all_b_rm))
        v_pre_4d = ttnn.reshape(v_pre_rm, (1, 1, s_tot, inner_c))
        av_in = ttnn.tilize_with_zero_padding(v_pre_4d, use_multicore=True) if callable(getattr(ttnn, "tilize_with_zero_padding", None)) else ttnn.to_layout(v_pre_4d, ttnn.TILE_LAYOUT)
        _safe_dealloc(ttnn, (v_pre_rm, v_pre_4d))

        t_mean_f32 = ttnn.mul(txt_acc_f32, 1.0 / float(n_win_tot))
        if used_concat_heads:
            at_in = ttnn.typecast(t_mean_f32, ttnn.bfloat16)
            _safe_dealloc(ttnn, (txt_acc_f32, t_mean_f32))
        else:
            t_mean_rm = ttnn.to_layout(t_mean_f32, ttnn.ROW_MAJOR_LAYOUT)
            t_mean_p = ttnn.permute(t_mean_rm, PERM_NHLD)
            t_mean_4d = ttnn.reshape(t_mean_p, (1, 1, txt_len, inner_c))
            t_mean_tile = ttnn.to_layout(t_mean_4d, ttnn.TILE_LAYOUT)
            at_in = ttnn.typecast(t_mean_tile, ttnn.bfloat16)
            _safe_dealloc(ttnn, (txt_acc_f32, t_mean_f32, t_mean_rm, t_mean_p, t_mean_4d, t_mean_tile))
        return av_in, at_in

    def _run_attention_host_gather(self, qkv_v: Any, qkv_t: Any, blk_w: dict[str, dict[str, Any]], plan: dict[str, Any], txt_len: int) -> tuple[Any, Any]:
        torch = self._torch
        ttnn = self._ttnn
        hc = self.spec["hc"]
        hd = self.spec["head_dim"]
        inner_c = self.spec["inner_c"]
        s_tot = plan["S"]
        tgt = plan["tgt"]
        src = plan["src"]
        offs = plan["offs"]

        qkv_v_h = ttnn.to_torch(qkv_v, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).reshape(K4_RING_TP, -1, QKV_PARTS * inner_c)[:, :s_tot].bfloat16()
        qkv_t_h = ttnn.to_torch(qkv_t, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).reshape(K4_RING_TP, -1, QKV_PARTS * inner_c)[:, :txt_len].bfloat16()
        tq, tk, tv = qkv_t_h.reshape(K4_RING_TP, txt_len, QKV_PARTS, hc, hd).unbind(2)
        tq_d = self._rms32(self._shard([tq[c].permute(1, 0, 2).reshape(1, hc, txt_len, hd).contiguous() for c in range(K4_RING_TP)]), blk_w["t"]["qn"])
        tk_d = self._rms32(self._shard([tk[c].permute(1, 0, 2).reshape(1, hc, txt_len, hd).contiguous() for c in range(K4_RING_TP)]), blk_w["t"]["kn"])
        tv_d = self._shard([tv[c].permute(1, 0, 2).reshape(1, hc, txt_len, hd).contiguous() for c in range(K4_RING_TP)])

        out_win = torch.zeros(K4_RING_TP, s_tot, hc, hd, dtype=torch.bfloat16)
        txt_acc = torch.zeros(K4_RING_TP, txt_len, hc, hd, dtype=torch.float32)
        for b in plan["buckets"]:
            n = b["n_win"]
            q_len = b["q_len"]
            span = b["k_len"]
            idxs = b["idxs"]
            cosd, sind = plan["rope_d"][b["shape"]]
            rows = torch.cat([tgt[offs[i] : offs[i] + q_len] for i in idxs])
            g = qkv_v_h[:, rows].reshape(K4_RING_TP, n, q_len, QKV_PARTS, hc, hd)
            qd_0 = self._shard([g[c, :, :, 0].permute(*PERM_NHLD).contiguous() for c in range(K4_RING_TP)])
            kd_0 = self._shard([g[c, :, :, 1].permute(*PERM_NHLD).contiguous() for c in range(K4_RING_TP)])
            vd_0 = self._shard([g[c, :, :, 2].permute(*PERM_NHLD).contiguous() for c in range(K4_RING_TP)])
            qd_n = self._rms32(qd_0, blk_w["v"]["qn"])
            kd_n = self._rms32(kd_0, blk_w["v"]["kn"])
            qd_r = self._rope_dev(qd_n, cosd, sind)
            kd_r = self._rope_dev(kd_n, cosd, sind)
            tq_rm = ttnn.to_layout(tq_d, ttnn.ROW_MAJOR_LAYOUT)
            tk_rm = ttnn.to_layout(tk_d, ttnn.ROW_MAJOR_LAYOUT)
            tv_rm = ttnn.to_layout(tv_d, ttnn.ROW_MAJOR_LAYOUT)
            tq_b = ttnn.concat([tq_rm] * n, dim=0) if n > 1 else tq_rm
            tk_b = ttnn.concat([tk_rm] * n, dim=0) if n > 1 else tk_rm
            tv_b = ttnn.concat([tv_rm] * n, dim=0) if n > 1 else tv_rm
            qdr_rm = ttnn.to_layout(qd_r, ttnn.ROW_MAJOR_LAYOUT)
            kdr_rm = ttnn.to_layout(kd_r, ttnn.ROW_MAJOR_LAYOUT)
            vd0_rm = ttnn.to_layout(vd_0, ttnn.ROW_MAJOR_LAYOUT)
            qd_rm = ttnn.concat([qdr_rm, tq_b], dim=2)
            kd_rm = ttnn.concat([kdr_rm, tk_b], dim=2)
            vd_rm = ttnn.concat([vd0_rm, tv_b], dim=2)
            qd = ttnn.to_layout(qd_rm, ttnn.TILE_LAYOUT)
            kd = ttnn.to_layout(kd_rm, ttnn.TILE_LAYOUT)
            vd = ttnn.to_layout(vd_rm, ttnn.TILE_LAYOUT)
            _safe_dealloc(
                ttnn,
                (qd_0, kd_0, vd_0, qd_n, kd_n, qd_r, kd_r, tq_rm, tk_rm, tv_rm, qdr_rm, kdr_rm, vd0_rm, qd_rm, kd_rm, vd_rm),
            )
            if n > 1:
                _safe_dealloc(ttnn, (tq_b, tk_b, tv_b))
            q_ch, k_ch = select_sdpa_chunks(span)
            pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=self._core_grid, q_chunk_size=q_ch, k_chunk_size=k_ch, exp_approx_mode=False)
            ad = ttnn.transformer.scaled_dot_product_attention(qd, kd, vd, is_causal=False, program_config=pc, compute_kernel_config=self._ck_hifi2)
            ah = ttnn.to_torch(ad, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).reshape(K4_RING_TP, n, hc, -1, hd)[:, :, :, :span].bfloat16().permute(*PERM_AH_HOST)
            _safe_dealloc(ttnn, (qd, kd, vd, ad))
            for j, i in enumerate(idxs):
                out_win[:, offs[i] : offs[i] + q_len] = ah[:, j, :q_len]
                txt_acc += ah[:, j, q_len:]

        _safe_dealloc(ttnn, (tq_d, tk_d, tv_d))
        v_pre = out_win.reshape(K4_RING_TP, s_tot, inner_c)[:, src]
        t_pre = (txt_acc / float(plan["n_windows"])).reshape(K4_RING_TP, txt_len, inner_c).bfloat16()
        av_in = self._shard([v_pre[c].reshape(1, 1, s_tot, inner_c).contiguous() for c in range(K4_RING_TP)])
        at_in = self._shard([t_pre[c].reshape(1, 1, txt_len, inner_c).contiguous() for c in range(K4_RING_TP)])
        return av_in, at_in

    def _blocks_0_to_35_forward(self, vid, txt, vid_shape, txt_shape, emb, cache):
        ttnn = self._ttnn
        dim = self.spec["dim"]
        n_layers = self.spec["num_layers"]
        grid = tuple(int(v) for v in vid_shape[0].tolist())
        s_tot = grid[0] * grid[1] * grid[2]
        txt_len = int(txt.shape[0])
        emb_f = emb.float()
        stop_file = self._active_run_meta.get("stop_file")

        plans = self._prepare_clip_plans(grid, txt_len)
        dk = self._dit_kernels
        v_in_d = x_v = x_t = y_v = y_t = h_v_mod = m_v_mod = out_v_d = None
        ada_all: list[tuple[dict[str, Any], dict[str, Any]]] = []
        ada_flat_dev: list[Any] = []
        per_block_s: list[float] = []
        dram_samples: list[int] = []
        try:
            if int(vid.shape[-1]) == self._vid_in_dim and self._vid_in_w is not None:
                v_in_d = self._rep(vid.bfloat16().contiguous().reshape(1, 1, s_tot, self._vid_in_dim), dt=ttnn.bfloat16)
                x_v = ttnn.linear(v_in_d, self._vid_in_w, bias=self._vid_in_b, compute_kernel_config=self._ck_hifi4)
                _safe_dealloc(ttnn, (v_in_d,))
                v_in_d = None
            else:
                x_v = self._rep(vid.bfloat16().contiguous().reshape(1, 1, s_tot, dim), dt=ttnn.bfloat16)
            x_t = self._rep(txt.bfloat16().contiguous().reshape(1, 1, txt_len, dim), dt=ttnn.bfloat16)
            # Pre-upload all 36 blocks' folded AdaLN vectors before block 0 (expanded to 32 rows for C++ L1-pinned kernel).
            for layer_i in range(n_layers):
                ada_v_h = fold_ada_vectors(emb_f, self._ada_cpu[layer_i]["v"], dim)
                ada_t_h = fold_ada_vectors(emb_f, self._ada_cpu[layer_i]["t"], dim)
                if dk is not None:
                    av_i = {
                        k: self._rep(v.reshape(1, 1, 1, dim).expand(1, 1, TILE_ALIGN, dim).contiguous(), dt=ttnn.bfloat16)
                        for k, v in ada_v_h.items()
                    }
                else:
                    av_i = {k: self._rep(v.reshape(1, 1, 1, dim), dt=ttnn.bfloat16) for k, v in ada_v_h.items()}
                at_i = {k: self._rep(v.reshape(1, 1, 1, dim), dt=ttnn.bfloat16) for k, v in ada_t_h.items()}
                ada_all.append((av_i, at_i))
                ada_flat_dev.extend(av_i.values())
                ada_flat_dev.extend(at_i.values())

            if dk is not None:
                h_v_mod = dk.rms_ada(x_v, ada_all[0][0]["attn_scale"], ada_all[0][0]["attn_shift"])

            for layer in range(n_layers):
                t_b0 = time.perf_counter()
                method = self._dit_spec.window_method(layer)
                plan = plans[method]
                blk_w = self._blocks[layer]
                av_d, at_d = ada_all[layer]

                # Attention half
                h_t = self._rms32(x_t, self._ones_dim)
                ht_sc = ttnn.mul(h_t, at_d["attn_scale"])
                h_t_mod = ttnn.add(ht_sc, at_d["attn_shift"])
                _safe_dealloc(ttnn, (h_t, ht_sc))
                if dk is None:
                    h_v = self._rms32(x_v, self._ones_dim)
                    hv_sc = ttnn.mul(h_v, av_d["attn_scale"])
                    h_v_mod = ttnn.add(hv_sc, av_d["attn_shift"])
                    _safe_dealloc(ttnn, (h_v, hv_sc))

                qkv_v = self._lin(h_v_mod, blk_w["v"]["qkv"], role="qkv")
                qkv_t = self._lin(h_t_mod, blk_w["t"]["qkv"], role="qkv")
                _safe_dealloc(ttnn, (h_v_mod, h_t_mod))
                h_v_mod = None

                if self.oncard_gather:
                    av_in, at_in = self._run_attention_oncard(qkv_v, qkv_t, blk_w, plan, txt_len)
                else:
                    av_in, at_in = self._run_attention_host_gather(qkv_v, qkv_t, blk_w, plan, txt_len)
                _safe_dealloc(ttnn, (qkv_v, qkv_t))

                av_raw = self._lin(av_in, blk_w["v"]["out"], role="out")
                at_raw = self._lin(at_in, blk_w["t"]["out"], role="out")
                _safe_dealloc(ttnn, (av_in, at_in))
                av_r, at_r = self._reduce_pair(av_raw, at_raw, s_tot, txt_len)

                at_o = ttnn.add(at_r, blk_w["t"]["out_b"])
                at_g = ttnn.mul(at_o, at_d["attn_gate"])
                y_t = ttnn.add(x_t, at_g)
                _safe_dealloc(ttnn, (x_t, at_r, at_o, at_g))
                x_t = None

                m_t = self._rms32(y_t, self._ones_dim)
                mt_sc = ttnn.mul(m_t, at_d["mlp_scale"])
                m_t_mod = ttnn.add(mt_sc, at_d["mlp_shift"])
                _safe_dealloc(ttnn, (m_t, mt_sc))

                if dk is not None:
                    # Fused 6-in-1 C++ Blackhole kernel: y_v = x_v + gate*(av_r + out_b); m_v_mod = rms32(y_v)*scale + shift!
                    y_v, m_v_mod = dk.bias_acmrms_ada(
                        x_v, av_r, self._v_out_b_32[layer], av_d["attn_gate"], av_d["mlp_scale"], av_d["mlp_shift"]
                    )
                    _safe_dealloc(ttnn, (x_v, av_r))
                    x_v = None
                else:
                    av_o = ttnn.add(av_r, blk_w["v"]["out_b"])
                    av_g = ttnn.mul(av_o, av_d["attn_gate"])
                    y_v = ttnn.add(x_v, av_g)
                    _safe_dealloc(ttnn, (x_v, av_r, av_o, av_g))
                    x_v = None
                    m_v = self._rms32(y_v, self._ones_dim)
                    mv_sc = ttnn.mul(m_v, av_d["mlp_scale"])
                    m_v_mod = ttnn.add(mv_sc, av_d["mlp_shift"])
                    _safe_dealloc(ttnn, (m_v, mv_sc))

                # MLP half (7B normal GELU MLP — exact standalone ttnn.gelu preserves PCC >= 0.9994)
                fv_i = self._lin(m_v_mod, blk_w["v"]["mi"], bias=blk_w["v"]["mi_b"], role="fc1")
                ft_i = self._lin(m_t_mod, blk_w["t"]["mi"], bias=blk_w["t"]["mi_b"], role="fc1")
                fv_h = ttnn.gelu(fv_i)
                ft_h = ttnn.gelu(ft_i)
                _safe_dealloc(ttnn, (m_v_mod, m_t_mod, fv_i, ft_i))
                m_v_mod = None

                fv_raw = self._lin(fv_h, blk_w["v"]["mo"], role="fc2")
                ft_raw = self._lin(ft_h, blk_w["t"]["mo"], role="fc2")
                _safe_dealloc(ttnn, (fv_h, ft_h))
                fv_r, ft_r = self._reduce_pair(fv_raw, ft_raw, s_tot, txt_len)

                f_t = ttnn.add(ft_r, blk_w["t"]["mo_b"])
                ft_g = ttnn.mul(f_t, at_d["mlp_gate"])
                z_t = ttnn.add(y_t, ft_g)
                _safe_dealloc(ttnn, (y_t, ft_r, f_t, ft_g))
                y_t = None
                x_t = z_t

                if dk is not None:
                    if layer + 1 < n_layers:
                        av_next = ada_all[layer + 1][0]
                        x_v, h_v_mod = dk.bias_acmrms_ada(
                            y_v, fv_r, self._v_mo_b_32[layer], av_d["mlp_gate"], av_next["attn_scale"], av_next["attn_shift"]
                        )
                    else:
                        x_v = dk.bias_addcmul(y_v, fv_r, self._v_mo_b_32[layer], av_d["mlp_gate"])
                    _safe_dealloc(ttnn, (y_v, fv_r))
                    y_v = None
                else:
                    f_v = ttnn.add(fv_r, blk_w["v"]["mo_b"])
                    fv_g = ttnn.mul(f_v, av_d["mlp_gate"])
                    x_v = ttnn.add(y_v, fv_g)
                    _safe_dealloc(ttnn, (y_v, fv_r, f_v, fv_g))
                    y_v = None

                dt_b = time.perf_counter() - t_b0
                per_block_s.append(round(dt_b, ROUND_TIMING_DIGITS))
                dram_b = 0
                if layer in (0, n_layers - 1):
                    try:
                        mv = ttnn.get_memory_view(self.mesh, ttnn.BufferType.DRAM)
                        dram_b = int(getattr(mv, "total_allocatable_size_bytes", 0) - getattr(mv, "total_free_bytes", 0))
                        dram_samples.append(dram_b)
                    except Exception:
                        dram_b = 0
                if layer in (0, 1, LOG_MID_LAYER, n_layers - 1):
                    pce = self.mesh.num_program_cache_entries()
                    print(
                        f"[tp4] block {layer:2d}/{n_layers} {method:9s} {dt_b:6.2f}s pcache={pce}"
                        + (f" dram={dram_b / GIB_BYTES:.2f}GiB" if dram_b else ""),
                        flush=True,
                    )
                sf = _stop_requested(stop_file)
                if sf:
                    raise SystemExit(STOP_EXIT_CODE)
                status_p = self._active_run_meta.get("status_file")
                if status_p and (layer == 0 or layer == n_layers - 1 or (layer + 1) % STATUS_UPDATE_STRIDE == 0):
                    tmp_s: Path | None = None
                    try:
                        clip_lbl = self._active_run_meta.get("clip_label") or "clip 1/1"
                        st_path = Path(status_p)
                        if not st_path.is_symlink():
                            tmp_s = st_path.with_name(f".{st_path.name}.tmp_{os.getpid()}")
                            if not tmp_s.is_symlink():
                                tmp_s.write_text(f"{clip_lbl} block {layer + 1}/{n_layers} ({method})\n", encoding="utf-8")
                                os.replace(tmp_s, st_path)
                    except OSError:
                        if tmp_s is not None and not tmp_s.is_symlink():
                            try:
                                tmp_s.unlink(missing_ok=True)
                            except OSError:
                                pass

            if self._vid_out_w is not None:
                out_v_d = ttnn.linear(x_v, self._vid_out_w, bias=self._vid_out_b, compute_kernel_config=self._ck_hifi4)
                out_v = self._back_card0(out_v_d, self._vid_out_dim, s_tot).to(vid.dtype)
                _safe_dealloc(ttnn, (out_v_d,))
                out_v_d = None
            else:
                out_v = self._back_card0(x_v, dim, s_tot).to(vid.dtype)
            self._active_run_meta["per_block_s"] = per_block_s
            self._active_run_meta["dram_samples_bytes"] = dram_samples
            self._active_run_meta["program_cache_entries"] = self.mesh.num_program_cache_entries()
            return (out_v, txt, vid_shape, txt_shape)
        finally:
            _safe_dealloc(ttnn, [v_in_d, x_v, x_t, y_v, y_t, h_v_mod, m_v_mod, out_v_d, *ada_flat_dev])

    def forward_latent(
        self,
        cond_latent: Any,
        *,
        seed: int = DEFAULT_SEED,
        stop_file: str | None = None,
        status_file: str | None = None,
        clip_label: str | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        torch = self._torch
        cond = cond_latent[0].float() if cond_latent.ndim == LATENT_NDIM_5D else cond_latent.float()
        torch.manual_seed(int(seed))
        noise = torch.randn_like(cond)
        condition = self._runner.get_condition(noise, task="sr", latent_blur=cond)
        latents, latents_shapes = self._na.flatten([noise])
        latents_cond, _ = self._na.flatten([condition])
        txt_embeds, txt_shapes = self._na.flatten([self._pos_emb])
        self._active_run_meta = {"stop_file": stop_file, "status_file": status_file, "clip_label": clip_label}

        t0 = time.perf_counter()
        out = self._runner.sampler.sample(
            x=latents,
            f=lambda a: self._dit(
                vid=torch.cat([a.x_t, latents_cond], dim=-1),
                txt=txt_embeds,
                vid_shape=latents_shapes,
                txt_shape=txt_shapes,
                timestep=a.t.repeat(1),
                disable_cache=False,
            ).vid_sample,
        )
        wall_s = round(time.perf_counter() - t0, ROUND_TIMING_DIGITS)
        out_5d = self._na.unflatten(out, latents_shapes)[0].unsqueeze(0)
        per = list(self._active_run_meta.get("per_block_s") or ())
        dram = list(self._active_run_meta.get("dram_samples_bytes") or ())
        meta = {
            "variant": "7B",
            "tp": K4_RING_TP,
            "num_links": self.num_links,
            "weight_dtype": self.weight_dtype,
            "oncard_gather": self.oncard_gather,
            "minimal_matmul": self.minimal_matmul,
            "fp32_rms_act": self.fp32_rms_act,
            "weight_load_s": self.weight_load_s,
            "weight_cache_hit": self.weight_cache_hit,
            "host_meta_cache_hit": self.host_meta_cache_hit,
            "host_load_s": self.host_load_s,
            "wall_s": wall_s,
            "block_total_s": round(sum(per), ROUND_TIMING_DIGITS),
            "cold_block_s": per[0] if per else None,
            "steady_mean_s": round(sum(per[1:]) / len(per[1:]), ROUND_TIMING_DIGITS) if len(per) > 1 else None,
            "per_block_s": per,
            "dram_first_gib": round(dram[0] / GIB_BYTES, ROUND_TIMING_DIGITS) if dram else None,
            "dram_last_gib": round(dram[-1] / GIB_BYTES, ROUND_TIMING_DIGITS) if dram else None,
            "dram_delta_gib": round((dram[-1] - dram[0]) / GIB_BYTES, ROUND_TIMING_DIGITS) if len(dram) >= 2 else 0.0,
            "program_cache_entries": self._active_run_meta.get("program_cache_entries"),
            "latent_shape": list(out_5d.shape),
            "seed": int(seed),
        }
        return out_5d, meta

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._ttnn is not None:
            if self._dit_kernels is not None:
                self._dit_kernels.close()
                self._dit_kernels = None
            all_t: list[Any] = list(self._static_dev)
            for _plans, c_dev in self._plan_cache.values():
                all_t.extend(c_dev)
            for blk_d in self._blocks:
                for sd_t in blk_d.values():
                    all_t.extend(sd_t.values())
            _safe_dealloc(self._ttnn, all_t)
            self._blocks.clear()
            self._static_dev.clear()
            self._plan_cache.clear()
            close_k4_ring_mesh(self._ttnn, self.mesh)
            self.mesh = None


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="On-card resident TP=4 SeedVR2-7B DiT engine (4x Blackhole P150 K4 Ring).")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pos-emb", required=True)
    ap.add_argument("--repo", default="/mnt/host-HDDdata/ColdStore/seedvr/SeedVR")
    ap.add_argument("--shim", default="/mnt/host-HDDdata/ColdStore/seedvr/s7b/shim")
    ap.add_argument("--tools", default="/mnt/host-HDDdata/ColdStore/seedvr/s7b/tools")
    ap.add_argument("--models", default="/mnt/host-HDDdata/ColdStore/seedvr/s7b/models")
    ap.add_argument("--extra-path", required=True)
    ap.add_argument("--input", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch-manifest", default=None)
    ap.add_argument("--weight-dtype", choices=VALID_WEIGHT_DTYPES, default="bf16")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--no-oncard-gather", action="store_true")
    ap.add_argument("--no-minimal-matmul", action="store_true")
    ap.add_argument("--bf16-rms-act", action="store_true", help="skip FP32 activation cast in _rms32 (optional speed probe)")
    ap.add_argument("--parity-ref", default=None)
    ap.add_argument("--parity-min-pcc", type=float, default=DEFAULT_PARITY_MIN_PCC)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--stop-file", default=None)
    ap.add_argument("--status-file", default=None)
    ap.add_argument("--done-dir", default=None)
    ap.add_argument("--gc-inputs", action="store_true", help="unlink lat_in_*.pt after atomic dit done marker")
    a = ap.parse_args(argv)

    try:
        min_pcc = validate_parity_min_pcc(a.parity_min_pcc)
        if a.batch_manifest:
            jobs = load_batch_manifest(a.batch_manifest)
        elif a.input and a.out:
            out_p, _ = validate_output_paths(a.out)
            jobs = [{"input": os.path.abspath(a.input), "out": str(out_p), "seed": int(a.seed)}]
        else:
            raise SeedVR2TP4Error("specify either --input + --out or --batch-manifest")
        ckpt_abs = os.path.abspath(a.ckpt)
        pos_abs = os.path.abspath(a.pos_emb)
        cache_abs = os.path.abspath(a.cache_dir) if a.cache_dir else None
        parity_abs = os.path.abspath(a.parity_ref) if a.parity_ref else None
        stop_abs = os.path.abspath(a.stop_file) if a.stop_file else None
        status_abs = os.path.abspath(a.status_file) if a.status_file else None
        done_abs = Path(os.path.abspath(a.done_dir)) if a.done_dir else None
        if done_abs is not None and done_abs.is_symlink():
            raise SeedVR2TP4Error(f"refusing symlink done_dir: {done_abs}")
    except SeedVR2TP4Error as exc:
        print(f"h3_seedvr2_tp4: FAIL: {exc}", file=sys.stderr)
        return BAD_ARG_EXIT_CODE

    with SeedVR2TP4ResidentEngine(
        ckpt_path=ckpt_abs,
        pos_emb_path=pos_abs,
        repo_dir=a.repo,
        shim_dir=a.shim,
        tools_dir=a.tools,
        models_dir=a.models,
        extra_path=a.extra_path,
        weight_dtype=a.weight_dtype,
        cache_root=cache_abs,
        oncard_gather=not a.no_oncard_gather,
        minimal_matmul=not a.no_minimal_matmul,
        fp32_rms_act=not a.bf16_rms_act,
    ) as eng:
        torch = eng._torch

        def _load_lat(path_s: str) -> Any:
            return torch.load(path_s, map_location="cpu", weights_only=True).float()

        def _save_clip_outputs(
            out_t: Any, meta_d: dict[str, Any], out_path: Path, json_path: Path, jid: str | None, src_in: str | None
        ) -> None:
            atomic_save_torch(torch, out_t, out_path)
            atomic_write_json(json_path, meta_d)
            if done_abs is not None and jid:
                done_m = done_abs / f"ckpt_dit_{jid}.done"
                if not done_m.is_symlink():
                    atomic_write_json(done_m, {"stage": "dit", "job_id": jid, "artifact": out_path.name, "size": out_path.stat().st_size, "ts": time.time()})
            if a.gc_inputs and src_in:
                sp_in = Path(src_in)
                if not sp_in.is_symlink() and sp_in.is_file():
                    try:
                        sp_in.unlink(missing_ok=True)
                    except OSError:
                        pass

        prev_save_fut: Any = None
        with ThreadPoolExecutor(max_workers=IO_ASYNC_WORKERS) as io_pool:
            next_z_fut: Any = None
            active_exc = False
            try:
                for idx, jb in enumerate(jobs):
                    if _stop_requested(stop_abs):
                        if next_z_fut is not None:
                            next_z_fut.cancel()
                        return STOP_EXIT_CODE
                    out_p, json_p = validate_output_paths(jb["out"])
                    z = next_z_fut.result() if next_z_fut is not None else _load_lat(jb["input"])
                    next_z_fut = io_pool.submit(_load_lat, jobs[idx + 1]["input"]) if (idx + 1) < len(jobs) else None
                    out_5d, meta = eng.forward_latent(
                        z,
                        seed=jb["seed"],
                        stop_file=stop_abs,
                        status_file=status_abs,
                        clip_label=f"clip {idx + 1}/{len(jobs)}",
                    )
                    if idx == 0 and parity_abs:
                        ref = torch.load(parity_abs, map_location="cpu", weights_only=True).float()
                        pcc = _compute_pcc(out_5d, ref)
                        meta["parity_pcc"] = round(pcc, PCC_ROUND_DIGITS)
                        meta["parity_passed"] = bool(pcc >= min_pcc)
                        print(f"[tp4] parity PCC={pcc:.6f} (min={min_pcc})", flush=True)
                        if not meta["parity_passed"]:
                            atomic_write_json(json_p, meta)
                            if next_z_fut is not None:
                                next_z_fut.cancel()
                            return PARITY_EXIT_CODE
                    # Drain previous clip's async save before queuing next: bounds RAM to 1 pending clip & fails fast on disk errors.
                    if prev_save_fut is not None:
                        prev_save_fut.result()
                        prev_save_fut = None
                    prev_save_fut = io_pool.submit(
                        _save_clip_outputs, out_5d, meta, out_p, json_p, jb.get("job_id"), jb.get("input")
                    )
                    print(
                        f"[tp4] clip {idx + 1}/{len(jobs)} compute done (saving -> {out_p}): wall={meta['wall_s']}s "
                        f"blocks={meta['block_total_s']}s (steady={meta['steady_mean_s']}s/blk) dram_delta={meta['dram_delta_gib']}GiB",
                        flush=True,
                    )
            except BaseException:
                active_exc = True
                if next_z_fut is not None:
                    next_z_fut.cancel()
                raise
            finally:
                if prev_save_fut is not None:
                    try:
                        prev_save_fut.result()
                    except BaseException:
                        if not active_exc:
                            raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
