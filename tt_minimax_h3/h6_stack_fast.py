# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Blackhole P150 (ttnn 0.81.1) 50-block resident TP=2 engine for MiniMax H3 (fl2va / ref2va / t2va).

Drop-in replacement for h6_stack.H3TPStack on native ttnn 0.81.1 (2x P150b, FABRIC_1D):
  - Fused AdaLN + RMSNorm + static-weight fold via dit_fused_distributed_rmsnorm + tilerow_remap (SRAM table)
  - Fused per-head QK-norm + head-split + interleaved 96/128 RoPE + BFP8 cast (weight-load rotary perm)
  - 8-tile DST minimal_matmul_split(3) (QKV), minimal_matmul(fuse_swiglu=True) (FC1), to_out, FC2
  - Plain SDPA with output_concat_heads=True, exact S_TILE alignment (zero head-stride shift)
  - BF16 residual stream (zero residual BFP8 noise) + BFP8 8-link AG + 6-link RS
  - On-device BF16 -> BFP8 weight conversion (~20 s load vs 214 s host packing; 9.5 GiB/card)

Profiles:
  pristine      : BFP8 weights (R-H9-BFP8-EYE), HiFi2 matmuls + HiFi2 SDPA, BF16 residuals
  pristine_bf16 : BF16 weights (18.0 GiB/card), HiFi2 everywhere, BF16 residuals
  bfp8_fast     : BFP8 weights + SRAM-packed LoFi matmuls (blks 2..47) + 100% dense HiFi2 SDPA + Blackhole C++ L1 fused kernels + BFP8 8-link RS
  bfp8_turbo    : bfp8_fast + load-time 1.0525x scale-compensated LoFi SDPA on middle blks 8..41 (S >= 8192; HiFi2 fallback on short clips)
"""

from __future__ import annotations

from collections import OrderedDict
import concurrent.futures
import ctypes
import gc
import hashlib
import json
import math
import mmap
import os
import struct
import sys
import time

import torch
import torch.nn.functional as F
import ttnn

TT_DIT_SRC = "./tt_metal_src"
if TT_DIT_SRC not in sys.path:
    sys.path.insert(0, TT_DIT_SRC)

from models.tt_dit.models.transformers.minimax_h3.adaln_tilerow import tilerow_remap
from models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3 import (
    prepare_rope_tables,
    rope_channel_permutation,
)
from models.tt_dit.utils.mochi import get_rot_transformation_mat
from models.tt_dit.utils.tensor import prepare_for_fused_swiglu
import h3_bh_kernels as _bhk
from h3_bh_kernels import (
    H3BlackholeKernels,
    SPARSE_ADAPTIVE_DELTA_LOGIT,
    SPARSE_HDIM_SQRT,
    adaptive_k_min_for_plan,
    build_multiref_route_plan,
)

halfsplit_head_perm = getattr(_bhk, "halfsplit_head_perm", None)
to_halfsplit_rope = getattr(_bhk, "to_halfsplit_rope", None)

adaptive_delta_logit_for_plan = getattr(
    _bhk, "adaptive_delta_logit_for_plan", lambda plan, default_delta=SPARSE_ADAPTIVE_DELTA_LOGIT: float(default_delta)
)

SPARSE_Q_BLK_TILES = int(getattr(_bhk, "SPARSE_Q_BLK_TILES", 8))
SPARSE_Q_BLK_TILES_TP4 = int(getattr(_bhk, "SPARSE_Q_BLK_TILES_TP4", 8))
SPARSE_GROUP_MAX = int(getattr(_bhk, "SPARSE_GROUP_MAX", 1))
SPARSE_GROUP_MAX_TP4 = int(getattr(_bhk, "SPARSE_GROUP_MAX_TP4", 1))
SPARSE_GROUP_MIN_SEQ = int(getattr(_bhk, "SPARSE_GROUP_MIN_SEQ", 24000))

# Model geometry (MiniMax H3 fl2va / ref2va 20.11B)
HID = 5376
HEADS = 56
HDIM = 128
INNER = HEADS * HDIM
FFN = 14336
ROT = 96
HALF = 48
EPS = 1e-5
TILE = 32
MOD_CHUNKS = 6
MODALITY_NUM = 3
QKV_CHUNKS = 3
MOD_SH_MSA, MOD_SC_MSA, MOD_GA_MSA, MOD_SH_MLP, MOD_SC_MLP, MOD_GM_MLP = range(MOD_CHUNKS)
NORM_SLOTS_PER_BLK = 4
NORM_SLOT_SC1, NORM_SLOT_SH1, NORM_SLOT_SC2, NORM_SLOT_SH2 = range(NORM_SLOTS_PER_BLK)

# Blackhole 0.81.1 hardware tuning constants (16 KiB L1_SMALL holds CCL semaphores -> +48 KiB L1/core, 0 fragmentation)
L1_SMALL_BYTES = 16384
FABRIC_PKT_BYTES_BF16 = 8192
FABRIC_PKT_BYTES_BFP8 = 4352
VALID_FABRIC_PKT_BYTES = (FABRIC_PKT_BYTES_BFP8, FABRIC_PKT_BYTES_BF16)
MATERIALIZE_BATCH_BLOCKS = 5


class ImageStepCancelledError(RuntimeError):
    """Raised when an in-flight MiniMax-H3-Image PDD loop is cancelled cleanly between steps."""


def resolve_fabric_pkt_bytes(profile: str, override: int | None = None) -> int:
    """Resolve 4x P150 K4 fabric packet payload bytes (default 4352 B matches 4x1088 B BFP8 tiles; Floor 11 A/B proven)."""
    if override is not None:
        val = int(override)
    else:
        raw = os.environ.get("H6_FABRIC_PKT_BYTES", "").strip()
        if not raw:
            return FABRIC_PKT_BYTES_BFP8
        try:
            val = int(raw)
        except ValueError as exc:
            raise ValueError(f"Invalid H6_FABRIC_PKT_BYTES={raw!r}; expected one of {VALID_FABRIC_PKT_BYTES}") from exc
    if val not in VALID_FABRIC_PKT_BYTES:
        raise ValueError(f"Unsupported fabric_pkt_bytes={val}; expected one of {VALID_FABRIC_PKT_BYTES}")
    return val
DEFAULT_RS_NUM_LINKS = 6
DEFAULT_MAX_MIXED_TILES = 64
SDPA_Q_CHUNK_MAX = 256
SDPA_K_CHUNK_MAX = 1024
ST_HDR_BYTES = 8
PROGRESS_LOG_STEP = 10
ONCARD_MODES = ("off", "final", "both")
ONCARD_BIAS_COLS = 2
ONCARD_IMAGE_BIAS_COLS = 1
VIDEO_PATCH_DIM = 96
TOKEN_REFINER_NUM_LAYERS = 2
TOKEN_REFINER_TEXT_DIM = 5120
TOKEN_REFINER_SDPA_CHUNK = 256
TOKEN_REFINER_BUCKETS = (1024, 2048, 4096, 8192, 12288, 16384, 20480, 24576, 28672, 32768, 36864)
IMAGE_DENSE_SDPA_MAX_S = 20480
SWAP_BLOCK_WEIGHT_KEYS = ("qkv", "out", "fc1", "fc2")
ONCARD_FINAL_CHUNKS = 2
CTX_CACHE_MAX = 4
AG_BUF_CACHE_MAX = 8
ROPE_SIG_DIGEST_BYTES = 16
# Swept TP=4 Blackhole K4 Ring dim=2 contiguous reduce_scatter_minimal_async constants (2.02ms vs 3.22ms, diff=0.0)
RS_CONTIG_NUM_WORKERS = 8
RS_CONTIG_CHUNKS_PER_SYNC = 160
RS_CONTIG_BUFFERS_PER_CHANNEL = 2
RS_CONTIG_SEM_COUNT = 3
RS_PINGPONG_DEPTH = 2
RS_BUF_CACHE_MAX = 4
SP_CCL_CACHE_MAX_TOTAL_ROWS = 180_000
SP_CCL_LARGE_RELEASE_ROWS = 32_768
MOD_DEV_CACHE_MAX = 2
ADALN_IN_DIM = 8
SWAP_TIMING_ROUND_DIGITS = 3
MAX_LORA_HOST_BUNDLES = 3
LORA_MERGE_CHUNK_BLOCKS = 4
LORA_SCALE_MIN = -4.0
LORA_SCALE_MAX = 4.0
LORA_SCALE_ROUND_DIGITS = 6


def _max_lora_host_bundles() -> int:
    """Resolve host-RAM LoRA LRU slot cap from H3_MAX_LORA_HOST_BUNDLES (clamped >= 1)."""
    raw = os.environ.get("H3_MAX_LORA_HOST_BUNDLES")
    if raw is None or not str(raw).strip():
        return MAX_LORA_HOST_BUNDLES
    try:
        val = int(str(raw).strip())
    except ValueError:
        return MAX_LORA_HOST_BUNDLES
    return max(1, val)


def _trim_host_ram() -> None:
    """Reclaim Python cycles and ask glibc malloc to return freed arenas to the OS."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def prepare_lora_cpu_weights(
    ckpt_path: str,
    lora_path: str,
    lora_scale: float,
    *,
    nblocks: int,
    tp: int,
    hc: int,
    hd_c: int,
    ffn_c: int,
    use_halfsplit_rope: bool,
    include_lofi: bool,
    lofi_range: tuple[int, int],
    want_tr: bool,
    block_start: int = 0,
    block_end: int | None = None,
) -> dict[str, Any]:
    """Run CPU-only TurboLoRA merge outside dev_lock for blocks [block_start, block_end) (default all blocks)."""
    import h18_lora_merge as _h18

    if isinstance(lora_scale, bool) or not isinstance(lora_scale, (int, float)):
        raise ValueError(f"lora_scale must be a finite float in [{LORA_SCALE_MIN}, {LORA_SCALE_MAX}], got {lora_scale!r}")
    scale_f = float(lora_scale)
    if not math.isfinite(scale_f) or scale_f < LORA_SCALE_MIN or scale_f > LORA_SCALE_MAX:
        raise ValueError(f"lora_scale must be finite in [{LORA_SCALE_MIN}, {LORA_SCALE_MAX}], got {lora_scale!r}")

    n_tot = int(nblocks)
    b_start = max(0, int(block_start))
    b_end = n_tot if block_end is None else min(n_tot, int(block_end))
    if b_start > b_end:
        raise ValueError(f"Invalid LoRA block range [{b_start}, {b_end}) for nblocks={n_tot}")

    perm = rope_channel_permutation(HDIM, ROT)
    if use_halfsplit_rope:
        perm = perm[halfsplit_head_perm(HDIM)]
    lofi_start, lofi_end = int(lofi_range[0]), int(lofi_range[1])

    st_base = SafetensorsMmap(ckpt_path)
    try:
        with _h18.SafeHeader(ckpt_path) as ckpt_hdr, _h18.TurboLoRA(lora_path, scale_f, target=ckpt_hdr) as lora_obj:
            def _merged(full_key: str, precomputed_delta: torch.Tensor | None = None) -> torch.Tensor:
                base_w = st_base.get(full_key)
                delta = precomputed_delta if precomputed_delta is not None else lora_obj.delta_for(full_key)
                if delta is None:
                    return base_w
                delta.add_(base_w)
                return delta.to(torch.bfloat16)

            blocks_cpu: list[dict[str, list[torch.Tensor]]] = []
            for i in range(b_start, b_end):
                pref = f"blocks.{i}."
                wq, wk, wv = _merged(pref + "attn.qkv_proj.weight").split(INNER, dim=0)
                wq_p = wq.view(HEADS, HDIM, HID).index_select(1, perm).reshape(INNER, HID)
                wk_p = wk.view(HEADS, HDIM, HID).index_select(1, perm).reshape(INNER, HID)
                qkv_parts = [
                    torch.cat([wq_p[c * hd_c : (c + 1) * hd_c], wk_p[c * hd_c : (c + 1) * hd_c], wv[c * hd_c : (c + 1) * hd_c]], dim=0).t().contiguous()
                    for c in range(tp)
                ]
                wo = _merged(pref + "attn.out_proj.weight")
                out_parts = [wo[:, c * hd_c : (c + 1) * hd_c].t().contiguous() for c in range(tp)]
                wg, wu = _merged(pref + "mlp.fc1.weight").split(FFN, dim=0)
                fc1_parts = [
                    prepare_for_fused_swiglu(
                        torch.cat([wg[c * ffn_c : (c + 1) * ffn_c], wu[c * ffn_c : (c + 1) * ffn_c]], dim=0).t().contiguous(),
                        ndev=1,
                        gate_is_first=True,
                    )
                    for c in range(tp)
                ]
                wf2 = _merged(pref + "mlp.fc2.weight")
                fc2_parts = [wf2[:, c * ffn_c : (c + 1) * ffn_c].t().contiguous() for c in range(tp)]
                entry: dict[str, list[torch.Tensor]] = {
                    "qkv": qkv_parts,
                    "out": out_parts,
                    "fc1": fc1_parts,
                    "fc2": fc2_parts,
                }
                if include_lofi and lofi_start <= i <= lofi_end:
                    # Cast back to BF16 before staging (~1.1 GiB less transient host RAM across 31 LoFi blocks)
                    wo_l = (wo.float() * LOFI_SDPA_SCALE_COMP).to(torch.bfloat16)
                    entry["out_lofi"] = [wo_l[:, c * hd_c : (c + 1) * hd_c].t().contiguous() for c in range(tp)]
                blocks_cpu.append(entry)

            tr_blocks_cpu: list[dict[str, list[torch.Tensor]]] = []
            if want_tr and b_end >= n_tot:
                # Single-pass TokenRefiner delta check: compute each delta ONCE and skip all-zero padded refiner blocks!
                tr_suffixes = ("attn.qkv_proj.weight", "attn.out_proj.weight", "mlp.fc1.weight", "mlp.fc2.weight")
                tr_deltas: dict[str, torch.Tensor] = {}
                tr_has_nonzero = False
                for bi in range(TOKEN_REFINER_NUM_LAYERS):
                    for sfx in tr_suffixes:
                        fkey = f"token_refiner.blocks.{bi}.{sfx}"
                        if fkey in lora_obj.plan:
                            d_tr = lora_obj.delta_for(fkey)
                            if d_tr is not None:
                                tr_deltas[fkey] = d_tr
                                if not tr_has_nonzero and bool((d_tr != 0).any()):
                                    tr_has_nonzero = True
                if tr_has_nonzero:
                    for bi in range(TOKEN_REFINER_NUM_LAYERS):
                        pref = f"token_refiner.blocks.{bi}."
                        wq, wk, wv = _merged(pref + "attn.qkv_proj.weight", tr_deltas.pop(pref + "attn.qkv_proj.weight", None)).split(INNER, dim=0)
                        qkv_p = [
                            torch.cat([wq[c * hd_c : (c + 1) * hd_c], wk[c * hd_c : (c + 1) * hd_c], wv[c * hd_c : (c + 1) * hd_c]], dim=0).t().contiguous()
                            for c in range(tp)
                        ]
                        wo = _merged(pref + "attn.out_proj.weight", tr_deltas.pop(pref + "attn.out_proj.weight", None))
                        out_p = [wo[:, c * hd_c : (c + 1) * hd_c].t().contiguous() for c in range(tp)]
                        wg, wu = _merged(pref + "mlp.fc1.weight", tr_deltas.pop(pref + "mlp.fc1.weight", None)).split(FFN, dim=0)
                        fc1_p = [
                            prepare_for_fused_swiglu(
                                torch.cat([wg[c * ffn_c : (c + 1) * ffn_c], wu[c * ffn_c : (c + 1) * ffn_c]], dim=0).t().contiguous(),
                                ndev=1,
                                gate_is_first=True,
                            )
                            for c in range(tp)
                        ]
                        wf2 = _merged(pref + "mlp.fc2.weight", tr_deltas.pop(pref + "mlp.fc2.weight", None))
                        fc2_p = [wf2[:, c * ffn_c : (c + 1) * ffn_c].t().contiguous() for c in range(tp)]
                        tr_blocks_cpu.append({"qkv": qkv_p, "out": out_p, "fc1": fc1_p, "fc2": fc2_p})
                tr_deltas.clear()

            return {
                "block_start": b_start,
                "block_end": b_end,
                "blocks": blocks_cpu,
                "tr_blocks": tr_blocks_cpu,
                "rank": int(lora_obj.rank),
                "n_modules": int(lora_obj.n_modules),
                "include_lofi": bool(include_lofi),
            }
    finally:
        st_base.close()


def _evict_sp_ccl_cache(
    cache: dict,
    max_entries: int,
    max_total_rows: int,
    incoming_rows: int,
    dealloc_fn,
) -> None:
    """Evict oldest SP CCL buffer entries by BOTH entry count and total S_pad row budget (prevents B1->B2 DRAM OOM)."""
    total_rows = sum(int(k[0][2]) for k in cache.keys())
    inc = int(incoming_rows)
    while cache and (len(cache) >= int(max_entries) or (total_rows + inc) > int(max_total_rows)):
        old_k, old_val = next(iter(cache.items()))
        del cache[old_k]
        total_rows -= int(old_k[0][2])
        dealloc_fn(old_val)


def rope_sig_from_tensor(tag: str, tensor: torch.Tensor) -> str:
    """Content-addressable 16-byte BLAKE2b signature for 2D/3D RoPE tables or position_ids."""
    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return f"{tag}:{hashlib.blake2b(raw, digest_size=ROPE_SIG_DIGEST_BYTES).hexdigest()}"


def build_adaln_prefolded_cpu_weight(
    adaln_list: list[tuple[torch.Tensor, torch.Tensor]],
    norm1_list: list[torch.Tensor],
    norm2_list: list[torch.Tensor],
    *,
    hid: int = HID,
) -> torch.Tensor:
    """Pre-fold 1+b and *norm1/*norm2 into one contiguous [9, nb*3*6*HID] FP32 matrix (exact CPU GEMM, 0.0 diff!)."""
    nb = len(adaln_list)
    w_rows = torch.empty(ADALN_IN_DIM + 1, nb, MODALITY_NUM, MOD_CHUNKS, hid, dtype=torch.float32)
    for i in range(nb):
        ad_w, ad_b = adaln_list[i]
        w_v = ad_w.float().view(MODALITY_NUM, MOD_CHUNKS, hid, ADALN_IN_DIM)
        b_v = ad_b.float().view(MODALITY_NUM, MOD_CHUNKS, hid)
        n1_v = norm1_list[i].float()
        n2_v = norm2_list[i].float()
        for slot in range(MOD_CHUNKS):
            ws = w_v[:, slot]
            bs = b_v[:, slot]
            if slot == MOD_SC_MSA:
                ws = ws * n1_v.view(1, hid, 1)
                bs = (1.0 + bs) * n1_v.view(1, hid)
            elif slot == MOD_SC_MLP:
                ws = ws * n2_v.view(1, hid, 1)
                bs = (1.0 + bs) * n2_v.view(1, hid)
            w_rows[:ADALN_IN_DIM, i, :, slot, :] = ws.permute(2, 0, 1)
            w_rows[ADALN_IN_DIM, i, :, slot, :] = bs
    return w_rows.reshape(ADALN_IN_DIM + 1, nb * MODALITY_NUM * MOD_CHUNKS * hid).contiguous()


# Swept 8-tile DST MinimalMatmul blockings on 11x10 Blackhole P150 (task-848)
MM_CFG_BF16_QKV = (12, 8, 8, 4, 2)
MM_CFG_BF16_OUT = (12, 8, 8, 4, 2)
MM_CFG_BF16_FC1 = (8, 12, 8, 4, 2)
MM_CFG_BF16_FC2 = (8, 8, 12, 4, 2)

MM_CFG_BFP8_QKV = (8, 8, 8, 1, 8)
MM_CFG_BFP8_OUT = (8, 14, 8, 2, 4)
MM_CFG_BFP8_FC1 = (8, 8, 8, 1, 8)
MM_CFG_BFP8_FC2 = (16, 8, 8, 2, 4)

# Swept Blackhole P150 SRAM-packed BFP8 LoFi blockings (exact Stage 6F precision & l1_small_size=65536 safe)
MM_CFG_LOFI_QKV = (16, 8, 8, 2, 4)
MM_CFG_LOFI_OUT = (8, 14, 8, 2, 4)
MM_CFG_LOFI_FC1 = (12, 16, 12, 4, 2)
MM_CFG_LOFI_FC2 = (16, 8, 8, 2, 4)

# 4-Card K4 Complete-Graph Mesh constants & swept TP=4 BFP8 blockings (11x10 grid, 440 cores total)
# Tile dimensions at TP=4: HID=168t, hd_c=56t, ffn_c=112t, 2*ffn_c=224t (FC1 measured 1,907.1 TFLOPS)
VALID_TP_SIZES = (2, 4)
K4_MAX_LINKS = 2
MM_CFG_TP4_BFP8_QKV = (12, 12, 8, 2, 4)
MM_CFG_TP4_BFP8_OUT = (12, 14, 8, 2, 4)
MM_CFG_TP4_BFP8_FC1 = (12, 12, 16, 2, 4)
MM_CFG_TP4_BFP8_FC2 = (12, 14, 8, 2, 4)
MM_CFG_TP4_LOFI_QKV = (12, 12, 8, 2, 4)
MM_CFG_TP4_LOFI_QKV_SMALL = (8, 8, 8, 2, 4)
MM_CFG_TP4_LOFI_QKV_LARGE = (16, 12, 8, 2, 4)
MM_CFG_TP4_LOFI_OUT = (16, 14, 8, 2, 4)
MM_CFG_TP4_LOFI_FC1 = (12, 12, 16, 2, 4)
MM_CFG_TP4_LOFI_FC1_SMALL = (16, 12, 12, 2, 4)
MM_CFG_TP4_LOFI_FC2 = (16, 14, 8, 2, 4)
TP4_SMALL_S_MAX = 8192
TP4_LARGE_QKV_IMG4K_MIN_S = 16000
TP4_LARGE_QKV_IMG4K_MAX_S = 20000
TP4_LARGE_QKV_B2_MIN_S = 50000
TP4_RANK_COUNT = 4
IMAGE_TRACE_MAX_S = 8192
IMAGE_PDD_K_PAD = 128
IMAGE_LOFI_SDPA_START = 2
IMAGE_LOFI_SDPA_END = 47
TRACE_SIG_DIGEST_BYTES = 16
SIGMA_KEY_DECIMALS = 6
STEP_TIME_DECIMALS = 4

LOFI_MM_BLK_START = 1
LOFI_MM_BLK_END = 48
LOFI_SDPA_BLK_START = 8
LOFI_SDPA_BLK_END = 41
LOFI_SDPA_SCALE_COMP = 1.0525
LOFI_SDPA_MIN_SEQ = 8192
SPARSE_SDPA_BLK_START = 2
SPARSE_SDPA_BLK_END = 47
SPARSE_SDPA_MID_START = 10
SPARSE_SDPA_MID_END = 41
SPARSE_SDPA_DEFAULT_K = 48
SPARSE_SDPA_MID_K = 36
SPARSE_SDPA_HI_K = 56
SPARSE_SDPA_MIN_K = 16
SPARSE_SDPA_MAX_K = 128
SPARSE_SDPA_MIN_SEQ = 8192
SPARSE_BLK_TOKS = 256
SPARSE_MAX_CHUNKS = 1024
SPARSE_DEFAULT_BOOKENDS = 2
SPARSE_LONG_SEQ_INNER_MIN_S = 36000
SPARSE_LONG_SEQ_INNER_K = 64
SPARSE_LONG_INNER_ADAPT_MIN_K = 44
H3_QKV_HS_HGRP = 7
TXT_SP_CACHE_MAX = 4
TXT_HASH_DIGEST_BYTES = 16
D2H_POOL_MIN_TP = 2
SPARSE_DENSE_EARLY_MIN_S = 56000
SPARSE_DENSE_EARLY_MIN_TARGET_VID = 50000
SPARSE_DENSE_EARLY_SIGMA = 0.80
SPARSE_DEFAULT_ROUTE_REUSE_STRIDE = 1
ROUTE_CACHE_MAX_SLOTS = 2
MAGCACHE_SIGMA_LO = 0.25
MAGCACHE_SIGMA_HI = 0.85
MAGCACHE_REL_IN_MAX = 0.22
MAGCACHE_ERR_BUDGET = 0.40
MAGCACHE_MAX_CONSEC_SKIPS = 1
MAGCACHE_MAX_TOTAL_SKIPS = 4
MAGCACHE_TAYLOR_DAMP = 0.5
MAGCACHE_MAX_SLOTS = 2
MAGCACHE_EPS = 1e-6
MAGCACHE_SIGMA_STEP_EPS = 1e-6
SPARSE_HD_SEQ_THRESH = 24000
SPARSE_FRAME_STRIDE_HD = (3, 4)
SPARSE_FRAME_STRIDE_SD = (1, 2)
RS_BFP8_NUM_LINKS = 8
BF16_WEIGHT_PROFILES = ("pristine_bf16", "pristine_bf16_hifi4")
PRISTINE_PROFILES = ("pristine", "pristine_hifi4", "pristine_bf16", "pristine_bf16_hifi4")
HIFI4_PROFILES = ("pristine_hifi4", "pristine_bf16_hifi4")
BH_FAST_PROFILES = (
    "pristine",
    "pristine_hifi4",
    "pristine_bf16",
    "pristine_bf16_hifi4",
    "bfp8_fast",
    "bfp8_turbo",
    "bfp8_sparse",
    "bfp8_sparse_hi",
)

MM_CFG_MOD_GATHER = (8, 1, 8, 2, 4)
MM_CFG_SMALL_FALLBACK = (4, 8, 8, 2, 4)
HIFI4_MM_MAX_M = int(getattr(_bhk, "HIFI4_MM_MAX_M", 4))
HIFI4_MM_MAX_K = int(getattr(_bhk, "HIFI4_MM_MAX_K", 8))
HIFI4_MM_MAX_N = int(getattr(_bhk, "HIFI4_MM_MAX_N", 8))
HIFI4_MM_MAX_SB = int(getattr(_bhk, "HIFI4_MM_MAX_SB", 2))
# Silicon-swept bit-exact (max_diff=0.000000 vs (4,8,8,2,2)) 4x P150 HiFi4+fp32_dest_acc_en blockings (-0.945 ms/blk)
MM_CFG_TP4_HIFI4_QKV = (8, 8, 8, 4, 1)
MM_CFG_TP4_HIFI4_OUT = (8, 6, 8, 2, 2)
MM_CFG_TP4_HIFI4_FC1 = (8, 8, 8, 1, 4)
MM_CFG_TP4_HIFI4_FC2 = (8, 8, 8, 1, 4)
SMALL_M_THRESHOLD = 1024

PROFILES = (
    "pristine",
    "pristine_hifi4",
    "pristine_bf16",
    "pristine_bf16_hifi4",
    "bfp8_fast",
    "bfp8_turbo",
    "bfp8_sparse",
    "bfp8_sparse_hi",
)
_DTYPE_MAP = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


def _cap_hifi4_mm_cfg(cfg):
    """Clamp minimal_matmul blocking to Blackhole FP32-dest L1 & DST volume (subblock_h*subblock_w <= 4) limits."""
    helper = getattr(_bhk, "cap_hifi4_mm_cfg", None)
    if callable(helper):
        return helper(cfg, ttnn.MinimalMatmulConfig)
    return ttnn.MinimalMatmulConfig(
        M_block_size=min(HIFI4_MM_MAX_M, cfg.M_block_size),
        K_block_size=min(HIFI4_MM_MAX_K, cfg.K_block_size),
        N_block_size=min(HIFI4_MM_MAX_N, cfg.N_block_size),
        subblock_h=min(HIFI4_MM_MAX_SB, cfg.subblock_h),
        subblock_w=min(HIFI4_MM_MAX_SB, cfg.subblock_w),
        compute_with_storage_grid_size=cfg.compute_with_storage_grid_size,
    )


def _kclass(kind: str) -> str:
    return "t" if kind == "text" else ("v" if kind in ("cond", "ref_img", "video") else "a")


def oncard_kinds(kinds, s_expect: int | None = None, *, audio_enabled: bool = True) -> list[tuple[int, int, str]]:
    parsed = [(int(a), int(b), str(k)) for a, b, k in kinds]
    if not parsed or parsed[0][0] != 0 or parsed[0][2] != "text":
        raise ValueError("oncard: layout must start with its text segment at row 0")
    for (_, b0, _), (a1, _, _) in zip(parsed, parsed[1:]):
        if a1 != b0:
            raise ValueError("oncard: layout segments are not contiguous")
    if sum(1 for _, _, k in parsed if k == "text") != 1:
        raise ValueError("oncard: expected exactly one text segment")
    if audio_enabled:
        if [k for _, _, k in parsed[-2:]] != ["audio", "video"]:
            raise ValueError("oncard: expected one text segment and audio, video as the last two")
    else:
        if parsed[-1][2] != "video" or any(_kclass(k) == "a" for _, _, k in parsed):
            raise ValueError("oncard: image-only layout must end with video and contain no audio segments")
    if s_expect is not None and parsed[-1][1] != int(s_expect):
        raise ValueError(f"oncard: layout covers {parsed[-1][1]} rows but S={s_expect}")
    return parsed


def _check_oncard_rows(
    kinds: list[tuple[int, int, str]],
    v: torch.Tensor,
    a: torch.Tensor | None,
    txt: torch.Tensor | None = None,
    *,
    audio_enabled: bool = True,
) -> None:
    nv = sum(e - s for s, e, k in kinds if _kclass(k) == "v")
    na = sum(e - s for s, e, k in kinds if _kclass(k) == "a")
    got_a = 0 if a is None else int(a.shape[0])
    if not audio_enabled and (na != 0 or got_a != 0):
        raise ValueError(f"oncard: audio_enabled=False forbids audio rows (layout={na}, got={got_a})")
    if (nv, na) != (int(v.shape[0]), got_a):
        raise ValueError(f"oncard: layout consumes {nv} video / {na} audio rows, got {v.shape[0]} / {got_a}")
    if txt is not None and int(txt.shape[0]) != kinds[0][1]:
        raise ValueError(f"oncard: layout has {kinds[0][1]} text rows, got {txt.shape[0]}")


def oncard_pack_into(
    kinds: list[tuple[int, int, str]],
    v: torch.Tensor,
    a: torch.Tensor | None,
    r_full: torch.Tensor,
    s_pad: int,
    *,
    audio_enabled: bool = True,
) -> torch.Tensor:
    """Pack video(+audio) patch_proj inputs directly into a reusable [1, 1, S_pad, K] fp32 buffer."""
    _check_oncard_rows(kinds, v, a, audio_enabled=audio_enabled)
    dv = int(v.shape[1])
    if audio_enabled:
        assert a is not None
        da = int(a.shape[1])
        k_pad = _align_up(dv + da + ONCARD_BIAS_COLS, TILE)
    else:
        da = 0
        k_pad = _align_up(dv + ONCARD_IMAGE_BIAS_COLS, TILE)
    if r_full.shape != (1, 1, s_pad, k_pad) or r_full.dtype != torch.float32:
        r_full = torch.zeros(1, 1, s_pad, k_pad, dtype=torch.float32)
    else:
        r_full.zero_()
    mat = r_full[0, 0]
    voff = aoff = 0
    for s_idx, e_idx, kind in kinds[1:]:
        n = e_idx - s_idx
        if _kclass(kind) == "v":
            mat[s_idx:e_idx, :dv] = v[voff : voff + n]
            mat[s_idx:e_idx, dv + da] = 1.0
            voff += n
        else:
            assert a is not None
            mat[s_idx:e_idx, dv : dv + da] = a[aoff : aoff + n]
            mat[s_idx:e_idx, dv + da + 1] = 1.0
            aoff += n
    return r_full


def resolve_pdd_head_interval(
    sigma: float,
    sample_sigmas: list[float] | tuple[float, ...] | torch.Tensor,
    grid: list[float] | tuple[float, ...],
) -> tuple[int, int]:
    """Exact mirror of ComfyUI FinalLayer PDD interval lookup (start, stop) on decreasing sigma grid."""
    n = len(grid) - 1
    if n <= 0:
        return 0, 1
    s_list = [float(x) for x in (sample_sigmas.tolist() if torch.is_tensor(sample_sigmas) else sample_sigmas)]
    sig = float(sigma)
    i = min(range(len(s_list)), key=lambda k: abs(s_list[k] - sig))
    sigma_next = s_list[min(i + 1, len(s_list) - 1)]
    start = min(range(n + 1), key=lambda k: abs(float(grid[k]) - sig))
    stop = min(range(n + 1), key=lambda k: abs(float(grid[k]) - sigma_next))
    start = min(start, n - 1)
    stop = max(stop, start + 1)
    return start, stop


def combine_pdd_head(
    rows: torch.Tensor,
    brows: torch.Tensor,
    grid: list[float] | tuple[float, ...],
    start: int,
    stop: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact mirror of ComfyUI _pdd_head: dt-weighted mean of PDD head offsets spanning [start, stop)."""
    dt = [float(grid[k]) - float(grid[k + 1]) for k in range(start, stop)]
    w = torch.tensor(dt, dtype=torch.float32) / sum(dt)
    first = max(start, 1)
    if first < stop:
        w_eff = rows[0] + torch.einsum("n,noi->oi", w[first - start :], rows[first:stop])
        b_eff = brows[0] + torch.einsum("n,no->o", w[first - start :], brows[first:stop])
    else:
        w_eff = rows[0]
        b_eff = brows[0]
    return w_eff, b_eff


def oncard_pack(kinds: list[tuple[int, int, str]], v: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """Pack video+audio patch_proj inputs into one [S-T, K] fp32 matrix for single-matmul on-card embedding."""
    _check_oncard_rows(kinds, v, a)
    t_rows, s_tot = kinds[0][1], kinds[-1][1]
    dv, da = int(v.shape[1]), int(a.shape[1])
    k_pad = _align_up(dv + da + ONCARD_BIAS_COLS, TILE)
    r_mat = torch.zeros(s_tot - t_rows, k_pad, dtype=torch.float32)
    voff = aoff = 0
    for s_idx, e_idx, kind in kinds[1:]:
        n = e_idx - s_idx
        if _kclass(kind) == "v":
            r_mat[s_idx - t_rows : e_idx - t_rows, :dv] = v[voff : voff + n]
            r_mat[s_idx - t_rows : e_idx - t_rows, dv + da] = 1.0
            voff += n
        else:
            r_mat[s_idx - t_rows : e_idx - t_rows, dv : dv + da] = a[aoff : aoff + n]
            r_mat[s_idx - t_rows : e_idx - t_rows, dv + da + 1] = 1.0
            aoff += n
    return r_mat


ENV_SDPA_LOFI_RANGE = "H6_SDPA_LOFI_RANGE"


SAFETENSORS_MAX_HEADER_BYTES = 100 * 1024 * 1024


class SafetensorsMmap:
    def __init__(self, path: str) -> None:
        self.path = path
        self.f = None
        self.mm = None
        try:
            self.f = open(path, "rb")
            file_size = os.fstat(self.f.fileno()).st_size
            hdr_raw = self.f.read(ST_HDR_BYTES)
            if len(hdr_raw) != ST_HDR_BYTES:
                raise ValueError(f"truncated safetensors header in {path}")
            n = struct.unpack("<Q", hdr_raw)[0]
            if n == 0 or n > SAFETENSORS_MAX_HEADER_BYTES or (ST_HDR_BYTES + n) > file_size:
                raise ValueError(f"invalid safetensors header size {n} (file_size={file_size}) in {path}")
            hdr_bytes = self.f.read(n)
            if len(hdr_bytes) != n:
                raise ValueError(f"truncated safetensors header payload in {path}")
            self.h = json.loads(hdr_bytes)
            self.d0 = ST_HDR_BYTES + n
            self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_COPY)
        except BaseException:
            self.close()
            raise

    def get(self, key: str) -> torch.Tensor:
        e = self.h[key]
        a, b = int(e["data_offsets"][0]), int(e["data_offsets"][1])
        dt = _DTYPE_MAP[e["dtype"]]
        shape = e["shape"]
        if not isinstance(shape, (list, tuple)) or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape):
            raise ValueError(f"Invalid safetensors shape {shape!r} for {key!r}")
        elem_size = torch.empty((), dtype=dt).element_size()
        expected_bytes = math.prod(shape) * elem_size
        if a < 0 or b < a or (self.d0 + b) > len(self.mm) or (b - a) != expected_bytes:
            raise ValueError(
                f"Invalid safetensors slice [{a}:{b}] (expected={expected_bytes}, d0={self.d0}, len={len(self.mm)}) for {key!r}"
            )
        if b == a:
            return torch.empty(shape, dtype=dt)
        numel = (b - a) // elem_size
        return torch.frombuffer(self.mm, dtype=dt, count=numel, offset=self.d0 + a).reshape(shape)

    def has(self, key: str) -> bool:
        return key in self.h

    def close(self) -> None:
        mm = getattr(self, "mm", None)
        fh = getattr(self, "f", None)
        try:
            if mm is not None:
                mm.close()
                self.mm = None
        finally:
            if fh is not None:
                self.f = None
                fh.close()


def _parse_lofi_sdpa_range() -> tuple[int, int]:
    raw = (os.environ.get(ENV_SDPA_LOFI_RANGE) or "").strip()
    if not raw:
        return LOFI_SDPA_BLK_START, LOFI_SDPA_BLK_END
    parts = [int(p.strip()) for p in raw.split(",")]
    if len(parts) != 2 or parts[0] > parts[1]:
        raise ValueError(f"{ENV_SDPA_LOFI_RANGE} must be 'start,end', got {raw!r}")
    return parts[0], parts[1]


def _parse_sparse_k() -> int | None:
    raw = (os.environ.get("H6_SPARSE_K") or "").strip()
    if not raw:
        return None
    val = int(raw)
    if val < SPARSE_SDPA_MIN_K or val > SPARSE_SDPA_MAX_K:
        raise ValueError(f"H6_SPARSE_K must be in [{SPARSE_SDPA_MIN_K}, {SPARSE_SDPA_MAX_K}], got {val}")
    return val


def _parse_sparse_bookends() -> int:
    raw = (os.environ.get("H6_SPARSE_BOOKENDS") or "").strip()
    if not raw:
        return SPARSE_DEFAULT_BOOKENDS
    val = int(raw)
    if val < 1 or val > 4:
        raise ValueError(f"H6_SPARSE_BOOKENDS must be in [1, 4], got {val}")
    return val


def _parse_sparse_bookend_k() -> int:
    """Opt-in high-K sparse SDPA on outer bookend blocks (H6_SPARSE_BOOKEND_K=96..112; 0 = dense bookends)."""
    raw = (os.environ.get("H6_SPARSE_BOOKEND_K") or "").strip()
    if not raw or raw == "0":
        return 0
    val = int(raw)
    if val < SPARSE_SDPA_MIN_K or val > SPARSE_SDPA_MAX_K:
        raise ValueError(
            f"H6_SPARSE_BOOKEND_K must be 0 or in [{SPARSE_SDPA_MIN_K}, {SPARSE_SDPA_MAX_K}], got {val}"
        )
    return val


def _resolve_sparse_bookend_k(explicit_k: int | None, seq_len: int, audio_enabled: bool) -> int:
    """Resolve outer bookend K: strictly opt-in via H6_SPARSE_BOOKEND_K (0 = 100% dense bookends by default)."""
    _ = (seq_len, audio_enabled)
    return int(explicit_k) if explicit_k is not None else 0


def magcache_should_skip(st: dict, sigma_v: float | None, v_in: torch.Tensor) -> bool:
    """Opt-in MagCache gate (middle steps [0.25, 0.85] only; resets on new clip or shape change)."""
    if sigma_v is None:
        return False
    prev_s = st.get("prev_sigma")
    prev_v = st.get("prev_v_in")
    if prev_s is None or prev_v is None:
        return False
    sv = float(sigma_v)
    if sv >= float(prev_s) - MAGCACHE_SIGMA_STEP_EPS or tuple(prev_v.shape) != tuple(v_in.shape):
        st.clear()
        return False
    if sv < MAGCACHE_SIGMA_LO or sv > MAGCACHE_SIGMA_HI:
        return False
    if int(st.get("consec_skips", 0)) >= MAGCACHE_MAX_CONSEC_SKIPS:
        return False
    if int(st.get("total_skips", 0)) >= MAGCACHE_MAX_TOTAL_SKIPS:
        return False
    denom = float(prev_v.float().norm()) + MAGCACHE_EPS
    rel_in = float((v_in.float() - prev_v.float()).norm()) / denom
    err_next = float(st.get("err_acc", 0.0)) + rel_in
    if rel_in > MAGCACHE_REL_IN_MAX or err_next > MAGCACHE_ERR_BUDGET:
        return False
    st["_pending_rel_in"] = rel_in
    return True


def magcache_record(
    st: dict,
    sigma_v: float,
    v_in: torch.Tensor,
    v_out: torch.Tensor,
    a_out: torch.Tensor,
) -> None:
    """Record a computed DiT step into per-branch MagCache state."""
    sv = float(sigma_v)
    prev_s = st.get("prev_sigma")
    if prev_s is not None and (sv >= float(prev_s) - MAGCACHE_SIGMA_STEP_EPS):
        st.clear()
    if st.get("prev_v_out") is not None and st.get("prev_sigma") is not None:
        st["prev2_sigma"] = st["prev_sigma"]
        st["prev2_v_out"] = st["prev_v_out"]
        st["prev2_a_out"] = st["prev_a_out"]
    st["prev_sigma"] = sv
    st["prev_v_in"] = v_in.detach().float().clone()
    st["prev_v_out"] = v_out.detach().float().clone()
    st["prev_a_out"] = a_out.detach().float().clone()
    st["consec_skips"] = 0
    st["err_acc"] = 0.0
    st.pop("_pending_rel_in", None)


def magcache_predict(st: dict, sigma_v: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Damped Taylor-1 velocity extrapolation from the last 1-2 computed DiT steps."""
    sv = float(sigma_v)
    v1 = st["prev_v_out"]
    a1 = st["prev_a_out"]
    s1 = float(st["prev_sigma"])
    v0 = st.get("prev2_v_out")
    a0 = st.get("prev2_a_out")
    s0 = st.get("prev2_sigma")
    if v0 is not None and a0 is not None and s0 is not None and abs(s1 - float(s0)) > MAGCACHE_SIGMA_STEP_EPS:
        ratio = max(-1.0, min(1.0, (sv - s1) / (s1 - float(s0)))) * MAGCACHE_TAYLOR_DAMP
        vp = (v1 + ratio * (v1 - v0)).contiguous()
        ap = (a1 + ratio * (a1 - a0)).contiguous()
    else:
        vp = v1.clone().contiguous()
        ap = a1.clone().contiguous()
    st["consec_skips"] = int(st.get("consec_skips", 0)) + 1
    st["total_skips"] = int(st.get("total_skips", 0)) + 1
    st["err_acc"] = float(st.get("err_acc", 0.0)) + float(st.get("_pending_rel_in", 0.0))
    st.pop("_pending_rel_in", None)
    return vp, ap


def _parse_route_reuse_stride() -> int:
    raw = (os.environ.get("H6_ROUTE_REUSE_STRIDE") or "").strip()
    if not raw:
        return SPARSE_DEFAULT_ROUTE_REUSE_STRIDE
    val = int(raw)
    if val < 1 or val > 4:
        raise ValueError(f"H6_ROUTE_REUSE_STRIDE must be in [1, 4], got {val}")
    return val


def _parse_sparse_dense_sigma() -> float:
    raw = (os.environ.get("H6_SPARSE_DENSE_SIGMA") or "").strip()
    if not raw:
        return SPARSE_DENSE_EARLY_SIGMA
    return float(raw)


def _parse_sparse_dense_min_s() -> int:
    raw = (os.environ.get("H6_SPARSE_DENSE_MIN_S") or "").strip()
    if not raw:
        return SPARSE_DENSE_EARLY_MIN_S
    val = int(raw)
    if val < 0:
        raise ValueError(f"H6_SPARSE_DENSE_MIN_S must be >= 0, got {val}")
    return val


LATE_REFINE_MODES = ("pristine", "bfp8_fast")
DEFAULT_LATE_REFINE_SIGMA = 0.0
DEFAULT_LATE_REFINE_MODE = "pristine"


def should_use_late_refine(
    profile: str,
    sigma_v: float | None,
    late_sigma: float = DEFAULT_LATE_REFINE_SIGMA,
) -> bool:
    """Return True when a sparse profile should elevate precision on late detail steps (sigma_v <= late_sigma)."""
    if profile not in ("bfp8_sparse", "bfp8_sparse_hi"):
        return False
    if sigma_v is None or float(late_sigma) <= 0.0:
        return False
    return float(sigma_v) <= float(late_sigma)


def should_use_dense_early(
    profile: str,
    s_logical: int,
    sigma_v: float | None,
    dense_sigma: float = SPARSE_DENSE_EARLY_SIGMA,
    dense_min_s: int = SPARSE_DENSE_EARLY_MIN_S,
    *,
    target_vid_tokens: int | None = None,
    dense_min_target_vid: int = SPARSE_DENSE_EARLY_MIN_TARGET_VID,
) -> bool:
    """Use 100% Dense HiFi2 SDPA on early high-sigma structure steps for long target videos (243f: target_vid >= 50k).

    Gates on target video tokens when layout is known (so 141f ref2va B1/B2 with long reference prefixes stay 100%
    sparse), falling back to total s_logical >= dense_min_s when segment layout is absent.
    """
    if profile not in ("bfp8_sparse", "bfp8_sparse_hi"):
        return False
    if sigma_v is None or float(dense_sigma) > 1.0:
        return False
    if int(dense_min_s) > 0:
        if target_vid_tokens is not None:
            if int(target_vid_tokens) < int(dense_min_target_vid):
                return False
        elif int(s_logical) < int(dense_min_s):
            return False
    return float(sigma_v) >= float(dense_sigma)


WARMUP_IMG_16REF_NUM_REFS = 16
WARMUP_IMG_16REF_TOKENS_PER_REF = 900
WARMUP_IMG_TARGET_TOKENS = 4096
WARMUP_VID_TARGET_TOKENS = 38016
WARMUP_VID_AUDIO_TOKENS = 189
WARMUP_ROPE_MAT_DIM = 2
WARMUP_SIGMA_VAL = 0.5
WARMUP_MOD_ROWS_PER_T = 3


def _align_up(n: int, m: int) -> int:
    return ((n + m - 1) // m) * m


def _mm_cfg(grid: ttnn.CoreCoord, tup: tuple[int, int, int, int, int]) -> ttnn.MinimalMatmulConfig:
    mb, kb, nb, sh, sw = tup
    return ttnn.MinimalMatmulConfig(
        M_block_size=mb,
        K_block_size=kb,
        N_block_size=nb,
        subblock_h=sh,
        subblock_w=sw,
        compute_with_storage_grid_size=grid,
    )


def _select_sdpa_chunks(s_logical: int, q_override: int | None, k_override: int | None) -> tuple[int, int]:
    max_tile_s = max(TILE, (s_logical // TILE) * TILE)
    qc = q_override if q_override is not None else min(SDPA_Q_CHUNK_MAX, max_tile_s)
    kc = k_override if k_override is not None else min(SDPA_K_CHUNK_MAX, max_tile_s)
    qc = max(TILE, min(qc, max_tile_s))
    kc = max(TILE, min(kc, max_tile_s))
    qc = (qc // TILE) * TILE
    kc = (kc // TILE) * TILE
    return qc, kc


class H3FastStack:
    """50-block resident TP=2 Blackhole 0.81.1 engine for MiniMax H3."""

    def __init__(
        self,
        ckpt: str,
        *,
        tp: int = 2,
        blocks: int = 50,
        profile: str = "pristine",
        rs_num_links: int = DEFAULT_RS_NUM_LINKS,
        l1_small_size: int = L1_SMALL_BYTES,
        trace_region_size: int = 0,
        sdpa_q_chunk: int | None = None,
        sdpa_k_chunk: int | None = None,
        oncard: str = "both",
        lora=None,
        mesh: ttnn.MeshDevice | None = None,
        fabric_pkt_bytes: int | None = None,
        allow_env_hifi4: bool = True,
        verbose: bool = False,
    ) -> None:
        if profile not in PROFILES:
            raise ValueError(f"profile must be one of {PROFILES}, got {profile!r}")
        if oncard not in ONCARD_MODES:
            raise ValueError(f"oncard must be one of {ONCARD_MODES}, got {oncard!r}")
        if tp not in VALID_TP_SIZES:
            raise ValueError(f"H3FastStack supports tp in {VALID_TP_SIZES}, got tp={tp}")

        self.ckpt = ckpt
        self.tp = tp
        self.nblocks = blocks
        self.profile = profile
        self.oc_level = oncard
        self.rs_num_links = min(rs_num_links, K4_MAX_LINKS) if tp == 4 else rs_num_links
        self.rs_bfp8_links = K4_MAX_LINKS if tp == 4 else RS_BFP8_NUM_LINKS
        self.sdpa_q_override = sdpa_q_chunk
        self.sdpa_k_override = sdpa_k_chunk
        self.lora = lora
        self.lora_applied = 0
        self.verbose = verbose

        # Wire/protocol compatibility attributes read by h6_server_fast / h6_nodes
        self.wire = "bf16"
        self.readback = "dev0"
        self.seq_par = "rows"
        self.layout_v2 = "fused_081"
        self.qkv_arm = "bfp8_b"
        self.fidelity = "HiFi2"
        self.fp32_acc = False

        self.w_dt = ttnn.bfloat16 if profile in BF16_WEIGHT_PROFILES else ttnn.bfloat8_b
        self.is_bfp8 = self.w_dt == ttnn.bfloat8_b
        self.hc = HEADS // tp
        self.hd_c = self.hc * HDIM
        self.ffn_c = FFN // tp

        self.fabric_pkt_bytes = resolve_fabric_pkt_bytes(profile, fabric_pkt_bytes)
        self._own_mesh = False
        self.mesh = None
        self.W = []
        self.oc_dev = {}
        self.tr_w = {}
        self._host_swap_w = {}
        self._ckpt_host_bundles = {}
        self._lora_host_bundles = OrderedDict()
        self._active_lora_id = ""
        self._active_lora_path = ""
        self._active_lora_scale = 1.0
        self._active_lora_key = None
        self.st = None
        self.bh_kernels = None
        self.tmat_tt = None
        self._mod_blk0_dev = None
        self._d2h_pool = None
        self._route_cache = {}
        self._route_caches = OrderedDict()
        self._ctx_cache = {}
        self._ag_bufs = {}
        self._rs_bufs = {}
        self._mod_dev_cache = {}
        try:
            self._init_runtime(
                ckpt=ckpt,
                tp=tp,
                l1_small_size=l1_small_size,
                trace_region_size=trace_region_size,
                mesh=mesh,
                fabric_pkt_bytes=fabric_pkt_bytes,
                allow_env_hifi4=allow_env_hifi4,
            )
        except BaseException:
            self.close()
            raise

    def _init_runtime(
        self,
        *,
        ckpt: str,
        tp: int,
        l1_small_size: int,
        trace_region_size: int,
        mesh: ttnn.MeshDevice | None,
        fabric_pkt_bytes: int | None,
        allow_env_hifi4: bool,
    ) -> None:
        self._own_mesh = mesh is None
        if mesh is None:
            rc = ttnn.FabricRouterConfig()
            rc.max_packet_payload_size_bytes = self.fabric_pkt_bytes
            fabric_cfg = ttnn.FabricConfig.FABRIC_1D_RING if tp == 4 else ttnn.FabricConfig.FABRIC_1D
            ttnn.set_fabric_config(fabric_cfg, router_config=rc)
            open_kw: dict = {"l1_small_size": l1_small_size}
            if trace_region_size > 0:
                open_kw["trace_region_size"] = int(trace_region_size)
            mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, tp), **open_kw)
        self.mesh = mesh
        self.grid = mesh.compute_with_storage_grid_size()

        self.ck_hifi2 = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        )
        self.ck_hifi4 = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.ck_lofi = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.LoFi,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        )

        # Pre-built matmul configs
        if self.is_bfp8:
            if self.tp == 4:
                self.cfg_qkv = _mm_cfg(self.grid, MM_CFG_TP4_BFP8_QKV)
                self.cfg_out = _mm_cfg(self.grid, MM_CFG_TP4_BFP8_OUT)
                self.cfg_fc1 = _mm_cfg(self.grid, MM_CFG_TP4_BFP8_FC1)
                self.cfg_fc2 = _mm_cfg(self.grid, MM_CFG_TP4_BFP8_FC2)
                self.cfg_qkv_lofi = _mm_cfg(self.grid, MM_CFG_TP4_LOFI_QKV)
                self.cfg_qkv_lofi_small = _mm_cfg(self.grid, MM_CFG_TP4_LOFI_QKV_SMALL)
                self.cfg_qkv_lofi_large = _mm_cfg(self.grid, MM_CFG_TP4_LOFI_QKV_LARGE)
                self.cfg_out_lofi = _mm_cfg(self.grid, MM_CFG_TP4_LOFI_OUT)
                self.cfg_fc1_lofi = _mm_cfg(self.grid, MM_CFG_TP4_LOFI_FC1)
                self.cfg_fc1_lofi_small = _mm_cfg(self.grid, MM_CFG_TP4_LOFI_FC1_SMALL)
                self.cfg_fc2_lofi = _mm_cfg(self.grid, MM_CFG_TP4_LOFI_FC2)
            else:
                self.cfg_qkv = _mm_cfg(self.grid, MM_CFG_BFP8_QKV)
                self.cfg_out = _mm_cfg(self.grid, MM_CFG_BFP8_OUT)
                self.cfg_fc1 = _mm_cfg(self.grid, MM_CFG_BFP8_FC1)
                self.cfg_fc2 = _mm_cfg(self.grid, MM_CFG_BFP8_FC2)
                self.cfg_qkv_lofi = _mm_cfg(self.grid, MM_CFG_LOFI_QKV)
                self.cfg_qkv_lofi_small = self.cfg_qkv_lofi
                self.cfg_qkv_lofi_large = self.cfg_qkv_lofi
                self.cfg_out_lofi = _mm_cfg(self.grid, MM_CFG_LOFI_OUT)
                self.cfg_fc1_lofi = _mm_cfg(self.grid, MM_CFG_LOFI_FC1)
                self.cfg_fc1_lofi_small = self.cfg_fc1_lofi
                self.cfg_fc2_lofi = _mm_cfg(self.grid, MM_CFG_LOFI_FC2)
            self.bh_kernels: H3BlackholeKernels | None = H3BlackholeKernels(self.mesh, dim=HID, eps=EPS)
        else:
            self.cfg_qkv = _mm_cfg(self.grid, MM_CFG_BF16_QKV)
            self.cfg_out = _mm_cfg(self.grid, MM_CFG_BF16_OUT)
            self.cfg_fc1 = _mm_cfg(self.grid, MM_CFG_BF16_FC1)
            self.cfg_fc2 = _mm_cfg(self.grid, MM_CFG_BF16_FC2)
            self.cfg_qkv_lofi = self.cfg_qkv
            self.cfg_qkv_lofi_small = self.cfg_qkv
            self.cfg_qkv_lofi_large = self.cfg_qkv
            self.cfg_out_lofi = self.cfg_out
            self.cfg_fc1_lofi = self.cfg_fc1
            self.cfg_fc1_lofi_small = self.cfg_fc1
            self.cfg_fc2_lofi = self.cfg_fc2
            self.bh_kernels = H3BlackholeKernels(self.mesh, dim=HID, eps=EPS)
        if self.tp == TP4_RANK_COUNT:
            self.cfg_qkv_hifi4 = _mm_cfg(self.grid, MM_CFG_TP4_HIFI4_QKV)
            self.cfg_out_hifi4 = _mm_cfg(self.grid, MM_CFG_TP4_HIFI4_OUT)
            self.cfg_fc1_hifi4 = _mm_cfg(self.grid, MM_CFG_TP4_HIFI4_FC1)
            self.cfg_fc2_hifi4 = _mm_cfg(self.grid, MM_CFG_TP4_HIFI4_FC2)
        else:
            self.cfg_qkv_hifi4 = _cap_hifi4_mm_cfg(self.cfg_qkv)
            self.cfg_out_hifi4 = _cap_hifi4_mm_cfg(self.cfg_out)
            self.cfg_fc1_hifi4 = _cap_hifi4_mm_cfg(self.cfg_fc1)
            self.cfg_fc2_hifi4 = _cap_hifi4_mm_cfg(self.cfg_fc2)
        self.lofi_sdpa_start, self.lofi_sdpa_end = _parse_lofi_sdpa_range()
        self.sparse_k_override = _parse_sparse_k()
        self.sparse_bookends = _parse_sparse_bookends()
        _bk_raw = (os.environ.get("H6_SPARSE_BOOKEND_K") or "").strip()
        self.sparse_bookend_k = _parse_sparse_bookend_k()
        self.sparse_bookend_k_explicit: int | None = self.sparse_bookend_k if _bk_raw else None
        self.magcache_enabled = os.environ.get("H6_MAGCACHE", "0").strip() == "1"
        self.last_step_magcache_skip = False
        self._magcache_slots: OrderedDict[tuple, dict] = OrderedDict()
        _inner_k_env = (os.environ.get("H6_SPARSE_LONG_INNER_K") or "").strip()
        self.sparse_long_inner_k = int(_inner_k_env) if _inner_k_env else SPARSE_LONG_SEQ_INNER_K
        _inner_min_env = (os.environ.get("H6_SPARSE_LONG_INNER_MIN_S") or "").strip()
        self.sparse_long_inner_min_s = int(_inner_min_env) if _inner_min_env else SPARSE_LONG_SEQ_INNER_MIN_S
        self.route_reuse_stride = _parse_route_reuse_stride()
        self.sparse_dense_sigma = _parse_sparse_dense_sigma()
        self.sparse_dense_min_s = _parse_sparse_dense_min_s()
        self.last_step_dense_early = False
        self.adaptive_k_enabled = os.environ.get("H6_ADAPTIVE_K", "1").strip() != "0"
        self.use_fused_qkv_nrs = os.environ.get("H6_FUSED_QKV_NRS", "1").strip() != "0"
        self.use_halfsplit_rope = bool(
            self.use_fused_qkv_nrs
            and self.bh_kernels is not None
            and halfsplit_head_perm is not None
            and to_halfsplit_rope is not None
            and os.environ.get("H6_HALFSPLIT_ROPE", "1").strip() != "0"
        )
        self.qkv_hgrp = H3_QKV_HS_HGRP if (self.hc % H3_QKV_HS_HGRP) == 0 else 1
        self.use_sparse_sq512 = os.environ.get("H6_SPARSE_SQ512", "1").strip() != "0"
        self.use_hbw_ag = (self.tp == 4) and (os.environ.get("H6_HBW_AG", "1").strip() != "0")
        self.use_fast_rs = (
            self.tp == 4
            and os.environ.get("H6_FAST_RS", "1").strip() != "0"
            and hasattr(ttnn.experimental, "reduce_scatter_minimal_async")
            and hasattr(ttnn.experimental, "reduce_scatter_minimal_async_create_intermediate_buffer")
        )
        self._ag_bufs: dict[tuple, ttnn.Tensor] = {}
        self._rs_bufs: dict[tuple, list[tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]]] = {}
        self._mod_dev_cache: dict[tuple, ttnn.Tensor] = {}
        self._mod_blk0_dev: ttnn.Tensor | None = None
        self._mod_host_buf: torch.Tensor | None = None
        self._adaln_w_all: torch.Tensor | None = None
        self._adaln_b_all: torch.Tensor | None = None
        self._adaln_wb_fold_t: torch.Tensor | None = None
        self._mod_buf_prev_avail: int = 0
        self._norm1_stack: torch.Tensor | None = None
        self._norm2_stack: torch.Tensor | None = None
        self._rs_sems: list[list] = []
        self._rs_bar_sems: list = []
        self.bookend_zeros_at: ttnn.Tensor | None = None
        if self.use_fast_rs:
            all_cores = ttnn.CoreRangeSet(
                {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(int(self.grid.x) - 1, int(self.grid.y) - 1))}
            )
            self._rs_sems = [
                [ttnn.create_global_semaphore(self.mesh, all_cores, 0) for _ in range(RS_CONTIG_SEM_COUNT)]
                for _ in range(RS_PINGPONG_DEPTH)
            ]
            self._rs_bar_sems = [
                ttnn.create_global_semaphore(self.mesh, all_cores, 0) for _ in range(RS_PINGPONG_DEPTH)
            ]
            ttnn.synchronize_device(self.mesh)
        _dl_env = (os.environ.get("H6_ADAPTIVE_DELTA_LOGIT") or "").strip()
        self.adaptive_delta_logit_override: float | None = float(_dl_env) if _dl_env else None
        self.adaptive_delta_logit = float(_dl_env) if _dl_env else float(SPARSE_ADAPTIVE_DELTA_LOGIT)
        _ak_min_env = os.environ.get("H6_ADAPTIVE_K_MIN", "").strip()
        self.adaptive_k_min_override: int | None = int(_ak_min_env) if _ak_min_env else None
        self._route_cache: dict[int, ttnn.Tensor] = {}
        self._route_caches: OrderedDict[tuple, dict] = OrderedDict()
        self._route_cache_key: tuple | None = None
        self._route_step_idx = 0
        self._out_lofi_loaded = False
        self.cfg_small = _mm_cfg(self.grid, MM_CFG_SMALL_FALLBACK)
        self.cfg_small_hifi4 = _cap_hifi4_mm_cfg(self.cfg_small)
        self.cfg_mod = _mm_cfg(self.grid, MM_CFG_MOD_GATHER)

        # Interleaved 32x32 rotary transformation matrix for dit_fused_distributed_rmsnorm
        self.tmat_tt = self._rep(get_rot_transformation_mat(), ttnn.bfloat16)

        # Geometry context state (2-entry LRU cache per (S, n_rows, mod_segments) for zero-cost CFG pos/neg switching)
        self._ctx_cache: dict[tuple, dict] = {}
        self._sig = None
        self.S = 0
        self.S_tile = 0
        self.S_pad = 0
        self.S_half = 0
        self.n_rows = 0
        self.npad = 0
        self.sparse_plan: dict | None = None
        self._last_mod_segments: list[tuple[int, int, int]] = []
        self.sparse_f_lo, self.sparse_f_hi = SPARSE_FRAME_STRIDE_HD
        self.use_tilerow = False
        self.n_tilerows = 0
        self.eff_rows = 0
        self.n_mixed = 0
        self.exp_onehot_sp: ttnn.Tensor | None = None
        self.tmap_tt: ttnn.Tensor | None = None
        self.mix_rows_tt: ttnn.Tensor | None = None
        self.rle_pair: tuple[list, list] | None = None
        self.sel_sp: ttnn.Tensor | None = None
        self.cos_tt: ttnn.Tensor | None = None
        self.sin_tt: ttnn.Tensor | None = None
        self.cos_pad_tt: ttnn.Tensor | None = None
        self.sin_pad_tt: ttnn.Tensor | None = None
        self.pc_sdpa: ttnn.SDPAProgramConfig | None = None
        self.sdpa_chunks = (SDPA_Q_CHUNK_MAX, SDPA_K_CHUNK_MAX)
        self._mod_rm_dev_cache: dict[tuple, ttnn.Tensor] = {}
        self._txt_sp_cache: OrderedDict[tuple, ttnn.Tensor] = OrderedDict()
        self._step_traces: dict[tuple, tuple] = {}
        self._step_trace_warmed: set[tuple] = set()
        self.use_image_step_trace = os.environ.get("H6_IMAGE_STEP_TRACE", "0").strip() == "1"
        self._d2h_pool: concurrent.futures.ThreadPoolExecutor | None = (
            concurrent.futures.ThreadPoolExecutor(max_workers=self.tp, thread_name_prefix="h6-d2h")
            if self.tp >= D2H_POOL_MIN_TP
            else None
        )
        self.sparse_inner_adapt = os.environ.get("H6_SPARSE_INNER_ADAPTIVE_BK", "0").strip() != "0"

        # Resident block weights + host-side AdaLN & static norm vectors (for folding into dynamic norm tables)
        self.W: list[dict[str, ttnn.Tensor]] = []
        self._host_swap_w: list[dict[str, ttnn.Tensor]] = []
        self._ckpt_host_bundles: dict[str, dict] = {}
        self._blocks_on_device = True
        self.adaln: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.norm1_host: list[torch.Tensor] = []
        self.norm2_host: list[torch.Tensor] = []
        self.st = SafetensorsMmap(ckpt)
        self.audio_enabled = self.st.has("audio_patch_proj.weight") and self.st.has("final_layer.audio_out.weight")
        self.pdd_sigmas: list[float] | None = None
        meta_raw = self.st.h.get("__metadata__")
        if isinstance(meta_raw, dict) and "config" in meta_raw:
            try:
                tf_cfg = json.loads(meta_raw["config"]).get("transformer", {})
                if "pdd_sigmas" in tf_cfg:
                    self.pdd_sigmas = [float(s) for s in tf_cfg["pdd_sigmas"]]
            except (ValueError, TypeError) as exc:
                print(f"[h3-fast] WARN: ignored malformed pdd_sigmas metadata ({exc})", flush=True)
        if self.st.has("final_layer.video_out.weight"):
            vo_dim = int(self.st.h["final_layer.video_out.weight"]["shape"][0])
            self.pdd_steps = max(1, vo_dim // VIDEO_PATCH_DIM)
        else:
            self.pdd_steps = 1
        self.adaln_t_table: torch.Tensor | None = (
            self.st.get("adaln_t_table").float().clone() if self.st.has("adaln_t_table") else None
        )
        self.rope_inv_freq: torch.Tensor | None = (
            self.st.get("rope.inv_freq").float().clone() if self.st.has("rope.inv_freq") else None
        )
        self.image_dense_max_s = int(os.environ.get("H6_IMAGE_DENSE_MAX_S", str(IMAGE_DENSE_SDPA_MAX_S)))
        self.late_refine_sigma = float(os.environ.get("H6_LATE_REFINE_SIGMA", str(DEFAULT_LATE_REFINE_SIGMA)))
        if not (0.0 <= self.late_refine_sigma <= 1.0):
            raise ValueError(f"H6_LATE_REFINE_SIGMA must be in [0.0, 1.0], got {self.late_refine_sigma!r}")
        self.late_refine_mode = (
            os.environ.get("H6_LATE_REFINE_MODE", DEFAULT_LATE_REFINE_MODE).strip() or DEFAULT_LATE_REFINE_MODE
        )
        if self.late_refine_mode not in LATE_REFINE_MODES:
            raise ValueError(f"Unsupported H6_LATE_REFINE_MODE={self.late_refine_mode!r}; expected {LATE_REFINE_MODES}")
        self.last_step_late_refine = False
        self.pristine_bf16_qkv = (not self.is_bfp8) and (os.environ.get("H6_PRISTINE_BF16_QKV", "0").strip() == "1")
        self.pristine_hifi4 = bool(allow_env_hifi4 and os.environ.get("H6_PRISTINE_HIFI4", "0").strip() == "1")
        self.image_lofi_mid_sdpa = (not self.audio_enabled) and (
            os.environ.get("H6_IMAGE_LOFI_MID_SDPA", "0").strip() != "0"
        )
        if self.image_lofi_mid_sdpa and not (os.environ.get(ENV_SDPA_LOFI_RANGE) or "").strip():
            self.lofi_sdpa_start, self.lofi_sdpa_end = IMAGE_LOFI_SDPA_START, IMAGE_LOFI_SDPA_END
        self.oc_kinds: list[tuple[int, int, str]] | None = None
        self.oc_ref_meta: list[dict] | None = None
        self.oc_vseg: tuple[int, int, int] | None = None
        self.oc_aseg: tuple[int, int, int] | None = None
        self.oc_w: dict[str, torch.Tensor] = {}
        self.oc_dev: dict[str, object] = {}
        self.tr_w: dict[str, object] = {}
        want_tr = (
            os.environ.get("H6_CARD_TOKEN_REFINER", "1").strip() != "0"
            and "condition_proj.weight" in self.st.h
            and "token_refiner.final_norm.weight" in self.st.h
        )
        if not self._try_load_from_weight_cache(want_tr=want_tr):
            self._load_blocks()
            if self.oc_level != "off":
                self._load_oncard_weights()
            if want_tr:
                self._load_token_refiner()
            self._save_to_weight_cache(want_tr=want_tr)

    def _load_oncard_weights(self) -> None:
        """Load FP32 patch_proj + final_layer (incl. 6-head PDD) weights onto cards."""
        f32 = ttnn.float32
        g = lambda k: self.st.get(k).float().clone()
        w: dict[str, torch.Tensor] = {
            "norm_w": g("final_layer.norm.weight"),
            "ad_w": g("final_layer.adaln_proj.linear.weight"),
            "ad_b": g("final_layer.adaln_proj.linear.bias"),
            "vw": g("final_layer.video_out.weight"),
            "vb": g("final_layer.video_out.bias"),
            "pv_w": g("video_patch_proj.weight"),
            "pv_b": g("video_patch_proj.bias"),
        }
        dv = int(w["pv_w"].shape[1])
        if self.audio_enabled:
            w["aw"] = g("final_layer.audio_out.weight")
            w["ab"] = g("final_layer.audio_out.bias")
            w["pa_w"] = g("audio_patch_proj.weight")
            w["pa_b"] = g("audio_patch_proj.bias")
            da = int(w["pa_w"].shape[1])
            k_pad = _align_up(dv + da + ONCARD_BIAS_COLS, TILE)
            wcat = torch.zeros(k_pad, HID, dtype=torch.float32)
            wcat[:dv] = w["pv_w"].t()
            wcat[dv : dv + da] = w["pa_w"].t()
            wcat[dv + da] = w["pv_b"]
            wcat[dv + da + 1] = w["pa_b"]
        else:
            k_pad = _align_up(dv + ONCARD_IMAGE_BIAS_COLS, TILE)
            wcat = torch.zeros(k_pad, HID, dtype=torch.float32)
            wcat[:dv] = w["pv_w"].t()
            wcat[dv] = w["pv_b"]
        self.oc_w = w
        self.oc_dev = {
            "nw": self._rep(w["norm_w"].reshape(1, 1, 1, HID), f32),
            "wcat": self._rep(wcat.reshape(1, 1, k_pad, HID), f32),
        }
        if self.pdd_steps > 1:
            rows = w["vw"].reshape(self.pdd_steps, VIDEO_PATCH_DIM, HID)
            brows = w["vb"].reshape(self.pdd_steps, VIDEO_PATCH_DIM)
            w["vw_rows"] = rows
            w["vb_rows"] = brows
            vw_pdd: list[ttnn.Tensor] = []
            vb_pdd: list[ttnn.Tensor] = []
            for k in range(self.pdd_steps):
                wk = rows[0] if k == 0 else (rows[0] + rows[k])
                bk = brows[0] if k == 0 else (brows[0] + brows[k])
                vw_pdd.append(self._rep(wk.t().contiguous().reshape(1, 1, HID, VIDEO_PATCH_DIM), f32))
                vb_pdd.append(self._rep(bk.reshape(1, 1, 1, VIDEO_PATCH_DIM), f32))
            self.oc_dev["vw_pdd"] = vw_pdd
            self.oc_dev["vb_pdd"] = vb_pdd
            self.oc_dev["vw"] = vw_pdd[0]
            self.oc_dev["vb"] = vb_pdd[0]
        else:
            self.oc_dev["vw"] = self._rep(w["vw"].t().contiguous().reshape(1, 1, HID, -1), f32)
            self.oc_dev["vb"] = self._rep(w["vb"].reshape(1, 1, 1, -1), f32)
        if self.audio_enabled:
            self.oc_dev["aw"] = self._rep(w["aw"].t().contiguous().reshape(1, 1, HID, -1), f32)
            self.oc_dev["ab"] = self._rep(w["ab"].reshape(1, 1, 1, -1), f32)

    def release_traces(self) -> None:
        """Atomically release captured 50-block DiT step traces + persistent IO buffers (0 allocator.cpp:142)."""
        traces = getattr(self, "_step_traces", None)
        if not traces:
            return
        ttnn.synchronize_device(self.mesh)
        for rec in list(traces.values()):
            tid = rec["tid"] if isinstance(rec, dict) else rec[0]
            owned = rec["owned"] if isinstance(rec, dict) else rec[1:]
            try:
                ttnn.release_trace(self.mesh, tid)
            except Exception:
                pass
            for t in owned:
                if t is None:
                    continue
                try:
                    ttnn.deallocate(t)
                except Exception:
                    pass
        traces.clear()

    def offload_blocks_to_host(self) -> float:
        """Mode B (--dit-ram-swap): copy pre-tilized BFP8 block weights to host RAM and free device DRAM."""
        if not self._blocks_on_device:
            return 0.0
        self.release_traces()
        t0 = time.perf_counter()
        ttnn.synchronize_device(self.mesh)
        if not self._host_swap_w:
            self._host_swap_w = [
                {k: w[k].cpu() for k in SWAP_BLOCK_WEIGHT_KEYS if k in w}
                for w in self.W
            ]
        for w in self.W:
            for k in SWAP_BLOCK_WEIGHT_KEYS:
                t = w.pop(k, None)
                if t is not None:
                    ttnn.deallocate(t)
        self._blocks_on_device = False
        return time.perf_counter() - t0

    def load_blocks_from_host(self, target_slots: list[dict[str, ttnn.Tensor]] | None = None) -> float:
        """Mode B (--dit-ram-swap): DMA pre-tilized BFP8 block weights back to cards (0 fragmentation with target_slots)."""
        if self._blocks_on_device:
            return 0.0
        if not self._host_swap_w:
            raise RuntimeError("offload_blocks_to_host must be called before load_blocks_from_host")
        t0 = time.perf_counter()
        newly_allocated: list[tuple[int, str, ttnn.Tensor]] = []
        try:
            for i, hw in enumerate(self._host_swap_w):
                dst_slot = target_slots[i] if target_slots is not None else None
                for k, ht in hw.items():
                    if dst_slot is not None and k in dst_slot:
                        ttnn.copy_host_to_device_tensor(ht, dst_slot[k])
                        self.W[i][k] = dst_slot[k]
                    else:
                        dev_t = ht.to(self.mesh)
                        self.W[i][k] = dev_t
                        newly_allocated.append((i, k, dev_t))
            ttnn.synchronize_device(self.mesh)
            self._blocks_on_device = True
            return time.perf_counter() - t0
        except BaseException:
            for i, k, dev_t in reversed(newly_allocated):
                if self.W[i].get(k) is dev_t:
                    self.W[i].pop(k, None)
                try:
                    if not hasattr(dev_t, "is_allocated") or dev_t.is_allocated():
                        ttnn.deallocate(dev_t)
                except Exception:
                    pass
            raise

    def _load_host_side_weights_from_st(self, st: SafetensorsMmap) -> dict:
        """Read tiny host-side FP32 AdaLN, static norms, and patch/final weights from safetensors mmap (~0.04s)."""
        adaln: list[tuple[torch.Tensor, torch.Tensor]] = []
        norm1_host: list[torch.Tensor] = []
        norm2_host: list[torch.Tensor] = []
        for i in range(self.nblocks):
            p = f"blocks.{i}."
            norm1_host.append(st.get(p + "norm1.weight").float().clone())
            norm2_host.append(st.get(p + "norm2.weight").float().clone())
            adaln.append((st.get(p + "adaln_proj.linear.weight").float().clone(), st.get(p + "adaln_proj.linear.bias").float().clone()))
        adaln_w_all = torch.cat([w for w, _ in adaln], dim=0).contiguous() if adaln else None
        adaln_b_all = torch.cat([b for _, b in adaln], dim=0).contiguous() if adaln else None
        norm1_stack = torch.stack(norm1_host, dim=0).unsqueeze(1).contiguous() if norm1_host else None
        norm2_stack = torch.stack(norm2_host, dim=0).unsqueeze(1).contiguous() if norm2_host else None
        adaln_wb_fold_t = (
            build_adaln_prefolded_cpu_weight(adaln, norm1_host, norm2_host, hid=HID)
            if (adaln and len(adaln) == self.nblocks and int(adaln[0][0].shape[-1]) == ADALN_IN_DIM)
            else None
        )
        oc_w: dict[str, torch.Tensor] = {}
        if self.oc_level != "off":
            g = lambda k: st.get(k).float().clone()
            oc_w = {
                "norm_w": g("final_layer.norm.weight"),
                "ad_w": g("final_layer.adaln_proj.linear.weight"),
                "ad_b": g("final_layer.adaln_proj.linear.bias"),
                "vw": g("final_layer.video_out.weight"),
                "vb": g("final_layer.video_out.bias"),
                "pv_w": g("video_patch_proj.weight"),
                "pv_b": g("video_patch_proj.bias"),
            }
            if self.audio_enabled:
                oc_w["aw"] = g("final_layer.audio_out.weight")
                oc_w["ab"] = g("final_layer.audio_out.bias")
                oc_w["pa_w"] = g("audio_patch_proj.weight")
                oc_w["pa_b"] = g("audio_patch_proj.bias")
            if self.pdd_steps > 1:
                oc_w["vw_rows"] = oc_w["vw"].reshape(self.pdd_steps, VIDEO_PATCH_DIM, HID)
                oc_w["vb_rows"] = oc_w["vb"].reshape(self.pdd_steps, VIDEO_PATCH_DIM)
        return {
            "adaln": adaln,
            "norm1_host": norm1_host,
            "norm2_host": norm2_host,
            "_adaln_w_all": adaln_w_all,
            "_adaln_b_all": adaln_b_all,
            "_norm1_stack": norm1_stack,
            "_norm2_stack": norm2_stack,
            "_adaln_wb_fold_t": adaln_wb_fold_t,
            "oc_w": oc_w,
            "adaln_t_table": st.get("adaln_t_table").float().clone() if st.has("adaln_t_table") else None,
            "rope_inv_freq": st.get("rope.inv_freq").float().clone() if st.has("rope.inv_freq") else None,
        }

    def _apply_host_side_weights(self, hdata: dict) -> None:
        self.adaln = hdata["adaln"]
        self.norm1_host = hdata["norm1_host"]
        self.norm2_host = hdata["norm2_host"]
        self._adaln_w_all = hdata["_adaln_w_all"]
        self._adaln_b_all = hdata["_adaln_b_all"]
        self._norm1_stack = hdata["_norm1_stack"]
        self._norm2_stack = hdata["_norm2_stack"]
        self._adaln_wb_fold_t = hdata["_adaln_wb_fold_t"]
        self.oc_w = hdata["oc_w"]
        self.adaln_t_table = hdata["adaln_t_table"]
        self.rope_inv_freq = hdata["rope_inv_freq"]

    def _dit_weight_cache_spec(self, *, want_tr: bool, ckpt_path: str | None = None) -> tuple[dict, list[str]]:
        include_lofi = bool(self.is_bfp8 and (self.profile == "bfp8_turbo" or getattr(self, "image_lofi_mid_sdpa", False) or getattr(self, "_out_lofi_loaded", False)))
        sig = {
            "tp": int(self.tp),
            "nblocks": int(self.nblocks),
            "w_dt": str(self.w_dt),
            "halfsplit_rope": bool(getattr(self, "use_halfsplit_rope", False)),
            "oc_level": str(self.oc_level),
            "audio_enabled": bool(self.audio_enabled),
            "pdd_steps": int(self.pdd_steps),
            "want_tr": bool(want_tr),
            "include_lofi": include_lofi,
            "lofi_range": [int(self.lofi_sdpa_start), int(self.lofi_sdpa_end)] if include_lofi else [],
            "ttnn_ver": str(getattr(ttnn, "__version__", "unknown")),
        }
        files: list[str] = []
        for i in range(self.nblocks):
            for k in ("n1", "n2", "qn", "kn", "qn32", "kn32", "qkv", "out", "fc1", "fc2"):
                files.append(f"b{i}_{k}.tensorbin")
            if include_lofi and self.lofi_sdpa_start <= i <= self.lofi_sdpa_end:
                files.append(f"b{i}_out_lofi.tensorbin")
        if self.oc_level != "off":
            files.extend(["oc_nw.tensorbin", "oc_wcat.tensorbin"])
            if self.pdd_steps > 1:
                for k in range(self.pdd_steps):
                    files.extend([f"oc_vw_pdd_{k}.tensorbin", f"oc_vb_pdd_{k}.tensorbin"])
            else:
                files.extend(["oc_vw.tensorbin", "oc_vb.tensorbin"])
            if self.audio_enabled:
                files.extend(["oc_aw.tensorbin", "oc_ab.tensorbin"])
        if want_tr:
            files.extend(["tr_cond_w.tensorbin", "tr_cond_b.tensorbin", "tr_final_n.tensorbin"])
            for bi in range(TOKEN_REFINER_NUM_LAYERS):
                for k in ("n1", "n2", "qn", "kn", "qkv", "out", "fc1", "fc2"):
                    files.append(f"tr_b{bi}_{k}.tensorbin")
        return sig, files

    def _try_load_from_weight_cache(self, *, want_tr: bool) -> bool:
        if self.lora is not None or not hasattr(ttnn, "load_tensor"):
            return False
        try:
            import h3_weight_cache as wc
        except Exception:
            return False
        if not wc.weight_cache_enabled():
            return False
        t0 = time.perf_counter()
        sig, files = self._dit_weight_cache_spec(want_tr=want_tr)
        try:
            cdir = wc.resolve_cache_dir(wc.get_weight_cache_root(), self.ckpt, component="dit", sig=sig)
        except Exception:
            return False
        if not wc.validate_cache_dir(cdir, self.ckpt, expected_files=files, sig=sig):
            return False
        include_lofi = bool(sig["include_lofi"])
        load_order: list[str] = []
        for i in range(self.nblocks):
            for k in ("n1", "n2", "qn", "kn", "qn32", "kn32", "qkv", "out", "fc1", "fc2"):
                load_order.append(f"b{i}_{k}.tensorbin")
            if include_lofi and self.lofi_sdpa_start <= i <= self.lofi_sdpa_end:
                load_order.append(f"b{i}_out_lofi.tensorbin")
        if self.oc_level != "off":
            load_order.extend(["oc_nw.tensorbin", "oc_wcat.tensorbin"])
            if self.pdd_steps > 1:
                load_order.extend(f"oc_vw_pdd_{k}.tensorbin" for k in range(self.pdd_steps))
                load_order.extend(f"oc_vb_pdd_{k}.tensorbin" for k in range(self.pdd_steps))
            else:
                load_order.extend(["oc_vw.tensorbin", "oc_vb.tensorbin"])
            if self.audio_enabled:
                load_order.extend(["oc_aw.tensorbin", "oc_ab.tensorbin"])
        if want_tr:
            for bi in range(TOKEN_REFINER_NUM_LAYERS):
                for k in ("n1", "n2", "qn", "kn", "qkv", "out", "fc1", "fc2"):
                    load_order.append(f"tr_b{bi}_{k}.tensorbin")
            load_order.extend(["tr_cond_w.tensorbin", "tr_cond_b.tensorbin", "tr_final_n.tensorbin"])

        loaded: list = []
        ld_idx = [0]

        def _ld(fname: str):
            wc.fadvise_tensor_window(cdir, load_order, ld_idx[0])
            ld_idx[0] += 1
            t = ttnn.load_tensor(str(wc.safe_tensor_path(cdir, fname)), device=self.mesh)
            loaded.append(t)
            return t

        try:
            self._apply_host_side_weights(self._load_host_side_weights_from_st(self.st))
            for i in range(self.nblocks):
                blk = {k: _ld(f"b{i}_{k}.tensorbin") for k in ("n1", "n2", "qn", "kn", "qn32", "kn32", "qkv", "out", "fc1", "fc2")}
                if include_lofi and self.lofi_sdpa_start <= i <= self.lofi_sdpa_end:
                    blk["out_lofi"] = _ld(f"b{i}_out_lofi.tensorbin")
                self.W.append(blk)
            self._out_lofi_loaded = include_lofi
            if self.oc_level != "off":
                self.oc_dev = {"nw": _ld("oc_nw.tensorbin"), "wcat": _ld("oc_wcat.tensorbin")}
                if self.pdd_steps > 1:
                    vw_pdd = [_ld(f"oc_vw_pdd_{k}.tensorbin") for k in range(self.pdd_steps)]
                    vb_pdd = [_ld(f"oc_vb_pdd_{k}.tensorbin") for k in range(self.pdd_steps)]
                    self.oc_dev["vw_pdd"] = vw_pdd
                    self.oc_dev["vb_pdd"] = vb_pdd
                    self.oc_dev["vw"] = vw_pdd[0]
                    self.oc_dev["vb"] = vb_pdd[0]
                else:
                    self.oc_dev["vw"] = _ld("oc_vw.tensorbin")
                    self.oc_dev["vb"] = _ld("oc_vb.tensorbin")
                if self.audio_enabled:
                    self.oc_dev["aw"] = _ld("oc_aw.tensorbin")
                    self.oc_dev["ab"] = _ld("oc_ab.tensorbin")
            if want_tr:
                tr_blocks = [
                    {k: _ld(f"tr_b{bi}_{k}.tensorbin") for k in ("n1", "n2", "qn", "kn", "qkv", "out", "fc1", "fc2")}
                    for bi in range(TOKEN_REFINER_NUM_LAYERS)
                ]
                self.tr_w = {
                    "cond_w": _ld("tr_cond_w.tensorbin"),
                    "cond_b": _ld("tr_cond_b.tensorbin"),
                    "final_n": _ld("tr_final_n.tensorbin"),
                    "blocks": tr_blocks,
                }
            ttnn.synchronize_device(self.mesh)
            print(
                f"[h3-fast] NVMe flatbuffer cache HIT ({os.path.basename(self.ckpt)}, {len(files)} tensors) "
                f"in {time.perf_counter() - t0:.2f}s",
                flush=True,
            )
            return True
        except Exception as exc:
            print(f"[h3-fast] NVMe flatbuffer cache load failed ({exc}); invalidating and rebuilding", flush=True)
            wc.invalidate_manifest(cdir)
            for t in loaded:
                try:
                    ttnn.deallocate(t)
                except Exception:
                    pass
            self.W.clear()
            self.oc_dev.clear()
            self.tr_w.clear()
            self.adaln.clear()
            self.norm1_host.clear()
            self.norm2_host.clear()
            self._out_lofi_loaded = False
            return False

    def _save_to_weight_cache(self, *, want_tr: bool) -> None:
        if self.lora is not None or not hasattr(ttnn, "dump_tensor"):
            return
        try:
            import h3_weight_cache as wc
        except Exception:
            return
        if not wc.weight_cache_enabled():
            return
        t0 = time.perf_counter()
        sig, files = self._dit_weight_cache_spec(want_tr=want_tr)
        try:
            cdir = wc.resolve_cache_dir(wc.get_weight_cache_root(), self.ckpt, component="dit", sig=sig)
            wc.ensure_private_cache_dir(cdir)
            for i, blk in enumerate(self.W):
                for k, t in blk.items():
                    ttnn.dump_tensor(str(wc.safe_tensor_path(cdir, f"b{i}_{k}.tensorbin")), t)
            if self.oc_level != "off":
                ttnn.dump_tensor(str(wc.safe_tensor_path(cdir, "oc_nw.tensorbin")), self.oc_dev["nw"])
                ttnn.dump_tensor(str(wc.safe_tensor_path(cdir, "oc_wcat.tensorbin")), self.oc_dev["wcat"])
                if self.pdd_steps > 1:
                    for k in range(self.pdd_steps):
                        ttnn.dump_tensor(str(wc.safe_tensor_path(cdir, f"oc_vw_pdd_{k}.tensorbin")), self.oc_dev["vw_pdd"][k])
                        ttnn.dump_tensor(str(wc.safe_tensor_path(cdir, f"oc_vb_pdd_{k}.tensorbin")), self.oc_dev["vb_pdd"][k])
                else:
                    ttnn.dump_tensor(str(wc.safe_tensor_path(cdir, "oc_vw.tensorbin")), self.oc_dev["vw"])
                    ttnn.dump_tensor(str(wc.safe_tensor_path(cdir, "oc_vb.tensorbin")), self.oc_dev["vb"])
                if self.audio_enabled:
                    ttnn.dump_tensor(str(wc.safe_tensor_path(cdir, "oc_aw.tensorbin")), self.oc_dev["aw"])
                    ttnn.dump_tensor(str(wc.safe_tensor_path(cdir, "oc_ab.tensorbin")), self.oc_dev["ab"])
            if want_tr and self.tr_w:
                ttnn.dump_tensor(str(wc.safe_tensor_path(cdir, "tr_cond_w.tensorbin")), self.tr_w["cond_w"])
                ttnn.dump_tensor(str(wc.safe_tensor_path(cdir, "tr_cond_b.tensorbin")), self.tr_w["cond_b"])
                ttnn.dump_tensor(str(wc.safe_tensor_path(cdir, "tr_final_n.tensorbin")), self.tr_w["final_n"])
                for bi, tb in enumerate(self.tr_w["blocks"]):
                    for k, t in tb.items():
                        ttnn.dump_tensor(str(wc.safe_tensor_path(cdir, f"tr_b{bi}_{k}.tensorbin")), t)
            wc.write_manifest_atomic(cdir, self.ckpt, files=files, sig=sig)
            print(
                f"[h3-fast] saved NVMe flatbuffer cache ({os.path.basename(self.ckpt)}, {len(files)} tensors) "
                f"in {time.perf_counter() - t0:.2f}s",
                flush=True,
            )
        except Exception as exc:
            try:
                wc.invalidate_manifest(cdir)
            except Exception as inv_exc:
                print(f"[h3-fast] WARN: NVMe manifest invalidate failed ({inv_exc})", flush=True)
            print(f"[h3-fast] NVMe flatbuffer cache save skipped ({exc})", flush=True)

    def cached_ckpts(self) -> list[str]:
        cur = os.path.realpath(self.ckpt)
        keys = set(getattr(self, "_ckpt_host_bundles", {}).keys())
        keys.add(cur)
        return sorted(keys)

    def _snapshot_active_bundle(self) -> dict:
        """Snapshot active device + host weights into a pinned host bundle for instant sub-2s DMA return swaps."""
        ttnn.synchronize_device(self.mesh)
        w_host: list[dict] = []
        for i, blk in enumerate(self.W):
            entry = {k: t.cpu() for k, t in blk.items()}
            if not getattr(self, "_blocks_on_device", True) and i < len(self._host_swap_w):
                for k, ht in self._host_swap_w[i].items():
                    entry[k] = ht
            w_host.append(entry)
        oc_host: dict = {}
        for k, v in self.oc_dev.items():
            if k in ("vw_pdd", "vb_pdd"):
                oc_host[k] = [t.cpu() for t in v]
            elif k in ("vw", "vb") and "vw_pdd" in self.oc_dev:
                continue
            else:
                oc_host[k] = v.cpu()
        if "vw_pdd" in oc_host:
            oc_host["vw"] = oc_host["vw_pdd"][0]
            oc_host["vb"] = oc_host["vb_pdd"][0]
        tr_host: dict = {}
        if self.tr_w:
            tr_host = {
                "cond_w": self.tr_w["cond_w"].cpu(),
                "cond_b": self.tr_w["cond_b"].cpu(),
                "final_n": self.tr_w["final_n"].cpu(),
                "blocks": [{k: t.cpu() for k, t in tb.items()} for tb in self.tr_w["blocks"]],
            }
        return {
            "W": w_host,
            "oc_dev": oc_host,
            "tr_w": tr_host,
            "adaln": list(self.adaln),
            "norm1_host": list(self.norm1_host),
            "norm2_host": list(self.norm2_host),
            "_adaln_w_all": self._adaln_w_all,
            "_adaln_b_all": self._adaln_b_all,
            "_norm1_stack": self._norm1_stack,
            "_norm2_stack": self._norm2_stack,
            "_adaln_wb_fold_t": self._adaln_wb_fold_t,
            "oc_w": dict(self.oc_w),
            "adaln_t_table": self.adaln_t_table,
            "rope_inv_freq": self.rope_inv_freq,
        }

    def _validate_alt_ckpt_compat(self, st_alt: SafetensorsMmap) -> None:
        alt_audio = st_alt.has("audio_patch_proj.weight") and st_alt.has("final_layer.audio_out.weight")
        if alt_audio != self.audio_enabled:
            raise ValueError(f"Incompatible checkpoint audio_enabled={alt_audio} != {self.audio_enabled}")
        alt_vo = int(st_alt.h["final_layer.video_out.weight"]["shape"][0]) if st_alt.has("final_layer.video_out.weight") else VIDEO_PATCH_DIM
        alt_pdd = max(1, alt_vo // VIDEO_PATCH_DIM)
        if alt_pdd != self.pdd_steps:
            raise ValueError(f"Incompatible checkpoint pdd_steps={alt_pdd} != {self.pdd_steps}")
        if self.st is not None:
            for k, ref_meta in self.st.h.items():
                if k == "__metadata__":
                    continue
                if k not in st_alt.h:
                    raise ValueError(f"Alternate checkpoint missing tensor key {k!r}")
                alt_meta = st_alt.h[k]
                if alt_meta.get("shape") != ref_meta.get("shape") or alt_meta.get("dtype") != ref_meta.get("dtype"):
                    raise ValueError(
                        f"Alternate checkpoint tensor {k!r} mismatch: {alt_meta.get('shape')}/{alt_meta.get('dtype')} "
                        f"!= {ref_meta.get('shape')}/{ref_meta.get('dtype')}"
                    )

    def _to_host_rep(self, t: torch.Tensor, dt: ttnn.DataType):
        dev_t = self._rep(t, dt)
        try:
            return dev_t.cpu()
        finally:
            try:
                if not hasattr(dev_t, "is_allocated") or dev_t.is_allocated():
                    ttnn.deallocate(dev_t)
            except Exception:
                pass

    def _to_host_shard(self, parts: list[torch.Tensor], dt: ttnn.DataType):
        dev_t = self._shard(parts, dt)
        try:
            return dev_t.cpu()
        finally:
            try:
                if not hasattr(dev_t, "is_allocated") or dev_t.is_allocated():
                    ttnn.deallocate(dev_t)
            except Exception:
                pass

    def _try_load_host_bundle_from_weight_cache(self, alt_path: str, st_alt: SafetensorsMmap) -> dict | None:
        """Fast-path host bundle load from NVMe pre-tilized flatbuffers (~0.02s vs ~35s safetensors CPU tilize)."""
        if self.lora is not None or not hasattr(ttnn, "load_tensor"):
            return None
        try:
            import h3_weight_cache as wc
        except Exception:
            return None
        if not wc.weight_cache_enabled():
            return None
        want_tr = bool(self.tr_w)
        t0 = time.perf_counter()
        sig, files = self._dit_weight_cache_spec(want_tr=want_tr, ckpt_path=alt_path)
        try:
            cdir = wc.resolve_cache_dir(wc.get_weight_cache_root(), alt_path, component="dit", sig=sig)
        except Exception:
            return None
        if not wc.validate_cache_dir(cdir, alt_path, expected_files=files, sig=sig):
            return None

        def _ld_host(fname: str):
            return ttnn.load_tensor(str(wc.safe_tensor_path(cdir, fname)), device=None)

        try:
            hdata = self._load_host_side_weights_from_st(st_alt)
            include_lofi = bool(sig["include_lofi"])
            w_host: list[dict] = []
            for i in range(self.nblocks):
                blk = {k: _ld_host(f"b{i}_{k}.tensorbin") for k in ("n1", "n2", "qn", "kn", "qn32", "kn32", "qkv", "out", "fc1", "fc2")}
                if include_lofi and self.lofi_sdpa_start <= i <= self.lofi_sdpa_end:
                    blk["out_lofi"] = _ld_host(f"b{i}_out_lofi.tensorbin")
                w_host.append(blk)
            oc_host: dict = {}
            if self.oc_level != "off":
                oc_host = {"nw": _ld_host("oc_nw.tensorbin"), "wcat": _ld_host("oc_wcat.tensorbin")}
                if self.pdd_steps > 1:
                    vw_pdd = [_ld_host(f"oc_vw_pdd_{k}.tensorbin") for k in range(self.pdd_steps)]
                    vb_pdd = [_ld_host(f"oc_vb_pdd_{k}.tensorbin") for k in range(self.pdd_steps)]
                    oc_host["vw_pdd"] = vw_pdd
                    oc_host["vb_pdd"] = vb_pdd
                    oc_host["vw"] = vw_pdd[0]
                    oc_host["vb"] = vb_pdd[0]
                else:
                    oc_host["vw"] = _ld_host("oc_vw.tensorbin")
                    oc_host["vb"] = _ld_host("oc_vb.tensorbin")
                if self.audio_enabled:
                    oc_host["aw"] = _ld_host("oc_aw.tensorbin")
                    oc_host["ab"] = _ld_host("oc_ab.tensorbin")
            tr_host: dict = {}
            if want_tr:
                tr_blocks = [
                    {k: _ld_host(f"tr_b{bi}_{k}.tensorbin") for k in ("n1", "n2", "qn", "kn", "qkv", "out", "fc1", "fc2")}
                    for bi in range(TOKEN_REFINER_NUM_LAYERS)
                ]
                tr_host = {
                    "cond_w": _ld_host("tr_cond_w.tensorbin"),
                    "cond_b": _ld_host("tr_cond_b.tensorbin"),
                    "final_n": _ld_host("tr_final_n.tensorbin"),
                    "blocks": tr_blocks,
                }
            print(
                f"[h3-fast] NVMe flatbuffer HOST cache HIT ({os.path.basename(alt_path)}, {len(files)} tensors) "
                f"in {time.perf_counter() - t0:.2f}s",
                flush=True,
            )
            return {"W": w_host, "oc_dev": oc_host, "tr_w": tr_host, "_materialized": False, **hdata}
        except Exception as exc:
            print(f"[h3-fast] NVMe flatbuffer HOST cache load failed ({exc}); falling back to safetensors", flush=True)
            wc.invalidate_manifest(cdir)
            return None

    def _save_host_bundle_to_weight_cache(self, alt_path: str, bundle: dict, *, want_tr: bool) -> None:
        if self.lora is not None or not hasattr(ttnn, "dump_tensor"):
            return
        try:
            import h3_weight_cache as wc
        except Exception:
            return
        if not wc.weight_cache_enabled():
            return
        t0 = time.perf_counter()
        sig, files = self._dit_weight_cache_spec(want_tr=want_tr, ckpt_path=alt_path)
        cdir = None
        try:
            cdir = wc.resolve_cache_dir(wc.get_weight_cache_root(), alt_path, component="dit", sig=sig)
            cdir.mkdir(parents=True, exist_ok=True, mode=wc.CACHE_DIR_MODE)
            for i, blk in enumerate(bundle["W"]):
                for k, t in blk.items():
                    ttnn.dump_tensor(str(wc.safe_tensor_path(cdir, f"b{i}_{k}.tensorbin")), t)
            if self.oc_level != "off" and bundle.get("oc_dev"):
                oc_h = bundle["oc_dev"]
                ttnn.dump_tensor(str(wc.safe_tensor_path(cdir, "oc_nw.tensorbin")), oc_h["nw"])
                ttnn.dump_tensor(str(wc.safe_tensor_path(cdir, "oc_wcat.tensorbin")), oc_h["wcat"])
                if self.pdd_steps > 1:
                    for k in range(self.pdd_steps):
                        ttnn.dump_tensor(str(wc.safe_tensor_path(cdir, f"oc_vw_pdd_{k}.tensorbin")), oc_h["vw_pdd"][k])
                        ttnn.dump_tensor(str(wc.safe_tensor_path(cdir, f"oc_vb_pdd_{k}.tensorbin")), oc_h["vb_pdd"][k])
                else:
                    ttnn.dump_tensor(str(wc.safe_tensor_path(cdir, "oc_vw.tensorbin")), oc_h["vw"])
                    ttnn.dump_tensor(str(wc.safe_tensor_path(cdir, "oc_vb.tensorbin")), oc_h["vb"])
                if self.audio_enabled:
                    ttnn.dump_tensor(str(wc.safe_tensor_path(cdir, "oc_aw.tensorbin")), oc_h["aw"])
                    ttnn.dump_tensor(str(wc.safe_tensor_path(cdir, "oc_ab.tensorbin")), oc_h["ab"])
            if want_tr and bundle.get("tr_w"):
                tr_h = bundle["tr_w"]
                ttnn.dump_tensor(str(wc.safe_tensor_path(cdir, "tr_cond_w.tensorbin")), tr_h["cond_w"])
                ttnn.dump_tensor(str(wc.safe_tensor_path(cdir, "tr_cond_b.tensorbin")), tr_h["cond_b"])
                ttnn.dump_tensor(str(wc.safe_tensor_path(cdir, "tr_final_n.tensorbin")), tr_h["final_n"])
                for bi, tb in enumerate(tr_h["blocks"]):
                    for k, t in tb.items():
                        ttnn.dump_tensor(str(wc.safe_tensor_path(cdir, f"tr_b{bi}_{k}.tensorbin")), t)
            wc.write_manifest_atomic(cdir, alt_path, files=files, sig=sig)
            print(
                f"[h3-fast] saved NVMe flatbuffer HOST cache ({os.path.basename(alt_path)}, {len(files)} tensors) "
                f"in {time.perf_counter() - t0:.2f}s",
                flush=True,
            )
        except Exception as exc:
            if cdir is not None:
                try:
                    wc.invalidate_manifest(cdir)
                except Exception as inv_exc:
                    print(f"[h3-fast] WARN: NVMe HOST manifest invalidate failed ({inv_exc})", flush=True)
            print(f"[h3-fast] NVMe flatbuffer HOST cache save skipped ({exc})", flush=True)

    def _build_host_bundle_from_ckpt(self, alt_path: str) -> dict:
        """Validate and convert an alternate checkpoint into a pinned host bundle (~0.02s NVMe HIT or ~20 MiB peak transient DRAM)."""
        import gc

        def _extract(st_alt: SafetensorsMmap) -> dict:
            hdata = self._load_host_side_weights_from_st(st_alt)
            perm = rope_channel_permutation(HDIM, ROT)
            if getattr(self, "use_halfsplit_rope", False):
                perm = perm[halfsplit_head_perm(HDIM)]
            tp, hd_c, ffn_c = self.tp, self.hd_c, self.ffn_c
            include_lofi = bool(getattr(self, "_out_lofi_loaded", False))
            w_host: list[dict] = []
            for i in range(self.nblocks):
                pref = f"blocks.{i}."
                wq, wk, wv = st_alt.get(pref + "attn.qkv_proj.weight").split(INNER, dim=0)
                wq_p = wq.view(HEADS, HDIM, HID).index_select(1, perm).reshape(INNER, HID)
                wk_p = wk.view(HEADS, HDIM, HID).index_select(1, perm).reshape(INNER, HID)
                qkv_parts = [
                    torch.cat([wq_p[c * hd_c : (c + 1) * hd_c], wk_p[c * hd_c : (c + 1) * hd_c], wv[c * hd_c : (c + 1) * hd_c]], dim=0).t().contiguous()
                    for c in range(tp)
                ]
                wo = st_alt.get(pref + "attn.out_proj.weight")
                out_parts = [wo[:, c * hd_c : (c + 1) * hd_c].t().contiguous() for c in range(tp)]
                wg, wu = st_alt.get(pref + "mlp.fc1.weight").split(FFN, dim=0)
                fc1_parts = [
                    prepare_for_fused_swiglu(
                        torch.cat([wg[c * ffn_c : (c + 1) * ffn_c], wu[c * ffn_c : (c + 1) * ffn_c]], dim=0).t().contiguous(),
                        ndev=1,
                        gate_is_first=True,
                    )
                    for c in range(tp)
                ]
                wf2 = st_alt.get(pref + "mlp.fc2.weight")
                fc2_parts = [wf2[:, c * ffn_c : (c + 1) * ffn_c].t().contiguous() for c in range(tp)]
                n1 = hdata["norm1_host"][i]
                n2 = hdata["norm2_host"][i]
                qn_vec = st_alt.get(pref + "attn.q_norm.weight").float()[perm]
                kn_vec = st_alt.get(pref + "attn.k_norm.weight").float()[perm]
                blk_h = {
                    "n1": self._to_host_rep(n1.reshape(1, 1, 1, HID), ttnn.bfloat16),
                    "n2": self._to_host_rep(n2.reshape(1, 1, 1, HID), ttnn.bfloat16),
                    "qn": self._to_host_rep(qn_vec.repeat(self.hc).reshape(1, 1, 1, hd_c), ttnn.bfloat16),
                    "kn": self._to_host_rep(kn_vec.repeat(self.hc).reshape(1, 1, 1, hd_c), ttnn.bfloat16),
                    "qn32": self._to_host_rep(qn_vec.reshape(1, 1, 1, HDIM).expand(1, 1, TILE, HDIM).contiguous(), ttnn.bfloat16),
                    "kn32": self._to_host_rep(kn_vec.reshape(1, 1, 1, HDIM).expand(1, 1, TILE, HDIM).contiguous(), ttnn.bfloat16),
                    "qkv": self._to_host_shard(qkv_parts, self.w_dt),
                    "out": self._to_host_shard(out_parts, self.w_dt),
                    "fc1": self._to_host_shard(fc1_parts, self.w_dt),
                    "fc2": self._to_host_shard(fc2_parts, self.w_dt),
                }
                if include_lofi and self.lofi_sdpa_start <= i <= self.lofi_sdpa_end:
                    wo_l = wo.float() * LOFI_SDPA_SCALE_COMP
                    l_parts = [wo_l[:, c * hd_c : (c + 1) * hd_c].t().contiguous() for c in range(tp)]
                    blk_h["out_lofi"] = self._to_host_shard(l_parts, self.w_dt)
                w_host.append(blk_h)

            oc_host: dict = {}
            if self.oc_level != "off":
                f32 = ttnn.float32
                oc_w = hdata["oc_w"]
                dv = int(oc_w["pv_w"].shape[1])
                if self.audio_enabled:
                    da = int(oc_w["pa_w"].shape[1])
                    k_pad = _align_up(dv + da + ONCARD_BIAS_COLS, TILE)
                    wcat = torch.zeros(k_pad, HID, dtype=torch.float32)
                    wcat[:dv] = oc_w["pv_w"].t()
                    wcat[dv : dv + da] = oc_w["pa_w"].t()
                    wcat[dv + da] = oc_w["pv_b"]
                    wcat[dv + da + 1] = oc_w["pa_b"]
                else:
                    k_pad = _align_up(dv + ONCARD_IMAGE_BIAS_COLS, TILE)
                    wcat = torch.zeros(k_pad, HID, dtype=torch.float32)
                    wcat[:dv] = oc_w["pv_w"].t()
                    wcat[dv] = oc_w["pv_b"]
                oc_host["nw"] = self._to_host_rep(oc_w["norm_w"].reshape(1, 1, 1, HID), f32)
                oc_host["wcat"] = self._to_host_rep(wcat.reshape(1, 1, k_pad, HID), f32)
                if self.pdd_steps > 1:
                    rows, brows = oc_w["vw_rows"], oc_w["vb_rows"]
                    vw_pdd, vb_pdd = [], []
                    for k in range(self.pdd_steps):
                        wk = rows[0] if k == 0 else (rows[0] + rows[k])
                        bk = brows[0] if k == 0 else (brows[0] + brows[k])
                        vw_pdd.append(self._to_host_rep(wk.t().contiguous().reshape(1, 1, HID, VIDEO_PATCH_DIM), f32))
                        vb_pdd.append(self._to_host_rep(bk.reshape(1, 1, 1, VIDEO_PATCH_DIM), f32))
                    oc_host["vw_pdd"] = vw_pdd
                    oc_host["vb_pdd"] = vb_pdd
                    oc_host["vw"] = vw_pdd[0]
                    oc_host["vb"] = vb_pdd[0]
                else:
                    oc_host["vw"] = self._to_host_rep(oc_w["vw"].t().contiguous().reshape(1, 1, HID, -1), f32)
                    oc_host["vb"] = self._to_host_rep(oc_w["vb"].reshape(1, 1, 1, -1), f32)
                if self.audio_enabled:
                    oc_host["aw"] = self._to_host_rep(oc_w["aw"].t().contiguous().reshape(1, 1, HID, -1), f32)
                    oc_host["ab"] = self._to_host_rep(oc_w["ab"].reshape(1, 1, 1, -1), f32)

            tr_host: dict = {}
            if self.tr_w:
                cw = st_alt.get("condition_proj.weight").t().contiguous().reshape(1, 1, TOKEN_REFINER_TEXT_DIM, HID)
                cb = st_alt.get("condition_proj.bias").reshape(1, 1, 1, HID)
                fn = st_alt.get("token_refiner.final_norm.weight").reshape(1, 1, 1, HID)
                tr_blocks = []
                for bi in range(TOKEN_REFINER_NUM_LAYERS):
                    pref = f"token_refiner.blocks.{bi}."
                    wq, wk, wv = st_alt.get(pref + "attn.qkv_proj.weight").split(INNER, dim=0)
                    qkv_p = [torch.cat([wq[c * hd_c : (c + 1) * hd_c], wk[c * hd_c : (c + 1) * hd_c], wv[c * hd_c : (c + 1) * hd_c]], dim=0).t().contiguous() for c in range(tp)]
                    wo = st_alt.get(pref + "attn.out_proj.weight")
                    out_p = [wo[:, c * hd_c : (c + 1) * hd_c].t().contiguous() for c in range(tp)]
                    wg, wu = st_alt.get(pref + "mlp.fc1.weight").split(FFN, dim=0)
                    fc1_p = [prepare_for_fused_swiglu(torch.cat([wg[c * ffn_c : (c + 1) * ffn_c], wu[c * ffn_c : (c + 1) * ffn_c]], dim=0).t().contiguous(), ndev=1, gate_is_first=True) for c in range(tp)]
                    wf2 = st_alt.get(pref + "mlp.fc2.weight")
                    fc2_p = [wf2[:, c * ffn_c : (c + 1) * ffn_c].t().contiguous() for c in range(tp)]
                    tr_blocks.append({
                        "n1": self._to_host_rep(st_alt.get(pref + "norm1.weight").reshape(1, 1, 1, HID), ttnn.bfloat16),
                        "n2": self._to_host_rep(st_alt.get(pref + "norm2.weight").reshape(1, 1, 1, HID), ttnn.bfloat16),
                        "qn": self._to_host_rep(st_alt.get(pref + "attn.q_norm.weight").reshape(1, 1, 1, HDIM), ttnn.bfloat16),
                        "kn": self._to_host_rep(st_alt.get(pref + "attn.k_norm.weight").reshape(1, 1, 1, HDIM), ttnn.bfloat16),
                        "qkv": self._to_host_shard(qkv_p, ttnn.bfloat16),
                        "out": self._to_host_shard(out_p, ttnn.bfloat16),
                        "fc1": self._to_host_shard(fc1_p, ttnn.bfloat16),
                        "fc2": self._to_host_shard(fc2_p, ttnn.bfloat16),
                    })
                tr_host = {
                    "cond_w": self._to_host_rep(cw, ttnn.bfloat16),
                    "cond_b": self._to_host_rep(cb, ttnn.bfloat16),
                    "final_n": self._to_host_rep(fn, ttnn.bfloat16),
                    "blocks": tr_blocks,
                }
            ttnn.synchronize_device(self.mesh)
            return {"W": w_host, "oc_dev": oc_host, "tr_w": tr_host, "_materialized": True, **hdata}

        st_alt = SafetensorsMmap(alt_path)
        try:
            self._validate_alt_ckpt_compat(st_alt)
            cached = self._try_load_host_bundle_from_weight_cache(alt_path, st_alt)
            if cached is not None:
                return cached
            bundle = _extract(st_alt)
            self._save_host_bundle_to_weight_cache(alt_path, bundle, want_tr=bool(self.tr_w))
            return bundle
        finally:
            gc.collect()
            st_alt.close()

    def _reopen_st(self, alt_path: str) -> None:
        old_st = getattr(self, "st", None)
        self.st = SafetensorsMmap(alt_path)
        if old_st is not None:
            try:
                old_st.close()
            except Exception as exc:
                print(f"[h3-fast] WARN: closing prior safetensors mmap failed ({exc})", flush=True)

    def preload_alt_ckpt(self, alt_path: str) -> float:
        """Preload an alternate compatible checkpoint into pinned host RAM for sub-2s in-place DMA hot-swaps."""
        if self.lora is not None:
            raise ValueError("Cannot preload alternate checkpoint while --lora is active")
        t0 = time.perf_counter()
        cur_real = os.path.realpath(self.ckpt)
        alt_real = os.path.realpath(alt_path)
        if not os.path.isfile(alt_real):
            raise FileNotFoundError(f"Alternate checkpoint not found: {alt_path}")
        if cur_real not in self._ckpt_host_bundles and not getattr(self, "_active_lora_path", ""):
            self._ckpt_host_bundles[cur_real] = self._snapshot_active_bundle()
        if alt_real != cur_real and alt_real not in self._ckpt_host_bundles:
            self._ckpt_host_bundles[alt_real] = self._build_host_bundle_from_ckpt(alt_real)
        return time.perf_counter() - t0

    def materialize_alt_ckpt_bundles(
        self,
        *,
        dev_lock=None,
        prio: int = 10,
        stop_flag: list[bool] | None = None,
        batch_blocks: int = MATERIALIZE_BATCH_BLOCKS,
    ) -> dict:
        """Convert mmap-backed NVMe HOST bundles into owned RAM host buffers (~0.55s symmetric DMA swaps, 0 MiB DRAM loss).

        Materializes one tensor at a time via to(mesh) -> cpu() -> deallocate() in small preemptible lock batches
        so live Video/Image requests preempt cleanly while eliminating the +0.52s file-mmap DMA tax.
        """
        import contextlib
        import gc

        @contextlib.contextmanager
        def _acq():
            if dev_lock is None:
                yield
            elif getattr(dev_lock, "supports_release_traces_only", False):
                with dev_lock.acquire(prio, run_hooks=False, release_traces_only=True):
                    yield
            elif getattr(dev_lock, "is_priority_lock", False) or (
                hasattr(dev_lock, "acquire") and not hasattr(dev_lock, "__enter__")
            ):
                with dev_lock.acquire(prio, run_hooks=False):
                    yield
            else:
                with dev_lock:
                    yield

        def _stopped() -> bool:
            return bool(stop_flag and stop_flag[0])

        def _mat_one(t_h):
            dev_t = t_h.to(self.mesh)
            try:
                owned = dev_t.cpu()
            finally:
                ttnn.deallocate(dev_t)
            return owned

        t0 = time.perf_counter()
        bundles = getattr(self, "_ckpt_host_bundles", None) or {}
        n_bundles = 0
        n_tensors = 0
        step_b = max(1, int(batch_blocks))
        def _cur_ckpt_real() -> str:
            cur = getattr(self, "ckpt", None)
            return os.path.realpath(cur) if cur else ""

        for ckpt_key, bundle in list(bundles.items()):
            if _stopped():
                break
            if bundle.get("_materialized", True) or ckpt_key == _cur_ckpt_real():
                continue
            w_list = bundle.get("W") or []
            aborted = False
            for start in range(0, len(w_list), step_b):
                if _stopped():
                    aborted = True
                    break
                with _acq():
                    cur_bundles = getattr(self, "_ckpt_host_bundles", None) or {}
                    if _stopped() or cur_bundles.get(ckpt_key) is not bundle or ckpt_key == _cur_ckpt_real():
                        aborted = True
                        break
                    for blk in w_list[start : start + step_b]:
                        for k in list(blk.keys()):
                            blk[k] = _mat_one(blk[k])
                            n_tensors += 1
                    ttnn.synchronize_device(self.mesh)
            if aborted or _stopped():
                break
            completed_bundle = False
            with _acq():
                cur_bundles = getattr(self, "_ckpt_host_bundles", None) or {}
                if not _stopped() and cur_bundles.get(ckpt_key) is bundle and ckpt_key != _cur_ckpt_real():
                    oc = bundle.get("oc_dev") or {}
                    for k in list(oc.keys()):
                        if k in ("vw_pdd", "vb_pdd"):
                            oc[k] = [_mat_one(t) for t in oc[k]]
                            n_tensors += len(oc[k])
                        elif k in ("vw", "vb") and "vw_pdd" in oc:
                            oc[k] = oc["vw_pdd" if k == "vw" else "vb_pdd"][0]
                        else:
                            oc[k] = _mat_one(oc[k])
                            n_tensors += 1
                    tr = bundle.get("tr_w") or {}
                    for k in ("cond_w", "cond_b", "final_n"):
                        if k in tr:
                            tr[k] = _mat_one(tr[k])
                            n_tensors += 1
                    for tb in tr.get("blocks", []):
                        for k in list(tb.keys()):
                            tb[k] = _mat_one(tb[k])
                            n_tensors += 1
                    ttnn.synchronize_device(self.mesh)
                    bundle["_materialized"] = True
                    completed_bundle = True
            if not completed_bundle:
                break
            n_bundles += 1
            gc.collect()
            print(
                f"[h3-fast] materialized alt-ckpt host bundle ({os.path.basename(ckpt_key)}, {n_tensors} tensors) "
                f"in {time.perf_counter() - t0:.2f}s",
                flush=True,
            )
        return {
            "materialized_bundles": n_bundles,
            "materialized_tensors": n_tensors,
            "elapsed_s": round(time.perf_counter() - t0, SWAP_TIMING_ROUND_DIGITS),
        }

    def _validate_bundle_compat(self, target: dict) -> None:
        """Pre-flight completeness check BEFORE touching live device memory (never silently skip a key)."""
        if len(target.get("W", [])) != len(self.W):
            raise RuntimeError(f"Hot-swap bundle block count {len(target.get('W', []))} != {len(self.W)}")
        for i, blk_dev in enumerate(self.W):
            for k in blk_dev:
                if k not in target["W"][i]:
                    raise RuntimeError(f"Hot-swap bundle missing block {i} key {k!r}")
        if self.oc_level != "off" and self.oc_dev:
            oc_h = target.get("oc_dev")
            if not isinstance(oc_h, dict):
                raise RuntimeError("Hot-swap bundle missing oc_dev weights")
            for k, dev_v in self.oc_dev.items():
                if k in ("vw_pdd", "vb_pdd"):
                    if k not in oc_h or len(oc_h[k]) != len(dev_v):
                        raise RuntimeError(f"Hot-swap bundle missing or mismatched oc_dev[{k!r}]")
                elif k in ("vw", "vb") and "vw_pdd" in self.oc_dev:
                    continue
                elif k not in oc_h:
                    raise RuntimeError(f"Hot-swap bundle missing oc_dev key {k!r}")
        if self.tr_w:
            tr_h = target.get("tr_w")
            if not isinstance(tr_h, dict):
                raise RuntimeError("Hot-swap bundle missing tr_w weights")
            for k in ("cond_w", "cond_b", "final_n"):
                if k in self.tr_w and k not in tr_h:
                    raise RuntimeError(f"Hot-swap bundle missing tr_w key {k!r}")
            dev_tr_blks = self.tr_w.get("blocks", [])
            h_tr_blks = tr_h.get("blocks", [])
            if len(h_tr_blks) != len(dev_tr_blks):
                raise RuntimeError(f"Hot-swap bundle tr_w blocks {len(h_tr_blks)} != {len(dev_tr_blks)}")
            for bi, tb_dev in enumerate(dev_tr_blks):
                for k in tb_dev:
                    if k not in h_tr_blks[bi]:
                        raise RuntimeError(f"Hot-swap bundle missing tr_w block {bi} key {k!r}")

    def _dma_bundle_to_device(self, bundle: dict, *, prev_bundle: dict | None = None) -> None:
        """In-place host -> device DMA across resident tensors (0 reallocs; skips unchanged shared objects when prev_bundle given)."""
        prev_w = prev_bundle.get("W") if isinstance(prev_bundle, dict) else None
        for i, blk_dev in enumerate(self.W):
            blk_h = bundle["W"][i]
            p_blk = prev_w[i] if (prev_w is not None and i < len(prev_w)) else None
            for k, dev_t in blk_dev.items():
                src_t = blk_h[k]
                if p_blk is not None and p_blk.get(k) is src_t:
                    continue
                ttnn.copy_host_to_device_tensor(src_t, dev_t)
        if self.oc_level != "off" and self.oc_dev:
            oc_h = bundle["oc_dev"]
            p_oc = prev_bundle.get("oc_dev") if isinstance(prev_bundle, dict) else None
            if p_oc is not oc_h:
                for k, dev_v in self.oc_dev.items():
                    if k in ("vw_pdd", "vb_pdd"):
                        p_list = p_oc.get(k) if isinstance(p_oc, dict) else None
                        for j, dev_t in enumerate(dev_v):
                            src_t = oc_h[k][j]
                            if p_list is not None and j < len(p_list) and p_list[j] is src_t:
                                continue
                            ttnn.copy_host_to_device_tensor(src_t, dev_t)
                    elif k in ("vw", "vb") and "vw_pdd" in self.oc_dev:
                        continue
                    else:
                        src_t = oc_h[k]
                        if isinstance(p_oc, dict) and p_oc.get(k) is src_t:
                            continue
                        ttnn.copy_host_to_device_tensor(src_t, dev_v)
        if self.tr_w:
            tr_h = bundle["tr_w"]
            p_tr = prev_bundle.get("tr_w") if isinstance(prev_bundle, dict) else None
            if p_tr is not tr_h:
                for k in ("cond_w", "cond_b", "final_n"):
                    if k in self.tr_w:
                        src_t = tr_h[k]
                        if isinstance(p_tr, dict) and p_tr.get(k) is src_t:
                            continue
                        ttnn.copy_host_to_device_tensor(src_t, self.tr_w[k])
                p_tr_blks = p_tr.get("blocks") if isinstance(p_tr, dict) else None
                for bi, tb_dev in enumerate(self.tr_w.get("blocks", [])):
                    tb_h = tr_h["blocks"][bi]
                    p_tb = p_tr_blks[bi] if (p_tr_blks is not None and bi < len(p_tr_blks)) else None
                    if p_tb is tb_h:
                        continue
                    for k, dev_t in tb_dev.items():
                        src_t = tb_h[k]
                        if isinstance(p_tb, dict) and p_tb.get(k) is src_t:
                            continue
                        ttnn.copy_host_to_device_tensor(src_t, dev_t)
        ttnn.synchronize_device(self.mesh)

    def _commit_swapped_bundle(
        self,
        target: dict,
        *,
        new_ckpt: str | None = None,
        lora_id: str = "",
        lora_path: str = "",
        lora_scale: float = 1.0,
        lora_key: Any = None,
    ) -> None:
        """Commit swapped host bundle state, sync Mode B _host_swap_w, and invalidate weight-dependent caches."""
        if (not getattr(self, "_blocks_on_device", True)) or bool(getattr(self, "_host_swap_w", None)):
            self._host_swap_w = [
                {k: blk_h[k] for k in SWAP_BLOCK_WEIGHT_KEYS if k in blk_h}
                for blk_h in target["W"]
            ]
        if new_ckpt is not None:
            self._apply_host_side_weights(target)
            self.ckpt = new_ckpt
            self._reopen_st(new_ckpt)
        self._active_lora_id = str(lora_id or "")
        self._active_lora_path = str(lora_path or "")
        self._active_lora_scale = float(lora_scale) if self._active_lora_path else 1.0
        self._active_lora_key = lora_key if self._active_lora_path else None
        self._ckpt_dirty = False
        self._free_route_cache()
        for cache_attr in ("_mod_dev_cache", "_mod_rm_dev_cache", "_txt_sp_cache"):
            cd = getattr(self, cache_attr, None)
            if cd:
                for t in list(cd.values()):
                    if t is not None:
                        ttnn.deallocate(t)
                cd.clear()
        if hasattr(self, "_magcache_slots"):
            self._magcache_slots.clear()

    def _bundle_covers_live_keys(self, cand_b: dict) -> bool:
        if len(cand_b.get("W", [])) != len(self.W):
            return False
        return not any(
            k not in cand_b["W"][i]
            for i, blk_dev in enumerate(self.W)
            for k in blk_dev
        )

    def convert_lora_cpu_chunk(
        self,
        cpu_chunk: dict,
        donor_bundle: dict,
        w_host: list[dict],
        *,
        include_lofi: bool,
    ) -> dict | None:
        """Convert one chunk of CPU-merged LoRA blocks into host shards under dev_lock, freeing CPU tensors immediately."""
        b_start = int(cpu_chunk.get("block_start", 0))
        cpu_blocks = cpu_chunk["blocks"]
        for rel_i, cpu_blk in enumerate(cpu_blocks):
            blk_idx = b_start + rel_i
            blk_prev = donor_bundle["W"][blk_idx]
            # Share ONLY non-LoRA-targetable norm tensors; EVERY LoRA-targetable linear comes from clean ckpt + delta
            blk_h = {k: v for k, v in blk_prev.items() if k not in ("qkv", "out", "out_lofi", "fc1", "fc2")}
            blk_h["qkv"] = self._to_host_shard(cpu_blk["qkv"], self.w_dt)
            blk_h["out"] = self._to_host_shard(cpu_blk["out"], self.w_dt)
            blk_h["fc1"] = self._to_host_shard(cpu_blk["fc1"], self.w_dt)
            blk_h["fc2"] = self._to_host_shard(cpu_blk["fc2"], self.w_dt)
            if include_lofi and "out_lofi" in cpu_blk:
                blk_h["out_lofi"] = self._to_host_shard(cpu_blk["out_lofi"], self.w_dt)
            w_host.append(blk_h)
            cpu_blocks[rel_i] = None

        tr_host: dict | None = None
        if self.tr_w and int(cpu_chunk.get("block_end", self.nblocks)) >= self.nblocks:
            prev_tr = donor_bundle["tr_w"]
            cpu_tr_blks = cpu_chunk.get("tr_blocks") or []
            if not cpu_tr_blks:
                tr_host = prev_tr
            else:
                tr_blocks = []
                for bi, prev_tb in enumerate(prev_tr.get("blocks", [])):
                    cpu_tb = cpu_tr_blks[bi]
                    tb_h = {k: v for k, v in prev_tb.items() if k not in ("qkv", "out", "fc1", "fc2")}
                    tb_h["qkv"] = self._to_host_shard(cpu_tb["qkv"], ttnn.bfloat16)
                    tb_h["out"] = self._to_host_shard(cpu_tb["out"], ttnn.bfloat16)
                    tb_h["fc1"] = self._to_host_shard(cpu_tb["fc1"], ttnn.bfloat16)
                    tb_h["fc2"] = self._to_host_shard(cpu_tb["fc2"], ttnn.bfloat16)
                    tr_blocks.append(tb_h)
                    cpu_tr_blks[bi] = None
                tr_host = {
                    "cond_w": prev_tr["cond_w"],
                    "cond_b": prev_tr["cond_b"],
                    "final_n": prev_tr["final_n"],
                    "blocks": tr_blocks,
                }
        ttnn.synchronize_device(self.mesh)
        return tr_host

    def _build_lora_host_bundle(
        self,
        lora_real: str,
        lora_scale: float,
        prev_bundle: dict,
        *,
        premerged_cpu: dict | None = None,
    ) -> dict:
        """Convert CPU-merged LoRA weights into a host bundle (streams LORA_MERGE_CHUNK_BLOCKS at a time when premerged_cpu is None)."""
        include_lofi = bool(getattr(self, "_out_lofi_loaded", False))
        w_host: list[dict] = []
        tr_host: dict = {}
        if premerged_cpu is not None:
            tr_res = self.convert_lora_cpu_chunk(premerged_cpu, prev_bundle, w_host, include_lofi=include_lofi)
            if tr_res is not None:
                tr_host = tr_res
        else:
            ckpt_real = os.path.realpath(self.ckpt)
            use_hs = bool(getattr(self, "use_halfsplit_rope", False))
            lofi_rng = (int(getattr(self, "lofi_sdpa_start", 0)), int(getattr(self, "lofi_sdpa_end", -1)))
            for b0 in range(0, self.nblocks, LORA_MERGE_CHUNK_BLOCKS):
                b1 = min(self.nblocks, b0 + LORA_MERGE_CHUNK_BLOCKS)
                chunk = prepare_lora_cpu_weights(
                    ckpt_real,
                    lora_real,
                    lora_scale,
                    nblocks=self.nblocks,
                    tp=self.tp,
                    hc=self.hc,
                    hd_c=self.hd_c,
                    ffn_c=self.ffn_c,
                    use_halfsplit_rope=use_hs,
                    include_lofi=include_lofi,
                    lofi_range=lofi_rng,
                    want_tr=bool(self.tr_w),
                    block_start=b0,
                    block_end=b1,
                )
                tr_res = self.convert_lora_cpu_chunk(chunk, prev_bundle, w_host, include_lofi=include_lofi)
                if tr_res is not None:
                    tr_host = tr_res
                del chunk
        out_bundle = dict(prev_bundle)
        out_bundle["W"] = w_host
        out_bundle["tr_w"] = tr_host
        out_bundle["_materialized"] = True
        _trim_host_ram()
        return out_bundle

    def set_lora(
        self,
        lora_path: str = "",
        lora_scale: float = 1.0,
        *,
        lora_id: str = "",
        premerged_cpu: dict | None = None,
        prebuilt_bundle: dict | None = None,
    ) -> dict:
        """Runtime in-place DMA LoRA hot-swap (Main <-> Project LoRA) with bounded host RAM LRU and 0 MiB extra DRAM."""
        if getattr(self, "lora", None) is not None:
            raise ValueError("Cannot runtime-swap LoRA while static CLI --lora is active")
        if isinstance(lora_scale, bool) or not isinstance(lora_scale, (int, float)):
            raise ValueError(f"lora_scale must be finite in [{LORA_SCALE_MIN}, {LORA_SCALE_MAX}], got {lora_scale!r}")
        scale_f = float(lora_scale)
        if not math.isfinite(scale_f) or scale_f < LORA_SCALE_MIN or scale_f > LORA_SCALE_MAX:
            raise ValueError(f"lora_scale must be finite in [{LORA_SCALE_MIN}, {LORA_SCALE_MAX}], got {lora_scale!r}")

        cur_real = os.path.realpath(self.ckpt)
        bundles = getattr(self, "_ckpt_host_bundles", None)
        if bundles is None:
            bundles = {}
            self._ckpt_host_bundles = bundles
        lora_lru = getattr(self, "_lora_host_bundles", None)
        if lora_lru is None:
            lora_lru = OrderedDict()
            self._lora_host_bundles = lora_lru

        prev_lora_id = str(getattr(self, "_active_lora_id", "") or "")
        prev_lora_path = str(getattr(self, "_active_lora_path", "") or "")
        prev_lora_key = getattr(self, "_active_lora_key", None)

        want_path = str(lora_path or "").strip()
        want_id = str(lora_id or "").strip()
        # Validate file existence even when scale == 0.0, then shortcut zero-scale LoRA straight to clean Main
        if want_path:
            lora_real_chk = os.path.realpath(want_path)
            if not os.path.isfile(lora_real_chk):
                raise FileNotFoundError(f"LoRA file not found: {lora_path}")
            if scale_f == 0.0:
                want_path = ""
                want_id = ""
                scale_f = 1.0

        if not want_path:
            if not prev_lora_path:
                return {
                    "ok": True,
                    "previous": "",
                    "active_lora": "",
                    "active_lora_scale": 1.0,
                    "cached_bundle": True,
                    "swap_s": 0.0,
                }
            # Returning to clean Main model: NEVER snapshot active LoRA weights into _ckpt_host_bundles[cur_real]!
            prev_bundle = lora_lru.get(prev_lora_key) if prev_lora_key is not None else None
            if prev_bundle is None or not self._bundle_covers_live_keys(prev_bundle):
                prev_bundle = self._snapshot_active_bundle()
            cached_hit = cur_real in bundles and self._bundle_covers_live_keys(bundles[cur_real])
            t_cold = 0.0
            if not cached_hit:
                bundles.pop(cur_real, None)
                t_b0 = time.perf_counter()
                bundles[cur_real] = self._build_host_bundle_from_ckpt(cur_real)
                t_cold = time.perf_counter() - t_b0
            target = bundles[cur_real]
            target_key = None
            target_path = ""
            target_id = ""
            target_scale = 1.0
        else:
            lora_real = os.path.realpath(want_path)
            st = os.stat(lora_real)
            target_key = (
                cur_real,
                lora_real,
                int(st.st_size),
                int(st.st_mtime_ns),
                round(scale_f, LORA_SCALE_ROUND_DIGITS),
            )
            if prev_lora_path == lora_real and prev_lora_key == target_key:
                self._active_lora_id = want_id or prev_lora_id
                if target_key in lora_lru:
                    lora_lru.move_to_end(target_key)
                return {
                    "ok": True,
                    "previous": prev_lora_id,
                    "active_lora": self._active_lora_id,
                    "active_lora_scale": scale_f,
                    "cached_bundle": True,
                    "swap_s": 0.0,
                }

            # Capture prev_bundle BEFORE any LRU eviction; NEVER poison _ckpt_host_bundles with LoRA weights
            if not prev_lora_path:
                if cur_real not in bundles or not self._bundle_covers_live_keys(bundles[cur_real]):
                    bundles[cur_real] = self._snapshot_active_bundle()
                prev_bundle = bundles[cur_real]
            else:
                prev_bundle = lora_lru.get(prev_lora_key) if prev_lora_key is not None else None
                if prev_bundle is None or not self._bundle_covers_live_keys(prev_bundle):
                    prev_bundle = self._snapshot_active_bundle()

            cached_hit = target_key in lora_lru and self._bundle_covers_live_keys(lora_lru[target_key])
            t_cold = 0.0
            if cached_hit:
                lora_lru.move_to_end(target_key)
                target = lora_lru[target_key]
            else:
                lora_lru.pop(target_key, None)
                max_slots = _max_lora_host_bundles()
                evicted = False
                # Pre-evict oldest LRU entries while protecting prev_lora_key for rollback
                while len(lora_lru) >= max_slots:
                    evict_k = next((k for k in lora_lru.keys() if k != prev_lora_key), None)
                    if evict_k is None:
                        break
                    lora_lru.pop(evict_k, None)
                    evicted = True
                if evicted:
                    _trim_host_ram()
                t_b0 = time.perf_counter()
                if prebuilt_bundle is not None and self._bundle_covers_live_keys(prebuilt_bundle):
                    target = prebuilt_bundle
                else:
                    donor_bundle = bundles.get(cur_real) if (cur_real in bundles and self._bundle_covers_live_keys(bundles[cur_real])) else prev_bundle
                    target = self._build_lora_host_bundle(lora_real, scale_f, donor_bundle, premerged_cpu=premerged_cpu)
                t_cold = time.perf_counter() - t_b0
                lora_lru[target_key] = target
                lora_lru.move_to_end(target_key)
            target_path = lora_real
            target_id = want_id or os.path.basename(lora_real)
            target_scale = scale_f

        self._validate_bundle_compat(target)
        t_sw0 = time.perf_counter()
        self.release_traces()
        ttnn.synchronize_device(self.mesh)
        dma_prev = prev_bundle if (prev_bundle is not None and not getattr(self, "_ckpt_dirty", False)) else None
        self._ckpt_dirty = True
        try:
            self._dma_bundle_to_device(target, prev_bundle=dma_prev)
        except BaseException as dma_exc:
            if target_key is not None and not cached_hit:
                lora_lru.pop(target_key, None)
            if prev_bundle is not None:
                try:
                    self._dma_bundle_to_device(prev_bundle, prev_bundle=None)
                    self._ckpt_dirty = False
                except Exception as rb_exc:
                    raise RuntimeError(
                        f"set_lora DMA failed ({dma_exc}) AND rollback to {prev_lora_id or 'main'} failed ({rb_exc})"
                    ) from dma_exc
            raise

        self._commit_swapped_bundle(
            target,
            new_ckpt=None,
            lora_id=target_id,
            lora_path=target_path,
            lora_scale=target_scale,
            lora_key=target_key,
        )
        if target_key is not None and target_key in lora_lru:
            lora_lru.move_to_end(target_key)
        t_swap = time.perf_counter() - t_sw0
        return {
            "ok": True,
            "previous": prev_lora_id,
            "active_lora": self._active_lora_id,
            "active_lora_scale": self._active_lora_scale,
            "cached_bundle": cached_hit,
            "cold_bundle_load_s": round(t_cold, SWAP_TIMING_ROUND_DIGITS),
            "swap_s": round(t_swap, SWAP_TIMING_ROUND_DIGITS),
        }

    def switch_ckpt(self, alt_path: str) -> dict:
        """In-place DMA hot-swap between compatible checkpoints (fl2va <-> ref2va) with 0 device reallocations."""
        if self.lora is not None:
            raise ValueError("Cannot hot-swap checkpoint while --lora is active")
        cur_real = os.path.realpath(self.ckpt)
        alt_real = os.path.realpath(alt_path)
        if not os.path.isfile(alt_real):
            raise FileNotFoundError(f"Target checkpoint not found: {alt_path}")
        if alt_real == cur_real:
            return {
                "ok": True,
                "previous": cur_real,
                "ckpt": alt_real,
                "cached_bundle": True,
                "cold_bundle_load_s": 0.0,
                "swap_s": 0.0,
            }

        bundles = self._ckpt_host_bundles
        active_lora_path = str(getattr(self, "_active_lora_path", "") or "")
        active_lora_key = getattr(self, "_active_lora_key", None)
        lora_lru = getattr(self, "_lora_host_bundles", None)
        if cur_real not in bundles and not active_lora_path:
            bundles[cur_real] = self._snapshot_active_bundle()

        cached_hit = alt_real in bundles
        if cached_hit and not self._bundle_covers_live_keys(bundles[alt_real]):
            cached_hit = False
            bundles.pop(alt_real, None)
        t_cold = 0.0
        if not cached_hit:
            t_b0 = time.perf_counter()
            bundles[alt_real] = self._build_host_bundle_from_ckpt(alt_real)
            t_cold = time.perf_counter() - t_b0

        target = bundles[alt_real]
        self._validate_bundle_compat(target)
        t_sw0 = time.perf_counter()
        self.release_traces()
        ttnn.synchronize_device(self.mesh)

        self._ckpt_dirty = True
        try:
            self._dma_bundle_to_device(target)
        except BaseException as dma_exc:
            rb_bundle = None
            rb_is_main_fallback = False
            if active_lora_path and lora_lru is not None and active_lora_key is not None:
                cand = lora_lru.get(active_lora_key)
                if cand is not None and self._bundle_covers_live_keys(cand):
                    rb_bundle = cand
            if rb_bundle is None:
                rb_bundle = bundles.get(cur_real)
                if active_lora_path and rb_bundle is not None:
                    rb_is_main_fallback = True
            if rb_bundle is not None:
                try:
                    self._dma_bundle_to_device(rb_bundle)
                    self._ckpt_dirty = False
                    if rb_is_main_fallback:
                        self._active_lora_id = ""
                        self._active_lora_path = ""
                        self._active_lora_scale = 1.0
                        self._active_lora_key = None
                except Exception as rb_exc:
                    raise RuntimeError(
                        f"switch_ckpt DMA failed ({dma_exc}) AND rollback to {os.path.basename(cur_real)} failed ({rb_exc})"
                    ) from dma_exc
            raise

        self._commit_swapped_bundle(
            target,
            new_ckpt=alt_real,
            lora_id="",
            lora_path="",
            lora_scale=1.0,
            lora_key=None,
        )
        t_swap = time.perf_counter() - t_sw0
        return {
            "ok": True,
            "previous": cur_real,
            "ckpt": alt_real,
            "cached_bundle": cached_hit,
            "cold_bundle_load_s": round(t_cold, SWAP_TIMING_ROUND_DIGITS),
            "swap_s": round(t_swap, SWAP_TIMING_ROUND_DIGITS),
        }

    def _load_token_refiner(self) -> None:
        """Load condition_proj + 2-layer TokenRefiner in pure BF16 (TP=2, ~788 MiB/card; 80-200x faster than Zen3 CPU)."""
        t0 = time.perf_counter()
        tp, hd_c, ffn_c = self.tp, self.hd_c, self.ffn_c
        cw = self.st.get("condition_proj.weight").t().contiguous().reshape(1, 1, TOKEN_REFINER_TEXT_DIM, HID)
        cb = self.st.get("condition_proj.bias").reshape(1, 1, 1, HID)
        fn = self.st.get("token_refiner.final_norm.weight").reshape(1, 1, 1, HID)
        blocks: list[dict[str, ttnn.Tensor]] = []
        for bi in range(TOKEN_REFINER_NUM_LAYERS):
            pref = f"token_refiner.blocks.{bi}."
            g = self._w_getter(pref)
            wq, wk, wv = g("attn.qkv_proj.weight").split(INNER, dim=0)
            qkv_parts = [
                torch.cat(
                    [
                        wq[c * hd_c : (c + 1) * hd_c],
                        wk[c * hd_c : (c + 1) * hd_c],
                        wv[c * hd_c : (c + 1) * hd_c],
                    ],
                    dim=0,
                )
                .t()
                .contiguous()
                for c in range(tp)
            ]
            wo = g("attn.out_proj.weight")
            out_parts = [wo[:, c * hd_c : (c + 1) * hd_c].t().contiguous() for c in range(tp)]
            wg, wu = g("mlp.fc1.weight").split(FFN, dim=0)
            fc1_parts = [
                prepare_for_fused_swiglu(
                    torch.cat([wg[c * ffn_c : (c + 1) * ffn_c], wu[c * ffn_c : (c + 1) * ffn_c]], dim=0)
                    .t()
                    .contiguous(),
                    ndev=1,
                    gate_is_first=True,
                )
                for c in range(tp)
            ]
            wf2 = g("mlp.fc2.weight")
            fc2_parts = [wf2[:, c * ffn_c : (c + 1) * ffn_c].t().contiguous() for c in range(tp)]
            blocks.append(
                {
                    "n1": self._rep(self.st.get(pref + "norm1.weight").reshape(1, 1, 1, HID), ttnn.bfloat16),
                    "n2": self._rep(self.st.get(pref + "norm2.weight").reshape(1, 1, 1, HID), ttnn.bfloat16),
                    "qn": self._rep(self.st.get(pref + "attn.q_norm.weight").reshape(1, 1, 1, HDIM), ttnn.bfloat16),
                    "kn": self._rep(self.st.get(pref + "attn.k_norm.weight").reshape(1, 1, 1, HDIM), ttnn.bfloat16),
                    "qkv": self._shard(qkv_parts, ttnn.bfloat16),
                    "out": self._shard(out_parts, ttnn.bfloat16),
                    "fc1": self._shard(fc1_parts, ttnn.bfloat16),
                    "fc2": self._shard(fc2_parts, ttnn.bfloat16),
                }
            )
        self.tr_w = {
            "cond_w": self._rep(cw, ttnn.bfloat16),
            "cond_b": self._rep(cb, ttnn.bfloat16),
            "final_n": self._rep(fn, ttnn.bfloat16),
            "blocks": blocks,
        }
        print(
            f"[h3-fast] loaded TP={tp} BF16 TokenRefiner ({TOKEN_REFINER_NUM_LAYERS} blocks) in "
            f"{time.perf_counter() - t0:.2f}s",
            flush=True,
        )

    def refine_text(self, x_torch: torch.Tensor) -> torch.Tensor:
        """Run condition_proj + 2-layer TokenRefiner on Cards 0,1 (BF16 HiFi4+fp32acc, bucketed cu_window_seqlens)."""
        if not self.tr_w:
            raise RuntimeError("card TokenRefiner weights are not loaded")
        x2d = x_torch[0] if x_torch.ndim == 3 else x_torch
        if x2d.ndim != 2 or int(x2d.shape[-1]) != TOKEN_REFINER_TEXT_DIM:
            raise ValueError(f"refine_text expects [L, {TOKEN_REFINER_TEXT_DIM}], got {tuple(x_torch.shape)}")
        seq_l = int(x2d.shape[0])
        if seq_l == 0:
            return torch.empty((0, HID), dtype=torch.bfloat16)
        # Bucket padded sequence length so all prompts in a size tier share one cached program (0 ms JIT compile).
        # Strictly l_pad > seq_l ensures cu_window_seqlens=[0, seq_l, l_pad] always has 2 non-empty windows.
        l_pad = next(
            (b for b in TOKEN_REFINER_BUCKETS if b > seq_l),
            _align_up(seq_l + 1, self.tp * TILE),
        )
        l_half = l_pad // self.tp

        x_pad = torch.zeros((1, 1, l_pad, TOKEN_REFINER_TEXT_DIM), dtype=torch.bfloat16)
        x_pad[0, 0, :seq_l] = x2d.detach().cpu().to(torch.bfloat16)
        x_in: ttnn.Tensor | None = None
        x_sp: ttnn.Tensor | None = None
        cu_t: ttnn.Tensor | None = None
        out_sp: ttnn.Tensor | None = None
        out_rm: ttnn.Tensor | None = None
        h1_sp = h1 = qkv = q_1 = k_1 = v_1 = q_h = k_h = v_h = q_n = k_n = at_h = at = at_p = at_rs = None
        h2_sp = h2 = f1 = f2 = f2_rs = None

        def _safe_dealloc(t: ttnn.Tensor | None) -> None:
            if t is not None:
                try:
                    if not hasattr(t, "is_allocated") or t.is_allocated():
                        ttnn.deallocate(t)
                except Exception:
                    pass

        try:
            x_in = ttnn.from_torch(
                x_pad,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                mesh_mapper=self._row_shard_mapper(),
            )
            x_sp = ttnn.linear(
                x_in,
                self.tr_w["cond_w"],
                bias=self.tr_w["cond_b"],
                dtype=ttnn.bfloat16,
                compute_kernel_config=self.ck_hifi4,
            )
            _safe_dealloc(x_in)
            x_in = None

            cu_t = ttnn.from_torch(
                torch.tensor([0, seq_l, l_pad], dtype=torch.int32),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
            pc_tr = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=self.grid,
                q_chunk_size=TOKEN_REFINER_SDPA_CHUNK,
                k_chunk_size=TOKEN_REFINER_SDPA_CHUNK,
                exp_approx_mode=False,
            )
            hd_c = self.hd_c
            use_split = hasattr(ttnn.experimental, "minimal_matmul_split")

            for b in self.tr_w["blocks"]:
                h1_sp = ttnn.rms_norm(x_sp, weight=b["n1"], epsilon=EPS, compute_kernel_config=self.ck_hifi4)
                h1 = self._all_gather_sp(h1_sp)
                _safe_dealloc(h1_sp)
                h1_sp = None

                if use_split:
                    q_1, k_1, v_1 = ttnn.experimental.minimal_matmul_split(
                        h1, b["qkv"], chunks=QKV_CHUNKS, dim=-1, dtype=ttnn.bfloat16, compute_kernel_config=self.ck_hifi4
                    )
                    self._release_ag(h1)
                    h1 = None
                else:
                    qkv = ttnn.experimental.minimal_matmul(
                        h1, b["qkv"], dtype=ttnn.bfloat16, compute_kernel_config=self.ck_hifi4
                    )
                    self._release_ag(h1)
                    h1 = None
                    q_1 = ttnn.slice(qkv, (0, 0, 0, 0), (1, 1, l_pad, hd_c))
                    k_1 = ttnn.slice(qkv, (0, 0, 0, hd_c), (1, 1, l_pad, 2 * hd_c))
                    v_1 = ttnn.slice(qkv, (0, 0, 0, 2 * hd_c), (1, 1, l_pad, QKV_CHUNKS * hd_c))
                    _safe_dealloc(qkv)
                    qkv = None

                q_h, _, _ = ttnn.experimental.nlp_create_qkv_heads(
                    q_1, num_heads=self.hc, num_kv_heads=0, transpose_k_heads=False, memory_config=ttnn.DRAM_MEMORY_CONFIG
                )
                _safe_dealloc(q_1)
                q_1 = None
                k_h, _, _ = ttnn.experimental.nlp_create_qkv_heads(
                    k_1, num_heads=self.hc, num_kv_heads=0, transpose_k_heads=False, memory_config=ttnn.DRAM_MEMORY_CONFIG
                )
                _safe_dealloc(k_1)
                k_1 = None
                v_h, _, _ = ttnn.experimental.nlp_create_qkv_heads(
                    v_1, num_heads=self.hc, num_kv_heads=0, transpose_k_heads=False, memory_config=ttnn.DRAM_MEMORY_CONFIG
                )
                _safe_dealloc(v_1)
                v_1 = None

                q_n = ttnn.rms_norm(q_h, weight=b["qn"], epsilon=EPS, compute_kernel_config=self.ck_hifi4)
                _safe_dealloc(q_h)
                q_h = None
                k_n = ttnn.rms_norm(k_h, weight=b["kn"], epsilon=EPS, compute_kernel_config=self.ck_hifi4)
                _safe_dealloc(k_h)
                k_h = None

                try:
                    at = ttnn.transformer.scaled_dot_product_attention(
                        q_n, k_n, v_h, is_causal=False, cu_window_seqlens=cu_t,
                        program_config=pc_tr, compute_kernel_config=self.ck_hifi4,
                        output_concat_heads=True,
                    )
                except TypeError:
                    at_h = ttnn.transformer.scaled_dot_product_attention(
                        q_n, k_n, v_h, is_causal=False, cu_window_seqlens=cu_t,
                        program_config=pc_tr, compute_kernel_config=self.ck_hifi4,
                    )
                    at = ttnn.experimental.nlp_concat_heads(at_h, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    _safe_dealloc(at_h)
                    at_h = None
                _safe_dealloc(q_n)
                _safe_dealloc(k_n)
                _safe_dealloc(v_h)
                q_n = k_n = v_h = None

                at_p = ttnn.experimental.minimal_matmul(
                    at, b["out"], dtype=ttnn.bfloat16, compute_kernel_config=self.ck_hifi4
                )
                _safe_dealloc(at)
                at = None
                at_rs = ttnn.reduce_scatter(at_p, 2, cluster_axis=1, num_links=self.rs_num_links)
                _safe_dealloc(at_p)
                at_p = None

                y_sp = ttnn.add(x_sp, at_rs)
                _safe_dealloc(x_sp)
                _safe_dealloc(at_rs)
                at_rs = None
                x_sp = y_sp

                h2_sp = ttnn.rms_norm(x_sp, weight=b["n2"], epsilon=EPS, compute_kernel_config=self.ck_hifi4)
                h2 = self._all_gather_sp(h2_sp)
                _safe_dealloc(h2_sp)
                h2_sp = None
                f1 = ttnn.experimental.minimal_matmul(
                    h2, b["fc1"], dtype=ttnn.bfloat16, compute_kernel_config=self.ck_hifi4, fuse_swiglu=True
                )
                self._release_ag(h2)
                h2 = None
                f2 = ttnn.experimental.minimal_matmul(
                    f1, b["fc2"], dtype=ttnn.bfloat16, compute_kernel_config=self.ck_hifi4
                )
                _safe_dealloc(f1)
                f1 = None
                f2_rs = ttnn.reduce_scatter(f2, 2, cluster_axis=1, num_links=self.rs_num_links)
                _safe_dealloc(f2)
                f2 = None

                z_sp = ttnn.add(x_sp, f2_rs)
                _safe_dealloc(x_sp)
                _safe_dealloc(f2_rs)
                f2_rs = None
                x_sp = z_sp

            out_sp = ttnn.rms_norm(x_sp, weight=self.tr_w["final_n"], epsilon=EPS, compute_kernel_config=self.ck_hifi4)
            if hasattr(ttnn, "untilize"):
                out_rm = ttnn.untilize(out_sp, use_multicore=True)
                _safe_dealloc(out_sp)
                out_sp = None
                read_t = out_rm
            else:
                read_t = out_sp
            ttnn.synchronize_device(self.mesh)
            devs = ttnn.get_device_tensors(read_t)
            n_need = min(len(devs), max(1, (seq_l + l_half - 1) // l_half))
            need_devs = devs[:n_need]
            pool = getattr(self, "_d2h_pool", None)
            if pool is not None and len(need_devs) > 1:
                parts = list(pool.map(lambda dt: ttnn.to_torch(dt).reshape(l_half, HID), need_devs))
            else:
                parts = [ttnn.to_torch(d).reshape(l_half, HID) for d in need_devs]
            return torch.cat(parts, dim=0)[:seq_l].contiguous()
        finally:
            if h1 is not None:
                self._release_ag(h1)
            if h2 is not None:
                self._release_ag(h2)
            for t in (
                x_in, x_sp, cu_t, out_sp, out_rm,
                h1_sp, qkv, q_1, k_1, v_1, q_h, k_h, v_h, q_n, k_n, at_h, at, at_p, at_rs,
                h2_sp, f1, f2, f2_rs,
            ):
                _safe_dealloc(t)

    def _detach_active_route_cache(self) -> None:
        tracked = {id(slot.get("routes")) for slot in getattr(self, "_route_caches", {}).values()}
        if id(self._route_cache) not in tracked:
            for t in self._route_cache.values():
                if t is not None and hasattr(t, "is_allocated") and t.is_allocated():
                    ttnn.deallocate(t)
            self._route_cache.clear()
        self._route_cache = {}
        self._route_cache_key = None

    def _free_route_cache(self) -> None:
        rc = getattr(self, "_route_cache", None)
        if isinstance(rc, dict):
            for t in rc.values():
                if t is not None and hasattr(t, "is_allocated") and t.is_allocated():
                    ttnn.deallocate(t)
            rc.clear()
        for slot in getattr(self, "_route_caches", {}).values():
            for t in slot.get("routes", {}).values():
                if t is not None and hasattr(t, "is_allocated") and t.is_allocated():
                    ttnn.deallocate(t)
            slot.get("routes", {}).clear()
        if hasattr(self, "_route_caches"):
            self._route_caches.clear()
        self._route_cache_key = None
        self._route_step_idx = 0

    def _rebuild_sparse_plan(self) -> None:
        if self.S <= 0:
            self.sparse_plan = None
            return
        kinds_match = self.oc_kinds if (self.oc_kinds and self.oc_kinds[-1][1] == self.S) else None
        meta_match = self.oc_ref_meta if kinds_match is not None else None
        use_tp4_geom = self.use_sparse_sq512 and self.tp >= 4 and self.S >= SPARSE_GROUP_MIN_SEQ
        self.sparse_plan = build_multiref_route_plan(
            self.S,
            self.S_pad,
            kinds=kinds_match,
            mod_segments=self._last_mod_segments,
            ref_meta=meta_match,
            k_override=self.sparse_k_override,
            is_hi=(self.profile == "bfp8_sparse_hi"),
            sq_blk_tiles=SPARSE_Q_BLK_TILES_TP4 if use_tp4_geom else SPARSE_Q_BLK_TILES,
            group_max=SPARSE_GROUP_MAX_TP4 if use_tp4_geom else SPARSE_GROUP_MAX,
            tp4_fast=(self.tp >= 4 and self.S >= SPARSE_GROUP_MIN_SEQ),
            image_mode=(not self.audio_enabled),
        )
        self.sparse_f_lo = int(self.sparse_plan["f_lo"])
        self.sparse_f_hi = int(self.sparse_plan["f_hi"])

    def set_oncard(self, info: dict, s_expect: int) -> None:
        if self.oc_level == "off":
            raise ValueError("server started with --oncard off")
        kinds = oncard_kinds(info["kinds"], s_expect, audio_enabled=self.audio_enabled)
        finals = info["final"]
        v_seg = tuple(int(x) for x in finals[0])
        if self.audio_enabled:
            a_seg = tuple(int(x) for x in finals[1])
            if (v_seg[0], v_seg[1]) != kinds[-1][:2] or (a_seg[0], a_seg[1]) != kinds[-2][:2]:
                raise ValueError(f"oncard: final segs {v_seg} / {a_seg} disagree with layout tail {kinds[-2:]}")
        else:
            a_seg = None
            if (v_seg[0], v_seg[1]) != kinds[-1][:2]:
                raise ValueError(f"oncard: final seg {v_seg} disagrees with layout tail {kinds[-1]}")
        self.oc_kinds, self.oc_vseg, self.oc_aseg = kinds, v_seg, a_seg
        raw_meta = info.get("ref_meta")
        self.oc_ref_meta = list(raw_meta) if isinstance(raw_meta, list) else None
        self._free_route_cache()
        self._rebuild_sparse_plan()

    def _ensure_out_lofi(self) -> None:
        """Load 1.0525x scale-compensated out_proj weights for middle LoFi SDPA blocks (zero runtime cost)."""
        if self._out_lofi_loaded or not self.is_bfp8:
            return
        t0 = time.perf_counter()
        tp, hd_c = self.tp, self.hd_c
        n_loaded = 0
        active_rt_lora = getattr(self, "_active_lora_path", "")
        active_rt_scale = float(getattr(self, "_active_lora_scale", 1.0))
        rt_lora_ctx = None
        rt_hdr_ctx = None
        try:
            if self.lora is None and active_rt_lora:
                import h18_lora_merge as _h18

                rt_hdr_ctx = _h18.SafeHeader(self.ckpt)
                rt_lora_ctx = _h18.TurboLoRA(active_rt_lora, active_rt_scale, target=rt_hdr_ctx)
            for i in range(self.nblocks):
                if self.lofi_sdpa_start <= i <= self.lofi_sdpa_end:
                    if rt_lora_ctx is not None:
                        full_k = f"blocks.{i}.attn.out_proj.weight"
                        base_w = self.st.get(full_k).float()
                        delta = rt_lora_ctx.delta_for(full_k)
                        wo_merged = (base_w + delta).to(torch.bfloat16).float() if delta is not None else base_w
                        wo = wo_merged * LOFI_SDPA_SCALE_COMP
                    else:
                        wo = self._w_getter(f"blocks.{i}.")("attn.out_proj.weight").float() * LOFI_SDPA_SCALE_COMP
                    out_parts = [wo[:, c * hd_c : (c + 1) * hd_c].t().contiguous() for c in range(tp)]
                    self.W[i]["out_lofi"] = self._shard(out_parts, self.w_dt)
                    n_loaded += 1
        finally:
            if rt_lora_ctx is not None:
                rt_lora_ctx.close()
            if rt_hdr_ctx is not None:
                rt_hdr_ctx.close()
        self._out_lofi_loaded = True
        if hasattr(self, "_ckpt_host_bundles"):
            self._ckpt_host_bundles.clear()
        if hasattr(self, "_lora_host_bundles"):
            self._lora_host_bundles.clear()
        if self.verbose:
            print(
                f"  [h3-fast] loaded {n_loaded} scale-compensated ({LOFI_SDPA_SCALE_COMP}x) out_lofi weights "
                f"for blks {self.lofi_sdpa_start}..{self.lofi_sdpa_end} in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    def _use_hifi4_mm(self) -> bool:
        """Return True when DiT matmuls should use HiFi4 + fp32_dest_acc_en=True."""
        return (self.profile in HIFI4_PROFILES) or (
            self.profile in PRISTINE_PROFILES and bool(getattr(self, "pristine_hifi4", False))
        )

    def _qkv_dtype(self):
        """Return QKV activation dtype (BF16 only when BF16-weight profile + H6_PRISTINE_BF16_QKV=1)."""
        return (
            ttnn.bfloat16
            if (self.profile in BF16_WEIGHT_PROFILES and bool(getattr(self, "pristine_bf16_qkv", False)))
            else ttnn.bfloat8_b
        )

    def set_profile(
        self,
        profile: str,
        *,
        late_sigma: float = DEFAULT_LATE_REFINE_SIGMA,
        late_mode: str = DEFAULT_LATE_REFINE_MODE,
    ) -> None:
        if profile not in PROFILES:
            raise ValueError(f"Supported profiles: {PROFILES}, got {profile!r}")
        ls = float(late_sigma)
        if not (0.0 <= ls <= 1.0):
            raise ValueError(f"late_sigma must be in [0.0, 1.0], got {late_sigma!r}")
        if late_mode not in LATE_REFINE_MODES:
            raise ValueError(f"Supported late_mode values: {LATE_REFINE_MODES}, got {late_mode!r}")
        if (profile in BF16_WEIGHT_PROFILES) != (self.profile in BF16_WEIGHT_PROFILES):
            raise ValueError(
                f"Cannot runtime-switch {self.profile!r} -> {profile!r} (different weight dtype); "
                "relaunch server with --profile"
            )
        self.late_refine_sigma = ls
        self.late_refine_mode = late_mode
        clear_env_hifi4 = (profile not in HIFI4_PROFILES) and bool(getattr(self, "pristine_hifi4", False))
        if profile == self.profile and not clear_env_hifi4:
            return
        if clear_env_hifi4:
            self.pristine_hifi4 = False
        if profile == "bfp8_turbo":
            self._ensure_out_lofi()
        self.release_traces()
        self.profile = profile
        self._free_route_cache()
        self._rebuild_sparse_plan()

    def _rep(self, t: torch.Tensor, dt: ttnn.DataType = ttnn.bfloat16) -> ttnn.Tensor:
        tt = ttnn.from_torch(
            t.to(torch.bfloat16) if dt != ttnn.float32 else t.float(),
            dtype=ttnn.bfloat16 if dt == ttnn.bfloat8_b else dt,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        if dt == ttnn.bfloat8_b:
            try:
                return ttnn.typecast(tt, ttnn.bfloat8_b)
            finally:
                try:
                    if not hasattr(tt, "is_allocated") or tt.is_allocated():
                        ttnn.deallocate(tt)
                except Exception:
                    pass
        return tt

    def _shard(self, parts: list[torch.Tensor], dt: ttnn.DataType = ttnn.bfloat16) -> ttnn.Tensor:
        tt = ttnn.from_torch(
            torch.stack([p.to(torch.bfloat16) for p in parts], dim=0),
            dtype=ttnn.bfloat16 if dt == ttnn.bfloat8_b else dt,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
        )
        if dt == ttnn.bfloat8_b:
            try:
                return ttnn.typecast(tt, ttnn.bfloat8_b)
            finally:
                try:
                    if not hasattr(tt, "is_allocated") or tt.is_allocated():
                        ttnn.deallocate(tt)
                except Exception:
                    pass
        return tt

    def _w_getter(self, prefix: str):
        if self.lora is None:
            return lambda n: self.st.get(prefix + n)

        def _get(n: str) -> torch.Tensor:
            t = self.st.get(prefix + n).float()
            d = self.lora.delta_for(prefix + n)
            if d is None:
                return t
            self.lora_applied += 1
            return (t + d).to(torch.bfloat16)

        return _get

    def _load_blocks(self) -> None:
        t0 = time.perf_counter()
        perm = rope_channel_permutation(HDIM, ROT)
        if getattr(self, "use_halfsplit_rope", False):
            perm = perm[halfsplit_head_perm(HDIM)]
        tp, hd_c, ffn_c = self.tp, self.hd_c, self.ffn_c

        for i in range(self.nblocks):
            prefix = f"blocks.{i}."
            g = self._w_getter(prefix)

            # Permute Q and K rotary channels at load time so fused RoPE is an exact identity on q.k
            wq, wk, wv = g("attn.qkv_proj.weight").split(INNER, dim=0)
            wq_p = wq.view(HEADS, HDIM, HID).index_select(1, perm).reshape(INNER, HID)
            wk_p = wk.view(HEADS, HDIM, HID).index_select(1, perm).reshape(INNER, HID)
            qkv_parts = [
                torch.cat(
                    [
                        wq_p[c * hd_c : (c + 1) * hd_c],
                        wk_p[c * hd_c : (c + 1) * hd_c],
                        wv[c * hd_c : (c + 1) * hd_c],
                    ],
                    dim=0,
                )
                .t()
                .contiguous()
                for c in range(tp)
            ]

            wo = g("attn.out_proj.weight")
            out_parts = [wo[:, c * hd_c : (c + 1) * hd_c].t().contiguous() for c in range(tp)]

            # H3 safetensors stores mlp.fc1 as [gate | up]; interleave tile pairs [gate_t0, up_t0, ...]
            wg, wu = g("mlp.fc1.weight").split(FFN, dim=0)
            fc1_parts = [
                prepare_for_fused_swiglu(
                    torch.cat([wg[c * ffn_c : (c + 1) * ffn_c], wu[c * ffn_c : (c + 1) * ffn_c]], dim=0)
                    .t()
                    .contiguous(),
                    ndev=1,
                    gate_is_first=True,
                )
                for c in range(tp)
            ]

            wf2 = g("mlp.fc2.weight")
            fc2_parts = [wf2[:, c * ffn_c : (c + 1) * ffn_c].t().contiguous() for c in range(tp)]

            n1 = g("norm1.weight").float().clone()
            n2 = g("norm2.weight").float().clone()
            qn_vec = g("attn.q_norm.weight").float()[perm]
            kn_vec = g("attn.k_norm.weight").float()[perm]
            qn_p = qn_vec.repeat(self.hc).reshape(1, 1, 1, hd_c)
            kn_p = kn_vec.repeat(self.hc).reshape(1, 1, 1, hd_c)
            qn_32 = qn_vec.reshape(1, 1, 1, HDIM).expand(1, 1, TILE, HDIM).contiguous()
            kn_32 = kn_vec.reshape(1, 1, 1, HDIM).expand(1, 1, TILE, HDIM).contiguous()

            self.norm1_host.append(n1)
            self.norm2_host.append(n2)
            self.adaln.append(
                (g("adaln_proj.linear.weight").float().clone(), g("adaln_proj.linear.bias").float().clone())
            )
            self.W.append(
                {
                    "n1": self._rep(n1.reshape(1, 1, 1, HID), ttnn.bfloat16),
                    "n2": self._rep(n2.reshape(1, 1, 1, HID), ttnn.bfloat16),
                    "qn": self._rep(qn_p, ttnn.bfloat16),
                    "kn": self._rep(kn_p, ttnn.bfloat16),
                    "qn32": self._rep(qn_32, ttnn.bfloat16),
                    "kn32": self._rep(kn_32, ttnn.bfloat16),
                    "qkv": self._shard(qkv_parts, self.w_dt),
                    "out": self._shard(out_parts, self.w_dt),
                    "fc1": self._shard(fc1_parts, self.w_dt),
                    "fc2": self._shard(fc2_parts, self.w_dt),
                }
            )
            if self.verbose and (i + 1) % PROGRESS_LOG_STEP == 0:
                print(
                    f"  [h3-fast] resident: {i + 1}/{self.nblocks} blocks "
                    f"({self.profile}, {time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
        if self.adaln and len(self.adaln) == self.nblocks:
            self._adaln_w_all = torch.cat([w for w, _ in self.adaln], dim=0).contiguous()
            self._adaln_b_all = torch.cat([b for _, b in self.adaln], dim=0).contiguous()
            self._norm1_stack = torch.stack(self.norm1_host, dim=0).unsqueeze(1).contiguous()
            self._norm2_stack = torch.stack(self.norm2_host, dim=0).unsqueeze(1).contiguous()
            if int(self.adaln[0][0].shape[-1]) == ADALN_IN_DIM:
                self._adaln_wb_fold_t = build_adaln_prefolded_cpu_weight(
                    self.adaln, self.norm1_host, self.norm2_host, hid=HID
                )
        if self.profile == "bfp8_turbo" or getattr(self, "image_lofi_mid_sdpa", False):
            self._ensure_out_lofi()

    def _free_ctx_entry(self, entry: dict) -> None:
        seen_ids: set[int] = set()
        for attr in ("exp_onehot_sp", "tmap_tt", "mix_rows_tt", "sel_sp", "cos_tt", "sin_tt", "cos_pad_tt", "sin_pad_tt", "bookend_zeros_at"):
            t = entry.get(attr)
            if t is not None and id(t) not in seen_ids:
                seen_ids.add(id(t))
                ttnn.deallocate(t)

    def _free_ctx_tensors(self) -> None:
        self.release_traces()
        self._free_route_cache()
        for entry in self._ctx_cache.values():
            self._free_ctx_entry(entry)
        self._ctx_cache.clear()
        self._sig = None
        for attr in ("exp_onehot_sp", "tmap_tt", "mix_rows_tt", "rle_pair", "sel_sp", "cos_tt", "sin_tt", "cos_pad_tt", "sin_pad_tt", "bookend_zeros_at"):
            setattr(self, attr, None)
        for buf in self._ag_bufs.values():
            ttnn.deallocate(buf)
        self._ag_bufs.clear()
        for slot_list in getattr(self, "_rs_bufs", {}).values():
            for ib, ob, pb in slot_list:
                ttnn.deallocate(ib)
                ttnn.deallocate(ob)
                ttnn.deallocate(pb)
        if hasattr(self, "_rs_bufs"):
            self._rs_bufs.clear()
        for t in getattr(self, "_mod_dev_cache", {}).values():
            ttnn.deallocate(t)
        if hasattr(self, "_mod_dev_cache"):
            self._mod_dev_cache.clear()
        for t in getattr(self, "_mod_rm_dev_cache", {}).values():
            ttnn.deallocate(t)
        if hasattr(self, "_mod_rm_dev_cache"):
            self._mod_rm_dev_cache.clear()
        for t in getattr(self, "_txt_sp_cache", {}).values():
            ttnn.deallocate(t)
        if hasattr(self, "_txt_sp_cache"):
            self._txt_sp_cache.clear()

    def _apply_ctx_entry(self, entry: dict) -> None:
        for k, v in entry.items():
            setattr(self, k, v)

    def set_context(
        self,
        rope_table: torch.Tensor | None,
        mod_segments: list[tuple[int, int, int]],
        n_rows: int,
        S: int,
        rope_hash: str = "",
    ) -> None:
        rhash = str(rope_hash or "")
        if not rhash and rope_table is not None:
            rhash = rope_sig_from_tensor("rt", rope_table)
        sig = (int(S), int(n_rows), tuple((int(a), int(b), int(r)) for a, b, r in mod_segments), rhash)
        if sig == self._sig:
            return
        if getattr(self, "_step_traces", None):
            self.release_traces()
        if sig in self._ctx_cache:
            entry = self._ctx_cache.pop(sig)
            self._ctx_cache[sig] = entry
            self._sig = sig
            self._detach_active_route_cache()
            self._apply_ctx_entry(entry)
            self._rebuild_sparse_plan()
            return
        if rope_table is None:
            raise ValueError(f"ctx cache miss for sig S={S}, n_rows={n_rows}, rope_hash={rhash!r} with rope_table=None")
        self._free_route_cache()
        while len(self._ctx_cache) >= CTX_CACHE_MAX:
            _old_sig, old_entry = next(iter(self._ctx_cache.items()))
            del self._ctx_cache[_old_sig]
            self._free_ctx_entry(old_entry)

        S = int(S)
        n_rows = int(n_rows)
        s_tile = _align_up(S, TILE)
        s_pad = _align_up(S, self.tp * TILE)
        s_half = s_pad // self.tp
        # Reserve row `n_rows` as an all-zero modulation slot for padding rows [S..S_pad).
        # Keeping pad rows identically 0.0 across all 50 blocks unlocks 64-aligned S_pad LoFi SDPA
        # for 100% of prompt lengths at zero runtime cost.
        eff_rows = n_rows + 1 if s_pad > S else n_rows
        npad = _align_up(max(1, eff_rows), TILE)

        # Validate mod_segments bounds before allocating any device tensors.
        norm_segs: list[tuple[int, int, int]] = []
        for a, b, row_id in mod_segments:
            ai, bi, ri = int(a), int(b), int(row_id)
            if ai < 0 or bi < ai or bi > s_pad or ri < 0 or ri >= npad:
                raise ValueError(
                    f"set_context mod_segment ({ai}, {bi}, {ri}) out of bounds for S_pad={s_pad}, npad={npad}"
                )
            norm_segs.append((ai, bi, ri))

        staged_devs: list[ttnn.Tensor] = []

        def _track(t: ttnn.Tensor | None) -> ttnn.Tensor | None:
            if t is not None:
                staged_devs.append(t)
            return t

        try:
            # Interleaved FP32 RoPE tables at S_tile (and S_pad when S_pad > S_tile for 64-aligned LoFi SDPA)
            r = rope_table.float()
            c_base = r[0, :, 0, :, 0, 0]  # [S, HALF]
            s_base = r[0, :, 0, :, 1, 0]  # [S, HALF]
            c_raw = (
                torch.cat([c_base, torch.ones(s_tile - S, HALF, dtype=c_base.dtype)], dim=0)
                if s_tile > S
                else c_base
            )
            s_raw = (
                torch.cat([s_base, torch.zeros(s_tile - S, HALF, dtype=s_base.dtype)], dim=0)
                if s_tile > S
                else s_base
            )
            cos_int, sin_int = prepare_rope_tables(
                torch.cat([c_raw, c_raw], dim=-1),
                torch.cat([s_raw, s_raw], dim=-1),
                HDIM,
            )
            if getattr(self, "use_halfsplit_rope", False):
                cos_int, sin_int = to_halfsplit_rope(cos_int, sin_int)
            cos_tt = _track(self._rep(cos_int.reshape(1, 1, s_tile, HDIM), ttnn.float32))
            sin_tt = _track(self._rep(sin_int.reshape(1, 1, s_tile, HDIM), ttnn.float32))
            if s_pad > s_tile:
                c_pad = torch.cat([c_base, torch.ones(s_pad - S, HALF, dtype=c_base.dtype)], dim=0)
                s_pad_t = torch.cat([s_base, torch.zeros(s_pad - S, HALF, dtype=s_base.dtype)], dim=0)
                cos_p, sin_p = prepare_rope_tables(
                    torch.cat([c_pad, c_pad], dim=-1),
                    torch.cat([s_pad_t, s_pad_t], dim=-1),
                    HDIM,
                )
                if getattr(self, "use_halfsplit_rope", False):
                    cos_p, sin_p = to_halfsplit_rope(cos_p, sin_p)
                cos_pad_tt = _track(self._rep(cos_p.reshape(1, 1, s_pad, HDIM), ttnn.float32))
                sin_pad_tt = _track(self._rep(sin_p.reshape(1, 1, s_pad, HDIM), ttnn.float32))
            else:
                cos_pad_tt = cos_tt
                sin_pad_tt = sin_tt

            # Per-token AdaLN segment index array [S_pad] (padding rows [S..S_pad) -> all-zero row `n_rows`)
            adaln_idx = torch.full((s_pad,), n_rows if s_pad > S else 0, dtype=torch.int32)
            for ai, bi, ri in norm_segs:
                adaln_idx[ai:bi] = ri

            # One-hot selector sharded along rows for residual gate gathers (ga, gm) and fallback
            sel_host = torch.zeros(s_pad, npad, dtype=torch.bfloat16)
            sel_host[torch.arange(s_pad), adaln_idx.long()] = 1.0
            sel_sp = _track(
                ttnn.from_torch(
                    sel_host.reshape(1, 1, s_pad, npad),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.mesh,
                    mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=2),
                )
            )

            # Build tight SRAM tile-row remap + tiny on-device one-hot expander (avoids multi-GB CPU staging!)
            use_tilerow = False
            n_tilerows = 0
            n_mixed = 0
            exp_onehot_sp = None
            tmap_tt = None
            mix_rows_tt = None
            rle_pair = None
            try:
                tiles_idx = adaln_idx.reshape(self.tp, -1, TILE)
                actual_mixed = int((tiles_idx != tiles_idx[..., :1]).any(dim=-1).sum(dim=-1).max())
                if actual_mixed > DEFAULT_MAX_MIXED_TILES:
                    raise ValueError(f"{actual_mixed} mixed tiles > {DEFAULT_MAX_MIXED_TILES}")
                n_mixed = max(1, actual_mixed)
                tmap_h, exp_idx_h = tilerow_remap(
                    adaln_idx,
                    num_rows=eff_rows,
                    sp_factor=self.tp,
                    max_mixed_tiles=n_mixed,
                )
                n_tilerows = eff_rows + n_mixed
                exp_rows = n_tilerows * TILE
                exp_idx_2 = exp_idx_h.reshape(self.tp, exp_rows).long()
                exp_oh = torch.zeros(self.tp, 1, exp_rows, npad, dtype=torch.bfloat16)
                row_arange = torch.arange(exp_rows)
                for d in range(self.tp):
                    exp_oh[d, 0, row_arange, exp_idx_2[d]] = 1.0
                exp_onehot_sp = _track(
                    ttnn.from_torch(
                        exp_oh,
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=self.mesh,
                        mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
                    )
                )
                tmap_tt = _track(
                    ttnn.from_torch(
                        tmap_h.reshape(self.tp, 1, 1, -1),
                        dtype=ttnn.uint32,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=self.mesh,
                        mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
                    )
                )
                mix_rows_h = exp_idx_h.reshape(self.tp, n_tilerows, TILE)[:, eff_rows:, :].to(torch.int32).contiguous()
                mix_rows_tt = _track(
                    ttnn.from_torch(
                        mix_rows_h.reshape(self.tp, 1, n_mixed, TILE),
                        dtype=ttnn.uint32,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=self.mesh,
                        mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
                    )
                )
                if self.bh_kernels is not None:
                    rle_pair = self.bh_kernels.build_rle_rt(tmap_h.reshape(self.tp, -1).long())
                use_tilerow = True
            except ValueError as exc:
                if self.verbose:
                    print(f"[h3-fast] tilerow fallback to one-hot gather: {exc}", flush=True)

            qc, kc = _select_sdpa_chunks(S, self.sdpa_q_override, self.sdpa_k_override)
            bookend_zeros_at = (
                _track(
                    self._rep(torch.zeros(1, 1, s_pad - s_tile, self.hd_c, dtype=torch.bfloat16), self.w_dt)
                )
                if (s_pad > s_tile)
                else None
            )
            pc_sdpa = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=self.grid,
                q_chunk_size=qc,
                k_chunk_size=kc,
                exp_approx_mode=False,
            )
        except BaseException:
            for dev_t in reversed(staged_devs):
                try:
                    if not hasattr(dev_t, "is_allocated") or dev_t.is_allocated():
                        ttnn.deallocate(dev_t)
                except Exception:
                    pass
            raise

        # Atomic commit only after every device allocation succeeded.
        self.S = S
        self.S_tile = s_tile
        self.S_pad = s_pad
        self.S_half = s_half
        self.n_rows = n_rows
        self.npad = npad
        self.cos_tt = cos_tt
        self.sin_tt = sin_tt
        self.cos_pad_tt = cos_pad_tt
        self.sin_pad_tt = sin_pad_tt
        self.sel_sp = sel_sp
        self.use_tilerow = use_tilerow
        self.n_tilerows = n_tilerows
        self.eff_rows = eff_rows
        self.n_mixed = n_mixed
        self.exp_onehot_sp = exp_onehot_sp
        self.tmap_tt = tmap_tt
        self.mix_rows_tt = mix_rows_tt
        self.rle_pair = rle_pair
        self.sdpa_chunks = (qc, kc)
        self._last_mod_segments = norm_segs
        self._rebuild_sparse_plan()
        self.bookend_zeros_at = bookend_zeros_at
        self.pc_sdpa = pc_sdpa
        self._sig = sig
        self._ctx_cache[sig] = {
            "bookend_zeros_at": self.bookend_zeros_at,
            "S": self.S,
            "S_tile": self.S_tile,
            "S_pad": self.S_pad,
            "S_half": self.S_half,
            "n_rows": self.n_rows,
            "npad": self.npad,
            "_last_mod_segments": self._last_mod_segments,
            "sparse_f_lo": self.sparse_f_lo,
            "sparse_f_hi": self.sparse_f_hi,
            "use_tilerow": self.use_tilerow,
            "n_tilerows": self.n_tilerows,
            "eff_rows": self.eff_rows,
            "n_mixed": self.n_mixed,
            "exp_onehot_sp": self.exp_onehot_sp,
            "tmap_tt": self.tmap_tt,
            "mix_rows_tt": self.mix_rows_tt,
            "rle_pair": self.rle_pair,
            "sel_sp": self.sel_sp,
            "cos_tt": self.cos_tt,
            "sin_tt": self.sin_tt,
            "cos_pad_tt": self.cos_pad_tt,
            "sin_pad_tt": self.sin_pad_tt,
            "pc_sdpa": self.pc_sdpa,
            "sdpa_chunks": self.sdpa_chunks,
        }

    def _release_mod_dev(self, t: ttnn.Tensor | None) -> None:
        if t is None:
            return
        t_id = id(t)
        for cache_attr in ("_mod_dev_cache", "_mod_rm_dev_cache"):
            for cached in getattr(self, cache_attr, {}).values():
                if id(cached) == t_id:
                    return
        ttnn.deallocate(t)

    def _compute_mod_host_buf(self, t_f: torch.Tensor, *, stride_rows: int | None = None, rm_buf: bool = False) -> torch.Tensor:
        """Exact FP32->BF16 CPU AdaLN table build using contiguous pre-folded [9, nb*3*6*HID] GEMM."""
        nb = self.nblocks
        npad = self.npad if stride_rows is None else int(stride_rows)
        fold = self.use_tilerow
        tot_rows = nb * MOD_CHUNKS * npad
        buf_attr = "_mod_rm_host_buf" if rm_buf else "_mod_host_buf"
        prev_attr = "_mod_rm_buf_prev_avail" if rm_buf else "_mod_buf_prev_avail"
        all_buf = getattr(self, buf_attr, None)
        n_t = int(t_f.shape[0])
        n_avail = min(self.n_rows, n_t * MODALITY_NUM)
        if all_buf is None or all_buf.shape != (tot_rows, HID):
            with torch.inference_mode(False):
                all_buf = torch.zeros(tot_rows, HID, dtype=torch.bfloat16)
            setattr(self, buf_attr, all_buf)
            setattr(self, prev_attr, 0)
        elif getattr(self, prev_attr, npad) > n_avail:
            all_buf.view(nb, MOD_CHUNKS, npad, HID)[:, :, n_avail : getattr(self, prev_attr)].zero_()
        setattr(self, prev_attr, n_avail)

        w_fold = getattr(self, "_adaln_wb_fold_t", None)
        if fold and w_fold is not None and int(t_f.shape[-1]) == ADALN_IN_DIM:
            t_aug = torch.cat([t_f, torch.ones(n_t, 1, dtype=torch.float32)], dim=1)
            y = torch.mm(t_aug, w_fold).view(n_t, nb, MODALITY_NUM, MOD_CHUNKS, HID)
            y = y.permute(1, 3, 0, 2, 4).reshape(nb, MOD_CHUNKS, n_t * MODALITY_NUM, HID)[:, :, :n_avail]
            all_buf.view(nb, MOD_CHUNKS, npad, HID)[:, :, :n_avail].copy_(y)
            return all_buf

        w_all = getattr(self, "_adaln_w_all", None)
        b_all = getattr(self, "_adaln_b_all", None)
        if w_all is not None and b_all is not None:
            y = F.linear(t_f, w_all, b_all).view(n_t, nb, MODALITY_NUM, MOD_CHUNKS, HID)
            y = y.permute(1, 0, 2, 3, 4).reshape(nb, n_t * MODALITY_NUM, MOD_CHUNKS, HID)[:, :n_avail]
            buf_v = all_buf.view(nb, MOD_CHUNKS, npad, HID)
            buf_v[:, MOD_SH_MSA, :n_avail] = y[:, :, MOD_SH_MSA].to(torch.bfloat16)
            sc1 = 1.0 + y[:, :, MOD_SC_MSA]
            if fold:
                sc1 = sc1 * self._norm1_stack
            buf_v[:, MOD_SC_MSA, :n_avail] = sc1.to(torch.bfloat16)
            buf_v[:, MOD_GA_MSA, :n_avail] = y[:, :, MOD_GA_MSA].to(torch.bfloat16)
            buf_v[:, MOD_SH_MLP, :n_avail] = y[:, :, MOD_SH_MLP].to(torch.bfloat16)
            sc2 = 1.0 + y[:, :, MOD_SC_MLP]
            if fold:
                sc2 = sc2 * self._norm2_stack
            buf_v[:, MOD_SC_MLP, :n_avail] = sc2.to(torch.bfloat16)
            buf_v[:, MOD_GM_MLP, :n_avail] = y[:, :, MOD_GM_MLP].to(torch.bfloat16)
        else:
            for i in range(nb):
                ad_w, ad_b = self.adaln[i]
                chunks = (
                    F.linear(t_f, ad_w, ad_b)
                    .reshape(t_f.shape[0] * MODALITY_NUM, MOD_CHUNKS * HID)
                    .chunk(MOD_CHUNKS, dim=-1)
                )
                base = i * MOD_CHUNKS * npad
                all_buf[base + MOD_SH_MSA * npad : base + MOD_SH_MSA * npad + n_avail] = chunks[MOD_SH_MSA][:n_avail].to(torch.bfloat16)
                sc1 = 1.0 + chunks[MOD_SC_MSA][:n_avail]
                if fold:
                    sc1 = sc1 * self.norm1_host[i].unsqueeze(0)
                all_buf[base + MOD_SC_MSA * npad : base + MOD_SC_MSA * npad + n_avail] = sc1.to(torch.bfloat16)
                all_buf[base + MOD_GA_MSA * npad : base + MOD_GA_MSA * npad + n_avail] = chunks[MOD_GA_MSA][:n_avail].to(torch.bfloat16)
                all_buf[base + MOD_SH_MLP * npad : base + MOD_SH_MLP * npad + n_avail] = chunks[MOD_SH_MLP][:n_avail].to(torch.bfloat16)
                sc2 = 1.0 + chunks[MOD_SC_MLP][:n_avail]
                if fold:
                    sc2 = sc2 * self.norm2_host[i].unsqueeze(0)
                all_buf[base + MOD_SC_MLP * npad : base + MOD_SC_MLP * npad + n_avail] = sc2.to(torch.bfloat16)
                all_buf[base + MOD_GM_MLP * npad : base + MOD_GM_MLP * npad + n_avail] = chunks[MOD_GM_MLP][:n_avail].to(torch.bfloat16)
        return all_buf

    def _stage_step_mods_rm_blk0(self, t_emb: torch.Tensor) -> tuple[ttnn.Tensor, bool]:
        """Fast-path: return cached full 50-blk mod_dev (cached=True) OR stage only Block 0 [6*eff, HID] (~0.3ms)
        so Blocks 1..49 FP32 AdaLN GEMM overlaps behind Block 0 silicon execution."""
        nb, eff = self.nblocks, int(self.eff_rows)
        fold = self.use_tilerow
        t_f = t_emb.detach().cpu().float().contiguous()
        cache = getattr(self, "_mod_rm_dev_cache", None)
        ckey = (nb, eff, int(self.n_rows), bool(fold), t_f.shape, t_f.numpy().tobytes())
        if cache is not None and ckey in cache:
            mod_dev = cache.pop(ckey)
            cache[ckey] = mod_dev
            return mod_dev, True
        n_t = int(t_f.shape[0])
        n_avail = min(self.n_rows, n_t * MODALITY_NUM)
        blk0_buf = getattr(self, "_mod_rm_blk0_buf", None)
        if blk0_buf is None or blk0_buf.shape != (MOD_CHUNKS * eff, HID):
            with torch.inference_mode(False):
                blk0_buf = torch.zeros(MOD_CHUNKS * eff, HID, dtype=torch.bfloat16)
            self._mod_rm_blk0_buf = blk0_buf
        else:
            blk0_buf.zero_()
        w_fold = getattr(self, "_adaln_wb_fold_t", None)
        buf_v = blk0_buf.view(MOD_CHUNKS, eff, HID)
        if fold and w_fold is not None and int(t_f.shape[-1]) == ADALN_IN_DIM:
            t_aug = torch.cat([t_f, torch.ones(n_t, 1, dtype=torch.float32)], dim=1)
            w_blk0 = w_fold[:, : MODALITY_NUM * MOD_CHUNKS * HID]
            y0 = torch.mm(t_aug, w_blk0).view(n_t, MODALITY_NUM, MOD_CHUNKS, HID)
            y0 = y0.permute(2, 0, 1, 3).reshape(MOD_CHUNKS, n_t * MODALITY_NUM, HID)[:, :n_avail]
            buf_v[:, :n_avail].copy_(y0)
        else:
            ad_w, ad_b = self.adaln[0]
            chunks = F.linear(t_f, ad_w, ad_b).reshape(n_t * MODALITY_NUM, MOD_CHUNKS * HID).chunk(MOD_CHUNKS, dim=-1)
            buf_v[MOD_SH_MSA, :n_avail] = chunks[MOD_SH_MSA][:n_avail].to(torch.bfloat16)
            sc1 = 1.0 + chunks[MOD_SC_MSA][:n_avail]
            if fold:
                sc1 = sc1 * self.norm1_host[0].unsqueeze(0)
            buf_v[MOD_SC_MSA, :n_avail] = sc1.to(torch.bfloat16)
            buf_v[MOD_GA_MSA, :n_avail] = chunks[MOD_GA_MSA][:n_avail].to(torch.bfloat16)
            buf_v[MOD_SH_MLP, :n_avail] = chunks[MOD_SH_MLP][:n_avail].to(torch.bfloat16)
            sc2 = 1.0 + chunks[MOD_SC_MLP][:n_avail]
            if fold:
                sc2 = sc2 * self.norm2_host[0].unsqueeze(0)
            buf_v[MOD_SC_MLP, :n_avail] = sc2.to(torch.bfloat16)
            buf_v[MOD_GM_MLP, :n_avail] = chunks[MOD_GM_MLP][:n_avail].to(torch.bfloat16)
        want_shape = (1, 1, MOD_CHUNKS * eff, HID)
        prev_blk0 = getattr(self, "_mod_blk0_dev", None)
        can_reuse_blk0 = (
            prev_blk0 is not None
            and not getattr(self, "_step_traces", None)
            and hasattr(ttnn, "copy_host_to_device_tensor")
            and (not hasattr(prev_blk0, "is_allocated") or prev_blk0.is_allocated())
            and tuple(int(v) for v in prev_blk0.shape) == want_shape
            and getattr(prev_blk0, "dtype", None) == ttnn.bfloat16
            and getattr(prev_blk0, "layout", None) == ttnn.ROW_MAJOR_LAYOUT
        )
        if can_reuse_blk0:
            blk0_host = ttnn.from_torch(
                blk0_buf.reshape(want_shape),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
            ttnn.copy_host_to_device_tensor(blk0_host, prev_blk0)
            return prev_blk0, False
        if prev_blk0 is not None:
            try:
                if not hasattr(prev_blk0, "is_allocated") or prev_blk0.is_allocated():
                    ttnn.deallocate(prev_blk0)
            except Exception:
                pass
            self._mod_blk0_dev = None
        mod_blk0 = ttnn.from_torch(
            blk0_buf.reshape(want_shape),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        self._mod_blk0_dev = mod_blk0
        return mod_blk0, False

    def _stage_step_mods_rm(self, t_emb: torch.Tensor) -> ttnn.Tensor:
        """Compact ROW_MAJOR AdaLN staging [1, 1, nb*6*eff_rows, HID] (4.6x smaller PCIe H2D, 0.0 diff)."""
        nb, eff = self.nblocks, int(self.eff_rows)
        fold = self.use_tilerow
        t_f = t_emb.detach().cpu().float().contiguous()
        cache = getattr(self, "_mod_rm_dev_cache", None)
        ckey = (nb, eff, int(self.n_rows), bool(fold), t_f.shape, t_f.numpy().tobytes())
        if cache is not None and ckey in cache:
            mod_dev = cache.pop(ckey)
            cache[ckey] = mod_dev
            return mod_dev
        all_buf = self._compute_mod_host_buf(t_f, stride_rows=eff, rm_buf=True)
        want_shape = (1, 1, nb * MOD_CHUNKS * eff, HID)
        reused: ttnn.Tensor | None = None
        if cache is not None:
            while len(cache) >= MOD_DEV_CACHE_MAX:
                _old_k, old_t = next(iter(cache.items()))
                del cache[_old_k]
                if (
                    reused is None
                    and not getattr(self, "_step_traces", None)
                    and hasattr(ttnn, "copy_host_to_device_tensor")
                    and (not hasattr(old_t, "is_allocated") or old_t.is_allocated())
                    and tuple(int(v) for v in old_t.shape) == want_shape
                    and getattr(old_t, "dtype", None) == ttnn.bfloat16
                    and getattr(old_t, "layout", None) == ttnn.ROW_MAJOR_LAYOUT
                ):
                    reused = old_t
                else:
                    ttnn.deallocate(old_t)
        if reused is not None:
            mod_host = ttnn.from_torch(
                all_buf.reshape(want_shape),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
            ttnn.copy_host_to_device_tensor(mod_host, reused)
            mod_dev = reused
        else:
            mod_dev = ttnn.from_torch(
                all_buf.reshape(want_shape),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
        if cache is not None:
            cache[ckey] = mod_dev
        return mod_dev

    def _stage_step_mods(self, t_emb: torch.Tensor) -> ttnn.Tensor:
        """Compute/upload all 50 blocks' tiny [n_rows, HID] AdaLN tables with 2-entry device LRU cache (0.0 diff)."""
        nb, npad = self.nblocks, self.npad
        fold = self.use_tilerow
        t_f = t_emb.detach().cpu().float().contiguous()
        cache = getattr(self, "_mod_dev_cache", None)
        ckey = (nb, npad, int(self.n_rows), bool(fold), t_f.shape, t_f.numpy().tobytes())
        if cache is not None and ckey in cache:
            mod_dev = cache.pop(ckey)
            cache[ckey] = mod_dev
            return mod_dev

        tot_rows = nb * MOD_CHUNKS * npad
        all_buf = self._compute_mod_host_buf(t_f)
        mod_dev = self._rep(all_buf.reshape(1, 1, tot_rows, HID), ttnn.bfloat16)
        if cache is not None:
            while len(cache) >= MOD_DEV_CACHE_MAX:
                _old_k, old_t = next(iter(cache.items()))
                del cache[_old_k]
                ttnn.deallocate(old_t)
            cache[ckey] = mod_dev
        return mod_dev

    def _can_use_bh_fast(self, sigma_v: float | None = None) -> bool:
        if (
            getattr(self, "late_refine_mode", DEFAULT_LATE_REFINE_MODE) == "pristine"
            and should_use_late_refine(self.profile, sigma_v, getattr(self, "late_refine_sigma", 0.0))
        ):
            return False
        return (
            self.profile in BH_FAST_PROFILES
            and self.bh_kernels is not None
            and self.use_tilerow
            and self.rle_pair is not None
            and self.S_tile >= SMALL_M_THRESHOLD
        )

    def _can_use_rm_mod(self, *, sigma_v: float | None = None, mod_dev: ttnn.Tensor | None = None) -> bool:
        """Single source of truth for ROW_MAJOR mod staging and fused RM expansion (must agree across caller + kernel)."""
        if not self._can_use_bh_fast(sigma_v=sigma_v):
            return False
        if getattr(self, "mix_rows_tt", None) is None:
            return False
        bh = getattr(self, "bh_kernels", None)
        eff_r = int(getattr(self, "eff_rows", 0))
        n_mix = int(getattr(self, "n_mixed", 0))
        max_rm_eff = getattr(bh, "MOD_EXP_MAX_EFF_ROWS", DEFAULT_MAX_MIXED_TILES)
        max_rm_mix = getattr(bh, "FUSED_RM_MAX_MIXED_TILES", DEFAULT_MAX_MIXED_TILES)
        if not (0 < eff_r <= max_rm_eff and 0 < n_mix <= max_rm_mix):
            return False
        if mod_dev is not None and getattr(mod_dev, "layout", None) != ttnn.ROW_MAJOR_LAYOUT:
            return False
        return True

    def _row_shard_mapper(self):
        if self.use_hbw_ag and hasattr(ttnn, "ShardTensor2dMesh"):
            return ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=(1, self.tp), dims=(None, 2))
        return ttnn.ShardTensorToMesh(self.mesh, dim=2)

    def _release_ag(self, t: ttnn.Tensor) -> None:
        if t is None:
            return
        t_id = id(t)
        t_addr = t.buffer_address() if hasattr(t, "buffer_address") else None
        for buf in self._ag_bufs.values():
            if id(buf) == t_id or (t_addr is not None and hasattr(buf, "buffer_address") and buf.buffer_address() == t_addr):
                return
        ttnn.deallocate(t)

    def _release_rs(self, t: ttnn.Tensor) -> None:
        if t is None:
            return
        t_id = id(t)
        t_addr = t.buffer_address() if hasattr(t, "buffer_address") else None
        for slot_list in getattr(self, "_rs_bufs", {}).values():
            for _inter, out_b, _pen in slot_list:
                if id(out_b) == t_id or (
                    t_addr is not None and hasattr(out_b, "buffer_address") and out_b.buffer_address() == t_addr
                ):
                    return
        ttnn.deallocate(t)

    @staticmethod
    def _dealloc_rs_slots(slot_list) -> None:
        for ib, ob, pb in slot_list:
            ttnn.deallocate(ib)
            ttnn.deallocate(ob)
            ttnn.deallocate(pb)

    def evict_large_ccl_bufs(self, min_rows: int = SP_CCL_LARGE_RELEASE_ROWS) -> None:
        """Release large (>=min_rows) persistent SP AG/RS & route buffers on Video<->Image switch (keeps small Image shapes warm)."""
        thresh = int(min_rows)
        ag_bufs = getattr(self, "_ag_bufs", None)
        if ag_bufs:
            for k in [k for k in list(ag_bufs.keys()) if int(k[0][2]) >= thresh]:
                ttnn.deallocate(ag_bufs.pop(k))
        rs_bufs = getattr(self, "_rs_bufs", None)
        if rs_bufs:
            for k in [k for k in list(rs_bufs.keys()) if int(k[0][2]) >= thresh]:
                self._dealloc_rs_slots(rs_bufs.pop(k))
        route_caches = getattr(self, "_route_caches", None)
        if route_caches:
            for slot in route_caches.values():
                for t in slot.get("routes", {}).values():
                    ttnn.deallocate(t)
                slot["routes"].clear()
            route_caches.clear()
        self._route_cache = {}
        self._route_cache_key = None

    def warmup_synthetic_step(
        self,
        seq_len: int,
        *,
        image_mode: bool = False,
        num_refs: int = WARMUP_IMG_16REF_NUM_REFS,
        tokens_per_ref: int = WARMUP_IMG_16REF_TOKENS_PER_REF,
        target_tokens: int = WARMUP_IMG_TARGET_TOKENS,
    ) -> float:
        """Run one zero-input synthetic step to hydrate ttnn ProgramCache for a hero shape, then free all synthetic device state."""
        t0 = time.perf_counter()
        if callable(getattr(self, "release_traces", None)):
            self.release_traces()
        s_tot = int(seq_len)
        rope = torch.zeros(1, s_tot, 1, HALF, WARMUP_ROPE_MAT_DIM, WARMUP_ROPE_MAT_DIM, dtype=torch.float32)
        rope[..., 0, 0] = 1.0
        rope[..., 1, 1] = 1.0
        t_dim = int(self.adaln[0][0].shape[1])
        warmup_sig = None
        prev_sig = getattr(self, "_sig", None)
        ctx_cache_pre = getattr(self, "_ctx_cache", None)
        prev_ctx_entry = (
            ctx_cache_pre.get(prev_sig)
            if (prev_sig is not None and isinstance(ctx_cache_pre, dict))
            else None
        )
        prev_oc = (
            getattr(self, "oc_kinds", None),
            getattr(self, "oc_vseg", None),
            getattr(self, "oc_aseg", None),
            getattr(self, "oc_ref_meta", None),
        )
        prev_cache_keys: dict[str, set] = {}
        for cache_attr in ("_txt_sp_cache", "_mod_dev_cache", "_mod_rm_dev_cache"):
            cache_d = getattr(self, cache_attr, None)
            prev_cache_keys[cache_attr] = set(cache_d.keys()) if isinstance(cache_d, dict) else set()
        try:
            if image_mode:
                n_refs = max(0, int(num_refs))
                tok_per_ref = max(0, int(tokens_per_ref))
                ref_tot = n_refs * tok_per_ref
                n_vid = max(TILE, int(target_tokens))
                n_txt = max(TILE, s_tot - ref_tot - n_vid)
                s_tot = n_txt + ref_tot + n_vid
                if int(rope.shape[1]) != s_tot:
                    rope = torch.zeros(1, s_tot, 1, HALF, WARMUP_ROPE_MAT_DIM, WARMUP_ROPE_MAT_DIM, dtype=torch.float32)
                    rope[..., 0, 0] = 1.0
                    rope[..., 1, 1] = 1.0
                kinds: list[tuple[int, int, str]] = [(0, n_txt, "text")]
                pos = n_txt
                for _ in range(n_refs):
                    if tok_per_ref > 0:
                        kinds.append((pos, pos + tok_per_ref, "ref_img"))
                        pos += tok_per_ref
                va, vb = pos, pos + n_vid
                kinds.append((va, vb, "video"))
                if ref_tot > 0:
                    mod_segs = [(0, n_txt, 0), (n_txt, va, WARMUP_MOD_ROWS_PER_T), (va, vb, 0)]
                    n_rows = 2 * WARMUP_MOD_ROWS_PER_T
                    t_emb = torch.zeros(2, t_dim, dtype=torch.float32)
                else:
                    mod_segs = [(0, s_tot, 0)]
                    n_rows = WARMUP_MOD_ROWS_PER_T
                    t_emb = torch.zeros(1, t_dim, dtype=torch.float32)
                tag = f"warmup_img_{s_tot}_r{n_refs}"
                self.set_context(rope, mod_segs, n_rows, s_tot, rope_hash=tag)
                warmup_sig = getattr(self, "_sig", None)
                self.set_oncard({"kinds": kinds, "final": [[va, vb, 0]]}, s_tot)
                io_d = {
                    "txt": torch.zeros(n_txt, HID, dtype=torch.bfloat16),
                    "v": torch.zeros(ref_tot + n_vid, VIDEO_PATCH_DIM, dtype=torch.bfloat16),
                    "t_emb": t_emb,
                }
                self.run_io(io_d, "both", sigma_v=WARMUP_SIGMA_VAL, txt_key=tag)
            else:
                n_aud = WARMUP_VID_AUDIO_TOKENS if self.audio_enabled else 0
                n_vid = min(WARMUP_VID_TARGET_TOKENS, max(TILE, s_tot - n_aud - TILE))
                n_txt = max(TILE, s_tot - n_vid - n_aud)
                s_tot = n_txt + n_vid + n_aud
                if int(rope.shape[1]) != s_tot:
                    rope = torch.zeros(1, s_tot, 1, HALF, WARMUP_ROPE_MAT_DIM, WARMUP_ROPE_MAT_DIM, dtype=torch.float32)
                    rope[..., 0, 0] = 1.0
                    rope[..., 1, 1] = 1.0
                if n_aud > 0:
                    aa, ab = n_txt, n_txt + n_aud
                    va, vb = ab, ab + n_vid
                    kinds = [(0, n_txt, "text"), (aa, ab, "audio"), (va, vb, "video")]
                    final_segs = [[va, vb, 0], [aa, ab, 0]]
                else:
                    va, vb = n_txt, n_txt + n_vid
                    kinds = [(0, n_txt, "text"), (va, vb, "video")]
                    final_segs = [[va, vb, 0]]
                mod_segs = [(0, s_tot, 0)]
                n_rows = WARMUP_MOD_ROWS_PER_T
                t_emb = torch.zeros(1, t_dim, dtype=torch.float32)
                self.set_context(rope, mod_segs, n_rows, s_tot, rope_hash=f"warmup_vid_{s_tot}")
                warmup_sig = getattr(self, "_sig", None)
                self.set_oncard({"kinds": kinds, "final": final_segs}, s_tot)
                io_d = {
                    "txt": torch.zeros(n_txt, HID, dtype=torch.bfloat16),
                    "v": torch.zeros(n_vid, VIDEO_PATCH_DIM, dtype=torch.bfloat16),
                    "t_emb": t_emb,
                }
                if n_aud > 0:
                    pa_dim = int(self.oc_w["pa_w"].shape[1]) if "pa_w" in self.oc_w else VIDEO_PATCH_DIM
                    io_d["a"] = torch.zeros(n_aud, pa_dim, dtype=torch.bfloat16)
                self.run_io(io_d, "both", sigma_v=WARMUP_SIGMA_VAL, txt_key=f"warmup_vid_{s_tot}")
        finally:
            if callable(getattr(self, "release_traces", None)):
                self.release_traces()
            self.evict_large_ccl_bufs()
            if callable(getattr(self, "_free_route_cache", None)):
                self._free_route_cache()
            for cache_attr in ("_txt_sp_cache", "_mod_dev_cache", "_mod_rm_dev_cache"):
                cache_d = getattr(self, cache_attr, None)
                if isinstance(cache_d, dict):
                    keep_keys = prev_cache_keys.get(cache_attr, set()) if prev_sig is not None else set()
                    for k in list(cache_d.keys()):
                        if k in keep_keys:
                            continue
                        t = cache_d.pop(k, None)
                        if t is not None and hasattr(t, "is_allocated") and t.is_allocated():
                            ttnn.deallocate(t)
            ctx_cache = getattr(self, "_ctx_cache", None)
            if isinstance(ctx_cache, dict):
                dead_keys = [
                    k for k in list(ctx_cache.keys())
                    if k == warmup_sig
                    or (isinstance(k, tuple) and any(isinstance(x, str) and x.startswith("warmup_") for x in k))
                ]
                for k in dead_keys:
                    entry = ctx_cache.pop(k, None)
                    if entry is not None and callable(getattr(self, "_free_ctx_entry", None)):
                        self._free_ctx_entry(entry)
            if (
                prev_sig is not None
                and prev_ctx_entry is not None
                and isinstance(ctx_cache, dict)
                and prev_sig in ctx_cache
            ):
                self._sig = prev_sig
                if callable(getattr(self, "_apply_ctx_entry", None)):
                    self._apply_ctx_entry(prev_ctx_entry)
                self.oc_kinds, self.oc_vseg, self.oc_aseg, self.oc_ref_meta = prev_oc
                if callable(getattr(self, "_rebuild_sparse_plan", None)):
                    self._rebuild_sparse_plan()
            elif warmup_sig is not None and getattr(self, "_sig", None) == warmup_sig:
                self._sig = None
                self.S = 0
                self.oc_kinds = None
                self.oc_vseg = None
                self.oc_aseg = None
                self.oc_ref_meta = None
                self.sparse_plan = None
                for attr in (
                    "exp_onehot_sp",
                    "tmap_tt",
                    "mix_rows_tt",
                    "rle_pair",
                    "sel_sp",
                    "cos_tt",
                    "sin_tt",
                    "cos_pad_tt",
                    "sin_pad_tt",
                    "bookend_zeros_at",
                ):
                    setattr(self, attr, None)
        return time.perf_counter() - t0

    def _alloc_rs_slots(self, x_ref: ttnn.Tensor, out_shape: tuple[int, ...], dtype) -> list[tuple]:
        """Atomically allocate RS ping-pong triplets; synchronously deallocates any partial buffers on mid-loop OOM."""
        slot_list: list[tuple] = []
        try:
            for _ in range(RS_PINGPONG_DEPTH):
                ic_pair = ttnn.experimental.reduce_scatter_minimal_async_create_intermediate_buffer(
                    x_ref, 2, cluster_axis=1, topology=ttnn.Topology.Ring
                )
                try:
                    out_b = ttnn.empty(
                        out_shape,
                        dtype=dtype,
                        layout=ttnn.TILE_LAYOUT,
                        device=self.mesh,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                except BaseException:
                    ttnn.deallocate(ic_pair[0])
                    ttnn.deallocate(ic_pair[1])
                    raise
                slot_list.append((ic_pair[0], out_b, ic_pair[1]))
            ttnn.synchronize_device(self.mesh)
            return slot_list
        except BaseException:
            self._dealloc_rs_slots(slot_list)
            raise

    def _reduce_scatter_sp(self, x: ttnn.Tensor, slot: int = 0) -> ttnn.Tensor:
        if getattr(self, "use_fast_rs", False):
            in_shape = tuple(int(v) for v in x.shape)
            out_shape = (in_shape[0], in_shape[1], in_shape[2] // self.tp, in_shape[3])
            key = (in_shape, x.dtype)
            slot_list = self._rs_bufs.get(key)
            if slot_list is not None:
                # Refresh LRU insertion order so active shapes are never evicted ahead of stale ones
                del self._rs_bufs[key]
                self._rs_bufs[key] = slot_list
            else:
                _evict_sp_ccl_cache(
                    self._rs_bufs, RS_BUF_CACHE_MAX, SP_CCL_CACHE_MAX_TOTAL_ROWS, in_shape[2], self._dealloc_rs_slots
                )
                slot_list = self._alloc_rs_slots(x, out_shape, x.dtype)
                self._rs_bufs[key] = slot_list
            s_idx = slot % RS_PINGPONG_DEPTH
            inter_b, out_b, pen_b = slot_list[s_idx]
            return ttnn.experimental.reduce_scatter_minimal_async(
                x,
                dim=2,
                multi_device_global_semaphore=self._rs_sems[s_idx],
                barrier_semaphore=self._rs_bar_sems[s_idx],
                persistent_output_buffers=[inter_b, out_b, pen_b],
                num_links=self.rs_bfp8_links,
                topology=ttnn.Topology.Ring,
                cluster_axis=1,
                num_workers_per_link=RS_CONTIG_NUM_WORKERS,
                num_buffers_per_channel=RS_CONTIG_BUFFERS_PER_CHANNEL,
                chunks_per_sync=RS_CONTIG_CHUNKS_PER_SYNC,
            )
        return ttnn.reduce_scatter(x, 2, cluster_axis=1, num_links=self.rs_bfp8_links)

    def _all_gather_sp(self, x: ttnn.Tensor) -> ttnn.Tensor:
        if self.use_hbw_ag and hasattr(ttnn.experimental, "high_bw_all_gather"):
            out_shape = (int(x.shape[0]), int(x.shape[1]), int(x.shape[2]) * self.tp, int(x.shape[3]))
            key = (out_shape, x.dtype)
            buf = self._ag_bufs.get(key)
            if buf is not None:
                del self._ag_bufs[key]
                self._ag_bufs[key] = buf
            else:
                _evict_sp_ccl_cache(
                    self._ag_bufs, AG_BUF_CACHE_MAX, SP_CCL_CACHE_MAX_TOTAL_ROWS, out_shape[2], ttnn.deallocate
                )
                buf = ttnn.empty(
                    out_shape,
                    dtype=x.dtype,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.mesh,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                self._ag_bufs[key] = buf
            ttnn.experimental.high_bw_all_gather(
                x, 2, output_tensor=buf, cluster_axis=1, num_links=self.rs_bfp8_links
            )
            return buf
        if self.tp == 4:
            return ttnn.all_gather(x, 2, cluster_axis=1, num_links=self.rs_bfp8_links)
        return ttnn.all_gather(x, 2, cluster_axis=1)

    def _ensure_sp_ccl_bufs(self, s_pad: int) -> None:
        """Pre-warm persistent AG & RS Ring CCL buffers OUTSIDE begin_trace_capture (prevents Event Sync TT_FATAL)."""
        full_shape = (1, 1, int(s_pad), HID)
        ag_dt = self.w_dt
        rs_dt = ttnn.bfloat16 if self.profile in PRISTINE_PROFILES else ttnn.bfloat8_b
        ag_key = (full_shape, ag_dt)
        rs_key = (full_shape, rs_dt)
        if self.use_hbw_ag and hasattr(ttnn.experimental, "high_bw_all_gather"):
            buf = self._ag_bufs.get(ag_key)
            if buf is not None:
                del self._ag_bufs[ag_key]
                self._ag_bufs[ag_key] = buf
            else:
                _evict_sp_ccl_cache(
                    self._ag_bufs, AG_BUF_CACHE_MAX, SP_CCL_CACHE_MAX_TOTAL_ROWS, int(s_pad), ttnn.deallocate
                )
                self._ag_bufs[ag_key] = ttnn.empty(
                    full_shape,
                    dtype=ag_dt,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.mesh,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
        if getattr(self, "use_fast_rs", False):
            slot_list = self._rs_bufs.get(rs_key)
            if slot_list is not None:
                del self._rs_bufs[rs_key]
                self._rs_bufs[rs_key] = slot_list
            else:
                _evict_sp_ccl_cache(
                    self._rs_bufs, RS_BUF_CACHE_MAX, SP_CCL_CACHE_MAX_TOTAL_ROWS, int(s_pad), self._dealloc_rs_slots
                )
                x_tmp = ttnn.empty(
                    full_shape,
                    dtype=rs_dt,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.mesh,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                out_shape = (1, 1, int(s_pad) // self.tp, HID)
                try:
                    self._rs_bufs[rs_key] = self._alloc_rs_slots(x_tmp, out_shape, rs_dt)
                finally:
                    ttnn.deallocate(x_tmp)

    def _sdpa_compute_cfg(self):
        return self.ck_hifi2

    def _block(self, x_sp: ttnn.Tensor, i: int, mod_dev: ttnn.Tensor) -> ttnn.Tensor:
        w = self.W[i]
        S, S_tile, S_pad = self.S, self.S_tile, self.S_pad
        npad = self.npad
        ba = i * MOD_CHUNKS * npad
        use_small = S_tile < SMALL_M_THRESHOLD
        use_hifi4_mm = self._use_hifi4_mm()
        qkv_dt = self._qkv_dtype()
        ck_mm = self.ck_hifi4 if use_hifi4_mm else self.ck_hifi2
        if use_hifi4_mm:
            c_qkv = self.cfg_small_hifi4 if use_small else self.cfg_qkv_hifi4
            c_out = self.cfg_small_hifi4 if use_small else self.cfg_out_hifi4
            c_fc1 = self.cfg_small_hifi4 if use_small else self.cfg_fc1_hifi4
            c_fc2 = self.cfg_small_hifi4 if use_small else self.cfg_fc2_hifi4
        else:
            c_qkv = self.cfg_small if use_small else self.cfg_qkv
            c_out = self.cfg_small if use_small else self.cfg_out
            c_fc1 = self.cfg_small if use_small else self.cfg_fc1
            c_fc2 = self.cfg_small if use_small else self.cfg_fc2
        ck_sdpa = self._sdpa_compute_cfg()

        succeeded = False
        r_sh1 = r_sc1 = dw1 = db1 = sc = sh = rn = h_m = h = hf_pad = hf = None
        q_1 = k_1 = v_1 = q = k = v = v_h = at = at_in = at_p = at_pad = at_rs = None
        r_ga = ga = y = r_sh2 = r_sc2 = dw2 = db2 = sc2 = sh2 = rn2 = h2_m = h2 = hf2 = None
        f1 = f2 = f2_rs = r_gm = gm = None
        try:
            # 1. Pre-attention AdaLN + RMSNorm -> direct self.w_dt
            r_sh1 = ttnn.slice(mod_dev, (0, 0, ba + MOD_SH_MSA * npad, 0), (1, 1, ba + (MOD_SH_MSA + 1) * npad, HID))
            r_sc1 = ttnn.slice(mod_dev, (0, 0, ba + MOD_SC_MSA * npad, 0), (1, 1, ba + (MOD_SC_MSA + 1) * npad, HID))
            if self.use_tilerow:
                dw1 = ttnn.experimental.minimal_matmul(self.exp_onehot_sp, r_sc1, compute_kernel_config=self.ck_hifi2)
                db1 = ttnn.experimental.minimal_matmul(self.exp_onehot_sp, r_sh1, compute_kernel_config=self.ck_hifi2)
                ttnn.deallocate(r_sc1); r_sc1 = None
                ttnn.deallocate(r_sh1); r_sh1 = None
                h = ttnn.experimental.dit_fused_distributed_rmsnorm(
                    x_sp, None, self.mesh, [],
                    topology=ttnn.Topology.Linear, epsilon=EPS,
                    weight=dw1, bias=db1, affine_tile_row_map=self.tmap_tt,
                    dtype=self.w_dt, compute_kernel_config=self.ck_hifi4,
                )
                ttnn.deallocate(dw1); dw1 = None
                ttnn.deallocate(db1); db1 = None
            else:
                sc = ttnn.experimental.minimal_matmul(self.sel_sp, r_sc1, config=self.cfg_mod, compute_kernel_config=self.ck_hifi2)
                sh = ttnn.experimental.minimal_matmul(self.sel_sp, r_sh1, config=self.cfg_mod, compute_kernel_config=self.ck_hifi2)
                ttnn.deallocate(r_sc1); r_sc1 = None
                ttnn.deallocate(r_sh1); r_sh1 = None
                rn = ttnn.rms_norm(x_sp, weight=w["n1"], epsilon=EPS)
                h_m = ttnn.mul(rn, sc)
                ttnn.deallocate(rn); rn = None
                ttnn.deallocate(sc); sc = None
                h = ttnn.add(h_m, sh, dtype=self.w_dt)
                ttnn.deallocate(h_m); h_m = None
                ttnn.deallocate(sh); sh = None

            # 2. AG (BFP8 1.61ms / BF16 3.73ms) + exact S_tile slice (eliminates head-stride shift!)
            hf_pad = self._all_gather_sp(h)
            ttnn.deallocate(h); h = None
            if S_pad > S_tile:
                hf = ttnn.slice(hf_pad, (0, 0, 0, 0), (1, 1, S_tile, HID))
                self._release_ag(hf_pad); hf_pad = None
            else:
                hf = hf_pad
                hf_pad = None

            # 3. Fused QKV split3 (emits BF16 for dit_fused_distributed_rmsnorm)
            q_1, k_1, v_1 = ttnn.experimental.minimal_matmul_split(
                hf, w["qkv"], chunks=QKV_CHUNKS, dim=-1, config=c_qkv,
                dtype=ttnn.bfloat16, compute_kernel_config=ck_mm,
            )
            self._release_ag(hf); hf = None

            # 4. Fused per-head QK-norm + head-split + RoPE -> qkv_dt (BFP8 or BF16)
            if getattr(self, "use_halfsplit_rope", False) and self.bh_kernels is not None:
                q, k, v = self.bh_kernels.qkv_nrs_halfsplit_bfp8(
                    q_1, k_1, v_1, w["qn32"], w["kn32"], self.cos_tt, self.sin_tt, self.hc,
                    out_dtype=qkv_dt, kv_dtype=qkv_dt, hgrp=self.qkv_hgrp,
                )
                ttnn.deallocate(q_1); q_1 = None
                ttnn.deallocate(k_1); k_1 = None
                ttnn.deallocate(v_1); v_1 = None
            else:
                q = ttnn.experimental.dit_fused_distributed_rmsnorm(
                    q_1, None, self.mesh, [],
                    topology=ttnn.Topology.Linear, epsilon=EPS, weight=w["qn"],
                    num_heads_per_device=self.hc, per_head_norm=True,
                    transformation_mat=self.tmat_tt, rope_cos=self.cos_tt, rope_sin=self.sin_tt,
                    dtype=qkv_dt, compute_kernel_config=self.ck_hifi4,
                )
                k = ttnn.experimental.dit_fused_distributed_rmsnorm(
                    k_1, None, self.mesh, [],
                    topology=ttnn.Topology.Linear, epsilon=EPS, weight=w["kn"],
                    num_heads_per_device=self.hc, per_head_norm=True,
                    transformation_mat=self.tmat_tt, rope_cos=self.cos_tt, rope_sin=self.sin_tt,
                    dtype=qkv_dt, compute_kernel_config=self.ck_hifi4,
                )
                ttnn.deallocate(q_1); q_1 = None
                ttnn.deallocate(k_1); k_1 = None
                v_h, _, _ = ttnn.experimental.nlp_create_qkv_heads(
                    v_1, num_heads=self.hc, num_kv_heads=0, transpose_k_heads=False,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                ttnn.deallocate(v_1); v_1 = None
                if qkv_dt == ttnn.bfloat16:
                    v = v_h
                    v_h = None
                else:
                    v = ttnn.typecast(v_h, qkv_dt)
                    ttnn.deallocate(v_h); v_h = None

            # 5. SDPA with exact logical S (padded == S_tile == ceil(S/32)*32) + output_concat_heads=True
            if S < S_tile:
                log_s = ttnn.Shape([1, self.hc, S, HDIM])
                pad_s = ttnn.Shape([1, self.hc, S_tile, HDIM])
                qv = ttnn.reshape(q, log_s, pad_s)
                kv = ttnn.reshape(k, log_s, pad_s)
                vv = ttnn.reshape(v, log_s, pad_s)
            else:
                qv, kv, vv = q, k, v
            at = ttnn.transformer.scaled_dot_product_attention(
                qv, kv, vv, is_causal=False, program_config=self.pc_sdpa,
                compute_kernel_config=ck_sdpa, output_concat_heads=True,
            )
            ttnn.deallocate(q); q = None
            ttnn.deallocate(k); k = None
            ttnn.deallocate(v); v = None
            if at.dtype != self.w_dt:
                at_in = ttnn.typecast(at, self.w_dt)
                ttnn.deallocate(at); at = None
            else:
                at_in = at
                at = None

            # 6. to_out (emits BF16 directly -> BF16 RS -> BF16 residual, zero residual quantization noise!)
            at_p = ttnn.experimental.minimal_matmul(
                at_in, w["out"], config=c_out, dtype=ttnn.bfloat16, compute_kernel_config=ck_mm,
            )
            ttnn.deallocate(at_in); at_in = None
            if S_pad > S:
                at_pad = ttnn.pad(at_p, padding=[(0, 0), (0, 0), (0, S_pad - S), (0, 0)], value=0.0)
                if at_p.buffer_address() != at_pad.buffer_address():
                    ttnn.deallocate(at_p)
                at_p = None
            else:
                at_pad = at_p
                at_p = None
            at_rs = self._reduce_scatter_sp(at_pad, slot=0)
            ttnn.deallocate(at_pad); at_pad = None

            # 7. Residual addcmul (attention)
            r_ga = ttnn.slice(mod_dev, (0, 0, ba + MOD_GA_MSA * npad, 0), (1, 1, ba + (MOD_GA_MSA + 1) * npad, HID))
            ga = ttnn.experimental.minimal_matmul(self.sel_sp, r_ga, config=self.cfg_mod, compute_kernel_config=self.ck_hifi2)
            ttnn.deallocate(r_ga); r_ga = None
            y = ttnn.addcmul(x_sp, at_rs, ga)
            self._release_rs(at_rs); at_rs = None
            ttnn.deallocate(ga); ga = None

            # 8. Pre-FFN AdaLN + RMSNorm -> direct self.w_dt
            r_sh2 = ttnn.slice(mod_dev, (0, 0, ba + MOD_SH_MLP * npad, 0), (1, 1, ba + (MOD_SH_MLP + 1) * npad, HID))
            r_sc2 = ttnn.slice(mod_dev, (0, 0, ba + MOD_SC_MLP * npad, 0), (1, 1, ba + (MOD_SC_MLP + 1) * npad, HID))
            if self.use_tilerow:
                dw2 = ttnn.experimental.minimal_matmul(self.exp_onehot_sp, r_sc2, compute_kernel_config=self.ck_hifi2)
                db2 = ttnn.experimental.minimal_matmul(self.exp_onehot_sp, r_sh2, compute_kernel_config=self.ck_hifi2)
                ttnn.deallocate(r_sc2); r_sc2 = None
                ttnn.deallocate(r_sh2); r_sh2 = None
                h2 = ttnn.experimental.dit_fused_distributed_rmsnorm(
                    y, None, self.mesh, [],
                    topology=ttnn.Topology.Linear, epsilon=EPS,
                    weight=dw2, bias=db2, affine_tile_row_map=self.tmap_tt,
                    dtype=self.w_dt, compute_kernel_config=self.ck_hifi4,
                )
                ttnn.deallocate(dw2); dw2 = None
                ttnn.deallocate(db2); db2 = None
            else:
                sc2 = ttnn.experimental.minimal_matmul(self.sel_sp, r_sc2, config=self.cfg_mod, compute_kernel_config=self.ck_hifi2)
                sh2 = ttnn.experimental.minimal_matmul(self.sel_sp, r_sh2, config=self.cfg_mod, compute_kernel_config=self.ck_hifi2)
                ttnn.deallocate(r_sc2); r_sc2 = None
                ttnn.deallocate(r_sh2); r_sh2 = None
                rn2 = ttnn.rms_norm(y, weight=w["n2"], epsilon=EPS)
                h2_m = ttnn.mul(rn2, sc2)
                ttnn.deallocate(rn2); rn2 = None
                ttnn.deallocate(sc2); sc2 = None
                h2 = ttnn.add(h2_m, sh2, dtype=self.w_dt)
                ttnn.deallocate(h2_m); h2_m = None
                ttnn.deallocate(sh2); sh2 = None

            # 9. AG -> Fused SwiGLU fc1 -> fc2 (BF16 out) -> RS (BF16) -> addcmul
            hf2 = self._all_gather_sp(h2)
            ttnn.deallocate(h2); h2 = None
            f1 = ttnn.experimental.minimal_matmul(
                hf2, w["fc1"], config=c_fc1, dtype=self.w_dt,
                compute_kernel_config=ck_mm, fuse_swiglu=True,
            )
            self._release_ag(hf2); hf2 = None
            f2 = ttnn.experimental.minimal_matmul(
                f1, w["fc2"], config=c_fc2, dtype=ttnn.bfloat16, compute_kernel_config=ck_mm,
            )
            ttnn.deallocate(f1); f1 = None
            f2_rs = self._reduce_scatter_sp(f2, slot=1)
            ttnn.deallocate(f2); f2 = None

            r_gm = ttnn.slice(mod_dev, (0, 0, ba + MOD_GM_MLP * npad, 0), (1, 1, ba + (MOD_GM_MLP + 1) * npad, HID))
            gm = ttnn.experimental.minimal_matmul(self.sel_sp, r_gm, config=self.cfg_mod, compute_kernel_config=self.ck_hifi2)
            ttnn.deallocate(r_gm); r_gm = None
            z = ttnn.addcmul(y, f2_rs, gm)
            self._release_rs(f2_rs); f2_rs = None
            ttnn.deallocate(gm); gm = None
            ttnn.deallocate(y); y = None
            succeeded = True
            return z
        finally:
            if not succeeded:
                for _ag in (hf_pad, hf, hf2):
                    if _ag is not None:
                        try:
                            self._release_ag(_ag)
                        except Exception:
                            pass
                for _rs in (at_rs, f2_rs):
                    if _rs is not None:
                        try:
                            self._release_rs(_rs)
                        except Exception:
                            pass
                for _t in (
                    r_sh1, r_sc1, dw1, db1, sc, sh, rn, h_m, h,
                    q_1, k_1, v_1, q, k, v, v_h, at, at_in, at_p, at_pad,
                    r_ga, ga, y, r_sh2, r_sc2, dw2, db2, sc2, sh2, rn2, h2_m, h2,
                    f1, f2, r_gm, gm,
                ):
                    if _t is not None:
                        try:
                            if not hasattr(_t, "is_allocated") or _t.is_allocated():
                                ttnn.deallocate(_t)
                        except Exception:
                            pass

    def _expand_mod_row(self, mod_dev: ttnn.Tensor, block_idx: int, slot: int) -> ttnn.Tensor:
        npad = self.npad
        off = (block_idx * MOD_CHUNKS + slot) * npad
        r_slice = ttnn.slice(mod_dev, (0, 0, off, 0), (1, 1, off + npad, HID))
        tbl = ttnn.experimental.minimal_matmul(self.exp_onehot_sp, r_slice, compute_kernel_config=self.ck_hifi2)
        ttnn.deallocate(r_slice)
        return tbl

    def _run_blocks_bh_fast(
        self,
        x_sp: ttnn.Tensor,
        mod_dev: ttnn.Tensor | None,
        sigma_v: float | None = None,
        t_emb: torch.Tensor | None = None,
    ) -> ttnn.Tensor:
        """Execute all blocks via Blackhole C++ L1 SRAM fused kernels + BFP8 8-link RS + LoFi SRAM matmuls."""
        assert self.bh_kernels is not None and self.rle_pair is not None
        S, S_tile, S_pad = self.S, self.S_tile, self.S_pad
        bh = self.bh_kernels
        rle = self.rle_pair
        plan = self.sparse_plan
        is_sparse_prof = self.profile in ("bfp8_sparse", "bfp8_sparse_hi")
        n_k_chunks = int(plan["n_k"]) if plan is not None else ((S_tile + SPARSE_BLK_TOKS - 1) // SPARSE_BLK_TOKS)
        k_early = int(plan["k_early"]) if plan is not None else SPARSE_SDPA_DEFAULT_K
        k_mid = int(plan["k_mid"]) if plan is not None else SPARSE_SDPA_MID_K
        target_vid_tokens: int | None = None
        if self.oc_kinds and self.oc_kinds[-1][1] == S and self.oc_kinds[-1][2] == "video":
            target_vid_tokens = int(self.oc_kinds[-1][1] - self.oc_kinds[-1][0])
        elif plan is not None and int(plan.get("v_c1", 0)) > int(plan.get("v_c0", 0)):
            target_vid_tokens = (int(plan["v_c1"]) - int(plan["v_c0"])) * SPARSE_BLK_TOKS
        dense_early = should_use_dense_early(
            self.profile, S, sigma_v, self.sparse_dense_sigma, self.sparse_dense_min_s,
            target_vid_tokens=target_vid_tokens,
        )
        dense_late = (
            getattr(self, "late_refine_mode", DEFAULT_LATE_REFINE_MODE) == "bfp8_fast"
            and should_use_late_refine(self.profile, sigma_v, getattr(self, "late_refine_sigma", 0.0))
        )
        self.last_step_dense_early = dense_early
        self.last_step_late_refine = dense_late
        min_sparse_s = SPARSE_SDPA_MIN_SEQ if self.audio_enabled else max(SPARSE_SDPA_MIN_SEQ, self.image_dense_max_s + 1)
        use_sparse_profile = (
            is_sparse_prof
            and (not dense_early)
            and (not dense_late)
            and plan is not None
            and S >= min_sparse_s
            and n_k_chunks <= SPARSE_MAX_CHUNKS
            and k_early < n_k_chunks
        )
        # Blackhole 0.81.1 LoFi SDPA requires S % 64 == 0 (verified 7/7); S_pad is always % 64 == 0,
        # and rows [S..S_pad) are identically 0.0 via the zero-pad modulation slot `n_rows`.
        # On MiniMax-H3-Image dense 16MP (8192 <= S <= image_dense_max_s), LoFi blks 2..47 + 1.0525x out_lofi
        # is 1:1 eye-indistinguishable from HiFi2 (PSNR=31.37 dB) and saves ~1.3-2.0s.
        is_pristine_prof = self.profile in PRISTINE_PROFILES
        turbo = (
            (not is_pristine_prof)
            and (self.profile == "bfp8_turbo" or (getattr(self, "image_lofi_mid_sdpa", False) and not use_sparse_profile))
            and S >= LOFI_SDPA_MIN_SEQ
        )
        sp_blk_start = self.sparse_bookends
        sp_blk_end = self.nblocks - 1 - self.sparse_bookends
        eff_bookend_k = _resolve_sparse_bookend_k(
            getattr(self, "sparse_bookend_k_explicit", self.sparse_bookend_k if self.sparse_bookend_k > 0 else None),
            S,
            self.audio_enabled,
        )
        use_long_inner_bk = (
            use_sparse_profile
            and self.profile == "bfp8_sparse"
            and self.sparse_bookends == SPARSE_DEFAULT_BOOKENDS
            and self.sparse_k_override is None
            and self.sparse_long_inner_k > 0
            and S >= self.sparse_long_inner_min_s
            and self.sparse_long_inner_k < n_k_chunks
        )

        # Optional cross-step route reuse (H6_ROUTE_REUSE_STRIDE > 1): 2-slot CFG-safe cache keyed by self._sig
        reuse_routes = False
        refresh_routes = False
        active_routes: dict[int, ttnn.Tensor] = self._route_cache
        if use_sparse_profile and self.route_reuse_stride > 1:
            rc_key = (self._sig, self.S, self.S_pad, self.profile, k_early, k_mid, len(plan["segs"]), eff_bookend_k)
            slot = self._route_caches.get(rc_key)
            if slot is None:
                while len(self._route_caches) >= ROUTE_CACHE_MAX_SLOTS:
                    _ok, old_slot = self._route_caches.popitem(last=False)
                    for t in old_slot.get("routes", {}).values():
                        ttnn.deallocate(t)
                    old_slot["routes"].clear()
                slot = {"step_idx": 0, "routes": {}}
                self._route_caches[rc_key] = slot
            else:
                self._route_caches.move_to_end(rc_key)
            active_routes = slot["routes"]
            self._route_cache = active_routes
            self._route_cache_key = rc_key
            if (slot["step_idx"] % self.route_reuse_stride) == 0 or not active_routes:
                refresh_routes = True
                for t in active_routes.values():
                    ttnn.deallocate(t)
                active_routes.clear()
            else:
                reuse_routes = True
            slot["step_idx"] += 1
            self._route_step_idx = slot["step_idx"]

        sparse_mm_lofi_env = os.environ.get("H6_SPARSE_MM_LOFI", "1").strip() != "0"
        owned_mod_dev = False
        mod_blk0: ttnn.Tensor | None = None
        defer_full_mods = False
        dw1: ttnn.Tensor | None = None
        db1: ttnn.Tensor | None = None
        h: ttnn.Tensor | None = None
        pre_ok = False
        try:
            if mod_dev is None:
                assert t_emb is not None
                mod_blk0, is_cached = self._stage_step_mods_rm_blk0(t_emb)
                if is_cached:
                    mod_dev = mod_blk0
                    mod_blk0 = None
                else:
                    mod_dev = mod_blk0
                    defer_full_mods = True

            eff_r = int(getattr(self, "eff_rows", 0))
            n_mix = int(getattr(self, "n_mixed", 0))
            n_tr = int(self.n_tilerows)
            use_rm_mod = self._can_use_rm_mod(mod_dev=mod_dev)
            if use_rm_mod:
                dw1, db1 = bh.expand_mod_rows(
                    mod_dev, self.mix_rows_tt, (MOD_SC_MSA * eff_r, MOD_SH_MSA * eff_r),
                    eff_rows=eff_r, n_mixed=n_mix, n_tilerows=n_tr,
                )
            else:
                dw1 = self._expand_mod_row(mod_dev, 0, MOD_SC_MSA)
                db1 = self._expand_mod_row(mod_dev, 0, MOD_SH_MSA)
            act_dt = self.w_dt
            res_dt = ttnn.bfloat16 if is_pristine_prof else ttnn.bfloat8_b
            use_hifi4_mm = self._use_hifi4_mm()
            ck_hi = self.ck_hifi4 if use_hifi4_mm else self.ck_hifi2
            qkv_dt = self._qkv_dtype()
            h = ttnn.experimental.dit_fused_distributed_rmsnorm(
                x_sp, None, self.mesh, [],
                topology=ttnn.Topology.Linear, epsilon=EPS,
                weight=dw1, bias=db1, affine_tile_row_map=self.tmap_tt,
                dtype=act_dt, compute_kernel_config=self.ck_hifi4,
            )
            ttnn.deallocate(dw1)
            dw1 = None
            ttnn.deallocate(db1)
            db1 = None
            pre_ok = True
        finally:
            if not pre_ok:
                for _t in (dw1, db1, h, x_sp):
                    if _t is not None:
                        try:
                            if not hasattr(_t, "is_allocated") or _t.is_allocated():
                                ttnn.deallocate(_t)
                        except Exception:
                            pass
                if mod_blk0 is not None and mod_blk0 is not getattr(self, "_mod_blk0_dev", None):
                    try:
                        if not hasattr(mod_blk0, "is_allocated") or mod_blk0.is_allocated():
                            ttnn.deallocate(mod_blk0)
                    except Exception:
                        pass

        sq_bt = plan.get("sq_blk_tiles") if plan is not None else None
        g_max = plan.get("group_max") if plan is not None else None
        is_small_tp4 = self.tp == TP4_RANK_COUNT and S <= TP4_SMALL_S_MAX
        is_large_qkv = self.tp == TP4_RANK_COUNT and (
            (TP4_LARGE_QKV_IMG4K_MIN_S <= S <= TP4_LARGE_QKV_IMG4K_MAX_S) or S >= TP4_LARGE_QKV_B2_MIN_S
        )
        qkv_lofi_use = (
            getattr(self, "cfg_qkv_lofi_small", self.cfg_qkv_lofi)
            if is_small_tp4
            else (getattr(self, "cfg_qkv_lofi_large", self.cfg_qkv_lofi) if is_large_qkv else self.cfg_qkv_lofi)
        )
        fc1_lofi_use = (
            getattr(self, "cfg_fc1_lofi_small", self.cfg_fc1_lofi)
            if is_small_tp4
            else self.cfg_fc1_lofi
        )

        succeeded = False
        hf_pad = hf = q_1 = k_1 = v_1 = q = k = v = at = at_in = at_p = at_rs = None
        dg = dw2 = db2 = h2 = hf2 = f1 = f2 = f2_rs = dgm = dw1_n = db1_n = None
        try:
            c_qkv_hi = self.cfg_qkv_hifi4 if use_hifi4_mm else self.cfg_qkv
            c_out_hi = self.cfg_out_hifi4 if use_hifi4_mm else self.cfg_out
            c_fc1_hi = self.cfg_fc1_hifi4 if use_hifi4_mm else self.cfg_fc1
            c_fc2_hi = self.cfg_fc2_hifi4 if use_hifi4_mm else self.cfg_fc2
            for i in range(self.nblocks):
                w = self.W[i]
                use_lofi_mm = (not is_pristine_prof) and (LOFI_MM_BLK_START <= i <= LOFI_MM_BLK_END)
                ck_mm = self.ck_lofi if use_lofi_mm else ck_hi
                c_qkv = qkv_lofi_use if use_lofi_mm else c_qkv_hi
                c_out = self.cfg_out_lofi if use_lofi_mm else c_out_hi
                c_fc1 = fc1_lofi_use if use_lofi_mm else c_fc1_hi
                c_fc2 = self.cfg_fc2_lofi if use_lofi_mm else c_fc2_hi
                use_lofi_sdpa = turbo and (self.lofi_sdpa_start <= i <= self.lofi_sdpa_end) and ("out_lofi" in w)
                is_long_inner_bk = use_long_inner_bk and (i == 1 or i == self.nblocks - 2)
                is_hi_k_bookend = (
                    use_sparse_profile
                    and eff_bookend_k > 0
                    and (i < sp_blk_start or i > sp_blk_end)
                    and (not is_long_inner_bk)
                    and eff_bookend_k < n_k_chunks
                )
                use_sparse_blk = (
                    (use_sparse_profile and (sp_blk_start <= i <= sp_blk_end))
                    or is_long_inner_bk
                    or is_hi_k_bookend
                )
                keep_s_pad = use_lofi_sdpa or use_sparse_blk
                ck_sdpa = self.ck_lofi if use_lofi_sdpa else self.ck_hifi2
                w_out = w["out_lofi"] if use_lofi_sdpa else w["out"]

                # 1. AG (BFP8); dense bookends skip 02_slice_S by letting qkv_nrs_bfp8 emit out_seq_len=S_tile!
                hf_pad = self._all_gather_sp(h)
                ttnn.deallocate(h); h = None
                skip_bookend_slice = (not keep_s_pad) and S_pad > S_tile and self.use_fused_qkv_nrs
                if (not keep_s_pad) and (not skip_bookend_slice) and S_pad > S_tile:
                    hf = ttnn.slice(hf_pad, (0, 0, 0, 0), (1, 1, S_tile, HID))
                    self._release_ag(hf_pad); hf_pad = None
                    cos_use, sin_use = self.cos_tt, self.sin_tt
                else:
                    hf = hf_pad
                    hf_pad = None
                    cos_use, sin_use = (self.cos_pad_tt, self.sin_pad_tt) if keep_s_pad else (self.cos_tt, self.sin_tt)

                # 2. QKV split3 (BF16 preserves audio/video PCC=1.0) + fused Q/K norm+RoPE -> BFP8 + V split
                q_1, k_1, v_1 = ttnn.experimental.minimal_matmul_split(
                    hf, w["qkv"], chunks=QKV_CHUNKS, dim=-1, config=c_qkv,
                    dtype=ttnn.bfloat16, compute_kernel_config=ck_mm,
                )
                self._release_ag(hf); hf = None
                if self.use_fused_qkv_nrs:
                    if getattr(self, "use_halfsplit_rope", False):
                        q, k, v = bh.qkv_nrs_halfsplit_bfp8(
                            q_1, k_1, v_1, w["qn32"], w["kn32"], cos_use, sin_use, self.hc,
                            out_dtype=qkv_dt, kv_dtype=qkv_dt,
                            out_seq_len=S_tile if skip_bookend_slice else None,
                            hgrp=self.qkv_hgrp,
                        )
                    else:
                        if qkv_dt == ttnn.bfloat16:
                            raise ValueError(
                                "H6_PRISTINE_BF16_QKV=1 requires H6_HALFSPLIT_ROPE=1 (legacy qkv_nrs_bfp8 emits BFP8 only)"
                            )
                        q, k, v = bh.qkv_nrs_bfp8(
                            q_1, k_1, v_1, w["qn32"], w["kn32"], cos_use, sin_use, self.tmat_tt, self.hc,
                            out_seq_len=S_tile if skip_bookend_slice else None,
                        )
                    ttnn.deallocate(q_1); q_1 = None
                    ttnn.deallocate(k_1); k_1 = None
                    ttnn.deallocate(v_1); v_1 = None
                else:
                    q = ttnn.experimental.dit_fused_distributed_rmsnorm(
                        q_1, None, self.mesh, [],
                        topology=ttnn.Topology.Linear, epsilon=EPS, weight=w["qn"],
                        num_heads_per_device=self.hc, per_head_norm=True,
                        transformation_mat=self.tmat_tt, rope_cos=cos_use, rope_sin=sin_use,
                        dtype=qkv_dt, compute_kernel_config=self.ck_hifi4,
                    )
                    k = ttnn.experimental.dit_fused_distributed_rmsnorm(
                        k_1, None, self.mesh, [],
                        topology=ttnn.Topology.Linear, epsilon=EPS, weight=w["kn"],
                        num_heads_per_device=self.hc, per_head_norm=True,
                        transformation_mat=self.tmat_tt, rope_cos=cos_use, rope_sin=sin_use,
                        dtype=qkv_dt, compute_kernel_config=self.ck_hifi4,
                    )
                    ttnn.deallocate(q_1); q_1 = None
                    ttnn.deallocate(k_1); k_1 = None
                    if qkv_dt == ttnn.bfloat16:
                        v, _, _ = ttnn.experimental.nlp_create_qkv_heads(
                            v_1, num_heads=self.hc, num_kv_heads=0, transpose_k_heads=False,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        )
                    else:
                        v = bh.v_split_bfp8(v_1, self.hc)
                    ttnn.deallocate(v_1); v_1 = None

                # 3. Attention: crisp Sq=256 Sk=256 multi-ref sparse HiFi2 SDPA, 64-aligned LoFi SDPA, or dense HiFi2
                if use_sparse_blk:
                    if is_hi_k_bookend:
                        blk_k = min(eff_bookend_k, n_k_chunks - 1)
                    elif is_long_inner_bk:
                        blk_k = max(k_early, min(self.sparse_long_inner_k, n_k_chunks - 1))
                    elif (
                        self.profile == "bfp8_sparse"
                        and self.sparse_k_override is None
                        and SPARSE_SDPA_MID_START <= i <= SPARSE_SDPA_MID_END
                    ):
                        blk_k = k_mid
                    else:
                        blk_k = k_early
                    use_adapt_blk = (
                        self.audio_enabled
                        and self.adaptive_k_enabled
                        and (not is_hi_k_bookend)
                        and ((not is_long_inner_bk) or getattr(self, "sparse_inner_adapt", True))
                        and self.profile == "bfp8_sparse"
                        and self.sparse_k_override is None
                    )
                    if use_adapt_blk and is_long_inner_bk:
                        ak_min = min(blk_k, SPARSE_LONG_INNER_ADAPT_MIN_K)
                    elif use_adapt_blk and self.adaptive_k_min_override is not None:
                        ak_min = min(blk_k, self.adaptive_k_min_override)
                    elif use_adapt_blk:
                        ak_min = adaptive_k_min_for_plan(plan, blk_k)
                    else:
                        ak_min = None
                    eff_delta = (
                        self.adaptive_delta_logit_override
                        if self.adaptive_delta_logit_override is not None
                        else adaptive_delta_logit_for_plan(plan, self.adaptive_delta_logit)
                    )
                    ak_delta = (eff_delta * SPARSE_HDIM_SQRT) if use_adapt_blk else None
                    audio_q_rng = plan.get("audio_q_range")
                    eff_gmax, k_grp_ov, even_ku = bh._sparse_mcast_group_cfg(
                        blk_k, use_adapt_blk, g_max, n_k=n_k_chunks, dense_q_range=audio_q_rng
                    )
                    use_sparse_mm_lofi = use_lofi_mm and sparse_mm_lofi_env
                    if reuse_routes and i in self._route_cache:
                        at_in = bh.sparse_sdpa_hifi2(
                            q, k, v, self._route_cache[i], s_logical=S, k_active=blk_k,
                            adaptive_k=use_adapt_blk, sq_blk_tiles=sq_bt, group_max=eff_gmax,
                            even_k_used=even_ku, mm_lofi=use_sparse_mm_lofi, dense_q_range=audio_q_rng,
                        )
                    elif refresh_routes:
                        idx_tt = bh.route_sparse_indices(
                            q, k, plan, k_active=blk_k, ck_lofi=self.ck_lofi,
                            adaptive_k_min=ak_min, adaptive_delta_raw=ak_delta,
                            k_group_override=k_grp_ov,
                        )
                        self._route_cache[i] = idx_tt
                        at_in = bh.sparse_sdpa_hifi2(
                            q, k, v, idx_tt, s_logical=S, k_active=blk_k,
                            adaptive_k=use_adapt_blk, sq_blk_tiles=sq_bt, group_max=eff_gmax,
                            even_k_used=even_ku, mm_lofi=use_sparse_mm_lofi, dense_q_range=audio_q_rng,
                        )
                    else:
                        at_in = bh.route_and_sparse_sdpa(
                            q,
                            k,
                            v,
                            s_logical=S,
                            k_active=blk_k,
                            ck_lofi=self.ck_lofi,
                            plan=plan,
                            adaptive_k_min=ak_min,
                            adaptive_delta_raw=ak_delta,
                            mm_lofi=use_sparse_mm_lofi,
                        )
                    ttnn.deallocate(q); q = None
                    ttnn.deallocate(k); k = None
                    ttnn.deallocate(v); v = None
                else:
                    if (not use_lofi_sdpa) and S < S_tile:
                        log_s = ttnn.Shape([1, self.hc, S, HDIM])
                        pad_s = ttnn.Shape([1, self.hc, S_tile, HDIM])
                        qv = ttnn.reshape(q, log_s, pad_s)
                        kv = ttnn.reshape(k, log_s, pad_s)
                        vv = ttnn.reshape(v, log_s, pad_s)
                    else:
                        qv, kv, vv = q, k, v
                    at = ttnn.transformer.scaled_dot_product_attention(
                        qv, kv, vv, is_causal=False, program_config=self.pc_sdpa,
                        compute_kernel_config=ck_sdpa, output_concat_heads=True,
                    )
                    ttnn.deallocate(q); q = None
                    ttnn.deallocate(k); k = None
                    ttnn.deallocate(v); v = None
                    if at.dtype != act_dt:
                        at_in = ttnn.typecast(at, act_dt)
                        ttnn.deallocate(at); at = None
                    else:
                        at_in = at
                        at = None

                # 4. Pad at_in BEFORE bias-free to_out (0.43ms zero-copy reshape+concat vs 3.06ms pad, bit-exact!)
                if (not keep_s_pad) and S_pad > int(at_in.shape[-2]):
                    if self.bookend_zeros_at is not None and int(at_in.shape[-2]) <= S_tile:
                        if int(at_in.shape[-2]) < S_tile:
                            at_in = ttnn.reshape(at_in, ttnn.Shape([1, 1, S_tile, self.hd_c]))
                        at_in_p = ttnn.concat([at_in, self.bookend_zeros_at], dim=2)
                        ttnn.deallocate(at_in)
                    else:
                        cur_in_s = int(at_in.shape[-2])
                        at_in_p = ttnn.pad(at_in, padding=[(0, 0), (0, 0), (0, S_pad - cur_in_s), (0, 0)], value=0.0)
                        if at_in.buffer_address() != at_in_p.buffer_address():
                            ttnn.deallocate(at_in)
                    at_in = at_in_p

                at_p = ttnn.experimental.minimal_matmul(
                    at_in, w_out, config=c_out, dtype=res_dt, compute_kernel_config=ck_mm,
                )
                ttnn.deallocate(at_in); at_in = None
                at_rs = self._reduce_scatter_sp(at_p, slot=0)
                ttnn.deallocate(at_p); at_p = None

                # While Block 0 attn+SDPA+OUT+RS runs async on silicon, compute & upload Blocks 0..49 AdaLN on CPU!
                # Keep mod_blk0 alive until finally: so async Block-0 expand_mod_rows can never UAF its DRAM buffer.
                if defer_full_mods and i == 0:
                    full_mod = self._stage_step_mods_rm(t_emb)
                    mod_dev = full_mod
                    owned_mod_dev = True
                    defer_full_mods = False

                # 5. Fused Blackhole C++ L1 SRAM addcmul + pre-FFN RMSNorm (with NOC multicast!)
                if use_rm_mod:
                    b_cur = i * MOD_CHUNKS * eff_r
                    dg, dw2, db2 = bh.expand_mod_rows(
                        mod_dev, self.mix_rows_tt,
                        (b_cur + MOD_GA_MSA * eff_r, b_cur + MOD_SC_MLP * eff_r, b_cur + MOD_SH_MLP * eff_r),
                        eff_rows=eff_r, n_mixed=n_mix, n_tilerows=n_tr,
                    )
                else:
                    dg = self._expand_mod_row(mod_dev, i, MOD_GA_MSA)
                    dw2 = self._expand_mod_row(mod_dev, i, MOD_SC_MLP)
                    db2 = self._expand_mod_row(mod_dev, i, MOD_SH_MLP)
                y, h2 = bh.addcmul_rmsnorm_tilerow(x_sp, at_rs, dg, dw2, db2, rle, act_dt)
                self._release_rs(at_rs); at_rs = None
                ttnn.deallocate(dg); dg = None
                ttnn.deallocate(dw2); dw2 = None
                ttnn.deallocate(db2); db2 = None
                ttnn.deallocate(x_sp)
                x_sp = y

                # 6. AG(act_dt) -> fused SwiGLU fc1 -> fc2 (res_dt) -> RS(res_dt)
                hf2 = self._all_gather_sp(h2)
                ttnn.deallocate(h2); h2 = None
                f1 = ttnn.experimental.minimal_matmul(
                    hf2, w["fc1"], config=c_fc1, dtype=act_dt,
                    compute_kernel_config=ck_mm, fuse_swiglu=True,
                )
                self._release_ag(hf2); hf2 = None
                f2 = ttnn.experimental.minimal_matmul(
                    f1, w["fc2"], config=c_fc2, dtype=res_dt, compute_kernel_config=ck_mm,
                )
                ttnn.deallocate(f1); f1 = None
                f2_rs = self._reduce_scatter_sp(f2, slot=1)
                ttnn.deallocate(f2); f2 = None

                # 7. Cross-block fused L1 SRAM addcmul + next block pre-attn RMSNorm (or final addcmul)
                if i + 1 < self.nblocks:
                    if use_rm_mod:
                        b_cur = i * MOD_CHUNKS * eff_r
                        b_nxt = (i + 1) * MOD_CHUNKS * eff_r
                        dgm, dw1_n, db1_n = bh.expand_mod_rows(
                            mod_dev, self.mix_rows_tt,
                            (b_cur + MOD_GM_MLP * eff_r, b_nxt + MOD_SC_MSA * eff_r, b_nxt + MOD_SH_MSA * eff_r),
                            eff_rows=eff_r, n_mixed=n_mix, n_tilerows=n_tr,
                        )
                    else:
                        dgm = self._expand_mod_row(mod_dev, i, MOD_GM_MLP)
                        dw1_n = self._expand_mod_row(mod_dev, i + 1, MOD_SC_MSA)
                        db1_n = self._expand_mod_row(mod_dev, i + 1, MOD_SH_MSA)
                    z, h = bh.addcmul_rmsnorm_tilerow(x_sp, f2_rs, dgm, dw1_n, db1_n, rle, act_dt)
                    ttnn.deallocate(dw1_n); dw1_n = None
                    ttnn.deallocate(db1_n); db1_n = None
                    self._release_rs(f2_rs); f2_rs = None
                    ttnn.deallocate(dgm); dgm = None
                    ttnn.deallocate(x_sp)
                    x_sp = z
                else:
                    if use_rm_mod:
                        b_cur = i * MOD_CHUNKS * eff_r
                        (dgm,) = bh.expand_mod_rows(
                            mod_dev, self.mix_rows_tt, (b_cur + MOD_GM_MLP * eff_r,),
                            eff_rows=eff_r, n_mixed=n_mix, n_tilerows=n_tr,
                        )
                    else:
                        dgm = self._expand_mod_row(mod_dev, i, MOD_GM_MLP)
                    z = bh.addcmul_tilerow(x_sp, f2_rs, dgm, rle)
                    h = None
                    self._release_rs(f2_rs); f2_rs = None
                    ttnn.deallocate(dgm); dgm = None
                    ttnn.deallocate(x_sp)
                    x_sp = z
            succeeded = True
        finally:
            if not succeeded:
                for _ag in (hf_pad, hf, hf2):
                    if _ag is not None:
                        try:
                            self._release_ag(_ag)
                        except Exception:
                            pass
                for _rs in (at_rs, f2_rs):
                    if _rs is not None:
                        try:
                            self._release_rs(_rs)
                        except Exception:
                            pass
                for _t in (
                    x_sp, q_1, k_1, v_1, q, k, v, at, at_in, at_p,
                    dg, dw2, db2, h2, f1, f2, dgm, dw1_n, db1_n,
                ):
                    if _t is not None:
                        try:
                            if not hasattr(_t, "is_allocated") or _t.is_allocated():
                                ttnn.deallocate(_t)
                        except Exception:
                            pass
            if h is not None:
                try:
                    if not hasattr(h, "is_allocated") or h.is_allocated():
                        ttnn.deallocate(h)
                except Exception:
                    pass
            if mod_blk0 is not None and mod_blk0 is not getattr(self, "_mod_blk0_dev", None):
                try:
                    if not hasattr(mod_blk0, "is_allocated") or mod_blk0.is_allocated():
                        ttnn.deallocate(mod_blk0)
                except Exception:
                    pass
            if owned_mod_dev:
                self._release_mod_dev(mod_dev)
        return x_sp

    def _run_all_blocks(
        self,
        x_sp: ttnn.Tensor,
        mod_dev: ttnn.Tensor | None,
        sigma_v: float | None = None,
        t_emb: torch.Tensor | None = None,
    ) -> ttnn.Tensor:
        succeeded = False
        delegated = False
        try:
            if getattr(self, "_ckpt_dirty", False):
                raise RuntimeError("H3FastStack checkpoint weights are dirty after a failed hot-swap; restart required")
            if self._can_use_bh_fast(sigma_v=sigma_v):
                delegated = True
                return self._run_blocks_bh_fast(x_sp, mod_dev, sigma_v=sigma_v, t_emb=t_emb)
            assert mod_dev is not None
            self.last_step_dense_early = False
            self.last_step_late_refine = should_use_late_refine(
                self.profile, sigma_v, getattr(self, "late_refine_sigma", 0.0)
            )
            for i in range(self.nblocks):
                z = self._block(x_sp, i, mod_dev)
                ttnn.deallocate(x_sp)
                x_sp = z
            succeeded = True
            return x_sp
        finally:
            if not succeeded and not delegated and x_sp is not None:
                try:
                    if not hasattr(x_sp, "is_allocated") or x_sp.is_allocated():
                        ttnn.deallocate(x_sp)
                except Exception:
                    pass

    def _run_final_dev(
        self,
        x_sp: ttnn.Tensor,
        t_emb: torch.Tensor,
        *,
        sigma_v: float | None = None,
        sample_sigmas: list[float] | tuple[float, ...] | torch.Tensor | None = None,
        consume_x_sp: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Exact FP32 + HiFi4 FinalLayer on device after 50 blocks (4x tile-sharded + 6-head PDD support, 0 AG!)."""
        assert self.oc_vseg is not None
        if self.audio_enabled:
            assert self.oc_aseg is not None
        f32 = ttnn.float32
        shift, scale = F.linear(t_emb.float(), self.oc_w["ad_w"], self.oc_w["ad_b"]).chunk(ONCARD_FINAL_CHUNKS, dim=-1)
        va, vb, vr = self.oc_vseg
        s_half = self.S_half

        x_owned: ttnn.Tensor | None = x_sp if consume_x_sp else None
        vw_temp: ttnn.Tensor | None = None
        vb_temp: ttnn.Tensor | None = None
        w_v_cpu: torch.Tensor | None = None
        b_v_cpu: torch.Tensor | None = None
        xs: ttnn.Tensor | None = None
        n_all: ttnn.Tensor | None = None
        yv: ttnn.Tensor | None = None
        yv_src: ttnn.Tensor | None = None
        sc_v: ttnn.Tensor | None = None
        sh_v: ttnn.Tensor | None = None
        mv: ttnn.Tensor | None = None
        mv2: ttnn.Tensor | None = None
        wv_eff_dev: ttnn.Tensor | None = None
        bv_eff_dev: ttnn.Tensor | None = None
        wa_eff_dev: ttnn.Tensor | None = None
        ba_eff_dev: ttnn.Tensor | None = None
        sc_a: ttnn.Tensor | None = None
        sh_a: ttnn.Tensor | None = None
        a_slices: list[tuple[int, int, int, ttnn.Tensor]] = []
        ya_entries: list[tuple[int, int, int, ttnn.Tensor]] = []
        try:
            if self.pdd_steps > 1:
                grid = self.pdd_sigmas
                if grid is None:
                    raise ValueError("PDD model requires pdd_sigmas grid")
                if sigma_v is None:
                    start, stop = 0, 1
                else:
                    sched = sample_sigmas if sample_sigmas is not None else grid
                    start, stop = resolve_pdd_head_interval(float(sigma_v), sched, grid)
                if stop == start + 1:
                    vw_dev = self.oc_dev["vw_pdd"][start]
                    vb_dev = self.oc_dev["vb_pdd"][start]
                    if "vw_rows" in self.oc_w and "vb_rows" in self.oc_w:
                        rows_v = self.oc_w["vw_rows"]
                        brows_v = self.oc_w["vb_rows"]
                        w_v_cpu = rows_v[0] if start == 0 else (rows_v[0] + rows_v[start])
                        b_v_cpu = brows_v[0] if start == 0 else (brows_v[0] + brows_v[start])
                else:
                    w_eff, b_eff = combine_pdd_head(self.oc_w["vw_rows"], self.oc_w["vb_rows"], grid, start, stop)
                    w_v_cpu, b_v_cpu = w_eff, b_eff
                    vw_temp = self._rep(w_eff.t().contiguous().reshape(1, 1, HID, VIDEO_PATCH_DIM), f32)
                    vb_temp = self._rep(b_eff.reshape(1, 1, 1, VIDEO_PATCH_DIM), f32)
                    vw_dev, vb_dev = vw_temp, vb_temp
                vw_c = VIDEO_PATCH_DIM
            else:
                vw_dev = self.oc_dev["vw"]
                vb_dev = self.oc_dev["vb"]
                w_v_cpu = self.oc_w.get("vw")
                b_v_cpu = self.oc_w.get("vb")
                vw_c = int(self.oc_w["vw"].shape[0])
            aw_c = int(self.oc_w["aw"].shape[0]) if self.audio_enabled else 0
            norm_w_cpu = self.oc_w.get("norm_w")
            can_fold_final = (
                norm_w_cpu is not None
                and w_v_cpu is not None
                and b_v_cpu is not None
                and (not self.audio_enabled or ("aw" in self.oc_w and "ab" in self.oc_w))
                and os.environ.get("H6_FINAL_FOLD", "1").strip() != "0"
            )

            c_v0 = va // s_half
            c_v1 = (vb - 1) // s_half
            v_la_t = 0
            v_slice_rows = s_half
            x_v_in = x_sp
            x_v_tmp: ttnn.Tensor | None = None
            if can_fold_final and self.audio_enabled and self.oc_aseg is not None:
                aa, ab, _ar = self.oc_aseg
                c_a0 = aa // s_half
                c_a1 = (ab - 1) // s_half
                for c_idx in range(c_a0, c_a1 + 1):
                    la = max(0, aa - c_idx * s_half)
                    lb = min(s_half, ab - c_idx * s_half)
                    la_t = (la // TILE) * TILE
                    lb_t = _align_up(lb, TILE)
                    xa_bf = ttnn.slice(x_sp, (0, 0, la_t, 0), (1, 1, lb_t, HID))
                    try:
                        xa_c = ttnn.typecast(xa_bf, f32)
                    finally:
                        ttnn.deallocate(xa_bf)
                    a_slices.append((c_idx, la - la_t, lb - la_t, xa_c))
            if c_v0 == c_v1 and (can_fold_final or not self.audio_enabled):
                v_la = max(0, va - c_v0 * s_half)
                v_lb = min(s_half, vb - c_v0 * s_half)
                v_la_t = (v_la // TILE) * TILE
                v_lb_t = _align_up(v_lb, TILE)
                if v_la_t > 0 or v_lb_t < s_half:
                    x_v_tmp = ttnn.slice(x_sp, (0, 0, v_la_t, 0), (1, 1, v_lb_t, HID))
                    x_v_in = x_v_tmp
                    v_slice_rows = v_lb_t - v_la_t

            try:
                xs = ttnn.typecast(x_v_in, f32)
            finally:
                if x_v_tmp is not None:
                    ttnn.deallocate(x_v_tmp)
                    x_v_tmp = None
            if x_owned is not None:
                ttnn.deallocate(x_owned)
                x_owned = None

            if can_fold_final:
                assert norm_w_cpu is not None and w_v_cpu is not None and b_v_cpu is not None
                nw_v_eff = (norm_w_cpu.double() * (1.0 + scale[vr].double())).float().reshape(1, 1, 1, HID)
                bv_eff = (w_v_cpu.double() @ shift[vr].double() + b_v_cpu.double()).float().reshape(1, 1, 1, vw_c)
                wv_eff_dev = self._rep(nw_v_eff, f32)
                bv_eff_dev = self._rep(bv_eff, f32)
                n_all = ttnn.rms_norm(xs, weight=wv_eff_dev, epsilon=EPS, compute_kernel_config=self.ck_hifi4)
                ttnn.deallocate(xs)
                xs = None
                ttnn.deallocate(wv_eff_dev)
                wv_eff_dev = None
                yv = ttnn.linear(n_all, vw_dev, bias=bv_eff_dev, compute_kernel_config=self.ck_hifi4)
                ttnn.deallocate(n_all)
                n_all = None
                ttnn.deallocate(bv_eff_dev)
                bv_eff_dev = None
            else:
                n_all = ttnn.rms_norm(
                    xs, weight=self.oc_dev["nw"], epsilon=EPS, compute_kernel_config=self.ck_hifi4
                )
                ttnn.deallocate(xs)
                xs = None

                # Slice tiny audio segment BEFORE freeing full-length FP32 n_all (~442 MiB/card saved at 1920x1088!)
                if self.audio_enabled and self.oc_aseg is not None:
                    aa, ab, _ar = self.oc_aseg
                    c_a0 = aa // s_half
                    c_a1 = (ab - 1) // s_half
                    for c_idx in range(c_a0, c_a1 + 1):
                        la = max(0, aa - c_idx * s_half)
                        lb = min(s_half, ab - c_idx * s_half)
                        la_t = (la // TILE) * TILE
                        lb_t = _align_up(lb, TILE)
                        na_c = ttnn.slice(n_all, (0, 0, la_t, 0), (1, 1, lb_t, HID))
                        a_slices.append((c_idx, la - la_t, lb - la_t, na_c))

                sc_v = self._rep((1.0 + scale[vr]).reshape(1, 1, 1, HID), f32)
                sh_v = self._rep(shift[vr].reshape(1, 1, 1, HID), f32)
                mv = ttnn.mul(n_all, sc_v)
                ttnn.deallocate(n_all)
                n_all = None
                ttnn.deallocate(sc_v)
                sc_v = None
                mv2 = ttnn.add(mv, sh_v)
                ttnn.deallocate(mv)
                mv = None
                ttnn.deallocate(sh_v)
                sh_v = None
                yv = ttnn.linear(mv2, vw_dev, bias=vb_dev, compute_kernel_config=self.ck_hifi4)
                ttnn.deallocate(mv2)
                mv2 = None

            if vw_temp is not None:
                ttnn.deallocate(vw_temp)
                vw_temp = None
            if vb_temp is not None:
                ttnn.deallocate(vb_temp)
                vb_temp = None

            if self.audio_enabled and self.oc_aseg is not None and a_slices:
                _aa, _ab, ar = self.oc_aseg
                if can_fold_final:
                    assert norm_w_cpu is not None
                    nw_a_eff = (norm_w_cpu.double() * (1.0 + scale[ar].double())).float().reshape(1, 1, 1, HID)
                    ba_eff = (
                        self.oc_w["aw"].double() @ shift[ar].double() + self.oc_w["ab"].double()
                    ).float().reshape(1, 1, 1, aw_c)
                    wa_eff_dev = self._rep(nw_a_eff, f32)
                    ba_eff_dev = self._rep(ba_eff, f32)
                    while a_slices:
                        c_idx, off0, off1, xa_c = a_slices.pop(0)
                        na_tmp: ttnn.Tensor | None = None
                        try:
                            na_tmp = ttnn.rms_norm(xa_c, weight=wa_eff_dev, epsilon=EPS, compute_kernel_config=self.ck_hifi4)
                            ttnn.deallocate(xa_c)
                            xa_c = None
                            ya_c = ttnn.linear(na_tmp, self.oc_dev["aw"], bias=ba_eff_dev, compute_kernel_config=self.ck_hifi4)
                            ttnn.deallocate(na_tmp)
                            na_tmp = None
                            ya_entries.append((c_idx, off0, off1, ya_c))
                        finally:
                            if xa_c is not None:
                                ttnn.deallocate(xa_c)
                            if na_tmp is not None:
                                ttnn.deallocate(na_tmp)
                    ttnn.deallocate(wa_eff_dev)
                    wa_eff_dev = None
                    ttnn.deallocate(ba_eff_dev)
                    ba_eff_dev = None
                else:
                    sc_a = self._rep((1.0 + scale[ar]).reshape(1, 1, 1, HID), f32)
                    sh_a = self._rep(shift[ar].reshape(1, 1, 1, HID), f32)
                    while a_slices:
                        c_idx, off0, off1, na_c = a_slices.pop(0)
                        ma_tmp: ttnn.Tensor | None = None
                        ma2_tmp: ttnn.Tensor | None = None
                        try:
                            ma_tmp = ttnn.mul(na_c, sc_a)
                            ttnn.deallocate(na_c)
                            na_c = None
                            ma2_tmp = ttnn.add(ma_tmp, sh_a)
                            ttnn.deallocate(ma_tmp)
                            ma_tmp = None
                            ya_c = ttnn.linear(ma2_tmp, self.oc_dev["aw"], bias=self.oc_dev["ab"], compute_kernel_config=self.ck_hifi4)
                            ttnn.deallocate(ma2_tmp)
                            ma2_tmp = None
                            ya_entries.append((c_idx, off0, off1, ya_c))
                        finally:
                            for _at in (na_c, ma_tmp, ma2_tmp):
                                if _at is not None:
                                    ttnn.deallocate(_at)
                    ttnn.deallocate(sc_a)
                    sc_a = None
                    ttnn.deallocate(sh_a)
                    sh_a = None

            if hasattr(ttnn, "untilize"):
                yv_src = ttnn.untilize(yv, use_multicore=True)
                ttnn.deallocate(yv)
                yv = None
            else:
                yv_src = yv
                yv = None

            v_devs = ttnn.get_device_tensors(yv_src)
            need_devs = v_devs[c_v0 : c_v1 + 1]
            pool = getattr(self, "_d2h_pool", None)
            if pool is not None and len(need_devs) > 1:
                v_parts = list(pool.map(lambda dt: ttnn.to_torch(dt).reshape(v_slice_rows, vw_c), need_devs))
            else:
                v_parts = [ttnn.to_torch(dt).reshape(v_slice_rows, vw_c) for dt in need_devs]
            v_lo = va - c_v0 * s_half - v_la_t
            v_hi = vb - c_v0 * s_half - v_la_t
            v_out = torch.cat(v_parts, dim=0)[v_lo:v_hi].float().contiguous()

            if self.audio_enabled:
                a_parts = [
                    ttnn.to_torch(ttnn.get_device_tensors(ya_c)[c_idx]).reshape(-1, aw_c)[off0:off1].float()
                    for c_idx, off0, off1, ya_c in ya_entries
                ]
                a_out: torch.Tensor | None = (
                    a_parts[0] if len(a_parts) == 1 else torch.cat(a_parts, dim=0)
                ).contiguous()
            else:
                a_out = None
        finally:
            for _t in (
                x_owned, xs, n_all, yv, yv_src, sc_v, sh_v, mv, mv2,
                wv_eff_dev, bv_eff_dev, wa_eff_dev, ba_eff_dev, sc_a, sh_a, vw_temp, vb_temp,
            ):
                if _t is not None:
                    ttnn.deallocate(_t)
            for _c_idx, _o0, _o1, rem_a in a_slices:
                ttnn.deallocate(rem_a)
            for _c_idx, _o0, _o1, ya_c in ya_entries:
                ttnn.deallocate(ya_c)
        return v_out, a_out

    def run_io(
        self,
        d: dict[str, torch.Tensor],
        io_mode: str,
        sigma_v: float | None = None,
        txt_key: str | None = None,
        sample_sigmas: list[float] | tuple[float, ...] | torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """On-card IO execution (`final` or `both`): skips host patch_proj & final_layer + 16B txt_key wire skip!"""
        if io_mode not in ("final", "both"):
            raise ValueError(f"Unsupported io_mode {io_mode!r}")
        if self.oc_level == "off" or (io_mode == "both" and self.oc_level != "both"):
            raise ValueError(f"io_mode {io_mode!r} not served by oncard={self.oc_level!r}")
        if self.oc_kinds is None:
            raise ValueError("oncard: no octx received before run_io")
        S, S_pad, S_half = self.S, self.S_pad, self.S_half
        if self.oc_kinds[-1][1] != S:
            raise ValueError(f"oncard: octx covers {self.oc_kinds[-1][1]} rows, ctx S={S}")

        t0 = time.perf_counter()
        self.last_step_magcache_skip = False
        mc_slot: dict | None = None
        if self.audio_enabled and io_mode == "both" and getattr(self, "magcache_enabled", False) and sigma_v is not None:
            mc_key = (self._sig, S)
            mc_slots = getattr(self, "_magcache_slots", None)
            if mc_slots is not None:
                mc_slot = mc_slots.get(mc_key)
                if mc_slot is None:
                    while len(mc_slots) >= MAGCACHE_MAX_SLOTS:
                        mc_slots.popitem(last=False)
                    mc_slot = {}
                    mc_slots[mc_key] = mc_slot
                else:
                    mc_slots.move_to_end(mc_key)
                if magcache_should_skip(mc_slot, sigma_v, d["v"]):
                    v_pred, a_pred = magcache_predict(mc_slot, sigma_v)
                    self.last_step_magcache_skip = True
                    return {"v": v_pred, "a": a_pred}
        t_emb = d["t_emb"]
        if io_mode == "both":
            t_rows = self.oc_kinds[0][1]
            has_txt_tensor = "txt" in d and d["txt"] is not None
            a_in = d.get("a") if self.audio_enabled else None
            _check_oncard_rows(
                self.oc_kinds, d["v"], a_in, d["txt"] if has_txt_tensor else None, audio_enabled=self.audio_enabled
            )
            t_tile = _align_up(max(1, t_rows), TILE)
            txt_cache = getattr(self, "_txt_sp_cache", None)
            txt_digest: bytes | None = None
            if txt_key:
                try:
                    txt_digest = bytes.fromhex(str(txt_key))
                except ValueError:
                    txt_digest = None
            if not has_txt_tensor:
                if txt_digest is None or txt_cache is None:
                    raise ValueError("txt_key_miss")
                txt_cache_key = (S_pad, S_half, t_rows, txt_digest)
                txt_sp = txt_cache.get(txt_cache_key)
                if txt_sp is None:
                    raise ValueError("txt_key_miss")
                txt_cache.move_to_end(txt_cache_key)
                txt_cached = True
                txt_t = None
            else:
                txt_t = d["txt"].to(torch.bfloat16).contiguous()
                if txt_digest is None:
                    txt_digest = hashlib.blake2b(
                        memoryview(txt_t.view(torch.uint8).numpy()), digest_size=TXT_HASH_DIGEST_BYTES
                    ).digest()
                txt_cache_key = (S_pad, S_half, t_rows, txt_digest)
                txt_sp = txt_cache.get(txt_cache_key) if txt_cache is not None else None
                if txt_sp is not None:
                    txt_cache.move_to_end(txt_cache_key)
                    txt_cached = True
                else:
                    txt_cached = False

            if self.audio_enabled:
                assert a_in is not None
                k_pad = _align_up(int(d["v"].shape[1]) + int(a_in.shape[1]) + ONCARD_BIAS_COLS, TILE)
            else:
                k_pad = _align_up(int(d["v"].shape[1]) + ONCARD_IMAGE_BIAS_COLS, TILE)
            r_buf = getattr(self, "_r_full_buf", None)
            if r_buf is None or r_buf.shape != (1, 1, S_pad, k_pad):
                with torch.inference_mode(False):
                    r_buf = torch.zeros(1, 1, S_pad, k_pad, dtype=torch.float32)
                self._r_full_buf = r_buf
            r_full = oncard_pack_into(self.oc_kinds, d["v"], a_in, r_buf, S_pad, audio_enabled=self.audio_enabled)
            r_dev = e_fp32 = e_bf16 = txt_tiny = None
            try:
                r_dev = ttnn.from_torch(
                    r_full,
                    dtype=ttnn.float32,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.mesh,
                    mesh_mapper=self._row_shard_mapper(),
                )
                e_fp32 = ttnn.linear(r_dev, self.oc_dev["wcat"], compute_kernel_config=self.ck_hifi4)
                ttnn.deallocate(r_dev)
                r_dev = None
                e_bf16 = ttnn.typecast(e_fp32, ttnn.bfloat16)
                ttnn.deallocate(e_fp32)
                e_fp32 = None
                if txt_sp is None:
                    assert txt_t is not None
                    if t_tile <= S_half:
                        # Upload ONLY t_tile rows (~0.5-12 MiB) -> symmetric tile-aligned pad -> exact add into [0..t_rows)
                        txt_2 = torch.zeros(1, 1, self.tp * t_tile, HID, dtype=torch.bfloat16)
                        txt_2[0, 0, :t_rows] = txt_t
                        txt_tiny = ttnn.from_torch(
                            txt_2,
                            dtype=ttnn.bfloat16,
                            layout=ttnn.TILE_LAYOUT,
                            device=self.mesh,
                            mesh_mapper=self._row_shard_mapper(),
                        )
                        if S_half > t_tile:
                            txt_sp = ttnn.pad(txt_tiny, padding=[(0, 0), (0, 0), (0, S_half - t_tile), (0, 0)], value=0.0)
                            ttnn.deallocate(txt_tiny)
                            txt_tiny = None
                        else:
                            txt_sp = txt_tiny
                            txt_tiny = None
                    else:
                        txt_full = torch.zeros(1, 1, S_pad, HID, dtype=torch.bfloat16)
                        txt_full[0, 0, :t_rows] = txt_t
                        txt_sp = ttnn.from_torch(
                            txt_full,
                            dtype=ttnn.bfloat16,
                            layout=ttnn.TILE_LAYOUT,
                            device=self.mesh,
                            mesh_mapper=self._row_shard_mapper(),
                        )
                    if txt_cache is not None:
                        while len(txt_cache) >= TXT_SP_CACHE_MAX:
                            _ok, old_txt = txt_cache.popitem(last=False)
                            ttnn.deallocate(old_txt)
                        txt_cache[txt_cache_key] = txt_sp
                        txt_cached = True
                x_sp = ttnn.add(e_bf16, txt_sp)
            finally:
                for _t in (r_dev, e_fp32, e_bf16, txt_tiny):
                    if _t is not None:
                        try:
                            if not hasattr(_t, "is_allocated") or _t.is_allocated():
                                ttnn.deallocate(_t)
                        except Exception:
                            pass
                if (not txt_cached) and txt_sp is not None:
                    try:
                        if not hasattr(txt_sp, "is_allocated") or txt_sp.is_allocated():
                            ttnn.deallocate(txt_sp)
                    except Exception:
                        pass
        else:
            x_in = d["x"].reshape(1, 1, S, HID).to(torch.bfloat16)
            if S_pad > S:
                x_in = torch.cat([x_in, torch.zeros(1, 1, S_pad - S, HID, dtype=torch.bfloat16)], dim=2)
            x_sp = ttnn.from_torch(
                x_in,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                mesh_mapper=self._row_shard_mapper(),
            )

        use_rm_stage = self._can_use_rm_mod(sigma_v=sigma_v)
        mod_dev = None
        try:
            if not use_rm_stage:
                mod_dev = self._stage_step_mods(t_emb)
            t_stage = time.perf_counter() - t0
            t1 = time.perf_counter()
            x_in_blks = x_sp
            x_sp = None
            x_sp = self._run_all_blocks(x_in_blks, mod_dev, sigma_v=sigma_v, t_emb=t_emb if use_rm_stage else None)
            if self.verbose:
                ttnn.synchronize_device(self.mesh)
            t_blks = time.perf_counter() - t1
            t2 = time.perf_counter()
            x_fin = x_sp
            x_sp = None
            v_out, a_out = self._run_final_dev(
                x_fin, t_emb, sigma_v=sigma_v, sample_sigmas=sample_sigmas, consume_x_sp=True
            )
            t_fin = time.perf_counter() - t2
            if self.verbose:
                print(
                    f"  [h3-fast oncard={io_mode}] stage+emb={t_stage:.2f}s blks={t_blks:.2f}s "
                    f"({t_blks*1000/self.nblocks:.1f}ms/blk) final+rd={t_fin:.2f}s",
                    flush=True,
                )
        finally:
            if x_sp is not None:
                try:
                    if not hasattr(x_sp, "is_allocated") or x_sp.is_allocated():
                        ttnn.deallocate(x_sp)
                except Exception:
                    pass
            if mod_dev is not None:
                self._release_mod_dev(mod_dev)
        if not self.audio_enabled:
            return {"v": v_out}
        assert a_out is not None
        if mc_slot is not None and sigma_v is not None:
            magcache_record(mc_slot, sigma_v, d["v"], v_out, a_out)
        return {"v": v_out, "a": a_out}

    def _get_or_upload_txt_sp(self, txt_t: torch.Tensor, txt_key: str | None) -> tuple[ttnn.Tensor, bool]:
        """Cache-lookup or upload [t_rows, HID] BF16 text states sharded along dim=2 across TP cards."""
        S_pad, S_half = self.S_pad, self.S_half
        t_rows = int(self.oc_kinds[0][1])
        t_tile = _align_up(max(1, t_rows), TILE)
        txt_cache = getattr(self, "_txt_sp_cache", None)
        txt_digest: bytes | None = None
        if txt_key:
            try:
                txt_digest = bytes.fromhex(str(txt_key))
            except ValueError:
                txt_digest = None
        if txt_digest is None:
            txt_digest = hashlib.blake2b(
                memoryview(txt_t.view(torch.uint8).numpy()), digest_size=TXT_HASH_DIGEST_BYTES
            ).digest()
        txt_cache_key = (S_pad, S_half, t_rows, txt_digest)
        txt_sp = txt_cache.get(txt_cache_key) if txt_cache is not None else None
        if txt_sp is not None:
            txt_cache.move_to_end(txt_cache_key)
            return txt_sp, True
        if t_tile <= S_half:
            txt_2 = torch.zeros(1, 1, self.tp * t_tile, HID, dtype=torch.bfloat16)
            txt_2[0, 0, :t_rows] = txt_t
            txt_tiny = ttnn.from_torch(
                txt_2,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                mesh_mapper=self._row_shard_mapper(),
            )
            if S_half > t_tile:
                try:
                    txt_sp = ttnn.pad(txt_tiny, padding=[(0, 0), (0, 0), (0, S_half - t_tile), (0, 0)], value=0.0)
                finally:
                    try:
                        if not hasattr(txt_tiny, "is_allocated") or txt_tiny.is_allocated():
                            ttnn.deallocate(txt_tiny)
                    except Exception:
                        pass
            else:
                txt_sp = txt_tiny
        else:
            txt_full = torch.zeros(1, 1, S_pad, HID, dtype=torch.bfloat16)
            txt_full[0, 0, :t_rows] = txt_t
            txt_sp = ttnn.from_torch(
                txt_full,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                mesh_mapper=self._row_shard_mapper(),
            )
        if txt_cache is not None:
            while len(txt_cache) >= TXT_SP_CACHE_MAX:
                _ok, old_txt = txt_cache.popitem(last=False)
                ttnn.deallocate(old_txt)
            txt_cache[txt_cache_key] = txt_sp
            return txt_sp, True
        return txt_sp, False

    def _run_image_pdd_body(
        self,
        in_prefix: ttnn.Tensor,
        in_v_init: ttnn.Tensor,
        in_v_mask: ttnn.Tensor,
        mod_devs: list[ttnn.Tensor],
        fin_sc_devs: list[ttnn.Tensor],
        fin_sh_devs: list[ttnn.Tensor],
        step_heads: list[tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor | None, ttnn.Tensor | None]],
        sigmas: list[float],
        *,
        step_times: list[float] | None = None,
        on_step=None,
        cancel_event=None,
    ) -> ttnn.Tensor:
        """Execute all N PDD steps (embed + 50 blocks + FP32 FinalLayer + FP32 Euler) + untilize on device."""
        f32 = ttnn.float32
        k_pad = IMAGE_PDD_K_PAD
        n_steps = len(sigmas) - 1
        v_cur = in_v_init
        e_f32 = e_bf16 = x_step = x_out = xs = n_all = mv = mv2 = yv = yv_pad = yv_m = yv_dt = v_next = None
        try:
            for s_idx in range(n_steps):
                if cancel_event is not None and cancel_event.is_set():
                    ttnn.synchronize_device(self.mesh)
                    raise ImageStepCancelledError(f"Cancelled before PDD step {s_idx + 1}/{n_steps}")
                ts0 = time.perf_counter() if step_times is not None else 0.0
                sig = float(sigmas[s_idx])
                dt_pos = float(sig - float(sigmas[s_idx + 1]))
                e_f32 = ttnn.linear(v_cur, self.oc_dev["wcat"], compute_kernel_config=self.ck_hifi4)
                e_bf16 = ttnn.typecast(e_f32, ttnn.bfloat16)
                ttnn.deallocate(e_f32); e_f32 = None
                x_step = ttnn.add(e_bf16, in_prefix)
                ttnn.deallocate(e_bf16); e_bf16 = None

                x_in_blk = x_step
                x_step = None
                x_out = self._run_all_blocks(x_in_blk, mod_devs[s_idx], sigma_v=sig)

                vw_dev, vb_dev, _, _ = step_heads[s_idx]
                xs = ttnn.typecast(x_out, f32)
                ttnn.deallocate(x_out); x_out = None
                if fin_sh_devs:
                    n_all = ttnn.rms_norm(xs, weight=self.oc_dev["nw"], epsilon=EPS, compute_kernel_config=self.ck_hifi4)
                    ttnn.deallocate(xs); xs = None
                    mv = ttnn.mul(n_all, fin_sc_devs[s_idx])
                    ttnn.deallocate(n_all); n_all = None
                    mv2 = ttnn.add(mv, fin_sh_devs[s_idx])
                    ttnn.deallocate(mv); mv = None
                    yv = ttnn.linear(mv2, vw_dev, bias=vb_dev, compute_kernel_config=self.ck_hifi4)
                    ttnn.deallocate(mv2); mv2 = None
                else:
                    # Algebraically folded: fin_sc_devs[s_idx] = norm_w * (1 + scale), vb_dev = W @ shift + bias
                    n_all = ttnn.rms_norm(xs, weight=fin_sc_devs[s_idx], epsilon=EPS, compute_kernel_config=self.ck_hifi4)
                    ttnn.deallocate(xs); xs = None
                    yv = ttnn.linear(n_all, vw_dev, bias=vb_dev, compute_kernel_config=self.ck_hifi4)
                    ttnn.deallocate(n_all); n_all = None

                yv_pad = ttnn.pad(yv, padding=[(0, 0), (0, 0), (0, 0), (0, k_pad - VIDEO_PATCH_DIM)], value=0.0)
                ttnn.deallocate(yv); yv = None
                yv_m = ttnn.mul(yv_pad, in_v_mask)
                ttnn.deallocate(yv_pad); yv_pad = None
                yv_dt = ttnn.mul(yv_m, dt_pos)
                ttnn.deallocate(yv_m); yv_m = None
                v_next = ttnn.add(v_cur, yv_dt)
                ttnn.deallocate(yv_dt); yv_dt = None
                if s_idx > 0:
                    ttnn.deallocate(v_cur)
                v_cur = v_next
                v_next = None
                if step_times is not None:
                    step_times.append(round(time.perf_counter() - ts0, STEP_TIME_DECIMALS))
                if on_step is not None:
                    on_step(s_idx + 1, n_steps)
                if cancel_event is not None and cancel_event.is_set():
                    ttnn.synchronize_device(self.mesh)
                    raise ImageStepCancelledError(f"Cancelled after PDD step {s_idx + 1}/{n_steps}")

            v_rm = ttnn.untilize(v_cur, use_multicore=True) if hasattr(ttnn, "untilize") else v_cur
            if v_rm is not v_cur:
                ttnn.deallocate(v_cur)
            return v_rm
        except BaseException:
            seen_ids: set[int] = set()
            for _t in (e_f32, e_bf16, x_step, x_out, xs, n_all, mv, mv2, yv, yv_pad, yv_m, yv_dt, v_next):
                if _t is not None and id(_t) not in seen_ids:
                    seen_ids.add(id(_t))
                    try:
                        if not hasattr(_t, "is_allocated") or _t.is_allocated():
                            ttnn.deallocate(_t)
                    except Exception:
                        pass
            if v_cur is not in_v_init and id(v_cur) not in seen_ids:
                try:
                    if not hasattr(v_cur, "is_allocated") or v_cur.is_allocated():
                        ttnn.deallocate(v_cur)
                except Exception:
                    pass
            raise

    def _readback_image_latent_rm(self, v_rm: ttnn.Tensor, va: int, vb: int) -> torch.Tensor:
        S_half = self.S_half
        k_pad = IMAGE_PDD_K_PAD
        v_devs = ttnn.get_device_tensors(v_rm)
        c_v0 = va // S_half
        c_v1 = (vb - 1) // S_half
        need_devs = v_devs[c_v0 : c_v1 + 1]
        pool = getattr(self, "_d2h_pool", None)
        if pool is not None and len(need_devs) > 1:
            v_parts = list(pool.map(lambda dt: ttnn.to_torch(dt).reshape(S_half, k_pad), need_devs))
        else:
            v_parts = [ttnn.to_torch(dt).reshape(S_half, k_pad) for dt in need_devs]
        v_lo = va - c_v0 * S_half
        v_hi = vb - c_v0 * S_half
        return torch.cat(v_parts, dim=0)[v_lo:v_hi, :VIDEO_PATCH_DIM].float().contiguous()

    def run_image_pdd_loop(
        self,
        txt_refined: torch.Tensor,
        v_init: torch.Tensor,
        sigmas: list[float],
        t_embs: list[torch.Tensor],
        *,
        cond_rows: torch.Tensor | None = None,
        txt_key: str | None = None,
        on_step=None,
        cancel_event=None,
    ) -> tuple[torch.Tensor, list[float]]:
        """On-device 6-step PDD Euler loop for MiniMax-H3-Image (zero per-step CPU roundtrips + 6-step super_tid).

        Embeds static text (+ ref images) ONCE before step 0, keeps FP32 latent state on-card across all
        PDD steps, and for small-S T2I (S <= IMAGE_TRACE_MAX_S: 2.3MP & 4MP) captures ALL 6 steps + untilize
        in ONE unified Metalium super_tid with ZERO dynamic allocations during replay (0 allocator.cpp:142!).
        """
        if self.audio_enabled or self.oc_kinds is None or self.oc_vseg is None:
            raise ValueError("run_image_pdd_loop requires image-only oncard=both stack with set_oncard armed")
        S, S_pad = self.S, self.S_pad
        va, vb, vr = self.oc_vseg
        f32 = ttnn.float32
        k_pad = IMAGE_PDD_K_PAD
        n_steps = len(sigmas) - 1
        if n_steps <= 0 or len(t_embs) != n_steps:
            raise ValueError(f"sigmas/t_embs mismatch: n_steps={n_steps}, len(t_embs)={len(t_embs)}")
        if cancel_event is not None and cancel_event.is_set():
            raise ImageStepCancelledError("Cancelled before PDD loop start")

        txt_t = txt_refined.to(torch.bfloat16).contiguous()
        t_rows = int(self.oc_kinds[0][1])
        has_cond = cond_rows is not None and int(cond_rows.shape[0]) > 0
        eff_r = int(getattr(self, "eff_rows", 0))
        use_rm = self._can_use_bh_fast() and self._can_use_rm_mod()
        can_super_trace = (
            use_rm
            and (not has_cond)
            and getattr(self, "use_image_step_trace", False)
            and S <= IMAGE_TRACE_MAX_S
            and S <= self.image_dense_max_s
            and hasattr(ttnn, "begin_trace_capture")
            and hasattr(ttnn, "copy_host_to_device_tensor")
        )

        r_tgt = torch.zeros(1, 1, S_pad, k_pad, dtype=torch.float32)
        r_tgt[0, 0, va:vb, :VIDEO_PATCH_DIM] = v_init.float()
        r_tgt[0, 0, va:vb, VIDEO_PATCH_DIM] = 1.0

        t_embs_sig = hashlib.blake2b(
            b"".join(te.detach().cpu().float().contiguous().numpy().tobytes() for te in t_embs),
            digest_size=TRACE_SIG_DIGEST_BYTES,
        ).digest()
        sig_key = tuple(round(float(s), SIGMA_KEY_DECIMALS) for s in sigmas)
        use_hifi4_key = self._use_hifi4_mm()
        tkey = (self._sig, self.profile, use_hifi4_key, eff_r, S_pad, va, vb, vr, sig_key, t_embs_sig)

        # Fast path: ZERO-ALLOCATION replay of unified 6-step super_tid!
        if can_super_trace:
            rec = self._step_traces.get(tkey)
            if rec is not None:
                ts0 = time.perf_counter()
                mapper = self._row_shard_mapper()
                if txt_key is None or rec["last_txt_key"] != txt_key:
                    pref_h = torch.zeros(1, 1, S_pad, HID, dtype=torch.bfloat16)
                    pref_h[0, 0, :t_rows] = txt_t
                    pref_tt = ttnn.from_torch(pref_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
                    ttnn.copy_host_to_device_tensor(pref_tt, rec["in_prefix"])
                    rec["last_txt_key"] = txt_key
                v_tt = ttnn.from_torch(r_tgt, dtype=f32, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)
                ttnn.copy_host_to_device_tensor(v_tt, rec["in_v_init"])
                ttnn.execute_trace(self.mesh, rec["tid"], cq_id=0, blocking=False)
                v_final = self._readback_image_latent_rm(rec["out_v_rm"], va, vb)
                if on_step is not None:
                    on_step(n_steps, n_steps)
                return v_final, [round(time.perf_counter() - ts0, STEP_TIME_DECIMALS)]

        # Any non-cached path allocates device buffers -> ensure active_traces == 0 first (0 allocator.cpp:142!)
        if self._step_traces:
            self.release_traces()

        def _safe_dealloc(t: ttnn.Tensor | None) -> None:
            if t is not None:
                try:
                    if not hasattr(t, "is_allocated") or t.is_allocated():
                        ttnn.deallocate(t)
                except Exception:
                    pass

        static_prefix_sp = None
        own_prefix = False
        v_init_sp = None
        v_mask_sp = None
        mod_devs: list[ttnn.Tensor] = []
        mod_owned_flags: list[bool] = []
        step_heads: list[tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor | None, ttnn.Tensor | None]] = []
        fin_sc_devs: list[ttnn.Tensor] = []
        fin_sh_devs: list[ttnn.Tensor] = []
        v_rm = None
        ownership_transferred = False

        try:
            # 1. Stage static prefix (text + optional ref images)
            mapper = self._row_shard_mapper()
            if can_super_trace and (tkey in self._step_trace_warmed):
                pref_h = torch.zeros(1, 1, S_pad, HID, dtype=torch.bfloat16)
                pref_h[0, 0, :t_rows] = txt_t
                static_prefix_sp = ttnn.from_torch(
                    pref_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh, mesh_mapper=mapper
                )
                own_prefix = True
            else:
                txt_sp, txt_cached = self._get_or_upload_txt_sp(txt_t, txt_key)
                static_prefix_sp = txt_sp
                own_prefix = not txt_cached
                if has_cond:
                    assert cond_rows is not None
                    r_cond = torch.zeros(1, 1, S_pad, k_pad, dtype=torch.float32)
                    v_off = 0
                    for a, b, k in self.oc_kinds:
                        if k in ("ref_img", "cond"):
                            n = b - a
                            r_cond[0, 0, a:b, :VIDEO_PATCH_DIM] = cond_rows[v_off : v_off + n].float()
                            r_cond[0, 0, a:b, VIDEO_PATCH_DIM] = 1.0
                            v_off += n
                    rc_dev = ttnn.from_torch(r_cond, dtype=f32, layout=ttnn.TILE_LAYOUT, device=self.mesh, mesh_mapper=mapper)
                    try:
                        ec_f32 = ttnn.linear(rc_dev, self.oc_dev["wcat"], compute_kernel_config=self.ck_hifi4)
                    finally:
                        _safe_dealloc(rc_dev)
                    try:
                        ec_bf16 = ttnn.typecast(ec_f32, ttnn.bfloat16)
                    finally:
                        _safe_dealloc(ec_f32)
                    try:
                        static_prefix_sp = ttnn.add(ec_bf16, txt_sp)
                    finally:
                        _safe_dealloc(ec_bf16)
                        if not txt_cached:
                            _safe_dealloc(txt_sp)
                    own_prefix = True

            # 2. Upload initial target latent state & mask
            v_init_sp = ttnn.from_torch(r_tgt, dtype=f32, layout=ttnn.TILE_LAYOUT, device=self.mesh, mesh_mapper=mapper)
            mask_h = torch.zeros(1, 1, S_pad, k_pad, dtype=torch.float32)
            mask_h[0, 0, va:vb, :VIDEO_PATCH_DIM] = 1.0
            v_mask_sp = ttnn.from_torch(mask_h, dtype=f32, layout=ttnn.TILE_LAYOUT, device=self.mesh, mesh_mapper=mapper)

            # 3. Stage per-step AdaLN tables, FinalLayer (1+scale, shift), and PDD head weights
            for s_idx in range(n_steps):
                if use_rm:
                    tf = t_embs[s_idx].detach().cpu().float().contiguous()
                    mh = self._compute_mod_host_buf(tf, stride_rows=eff_r, rm_buf=True).clone().reshape(
                        1, 1, self.nblocks * MOD_CHUNKS * eff_r, HID
                    )
                    mod_devs.append(
                        ttnn.from_torch(
                            mh,
                            dtype=ttnn.bfloat16,
                            layout=ttnn.ROW_MAJOR_LAYOUT,
                            device=self.mesh,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
                        )
                    )
                    mod_owned_flags.append(True)
                else:
                    tf = t_embs[s_idx].detach().cpu().float().contiguous()
                    mh = self._compute_mod_host_buf(tf).reshape(
                        1, 1, self.nblocks * MOD_CHUNKS * self.npad, HID
                    )
                    mod_devs.append(self._rep(mh, ttnn.bfloat16))
                    mod_owned_flags.append(True)

            grid = self.pdd_sigmas
            norm_w_cpu = self.oc_w.get("norm_w")
            can_fold_pdd = (
                norm_w_cpu is not None
                and (("vb_rows" in self.oc_w and "vw_rows" in self.oc_w) if self.pdd_steps > 1 else ("vb" in self.oc_w and "vw" in self.oc_w))
                and os.environ.get("H6_FINAL_FOLD", "1").strip() != "0"
            )
            step_sh_sc: list[tuple[torch.Tensor, torch.Tensor]] = []
            for s_idx in range(n_steps):
                sh_f, sc_f = F.linear(t_embs[s_idx].float(), self.oc_w["ad_w"], self.oc_w["ad_b"]).chunk(
                    ONCARD_FINAL_CHUNKS, dim=-1
                )
                step_sh_sc.append((sh_f[vr], sc_f[vr]))

            for s_idx in range(n_steps):
                sig = float(sigmas[s_idx])
                sh_v, sc_v = step_sh_sc[s_idx]
                if self.pdd_steps > 1:
                    assert grid is not None
                    start, stop = resolve_pdd_head_interval(sig, sigmas, grid)
                    if stop == start + 1:
                        vw_dev_s = self.oc_dev["vw_pdd"][start]
                        vw_own_s = None
                        if can_fold_pdd:
                            rows_v = self.oc_w["vw_rows"]
                            brows_v = self.oc_w["vb_rows"]
                            w_cpu_s = rows_v[0] if start == 0 else (rows_v[0] + rows_v[start])
                            b_cpu_s = brows_v[0] if start == 0 else (brows_v[0] + brows_v[start])
                        else:
                            w_cpu_s = None
                            b_cpu_s = None
                        vb_base_s = self.oc_dev["vb_pdd"][start]
                        vb_own_s = None
                    else:
                        w_eff, b_eff = combine_pdd_head(self.oc_w["vw_rows"], self.oc_w["vb_rows"], grid, start, stop)
                        vw_dev_s = self._rep(w_eff.t().contiguous().reshape(1, 1, HID, VIDEO_PATCH_DIM), f32)
                        vw_own_s = vw_dev_s
                        w_cpu_s, b_cpu_s = w_eff, b_eff
                        vb_base_s = None
                        vb_own_s = None
                else:
                    vw_dev_s = self.oc_dev["vw"]
                    vw_own_s = None
                    w_cpu_s = self.oc_w.get("vw") if can_fold_pdd else None
                    b_cpu_s = self.oc_w.get("vb") if can_fold_pdd else None
                    vb_base_s = self.oc_dev["vb"]
                    vb_own_s = None

                if can_fold_pdd:
                    assert norm_w_cpu is not None and w_cpu_s is not None and b_cpu_s is not None
                    try:
                        vb_folded = (w_cpu_s.double() @ sh_v.double() + b_cpu_s.double()).float().reshape(
                            1, 1, 1, int(b_cpu_s.shape[0])
                        )
                        vb_t = self._rep(vb_folded, f32)
                    except BaseException:
                        _safe_dealloc(vw_own_s)
                        raise
                    step_heads.append((vw_dev_s, vb_t, vw_own_s, vb_t))
                    fin_sc_devs.append(self._rep((norm_w_cpu.double() * (1.0 + sc_v.double())).float().reshape(1, 1, 1, HID), f32))
                else:
                    if vb_base_s is None:
                        assert b_cpu_s is not None
                        try:
                            vb_t = self._rep(b_cpu_s.reshape(1, 1, 1, VIDEO_PATCH_DIM), f32)
                        except BaseException:
                            _safe_dealloc(vw_own_s)
                            raise
                        vb_base_s = vb_t
                        vb_own_s = vb_t
                    step_heads.append((vw_dev_s, vb_base_s, vw_own_s, vb_own_s))
                    fin_sc_devs.append(self._rep((1.0 + sc_v).reshape(1, 1, 1, HID), f32))
                    fin_sh_devs.append(self._rep(sh_v.reshape(1, 1, 1, HID), f32))

            # 4. Either capture unified 6-step super_tid (2nd call after warmup) or execute eagerly
            capture_now = can_super_trace and (tkey in self._step_trace_warmed)
            if capture_now:
                ts0 = time.perf_counter()
                self._ensure_sp_ccl_bufs(S_pad)
                ttnn.synchronize_device(self.mesh)
                tid = None
                out_v_rm = None
                try:
                    tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
                    try:
                        out_v_rm = self._run_image_pdd_body(
                            static_prefix_sp, v_init_sp, v_mask_sp, mod_devs, fin_sc_devs, fin_sh_devs, step_heads, sigmas
                        )
                    finally:
                        ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
                    ttnn.synchronize_device(self.mesh)
                    ttnn.execute_trace(self.mesh, tid, cq_id=0, blocking=False)
                    v_final = self._readback_image_latent_rm(out_v_rm, va, vb)
                    owned_tensors: list[ttnn.Tensor] = [static_prefix_sp, v_init_sp, v_mask_sp, out_v_rm]
                    owned_tensors.extend(mod_devs)
                    owned_tensors.extend(fin_sc_devs)
                    owned_tensors.extend(fin_sh_devs)
                    for _, _, tw, tb in step_heads:
                        if tw is not None:
                            owned_tensors.append(tw)
                        if tb is not None:
                            owned_tensors.append(tb)
                    self._step_traces[tkey] = {
                        "tid": tid,
                        "in_prefix": static_prefix_sp,
                        "in_v_init": v_init_sp,
                        "out_v_rm": out_v_rm,
                        "last_txt_key": txt_key,
                        "owned": owned_tensors,
                    }
                    ownership_transferred = True
                    if on_step is not None:
                        on_step(n_steps, n_steps)
                    return v_final, [round(time.perf_counter() - ts0, STEP_TIME_DECIMALS)]
                except Exception as exc:
                    self._step_traces.pop(tkey, None)
                    if tid is not None:
                        try:
                            ttnn.release_trace(self.mesh, tid)
                        except Exception:
                            pass
                    _safe_dealloc(out_v_rm)
                    self._step_trace_warmed.clear()
                    self.use_image_step_trace = False
                    print(f"[h3-fast] image 6-step super_tid unavailable ({exc}); running eager cleanly", flush=True)
                except BaseException:
                    self._step_traces.pop(tkey, None)
                    if tid is not None:
                        try:
                            ttnn.release_trace(self.mesh, tid)
                        except Exception:
                            pass
                    _safe_dealloc(out_v_rm)
                    raise

            step_times: list[float] = []
            v_rm = self._run_image_pdd_body(
                static_prefix_sp, v_init_sp, v_mask_sp, mod_devs, fin_sc_devs, fin_sh_devs, step_heads, sigmas,
                step_times=step_times,
                on_step=on_step,
                cancel_event=cancel_event,
            )
            v_final = self._readback_image_latent_rm(v_rm, va, vb)
            if can_super_trace and self.use_image_step_trace:
                self._step_trace_warmed.add(tkey)
            return v_final, step_times
        finally:
            if not ownership_transferred:
                _safe_dealloc(v_rm)
                _safe_dealloc(v_init_sp)
                _safe_dealloc(v_mask_sp)
                if own_prefix:
                    _safe_dealloc(static_prefix_sp)
                for md, is_own in zip(mod_devs, mod_owned_flags):
                    if is_own:
                        _safe_dealloc(md)
                    else:
                        self._release_mod_dev(md)
                for t in fin_sc_devs:
                    _safe_dealloc(t)
                for t in fin_sh_devs:
                    _safe_dealloc(t)
                for _, _, tw, tb in step_heads:
                    _safe_dealloc(tw)
                    _safe_dealloc(tb)

    def run(
        self, x_torch: torch.Tensor, t_emb: torch.Tensor, sigma_v: float | None = None
    ) -> torch.Tensor:
        """Execute all 50 DiT blocks on cards with ONE upload and ONE readback."""
        S, S_pad = self.S, self.S_pad
        t0 = time.perf_counter()
        x_in = x_torch.reshape(1, 1, S, HID).to(torch.bfloat16)
        if S_pad > S:
            x_in = torch.cat([x_in, torch.zeros(1, 1, S_pad - S, HID, dtype=torch.bfloat16)], dim=2)
        x_sp = ttnn.from_torch(
            x_in,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            mesh_mapper=self._row_shard_mapper(),
        )
        use_rm_stage = self._can_use_rm_mod(sigma_v=sigma_v)
        mod_dev = None
        try:
            if not use_rm_stage:
                mod_dev = self._stage_step_mods(t_emb)
            t_stage = time.perf_counter() - t0
            t1 = time.perf_counter()
            x_in_blks = x_sp
            x_sp = None
            x_sp = self._run_all_blocks(x_in_blks, mod_dev, sigma_v=sigma_v, t_emb=t_emb if use_rm_stage else None)
            if self.verbose:
                ttnn.synchronize_device(self.mesh)
            t_blks = time.perf_counter() - t1
            t2 = time.perf_counter()
            pool = getattr(self, "_d2h_pool", None)
            x_devs = ttnn.get_device_tensors(x_sp)
            if pool is not None and len(x_devs) > 1:
                parts = list(pool.map(lambda dt: ttnn.to_torch(dt).reshape(self.S_half, HID), x_devs))
            else:
                parts = [ttnn.to_torch(dt).reshape(self.S_half, HID) for dt in x_devs]
            out = torch.cat(parts, dim=0)[:S].contiguous()
            t_rd = time.perf_counter() - t2
            if self.verbose:
                print(
                    f"  [h3-fast] stage={t_stage:.2f}s blks={t_blks:.2f}s ({t_blks*1000/self.nblocks:.1f}ms/blk) "
                    f"readback={t_rd:.2f}s",
                    flush=True,
                )
        finally:
            if x_sp is not None:
                try:
                    if not hasattr(x_sp, "is_allocated") or x_sp.is_allocated():
                        ttnn.deallocate(x_sp)
                except Exception:
                    pass
            if mod_dev is not None:
                self._release_mod_dev(mod_dev)
        return out

    def dram_free_mib(self) -> float:
        mv = ttnn.get_memory_view(self.mesh, ttnn.BufferType.DRAM)
        return (mv.num_banks * mv.total_bytes_free_per_bank) / (1024 * 1024)

    def close(self) -> None:
        self.release_traces()
        self._free_ctx_tensors()
        if getattr(self, "_mod_blk0_dev", None) is not None:
            try:
                if not hasattr(self._mod_blk0_dev, "is_allocated") or self._mod_blk0_dev.is_allocated():
                    ttnn.deallocate(self._mod_blk0_dev)
            except Exception:
                pass
            self._mod_blk0_dev = None
        if hasattr(self, "tmat_tt") and self.tmat_tt is not None:
            ttnn.deallocate(self.tmat_tt)
            self.tmat_tt = None
        if getattr(self, "bh_kernels", None) is not None:
            self.bh_kernels.close()
            for attr in ("sc_dev", "eps_dev", "sc_pool256_dev"):
                t = getattr(self.bh_kernels, attr, None)
                if t is not None:
                    try:
                        if not hasattr(t, "is_allocated") or t.is_allocated():
                            ttnn.deallocate(t)
                    except Exception:
                        pass
                    setattr(self.bh_kernels, attr, None)
            self.bh_kernels = None
        seen_oc: set[int] = set()
        for t in self.oc_dev.values():
            items = t if isinstance(t, list) else [t]
            for item in items:
                if item is not None and id(item) not in seen_oc:
                    seen_oc.add(id(item))
                    ttnn.deallocate(item)
        self.oc_dev.clear()
        self._host_swap_w.clear()
        if hasattr(self, "_ckpt_host_bundles"):
            self._ckpt_host_bundles.clear()
        if hasattr(self, "_lora_host_bundles"):
            self._lora_host_bundles.clear()
        if self.tr_w:
            for k in ("cond_w", "cond_b", "final_n"):
                if k in self.tr_w:
                    ttnn.deallocate(self.tr_w[k])
            for b in self.tr_w.get("blocks", []):
                for t in b.values():
                    ttnn.deallocate(t)
            self.tr_w.clear()
        for w in self.W:
            for t in w.values():
                ttnn.deallocate(t)
        self.W.clear()
        if getattr(self, "st", None) is not None:
            self.st.close()
        if getattr(self, "_d2h_pool", None) is not None:
            self._d2h_pool.shutdown(wait=True)
            self._d2h_pool = None
        if self._own_mesh and getattr(self, "mesh", None) is not None:
            ttnn.close_mesh_device(self.mesh)
            self.mesh = None
