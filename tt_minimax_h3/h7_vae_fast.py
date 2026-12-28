# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Blackhole P150 (ttnn 0.81.1) 36-block DP=2 Video VAE Decoder for MiniMax H3.

Replaces h7_vae.H3VAEDecoder (~41 s/clip, TP=2, num_links=1) with a ZERO-CCL Data-Parallel
(DP=2) Blackhole ViT decoder sharing the DiT's 1x2 mesh:
  - BF16 weights (2.4 GiB/card, PCC = 0.999906 vs h7_vae_bf16.pt)
  - Fused QK-norm + head-split + interleaved 48/64 RoPE via dit_fused_distributed_rmsnorm
  - 8-tile DST minimal_matmul_split(3) (QKV), minimal_matmul(fuse_swiglu=True) (FF1)
  - scale1/scale2 folded into to_out/ff2 weights & biases + dit_minimal_matmul_addcmul_fused residual
  - SDPA output_concat_heads=True (zero nlp_concat_heads)
  - run(): drop-in single-tile compatible (~82 ms @ S=1797, ~521 ms @ S=9216)
  - run_batch(): pairs tiles across Card 0 and Card 1 in parallel (~41 ms/tile @ S=1797, ~261 ms/tile @ S=9216!)
"""

from __future__ import annotations

from collections import OrderedDict
import concurrent.futures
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

from models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3 import prepare_rope_tables
from models.tt_dit.models.vae.minimax_h3.rope_minimax_h3 import head_lane_permutation
from models.tt_dit.utils.mochi import get_rot_transformation_mat
from models.tt_dit.utils.tensor import prepare_for_fused_swiglu
import h3_bh_kernels as _bhk
from h3_bh_kernels import H3BlackholeKernels

halfsplit_head_perm = getattr(_bhk, "halfsplit_head_perm", None)
to_halfsplit_rope = getattr(_bhk, "to_halfsplit_rope", None)

VAE_DIM = 2048
VAE_HEADS = 32
VAE_HDIM = 64
VAE_FF = 8192
VAE_BLOCKS = 36
VAE_ROT_RATIO = 0.75
VAE_ROT_HALF = 24
VAE_IMG_ROT_RATIO = 0.5
VAE_IMG_OUT_DIM = 768
VAE_PQC_2D_NDIM = 4
VAE_LOFI_SDPA_ALIGN = 64
VAE_IMG_MAX_BATCH_PER_CARD = 40
VAE_EPS = 1e-5
TILE = 32
QKV_CHUNKS = 3
ST_HDR_BYTES = 8
L1_SMALL_BYTES = 16384
PROGRESS_LOG_STEP = 12
VAE_LOFI_BLK_START = 1
VAE_LOFI_BLK_END = 34
VAE_MAX_BATCH_PER_CARD = 18
VAE_BATCH_MAX_S = 2112
VAE_ROPE_SIG_DIGEST_BYTES = 16
VAE_HS_HGRP_VIDEO = 8
VAE_HS_HGRP_IMAGE = 8
HIFI4_MM_MAX_M = int(getattr(_bhk, "HIFI4_MM_MAX_M", 4))
HIFI4_MM_MAX_K = int(getattr(_bhk, "HIFI4_MM_MAX_K", 8))
HIFI4_MM_MAX_N = int(getattr(_bhk, "HIFI4_MM_MAX_N", 8))
HIFI4_MM_MAX_SB = int(getattr(_bhk, "HIFI4_MM_MAX_SB", 2))
# Silicon-swept bit-exact (max_diff=0.000000 vs (4,8,8,2,2)) 24L Image VAE HiFi4 blockings (-8.5% QKV/OUT)
VAE_MM_HIFI4_M_LARGE = 8
VAE_MM_HIFI4_M_FF1 = 4
VAE_MM_HIFI4_K = 8
VAE_MM_HIFI4_N = 8
VAE_MM_HIFI4_SB = 2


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


def _resolve_vae_precision_flags(*, is_image_2d: bool) -> tuple[bool, bool, bool]:
    """Resolve (hi_prec, bf16_act, hifi4_prec) from env without affecting Video VAE unless H7_VID_VAE_HI_PREC=1."""
    hi_prec = bool(
        (is_image_2d and os.environ.get("H7_IMG_VAE_HI_PREC", "0").strip() == "1")
        or ((not is_image_2d) and os.environ.get("H7_VID_VAE_HI_PREC", "0").strip() == "1")
    )
    bf16_act = bool(hi_prec and os.environ.get("H7_VAE_BF16_ACT", "0").strip() == "1")
    hifi4_prec = bool(hi_prec and os.environ.get("H7_VAE_HIFI4", "0").strip() == "1")
    return hi_prec, bf16_act, hifi4_prec

# Canonical MiniMax H3 24-ch latent stats (shared across Video VAE and Image VAE)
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


def detect_vae_decoder_spec(header: dict) -> dict:
    """Auto-detect Video (36L, dim=2048, 32h, 3D RoPE 0.75) vs Image (24L, dim=1024, 16h, 2D RoPE 0.5) VAE spec."""
    dim = int(header["decoder.x_embedder.weight"]["shape"][0])
    out_dim = int(header["decoder.proj_out.weight"]["shape"][0])
    ff = int(header["decoder.transformer_blocks.0.ff.w1.weight"]["shape"][0]) // 2
    max_blk = -1
    for k in header:
        if k.startswith("decoder.transformer_blocks."):
            parts = k.split(".")
            if len(parts) > 2 and parts[2].isdigit():
                max_blk = max(max_blk, int(parts[2]))
    blocks = max_blk + 1
    pqc_shape = header.get("post_quant_conv.weight", {}).get("shape", ())
    is_image_2d = (len(pqc_shape) == VAE_PQC_2D_NDIM) or (out_dim == VAE_IMG_OUT_DIM)
    rot_ratio = VAE_IMG_ROT_RATIO if is_image_2d else VAE_ROT_RATIO
    heads = dim // VAE_HDIM
    rot_half = int(VAE_HDIM * rot_ratio) // 2
    return {
        "dim": dim,
        "heads": heads,
        "ff": ff,
        "blocks": blocks,
        "rot_ratio": rot_ratio,
        "rot_half": rot_half,
        "out_dim": out_dim,
        "is_image_2d": is_image_2d,
    }


def _vae_rope_sig(rope_table: torch.Tensor, s_len: int) -> tuple[int, bytes]:
    """Content-addressable 16-byte BLAKE2b signature over full VAE RoPE (endpoints [0]/[-1] are always (0,0,0))."""
    raw = rope_table.detach().cpu().float().contiguous().view(torch.uint8).numpy().tobytes()
    return (int(s_len), hashlib.blake2b(raw, digest_size=VAE_ROPE_SIG_DIGEST_BYTES).digest())

VAE_NUM_REG_TOKENS = 4
VAE_NUM_SUFFIX_TOKENS = 1 + VAE_NUM_REG_TOKENS
VAE_Z_CHANNELS = 24
VAE_Z_EMBED_K = TILE


def build_vae_z_embed_weight(
    z_fold_w: torch.Tensor, z_fold_b: torch.Tensor, suf_tokens_bf16: torch.Tensor
) -> torch.Tensor:
    """Pack [z_fold_w.T (24), z_fold_b (1), suf_tokens (5), zeros (2)] into one [1, 1, 32, dim] FP32 tile weight."""
    dim = int(z_fold_w.shape[0])
    w_ext = torch.zeros(VAE_Z_EMBED_K, dim, dtype=torch.float32)
    w_ext[:VAE_Z_CHANNELS] = z_fold_w.float().t()
    w_ext[VAE_Z_CHANNELS] = z_fold_b.float()
    w_ext[VAE_Z_CHANNELS + 1 : VAE_Z_CHANNELS + 1 + VAE_NUM_SUFFIX_TOKENS] = suf_tokens_bf16.float()
    return w_ext.reshape(1, 1, VAE_Z_EMBED_K, dim).contiguous()

# Swept Blackhole 0.81.1 VAE tuning constants
VAE_MM_M_BLK = 4
VAE_MM_K_BLK = 8
VAE_MM_N_BLK = 8
VAE_MM_SB_H = 2
VAE_MM_SB_W = 4
VAE_MM_M_BLK_LARGE = 8
VAE_MM_M_BLK_QKV_LARGE = 16
VAE_MM_M_BLK_FF1_LARGE = 8
VAE_MM_N_BLK_FF1_LARGE = 8
VAE_LARGE_S_THRESH = 4096
VAE_SDPA_CHUNK_SMALL = 192
VAE_SDPA_Q_TILE_MULT = 160
VAE_SDPA_Q_LARGE = 128
VAE_SDPA_K_LARGE = 512
VAE_D2H_HOST_BUF_CACHE_MAX = 4
VAE_RING_FABRIC_TP = 4
VAE_WEIGHT_CACHE_BLK_KEYS = ("n1", "n2", "qkv_w", "qkv_b", "out_w", "out_b", "ff1_w", "ff1_b", "ff2_w", "ff2_b")
VAE_WEIGHT_CACHE_TOP_KEYS = ("no_w", "no_b", "po_w", "po_b", "z_ext_w_f32")

_DTYPE_MAP = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


SAFETENSORS_MAX_HEADER_BYTES = 100 * 1024 * 1024


class _STReader:
    def __init__(self, path: str) -> None:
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
        mv = memoryview(self.mm)[self.d0 + a : self.d0 + b]
        try:
            return torch.frombuffer(mv, dtype=dt).reshape(shape).clone()
        finally:
            mv.release()

    def close(self) -> None:
        if getattr(self, "mm", None) is not None:
            self.mm.close()
            self.mm = None
        if getattr(self, "f", None) is not None:
            self.f.close()
            self.f = None


def _align_up(n: int, m: int) -> int:
    return ((n + m - 1) // m) * m


class H3FastVAEDecoder:
    """36-block DP=2 Blackhole ViT VAE Decoder sharing the 1x2 mesh with ZERO CCL."""

    def __init__(
        self,
        ckpt: str,
        *,
        tp: int = 2,
        blocks: int | None = None,
        mesh: ttnn.MeshDevice | None = None,
        l1_small_size: int = L1_SMALL_BYTES,
        verbose: bool = True,
    ) -> None:
        self.ckpt = ckpt
        self._own_mesh = False
        self.mesh = None
        self.st = None
        self._batch_ctx: dict[tuple, tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]] = {}
        self._z_tmpl_cache: dict[tuple[int, int, int], torch.Tensor] = {}
        self._traces: dict[tuple, tuple[int, ttnn.Tensor, ttnn.Tensor]] = {}
        self._warmed_trace_keys: set[tuple] = set()
        self._d2h_pool: concurrent.futures.ThreadPoolExecutor | None = None
        self._copy_coord_pool: concurrent.futures.ThreadPoolExecutor | None = None
        self._d2h_host_bufs: OrderedDict[tuple[int, int, int, int], ttnn.Tensor] = OrderedDict()
        self._d2h_host_tensors: dict[tuple[int, int, int, int], torch.Tensor] = {}
        self.W: list[dict[str, ttnn.Tensor]] = []
        self.bh_kernels = None
        self.cos_tt: ttnn.Tensor | None = None
        self.sin_tt: ttnn.Tensor | None = None
        self.tmat_tt = None
        self.ones_gate = None
        self.ones_qk32 = None
        self.z_ext_w_f32: ttnn.Tensor | None = None
        try:
            self.st = _STReader(ckpt)
            spec = detect_vae_decoder_spec(self.st.h)
            self.dim = int(spec["dim"])
            self.heads = int(spec["heads"])
            self.ff = int(spec["ff"])
            self.nblocks = int(spec["blocks"]) if blocks is None else int(blocks)
            self.rot_ratio = float(spec["rot_ratio"])
            self.rot_half = int(spec["rot_half"])
            self.is_image_2d = bool(spec["is_image_2d"])
            self.hi_prec, self.bf16_act, self.hifi4_prec = _resolve_vae_precision_flags(
                is_image_2d=self.is_image_2d
            )
            self.lofi_blk_start = self.nblocks if self.hi_prec else VAE_LOFI_BLK_START
            self.lofi_blk_end = -1 if self.hi_prec else max(self.lofi_blk_start, self.nblocks - 2)
            self.max_batch_per_card = VAE_IMG_MAX_BATCH_PER_CARD if self.is_image_2d else VAE_MAX_BATCH_PER_CARD
            self.use_halfsplit_rope = bool(
                os.environ.get("H7_VAE_HALFSPLIT_ROPE", "0").strip() == "1"
                and halfsplit_head_perm is not None
                and to_halfsplit_rope is not None
            )
            self.use_lofi_sdpa = os.environ.get("H7_VAE_LOFI_SDPA", "0").strip() == "1"
            self.hs_hgrp = VAE_HS_HGRP_IMAGE if self.is_image_2d else VAE_HS_HGRP_VIDEO
            self.latents_mean = (
                self.st.get("latents_mean").float().clone()
                if "latents_mean" in self.st.h
                else torch.tensor(H3_LATENTS_MEAN, dtype=torch.float32)
            )
            self.latents_std = (
                self.st.get("latents_std").float().clone()
                if "latents_std" in self.st.h
                else torch.tensor(H3_LATENTS_STD, dtype=torch.float32)
            )
            self.verbose = verbose
            if mesh is None:
                fabric_cfg = ttnn.FabricConfig.FABRIC_1D_RING if tp == VAE_RING_FABRIC_TP else ttnn.FabricConfig.FABRIC_1D
                ttnn.set_fabric_config(fabric_cfg)
                mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, tp), l1_small_size=l1_small_size)
                self._own_mesh = True
            self.mesh = mesh
            self.grid = mesh.compute_with_storage_grid_size()
            self.tp = int(mesh.get_num_devices())
            self.layout = f"fused_dp{self.tp}_081"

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
            self.mm_cfg_small = ttnn.MinimalMatmulConfig(
                M_block_size=VAE_MM_M_BLK,
                K_block_size=VAE_MM_K_BLK,
                N_block_size=VAE_MM_N_BLK,
                subblock_h=VAE_MM_SB_H,
                subblock_w=VAE_MM_SB_W,
                compute_with_storage_grid_size=self.grid,
            )
            self.mm_cfg_large = ttnn.MinimalMatmulConfig(
                M_block_size=VAE_MM_M_BLK_LARGE,
                K_block_size=VAE_MM_K_BLK,
                N_block_size=VAE_MM_N_BLK,
                subblock_h=VAE_MM_SB_H,
                subblock_w=VAE_MM_SB_W,
                compute_with_storage_grid_size=self.grid,
            )
            self.mm_cfg_qkv_large = ttnn.MinimalMatmulConfig(
                M_block_size=VAE_MM_M_BLK_QKV_LARGE,
                K_block_size=VAE_MM_K_BLK,
                N_block_size=VAE_MM_N_BLK,
                subblock_h=VAE_MM_SB_H,
                subblock_w=VAE_MM_SB_W,
                compute_with_storage_grid_size=self.grid,
            )
            self.mm_cfg_ff1_large = ttnn.MinimalMatmulConfig(
                M_block_size=VAE_MM_M_BLK_FF1_LARGE,
                K_block_size=VAE_MM_K_BLK,
                N_block_size=VAE_MM_N_BLK_FF1_LARGE,
                subblock_h=VAE_MM_SB_H,
                subblock_w=VAE_MM_SB_W,
                compute_with_storage_grid_size=self.grid,
            )
            self.mm_cfg_small_hifi4 = _cap_hifi4_mm_cfg(self.mm_cfg_small)
            self.mm_cfg_large_hifi4 = ttnn.MinimalMatmulConfig(
                M_block_size=VAE_MM_HIFI4_M_LARGE,
                K_block_size=VAE_MM_HIFI4_K,
                N_block_size=VAE_MM_HIFI4_N,
                subblock_h=VAE_MM_HIFI4_SB,
                subblock_w=VAE_MM_HIFI4_SB,
                compute_with_storage_grid_size=self.grid,
            )
            self.mm_cfg_qkv_large_hifi4 = self.mm_cfg_large_hifi4
            self.mm_cfg_ff1_large_hifi4 = ttnn.MinimalMatmulConfig(
                M_block_size=VAE_MM_HIFI4_M_FF1,
                K_block_size=VAE_MM_HIFI4_K,
                N_block_size=VAE_MM_HIFI4_N,
                subblock_h=VAE_MM_HIFI4_SB,
                subblock_w=VAE_MM_HIFI4_SB,
                compute_with_storage_grid_size=self.grid,
            )
            self.bh_kernels = H3BlackholeKernels(self.mesh, dim=self.dim, eps=VAE_EPS)
            self.tmat_tt = self._rep(get_rot_transformation_mat())
            self.ones_gate = self._rep(torch.ones(1, 1, 1, self.dim))
            self.ones_qk32 = self._rep(torch.ones(1, 1, TILE, VAE_HDIM))

            self._ctx_sig = None
            self.S = 0
            self.S_pad = 0
            self.pc_sdpa: ttnn.SDPAProgramConfig | None = None
            self.pc_sdpa_large = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=self.grid,
                q_chunk_size=VAE_SDPA_Q_LARGE,
                k_chunk_size=VAE_SDPA_K_LARGE,
                exp_approx_mode=False,
            )
            self.pc_sdpa_q160 = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=self.grid,
                q_chunk_size=VAE_SDPA_Q_TILE_MULT,
                k_chunk_size=VAE_SDPA_K_LARGE,
                exp_approx_mode=False,
            )
            self.use_trace = os.environ.get("H7_VAE_TRACE", "1").strip() != "0"
            self._d2h_pool = concurrent.futures.ThreadPoolExecutor(max_workers=self.tp) if self.tp >= 2 else None
            self._shard_mapper = ttnn.ShardTensorToMesh(self.mesh, dim=0) if hasattr(ttnn, "ShardTensorToMesh") else None

            self._load()
        except BaseException:
            self.close()
            raise

    def _rep(self, t: torch.Tensor, dt: ttnn.DataType = ttnn.bfloat16) -> ttnn.Tensor:
        tt = ttnn.from_torch(
            t.float() if dt == ttnn.float32 else t.to(torch.bfloat16),
            dtype=ttnn.bfloat16 if dt == ttnn.bfloat8_b else dt,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        if dt == ttnn.bfloat8_b:
            t8 = ttnn.typecast(tt, ttnn.bfloat8_b)
            ttnn.deallocate(tt)
            return t8
        return tt

    def _vae_weight_cache_spec(self) -> tuple[dict[str, object], list[str]]:
        ttnn_ver = str(getattr(ttnn, "__version__", "unknown"))
        sig: dict[str, object] = {
            "ttnn_ver": ttnn_ver,
            "tp": int(self.tp),
            "dim": int(self.dim),
            "heads": int(self.heads),
            "ff": int(self.ff),
            "nblocks": int(self.nblocks),
            "rot_ratio": float(self.rot_ratio),
            "is_image_2d": bool(self.is_image_2d),
            "hi_prec": bool(getattr(self, "hi_prec", False)),
            "halfsplit": bool(self.use_halfsplit_rope),
        }
        files = [f"{k}.tensorbin" for k in VAE_WEIGHT_CACHE_TOP_KEYS]
        for i in range(self.nblocks):
            for k in VAE_WEIGHT_CACHE_BLK_KEYS:
                files.append(f"b{i}_{k}.tensorbin")
        return sig, files

    def _try_load_from_weight_cache(self, cache_dir, sig: dict[str, object], files: list[str]) -> bool:
        import h3_weight_cache as wc

        if not wc.validate_cache_dir(cache_dir, self.ckpt, expected_files=files, sig=sig):
            return False
        loaded: list[ttnn.Tensor] = []
        try:
            def _ld(fname: str) -> ttnn.Tensor:
                t = ttnn.load_tensor(str(wc.safe_tensor_path(cache_dir, fname)), device=self.mesh)
                loaded.append(t)
                return t

            for k in VAE_WEIGHT_CACHE_TOP_KEYS:
                setattr(self, k, _ld(f"{k}.tensorbin"))
            blocks_w: list[dict[str, ttnn.Tensor]] = []
            for i in range(self.nblocks):
                blocks_w.append({k: _ld(f"b{i}_{k}.tensorbin") for k in VAE_WEIGHT_CACHE_BLK_KEYS})
            self.W = blocks_w
            return True
        except Exception as exc:
            for t in loaded:
                try:
                    ttnn.deallocate(t)
                except Exception:
                    pass
            for k in VAE_WEIGHT_CACHE_TOP_KEYS:
                setattr(self, k, None)
            self.W.clear()
            wc.invalidate_manifest(cache_dir)
            if self.verbose:
                print(f"  [h3-vae-fast] weight cache load failed ({exc}); rebuilding from safetensors", flush=True)
            return False

    def _save_to_weight_cache(self, cache_dir, sig: dict[str, object], files: list[str]) -> None:
        import h3_weight_cache as wc

        try:
            wc.ensure_private_cache_dir(cache_dir)
            for k in VAE_WEIGHT_CACHE_TOP_KEYS:
                ttnn.dump_tensor(str(wc.safe_tensor_path(cache_dir, f"{k}.tensorbin")), getattr(self, k))
            for i, blk in enumerate(self.W):
                for k in VAE_WEIGHT_CACHE_BLK_KEYS:
                    ttnn.dump_tensor(str(wc.safe_tensor_path(cache_dir, f"b{i}_{k}.tensorbin")), blk[k])
            wc.write_manifest_atomic(cache_dir, self.ckpt, files=files, sig=sig)
        except Exception as exc:
            wc.invalidate_manifest(cache_dir)
            if self.verbose:
                print(f"  [h3-vae-fast] WARN: weight cache save skipped ({exc})", flush=True)

    def _load(self) -> None:
        t0 = time.perf_counter()
        g = lambda k: self.st.get(k).float()
        dim, heads, ff = self.dim, self.heads, self.ff
        vae_perm = head_lane_permutation(VAE_HDIM, self.rot_ratio)
        if self.use_halfsplit_rope:
            vae_perm = vae_perm[halfsplit_head_perm(VAE_HDIM)]

        # Always compute tiny host metadata (z_fold_w/b, suf_tokens_bf16, out_dim) from safetensors.
        po_b_meta = self.st.h["decoder.proj_out.bias"]
        self.out_dim = int(po_b_meta["shape"][-1])
        pqc_w = self.st.get("post_quant_conv.weight").double().reshape(VAE_Z_CHANNELS, VAE_Z_CHANNELS)
        pqc_b = self.st.get("post_quant_conv.bias").double().reshape(VAE_Z_CHANNELS)
        xe_w = self.st.get("decoder.x_embedder.weight").double()
        xe_b = self.st.get("decoder.x_embedder.bias").double()
        self.z_fold_w = (xe_w @ pqc_w).float().contiguous()
        self.z_fold_b = (xe_w @ pqc_b + xe_b).float().contiguous()
        reg_t = self.st.get("decoder.register_tokens").float().reshape(VAE_NUM_REG_TOKENS, dim)
        self.suf_tokens_bf16 = torch.cat(
            [reg_t, torch.zeros(1, dim, dtype=torch.float32)], dim=0
        ).to(torch.bfloat16).contiguous()

        use_cache = (
            os.environ.get("H3_WEIGHT_CACHE", "1").strip() != "0"
            and hasattr(ttnn, "load_tensor")
            and hasattr(ttnn, "dump_tensor")
        )
        cache_dir = None
        cache_sig: dict[str, object] = {}
        cache_files: list[str] = []
        cache_hit = False
        if use_cache:
            try:
                import h3_weight_cache as wc

                cache_sig, cache_files = self._vae_weight_cache_spec()
                cache_dir = wc.resolve_cache_dir(
                    wc.get_weight_cache_root(), self.ckpt, component="vae_dec", sig=cache_sig
                )
                if self._try_load_from_weight_cache(cache_dir, cache_sig, cache_files):
                    kind_tag = "Image2D" if self.is_image_2d else "Video3D"
                    if self.verbose:
                        print(
                            f"  [h3-vae-fast] DP={self.tp} {kind_tag} flatbuffer cache hit "
                            f"({self.nblocks} blocks in {time.perf_counter() - t0:.2f}s | "
                            f"hi_prec={self.hi_prec} bf16_act={self.bf16_act} hifi4={self.hifi4_prec})",
                            flush=True,
                        )
                    cache_hit = True
            except Exception as exc:
                cache_dir = None
                if self.verbose:
                    print(f"  [h3-vae-fast] weight cache unavailable ({exc})", flush=True)
        if cache_hit:
            self.st.close()
            return

        self.no_w = self._rep(g("decoder.norm_out.weight").reshape(1, 1, 1, dim))
        self.no_b = self._rep(g("decoder.norm_out.bias").reshape(1, 1, 1, dim))
        po_w = g("decoder.proj_out.weight").t().contiguous()
        po_b = g("decoder.proj_out.bias").reshape(1, 1, 1, -1)
        self.po_w = self._rep(po_w)
        self.po_b = self._rep(po_b)
        self.z_ext_w_f32 = self._rep(
            build_vae_z_embed_weight(self.z_fold_w, self.z_fold_b, self.suf_tokens_bf16), ttnn.float32
        )

        for i in range(self.nblocks):
            p = f"decoder.transformer_blocks.{i}."
            wqkv = g(p + "attn.to_qkv.weight").view(heads, QKV_CHUNKS, VAE_HDIM, dim)
            bqkv = g(p + "attn.to_qkv.bias").view(heads, QKV_CHUNKS, VAE_HDIM)
            wq = wqkv[:, 0].index_select(1, vae_perm).reshape(dim, dim)
            wk = wqkv[:, 1].index_select(1, vae_perm).reshape(dim, dim)
            wv = wqkv[:, 2].reshape(dim, dim)
            bq = bqkv[:, 0].index_select(1, vae_perm).reshape(dim)
            bk = bqkv[:, 1].index_select(1, vae_perm).reshape(dim)
            bv = bqkv[:, 2].reshape(dim)
            qkv_w = torch.cat([wq, wk, wv], dim=0).t().contiguous()
            qkv_b = torch.cat([bq, bk, bv], dim=0).reshape(1, 1, 1, QKV_CHUNKS * dim)

            # Fold learned LayerScale (scale1, scale2) into to_out & ff2 weights+biases (exact!)
            s1 = g(p + "scale1")
            wo = (g(p + "attn.to_out.weight") * s1.unsqueeze(1)).t().contiguous()
            bo = (g(p + "attn.to_out.bias") * s1).reshape(1, 1, 1, dim)

            w1_swi = prepare_for_fused_swiglu(g(p + "ff.w1.weight").t().contiguous(), ndev=1, gate_is_first=True)
            b1_swi = prepare_for_fused_swiglu(
                g(p + "ff.w1.bias").reshape(1, 2 * ff), ndev=1, gate_is_first=True
            ).reshape(1, 1, 1, 2 * ff)

            s2 = g(p + "scale2")
            w2 = (g(p + "ff.w2.weight") * s2.unsqueeze(1)).t().contiguous()
            b2 = (g(p + "ff.w2.bias") * s2).reshape(1, 1, 1, dim)

            w_dt = ttnn.bfloat16 if getattr(self, "hi_prec", False) else ttnn.bfloat8_b
            self.W.append(
                {
                    "n1": self._rep(g(p + "norm1.weight").reshape(1, 1, 1, dim)),
                    "n2": self._rep(g(p + "norm2.weight").reshape(1, 1, 1, dim)),
                    "qkv_w": self._rep(qkv_w, w_dt),
                    "qkv_b": self._rep(qkv_b),
                    "out_w": self._rep(wo, w_dt),
                    "out_b": self._rep(bo),
                    "ff1_w": self._rep(w1_swi, w_dt),
                    "ff1_b": self._rep(b1_swi),
                    "ff2_w": self._rep(w2, w_dt),
                    "ff2_b": self._rep(b2),
                }
            )
            if self.verbose and (i + 1) % PROGRESS_LOG_STEP == 0:
                kind_tag = "Image2D" if self.is_image_2d else "Video3D"
                prec_tag = (
                    f" | hi_prec={self.hi_prec} bf16_act={self.bf16_act} hifi4={self.hifi4_prec}"
                    if (i + 1) == self.nblocks
                    else ""
                )
                print(
                    f"  [h3-vae-fast] DP={self.tp} {kind_tag} resident: {i + 1}/{self.nblocks} blocks "
                    f"({time.perf_counter() - t0:.1f}s{prec_tag})",
                    flush=True,
                )
        if use_cache and cache_dir is not None:
            self._save_to_weight_cache(cache_dir, cache_sig, cache_files)
        self.st.close()

    def precision_summary(self) -> dict[str, bool]:
        """Return effective precision flags for telemetry/health/startup observability."""
        return {
            "hi_prec": bool(getattr(self, "hi_prec", False)),
            "bf16_act": bool(getattr(self, "bf16_act", False)),
            "hifi4": bool(getattr(self, "hifi4_prec", False)),
        }

    def release_traces(self) -> None:
        """Atomically release captured TT-Metal VAE traces + persistent IO buffers before FLUX 3 runs."""
        traces = getattr(self, "_traces", None)
        if not traces:
            return
        ttnn.synchronize_device(self.mesh)
        for tid, in_x, out_rm in list(traces.values()):
            try:
                ttnn.release_trace(self.mesh, tid)
            except Exception:
                pass
            for t in (in_x, out_rm):
                try:
                    ttnn.deallocate(t)
                except Exception:
                    pass
        traces.clear()

    def _set_context(self, rope_table: torch.Tensor, S: int) -> None:
        # Hash full RoPE bytes so transposed non-square/portrait tiles with (0,0,0) endpoints never collide.
        r = rope_table.float()
        c_raw = r[0, :, 0, :, 0, 0]
        s_raw = r[0, :, 0, :, 1, 0]
        sig = _vae_rope_sig(r, S)
        if sig == self._ctx_sig:
            return
        self.release_traces()
        for attr in ("cos_tt", "sin_tt"):
            t = getattr(self, attr, None)
            if t is not None:
                ttnn.deallocate(t)
                setattr(self, attr, None)
        for cos_b, sin_b, cu in self._batch_ctx.values():
            ttnn.deallocate(cos_b)
            ttnn.deallocate(sin_b)
            ttnn.deallocate(cu)
        self._batch_ctx.clear()
        self._ctx_sig = None
        self.S = S
        self.S_pad = _align_up(S, TILE)
        rot_h = int(c_raw.shape[-1])
        if self.S_pad > S:
            c_pad = torch.cat([c_raw, torch.ones(self.S_pad - S, rot_h, dtype=c_raw.dtype)], dim=0)
            s_pad = torch.cat([s_raw, torch.zeros(self.S_pad - S, rot_h, dtype=s_raw.dtype)], dim=0)
        else:
            c_pad, s_pad = c_raw, s_raw
        cos_v, sin_v = prepare_rope_tables(
            torch.cat([c_pad, c_pad], dim=-1),
            torch.cat([s_pad, s_pad], dim=-1),
            VAE_HDIM,
        )
        if getattr(self, "use_halfsplit_rope", False):
            cos_v, sin_v = to_halfsplit_rope(cos_v, sin_v)
        cos_tt = self._rep(cos_v.reshape(1, 1, self.S_pad, VAE_HDIM), ttnn.float32)
        try:
            sin_tt = self._rep(sin_v.reshape(1, 1, self.S_pad, VAE_HDIM), ttnn.float32)
        except BaseException:
            try:
                ttnn.deallocate(cos_tt)
            except Exception:
                pass
            raise
        self.cos_tt = cos_tt
        self.sin_tt = sin_tt
        self._ctx_sig = sig

        if S >= VAE_LARGE_S_THRESH:
            qc, kc = VAE_SDPA_Q_LARGE, VAE_SDPA_K_LARGE
        else:
            max_t = max(TILE, (self.S_pad // TILE) * TILE)
            qc = min(VAE_SDPA_CHUNK_SMALL, max_t)
            kc = min(VAE_SDPA_CHUNK_SMALL, max_t)
        self.pc_sdpa = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.grid,
            q_chunk_size=qc,
            k_chunk_size=kc,
            exp_approx_mode=False,
        )

    def _get_batch_ctx(self, b_card: int) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
        key = (self._ctx_sig, b_card)
        cached = self._batch_ctx.get(key)
        if cached is not None:
            return cached
        cos_b = sin_b = cu = None
        try:
            cos_b = ttnn.repeat(self.cos_tt, (1, 1, b_card, 1))
            sin_b = ttnn.repeat(self.sin_tt, (1, 1, b_card, 1))
            seqlens = [0]
            for bi in range(b_card):
                seqlens.append(bi * self.S_pad + self.S)
                if self.S_pad > self.S:
                    seqlens.append((bi + 1) * self.S_pad)
            cu = ttnn.from_torch(
                torch.tensor(seqlens, dtype=torch.int32),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
        except BaseException:
            for t in (cu, sin_b, cos_b):
                if t is not None:
                    try:
                        ttnn.deallocate(t)
                    except Exception:
                        pass
            raise
        self._batch_ctx[key] = (cos_b, sin_b, cu)
        return cos_b, sin_b, cu

    def _run_mesh_tensor(
        self,
        x: ttnn.Tensor,
        b_card: int = 1,
        *,
        own_x: bool = True,
        untilize_out: bool = False,
    ) -> ttnn.Tensor:
        S, S_pad = self.S, self.S_pad
        eff_s = b_card * S_pad
        is_large = eff_s >= VAE_LARGE_S_THRESH
        mm_cfg = self.mm_cfg_large if is_large else self.mm_cfg_small
        mm_qkv = self.mm_cfg_qkv_large if is_large else self.mm_cfg_small
        mm_ff1 = getattr(self, "mm_cfg_ff1_large", mm_cfg) if is_large else self.mm_cfg_small
        if is_large:
            if (S_pad % VAE_SDPA_Q_TILE_MULT == 0) and getattr(self, "pc_sdpa_q160", None) is not None:
                pc_sdpa = self.pc_sdpa_q160
            elif self.pc_sdpa_large is not None:
                pc_sdpa = self.pc_sdpa_large
            else:
                pc_sdpa = self.pc_sdpa
        else:
            pc_sdpa = self.pc_sdpa
        if b_card > 1:
            cos_use, sin_use, cu_use = self._get_batch_ctx(b_card)
        else:
            cos_use, sin_use, cu_use = self.cos_tt, self.sin_tt, None
        dim, heads = getattr(self, "dim", VAE_DIM), getattr(self, "heads", VAE_HEADS)
        log_s = ttnn.Shape([1, heads, S, VAE_HDIM])
        pad_s = ttnn.Shape([1, heads, S_pad, VAE_HDIM])
        full_s = ttnn.Shape([1, 1, S_pad, dim])

        x_cur = x
        own_x_cur = own_x
        h = None
        lofi_s = getattr(self, "lofi_blk_start", VAE_LOFI_BLK_START)
        lofi_e = getattr(self, "lofi_blk_end", VAE_LOFI_BLK_END)
        use_hs = getattr(self, "use_halfsplit_rope", False)
        use_lofi_sdpa = getattr(self, "use_lofi_sdpa", False) and ((b_card * S_pad) % VAE_LOFI_SDPA_ALIGN == 0)
        succeeded = False
        ln = None
        q_1 = k_1 = v_1 = q = k = v = v_h = at = at_in = o_p = h2 = f1 = f2 = None
        try:
            act_dt = ttnn.bfloat16 if getattr(self, "bf16_act", False) else ttnn.bfloat8_b
            use_hifi4 = bool(getattr(self, "hifi4_prec", False))
            ck_hi = self.ck_hifi4 if use_hifi4 else self.ck_hifi2
            if use_hifi4:
                if is_large:
                    mm_cfg = getattr(self, "mm_cfg_large_hifi4", None) or _cap_hifi4_mm_cfg(mm_cfg)
                    mm_qkv = getattr(self, "mm_cfg_qkv_large_hifi4", None) or _cap_hifi4_mm_cfg(mm_qkv)
                    mm_ff1 = getattr(self, "mm_cfg_ff1_large_hifi4", None) or _cap_hifi4_mm_cfg(mm_ff1)
                else:
                    mm_small_h4 = getattr(self, "mm_cfg_small_hifi4", None) or _cap_hifi4_mm_cfg(mm_cfg)
                    mm_cfg = mm_small_h4
                    mm_qkv = mm_small_h4
                    mm_ff1 = mm_small_h4
            h = ttnn.experimental.dit_fused_distributed_rmsnorm(
                x_cur, None, self.mesh, [], topology=ttnn.Topology.Linear, epsilon=VAE_EPS,
                weight=self.W[0]["n1"], dtype=act_dt, compute_kernel_config=self.ck_hifi4,
            )
            for idx, b in enumerate(self.W):
                in_mid = lofi_s <= idx <= lofi_e
                ck_mm = self.ck_lofi if in_mid else ck_hi
                ck_sdpa = self.ck_lofi if (use_lofi_sdpa and in_mid) else ck_hi
                q_1, k_1, v_1 = ttnn.experimental.minimal_matmul_split(
                    h, b["qkv_w"], bias_tensor=b["qkv_b"], chunks=QKV_CHUNKS, dim=-1,
                    config=mm_qkv, dtype=ttnn.bfloat16, compute_kernel_config=ck_mm,
                )
                ttnn.deallocate(h)
                h = None
                if use_hs:
                    q, k, v = self.bh_kernels.qkv_nrs_halfsplit_bfp8(
                        q_1, k_1, v_1, self.ones_qk32, self.ones_qk32, cos_use, sin_use,
                        heads, out_dtype=act_dt, kv_dtype=act_dt, hgrp=getattr(self, "hs_hgrp", VAE_HS_HGRP_VIDEO),
                    )
                    ttnn.deallocate(q_1); q_1 = None
                    ttnn.deallocate(k_1); k_1 = None
                    ttnn.deallocate(v_1); v_1 = None
                else:
                    q = ttnn.experimental.dit_fused_distributed_rmsnorm(
                        q_1, None, self.mesh, [], topology=ttnn.Topology.Linear, epsilon=VAE_EPS,
                        num_heads_per_device=heads, per_head_norm=True,
                        transformation_mat=self.tmat_tt, rope_cos=cos_use, rope_sin=sin_use,
                        dtype=act_dt, compute_kernel_config=self.ck_hifi4,
                    )
                    k = ttnn.experimental.dit_fused_distributed_rmsnorm(
                        k_1, None, self.mesh, [], topology=ttnn.Topology.Linear, epsilon=VAE_EPS,
                        num_heads_per_device=heads, per_head_norm=True,
                        transformation_mat=self.tmat_tt, rope_cos=cos_use, rope_sin=sin_use,
                        dtype=act_dt, compute_kernel_config=self.ck_hifi4,
                    )
                    ttnn.deallocate(q_1); q_1 = None
                    ttnn.deallocate(k_1); k_1 = None
                    if act_dt == ttnn.bfloat8_b and getattr(self, "bh_kernels", None) is not None and hasattr(self.bh_kernels, "v_split_bfp8"):
                        v = self.bh_kernels.v_split_bfp8(v_1, heads)
                        ttnn.deallocate(v_1); v_1 = None
                    else:
                        v_h, _, _ = ttnn.experimental.nlp_create_qkv_heads(
                            v_1, num_heads=heads, num_kv_heads=0, transpose_k_heads=False,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        )
                        ttnn.deallocate(v_1); v_1 = None
                        if act_dt == ttnn.bfloat8_b:
                            v = ttnn.typecast(v_h, ttnn.bfloat8_b)
                            ttnn.deallocate(v_h); v_h = None
                        else:
                            v = v_h
                            v_h = None

                if b_card > 1:
                    at = ttnn.transformer.scaled_dot_product_attention(
                        q, k, v, is_causal=False, cu_window_seqlens=cu_use, program_config=pc_sdpa,
                        compute_kernel_config=ck_sdpa, output_concat_heads=True,
                    )
                    at_f = at
                else:
                    if S < S_pad:
                        qv = ttnn.reshape(q, log_s, pad_s)
                        kv = ttnn.reshape(k, log_s, pad_s)
                        vv = ttnn.reshape(v, log_s, pad_s)
                    else:
                        qv, kv, vv = q, k, v
                    at = ttnn.transformer.scaled_dot_product_attention(
                        qv, kv, vv, is_causal=False, program_config=pc_sdpa,
                        compute_kernel_config=ck_sdpa, output_concat_heads=True,
                    )
                    at_f = ttnn.reshape(at, full_s, full_s) if S < S_pad else at
                ttnn.deallocate(q); q = None
                ttnn.deallocate(k); k = None
                ttnn.deallocate(v); v = None
                if at_f.dtype != act_dt:
                    at_in = ttnn.typecast(at_f, act_dt)
                    ttnn.deallocate(at); at = None
                else:
                    at_in = at_f
                o_p = ttnn.experimental.minimal_matmul(
                    at_in, b["out_w"], bias_tensor=b["out_b"],
                    config=mm_qkv, dtype=ttnn.bfloat16, compute_kernel_config=ck_mm,
                )
                if at_in is at_f:
                    ttnn.deallocate(at); at = None; at_in = None
                else:
                    ttnn.deallocate(at_in); at_in = None

                # L1-resident fused add + RMSNorm -> act_dt (BFP8 or BF16, zero DRAM bounce of y!)
                y, h2 = self.bh_kernels.add_rmsnorm_bfp8(x_cur, o_p, b["n2"], out_dtype=act_dt)
                ttnn.deallocate(o_p); o_p = None
                if own_x_cur or idx > 0:
                    ttnn.deallocate(x_cur)
                x_cur = y
                own_x_cur = True

                f1 = ttnn.experimental.minimal_matmul(
                    h2, b["ff1_w"], bias_tensor=b["ff1_b"], config=mm_ff1,
                    dtype=act_dt, compute_kernel_config=ck_mm, fuse_swiglu=True,
                )
                ttnn.deallocate(h2); h2 = None
                f2 = ttnn.experimental.minimal_matmul(
                    f1, b["ff2_w"], bias_tensor=b["ff2_b"],
                    config=mm_cfg, dtype=ttnn.bfloat16, compute_kernel_config=ck_mm,
                )
                ttnn.deallocate(f1); f1 = None
                if idx + 1 < len(self.W):
                    z, h = self.bh_kernels.add_rmsnorm_bfp8(x_cur, f2, self.W[idx + 1]["n1"], out_dtype=act_dt)
                else:
                    z = ttnn.add(x_cur, f2)
                ttnn.deallocate(f2); f2 = None
                ttnn.deallocate(x_cur)
                x_cur = z
            ln = ttnn.layer_norm(x_cur, weight=self.no_w, bias=self.no_b, epsilon=VAE_EPS)
            if own_x_cur:
                ttnn.deallocate(x_cur)
                x_cur = None
            succeeded = True
        finally:
            if not succeeded:
                seen_ids: set[int] = set()
                for _t in (h, q_1, k_1, v_1, q, k, v, v_h, at, at_in, o_p, h2, f1, f2, ln):
                    if _t is not None and id(_t) not in seen_ids:
                        seen_ids.add(id(_t))
                        try:
                            if not hasattr(_t, "is_allocated") or _t.is_allocated():
                                ttnn.deallocate(_t)
                        except Exception:
                            pass
                if x_cur is not None and own_x_cur and id(x_cur) not in seen_ids:
                    try:
                        if not hasattr(x_cur, "is_allocated") or x_cur.is_allocated():
                            ttnn.deallocate(x_cur)
                    except Exception:
                        pass
            elif h is not None:
                try:
                    if not hasattr(h, "is_allocated") or h.is_allocated():
                        ttnn.deallocate(h)
                except Exception:
                    pass

        out = None
        try:
            po_ck = self.ck_hifi4 if getattr(self, "hifi4_prec", False) else self.ck_hifi2
            out = ttnn.experimental.minimal_matmul(
                ln, self.po_w, bias_tensor=self.po_b, config=mm_cfg,
                compute_kernel_config=po_ck,
            )
        finally:
            ttnn.deallocate(ln)
        if untilize_out and hasattr(ttnn, "untilize"):
            try:
                out_rm = ttnn.untilize(out, use_multicore=True)
            finally:
                ttnn.deallocate(out)
            return out_rm
        return out

    def _embed_z_from_dev(self, z_tt: ttnn.Tensor, *, dealloc_z: bool = True) -> ttnn.Tensor:
        z_in = z_tt
        dealloc_in = dealloc_z
        xf = None
        try:
            if getattr(z_tt, "layout", None) == ttnn.ROW_MAJOR_LAYOUT and hasattr(ttnn, "tilize"):
                z_in = ttnn.tilize(z_tt, use_multicore=True)
                if dealloc_z:
                    ttnn.deallocate(z_tt)
                dealloc_in = True
            xf = ttnn.linear(z_in, self.z_ext_w_f32, compute_kernel_config=self.ck_hifi4)
            if dealloc_in:
                ttnn.deallocate(z_in)
                z_in = None
                dealloc_in = False
            xb = ttnn.typecast(xf, ttnn.bfloat16)
            ttnn.deallocate(xf)
            xf = None
            return xb
        finally:
            if dealloc_in and z_in is not None:
                try:
                    if not hasattr(z_in, "is_allocated") or z_in.is_allocated():
                        ttnn.deallocate(z_in)
                except Exception:
                    pass
            if xf is not None:
                try:
                    if not hasattr(xf, "is_allocated") or xf.is_allocated():
                        ttnn.deallocate(xf)
                except Exception:
                    pass

    def _run_z_wave_traced(
        self, z_slice: torch.Tensor, b_card: int, n_patch: int, n_active: int
    ) -> tuple[ttnn.Tensor, bool, bool]:
        """Zero-allocation hot path: copy_host_to_device_tensor -> traced (tilize + z_embed + 36 blocks + untilize)."""
        tmpl = self._get_z_tmpl(b_card, n_patch)
        if n_active == self.tp:
            tmpl[:, :, :n_patch, :VAE_Z_CHANNELS] = z_slice.reshape(self.tp, b_card, n_patch, VAE_Z_CHANNELS).float()
        else:
            tmpl = tmpl.clone()
            tmpl[n_active:] = 0.0
            for c in range(n_active):
                tmpl[c, :, :n_patch, :VAE_Z_CHANNELS] = z_slice[c * b_card : (c + 1) * b_card].float()
        z_4d = tmpl.reshape(self.tp, 1, b_card * self.S_pad, VAE_Z_EMBED_K)
        can_trace = (
            getattr(self, "use_trace", False)
            and hasattr(ttnn, "begin_trace_capture")
            and hasattr(ttnn, "untilize")
            and hasattr(ttnn, "copy_host_to_device_tensor")
        )
        if not can_trace:
            x_tt = self._dev_embed_z(z_slice, b_card, n_patch, n_active)
            return self._run_mesh_tensor(x_tt, b_card=b_card), True, False
        mapper = getattr(self, "_shard_mapper", None) or ttnn.ShardTensorToMesh(self.mesh, dim=0)
        stage_layout = ttnn.ROW_MAJOR_LAYOUT if hasattr(ttnn, "tilize") else ttnn.TILE_LAYOUT
        tkey = (
            self._ctx_sig,
            b_card,
            n_patch,
            bool(getattr(self, "hi_prec", False)),
            bool(getattr(self, "bf16_act", False)),
            bool(getattr(self, "hifi4_prec", False)),
            bool(getattr(self, "use_lofi_sdpa", False)),
        )
        rec = self._traces.get(tkey)
        if rec is None:
            if self._traces:
                self.release_traces()
            if tkey not in self._warmed_trace_keys:
                z_tt = ttnn.from_torch(
                    z_4d,
                    dtype=ttnn.float32,
                    layout=stage_layout,
                    device=self.mesh,
                    mesh_mapper=mapper,
                )
                x_tt = self._embed_z_from_dev(z_tt, dealloc_z=True)
                out_warm = self._run_mesh_tensor(x_tt, b_card=b_card, own_x=True, untilize_out=True)
                ttnn.synchronize_device(self.mesh)
                self._warmed_trace_keys.add(tkey)
                return out_warm, True, True
            in_z = ttnn.from_torch(
                z_4d,
                dtype=ttnn.float32,
                layout=stage_layout,
                device=self.mesh,
                mesh_mapper=mapper,
            )
            ttnn.synchronize_device(self.mesh)
            tid = None
            out_rm = None
            try:
                tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
                try:
                    x_tr = self._embed_z_from_dev(in_z, dealloc_z=False)
                    out_rm = self._run_mesh_tensor(x_tr, b_card=b_card, own_x=True, untilize_out=True)
                finally:
                    ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
                ttnn.execute_trace(self.mesh, tid, cq_id=0, blocking=False)
                self._traces[tkey] = (tid, in_z, out_rm)
                return out_rm, False, True
            except BaseException:
                if tid is not None:
                    try:
                        ttnn.release_trace(self.mesh, tid)
                    except Exception:
                        pass
                for _t in (out_rm, in_z):
                    if _t is not None:
                        try:
                            if not hasattr(_t, "is_allocated") or _t.is_allocated():
                                ttnn.deallocate(_t)
                        except Exception:
                            pass
                raise
        tid, in_z, out_rm = rec
        z_host = ttnn.from_torch(
            z_4d,
            dtype=ttnn.float32,
            layout=stage_layout,
            mesh_mapper=mapper,
        )
        ttnn.copy_host_to_device_tensor(z_host, in_z)
        ttnn.execute_trace(self.mesh, tid, cq_id=0, blocking=False)
        return out_rm, False, True

    def run(self, x_embedded: torch.Tensor, rope_table: torch.Tensor) -> torch.Tensor:
        """Drop-in single-tile decode compatible with h7_vae.H3VAEDecoder.run."""
        dim = getattr(self, "dim", VAE_DIM)
        S = int(x_embedded.shape[0])
        self._set_context(rope_table, S)
        x_pad = torch.zeros(1, 1, self.S_pad, dim, dtype=torch.bfloat16)
        x_pad[0, 0, :S] = x_embedded.to(torch.bfloat16)
        x_tt = self._rep(x_pad)
        out_tt = self._run_mesh_tensor(x_tt)
        try:
            return ttnn.to_torch(ttnn.get_device_tensors(out_tt)[0]).reshape(-1, self.out_dim)[:S].contiguous()
        finally:
            ttnn.deallocate(out_tt)

    def run_group_dp(
        self,
        xs_per_card: list[list[torch.Tensor]],
        rope_table: torch.Tensor,
    ) -> list[list[torch.Tensor]]:
        """DP=N multi-tile batched decode across len(xs_per_card) <= self.tp cards (zero-padded unused tail shards)."""
        dim = getattr(self, "dim", VAE_DIM)
        n_active = len(xs_per_card)
        if n_active < 1 or n_active > self.tp:
            raise ValueError(f"run_group_dp expects 1..{self.tp} card groups, got {n_active}")
        b_card = len(xs_per_card[0])
        if b_card < 1 or any(len(xs) != b_card for xs in xs_per_card):
            raise ValueError("run_group_dp requires matching non-empty batch size per active card")
        S = int(xs_per_card[0][0].shape[0])
        self._set_context(rope_table, S)
        x_all = torch.zeros(self.tp, 1, b_card * self.S_pad, dim, dtype=torch.bfloat16)
        for c in range(n_active):
            for bi in range(b_card):
                if int(xs_per_card[c][bi].shape[0]) != S:
                    raise ValueError(f"run_group_dp length mismatch: {xs_per_card[c][bi].shape[0]} vs {S}")
                x_all[c, 0, bi * self.S_pad : bi * self.S_pad + S] = xs_per_card[c][bi].to(torch.bfloat16)
        mapper = getattr(self, "_shard_mapper", None) or ttnn.ShardTensorToMesh(self.mesh, dim=0)
        x_tt = ttnn.from_torch(
            x_all,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            mesh_mapper=mapper,
        )
        out_tt = self._run_mesh_tensor(x_tt, b_card=b_card)
        try:
            devs = ttnn.get_device_tensors(out_tt)
            results: list[list[torch.Tensor]] = []
            for c in range(n_active):
                oc_all = ttnn.to_torch(devs[c]).reshape(b_card, self.S_pad, self.out_dim)
                results.append([oc_all[bi, :S].contiguous() for bi in range(b_card)])
            return results
        finally:
            ttnn.deallocate(out_tt)

    def run_pair(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        rope_table: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """DP parallel decode of TWO same-geometry tiles simultaneously (Card 0 = x0, Card 1 = x1, ZERO CCL!)."""
        o0s, o1s = self.run_group_dp([[x0], [x1]], rope_table)
        return o0s[0], o1s[0]

    def run_group(
        self,
        xs_c0: list[torch.Tensor],
        xs_c1: list[torch.Tensor],
        rope_table: torch.Tensor,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """DP=2 backward-compatible multi-tile batched decode wrapper around run_group_dp."""
        o0s, o1s = self.run_group_dp([xs_c0, xs_c1], rope_table)
        return o0s, o1s

    def run_batch(self, tiles: list[tuple[torch.Tensor, torch.Tensor]]) -> list[torch.Tensor]:
        """Decode an arbitrary list of (x_embedded, rope_table) tiles using DP=self.tp multi-tile batching."""
        n = len(tiles)
        outputs: list[torch.Tensor | None] = [None] * n
        groups: dict[tuple, list[int]] = {}
        for idx, (xe, rp) in enumerate(tiles):
            key = _vae_rope_sig(rp, int(xe.shape[0]))
            groups.setdefault(key, []).append(idx)
        max_bc = getattr(self, "max_batch_per_card", VAE_MAX_BATCH_PER_CARD)
        for idxs in groups.values():
            s_len = int(tiles[idxs[0]][0].shape[0])
            can_multi = self.tp >= 2 and s_len <= VAE_BATCH_MAX_S
            pos = 0
            while pos + self.tp <= len(idxs) and self.tp >= 2:
                rem_waves = (len(idxs) - pos) // self.tp
                b_card = min(max_bc, rem_waves) if can_multi else 1
                card_idxs = [idxs[pos + c * b_card : pos + (c + 1) * b_card] for c in range(self.tp)]
                card_outs = self.run_group_dp(
                    [[tiles[k][0] for k in ci] for ci in card_idxs],
                    tiles[card_idxs[0][0]][1],
                )
                for ci, co in zip(card_idxs, card_outs):
                    for k, o in zip(ci, co):
                        outputs[k] = o
                pos += self.tp * b_card
            rem = len(idxs) - pos
            if rem == 1:
                i_last = idxs[pos]
                outputs[i_last] = self.run(tiles[i_last][0], tiles[i_last][1])
            elif rem > 1:
                tail_idxs = idxs[pos:]
                tail_outs = self.run_group_dp([[tiles[k][0]] for k in tail_idxs], tiles[tail_idxs[0]][1])
                for k, co in zip(tail_idxs, tail_outs):
                    outputs[k] = co[0]
        return [o for o in outputs if o is not None]

    def _get_z_tmpl(self, b_card: int, n_patch: int) -> torch.Tensor:
        cache = getattr(self, "_z_tmpl_cache", None)
        if cache is None:
            cache = {}
            self._z_tmpl_cache = cache
        key = (b_card, n_patch, self.S_pad)
        tmpl = cache.get(key)
        if tmpl is None:
            if len(cache) >= 4:
                cache.clear()
            with torch.inference_mode(False):
                tmpl = torch.zeros(self.tp, b_card, self.S_pad, VAE_Z_EMBED_K, dtype=torch.float32)
                tmpl[:, :, :n_patch, VAE_Z_CHANNELS] = 1.0
                for r in range(VAE_NUM_SUFFIX_TOKENS):
                    tmpl[:, :, n_patch + r, VAE_Z_CHANNELS + 1 + r] = 1.0
            cache[key] = tmpl
        return tmpl

    def _dev_embed_z(self, z_slice: torch.Tensor, b_card: int, n_patch: int, n_active: int) -> ttnn.Tensor:
        """On-device K=32 HiFi4 matmul: post_quant_conv + x_embedder + bias + suffix tokens (~1.8ms vs 87ms CPU!)."""
        tmpl = self._get_z_tmpl(b_card, n_patch)
        if n_active == self.tp:
            tmpl[:, :, :n_patch, :VAE_Z_CHANNELS] = z_slice.reshape(self.tp, b_card, n_patch, VAE_Z_CHANNELS).float()
        else:
            tmpl = tmpl.clone()
            tmpl[n_active:] = 0.0
            for c in range(n_active):
                tmpl[c, :, :n_patch, :VAE_Z_CHANNELS] = z_slice[c * b_card : (c + 1) * b_card].float()
        z_tt = ttnn.from_torch(
            tmpl.reshape(self.tp, 1, b_card * self.S_pad, VAE_Z_EMBED_K),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
        )
        xf = None
        try:
            xf = ttnn.linear(z_tt, self.z_ext_w_f32, compute_kernel_config=self.ck_hifi4)
            ttnn.deallocate(z_tt)
            z_tt = None
            xb = ttnn.typecast(xf, ttnn.bfloat16)
            ttnn.deallocate(xf)
            xf = None
            return xb
        finally:
            for _t in (z_tt, xf):
                if _t is not None:
                    try:
                        if not hasattr(_t, "is_allocated") or _t.is_allocated():
                            ttnn.deallocate(_t)
                    except Exception:
                        pass

    def _get_d2h_host_buf(self, b_card: int, slot: int = 0) -> ttnn.Tensor:
        """Return a persistent pre-faulted ROW_MAJOR host mesh tensor (2-slot ping-pong) for fast D2H."""
        bufs = getattr(self, "_d2h_host_bufs", None)
        if bufs is None:
            bufs = OrderedDict()
            self._d2h_host_bufs = bufs
        backings = getattr(self, "_d2h_host_tensors", None)
        if backings is None:
            backings = {}
            self._d2h_host_tensors = backings
        key = (int(b_card), int(self.S_pad), int(self.out_dim), int(slot) & 1)
        hb = bufs.get(key)
        if hb is not None:
            bufs.move_to_end(key)
            return hb
        while len(bufs) >= VAE_D2H_HOST_BUF_CACHE_MAX:
            old_k, _ = bufs.popitem(last=False)
            backings.pop(old_k, None)
        mapper = getattr(self, "_shard_mapper", None) or ttnn.ShardTensorToMesh(self.mesh, dim=0)
        with torch.inference_mode(False):
            backing = torch.empty(
                (self.tp, 1, int(b_card) * int(self.S_pad), int(self.out_dim)), dtype=torch.bfloat16
            )
        hb = ttnn.from_torch(
            backing,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=mapper,
        )
        bufs[key] = hb
        backings[key] = backing
        return hb

    def _read_mesh_shards(
        self,
        out_tt: ttnn.Tensor,
        n_active: int,
        b_card: int,
        n_patch: int,
        out_packed: torch.Tensor | None = None,
        pos: int = 0,
        *,
        already_rm: bool = False,
        own_out: bool = True,
        d2h_slot: int = 0,
        async_copy: bool = False,
    ) -> list[torch.Tensor] | concurrent.futures.Future | None:
        """On-device multicore untilize (~0.5ms) + pre-faulted copy_device_to_host_tensor D2H directly into out_packed."""
        src_tt = out_tt
        dealloc_src = own_out
        is_rm = bool(already_rm)
        in_inf_mode = torch.is_inference_mode_enabled()
        if (not already_rm) and hasattr(ttnn, "untilize"):
            try:
                src_tt = ttnn.untilize(out_tt, use_multicore=True)
            finally:
                if own_out:
                    try:
                        if not hasattr(out_tt, "is_allocated") or out_tt.is_allocated():
                            ttnn.deallocate(out_tt)
                    except Exception:
                        pass
            dealloc_src = True
            is_rm = True
        try:
            use_fast_d2h = (
                is_rm
                and n_active >= 2
                and os.environ.get("H7_VAE_FAST_D2H", "1").strip() != "0"
                and hasattr(ttnn, "copy_device_to_host_tensor")
                and hasattr(ttnn, "from_torch")
                and hasattr(ttnn, "ShardTensorToMesh")
                and hasattr(ttnn, "ROW_MAJOR_LAYOUT")
            )
            if use_fast_d2h:
                host_buf = self._get_d2h_host_buf(b_card, slot=d2h_slot)
                ttnn.copy_device_to_host_tensor(src_tt, host_buf, blocking=True)
                hdevs = ttnn.get_device_tensors(host_buf)[:n_active]

                def _fetch_host(args: tuple[int, ttnn.Tensor]) -> torch.Tensor | None:
                    with torch.inference_mode(in_inf_mode):
                        c_idx, h_t = args
                        t_raw = h_t.to_torch() if hasattr(h_t, "to_torch") else ttnn.to_torch(h_t)
                        oc = t_raw.reshape(b_card, self.S_pad, self.out_dim)[:, :n_patch, :]
                        if out_packed is not None:
                            dst0 = pos + c_idx * b_card
                            dst1 = min(int(out_packed.shape[0]), dst0 + b_card)
                            if dst1 > dst0:
                                out_packed[dst0:dst1].copy_(oc[: dst1 - dst0])
                            return None
                        return oc.clone()

                pool = getattr(self, "_d2h_pool", None)
                if pool is None:
                    pool = concurrent.futures.ThreadPoolExecutor(max_workers=self.tp)
                    self._d2h_pool = pool
                if async_copy and out_packed is not None:
                    copy_pool = getattr(self, "_copy_coord_pool", None)
                    if copy_pool is None:
                        copy_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                        self._copy_coord_pool = copy_pool
                    hdevs_snap = list(enumerate(hdevs))
                    return copy_pool.submit(lambda: list(pool.map(_fetch_host, hdevs_snap)))
                res = list(pool.map(_fetch_host, list(enumerate(hdevs))))
                return None if out_packed is not None else res

            devs = ttnn.get_device_tensors(src_tt)[:n_active]

            def _fetch(args: tuple[int, ttnn.Tensor]) -> torch.Tensor | None:
                with torch.inference_mode(in_inf_mode):
                    c_idx, d_t = args
                    oc = ttnn.to_torch(d_t).reshape(b_card, self.S_pad, self.out_dim)[:, :n_patch, :]
                    if out_packed is not None:
                        dst0 = pos + c_idx * b_card
                        dst1 = min(int(out_packed.shape[0]), dst0 + b_card)
                        if dst1 > dst0:
                            out_packed[dst0:dst1].copy_(oc[: dst1 - dst0])
                        return None
                    return oc

            items = list(enumerate(devs))
            if n_active > 1:
                pool = getattr(self, "_d2h_pool", None)
                if pool is None:
                    pool = concurrent.futures.ThreadPoolExecutor(max_workers=self.tp)
                    self._d2h_pool = pool
                res = list(pool.map(_fetch, items))
            else:
                res = [_fetch(items[0])]
            return None if out_packed is not None else res
        finally:
            if dealloc_src:
                ttnn.deallocate(src_tt)

    def run_batch_z(
        self,
        z_packed: torch.Tensor,
        rope_table: torch.Tensor,
        *,
        out_packed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fast packed DP=self.tp decode directly from raw z_tiles [N, n_patch, 24] -> [N, n_patch, 3072] BF16.

        Eliminates 86x input socket traffic + host F.linear/staging (on-device K=32 HiFi4 embed) +
        CPU untile (on-device multicore untilize + parallel multi-card D2H into optional caller-owned /dev/shm buffer).
        """
        n_tiles, n_patch, n_ch = z_packed.shape
        S = n_patch + VAE_NUM_SUFFIX_TOKENS
        self._set_context(rope_table, S)
        exp_shape = (n_tiles, n_patch, self.out_dim)
        if out_packed is None or tuple(out_packed.shape) != exp_shape or out_packed.dtype != torch.bfloat16:
            out_packed = torch.empty(exp_shape, dtype=torch.bfloat16)
        can_multi = self.tp >= 2 and S <= VAE_BATCH_MAX_S
        use_dev_emb = (getattr(self, "z_ext_w_f32", None) is not None) and (n_ch == VAE_Z_CHANNELS)
        h_all = None if use_dev_emb else F.linear(z_packed.float(), self.z_fold_w, self.z_fold_b).to(torch.bfloat16)

        dim = getattr(self, "dim", VAE_DIM)
        max_bc = getattr(self, "max_batch_per_card", VAE_MAX_BATCH_PER_CARD)
        # Uniform-wave padding for multi-card dev-embed decode: avoids rem=1 trace churn & 0 allocator.cpp:142!
        if can_multi and use_dev_emb and n_tiles > 1:
            per_card_tot = (n_tiles + self.tp - 1) // self.tp
            n_waves = max(1, (per_card_tot + max_bc - 1) // max_bc)
            b_wave = (per_card_tot + n_waves - 1) // n_waves
            pad_tot = n_waves * self.tp * b_wave
            z_work = (
                torch.cat([z_packed, z_packed[-1:].expand(pad_tot - n_tiles, -1, -1)], dim=0).contiguous()
                if pad_tot > n_tiles
                else z_packed
            )
            pos = 0
            pending_by_slot: list[concurrent.futures.Future | None] = [None, None]
            try:
                for w_idx in range(n_waves):
                    slot = w_idx & 1
                    out_tt, own_out, already_rm = self._run_z_wave_traced(
                        z_work[pos : pos + self.tp * b_wave], b_wave, n_patch, self.tp
                    )
                    if pending_by_slot[slot] is not None:
                        pending_by_slot[slot].result()
                        pending_by_slot[slot] = None
                    fut = self._read_mesh_shards(
                        out_tt, self.tp, b_wave, n_patch, out_packed=out_packed, pos=pos,
                        already_rm=already_rm, own_out=own_out,
                        d2h_slot=slot, async_copy=(w_idx + 1 < n_waves),
                    )
                    if isinstance(fut, concurrent.futures.Future):
                        pending_by_slot[slot] = fut
                    pos += self.tp * b_wave
                for slot in (0, 1):
                    if pending_by_slot[slot] is not None:
                        pending_by_slot[slot].result()
                        pending_by_slot[slot] = None
            finally:
                for slot in (0, 1):
                    if pending_by_slot[slot] is not None:
                        try:
                            pending_by_slot[slot].result()
                        except Exception:
                            pass
                        pending_by_slot[slot] = None
            return out_packed

        pos = 0
        while pos + self.tp <= n_tiles and self.tp >= 2:
            rem_waves = (n_tiles - pos) // self.tp
            b_card = min(max_bc, rem_waves) if can_multi else 1
            if use_dev_emb:
                out_tt, own_out, already_rm = self._run_z_wave_traced(
                    z_packed[pos : pos + self.tp * b_card], b_card, n_patch, self.tp
                )
            else:
                if dim == VAE_DIM:
                    x_all = torch.zeros(self.tp, b_card, self.S_pad, VAE_DIM, dtype=torch.bfloat16)
                else:
                    x_all = torch.zeros(self.tp, b_card, self.S_pad, dim, dtype=torch.bfloat16)
                for c in range(self.tp):
                    x_all[c, :, :n_patch, :] = h_all[pos + c * b_card : pos + (c + 1) * b_card]
                    x_all[c, :, n_patch:S, :] = self.suf_tokens_bf16
                x_tt = ttnn.from_torch(
                    x_all.reshape(self.tp, 1, b_card * self.S_pad, dim),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.mesh,
                    mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
                )
                out_tt, own_out, already_rm = self._run_mesh_tensor(x_tt, b_card=b_card), True, False
            self._read_mesh_shards(
                out_tt, self.tp, b_card, n_patch, out_packed=out_packed, pos=pos,
                already_rm=already_rm, own_out=own_out,
            )
            pos += self.tp * b_card

        rem = n_tiles - pos
        if rem > 1 and self.tp >= 2:
            if use_dev_emb:
                out_tt, own_out, already_rm = self._run_z_wave_traced(z_packed[pos : pos + rem], 1, n_patch, rem)
            else:
                x_tail = torch.zeros(self.tp, 1, self.S_pad, dim, dtype=torch.bfloat16)
                for c in range(rem):
                    x_tail[c, 0, :n_patch, :] = h_all[pos + c]
                    x_tail[c, 0, n_patch:S, :] = self.suf_tokens_bf16
                x_tt = ttnn.from_torch(
                    x_tail,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.mesh,
                    mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
                )
                out_tt, own_out, already_rm = self._run_mesh_tensor(x_tt, b_card=1), True, False
            self._read_mesh_shards(
                out_tt, rem, 1, n_patch, out_packed=out_packed, pos=pos,
                already_rm=already_rm, own_out=own_out,
            )
        elif rem == 1:
            if use_dev_emb and self.tp >= 2:
                out_tt, own_out, already_rm = self._run_z_wave_traced(z_packed[pos : pos + 1], 1, n_patch, 1)
                self._read_mesh_shards(
                    out_tt, 1, 1, n_patch, out_packed=out_packed, pos=pos,
                    already_rm=already_rm, own_out=own_out,
                )
                return out_packed
            self.release_traces()
            if use_dev_emb:
                z1 = torch.zeros(1, 1, self.S_pad, VAE_Z_EMBED_K, dtype=torch.float32)
                z1[0, 0, :n_patch, :VAE_Z_CHANNELS] = z_packed[pos].float()
                z1[0, 0, :n_patch, VAE_Z_CHANNELS] = 1.0
                for r in range(VAE_NUM_SUFFIX_TOKENS):
                    z1[0, 0, n_patch + r, VAE_Z_CHANNELS + 1 + r] = 1.0
                z_tt = xf = None
                try:
                    z_tt = self._rep(z1, ttnn.float32)
                    xf = ttnn.linear(z_tt, self.z_ext_w_f32, compute_kernel_config=self.ck_hifi4)
                    ttnn.deallocate(z_tt)
                    z_tt = None
                    x_tt = ttnn.typecast(xf, ttnn.bfloat16)
                finally:
                    for t in (xf, z_tt):
                        if t is not None:
                            try:
                                ttnn.deallocate(t)
                            except Exception:
                                pass
            else:
                x_pad = torch.zeros(1, 1, self.S_pad, dim, dtype=torch.bfloat16)
                x_pad[0, 0, :n_patch] = h_all[pos]
                x_pad[0, 0, n_patch:S] = self.suf_tokens_bf16
                x_tt = self._rep(x_pad)
            out_tt = self._run_mesh_tensor(x_tt)
            self._read_mesh_shards(out_tt, 1, 1, n_patch, out_packed=out_packed, pos=pos)
        return out_packed

    def close(self) -> None:
        self.release_traces()
        for cos_b, sin_b, cu in self._batch_ctx.values():
            ttnn.deallocate(cos_b)
            ttnn.deallocate(sin_b)
            ttnn.deallocate(cu)
        self._batch_ctx.clear()
        if hasattr(self, "bh_kernels") and self.bh_kernels is not None:
            self.bh_kernels.close()
            self.bh_kernels = None
        if getattr(self, "_copy_coord_pool", None) is not None:
            self._copy_coord_pool.shutdown(wait=True)
            self._copy_coord_pool = None
        if getattr(self, "_d2h_pool", None) is not None:
            self._d2h_pool.shutdown(wait=True)
            self._d2h_pool = None
        if getattr(self, "_d2h_host_bufs", None) is not None:
            self._d2h_host_bufs.clear()
        if getattr(self, "_d2h_host_tensors", None) is not None:
            self._d2h_host_tensors.clear()
        self._z_tmpl_cache.clear()
        for attr in ("cos_tt", "sin_tt", "tmat_tt", "ones_gate", "ones_qk32", "no_w", "no_b", "po_w", "po_b", "z_ext_w_f32"):
            t = getattr(self, attr, None)
            if t is not None:
                ttnn.deallocate(t)
                setattr(self, attr, None)
        for b in self.W:
            for t in b.values():
                ttnn.deallocate(t)
        self.W.clear()
        if getattr(self, "st", None) is not None:
            self.st.close()
        if getattr(self, "_own_mesh", False) and getattr(self, "mesh", None) is not None:
            ttnn.close_mesh_device(self.mesh)
            self.mesh = None
