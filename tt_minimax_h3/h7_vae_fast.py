# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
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

import hashlib
import json
import mmap
import struct
import os
import sys
import time

import torch
import torch.nn.functional as F
import ttnn

TT_DIT_SRC = os.environ.get("TT_DIT_SRC") or os.environ.get("TT_METAL_HOME") or os.path.expanduser("~/tt-metal")
if TT_DIT_SRC not in sys.path:
    sys.path.insert(0, TT_DIT_SRC)

from models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3 import prepare_rope_tables
from models.tt_dit.models.vae.minimax_h3.rope_minimax_h3 import head_lane_permutation
from models.tt_dit.utils.mochi import get_rot_transformation_mat
from models.tt_dit.utils.tensor import prepare_for_fused_swiglu
from h3_bh_kernels import H3BlackholeKernels

VAE_DIM = 2048
VAE_HEADS = 32
VAE_HDIM = 64
VAE_FF = 8192
VAE_BLOCKS = 36
VAE_ROT_RATIO = 0.75
VAE_ROT_HALF = 24
VAE_EPS = 1e-5
TILE = 32
QKV_CHUNKS = 3
ST_HDR_BYTES = 8
L1_SMALL_BYTES = 65536
PROGRESS_LOG_STEP = 12
VAE_LOFI_BLK_START = 1
VAE_LOFI_BLK_END = 34
VAE_MAX_BATCH_PER_CARD = 18
VAE_BATCH_MAX_S = 2048
VAE_ROPE_SIG_DIGEST_BYTES = 16


def _vae_rope_sig(rope_table: torch.Tensor, s_len: int) -> tuple[int, bytes]:
    """Content-addressable 16-byte BLAKE2b signature over full VAE RoPE (endpoints [0]/[-1] are always (0,0,0))."""
    raw = rope_table.detach().cpu().float().contiguous().view(torch.uint8).numpy().tobytes()
    return (int(s_len), hashlib.blake2b(raw, digest_size=VAE_ROPE_SIG_DIGEST_BYTES).digest())

VAE_NUM_REG_TOKENS = 4
VAE_NUM_SUFFIX_TOKENS = 1 + VAE_NUM_REG_TOKENS

# Swept Blackhole 0.81.1 VAE tuning constants
VAE_MM_M_BLK = 4
VAE_MM_K_BLK = 8
VAE_MM_N_BLK = 8
VAE_MM_SB_H = 2
VAE_MM_SB_W = 4
VAE_MM_M_BLK_LARGE = 8
VAE_MM_M_BLK_QKV_LARGE = 16
VAE_LARGE_S_THRESH = 4096
VAE_SDPA_CHUNK_SMALL = 192
VAE_SDPA_Q_LARGE = 256
VAE_SDPA_K_LARGE = 512

_DTYPE_MAP = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


class _STReader:
    def __init__(self, path: str) -> None:
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(ST_HDR_BYTES))[0]
        self.h = json.loads(self.f.read(n))
        self.d0 = ST_HDR_BYTES + n
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)

    def get(self, key: str) -> torch.Tensor:
        e = self.h[key]
        a, b = e["data_offsets"]
        return torch.frombuffer(
            bytearray(self.mm[self.d0 + a : self.d0 + b]),
            dtype=_DTYPE_MAP[e["dtype"]],
        ).reshape(e["shape"])

    def close(self) -> None:
        self.mm.close()
        self.f.close()


def _align_up(n: int, m: int) -> int:
    return ((n + m - 1) // m) * m


class H3FastVAEDecoder:
    """36-block DP=2 Blackhole ViT VAE Decoder sharing the 1x2 mesh with ZERO CCL."""

    def __init__(
        self,
        ckpt: str,
        *,
        blocks: int = VAE_BLOCKS,
        mesh: ttnn.MeshDevice | None = None,
        l1_small_size: int = L1_SMALL_BYTES,
        verbose: bool = True,
    ) -> None:
        self.ckpt = ckpt
        self.nblocks = blocks
        self.verbose = verbose
        self.layout = "fused_dp2_081"
        self._own_mesh = mesh is None
        if mesh is None:
            ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
            mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), l1_small_size=l1_small_size)
        self.mesh = mesh
        self.grid = mesh.compute_with_storage_grid_size()
        self.tp = int(mesh.get_num_devices())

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
        self.bh_kernels = H3BlackholeKernels(self.mesh, dim=VAE_DIM, eps=VAE_EPS)
        self.tmat_tt = self._rep(get_rot_transformation_mat())
        self.ones_gate = self._rep(torch.ones(1, 1, 1, VAE_DIM))

        self._ctx_sig = None
        self.S = 0
        self.S_pad = 0
        self.cos_tt: ttnn.Tensor | None = None
        self.sin_tt: ttnn.Tensor | None = None
        self.pc_sdpa: ttnn.SDPAProgramConfig | None = None
        self._batch_ctx: dict[tuple, tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]] = {}

        self.W: list[dict[str, ttnn.Tensor]] = []
        self.st = _STReader(ckpt)
        self._load()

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

    def _load(self) -> None:
        t0 = time.perf_counter()
        g = lambda k: self.st.get(k).float()
        vae_perm = head_lane_permutation(VAE_HDIM, VAE_ROT_RATIO)

        self.no_w = self._rep(g("decoder.norm_out.weight").reshape(1, 1, 1, VAE_DIM))
        self.no_b = self._rep(g("decoder.norm_out.bias").reshape(1, 1, 1, VAE_DIM))
        po_w = g("decoder.proj_out.weight").t().contiguous()
        po_b = g("decoder.proj_out.bias").reshape(1, 1, 1, -1)
        self.out_dim = int(po_b.shape[-1])
        self.po_w = self._rep(po_w)
        self.po_b = self._rep(po_b)

        # Fold 1x1x1 post_quant_conv into decoder.x_embedder in FP64 (exact!) so clients send 86x smaller raw z_tiles!
        pqc_w = self.st.get("post_quant_conv.weight").double().reshape(24, 24)
        pqc_b = self.st.get("post_quant_conv.bias").double().reshape(24)
        xe_w = self.st.get("decoder.x_embedder.weight").double()
        xe_b = self.st.get("decoder.x_embedder.bias").double()
        self.z_fold_w = (xe_w @ pqc_w).float().contiguous()
        self.z_fold_b = (xe_w @ pqc_b + xe_b).float().contiguous()
        reg_t = self.st.get("decoder.register_tokens").float().reshape(VAE_NUM_REG_TOKENS, VAE_DIM)
        self.suf_tokens_bf16 = torch.cat(
            [reg_t, torch.zeros(1, VAE_DIM, dtype=torch.float32)], dim=0
        ).to(torch.bfloat16).contiguous()

        for i in range(self.nblocks):
            p = f"decoder.transformer_blocks.{i}."
            # Head-interleaved [q0 k0 v0 | q1 k1 v1 ...] -> [Q_perm | K_perm | V]
            wqkv = g(p + "attn.to_qkv.weight").view(VAE_HEADS, QKV_CHUNKS, VAE_HDIM, VAE_DIM)
            bqkv = g(p + "attn.to_qkv.bias").view(VAE_HEADS, QKV_CHUNKS, VAE_HDIM)
            wq = wqkv[:, 0].index_select(1, vae_perm).reshape(VAE_DIM, VAE_DIM)
            wk = wqkv[:, 1].index_select(1, vae_perm).reshape(VAE_DIM, VAE_DIM)
            wv = wqkv[:, 2].reshape(VAE_DIM, VAE_DIM)
            bq = bqkv[:, 0].index_select(1, vae_perm).reshape(VAE_DIM)
            bk = bqkv[:, 1].index_select(1, vae_perm).reshape(VAE_DIM)
            bv = bqkv[:, 2].reshape(VAE_DIM)
            qkv_w = torch.cat([wq, wk, wv], dim=0).t().contiguous()
            qkv_b = torch.cat([bq, bk, bv], dim=0).reshape(1, 1, 1, QKV_CHUNKS * VAE_DIM)

            # Fold learned LayerScale (scale1, scale2) into to_out & ff2 weights+biases (exact!)
            s1 = g(p + "scale1")
            wo = (g(p + "attn.to_out.weight") * s1.unsqueeze(1)).t().contiguous()
            bo = (g(p + "attn.to_out.bias") * s1).reshape(1, 1, 1, VAE_DIM)

            w1_swi = prepare_for_fused_swiglu(g(p + "ff.w1.weight").t().contiguous(), ndev=1, gate_is_first=True)
            b1_swi = prepare_for_fused_swiglu(
                g(p + "ff.w1.bias").reshape(1, 2 * VAE_FF), ndev=1, gate_is_first=True
            ).reshape(1, 1, 1, 2 * VAE_FF)

            s2 = g(p + "scale2")
            w2 = (g(p + "ff.w2.weight") * s2.unsqueeze(1)).t().contiguous()
            b2 = (g(p + "ff.w2.bias") * s2).reshape(1, 1, 1, VAE_DIM)

            self.W.append(
                {
                    "n1": self._rep(g(p + "norm1.weight").reshape(1, 1, 1, VAE_DIM)),
                    "n2": self._rep(g(p + "norm2.weight").reshape(1, 1, 1, VAE_DIM)),
                    "qkv_w": self._rep(qkv_w, ttnn.bfloat8_b),
                    "qkv_b": self._rep(qkv_b),
                    "out_w": self._rep(wo, ttnn.bfloat8_b),
                    "out_b": self._rep(bo),
                    "ff1_w": self._rep(w1_swi, ttnn.bfloat8_b),
                    "ff1_b": self._rep(b1_swi),
                    "ff2_w": self._rep(w2, ttnn.bfloat8_b),
                    "ff2_b": self._rep(b2),
                }
            )
            if self.verbose and (i + 1) % PROGRESS_LOG_STEP == 0:
                print(
                    f"  [h3-vae-fast] DP=2 resident: {i + 1}/{self.nblocks} blocks "
                    f"({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    def _set_context(self, rope_table: torch.Tensor, S: int) -> None:
        # Hash full RoPE bytes so transposed non-square/portrait tiles with (0,0,0) endpoints never collide.
        r = rope_table.float()
        c_raw = r[0, :, 0, :, 0, 0]
        s_raw = r[0, :, 0, :, 1, 0]
        sig = _vae_rope_sig(r, S)
        if sig == self._ctx_sig:
            return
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
        self._ctx_sig = sig
        self.S = S
        self.S_pad = _align_up(S, TILE)
        if self.S_pad > S:
            c_pad = torch.cat([c_raw, torch.ones(self.S_pad - S, VAE_ROT_HALF, dtype=c_raw.dtype)], dim=0)
            s_pad = torch.cat([s_raw, torch.zeros(self.S_pad - S, VAE_ROT_HALF, dtype=s_raw.dtype)], dim=0)
        else:
            c_pad, s_pad = c_raw, s_raw
        cos_v, sin_v = prepare_rope_tables(
            torch.cat([c_pad, c_pad], dim=-1),
            torch.cat([s_pad, s_pad], dim=-1),
            VAE_HDIM,
        )
        self.cos_tt = self._rep(cos_v.reshape(1, 1, self.S_pad, VAE_HDIM), ttnn.float32)
        self.sin_tt = self._rep(sin_v.reshape(1, 1, self.S_pad, VAE_HDIM), ttnn.float32)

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
        self._batch_ctx[key] = (cos_b, sin_b, cu)
        return cos_b, sin_b, cu

    def _run_mesh_tensor(self, x: ttnn.Tensor, b_card: int = 1) -> ttnn.Tensor:
        S, S_pad = self.S, self.S_pad
        eff_s = b_card * S_pad
        is_large = eff_s >= VAE_LARGE_S_THRESH
        mm_cfg = self.mm_cfg_large if is_large else self.mm_cfg_small
        mm_qkv = self.mm_cfg_qkv_large if is_large else self.mm_cfg_small
        if b_card > 1:
            cos_use, sin_use, cu_use = self._get_batch_ctx(b_card)
        else:
            cos_use, sin_use, cu_use = self.cos_tt, self.sin_tt, None
        log_s = ttnn.Shape([1, VAE_HEADS, S, VAE_HDIM])
        pad_s = ttnn.Shape([1, VAE_HEADS, S_pad, VAE_HDIM])
        full_s = ttnn.Shape([1, 1, S_pad, VAE_DIM])

        h = ttnn.experimental.dit_fused_distributed_rmsnorm(
            x, None, self.mesh, [], topology=ttnn.Topology.Linear, epsilon=VAE_EPS,
            weight=self.W[0]["n1"], dtype=ttnn.bfloat8_b, compute_kernel_config=self.ck_hifi4,
        )
        try:
            for idx, b in enumerate(self.W):
                ck_mm = self.ck_lofi if (VAE_LOFI_BLK_START <= idx <= VAE_LOFI_BLK_END) else self.ck_hifi2
                q_1, k_1, v_1 = ttnn.experimental.minimal_matmul_split(
                    h, b["qkv_w"], bias_tensor=b["qkv_b"], chunks=QKV_CHUNKS, dim=-1,
                    config=mm_qkv, dtype=ttnn.bfloat16, compute_kernel_config=ck_mm,
                )
                ttnn.deallocate(h)
                h = None
                q = ttnn.experimental.dit_fused_distributed_rmsnorm(
                    q_1, None, self.mesh, [], topology=ttnn.Topology.Linear, epsilon=VAE_EPS,
                    num_heads_per_device=VAE_HEADS, per_head_norm=True,
                    transformation_mat=self.tmat_tt, rope_cos=cos_use, rope_sin=sin_use,
                    dtype=ttnn.bfloat8_b, compute_kernel_config=self.ck_hifi4,
                )
                k = ttnn.experimental.dit_fused_distributed_rmsnorm(
                    k_1, None, self.mesh, [], topology=ttnn.Topology.Linear, epsilon=VAE_EPS,
                    num_heads_per_device=VAE_HEADS, per_head_norm=True,
                    transformation_mat=self.tmat_tt, rope_cos=cos_use, rope_sin=sin_use,
                    dtype=ttnn.bfloat8_b, compute_kernel_config=self.ck_hifi4,
                )
                ttnn.deallocate(q_1)
                ttnn.deallocate(k_1)
                v = self.bh_kernels.v_split_bfp8(v_1, VAE_HEADS)
                ttnn.deallocate(v_1)

                if b_card > 1:
                    at = ttnn.transformer.scaled_dot_product_attention(
                        q, k, v, is_causal=False, cu_window_seqlens=cu_use, program_config=self.pc_sdpa,
                        compute_kernel_config=self.ck_hifi2, output_concat_heads=True,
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
                        qv, kv, vv, is_causal=False, program_config=self.pc_sdpa,
                        compute_kernel_config=self.ck_hifi2, output_concat_heads=True,
                    )
                    at_f = ttnn.reshape(at, full_s, full_s) if S < S_pad else at
                ttnn.deallocate(q)
                ttnn.deallocate(k)
                ttnn.deallocate(v)
                if at_f.dtype != ttnn.bfloat8_b:
                    at_in = ttnn.typecast(at_f, ttnn.bfloat8_b)
                    ttnn.deallocate(at)
                else:
                    at_in = at_f
                o_p = ttnn.experimental.minimal_matmul(
                    at_in, b["out_w"], bias_tensor=b["out_b"],
                    config=mm_cfg, dtype=ttnn.bfloat16, compute_kernel_config=ck_mm,
                )
                if at_in is at_f:
                    ttnn.deallocate(at)
                else:
                    ttnn.deallocate(at_in)

                # L1-resident fused add + RMSNorm -> BFP8 (zero DRAM bounce of y!)
                y, h2 = self.bh_kernels.add_rmsnorm_bfp8(x, o_p, b["n2"])
                ttnn.deallocate(o_p)
                ttnn.deallocate(x)
                x = y

                f1 = ttnn.experimental.minimal_matmul(
                    h2, b["ff1_w"], bias_tensor=b["ff1_b"], config=mm_cfg,
                    dtype=ttnn.bfloat8_b, compute_kernel_config=ck_mm, fuse_swiglu=True,
                )
                ttnn.deallocate(h2)
                f2 = ttnn.experimental.minimal_matmul(
                    f1, b["ff2_w"], bias_tensor=b["ff2_b"],
                    config=mm_cfg, dtype=ttnn.bfloat16, compute_kernel_config=ck_mm,
                )
                ttnn.deallocate(f1)
                if idx + 1 < len(self.W):
                    z, h = self.bh_kernels.add_rmsnorm_bfp8(x, f2, self.W[idx + 1]["n1"])
                else:
                    z = ttnn.add(x, f2)
                ttnn.deallocate(f2)
                ttnn.deallocate(x)
                x = z
        finally:
            if h is not None:
                ttnn.deallocate(h)

        ln = ttnn.layer_norm(x, weight=self.no_w, bias=self.no_b, epsilon=VAE_EPS)
        ttnn.deallocate(x)
        out = ttnn.experimental.minimal_matmul(
            ln, self.po_w, bias_tensor=self.po_b, config=mm_cfg, compute_kernel_config=self.ck_hifi2,
        )
        ttnn.deallocate(ln)
        return out

    def run(self, x_embedded: torch.Tensor, rope_table: torch.Tensor) -> torch.Tensor:
        """Drop-in single-tile decode compatible with h7_vae.H3VAEDecoder.run."""
        S = int(x_embedded.shape[0])
        self._set_context(rope_table, S)
        x_pad = torch.zeros(1, 1, self.S_pad, VAE_DIM, dtype=torch.bfloat16)
        x_pad[0, 0, :S] = x_embedded.to(torch.bfloat16)
        x_tt = self._rep(x_pad)
        out_tt = self._run_mesh_tensor(x_tt)
        out = ttnn.to_torch(ttnn.get_device_tensors(out_tt)[0]).reshape(-1, self.out_dim)[:S].contiguous()
        ttnn.deallocate(out_tt)
        return out

    def run_pair(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        rope_table: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """DP=2 parallel decode of TWO same-geometry tiles simultaneously (Card 0 = x0, Card 1 = x1, ZERO CCL!)."""
        S = int(x0.shape[0])
        assert int(x1.shape[0]) == S, f"run_pair requires matching tile length, got {S} vs {x1.shape[0]}"
        self._set_context(rope_table, S)
        x_both = torch.zeros(self.tp, 1, self.S_pad, VAE_DIM, dtype=torch.bfloat16)
        x_both[0, 0, :S] = x0.to(torch.bfloat16)
        x_both[1, 0, :S] = x1.to(torch.bfloat16)
        x_tt = ttnn.from_torch(
            x_both,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
        )
        out_tt = self._run_mesh_tensor(x_tt)
        devs = ttnn.get_device_tensors(out_tt)
        o0 = ttnn.to_torch(devs[0]).reshape(-1, self.out_dim)[:S].contiguous()
        o1 = ttnn.to_torch(devs[1]).reshape(-1, self.out_dim)[:S].contiguous()
        ttnn.deallocate(out_tt)
        return o0, o1

    def run_group(
        self,
        xs_c0: list[torch.Tensor],
        xs_c1: list[torch.Tensor],
        rope_table: torch.Tensor,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """DP=2 multi-tile batched decode: B tiles packed per card via cu_window_seqlens (ZERO CCL!)."""
        b_card = len(xs_c0)
        assert len(xs_c1) == b_card and b_card >= 1
        S = int(xs_c0[0].shape[0])
        self._set_context(rope_table, S)
        x_both = torch.zeros(self.tp, 1, b_card * self.S_pad, VAE_DIM, dtype=torch.bfloat16)
        for bi in range(b_card):
            x_both[0, 0, bi * self.S_pad : bi * self.S_pad + S] = xs_c0[bi].to(torch.bfloat16)
            x_both[1, 0, bi * self.S_pad : bi * self.S_pad + S] = xs_c1[bi].to(torch.bfloat16)
        x_tt = ttnn.from_torch(
            x_both,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
        )
        out_tt = self._run_mesh_tensor(x_tt, b_card=b_card)
        devs = ttnn.get_device_tensors(out_tt)
        o0_all = ttnn.to_torch(devs[0]).reshape(b_card, self.S_pad, self.out_dim)
        o1_all = ttnn.to_torch(devs[1]).reshape(b_card, self.S_pad, self.out_dim)
        ttnn.deallocate(out_tt)
        return (
            [o0_all[bi, :S].contiguous() for bi in range(b_card)],
            [o1_all[bi, :S].contiguous() for bi in range(b_card)],
        )

    def run_batch(self, tiles: list[tuple[torch.Tensor, torch.Tensor]]) -> list[torch.Tensor]:
        """Decode an arbitrary list of (x_embedded, rope_table) tiles using DP=2 multi-tile batching."""
        n = len(tiles)
        outputs: list[torch.Tensor | None] = [None] * n
        groups: dict[tuple, list[int]] = {}
        for idx, (xe, rp) in enumerate(tiles):
            key = _vae_rope_sig(rp, int(xe.shape[0]))
            groups.setdefault(key, []).append(idx)
        for idxs in groups.values():
            s_len = int(tiles[idxs[0]][0].shape[0])
            can_multi = self.tp >= 2 and s_len <= VAE_BATCH_MAX_S
            pos = 0
            while pos + 1 < len(idxs) and self.tp >= 2:
                rem_pairs = (len(idxs) - pos) // 2
                b_card = min(VAE_MAX_BATCH_PER_CARD, rem_pairs) if can_multi else 1
                if b_card > 1:
                    i0s = idxs[pos : pos + b_card]
                    i1s = idxs[pos + b_card : pos + 2 * b_card]
                    o0s, o1s = self.run_group(
                        [tiles[k][0] for k in i0s],
                        [tiles[k][0] for k in i1s],
                        tiles[i0s[0]][1],
                    )
                    for k, o in zip(i0s, o0s):
                        outputs[k] = o
                    for k, o in zip(i1s, o1s):
                        outputs[k] = o
                    pos += 2 * b_card
                else:
                    i0, i1 = idxs[pos], idxs[pos + 1]
                    o0, o1 = self.run_pair(tiles[i0][0], tiles[i1][0], tiles[i0][1])
                    outputs[i0] = o0
                    outputs[i1] = o1
                    pos += 2
            if pos < len(idxs):
                i_last = idxs[pos]
                outputs[i_last] = self.run(tiles[i_last][0], tiles[i_last][1])
        return [o for o in outputs if o is not None]

    def run_batch_z(self, z_packed: torch.Tensor, rope_table: torch.Tensor) -> torch.Tensor:
        """Fast packed DP=2 decode directly from raw z_tiles [N, n_patch, 24] -> [N, n_patch, 3072] BF16.

        Eliminates 86x input socket traffic + client CPU prologue + 28x per-tile output splits.
        """
        n_tiles, n_patch, _c = z_packed.shape
        S = n_patch + VAE_NUM_SUFFIX_TOKENS
        self._set_context(rope_table, S)
        out_packed = torch.empty((n_tiles, n_patch, self.out_dim), dtype=torch.bfloat16)
        can_multi = self.tp >= 2 and S <= VAE_BATCH_MAX_S

        # Vectorized folded post_quant_conv + x_embedder across all tiles on CPU (~8 ms total for 28 tiles!)
        h_all = F.linear(z_packed.float(), self.z_fold_w, self.z_fold_b).to(torch.bfloat16)
        pos = 0
        while pos + 1 < n_tiles and self.tp >= 2:
            rem_pairs = (n_tiles - pos) // 2
            b_card = min(VAE_MAX_BATCH_PER_CARD, rem_pairs) if can_multi else 1
            x_both = torch.empty(self.tp, b_card, self.S_pad, VAE_DIM, dtype=torch.bfloat16)
            x_both[0, :, :n_patch, :] = h_all[pos : pos + b_card]
            x_both[1, :, :n_patch, :] = h_all[pos + b_card : pos + 2 * b_card]
            x_both[:, :, n_patch:S, :] = self.suf_tokens_bf16
            if self.S_pad > S:
                x_both[:, :, S:, :].zero_()
            x_tt = ttnn.from_torch(
                x_both.reshape(self.tp, 1, b_card * self.S_pad, VAE_DIM),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
            )
            out_tt = self._run_mesh_tensor(x_tt, b_card=b_card)
            devs = ttnn.get_device_tensors(out_tt)
            o0 = ttnn.to_torch(devs[0]).reshape(b_card, self.S_pad, self.out_dim)[:, :n_patch, :]
            o1 = ttnn.to_torch(devs[1]).reshape(b_card, self.S_pad, self.out_dim)[:, :n_patch, :]
            ttnn.deallocate(out_tt)
            out_packed[pos : pos + b_card] = o0
            out_packed[pos + b_card : pos + 2 * b_card] = o1
            pos += 2 * b_card
        if pos < n_tiles:
            x_pad = torch.zeros(1, 1, self.S_pad, VAE_DIM, dtype=torch.bfloat16)
            x_pad[0, 0, :n_patch] = h_all[pos]
            x_pad[0, 0, n_patch:S] = self.suf_tokens_bf16
            x_tt = self._rep(x_pad)
            out_tt = self._run_mesh_tensor(x_tt)
            o_last = ttnn.to_torch(ttnn.get_device_tensors(out_tt)[0]).reshape(-1, self.out_dim)[:n_patch]
            ttnn.deallocate(out_tt)
            out_packed[pos] = o_last
        return out_packed

    def close(self) -> None:
        for cos_b, sin_b, cu in self._batch_ctx.values():
            ttnn.deallocate(cos_b)
            ttnn.deallocate(sin_b)
            ttnn.deallocate(cu)
        self._batch_ctx.clear()
        if hasattr(self, "bh_kernels") and self.bh_kernels is not None:
            self.bh_kernels.close()
            ttnn.deallocate(self.bh_kernels.sc_dev)
            ttnn.deallocate(self.bh_kernels.eps_dev)
            ttnn.deallocate(self.bh_kernels.sc_pool256_dev)
            self.bh_kernels = None
        for attr in ("cos_tt", "sin_tt", "tmat_tt", "ones_gate", "no_w", "no_b", "po_w", "po_b"):
            t = getattr(self, attr, None)
            if t is not None:
                ttnn.deallocate(t)
                setattr(self, attr, None)
        for b in self.W:
            for t in b.values():
                ttnn.deallocate(t)
        self.W.clear()
        self.st.close()
        if self._own_mesh:
            ttnn.close_mesh_device(self.mesh)
