#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""h3_bh_kernels.py -- Blackhole P150 (11x10) TP=2 custom C++ ttnn.generic_op kernels for MiniMax H3.

Three JIT-compiled RISC-V Tensix device kernels (zero ttnn wheel rebuild, MeshProgramDescriptor TP=2):
  1. v_split_bfp8:
       Fused [1, 1, S, D] BF16 -> [1, nh, S, D/nh] BFP8 head-split + hardware BFP8 pack.
       Replaces nlp_create_qkv_heads + typecast (zero DRAM BF16 intermediate, PCC = 1.0000).
  2. addcmul_tilerow:
       Row-coalesced out = x + p * dg[seg(r)] with per-core RLE segment map & L1-pinned dg.
       Accepts p in EITHER BF16 or BFP8 (directly from 8-link BFP8 reduce_scatter, zero cast!).
       Replaces sel_sp @ r_g + addcmul (eliminates full [S_half, 5376] gate materialization).
  3. addcmul_rmsnorm_tilerow:
       Fused half-block residual + next Full-FP32 RMSNorm + AdaLN affine -> (out_x BF16, out_h BFP8/BF16).
       Keeps x_new (336 KiB), dg (336 KiB), and dw (336 KiB) pinned in Blackhole L1 SRAM (~1,140 KiB / 1,536 KiB),
       streams db double-buffered overlapped with compute, and accepts p directly in BF16 or BFP8!
       Replaces 6 ops (g_gather + addcmul + dit_fused_distributed_rmsnorm + DRAM bounce of y/x_sp).
"""
from __future__ import annotations

import hashlib
import os
import struct
import torch
import ttnn

# --- Hardware & Tile Constants (Rule 2a) ---
TILE_SIZE = 32
BF16_TILE_BYTES = 2048
BFP8_TILE_BYTES = 1088
FP32_TILE_BYTES = 4096
DOUBLE_BUF = 2
DEFAULT_EPS = 1e-5
DEFAULT_KERNEL_DIR = "/tmp/h3_bh_kernels_cpp"
TTNN_PKG_DIR = os.path.dirname(getattr(ttnn, "__file__", "") or "")
SDPA_COMPUTE_PATH = os.path.join(
    TTNN_PKG_DIR, "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/sdpa.cpp"
)
SDPA_WRITER_PATH = os.path.join(
    TTNN_PKG_DIR, "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/writer_interleaved.cpp"
)
UINT32_BYTES = 4
BF16_BYTES = 2
CB_PAGE_ALIGN = 64
IDENTITY_BF16_PACKED = 0x3F803F80

SPARSE_BLK_TILES = 8
SPARSE_BLK_TOKS = SPARSE_BLK_TILES * TILE_SIZE
SPARSE_Q_BLK_TILES = 8
SPARSE_Q_BLK_TOKS = SPARSE_Q_BLK_TILES * TILE_SIZE
SPARSE_Q_BLK_TILES_TP4 = 8
SPARSE_GROUP_MAX_TP4 = 1
SPARSE_GROUP_MIN_SEQ = 24000
SPARSE_MAX_CHUNKS = 1024
SPARSE_GROUP_MAX = 1
SPARSE_GROUP_TWO = 1
ACMRMS_MCAST_MIN_ROWS = 2
ACMRMS_MCAST_SEM_READY = 0
ACMRMS_MCAST_SEM_DONE = 1
SPARSE_MAX_ROUTE_SEGS = 24
SPARSE_FALLBACK_PREF_BLKS = 20
SPARSE_ROUTE_SEG_STRIDE = 4
SEG_TEXT = 0
SEG_AUDIO = 1
SEG_REF_IMG = 2
SEG_REF_VID = 3
SEG_TARGET_VID = 4
REF_VID_TOK_THRESHOLD = 2048
TEXT_FORCE_ALL_MAX_CHUNKS = 8
TEXT_HEAD_FORCE_HERO = 3
TEXT_TAIL_FORCE_DEFAULT = 4
TEXT_MID_TOP_K = 4
REF_IMG_FORCE_ALL_MAX_CHUNKS = 8
REF_IMG_MED_QUOTA = 3
REF_IMG_MIN_QUOTA = 1
REF_IMG_MANY_THRESH = 6
REF_IMG_HERO_PRIORITY_MIN_IMGS = 5
REF_IMG_HERO_QUOTA = 4
REF_VID_WINDOW_SINGLE = 3
REF_VID_WINDOW_MULTI = 2
SPARSE_TIER_MED_NK = 180
SPARSE_TIER_MAX_NK = 320
SPARSE_K_EARLY_FL2VA = 48
SPARSE_K_MID_FL2VA = 36
SPARSE_K_EARLY_FL2VA_TP4 = 44
SPARSE_K_MID_FL2VA_TP4 = 32
SPARSE_K_EARLY_MED = 56
SPARSE_K_MID_MED = 48
SPARSE_K_EARLY_MAX = 72
SPARSE_K_MID_MAX = 64
SPARSE_K_HI_FL2VA = 56
SPARSE_K_HI_MED = 64
SPARSE_K_HI_MAX = 80
SPARSE_HD_SEQ_THRESH_K = 24000
SPARSE_FRAME_STRIDE_HD_K = (3, 4)
SPARSE_FRAME_STRIDE_SD_K = (1, 2)
SPARSE_QK_SB_H = 2
SPARSE_QK_SB_W = 4
SPARSE_OUT_SB_H = 2
SPARSE_OUT_SB_W = 4
SPARSE_CB_Q = 0
SPARSE_CB_K = 1
SPARSE_CB_V = 2
SPARSE_CB_MASK = 3
SPARSE_CB_ID_SCALE = 4
SPARSE_CB_COL_ID = 5
SPARSE_CB_IDX = 6
SPARSE_CB_RECIP = 7
SPARSE_CB_KRANGE = 8
SPARSE_CB_OUT = 16
SPARSE_ADAPTIVE_K_MIN_FL2VA = 20
SPARSE_ADAPTIVE_K_MIN_MED = 32
SPARSE_ADAPTIVE_K_MIN_MAX = 44
SPARSE_ADAPTIVE_DELTA_LOGIT = 2.0
SPARSE_ADAPTIVE_DELTA_LOGIT_FL2VA = 2.0
SPARSE_HDIM_SQRT = 128.0 ** 0.5
SPARSE_CB_QK_IM = 24
SPARSE_CB_OUT_A = 25
SPARSE_CB_OUT_B = 26
SPARSE_CB_MAX_A = 27
SPARSE_CB_MAX_B = 28
SPARSE_CB_SUM_A = 29
SPARSE_CB_SUM_B = 30
SPARSE_CB_EXP_DIFF = 31
SPARSE_MASK_TILES = 2
POOL_CB_IN = 0
POOL_CB_SC = 1
POOL_CB_TMP = 2
POOL_CB_OUT = 16
TOPK_CB_SC = 0
TOPK_CB_OUT = 1

AR_CB_W = 0
AR_CB_X = 1
AR_CB_P = 2
AR_CB_SC = 3
AR_CB_EPS = 4
AR_CB_RSTD = 5
AR_CB_ACC = 6
AR_CB_ACC2 = 7
AR_CB_TMP = 8
AR_CB_XNEW = 9
AR_CB_OUT_X = 16
AR_CB_OUT_H = 17
AR_BATCH = 4
AR_IO_PAGES = 8

QKV_NRS_HEAD_DIM = 128
QKV_NRS_HD_T = 4
QKV_NRS_HGRP_DEFAULT = 1
QKV_NRS_HGRP_CANDIDATES = (QKV_NRS_HGRP_DEFAULT, 7, 8, 4, 2)
QKV_HS_HGRP_CANDIDATES = (3, 2, 1)
QKV_HS_CB_Q = 0
QKV_HS_CB_K = 1
QKV_HS_CB_V = 2
QKV_HS_CB_WQ = 3
QKV_HS_CB_WK = 4
QKV_HS_CB_COS = 5
QKV_HS_CB_SIN = 6
QKV_HS_CB_SC = 7
QKV_HS_CB_EPS = 8
QKV_HS_CB_SQ = 9
QKV_HS_CB_RSTD = 10
QKV_HS_CB_XN = 11
QKV_HS_CB_XROT = 12
QKV_HS_CB_TMP = 13
QKV_HS_CB_OQ = 16
QKV_HS_CB_OK = 17
QKV_HS_CB_OV = 18


def halfsplit_head_perm(head_dim: int = QKV_NRS_HEAD_DIM) -> torch.Tensor:
    """Return [0, 2, ..., D-2, 1, 3, ..., D-1] permutation mapping adjacent-pair RoPE to zero-JRot half-split."""
    if head_dim <= 0 or (head_dim % 2) != 0:
        raise ValueError(f"head_dim must be a positive even integer, got {head_dim}")
    return torch.cat((torch.arange(0, head_dim, 2, dtype=torch.long), torch.arange(1, head_dim, 2, dtype=torch.long)))


def to_halfsplit_rope(cos_adj: torch.Tensor, sin_adj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert adjacent-pair RoPE [..., D] to zero-JRot half-split (cos=[c, c], sin_signed=[-s, +s])."""
    c_ev = cos_adj[..., 0::2]
    s_ev = sin_adj[..., 0::2]
    return torch.cat((c_ev, c_ev), dim=-1).contiguous(), torch.cat((-s_ev, s_ev), dim=-1).contiguous()

QWEN_GQA_HD_T = 4
QWEN_GQA_CB_Q = 0
QWEN_GQA_CB_K = 1
QWEN_GQA_CB_V = 2
QWEN_GQA_CB_WQ = 3
QWEN_GQA_CB_WK = 4
QWEN_GQA_CB_COS = 5
QWEN_GQA_CB_SIN = 6
QWEN_GQA_CB_SC = 7
QWEN_GQA_CB_EPS = 8
QWEN_GQA_CB_SQ = 9
QWEN_GQA_CB_RSTD = 10
QWEN_GQA_CB_XN = 11
QWEN_GQA_CB_XNORM = 12
QWEN_GQA_CB_TMP = 13
QWEN_GQA_CB_ROTS = 14
QWEN_GQA_CB_OQ = 16
QWEN_GQA_CB_OK = 17
QWEN_GQA_CB_OV = 18

GELU_TANH_CB_IN = 0
GELU_TANH_CB_OUT = 16
GELU_TANH_CHUNK = 4
QKV_NRS_CB_Q = 0
QKV_NRS_CB_K = 1
QKV_NRS_CB_V = 2
QKV_NRS_CB_WQ = 3
QKV_NRS_CB_WK = 4
QKV_NRS_CB_COS = 5
QKV_NRS_CB_SIN = 6
QKV_NRS_CB_TMAT = 7
QKV_NRS_CB_SC = 8
QKV_NRS_CB_EPS = 9
QKV_NRS_CB_SQ = 10
QKV_NRS_CB_RSTD = 11
QKV_NRS_CB_XN = 12
QKV_NRS_CB_XROT = 13
QKV_NRS_CB_TMP = 14
QKV_NRS_CB_OQ = 16
QKV_NRS_CB_OK = 17
QKV_NRS_CB_OV = 18

V_SPLIT_CHUNK = 8
V_CB_IN = 0
V_CB_OUT = 16

ACM_CB_X = 0
ACM_CB_P = 1
ACM_CB_G = 2
ACM_CB_TMP = 3
ACM_CB_OUT = 16
ACM_STREAM_PAGES = 8
ACM_BATCH = 4
ACM_BATCH_CANDIDATES = (8, 7, 6, 4, 2, 1)

FUSED_CB_G = 0
FUSED_CB_W = 1
FUSED_CB_B = 2
FUSED_CB_X = 3
FUSED_CB_P = 4
FUSED_CB_SC = 5
FUSED_CB_EPS = 6
FUSED_CB_RSTD = 7
FUSED_CB_ACC = 8
FUSED_CB_ACC2 = 9
FUSED_CB_TMP = 10
FUSED_CB_NORM = 11
FUSED_CB_XNEW = 12
FUSED_CB_OUT_X = 16
FUSED_CB_OUT_H = 17
FUSED_CB_RM = 18
FUSED_CB_MIX = 19
FUSED_BATCH = 4
FUSED_IO_PAGES = 8
FUSED_PIN_DB_TILES = 124
FUSED_PIN_MAX_WT = 168
TOPK_CB_SC_W = 2
TOPK_CB_OUT_W = 3
FUSED_RM_MIX_BYTES = 4096
MOD_EXP_CB_RM = 0
MOD_EXP_CB_MIX = 1
MOD_EXP_CB_TILE = 2
MOD_EXP_MAX_SLOTS = 3
MOD_EXP_MAX_EFF_ROWS = 64
MOD_EXP_TILE_COL_BYTES = 64
MOD_EXP_TILE_BUF_PAGES = 2
TOPK_MAX_K_ACTIVE = 128
NUM_CIRCULAR_BUFFERS = 64
VIT_K_CHUNK = 2
VIT_SPLIT_CB_IN = 0
VIT_SPLIT_CB_AH_TMP = 1
VIT_SPLIT_CB_AH = 16
VIT_SPLIT_CB_AL = 17
VIT_SUM4_CB_G = 0
VIT_SUM4_CB_B = 1
VIT_SUM4_CB_R = 2
VIT_SUM4_CB_T4 = 3
VIT_SUM4_CB_OUT = 16
VIT_SUM4_SHARDS = 4
VIT_GELU_CB_IN = 0
VIT_GELU_CB_OUT = 16
VIT_GELU_CHUNK = 2
RLE_HDR_ARGS = 3

HASH_TAG_VSPLIT = 0xE3D1
HASH_TAG_ACM = 0xEC61
HASH_TAG_FUSED_ACMRMS = 0xEA5E
HASH_TAG_KVGATHER = 0xE7A9
HASH_TAG_POOL256 = 0x5A03
HASH_TAG_POOL_QK256 = 0x5A04
HASH_TAG_TOPK_ROUTE = 0x5A70
HASH_TAG_TOPK_MULTIREF = 0x5A72
HASH_TAG_SPARSE_SDPA = 0x5A62
HASH_TAG_ADD_RMS = 0x5A91
HASH_SHIFT_TAG = 40
HASH_SHIFT_PAD = 28
HASH_SHIFT_ST = 16
RLE_MIN_PAD_RUNS = 16
HASH_SHIFT_WT = 4
HASH_SHIFT_DT = 2
HASH_SHIFT_SPARSE_ST = 20
HASH_SHIFT_SPARSE_KA = 8
HASH_SHIFT_TOPK_NQ = 24
HASH_SHIFT_TOPK_KA = 12
HASH_SHIFT_TOPK_PREF = 6
HASH_SHIFT_TOPK_FLO = 3
KV_CB_K = 0
KV_CB_V = 1
KV_CB_PAGES = 16
KV_HD_TILES = 4


_V_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t St = get_compile_time_arg_val(1);
    constexpr uint32_t hd_t = get_compile_time_arg_val(2);
    constexpr uint32_t W_t = get_compile_time_arg_val(3);
    constexpr uint32_t CHUNK = get_compile_time_arg_val(4);
    constexpr auto in_args = TensorAccessorArgs<5>();

    const uint32_t start_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) return;

    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t tile_bytes = get_tile_size(cb_in);
    const auto in_acc = TensorAccessor(in_args, in_addr, tile_bytes);

    uint32_t done = 0;
    uint32_t in_idx = start_tile;
    while (done < num_tiles) {
        uint32_t n = (num_tiles - done < CHUNK) ? (num_tiles - done) : CHUNK;
        cb_reserve_back(cb_in, n);
        uint32_t l1_addr = get_write_ptr(cb_in);
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_read_tile(in_idx++, in_acc, l1_addr);
            l1_addr += tile_bytes;
        }
        noc_async_read_barrier();
        cb_push_back(cb_in, n);
        done += n;
    }
}
"""

_V_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    constexpr uint32_t CHUNK = get_compile_time_arg_val(2);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) return;

    compute_kernel_hw_startup(cb_in, cb_out);
    copy_init(cb_in);

    uint32_t done = 0;
    while (done < num_tiles) {
        uint32_t n = (num_tiles - done < CHUNK) ? (num_tiles - done) : CHUNK;
        cb_wait_front(cb_in, n);
        cb_reserve_back(cb_out, n);
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            copy_tile(cb_in, i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile(i, cb_out);
        }
        tile_regs_release();
        cb_pop_front(cb_in, n);
        cb_push_back(cb_out, n);
        done += n;
    }
}
"""

_V_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t St = get_compile_time_arg_val(1);
    constexpr uint32_t hd_t = get_compile_time_arg_val(2);
    constexpr uint32_t W_t = get_compile_time_arg_val(3);
    constexpr uint32_t CHUNK = get_compile_time_arg_val(4);
    constexpr auto out_args = TensorAccessorArgs<5>();

    const uint32_t start_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) return;

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const auto out_acc = TensorAccessor(out_args, out_addr, tile_bytes);

    const uint32_t head_stride = St * hd_t;
    const uint32_t num_heads = W_t / hd_t;
    uint32_t r = start_tile / W_t;
    uint32_t col = start_tile - r * W_t;
    uint32_t h = col / hd_t;
    uint32_t c = col - h * hd_t;

    uint32_t done = 0;
    while (done < num_tiles) {
        uint32_t n = (num_tiles - done < CHUNK) ? (num_tiles - done) : CHUNK;
        cb_wait_front(cb_out, n);
        uint32_t l1_addr = get_read_ptr(cb_out);
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t out_idx = h * head_stride + r * hd_t + c;
            noc_async_write_tile(out_idx, out_acc, l1_addr);
            l1_addr += tile_bytes;
            if (++c == hd_t) {
                c = 0;
                if (++h == num_heads) {
                    h = 0;
                    ++r;
                }
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, n);
        done += n;
    }
}
"""

_ACM_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_p = get_compile_time_arg_val(1);
    constexpr uint32_t cb_g = get_compile_time_arg_val(2);
    constexpr uint32_t W_t = get_compile_time_arg_val(3);
    constexpr uint32_t BATCH = get_compile_time_arg_val(4);
    constexpr auto x_args = TensorAccessorArgs<5>();
    constexpr auto p_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    const uint32_t n_runs = get_arg_val<uint32_t>(2);
    if (r_start >= r_end || n_runs == 0) return;

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t p_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t g_off = get_common_arg_val<uint32_t>(3);
    const uint32_t tb_x = get_tile_size(cb_x);
    const uint32_t tb_p = get_tile_size(cb_p);
    const uint32_t tb_g = get_tile_size(cb_g);

    const auto x_acc = TensorAccessor(x_args, x_addr, tb_x);
    const auto p_acc = TensorAccessor(p_args, p_addr, tb_p);
    const auto g_acc = TensorAccessor(g_args, g_addr, tb_g);

    uint32_t r_cur = r_start;
    for (uint32_t run = 0; run < n_runs; ++run) {
        const uint32_t seg = get_arg_val<uint32_t>(3 + 2 * run);
        const uint32_t run_end = get_arg_val<uint32_t>(4 + 2 * run);

        cb_reserve_back(cb_g, W_t);
        uint32_t lg = get_write_ptr(cb_g);
        uint32_t g_base = (g_off + seg) * W_t;
        for (uint32_t c = 0; c < W_t; ++c) {
            noc_async_read_tile(g_base + c, g_acc, lg);
            lg += tb_g;
        }
        noc_async_read_barrier();
        cb_push_back(cb_g, W_t);

        for (uint32_t r = r_cur; r < run_end; ++r) {
            uint32_t row_base = r * W_t;
            for (uint32_t c = 0; c < W_t; c += BATCH) {
                cb_reserve_back(cb_x, BATCH);
                cb_reserve_back(cb_p, BATCH);
                uint32_t lx = get_write_ptr(cb_x);
                uint32_t lp = get_write_ptr(cb_p);
                for (uint32_t i = 0; i < BATCH; ++i) {
                    uint32_t tidx = row_base + c + i;
                    noc_async_read_tile(tidx, x_acc, lx);
                    noc_async_read_tile(tidx, p_acc, lp);
                    lx += tb_x;
                    lp += tb_p;
                }
                noc_async_read_barrier();
                cb_push_back(cb_x, BATCH);
                cb_push_back(cb_p, BATCH);
            }
        }
        r_cur = run_end;
    }
}
"""

_ACM_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_p = get_compile_time_arg_val(1);
    constexpr uint32_t cb_g = get_compile_time_arg_val(2);
    constexpr uint32_t cb_out = get_compile_time_arg_val(3);
    constexpr uint32_t W_t = get_compile_time_arg_val(4);
    constexpr uint32_t BATCH = get_compile_time_arg_val(5);

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    const uint32_t n_runs = get_arg_val<uint32_t>(2);
    if (r_start >= r_end || n_runs == 0) return;

    compute_kernel_hw_startup(cb_p, cb_g, cb_out);
    pack_reconfig_data_format(cb_out);

    uint32_t r_cur = r_start;
    for (uint32_t run = 0; run < n_runs; ++run) {
        const uint32_t run_end = get_arg_val<uint32_t>(4 + 2 * run);
        cb_wait_front(cb_g, W_t);

        for (uint32_t r = r_cur; r < run_end; ++r) {
            for (uint32_t c = 0; c < W_t; c += BATCH) {
                cb_wait_front(cb_p, BATCH);
                cb_wait_front(cb_x, BATCH);
                cb_reserve_back(cb_out, BATCH);

                tile_regs_acquire();
                reconfig_data_format(cb_p, cb_g);
                mul_init(cb_p, cb_g);
                for (uint32_t i = 0; i < BATCH; ++i) {
                    mul_tiles(cb_p, cb_g, i, c + i, i);
                }
                reconfig_data_format_srca(cb_x);
                add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_x);
                for (uint32_t i = 0; i < BATCH; ++i) {
                    add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_x, i, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < BATCH; ++i) {
                    pack_tile(i, cb_out);
                }
                tile_regs_release();

                cb_pop_front(cb_p, BATCH);
                cb_pop_front(cb_x, BATCH);
                cb_push_back(cb_out, BATCH);
            }
        }
        cb_pop_front(cb_g, W_t);
        r_cur = run_end;
    }
}
"""

_ACM_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t W_t = get_compile_time_arg_val(1);
    constexpr uint32_t BATCH = get_compile_time_arg_val(2);
    constexpr auto out_args = TensorAccessorArgs<3>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const auto out_acc = TensorAccessor(out_args, out_addr, tile_bytes);

    for (uint32_t r = r_start; r < r_end; ++r) {
        uint32_t row_base = r * W_t;
        for (uint32_t c = 0; c < W_t; c += BATCH) {
            cb_wait_front(cb_out, BATCH);
            uint32_t lout = get_read_ptr(cb_out);
            for (uint32_t i = 0; i < BATCH; ++i) {
                noc_async_write_tile(row_base + c + i, out_acc, lout);
                lout += tile_bytes;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, BATCH);
        }
    }
    noc_async_write_barrier();
}
"""

_FUSED_ACMRMS_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_g = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_b = get_compile_time_arg_val(2);
    constexpr uint32_t cb_x = get_compile_time_arg_val(3);
    constexpr uint32_t cb_p = get_compile_time_arg_val(4);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(5);
    constexpr uint32_t cb_eps = get_compile_time_arg_val(6);
    constexpr uint32_t W_t = get_compile_time_arg_val(7);
    constexpr uint32_t BATCH = get_compile_time_arg_val(8);
    constexpr auto x_args = TensorAccessorArgs<9>();
    constexpr auto p_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto sc_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto eps_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    const uint32_t n_runs = get_arg_val<uint32_t>(2);
    if (r_start >= r_end || n_runs == 0) return;

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t p_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t sc_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t eps_addr = get_common_arg_val<uint32_t>(6);
    const uint32_t g_off = get_common_arg_val<uint32_t>(7);
    const uint32_t w_off = get_common_arg_val<uint32_t>(8);
    const uint32_t b_off = get_common_arg_val<uint32_t>(9);

    const uint32_t tb_x = get_tile_size(cb_x);
    const uint32_t tb_p = get_tile_size(cb_p);
    const uint32_t tb_g = get_tile_size(cb_g);
    const uint32_t tb_sc = get_tile_size(cb_sc);
    const uint32_t tb_eps = get_tile_size(cb_eps);

    const auto x_acc = TensorAccessor(x_args, x_addr, tb_x);
    const auto p_acc = TensorAccessor(p_args, p_addr, tb_p);
    const auto g_acc = TensorAccessor(g_args, g_addr, tb_g);
    const auto w_acc = TensorAccessor(w_args, w_addr, tb_g);
    const auto b_acc = TensorAccessor(b_args, b_addr, tb_g);
    const auto sc_acc = TensorAccessor(sc_args, sc_addr, tb_sc);
    const auto eps_acc = TensorAccessor(eps_args, eps_addr, tb_eps);

    cb_reserve_back(cb_sc, 1);
    cb_reserve_back(cb_eps, 1);
    noc_async_read_tile(0, sc_acc, get_write_ptr(cb_sc));
    noc_async_read_tile(0, eps_acc, get_write_ptr(cb_eps));
    noc_async_read_barrier();
    cb_push_back(cb_sc, 1);
    cb_push_back(cb_eps, 1);

    uint32_t r_cur = r_start;
    for (uint32_t run = 0; run < n_runs; ++run) {
        const uint32_t seg = get_arg_val<uint32_t>(3 + 2 * run);
        const uint32_t run_end = get_arg_val<uint32_t>(4 + 2 * run);
        const uint32_t g_base = (g_off + seg) * W_t;
        const uint32_t w_base = (w_off + seg) * W_t;
        const uint32_t b_base = (b_off + seg) * W_t;

        // Pin dg[seg] and dw[seg] in L1 SRAM for the entire run!
        cb_reserve_back(cb_g, W_t);
        cb_reserve_back(cb_w, W_t);
        uint32_t lg = get_write_ptr(cb_g);
        uint32_t lw = get_write_ptr(cb_w);
        for (uint32_t c = 0; c < W_t; ++c) {
            noc_async_read_tile(g_base + c, g_acc, lg);
            noc_async_read_tile(w_base + c, w_acc, lw);
            lg += tb_g;
            lw += tb_g;
        }
        noc_async_read_barrier();
        cb_push_back(cb_g, W_t);
        cb_push_back(cb_w, W_t);

        for (uint32_t r = r_cur; r < run_end; ++r) {
            uint32_t row_base = r * W_t;
            // Phase 1: stream x and p for fused addcmul
            for (uint32_t c = 0; c < W_t; c += BATCH) {
                cb_reserve_back(cb_x, BATCH);
                cb_reserve_back(cb_p, BATCH);
                uint32_t lx = get_write_ptr(cb_x);
                uint32_t lp = get_write_ptr(cb_p);
                for (uint32_t i = 0; i < BATCH; ++i) {
                    uint32_t tidx = row_base + c + i;
                    noc_async_read_tile(tidx, x_acc, lx);
                    noc_async_read_tile(tidx, p_acc, lp);
                    lx += tb_x;
                    lp += tb_p;
                }
                noc_async_read_barrier();
                cb_push_back(cb_x, BATCH);
                cb_push_back(cb_p, BATCH);
            }
            // Phase 3: stream db[seg] double-buffered overlapped with RMSNorm compute
            for (uint32_t c = 0; c < W_t; c += BATCH) {
                cb_reserve_back(cb_b, BATCH);
                uint32_t lb = get_write_ptr(cb_b);
                for (uint32_t i = 0; i < BATCH; ++i) {
                    noc_async_read_tile(b_base + c + i, b_acc, lb);
                    lb += tb_g;
                }
                noc_async_read_barrier();
                cb_push_back(cb_b, BATCH);
            }
        }
        r_cur = run_end;
    }
}
"""

_FUSED_ACMRMS_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/rsqrt.h"

void kernel_main() {
    constexpr uint32_t cb_g = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_b = get_compile_time_arg_val(2);
    constexpr uint32_t cb_x = get_compile_time_arg_val(3);
    constexpr uint32_t cb_p = get_compile_time_arg_val(4);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(5);
    constexpr uint32_t cb_eps = get_compile_time_arg_val(6);
    constexpr uint32_t cb_rstd = get_compile_time_arg_val(7);
    constexpr uint32_t cb_acc = get_compile_time_arg_val(8);
    constexpr uint32_t cb_acc2 = get_compile_time_arg_val(9);
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(10);
    constexpr uint32_t cb_norm = get_compile_time_arg_val(11);
    constexpr uint32_t cb_xnew = get_compile_time_arg_val(12);
    constexpr uint32_t cb_out_x = get_compile_time_arg_val(13);
    constexpr uint32_t cb_out_h = get_compile_time_arg_val(14);
    constexpr uint32_t W_t = get_compile_time_arg_val(15);
    constexpr uint32_t BATCH = get_compile_time_arg_val(16);

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    const uint32_t n_runs = get_arg_val<uint32_t>(2);
    if (r_start >= r_end || n_runs == 0) return;

    compute_kernel_hw_startup(cb_p, cb_g, cb_tmp);
    cb_wait_front(cb_sc, 1);
    cb_wait_front(cb_eps, 1);

    constexpr uint32_t DST = 4;
    uint32_t r_cur = r_start;
    for (uint32_t run = 0; run < n_runs; ++run) {
        const uint32_t run_end = get_arg_val<uint32_t>(4 + 2 * run);
        cb_wait_front(cb_g, W_t);
        cb_wait_front(cb_w, W_t);

        for (uint32_t r = r_cur; r < run_end; ++r) {
            // Phase 1: x_new = x + p * dg[seg], output to BOTH cb_xnew (L1) and cb_out_x (DRAM)
            cb_reserve_back(cb_xnew, W_t);
            for (uint32_t c = 0; c < W_t; c += BATCH) {
                cb_wait_front(cb_p, BATCH);
                reconfig_data_format(cb_p, cb_g);
                pack_reconfig_data_format(cb_tmp);
                mul_init(cb_p, cb_g);
                cb_reserve_back(cb_tmp, BATCH);
                for (uint32_t b = 0; b < BATCH; b += DST) {
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < DST; ++i) mul_tiles(cb_p, cb_g, b + i, c + b + i, i);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < DST; ++i) pack_tile(i, cb_tmp);
                    tile_regs_release();
                }
                cb_pop_front(cb_p, BATCH);
                cb_push_back(cb_tmp, BATCH);

                cb_wait_front(cb_x, BATCH);
                cb_wait_front(cb_tmp, BATCH);
                cb_reserve_back(cb_out_x, BATCH);
                reconfig_data_format(cb_x, cb_tmp);
                pack_reconfig_data_format(cb_out_x);
                add_init(cb_x, cb_tmp);
                for (uint32_t b = 0; b < BATCH; b += DST) {
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < DST; ++i) add_tiles(cb_x, cb_tmp, b + i, b + i, i);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < DST; ++i) {
                        pack_tile(i, cb_xnew);
                        pack_tile(i, cb_out_x);
                    }
                    tile_regs_release();
                }
                cb_pop_front(cb_x, BATCH);
                cb_pop_front(cb_tmp, BATCH);
                cb_push_back(cb_out_x, BATCH);
            }
            cb_push_back(cb_xnew, W_t);
            cb_wait_front(cb_xnew, W_t);

            // Phase 2: Full-FP32 RMSNorm variance via single-tile L1 packer accumulation (1 reduce_tile vs 42!)
            reconfig_data_format(cb_xnew, cb_xnew);
            pack_reconfig_data_format(cb_acc);
            mul_init(cb_xnew, cb_xnew);
            cb_reserve_back(cb_acc, 1);
            PACK((llk_pack_reconfig_l1_acc(0)));
            for (uint32_t c = 0; c < W_t; c += DST) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < DST; ++i) mul_tiles(cb_xnew, cb_xnew, c + i, c + i, i);
                tile_regs_commit();
                tile_regs_wait();
                if (c == 0) {
                    pack_tile<true>(0, cb_acc, 0);
                    PACK((llk_pack_reconfig_l1_acc(1)));
                    for (uint32_t i = 1; i < DST; ++i) pack_tile<true>(i, cb_acc, 0);
                } else {
                    for (uint32_t i = 0; i < DST; ++i) pack_tile<true>(i, cb_acc, 0);
                }
                tile_regs_release();
            }
            PACK((llk_pack_reconfig_l1_acc(0)));
            cb_push_back(cb_acc, 1);
            cb_wait_front(cb_acc, 1);

            reconfig_data_format(cb_sc, cb_acc);
            pack_reconfig_data_format(cb_acc2);
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_acc, cb_sc, cb_acc2);
            cb_reserve_back(cb_acc2, 1);
            tile_regs_acquire();
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_acc, cb_sc, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_acc2);
            tile_regs_release();
            reduce_uninit();
            cb_pop_front(cb_acc, 1);
            cb_push_back(cb_acc2, 1);
            cb_wait_front(cb_acc2, 1);

            // rstd = rsqrt(mean_sq + eps) in Full FP32
            const uint32_t nxt_sum_cb = cb_rstd;
            reconfig_data_format(cb_acc2, cb_eps);
            pack_reconfig_data_format(nxt_sum_cb);
            add_init(cb_acc2, cb_eps);
            cb_reserve_back(nxt_sum_cb, 1);
            tile_regs_acquire();
            add_tiles(cb_acc2, cb_eps, 0, 0, 0);
            rsqrt_tile_init();
            rsqrt_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, nxt_sum_cb);
            tile_regs_release();
            cb_pop_front(cb_acc2, 1);
            cb_push_back(nxt_sum_cb, 1);
            cb_wait_front(nxt_sum_cb, 1);

            // Phase 3: out_h = (x_new * rstd) * dw[seg] + db[seg] -> pack directly to BFP8/BF16!
            for (uint32_t c = 0; c < W_t; c += BATCH) {
                reconfig_data_format(cb_xnew, nxt_sum_cb);
                pack_reconfig_data_format(cb_tmp);
                mul_bcast_cols_init(cb_xnew, nxt_sum_cb);
                cb_reserve_back(cb_tmp, BATCH);
                for (uint32_t b = 0; b < BATCH; b += DST) {
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < DST; ++i) mul_tiles_bcast_cols(cb_xnew, nxt_sum_cb, c + b + i, 0, i);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < DST; ++i) pack_tile(i, cb_tmp);
                    tile_regs_release();
                }
                cb_push_back(cb_tmp, BATCH);
                cb_wait_front(cb_tmp, BATCH);

                reconfig_data_format(cb_tmp, cb_w);
                pack_reconfig_data_format(cb_norm);
                mul_init(cb_tmp, cb_w);
                cb_reserve_back(cb_norm, BATCH);
                for (uint32_t b = 0; b < BATCH; b += DST) {
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < DST; ++i) mul_tiles(cb_tmp, cb_w, b + i, c + b + i, i);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < DST; ++i) pack_tile(i, cb_norm);
                    tile_regs_release();
                }
                cb_pop_front(cb_tmp, BATCH);
                cb_push_back(cb_norm, BATCH);
                cb_wait_front(cb_norm, BATCH);

                cb_wait_front(cb_b, BATCH);
                reconfig_data_format(cb_norm, cb_b);
                pack_reconfig_data_format(cb_out_h);
                add_init(cb_norm, cb_b);
                cb_reserve_back(cb_out_h, BATCH);
                for (uint32_t b = 0; b < BATCH; b += DST) {
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < DST; ++i) add_tiles(cb_norm, cb_b, b + i, b + i, i);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < DST; ++i) pack_tile(i, cb_out_h);
                    tile_regs_release();
                }
                cb_pop_front(cb_norm, BATCH);
                cb_pop_front(cb_b, BATCH);
                cb_push_back(cb_out_h, BATCH);
            }
            cb_pop_front(cb_xnew, W_t);
            cb_pop_front(nxt_sum_cb, 1);
        }
        cb_pop_front(cb_g, W_t);
        cb_pop_front(cb_w, W_t);
        r_cur = run_end;
    }
    cb_pop_front(cb_sc, 1);
    cb_pop_front(cb_eps, 1);
}
"""

_FUSED_ACMRMS_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out_h = get_compile_time_arg_val(1);
    constexpr uint32_t W_t = get_compile_time_arg_val(2);
    constexpr uint32_t BATCH = get_compile_time_arg_val(3);
    constexpr auto ox_args = TensorAccessorArgs<4>();
    constexpr auto oh_args = TensorAccessorArgs<ox_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;

    const uint32_t ox_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t oh_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t tb_ox = get_tile_size(cb_out_x);
    const uint32_t tb_oh = get_tile_size(cb_out_h);
    const auto ox_acc = TensorAccessor(ox_args, ox_addr, tb_ox);
    const auto oh_acc = TensorAccessor(oh_args, oh_addr, tb_oh);

    for (uint32_t r = r_start; r < r_end; ++r) {
        uint32_t row_base = r * W_t;
        for (uint32_t c = 0; c < W_t; c += BATCH) {
            cb_wait_front(cb_out_x, BATCH);
            uint32_t lout = get_read_ptr(cb_out_x);
            for (uint32_t i = 0; i < BATCH; ++i) {
                noc_async_write_tile(row_base + c + i, ox_acc, lout);
                lout += tb_ox;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out_x, BATCH);
        }
        for (uint32_t c = 0; c < W_t; c += BATCH) {
            cb_wait_front(cb_out_h, BATCH);
            uint32_t lout = get_read_ptr(cb_out_h);
            for (uint32_t i = 0; i < BATCH; ++i) {
                noc_async_write_tile(row_base + c + i, oh_acc, lout);
                lout += tb_oh;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out_h, BATCH);
        }
    }
    noc_async_write_barrier();
}
"""

_FUSED_ACMRMS_PIN_READER_CPP = _FUSED_ACMRMS_READER_CPP.replace(
    """    constexpr uint32_t BATCH = get_compile_time_arg_val(8);
    constexpr auto x_args = TensorAccessorArgs<9>();""",
    """    constexpr uint32_t BATCH = get_compile_time_arg_val(8);
    constexpr uint32_t PIN_T = get_compile_time_arg_val(9);
    constexpr auto x_args = TensorAccessorArgs<10>();""",
).replace(
    """        // Pin dg[seg] and dw[seg] in L1 SRAM for the entire run!
        cb_reserve_back(cb_g, W_t);
        cb_reserve_back(cb_w, W_t);
        uint32_t lg = get_write_ptr(cb_g);
        uint32_t lw = get_write_ptr(cb_w);
        for (uint32_t c = 0; c < W_t; ++c) {
            noc_async_read_tile(g_base + c, g_acc, lg);
            noc_async_read_tile(w_base + c, w_acc, lw);
            lg += tb_g;
            lw += tb_g;
        }
        noc_async_read_barrier();
        cb_push_back(cb_g, W_t);
        cb_push_back(cb_w, W_t);""",
    """        // Pin dg[seg], dw[seg], and db[seg][0..PIN_T) in L1 SRAM (1,493 KiB < 1,507 KiB, -71.4% db DRAM reads!)
        cb_reserve_back(cb_g, W_t);
        cb_reserve_back(cb_w, W_t);
        cb_reserve_back(cb_b, PIN_T);
        uint32_t lg = get_write_ptr(cb_g);
        uint32_t lw = get_write_ptr(cb_w);
        uint32_t lb = get_write_ptr(cb_b);
        for (uint32_t c = 0; c < W_t; ++c) {
            noc_async_read_tile(g_base + c, g_acc, lg);
            noc_async_read_tile(w_base + c, w_acc, lw);
            if (c < PIN_T) {
                noc_async_read_tile(b_base + c, b_acc, lb);
                lb += tb_g;
            }
            lg += tb_g;
            lw += tb_g;
        }
        noc_async_read_barrier();
        cb_push_back(cb_g, W_t);
        cb_push_back(cb_w, W_t);
        cb_push_back(cb_b, PIN_T);""",
).replace(
    """            // Phase 3: stream db[seg] double-buffered overlapped with RMSNorm compute
            for (uint32_t c = 0; c < W_t; c += BATCH) {
                cb_reserve_back(cb_b, BATCH);
                uint32_t lb = get_write_ptr(cb_b);
                for (uint32_t i = 0; i < BATCH; ++i) {
                    noc_async_read_tile(b_base + c + i, b_acc, lb);
                    lb += tb_g;
                }
                noc_async_read_barrier();
                cb_push_back(cb_b, BATCH);
            }""",
    """            // Phase 3 tail: stream only db[PIN_T..W_t) into idle double-buffered cb_x overlapped with Phase 2/3
            for (uint32_t c = PIN_T; c < W_t; c += BATCH) {
                cb_reserve_back(cb_x, BATCH);
                uint32_t lb = get_write_ptr(cb_x);
                for (uint32_t i = 0; i < BATCH; ++i) {
                    noc_async_read_tile(b_base + c + i, b_acc, lb);
                    lb += tb_g;
                }
                noc_async_read_barrier();
                cb_push_back(cb_x, BATCH);
            }""",
)

_FUSED_ACMRMS_PIN_COMPUTE_CPP = _FUSED_ACMRMS_COMPUTE_CPP.replace(
    "    constexpr uint32_t BATCH = get_compile_time_arg_val(16);",
    "    constexpr uint32_t BATCH = get_compile_time_arg_val(16);\n    constexpr uint32_t PIN_T = get_compile_time_arg_val(17);",
).replace(
    "cb_wait_front(cb_w, W_t);",
    "cb_wait_front(cb_w, W_t);\n        cb_wait_front(cb_b, PIN_T);",
).replace(
    """                cb_wait_front(cb_b, BATCH);
                reconfig_data_format(cb_norm, cb_b);
                pack_reconfig_data_format(cb_out_h);
                add_init(cb_norm, cb_b);
                cb_reserve_back(cb_out_h, BATCH);
                for (uint32_t b = 0; b < BATCH; b += DST) {
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < DST; ++i) add_tiles(cb_norm, cb_b, b + i, b + i, i);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < DST; ++i) pack_tile(i, cb_out_h);
                    tile_regs_release();
                }
                cb_pop_front(cb_norm, BATCH);
                cb_pop_front(cb_b, BATCH);
                cb_push_back(cb_out_h, BATCH);""",
    """                const bool is_pinned = (c < PIN_T);
                const uint32_t b_cb = is_pinned ? cb_b : cb_x;
                if (!is_pinned) cb_wait_front(cb_x, BATCH);
                cb_reserve_back(cb_out_h, BATCH);
                reconfig_data_format(cb_norm, b_cb);
                pack_reconfig_data_format(cb_out_h);
                add_init(cb_norm, b_cb);
                for (uint32_t b = 0; b < BATCH; b += DST) {
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < DST; ++i) {
                        add_tiles(cb_norm, b_cb, b + i, is_pinned ? (c + b + i) : (b + i), i);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < DST; ++i) pack_tile(i, cb_out_h);
                    tile_regs_release();
                }
                cb_pop_front(cb_norm, BATCH);
                if (!is_pinned) cb_pop_front(cb_x, BATCH);
                cb_push_back(cb_out_h, BATCH);""",
).replace(
    "cb_pop_front(cb_w, W_t);",
    "cb_pop_front(cb_w, W_t);\n        cb_pop_front(cb_b, PIN_T);",
)


_FUSED_ACMRMS_PIN_MCAST_READER_CPP = _FUSED_ACMRMS_PIN_READER_CPP.replace(
    """    const uint32_t b_off = get_common_arg_val<uint32_t>(9);""",
    """    const uint32_t b_off = get_common_arg_val<uint32_t>(9);
    const uint32_t mc_x0 = get_common_arg_val<uint32_t>(10);
    const uint32_t mc_y0 = get_common_arg_val<uint32_t>(11);
    const uint32_t mc_x1 = get_common_arg_val<uint32_t>(12);
    const uint32_t mc_y1 = get_common_arg_val<uint32_t>(13);
    const uint32_t mc_num_rx = get_common_arg_val<uint32_t>(14);
    const uint32_t mc_role = get_arg_val<uint32_t>(3 + 2 * n_runs);
    const uint32_t sem_ready_addr = get_semaphore(0);
    const uint32_t sem_done_addr = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* sem_ready_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_ready_addr);
    volatile tt_l1_ptr uint32_t* sem_done_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_done_addr);""",
).replace(
    """        // Pin dg[seg], dw[seg], and db[seg][0..PIN_T) in L1 SRAM (1,493 KiB < 1,507 KiB, -71.4% db DRAM reads!)
        cb_reserve_back(cb_g, W_t);
        cb_reserve_back(cb_w, W_t);
        cb_reserve_back(cb_b, PIN_T);
        uint32_t lg = get_write_ptr(cb_g);
        uint32_t lw = get_write_ptr(cb_w);
        uint32_t lb = get_write_ptr(cb_b);
        for (uint32_t c = 0; c < W_t; ++c) {
            noc_async_read_tile(g_base + c, g_acc, lg);
            noc_async_read_tile(w_base + c, w_acc, lw);
            if (c < PIN_T) {
                noc_async_read_tile(b_base + c, b_acc, lb);
                lb += tb_g;
            }
            lg += tb_g;
            lw += tb_g;
        }
        noc_async_read_barrier();
        cb_push_back(cb_g, W_t);
        cb_push_back(cb_w, W_t);
        cb_push_back(cb_b, PIN_T);""",
    """        // Pin dg[seg], dw[seg], and db[seg][0..PIN_T) via 1-to-N Blackhole NOC multicast (cuts ~100 MB DRAM reads/call!)
        cb_reserve_back(cb_g, W_t);
        cb_reserve_back(cb_w, W_t);
        cb_reserve_back(cb_b, PIN_T);
        const uint32_t lg0 = get_write_ptr(cb_g);
        const uint32_t lw0 = get_write_ptr(cb_w);
        const uint32_t lb0 = get_write_ptr(cb_b);
        if (mc_role == 2 && run == 0) {
            noc_semaphore_inc(get_noc_addr(mc_x0, mc_y0, sem_ready_addr), 1);
            noc_semaphore_wait(sem_done_ptr, 1);
            noc_semaphore_set(sem_done_ptr, 0);
        } else {
            uint32_t lg = lg0, lw = lw0, lb = lb0;
            for (uint32_t c = 0; c < W_t; ++c) {
                noc_async_read_tile(g_base + c, g_acc, lg);
                noc_async_read_tile(w_base + c, w_acc, lw);
                if (c < PIN_T) {
                    noc_async_read_tile(b_base + c, b_acc, lb);
                    lb += tb_g;
                }
                lg += tb_g;
                lw += tb_g;
            }
            noc_async_read_barrier();
            if (mc_role == 1 && run == 0 && mc_num_rx > 0) {
                noc_semaphore_wait(sem_ready_ptr, mc_num_rx);
                noc_semaphore_set(sem_ready_ptr, 1);
                auto mcast_addr = [&](uint32_t l1_addr) -> uint64_t {
                    return (noc_index == 0)
                        ? get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, l1_addr)
                        : get_noc_multicast_addr(mc_x1, mc_y1, mc_x0, mc_y0, l1_addr);
                };
                noc_async_write_multicast(lg0, mcast_addr(lg0), W_t * tb_g, mc_num_rx, false);
                noc_async_write_multicast(lw0, mcast_addr(lw0), W_t * tb_g, mc_num_rx, false);
                noc_async_write_multicast(lb0, mcast_addr(lb0), PIN_T * tb_g, mc_num_rx, false);
                noc_async_write_barrier();
                noc_semaphore_set_multicast(sem_ready_addr, mcast_addr(sem_done_addr), mc_num_rx, false);
                noc_async_write_barrier();
                noc_semaphore_set(sem_ready_ptr, 0);
            }
        }
        cb_push_back(cb_g, W_t);
        cb_push_back(cb_w, W_t);
        cb_push_back(cb_b, PIN_T);""",
)

_KV_GATHER_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_k = get_compile_time_arg_val(0);
    constexpr uint32_t cb_v = get_compile_time_arg_val(1);
    constexpr uint32_t st_in = get_compile_time_arg_val(2);
    constexpr uint32_t st_out = get_compile_time_arg_val(3);
    constexpr uint32_t hd_t = get_compile_time_arg_val(4);
    constexpr auto k_args = TensorAccessorArgs<5>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();

    const uint32_t start_unit = get_arg_val<uint32_t>(0);
    const uint32_t num_units = get_arg_val<uint32_t>(1);
    if (num_units == 0) return;

    const uint32_t k_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t v_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t n_spans = get_common_arg_val<uint32_t>(2);
    const uint32_t tb = get_tile_size(cb_k);
    const auto k_acc = TensorAccessor(k_args, k_addr, tb);
    const auto v_acc = TensorAccessor(v_args, v_addr, tb);

    const uint32_t in_head_stride = st_in * hd_t;
    for (uint32_t u = 0; u < num_units; ++u) {
        const uint32_t unit = start_unit + u;
        const uint32_t h = unit / st_out;
        const uint32_t dst_r = unit - h * st_out;
        // Locate src_r in RLE spans [dst_start, dst_end, src_start]
        uint32_t src_r = 0;
        for (uint32_t s = 0; s < n_spans; ++s) {
            uint32_t d0 = get_common_arg_val<uint32_t>(3 + 3 * s);
            uint32_t d1 = get_common_arg_val<uint32_t>(4 + 3 * s);
            if (dst_r >= d0 && dst_r < d1) {
                src_r = get_common_arg_val<uint32_t>(5 + 3 * s) + (dst_r - d0);
                break;
            }
        }
        const uint32_t base_tile = h * in_head_stride + src_r * hd_t;
        cb_reserve_back(cb_k, hd_t);
        cb_reserve_back(cb_v, hd_t);
        uint32_t lk = get_write_ptr(cb_k);
        uint32_t lv = get_write_ptr(cb_v);
        for (uint32_t c = 0; c < hd_t; ++c) {
            noc_async_read_tile(base_tile + c, k_acc, lk);
            noc_async_read_tile(base_tile + c, v_acc, lv);
            lk += tb;
            lv += tb;
        }
        noc_async_read_barrier();
        cb_push_back(cb_k, hd_t);
        cb_push_back(cb_v, hd_t);
    }
}
"""

_KV_GATHER_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_k = get_compile_time_arg_val(0);
    constexpr uint32_t cb_v = get_compile_time_arg_val(1);
    constexpr uint32_t st_out = get_compile_time_arg_val(2);
    constexpr uint32_t hd_t = get_compile_time_arg_val(3);
    constexpr auto ok_args = TensorAccessorArgs<4>();
    constexpr auto ov_args = TensorAccessorArgs<ok_args.next_compile_time_args_offset()>();

    const uint32_t start_unit = get_arg_val<uint32_t>(0);
    const uint32_t num_units = get_arg_val<uint32_t>(1);
    if (num_units == 0) return;

    const uint32_t ok_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t ov_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t tb = get_tile_size(cb_k);
    const auto ok_acc = TensorAccessor(ok_args, ok_addr, tb);
    const auto ov_acc = TensorAccessor(ov_args, ov_addr, tb);

    for (uint32_t u = 0; u < num_units; ++u) {
        const uint32_t base_tile = (start_unit + u) * hd_t;
        cb_wait_front(cb_k, hd_t);
        cb_wait_front(cb_v, hd_t);
        uint32_t lk = get_read_ptr(cb_k);
        uint32_t lv = get_read_ptr(cb_v);
        for (uint32_t c = 0; c < hd_t; ++c) {
            noc_async_write_tile(base_tile + c, ok_acc, lk);
            noc_async_write_tile(base_tile + c, ov_acc, lv);
            lk += tb;
            lv += tb;
        }
        noc_async_write_barrier();
        cb_pop_front(cb_k, hd_t);
        cb_pop_front(cb_v, hd_t);
    }
}
"""

_SPARSE_SDPA_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/tensor_accessor.h"

template <uint32_t tile_bytes, typename ReaderType>
FORCE_INLINE void read_q_chunk(
    const Noc& noc, const ReaderType& reader, const uint32_t cb_id,
    uint32_t start_tile_id, const uint32_t src_rows, const uint32_t dst_rows, const uint32_t cols) {
    const uint32_t num_tiles = dst_rows * cols;
    CircularBuffer cb(cb_id);
    cb.reserve_back(num_tiles);
    const uint32_t base_ptr = cb.get_write_ptr();
    uint32_t tid = start_tile_id;
    for (uint32_t row = 0; row < src_rows; ++row) {
        uint32_t wptr = base_ptr + row * cols * tile_bytes;
        for (uint32_t col = 0; col < cols; ++col) {
            noc.async_read(reader, CoreLocalMem<uint32_t>(wptr), tile_bytes, {.page_id = tid++}, {});
            wptr += tile_bytes;
        }
    }
    for (uint32_t row = src_rows; row < dst_rows; ++row) {
        for (uint32_t col = 0; col < cols; ++col) {
            const uint32_t tidx = row * cols + col;
            noc.async_write_zeros(cb, tile_bytes, {.offset_bytes = tidx * tile_bytes});
        }
    }
    noc.async_read_barrier();
    cb.push_back(num_tiles);
}

void kernel_main() {
    Noc noc;
    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t NQH = get_compile_time_arg_val(1);
    constexpr uint32_t tensor_Sqt = get_compile_time_arg_val(2);
    constexpr uint32_t valid_Skt_logical = get_compile_time_arg_val(3);
    constexpr uint32_t DHt = get_compile_time_arg_val(4);
    constexpr uint32_t vDHt = get_compile_time_arg_val(5);
    constexpr uint32_t Sq_chunk_t = get_compile_time_arg_val(6);
    constexpr uint32_t q_num_chunks = get_compile_time_arg_val(7);
    constexpr uint32_t sub_blk_t = get_compile_time_arg_val(8);
    constexpr uint32_t group = get_compile_time_arg_val(9);
    constexpr uint32_t k_num_super = get_compile_time_arg_val(10);
    constexpr uint32_t idx_stick_bytes = get_compile_time_arg_val(11);
    constexpr uint32_t cb_q_in = get_compile_time_arg_val(12);
    constexpr uint32_t cb_k_in = get_compile_time_arg_val(13);
    constexpr uint32_t cb_v_in = get_compile_time_arg_val(14);
    constexpr uint32_t cb_idx_in = get_compile_time_arg_val(15);
    constexpr uint32_t use_adaptive_k = get_compile_time_arg_val(16);
    constexpr uint32_t cb_k_range = get_compile_time_arg_val(17);
    constexpr uint32_t num_cores = get_compile_time_arg_val(18);

    constexpr auto q_args = TensorAccessorArgs<19>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto idx_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();

    const uint32_t global_q_start = get_arg_val<uint32_t>(0);
    const uint32_t global_q_count = get_arg_val<uint32_t>(1);
    if (global_q_count == 0) return;

    const uint32_t q_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t v_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(3);

    constexpr uint32_t q_tb = get_tile_size(cb_q_in);
    constexpr uint32_t k_tb = get_tile_size(cb_k_in);
    constexpr uint32_t v_tb = get_tile_size(cb_v_in);
    constexpr uint32_t Sk_chunk_t = sub_blk_t * group;
    constexpr uint32_t k_super_tiles = Sk_chunk_t * DHt;
    constexpr uint32_t v_super_tiles = Sk_chunk_t * vDHt;

    const auto q_reader = TensorAccessor(q_args, q_addr);
    const auto k_reader = TensorAccessor(k_args, k_addr);
    const auto v_reader = TensorAccessor(v_args, v_addr);
    const auto idx_reader = TensorAccessor(idx_args, idx_addr, idx_stick_bytes);

    // Physical head stride is tensor_Sqt (S_pad // 32), independent of valid_Skt_logical (ceil(S/32))!
    const uint32_t q_head_stride = tensor_Sqt * DHt;
    const uint32_t k_head_stride = tensor_Sqt * DHt;
    const uint32_t v_head_stride = tensor_Sqt * vDHt;

    CircularBuffer cb_idx(cb_idx_in);
    CircularBuffer cb_k(cb_k_in);
    CircularBuffer cb_v(cb_v_in);
    cb_idx.reserve_back(1);
    const uint32_t idx_l1 = cb_idx.get_write_ptr();
    volatile tt_l1_ptr uint32_t* idx_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_l1);

    for (uint32_t qi = 0; qi < global_q_count; ++qi) {
        const uint32_t g = use_adaptive_k ? (global_q_start + qi * num_cores) : (global_q_start + qi);
        const uint32_t nb = g / (NQH * q_num_chunks);
        const uint32_t rem = g - nb * (NQH * q_num_chunks);
        const uint32_t nq = rem / q_num_chunks;
        const uint32_t q_chunk = rem - nq * q_num_chunks;

        const uint32_t q_row0 = (q_chunk * Sq_chunk_t < tensor_Sqt) ? (q_chunk * Sq_chunk_t) : tensor_Sqt;
        const uint32_t q_rows = ((tensor_Sqt - q_row0) < Sq_chunk_t) ? (tensor_Sqt - q_row0) : Sq_chunk_t;
        const uint32_t idx_page = (nb * NQH + nq) * q_num_chunks + q_chunk;
        // Issue idx_page read BEFORE Q chunk so both complete in a single read barrier!
        noc.async_read(idx_reader, CoreLocalMem<uint32_t>(idx_l1), idx_stick_bytes, {.page_id = idx_page}, {});
        read_q_chunk<q_tb>(
            noc, q_reader, cb_q_in, (nb * NQH + nq) * q_head_stride + q_row0 * DHt, q_rows, Sq_chunk_t, DHt);

        uint32_t active_super = k_num_super;
        if constexpr (use_adaptive_k != 0) {
            uint32_t k_used = idx_ptr[k_num_super * group];
            uint32_t k_used_sup = (k_used + group - 1) / group;
            if (k_used_sup < 1) k_used_sup = 1;
            if (k_used_sup > k_num_super) k_used_sup = k_num_super;
            active_super = k_used_sup;
            CircularBuffer cb_kr(cb_k_range);
            cb_kr.reserve_back(1);
            volatile tt_l1_ptr uint32_t* kr_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_kr.get_write_ptr());
            kr_ptr[0] = k_num_super - active_super;
            kr_ptr[1] = k_num_super;
            cb_kr.push_back(1);
        }

        const uint32_t k_base_head = (nb * NQH + nq) * k_head_stride;
        const uint32_t v_base_head = (nb * NQH + nq) * v_head_stride;

        auto issue_k_super = [&](uint32_t sc) {
            const uint32_t slot0 = sc * group;
            cb_k.reserve_back(k_super_tiles);
            const uint32_t k_l1 = cb_k.get_write_ptr();
            for (uint32_t gr = 0; gr < group; ++gr) {
                const uint32_t kc = idx_ptr[slot0 + gr];
                const uint32_t kr0 = kc * sub_blk_t;
                const uint32_t k_rows = (kr0 < valid_Skt_logical)
                    ? (((valid_Skt_logical - kr0) < sub_blk_t) ? (valid_Skt_logical - kr0) : sub_blk_t)
                    : 0;
                const uint32_t base_k_tid = k_base_head + kr0 * DHt;
                const uint32_t r_off = gr * sub_blk_t;
                for (uint32_t r = 0; r < k_rows; ++r) {
                    const uint32_t src_row = base_k_tid + r * DHt;
                    for (uint32_t c = 0; c < DHt; ++c) {
                        const uint32_t dst_tidx = c * Sk_chunk_t + (r_off + r);
                        noc.async_read(k_reader, CoreLocalMem<uint32_t>(k_l1 + dst_tidx * k_tb), k_tb, {.page_id = src_row + c}, {});
                    }
                }
                for (uint32_t r = k_rows; r < sub_blk_t; ++r) {
                    for (uint32_t c = 0; c < DHt; ++c) {
                        const uint32_t dst_tidx = c * Sk_chunk_t + (r_off + r);
                        noc.async_write_zeros(cb_k, k_tb, {.offset_bytes = dst_tidx * k_tb});
                    }
                }
            }
        };

        auto issue_v_super = [&](uint32_t sc) {
            const uint32_t slot0 = sc * group;
            cb_v.reserve_back(v_super_tiles);
            const uint32_t v_l1 = cb_v.get_write_ptr();
            for (uint32_t gr = 0; gr < group; ++gr) {
                const uint32_t kc = idx_ptr[slot0 + gr];
                const uint32_t kr0 = kc * sub_blk_t;
                const uint32_t k_rows = (kr0 < valid_Skt_logical)
                    ? (((valid_Skt_logical - kr0) < sub_blk_t) ? (valid_Skt_logical - kr0) : sub_blk_t)
                    : 0;
                const uint32_t base_v_tid = v_base_head + kr0 * vDHt;
                const uint32_t r_off = gr * sub_blk_t;
                for (uint32_t r = 0; r < k_rows; ++r) {
                    const uint32_t src_row = base_v_tid + r * vDHt;
                    uint32_t wptr = v_l1 + (r_off + r) * vDHt * v_tb;
                    for (uint32_t c = 0; c < vDHt; ++c) {
                        noc.async_read(v_reader, CoreLocalMem<uint32_t>(wptr), v_tb, {.page_id = src_row + c}, {});
                        wptr += v_tb;
                    }
                }
                for (uint32_t r = k_rows; r < sub_blk_t; ++r) {
                    for (uint32_t c = 0; c < vDHt; ++c) {
                        const uint32_t dst_tidx = (r_off + r) * vDHt + c;
                        noc.async_write_zeros(cb_v, v_tb, {.offset_bytes = dst_tidx * v_tb});
                    }
                }
            }
        };

        // Pipelined K/V gather: overlap V[sc] + K[sc+1] in double-buffered CBs -> 1 read barrier per super-chunk!
        if (active_super > 0) {
            issue_k_super(0);
            noc.async_read_barrier();
            cb_k.push_back(k_super_tiles);
            for (uint32_t sc = 0; sc < active_super; ++sc) {
                issue_v_super(sc);
                if (sc + 1 < active_super) {
                    issue_k_super(sc + 1);
                }
                noc.async_read_barrier();
                cb_v.push_back(v_super_tiles);
                if (sc + 1 < active_super) {
                    cb_k.push_back(k_super_tiles);
                }
            }
        }
    }
}
"""

_SPARSE_SDPA_WRITER_CPP = r"""
#include <algorithm>
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/tensor_accessor.h"
#include "ttnn/kernel/dataflow/generate_bcast_scalar.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/dataflow_common.hpp"

void kernel_main() {
    Noc noc;
    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t NQH = get_compile_time_arg_val(1);
    constexpr uint32_t valid_Sqt = get_compile_time_arg_val(2);
    constexpr uint32_t vDHt = get_compile_time_arg_val(3);
    constexpr uint32_t Sq_chunk_t = get_compile_time_arg_val(4);
    constexpr uint32_t q_num_chunks = get_compile_time_arg_val(5);
    constexpr uint32_t identity_scalar_packed = get_compile_time_arg_val(6);
    constexpr uint32_t num_cores = get_compile_time_arg_val(7);
    constexpr bool use_lightweight_mask = get_compile_time_arg_val(8) == 1;
    constexpr uint32_t out_subblock_h = get_compile_time_arg_val(9);
    constexpr uint32_t k_partial_col = get_compile_time_arg_val(10);
    constexpr uint32_t cb_mask_in = get_compile_time_arg_val(11);
    constexpr uint32_t cb_identity_scale_in = get_compile_time_arg_val(12);
    constexpr uint32_t cb_col_identity = get_compile_time_arg_val(13);
    constexpr uint32_t cb_out = get_compile_time_arg_val(14);
    constexpr auto out_args = TensorAccessorArgs<15>();

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t core_id = get_arg_val<uint32_t>(1);
    const uint32_t global_q_count = get_arg_val<uint32_t>(2);

    constexpr uint32_t tile_bytes = get_tile_size(cb_out);
    const auto out_writer = TensorAccessor(out_args, out_addr);
    const auto out_tile_shape = TensorTileShape(B, 1, valid_Sqt, NQH * vDHt);
    constexpr uint32_t out_row_stride = NQH * vDHt;
    constexpr uint32_t barrier_threshold = get_barrier_read_threshold<tile_bytes, num_cores>();

    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
        cb_identity_scale_in,
        ckernel::PoolType::MAX,
        ckernel::ReduceDim::REDUCE_ROW,
        dataflow_kernel_lib::SUM_AND_MAX_REDUCE_FACTOR>();
    generate_bcast_col_scalar(CircularBuffer(cb_col_identity), identity_scalar_packed);

    if constexpr (use_lightweight_mask) {
        generate_lightweight_mask_tiles<k_partial_col, 0u, cb_mask_in, false, 0u>(noc);
    }

    for (uint32_t qi = 0; qi < global_q_count; ++qi) {
        const uint32_t g = core_id + qi * num_cores;
        const uint32_t nb = g / (NQH * q_num_chunks);
        const uint32_t rem = g - nb * (NQH * q_num_chunks);
        const uint32_t nq = rem / q_num_chunks;
        const uint32_t q_chunk = rem - nq * q_num_chunks;

        const uint32_t out_row_start_tile = std::min(q_chunk * Sq_chunk_t, valid_Sqt);
        const uint32_t out_row_end_tile = std::min(out_row_start_tile + Sq_chunk_t, valid_Sqt);
        const uint32_t out_row_tile_count = out_row_end_tile - out_row_start_tile;
        const uint32_t out_tile_id = out_tile_shape.id_of(nb, 0, out_row_start_tile, nq * vDHt);
        write_block_row_grouped(
            noc,
            out_writer,
            cb_out,
            Sq_chunk_t,
            out_row_tile_count,
            vDHt,
            out_tile_id,
            tile_bytes,
            out_subblock_h,
            barrier_threshold,
            out_row_stride);
    }
}
"""

_POOL256_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(1);
    constexpr uint32_t valid_St = get_compile_time_arg_val(2);
    constexpr uint32_t DHt = get_compile_time_arg_val(3);
    constexpr uint32_t blk_t = get_compile_time_arg_val(4);
    constexpr uint32_t n_blk = get_compile_time_arg_val(5);
    constexpr auto in_args = TensorAccessorArgs<6>();
    constexpr auto sc_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();

    const uint32_t b_start = get_arg_val<uint32_t>(0);
    const uint32_t b_count = get_arg_val<uint32_t>(1);
    if (b_count == 0) return;
    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t sc_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t tb = get_tile_size(cb_in);
    const uint32_t sc_tb = get_tile_size(cb_sc);
    const auto in_acc = TensorAccessor(in_args, in_addr, tb);
    const auto sc_acc = TensorAccessor(sc_args, sc_addr, sc_tb);

    cb_reserve_back(cb_sc, 1);
    noc_async_read_tile(0, sc_acc, get_write_ptr(cb_sc));
    noc_async_read_barrier();
    cb_push_back(cb_sc, 1);

    const uint32_t h_stride = valid_St * DHt;
    for (uint32_t bi = 0; bi < b_count; ++bi) {
        const uint32_t g = b_start + bi;
        const uint32_t h = g / n_blk;
        const uint32_t blk = g - h * n_blk;
        const uint32_t r0 = blk * blk_t;
        const uint32_t nr = ((valid_St - r0) < blk_t) ? (valid_St - r0) : blk_t;
        const uint32_t base_tid = h * h_stride + r0 * DHt;
        cb_reserve_back(cb_in, blk_t * DHt);
        uint32_t l1 = get_write_ptr(cb_in);
        for (uint32_t r = 0; r < nr; ++r) {
            for (uint32_t c = 0; c < DHt; ++c) {
                noc_async_read_tile(base_tid + r * DHt + c, in_acc, l1);
                l1 += tb;
            }
        }
        for (uint32_t r = nr; r < blk_t; ++r) {
            for (uint32_t c = 0; c < DHt; ++c) {
                uint64_t zaddr = get_noc_addr(MEM_ZEROS_BASE);
                uint32_t rem = tb;
                uint32_t dst = l1;
                while (rem > 0) {
                    uint32_t chunk = (rem < MEM_ZEROS_SIZE) ? rem : MEM_ZEROS_SIZE;
                    noc_async_read(zaddr, dst, chunk);
                    dst += chunk;
                    rem -= chunk;
                }
                l1 += tb;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_in, blk_t * DHt);
    }
}
"""

_POOL256_COMPUTE_CPP = r"""
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_COL
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/untilize.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(1);
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(2);
    constexpr uint32_t cb_out = get_compile_time_arg_val(3);
    constexpr uint32_t DHt = get_compile_time_arg_val(4);
    constexpr uint32_t blk_t = get_compile_time_arg_val(5);
    const uint32_t b_count = get_arg_val<uint32_t>(1);
    if (b_count == 0) return;

    compute_kernel_hw_startup(cb_in, cb_sc, cb_tmp);
    cb_wait_front(cb_sc, 1);

    for (uint32_t bi = 0; bi < b_count; ++bi) {
        cb_wait_front(cb_in, blk_t * DHt);
        cb_reserve_back(cb_tmp, DHt);
        reconfig_data_format(cb_in, cb_sc);
        pack_reconfig_data_format(cb_tmp);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL>(cb_in, cb_sc, cb_tmp);
        tile_regs_acquire();
        for (uint32_t r = 0; r < blk_t; ++r) {
            for (uint32_t c = 0; c < DHt; ++c) {
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL>(cb_in, cb_sc, r * DHt + c, 0, c);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < DHt; ++c) {
            pack_tile(c, cb_tmp);
        }
        tile_regs_release();
        reduce_uninit();
        cb_pop_front(cb_in, blk_t * DHt);
        cb_push_back(cb_tmp, DHt);

        cb_wait_front(cb_tmp, DHt);
        cb_reserve_back(cb_out, DHt);
        reconfig_data_format_srca(cb_tmp);
        pack_reconfig_data_format(cb_out);
        untilize_init(cb_tmp);
        untilize_block(cb_tmp, DHt, cb_out);
        untilize_uninit(cb_tmp);
        cb_pop_front(cb_tmp, DHt);
        cb_push_back(cb_out, DHt);
    }
}
"""

_POOL256_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t DHt = get_compile_time_arg_val(1);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(2);
    constexpr auto out_args = TensorAccessorArgs<3>();
    const uint32_t b_start = get_arg_val<uint32_t>(0);
    const uint32_t b_count = get_arg_val<uint32_t>(1);
    if (b_count == 0) return;
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const auto out_acc = TensorAccessor(out_args, out_addr, row_bytes);

    for (uint32_t bi = 0; bi < b_count; ++bi) {
        cb_wait_front(cb_out, DHt);
        const uint32_t l1 = get_read_ptr(cb_out);
        const uint64_t dst_noc = get_noc_addr(b_start + bi, out_acc);
        noc_async_write(l1, dst_noc, row_bytes);
        noc_async_writes_flushed();
        cb_pop_front(cb_out, DHt);
    }
    noc_async_write_barrier();
}
"""

_TOPK_ROUTER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/tensor_accessor.h"

static FORCE_INLINE int16_t bf16_to_ord(uint16_t u) {
    return (u & 0x8000u) ? static_cast<int16_t>(~(u & 0x7FFFu)) : static_cast<int16_t>(u);
}

void kernel_main() {
    Noc noc;
    constexpr uint32_t H = get_compile_time_arg_val(0);
    constexpr uint32_t n_q = get_compile_time_arg_val(1);
    constexpr uint32_t n_q_pad = get_compile_time_arg_val(2);
    constexpr uint32_t K_active = get_compile_time_arg_val(3);
    constexpr uint32_t n_pref = get_compile_time_arg_val(4);
    constexpr uint32_t f_lo = get_compile_time_arg_val(5);
    constexpr uint32_t f_hi = get_compile_time_arg_val(6);
    constexpr uint32_t cb_in = get_compile_time_arg_val(7);
    constexpr uint32_t cb_out = get_compile_time_arg_val(8);
    constexpr auto sc_args = TensorAccessorArgs<9>();
    constexpr auto out_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_count = get_arg_val<uint32_t>(1);
    if (r_count == 0) return;

    const uint32_t sc_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);

    constexpr uint32_t sc_stick_bytes = n_q_pad * 2;
    constexpr uint32_t out_stick_bytes = K_active * 4;
    const auto sc_acc = TensorAccessor(sc_args, sc_addr, sc_stick_bytes);
    const auto out_acc = TensorAccessor(out_args, out_addr, out_stick_bytes);

    CircularBuffer cb_s(cb_in);
    CircularBuffer cb_o(cb_out);
    cb_s.reserve_back(1);
    cb_o.reserve_back(1);
    const uint32_t s_l1 = cb_s.get_write_ptr();
    const uint32_t o_l1 = cb_o.get_write_ptr();
    volatile tt_l1_ptr uint16_t* s_ptr = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(s_l1);
    volatile tt_l1_ptr uint32_t* o_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(o_l1);

    uint8_t forced[512];
    int16_t top_val[128];
    uint16_t top_idx[128];

    const uint32_t max_k = n_q - 1;
    const int32_t offs[7] = {
        -static_cast<int32_t>(f_hi), -static_cast<int32_t>(f_lo), -1, 0, 1,
        static_cast<int32_t>(f_lo), static_cast<int32_t>(f_hi)
    };

    for (uint32_t ri = 0; ri < r_count; ++ri) {
        const uint32_t g = r_start + ri;
        const uint32_t h = g / n_q;
        const uint32_t q = g - h * n_q;
        const uint32_t sc_page = h * n_q_pad + q;

        noc.async_read(sc_acc, CoreLocalMem<uint32_t>(s_l1), sc_stick_bytes, {.page_id = sc_page}, {});
        noc.async_read_barrier();

        for (uint32_t k = 0; k < max_k; ++k) forced[k] = 0;

        uint32_t n_f = 0;
        const uint32_t pref_lim = (n_pref < max_k) ? n_pref : max_k;
        for (uint32_t k = 0; k < pref_lim; ++k) {
            if (n_f < (K_active - 1)) {
                forced[k] = 1;
                o_ptr[n_f++] = k;
            }
        }
        for (uint32_t oi = 0; oi < 7; ++oi) {
            int32_t c = static_cast<int32_t>(q) + offs[oi];
            if (c < 0) c = 0;
            if (c >= static_cast<int32_t>(max_k)) c = static_cast<int32_t>(max_k) - 1;
            uint32_t cu = static_cast<uint32_t>(c);
            if (!forced[cu] && n_f < (K_active - 1)) {
                forced[cu] = 1;
                o_ptr[n_f++] = cu;
            }
        }

        const uint32_t need = (K_active - 1) - n_f;
        if (need > 0) {
            int16_t min_v = -32768;
            uint32_t min_pos = 0;
            uint32_t filled = 0;
            for (uint32_t k = 0; k < max_k; ++k) {
                if (forced[k]) continue;
                const int16_t v = bf16_to_ord(s_ptr[k]);
                if (filled < need) {
                    top_val[filled] = v;
                    top_idx[filled] = static_cast<uint16_t>(k);
                    filled++;
                    if (filled == need) {
                        min_v = top_val[0];
                        min_pos = 0;
                        for (uint32_t j = 1; j < need; ++j) {
                            if (top_val[j] < min_v) { min_v = top_val[j]; min_pos = j; }
                        }
                    }
                } else if (v > min_v) {
                    top_val[min_pos] = v;
                    top_idx[min_pos] = static_cast<uint16_t>(k);
                    min_v = top_val[0];
                    min_pos = 0;
                    for (uint32_t j = 1; j < need; ++j) {
                        if (top_val[j] < min_v) { min_v = top_val[j]; min_pos = j; }
                    }
                }
            }
            for (uint32_t j = 0; j < filled; ++j) {
                o_ptr[n_f++] = static_cast<uint32_t>(top_idx[j]);
            }
        }
        o_ptr[K_active - 1] = max_k;

        noc.async_write(CoreLocalMem<uint32_t>(o_l1), out_acc, out_stick_bytes, {}, {.page_id = g});
        noc.async_writes_flushed();
    }
    noc.async_write_barrier();
}
"""


_POOL_QK256_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(1);
    constexpr uint32_t tensor_St = get_compile_time_arg_val(2);
    constexpr uint32_t valid_St = get_compile_time_arg_val(3);
    constexpr uint32_t DHt = get_compile_time_arg_val(4);
    constexpr uint32_t blk_t = get_compile_time_arg_val(5);
    constexpr uint32_t n_blk = get_compile_time_arg_val(6);
    constexpr uint32_t total_per_tensor = get_compile_time_arg_val(7);
    constexpr auto q_args = TensorAccessorArgs<8>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto sc_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();

    const uint32_t b_start = get_arg_val<uint32_t>(0);
    const uint32_t b_count = get_arg_val<uint32_t>(1);
    if (b_count == 0) return;
    const uint32_t q_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t sc_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t tb = get_tile_size(cb_in);
    const uint32_t sc_tb = get_tile_size(cb_sc);
    const auto q_acc = TensorAccessor(q_args, q_addr, tb);
    const auto k_acc = TensorAccessor(k_args, k_addr, tb);
    const auto sc_acc = TensorAccessor(sc_args, sc_addr, sc_tb);

    cb_reserve_back(cb_sc, 1);
    noc_async_read_tile(0, sc_acc, get_write_ptr(cb_sc));
    noc_async_read_barrier();
    cb_push_back(cb_sc, 1);

    const uint32_t h_stride = tensor_St * DHt;
    for (uint32_t bi = 0; bi < b_count; ++bi) {
        const uint32_t g_all = b_start + bi;
        const bool is_k = g_all >= total_per_tensor;
        const uint32_t g = is_k ? (g_all - total_per_tensor) : g_all;
        const uint32_t h = g / n_blk;
        const uint32_t blk = g - h * n_blk;
        const uint32_t r0 = blk * blk_t;
        const uint32_t nr = (r0 < valid_St) ? (((valid_St - r0) < blk_t) ? (valid_St - r0) : blk_t) : 0;
        const uint32_t base_tid = h * h_stride + r0 * DHt;
        cb_reserve_back(cb_in, blk_t * DHt);
        uint32_t l1 = get_write_ptr(cb_in);
        for (uint32_t r = 0; r < nr; ++r) {
            for (uint32_t c = 0; c < DHt; ++c) {
                if (is_k) {
                    noc_async_read_tile(base_tid + r * DHt + c, k_acc, l1);
                } else {
                    noc_async_read_tile(base_tid + r * DHt + c, q_acc, l1);
                }
                l1 += tb;
            }
        }
        for (uint32_t r = nr; r < blk_t; ++r) {
            for (uint32_t c = 0; c < DHt; ++c) {
                uint64_t zaddr = get_noc_addr(MEM_ZEROS_BASE);
                uint32_t rem = tb;
                uint32_t dst = l1;
                while (rem > 0) {
                    uint32_t chunk = (rem < MEM_ZEROS_SIZE) ? rem : MEM_ZEROS_SIZE;
                    noc_async_read(zaddr, dst, chunk);
                    dst += chunk;
                    rem -= chunk;
                }
                l1 += tb;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_in, blk_t * DHt);
    }
}
"""

_POOL_QK256_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t DHt = get_compile_time_arg_val(1);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t total_per_tensor = get_compile_time_arg_val(3);
    constexpr auto oq_args = TensorAccessorArgs<4>();
    constexpr auto ok_args = TensorAccessorArgs<oq_args.next_compile_time_args_offset()>();

    const uint32_t b_start = get_arg_val<uint32_t>(0);
    const uint32_t b_count = get_arg_val<uint32_t>(1);
    if (b_count == 0) return;
    const uint32_t oq_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t ok_addr = get_common_arg_val<uint32_t>(1);
    const auto oq_acc = TensorAccessor(oq_args, oq_addr, row_bytes);
    const auto ok_acc = TensorAccessor(ok_args, ok_addr, row_bytes);

    for (uint32_t bi = 0; bi < b_count; ++bi) {
        const uint32_t g_all = b_start + bi;
        const bool is_k = g_all >= total_per_tensor;
        const uint32_t g = is_k ? (g_all - total_per_tensor) : g_all;
        cb_wait_front(cb_out, DHt);
        const uint32_t l1 = get_read_ptr(cb_out);
        const uint64_t dst_noc = is_k ? get_noc_addr(g, ok_acc) : get_noc_addr(g, oq_acc);
        noc_async_write(l1, dst_noc, row_bytes);
        noc_async_writes_flushed();
        cb_pop_front(cb_out, DHt);
    }
    noc_async_write_barrier();
}
"""

_TOPK_MULTIREF_ROUTER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/tensor_accessor.h"

static FORCE_INLINE int16_t bf16_to_ord(uint16_t u) {
    return (u & 0x8000u) ? static_cast<int16_t>(~(u & 0x7FFFu)) : static_cast<int16_t>(u);
}

static FORCE_INLINE float bf16_to_f32(uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f;
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
}

static FORCE_INLINE float ord_to_f32(int16_t o) {
    uint16_t u = (o < 0) ? static_cast<uint16_t>((~o) | 0x8000u) : static_cast<uint16_t>(o);
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f;
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
}

static FORCE_INLINE int16_t f32_to_ord(float f) {
    uint32_t bits;
    __builtin_memcpy(&bits, &f, sizeof(bits));
    uint16_t u = static_cast<uint16_t>(bits >> 16);
    return bf16_to_ord(u);
}

static FORCE_INLINE void pick_top_range(
    const int16_t* s_ord,
    uint8_t* forced,
    volatile tt_l1_ptr uint32_t* o_ptr,
    uint32_t& n_f,
    uint32_t budget,
    uint32_t c0,
    uint32_t c1,
    uint32_t want) {
    uint32_t avail = (budget > n_f) ? (budget - n_f) : 0;
    uint32_t need = (want < avail) ? want : avail;
    if (need == 0 || c0 >= c1) return;
    int16_t lv[8];
    uint16_t li[8];
    if (need > 8) need = 8;
    uint32_t filled = 0;
    int16_t min_v = -32768;
    uint32_t min_pos = 0;
    for (uint32_t k = c0; k < c1; ++k) {
        if (forced[k]) continue;
        const int16_t v = s_ord[k];
        if (filled < need) {
            lv[filled] = v;
            li[filled] = static_cast<uint16_t>(k);
            filled++;
            if (filled == need) {
                min_v = lv[0];
                min_pos = 0;
                for (uint32_t j = 1; j < need; ++j) {
                    if (lv[j] < min_v) { min_v = lv[j]; min_pos = j; }
                }
            }
        } else if (v > min_v) {
            lv[min_pos] = v;
            li[min_pos] = static_cast<uint16_t>(k);
            min_v = lv[0];
            min_pos = 0;
            for (uint32_t j = 1; j < need; ++j) {
                if (lv[j] < min_v) { min_v = lv[j]; min_pos = j; }
            }
        }
    }
    for (uint32_t j = 0; j < filled; ++j) {
        uint32_t idx = static_cast<uint32_t>(li[j]);
        if (!forced[idx] && n_f < budget) {
            forced[idx] = 1;
            o_ptr[n_f++] = idx;
        }
    }
}

void kernel_main() {
    Noc noc;
    constexpr uint32_t H = get_compile_time_arg_val(0);
    constexpr uint32_t q_num_chunks = get_compile_time_arg_val(1);
    constexpr uint32_t q_per_group = get_compile_time_arg_val(2);
    constexpr uint32_t n_k = get_compile_time_arg_val(3);
    constexpr uint32_t n_k_pad = get_compile_time_arg_val(4);
    constexpr uint32_t K_active = get_compile_time_arg_val(5);
    constexpr uint32_t f_lo = get_compile_time_arg_val(6);
    constexpr uint32_t f_hi = get_compile_time_arg_val(7);
    constexpr uint32_t cb_in = get_compile_time_arg_val(8);
    constexpr uint32_t cb_out = get_compile_time_arg_val(9);
    constexpr uint32_t ADAPTIVE_K = get_compile_time_arg_val(10);
    constexpr uint32_t k_group = get_compile_time_arg_val(11);
    constexpr auto sc_args = TensorAccessorArgs<12>();
    constexpr auto out_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_count = get_arg_val<uint32_t>(1);
    if (r_count == 0) return;

    const uint32_t sc_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t n_segs = get_common_arg_val<uint32_t>(2);
    const uint32_t v_c0 = get_common_arg_val<uint32_t>(3);
    const uint32_t v_c1 = get_common_arg_val<uint32_t>(4);
    const uint32_t img_quota = get_common_arg_val<uint32_t>(5);
    const uint32_t vid_win = get_common_arg_val<uint32_t>(6);
    const uint32_t text_tail_force = get_common_arg_val<uint32_t>(7);
    const uint32_t k_min_arg = get_common_arg_val<uint32_t>(8);
    const uint32_t delta_raw_bits = get_common_arg_val<uint32_t>(9);
    float delta_raw_f = 0.0f;
    __builtin_memcpy(&delta_raw_f, &delta_raw_bits, sizeof(delta_raw_f));
    const uint32_t k_min_clamped = (k_min_arg > K_active) ? K_active : ((k_min_arg < 2) ? 2 : k_min_arg);

    constexpr uint32_t sc_stick_bytes = n_k_pad * 2;
    constexpr uint32_t out_stick_bytes = (ADAPTIVE_K ? (K_active + 1) : K_active) * 4;
    const auto sc_acc = TensorAccessor(sc_args, sc_addr, sc_stick_bytes);
    const auto out_acc = TensorAccessor(out_args, out_addr, out_stick_bytes);

    CircularBuffer cb_s(cb_in);
    CircularBuffer cb_o(cb_out);
    cb_s.reserve_back(q_per_group);
    cb_o.reserve_back(1);
    const uint32_t s_l1 = cb_s.get_write_ptr();
    const uint32_t s_page_bytes = get_tile_size(cb_in);
    const uint32_t o_l1 = cb_o.get_write_ptr();
    volatile tt_l1_ptr uint16_t* s0_ptr = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(s_l1);
    volatile tt_l1_ptr uint16_t* s1_ptr = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(s_l1 + s_page_bytes);
    volatile tt_l1_ptr uint32_t* o_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(o_l1);

    uint8_t forced[1024];
    int16_t s_ord[1024];
    int16_t top_val[128];
    uint16_t top_idx[128];

    const uint32_t max_k = n_k - 1;
    const uint32_t budget = K_active - 1;
    const uint32_t v_span = (v_c1 > v_c0) ? (v_c1 - v_c0) : 1;
    const int32_t offs[7] = {
        -static_cast<int32_t>(f_hi), -static_cast<int32_t>(f_lo), -1, 0, 1,
        static_cast<int32_t>(f_lo), static_cast<int32_t>(f_hi)
    };

    for (uint32_t ri = 0; ri < r_count; ++ri) {
        const uint32_t g = r_start + ri;
        const uint32_t h = g / q_num_chunks;
        const uint32_t qg = g - h * q_num_chunks;
        const uint32_t q0_raw = qg * q_per_group;
        const uint32_t q0 = (q0_raw < n_k) ? q0_raw : max_k;
        const uint32_t q1_raw = q0_raw + q_per_group - 1;
        const uint32_t q1 = (q1_raw < n_k) ? q1_raw : max_k;

        noc.async_read(sc_acc, CoreLocalMem<uint32_t>(s_l1), sc_stick_bytes, {.page_id = h * n_k_pad + q0}, {});
        if constexpr (q_per_group == 2) {
            if (q1 != q0) {
                noc.async_read(sc_acc, CoreLocalMem<uint32_t>(s_l1 + s_page_bytes), sc_stick_bytes, {.page_id = h * n_k_pad + q1}, {});
            }
        }
        noc.async_read_barrier();

        if constexpr (q_per_group == 2) {
            if (q1 != q0) {
                // Relative-peak normalization: Softmax is shift-invariant per query row, so compare
                // each chunk's logit deficit below its own query's peak; high-peak q1 can never starve q0!
                int16_t m0_ord = -32768;
                int16_t m1_ord = -32768;
                for (uint32_t k = 0; k < max_k; ++k) {
                    const int16_t v0 = bf16_to_ord(s0_ptr[k]);
                    const int16_t v1 = bf16_to_ord(s1_ptr[k]);
                    if (v0 > m0_ord) m0_ord = v0;
                    if (v1 > m1_ord) m1_ord = v1;
                }
                const float max0 = ord_to_f32(m0_ord);
                const float max1 = ord_to_f32(m1_ord);
                for (uint32_t k = 0; k < max_k; ++k) {
                    const float r0 = bf16_to_f32(s0_ptr[k]) - max0;
                    const float r1 = bf16_to_f32(s1_ptr[k]) - max1;
                    s_ord[k] = f32_to_ord((r1 > r0) ? r1 : r0);
                    forced[k] = 0;
                }
            } else {
                for (uint32_t k = 0; k < max_k; ++k) {
                    s_ord[k] = bf16_to_ord(s0_ptr[k]);
                    forced[k] = 0;
                }
            }
        } else {
            for (uint32_t k = 0; k < max_k; ++k) {
                s_ord[k] = bf16_to_ord(s0_ptr[k]);
                forced[k] = 0;
            }
        }
        uint32_t n_f = 0;

        auto force_one = [&](uint32_t idx) {
            if (idx < max_k && !forced[idx] && n_f < budget) {
                forced[idx] = 1;
                o_ptr[n_f++] = idx;
            }
        };

        // Pass 1: segment-aware lossless anchors & per-ref quotas (never truncates heavy ref2va!)
        for (uint32_t si = 0; si < n_segs; ++si) {
            const uint32_t base = 10 + si * 4;
            const uint32_t c0 = get_common_arg_val<uint32_t>(base + 0);
            const uint32_t c1 = get_common_arg_val<uint32_t>(base + 1);
            const uint32_t stype = get_common_arg_val<uint32_t>(base + 2);
            const uint32_t aux = get_common_arg_val<uint32_t>(base + 3);
            if (c0 >= c1 || c0 >= max_k) continue;
            const uint32_t ce = (c1 < max_k) ? c1 : max_k;
            const uint32_t slen = ce - c0;

            if (stype == 0) {  // SEG_TEXT: full prompt if <= 8 chunks, else head (1 or hero aux=3) + tail + Top-4 mid!
                if (slen <= 8) {
                    for (uint32_t k = c0; k < ce; ++k) force_one(k);
                } else {
                    const uint32_t head_n = (aux > 0) ? aux : 1;
                    const uint32_t h_end = (c0 + head_n < ce) ? (c0 + head_n) : ce;
                    for (uint32_t k = c0; k < h_end; ++k) force_one(k);
                    const uint32_t t0 = (ce > text_tail_force) ? (ce - text_tail_force) : h_end;
                    for (uint32_t k = t0; k < ce; ++k) force_one(k);
                    if (t0 > h_end) {
                        pick_top_range(s_ord, forced, o_ptr, n_f, budget, h_end, t0, 4);
                    }
                }
            } else if (stype == 1) {  // SEG_AUDIO (target aux=1 -> all; ref_audio aux=0 -> up to 2 endpoints)
                if (aux != 0 || slen <= 2) {
                    for (uint32_t k = c0; k < ce; ++k) force_one(k);
                } else {
                    force_one(c0);
                    force_one(ce - 1);
                }
            } else if (stype == 2) {  // SEG_REF_IMG: all if small, else per-seg aux (hero priority) or img_quota!
                const uint32_t seg_q = (aux > 0) ? aux : img_quota;
                if (seg_q == 0 || slen <= seg_q) {
                    for (uint32_t k = c0; k < ce; ++k) force_one(k);
                } else {
                    pick_top_range(s_ord, forced, o_ptr, n_f, budget, c0, ce, seg_q);
                }
            } else if (stype == 3) {  // SEG_REF_VID: time-aligned spatiotemporal lookup + semantic Top-1!
                uint32_t r_ctr = c0;
                if (q0 >= v_c0 && q0 < v_c1) {
                    r_ctr = c0 + ((q0 - v_c0) * slen) / v_span;
                } else if (q0 >= c0 && q0 < ce) {
                    r_ctr = q0;
                }
                if (r_ctr >= ce) r_ctr = ce - 1;
                force_one(r_ctr);
                if (vid_win >= 2 && r_ctr + 1 < ce) force_one(r_ctr + 1);
                if (vid_win >= 3 && r_ctr > c0) force_one(r_ctr - 1);
                if constexpr (q_per_group == 2) {
                    if (q1 != q0 && q1 >= v_c0 && q1 < v_c1) {
                        uint32_t r_ctr1 = c0 + ((q1 - v_c0) * slen) / v_span;
                        if (r_ctr1 >= ce) r_ctr1 = ce - 1;
                        force_one(r_ctr1);
                    }
                }
                pick_top_range(s_ord, forced, o_ptr, n_f, budget, c0, ce, 1);
            }
        }

        // Pass 2: Local 3D spatiotemporal neighbors around query q0 (and q1 when q_per_group==2)
        for (uint32_t oi = 0; oi < 7; ++oi) {
            int32_t c = static_cast<int32_t>(q0) + offs[oi];
            if (c < 0) c = 0;
            if (c >= static_cast<int32_t>(max_k)) c = static_cast<int32_t>(max_k) - 1;
            force_one(static_cast<uint32_t>(c));
        }
        if constexpr (q_per_group == 2) {
            if (q1 != q0) {
                for (uint32_t oi = 0; oi < 7; ++oi) {
                    int32_t c = static_cast<int32_t>(q1) + offs[oi];
                    if (c < 0) c = 0;
                    if (c >= static_cast<int32_t>(max_k)) c = static_cast<int32_t>(max_k) - 1;
                    force_one(static_cast<uint32_t>(c));
                }
            }
        }

        // Pass 3: Global per-head Top-K via O(N log K) binary min-heap (root top_val[0] is min!)
        const uint32_t need = (budget > n_f) ? (budget - n_f) : 0;
        if (need > 0) {
            auto sift_down_sz = [&](uint32_t p, int16_t v, uint16_t idx, uint32_t sz) {
                while (true) {
                    const uint32_t l = (p << 1) + 1;
                    if (l >= sz) break;
                    const uint32_t r = l + 1;
                    const uint32_t sm = (r < sz && top_val[r] < top_val[l]) ? r : l;
                    if (top_val[sm] < v) {
                        top_val[p] = top_val[sm];
                        top_idx[p] = top_idx[sm];
                        p = sm;
                    } else {
                        break;
                    }
                }
                top_val[p] = v;
                top_idx[p] = idx;
            };
            uint32_t filled = 0;
            int16_t max_ord = -32768;
            for (uint32_t k = 0; k < max_k; ++k) {
                const int16_t v = s_ord[k];
                if (v > max_ord) max_ord = v;
                if (forced[k]) continue;
                if (filled < need) {
                    top_val[filled] = v;
                    top_idx[filled] = static_cast<uint16_t>(k);
                    filled++;
                    if (filled == need) {
                        for (int32_t h_i = static_cast<int32_t>(need >> 1) - 1; h_i >= 0; --h_i) {
                            const uint32_t u = static_cast<uint32_t>(h_i);
                            sift_down_sz(u, top_val[u], top_idx[u], need);
                        }
                    }
                } else if (v > top_val[0]) {
                    sift_down_sz(0, v, static_cast<uint16_t>(k), need);
                }
            }
            if constexpr (ADAPTIVE_K != 0) {
                const int16_t thresh_ord = f32_to_ord(ord_to_f32(max_ord) - delta_raw_f);
                uint32_t n_above = 0;
                for (uint32_t j = 0; j < filled; ++j) {
                    if (top_val[j] >= thresh_ord) n_above++;
                }
                const uint32_t min_target = (k_min_clamped > 1) ? (k_min_clamped - 1) : 1;
                if (n_f + n_above >= min_target) {
                    for (uint32_t j = 0; j < filled; ++j) {
                        if (top_val[j] >= thresh_ord) {
                            const uint32_t idx = static_cast<uint32_t>(top_idx[j]);
                            forced[idx] = 1;
                            o_ptr[n_f++] = idx;
                        }
                    }
                } else {
                    uint32_t want_extra = min_target - n_f;
                    if (want_extra > filled) want_extra = filled;
                    if (filled < need && filled > want_extra && filled > 1) {
                        for (int32_t h_i = static_cast<int32_t>(filled >> 1) - 1; h_i >= 0; --h_i) {
                            const uint32_t u = static_cast<uint32_t>(h_i);
                            sift_down_sz(u, top_val[u], top_idx[u], filled);
                        }
                    }
                    uint32_t cur_sz = filled;
                    while (cur_sz > want_extra) {
                        cur_sz--;
                        sift_down_sz(0, top_val[cur_sz], top_idx[cur_sz], cur_sz);
                    }
                    for (uint32_t j = 0; j < want_extra; ++j) {
                        const uint32_t idx = static_cast<uint32_t>(top_idx[j]);
                        forced[idx] = 1;
                        o_ptr[n_f++] = idx;
                    }
                }
                if constexpr (k_group > 1) {
                    while (((n_f + 1) % k_group) != 0 && n_f < budget) {
                        int16_t best_v = -32768;
                        uint32_t best_k = 0;
                        bool found = false;
                        for (uint32_t k = 0; k < max_k; ++k) {
                            if (!forced[k] && (!found || s_ord[k] > best_v)) {
                                best_v = s_ord[k];
                                best_k = k;
                                found = true;
                            }
                        }
                        if (!found) break;
                        forced[best_k] = 1;
                        o_ptr[n_f++] = best_k;
                    }
                }
            } else {
                for (uint32_t j = 0; j < filled; ++j) {
                    o_ptr[n_f++] = static_cast<uint32_t>(top_idx[j]);
                }
            }
        }
        // Final active slot is ALWAYS the partial tail chunk max_k for exact sdpa.cpp tail masking!
        if constexpr (ADAPTIVE_K != 0) {
            o_ptr[n_f++] = max_k;
            o_ptr[K_active] = n_f;
        } else {
            o_ptr[K_active - 1] = max_k;
        }

        noc.async_write(CoreLocalMem<uint32_t>(o_l1), out_acc, out_stick_bytes, {}, {.page_id = g});
        noc.async_writes_flushed();
    }
    noc.async_write_barrier();
}
"""

_ADD_RMS_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_w = get_compile_time_arg_val(0);
    constexpr uint32_t cb_x = get_compile_time_arg_val(1);
    constexpr uint32_t cb_p = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(3);
    constexpr uint32_t cb_eps = get_compile_time_arg_val(4);
    constexpr uint32_t W_t = get_compile_time_arg_val(5);
    constexpr uint32_t BATCH = get_compile_time_arg_val(6);
    constexpr auto x_args = TensorAccessorArgs<7>();
    constexpr auto p_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto sc_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto eps_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_count = get_arg_val<uint32_t>(1);
    if (r_count == 0) return;

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t p_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t sc_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t eps_addr = get_common_arg_val<uint32_t>(4);

    const uint32_t tb_x = get_tile_size(cb_x);
    const uint32_t tb_p = get_tile_size(cb_p);
    const uint32_t tb_w = get_tile_size(cb_w);
    const uint32_t tb_sc = get_tile_size(cb_sc);

    const auto x_acc = TensorAccessor(x_args, x_addr, tb_x);
    const auto p_acc = TensorAccessor(p_args, p_addr, tb_p);
    const auto w_acc = TensorAccessor(w_args, w_addr, tb_w);
    const auto sc_acc = TensorAccessor(sc_args, sc_addr, tb_sc);
    const auto eps_acc = TensorAccessor(eps_args, eps_addr, tb_sc);

    cb_reserve_back(cb_sc, 1);
    cb_reserve_back(cb_eps, 1);
    cb_reserve_back(cb_w, W_t);
    noc_async_read_tile(0, sc_acc, get_write_ptr(cb_sc));
    noc_async_read_tile(0, eps_acc, get_write_ptr(cb_eps));
    uint32_t lw = get_write_ptr(cb_w);
    for (uint32_t c = 0; c < W_t; ++c) {
        noc_async_read_tile(c, w_acc, lw);
        lw += tb_w;
    }
    noc_async_read_barrier();
    cb_push_back(cb_sc, 1);
    cb_push_back(cb_eps, 1);
    cb_push_back(cb_w, W_t);

    for (uint32_t ri = 0; ri < r_count; ++ri) {
        const uint32_t row_base = (r_start + ri) * W_t;
        for (uint32_t c = 0; c < W_t; c += BATCH) {
            cb_reserve_back(cb_x, BATCH);
            cb_reserve_back(cb_p, BATCH);
            uint32_t lx = get_write_ptr(cb_x);
            uint32_t lp = get_write_ptr(cb_p);
            for (uint32_t i = 0; i < BATCH; ++i) {
                noc_async_read_tile(row_base + c + i, x_acc, lx);
                noc_async_read_tile(row_base + c + i, p_acc, lp);
                lx += tb_x;
                lp += tb_p;
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, BATCH);
            cb_push_back(cb_p, BATCH);
        }
    }
}
"""

_ADD_RMS_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/rsqrt.h"

void kernel_main() {
    constexpr uint32_t cb_w = get_compile_time_arg_val(0);
    constexpr uint32_t cb_x = get_compile_time_arg_val(1);
    constexpr uint32_t cb_p = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(3);
    constexpr uint32_t cb_eps = get_compile_time_arg_val(4);
    constexpr uint32_t cb_rstd = get_compile_time_arg_val(5);
    constexpr uint32_t cb_acc = get_compile_time_arg_val(6);
    constexpr uint32_t cb_acc2 = get_compile_time_arg_val(7);
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(8);
    constexpr uint32_t cb_xnew = get_compile_time_arg_val(9);
    constexpr uint32_t cb_out_x = get_compile_time_arg_val(10);
    constexpr uint32_t cb_out_h = get_compile_time_arg_val(11);
    constexpr uint32_t W_t = get_compile_time_arg_val(12);
    constexpr uint32_t BATCH = get_compile_time_arg_val(13);

    const uint32_t r_count = get_arg_val<uint32_t>(1);
    if (r_count == 0) return;

    compute_kernel_hw_startup(cb_x, cb_p, cb_xnew);
    cb_wait_front(cb_sc, 1);
    cb_wait_front(cb_eps, 1);
    cb_wait_front(cb_w, W_t);

    for (uint32_t ri = 0; ri < r_count; ++ri) {
        // Phase 1: x_new = x + p -> L1 cb_xnew AND DRAM cb_out_x
        cb_reserve_back(cb_xnew, W_t);
        reconfig_data_format(cb_x, cb_p);
        pack_reconfig_data_format(cb_out_x);
        add_init(cb_x, cb_p);
        for (uint32_t c = 0; c < W_t; c += BATCH) {
            cb_wait_front(cb_x, BATCH);
            cb_wait_front(cb_p, BATCH);
            cb_reserve_back(cb_out_x, BATCH);
            tile_regs_acquire();
            for (uint32_t i = 0; i < BATCH; ++i) add_tiles(cb_x, cb_p, i, i, i);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < BATCH; ++i) {
                pack_tile(i, cb_xnew);
                pack_tile(i, cb_out_x);
            }
            tile_regs_release();
            cb_pop_front(cb_x, BATCH);
            cb_pop_front(cb_p, BATCH);
            cb_push_back(cb_out_x, BATCH);
        }
        cb_push_back(cb_xnew, W_t);
        cb_wait_front(cb_xnew, W_t);

        // Phase 2: Full-FP32 RMSNorm variance via single-tile L1 packer accumulation (1 reduce_tile vs W_t/BATCH!)
        reconfig_data_format(cb_xnew, cb_xnew);
        pack_reconfig_data_format(cb_acc);
        mul_init(cb_xnew, cb_xnew);
        cb_reserve_back(cb_acc, 1);
        PACK((llk_pack_reconfig_l1_acc(0)));
        for (uint32_t c = 0; c < W_t; c += BATCH) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < BATCH; ++i) mul_tiles(cb_xnew, cb_xnew, c + i, c + i, i);
            tile_regs_commit();
            tile_regs_wait();
            if (c == 0) {
                pack_tile<true>(0, cb_acc, 0);
                PACK((llk_pack_reconfig_l1_acc(1)));
                for (uint32_t i = 1; i < BATCH; ++i) pack_tile<true>(i, cb_acc, 0);
            } else {
                for (uint32_t i = 0; i < BATCH; ++i) pack_tile<true>(i, cb_acc, 0);
            }
            tile_regs_release();
        }
        PACK((llk_pack_reconfig_l1_acc(0)));
        cb_push_back(cb_acc, 1);
        cb_wait_front(cb_acc, 1);

        reconfig_data_format(cb_sc, cb_acc);
        pack_reconfig_data_format(cb_acc2);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_acc, cb_sc, cb_acc2);
        cb_reserve_back(cb_acc2, 1);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_acc, cb_sc, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_acc2);
        tile_regs_release();
        reduce_uninit();
        cb_pop_front(cb_acc, 1);
        cb_push_back(cb_acc2, 1);
        cb_wait_front(cb_acc2, 1);

        // rstd = rsqrt(mean_sq + eps)
        const uint32_t nxt_sum_cb = cb_rstd;
        reconfig_data_format(cb_acc2, cb_eps);
        pack_reconfig_data_format(nxt_sum_cb);
        add_init(cb_acc2, cb_eps);
        cb_reserve_back(nxt_sum_cb, 1);
        tile_regs_acquire();
        add_tiles(cb_acc2, cb_eps, 0, 0, 0);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, nxt_sum_cb);
        tile_regs_release();
        cb_pop_front(cb_acc2, 1);
        cb_push_back(nxt_sum_cb, 1);
        cb_wait_front(nxt_sum_cb, 1);

        // Phase 3: out_h = (x_new * rstd) * bcast_rows(w) -> pack directly to BFP8!
        for (uint32_t c = 0; c < W_t; c += BATCH) {
            reconfig_data_format(cb_xnew, nxt_sum_cb);
            pack_reconfig_data_format(cb_tmp);
            mul_bcast_cols_init(cb_xnew, nxt_sum_cb);
            cb_reserve_back(cb_tmp, BATCH);
            tile_regs_acquire();
            for (uint32_t i = 0; i < BATCH; ++i) mul_tiles_bcast_cols(cb_xnew, nxt_sum_cb, c + i, 0, i);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < BATCH; ++i) pack_tile(i, cb_tmp);
            tile_regs_release();
            cb_push_back(cb_tmp, BATCH);
            cb_wait_front(cb_tmp, BATCH);

            reconfig_data_format(cb_tmp, cb_w);
            pack_reconfig_data_format(cb_out_h);
            mul_bcast_rows_init(cb_tmp, cb_w);
            cb_reserve_back(cb_out_h, BATCH);
            tile_regs_acquire();
            for (uint32_t i = 0; i < BATCH; ++i) mul_tiles_bcast_rows(cb_tmp, cb_w, i, c + i, i);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < BATCH; ++i) pack_tile(i, cb_out_h);
            tile_regs_release();
            cb_pop_front(cb_tmp, BATCH);
            cb_push_back(cb_out_h, BATCH);
        }
        cb_pop_front(cb_xnew, W_t);
        cb_pop_front(nxt_sum_cb, 1);
    }
    cb_pop_front(cb_w, W_t);
    cb_pop_front(cb_sc, 1);
    cb_pop_front(cb_eps, 1);
}
"""

_ADD_RMS_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out_h = get_compile_time_arg_val(1);
    constexpr uint32_t W_t = get_compile_time_arg_val(2);
    constexpr uint32_t BATCH = get_compile_time_arg_val(3);
    constexpr auto ox_args = TensorAccessorArgs<4>();
    constexpr auto oh_args = TensorAccessorArgs<ox_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_count = get_arg_val<uint32_t>(1);
    if (r_count == 0) return;

    const uint32_t ox_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t oh_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t tb_ox = get_tile_size(cb_out_x);
    const uint32_t tb_oh = get_tile_size(cb_out_h);
    const auto ox_acc = TensorAccessor(ox_args, ox_addr, tb_ox);
    const auto oh_acc = TensorAccessor(oh_args, oh_addr, tb_oh);

    for (uint32_t ri = 0; ri < r_count; ++ri) {
        const uint32_t row_base = (r_start + ri) * W_t;
        for (uint32_t c = 0; c < W_t; c += BATCH) {
            cb_wait_front(cb_out_x, BATCH);
            uint32_t lout = get_read_ptr(cb_out_x);
            for (uint32_t i = 0; i < BATCH; ++i) {
                noc_async_write_tile(row_base + c + i, ox_acc, lout);
                lout += tb_ox;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out_x, BATCH);
        }
        for (uint32_t c = 0; c < W_t; c += BATCH) {
            cb_wait_front(cb_out_h, BATCH);
            uint32_t lout = get_read_ptr(cb_out_h);
            for (uint32_t i = 0; i < BATCH; ++i) {
                noc_async_write_tile(row_base + c + i, oh_acc, lout);
                lout += tb_oh;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out_h, BATCH);
        }
    }
    noc_async_write_barrier();
}
"""


_QKV_NRS_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_q = get_compile_time_arg_val(0);
    constexpr uint32_t cb_k = get_compile_time_arg_val(1);
    constexpr uint32_t cb_v = get_compile_time_arg_val(2);
    constexpr uint32_t cb_wq = get_compile_time_arg_val(3);
    constexpr uint32_t cb_wk = get_compile_time_arg_val(4);
    constexpr uint32_t cb_cos = get_compile_time_arg_val(5);
    constexpr uint32_t cb_sin = get_compile_time_arg_val(6);
    constexpr uint32_t cb_tmat = get_compile_time_arg_val(7);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(8);
    constexpr uint32_t cb_eps = get_compile_time_arg_val(9);
    constexpr uint32_t NH = get_compile_time_arg_val(10);
    constexpr uint32_t HD_T = get_compile_time_arg_val(11);
    constexpr uint32_t HGRP = get_compile_time_arg_val(12);
    constexpr uint32_t W_T = NH * HD_T;
    constexpr uint32_t TGRP = HGRP * HD_T;
    constexpr auto q_args = TensorAccessorArgs<13>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto wq_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto wk_args = TensorAccessorArgs<wq_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<wk_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto tmat_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
    constexpr auto sc_args = TensorAccessorArgs<tmat_args.next_compile_time_args_offset()>();
    constexpr auto eps_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t n_rows = get_arg_val<uint32_t>(1);
    if (n_rows == 0) return;
    const uint32_t r_end = r_start + n_rows;

    const uint32_t tb_in = get_tile_size(cb_q);
    const uint32_t tb_w = get_tile_size(cb_wq);
    const uint32_t tb_fp32 = get_tile_size(cb_cos);

    const auto q_acc = TensorAccessor(q_args, get_common_arg_val<uint32_t>(0), tb_in);
    const auto k_acc = TensorAccessor(k_args, get_common_arg_val<uint32_t>(1), tb_in);
    const auto v_acc = TensorAccessor(v_args, get_common_arg_val<uint32_t>(2), tb_in);
    const auto wq_acc = TensorAccessor(wq_args, get_common_arg_val<uint32_t>(3), tb_w);
    const auto wk_acc = TensorAccessor(wk_args, get_common_arg_val<uint32_t>(4), tb_w);
    const auto cos_acc = TensorAccessor(cos_args, get_common_arg_val<uint32_t>(5), tb_fp32);
    const auto sin_acc = TensorAccessor(sin_args, get_common_arg_val<uint32_t>(6), tb_fp32);
    const auto tmat_acc = TensorAccessor(tmat_args, get_common_arg_val<uint32_t>(7), tb_w);
    const auto sc_acc = TensorAccessor(sc_args, get_common_arg_val<uint32_t>(8), tb_fp32);
    const auto eps_acc = TensorAccessor(eps_args, get_common_arg_val<uint32_t>(9), tb_fp32);

    cb_reserve_back(cb_wq, HD_T);
    cb_reserve_back(cb_wk, HD_T);
    cb_reserve_back(cb_tmat, 1);
    cb_reserve_back(cb_sc, 1);
    cb_reserve_back(cb_eps, 1);
    uint32_t lwq = get_write_ptr(cb_wq), lwk = get_write_ptr(cb_wk);
    for (uint32_t c = 0; c < HD_T; ++c) {
        noc_async_read_tile(c, wq_acc, lwq);
        noc_async_read_tile(c, wk_acc, lwk);
        lwq += tb_w;
        lwk += tb_w;
    }
    noc_async_read_tile(0, tmat_acc, get_write_ptr(cb_tmat));
    noc_async_read_tile(0, sc_acc, get_write_ptr(cb_sc));
    noc_async_read_tile(0, eps_acc, get_write_ptr(cb_eps));
    noc_async_read_barrier();
    cb_push_back(cb_wq, HD_T);
    cb_push_back(cb_wk, HD_T);
    cb_push_back(cb_tmat, 1);
    cb_push_back(cb_sc, 1);
    cb_push_back(cb_eps, 1);

    for (uint32_t r = r_start; r < r_end; ++r) {
        const uint32_t row_base = r * W_T;
        const uint32_t cs_base = r * HD_T;

        cb_reserve_back(cb_cos, HD_T);
        cb_reserve_back(cb_sin, HD_T);
        uint32_t lcos = get_write_ptr(cb_cos), lsin = get_write_ptr(cb_sin);
        for (uint32_t c = 0; c < HD_T; ++c) {
            noc_async_read_tile(cs_base + c, cos_acc, lcos);
            noc_async_read_tile(cs_base + c, sin_acc, lsin);
            lcos += tb_fp32;
            lsin += tb_fp32;
        }
        noc_async_read_barrier();
        cb_push_back(cb_cos, HD_T);
        cb_push_back(cb_sin, HD_T);

        for (uint32_t hg = 0; hg < NH; hg += HGRP) {
            const uint32_t gb = row_base + hg * HD_T;
            cb_reserve_back(cb_q, TGRP);
            uint32_t lq = get_write_ptr(cb_q);
            for (uint32_t i = 0; i < TGRP; ++i) {
                noc_async_read_tile(gb + i, q_acc, lq);
                lq += tb_in;
            }
            noc_async_read_barrier();
            cb_push_back(cb_q, TGRP);

            cb_reserve_back(cb_k, TGRP);
            uint32_t lk = get_write_ptr(cb_k);
            for (uint32_t i = 0; i < TGRP; ++i) {
                noc_async_read_tile(gb + i, k_acc, lk);
                lk += tb_in;
            }
            noc_async_read_barrier();
            cb_push_back(cb_k, TGRP);

            cb_reserve_back(cb_v, TGRP);
            uint32_t lv = get_write_ptr(cb_v);
            for (uint32_t i = 0; i < TGRP; ++i) {
                noc_async_read_tile(gb + i, v_acc, lv);
                lv += tb_in;
            }
            noc_async_read_barrier();
            cb_push_back(cb_v, TGRP);
        }
    }
}
"""

_QKV_NRS_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"

template <uint32_t HGRP, uint32_t HD_T>
FORCE_INLINE void process_head_group(
    uint32_t cb_in, uint32_t cb_w, uint32_t cb_cos, uint32_t cb_sin,
    uint32_t cb_tmat, uint32_t cb_sc, uint32_t cb_eps,
    uint32_t cb_sq, uint32_t cb_rstd, uint32_t cb_xn, uint32_t cb_xrot, uint32_t cb_tmp, uint32_t cb_out) {
    constexpr uint32_t TGRP = HGRP * HD_T;
    cb_wait_front(cb_in, TGRP);

    // 1. x^2 -> cb_tmp[0..TGRP-1]
    reconfig_data_format(cb_in, cb_in);
    pack_reconfig_data_format(cb_tmp);
    mul_init(cb_in, cb_in);
    cb_reserve_back(cb_tmp, TGRP);
    for (uint32_t t = 0; t < TGRP; t += 4) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4; ++i) mul_tiles(cb_in, cb_in, t + i, t + i, i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 4; ++i) pack_tile(i, cb_tmp);
        tile_regs_release();
    }
    cb_push_back(cb_tmp, TGRP);
    cb_wait_front(cb_tmp, TGRP);

    // 2. Reduce HD_T tiles per head -> cb_sq[0..HGRP-1]
    reconfig_data_format(cb_sc, cb_tmp);
    pack_reconfig_data_format(cb_sq);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_tmp, cb_sc, cb_sq);
    cb_reserve_back(cb_sq, HGRP);
    for (uint32_t h = 0; h < HGRP; ++h) {
        uint32_t hb = h * HD_T;
        tile_regs_acquire();
        for (uint32_t c = 0; c < HD_T; ++c)
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_tmp, cb_sc, hb + c, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
    }
    reduce_uninit();
    cb_pop_front(cb_tmp, TGRP);
    cb_push_back(cb_sq, HGRP);
    cb_wait_front(cb_sq, HGRP);

    // 3. +eps + rsqrt -> cb_rstd[0..HGRP-1]
    reconfig_data_format(cb_sq, cb_eps);
    pack_reconfig_data_format(cb_rstd);
    add_init(cb_sq, cb_eps);
    cb_reserve_back(cb_rstd, HGRP);
    for (uint32_t h = 0; h < HGRP; h += 4) {
        uint32_t n = (HGRP - h < 4) ? (HGRP - h) : 4;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) add_tiles(cb_sq, cb_eps, h + i, 0, i);
        rsqrt_tile_init();
        for (uint32_t i = 0; i < n; ++i) rsqrt_tile(i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) pack_tile(i, cb_rstd);
        tile_regs_release();
    }
    cb_pop_front(cb_sq, HGRP);
    cb_push_back(cb_rstd, HGRP);
    cb_wait_front(cb_rstd, HGRP);

    // 4. x * rstd (col-bcast) -> cb_xn[0..TGRP-1]
    reconfig_data_format(cb_in, cb_rstd);
    pack_reconfig_data_format(cb_xn);
    mul_bcast_cols_init(cb_in, cb_rstd);
    cb_reserve_back(cb_xn, TGRP);
    for (uint32_t h = 0; h < HGRP; ++h) {
        uint32_t hb = h * HD_T;
        tile_regs_acquire();
        for (uint32_t c = 0; c < HD_T; ++c) mul_tiles_bcast_cols(cb_in, cb_rstd, hb + c, h, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < HD_T; ++c) pack_tile(c, cb_xn);
        tile_regs_release();
    }
    cb_pop_front(cb_in, TGRP);
    cb_pop_front(cb_rstd, HGRP);
    cb_push_back(cb_xn, TGRP);
    cb_wait_front(cb_xn, TGRP);

    // 5. x_rms * w (32-row replicated weight) -> cb_xrot[0..TGRP-1]
    reconfig_data_format(cb_xn, cb_w);
    pack_reconfig_data_format(cb_xrot);
    mul_init(cb_xn, cb_w);
    cb_reserve_back(cb_xrot, TGRP);
    for (uint32_t h = 0; h < HGRP; ++h) {
        uint32_t hb = h * HD_T;
        tile_regs_acquire();
        for (uint32_t c = 0; c < HD_T; ++c) mul_tiles(cb_xn, cb_w, hb + c, c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < HD_T; ++c) pack_tile(c, cb_xrot);
        tile_regs_release();
    }
    cb_pop_front(cb_xn, TGRP);
    cb_push_back(cb_xrot, TGRP);
    cb_wait_front(cb_xrot, TGRP);

    // 6. rot = normed @ trans_mat -> cb_xn[0..TGRP-1]
    reconfig_data_format(cb_tmat, cb_xrot);
    pack_reconfig_data_format(cb_xn);
    matmul_block_init(cb_xrot, cb_tmat, 0, 1, HD_T, 1);
    cb_reserve_back(cb_xn, TGRP);
    for (uint32_t h = 0; h < HGRP; ++h) {
        tile_regs_acquire();
        matmul_block(cb_xrot, cb_tmat, h * HD_T, 0, 0, 0, 1, HD_T, 1);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < HD_T; ++c) pack_tile(c, cb_xn);
        tile_regs_release();
    }
    cb_push_back(cb_xn, TGRP);
    cb_wait_front(cb_xn, TGRP);

    // 7. normed * cos -> cb_tmp
    reconfig_data_format(cb_xrot, cb_cos);
    pack_reconfig_data_format(cb_tmp);
    mul_init(cb_xrot, cb_cos);
    cb_reserve_back(cb_tmp, TGRP);
    for (uint32_t h = 0; h < HGRP; ++h) {
        uint32_t hb = h * HD_T;
        tile_regs_acquire();
        for (uint32_t c = 0; c < HD_T; ++c) mul_tiles(cb_xrot, cb_cos, hb + c, c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < HD_T; ++c) pack_tile(c, cb_tmp);
        tile_regs_release();
    }
    cb_pop_front(cb_xrot, TGRP);
    cb_push_back(cb_tmp, TGRP);
    cb_wait_front(cb_tmp, TGRP);

    // 8. rot * sin -> cb_xrot
    reconfig_data_format(cb_xn, cb_sin);
    pack_reconfig_data_format(cb_xrot);
    mul_init(cb_xn, cb_sin);
    cb_reserve_back(cb_xrot, TGRP);
    for (uint32_t h = 0; h < HGRP; ++h) {
        uint32_t hb = h * HD_T;
        tile_regs_acquire();
        for (uint32_t c = 0; c < HD_T; ++c) mul_tiles(cb_xn, cb_sin, hb + c, c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < HD_T; ++c) pack_tile(c, cb_xrot);
        tile_regs_release();
    }
    cb_pop_front(cb_xn, TGRP);
    cb_push_back(cb_xrot, TGRP);
    cb_wait_front(cb_xrot, TGRP);

    // 9. cb_tmp + cb_xrot -> cb_out
    reconfig_data_format(cb_tmp, cb_xrot);
    pack_reconfig_data_format(cb_out);
    add_init(cb_tmp, cb_xrot);
    cb_reserve_back(cb_out, TGRP);
    for (uint32_t t = 0; t < TGRP; t += 4) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4; ++i) add_tiles(cb_tmp, cb_xrot, t + i, t + i, i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 4; ++i) pack_tile(i, cb_out);
        tile_regs_release();
    }
    cb_pop_front(cb_tmp, TGRP);
    cb_pop_front(cb_xrot, TGRP);
    cb_push_back(cb_out, TGRP);
}

void kernel_main() {
    constexpr uint32_t cb_q = get_compile_time_arg_val(0);
    constexpr uint32_t cb_k = get_compile_time_arg_val(1);
    constexpr uint32_t cb_v = get_compile_time_arg_val(2);
    constexpr uint32_t cb_wq = get_compile_time_arg_val(3);
    constexpr uint32_t cb_wk = get_compile_time_arg_val(4);
    constexpr uint32_t cb_cos = get_compile_time_arg_val(5);
    constexpr uint32_t cb_sin = get_compile_time_arg_val(6);
    constexpr uint32_t cb_tmat = get_compile_time_arg_val(7);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(8);
    constexpr uint32_t cb_eps = get_compile_time_arg_val(9);
    constexpr uint32_t cb_sq = get_compile_time_arg_val(10);
    constexpr uint32_t cb_rstd = get_compile_time_arg_val(11);
    constexpr uint32_t cb_xn = get_compile_time_arg_val(12);
    constexpr uint32_t cb_xrot = get_compile_time_arg_val(13);
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(14);
    constexpr uint32_t cb_oq = get_compile_time_arg_val(15);
    constexpr uint32_t cb_ok = get_compile_time_arg_val(16);
    constexpr uint32_t cb_ov = get_compile_time_arg_val(17);
    constexpr uint32_t NH = get_compile_time_arg_val(18);
    constexpr uint32_t HD_T = get_compile_time_arg_val(19);
    constexpr uint32_t HGRP = get_compile_time_arg_val(20);
    constexpr uint32_t TGRP = HGRP * HD_T;

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t n_rows = get_arg_val<uint32_t>(1);
    if (n_rows == 0) return;
    const uint32_t r_end = r_start + n_rows;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_xrot, cb_tmat, cb_xn);
    matmul_init(cb_xrot, cb_tmat);
    compute_kernel_hw_startup(cb_q, cb_q, cb_tmp);

    cb_wait_front(cb_wq, HD_T);
    cb_wait_front(cb_wk, HD_T);
    cb_wait_front(cb_tmat, 1);
    cb_wait_front(cb_sc, 1);
    cb_wait_front(cb_eps, 1);

    for (uint32_t r = r_start; r < r_end; ++r) {
        cb_wait_front(cb_cos, HD_T);
        cb_wait_front(cb_sin, HD_T);
        for (uint32_t hg = 0; hg < NH; hg += HGRP) {
            process_head_group<HGRP, HD_T>(cb_q, cb_wq, cb_cos, cb_sin, cb_tmat, cb_sc, cb_eps, cb_sq, cb_rstd, cb_xn, cb_xrot, cb_tmp, cb_oq);
            process_head_group<HGRP, HD_T>(cb_k, cb_wk, cb_cos, cb_sin, cb_tmat, cb_sc, cb_eps, cb_sq, cb_rstd, cb_xn, cb_xrot, cb_tmp, cb_ok);
            cb_wait_front(cb_v, TGRP);
            reconfig_data_format(cb_v, cb_v);
            pack_reconfig_data_format(cb_ov);
            copy_init(cb_v);
            cb_reserve_back(cb_ov, TGRP);
            for (uint32_t t = 0; t < TGRP; t += 4) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < 4; ++i) copy_tile(cb_v, t + i, i);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < 4; ++i) pack_tile(i, cb_ov);
                tile_regs_release();
            }
            cb_pop_front(cb_v, TGRP);
            cb_push_back(cb_ov, TGRP);
        }
        cb_pop_front(cb_cos, HD_T);
        cb_pop_front(cb_sin, HD_T);
    }
    cb_pop_front(cb_wq, HD_T);
    cb_pop_front(cb_wk, HD_T);
    cb_pop_front(cb_tmat, 1);
    cb_pop_front(cb_sc, 1);
    cb_pop_front(cb_eps, 1);
}
"""

_QKV_NRS_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_oq = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ok = get_compile_time_arg_val(1);
    constexpr uint32_t cb_ov = get_compile_time_arg_val(2);
    constexpr uint32_t St = get_compile_time_arg_val(3);
    constexpr uint32_t NH = get_compile_time_arg_val(4);
    constexpr uint32_t HD_T = get_compile_time_arg_val(5);
    constexpr uint32_t HGRP = get_compile_time_arg_val(6);
    constexpr uint32_t TGRP = HGRP * HD_T;
    constexpr auto oq_args = TensorAccessorArgs<7>();
    constexpr auto ok_args = TensorAccessorArgs<oq_args.next_compile_time_args_offset()>();
    constexpr auto ov_args = TensorAccessorArgs<ok_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t n_rows = get_arg_val<uint32_t>(1);
    if (n_rows == 0) return;
    const uint32_t r_end = r_start + n_rows;

    const uint32_t tb_oq = get_tile_size(cb_oq);
    const uint32_t tb_ok = get_tile_size(cb_ok);
    const uint32_t tb_ov = get_tile_size(cb_ov);

    const auto oq_acc = TensorAccessor(oq_args, get_common_arg_val<uint32_t>(0), tb_oq);
    const auto ok_acc = TensorAccessor(ok_args, get_common_arg_val<uint32_t>(1), tb_ok);
    const auto ov_acc = TensorAccessor(ov_args, get_common_arg_val<uint32_t>(2), tb_ov);

    const uint32_t head_stride = St * HD_T;
    for (uint32_t r = r_start; r < r_end; ++r) {
        for (uint32_t hg = 0; hg < NH; hg += HGRP) {
            cb_wait_front(cb_oq, TGRP);
            uint32_t lq = get_read_ptr(cb_oq);
            for (uint32_t h = 0; h < HGRP; ++h) {
                uint32_t dst_base = (hg + h) * head_stride + r * HD_T;
                for (uint32_t c = 0; c < HD_T; ++c) {
                    noc_async_write_tile(dst_base + c, oq_acc, lq);
                    lq += tb_oq;
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_oq, TGRP);

            cb_wait_front(cb_ok, TGRP);
            uint32_t lk = get_read_ptr(cb_ok);
            for (uint32_t h = 0; h < HGRP; ++h) {
                uint32_t dst_base = (hg + h) * head_stride + r * HD_T;
                for (uint32_t c = 0; c < HD_T; ++c) {
                    noc_async_write_tile(dst_base + c, ok_acc, lk);
                    lk += tb_ok;
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_ok, TGRP);

            cb_wait_front(cb_ov, TGRP);
            uint32_t lv = get_read_ptr(cb_ov);
            for (uint32_t h = 0; h < HGRP; ++h) {
                uint32_t dst_base = (hg + h) * head_stride + r * HD_T;
                for (uint32_t c = 0; c < HD_T; ++c) {
                    noc_async_write_tile(dst_base + c, ov_acc, lv);
                    lv += tb_ov;
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_ov, TGRP);
        }
    }
    noc_async_write_barrier();
}
"""


_QKV_NRS_HS_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_q = get_compile_time_arg_val(0);
    constexpr uint32_t cb_k = get_compile_time_arg_val(1);
    constexpr uint32_t cb_v = get_compile_time_arg_val(2);
    constexpr uint32_t cb_wq = get_compile_time_arg_val(3);
    constexpr uint32_t cb_wk = get_compile_time_arg_val(4);
    constexpr uint32_t cb_cos = get_compile_time_arg_val(5);
    constexpr uint32_t cb_sin = get_compile_time_arg_val(6);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(7);
    constexpr uint32_t cb_eps = get_compile_time_arg_val(8);
    constexpr uint32_t NH = get_compile_time_arg_val(9);
    constexpr uint32_t HD_T = get_compile_time_arg_val(10);
    constexpr uint32_t HGRP = get_compile_time_arg_val(11);
    constexpr uint32_t W_T = NH * HD_T;
    constexpr uint32_t TGRP = HGRP * HD_T;
    constexpr auto q_args = TensorAccessorArgs<12>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto wq_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto wk_args = TensorAccessorArgs<wq_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<wk_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto sc_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
    constexpr auto eps_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t n_rows = get_arg_val<uint32_t>(1);
    if (n_rows == 0) return;
    const uint32_t r_end = r_start + n_rows;

    const uint32_t tb_in = get_tile_size(cb_q);
    const uint32_t tb_w = get_tile_size(cb_wq);
    const uint32_t tb_fp32 = get_tile_size(cb_cos);

    const auto q_acc = TensorAccessor(q_args, get_common_arg_val<uint32_t>(0), tb_in);
    const auto k_acc = TensorAccessor(k_args, get_common_arg_val<uint32_t>(1), tb_in);
    const auto v_acc = TensorAccessor(v_args, get_common_arg_val<uint32_t>(2), tb_in);
    const auto wq_acc = TensorAccessor(wq_args, get_common_arg_val<uint32_t>(3), tb_w);
    const auto wk_acc = TensorAccessor(wk_args, get_common_arg_val<uint32_t>(4), tb_w);
    const auto cos_acc = TensorAccessor(cos_args, get_common_arg_val<uint32_t>(5), tb_fp32);
    const auto sin_acc = TensorAccessor(sin_args, get_common_arg_val<uint32_t>(6), tb_fp32);
    const auto sc_acc = TensorAccessor(sc_args, get_common_arg_val<uint32_t>(7), tb_fp32);
    const auto eps_acc = TensorAccessor(eps_args, get_common_arg_val<uint32_t>(8), tb_fp32);

    cb_reserve_back(cb_wq, HD_T);
    cb_reserve_back(cb_wk, HD_T);
    cb_reserve_back(cb_sc, 1);
    cb_reserve_back(cb_eps, 1);
    uint32_t lwq = get_write_ptr(cb_wq), lwk = get_write_ptr(cb_wk);
    for (uint32_t c = 0; c < HD_T; ++c) {
        noc_async_read_page(c, wq_acc, lwq);
        noc_async_read_page(c, wk_acc, lwk);
        lwq += tb_w;
        lwk += tb_w;
    }
    noc_async_read_page(0, sc_acc, get_write_ptr(cb_sc));
    noc_async_read_page(0, eps_acc, get_write_ptr(cb_eps));
    noc_async_read_barrier();
    cb_push_back(cb_wq, HD_T);
    cb_push_back(cb_wk, HD_T);
    cb_push_back(cb_sc, 1);
    cb_push_back(cb_eps, 1);

    for (uint32_t r = r_start; r < r_end; ++r) {
        const uint32_t row_base = r * W_T;
        const uint32_t cs_base = r * HD_T;

        cb_reserve_back(cb_cos, HD_T);
        cb_reserve_back(cb_sin, HD_T);
        uint32_t lcos = get_write_ptr(cb_cos), lsin = get_write_ptr(cb_sin);
        for (uint32_t c = 0; c < HD_T; ++c) {
            noc_async_read_page(cs_base + c, cos_acc, lcos);
            noc_async_read_page(cs_base + c, sin_acc, lsin);
            lcos += tb_fp32;
            lsin += tb_fp32;
        }
        noc_async_read_barrier();
        cb_push_back(cb_cos, HD_T);
        cb_push_back(cb_sin, HD_T);

        for (uint32_t hg = 0; hg < NH; hg += HGRP) {
            const uint32_t gb = row_base + hg * HD_T;
            cb_reserve_back(cb_q, TGRP);
            uint32_t lq = get_write_ptr(cb_q);
            for (uint32_t i = 0; i < TGRP; ++i) {
                noc_async_read_page(gb + i, q_acc, lq);
                lq += tb_in;
            }
            noc_async_read_barrier();
            cb_push_back(cb_q, TGRP);

            cb_reserve_back(cb_k, TGRP);
            uint32_t lk = get_write_ptr(cb_k);
            for (uint32_t i = 0; i < TGRP; ++i) {
                noc_async_read_page(gb + i, k_acc, lk);
                lk += tb_in;
            }
            noc_async_read_barrier();
            cb_push_back(cb_k, TGRP);

            cb_reserve_back(cb_v, TGRP);
            uint32_t lv = get_write_ptr(cb_v);
            for (uint32_t i = 0; i < TGRP; ++i) {
                noc_async_read_page(gb + i, v_acc, lv);
                lv += tb_in;
            }
            noc_async_read_barrier();
            cb_push_back(cb_v, TGRP);
        }
    }
}
"""

_QKV_NRS_HS_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/tile_move_copy.h"

template <uint32_t HGRP, uint32_t HD_T>
FORCE_INLINE void process_head_group_hs(
    uint32_t cb_in, uint32_t cb_w, uint32_t cb_cos, uint32_t cb_sin,
    uint32_t cb_sc, uint32_t cb_eps,
    uint32_t cb_sq, uint32_t cb_rstd, uint32_t cb_xn, uint32_t cb_xrot, uint32_t cb_tmp, uint32_t cb_out) {
    constexpr uint32_t TGRP = HGRP * HD_T;
    constexpr uint32_t HALF_T = HD_T >> 1;
    cb_wait_front(cb_in, TGRP);

    // 1. Fused x^2 -> sum across HD_T tiles in L1 via packer L1-acc -> cb_rstd[0..HGRP-1] (size=HGRP)
    reconfig_data_format(cb_in, cb_in);
    pack_reconfig_data_format(cb_rstd);
    mul_init(cb_in, cb_in);
    cb_reserve_back(cb_rstd, HGRP);
    for (uint32_t h = 0; h < HGRP; ++h) {
        uint32_t hb = h * HD_T;
        tile_regs_acquire();
        for (uint32_t c = 0; c < HD_T; ++c) mul_tiles(cb_in, cb_in, hb + c, hb + c, c);
        tile_regs_commit();
        tile_regs_wait();
        PACK((llk_pack_reconfig_l1_acc(0)));
        pack_tile<true>(0, cb_rstd, h);
        PACK((llk_pack_reconfig_l1_acc(1)));
        for (uint32_t c = 1; c < HD_T; ++c) pack_tile<true>(c, cb_rstd, h);
        PACK((llk_pack_reconfig_l1_acc(0)));
        tile_regs_release();
    }
    cb_push_back(cb_rstd, HGRP);
    cb_wait_front(cb_rstd, HGRP);

    // 2. Reduce 1 summed tile per head -> cb_sq[0..HGRP-1] (size=HGRP)
    reconfig_data_format(cb_sc, cb_rstd);
    pack_reconfig_data_format(cb_sq);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_rstd, cb_sc, cb_sq);
    cb_reserve_back(cb_sq, HGRP);
    for (uint32_t h = 0; h < HGRP; h += 4) {
        uint32_t n = (HGRP - h < 4) ? (HGRP - h) : 4;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i)
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_rstd, cb_sc, h + i, 0, i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) pack_tile(i, cb_sq);
        tile_regs_release();
    }
    reduce_uninit();
    cb_pop_front(cb_rstd, HGRP);
    cb_push_back(cb_sq, HGRP);
    cb_wait_front(cb_sq, HGRP);

    // 3. +eps + rsqrt -> cb_rstd[0..HGRP-1] (size=HGRP)
    reconfig_data_format(cb_sq, cb_eps);
    pack_reconfig_data_format(cb_rstd);
    add_init(cb_sq, cb_eps);
    cb_reserve_back(cb_rstd, HGRP);
    for (uint32_t h = 0; h < HGRP; h += 4) {
        uint32_t n = (HGRP - h < 4) ? (HGRP - h) : 4;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) add_tiles(cb_sq, cb_eps, h + i, 0, i);
        rsqrt_tile_init();
        for (uint32_t i = 0; i < n; ++i) rsqrt_tile(i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) pack_tile(i, cb_rstd);
        tile_regs_release();
    }
    cb_pop_front(cb_sq, HGRP);
    cb_push_back(cb_rstd, HGRP);
    cb_wait_front(cb_rstd, HGRP);

    // 4. x * rstd (col-bcast) -> cb_xn[0..TGRP-1]
    reconfig_data_format(cb_in, cb_rstd);
    pack_reconfig_data_format(cb_xn);
    mul_bcast_cols_init(cb_in, cb_rstd);
    cb_reserve_back(cb_xn, TGRP);
    for (uint32_t h = 0; h < HGRP; ++h) {
        uint32_t hb = h * HD_T;
        tile_regs_acquire();
        for (uint32_t c = 0; c < HD_T; ++c) mul_tiles_bcast_cols(cb_in, cb_rstd, hb + c, h, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < HD_T; ++c) pack_tile(c, cb_xn);
        tile_regs_release();
    }
    cb_pop_front(cb_in, TGRP);
    cb_pop_front(cb_rstd, HGRP);
    cb_push_back(cb_xn, TGRP);
    cb_wait_front(cb_xn, TGRP);

    // 5. x_rms * w -> cb_xrot[0..TGRP-1]
    reconfig_data_format(cb_xn, cb_w);
    pack_reconfig_data_format(cb_xrot);
    mul_init(cb_xn, cb_w);
    cb_reserve_back(cb_xrot, TGRP);
    for (uint32_t h = 0; h < HGRP; ++h) {
        uint32_t hb = h * HD_T;
        tile_regs_acquire();
        for (uint32_t c = 0; c < HD_T; ++c) mul_tiles(cb_xn, cb_w, hb + c, c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < HD_T; ++c) pack_tile(c, cb_xrot);
        tile_regs_release();
    }
    cb_pop_front(cb_xn, TGRP);
    cb_push_back(cb_xrot, TGRP);
    cb_wait_front(cb_xrot, TGRP);

    // 6. Zero-JRot Half-Split RoPE: normed[c]*cos[c] -> cb_tmp, normed[c^HALF_T]*sin_signed[c] -> cb_xn
    reconfig_data_format(cb_xrot, cb_cos);
    pack_reconfig_data_format(cb_tmp);
    mul_init(cb_xrot, cb_cos);
    cb_reserve_back(cb_tmp, TGRP);
    for (uint32_t h = 0; h < HGRP; ++h) {
        uint32_t hb = h * HD_T;
        tile_regs_acquire();
        for (uint32_t c = 0; c < HD_T; ++c) mul_tiles(cb_xrot, cb_cos, hb + c, c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < HD_T; ++c) pack_tile(c, cb_tmp);
        tile_regs_release();
    }
    cb_push_back(cb_tmp, TGRP);
    cb_wait_front(cb_tmp, TGRP);

    reconfig_data_format(cb_xrot, cb_sin);
    pack_reconfig_data_format(cb_xn);
    mul_init(cb_xrot, cb_sin);
    cb_reserve_back(cb_xn, TGRP);
    for (uint32_t h = 0; h < HGRP; ++h) {
        uint32_t hb = h * HD_T;
        tile_regs_acquire();
        for (uint32_t c = 0; c < HD_T; ++c) mul_tiles(cb_xrot, cb_sin, hb + (c ^ HALF_T), c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < HD_T; ++c) pack_tile(c, cb_xn);
        tile_regs_release();
    }
    cb_pop_front(cb_xrot, TGRP);
    cb_push_back(cb_xn, TGRP);
    cb_wait_front(cb_xn, TGRP);

    // 7. cb_tmp + cb_xn -> cb_out
    reconfig_data_format(cb_tmp, cb_xn);
    pack_reconfig_data_format(cb_out);
    add_init(cb_tmp, cb_xn);
    cb_reserve_back(cb_out, TGRP);
    for (uint32_t t = 0; t < TGRP; t += 4) {
        uint32_t n = (TGRP - t < 4) ? (TGRP - t) : 4;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) add_tiles(cb_tmp, cb_xn, t + i, t + i, i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) pack_tile(i, cb_out);
        tile_regs_release();
    }
    cb_pop_front(cb_tmp, TGRP);
    cb_pop_front(cb_xn, TGRP);
    cb_push_back(cb_out, TGRP);
}

void kernel_main() {
    constexpr uint32_t cb_q = get_compile_time_arg_val(0);
    constexpr uint32_t cb_k = get_compile_time_arg_val(1);
    constexpr uint32_t cb_v = get_compile_time_arg_val(2);
    constexpr uint32_t cb_wq = get_compile_time_arg_val(3);
    constexpr uint32_t cb_wk = get_compile_time_arg_val(4);
    constexpr uint32_t cb_cos = get_compile_time_arg_val(5);
    constexpr uint32_t cb_sin = get_compile_time_arg_val(6);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(7);
    constexpr uint32_t cb_eps = get_compile_time_arg_val(8);
    constexpr uint32_t cb_sq = get_compile_time_arg_val(9);
    constexpr uint32_t cb_rstd = get_compile_time_arg_val(10);
    constexpr uint32_t cb_xn = get_compile_time_arg_val(11);
    constexpr uint32_t cb_xrot = get_compile_time_arg_val(12);
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(13);
    constexpr uint32_t cb_oq = get_compile_time_arg_val(14);
    constexpr uint32_t cb_ok = get_compile_time_arg_val(15);
    constexpr uint32_t cb_ov = get_compile_time_arg_val(16);
    constexpr uint32_t NH = get_compile_time_arg_val(17);
    constexpr uint32_t HD_T = get_compile_time_arg_val(18);
    constexpr uint32_t HGRP = get_compile_time_arg_val(19);
    constexpr uint32_t TGRP = HGRP * HD_T;

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t n_rows = get_arg_val<uint32_t>(1);
    if (n_rows == 0) return;
    const uint32_t r_end = r_start + n_rows;

    compute_kernel_hw_startup(cb_q, cb_q, cb_rstd);

    cb_wait_front(cb_wq, HD_T);
    cb_wait_front(cb_wk, HD_T);
    cb_wait_front(cb_sc, 1);
    cb_wait_front(cb_eps, 1);

    for (uint32_t r = r_start; r < r_end; ++r) {
        cb_wait_front(cb_cos, HD_T);
        cb_wait_front(cb_sin, HD_T);
        for (uint32_t hg = 0; hg < NH; hg += HGRP) {
            process_head_group_hs<HGRP, HD_T>(cb_q, cb_wq, cb_cos, cb_sin, cb_sc, cb_eps, cb_sq, cb_rstd, cb_xn, cb_xrot, cb_tmp, cb_oq);
            process_head_group_hs<HGRP, HD_T>(cb_k, cb_wk, cb_cos, cb_sin, cb_sc, cb_eps, cb_sq, cb_rstd, cb_xn, cb_xrot, cb_tmp, cb_ok);
            cb_wait_front(cb_v, TGRP);
            reconfig_data_format(cb_v, cb_v);
            pack_reconfig_data_format(cb_ov);
            copy_init(cb_v);
            cb_reserve_back(cb_ov, TGRP);
            for (uint32_t t = 0; t < TGRP; t += 4) {
                uint32_t n = (TGRP - t < 4) ? (TGRP - t) : 4;
                tile_regs_acquire();
                for (uint32_t i = 0; i < n; ++i) copy_tile(cb_v, t + i, i);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < n; ++i) pack_tile(i, cb_ov);
                tile_regs_release();
            }
            cb_pop_front(cb_v, TGRP);
            cb_push_back(cb_ov, TGRP);
        }
        cb_pop_front(cb_cos, HD_T);
        cb_pop_front(cb_sin, HD_T);
    }
    cb_pop_front(cb_wq, HD_T);
    cb_pop_front(cb_wk, HD_T);
    cb_pop_front(cb_sc, 1);
    cb_pop_front(cb_eps, 1);
}
"""

_QKV_NRS_HS_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_oq = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ok = get_compile_time_arg_val(1);
    constexpr uint32_t cb_ov = get_compile_time_arg_val(2);
    constexpr uint32_t NH = get_compile_time_arg_val(3);
    constexpr uint32_t HD_T = get_compile_time_arg_val(4);
    constexpr uint32_t HGRP = get_compile_time_arg_val(5);
    constexpr uint32_t TGRP = HGRP * HD_T;
    constexpr auto oq_args = TensorAccessorArgs<6>();
    constexpr auto ok_args = TensorAccessorArgs<oq_args.next_compile_time_args_offset()>();
    constexpr auto ov_args = TensorAccessorArgs<ok_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t n_rows = get_arg_val<uint32_t>(1);
    if (n_rows == 0) return;
    const uint32_t r_end = r_start + n_rows;

    const uint32_t tb_oq = get_tile_size(cb_oq);
    const uint32_t tb_ok = get_tile_size(cb_ok);
    const uint32_t tb_ov = get_tile_size(cb_ov);

    const auto oq_acc = TensorAccessor(oq_args, get_common_arg_val<uint32_t>(0), tb_oq);
    const auto ok_acc = TensorAccessor(ok_args, get_common_arg_val<uint32_t>(1), tb_ok);
    const auto ov_acc = TensorAccessor(ov_args, get_common_arg_val<uint32_t>(2), tb_ov);
    const uint32_t St = get_common_arg_val<uint32_t>(3);

    const uint32_t head_stride = St * HD_T;
    for (uint32_t r = r_start; r < r_end; ++r) {
        for (uint32_t hg = 0; hg < NH; hg += HGRP) {
            cb_wait_front(cb_oq, TGRP);
            uint32_t lq = get_read_ptr(cb_oq);
            for (uint32_t h = 0; h < HGRP; ++h) {
                uint32_t dst_base = (hg + h) * head_stride + r * HD_T;
                for (uint32_t c = 0; c < HD_T; ++c) {
                    noc_async_write_page(dst_base + c, oq_acc, lq);
                    lq += tb_oq;
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_oq, TGRP);

            cb_wait_front(cb_ok, TGRP);
            uint32_t lk = get_read_ptr(cb_ok);
            for (uint32_t h = 0; h < HGRP; ++h) {
                uint32_t dst_base = (hg + h) * head_stride + r * HD_T;
                for (uint32_t c = 0; c < HD_T; ++c) {
                    noc_async_write_page(dst_base + c, ok_acc, lk);
                    lk += tb_ok;
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_ok, TGRP);

            cb_wait_front(cb_ov, TGRP);
            uint32_t lv = get_read_ptr(cb_ov);
            for (uint32_t h = 0; h < HGRP; ++h) {
                uint32_t dst_base = (hg + h) * head_stride + r * HD_T;
                for (uint32_t c = 0; c < HD_T; ++c) {
                    noc_async_write_page(dst_base + c, ov_acc, lv);
                    lv += tb_ov;
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_ov, TGRP);
        }
    }
    noc_async_write_barrier();
}
"""



_QWEN_GQA_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_q = get_compile_time_arg_val(0);
    constexpr uint32_t cb_k = get_compile_time_arg_val(1);
    constexpr uint32_t cb_v = get_compile_time_arg_val(2);
    constexpr uint32_t cb_wq = get_compile_time_arg_val(3);
    constexpr uint32_t cb_wk = get_compile_time_arg_val(4);
    constexpr uint32_t cb_cos = get_compile_time_arg_val(5);
    constexpr uint32_t cb_sin = get_compile_time_arg_val(6);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(7);
    constexpr uint32_t cb_eps = get_compile_time_arg_val(8);
    constexpr uint32_t NH_Q = get_compile_time_arg_val(9);
    constexpr uint32_t NH_KV = get_compile_time_arg_val(10);
    constexpr uint32_t HD_T = get_compile_time_arg_val(11);
    constexpr uint32_t Q_T = NH_Q * HD_T;
    constexpr uint32_t KV_T = NH_KV * HD_T;
    constexpr uint32_t W_T = Q_T + 2 * KV_T;
    constexpr uint32_t TOT_H = NH_Q + 2 * NH_KV;
    constexpr auto qkv_args = TensorAccessorArgs<12>();
    constexpr auto wq_args = TensorAccessorArgs<qkv_args.next_compile_time_args_offset()>();
    constexpr auto wk_args = TensorAccessorArgs<wq_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<wk_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto sc_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
    constexpr auto eps_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();

    const uint32_t u_start = get_arg_val<uint32_t>(0);
    const uint32_t n_units = get_arg_val<uint32_t>(1);
    if (n_units == 0) return;

    const uint32_t tb_bf16 = get_tile_size(cb_q);
    const uint32_t tb_fp32 = get_tile_size(cb_cos);

    const auto qkv_acc = TensorAccessor(qkv_args, get_common_arg_val<uint32_t>(0), tb_bf16);
    const auto wq_acc = TensorAccessor(wq_args, get_common_arg_val<uint32_t>(1), tb_bf16);
    const auto wk_acc = TensorAccessor(wk_args, get_common_arg_val<uint32_t>(2), tb_bf16);
    const auto cos_acc = TensorAccessor(cos_args, get_common_arg_val<uint32_t>(3), tb_fp32);
    const auto sin_acc = TensorAccessor(sin_args, get_common_arg_val<uint32_t>(4), tb_fp32);
    const auto sc_acc = TensorAccessor(sc_args, get_common_arg_val<uint32_t>(5), tb_fp32);
    const auto eps_acc = TensorAccessor(eps_args, get_common_arg_val<uint32_t>(6), tb_fp32);

    cb_reserve_back(cb_wq, HD_T);
    cb_reserve_back(cb_wk, HD_T);
    cb_reserve_back(cb_sc, 1);
    cb_reserve_back(cb_eps, 1);
    uint32_t lwq = get_write_ptr(cb_wq), lwk = get_write_ptr(cb_wk);
    for (uint32_t c = 0; c < HD_T; ++c) {
        noc_async_read_page(c, wq_acc, lwq);
        noc_async_read_page(c, wk_acc, lwk);
        lwq += tb_bf16;
        lwk += tb_bf16;
    }
    noc_async_read_page(0, sc_acc, get_write_ptr(cb_sc));
    noc_async_read_page(0, eps_acc, get_write_ptr(cb_eps));
    noc_async_read_barrier();
    cb_push_back(cb_wq, HD_T);
    cb_push_back(cb_wk, HD_T);
    cb_push_back(cb_sc, 1);
    cb_push_back(cb_eps, 1);

    uint32_t loaded_r = 0xFFFFFFFFu;
    for (uint32_t u = u_start; u < u_start + n_units; ++u) {
        const uint32_t r = u / TOT_H;
        const uint32_t h = u % TOT_H;
        const uint32_t row_base = r * W_T;
        if (h < NH_Q + NH_KV && r != loaded_r) {
            const uint32_t cs_base = r * HD_T;
            cb_reserve_back(cb_cos, HD_T);
            cb_reserve_back(cb_sin, HD_T);
            uint32_t lcos = get_write_ptr(cb_cos), lsin = get_write_ptr(cb_sin);
            for (uint32_t c = 0; c < HD_T; ++c) {
                noc_async_read_page(cs_base + c, cos_acc, lcos);
                noc_async_read_page(cs_base + c, sin_acc, lsin);
                lcos += tb_fp32;
                lsin += tb_fp32;
            }
            noc_async_read_barrier();
            cb_push_back(cb_cos, HD_T);
            cb_push_back(cb_sin, HD_T);
            loaded_r = r;
        }
        if (h < NH_Q) {
            const uint32_t gb = row_base + h * HD_T;
            cb_reserve_back(cb_q, HD_T);
            uint32_t lq = get_write_ptr(cb_q);
            for (uint32_t c = 0; c < HD_T; ++c) {
                noc_async_read_page(gb + c, qkv_acc, lq);
                lq += tb_bf16;
            }
            noc_async_read_barrier();
            cb_push_back(cb_q, HD_T);
        } else if (h < NH_Q + NH_KV) {
            const uint32_t gb = row_base + Q_T + (h - NH_Q) * HD_T;
            cb_reserve_back(cb_k, HD_T);
            uint32_t lk = get_write_ptr(cb_k);
            for (uint32_t c = 0; c < HD_T; ++c) {
                noc_async_read_page(gb + c, qkv_acc, lk);
                lk += tb_bf16;
            }
            noc_async_read_barrier();
            cb_push_back(cb_k, HD_T);
        } else {
            const uint32_t gb = row_base + Q_T + KV_T + (h - NH_Q - NH_KV) * HD_T;
            cb_reserve_back(cb_v, HD_T);
            uint32_t lv = get_write_ptr(cb_v);
            for (uint32_t c = 0; c < HD_T; ++c) {
                noc_async_read_page(gb + c, qkv_acc, lv);
                lv += tb_bf16;
            }
            noc_async_read_barrier();
            cb_push_back(cb_v, HD_T);
        }
    }
}
"""

_QWEN_GQA_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/negative.h"
#include "api/compute/tile_move_copy.h"

FORCE_INLINE void process_gqa_head_4t(
    uint32_t cb_in, uint32_t cb_w, uint32_t cb_cos, uint32_t cb_sin,
    uint32_t cb_sc, uint32_t cb_eps,
    uint32_t cb_sq, uint32_t cb_rstd, uint32_t cb_xn, uint32_t cb_xnorm,
    uint32_t cb_tmp, uint32_t cb_rots, uint32_t cb_out) {
    cb_wait_front(cb_in, 4);

    // 1. x^2 -> cb_tmp[0..3]
    reconfig_data_format(cb_in, cb_in);
    pack_reconfig_data_format(cb_tmp);
    mul_init(cb_in, cb_in);
    cb_reserve_back(cb_tmp, 4);
    tile_regs_acquire();
    for (uint32_t i = 0; i < 4; ++i) mul_tiles(cb_in, cb_in, i, i, i);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < 4; ++i) pack_tile(i, cb_tmp);
    tile_regs_release();
    cb_push_back(cb_tmp, 4);
    cb_wait_front(cb_tmp, 4);

    // 2. Reduce 4 tiles -> cb_sq[0]
    reconfig_data_format(cb_sc, cb_tmp);
    pack_reconfig_data_format(cb_sq);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_tmp, cb_sc, cb_sq);
    cb_reserve_back(cb_sq, 1);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4; ++c)
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_tmp, cb_sc, c, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_sq);
    tile_regs_release();
    reduce_uninit();
    cb_pop_front(cb_tmp, 4);
    cb_push_back(cb_sq, 1);
    cb_wait_front(cb_sq, 1);

    // 3. +eps + exact FP32 rsqrt -> cb_rstd[0]
    reconfig_data_format(cb_sq, cb_eps);
    pack_reconfig_data_format(cb_rstd);
    add_init(cb_sq, cb_eps);
    cb_reserve_back(cb_rstd, 1);
    tile_regs_acquire();
    add_tiles(cb_sq, cb_eps, 0, 0, 0);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_rstd);
    tile_regs_release();
    cb_pop_front(cb_sq, 1);
    cb_push_back(cb_rstd, 1);
    cb_wait_front(cb_rstd, 1);

    // 4. x * rstd -> cb_xn[0..3]
    reconfig_data_format(cb_in, cb_rstd);
    pack_reconfig_data_format(cb_xn);
    mul_bcast_cols_init(cb_in, cb_rstd);
    cb_reserve_back(cb_xn, 4);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4; ++c) mul_tiles_bcast_cols(cb_in, cb_rstd, c, 0, c);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t c = 0; c < 4; ++c) pack_tile(c, cb_xn);
    tile_regs_release();
    cb_pop_front(cb_in, 4);
    cb_pop_front(cb_rstd, 1);
    cb_push_back(cb_xn, 4);
    cb_wait_front(cb_xn, 4);

    // 5. x_rms * w -> cb_xnorm[0..3]
    reconfig_data_format(cb_xn, cb_w);
    pack_reconfig_data_format(cb_xnorm);
    mul_init(cb_xn, cb_w);
    cb_reserve_back(cb_xnorm, 4);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4; ++c) mul_tiles(cb_xn, cb_w, c, c, c);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t c = 0; c < 4; ++c) pack_tile(c, cb_xnorm);
    tile_regs_release();
    cb_pop_front(cb_xn, 4);
    cb_push_back(cb_xnorm, 4);
    cb_wait_front(cb_xnorm, 4);

    // 6. x_norm * cos -> cb_tmp[0..3]
    reconfig_data_format(cb_xnorm, cb_cos);
    pack_reconfig_data_format(cb_tmp);
    mul_init(cb_xnorm, cb_cos);
    cb_reserve_back(cb_tmp, 4);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4; ++c) mul_tiles(cb_xnorm, cb_cos, c, c, c);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t c = 0; c < 4; ++c) pack_tile(c, cb_tmp);
    tile_regs_release();
    cb_push_back(cb_tmp, 4);
    cb_wait_front(cb_tmp, 4);

    // 7. zero-jrot exact half-rotated sin term: [-x2*s0, -x3*s1, +x0*s2, +x1*s3] -> cb_rots[0..3]
    reconfig_data_format(cb_xnorm, cb_sin);
    pack_reconfig_data_format(cb_rots);
    mul_init(cb_xnorm, cb_sin);
    cb_reserve_back(cb_rots, 4);
    tile_regs_acquire();
    mul_tiles(cb_xnorm, cb_sin, 2, 0, 0);
    mul_tiles(cb_xnorm, cb_sin, 3, 1, 1);
    mul_tiles(cb_xnorm, cb_sin, 0, 2, 2);
    mul_tiles(cb_xnorm, cb_sin, 1, 3, 3);
    negative_tile_init();
    negative_tile(0);
    negative_tile(1);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t c = 0; c < 4; ++c) pack_tile(c, cb_rots);
    tile_regs_release();
    cb_pop_front(cb_xnorm, 4);
    cb_push_back(cb_rots, 4);
    cb_wait_front(cb_rots, 4);

    // 8. cb_tmp + cb_rots -> cb_out[0..3]
    reconfig_data_format(cb_tmp, cb_rots);
    pack_reconfig_data_format(cb_out);
    add_init(cb_tmp, cb_rots);
    cb_reserve_back(cb_out, 4);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4; ++c) add_tiles(cb_tmp, cb_rots, c, c, c);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t c = 0; c < 4; ++c) pack_tile(c, cb_out);
    tile_regs_release();
    cb_pop_front(cb_tmp, 4);
    cb_pop_front(cb_rots, 4);
    cb_push_back(cb_out, 4);
}

void kernel_main() {
    constexpr uint32_t cb_q = get_compile_time_arg_val(0);
    constexpr uint32_t cb_k = get_compile_time_arg_val(1);
    constexpr uint32_t cb_v = get_compile_time_arg_val(2);
    constexpr uint32_t cb_wq = get_compile_time_arg_val(3);
    constexpr uint32_t cb_wk = get_compile_time_arg_val(4);
    constexpr uint32_t cb_cos = get_compile_time_arg_val(5);
    constexpr uint32_t cb_sin = get_compile_time_arg_val(6);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(7);
    constexpr uint32_t cb_eps = get_compile_time_arg_val(8);
    constexpr uint32_t cb_sq = get_compile_time_arg_val(9);
    constexpr uint32_t cb_rstd = get_compile_time_arg_val(10);
    constexpr uint32_t cb_xn = get_compile_time_arg_val(11);
    constexpr uint32_t cb_xnorm = get_compile_time_arg_val(12);
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(13);
    constexpr uint32_t cb_rots = get_compile_time_arg_val(14);
    constexpr uint32_t cb_oq = get_compile_time_arg_val(15);
    constexpr uint32_t cb_ok = get_compile_time_arg_val(16);
    constexpr uint32_t cb_ov = get_compile_time_arg_val(17);
    constexpr uint32_t NH_Q = get_compile_time_arg_val(18);
    constexpr uint32_t NH_KV = get_compile_time_arg_val(19);
    constexpr uint32_t TOT_H = NH_Q + 2 * NH_KV;

    const uint32_t u_start = get_arg_val<uint32_t>(0);
    const uint32_t n_units = get_arg_val<uint32_t>(1);
    if (n_units == 0) return;

    compute_kernel_hw_startup(cb_q, cb_q, cb_tmp);

    cb_wait_front(cb_wq, 4);
    cb_wait_front(cb_wk, 4);
    cb_wait_front(cb_sc, 1);
    cb_wait_front(cb_eps, 1);

    uint32_t loaded_r = 0xFFFFFFFFu;
    for (uint32_t u = u_start; u < u_start + n_units; ++u) {
        const uint32_t r = u / TOT_H;
        const uint32_t h = u % TOT_H;
        if (h < NH_Q + NH_KV && r != loaded_r) {
            if (loaded_r != 0xFFFFFFFFu) {
                cb_pop_front(cb_cos, 4);
                cb_pop_front(cb_sin, 4);
            }
            cb_wait_front(cb_cos, 4);
            cb_wait_front(cb_sin, 4);
            loaded_r = r;
        }
        if (h < NH_Q) {
            process_gqa_head_4t(cb_q, cb_wq, cb_cos, cb_sin, cb_sc, cb_eps, cb_sq, cb_rstd, cb_xn, cb_xnorm, cb_tmp, cb_rots, cb_oq);
        } else if (h < NH_Q + NH_KV) {
            process_gqa_head_4t(cb_k, cb_wk, cb_cos, cb_sin, cb_sc, cb_eps, cb_sq, cb_rstd, cb_xn, cb_xnorm, cb_tmp, cb_rots, cb_ok);
        } else {
            cb_wait_front(cb_v, 4);
            reconfig_data_format(cb_v, cb_v);
            pack_reconfig_data_format(cb_ov);
            copy_init(cb_v);
            cb_reserve_back(cb_ov, 4);
            tile_regs_acquire();
            for (uint32_t c = 0; c < 4; ++c) copy_tile(cb_v, c, c);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t c = 0; c < 4; ++c) pack_tile(c, cb_ov);
            tile_regs_release();
            cb_pop_front(cb_v, 4);
            cb_push_back(cb_ov, 4);
        }
    }
    if (loaded_r != 0xFFFFFFFFu) {
        cb_pop_front(cb_cos, 4);
        cb_pop_front(cb_sin, 4);
    }
    cb_pop_front(cb_wq, 4);
    cb_pop_front(cb_wk, 4);
    cb_pop_front(cb_sc, 1);
    cb_pop_front(cb_eps, 1);
}
"""

_QWEN_GQA_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_oq = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ok = get_compile_time_arg_val(1);
    constexpr uint32_t cb_ov = get_compile_time_arg_val(2);
    constexpr uint32_t NH_Q = get_compile_time_arg_val(3);
    constexpr uint32_t NH_KV = get_compile_time_arg_val(4);
    constexpr uint32_t HD_T = get_compile_time_arg_val(5);
    constexpr uint32_t TOT_H = NH_Q + 2 * NH_KV;
    constexpr auto oq_args = TensorAccessorArgs<6>();
    constexpr auto ok_args = TensorAccessorArgs<oq_args.next_compile_time_args_offset()>();
    constexpr auto ov_args = TensorAccessorArgs<ok_args.next_compile_time_args_offset()>();

    const uint32_t u_start = get_arg_val<uint32_t>(0);
    const uint32_t n_units = get_arg_val<uint32_t>(1);
    if (n_units == 0) return;

    const uint32_t tb_oq = get_tile_size(cb_oq);
    const uint32_t tb_ok = get_tile_size(cb_ok);
    const uint32_t tb_ov = get_tile_size(cb_ov);

    const auto oq_acc = TensorAccessor(oq_args, get_common_arg_val<uint32_t>(0), tb_oq);
    const auto ok_acc = TensorAccessor(ok_args, get_common_arg_val<uint32_t>(1), tb_ok);
    const auto ov_acc = TensorAccessor(ov_args, get_common_arg_val<uint32_t>(2), tb_ov);
    const uint32_t St = get_common_arg_val<uint32_t>(3);

    const uint32_t head_stride = St * HD_T;
    for (uint32_t u = u_start; u < u_start + n_units; ++u) {
        const uint32_t r = u / TOT_H;
        const uint32_t h = u % TOT_H;
        if (h < NH_Q) {
            cb_wait_front(cb_oq, HD_T);
            uint32_t lq = get_read_ptr(cb_oq);
            uint32_t dst_base = h * head_stride + r * HD_T;
            for (uint32_t c = 0; c < HD_T; ++c) {
                noc_async_write_page(dst_base + c, oq_acc, lq);
                lq += tb_oq;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_oq, HD_T);
        } else if (h < NH_Q + NH_KV) {
            cb_wait_front(cb_ok, HD_T);
            uint32_t lk = get_read_ptr(cb_ok);
            uint32_t dst_base = (h - NH_Q) * head_stride + r * HD_T;
            for (uint32_t c = 0; c < HD_T; ++c) {
                noc_async_write_page(dst_base + c, ok_acc, lk);
                lk += tb_ok;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_ok, HD_T);
        } else {
            cb_wait_front(cb_ov, HD_T);
            uint32_t lv = get_read_ptr(cb_ov);
            uint32_t dst_base = (h - NH_Q - NH_KV) * head_stride + r * HD_T;
            for (uint32_t c = 0; c < HD_T; ++c) {
                noc_async_write_page(dst_base + c, ov_acc, lv);
                lv += tb_ov;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_ov, HD_T);
        }
    }
    noc_async_write_barrier();
}
"""

_GELU_TANH_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t CHUNK = get_compile_time_arg_val(1);
    constexpr auto in_args = TensorAccessorArgs<2>();

    const uint32_t start_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) return;

    const uint32_t tb = get_tile_size(cb_in);
    const auto in_acc = TensorAccessor(in_args, get_common_arg_val<uint32_t>(0), tb);

    uint32_t done = 0;
    uint32_t idx = start_tile;
    while (done < num_tiles) {
        uint32_t n = (num_tiles - done < CHUNK) ? (num_tiles - done) : CHUNK;
        cb_reserve_back(cb_in, n);
        uint32_t l1 = get_write_ptr(cb_in);
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_read_tile(idx++, in_acc, l1);
            l1 += tb;
        }
        noc_async_read_barrier();
        cb_push_back(cb_in, n);
        done += n;
    }
}
"""

_GELU_TANH_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/gelu.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    constexpr uint32_t CHUNK = get_compile_time_arg_val(2);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) return;

    compute_kernel_hw_startup(cb_in, cb_out);
    copy_tile_to_dst_init_short(cb_in);
    gelu_tanh_tile_init<false>();

    uint32_t done = 0;
    while (done < num_tiles) {
        uint32_t n = (num_tiles - done < CHUNK) ? (num_tiles - done) : CHUNK;
        cb_wait_front(cb_in, n);
        cb_reserve_back(cb_out, n);
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            copy_tile(cb_in, i, i);
            gelu_tanh_tile<true, false>(i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile(i, cb_out);
        }
        tile_regs_release();
        cb_pop_front(cb_in, n);
        cb_push_back(cb_out, n);
        done += n;
    }
}
"""

_GELU_TANH_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t CHUNK = get_compile_time_arg_val(1);
    constexpr auto out_args = TensorAccessorArgs<2>();

    const uint32_t start_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) return;

    const uint32_t tb = get_tile_size(cb_out);
    const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0), tb);

    uint32_t done = 0;
    uint32_t idx = start_tile;
    while (done < num_tiles) {
        uint32_t n = (num_tiles - done < CHUNK) ? (num_tiles - done) : CHUNK;
        cb_wait_front(cb_out, n);
        uint32_t l1 = get_read_ptr(cb_out);
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_write_tile(idx++, out_acc, l1);
            l1 += tb;
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, n);
        done += n;
    }
}
"""

_FUSED_ACMRMS_RM_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

template <typename ModAcc>
FORCE_INLINE void load_rm_slot_to_cb(
    uint32_t cb_dst, uint32_t cb_rm, uint32_t W_t, uint32_t seg, uint32_t eff_rows,
    uint32_t slot_base, const volatile tt_l1_ptr uint32_t* mix_base,
    const ModAcc& mod_acc, uint32_t rm_bytes) {
    cb_reserve_back(cb_dst, W_t);
    uint32_t* dst_base = reinterpret_cast<uint32_t*>(get_write_ptr(cb_dst));
    uint32_t rm_l1 = get_write_ptr(cb_rm);
    const uint32_t* rm_u32 = reinterpret_cast<const uint32_t*>(rm_l1);
    if (seg < eff_rows) {
        noc_async_read_page(slot_base + seg, mod_acc, rm_l1);
        noc_async_read_barrier();
        for (uint32_t c = 0; c < W_t; ++c) {
            const uint32_t* s = rm_u32 + c * 16;
            uint32_t* d = dst_base + c * 512;
            for (uint32_t k = 0; k < 8; ++k) d[k] = s[k];
            for (uint32_t k = 0; k < 8; ++k) d[128 + k] = s[8 + k];
        }
    } else {
        const uint32_t m = seg - eff_rows;
        const volatile tt_l1_ptr uint32_t* mrow = mix_base + m * 32;
        uint32_t cached_r = 0xFFFFFFFFu;
        for (uint32_t row = 0; row < 32; ++row) {
            const uint32_t rid = mrow[row];
            if (rid != cached_r) {
                noc_async_read_page(slot_base + rid, mod_acc, rm_l1);
                noc_async_read_barrier();
                cached_r = rid;
            }
            const uint32_t f_off = ((row >= 16) ? 256u : 0u) + (row & 15u) * 8u;
            for (uint32_t c = 0; c < W_t; ++c) {
                const uint32_t* s = rm_u32 + c * 16;
                uint32_t* d = dst_base + c * 512 + f_off;
                for (uint32_t k = 0; k < 8; ++k) d[k] = s[k];
                for (uint32_t k = 0; k < 8; ++k) d[128 + k] = s[8 + k];
            }
        }
    }
    cb_push_back(cb_dst, W_t);
}

void kernel_main() {
    constexpr uint32_t cb_g = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_b = get_compile_time_arg_val(2);
    constexpr uint32_t cb_x = get_compile_time_arg_val(3);
    constexpr uint32_t cb_p = get_compile_time_arg_val(4);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(5);
    constexpr uint32_t cb_eps = get_compile_time_arg_val(6);
    constexpr uint32_t cb_rm = get_compile_time_arg_val(7);
    constexpr uint32_t cb_mix = get_compile_time_arg_val(8);
    constexpr uint32_t W_t = get_compile_time_arg_val(9);
    constexpr uint32_t BATCH = get_compile_time_arg_val(10);
    constexpr uint32_t SKIP_ACM = get_compile_time_arg_val(11);
    constexpr uint32_t PIN_B = get_compile_time_arg_val(12);
    constexpr auto x_args = TensorAccessorArgs<13>();
    constexpr auto p_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto mod_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto mix_args = TensorAccessorArgs<mod_args.next_compile_time_args_offset()>();
    constexpr auto sc_args = TensorAccessorArgs<mix_args.next_compile_time_args_offset()>();
    constexpr auto eps_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    const uint32_t n_runs = get_arg_val<uint32_t>(2);
    if (r_start >= r_end || n_runs == 0) return;

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t p_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t mod_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t mix_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t sc_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t eps_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t g_base = get_common_arg_val<uint32_t>(6);
    const uint32_t w_base = get_common_arg_val<uint32_t>(7);
    const uint32_t b_base = get_common_arg_val<uint32_t>(8);
    const uint32_t eff_rows = get_common_arg_val<uint32_t>(9);
    const uint32_t n_mixed = get_common_arg_val<uint32_t>(10);

    const uint32_t tb_x = get_tile_size(cb_x);
    const uint32_t tb_p = get_tile_size(cb_p);
    const uint32_t rm_bytes = W_t * 32 * 2;
    const uint32_t tb_sc = get_tile_size(cb_sc);
    const uint32_t tb_eps = get_tile_size(cb_eps);

    const auto x_acc = TensorAccessor(x_args, x_addr, tb_x);
    const auto p_acc = TensorAccessor(p_args, p_addr, tb_p);
    const auto mod_acc = TensorAccessor(mod_args, mod_addr, rm_bytes);
    const auto mix_acc = TensorAccessor(mix_args, mix_addr, 128);
    const auto sc_acc = TensorAccessor(sc_args, sc_addr, tb_sc);
    const auto eps_acc = TensorAccessor(eps_args, eps_addr, tb_eps);

    cb_reserve_back(cb_sc, 1);
    cb_reserve_back(cb_eps, 1);
    cb_reserve_back(cb_rm, 1);
    cb_reserve_back(cb_mix, 1);
    noc_async_read_tile(0, sc_acc, get_write_ptr(cb_sc));
    noc_async_read_tile(0, eps_acc, get_write_ptr(cb_eps));
    const uint32_t mix_l1 = get_write_ptr(cb_mix);
    for (uint32_t m = 0; m < n_mixed; ++m) {
        noc_async_read_page(m, mix_acc, mix_l1 + m * 128);
    }
    noc_async_read_barrier();
    cb_push_back(cb_sc, 1);
    cb_push_back(cb_eps, 1);
    const volatile tt_l1_ptr uint32_t* mix_ptr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(mix_l1);

    uint32_t r_cur = r_start;
    for (uint32_t run = 0; run < n_runs; ++run) {
        const uint32_t seg = get_arg_val<uint32_t>(3 + 2 * run);
        const uint32_t run_end = get_arg_val<uint32_t>(4 + 2 * run);

        if constexpr (SKIP_ACM == 0) {
            load_rm_slot_to_cb(cb_g, cb_rm, W_t, seg, eff_rows, g_base, mix_ptr, mod_acc, rm_bytes);
        }
        load_rm_slot_to_cb(cb_w, cb_rm, W_t, seg, eff_rows, w_base, mix_ptr, mod_acc, rm_bytes);
        load_rm_slot_to_cb(cb_b, cb_rm, PIN_B, seg, eff_rows, b_base, mix_ptr, mod_acc, rm_bytes);

        const uint32_t rm_l1_b = get_write_ptr(cb_rm);
        const uint32_t* rm_b_u32 = reinterpret_cast<const uint32_t*>(rm_l1_b);

        for (uint32_t r = r_cur; r < run_end; ++r) {
            uint32_t row_base = r * W_t;
            for (uint32_t c = 0; c < W_t; c += BATCH) {
                cb_reserve_back(cb_x, BATCH);
                uint32_t lx = get_write_ptr(cb_x);
                if constexpr (SKIP_ACM == 0) {
                    cb_reserve_back(cb_p, BATCH);
                    uint32_t lp = get_write_ptr(cb_p);
                    for (uint32_t i = 0; i < BATCH; ++i) {
                        uint32_t tidx = row_base + c + i;
                        noc_async_read_tile(tidx, x_acc, lx);
                        noc_async_read_tile(tidx, p_acc, lp);
                        lx += tb_x;
                        lp += tb_p;
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_x, BATCH);
                    cb_push_back(cb_p, BATCH);
                } else {
                    for (uint32_t i = 0; i < BATCH; ++i) {
                        noc_async_read_tile(row_base + c + i, x_acc, lx);
                        lx += tb_x;
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_x, BATCH);
                }
            }
            if constexpr (PIN_B < W_t) {
                if (seg < eff_rows) {
                    // Pure segment: cb_rm STILL holds the full 5376-wide b row in L1 -> ZERO DRAM reads!
                    for (uint32_t c = PIN_B; c < W_t; c += BATCH) {
                        cb_reserve_back(cb_x, BATCH);
                        uint32_t* dst_b = reinterpret_cast<uint32_t*>(get_write_ptr(cb_x));
                        for (uint32_t i = 0; i < BATCH; ++i) {
                            const uint32_t* s = rm_b_u32 + (c + i) * 16;
                            uint32_t* d = dst_b + i * 512;
                            for (uint32_t k = 0; k < 8; ++k) d[k] = s[k];
                            for (uint32_t k = 0; k < 8; ++k) d[128 + k] = s[8 + k];
                        }
                        cb_push_back(cb_x, BATCH);
                    }
                } else {
                    const uint32_t m = seg - eff_rows;
                    const volatile tt_l1_ptr uint32_t* mrow = mix_ptr + m * 32;
                    for (uint32_t c = PIN_B; c < W_t; c += BATCH) {
                        cb_reserve_back(cb_x, BATCH);
                        uint32_t* dst_b = reinterpret_cast<uint32_t*>(get_write_ptr(cb_x));
                        uint32_t cached_r = 0xFFFFFFFFu;
                        for (uint32_t row = 0; row < 32; ++row) {
                            const uint32_t rid = mrow[row];
                            if (rid != cached_r) {
                                noc_async_read_page(b_base + rid, mod_acc, rm_l1_b);
                                noc_async_read_barrier();
                                cached_r = rid;
                            }
                            const uint32_t f_off = ((row >= 16) ? 256u : 0u) + (row & 15u) * 8u;
                            for (uint32_t i = 0; i < BATCH; ++i) {
                                const uint32_t* s = rm_b_u32 + (c + i) * 16;
                                uint32_t* d = dst_b + i * 512 + f_off;
                                for (uint32_t k = 0; k < 8; ++k) d[k] = s[k];
                                for (uint32_t k = 0; k < 8; ++k) d[128 + k] = s[8 + k];
                            }
                        }
                        cb_push_back(cb_x, BATCH);
                    }
                }
            }
        }
        r_cur = run_end;
    }
}
"""

_FUSED_ACMRMS_RM_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/rsqrt.h"

void kernel_main() {
    constexpr uint32_t cb_g = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_b = get_compile_time_arg_val(2);
    constexpr uint32_t cb_x = get_compile_time_arg_val(3);
    constexpr uint32_t cb_p = get_compile_time_arg_val(4);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(5);
    constexpr uint32_t cb_eps = get_compile_time_arg_val(6);
    constexpr uint32_t cb_rstd = get_compile_time_arg_val(7);
    constexpr uint32_t cb_acc = get_compile_time_arg_val(8);
    constexpr uint32_t cb_acc2 = get_compile_time_arg_val(9);
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(10);
    constexpr uint32_t cb_norm = get_compile_time_arg_val(11);
    constexpr uint32_t cb_xnew = get_compile_time_arg_val(12);
    constexpr uint32_t cb_out_x = get_compile_time_arg_val(13);
    constexpr uint32_t cb_out_h = get_compile_time_arg_val(14);
    constexpr uint32_t W_t = get_compile_time_arg_val(15);
    constexpr uint32_t BATCH = get_compile_time_arg_val(16);
    constexpr uint32_t SKIP_ACM = get_compile_time_arg_val(17);
    constexpr uint32_t PIN_B = get_compile_time_arg_val(18);

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    const uint32_t n_runs = get_arg_val<uint32_t>(2);
    if (r_start >= r_end || n_runs == 0) return;
    const uint32_t eff_rows = get_common_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(SKIP_ACM ? cb_x : cb_p, SKIP_ACM ? cb_w : cb_g, cb_tmp);
    cb_wait_front(cb_sc, 1);
    cb_wait_front(cb_eps, 1);

    constexpr uint32_t DST = 4;
    uint32_t r_cur = r_start;
    for (uint32_t run = 0; run < n_runs; ++run) {
        const uint32_t seg = get_arg_val<uint32_t>(3 + 2 * run);
        const uint32_t run_end = get_arg_val<uint32_t>(4 + 2 * run);
        const bool is_pure = (seg < eff_rows);
        if constexpr (SKIP_ACM == 0) cb_wait_front(cb_g, W_t);
        cb_wait_front(cb_w, W_t);
        cb_wait_front(cb_b, PIN_B);

        for (uint32_t r = r_cur; r < run_end; ++r) {
            cb_reserve_back(cb_xnew, W_t);
            if constexpr (SKIP_ACM == 0) {
                for (uint32_t c = 0; c < W_t; c += BATCH) {
                    cb_wait_front(cb_p, BATCH);
                    reconfig_data_format(cb_p, cb_g);
                    pack_reconfig_data_format(cb_tmp);
                    if (is_pure) mul_bcast_rows_init(cb_p, cb_g);
                    else mul_init(cb_p, cb_g);
                    cb_reserve_back(cb_tmp, BATCH);
                    for (uint32_t b = 0; b < BATCH; b += DST) {
                        tile_regs_acquire();
                        if (is_pure) {
                            for (uint32_t i = 0; i < DST; ++i) mul_tiles_bcast_rows(cb_p, cb_g, b + i, c + b + i, i);
                        } else {
                            for (uint32_t i = 0; i < DST; ++i) mul_tiles(cb_p, cb_g, b + i, c + b + i, i);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t i = 0; i < DST; ++i) pack_tile(i, cb_tmp);
                        tile_regs_release();
                    }
                    cb_pop_front(cb_p, BATCH);
                    cb_push_back(cb_tmp, BATCH);

                    cb_wait_front(cb_x, BATCH);
                    cb_wait_front(cb_tmp, BATCH);
                    cb_reserve_back(cb_out_x, BATCH);
                    reconfig_data_format(cb_x, cb_tmp);
                    pack_reconfig_data_format(cb_out_x);
                    add_init(cb_x, cb_tmp);
                    for (uint32_t b = 0; b < BATCH; b += DST) {
                        tile_regs_acquire();
                        for (uint32_t i = 0; i < DST; ++i) add_tiles(cb_x, cb_tmp, b + i, b + i, i);
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t i = 0; i < DST; ++i) {
                            pack_tile(i, cb_xnew);
                            pack_tile(i, cb_out_x);
                        }
                        tile_regs_release();
                    }
                    cb_pop_front(cb_x, BATCH);
                    cb_pop_front(cb_tmp, BATCH);
                    cb_push_back(cb_out_x, BATCH);
                }
            } else {
                reconfig_data_format_srca(cb_x);
                pack_reconfig_data_format(cb_xnew);
                copy_tile_init(cb_x);
                for (uint32_t c = 0; c < W_t; c += BATCH) {
                    cb_wait_front(cb_x, BATCH);
                    for (uint32_t b = 0; b < BATCH; b += DST) {
                        tile_regs_acquire();
                        for (uint32_t i = 0; i < DST; ++i) copy_tile(cb_x, b + i, i);
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t i = 0; i < DST; ++i) pack_tile(i, cb_xnew);
                        tile_regs_release();
                    }
                    cb_pop_front(cb_x, BATCH);
                }
            }
            cb_push_back(cb_xnew, W_t);
            cb_wait_front(cb_xnew, W_t);

            // Phase 2: Full-FP32 RMSNorm variance via single-tile L1 packer accumulation!
            reconfig_data_format(cb_xnew, cb_xnew);
            pack_reconfig_data_format(cb_acc);
            mul_init(cb_xnew, cb_xnew);
            cb_reserve_back(cb_acc, 1);
            PACK((llk_pack_reconfig_l1_acc(0)));
            for (uint32_t c = 0; c < W_t; c += DST) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < DST; ++i) mul_tiles(cb_xnew, cb_xnew, c + i, c + i, i);
                tile_regs_commit();
                tile_regs_wait();
                if (c == 0) {
                    pack_tile<true>(0, cb_acc, 0);
                    PACK((llk_pack_reconfig_l1_acc(1)));
                    for (uint32_t i = 1; i < DST; ++i) pack_tile<true>(i, cb_acc, 0);
                } else {
                    for (uint32_t i = 0; i < DST; ++i) pack_tile<true>(i, cb_acc, 0);
                }
                tile_regs_release();
            }
            PACK((llk_pack_reconfig_l1_acc(0)));
            cb_push_back(cb_acc, 1);
            cb_wait_front(cb_acc, 1);

            reconfig_data_format(cb_sc, cb_acc);
            pack_reconfig_data_format(cb_acc2);
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_acc, cb_sc, cb_acc2);
            cb_reserve_back(cb_acc2, 1);
            tile_regs_acquire();
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_acc, cb_sc, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_acc2);
            tile_regs_release();
            reduce_uninit();
            cb_pop_front(cb_acc, 1);
            cb_push_back(cb_acc2, 1);
            cb_wait_front(cb_acc2, 1);

            reconfig_data_format(cb_acc2, cb_eps);
            pack_reconfig_data_format(cb_rstd);
            add_init(cb_acc2, cb_eps);
            cb_reserve_back(cb_rstd, 1);
            tile_regs_acquire();
            add_tiles(cb_acc2, cb_eps, 0, 0, 0);
            rsqrt_tile_init();
            rsqrt_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_rstd);
            tile_regs_release();
            cb_pop_front(cb_acc2, 1);
            cb_push_back(cb_rstd, 1);
            cb_wait_front(cb_rstd, 1);

            // Phase 3: out_h = (x_new * rstd) * dw[seg] + db[seg] (100% L1-pinned!)
            for (uint32_t c = 0; c < W_t; c += BATCH) {
                reconfig_data_format(cb_xnew, cb_rstd);
                pack_reconfig_data_format(cb_tmp);
                mul_bcast_cols_init(cb_xnew, cb_rstd);
                cb_reserve_back(cb_tmp, BATCH);
                for (uint32_t b = 0; b < BATCH; b += DST) {
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < DST; ++i) mul_tiles_bcast_cols(cb_xnew, cb_rstd, c + b + i, 0, i);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < DST; ++i) pack_tile(i, cb_tmp);
                    tile_regs_release();
                }
                cb_push_back(cb_tmp, BATCH);
                cb_wait_front(cb_tmp, BATCH);

                reconfig_data_format(cb_tmp, cb_w);
                pack_reconfig_data_format(cb_norm);
                if (is_pure) mul_bcast_rows_init(cb_tmp, cb_w);
                else mul_init(cb_tmp, cb_w);
                cb_reserve_back(cb_norm, BATCH);
                for (uint32_t b = 0; b < BATCH; b += DST) {
                    tile_regs_acquire();
                    if (is_pure) {
                        for (uint32_t i = 0; i < DST; ++i) mul_tiles_bcast_rows(cb_tmp, cb_w, b + i, c + b + i, i);
                    } else {
                        for (uint32_t i = 0; i < DST; ++i) mul_tiles(cb_tmp, cb_w, b + i, c + b + i, i);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < DST; ++i) pack_tile(i, cb_norm);
                    tile_regs_release();
                }
                cb_pop_front(cb_tmp, BATCH);
                cb_push_back(cb_norm, BATCH);
                cb_wait_front(cb_norm, BATCH);

                const bool b_pinned = (c < PIN_B);
                const uint32_t cb_b_src = b_pinned ? cb_b : cb_x;
                if (!b_pinned) cb_wait_front(cb_x, BATCH);
                reconfig_data_format(cb_norm, cb_b_src);
                pack_reconfig_data_format(cb_out_h);
                if (is_pure) add_bcast_rows_init(cb_norm, cb_b_src);
                else add_init(cb_norm, cb_b_src);
                cb_reserve_back(cb_out_h, BATCH);
                for (uint32_t b = 0; b < BATCH; b += DST) {
                    tile_regs_acquire();
                    if (is_pure) {
                        for (uint32_t i = 0; i < DST; ++i) {
                            add_tiles_bcast_rows(cb_norm, cb_b_src, b + i, b_pinned ? (c + b + i) : (b + i), i);
                        }
                    } else {
                        for (uint32_t i = 0; i < DST; ++i) {
                            add_tiles(cb_norm, cb_b_src, b + i, b_pinned ? (c + b + i) : (b + i), i);
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < DST; ++i) pack_tile(i, cb_out_h);
                    tile_regs_release();
                }
                if (!b_pinned) cb_pop_front(cb_x, BATCH);
                cb_pop_front(cb_norm, BATCH);
                cb_push_back(cb_out_h, BATCH);
            }
            cb_pop_front(cb_xnew, W_t);
            cb_pop_front(cb_rstd, 1);
        }
        if constexpr (SKIP_ACM == 0) cb_pop_front(cb_g, W_t);
        cb_pop_front(cb_w, W_t);
        cb_pop_front(cb_b, PIN_B);
        r_cur = run_end;
    }
    cb_pop_front(cb_sc, 1);
    cb_pop_front(cb_eps, 1);
}
"""

_FUSED_ACMRMS_RM_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out_h = get_compile_time_arg_val(1);
    constexpr uint32_t W_t = get_compile_time_arg_val(2);
    constexpr uint32_t BATCH = get_compile_time_arg_val(3);
    constexpr uint32_t SKIP_ACM = get_compile_time_arg_val(4);
    constexpr auto ox_args = TensorAccessorArgs<5>();
    constexpr auto oh_args = TensorAccessorArgs<ox_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;

    const uint32_t ox_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t oh_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t tb_ox = get_tile_size(cb_out_x);
    const uint32_t tb_oh = get_tile_size(cb_out_h);
    const auto ox_acc = TensorAccessor(ox_args, ox_addr, tb_ox);
    const auto oh_acc = TensorAccessor(oh_args, oh_addr, tb_oh);

    for (uint32_t r = r_start; r < r_end; ++r) {
        uint32_t row_base = r * W_t;
        if constexpr (SKIP_ACM == 0) {
            for (uint32_t c = 0; c < W_t; c += BATCH) {
                cb_wait_front(cb_out_x, BATCH);
                uint32_t lout = get_read_ptr(cb_out_x);
                for (uint32_t i = 0; i < BATCH; ++i) {
                    noc_async_write_tile(row_base + c + i, ox_acc, lout);
                    lout += tb_ox;
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_out_x, BATCH);
            }
        }
        for (uint32_t c = 0; c < W_t; c += BATCH) {
            cb_wait_front(cb_out_h, BATCH);
            uint32_t lout = get_read_ptr(cb_out_h);
            for (uint32_t i = 0; i < BATCH; ++i) {
                noc_async_write_tile(row_base + c + i, oh_acc, lout);
                lout += tb_oh;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out_h, BATCH);
        }
    }
    noc_async_write_barrier();
}
"""

_ACM_RM_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_p = get_compile_time_arg_val(1);
    constexpr uint32_t cb_g = get_compile_time_arg_val(2);
    constexpr uint32_t cb_rm = get_compile_time_arg_val(3);
    constexpr uint32_t cb_mix = get_compile_time_arg_val(4);
    constexpr uint32_t W_t = get_compile_time_arg_val(5);
    constexpr uint32_t BATCH = get_compile_time_arg_val(6);
    constexpr auto x_args = TensorAccessorArgs<7>();
    constexpr auto p_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto mod_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto mix_args = TensorAccessorArgs<mod_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    const uint32_t n_runs = get_arg_val<uint32_t>(2);
    if (r_start >= r_end || n_runs == 0) return;

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t p_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t mod_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t mix_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t g_base = get_common_arg_val<uint32_t>(4);
    const uint32_t eff_rows = get_common_arg_val<uint32_t>(5);
    const uint32_t n_mixed = get_common_arg_val<uint32_t>(6);

    const uint32_t tb_x = get_tile_size(cb_x);
    const uint32_t tb_p = get_tile_size(cb_p);
    const uint32_t rm_bytes = W_t * 32 * 2;
    const auto x_acc = TensorAccessor(x_args, x_addr, tb_x);
    const auto p_acc = TensorAccessor(p_args, p_addr, tb_p);
    const auto mod_acc = TensorAccessor(mod_args, mod_addr, rm_bytes);
    const auto mix_acc = TensorAccessor(mix_args, mix_addr, 128);

    cb_reserve_back(cb_rm, 1);
    cb_reserve_back(cb_mix, 1);
    const uint32_t rm_l1 = get_write_ptr(cb_rm);
    const uint32_t mix_l1 = get_write_ptr(cb_mix);
    for (uint32_t m = 0; m < n_mixed; ++m) noc_async_read_page(m, mix_acc, mix_l1 + m * 128);
    noc_async_read_barrier();
    const volatile tt_l1_ptr uint32_t* mix_ptr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(mix_l1);
    const uint32_t* rm_u32 = reinterpret_cast<const uint32_t*>(rm_l1);

    uint32_t r_cur = r_start;
    for (uint32_t run = 0; run < n_runs; ++run) {
        const uint32_t seg = get_arg_val<uint32_t>(3 + 2 * run);
        const uint32_t run_end = get_arg_val<uint32_t>(4 + 2 * run);
        cb_reserve_back(cb_g, W_t);
        uint32_t* dst_base = reinterpret_cast<uint32_t*>(get_write_ptr(cb_g));
        if (seg < eff_rows) {
            noc_async_read_page(g_base + seg, mod_acc, rm_l1);
            noc_async_read_barrier();
            for (uint32_t c = 0; c < W_t; ++c) {
                const uint32_t* s = rm_u32 + c * 16;
                uint32_t* d = dst_base + c * 512;
                for (uint32_t k = 0; k < 8; ++k) d[k] = s[k];
                for (uint32_t k = 0; k < 8; ++k) d[128 + k] = s[8 + k];
            }
        } else {
            const uint32_t m = seg - eff_rows;
            const volatile tt_l1_ptr uint32_t* mrow = mix_ptr + m * 32;
            uint32_t cached_r = 0xFFFFFFFFu;
            for (uint32_t row = 0; row < 32; ++row) {
                const uint32_t rid = mrow[row];
                if (rid != cached_r) {
                    noc_async_read_page(g_base + rid, mod_acc, rm_l1);
                    noc_async_read_barrier();
                    cached_r = rid;
                }
                const uint32_t f_off = ((row >= 16) ? 256u : 0u) + (row & 15u) * 8u;
                for (uint32_t c = 0; c < W_t; ++c) {
                    const uint32_t* s = rm_u32 + c * 16;
                    uint32_t* d = dst_base + c * 512 + f_off;
                    for (uint32_t k = 0; k < 8; ++k) d[k] = s[k];
                    for (uint32_t k = 0; k < 8; ++k) d[128 + k] = s[8 + k];
                }
            }
        }
        cb_push_back(cb_g, W_t);

        for (uint32_t r = r_cur; r < run_end; ++r) {
            uint32_t row_base = r * W_t;
            for (uint32_t c = 0; c < W_t; c += BATCH) {
                cb_reserve_back(cb_x, BATCH);
                cb_reserve_back(cb_p, BATCH);
                uint32_t lx = get_write_ptr(cb_x);
                uint32_t lp = get_write_ptr(cb_p);
                for (uint32_t i = 0; i < BATCH; ++i) {
                    uint32_t tidx = row_base + c + i;
                    noc_async_read_tile(tidx, x_acc, lx);
                    noc_async_read_tile(tidx, p_acc, lp);
                    lx += tb_x;
                    lp += tb_p;
                }
                noc_async_read_barrier();
                cb_push_back(cb_x, BATCH);
                cb_push_back(cb_p, BATCH);
            }
        }
        r_cur = run_end;
    }
}
"""

_ACM_RM_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_p = get_compile_time_arg_val(1);
    constexpr uint32_t cb_g = get_compile_time_arg_val(2);
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(3);
    constexpr uint32_t cb_out = get_compile_time_arg_val(4);
    constexpr uint32_t W_t = get_compile_time_arg_val(5);
    constexpr uint32_t BATCH = get_compile_time_arg_val(6);

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    const uint32_t n_runs = get_arg_val<uint32_t>(2);
    if (r_start >= r_end || n_runs == 0) return;
    const uint32_t eff_rows = get_common_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_p, cb_g, cb_out);
    uint32_t r_cur = r_start;
    for (uint32_t run = 0; run < n_runs; ++run) {
        const uint32_t seg = get_arg_val<uint32_t>(3 + 2 * run);
        const uint32_t run_end = get_arg_val<uint32_t>(4 + 2 * run);
        const bool is_pure = (seg < eff_rows);
        cb_wait_front(cb_g, W_t);
        for (uint32_t r = r_cur; r < run_end; ++r) {
            for (uint32_t c = 0; c < W_t; c += BATCH) {
                cb_wait_front(cb_p, BATCH);
                reconfig_data_format(cb_p, cb_g);
                pack_reconfig_data_format(cb_tmp);
                if (is_pure) mul_bcast_rows_init(cb_p, cb_g);
                else mul_init(cb_p, cb_g);
                cb_reserve_back(cb_tmp, BATCH);
                tile_regs_acquire();
                if (is_pure) {
                    for (uint32_t i = 0; i < BATCH; ++i) mul_tiles_bcast_rows(cb_p, cb_g, i, c + i, i);
                } else {
                    for (uint32_t i = 0; i < BATCH; ++i) mul_tiles(cb_p, cb_g, i, c + i, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < BATCH; ++i) pack_tile(i, cb_tmp);
                tile_regs_release();
                cb_pop_front(cb_p, BATCH);
                cb_push_back(cb_tmp, BATCH);

                cb_wait_front(cb_x, BATCH);
                cb_wait_front(cb_tmp, BATCH);
                reconfig_data_format(cb_x, cb_tmp);
                pack_reconfig_data_format(cb_out);
                add_init(cb_x, cb_tmp);
                cb_reserve_back(cb_out, BATCH);
                tile_regs_acquire();
                for (uint32_t i = 0; i < BATCH; ++i) add_tiles(cb_x, cb_tmp, i, i, i);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < BATCH; ++i) pack_tile(i, cb_out);
                tile_regs_release();
                cb_pop_front(cb_x, BATCH);
                cb_pop_front(cb_tmp, BATCH);
                cb_push_back(cb_out, BATCH);
            }
        }
        cb_pop_front(cb_g, W_t);
        r_cur = run_end;
    }
}
"""

_VIT_SPLIT_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ah_tmp = get_compile_time_arg_val(1);
    constexpr uint32_t cb_ah = get_compile_time_arg_val(2);
    constexpr uint32_t cb_al = get_compile_time_arg_val(3);
    constexpr uint32_t CHUNK = get_compile_time_arg_val(4);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) return;

    compute_kernel_hw_startup(cb_in, cb_ah_tmp, cb_al);
    uint32_t done = 0;
    while (done < num_tiles) {
        uint32_t n = (num_tiles - done < CHUNK) ? (num_tiles - done) : CHUNK;
        cb_wait_front(cb_in, n);
        cb_reserve_back(cb_ah, n);
        cb_reserve_back(cb_ah_tmp, n);
        reconfig_data_format_srca(cb_in);
        pack_reconfig_data_format(cb_ah);
        copy_init(cb_in);
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) copy_tile(cb_in, i, i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile(i, cb_ah);
            pack_tile(i, cb_ah_tmp);
        }
        tile_regs_release();
        cb_push_back(cb_ah, n);
        cb_push_back(cb_ah_tmp, n);

        cb_wait_front(cb_ah_tmp, n);
        cb_reserve_back(cb_al, n);
        pack_reconfig_data_format(cb_al);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_in);
        copy_init(cb_in);
        for (uint32_t i = 0; i < n; ++i) copy_tile(cb_in, i, i);
        reconfig_data_format_srca(cb_ah_tmp);
        copy_init(cb_ah_tmp);
        for (uint32_t i = 0; i < n; ++i) copy_tile(cb_ah_tmp, i, CHUNK + i);
        sub_binary_tile_init();
        for (uint32_t i = 0; i < n; ++i) sub_binary_tile(i, CHUNK + i, i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) pack_tile(i, cb_al);
        tile_regs_release();
        cb_pop_front(cb_in, n);
        cb_pop_front(cb_ah_tmp, n);
        cb_push_back(cb_al, n);
        done += n;
    }
}
"""

_VIT_SPLIT_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_ah = get_compile_time_arg_val(0);
    constexpr uint32_t cb_al = get_compile_time_arg_val(1);
    constexpr uint32_t CHUNK = get_compile_time_arg_val(2);
    constexpr auto ah_args = TensorAccessorArgs<3>();
    constexpr auto al_args = TensorAccessorArgs<ah_args.next_compile_time_args_offset()>();

    const uint32_t start_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) return;

    const uint32_t tb = get_tile_size(cb_ah);
    const auto ah_acc = TensorAccessor(ah_args, get_common_arg_val<uint32_t>(0), tb);
    const auto al_acc = TensorAccessor(al_args, get_common_arg_val<uint32_t>(1), tb);

    uint32_t done = 0;
    uint32_t idx = start_tile;
    while (done < num_tiles) {
        uint32_t n = (num_tiles - done < CHUNK) ? (num_tiles - done) : CHUNK;
        cb_wait_front(cb_ah, n);
        uint32_t lah = get_read_ptr(cb_ah);
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_write_page(idx + i, ah_acc, lah);
            lah += tb;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_ah, n);

        cb_wait_front(cb_al, n);
        uint32_t lal = get_read_ptr(cb_al);
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_write_page(idx + i, al_acc, lal);
            lal += tb;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_al, n);
        idx += n;
        done += n;
    }
    noc_async_write_barrier();
}
"""

_VIT_TANH_GELU_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    constexpr uint32_t CHUNK = get_compile_time_arg_val(2);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) return;

    constexpr uint32_t C_COEFF = 0x3D372713u;   // 0.044715f
    constexpr uint32_t C_SQ2PI = 0x3F4C422Au;   // sqrt(2/pi) = 0.7978845608f
    constexpr uint32_t C_ONE = 0x3F800000u;     // 1.0f
    constexpr uint32_t C_HALF = 0x3F000000u;    // 0.5f

    compute_kernel_hw_startup(cb_in, cb_out);
    copy_tile_to_dst_init_short(cb_in);

    uint32_t done = 0;
    while (done < num_tiles) {
        uint32_t n = (num_tiles - done < CHUNK) ? (num_tiles - done) : CHUNK;
        cb_wait_front(cb_in, n);
        cb_reserve_back(cb_out, n);
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t d0 = 2 * i;
            const uint32_t d1 = 2 * i + 1;
            copy_tile(cb_in, i, d0);
            copy_tile(cb_in, i, d1);
        }
        mul_binary_tile_init();
        for (uint32_t i = 0; i < n; ++i) {
            mul_binary_tile(2 * i, 2 * i + 1, 2 * i + 1);
            mul_binary_tile(2 * i, 2 * i + 1, 2 * i + 1);
        }
        binop_with_scalar_tile_init();
        for (uint32_t i = 0; i < n; ++i) mul_unary_tile(2 * i + 1, C_COEFF);
        add_binary_tile_init();
        for (uint32_t i = 0; i < n; ++i) add_binary_tile(2 * i, 2 * i + 1, 2 * i + 1);
        binop_with_scalar_tile_init();
        for (uint32_t i = 0; i < n; ++i) mul_unary_tile(2 * i + 1, C_SQ2PI);
        tanh_tile_init();
        for (uint32_t i = 0; i < n; ++i) tanh_tile(2 * i + 1);
        binop_with_scalar_tile_init();
        for (uint32_t i = 0; i < n; ++i) {
            add_unary_tile(2 * i + 1, C_ONE);
            mul_unary_tile(2 * i, C_HALF);
        }
        mul_binary_tile_init();
        for (uint32_t i = 0; i < n; ++i) mul_binary_tile(2 * i, 2 * i + 1, 2 * i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) pack_tile(2 * i, cb_out);
        tile_regs_release();
        cb_pop_front(cb_in, n);
        cb_push_back(cb_out, n);
        done += n;
    }
}
"""

_VIT_SUM4_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void bcast_fp32_row0_inplace(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t r = 1; r < 16; ++r) {
        uint32_t* f0 = p + r * 16;
        uint32_t* f1 = p + 256 + r * 16;
        for (uint32_t k = 0; k < 16; ++k) {
            f0[k] = p[k];
            f1[k] = p[256 + k];
        }
    }
    for (uint32_t r = 0; r < 16; ++r) {
        uint32_t* f2 = p + 512 + r * 16;
        uint32_t* f3 = p + 768 + r * 16;
        for (uint32_t k = 0; k < 16; ++k) {
            f2[k] = p[k];
            f3[k] = p[256 + k];
        }
    }
}

void kernel_main() {
    constexpr uint32_t cb_g = get_compile_time_arg_val(0);
    constexpr uint32_t cb_b = get_compile_time_arg_val(1);
    constexpr uint32_t cb_r = get_compile_time_arg_val(2);
    constexpr uint32_t W_t = get_compile_time_arg_val(3);
    constexpr uint32_t HAS_BIAS = get_compile_time_arg_val(4);
    constexpr uint32_t HAS_RES = get_compile_time_arg_val(5);
    constexpr auto g_args = TensorAccessorArgs<6>();
    constexpr auto b_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto r_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();

    const uint32_t start_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) return;

    const uint32_t g_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t r_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t shard_tiles = get_common_arg_val<uint32_t>(3);
    const uint32_t tb = get_tile_size(cb_g);

    const auto g_acc = TensorAccessor(g_args, g_addr, tb);
    const auto b_acc = TensorAccessor(b_args, b_addr, tb);
    const auto r_acc = TensorAccessor(r_args, r_addr, tb);

    if constexpr (HAS_BIAS != 0) {
        cb_reserve_back(cb_b, W_t);
        uint32_t lb = get_write_ptr(cb_b);
        for (uint32_t c = 0; c < W_t; ++c) {
            noc_async_read_page(c, b_acc, lb + c * tb);
        }
        noc_async_read_barrier();
        for (uint32_t c = 0; c < W_t; ++c) bcast_fp32_row0_inplace(lb + c * tb);
        cb_push_back(cb_b, W_t);
    }

    for (uint32_t i = 0; i < num_tiles; ++i) {
        const uint32_t tidx = start_tile + i;
        cb_reserve_back(cb_g, 4);
        uint32_t lg = get_write_ptr(cb_g);
        noc_async_read_page(tidx, g_acc, lg);
        noc_async_read_page(shard_tiles + tidx, g_acc, lg + tb);
        noc_async_read_page(2 * shard_tiles + tidx, g_acc, lg + 2 * tb);
        noc_async_read_page(3 * shard_tiles + tidx, g_acc, lg + 3 * tb);
        if constexpr (HAS_RES != 0) {
            cb_reserve_back(cb_r, 1);
            noc_async_read_page(tidx, r_acc, get_write_ptr(cb_r));
        }
        noc_async_read_barrier();
        cb_push_back(cb_g, 4);
        if constexpr (HAS_RES != 0) cb_push_back(cb_r, 1);
    }
}
"""

_VIT_SUM4_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"

void kernel_main() {
    constexpr uint32_t cb_g = get_compile_time_arg_val(0);
    constexpr uint32_t cb_b = get_compile_time_arg_val(1);
    constexpr uint32_t cb_r = get_compile_time_arg_val(2);
    constexpr uint32_t cb_t4 = get_compile_time_arg_val(3);
    constexpr uint32_t cb_out = get_compile_time_arg_val(4);
    constexpr uint32_t W_t = get_compile_time_arg_val(5);
    constexpr uint32_t HAS_BIAS = get_compile_time_arg_val(6);
    constexpr uint32_t HAS_RES = get_compile_time_arg_val(7);

    const uint32_t start_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) return;

    compute_kernel_hw_startup(cb_g, cb_out);
    if constexpr (HAS_BIAS != 0) cb_wait_front(cb_b, W_t);

    uint32_t col = start_tile % W_t;
    for (uint32_t i = 0; i < num_tiles; ++i) {
        cb_wait_front(cb_g, 4);
        constexpr uint32_t dst_sum4 = (HAS_BIAS == 0 && HAS_RES == 0) ? cb_out : cb_t4;
        cb_reserve_back(dst_sum4, 1);
        tile_regs_acquire();
        copy_init(cb_g);
        copy_tile(cb_g, 0, 0);
        copy_tile(cb_g, 1, 1);
        copy_tile(cb_g, 2, 2);
        copy_tile(cb_g, 3, 3);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(2, 3, 2);
        add_binary_tile(0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, dst_sum4);
        tile_regs_release();
        cb_pop_front(cb_g, 4);
        cb_push_back(dst_sum4, 1);

        if constexpr (HAS_BIAS != 0 || HAS_RES != 0) {
            cb_wait_front(cb_t4, 1);
            if constexpr (HAS_RES != 0) cb_wait_front(cb_r, 1);
            cb_reserve_back(cb_out, 1);
            tile_regs_acquire();
            copy_init(cb_t4);
            copy_tile(cb_t4, 0, 0);
            if constexpr (HAS_BIAS != 0) {
                copy_init(cb_b);
                copy_tile(cb_b, col, 1);
            }
            if constexpr (HAS_RES != 0) {
                copy_init(cb_r);
                copy_tile(cb_r, 0, 2);
            }
            add_binary_tile_init();
            if constexpr (HAS_BIAS != 0) add_binary_tile(0, 1, 0);
            if constexpr (HAS_RES != 0) add_binary_tile(0, 2, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            cb_pop_front(cb_t4, 1);
            if constexpr (HAS_RES != 0) cb_pop_front(cb_r, 1);
            cb_push_back(cb_out, 1);
        }
        if (++col == W_t) col = 0;
    }
    if constexpr (HAS_BIAS != 0) cb_pop_front(cb_b, W_t);
}
"""

_MOD_EXPAND_ROWS_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t W_t = get_compile_time_arg_val(0);
    constexpr uint32_t N_SLOTS = get_compile_time_arg_val(1);
    constexpr uint32_t cb_rm = get_compile_time_arg_val(2);
    constexpr uint32_t cb_mix = get_compile_time_arg_val(3);
    constexpr uint32_t cb_tile = get_compile_time_arg_val(4);
    constexpr auto mod_args = TensorAccessorArgs<5>();
    constexpr auto mix_args = TensorAccessorArgs<mod_args.next_compile_time_args_offset()>();
    constexpr auto o0_args = TensorAccessorArgs<mix_args.next_compile_time_args_offset()>();
    constexpr auto o1_args = TensorAccessorArgs<o0_args.next_compile_time_args_offset()>();
    constexpr auto o2_args = TensorAccessorArgs<o1_args.next_compile_time_args_offset()>();

    const uint32_t c_start = get_arg_val<uint32_t>(0);
    const uint32_t c_count = get_arg_val<uint32_t>(1);
    if (c_count == 0) return;

    const uint32_t mod_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t mix_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t o0_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t o1_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t o2_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t b0 = get_common_arg_val<uint32_t>(5);
    const uint32_t b1 = get_common_arg_val<uint32_t>(6);
    const uint32_t b2 = get_common_arg_val<uint32_t>(7);
    const uint32_t eff_rows = get_common_arg_val<uint32_t>(8);
    const uint32_t n_mixed = get_common_arg_val<uint32_t>(9);
    const uint32_t n_tilerows = get_common_arg_val<uint32_t>(10);

    const uint32_t rm_bytes = W_t * 64;
    const uint32_t tb_out = get_tile_size(cb_tile);
    const auto mod_acc = TensorAccessor(mod_args, mod_addr, rm_bytes);
    const auto mix_acc = TensorAccessor(mix_args, mix_addr, 128);
    const auto o0_acc = TensorAccessor(o0_args, o0_addr, tb_out);
    const auto o1_acc = TensorAccessor(o1_args, o1_addr, tb_out);
    const auto o2_acc = TensorAccessor(o2_args, o2_addr, tb_out);

    cb_reserve_back(cb_rm, 1);
    cb_reserve_back(cb_mix, 1);
    cb_reserve_back(cb_tile, 2);
    const uint32_t rm_l1 = get_write_ptr(cb_rm);
    const uint32_t mix_l1 = get_write_ptr(cb_mix);
    const uint32_t tile_l1_0 = get_write_ptr(cb_tile);
    const uint32_t tile_l1_1 = tile_l1_0 + tb_out;
    uint32_t tile_l1[2] = {tile_l1_0, tile_l1_1};

    for (uint32_t m = 0; m < n_mixed; ++m) {
        noc_async_read_page(m, mix_acc, mix_l1 + m * 128);
    }
    const volatile tt_l1_ptr uint32_t* mix_ptr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(mix_l1);
    const uint32_t* rm_u32 = reinterpret_cast<const uint32_t*>(rm_l1);

    const uint32_t col_off = c_start * 64;
    const uint32_t read_bytes = c_count * 64;
    const uint32_t bases[3] = {b0, b1, b2};
    uint32_t buf_idx = 0;
    uint32_t written = 0;

    for (uint32_t s = 0; s < N_SLOTS; ++s) {
        const uint32_t sbase = bases[s];
        for (uint32_t r = 0; r < eff_rows; ++r) {
            noc_async_read(mod_acc.get_noc_addr(sbase + r, col_off), rm_l1 + r * read_bytes, read_bytes);
        }
        noc_async_read_barrier();

        for (uint32_t tr = 0; tr < n_tilerows; ++tr) {
            for (uint32_t ci = 0; ci < c_count; ++ci) {
                if (written >= 2) {
                    noc_async_writes_flushed();
                }
                const uint32_t cur_l1 = tile_l1[buf_idx];
                uint32_t* dst = reinterpret_cast<uint32_t*>(cur_l1);
                if (tr < eff_rows) {
                    const uint32_t* rs = rm_u32 + (tr * c_count + ci) * 16;
                    uint32_t a0 = rs[0], a1 = rs[1], a2 = rs[2], a3 = rs[3], a4 = rs[4], a5 = rs[5], a6 = rs[6], a7 = rs[7];
                    uint32_t b0v = rs[8], b1v = rs[9], b2v = rs[10], b3v = rs[11], b4v = rs[12], b5v = rs[13], b6v = rs[14], b7v = rs[15];
                    for (uint32_t r = 0; r < 16; ++r) {
                        uint32_t* f0 = dst + r * 8;
                        uint32_t* f1 = dst + 128 + r * 8;
                        uint32_t* f2 = dst + 256 + r * 8;
                        uint32_t* f3 = dst + 384 + r * 8;
                        f0[0] = a0; f0[1] = a1; f0[2] = a2; f0[3] = a3; f0[4] = a4; f0[5] = a5; f0[6] = a6; f0[7] = a7;
                        f2[0] = a0; f2[1] = a1; f2[2] = a2; f2[3] = a3; f2[4] = a4; f2[5] = a5; f2[6] = a6; f2[7] = a7;
                        f1[0] = b0v; f1[1] = b1v; f1[2] = b2v; f1[3] = b3v; f1[4] = b4v; f1[5] = b5v; f1[6] = b6v; f1[7] = b7v;
                        f3[0] = b0v; f3[1] = b1v; f3[2] = b2v; f3[3] = b3v; f3[4] = b4v; f3[5] = b5v; f3[6] = b6v; f3[7] = b7v;
                    }
                } else {
                    const volatile tt_l1_ptr uint32_t* mrow = mix_ptr + (tr - eff_rows) * 32;
                    for (uint32_t row = 0; row < 32; ++row) {
                        const uint32_t rid = mrow[row];
                        const uint32_t* rs = rm_u32 + (rid * c_count + ci) * 16;
                        const uint32_t f_off = ((row >= 16) ? 256u : 0u) + (row & 15u) * 8u;
                        uint32_t* d0 = dst + f_off;
                        uint32_t* d1 = dst + f_off + 128;
                        for (uint32_t k = 0; k < 8; ++k) d0[k] = rs[k];
                        for (uint32_t k = 0; k < 8; ++k) d1[k] = rs[8 + k];
                    }
                }
                const uint32_t dst_tid = tr * W_t + (c_start + ci);
                if (s == 0) noc_async_write_page(dst_tid, o0_acc, cur_l1);
                else if (s == 1) noc_async_write_page(dst_tid, o1_acc, cur_l1);
                else noc_async_write_page(dst_tid, o2_acc, cur_l1);
                buf_idx ^= 1u;
                written++;
            }
        }
    }
    noc_async_write_barrier();
}
"""

_KERNEL_SOURCES = {
    "h3_vit_split_compute.cpp": _VIT_SPLIT_COMPUTE_CPP,
    "h3_vit_split_writer.cpp": _VIT_SPLIT_WRITER_CPP,
    "h3_vit_tanh_gelu_compute.cpp": _VIT_TANH_GELU_COMPUTE_CPP,
    "h3_vit_sum4_reader.cpp": _VIT_SUM4_READER_CPP,
    "h3_vit_sum4_compute.cpp": _VIT_SUM4_COMPUTE_CPP,
    "h3_mod_expand_rows.cpp": _MOD_EXPAND_ROWS_CPP,
    "h3_v_reader.cpp": _V_READER_CPP,
    "h3_v_compute.cpp": _V_COMPUTE_CPP,
    "h3_v_writer.cpp": _V_WRITER_CPP,
    "h3_acm_reader.cpp": _ACM_READER_CPP,
    "h3_acm_compute.cpp": _ACM_COMPUTE_CPP,
    "h3_acm_writer.cpp": _ACM_WRITER_CPP,
    "h3_acm_rm_reader.cpp": _ACM_RM_READER_CPP,
    "h3_acm_rm_compute.cpp": _ACM_RM_COMPUTE_CPP,
    "h3_acmrms_reader.cpp": _FUSED_ACMRMS_READER_CPP,
    "h3_acmrms_compute.cpp": _FUSED_ACMRMS_COMPUTE_CPP,
    "h3_acmrms_writer.cpp": _FUSED_ACMRMS_WRITER_CPP,
    "h3_acmrms_rm_reader.cpp": _FUSED_ACMRMS_RM_READER_CPP,
    "h3_acmrms_rm_compute.cpp": _FUSED_ACMRMS_RM_COMPUTE_CPP,
    "h3_acmrms_rm_writer.cpp": _FUSED_ACMRMS_RM_WRITER_CPP,
    "h3_acmrms_pin_reader.cpp": _FUSED_ACMRMS_PIN_READER_CPP,
    "h3_acmrms_pin_mcast_reader.cpp": _FUSED_ACMRMS_PIN_MCAST_READER_CPP,
    "h3_acmrms_pin_compute.cpp": _FUSED_ACMRMS_PIN_COMPUTE_CPP,
    "h3_kvg_reader.cpp": _KV_GATHER_READER_CPP,
    "h3_kvg_writer.cpp": _KV_GATHER_WRITER_CPP,
    "h3_sparse_sdpa_reader.cpp": _SPARSE_SDPA_READER_CPP,
    "h3_sparse_sdpa_writer.cpp": _SPARSE_SDPA_WRITER_CPP,
    "h3_pool256_reader.cpp": _POOL256_READER_CPP,
    "h3_pool256_compute.cpp": _POOL256_COMPUTE_CPP,
    "h3_pool256_writer.cpp": _POOL256_WRITER_CPP,
    "h3_topk_router.cpp": _TOPK_ROUTER_CPP,
    "h3_pool_qk256_reader.cpp": _POOL_QK256_READER_CPP,
    "h3_pool_qk256_writer.cpp": _POOL_QK256_WRITER_CPP,
    "h3_topk_multiref_router.cpp": _TOPK_MULTIREF_ROUTER_CPP,
    "h3_add_rms_reader.cpp": _ADD_RMS_READER_CPP,
    "h3_add_rms_compute.cpp": _ADD_RMS_COMPUTE_CPP,
    "h3_add_rms_writer.cpp": _ADD_RMS_WRITER_CPP,
    "h3_qkv_nrs_reader.cpp": _QKV_NRS_READER_CPP,
    "h3_qkv_nrs_compute.cpp": _QKV_NRS_COMPUTE_CPP,
    "h3_qkv_nrs_writer.cpp": _QKV_NRS_WRITER_CPP,
    "h3_qkv_nrs_hs_reader.cpp": _QKV_NRS_HS_READER_CPP,
    "h3_qkv_nrs_hs_compute.cpp": _QKV_NRS_HS_COMPUTE_CPP,
    "h3_qkv_nrs_hs_writer.cpp": _QKV_NRS_HS_WRITER_CPP,
    "h3_qwen_gqa_reader.cpp": _QWEN_GQA_READER_CPP,
    "h3_qwen_gqa_compute.cpp": _QWEN_GQA_COMPUTE_CPP,
    "h3_qwen_gqa_writer.cpp": _QWEN_GQA_WRITER_CPP,
    "h3_gelu_tanh_reader.cpp": _GELU_TANH_READER_CPP,
    "h3_gelu_tanh_compute.cpp": _GELU_TANH_COMPUTE_CPP,
    "h3_gelu_tanh_writer.cpp": _GELU_TANH_WRITER_CPP,
}


def ensure_kernel_files(kernel_dir: str = DEFAULT_KERNEL_DIR) -> dict[str, str]:
    """Materialize Blackhole C++ kernel sources on disk (idempotent)."""
    os.makedirs(kernel_dir, exist_ok=True)
    paths = {}
    for fname, src in _KERNEL_SOURCES.items():
        fpath = os.path.join(kernel_dir, fname)
        if not os.path.exists(fpath) or open(fpath, "r", encoding="utf-8").read() != src:
            with open(fpath, "w", encoding="utf-8") as fh:
                fh.write(src)
        paths[fname] = fpath
    return paths


def _tile_bytes(dtype) -> int:
    if dtype == ttnn.bfloat8_b:
        return BFP8_TILE_BYTES
    if dtype == ttnn.float32:
        return FP32_TILE_BYTES
    return BF16_TILE_BYTES


def _dev_addrs(t: ttnn.Tensor) -> list[int]:
    return [int(d.buffer_address()) for d in ttnn.get_device_tensors(t)]




def _stable_prog_hash(key: tuple) -> int:
    """Collision-free 64-bit deterministic hash for ttnn ProgramCache custom_program_hash."""
    return int.from_bytes(hashlib.blake2b(repr(key).encode("utf-8"), digest_size=8).digest(), "little")


def sparse_sdpa_geometry(
    s_logical: int,
    s_tensor: int,
    k_active: int,
    *,
    sq_blk_tiles: int | None = None,
    group_max: int | None = None,
) -> dict[str, int]:
    """Exact tile/chunk/super-chunk geometry for zero-copy S_pad grouped sparse SDPA (Sq=256/512, Sk=256/512)."""
    s_logical = int(s_logical)
    s_tensor = int(s_tensor)
    k_active = int(k_active)
    sq_req = SPARSE_Q_BLK_TILES if sq_blk_tiles is None else int(sq_blk_tiles)
    g_max = SPARSE_GROUP_MAX if group_max is None else int(group_max)
    tensor_st = s_tensor // TILE_SIZE
    valid_st_logical = (s_logical + TILE_SIZE - 1) // TILE_SIZE
    n_k = (valid_st_logical + SPARSE_BLK_TILES - 1) // SPARSE_BLK_TILES
    sq_chunk_t = sq_req if tensor_st >= sq_req else SPARSE_BLK_TILES
    q_per_group = sq_chunk_t // SPARSE_BLK_TILES
    q_num_chunks = (tensor_st + sq_chunk_t - 1) // sq_chunk_t
    last_valid_tiles = valid_st_logical - (n_k - 1) * SPARSE_BLK_TILES
    if g_max > 1 and (k_active % g_max) == 0:
        group = g_max
    elif k_active % SPARSE_GROUP_TWO == 0:
        group = SPARSE_GROUP_TWO
    else:
        group = 1
    sk_chunk_t = SPARSE_BLK_TILES * group
    k_num_super = k_active // group
    k_partial_col = s_logical % TILE_SIZE
    valid_skt_eff = (k_active - 1) * SPARSE_BLK_TILES + last_valid_tiles
    skt_eff = k_active * SPARSE_BLK_TILES
    unpadded_sk_eff = (k_active - 1) * SPARSE_BLK_TOKS + (s_logical - (n_k - 1) * SPARSE_BLK_TOKS)
    # sdpa_uses_lightweight_mask() in compute_streaming.hpp requires use_padded_mask=1 even when
    # valid_skt_eff == skt_eff if k_partial_col > 0 (e.g. s_logical=2022 inside S_pad=2048)!
    use_lw_mask = 1 if (valid_skt_eff < skt_eff or k_partial_col > 0) else 0
    use_padded_mask = use_lw_mask
    return {
        "tensor_st": tensor_st,
        "valid_st_logical": valid_st_logical,
        "n_k": n_k,
        "sq_chunk_t": sq_chunk_t,
        "q_per_group": q_per_group,
        "q_num_chunks": q_num_chunks,
        "last_valid_tiles": last_valid_tiles,
        "group": group,
        "sk_chunk_t": sk_chunk_t,
        "k_num_super": k_num_super,
        "k_partial_col": k_partial_col,
        "valid_skt_eff": valid_skt_eff,
        "skt_eff": skt_eff,
        "unpadded_sk_eff": unpadded_sk_eff,
        "use_padded_mask": use_padded_mask,
        "use_lw_mask": use_lw_mask,
    }


def build_multiref_route_plan(
    s_logical: int,
    s_tensor: int,
    *,
    kinds: list[tuple[int, int, str]] | None = None,
    mod_segments: list[tuple[int, int, int]] | None = None,
    ref_meta: list[dict] | None = None,
    k_override: int | None = None,
    is_hi: bool = False,
    sq_blk_tiles: int | None = None,
    group_max: int | None = None,
    tp4_fast: bool = False,
) -> dict:
    """Build hierarchical multi-ref sparse routing descriptor for t2va / fl2va / full max-load ref2va.

    Zero prefix truncation: parses exact [text], [ref_images 1..9], [ref_videos 1..3],
    [ref_audios], [audio], [video] boundaries into 256-token KV chunk ranges with 512-token
    grouped Q chunks (dual-256 max scoring) and auto-scaled K_active (up to SPARSE_MAX_CHUNKS=1024).
    """
    s_logical = int(s_logical)
    s_tensor = int(s_tensor)
    tensor_st = s_tensor // TILE_SIZE
    valid_st_logical = (s_logical + TILE_SIZE - 1) // TILE_SIZE
    sq_req = SPARSE_Q_BLK_TILES if sq_blk_tiles is None else int(sq_blk_tiles)
    g_max = SPARSE_GROUP_MAX if group_max is None else int(group_max)
    n_k = (valid_st_logical + SPARSE_BLK_TILES - 1) // SPARSE_BLK_TILES
    sq_chunk_t = sq_req if tensor_st >= sq_req else SPARSE_BLK_TILES
    q_per_group = sq_chunk_t // SPARSE_BLK_TILES
    q_num_chunks = (tensor_st + sq_chunk_t - 1) // sq_chunk_t
    max_k = max(1, n_k - 1)

    if k_override is not None:
        k_early = k_mid = int(k_override)
    elif n_k <= SPARSE_TIER_MED_NK:
        if is_hi:
            k_early = k_mid = SPARSE_K_HI_FL2VA
        elif tp4_fast:
            k_early = SPARSE_K_EARLY_FL2VA_TP4
            k_mid = SPARSE_K_MID_FL2VA_TP4
        else:
            k_early = SPARSE_K_EARLY_FL2VA
            k_mid = SPARSE_K_MID_FL2VA
    elif n_k <= SPARSE_TIER_MAX_NK:
        k_early = SPARSE_K_HI_MED if is_hi else SPARSE_K_EARLY_MED
        k_mid = SPARSE_K_HI_MED if is_hi else SPARSE_K_MID_MED
    else:
        k_early = SPARSE_K_HI_MAX if is_hi else SPARSE_K_EARLY_MAX
        k_mid = SPARSE_K_HI_MAX if is_hi else SPARSE_K_MID_MAX

    raw_segs: list[tuple[int, int, int, int]] = []
    if ref_meta:
        for item in ref_meta:
            a, b, role = int(item["start"]), int(item["end"]), str(item["role"])
            if role == "text":
                raw_segs.append((a, b, SEG_TEXT, 0))
            elif role == "audio":
                raw_segs.append((a, b, SEG_AUDIO, 1))
            elif role == "ref_audio":
                raw_segs.append((a, b, SEG_AUDIO, 0))
            elif role in ("cond", "ref_image"):
                raw_segs.append((a, b, SEG_REF_IMG, 0))
            elif role == "ref_video":
                raw_segs.append((a, b, SEG_REF_VID, int(item.get("latent_t", 1))))
            elif role == "video":
                raw_segs.append((a, b, SEG_TARGET_VID, 0))
    elif kinds:
        for a, b, kind in kinds:
            a_i, b_i, k_s = int(a), int(b), str(kind)
            if k_s == "text":
                raw_segs.append((a_i, b_i, SEG_TEXT, 0))
            elif k_s == "audio":
                raw_segs.append((a_i, b_i, SEG_AUDIO, 1))
            elif k_s == "ref_audio":
                raw_segs.append((a_i, b_i, SEG_AUDIO, 0))
            elif k_s == "cond":
                raw_segs.append((a_i, b_i, SEG_REF_IMG, 0))
            elif k_s == "ref_img":
                stype = SEG_REF_VID if (b_i - a_i) > REF_VID_TOK_THRESHOLD else SEG_REF_IMG
                raw_segs.append((a_i, b_i, stype, 0))
            elif k_s == "video":
                raw_segs.append((a_i, b_i, SEG_TARGET_VID, 0))
    else:
        v_start = int(mod_segments[-1][0]) if mod_segments else 0
        if v_start > 0:
            pref_type = SEG_AUDIO if v_start <= SPARSE_FALLBACK_PREF_BLKS * SPARSE_BLK_TOKS else SEG_TEXT
            raw_segs.append((0, v_start, pref_type, 1 if pref_type == SEG_AUDIO else 0))
        raw_segs.append((v_start, s_logical, SEG_TARGET_VID, 0))

    segs: list[tuple[int, int, int, int]] = []
    v_c0, v_c1 = 0, max_k
    total_img_chunks = 0
    n_img_segs = 0
    n_vid_segs = 0
    for a, b, stype, aux in raw_segs:
        c0 = a // SPARSE_BLK_TOKS
        c1 = (b + SPARSE_BLK_TOKS - 1) // SPARSE_BLK_TOKS
        if stype == SEG_TARGET_VID:
            v_c0 = min(max_k, c0)
            v_c1 = min(n_k, max(v_c0 + 1, c1))
            continue
        c0_cl = min(max_k, c0)
        c1_cl = min(max_k, c1)
        if c1_cl <= c0_cl:
            continue
        if len(segs) < SPARSE_MAX_ROUTE_SEGS:
            segs.append((c0_cl, c1_cl, stype, aux))
            if stype == SEG_REF_IMG:
                total_img_chunks += c1_cl - c0_cl
                n_img_segs += 1
            elif stype == SEG_REF_VID:
                n_vid_segs += 1

    if total_img_chunks <= REF_IMG_FORCE_ALL_MAX_CHUNKS:
        img_quota = 0
    elif n_img_segs < REF_IMG_MANY_THRESH:
        img_quota = REF_IMG_MED_QUOTA
    else:
        img_quota = REF_IMG_MIN_QUOTA
    if img_quota > 0 and n_img_segs >= REF_IMG_HERO_PRIORITY_MIN_IMGS:
        for si, (c0_s, c1_s, st_s, _aux_s) in enumerate(segs):
            if st_s == SEG_TEXT:
                segs[si] = (c0_s, c1_s, st_s, TEXT_HEAD_FORCE_HERO)
                break
        for si, (c0_s, c1_s, st_s, _aux_s) in enumerate(segs):
            if st_s == SEG_REF_IMG:
                segs[si] = (c0_s, c1_s, st_s, max(img_quota, REF_IMG_HERO_QUOTA))
                break
    if k_override is None and n_img_segs >= REF_IMG_MANY_THRESH:
        k_early = max(k_early, SPARSE_K_HI_MAX if is_hi else SPARSE_K_EARLY_MAX)
        k_mid = max(k_mid, SPARSE_K_HI_MAX if is_hi else SPARSE_K_MID_MAX)
    elif k_override is None and tp4_fast and not is_hi and (n_vid_segs > 0 or img_quota > 0):
        k_early = max(k_early, SPARSE_K_EARLY_FL2VA)
        k_mid = max(k_mid, SPARSE_K_MID_FL2VA)

    vid_win = REF_VID_WINDOW_SINGLE if n_vid_segs <= 1 else REF_VID_WINDOW_MULTI
    f_lo, f_hi = SPARSE_FRAME_STRIDE_HD_K if s_logical >= SPARSE_HD_SEQ_THRESH_K else SPARSE_FRAME_STRIDE_SD_K

    return {
        "s_logical": s_logical,
        "s_tensor": s_tensor,
        "n_k": n_k,
        "sq_blk_tiles": sq_req,
        "group_max": g_max,
        "sq_chunk_t": sq_chunk_t,
        "q_per_group": q_per_group,
        "q_num_chunks": q_num_chunks,
        "k_early": k_early,
        "k_mid": k_mid,
        "v_c0": v_c0,
        "v_c1": v_c1,
        "segs": segs,
        "n_img_segs": n_img_segs,
        "n_vid_segs": n_vid_segs,
        "img_quota": img_quota,
        "vid_win": vid_win,
        "text_tail_force": TEXT_TAIL_FORCE_DEFAULT,
        "f_lo": f_lo,
        "f_hi": f_hi,
    }


def _bf16_ord_list(row: torch.Tensor, max_k: int) -> list[int]:
    u = row[:max_k].to(torch.bfloat16).contiguous().view(torch.uint16).to(torch.int32).tolist()
    return [~(x & 0x7FFF) if (x & 0x8000) else x for x in u]


def adaptive_k_min_for_plan(plan: dict, k_active: int) -> int:
    """Choose safe minimum chunk floor k_min for adaptive-K sparse SDPA (never starves multi-ref or 243f long-seq)."""
    n_k = int(plan["n_k"])
    n_imgs = int(plan.get("n_img_segs", 0))
    n_vids = int(plan.get("n_vid_segs", 0))
    img_q = int(plan.get("img_quota", 0))
    if n_imgs >= REF_IMG_MANY_THRESH or n_k > SPARSE_TIER_MAX_NK:
        floor_k = SPARSE_ADAPTIVE_K_MIN_MAX
    elif img_q > 0 or n_vids > 0 or n_k > SPARSE_TIER_MED_NK:
        floor_k = SPARSE_ADAPTIVE_K_MIN_MED
    else:
        floor_k = SPARSE_ADAPTIVE_K_MIN_FL2VA
    return min(int(k_active), floor_k)


def adaptive_delta_logit_for_plan(plan: dict, default_delta: float = SPARSE_ADAPTIVE_DELTA_LOGIT) -> float:
    """Use tighter 1.5-logit adaptive pruning on fl2va tier while preserving full 2.0-logit safety on ref2va/multi-ref."""
    n_k = int(plan["n_k"])
    n_imgs = int(plan.get("n_img_segs", 0))
    n_vids = int(plan.get("n_vid_segs", 0))
    img_q = int(plan.get("img_quota", 0))
    if n_imgs >= REF_IMG_MANY_THRESH or img_q > 0 or n_vids > 0 or n_k > SPARSE_TIER_MED_NK:
        return float(default_delta)
    return float(SPARSE_ADAPTIVE_DELTA_LOGIT_FL2VA)


def _ord_to_f32(o: int) -> float:
    u = ((~o) & 0x7FFF) | 0x8000 if o < 0 else (o & 0x7FFF)
    return struct.unpack("<f", struct.pack("<I", u << 16))[0]


def _f32_to_ord(f: float) -> int:
    u = (struct.unpack("<I", struct.pack("<f", float(f)))[0] >> 16) & 0xFFFF
    return (~(u & 0x7FFF)) if (u & 0x8000) else u


def simulate_multiref_route_row(
    scores_in: torch.Tensor,
    q_group_idx: int,
    plan: dict,
    k_active: int,
    *,
    adaptive_k_min: int | None = None,
    adaptive_delta_raw: float | None = None,
    k_group: int = 1,
) -> list[int]:
    """Exact bit-for-bit Python mirror of h3_topk_multiref_router.cpp for one (head, q_group_idx) row.

    Accepts either a 1D score vector [n_k] (uses same row for q0/q1) or a 2D [n_k, n_k] score matrix.
    """
    n_k = int(plan["n_k"])
    max_k = n_k - 1
    budget = int(k_active) - 1
    q_per_group = int(plan.get("q_per_group", 1))
    q0_raw = int(q_group_idx) * q_per_group
    q0 = q0_raw if q0_raw < n_k else max_k
    q1_raw = q0_raw + q_per_group - 1
    q1 = q1_raw if q1_raw < n_k else max_k
    v_c0, v_c1 = int(plan["v_c0"]), int(plan["v_c1"])
    v_span = max(1, v_c1 - v_c0)
    img_quota = int(plan["img_quota"])
    vid_win = int(plan["vid_win"])
    text_tail = int(plan["text_tail_force"])
    f_lo, f_hi = int(plan["f_lo"]), int(plan["f_hi"])

    if scores_in.ndim == 2:
        o0 = _bf16_ord_list(scores_in[q0], max_k)
        if q_per_group == 2 and q1 != q0:
            o1 = _bf16_ord_list(scores_in[q1], max_k)
            max0 = _ord_to_f32(max(o0)) if o0 else 0.0
            max1 = _ord_to_f32(max(o1)) if o1 else 0.0
            sc = [
                _f32_to_ord(max(_ord_to_f32(a) - max0, _ord_to_f32(b) - max1))
                for a, b in zip(o0, o1)
            ]
        else:
            sc = o0
    else:
        sc = _bf16_ord_list(scores_in, max_k)

    forced = [False] * max_k
    out: list[int] = []

    def force_one(idx: int) -> None:
        if 0 <= idx < max_k and not forced[idx] and len(out) < budget:
            forced[idx] = True
            out.append(idx)

    def pick_top(c0: int, c1: int, want: int) -> None:
        avail = budget - len(out)
        need = min(want, avail, 8)
        if need <= 0 or c0 >= c1:
            return
        lv: list[int] = []
        li: list[int] = []
        min_v = -32768
        min_pos = 0
        for k in range(c0, min(c1, max_k)):
            if forced[k]:
                continue
            v = sc[k]
            if len(lv) < need:
                lv.append(v)
                li.append(k)
                if len(lv) == need:
                    min_v, min_pos = lv[0], 0
                    for j in range(1, need):
                        if lv[j] < min_v:
                            min_v, min_pos = lv[j], j
            elif v > min_v:
                lv[min_pos] = v
                li[min_pos] = k
                min_v, min_pos = lv[0], 0
                for j in range(1, need):
                    if lv[j] < min_v:
                        min_v, min_pos = lv[j], j
        for idx in li:
            force_one(idx)

    for c0, c1, stype, aux in plan["segs"]:
        ce = min(int(c1), max_k)
        c0 = int(c0)
        if c0 >= ce:
            continue
        slen = ce - c0
        if stype == SEG_TEXT:
            if slen <= TEXT_FORCE_ALL_MAX_CHUNKS:
                for k in range(c0, ce):
                    force_one(k)
            else:
                head_n = aux if aux > 0 else 1
                h_end = min(c0 + head_n, ce)
                for k in range(c0, h_end):
                    force_one(k)
                t0 = max(h_end, ce - text_tail)
                for k in range(t0, ce):
                    force_one(k)
                if t0 > h_end:
                    pick_top(h_end, t0, TEXT_MID_TOP_K)
        elif stype == SEG_AUDIO:
            if aux != 0 or slen <= 2:
                for k in range(c0, ce):
                    force_one(k)
            else:
                force_one(c0)
                force_one(ce - 1)
        elif stype == SEG_REF_IMG:
            seg_q = aux if aux > 0 else img_quota
            if seg_q == 0 or slen <= seg_q:
                for k in range(c0, ce):
                    force_one(k)
            else:
                pick_top(c0, ce, seg_q)
        elif stype == SEG_REF_VID:
            if v_c0 <= q0 < v_c1:
                r_ctr = c0 + ((q0 - v_c0) * slen) // v_span
            elif c0 <= q0 < ce:
                r_ctr = q0
            else:
                r_ctr = c0
            r_ctr = min(ce - 1, r_ctr)
            force_one(r_ctr)
            if vid_win >= 2 and r_ctr + 1 < ce:
                force_one(r_ctr + 1)
            if vid_win >= 3 and r_ctr > c0:
                force_one(r_ctr - 1)
            if q_per_group == 2 and q1 != q0 and v_c0 <= q1 < v_c1:
                r_ctr1 = min(ce - 1, c0 + ((q1 - v_c0) * slen) // v_span)
                force_one(r_ctr1)
            pick_top(c0, ce, 1)

    for q_cur in ((q0, q1) if (q_per_group == 2 and q1 != q0) else (q0,)):
        for off in (-f_hi, -f_lo, -1, 0, 1, f_lo, f_hi):
            c = max(0, min(max_k - 1, q_cur + off))
            force_one(c)

    need = budget - len(out)
    if need > 0:
        tv: list[int] = []
        ti: list[int] = []
        min_v = -32768
        min_pos = 0
        for k in range(max_k):
            if forced[k]:
                continue
            v = sc[k]
            if len(tv) < need:
                tv.append(v)
                ti.append(k)
                if len(tv) == need:
                    min_v, min_pos = tv[0], 0
                    for j in range(1, need):
                        if tv[j] < min_v:
                            min_v, min_pos = tv[j], j
            elif v > min_v:
                tv[min_pos] = v
                ti[min_pos] = k
                min_v, min_pos = tv[0], 0
                for j in range(1, need):
                    if tv[j] < min_v:
                        min_v, min_pos = tv[j], j
        if adaptive_k_min is not None and adaptive_delta_raw is not None:
            max_ord = max(sc) if sc else -32768
            thresh_ord = _f32_to_ord(_ord_to_f32(max_ord) - float(adaptive_delta_raw))
            above = [idx for v_i, idx in zip(tv, ti) if v_i >= thresh_ord]
            k_min_c = max(2, min(int(k_active), int(adaptive_k_min)))
            min_target = max(1, k_min_c - 1)
            if len(out) + len(above) >= min_target:
                for idx in above:
                    forced[idx] = True
                    out.append(idx)
            else:
                want_extra = min(len(ti), min_target - len(out))
                ranked = sorted(zip(tv, ti), key=lambda p: p[0], reverse=True)
                for _v, idx in ranked[:want_extra]:
                    forced[idx] = True
                    out.append(idx)
            kg = max(1, int(k_group))
            if kg > 1:
                while ((len(out) + 1) % kg) != 0 and len(out) < budget:
                    best_k = -1
                    best_v = -32768
                    for k_i in range(max_k):
                        if not forced[k_i] and (best_k < 0 or sc[k_i] > best_v):
                            best_v = sc[k_i]
                            best_k = k_i
                    if best_k < 0:
                        break
                    forced[best_k] = True
                    out.append(best_k)
        else:
            out.extend(ti)
    out.append(max_k)
    return out




def plan_rle_row_mcast(
    per_core_summary: list[tuple[int, int, int, int]],
    nx: int,
    ny: int,
) -> dict[str, int] | None:
    """Find largest contiguous core-row band [y0..y1] where every core has n_runs==1 and identical seg."""
    row_seg: list[int | None] = [None] * ny
    grid_map = {(int(x), int(y)): (int(nr), int(seg)) for x, y, nr, seg in per_core_summary}
    for y in range(ny):
        seg0 = None
        pure = True
        for x in range(nx):
            nr, seg = grid_map.get((x, y), (0, -1))
            if nr != 1:
                pure = False
                break
            if seg0 is None:
                seg0 = seg
            elif seg != seg0:
                pure = False
                break
        if pure and seg0 is not None:
            row_seg[y] = seg0
    best: dict[str, int] | None = None
    y = 0
    while y < ny:
        if row_seg[y] is None:
            y += 1
            continue
        seg = row_seg[y]
        y0 = y
        while y + 1 < ny and row_seg[y + 1] == seg:
            y += 1
        y1 = y
        nrows = y1 - y0 + 1
        if nrows >= ACMRMS_MCAST_MIN_ROWS:
            cand = {"y0": y0, "y1": y1, "seg": int(seg), "num_rx": nrows * nx - 1}
            if best is None or cand["num_rx"] > best["num_rx"]:
                best = cand
        y += 1
    return best


BH_DEFAULT_NCORES = 110


class H3BlackholeKernels:
    """Cached MeshProgramDescriptor builders & RLE segment dispatch for TP=2/TP=4 Blackhole MiniMax H3."""

    ncores: int = BH_DEFAULT_NCORES

    def __init__(self, mesh, dim: int, eps: float = DEFAULT_EPS, kernel_dir: str = DEFAULT_KERNEL_DIR):
        self.mesh = mesh
        self.dim = dim
        self.eps = eps
        self.paths = ensure_kernel_files(kernel_dir)
        grid = mesh.compute_with_storage_grid_size()
        self.nx = grid.x
        self.ny = grid.y
        self.ncores = self.nx * self.ny
        self.core_grid = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.nx - 1, self.ny - 1))]
        )
        self.mesh_cols = int(mesh.shape[1])
        self.sc_dev = ttnn.from_torch(
            torch.full((1, 1, TILE_SIZE, TILE_SIZE), 1.0 / float(dim), dtype=torch.float32),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self.eps_dev = ttnn.from_torch(
            torch.full((1, 1, TILE_SIZE, TILE_SIZE), float(eps), dtype=torch.float32),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self.sc_pool256_dev = ttnn.from_torch(
            torch.full((1, 1, TILE_SIZE, TILE_SIZE), 1.0 / float(SPARSE_BLK_TOKS), dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self._sc_head_devs: dict[int, ttnn.Tensor] = {}
        self._rt_tiles: dict[int, list] = {}
        self._meta_cache: dict[tuple, tuple] = {}
        self._mcast_rle_cache: dict[int, tuple[list, list] | None] = {}

    def _tile_rt(self, total_tiles: int) -> list:
        rt = self._rt_tiles.get(total_tiles)
        if rt is None:
            base, rem = divmod(total_tiles, self.ncores)
            rt, cur = [], 0
            for y in range(self.ny):
                for x in range(self.nx):
                    nt = base + (1 if (y * self.nx + x) < rem else 0)
                    rt.append((ttnn.CoreCoord(x, y), [cur, nt]))
                    cur += nt
            self._rt_tiles[total_tiles] = rt
        return rt

    def build_rle_rt(self, tmap_host: torch.Tensor) -> tuple[list, list]:
        """Build per-device per-core fixed-length RLE runtime_args from tmap_host [tp, num_tile_rows]."""
        tp = int(tmap_host.shape[0])
        st = int(tmap_host.shape[1])
        base, rem = divmod(st, self.ncores)
        per_dev_rle = []
        per_dev_writer = []
        max_runs = RLE_MIN_PAD_RUNS
        for d in range(tp):
            row_ids = [int(v) for v in tmap_host[d].tolist()]
            rt_rle, rt_w, cur = [], [], 0
            for y in range(self.ny):
                for x in range(self.nx):
                    nr = base + (1 if (y * self.nx + x) < rem else 0)
                    r_start, r_end = cur, cur + nr
                    cur = r_end
                    runs: list[int] = []
                    if nr > 0:
                        seg_cur = row_ids[r_start]
                        for r in range(r_start + 1, r_end):
                            if row_ids[r] != seg_cur:
                                runs.extend([seg_cur, r])
                                seg_cur = row_ids[r]
                        runs.extend([seg_cur, r_end])
                    n_runs = len(runs) // DOUBLE_BUF
                    if n_runs > max_runs:
                        max_runs = n_runs
                    rt_rle.append((ttnn.CoreCoord(x, y), [r_start, r_end, n_runs] + runs))
                    rt_w.append((ttnn.CoreCoord(x, y), [r_start, r_end]))
            per_dev_rle.append(rt_rle)
            per_dev_writer.append(rt_w)
        # Pad every core's runtime_args to fixed length so tt-metal's ProgramCache never hits
        # "Index K is larger than runtime args size N" when a new prompt shifts segment runs at the same S_pad.
        target_len = 3 + max_runs * DOUBLE_BUF
        for rt_rle in per_dev_rle:
            for _coord, args in rt_rle:
                pad = target_len - len(args)
                if pad > 0:
                    args.extend([0] * pad)
        return per_dev_rle, per_dev_writer

    def _empty_like_or_new(self, ref: ttnn.Tensor, dtype) -> ttnn.Tensor:
        if getattr(ref, "dtype", None) == dtype and hasattr(ttnn, "empty_like"):
            return ttnn.empty_like(ref)
        return ttnn.empty(
            tuple(ref.shape),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def _get_mcast_rle(self, per_dev_rle: list) -> tuple[list, list] | None:
        key = id(per_dev_rle)
        if key in self._mcast_rle_cache:
            return self._mcast_rle_cache[key]
        if not hasattr(self.mesh, "worker_core_from_logical_core"):
            return None
        per_dev_mc_rle: list = []
        per_dev_mc_args: list[list[int]] = []
        any_mcast = False
        for d_rt in per_dev_rle:
            summary = []
            for coord, args in d_rt:
                nr = int(args[2])
                seg0 = int(args[3]) if nr >= 1 else -1
                summary.append((int(coord.x), int(coord.y), nr, seg0))
            mc = plan_rle_row_mcast(summary, self.nx, self.ny)
            mc_rt = []
            if mc is not None:
                any_mcast = True
                y0, y1, num_rx = mc["y0"], mc["y1"], mc["num_rx"]
                c0 = self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(0, y0))
                c1 = self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(self.nx - 1, y1))
                per_dev_mc_args.append([int(c0.x), int(c0.y), int(c1.x), int(c1.y), int(num_rx)])
                for coord, args in d_rt:
                    cx, cy = int(coord.x), int(coord.y)
                    nr = int(args[2])
                    if cy == y0 and cx == 0:
                        role = 1
                    elif y0 <= cy <= y1:
                        role = 2
                    else:
                        role = 0
                    new_args = list(args)
                    pos = 3 + 2 * nr
                    if pos < len(new_args):
                        new_args[pos] = role
                    else:
                        new_args.append(role)
                    mc_rt.append((coord, new_args))
            else:
                per_dev_mc_args.append([0, 0, 0, 0, 0])
                for coord, args in d_rt:
                    mc_rt.append((coord, list(args) + [0]))
            max_len = max(len(a) for _, a in mc_rt)
            for _c, a in mc_rt:
                if len(a) < max_len:
                    a.extend([0] * (max_len - len(a)))
            per_dev_mc_rle.append(mc_rt)
        res = (per_dev_mc_rle, per_dev_mc_args) if any_mcast else None
        if len(self._mcast_rle_cache) > 16:
            self._mcast_rle_cache.clear()
        self._mcast_rle_cache[key] = res
        return res

    def _cb(self, idx: int, fmt, page: int, pages: int) -> ttnn.CBDescriptor:
        return ttnn.CBDescriptor(
            total_size=page * pages,
            core_ranges=self.core_grid,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)],
        )

    def v_split_bfp8(self, v_4d: ttnn.Tensor, num_heads: int) -> ttnn.Tensor:
        """Fused [1, 1, S, D] BF16 -> [1, num_heads, S, D/num_heads] BFP8 (SPMD across TP=2 mesh)."""
        seq_len = int(v_4d.shape[-2])
        dim = int(v_4d.shape[-1])
        hd = dim // num_heads
        st = (seq_len + TILE_SIZE - 1) // TILE_SIZE
        hd_t = hd // TILE_SIZE
        w_t = dim // TILE_SIZE
        rt = self._tile_rt(st * w_t)

        out = ttnn.empty(
            (1, num_heads, seq_len, hd),
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        key = ("v", st, w_t, hd_t)
        cached = self._meta_cache.get(key)
        if cached is None:
            r_ct = [V_CB_IN, st, hd_t, w_t, V_SPLIT_CHUNK] + ttnn.TensorAccessorArgs(v_4d).get_compile_time_args()
            w_ct = [V_CB_OUT, st, hd_t, w_t, V_SPLIT_CHUNK] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
            c_ct = [V_CB_IN, V_CB_OUT, V_SPLIT_CHUNK]
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_v_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=c_ct,
                runtime_args=rt,
                common_runtime_args=[],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.LoFi,
                    math_approx_mode=False,
                    fp32_dest_acc_en=False,
                    dst_full_sync_en=False,
                ),
            )
            cbs = [
                self._cb(V_CB_IN, ttnn.bfloat16, BF16_TILE_BYTES, V_SPLIT_CHUNK * DOUBLE_BUF),
                self._cb(V_CB_OUT, ttnn.bfloat8_b, BFP8_TILE_BYTES, V_SPLIT_CHUNK * DOUBLE_BUF),
            ]
            prog_hash = _stable_prog_hash(("vsplit_v2", st, w_t, hd_t, V_SPLIT_CHUNK))
            cached = (r_ct, w_ct, comp, cbs, prog_hash)
            self._meta_cache[key] = cached
        r_ct, w_ct, comp, cbs, prog_hash = cached
        v_addrs = _dev_addrs(v_4d)
        o_addrs = _dev_addrs(out)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader_d = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_v_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=r_ct,
                runtime_args=rt,
                common_runtime_args=[v_addrs[d]],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer_d = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_v_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=w_ct,
                runtime_args=rt,
                common_runtime_args=[o_addrs[d]],
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader_d, writer_d, comp], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        return ttnn.generic_op([v_4d, out], mpd)

    def addcmul_tilerow(
        self,
        x_sp: ttnn.Tensor,
        p_sp: ttnn.Tensor,
        dg_tbl: ttnn.Tensor,
        rle_pair: tuple[list, list],
        *,
        g_off: int = 0,
    ) -> ttnn.Tensor:
        """1-pass DST-reuse row-coalesced out = x_sp + p_sp * dg_tbl[seg(r)] (0.93ms on dim=3 W_t=42!)."""
        per_dev_rle, per_dev_w = rle_pair
        seq_len = int(x_sp.shape[-2])
        dim = int(x_sp.shape[-1])
        st = (seq_len + TILE_SIZE - 1) // TILE_SIZE
        w_t = dim // TILE_SIZE
        batch = next((b for b in ACM_BATCH_CANDIDATES if (w_t % b) == 0), 1)
        p_dt = p_sp.dtype
        p_tb = _tile_bytes(p_dt)
        p_bit = 1 if p_dt == ttnn.bfloat8_b else 0
        pad_runs = (len(per_dev_rle[0][0][1]) - 3) // DOUBLE_BUF

        out = self._empty_like_or_new(x_sp, ttnn.bfloat16)
        key = ("acm_1p_v2", pad_runs, st, w_t, p_bit, batch)
        cached = self._meta_cache.get(key)
        if cached is None:
            r_ct = (
                [ACM_CB_X, ACM_CB_P, ACM_CB_G, w_t, batch]
                + ttnn.TensorAccessorArgs(x_sp).get_compile_time_args()
                + ttnn.TensorAccessorArgs(p_sp).get_compile_time_args()
                + ttnn.TensorAccessorArgs(dg_tbl).get_compile_time_args()
            )
            w_ct = [ACM_CB_OUT, w_t, batch] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
            c_ct = [ACM_CB_X, ACM_CB_P, ACM_CB_G, ACM_CB_OUT, w_t, batch]
            stream_pages = DOUBLE_BUF * batch
            cbs = [
                self._cb(ACM_CB_X, ttnn.bfloat16, BF16_TILE_BYTES, stream_pages),
                self._cb(ACM_CB_P, p_dt, p_tb, stream_pages),
                self._cb(ACM_CB_G, ttnn.bfloat16, BF16_TILE_BYTES, w_t),
                self._cb(ACM_CB_OUT, ttnn.bfloat16, BF16_TILE_BYTES, stream_pages),
            ]
            prog_hash = _stable_prog_hash(key)
            cached = (r_ct, w_ct, c_ct, cbs, prog_hash)
            self._meta_cache[key] = cached
        r_ct, w_ct, c_ct, cbs, prog_hash = cached

        x_addrs, p_addrs, g_addrs, o_addrs = _dev_addrs(x_sp), _dev_addrs(p_sp), _dev_addrs(dg_tbl), _dev_addrs(out)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_acm_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=r_ct,
                runtime_args=per_dev_rle[d],
                common_runtime_args=[x_addrs[d], p_addrs[d], g_addrs[d], int(g_off)],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_acm_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=w_ct,
                runtime_args=per_dev_w[d],
                common_runtime_args=[o_addrs[d]],
                config=ttnn.WriterConfigDescriptor(),
            )
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_acm_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=c_ct,
                runtime_args=per_dev_rle[d],
                common_runtime_args=[],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    math_approx_mode=False,
                    fp32_dest_acc_en=False,
                    dst_full_sync_en=False,
                ),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        return ttnn.generic_op([x_sp, p_sp, dg_tbl, out], mpd)

    def addcmul_rmsnorm_tilerow(
        self,
        x_sp: ttnn.Tensor,
        p_sp: ttnn.Tensor,
        dg_tbl: ttnn.Tensor,
        dw_tbl: ttnn.Tensor,
        db_tbl: ttnn.Tensor,
        rle_pair: tuple[list, list],
        out_dtype,
        *,
        g_off: int = 0,
        w_off: int = 0,
        b_off: int = 0,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Fused addcmul + Full-FP32 RMSNorm + AdaLN keeping x_new, dg, dw in L1 SRAM (p_sp BF16 or BFP8!)."""
        per_dev_rle, per_dev_w = rle_pair
        seq_len = int(x_sp.shape[-2])
        dim = int(x_sp.shape[-1])
        st = (seq_len + TILE_SIZE - 1) // TILE_SIZE
        w_t = dim // TILE_SIZE
        p_dt = p_sp.dtype
        p_tb = _tile_bytes(p_dt)
        out_tb = _tile_bytes(out_dtype)

        out_x = self._empty_like_or_new(x_sp, ttnn.bfloat16)
        out_h = self._empty_like_or_new(p_sp if p_sp.dtype == out_dtype else x_sp, out_dtype)
        p_bit = 1 if p_dt == ttnn.bfloat8_b else 0
        o_bit = 1 if out_dtype == ttnn.bfloat8_b else 0
        pin_t = (
            (min(w_t, FUSED_PIN_DB_TILES) // FUSED_BATCH) * FUSED_BATCH
            if (
                p_bit == 1
                and o_bit == 1
                and w_t <= FUSED_PIN_MAX_WT
                and (w_t % FUSED_BATCH) == 0
                and st >= DOUBLE_BUF * self.ncores
            )
            else 0
        )
        mc_info = (
            self._get_mcast_rle(per_dev_rle)
            if (pin_t > 0 and os.environ.get("H3_ACMRMS_MCAST", "1").strip() != "0")
            else None
        )
        use_mcast = 1 if mc_info is not None else 0
        io_pages = FUSED_IO_PAGES
        cb_b_pages = pin_t if pin_t > 0 else io_pages
        if pin_t > 0 and use_mcast:
            r_src = self.paths["h3_acmrms_pin_mcast_reader.cpp"]
        elif pin_t > 0:
            r_src = self.paths["h3_acmrms_pin_reader.cpp"]
        else:
            r_src = self.paths["h3_acmrms_reader.cpp"]
        c_src = self.paths["h3_acmrms_pin_compute.cpp" if pin_t > 0 else "h3_acmrms_compute.cpp"]
        rle_use = mc_info[0] if use_mcast else per_dev_rle
        pad_runs = (len(rle_use[0][0][1]) - 3) // DOUBLE_BUF
        key = ("acmrms", pad_runs, st, w_t, p_bit, o_bit, pin_t, use_mcast)
        cached = self._meta_cache.get(key)
        if cached is None:
            r_ct_head = [
                FUSED_CB_G, FUSED_CB_W, FUSED_CB_B, FUSED_CB_X, FUSED_CB_P, FUSED_CB_SC, FUSED_CB_EPS,
                w_t, FUSED_BATCH,
            ]
            if pin_t > 0:
                r_ct_head.append(pin_t)
            r_ct = (
                r_ct_head
                + ttnn.TensorAccessorArgs(x_sp).get_compile_time_args()
                + ttnn.TensorAccessorArgs(p_sp).get_compile_time_args()
                + ttnn.TensorAccessorArgs(dg_tbl).get_compile_time_args()
                + ttnn.TensorAccessorArgs(dw_tbl).get_compile_time_args()
                + ttnn.TensorAccessorArgs(db_tbl).get_compile_time_args()
                + ttnn.TensorAccessorArgs(self.sc_dev).get_compile_time_args()
                + ttnn.TensorAccessorArgs(self.eps_dev).get_compile_time_args()
            )
            w_ct = (
                [FUSED_CB_OUT_X, FUSED_CB_OUT_H, w_t, FUSED_BATCH]
                + ttnn.TensorAccessorArgs(out_x).get_compile_time_args()
                + ttnn.TensorAccessorArgs(out_h).get_compile_time_args()
            )
            c_ct = [
                FUSED_CB_G, FUSED_CB_W, FUSED_CB_B, FUSED_CB_X, FUSED_CB_P, FUSED_CB_SC, FUSED_CB_EPS,
                FUSED_CB_RSTD, FUSED_CB_ACC, FUSED_CB_ACC2, FUSED_CB_TMP, FUSED_CB_NORM, FUSED_CB_XNEW,
                FUSED_CB_OUT_X, FUSED_CB_OUT_H, w_t, FUSED_BATCH,
            ]
            if pin_t > 0:
                c_ct.append(pin_t)
            cbs = [
                self._cb(FUSED_CB_G, ttnn.bfloat16, BF16_TILE_BYTES, w_t),
                self._cb(FUSED_CB_W, ttnn.bfloat16, BF16_TILE_BYTES, w_t),
                self._cb(FUSED_CB_B, ttnn.bfloat16, BF16_TILE_BYTES, cb_b_pages),
                self._cb(FUSED_CB_X, ttnn.bfloat16, BF16_TILE_BYTES, io_pages),
                self._cb(FUSED_CB_P, p_dt, p_tb, io_pages),
                self._cb(FUSED_CB_SC, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(FUSED_CB_EPS, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(FUSED_CB_RSTD, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(FUSED_CB_ACC, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(FUSED_CB_ACC2, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(FUSED_CB_TMP, ttnn.float32, FP32_TILE_BYTES, FUSED_BATCH),
                self._cb(FUSED_CB_NORM, ttnn.float32, FP32_TILE_BYTES, FUSED_BATCH),
                self._cb(FUSED_CB_XNEW, ttnn.bfloat16, BF16_TILE_BYTES, w_t),
                self._cb(FUSED_CB_OUT_X, ttnn.bfloat16, BF16_TILE_BYTES, io_pages),
                self._cb(FUSED_CB_OUT_H, out_dtype, out_tb, io_pages),
            ]
            prog_hash = _stable_prog_hash(("acmrms_v4", pad_runs, st, w_t, p_bit, o_bit, pin_t, use_mcast))
            comp_cfg = ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                dst_full_sync_en=False,
            )
            cached = (r_ct, w_ct, c_ct, cbs, prog_hash, r_src, c_src, comp_cfg)
            self._meta_cache[key] = cached
        r_ct, w_ct, c_ct, cbs, prog_hash, r_src, c_src, comp_cfg = cached

        x_addrs, p_addrs = _dev_addrs(x_sp), _dev_addrs(p_sp)
        g_addrs, w_addrs, b_addrs = _dev_addrs(dg_tbl), _dev_addrs(dw_tbl), _dev_addrs(db_tbl)
        sc_addrs, eps_addrs = _dev_addrs(self.sc_dev), _dev_addrs(self.eps_dev)
        ox_addrs, oh_addrs = _dev_addrs(out_x), _dev_addrs(out_h)
        sems = (
            [
                ttnn.SemaphoreDescriptor(
                    id=ACMRMS_MCAST_SEM_READY,
                    core_type=ttnn.CoreType.WORKER,
                    core_ranges=self.core_grid,
                    initial_value=0,
                ),
                ttnn.SemaphoreDescriptor(
                    id=ACMRMS_MCAST_SEM_DONE,
                    core_type=ttnn.CoreType.WORKER,
                    core_ranges=self.core_grid,
                    initial_value=0,
                ),
            ]
            if use_mcast
            else []
        )
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            c_args = [
                x_addrs[d], p_addrs[d], g_addrs[d], w_addrs[d], b_addrs[d], sc_addrs[d], eps_addrs[d],
                int(g_off), int(w_off), int(b_off),
            ]
            if use_mcast:
                c_args.extend(mc_info[1][d])
            reader = ttnn.KernelDescriptor(
                kernel_source=r_src,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=r_ct,
                runtime_args=rle_use[d],
                common_runtime_args=c_args,
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_acmrms_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=w_ct,
                runtime_args=per_dev_w[d],
                common_runtime_args=[ox_addrs[d], oh_addrs[d]],
                config=ttnn.WriterConfigDescriptor(),
            )
            comp = ttnn.KernelDescriptor(
                kernel_source=c_src,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=c_ct,
                runtime_args=rle_use[d],
                common_runtime_args=[],
                config=comp_cfg,
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=sems, cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog

        out_h_ret = ttnn.generic_op(
            [x_sp, p_sp, dg_tbl, dw_tbl, db_tbl, self.sc_dev, self.eps_dev, out_x, out_h],
            mpd,
        )
        return out_x, out_h_ret

    def addcmul_rmsnorm_tilerow_rm(
        self,
        x_sp: ttnn.Tensor,
        p_sp: ttnn.Tensor | None,
        mod_rm_dev: ttnn.Tensor,
        mix_rows_tt: ttnn.Tensor,
        rle_pair: tuple[list, list],
        out_dtype,
        *,
        g_base: int,
        w_base: int,
        b_base: int,
        eff_rows: int,
        n_mixed: int,
        skip_addcmul: bool = False,
    ) -> tuple[ttnn.Tensor | None, ttnn.Tensor]:
        """Direct ROW_MAJOR mod_dev fused addcmul + Full-FP32 RMSNorm + AdaLN (100% L1 db, zero _expand_mod_row!)."""
        per_dev_rle, per_dev_w = rle_pair
        seq_len = int(x_sp.shape[-2])
        dim = int(x_sp.shape[-1])
        st = (seq_len + TILE_SIZE - 1) // TILE_SIZE
        w_t = dim // TILE_SIZE
        skip_bit = 1 if skip_addcmul else 0
        p_ref = x_sp if (skip_addcmul or p_sp is None) else p_sp
        p_dt = p_ref.dtype
        p_tb = _tile_bytes(p_dt)
        out_tb = _tile_bytes(out_dtype)
        rm_bytes = dim * BF16_BYTES

        out_x = None if skip_addcmul else self._empty_like_or_new(x_sp, ttnn.bfloat16)
        out_x_ref = x_sp if skip_addcmul else out_x
        out_h = self._empty_like_or_new(p_ref if p_ref.dtype == out_dtype else x_sp, out_dtype)
        p_bit = 1 if p_dt == ttnn.bfloat8_b else 0
        o_bit = 1 if out_dtype == ttnn.bfloat8_b else 0
        pad_runs = (len(per_dev_rle[0][0][1]) - RLE_HDR_ARGS) // DOUBLE_BUF
        pin_b = w_t if skip_addcmul else (min(w_t, FUSED_PIN_DB_TILES) // FUSED_BATCH) * FUSED_BATCH
        key = ("acmrms_rm_v2", pad_runs, st, w_t, p_bit, o_bit, skip_bit, pin_b)
        cached = self._meta_cache.get(key)
        if cached is None:
            r_ct = (
                [
                    FUSED_CB_G, FUSED_CB_W, FUSED_CB_B, FUSED_CB_X, FUSED_CB_P, FUSED_CB_SC, FUSED_CB_EPS,
                    FUSED_CB_RM, FUSED_CB_MIX, w_t, FUSED_BATCH, skip_bit, pin_b,
                ]
                + ttnn.TensorAccessorArgs(x_sp).get_compile_time_args()
                + ttnn.TensorAccessorArgs(p_ref).get_compile_time_args()
                + ttnn.TensorAccessorArgs(mod_rm_dev).get_compile_time_args()
                + ttnn.TensorAccessorArgs(mix_rows_tt).get_compile_time_args()
                + ttnn.TensorAccessorArgs(self.sc_dev).get_compile_time_args()
                + ttnn.TensorAccessorArgs(self.eps_dev).get_compile_time_args()
            )
            w_ct = (
                [FUSED_CB_OUT_X, FUSED_CB_OUT_H, w_t, FUSED_BATCH, skip_bit]
                + ttnn.TensorAccessorArgs(out_x_ref).get_compile_time_args()
                + ttnn.TensorAccessorArgs(out_h).get_compile_time_args()
            )
            c_ct = [
                FUSED_CB_G, FUSED_CB_W, FUSED_CB_B, FUSED_CB_X, FUSED_CB_P, FUSED_CB_SC, FUSED_CB_EPS,
                FUSED_CB_RSTD, FUSED_CB_ACC, FUSED_CB_ACC2, FUSED_CB_TMP, FUSED_CB_NORM, FUSED_CB_XNEW,
                FUSED_CB_OUT_X, FUSED_CB_OUT_H, w_t, FUSED_BATCH, skip_bit, pin_b,
            ]
            cbs = [
                self._cb(FUSED_CB_G, ttnn.bfloat16, BF16_TILE_BYTES, 1 if skip_addcmul else w_t),
                self._cb(FUSED_CB_W, ttnn.bfloat16, BF16_TILE_BYTES, w_t),
                self._cb(FUSED_CB_B, ttnn.bfloat16, BF16_TILE_BYTES, pin_b),
                self._cb(FUSED_CB_X, ttnn.bfloat16, BF16_TILE_BYTES, FUSED_IO_PAGES),
                self._cb(FUSED_CB_P, p_dt, p_tb, 1 if skip_addcmul else FUSED_IO_PAGES),
                self._cb(FUSED_CB_SC, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(FUSED_CB_EPS, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(FUSED_CB_RSTD, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(FUSED_CB_ACC, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(FUSED_CB_ACC2, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(FUSED_CB_TMP, ttnn.float32, FP32_TILE_BYTES, FUSED_BATCH),
                self._cb(FUSED_CB_NORM, ttnn.float32, FP32_TILE_BYTES, FUSED_BATCH),
                self._cb(FUSED_CB_XNEW, ttnn.bfloat16, BF16_TILE_BYTES, w_t),
                self._cb(FUSED_CB_OUT_X, ttnn.bfloat16, BF16_TILE_BYTES, 1 if skip_addcmul else FUSED_IO_PAGES),
                self._cb(FUSED_CB_OUT_H, out_dtype, out_tb, FUSED_IO_PAGES),
                self._cb(FUSED_CB_RM, ttnn.bfloat16, rm_bytes, 1),
                self._cb(FUSED_CB_MIX, ttnn.uint32, FUSED_RM_MIX_BYTES, 1),
            ]
            prog_hash = _stable_prog_hash(key)
            comp_cfg = ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                dst_full_sync_en=False,
            )
            cached = (r_ct, w_ct, c_ct, cbs, prog_hash, comp_cfg)
            self._meta_cache[key] = cached
        r_ct, w_ct, c_ct, cbs, prog_hash, comp_cfg = cached

        x_addrs, p_addrs = _dev_addrs(x_sp), _dev_addrs(p_ref)
        m_addrs, mix_addrs = _dev_addrs(mod_rm_dev), _dev_addrs(mix_rows_tt)
        sc_addrs, eps_addrs = _dev_addrs(self.sc_dev), _dev_addrs(self.eps_dev)
        ox_addrs, oh_addrs = _dev_addrs(out_x_ref), _dev_addrs(out_h)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_acmrms_rm_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=r_ct,
                runtime_args=per_dev_rle[d],
                common_runtime_args=[
                    x_addrs[d], p_addrs[d], m_addrs[d], mix_addrs[d], sc_addrs[d], eps_addrs[d],
                    int(g_base), int(w_base), int(b_base), int(eff_rows), int(n_mixed),
                ],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_acmrms_rm_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=w_ct,
                runtime_args=per_dev_w[d],
                common_runtime_args=[ox_addrs[d], oh_addrs[d]],
                config=ttnn.WriterConfigDescriptor(),
            )
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_acmrms_rm_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=c_ct,
                runtime_args=per_dev_rle[d],
                common_runtime_args=[int(eff_rows)],
                config=comp_cfg,
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog

        io_tensors = [x_sp, p_ref, mod_rm_dev, mix_rows_tt, self.sc_dev, self.eps_dev, out_h]
        if not skip_addcmul:
            io_tensors.insert(-1, out_x)
        ttnn.generic_op(io_tensors, mpd)
        return out_x, out_h

    def addcmul_tilerow_rm(
        self,
        x_sp: ttnn.Tensor,
        p_sp: ttnn.Tensor,
        mod_rm_dev: ttnn.Tensor,
        mix_rows_tt: ttnn.Tensor,
        rle_pair: tuple[list, list],
        *,
        g_base: int,
        eff_rows: int,
        n_mixed: int,
    ) -> ttnn.Tensor:
        """Direct ROW_MAJOR mod_dev final addcmul: out = x_sp + p_sp * dgm (zero _expand_mod_row!)."""
        per_dev_rle, per_dev_w = rle_pair
        seq_len = int(x_sp.shape[-2])
        dim = int(x_sp.shape[-1])
        st = (seq_len + TILE_SIZE - 1) // TILE_SIZE
        w_t = dim // TILE_SIZE
        p_dt = p_sp.dtype
        p_tb = _tile_bytes(p_dt)
        p_bit = 1 if p_dt == ttnn.bfloat8_b else 0
        rm_bytes = dim * BF16_BYTES
        out = self._empty_like_or_new(x_sp, ttnn.bfloat16)
        pad_runs = (len(per_dev_rle[0][0][1]) - RLE_HDR_ARGS) // DOUBLE_BUF
        key = ("acm_rm_v1", pad_runs, st, w_t, p_bit)
        cached = self._meta_cache.get(key)
        if cached is None:
            r_ct = (
                [ACM_CB_X, ACM_CB_P, ACM_CB_G, FUSED_CB_RM, FUSED_CB_MIX, w_t, ACM_BATCH]
                + ttnn.TensorAccessorArgs(x_sp).get_compile_time_args()
                + ttnn.TensorAccessorArgs(p_sp).get_compile_time_args()
                + ttnn.TensorAccessorArgs(mod_rm_dev).get_compile_time_args()
                + ttnn.TensorAccessorArgs(mix_rows_tt).get_compile_time_args()
            )
            w_ct = [ACM_CB_OUT, w_t, ACM_BATCH] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
            c_ct = [ACM_CB_X, ACM_CB_P, ACM_CB_G, ACM_CB_TMP, ACM_CB_OUT, w_t, ACM_BATCH]
            cbs = [
                self._cb(ACM_CB_X, ttnn.bfloat16, BF16_TILE_BYTES, ACM_STREAM_PAGES),
                self._cb(ACM_CB_P, p_dt, p_tb, ACM_STREAM_PAGES),
                self._cb(ACM_CB_G, ttnn.bfloat16, BF16_TILE_BYTES, w_t),
                self._cb(ACM_CB_TMP, ttnn.bfloat16, BF16_TILE_BYTES, ACM_STREAM_PAGES),
                self._cb(ACM_CB_OUT, ttnn.bfloat16, BF16_TILE_BYTES, ACM_STREAM_PAGES),
                self._cb(FUSED_CB_RM, ttnn.bfloat16, rm_bytes, 1),
                self._cb(FUSED_CB_MIX, ttnn.uint32, FUSED_RM_MIX_BYTES, 1),
            ]
            prog_hash = _stable_prog_hash(key)
            comp_cfg = ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=False,
                dst_full_sync_en=False,
            )
            cached = (r_ct, w_ct, c_ct, cbs, prog_hash, comp_cfg)
            self._meta_cache[key] = cached
        r_ct, w_ct, c_ct, cbs, prog_hash, comp_cfg = cached

        x_addrs, p_addrs = _dev_addrs(x_sp), _dev_addrs(p_sp)
        m_addrs, mix_addrs = _dev_addrs(mod_rm_dev), _dev_addrs(mix_rows_tt)
        o_addrs = _dev_addrs(out)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_acm_rm_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=r_ct,
                runtime_args=per_dev_rle[d],
                common_runtime_args=[
                    x_addrs[d], p_addrs[d], m_addrs[d], mix_addrs[d],
                    int(g_base), int(eff_rows), int(n_mixed),
                ],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_acm_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=w_ct,
                runtime_args=per_dev_w[d],
                common_runtime_args=[o_addrs[d]],
                config=ttnn.WriterConfigDescriptor(),
            )
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_acm_rm_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=c_ct,
                runtime_args=per_dev_rle[d],
                common_runtime_args=[int(eff_rows)],
                config=comp_cfg,
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ttnn.generic_op([x_sp, p_sp, mod_rm_dev, mix_rows_tt, out], mpd)
        return out

    def expand_mod_rows(
        self,
        mod_rm_dev: ttnn.Tensor,
        mix_rows_tt: ttnn.Tensor,
        slot_bases: tuple[int, ...] | list[int],
        *,
        eff_rows: int,
        n_mixed: int,
        n_tilerows: int,
    ) -> tuple[ttnn.Tensor, ...]:
        """Single-kernel parallel column scatter: ROW_MAJOR mod_rm_dev -> 1..3 tiled [tp,1,n_tilerows*32,HID] tables (~40us!)."""
        n_slots = len(slot_bases)
        if n_slots < 1 or n_slots > MOD_EXP_MAX_SLOTS:
            raise ValueError(f"expand_mod_rows supports 1..{MOD_EXP_MAX_SLOTS} slots, got {n_slots}")
        if eff_rows > MOD_EXP_MAX_EFF_ROWS:
            raise ValueError(f"expand_mod_rows eff_rows={eff_rows} > {MOD_EXP_MAX_EFF_ROWS}")
        dim = int(mod_rm_dev.shape[-1])
        w_t = dim // TILE_SIZE
        out_rows = n_tilerows * TILE_SIZE
        outs = [
            ttnn.empty(
                (1, 1, out_rows, dim),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for _ in range(n_slots)
        ]
        o0 = outs[0]
        o1 = outs[1] if n_slots >= 2 else o0
        o2 = outs[2] if n_slots >= MOD_EXP_MAX_SLOTS else o0
        key = ("mod_expand_v1", w_t, n_slots)
        cached = self._meta_cache.get(key)
        if cached is None:
            rt = self._tile_rt(w_t)
            max_cc = max(1, max(int(v[1]) for _, v in rt))
            rm_cb_bytes = MOD_EXP_MAX_EFF_ROWS * max_cc * MOD_EXP_TILE_COL_BYTES
            r_ct = (
                [w_t, n_slots, MOD_EXP_CB_RM, MOD_EXP_CB_MIX, MOD_EXP_CB_TILE]
                + ttnn.TensorAccessorArgs(mod_rm_dev).get_compile_time_args()
                + ttnn.TensorAccessorArgs(mix_rows_tt).get_compile_time_args()
                + ttnn.TensorAccessorArgs(o0).get_compile_time_args()
                + ttnn.TensorAccessorArgs(o1).get_compile_time_args()
                + ttnn.TensorAccessorArgs(o2).get_compile_time_args()
            )
            cbs = [
                self._cb(MOD_EXP_CB_RM, ttnn.bfloat16, rm_cb_bytes, 1),
                self._cb(MOD_EXP_CB_MIX, ttnn.uint32, FUSED_RM_MIX_BYTES, 1),
                self._cb(MOD_EXP_CB_TILE, ttnn.bfloat16, BF16_TILE_BYTES, MOD_EXP_TILE_BUF_PAGES),
            ]
            prog_hash = _stable_prog_hash(key)
            cached = (rt, r_ct, cbs, prog_hash)
            self._meta_cache[key] = cached
        rt, r_ct, cbs, prog_hash = cached

        b0 = int(slot_bases[0])
        b1 = int(slot_bases[1]) if n_slots >= 2 else b0
        b2 = int(slot_bases[2]) if n_slots >= MOD_EXP_MAX_SLOTS else b0
        m_a, mix_a = _dev_addrs(mod_rm_dev), _dev_addrs(mix_rows_tt)
        o0_a, o1_a, o2_a = _dev_addrs(o0), _dev_addrs(o1), _dev_addrs(o2)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_mod_expand_rows.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=r_ct,
                runtime_args=rt,
                common_runtime_args=[
                    m_a[d], mix_a[d], o0_a[d], o1_a[d], o2_a[d],
                    b0, b1, b2, int(eff_rows), int(n_mixed), int(n_tilerows),
                ],
                config=ttnn.ReaderConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ttnn.generic_op([mod_rm_dev, mix_rows_tt, *outs], mpd)
        return tuple(outs)

    def gather_kv_spans_bfp8(
        self,
        k_4d: ttnn.Tensor,
        v_4d: ttnn.Tensor,
        spans: list[tuple[int, int]],
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Pure DMA tile-aligned gather of (K, V) [1, H, S_in, 128] BFP8 over tile-row spans [(src_r0, n_rows), ...]."""
        nh = int(k_4d.shape[1])
        s_in = int(k_4d.shape[2])
        hd = int(k_4d.shape[-1])
        st_in = (s_in + TILE_SIZE - 1) // TILE_SIZE
        hd_t = hd // TILE_SIZE
        span_args: list[int] = []
        dst_cur = 0
        for src_r0, n_rows in spans:
            span_args.extend([dst_cur, dst_cur + n_rows, src_r0])
            dst_cur += n_rows
        st_out = dst_cur
        s_out = st_out * TILE_SIZE
        rt = self._tile_rt(nh * st_out)

        out_k = ttnn.empty(
            (1, nh, s_out, hd),
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        out_v = ttnn.empty(
            (1, nh, s_out, hd),
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        r_ct = (
            [KV_CB_K, KV_CB_V, st_in, st_out, hd_t]
            + ttnn.TensorAccessorArgs(k_4d).get_compile_time_args()
            + ttnn.TensorAccessorArgs(v_4d).get_compile_time_args()
        )
        w_ct = (
            [KV_CB_K, KV_CB_V, st_out, hd_t]
            + ttnn.TensorAccessorArgs(out_k).get_compile_time_args()
            + ttnn.TensorAccessorArgs(out_v).get_compile_time_args()
        )
        cbs = [
            self._cb(KV_CB_K, ttnn.bfloat8_b, BFP8_TILE_BYTES, KV_CB_PAGES),
            self._cb(KV_CB_V, ttnn.bfloat8_b, BFP8_TILE_BYTES, KV_CB_PAGES),
        ]
        prog_hash = (
            (HASH_TAG_KVGATHER << HASH_SHIFT_TAG)
            | (st_in << HASH_SHIFT_ST)
            | (st_out << HASH_SHIFT_WT)
            | (len(spans) << HASH_SHIFT_DT)
            | hd_t
        )
        k_addrs, v_addrs = _dev_addrs(k_4d), _dev_addrs(v_4d)
        ok_addrs, ov_addrs = _dev_addrs(out_k), _dev_addrs(out_v)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_kvg_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=r_ct,
                runtime_args=rt,
                common_runtime_args=[k_addrs[d], v_addrs[d], len(spans)] + span_args,
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_kvg_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=w_ct,
                runtime_args=rt,
                common_runtime_args=[ok_addrs[d], ov_addrs[d]],
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        out_v_ret = ttnn.generic_op([k_4d, v_4d, out_k, out_v], mpd)
        return out_k, out_v_ret

    def pool_256(self, x_4d: ttnn.Tensor) -> ttnn.Tensor:
        """Mean-pool [B, H, S_pad, D] BFP8 in 256-token blocks -> [B, H, n_blk, D] BF16 ROW_MAJOR (0.53 ms)."""
        b_sz, nh, s_pad, dim = [int(v) for v in x_4d.shape]
        valid_st = s_pad // TILE_SIZE
        dh_t = dim // TILE_SIZE
        n_blk = (valid_st + SPARSE_BLK_TILES - 1) // SPARSE_BLK_TILES
        out = ttnn.empty(
            (b_sz, nh, n_blk, dim),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        key = ("pool256", valid_st, nh, dh_t)
        cached = self._meta_cache.get(key)
        if cached is None:
            rt = self._tile_rt(b_sz * nh * n_blk)
            r_ct = (
                [POOL_CB_IN, POOL_CB_SC, valid_st, dh_t, SPARSE_BLK_TILES, n_blk]
                + ttnn.TensorAccessorArgs(x_4d).get_compile_time_args()
                + ttnn.TensorAccessorArgs(self.sc_pool256_dev).get_compile_time_args()
            )
            c_ct = [POOL_CB_IN, POOL_CB_SC, POOL_CB_TMP, POOL_CB_OUT, dh_t, SPARSE_BLK_TILES]
            w_ct = [POOL_CB_OUT, dh_t, dim * BF16_BYTES] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
            cbs = [
                self._cb(POOL_CB_IN, ttnn.bfloat8_b, BFP8_TILE_BYTES, DOUBLE_BUF * SPARSE_BLK_TILES * dh_t),
                self._cb(POOL_CB_SC, ttnn.bfloat16, BF16_TILE_BYTES, 1),
                self._cb(POOL_CB_TMP, ttnn.bfloat16, BF16_TILE_BYTES, dh_t),
                self._cb(POOL_CB_OUT, ttnn.bfloat16, BF16_TILE_BYTES, dh_t),
            ]
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_pool256_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=c_ct,
                runtime_args=rt,
                common_runtime_args=[],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                    dst_full_sync_en=False,
                ),
            )
            prog_hash = _stable_prog_hash(("pool256_zchunk", valid_st, nh, dh_t))
            cached = (rt, r_ct, w_ct, cbs, comp, prog_hash)
            self._meta_cache[key] = cached
        rt, r_ct, w_ct, cbs, comp, prog_hash = cached
        in_a, sc_a, o_a = _dev_addrs(x_4d), _dev_addrs(self.sc_pool256_dev), _dev_addrs(out)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_pool256_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=r_ct,
                runtime_args=rt,
                common_runtime_args=[in_a[d], sc_a[d]],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_pool256_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=w_ct,
                runtime_args=rt,
                common_runtime_args=[o_a[d]],
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        return ttnn.generic_op([x_4d, self.sc_pool256_dev, out], mpd)

    def topk_route_u32(
        self,
        scores_rm: ttnn.Tensor,
        n_q: int,
        k_active: int,
        n_pref: int,
        f_lo: int,
        f_hi: int,
    ) -> ttnn.Tensor:
        """100% on-device RISC-V per-head 3D-video-aware Top-K router -> [B, H, n_q, k_active] uint32 ROW_MAJOR."""
        b_sz, nh, n_q_pad, _ = [int(v) for v in scores_rm.shape]
        out = ttnn.empty(
            (b_sz, nh, n_q, k_active),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        key = ("topk", nh, n_q, n_q_pad, k_active, n_pref, f_lo, f_hi)
        cached = self._meta_cache.get(key)
        if cached is None:
            rt = self._tile_rt(nh * n_q)
            r_ct = (
                [nh, n_q, n_q_pad, k_active, n_pref, f_lo, f_hi, TOPK_CB_SC, TOPK_CB_OUT]
                + ttnn.TensorAccessorArgs(scores_rm).get_compile_time_args()
                + ttnn.TensorAccessorArgs(out).get_compile_time_args()
            )
            s_page = ((n_q_pad * BF16_BYTES + CB_PAGE_ALIGN - 1) // CB_PAGE_ALIGN) * CB_PAGE_ALIGN
            o_page = ((k_active * UINT32_BYTES + CB_PAGE_ALIGN - 1) // CB_PAGE_ALIGN) * CB_PAGE_ALIGN
            cbs = [
                self._cb(TOPK_CB_SC, ttnn.bfloat16, s_page, 1),
                self._cb(TOPK_CB_OUT, ttnn.uint32, o_page, 1),
            ]
            prog_hash = (
                (HASH_TAG_TOPK_ROUTE << HASH_SHIFT_TAG)
                | (n_q << HASH_SHIFT_TOPK_NQ)
                | (k_active << HASH_SHIFT_TOPK_KA)
                | (n_pref << HASH_SHIFT_TOPK_PREF)
                | (f_lo << HASH_SHIFT_TOPK_FLO)
                | f_hi
            )
            cached = (rt, r_ct, cbs, prog_hash)
            self._meta_cache[key] = cached
        rt, r_ct, cbs, prog_hash = cached
        s_a, o_a = _dev_addrs(scores_rm), _dev_addrs(out)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_topk_router.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=r_ct,
                runtime_args=rt,
                common_runtime_args=[s_a[d], o_a[d]],
                config=ttnn.ReaderConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        return ttnn.generic_op([scores_rm, out], mpd)

    def _get_sc_head_dev(self, head_dim: int) -> ttnn.Tensor:
        t = self._sc_head_devs.get(head_dim)
        if t is None:
            t = ttnn.from_torch(
                torch.full((1, 1, TILE_SIZE, TILE_SIZE), 1.0 / float(head_dim), dtype=torch.float32),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
            self._sc_head_devs[head_dim] = t
        return t

    def close(self) -> None:
        for t in self._sc_head_devs.values():
            ttnn.deallocate(t)
        self._sc_head_devs.clear()

    def pool_qk_256(self, q_4d: ttnn.Tensor, k_4d: ttnn.Tensor, s_logical: int | None = None) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Single-launch fused 256-token mean pool of BOTH Q and K [B, H, S_tensor, D] BFP8 -> BF16 ROW_MAJOR."""
        b_sz, nh, s_tensor, dim = [int(v) for v in q_4d.shape]
        tensor_st = s_tensor // TILE_SIZE
        valid_st = ((int(s_logical) + TILE_SIZE - 1) // TILE_SIZE) if s_logical is not None else tensor_st
        dh_t = dim // TILE_SIZE
        n_blk = (valid_st + SPARSE_BLK_TILES - 1) // SPARSE_BLK_TILES
        total_per = b_sz * nh * n_blk
        out_q = ttnn.empty(
            (b_sz, nh, n_blk, dim),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        out_k = ttnn.empty(
            (b_sz, nh, n_blk, dim),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        key = ("pool_qk256", tensor_st, valid_st, nh, dh_t)
        cached = self._meta_cache.get(key)
        if cached is None:
            rt = self._tile_rt(2 * total_per)
            r_ct = (
                [POOL_CB_IN, POOL_CB_SC, tensor_st, valid_st, dh_t, SPARSE_BLK_TILES, n_blk, total_per]
                + ttnn.TensorAccessorArgs(q_4d).get_compile_time_args()
                + ttnn.TensorAccessorArgs(k_4d).get_compile_time_args()
                + ttnn.TensorAccessorArgs(self.sc_pool256_dev).get_compile_time_args()
            )
            c_ct = [POOL_CB_IN, POOL_CB_SC, POOL_CB_TMP, POOL_CB_OUT, dh_t, SPARSE_BLK_TILES]
            w_ct = (
                [POOL_CB_OUT, dh_t, dim * BF16_BYTES, total_per]
                + ttnn.TensorAccessorArgs(out_q).get_compile_time_args()
                + ttnn.TensorAccessorArgs(out_k).get_compile_time_args()
            )
            cbs = [
                self._cb(POOL_CB_IN, ttnn.bfloat8_b, BFP8_TILE_BYTES, DOUBLE_BUF * SPARSE_BLK_TILES * dh_t),
                self._cb(POOL_CB_SC, ttnn.bfloat16, BF16_TILE_BYTES, 1),
                self._cb(POOL_CB_TMP, ttnn.bfloat16, BF16_TILE_BYTES, DOUBLE_BUF * dh_t),
                self._cb(POOL_CB_OUT, ttnn.bfloat16, BF16_TILE_BYTES, DOUBLE_BUF * dh_t),
            ]
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_pool256_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=c_ct,
                runtime_args=rt,
                common_runtime_args=[],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.LoFi,
                    math_approx_mode=False,
                    fp32_dest_acc_en=False,
                    dst_full_sync_en=False,
                ),
            )
            prog_hash = _stable_prog_hash(("pool_qk256_lofi_db_zchunk", tensor_st, valid_st, nh, dh_t))
            cached = (rt, r_ct, w_ct, cbs, comp, prog_hash)
            self._meta_cache[key] = cached
        rt, r_ct, w_ct, cbs, comp, prog_hash = cached
        qa, ka, sca = _dev_addrs(q_4d), _dev_addrs(k_4d), _dev_addrs(self.sc_pool256_dev)
        oqa, oka = _dev_addrs(out_q), _dev_addrs(out_k)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_pool_qk256_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=r_ct,
                runtime_args=rt,
                common_runtime_args=[qa[d], ka[d], sca[d]],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_pool_qk256_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=w_ct,
                runtime_args=rt,
                common_runtime_args=[oqa[d], oka[d]],
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        out_k_ret = ttnn.generic_op([q_4d, k_4d, self.sc_pool256_dev, out_q, out_k], mpd)
        return out_q, out_k_ret

    def _strided_rt(self, total_units: int) -> list:
        key = ("strided", total_units)
        rt = self._rt_tiles.get(key)
        if rt is None:
            rt = []
            for y in range(self.ny):
                for x in range(self.nx):
                    cid = y * self.nx + x
                    cnt = ((total_units - 1 - cid) // self.ncores + 1) if cid < total_units else 0
                    rt.append((ttnn.CoreCoord(x, y), [cid, cnt]))
            self._rt_tiles[key] = rt
        return rt

    def topk_route_multiref_u32(
        self,
        scores_rm: ttnn.Tensor,
        plan: dict,
        k_active: int,
        *,
        adaptive_k_min: int | None = None,
        adaptive_delta_raw: float | None = None,
    ) -> ttnn.Tensor:
        """On-device RISC-V hierarchical multi-ref sparse router -> [B, H, q_num_chunks, k_active(+1)] uint32 ROW_MAJOR."""
        if k_active > TOPK_MAX_K_ACTIVE:
            raise ValueError(f"topk_route_multiref_u32 k_active={k_active} > {TOPK_MAX_K_ACTIVE}")
        b_sz, nh, n_k_pad, _ = [int(v) for v in scores_rm.shape]
        n_k = int(plan["n_k"])
        q_num_chunks = int(plan["q_num_chunks"])
        q_per_group = int(plan.get("q_per_group", 1))
        f_lo = int(plan["f_lo"])
        f_hi = int(plan["f_hi"])
        use_adapt = 1 if (adaptive_k_min is not None and adaptive_delta_raw is not None) else 0
        g_max = int(plan.get("group_max", SPARSE_GROUP_MAX))
        k_group = g_max if (g_max > 1 and (k_active % g_max) == 0) else 1
        out_cols = (k_active + 1) if use_adapt else k_active
        out = ttnn.empty(
            (b_sz, nh, q_num_chunks, out_cols),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        key = ("topk_mr_v5_dual", nh, q_num_chunks, q_per_group, n_k, n_k_pad, k_active, f_lo, f_hi, use_adapt, k_group)
        cached = self._meta_cache.get(key)
        if cached is None:
            rt = self._tile_rt(nh * q_num_chunks)
            rt_r = []
            rt_w = []
            for coord, (start, cnt) in rt:
                half = (cnt + 1) // 2
                rt_r.append((coord, [start, half]))
                rt_w.append((coord, [start + half, cnt - half]))
            ta_args = (
                ttnn.TensorAccessorArgs(scores_rm).get_compile_time_args()
                + ttnn.TensorAccessorArgs(out).get_compile_time_args()
            )
            r_ct = (
                [nh, q_num_chunks, q_per_group, n_k, n_k_pad, k_active, f_lo, f_hi, TOPK_CB_SC, TOPK_CB_OUT, use_adapt, k_group]
                + ta_args
            )
            w_ct = (
                [nh, q_num_chunks, q_per_group, n_k, n_k_pad, k_active, f_lo, f_hi, TOPK_CB_SC_W, TOPK_CB_OUT_W, use_adapt, k_group]
                + ta_args
            )
            s_page = ((n_k_pad * BF16_BYTES + CB_PAGE_ALIGN - 1) // CB_PAGE_ALIGN) * CB_PAGE_ALIGN
            o_page = ((out_cols * UINT32_BYTES + CB_PAGE_ALIGN - 1) // CB_PAGE_ALIGN) * CB_PAGE_ALIGN
            cbs = [
                self._cb(TOPK_CB_SC, ttnn.bfloat16, s_page, q_per_group),
                self._cb(TOPK_CB_OUT, ttnn.uint32, o_page, 1),
                self._cb(TOPK_CB_SC_W, ttnn.bfloat16, s_page, q_per_group),
                self._cb(TOPK_CB_OUT_W, ttnn.uint32, o_page, 1),
            ]
            prog_hash = _stable_prog_hash(key)
            cached = (rt_r, rt_w, r_ct, w_ct, cbs, prog_hash)
            self._meta_cache[key] = cached
        rt_r, rt_w, r_ct, w_ct, cbs, prog_hash = cached

        k_min_val = int(adaptive_k_min) if use_adapt else int(k_active)
        delta_bits = struct.unpack("<I", struct.pack("<f", float(adaptive_delta_raw)))[0] if use_adapt else 0
        segs = plan["segs"][:SPARSE_MAX_ROUTE_SEGS]
        seg_payload = [
            len(segs),
            int(plan["v_c0"]),
            int(plan["v_c1"]),
            int(plan["img_quota"]),
            int(plan["vid_win"]),
            int(plan["text_tail_force"]),
            k_min_val,
            delta_bits,
        ]
        for c0, c1, stype, aux in segs:
            seg_payload.extend([int(c0), int(c1), int(stype), int(aux)])
        pad_slots = (SPARSE_MAX_ROUTE_SEGS - len(segs)) * SPARSE_ROUTE_SEG_STRIDE
        if pad_slots > 0:
            seg_payload.extend([0] * pad_slots)

        s_a, o_a = _dev_addrs(scores_rm), _dev_addrs(out)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_topk_multiref_router.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=r_ct,
                runtime_args=rt_r,
                common_runtime_args=[s_a[d], o_a[d]] + seg_payload,
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_topk_multiref_router.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=w_ct,
                runtime_args=rt_w,
                common_runtime_args=[s_a[d], o_a[d]] + seg_payload,
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        return ttnn.generic_op([scores_rm, out], mpd)

    def sparse_sdpa_hifi2(
        self,
        q: ttnn.Tensor,
        k: ttnn.Tensor,
        v: ttnn.Tensor,
        idx_tbl: ttnn.Tensor,
        s_logical: int,
        k_active: int,
        *,
        adaptive_k: bool = False,
        sq_blk_tiles: int | None = None,
        group_max: int | None = None,
    ) -> ttnn.Tensor:
        """Zero-copy odd-S block-sparse HiFi2 FlashAttention-2 with optional per-(head,q) dynamic K + strided balancing."""
        b_sz, nqh, s_tensor, dim = [int(x) for x in q.shape]
        dh_t = dim // TILE_SIZE
        g = sparse_sdpa_geometry(s_logical, s_tensor, k_active, sq_blk_tiles=sq_blk_tiles, group_max=group_max)
        tensor_st = g["tensor_st"]
        valid_st_logical = g["valid_st_logical"]
        sq_chunk_t = g["sq_chunk_t"]
        q_num_chunks = g["q_num_chunks"]
        group = g["group"]
        sk_chunk_t = g["sk_chunk_t"]
        k_num_super = g["k_num_super"]
        k_partial_col = g["k_partial_col"]
        valid_skt_eff = g["valid_skt_eff"]
        skt_eff = g["skt_eff"]
        unpadded_sk_eff = g["unpadded_sk_eff"]
        use_padded_mask = g["use_padded_mask"]
        use_lw_mask = g["use_lw_mask"]
        scale_bits = struct.unpack("<I", struct.pack("<f", dim**-0.5))[0]
        use_adapt = 1 if (adaptive_k or int(idx_tbl.shape[-1]) == k_active + 1) else 0
        idx_cols = (k_active + 1) if use_adapt else k_active
        idx_stick_bytes = idx_cols * UINT32_BYTES

        out = ttnn.empty(
            (b_sz, 1, s_tensor, nqh * dim),
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        key = (
            "sparse_sdpa_g2",
            tensor_st,
            valid_st_logical,
            sq_chunk_t,
            nqh,
            dh_t,
            k_active,
            group,
            k_partial_col,
            SPARSE_QK_SB_H,
            SPARSE_QK_SB_W,
            use_adapt,
        )
        cached = self._meta_cache.get(key)
        if cached is None:
            rt_reader = self._strided_rt(b_sz * nqh * q_num_chunks) if use_adapt else self._tile_rt(b_sz * nqh * q_num_chunks)
            rt_comp = [(coord, [1, 0, 0, 0, 0 if use_adapt else start, cnt]) for coord, (start, cnt) in rt_reader]
            r_ct = (
                [
                    b_sz, nqh, tensor_st, valid_st_logical, dh_t, dh_t, sq_chunk_t, q_num_chunks,
                    SPARSE_BLK_TILES, group, k_num_super, idx_stick_bytes,
                    SPARSE_CB_Q, SPARSE_CB_K, SPARSE_CB_V, SPARSE_CB_IDX,
                    use_adapt, SPARSE_CB_KRANGE, self.ncores,
                ]
                + ttnn.TensorAccessorArgs(q).get_compile_time_args()
                + ttnn.TensorAccessorArgs(k).get_compile_time_args()
                + ttnn.TensorAccessorArgs(v).get_compile_time_args()
                + ttnn.TensorAccessorArgs(idx_tbl).get_compile_time_args()
            )
            c_ct = [
                skt_eff, dh_t, dh_t, sq_chunk_t, q_num_chunks, sk_chunk_t, k_num_super,
                dh_t, SPARSE_QK_SB_W, SPARSE_QK_SB_H,
                sq_chunk_t // SPARSE_QK_SB_H, sk_chunk_t // SPARSE_QK_SB_W,
                sk_chunk_t, SPARSE_OUT_SB_W, SPARSE_OUT_SB_H,
                sq_chunk_t // SPARSE_OUT_SB_H, dh_t // SPARSE_OUT_SB_W,
                0, 0, use_padded_mask, 0, scale_bits, 0, 0, 1, valid_skt_eff, k_partial_col, 0, use_adapt,
                SPARSE_CB_Q, SPARSE_CB_K, SPARSE_CB_V, SPARSE_CB_MASK, 0,
                SPARSE_CB_ID_SCALE, SPARSE_CB_COL_ID, 0, SPARSE_CB_RECIP, SPARSE_CB_OUT,
                SPARSE_CB_QK_IM, SPARSE_CB_OUT_A, SPARSE_CB_OUT_B,
                SPARSE_CB_MAX_A, SPARSE_CB_MAX_B, SPARSE_CB_SUM_A, SPARSE_CB_SUM_B,
                SPARSE_CB_EXP_DIFF, SPARSE_CB_KRANGE if use_adapt else 0,
            ]
            out_ta = ttnn.TensorAccessorArgs(out).get_compile_time_args()
            if use_adapt:
                w_ct = (
                    [
                        b_sz, nqh, tensor_st, dh_t, sq_chunk_t, q_num_chunks,
                        IDENTITY_BF16_PACKED, self.ncores, use_lw_mask, SPARSE_OUT_SB_H, k_partial_col,
                        SPARSE_CB_MASK, SPARSE_CB_ID_SCALE, SPARSE_CB_COL_ID, SPARSE_CB_OUT,
                    ]
                    + out_ta
                )
            else:
                w_ct = (
                    [
                        b_sz, nqh, tensor_st, unpadded_sk_eff, dh_t, sq_chunk_t, q_num_chunks,
                        sk_chunk_t, k_num_super, IDENTITY_BF16_PACKED, self.ncores,
                        0, 0, use_padded_mask, 0, 0, use_lw_mask, 1, SPARSE_OUT_SB_H, k_partial_col,
                        0, 0, 1, 0, 0, 0, 0, 0,
                    ]
                    + out_ta + out_ta + out_ta
                    + [SPARSE_CB_MASK, SPARSE_CB_ID_SCALE, SPARSE_CB_COL_ID, 0, SPARSE_CB_OUT, 0, 0, 0]
                )
            idx_page = ((idx_stick_bytes + CB_PAGE_ALIGN - 1) // CB_PAGE_ALIGN) * CB_PAGE_ALIGN
            cbs = [
                self._cb(SPARSE_CB_Q, ttnn.bfloat8_b, BFP8_TILE_BYTES, sq_chunk_t * dh_t),
                self._cb(SPARSE_CB_K, ttnn.bfloat8_b, BFP8_TILE_BYTES, DOUBLE_BUF * sk_chunk_t * dh_t),
                self._cb(SPARSE_CB_V, ttnn.bfloat8_b, BFP8_TILE_BYTES, DOUBLE_BUF * sk_chunk_t * dh_t),
                self._cb(SPARSE_CB_MASK, ttnn.bfloat16, BF16_TILE_BYTES, SPARSE_MASK_TILES),
                self._cb(SPARSE_CB_ID_SCALE, ttnn.bfloat16, BF16_TILE_BYTES, 1),
                self._cb(SPARSE_CB_COL_ID, ttnn.bfloat16, BF16_TILE_BYTES, 1),
                self._cb(SPARSE_CB_IDX, ttnn.uint32, idx_page, 1),
                self._cb(SPARSE_CB_RECIP, ttnn.bfloat16, BF16_TILE_BYTES, 1),
                self._cb(SPARSE_CB_OUT, ttnn.bfloat8_b, BFP8_TILE_BYTES, DOUBLE_BUF * SPARSE_OUT_SB_H * dh_t),
                self._cb(SPARSE_CB_QK_IM, ttnn.bfloat16, BF16_TILE_BYTES, sq_chunk_t * sk_chunk_t),
                self._cb(SPARSE_CB_OUT_A, ttnn.bfloat16, BF16_TILE_BYTES, sq_chunk_t * dh_t),
                self._cb(SPARSE_CB_OUT_B, ttnn.bfloat16, BF16_TILE_BYTES, sq_chunk_t * dh_t),
                self._cb(SPARSE_CB_MAX_A, ttnn.bfloat16, BF16_TILE_BYTES, sq_chunk_t),
                self._cb(SPARSE_CB_MAX_B, ttnn.bfloat16, BF16_TILE_BYTES, sq_chunk_t),
                self._cb(SPARSE_CB_SUM_A, ttnn.bfloat16, BF16_TILE_BYTES, sq_chunk_t),
                self._cb(SPARSE_CB_SUM_B, ttnn.bfloat16, BF16_TILE_BYTES, sq_chunk_t),
                self._cb(SPARSE_CB_EXP_DIFF, ttnn.bfloat16, BF16_TILE_BYTES, sq_chunk_t),
            ]
            if use_adapt:
                cbs.append(self._cb(SPARSE_CB_KRANGE, ttnn.uint32, CB_PAGE_ALIGN, DOUBLE_BUF))
            comp = ttnn.KernelDescriptor(
                kernel_source=SDPA_COMPUTE_PATH,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=c_ct,
                runtime_args=rt_comp,
                common_runtime_args=[],
                defines=[("EXP_APPROX_MODE", "0")],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi2,
                    math_approx_mode=False,
                    fp32_dest_acc_en=False,
                    dst_full_sync_en=False,
                ),
            )
            prog_hash = _stable_prog_hash(key)
            cached = (rt_reader, r_ct, w_ct, cbs, comp, prog_hash)
            self._meta_cache[key] = cached
        rt_reader, r_ct, w_ct, cbs, comp, prog_hash = cached
        q_a, k_a, v_a, i_a, o_a = _dev_addrs(q), _dev_addrs(k), _dev_addrs(v), _dev_addrs(idx_tbl), _dev_addrs(out)
        mpd = ttnn.MeshProgramDescriptor()
        w_src = self.paths["h3_sparse_sdpa_writer.cpp"] if use_adapt else SDPA_WRITER_PATH
        for d in range(self.mesh_cols):
            if use_adapt:
                rt_w = [(coord, [o_a[d], cid, cnt]) for coord, (cid, cnt) in rt_reader]
            else:
                rt_w = [(coord, [o_a[d], 1, 0, 0, 0, 0, 0, start, cnt, 0, 0]) for coord, (start, cnt) in rt_reader]
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_sparse_sdpa_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=r_ct,
                runtime_args=rt_reader,
                common_runtime_args=[q_a[d], k_a[d], v_a[d], i_a[d]],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=w_src,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=w_ct,
                runtime_args=rt_w,
                common_runtime_args=[],
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        return ttnn.generic_op([q, k, v, idx_tbl, out], mpd)

    def route_sparse_indices(
        self,
        q: ttnn.Tensor,
        k: ttnn.Tensor,
        plan: dict,
        k_active: int,
        ck_lofi,
        *,
        adaptive_k_min: int | None = None,
        adaptive_delta_raw: float | None = None,
    ) -> ttnn.Tensor:
        """Compute per-head dynamic multi-ref Top-K chunk index table on device (reusable across steps!)."""
        b_sz, nh, _s_tensor, dim = [int(x) for x in q.shape]
        n_k = int(plan["n_k"])
        n_k_pad = ((n_k + TILE_SIZE - 1) // TILE_SIZE) * TILE_SIZE
        qp_rm, kp_rm = self.pool_qk_256(q, k, s_logical=int(plan["s_logical"]))
        qp_t = ttnn.tilize_with_val_padding(qp_rm, [b_sz, nh, n_k_pad, dim], 0.0)
        kp_t = ttnn.tilize_with_val_padding(kp_rm, [b_sz, nh, n_k_pad, dim], 0.0)
        ttnn.deallocate(qp_rm)
        ttnn.deallocate(kp_rm)
        sc_t = ttnn.matmul(qp_t, kp_t, transpose_b=True, compute_kernel_config=ck_lofi)
        ttnn.deallocate(qp_t)
        ttnn.deallocate(kp_t)
        sc_rm = ttnn.untilize(sc_t)
        ttnn.deallocate(sc_t)
        idx_tt = self.topk_route_multiref_u32(
            sc_rm,
            plan,
            k_active=k_active,
            adaptive_k_min=adaptive_k_min,
            adaptive_delta_raw=adaptive_delta_raw,
        )
        ttnn.deallocate(sc_rm)
        return idx_tt

    def route_and_sparse_sdpa(
        self,
        q: ttnn.Tensor,
        k: ttnn.Tensor,
        v: ttnn.Tensor,
        s_logical: int,
        k_active: int,
        n_pref: int = 0,
        f_lo: int = 3,
        f_hi: int = 4,
        ck_lofi=None,
        *,
        plan: dict | None = None,
        cached_idx: ttnn.Tensor | None = None,
        adaptive_k_min: int | None = None,
        adaptive_delta_raw: float | None = None,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor] | ttnn.Tensor:
        """End-to-end 100% on-device multi-ref routing + adaptive-K sparse HiFi2 SDPA."""
        if plan is None:
            s_tensor = int(q.shape[-2])
            plan = build_multiref_route_plan(s_logical, s_tensor, k_override=k_active)
            plan["f_lo"], plan["f_hi"] = f_lo, f_hi
            if n_pref > 0:
                plan["segs"] = [(0, min(n_pref, plan["n_k"] - 1), SEG_TEXT, 0)]
                plan["text_tail_force"] = max(n_pref, TEXT_TAIL_FORCE_DEFAULT)
        use_adapt = (adaptive_k_min is not None and adaptive_delta_raw is not None)
        sq_bt = plan.get("sq_blk_tiles")
        g_max = plan.get("group_max")
        if cached_idx is not None:
            return self.sparse_sdpa_hifi2(
                q, k, v, cached_idx, s_logical=s_logical, k_active=k_active,
                adaptive_k=use_adapt, sq_blk_tiles=sq_bt, group_max=g_max,
            )
        idx_tt = self.route_sparse_indices(
            q,
            k,
            plan,
            k_active=k_active,
            ck_lofi=ck_lofi,
            adaptive_k_min=adaptive_k_min,
            adaptive_delta_raw=adaptive_delta_raw,
        )
        out = self.sparse_sdpa_hifi2(
            q, k, v, idx_tt, s_logical=s_logical, k_active=k_active,
            adaptive_k=use_adapt, sq_blk_tiles=sq_bt, group_max=g_max,
        )
        ttnn.deallocate(idx_tt)
        return out

    def add_rmsnorm_bfp8(
        self,
        x_4d: ttnn.Tensor,
        p_4d: ttnn.Tensor,
        w_4d: ttnn.Tensor,
        out_dtype=None,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """L1-resident fused out_x = x + p (BF16), out_h = rmsnorm(out_x, w) -> BFP8 or BF16 (zero DRAM bounce of y!)."""
        if out_dtype is None:
            out_dtype = ttnn.bfloat8_b
        seq_len = int(x_4d.shape[-2])
        dim = int(x_4d.shape[-1])
        st = (seq_len + TILE_SIZE - 1) // TILE_SIZE
        w_t = dim // TILE_SIZE
        sc_d = self._get_sc_head_dev(dim)
        out_tb = _tile_bytes(out_dtype)
        out_bit = 1 if out_dtype == ttnn.bfloat8_b else 0
        out_x = ttnn.empty(
            tuple(x_4d.shape),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        out_h = ttnn.empty(
            tuple(x_4d.shape),
            dtype=out_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        key = ("add_rms", st, w_t, out_bit)
        cached = self._meta_cache.get(key)
        if cached is None:
            rt = self._tile_rt(st)
            r_ct = (
                [AR_CB_W, AR_CB_X, AR_CB_P, AR_CB_SC, AR_CB_EPS, w_t, AR_BATCH]
                + ttnn.TensorAccessorArgs(x_4d).get_compile_time_args()
                + ttnn.TensorAccessorArgs(p_4d).get_compile_time_args()
                + ttnn.TensorAccessorArgs(w_4d).get_compile_time_args()
                + ttnn.TensorAccessorArgs(sc_d).get_compile_time_args()
                + ttnn.TensorAccessorArgs(self.eps_dev).get_compile_time_args()
            )
            c_ct = [
                AR_CB_W, AR_CB_X, AR_CB_P, AR_CB_SC, AR_CB_EPS,
                AR_CB_RSTD, AR_CB_ACC, AR_CB_ACC2, AR_CB_TMP, AR_CB_XNEW,
                AR_CB_OUT_X, AR_CB_OUT_H, w_t, AR_BATCH,
            ]
            w_ct = (
                [AR_CB_OUT_X, AR_CB_OUT_H, w_t, AR_BATCH]
                + ttnn.TensorAccessorArgs(out_x).get_compile_time_args()
                + ttnn.TensorAccessorArgs(out_h).get_compile_time_args()
            )
            cbs = [
                self._cb(AR_CB_W, ttnn.bfloat16, BF16_TILE_BYTES, w_t),
                self._cb(AR_CB_X, ttnn.bfloat16, BF16_TILE_BYTES, AR_IO_PAGES),
                self._cb(AR_CB_P, ttnn.bfloat16, BF16_TILE_BYTES, AR_IO_PAGES),
                self._cb(AR_CB_SC, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(AR_CB_EPS, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(AR_CB_RSTD, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(AR_CB_ACC, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(AR_CB_ACC2, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(AR_CB_TMP, ttnn.float32, FP32_TILE_BYTES, AR_BATCH),
                self._cb(AR_CB_XNEW, ttnn.bfloat16, BF16_TILE_BYTES, w_t),
                self._cb(AR_CB_OUT_X, ttnn.bfloat16, BF16_TILE_BYTES, AR_IO_PAGES),
                self._cb(AR_CB_OUT_H, out_dtype, out_tb, AR_IO_PAGES),
            ]
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_add_rms_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=c_ct,
                runtime_args=rt,
                common_runtime_args=[],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                    dst_full_sync_en=False,
                ),
            )
            prog_hash = _stable_prog_hash(key)
            cached = (rt, r_ct, w_ct, cbs, comp, prog_hash)
            self._meta_cache[key] = cached
        rt, r_ct, w_ct, cbs, comp, prog_hash = cached
        xa, pa, wa = _dev_addrs(x_4d), _dev_addrs(p_4d), _dev_addrs(w_4d)
        sca, epsa = _dev_addrs(sc_d), _dev_addrs(self.eps_dev)
        oxa, oha = _dev_addrs(out_x), _dev_addrs(out_h)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_add_rms_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=r_ct,
                runtime_args=rt,
                common_runtime_args=[xa[d], pa[d], wa[d], sca[d], epsa[d]],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_add_rms_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=w_ct,
                runtime_args=rt,
                common_runtime_args=[oxa[d], oha[d]],
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        out_h_ret = ttnn.generic_op([x_4d, p_4d, w_4d, sc_d, self.eps_dev, out_x, out_h], mpd)
        return out_x, out_h_ret

    def qkv_nrs_bfp8(
        self,
        q_1: ttnn.Tensor,
        k_1: ttnn.Tensor,
        v_1: ttnn.Tensor,
        wq_32: ttnn.Tensor,
        wk_32: ttnn.Tensor,
        cos_fp32: ttnn.Tensor,
        sin_fp32: ttnn.Tensor,
        tmat_bf16: ttnn.Tensor,
        num_heads: int,
        out_dtype=None,
        kv_dtype=None,
        out_seq_len: int | None = None,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
        """Fused per-head Full-FP32 RMSNorm + shared-cos/sin RoPE + Q/K/V head-split (BF16 or BFP8 inputs!)."""
        if out_dtype is None:
            out_dtype = ttnn.bfloat8_b
        if kv_dtype is None:
            kv_dtype = out_dtype
        if num_heads <= 0:
            raise ValueError(f"num_heads must be > 0, got {num_heads}")
        seq_in = int(q_1.shape[-2])
        seq_len = seq_in if out_seq_len is None else int(out_seq_len)
        if seq_len <= 0 or seq_len > seq_in:
            raise ValueError(f"out_seq_len={seq_len} must be in [1, {seq_in}]")
        dim = int(q_1.shape[-1])
        if (dim % num_heads) != 0:
            raise ValueError(f"q_1 width {dim} is not divisible by num_heads={num_heads}")
        hd = dim // num_heads
        if hd <= 0 or (hd % TILE_SIZE) != 0:
            raise ValueError(f"head_dim must be a positive multiple of {TILE_SIZE}, got {hd}")
        st = (seq_len + TILE_SIZE - 1) // TILE_SIZE
        hd_t = hd // TILE_SIZE
        hgrp = next((g for g in QKV_NRS_HGRP_CANDIDATES if (num_heads % g) == 0), 1)
        tgrp = hgrp * hd_t
        in_dt = q_1.dtype
        in_tb = _tile_bytes(in_dt)
        in_bit = 1 if in_dt == ttnn.bfloat8_b else 0
        q_tb = _tile_bytes(out_dtype)
        kv_tb = _tile_bytes(kv_dtype)
        q_bit = 1 if out_dtype == ttnn.bfloat8_b else 0
        kv_bit = 1 if kv_dtype == ttnn.bfloat8_b else 0
        sc_d = self._get_sc_head_dev(hd)

        oq = ttnn.empty(
            (1, num_heads, seq_len, hd),
            dtype=out_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ok = ttnn.empty(
            (1, num_heads, seq_len, hd),
            dtype=kv_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ov = ttnn.empty(
            (1, num_heads, seq_len, hd),
            dtype=kv_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        key = ("qkv_nrs_v2", st, num_heads, hd_t, hgrp, in_bit, q_bit, kv_bit)
        cached = self._meta_cache.get(key)
        if cached is None:
            rt = self._tile_rt(st)
            r_ct = (
                [
                    QKV_NRS_CB_Q, QKV_NRS_CB_K, QKV_NRS_CB_V, QKV_NRS_CB_WQ, QKV_NRS_CB_WK,
                    QKV_NRS_CB_COS, QKV_NRS_CB_SIN, QKV_NRS_CB_TMAT, QKV_NRS_CB_SC, QKV_NRS_CB_EPS,
                    num_heads, hd_t, hgrp,
                ]
                + ttnn.TensorAccessorArgs(q_1).get_compile_time_args()
                + ttnn.TensorAccessorArgs(k_1).get_compile_time_args()
                + ttnn.TensorAccessorArgs(v_1).get_compile_time_args()
                + ttnn.TensorAccessorArgs(wq_32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(wk_32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(cos_fp32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(sin_fp32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(tmat_bf16).get_compile_time_args()
                + ttnn.TensorAccessorArgs(sc_d).get_compile_time_args()
                + ttnn.TensorAccessorArgs(self.eps_dev).get_compile_time_args()
            )
            c_ct = [
                QKV_NRS_CB_Q, QKV_NRS_CB_K, QKV_NRS_CB_V, QKV_NRS_CB_WQ, QKV_NRS_CB_WK,
                QKV_NRS_CB_COS, QKV_NRS_CB_SIN, QKV_NRS_CB_TMAT, QKV_NRS_CB_SC, QKV_NRS_CB_EPS,
                QKV_NRS_CB_SQ, QKV_NRS_CB_RSTD, QKV_NRS_CB_XN, QKV_NRS_CB_XROT, QKV_NRS_CB_TMP,
                QKV_NRS_CB_OQ, QKV_NRS_CB_OK, QKV_NRS_CB_OV,
                num_heads, hd_t, hgrp,
            ]
            w_ct = (
                [QKV_NRS_CB_OQ, QKV_NRS_CB_OK, QKV_NRS_CB_OV, st, num_heads, hd_t, hgrp]
                + ttnn.TensorAccessorArgs(oq).get_compile_time_args()
                + ttnn.TensorAccessorArgs(ok).get_compile_time_args()
                + ttnn.TensorAccessorArgs(ov).get_compile_time_args()
            )
            cbs = [
                self._cb(QKV_NRS_CB_Q, in_dt, in_tb, DOUBLE_BUF * tgrp),
                self._cb(QKV_NRS_CB_K, in_dt, in_tb, DOUBLE_BUF * tgrp),
                self._cb(QKV_NRS_CB_V, in_dt, in_tb, DOUBLE_BUF * tgrp),
                self._cb(QKV_NRS_CB_WQ, ttnn.bfloat16, BF16_TILE_BYTES, hd_t),
                self._cb(QKV_NRS_CB_WK, ttnn.bfloat16, BF16_TILE_BYTES, hd_t),
                self._cb(QKV_NRS_CB_COS, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF * hd_t),
                self._cb(QKV_NRS_CB_SIN, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF * hd_t),
                self._cb(QKV_NRS_CB_TMAT, ttnn.bfloat16, BF16_TILE_BYTES, 1),
                self._cb(QKV_NRS_CB_SC, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(QKV_NRS_CB_EPS, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(QKV_NRS_CB_SQ, ttnn.float32, FP32_TILE_BYTES, hgrp),
                self._cb(QKV_NRS_CB_RSTD, ttnn.float32, FP32_TILE_BYTES, hgrp),
                self._cb(QKV_NRS_CB_XN, ttnn.float32, FP32_TILE_BYTES, tgrp),
                self._cb(QKV_NRS_CB_XROT, ttnn.float32, FP32_TILE_BYTES, tgrp),
                self._cb(QKV_NRS_CB_TMP, ttnn.float32, FP32_TILE_BYTES, tgrp),
                self._cb(QKV_NRS_CB_OQ, out_dtype, q_tb, DOUBLE_BUF * tgrp),
                self._cb(QKV_NRS_CB_OK, kv_dtype, kv_tb, DOUBLE_BUF * tgrp),
                self._cb(QKV_NRS_CB_OV, kv_dtype, kv_tb, DOUBLE_BUF * tgrp),
            ]
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_qkv_nrs_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=c_ct,
                runtime_args=rt,
                common_runtime_args=[],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                    dst_full_sync_en=False,
                ),
            )
            prog_hash = _stable_prog_hash(key)
            cached = (rt, r_ct, w_ct, cbs, comp, prog_hash)
            self._meta_cache[key] = cached
        rt, r_ct, w_ct, cbs, comp, prog_hash = cached

        qa, ka, va = _dev_addrs(q_1), _dev_addrs(k_1), _dev_addrs(v_1)
        wqa, wka = _dev_addrs(wq_32), _dev_addrs(wk_32)
        cosa, sina, tmata = _dev_addrs(cos_fp32), _dev_addrs(sin_fp32), _dev_addrs(tmat_bf16)
        sca, epsa = _dev_addrs(sc_d), _dev_addrs(self.eps_dev)
        oqa, oka, ova = _dev_addrs(oq), _dev_addrs(ok), _dev_addrs(ov)

        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_qkv_nrs_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=r_ct,
                runtime_args=rt,
                common_runtime_args=[
                    qa[d], ka[d], va[d], wqa[d], wka[d], cosa[d], sina[d], tmata[d], sca[d], epsa[d],
                ],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_qkv_nrs_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=w_ct,
                runtime_args=rt,
                common_runtime_args=[oqa[d], oka[d], ova[d]],
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ov_ret = ttnn.generic_op(
            [q_1, k_1, v_1, wq_32, wk_32, cos_fp32, sin_fp32, tmat_bf16, sc_d, self.eps_dev, oq, ok, ov],
            mpd,
        )
        return oq, ok, ov_ret

    def qkv_nrs_halfsplit_bfp8(
        self,
        q_1: ttnn.Tensor,
        k_1: ttnn.Tensor,
        v_1: ttnn.Tensor,
        wq_32: ttnn.Tensor,
        wk_32: ttnn.Tensor,
        cos_hs_fp32: ttnn.Tensor,
        sin_hs_signed_fp32: ttnn.Tensor,
        num_heads: int,
        out_dtype=None,
        kv_dtype=None,
        out_seq_len: int | None = None,
        hgrp: int | None = None,
        math_fidelity=None,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
        """Fused per-head FP32 RMSNorm + Zero-JRot Half-Split RoPE + Q/K/V head-split (BF16/BFP8 inputs)."""
        if out_dtype is None:
            out_dtype = ttnn.bfloat8_b
        if kv_dtype is None:
            kv_dtype = out_dtype
        if math_fidelity is None:
            math_fidelity = ttnn.MathFidelity.HiFi4
        if num_heads <= 0:
            raise ValueError(f"num_heads must be > 0, got {num_heads}")
        seq_in = int(q_1.shape[-2])
        seq_len = seq_in if out_seq_len is None else int(out_seq_len)
        if seq_len <= 0 or seq_len > seq_in:
            raise ValueError(f"out_seq_len={seq_len} must be in [1, {seq_in}]")
        dim = int(q_1.shape[-1])
        if (dim % num_heads) != 0:
            raise ValueError(f"q_1 width {dim} is not divisible by num_heads={num_heads}")
        hd = dim // num_heads
        if hd <= 0 or (hd % (2 * TILE_SIZE)) != 0:
            raise ValueError(f"head_dim must be a positive multiple of {2 * TILE_SIZE} for half-split RoPE, got {hd}")
        st = (seq_len + TILE_SIZE - 1) // TILE_SIZE
        hd_t = hd // TILE_SIZE
        if hgrp is None:
            eff_hgrp = next((g for g in QKV_HS_HGRP_CANDIDATES if (num_heads % g) == 0), 1)
        else:
            if hgrp <= 0 or (num_heads % hgrp) != 0:
                raise ValueError(f"hgrp={hgrp} must divide num_heads={num_heads}")
            eff_hgrp = int(hgrp)
        tgrp = eff_hgrp * hd_t
        in_dt = q_1.dtype
        in_tb = _tile_bytes(in_dt)
        in_bit = 1 if in_dt == ttnn.bfloat8_b else 0
        q_tb = _tile_bytes(out_dtype)
        kv_tb = _tile_bytes(kv_dtype)
        q_bit = 1 if out_dtype == ttnn.bfloat8_b else 0
        kv_bit = 1 if kv_dtype == ttnn.bfloat8_b else 0
        mf_key = str(math_fidelity)
        sc_d = self._get_sc_head_dev(hd)

        oq = ttnn.empty(
            (1, num_heads, seq_len, hd),
            dtype=out_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ok = ttnn.empty(
            (1, num_heads, seq_len, hd),
            dtype=kv_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ov = ttnn.empty(
            (1, num_heads, seq_len, hd),
            dtype=kv_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        rt = self._tile_rt(st)
        key = ("qkv_nrs_hs_v1", num_heads, hd_t, eff_hgrp, in_bit, q_bit, kv_bit, mf_key)
        cached = self._meta_cache.get(key)
        if cached is None:
            r_ct = (
                [
                    QKV_HS_CB_Q, QKV_HS_CB_K, QKV_HS_CB_V, QKV_HS_CB_WQ, QKV_HS_CB_WK,
                    QKV_HS_CB_COS, QKV_HS_CB_SIN, QKV_HS_CB_SC, QKV_HS_CB_EPS,
                    num_heads, hd_t, eff_hgrp,
                ]
                + ttnn.TensorAccessorArgs(q_1).get_compile_time_args()
                + ttnn.TensorAccessorArgs(k_1).get_compile_time_args()
                + ttnn.TensorAccessorArgs(v_1).get_compile_time_args()
                + ttnn.TensorAccessorArgs(wq_32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(wk_32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(cos_hs_fp32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(sin_hs_signed_fp32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(sc_d).get_compile_time_args()
                + ttnn.TensorAccessorArgs(self.eps_dev).get_compile_time_args()
            )
            c_ct = [
                QKV_HS_CB_Q, QKV_HS_CB_K, QKV_HS_CB_V, QKV_HS_CB_WQ, QKV_HS_CB_WK,
                QKV_HS_CB_COS, QKV_HS_CB_SIN, QKV_HS_CB_SC, QKV_HS_CB_EPS,
                QKV_HS_CB_SQ, QKV_HS_CB_RSTD, QKV_HS_CB_XN, QKV_HS_CB_XROT, QKV_HS_CB_TMP,
                QKV_HS_CB_OQ, QKV_HS_CB_OK, QKV_HS_CB_OV,
                num_heads, hd_t, eff_hgrp,
            ]
            w_ct = (
                [QKV_HS_CB_OQ, QKV_HS_CB_OK, QKV_HS_CB_OV, num_heads, hd_t, eff_hgrp]
                + ttnn.TensorAccessorArgs(oq).get_compile_time_args()
                + ttnn.TensorAccessorArgs(ok).get_compile_time_args()
                + ttnn.TensorAccessorArgs(ov).get_compile_time_args()
            )
            cbs = [
                self._cb(QKV_HS_CB_Q, in_dt, in_tb, DOUBLE_BUF * tgrp),
                self._cb(QKV_HS_CB_K, in_dt, in_tb, DOUBLE_BUF * tgrp),
                self._cb(QKV_HS_CB_V, in_dt, in_tb, DOUBLE_BUF * tgrp),
                self._cb(QKV_HS_CB_WQ, ttnn.bfloat16, BF16_TILE_BYTES, hd_t),
                self._cb(QKV_HS_CB_WK, ttnn.bfloat16, BF16_TILE_BYTES, hd_t),
                self._cb(QKV_HS_CB_COS, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF * hd_t),
                self._cb(QKV_HS_CB_SIN, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF * hd_t),
                self._cb(QKV_HS_CB_SC, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(QKV_HS_CB_EPS, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(QKV_HS_CB_SQ, ttnn.float32, FP32_TILE_BYTES, eff_hgrp),
                self._cb(QKV_HS_CB_RSTD, ttnn.float32, FP32_TILE_BYTES, eff_hgrp),
                self._cb(QKV_HS_CB_XN, ttnn.float32, FP32_TILE_BYTES, tgrp),
                self._cb(QKV_HS_CB_XROT, ttnn.float32, FP32_TILE_BYTES, tgrp),
                self._cb(QKV_HS_CB_TMP, ttnn.float32, FP32_TILE_BYTES, tgrp),
                self._cb(QKV_HS_CB_OQ, out_dtype, q_tb, DOUBLE_BUF * tgrp),
                self._cb(QKV_HS_CB_OK, kv_dtype, kv_tb, DOUBLE_BUF * tgrp),
                self._cb(QKV_HS_CB_OV, kv_dtype, kv_tb, DOUBLE_BUF * tgrp),
            ]
            prog_hash = _stable_prog_hash(key)
            cached = (r_ct, c_ct, w_ct, cbs, math_fidelity, prog_hash)
            self._meta_cache[key] = cached
        r_ct, c_ct, w_ct, cbs, cached_mf, prog_hash = cached
        comp = ttnn.KernelDescriptor(
            kernel_source=self.paths["h3_qkv_nrs_hs_compute.cpp"],
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.core_grid,
            compile_time_args=c_ct,
            runtime_args=rt,
            common_runtime_args=[],
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=cached_mf,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                dst_full_sync_en=False,
            ),
        )

        qa, ka, va = _dev_addrs(q_1), _dev_addrs(k_1), _dev_addrs(v_1)
        wqa, wka = _dev_addrs(wq_32), _dev_addrs(wk_32)
        cosa, sina = _dev_addrs(cos_hs_fp32), _dev_addrs(sin_hs_signed_fp32)
        sca, epsa = _dev_addrs(sc_d), _dev_addrs(self.eps_dev)
        oqa, oka, ova = _dev_addrs(oq), _dev_addrs(ok), _dev_addrs(ov)

        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_qkv_nrs_hs_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=r_ct,
                runtime_args=rt,
                common_runtime_args=[
                    qa[d], ka[d], va[d], wqa[d], wka[d], cosa[d], sina[d], sca[d], epsa[d],
                ],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_qkv_nrs_hs_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=w_ct,
                runtime_args=rt,
                common_runtime_args=[oqa[d], oka[d], ova[d], st],
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ov_ret = ttnn.generic_op(
            [q_1, k_1, v_1, wq_32, wk_32, cos_hs_fp32, sin_hs_signed_fp32, sc_d, self.eps_dev, oq, ok, ov],
            mpd,
        )
        return oq, ok, ov_ret


    def qwen_gqa_qkv_nrs(
        self,
        qkv_4d: ttnn.Tensor,
        wq_32: ttnn.Tensor,
        wk_32: ttnn.Tensor,
        cos_fp32: ttnn.Tensor,
        sin_fp32: ttnn.Tensor,
        nh_q: int,
        nh_kv: int,
        out_dtype=None,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
        """Single-launch fused GQA split + per-head Full-FP32 RMSNorm + zero-jrot half-rotated FP32 RoPE."""
        if out_dtype is None:
            out_dtype = ttnn.bfloat16
        if nh_q <= 0 or nh_kv <= 0:
            raise ValueError(f"nh_q and nh_kv must be > 0, got nh_q={nh_q}, nh_kv={nh_kv}")
        seq_len = int(qkv_4d.shape[-2])
        width = int(qkv_4d.shape[-1])
        expected_w = (nh_q + 2 * nh_kv) * QKV_NRS_HEAD_DIM
        if width != expected_w:
            raise ValueError(f"qkv_4d width {width} != expected {expected_w} for nh_q={nh_q}, nh_kv={nh_kv}")
        st = (seq_len + TILE_SIZE - 1) // TILE_SIZE
        out_tb = _tile_bytes(out_dtype)
        out_bit = 1 if out_dtype == ttnn.bfloat8_b else 0
        sc_d = self._get_sc_head_dev(QKV_NRS_HEAD_DIM)

        oq = ttnn.empty(
            (1, nh_q, seq_len, QKV_NRS_HEAD_DIM),
            dtype=out_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ok = ttnn.empty(
            (1, nh_kv, seq_len, QKV_NRS_HEAD_DIM),
            dtype=out_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ov = ttnn.empty(
            (1, nh_kv, seq_len, QKV_NRS_HEAD_DIM),
            dtype=out_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        key = ("qwen_gqa_v2", nh_q, nh_kv, out_bit)
        cached = self._meta_cache.get(key)
        if cached is None:
            r_ct = (
                [
                    QWEN_GQA_CB_Q, QWEN_GQA_CB_K, QWEN_GQA_CB_V, QWEN_GQA_CB_WQ, QWEN_GQA_CB_WK,
                    QWEN_GQA_CB_COS, QWEN_GQA_CB_SIN, QWEN_GQA_CB_SC, QWEN_GQA_CB_EPS,
                    nh_q, nh_kv, QWEN_GQA_HD_T,
                ]
                + ttnn.TensorAccessorArgs(qkv_4d).get_compile_time_args()
                + ttnn.TensorAccessorArgs(wq_32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(wk_32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(cos_fp32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(sin_fp32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(sc_d).get_compile_time_args()
                + ttnn.TensorAccessorArgs(self.eps_dev).get_compile_time_args()
            )
            c_ct = [
                QWEN_GQA_CB_Q, QWEN_GQA_CB_K, QWEN_GQA_CB_V, QWEN_GQA_CB_WQ, QWEN_GQA_CB_WK,
                QWEN_GQA_CB_COS, QWEN_GQA_CB_SIN, QWEN_GQA_CB_SC, QWEN_GQA_CB_EPS,
                QWEN_GQA_CB_SQ, QWEN_GQA_CB_RSTD, QWEN_GQA_CB_XN, QWEN_GQA_CB_XNORM,
                QWEN_GQA_CB_TMP, QWEN_GQA_CB_ROTS,
                QWEN_GQA_CB_OQ, QWEN_GQA_CB_OK, QWEN_GQA_CB_OV,
                nh_q, nh_kv,
            ]
            w_ct = (
                [QWEN_GQA_CB_OQ, QWEN_GQA_CB_OK, QWEN_GQA_CB_OV, nh_q, nh_kv, QWEN_GQA_HD_T]
                + ttnn.TensorAccessorArgs(oq).get_compile_time_args()
                + ttnn.TensorAccessorArgs(ok).get_compile_time_args()
                + ttnn.TensorAccessorArgs(ov).get_compile_time_args()
            )
            cbs = [
                self._cb(QWEN_GQA_CB_Q, ttnn.bfloat16, BF16_TILE_BYTES, DOUBLE_BUF * QWEN_GQA_HD_T),
                self._cb(QWEN_GQA_CB_K, ttnn.bfloat16, BF16_TILE_BYTES, DOUBLE_BUF * QWEN_GQA_HD_T),
                self._cb(QWEN_GQA_CB_V, ttnn.bfloat16, BF16_TILE_BYTES, DOUBLE_BUF * QWEN_GQA_HD_T),
                self._cb(QWEN_GQA_CB_WQ, ttnn.bfloat16, BF16_TILE_BYTES, QWEN_GQA_HD_T),
                self._cb(QWEN_GQA_CB_WK, ttnn.bfloat16, BF16_TILE_BYTES, QWEN_GQA_HD_T),
                self._cb(QWEN_GQA_CB_COS, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF * QWEN_GQA_HD_T),
                self._cb(QWEN_GQA_CB_SIN, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF * QWEN_GQA_HD_T),
                self._cb(QWEN_GQA_CB_SC, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(QWEN_GQA_CB_EPS, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(QWEN_GQA_CB_SQ, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(QWEN_GQA_CB_RSTD, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(QWEN_GQA_CB_XN, ttnn.float32, FP32_TILE_BYTES, QWEN_GQA_HD_T),
                self._cb(QWEN_GQA_CB_XNORM, ttnn.float32, FP32_TILE_BYTES, QWEN_GQA_HD_T),
                self._cb(QWEN_GQA_CB_TMP, ttnn.float32, FP32_TILE_BYTES, QWEN_GQA_HD_T),
                self._cb(QWEN_GQA_CB_ROTS, ttnn.float32, FP32_TILE_BYTES, QWEN_GQA_HD_T),
                self._cb(QWEN_GQA_CB_OQ, out_dtype, out_tb, DOUBLE_BUF * QWEN_GQA_HD_T),
                self._cb(QWEN_GQA_CB_OK, out_dtype, out_tb, DOUBLE_BUF * QWEN_GQA_HD_T),
                self._cb(QWEN_GQA_CB_OV, out_dtype, out_tb, DOUBLE_BUF * QWEN_GQA_HD_T),
            ]
            comp_cfg = ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                dst_full_sync_en=False,
            )
            prog_hash = _stable_prog_hash(key)
            cached = (r_ct, c_ct, w_ct, cbs, comp_cfg, prog_hash)
            self._meta_cache[key] = cached
        r_ct, c_ct, w_ct, cbs, comp_cfg, prog_hash = cached
        rt = self._tile_rt(st * (nh_q + 2 * nh_kv))
        comp_key = ("qwen_gqa_comp", nh_q, nh_kv, out_bit, st)
        comp = self._meta_cache.get(comp_key)
        if comp is None:
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_qwen_gqa_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=c_ct,
                runtime_args=rt,
                common_runtime_args=[],
                config=comp_cfg,
            )
            self._meta_cache[comp_key] = comp

        qkva = _dev_addrs(qkv_4d)
        wqa, wka = _dev_addrs(wq_32), _dev_addrs(wk_32)
        cosa, sina = _dev_addrs(cos_fp32), _dev_addrs(sin_fp32)
        sca, epsa = _dev_addrs(sc_d), _dev_addrs(self.eps_dev)
        oqa, oka, ova = _dev_addrs(oq), _dev_addrs(ok), _dev_addrs(ov)

        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_qwen_gqa_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=r_ct,
                runtime_args=rt,
                common_runtime_args=[qkva[d], wqa[d], wka[d], cosa[d], sina[d], sca[d], epsa[d]],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_qwen_gqa_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=w_ct,
                runtime_args=rt,
                common_runtime_args=[oqa[d], oka[d], ova[d], st],
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ov_ret = ttnn.generic_op(
            [qkv_4d, wq_32, wk_32, cos_fp32, sin_fp32, sc_d, self.eps_dev, oq, ok, ov],
            mpd,
        )
        return oq, ok, ov_ret

    def gelu_tanh_fp32(self, x_4d: ttnn.Tensor) -> ttnn.Tensor:
        """Exact Full-FP32 tanh-GELU matching F.gelu(x, approximate='tanh') via Blackhole SFPU gelu_tanh_tile."""
        shp = [int(v) for v in x_4d.shape]
        h_t = (shp[-2] + TILE_SIZE - 1) // TILE_SIZE
        w_t = (shp[-1] + TILE_SIZE - 1) // TILE_SIZE
        lead = 1
        for v in shp[:-2]:
            lead *= v
        total_tiles = lead * h_t * w_t
        out = ttnn.empty(
            tuple(shp),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        key = ("gelu_tanh_fp32", total_tiles)
        cached = self._meta_cache.get(key)
        if cached is None:
            rt = self._tile_rt(total_tiles)
            r_ct = [GELU_TANH_CB_IN, GELU_TANH_CHUNK] + ttnn.TensorAccessorArgs(x_4d).get_compile_time_args()
            c_ct = [GELU_TANH_CB_IN, GELU_TANH_CB_OUT, GELU_TANH_CHUNK]
            w_ct = [GELU_TANH_CB_OUT, GELU_TANH_CHUNK] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
            cbs = [
                self._cb(GELU_TANH_CB_IN, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF * GELU_TANH_CHUNK),
                self._cb(GELU_TANH_CB_OUT, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF * GELU_TANH_CHUNK),
            ]
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_gelu_tanh_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=c_ct,
                runtime_args=rt,
                common_runtime_args=[],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                    dst_full_sync_en=False,
                ),
            )
            prog_hash = _stable_prog_hash(key)
            cached = (rt, r_ct, w_ct, cbs, comp, prog_hash)
            self._meta_cache[key] = cached
        rt, r_ct, w_ct, cbs, comp, prog_hash = cached
        xa, oa = _dev_addrs(x_4d), _dev_addrs(out)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_gelu_tanh_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=r_ct,
                runtime_args=rt,
                common_runtime_args=[xa[d]],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_gelu_tanh_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=w_ct,
                runtime_args=rt,
                common_runtime_args=[oa[d]],
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        return ttnn.generic_op([x_4d, out], mpd)

    @staticmethod
    def _unpack_fp32_cfg(fp32_cbs: tuple[int, ...]) -> ttnn.ComputeConfigDescriptor:
        cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        fp32_set = set(fp32_cbs)
        cfg.unpack_to_dest_mode = [
            ttnn.UnpackToDestMode.UnpackToDestFp32 if cb in fp32_set else ttnn.UnpackToDestMode.Default
            for cb in range(NUM_CIRCULAR_BUFFERS)
        ]
        return cfg

    def vit_split_bf16_pair(self, x_f32: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Single-pass L1 exact FP32 -> (ah_bf16, al_bf16) split (replaces 4 DRAM-bouncing TTNN ops!)."""
        s0, s1, s2, s3 = [int(v) for v in x_f32.shape]
        n_tiles = s0 * s1 * ((s2 + TILE_SIZE - 1) // TILE_SIZE) * ((s3 + TILE_SIZE - 1) // TILE_SIZE)
        ah = self._empty_like_or_new(x_f32, ttnn.bfloat16)
        al = self._empty_like_or_new(x_f32, ttnn.bfloat16)
        key = ("vit_split_bf16_v2", n_tiles)
        cached = self._meta_cache.get(key)
        if cached is None:
            rt = self._tile_rt(n_tiles)
            r_ct = [VIT_SPLIT_CB_IN, VIT_K_CHUNK] + ttnn.TensorAccessorArgs(x_f32).get_compile_time_args()
            w_ct = (
                [VIT_SPLIT_CB_AH, VIT_SPLIT_CB_AL, VIT_K_CHUNK]
                + ttnn.TensorAccessorArgs(ah).get_compile_time_args()
                + ttnn.TensorAccessorArgs(al).get_compile_time_args()
            )
            c_ct = [VIT_SPLIT_CB_IN, VIT_SPLIT_CB_AH_TMP, VIT_SPLIT_CB_AH, VIT_SPLIT_CB_AL, VIT_K_CHUNK]
            cbs = [
                self._cb(VIT_SPLIT_CB_IN, ttnn.float32, FP32_TILE_BYTES, VIT_K_CHUNK * DOUBLE_BUF),
                self._cb(VIT_SPLIT_CB_AH_TMP, ttnn.bfloat16, BF16_TILE_BYTES, VIT_K_CHUNK),
                self._cb(VIT_SPLIT_CB_AH, ttnn.bfloat16, BF16_TILE_BYTES, VIT_K_CHUNK * DOUBLE_BUF),
                self._cb(VIT_SPLIT_CB_AL, ttnn.bfloat16, BF16_TILE_BYTES, VIT_K_CHUNK * DOUBLE_BUF),
            ]
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_vit_split_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=c_ct,
                runtime_args=rt,
                config=self._unpack_fp32_cfg((VIT_SPLIT_CB_IN,)),
            )
            prog_hash = _stable_prog_hash(key)
            cached = (rt, r_ct, w_ct, cbs, comp, prog_hash)
            self._meta_cache[key] = cached
        rt, r_ct, w_ct, cbs, comp, prog_hash = cached
        xa, aha, ala = _dev_addrs(x_f32), _dev_addrs(ah), _dev_addrs(al)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_gelu_tanh_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=r_ct,
                runtime_args=rt,
                common_runtime_args=[xa[d]],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_vit_split_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=w_ct,
                runtime_args=rt,
                common_runtime_args=[aha[d], ala[d]],
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ttnn.generic_op([x_f32, ah, al], mpd)
        return ah, al

    def vit_tanh_gelu_fp32(self, x_f32: ttnn.Tensor) -> ttnn.Tensor:
        """Exact IEEE-754 FP32 tanh-GELU in L1 via tanh_tile (replaces 9 TTNN ops; zero gelu_tanh_tile bias!)."""
        s0, s1, s2, s3 = [int(v) for v in x_f32.shape]
        n_tiles = s0 * s1 * ((s2 + TILE_SIZE - 1) // TILE_SIZE) * ((s3 + TILE_SIZE - 1) // TILE_SIZE)
        out = self._empty_like_or_new(x_f32, ttnn.float32)
        key = ("vit_tanh_gelu_fp32_v2", n_tiles)
        cached = self._meta_cache.get(key)
        if cached is None:
            rt = self._tile_rt(n_tiles)
            r_ct = [VIT_GELU_CB_IN, VIT_GELU_CHUNK] + ttnn.TensorAccessorArgs(x_f32).get_compile_time_args()
            w_ct = [VIT_GELU_CB_OUT, VIT_GELU_CHUNK] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
            c_ct = [VIT_GELU_CB_IN, VIT_GELU_CB_OUT, VIT_GELU_CHUNK]
            cbs = [
                self._cb(VIT_GELU_CB_IN, ttnn.float32, FP32_TILE_BYTES, VIT_GELU_CHUNK * DOUBLE_BUF),
                self._cb(VIT_GELU_CB_OUT, ttnn.float32, FP32_TILE_BYTES, VIT_GELU_CHUNK * DOUBLE_BUF),
            ]
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_vit_tanh_gelu_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=c_ct,
                runtime_args=rt,
                config=self._unpack_fp32_cfg((VIT_GELU_CB_IN,)),
            )
            prog_hash = _stable_prog_hash(key)
            cached = (rt, r_ct, w_ct, cbs, comp, prog_hash)
            self._meta_cache[key] = cached
        rt, r_ct, w_ct, cbs, comp, prog_hash = cached
        xa, oa = _dev_addrs(x_f32), _dev_addrs(out)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_gelu_tanh_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=r_ct,
                runtime_args=rt,
                common_runtime_args=[xa[d]],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_gelu_tanh_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=w_ct,
                runtime_args=rt,
                common_runtime_args=[oa[d]],
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        return ttnn.generic_op([x_f32, out], mpd)

    def vit_sum4_bias_res_fp32(
        self,
        g_4shard_f32: ttnn.Tensor,
        bias_f32: ttnn.Tensor | None = None,
        res_f32: ttnn.Tensor | None = None,
    ) -> ttnn.Tensor:
        """Exact IEEE-754 FP32 4-shard reduction + bias + optional residual in 1 L1 pass (replaces 9 TTNN ops!)."""
        s0, s1, s2, s3 = [int(v) for v in g_4shard_f32.shape]
        if s0 != VIT_SUM4_SHARDS:
            raise ValueError(f"vit_sum4_bias_res_fp32 expects dim0={VIT_SUM4_SHARDS}, got {s0}")
        st = (s2 + TILE_SIZE - 1) // TILE_SIZE
        w_t = s3 // TILE_SIZE
        shard_tiles = s1 * st * w_t
        has_b = 1 if bias_f32 is not None else 0
        has_r = 1 if res_f32 is not None else 0
        b_ref = g_4shard_f32 if bias_f32 is None else bias_f32
        r_ref = g_4shard_f32 if res_f32 is None else res_f32
        out = ttnn.empty(
            (1, s1, s2, s3),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        key = ("vit_sum4_f32_v3", shard_tiles, w_t, has_b, has_r)
        cached = self._meta_cache.get(key)
        if cached is None:
            rt = self._tile_rt(shard_tiles)
            r_ct = (
                [VIT_SUM4_CB_G, VIT_SUM4_CB_B, VIT_SUM4_CB_R, w_t, has_b, has_r]
                + ttnn.TensorAccessorArgs(g_4shard_f32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(b_ref).get_compile_time_args()
                + ttnn.TensorAccessorArgs(r_ref).get_compile_time_args()
            )
            w_ct = [VIT_SUM4_CB_OUT, 1] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
            c_ct = [VIT_SUM4_CB_G, VIT_SUM4_CB_B, VIT_SUM4_CB_R, VIT_SUM4_CB_T4, VIT_SUM4_CB_OUT, w_t, has_b, has_r]
            cbs = [
                self._cb(VIT_SUM4_CB_G, ttnn.float32, FP32_TILE_BYTES, VIT_SUM4_SHARDS * DOUBLE_BUF),
                self._cb(VIT_SUM4_CB_B, ttnn.float32, FP32_TILE_BYTES, w_t if has_b else 1),
                self._cb(VIT_SUM4_CB_R, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF if has_r else 1),
                self._cb(VIT_SUM4_CB_T4, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(VIT_SUM4_CB_OUT, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF),
            ]
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_vit_sum4_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=c_ct,
                runtime_args=rt,
                config=self._unpack_fp32_cfg((VIT_SUM4_CB_G, VIT_SUM4_CB_B, VIT_SUM4_CB_R, VIT_SUM4_CB_T4)),
            )
            prog_hash = _stable_prog_hash(key)
            cached = (rt, r_ct, w_ct, cbs, comp, prog_hash)
            self._meta_cache[key] = cached
        rt, r_ct, w_ct, cbs, comp, prog_hash = cached
        ga, ba, ra, oa = _dev_addrs(g_4shard_f32), _dev_addrs(b_ref), _dev_addrs(r_ref), _dev_addrs(out)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_vit_sum4_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=r_ct,
                runtime_args=rt,
                common_runtime_args=[ga[d], ba[d], ra[d], shard_tiles],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["h3_gelu_tanh_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=w_ct,
                runtime_args=rt,
                common_runtime_args=[oa[d]],
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        io_ts = [g_4shard_f32, out]
        if bias_f32 is not None:
            io_ts.insert(-1, bias_f32)
        if res_f32 is not None:
            io_ts.insert(-1, res_f32)
        return ttnn.generic_op(io_ts, mpd)
