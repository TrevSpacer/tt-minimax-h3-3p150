#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Blackhole P150 MeshProgramDescriptor C++ kernels + Conv3d VAE pair for Co-Resident TP=4 FLUX 3.

Provides two hardware-layer building blocks on a shared MeshDevice(1, tp):
  1. Flux3MeshKernels:
       - layernorm_seg3:            1-pass L1 FP32 LayerNorm + 3-segment affine -> BF16/BFP8 (0 CCL)
       - addcmul_seg3:              Row-major coalesced x + p * g[seg] (0 CCL)
       - addcmul_layernorm_seg3_v2: Fused addcmul + next-block FP32 LayerNorm w/ L1 packer-acc variance (0 CCL)
       - pup_gdn_step_tp4:          8-core/card (32 cores across 4 cards) fused FP32 Qwen3.5 GDN decode step
  2. Flux3VaePair:
       - Zero-L1_SMALL Conv3d Flux2VaeDecoder (swept 11x10 blockings + Welford HiFi4/FP32 GroupNorm + uint8 postprocess)
       - Zero-L1_SMALL Conv3d Flux2VaeEncoder (Welford HiFi4/FP32 GroupNorm)
       Both replicated on MeshDevice(1, tp) with shard-0 readback (0 B l1_small_size!).
"""
from __future__ import annotations

import itertools
import os
import struct
import sys

import numpy as np

TT_DIT_SRC = os.environ.get("TT_DIT_SRC") or os.environ.get("TT_METAL_HOME") or os.path.expanduser("~/tt-metal")
if TT_DIT_SRC not in sys.path and os.path.isdir(TT_DIT_SRC):
    sys.path.insert(0, TT_DIT_SRC)
import torch

try:
    import ttnn
except ImportError:
    ttnn = None

from h3_bh_kernels import (
    BF16_TILE_BYTES,
    BFP8_TILE_BYTES,
    DOUBLE_BUF,
    FP32_TILE_BYTES,
    TILE_SIZE,
    _dev_addrs,
    _stable_prog_hash,
    plan_rle_row_mcast,
)

# --- Hardware & Kernel Constants (Rule 2a) ---
FLUX3_KERNEL_DIR = "/tmp/h3_flux3_kernels_cpp"
FLUX3_LN_EPS = 1e-6
FLUX3_MIN_CUSTOM_SEQ_LEN = 1024
FLUX3_ACM_STREAM_PAGES = 16
FLUX3_LN_SCRATCH_PAGES = 4
FLUX3_LN_OUT_PAGES = 8
FLUX3_FUSED_BATCH = 8
FLUX3_FUSED_IO_PAGES = 16
FLUX3_MCAST_SEM_READY = 0
FLUX3_MCAST_SEM_DONE = 1
VAE_WPAR_FACTOR = 4
VAE_WPAR_CCL_LINKS = 2
VAE_WPAR_CONV_OUT_BLOCKING = (128, 32, 32, 16)
VAE_WPAR_SHARD_DIM = 2
VAE_D2H_WORKERS = 4
VAE_LAT_DOWNSAMPLE = 8
VAE_UNPATCH_PERMUTE = [0, 1, 4, 2, 5, 3]
VAE_ENC_FALLBACK_BLOCKING = (128, 64, 8, 8)
VAE_MID_ATTN_NUM_GROUPS = 32
VAE_MID_ATTN_CHANNELS = 512
VAE_MID_ATTN_EPS = 1e-6
VAE_MID_ATTN_SDPA_CHUNKS = (128, 64, 32)
VAE_WSHARD_BATCH = 32
VAE_WSHARD_STICK_BYTES = 64
VAE_GN_MAX_CT = 16
VAE_GN_NUM_GROUPS = 32
VAE_GN_STATS_COLS = 64
VAE_GN_STATS_ROW_BYTES = 256
VAE_GN_P1_SCR_PAGES = 10
VAE_GN_P2_SCR_PAGES = 10
VAE_GN_ROW_TILE_BUDGET = 32
VAE_GN_SEM0_ID = 0
VAE_GN_P1_CB_X = 0
VAE_GN_P1_CB_ONES = 1
VAE_GN_P1_CB_SUM = 2
VAE_GN_P1_CB_SQ = 3
VAE_GN_P1_CB_OSUM = 16
VAE_GN_P1_CB_OSQ = 17
VAE_GN_P1_CB_SCR = 18
VAE_GN_P2_CB_X = 0
VAE_GN_P2_CB_A = 1
VAE_GN_P2_CB_B = 2
VAE_GN_P2_CB_TMP = 3
VAE_GN_P2_CB_SCR = 4
VAE_GN_P2_CB_OUT = 16

ACM_CB_X = 0
ACM_CB_P = 1
ACM_CB_G = 2
ACM_CB_TMP = 3
ACM_CB_OUT = 16

LN_CB_X = 0
LN_CB_W = 1
LN_CB_B = 2
LN_CB_SC = 3
LN_CB_EPS = 4
LN_CB_MEAN = 5
LN_CB_RSTD = 6
LN_CB_XC = 7
LN_CB_TMP = 8
LN_CB_ACC = 10
LN_CB_NORM = 11
LN_CB_OUT = 16

FUSED_CB_G = 0
FUSED_CB_W = 1
FUSED_CB_B = 2
FUSED_CB_X = 3
FUSED_CB_P = 4
FUSED_CB_SC = 5
FUSED_CB_EPS = 6
FUSED_CB_MEAN = 7
FUSED_CB_RSTD = 8
FUSED_CB_ACC = 9
FUSED_CB_TMP = 10
FUSED_CB_NORM = 11
FUSED_CB_XNEW = 12
FUSED_CB_XC = 13
FUSED_CB_OUT_X = 16
FUSED_CB_OUT_XC = 17

PUP_GDN_HEADS_PER_CARD = 8
PUP_GDN_V_SPLITS = 4
PUP_GDN_CORES_32 = PUP_GDN_HEADS_PER_CARD * PUP_GDN_V_SPLITS
PUP_GDN_SEM0_ID = 0
PUP_GDN_SEM1_ID = 1
PUP_GDN_SEM2_ID = 2
PUP_GDN_CB_VSEND = 29
PUP_DEC_SWIGLU_TILES_PER_CORE_16 = 6
PUP_GDN_K_TILE_OFF = 16
PUP_GDN_CONST_TILES = 4
PUP_GDN_CONST_INV128_IDX = 2
PUP_GDN_CONST_EPS_IDX = 3
PUP_GDN_VD_DIM = 128.0
PUP_GDN_PRE_SHIFT_TILES = 6
PUP_GDN_PRE_MASK_TILES = 33
PUP_GDN_PRE_QKV_TILES = 64
PUP_GDN_PRE_Q_TILES = 16
PUP_GDN_PRE_K_TILES = 16
PUP_GDN_PRE_V_TILES = 32
PUP_GDN_PRE_Z_TILE_OFF = 64
PUP_GDN_PRE_BA_TILE_OFF = 96
PUP_GDN_HEAD_TILES = 4
PUP_GDN_CB_IN_X = 0
PUP_GDN_CB_IN_W = 1
PUP_GDN_CB_Z = 2
PUP_GDN_CB_NORM_W = 3
PUP_GDN_CB_SCALARS = 4
PUP_GDN_CB_S_IN = 5
PUP_GDN_CB_SC1 = 6
PUP_GDN_CB_SC128 = 7
PUP_GDN_CB_EPS = 8
PUP_GDN_CB_Q = 9
PUP_GDN_CB_K = 10
PUP_GDN_CB_V = 11
PUP_GDN_CB_D = 12
PUP_GDN_CB_BETA = 13
PUP_GDN_CB_K_COL = 14
PUP_GDN_CB_DELTA = 15
PUP_GDN_CB_OUT_F32 = 16
PUP_GDN_CB_TMP = 17
PUP_GDN_CB_TMP2 = 18
PUP_GDN_CB_STMP = 19
PUP_GDN_CB_S_OUT = 20
PUP_GDN_CB_OUT_BF16 = 21
PUP_GDN_CB_SCRATCH = 22
PUP_GDN_SCRATCH_PAGES = 14
PUP_GDN_CB_RED1 = 23
PUP_GDN_CB_Q_NORM = 24
PUP_GDN_CB_K_NORM = 25
PUP_GDN_CB_PSUM = 26
PUP_GDN_CB_GSUM = 27
PUP_GDN_CB_W_SCR = 28
PUP_DEC_SWIGLU_TILES_PER_CORE = 12
PUP_DEC_RMS_TILES_PER_CORE = 16
PUP_DEC_RMS_CB_H = 0
PUP_DEC_RMS_CB_D = 1
PUP_DEC_RMS_CB_W = 2
PUP_DEC_RMS_CB_SC1 = 3
PUP_DEC_RMS_CB_RED1 = 4
PUP_DEC_RMS_CB_PSUM = 5
PUP_DEC_RMS_CB_GSUM = 6
PUP_DEC_RMS_CB_INV = 7
PUP_DEC_RMS_CB_HFP = 8
PUP_DEC_RMS_CB_TMP = 9
PUP_DEC_RMS_CB_SCR = 10
PUP_DEC_RMS_CB_HOUT = 16
PUP_DEC_RMS_CB_NOUT = 17
PUP_DEC_ATTN_GATE_TILES = 4
PUP_DEC_ATTN_GATE_CB_A = 0
PUP_DEC_ATTN_GATE_CB_G = 1
PUP_DEC_ATTN_GATE_CB_SIG = 2
PUP_DEC_ATTN_GATE_CB_OUT = 16
PUP_DEC_ATTN_PREP_CORES = 5
PUP_DEC_ATTN_PREP_TILES = 8
PUP_DEC_ATTN_PREP_ROPE_TILES = 2
PUP_DEC_ATTN_PREP_SCR_PAGES = 32
PUP_DEC_ATTN_PREP_SEM0_ID = 0
PUP_DEC_ATTN_PREP_CB_X = 0
PUP_DEC_ATTN_PREP_CB_W = 1
PUP_DEC_ATTN_PREP_CB_COS = 2
PUP_DEC_ATTN_PREP_CB_SIN = 3
PUP_DEC_ATTN_PREP_CB_SC1 = 4
PUP_DEC_ATTN_PREP_CB_XFP = 5
PUP_DEC_ATTN_PREP_CB_RED1 = 6
PUP_DEC_ATTN_PREP_CB_INV = 7
PUP_DEC_ATTN_PREP_CB_NORM = 8
PUP_DEC_ATTN_PREP_CB_TMP = 9
PUP_DEC_ATTN_PREP_CB_WSCR = 10
PUP_DEC_ATTN_PREP_CB_OUT = 16
PUP_DEC_ARGMAX_CORES = 16
PUP_DEC_ARGMAX_CORES_8 = 8
PUP_DEC_ARGMAX_TILES_PER_CORE = 61
PUP_DEC_ARGMAX_HALF_COLS = 31232
PUP_DEC_ARGMAX_VOCAB_LOCAL = 62080
PUP_DEC_ARGMAX_SCR_PAGES = 4
PUP_DEC_ARGMAX_PAIR_COLS = 4
PUP_DEC_ARGMAX_PAIR_BYTES = 16
PUP_DEC_ARGMAX_MAX_ROWS = 32
PUP_DEC_ARGMAX_PKT_ALIGN = 16
PUP_DEC_ARGMAX_PKT_ELEM_BYTES = 8
PUP_DEC_ARGMAX_UINT32_BYTES = 4
PUP_TREE_META_COLS = 64
PUP_TREE_META_BYTES = PUP_TREE_META_COLS * PUP_DEC_ARGMAX_UINT32_BYTES
PUP_TREE_SLOTS = 32
PUP_TREE_WY_COMMIT_PAGES = 8
PUP_TREE_WY_MASK_PAGES = 12
PUP_TREE_WY_SCR_PAGES = 16
PUP_TREE_CB_COMMIT = 7
PUP_TREE_CB_MASKS = 8
PUP_TREE_CB_K_T = 10
PUP_TREE_CB_A_MAT = 14
PUP_TREE_CB_B_MAT = 30
PUP_TREE_CB_R0 = 31
PUP_KV_COMMIT_CORES = 2
PUP_KV_COMMIT_META_COLS = 16
PUP_KV_COMMIT_META_BYTES = PUP_KV_COMMIT_META_COLS * PUP_DEC_ARGMAX_UINT32_BYTES
PUP_KV_COMMIT_SCR_PAGES = 25
PUP_MTP_TOPK_MAX_ROWS = 16
PUP_MTP_TOPK_K = 12
PUP_MTP_TOPK_OUT_COLS = PUP_MTP_TOPK_K * 2
PUP_MTP_TOPK_SCR_PAGES = 12
PUP_ARGMAX_64C_Y = 8
PUP_ARGMAX_64C_TILE_CB_PAGES = 8
PUP_ARGMAX_64C_SCR_PAGES = 4
PUP_TOPK_64C_SCR_PAGES = 24
PUP_DEC_RMS_SEM0_ID = 0
PUP_DEC_RMS_SEM1_ID = 1
PUP_DEC_ARGMAX_SEM0_ID = 0
PUP_DEC_ARGMAX_SEM1_ID = 1
PUP_DEC_SWIGLU_HALF_COLS = 3072
PUP_DEC_RMS_DIM = 4096
PUP_DEC_ATTN_GATE_DIM = 1024
PUP_DEC_ATTN_HD = 256
PUP_DEC_ATTN_NH_LOCAL = 4
PUP_PRE_CONV_CB_SHIFT = 0
PUP_PRE_CONV_CB_MASK = 1
PUP_PRE_CONV_CB_W = 2
PUP_PRE_CONV_CB_XCUR = 3
PUP_PRE_CONV_CB_XPREV = 4
PUP_PRE_CONV_CB_TMP = 5
PUP_PRE_CONV_CB_ACC = 6
PUP_PRE_CONV_CB_OUT = 16
PUP_PRE_BA_CB_A = 0
PUP_PRE_BA_CB_B = 1
PUP_PRE_BA_CB_DTB = 2
PUP_PRE_BA_CB_EAL = 3
PUP_PRE_BA_CB_MASK = 4
PUP_PRE_BA_CB_SCR = 5
PUP_PRE_BA_CB_G = 16
PUP_PRE_BA_CB_BETA = 17
PUP_PRE_NG_CB_O = 0
PUP_PRE_NG_CB_Z = 1
PUP_PRE_NG_CB_NW = 2
PUP_PRE_NG_CB_SC128 = 3
PUP_PRE_NG_CB_RED1 = 4
PUP_PRE_NG_CB_STMP = 5
PUP_PRE_NG_CB_TMP = 6
PUP_PRE_NG_CB_TMP2 = 7
PUP_PRE_NG_CB_OUT = 16
PUP_PRE_BA_SCRATCH_PAGES = 16
PUP_SWIGLU_CB_G = 0
PUP_SWIGLU_CB_U = 1
PUP_SWIGLU_CB_TMP = 2
PUP_SWIGLU_CB_OUT = 3
PUP_GDN_V_TILE_OFF = 32
PUP_GDN_Z_TILE_OFF = 64
PUP_GDN_BA_TILE_OFF = 96
PUP_GDN_HIST_COLS = 3 * 384
PUP_GDN_CONVW_COLS = 4 * 384
PUP_GDN_PARAMS_COLS = 144

# --- Conv3d VAE Constants (Rule 2a) ---
GN_MAX_PRISTINE_GRID_X = 8
GN_MAX_GRID_Y = 10
GN_GRID_X_CANDIDATES = (GN_MAX_PRISTINE_GRID_X, 4, 2, 1)
VAE_UP3_IDX = 3
UINT8_SCALE = 255.0
DENORM_HALF = 0.5
CLAMP_MIN = 0.0
CLAMP_MAX = 1.0
RGB_CHANNELS = 3
CONV3D_IN_PAD_CH = 32
CONV3D_DS_MAX_C_BLK = 128
CONV3D_DS_H_BLK = 8
CONV3D_DS_W_BLK = 8
CONV3D_KERNEL_3X3 = (1, 3, 3)
CONV3D_STRIDE_2 = (1, 2, 2)
CONV3D_PAD_ZERO = (0, 0, 0)
CONV3D_KERNEL_ELEMS = 9
DEFAULT_NORM_GROUPS = 32
DEFAULT_NORM_EPS = 1e-6
DEFAULT_BN_EPS = 1e-4
LATENT_PATCH_SIZE = 2
NP_DIM_H = 2
NP_DIM_W = 3
LATENT_MEAN_CH = 32
LATENT_PACKED_CH = 128
DOWN1_IDX = 1
DOWN2_IDX = 2
STRIDE2_PAD_SPEC = [(0, 0), (0, 1), (0, 1), (0, 0)]
PATCH_PERMUTE_ORDER = [0, 1, 3, 5, 2, 4]

VAE_DEC_CONV3D_BLOCKINGS = {
    "conv_in":       (32, 128, 8, 16),
    "up0_512_512":   (256, 128, 4, 16),
    "up1_512_512":   (256, 128, 8, 16),
    "up1up_512_512": (256, 128, 8, 16),
    "up2_512_256":   (256, 128, 8, 16),
    "up2_256_256":   (256, 128, 4, 32),
    "up2up_256_256": (256, 128, 4, 32),
    "up3_256_128":   (256, 128, 4, 32),
    "up3_128_128":   (128, 128, 4, 64),
    "conv_out":      (128, 32, 32, 32),
}

VAE_ENC_CONV3D_BLOCKINGS = {
    "conv_in": (32, 64, 8, 16),
    "down1_c1": (128, 64, 8, 16),
    "down2_c1": (128, 64, 8, 8),
    "conv_out": (128, 64, 4, 8),
}


# ---- C++ Kernel Sources (Blackhole P150 11x10) ----

_ACM_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_p = get_compile_time_arg_val(1);
    constexpr uint32_t cb_g = get_compile_time_arg_val(2);
    constexpr uint32_t W_t = get_compile_time_arg_val(3);
    constexpr uint32_t r_img_end = get_compile_time_arg_val(4);
    constexpr uint32_t r_ref_end = get_compile_time_arg_val(5);
    constexpr auto x_args = TensorAccessorArgs<6>();
    constexpr auto p_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t p_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t seg_row_off = get_common_arg_val<uint32_t>(3);
    const uint32_t x_row_off = get_common_arg_val<uint32_t>(4);
    const uint32_t tile_bytes = get_tile_size(cb_x);
    const uint32_t tb_p = get_tile_size(cb_p);

    const auto x_acc = TensorAccessor(x_args, x_addr, tile_bytes);
    const auto p_acc = TensorAccessor(p_args, p_addr, tb_p);
    const auto g_acc = TensorAccessor(g_args, g_addr, tile_bytes);

    constexpr uint32_t CHUNK = 8;
    uint32_t loaded_seg = 99;
    for (uint32_t r = r_start; r < r_end; ++r) {
        uint32_t gr = seg_row_off + r;
        uint32_t seg = (gr < r_img_end) ? 0 : ((gr < r_ref_end) ? 1 : 2);
        if (seg != loaded_seg) {
            cb_reserve_back(cb_g, W_t);
            uint32_t lg = get_write_ptr(cb_g);
            uint32_t base = seg * W_t;
            for (uint32_t c = 0; c < W_t; ++c) {
                noc_async_read_page(base + c, g_acc, lg);
                lg += tile_bytes;
            }
            noc_async_read_barrier();
            cb_push_back(cb_g, W_t);
            loaded_seg = seg;
        }
        uint32_t x_base = (x_row_off + r) * W_t;
        uint32_t p_base = r * W_t;
        for (uint32_t c = 0; c < W_t; c += CHUNK) {
            uint32_t n = (W_t - c < CHUNK) ? (W_t - c) : CHUNK;
            cb_reserve_back(cb_x, n);
            cb_reserve_back(cb_p, n);
            uint32_t lx = get_write_ptr(cb_x);
            uint32_t lp = get_write_ptr(cb_p);
            for (uint32_t i = 0; i < n; ++i) {
                noc_async_read_page(x_base + c + i, x_acc, lx);
                noc_async_read_page(p_base + c + i, p_acc, lp);
                lx += tile_bytes;
                lp += tb_p;
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, n);
            cb_push_back(cb_p, n);
        }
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
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(3);
    constexpr uint32_t cb_out = get_compile_time_arg_val(4);
    constexpr uint32_t W_t = get_compile_time_arg_val(5);
    constexpr uint32_t r_img_end = get_compile_time_arg_val(6);
    constexpr uint32_t r_ref_end = get_compile_time_arg_val(7);

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;
    const uint32_t seg_row_off = get_common_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_p, cb_g, cb_out);

    constexpr uint32_t CHUNK = 8;
    uint32_t loaded_seg = 99;
    for (uint32_t r = r_start; r < r_end; ++r) {
        uint32_t gr = seg_row_off + r;
        uint32_t seg = (gr < r_img_end) ? 0 : ((gr < r_ref_end) ? 1 : 2);
        if (seg != loaded_seg) {
            if (loaded_seg != 99) cb_pop_front(cb_g, W_t);
            cb_wait_front(cb_g, W_t);
            loaded_seg = seg;
        }
        for (uint32_t c = 0; c < W_t; c += CHUNK) {
            uint32_t n = (W_t - c < CHUNK) ? (W_t - c) : CHUNK;
            cb_wait_front(cb_p, n);
            cb_reserve_back(cb_tmp, n);
            reconfig_data_format(cb_p, cb_g);
            pack_reconfig_data_format(cb_tmp);
            mul_init(cb_p, cb_g);
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) mul_tiles(cb_p, cb_g, i, c + i, i);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < n; ++i) pack_tile(i, cb_tmp);
            tile_regs_release();
            cb_pop_front(cb_p, n);
            cb_push_back(cb_tmp, n);

            cb_wait_front(cb_x, n);
            cb_wait_front(cb_tmp, n);
            cb_reserve_back(cb_out, n);
            reconfig_data_format(cb_x, cb_tmp);
            pack_reconfig_data_format(cb_out);
            add_init(cb_x, cb_tmp);
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) add_tiles(cb_x, cb_tmp, i, i, i);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < n; ++i) pack_tile(i, cb_out);
            tile_regs_release();
            cb_pop_front(cb_x, n);
            cb_pop_front(cb_tmp, n);
            cb_push_back(cb_out, n);
        }
    }
    if (loaded_seg != 99) cb_pop_front(cb_g, W_t);
}
"""

_ACM_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t W_t = get_compile_time_arg_val(1);
    constexpr auto out_args = TensorAccessorArgs<2>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const auto out_acc = TensorAccessor(out_args, out_addr, tile_bytes);

    constexpr uint32_t CHUNK = 8;
    for (uint32_t r = r_start; r < r_end; ++r) {
        uint32_t row_base = r * W_t;
        for (uint32_t c = 0; c < W_t; c += CHUNK) {
            uint32_t n = (W_t - c < CHUNK) ? (W_t - c) : CHUNK;
            cb_wait_front(cb_out, n);
            uint32_t lout = get_read_ptr(cb_out);
            for (uint32_t i = 0; i < n; ++i) {
                noc_async_write_page(row_base + c + i, out_acc, lout);
                lout += tile_bytes;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, n);
        }
    }
    noc_async_write_barrier();
}
"""

_LN_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_b = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(3);
    constexpr uint32_t cb_eps = get_compile_time_arg_val(4);
    constexpr uint32_t W_t = get_compile_time_arg_val(5);
    constexpr uint32_t r_img_end = get_compile_time_arg_val(6);
    constexpr uint32_t r_ref_end = get_compile_time_arg_val(7);
    constexpr auto x_args = TensorAccessorArgs<8>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto sc_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto eps_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;

    const uint32_t tb_x = get_tile_size(cb_x);
    const uint32_t tb_sc = get_tile_size(cb_sc);
    const uint32_t tb_eps = get_tile_size(cb_eps);

    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), tb_x);
    const auto w_acc = TensorAccessor(w_args, get_common_arg_val<uint32_t>(1), tb_x);
    const auto b_acc = TensorAccessor(b_args, get_common_arg_val<uint32_t>(2), tb_x);
    const auto sc_acc = TensorAccessor(sc_args, get_common_arg_val<uint32_t>(3), tb_sc);
    const auto eps_acc = TensorAccessor(eps_args, get_common_arg_val<uint32_t>(4), tb_eps);
    const uint32_t seg_row_off = get_common_arg_val<uint32_t>(5);

    cb_reserve_back(cb_sc, 1);
    cb_reserve_back(cb_eps, 1);
    noc_async_read_page(0, sc_acc, get_write_ptr(cb_sc));
    noc_async_read_page(0, eps_acc, get_write_ptr(cb_eps));
    noc_async_read_barrier();
    cb_push_back(cb_sc, 1);
    cb_push_back(cb_eps, 1);

    uint32_t loaded_seg = 99;
    for (uint32_t r = r_start; r < r_end; ++r) {
        uint32_t gr = seg_row_off + r;
        uint32_t seg = (gr < r_img_end) ? 0 : ((gr < r_ref_end) ? 1 : 2);
        if (seg != loaded_seg) {
            cb_reserve_back(cb_w, W_t);
            cb_reserve_back(cb_b, W_t);
            uint32_t lw = get_write_ptr(cb_w);
            uint32_t lb = get_write_ptr(cb_b);
            uint32_t base = seg * W_t;
            for (uint32_t c = 0; c < W_t; ++c) {
                noc_async_read_page(base + c, w_acc, lw);
                noc_async_read_page(base + c, b_acc, lb);
                lw += tb_x;
                lb += tb_x;
            }
            noc_async_read_barrier();
            cb_push_back(cb_w, W_t);
            cb_push_back(cb_b, W_t);
            loaded_seg = seg;
        }
        cb_reserve_back(cb_x, W_t);
        uint32_t lx = get_write_ptr(cb_x);
        uint32_t row_base = r * W_t;
        for (uint32_t c = 0; c < W_t; ++c) {
            noc_async_read_page(row_base + c, x_acc, lx);
            lx += tb_x;
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, W_t);
    }
}
"""

_LN_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/rsqrt.h"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_b = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(3);
    constexpr uint32_t cb_eps = get_compile_time_arg_val(4);
    constexpr uint32_t cb_mean = get_compile_time_arg_val(5);
    constexpr uint32_t cb_rstd = get_compile_time_arg_val(6);
    constexpr uint32_t cb_xc = get_compile_time_arg_val(7);
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(8);
    constexpr uint32_t cb_out = get_compile_time_arg_val(9);
    constexpr uint32_t W_t = get_compile_time_arg_val(10);
    constexpr uint32_t r_img_end = get_compile_time_arg_val(11);
    constexpr uint32_t r_ref_end = get_compile_time_arg_val(12);
    constexpr uint32_t cb_acc = get_compile_time_arg_val(13);
    constexpr uint32_t cb_norm = get_compile_time_arg_val(14);

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;
    const uint32_t seg_row_off = get_common_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_x, cb_sc, cb_mean);
    cb_wait_front(cb_sc, 1);
    cb_wait_front(cb_eps, 1);

    constexpr uint32_t CHUNK = 4;
    uint32_t loaded_seg = 99;
    for (uint32_t r = r_start; r < r_end; ++r) {
        uint32_t gr = seg_row_off + r;
        uint32_t seg = (gr < r_img_end) ? 0 : ((gr < r_ref_end) ? 1 : 2);
        if (seg != loaded_seg) {
            if (loaded_seg != 99) {
                cb_pop_front(cb_w, W_t);
                cb_pop_front(cb_b, W_t);
            }
            cb_wait_front(cb_w, W_t);
            cb_wait_front(cb_b, W_t);
            loaded_seg = seg;
        }
        cb_wait_front(cb_x, W_t);

        reconfig_data_format(cb_sc, cb_x);
        pack_reconfig_data_format(cb_mean);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_x, cb_sc, cb_mean);
        cb_reserve_back(cb_mean, 1);
        tile_regs_acquire();
        for (uint32_t c = 0; c < W_t; ++c) reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_x, cb_sc, c, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_mean);
        tile_regs_release();
        reduce_uninit();
        cb_push_back(cb_mean, 1);
        cb_wait_front(cb_mean, 1);

        reconfig_data_format(cb_x, cb_mean);
        pack_reconfig_data_format(cb_xc);
        sub_bcast_cols_init(cb_x, cb_mean);
        cb_reserve_back(cb_xc, W_t);
        for (uint32_t c = 0; c < W_t; c += CHUNK) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < CHUNK; ++i) sub_tiles_bcast_cols(cb_x, cb_mean, c + i, 0, i);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < CHUNK; ++i) pack_tile(i, cb_xc);
            tile_regs_release();
        }
        cb_push_back(cb_xc, W_t);
        cb_pop_front(cb_x, W_t);
        cb_pop_front(cb_mean, 1);
        cb_wait_front(cb_xc, W_t);

        reconfig_data_format(cb_xc, cb_xc);
        pack_reconfig_data_format(cb_acc);
        PACK((llk_pack_reconfig_l1_acc(0)));
        mul_init(cb_xc, cb_xc);
        cb_reserve_back(cb_acc, 1);
        for (uint32_t c = 0; c < W_t; c += CHUNK) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < CHUNK; ++i) mul_tiles(cb_xc, cb_xc, c + i, c + i, i);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < CHUNK; ++i) {
                pack_tile<true>(i, cb_acc, 0);
                if (c == 0 && i == 0) PACK((llk_pack_reconfig_l1_acc(1)));
            }
            tile_regs_release();
        }
        PACK((llk_pack_reconfig_l1_acc(0)));
        cb_push_back(cb_acc, 1);
        cb_wait_front(cb_acc, 1);

        reconfig_data_format(cb_sc, cb_acc);
        pack_reconfig_data_format(cb_mean);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_acc, cb_sc, cb_mean);
        cb_reserve_back(cb_mean, 1);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_acc, cb_sc, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_mean);
        tile_regs_release();
        reduce_uninit();
        cb_pop_front(cb_acc, 1);
        cb_push_back(cb_mean, 1);
        cb_wait_front(cb_mean, 1);

        reconfig_data_format(cb_mean, cb_eps);
        pack_reconfig_data_format(cb_rstd);
        add_init(cb_mean, cb_eps);
        cb_reserve_back(cb_rstd, 1);
        tile_regs_acquire();
        add_tiles(cb_mean, cb_eps, 0, 0, 0);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_rstd);
        tile_regs_release();
        cb_pop_front(cb_mean, 1);
        cb_push_back(cb_rstd, 1);
        cb_wait_front(cb_rstd, 1);

        for (uint32_t c = 0; c < W_t; c += CHUNK) {
            reconfig_data_format(cb_xc, cb_rstd);
            pack_reconfig_data_format(cb_tmp);
            mul_bcast_cols_init(cb_xc, cb_rstd);
            cb_reserve_back(cb_tmp, CHUNK);
            tile_regs_acquire();
            for (uint32_t i = 0; i < CHUNK; ++i) mul_tiles_bcast_cols(cb_xc, cb_rstd, c + i, 0, i);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < CHUNK; ++i) pack_tile(i, cb_tmp);
            tile_regs_release();
            cb_push_back(cb_tmp, CHUNK);
            cb_wait_front(cb_tmp, CHUNK);

            reconfig_data_format(cb_tmp, cb_w);
            pack_reconfig_data_format(cb_norm);
            mul_init(cb_tmp, cb_w);
            cb_reserve_back(cb_norm, CHUNK);
            tile_regs_acquire();
            for (uint32_t i = 0; i < CHUNK; ++i) mul_tiles(cb_tmp, cb_w, i, c + i, i);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < CHUNK; ++i) pack_tile(i, cb_norm);
            tile_regs_release();
            cb_pop_front(cb_tmp, CHUNK);
            cb_push_back(cb_norm, CHUNK);
            cb_wait_front(cb_norm, CHUNK);

            reconfig_data_format(cb_norm, cb_b);
            pack_reconfig_data_format(cb_out);
            add_init(cb_norm, cb_b);
            cb_reserve_back(cb_out, CHUNK);
            tile_regs_acquire();
            for (uint32_t i = 0; i < CHUNK; ++i) add_tiles(cb_norm, cb_b, i, c + i, i);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < CHUNK; ++i) pack_tile(i, cb_out);
            tile_regs_release();
            cb_pop_front(cb_norm, CHUNK);
            cb_push_back(cb_out, CHUNK);
        }
        cb_pop_front(cb_xc, W_t);
        cb_pop_front(cb_rstd, 1);
    }
    if (loaded_seg != 99) {
        cb_pop_front(cb_w, W_t);
        cb_pop_front(cb_b, W_t);
    }
    cb_pop_front(cb_sc, 1);
    cb_pop_front(cb_eps, 1);
}
"""

_LN_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t W_t = get_compile_time_arg_val(1);
    constexpr auto out_args = TensorAccessorArgs<2>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t tb_out = get_tile_size(cb_out);
    const auto out_acc = TensorAccessor(out_args, out_addr, tb_out);

    constexpr uint32_t CHUNK = 4;
    for (uint32_t r = r_start; r < r_end; ++r) {
        uint32_t row_base = r * W_t;
        for (uint32_t c = 0; c < W_t; c += CHUNK) {
            cb_wait_front(cb_out, CHUNK);
            uint32_t lout = get_read_ptr(cb_out);
            for (uint32_t i = 0; i < CHUNK; ++i) {
                noc_async_write_page(row_base + c + i, out_acc, lout);
                lout += tb_out;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, CHUNK);
        }
    }
    noc_async_write_barrier();
}
"""

_FUSED_ACMLN_READER_CPP = r"""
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
    constexpr uint32_t r_img_end = get_compile_time_arg_val(8);
    constexpr uint32_t r_ref_end = get_compile_time_arg_val(9);
    constexpr uint32_t BATCH = get_compile_time_arg_val(10);
    constexpr auto x_args = TensorAccessorArgs<11>();
    constexpr auto p_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto sc_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto eps_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;
    const uint32_t mc_role = get_arg_val<uint32_t>(2);

    const uint32_t tb_x = get_tile_size(cb_x);
    const uint32_t tb_p = get_tile_size(cb_p);
    const uint32_t tb_sc = get_tile_size(cb_sc);
    const uint32_t tb_eps = get_tile_size(cb_eps);

    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), tb_x);
    const auto p_acc = TensorAccessor(p_args, get_common_arg_val<uint32_t>(1), tb_p);
    const auto g_acc = TensorAccessor(g_args, get_common_arg_val<uint32_t>(2), tb_x);
    const auto w_acc = TensorAccessor(w_args, get_common_arg_val<uint32_t>(3), tb_x);
    const auto b_acc = TensorAccessor(b_args, get_common_arg_val<uint32_t>(4), tb_x);
    const auto sc_acc = TensorAccessor(sc_args, get_common_arg_val<uint32_t>(5), tb_sc);
    const auto eps_acc = TensorAccessor(eps_args, get_common_arg_val<uint32_t>(6), tb_eps);
    const uint32_t seg_row_off = get_common_arg_val<uint32_t>(7);
    const uint32_t x_row_off = get_common_arg_val<uint32_t>(8);
    const uint32_t mc_x0 = get_common_arg_val<uint32_t>(9);
    const uint32_t mc_y0 = get_common_arg_val<uint32_t>(10);
    const uint32_t mc_x1 = get_common_arg_val<uint32_t>(11);
    const uint32_t mc_y1 = get_common_arg_val<uint32_t>(12);
    const uint32_t mc_num_rx = get_common_arg_val<uint32_t>(13);
    const uint32_t sem_ready_addr = get_semaphore(0);
    const uint32_t sem_done_addr = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* sem_ready_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_ready_addr);
    volatile tt_l1_ptr uint32_t* sem_done_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_done_addr);

    cb_reserve_back(cb_sc, 1);
    cb_reserve_back(cb_eps, 1);
    noc_async_read_page(0, sc_acc, get_write_ptr(cb_sc));
    noc_async_read_page(0, eps_acc, get_write_ptr(cb_eps));
    noc_async_read_barrier();
    cb_push_back(cb_sc, 1);
    cb_push_back(cb_eps, 1);

    const uint32_t c_stagger = (r_start * 13) % W_t;
    uint32_t loaded_seg = 99;
    for (uint32_t r = r_start; r < r_end; ++r) {
        uint32_t gr = seg_row_off + r;
        uint32_t seg = (gr < r_img_end) ? 0 : ((gr < r_ref_end) ? 1 : 2);
        if (seg != loaded_seg) {
            cb_reserve_back(cb_g, W_t);
            cb_reserve_back(cb_w, W_t);
            cb_reserve_back(cb_b, W_t);
            const uint32_t g0 = get_write_ptr(cb_g);
            const uint32_t w0 = get_write_ptr(cb_w);
            const uint32_t b0 = get_write_ptr(cb_b);
            if (mc_role == 2 && loaded_seg == 99) {
                noc_semaphore_inc(get_noc_addr(mc_x0, mc_y0, sem_ready_addr), 1);
                noc_semaphore_wait(sem_done_ptr, 1);
                noc_semaphore_set(sem_done_ptr, 0);
            } else {
                uint32_t base = seg * W_t;
                for (uint32_t k = 0; k < W_t; ++k) {
                    uint32_t c = c_stagger + k;
                    if (c >= W_t) c -= W_t;
                    uint32_t off = c * tb_x;
                    noc_async_read_page(base + c, g_acc, g0 + off);
                    noc_async_read_page(base + c, w_acc, w0 + off);
                    noc_async_read_page(base + c, b_acc, b0 + off);
                }
                noc_async_read_barrier();
                if (mc_role == 1 && loaded_seg == 99 && mc_num_rx > 0) {
                    noc_semaphore_wait(sem_ready_ptr, mc_num_rx);
                    noc_semaphore_set(sem_ready_ptr, 1);
                    auto mcast_addr = [&](uint32_t l1_addr) -> uint64_t {
                        return (noc_index == 0)
                            ? get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, l1_addr)
                            : get_noc_multicast_addr(mc_x1, mc_y1, mc_x0, mc_y0, l1_addr);
                    };
                    noc_async_write_multicast(g0, mcast_addr(g0), W_t * tb_x, mc_num_rx, false);
                    noc_async_write_multicast(w0, mcast_addr(w0), W_t * tb_x, mc_num_rx, false);
                    noc_async_write_multicast(b0, mcast_addr(b0), W_t * tb_x, mc_num_rx, false);
                    noc_async_write_barrier();
                    noc_semaphore_set_multicast(sem_ready_addr, mcast_addr(sem_done_addr), mc_num_rx, false);
                    noc_async_write_barrier();
                    noc_semaphore_set(sem_ready_ptr, 0);
                }
            }
            cb_push_back(cb_g, W_t);
            cb_push_back(cb_w, W_t);
            cb_push_back(cb_b, W_t);
            loaded_seg = seg;
        }
        uint32_t x_base = (x_row_off + r) * W_t;
        uint32_t p_base = r * W_t;
        for (uint32_t c = 0; c < W_t; c += BATCH) {
            cb_reserve_back(cb_x, BATCH);
            cb_reserve_back(cb_p, BATCH);
            uint32_t lx = get_write_ptr(cb_x);
            uint32_t lp = get_write_ptr(cb_p);
            for (uint32_t i = 0; i < BATCH; ++i) {
                noc_async_read_page(x_base + c + i, x_acc, lx);
                noc_async_read_page(p_base + c + i, p_acc, lp);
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

_FUSED_ACMLN_V2_COMPUTE_CPP = r"""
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
    constexpr uint32_t cb_mean = get_compile_time_arg_val(7);
    constexpr uint32_t cb_rstd = get_compile_time_arg_val(8);
    constexpr uint32_t cb_acc = get_compile_time_arg_val(9);
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(10);
    constexpr uint32_t cb_norm = get_compile_time_arg_val(11);
    constexpr uint32_t cb_xnew = get_compile_time_arg_val(12);
    constexpr uint32_t cb_xc = get_compile_time_arg_val(13);
    constexpr uint32_t cb_out_x = get_compile_time_arg_val(14);
    constexpr uint32_t cb_out_xc = get_compile_time_arg_val(15);
    constexpr uint32_t W_t = get_compile_time_arg_val(16);
    constexpr uint32_t r_img_end = get_compile_time_arg_val(17);
    constexpr uint32_t r_ref_end = get_compile_time_arg_val(18);
    constexpr uint32_t BATCH = get_compile_time_arg_val(19);

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;
    const uint32_t seg_row_off = get_common_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_p, cb_g, cb_tmp);
    cb_wait_front(cb_sc, 1);
    cb_wait_front(cb_eps, 1);

    constexpr uint32_t DST = 4;
    uint32_t loaded_seg = 99;
    for (uint32_t r = r_start; r < r_end; ++r) {
        uint32_t gr = seg_row_off + r;
        uint32_t seg = (gr < r_img_end) ? 0 : ((gr < r_ref_end) ? 1 : 2);
        if (seg != loaded_seg) {
            if (loaded_seg != 99) {
                cb_pop_front(cb_g, W_t);
                cb_pop_front(cb_w, W_t);
                cb_pop_front(cb_b, W_t);
            }
            cb_wait_front(cb_g, W_t);
            cb_wait_front(cb_w, W_t);
            cb_wait_front(cb_b, W_t);
            loaded_seg = seg;
        }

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

        reconfig_data_format(cb_sc, cb_xnew);
        pack_reconfig_data_format(cb_mean);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_xnew, cb_sc, cb_mean);
        cb_reserve_back(cb_mean, 1);
        tile_regs_acquire();
        for (uint32_t c = 0; c < W_t; ++c) reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_xnew, cb_sc, c, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_mean);
        tile_regs_release();
        reduce_uninit();
        cb_push_back(cb_mean, 1);
        cb_wait_front(cb_mean, 1);

        reconfig_data_format(cb_xnew, cb_mean);
        pack_reconfig_data_format(cb_xc);
        sub_bcast_cols_init(cb_xnew, cb_mean);
        cb_reserve_back(cb_xc, W_t);
        for (uint32_t c = 0; c < W_t; c += DST) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < DST; ++i) sub_tiles_bcast_cols(cb_xnew, cb_mean, c + i, 0, i);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < DST; ++i) pack_tile(i, cb_xc);
            tile_regs_release();
        }
        cb_push_back(cb_xc, W_t);
        cb_pop_front(cb_xnew, W_t);
        cb_pop_front(cb_mean, 1);
        cb_wait_front(cb_xc, W_t);

        reconfig_data_format(cb_xc, cb_xc);
        pack_reconfig_data_format(cb_acc);
        PACK((llk_pack_reconfig_l1_acc(0)));
        mul_init(cb_xc, cb_xc);
        cb_reserve_back(cb_acc, 1);
        for (uint32_t c = 0; c < W_t; c += DST) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < DST; ++i) mul_tiles(cb_xc, cb_xc, c + i, c + i, i);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < DST; ++i) {
                pack_tile<true>(i, cb_acc, 0);
                if (c == 0 && i == 0) PACK((llk_pack_reconfig_l1_acc(1)));
            }
            tile_regs_release();
        }
        PACK((llk_pack_reconfig_l1_acc(0)));
        cb_push_back(cb_acc, 1);
        cb_wait_front(cb_acc, 1);

        reconfig_data_format(cb_sc, cb_acc);
        pack_reconfig_data_format(cb_mean);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_acc, cb_sc, cb_mean);
        cb_reserve_back(cb_mean, 1);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_acc, cb_sc, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_mean);
        tile_regs_release();
        reduce_uninit();
        cb_pop_front(cb_acc, 1);
        cb_push_back(cb_mean, 1);
        cb_wait_front(cb_mean, 1);

        reconfig_data_format(cb_mean, cb_eps);
        pack_reconfig_data_format(cb_rstd);
        add_init(cb_mean, cb_eps);
        cb_reserve_back(cb_rstd, 1);
        tile_regs_acquire();
        add_tiles(cb_mean, cb_eps, 0, 0, 0);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_rstd);
        tile_regs_release();
        cb_pop_front(cb_mean, 1);
        cb_push_back(cb_rstd, 1);
        cb_wait_front(cb_rstd, 1);

        for (uint32_t c = 0; c < W_t; c += BATCH) {
            reconfig_data_format(cb_xc, cb_rstd);
            pack_reconfig_data_format(cb_tmp);
            mul_bcast_cols_init(cb_xc, cb_rstd);
            cb_reserve_back(cb_tmp, BATCH);
            for (uint32_t b = 0; b < BATCH; b += DST) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < DST; ++i) mul_tiles_bcast_cols(cb_xc, cb_rstd, c + b + i, 0, i);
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

            reconfig_data_format(cb_norm, cb_b);
            pack_reconfig_data_format(cb_out_xc);
            add_init(cb_norm, cb_b);
            cb_reserve_back(cb_out_xc, BATCH);
            for (uint32_t b = 0; b < BATCH; b += DST) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < DST; ++i) add_tiles(cb_norm, cb_b, b + i, c + b + i, i);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < DST; ++i) pack_tile(i, cb_out_xc);
                tile_regs_release();
            }
            cb_pop_front(cb_norm, BATCH);
            cb_push_back(cb_out_xc, BATCH);
        }
        cb_pop_front(cb_xc, W_t);
        cb_pop_front(cb_rstd, 1);
    }
    if (loaded_seg != 99) {
        cb_pop_front(cb_g, W_t);
        cb_pop_front(cb_w, W_t);
        cb_pop_front(cb_b, W_t);
    }
    cb_pop_front(cb_sc, 1);
    cb_pop_front(cb_eps, 1);
}
"""

_FUSED_ACMLN_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out_xc = get_compile_time_arg_val(1);
    constexpr uint32_t W_t = get_compile_time_arg_val(2);
    constexpr uint32_t BATCH = get_compile_time_arg_val(3);
    constexpr auto ox_args = TensorAccessorArgs<4>();
    constexpr auto oxc_args = TensorAccessorArgs<ox_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;

    const uint32_t tb_ox = get_tile_size(cb_out_x);
    const uint32_t tb_oxc = get_tile_size(cb_out_xc);
    const auto ox_acc = TensorAccessor(ox_args, get_common_arg_val<uint32_t>(0), tb_ox);
    const auto oxc_acc = TensorAccessor(oxc_args, get_common_arg_val<uint32_t>(1), tb_oxc);

    for (uint32_t r = r_start; r < r_end; ++r) {
        uint32_t row_base = r * W_t;
        for (uint32_t c = 0; c < W_t; c += BATCH) {
            cb_wait_front(cb_out_x, BATCH);
            uint32_t lout = get_read_ptr(cb_out_x);
            for (uint32_t i = 0; i < BATCH; ++i) {
                noc_async_write_page(row_base + c + i, ox_acc, lout);
                lout += tb_ox;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out_x, BATCH);
        }
        for (uint32_t c = 0; c < W_t; c += BATCH) {
            cb_wait_front(cb_out_xc, BATCH);
            uint32_t lout = get_read_ptr(cb_out_xc);
            for (uint32_t i = 0; i < BATCH; ++i) {
                noc_async_write_page(row_base + c + i, oxc_acc, lout);
                lout += tb_oxc;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out_xc, BATCH);
        }
    }
    noc_async_write_barrier();
}
"""

_PUP_GDN_TP4_READER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE void zero_tile_f32(uint32_t* tile_ptr) {
    for (uint32_t i = 0; i < 1024; i += 4) {
        tile_ptr[i]     = 0u;
        tile_ptr[i + 1] = 0u;
        tile_ptr[i + 2] = 0u;
        tile_ptr[i + 3] = 0u;
    }
}

FORCE_INLINE void write_row0_only_f32(uint32_t* tile_ptr, const uint32_t* vec32) {
    for (uint32_t i = 0; i < 16; ++i) tile_ptr[i] = vec32[i];
    for (uint32_t i = 0; i < 16; ++i) tile_ptr[256 + i] = vec32[16 + i];
}

FORCE_INLINE void extract_row0_bf16_tile_to_f32(const uint16_t* bf16_tile, uint32_t* dst32) {
    for (uint32_t i = 0; i < 16; ++i) dst32[i] = uint32_t(bf16_tile[i]) << 16;
    for (uint32_t i = 0; i < 16; ++i) dst32[16 + i] = uint32_t(bf16_tile[256 + i]) << 16;
}

FORCE_INLINE void fill_const_tile_f32(uint32_t cb_id, uint32_t bits) {
    cb_reserve_back(cb_id, 1);
    uint32_t* p = reinterpret_cast<uint32_t*>(get_write_ptr(cb_id));
    for (uint32_t i = 0; i < 1024; i += 4) {
        p[i]     = bits;
        p[i + 1] = bits;
        p[i + 2] = bits;
        p[i + 3] = bits;
    }
    cb_push_back(cb_id, 1);
}

void kernel_main() {
    constexpr uint32_t K_TILE_OFF  = get_compile_time_arg_val(0);
    constexpr uint32_t V_TILE_OFF  = get_compile_time_arg_val(1);
    constexpr uint32_t Z_TILE_OFF  = get_compile_time_arg_val(2);
    constexpr uint32_t BA_TILE_OFF = get_compile_time_arg_val(3);
    constexpr auto allp_args   = TensorAccessorArgs<4>();
    constexpr auto hist_args   = TensorAccessorArgs<allp_args.next_compile_time_args_offset()>();
    constexpr auto convw_args  = TensorAccessorArgs<hist_args.next_compile_time_args_offset()>();
    constexpr auto params_args = TensorAccessorArgs<convw_args.next_compile_time_args_offset()>();
    constexpr auto S_args      = TensorAccessorArgs<params_args.next_compile_time_args_offset()>();
    constexpr auto consts_args = TensorAccessorArgs<S_args.next_compile_time_args_offset()>();

    const uint32_t h  = get_arg_val<uint32_t>(0);
    const uint32_t vc = get_arg_val<uint32_t>(1);
    const uint32_t kh = h >> 1;

    const uint32_t allp_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t hist_addr   = get_common_arg_val<uint32_t>(1);
    const uint32_t convw_addr  = get_common_arg_val<uint32_t>(2);
    const uint32_t params_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t S_addr      = get_common_arg_val<uint32_t>(4);
    const uint32_t consts_addr = get_common_arg_val<uint32_t>(5);

    constexpr uint32_t cb_in_x    = tt::CBIndex::c_0;
    constexpr uint32_t cb_in_w    = tt::CBIndex::c_1;
    constexpr uint32_t cb_z       = tt::CBIndex::c_2;
    constexpr uint32_t cb_norm_w  = tt::CBIndex::c_3;
    constexpr uint32_t cb_scalars = tt::CBIndex::c_4;
    constexpr uint32_t cb_S_in    = tt::CBIndex::c_5;
    constexpr uint32_t cb_sc1     = tt::CBIndex::c_6;
    constexpr uint32_t cb_sc128   = tt::CBIndex::c_7;
    constexpr uint32_t cb_eps     = tt::CBIndex::c_8;
    constexpr uint32_t cb_scratch = tt::CBIndex::c_22;

    constexpr uint32_t bf16_tile_bytes   = 2048;
    constexpr uint32_t f32_tile_bytes    = 4096;
    constexpr uint32_t hist_page_bytes   = 3 * 384 * 4;
    constexpr uint32_t convw_page_bytes  = 4 * 384 * 4;
    constexpr uint32_t params_page_bytes = 144 * 4;

    const auto allp_acc   = TensorAccessor(allp_args,   allp_addr,   bf16_tile_bytes);
    const auto hist_acc   = TensorAccessor(hist_args,   hist_addr,   hist_page_bytes);
    const auto convw_acc  = TensorAccessor(convw_args,  convw_addr,  convw_page_bytes);
    const auto params_acc = TensorAccessor(params_args, params_addr, params_page_bytes);
    const auto S_acc      = TensorAccessor(S_args,      S_addr,      f32_tile_bytes);
    const auto consts_acc = TensorAccessor(consts_args, consts_addr, f32_tile_bytes);

    uint32_t scratch_base = get_write_ptr(cb_scratch);
    uint32_t hist_l1   = scratch_base;
    uint32_t convw_l1  = scratch_base + 4608;
    uint32_t params_l1 = scratch_base + 10752;
    uint32_t new_l1    = scratch_base + 11328;
    uint32_t ba_l1     = scratch_base + 12864;
    uint32_t qkvz_l1   = scratch_base + 16960;
    uint32_t zero_l1   = scratch_base + 49728;

    // Read pre-zeroed tile 0 + sc1 tile 1 + per-vc DRAM/L1 inputs in ONE overlapped read burst!
    cb_reserve_back(cb_sc1, 1);
    noc_async_read_tile(0, consts_acc, zero_l1);
    noc_async_read_tile(1, consts_acc, get_write_ptr(cb_sc1));
    noc_async_read_page(h, hist_acc, hist_l1);
    noc_async_read_page(h, convw_acc, convw_l1);
    noc_async_read_page(h, params_acc, params_l1);
    noc_async_read_tile(Z_TILE_OFF + 4u * h + vc, allp_acc, qkvz_l1 + 12u * bf16_tile_bytes);
    if (vc == 0u) {
        for (uint32_t t = 0; t < 4u; ++t) {
            noc_async_read_tile(4u * kh + t, allp_acc, qkvz_l1 + t * bf16_tile_bytes);
        }
    } else if (vc == 1u) {
        for (uint32_t t = 0; t < 4u; ++t) {
            noc_async_read_tile(K_TILE_OFF + 4u * kh + t, allp_acc, qkvz_l1 + (4u + t) * bf16_tile_bytes);
        }
    } else if (vc == 2u) {
        noc_async_read_tile(BA_TILE_OFF,     allp_acc, ba_l1);
        noc_async_read_tile(BA_TILE_OFF + 1, allp_acc, ba_l1 + bf16_tile_bytes);
        noc_async_read_tile(V_TILE_OFF + 4u * h + 2u, allp_acc, qkvz_l1 + 10u * bf16_tile_bytes);
    } else {
        noc_async_read_tile(V_TILE_OFF + 4u * h + 0u, allp_acc, qkvz_l1 + 8u  * bf16_tile_bytes);
        noc_async_read_tile(V_TILE_OFF + 4u * h + 1u, allp_acc, qkvz_l1 + 9u  * bf16_tile_bytes);
        noc_async_read_tile(V_TILE_OFF + 4u * h + 3u, allp_acc, qkvz_l1 + 11u * bf16_tile_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb_sc1, 1);

    // Local L1 loopback zeroing of ONLY the tiles this vc populates (tiny & <0.4 us!)
    uint64_t zero_noc = get_noc_addr(my_x[0], my_y[0], zero_l1);
    uint32_t xp0 = get_write_ptr(cb_in_x);
    uint32_t wp0 = get_write_ptr(cb_in_w);
    cb_reserve_back(cb_z, 1);
    cb_reserve_back(cb_norm_w, 1);
    uint32_t z_ptr  = get_write_ptr(cb_z);
    uint32_t nw_ptr = get_write_ptr(cb_norm_w);
    noc_async_read(zero_noc, z_ptr,  f32_tile_bytes);
    noc_async_read(zero_noc, nw_ptr, f32_tile_bytes);
    uint32_t z_pages = (vc == 2u) ? 4u : 8u;
    for (uint32_t t = 0; t < z_pages; ++t) {
        noc_async_read(zero_noc, xp0 + t * f32_tile_bytes, f32_tile_bytes);
        noc_async_read(zero_noc, wp0 + t * f32_tile_bytes, f32_tile_bytes);
    }
    uint32_t sc_ptr = 0u;
    if (vc == 2u) {
        cb_reserve_back(cb_scalars, 4);
        sc_ptr = get_write_ptr(cb_scalars);
        for (uint32_t t = 0; t < 4u; ++t) noc_async_read(zero_noc, sc_ptr + t * f32_tile_bytes, f32_tile_bytes);
    }
    noc_async_read_barrier();

    // Start 16 KiB S_in[:, vc] DRAM reads (+ vc==0 hist K,V reads) NOW so they overlap 100% behind Phase 1 compute!
    cb_reserve_back(cb_S_in, 4);
    uint32_t S_ptr = get_write_ptr(cb_S_in);
    for (uint32_t r = 0; r < 4u; ++r) {
        noc_async_read_tile(h * 16u + r * 4u + vc, S_acc, S_ptr + r * f32_tile_bytes);
    }
    if (vc == 0u) {
        for (uint32_t t = 0; t < 4u; ++t) {
            noc_async_read_tile(K_TILE_OFF + 4u * kh + t, allp_acc, qkvz_l1 + (4u + t) * bf16_tile_bytes);
            noc_async_read_tile(V_TILE_OFF + 4u * h + t,  allp_acc, qkvz_l1 + (8u + t) * bf16_tile_bytes);
        }
    }

    const uint32_t* params_u32 = reinterpret_cast<const uint32_t*>(params_l1);
    const uint32_t* hist_u32   = reinterpret_cast<const uint32_t*>(hist_l1);
    const uint32_t* convw_u32  = reinterpret_cast<const uint32_t*>(convw_l1);
    uint32_t* qkv_new          = reinterpret_cast<uint32_t*>(new_l1);

    // Push per-vc Phase 1 inputs immediately!
    if (vc == 2u) {
        uint32_t ba_off = (h < 16u) ? h : (256u + (h - 16u));
        uint32_t b_bits = uint32_t(reinterpret_cast<const uint16_t*>(ba_l1)[ba_off]) << 16;
        uint32_t a_bits = uint32_t(reinterpret_cast<const uint16_t*>(ba_l1 + bf16_tile_bytes)[ba_off]) << 16;
        *reinterpret_cast<uint32_t*>(sc_ptr + 0u * f32_tile_bytes) = a_bits;
        *reinterpret_cast<uint32_t*>(sc_ptr + 1u * f32_tile_bytes) = params_u32[1];
        *reinterpret_cast<uint32_t*>(sc_ptr + 2u * f32_tile_bytes) = params_u32[0];
        *reinterpret_cast<uint32_t*>(sc_ptr + 3u * f32_tile_bytes) = b_bits;
        cb_push_back(cb_scalars, 4);

        extract_row0_bf16_tile_to_f32(reinterpret_cast<const uint16_t*>(qkvz_l1 + 10u * bf16_tile_bytes), qkv_new + 10u * 32u);
        uint32_t voff = 256u + 2u * 32u;
        cb_reserve_back(cb_in_x, 4);
        cb_reserve_back(cb_in_w, 4);
        uint32_t xp = get_write_ptr(cb_in_x);
        uint32_t wp = get_write_ptr(cb_in_w);
        for (uint32_t tap = 0; tap < 4u; ++tap) {
            const uint32_t* x_src = (tap < 3u) ? (hist_u32 + tap * 384u + voff) : (qkv_new + voff);
            const uint32_t* w_src = convw_u32 + tap * 384u + voff;
            write_row0_only_f32(reinterpret_cast<uint32_t*>(xp + tap * f32_tile_bytes), x_src);
            write_row0_only_f32(reinterpret_cast<uint32_t*>(wp + tap * f32_tile_bytes), w_src);
        }
        cb_push_back(cb_in_x, 4);
        cb_push_back(cb_in_w, 4);
    } else if (vc == 0u || vc == 1u) {
        uint32_t t_base = (vc == 0u) ? 0u : 4u;
        uint32_t voff   = vc * 128u;
        for (uint32_t t = 0; t < 4u; ++t) {
            extract_row0_bf16_tile_to_f32(
                reinterpret_cast<const uint16_t*>(qkvz_l1 + (t_base + t) * bf16_tile_bytes),
                qkv_new + (t_base + t) * 32u);
        }
        for (uint32_t tap = 0; tap < 4u; ++tap) {
            const uint32_t* x_src = (tap < 3u) ? (hist_u32 + tap * 384u + voff) : (qkv_new + voff);
            const uint32_t* w_src = convw_u32 + tap * 384u + voff;
            cb_reserve_back(cb_in_x, 4);
            cb_reserve_back(cb_in_w, 4);
            uint32_t xp = get_write_ptr(cb_in_x);
            uint32_t wp = get_write_ptr(cb_in_w);
            for (uint32_t t = 0; t < 4u; ++t) {
                write_row0_only_f32(reinterpret_cast<uint32_t*>(xp + t * f32_tile_bytes), x_src + t * 32u);
                write_row0_only_f32(reinterpret_cast<uint32_t*>(wp + t * f32_tile_bytes), w_src + t * 32u);
            }
            cb_push_back(cb_in_x, 4);
            cb_push_back(cb_in_w, 4);
        }
    } else {
        // vc == 3: push V[3], V[0], V[1] (each 4 taps packed into 4 tiles!)
        const uint32_t v_ord[3] = {3u, 0u, 1u};
        for (uint32_t j = 0; j < 3u; ++j) {
            uint32_t vi = v_ord[j];
            extract_row0_bf16_tile_to_f32(
                reinterpret_cast<const uint16_t*>(qkvz_l1 + (8u + vi) * bf16_tile_bytes),
                qkv_new + (8u + vi) * 32u);
            uint32_t voff = 256u + vi * 32u;
            cb_reserve_back(cb_in_x, 4);
            cb_reserve_back(cb_in_w, 4);
            uint32_t xp = get_write_ptr(cb_in_x);
            uint32_t wp = get_write_ptr(cb_in_w);
            for (uint32_t tap = 0; tap < 4u; ++tap) {
                const uint32_t* x_src = (tap < 3u) ? (hist_u32 + tap * 384u + voff) : (qkv_new + voff);
                const uint32_t* w_src = convw_u32 + tap * 384u + voff;
                write_row0_only_f32(reinterpret_cast<uint32_t*>(xp + tap * f32_tile_bytes), x_src);
                write_row0_only_f32(reinterpret_cast<uint32_t*>(wp + tap * f32_tile_bytes), w_src);
            }
            cb_push_back(cb_in_x, 4);
            cb_push_back(cb_in_w, 4);
        }
    }

    // Push Z[vc] and norm_w[vc] (only needed at very end of Phase 2!)
    uint32_t z_tmp[32];
    extract_row0_bf16_tile_to_f32(reinterpret_cast<const uint16_t*>(qkvz_l1 + 12u * bf16_tile_bytes), z_tmp);
    write_row0_only_f32(reinterpret_cast<uint32_t*>(z_ptr), z_tmp);
    cb_push_back(cb_z, 1);

    write_row0_only_f32(reinterpret_cast<uint32_t*>(nw_ptr), params_u32 + 2u + vc * 32u);
    cb_push_back(cb_norm_w, 1);

    noc_async_read_barrier();
    cb_push_back(cb_S_in, 4);

    if (vc == 0u) {
        for (uint32_t t = 4u; t < 12u; ++t) {
            extract_row0_bf16_tile_to_f32(
                reinterpret_cast<const uint16_t*>(qkvz_l1 + t * bf16_tile_bytes),
                qkv_new + t * 32u);
        }
        uint32_t* h_mut = reinterpret_cast<uint32_t*>(hist_l1);
        for (uint32_t i = 0; i < 2u * 384u; ++i) h_mut[i] = h_mut[i + 384u];
        for (uint32_t i = 0; i < 384u; ++i) h_mut[2u * 384u + i] = qkv_new[i];
        noc_async_write_page(h, hist_acc, hist_l1);
        noc_async_write_barrier();
    }
}
"""

_PUP_GDN_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/negative.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/log1p.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"

void kernel_main() {
    const uint32_t vc = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_in_x      = tt::CBIndex::c_0;
    constexpr uint32_t cb_in_w      = tt::CBIndex::c_1;
    constexpr uint32_t cb_z         = tt::CBIndex::c_2;
    constexpr uint32_t cb_norm_w    = tt::CBIndex::c_3;
    constexpr uint32_t cb_scalars   = tt::CBIndex::c_4;
    constexpr uint32_t cb_S_in      = tt::CBIndex::c_5;
    constexpr uint32_t cb_sc1       = tt::CBIndex::c_6;
    constexpr uint32_t cb_q         = tt::CBIndex::c_9;
    constexpr uint32_t cb_v         = tt::CBIndex::c_11;
    constexpr uint32_t cb_d         = tt::CBIndex::c_12;
    constexpr uint32_t cb_beta      = tt::CBIndex::c_13;
    constexpr uint32_t cb_k_col     = tt::CBIndex::c_14;
    constexpr uint32_t cb_delta     = tt::CBIndex::c_15;
    constexpr uint32_t cb_out_f32   = tt::CBIndex::c_16;
    constexpr uint32_t cb_tmp       = tt::CBIndex::c_17;
    constexpr uint32_t cb_tmp2      = tt::CBIndex::c_18;
    constexpr uint32_t cb_stmp      = tt::CBIndex::c_19;
    constexpr uint32_t cb_S_out     = tt::CBIndex::c_20;
    constexpr uint32_t cb_out_bf16  = tt::CBIndex::c_21;
    constexpr uint32_t cb_red1      = tt::CBIndex::c_23;
    constexpr uint32_t cb_q_norm    = tt::CBIndex::c_24;
    constexpr uint32_t cb_k_norm    = tt::CBIndex::c_25;
    constexpr uint32_t cb_psum      = tt::CBIndex::c_26;
    constexpr uint32_t cb_gsum      = tt::CBIndex::c_27;
    constexpr uint32_t cb_vsend     = tt::CBIndex::c_29;

    constexpr uint32_t INV_SQRT_128_BITS = 0x3db504f3u;
    constexpr uint32_t INV_128_BITS      = 0x3c000000u;
    constexpr uint32_t EPS_1E6_BITS      = 0x358637bdu;

    compute_kernel_hw_startup(cb_in_x, cb_in_w, cb_tmp);
    cb_wait_front(cb_sc1, 1);

    // ===== PHASE 1: Parallel across the 4 cores of each head (Q || K+k_col || d+beta+V2 || V3+V0+V1)! =====
    if (vc == 0u || vc == 1u) {
        reconfig_data_format(cb_in_x, cb_in_w);
        pack_reconfig_data_format(cb_tmp);
        mul_init(cb_in_x, cb_in_w);
        cb_reserve_back(cb_tmp, 4);
        PACK((llk_pack_reconfig_l1_acc(0)));
        for (uint32_t tap = 0; tap < 4u; ++tap) {
            cb_wait_front(cb_in_x, 4);
            cb_wait_front(cb_in_w, 4);
            tile_regs_acquire();
            for (uint32_t t = 0; t < 4u; ++t) mul_tiles(cb_in_x, cb_in_w, t, t, t);
            tile_regs_commit();
            tile_regs_wait();
            if (tap == 1u) PACK((llk_pack_reconfig_l1_acc(1)));
            for (uint32_t t = 0; t < 4u; ++t) pack_tile<true>(t, cb_tmp, t);
            tile_regs_release();
            cb_pop_front(cb_in_x, 4);
            cb_pop_front(cb_in_w, 4);
        }
        PACK((llk_pack_reconfig_l1_acc(0)));
        cb_push_back(cb_tmp, 4);
        cb_wait_front(cb_tmp, 4);

        reconfig_data_format_srca(cb_tmp);
        pack_reconfig_data_format(cb_q);
        cb_reserve_back(cb_q, 4);
        copy_init(cb_tmp);
        for (uint32_t t = 0; t < 4u; ++t) {
            tile_regs_acquire();
            copy_tile(cb_tmp, t, 0);
            copy_dest_values_init();
            copy_dest_values<DataFormat::Float32>(0, 1);
            sigmoid_tile_init<false>();
            sigmoid_tile<VectorMode::RC, false>(1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_q);
            tile_regs_release();
        }
        cb_push_back(cb_q, 4);
        cb_pop_front(cb_tmp, 4);
        cb_wait_front(cb_q, 4);

        // L2-norm(cb_q) -> cb_q_norm (vc==0) or cb_k_norm (vc==1)
        reconfig_data_format_srca(cb_q);
        pack_reconfig_data_format(cb_red1);
        cb_reserve_back(cb_red1, 1);
        tile_regs_acquire();
        copy_init(cb_q);
        for (uint32_t t = 0; t < 4u; ++t) copy_tile(cb_q, t, t);
        mul_binary_tile_init();
        for (uint32_t t = 0; t < 4u; ++t) mul_binary_tile(t, t, t);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(2, 3, 2);
        add_binary_tile(0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_red1);
        tile_regs_release();
        cb_push_back(cb_red1, 1);
        cb_wait_front(cb_red1, 1);

        reconfig_data_format(cb_red1, cb_sc1);
        pack_reconfig_data_format(cb_stmp);
        cb_reserve_back(cb_stmp, 1);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red1, cb_sc1, cb_stmp);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red1, cb_sc1, 0, 0, 0);
        reduce_uninit();
        binop_with_scalar_tile_init();
        add_unary_tile(0, EPS_1E6_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        if (vc == 0u) {
            binop_with_scalar_tile_init();
            mul_unary_tile(0, INV_SQRT_128_BITS);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_stmp);
        tile_regs_release();
        cb_push_back(cb_stmp, 1);
        cb_pop_front(cb_red1, 1);
        cb_wait_front(cb_stmp, 1);

        uint32_t cb_dst = (vc == 0u) ? cb_q_norm : cb_k_norm;
        reconfig_data_format(cb_q, cb_stmp);
        pack_reconfig_data_format(cb_dst);
        cb_reserve_back(cb_dst, 4);
        mul_bcast_cols_init(cb_q, cb_stmp);
        tile_regs_acquire();
        for (uint32_t t = 0; t < 4u; ++t) mul_tiles_bcast_cols(cb_q, cb_stmp, t, 0, t);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < 4u; ++t) pack_tile(t, cb_dst);
        tile_regs_release();
        cb_push_back(cb_dst, 4);
        cb_pop_front(cb_stmp, 1);
        cb_pop_front(cb_q, 4);

        if (vc == 1u) {
            cb_wait_front(cb_k_norm, 4);
            reconfig_data_format_srca(cb_k_norm);
            pack_reconfig_data_format(cb_k_col);
            cb_reserve_back(cb_k_col, 4);
            transpose_init(cb_k_norm);
            tile_regs_acquire();
            for (uint32_t t = 0; t < 4u; ++t) transpose_tile(cb_k_norm, t, t);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < 4u; ++t) pack_tile(t, cb_k_col);
            tile_regs_release();
            cb_push_back(cb_k_col, 4);
        }
    } else if (vc == 2u) {
        cb_wait_front(cb_scalars, 4);
        reconfig_data_format_srca(cb_scalars);
        pack_reconfig_data_format(cb_d);
        copy_init(cb_scalars);
        cb_reserve_back(cb_d, 1);
        cb_reserve_back(cb_beta, 1);
        tile_regs_acquire();
        for (uint32_t t = 0; t < 4u; ++t) copy_tile(cb_scalars, t, t);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        copy_dest_values_init();
        copy_dest_values<DataFormat::Float32>(0, 1);
        relu_tile_init();
        relu_tile(0);
        abs_tile_init();
        abs_tile(1);
        negative_tile_init();
        negative_tile(1);
        exp_tile_init();
        exp_tile(1, VectorMode::R);
        log1p_tile_init();
        log1p_tile(1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        negative_tile_init();
        negative_tile(0);
        exp_tile_init();
        exp_tile(0, VectorMode::R);
        sigmoid_tile_init<false>();
        sigmoid_tile<VectorMode::R, false>(3);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_d);
        pack_tile(3, cb_beta);
        tile_regs_release();
        cb_push_back(cb_d, 1);
        cb_push_back(cb_beta, 1);
        cb_pop_front(cb_scalars, 4);

        cb_wait_front(cb_in_x, 4);
        cb_wait_front(cb_in_w, 4);
        reconfig_data_format(cb_in_x, cb_in_w);
        pack_reconfig_data_format(cb_v);
        mul_init(cb_in_x, cb_in_w);
        cb_reserve_back(cb_v, 1);
        tile_regs_acquire();
        for (uint32_t tap = 0; tap < 4u; ++tap) mul_tiles(cb_in_x, cb_in_w, tap, tap, tap);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(2, 3, 2);
        add_binary_tile(0, 2, 0);
        copy_dest_values_init();
        copy_dest_values<DataFormat::Float32>(0, 1);
        sigmoid_tile_init<false>();
        sigmoid_tile<VectorMode::R, false>(1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_v);
        tile_regs_release();
        cb_pop_front(cb_in_x, 4);
        cb_pop_front(cb_in_w, 4);
        cb_push_back(cb_v, 1);
    } else {
        // vc == 3: V[3] -> cb_v (1), then V[0], V[1] -> cb_vsend (2)
        reconfig_data_format(cb_in_x, cb_in_w);
        mul_init(cb_in_x, cb_in_w);
        for (uint32_t j = 0; j < 3u; ++j) {
            cb_wait_front(cb_in_x, 4);
            cb_wait_front(cb_in_w, 4);
            uint32_t dst_cb = (j == 0u) ? cb_v : cb_vsend;
            if (j == 0u) cb_reserve_back(cb_v, 1);
            if (j == 1u) cb_reserve_back(cb_vsend, 2);
            pack_reconfig_data_format(dst_cb);
            tile_regs_acquire();
            for (uint32_t tap = 0; tap < 4u; ++tap) mul_tiles(cb_in_x, cb_in_w, tap, tap, tap);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            add_binary_tile(2, 3, 2);
            add_binary_tile(0, 2, 0);
            copy_dest_values_init();
            copy_dest_values<DataFormat::Float32>(0, 1);
            sigmoid_tile_init<false>();
            sigmoid_tile<VectorMode::R, false>(1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, dst_cb);
            tile_regs_release();
            cb_pop_front(cb_in_x, 4);
            cb_pop_front(cb_in_w, 4);
            if (j == 0u) cb_push_back(cb_v, 1);
            if (j == 2u) cb_push_back(cb_vsend, 2);
        }
    }

    // ===== PHASE 2: Wait for writer's 4-core L1 NOC exchange -> S update + 4-core RMSNorm! =====
    cb_wait_front(cb_q_norm, 4);
    cb_wait_front(cb_k_norm, 4);
    cb_wait_front(cb_k_col, 4);
    cb_wait_front(cb_d, 1);
    cb_wait_front(cb_beta, 1);
    cb_wait_front(cb_v, 1);

    reconfig_data_format(cb_q_norm, cb_k_norm);
    pack_reconfig_data_format(cb_red1);
    mul_init(cb_q_norm, cb_k_norm);
    cb_reserve_back(cb_red1, 1);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 4u; ++t) mul_tiles(cb_q_norm, cb_k_norm, t, t, t);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    add_binary_tile(2, 3, 2);
    add_binary_tile(0, 2, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_red1);
    tile_regs_release();
    cb_push_back(cb_red1, 1);
    cb_wait_front(cb_red1, 1);

    reconfig_data_format(cb_red1, cb_sc1);
    pack_reconfig_data_format(cb_stmp);
    cb_reserve_back(cb_stmp, 1);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red1, cb_sc1, cb_stmp);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red1, cb_sc1, 0, 0, 0);
    reduce_uninit();
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_stmp);
    tile_regs_release();
    cb_push_back(cb_stmp, 1);
    cb_pop_front(cb_red1, 1);
    cb_wait_front(cb_stmp, 1);

    cb_wait_front(cb_S_in, 4);
    reconfig_data_format(cb_q_norm, cb_S_in);
    pack_reconfig_data_format(cb_tmp);
    matmul_init(cb_q_norm, cb_S_in);
    cb_reserve_back(cb_tmp, 1);
    cb_reserve_back(cb_tmp2, 1);
    tile_regs_acquire();
    for (uint32_t r = 0; r < 4u; ++r) {
        matmul_tiles(cb_q_norm, cb_S_in, r, r, 0);
        matmul_tiles(cb_k_norm, cb_S_in, r, r, 1);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_tmp);
    pack_tile(1, cb_tmp2);
    tile_regs_release();
    cb_push_back(cb_tmp, 1);
    cb_push_back(cb_tmp2, 1);
    cb_wait_front(cb_tmp, 1);
    cb_wait_front(cb_tmp2, 1);

    // Fused Phase 2A: delta = beta * (v - d * (k@S)) in 2 barriers (was 3!)
    cb_reserve_back(cb_delta, 1);
    reconfig_data_format(cb_tmp2, cb_d);
    pack_reconfig_data_format(cb_delta);
    tile_regs_acquire();
    mul_bcast_scalar_init(cb_tmp2, cb_d);
    mul_tiles_bcast_scalar(cb_tmp2, cb_d, 0, 0, 0);
    reconfig_data_format_srca(cb_v);
    copy_init(cb_v);
    copy_tile(cb_v, 0, 1);
    sub_binary_tile_init();
    sub_binary_tile(1, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_delta);
    tile_regs_release();
    cb_pop_front(cb_tmp2, 1);
    cb_push_back(cb_delta, 1);
    cb_wait_front(cb_delta, 1);

    reconfig_data_format(cb_delta, cb_beta);
    pack_reconfig_data_format(cb_tmp2);
    mul_bcast_scalar_init(cb_delta, cb_beta);
    cb_reserve_back(cb_tmp2, 1);
    tile_regs_acquire();
    mul_tiles_bcast_scalar(cb_delta, cb_beta, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_tmp2);
    tile_regs_release();
    cb_pop_front(cb_delta, 1);
    cb_push_back(cb_tmp2, 1);
    cb_wait_front(cb_tmp2, 1);

    // Swap alias: cb_tmp2 now holds delta; compute out_f32 + out_f32^2 in ONE barrier (was 4!)
    cb_reserve_back(cb_out_f32, 1);
    cb_reserve_back(cb_red1, 1);
    tile_regs_acquire();
    reconfig_data_format(cb_tmp, cb_d);
    mul_bcast_scalar_init(cb_tmp, cb_d);
    mul_tiles_bcast_scalar(cb_tmp, cb_d, 0, 0, 0);
    reconfig_data_format(cb_tmp2, cb_stmp);
    mul_bcast_cols_init(cb_tmp2, cb_stmp);
    mul_tiles_bcast_cols(cb_tmp2, cb_stmp, 0, 0, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    copy_dest_values_init();
    copy_dest_values<DataFormat::Float32>(0, 1);
    mul_binary_tile_init();
    mul_binary_tile(1, 1, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_out_f32);
    pack_tile(0, cb_out_f32);
    pack_reconfig_data_format(cb_red1);
    pack_tile(1, cb_red1);
    tile_regs_release();
    cb_pop_front(cb_tmp, 1);
    cb_pop_front(cb_stmp, 1);
    cb_push_back(cb_out_f32, 1);
    cb_push_back(cb_red1, 1);
    cb_wait_front(cb_out_f32, 1);
    cb_wait_front(cb_red1, 1);

    // Push cb_psum BEFORE S_out so 4-core writer RMS NOC sum overlaps 100% behind S_out compute!
    reconfig_data_format(cb_red1, cb_sc1);
    pack_reconfig_data_format(cb_psum);
    cb_reserve_back(cb_psum, 1);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red1, cb_sc1, cb_psum);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red1, cb_sc1, 0, 0, 0);
    reduce_uninit();
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_psum);
    tile_regs_release();
    cb_pop_front(cb_red1, 1);
    cb_push_back(cb_psum, 1);

    // S_out = d * S_in + k_col @ delta (cb_tmp2 holds delta!)
    cb_reserve_back(cb_S_out, 4);
    reconfig_data_format(cb_S_in, cb_d);
    pack_reconfig_data_format(cb_S_out);
    mul_bcast_scalar_init(cb_S_in, cb_d);
    PACK((llk_pack_reconfig_l1_acc(0)));
    tile_regs_acquire();
    for (uint32_t r = 0; r < 4u; ++r) mul_tiles_bcast_scalar(cb_S_in, cb_d, r, 0, r);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t r = 0; r < 4u; ++r) pack_tile<true>(r, cb_S_out, r);
    tile_regs_release();

    reconfig_data_format(cb_k_col, cb_tmp2);
    matmul_init(cb_k_col, cb_tmp2);
    tile_regs_acquire();
    for (uint32_t r = 0; r < 4u; ++r) matmul_tiles(cb_k_col, cb_tmp2, r, 0, r);
    tile_regs_commit();
    tile_regs_wait();
    PACK((llk_pack_reconfig_l1_acc(1)));
    for (uint32_t r = 0; r < 4u; ++r) pack_tile<true>(r, cb_S_out, r);
    PACK((llk_pack_reconfig_l1_acc(0)));
    tile_regs_release();
    cb_push_back(cb_S_out, 4);

    // cb_gsum is ALREADY ready from writer overlap! Compute rsqrt -> fused norm_out * silu(z) -> cb_out_bf16!
    cb_wait_front(cb_gsum, 1);
    reconfig_data_format_srca(cb_gsum);
    pack_reconfig_data_format(cb_stmp);
    cb_reserve_back(cb_stmp, 1);
    copy_init(cb_gsum);
    tile_regs_acquire();
    copy_tile(cb_gsum, 0, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, INV_128_BITS);
    add_unary_tile(0, EPS_1E6_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_stmp);
    tile_regs_release();
    cb_pop_front(cb_gsum, 1);
    cb_push_back(cb_stmp, 1);
    cb_wait_front(cb_stmp, 1);

    cb_wait_front(cb_norm_w, 1);
    cb_wait_front(cb_z, 1);
    cb_reserve_back(cb_out_bf16, 1);
    pack_reconfig_data_format(cb_out_bf16);
    tile_regs_acquire();
    reconfig_data_format(cb_out_f32, cb_stmp);
    mul_bcast_scalar_init(cb_out_f32, cb_stmp);
    mul_tiles_bcast_scalar(cb_out_f32, cb_stmp, 0, 0, 0);
    reconfig_data_format_srca(cb_norm_w);
    copy_init(cb_norm_w);
    copy_tile(cb_norm_w, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    reconfig_data_format_srca(cb_z);
    copy_init(cb_z);
    copy_tile(cb_z, 0, 2);
    copy_dest_values_init();
    copy_dest_values<DataFormat::Float32>(2, 3);
    sigmoid_tile_init<false>();
    sigmoid_tile<VectorMode::R, false>(3);
    mul_binary_tile_init();
    mul_binary_tile(2, 3, 2);
    mul_binary_tile(0, 2, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out_bf16);
    tile_regs_release();
    cb_push_back(cb_out_bf16, 1);

    cb_pop_front(cb_stmp, 1);
    cb_pop_front(cb_norm_w, 1);
    cb_pop_front(cb_z, 1);
    cb_pop_front(cb_out_f32, 1);
    cb_pop_front(cb_tmp2, 1);
    cb_pop_front(cb_k_col, 4);
    cb_pop_front(cb_S_in, 4);
    cb_pop_front(cb_d, 1);
    cb_pop_front(cb_beta, 1);
    cb_pop_front(cb_q_norm, 4);
    cb_pop_front(cb_k_norm, 4);
    cb_pop_front(cb_v, 1);
    cb_pop_front(cb_sc1, 1);
}
"""

_PUP_GDN_TP4_WRITER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto S_args   = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<S_args.next_compile_time_args_offset()>();

    const uint32_t h  = get_arg_val<uint32_t>(0);
    const uint32_t vc = get_arg_val<uint32_t>(1);
    uint32_t px[4], py[4];
    for (uint32_t j = 0; j < 4u; ++j) {
        px[j] = get_arg_val<uint32_t>(2u + j * 2u);
        py[j] = get_arg_val<uint32_t>(3u + j * 2u);
    }
    const uint32_t S_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t sem0_id  = get_common_arg_val<uint32_t>(2);
    const uint32_t sem1_id  = get_common_arg_val<uint32_t>(3);
    const uint32_t sem2_id  = get_common_arg_val<uint32_t>(4);

    constexpr uint32_t cb_v        = tt::CBIndex::c_11;
    constexpr uint32_t cb_d        = tt::CBIndex::c_12;
    constexpr uint32_t cb_beta     = tt::CBIndex::c_13;
    constexpr uint32_t cb_k_col    = tt::CBIndex::c_14;
    constexpr uint32_t cb_S_out    = tt::CBIndex::c_20;
    constexpr uint32_t cb_out_bf16 = tt::CBIndex::c_21;
    constexpr uint32_t cb_q_norm   = tt::CBIndex::c_24;
    constexpr uint32_t cb_k_norm   = tt::CBIndex::c_25;
    constexpr uint32_t cb_psum     = tt::CBIndex::c_26;
    constexpr uint32_t cb_gsum     = tt::CBIndex::c_27;
    constexpr uint32_t cb_wscr     = tt::CBIndex::c_28;
    constexpr uint32_t cb_vsend    = tt::CBIndex::c_29;
    constexpr uint32_t f32_tile_bytes  = 4096;
    constexpr uint32_t bf16_tile_bytes = 2048;

    uint32_t sem0_addr = get_semaphore(sem0_id);
    uint32_t sem1_addr = get_semaphore(sem1_id);
    uint32_t sem2_addr = get_semaphore(sem2_id);
    volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem0_addr);
    volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem1_addr);
    volatile tt_l1_ptr uint32_t* sem2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem2_addr);

    // ===== PHASE 1 L1 NOC Exchange across the 4 cores of head h (~1-2 us!) =====
    if (vc == 0u) {
        cb_wait_front(cb_q_norm, 4);
        uint32_t qp = get_read_ptr(cb_q_norm);
        for (uint32_t j = 1u; j < 4u; ++j) noc_async_write(qp, get_noc_addr(px[j], py[j], qp), 4u * f32_tile_bytes);
        noc_async_write_barrier();
        for (uint32_t j = 1u; j < 4u; ++j) noc_semaphore_inc(get_noc_addr(px[j], py[j], sem0_addr), 1u);
        noc_semaphore_wait(sem0, 3u);
        noc_semaphore_set(sem0, 0u);
        cb_reserve_back(cb_k_norm, 4); cb_push_back(cb_k_norm, 4);
        cb_reserve_back(cb_k_col, 4);  cb_push_back(cb_k_col, 4);
        cb_reserve_back(cb_d, 1);      cb_push_back(cb_d, 1);
        cb_reserve_back(cb_beta, 1);   cb_push_back(cb_beta, 1);
        cb_reserve_back(cb_v, 1);      cb_push_back(cb_v, 1);
    } else if (vc == 1u) {
        cb_wait_front(cb_k_norm, 4);
        cb_wait_front(cb_k_col, 4);
        uint32_t kp  = get_read_ptr(cb_k_norm);
        uint32_t kcp = get_read_ptr(cb_k_col);
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (j == 1u) continue;
            noc_async_write(kp,  get_noc_addr(px[j], py[j], kp),  4u * f32_tile_bytes);
            noc_async_write(kcp, get_noc_addr(px[j], py[j], kcp), 4u * f32_tile_bytes);
        }
        noc_async_write_barrier();
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (j != 1u) noc_semaphore_inc(get_noc_addr(px[j], py[j], sem0_addr), 1u);
        }
        noc_semaphore_wait(sem0, 3u);
        noc_semaphore_set(sem0, 0u);
        cb_reserve_back(cb_q_norm, 4); cb_push_back(cb_q_norm, 4);
        cb_reserve_back(cb_d, 1);      cb_push_back(cb_d, 1);
        cb_reserve_back(cb_beta, 1);   cb_push_back(cb_beta, 1);
        cb_reserve_back(cb_v, 1);      cb_push_back(cb_v, 1);
    } else if (vc == 2u) {
        cb_wait_front(cb_d, 1);
        cb_wait_front(cb_beta, 1);
        uint32_t dp = get_read_ptr(cb_d);
        uint32_t bp = get_read_ptr(cb_beta);
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (j == 2u) continue;
            noc_async_write(dp, get_noc_addr(px[j], py[j], dp), f32_tile_bytes);
            noc_async_write(bp, get_noc_addr(px[j], py[j], bp), f32_tile_bytes);
        }
        noc_async_write_barrier();
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (j != 2u) noc_semaphore_inc(get_noc_addr(px[j], py[j], sem0_addr), 1u);
        }
        noc_semaphore_wait(sem0, 3u);
        noc_semaphore_set(sem0, 0u);
        cb_reserve_back(cb_q_norm, 4); cb_push_back(cb_q_norm, 4);
        cb_reserve_back(cb_k_norm, 4); cb_push_back(cb_k_norm, 4);
        cb_reserve_back(cb_k_col, 4);  cb_push_back(cb_k_col, 4);
    } else {
        cb_wait_front(cb_vsend, 2);
        uint32_t vsp = get_read_ptr(cb_vsend);
        uint32_t vdst = get_write_ptr(cb_v);
        noc_async_write(vsp,                  get_noc_addr(px[0], py[0], vdst), f32_tile_bytes);
        noc_async_write(vsp + f32_tile_bytes, get_noc_addr(px[1], py[1], vdst), f32_tile_bytes);
        noc_async_write_barrier();
        for (uint32_t j = 0u; j < 3u; ++j) noc_semaphore_inc(get_noc_addr(px[j], py[j], sem0_addr), 1u);
        cb_pop_front(cb_vsend, 2);
        noc_semaphore_wait(sem0, 3u);
        noc_semaphore_set(sem0, 0u);
        cb_reserve_back(cb_q_norm, 4); cb_push_back(cb_q_norm, 4);
        cb_reserve_back(cb_k_norm, 4); cb_push_back(cb_k_norm, 4);
        cb_reserve_back(cb_k_col, 4);  cb_push_back(cb_k_col, 4);
        cb_reserve_back(cb_d, 1);      cb_push_back(cb_d, 1);
        cb_reserve_back(cb_beta, 1);   cb_push_back(cb_beta, 1);
    }

    // ===== PHASE 2: Overlap 4-core RMSNorm (sem1/sem2) behind S_out compute, then overlap S_out DRAM write behind final gate! =====
    const auto S_acc   = TensorAccessor(S_args,   S_addr,   f32_tile_bytes);
    const auto out_acc = TensorAccessor(out_args, out_addr, bf16_tile_bytes);

    uint32_t wscr_addr = get_write_ptr(cb_wscr);
    cb_wait_front(cb_psum, 1);
    uint32_t psum_ptr = get_read_ptr(cb_psum);
    noc_async_write(psum_ptr, get_noc_addr(px[0], py[0], wscr_addr + vc * 16u), 4u);
    noc_async_write_barrier();
    cb_pop_front(cb_psum, 1);
    noc_semaphore_inc(get_noc_addr(px[0], py[0], sem1_addr), 1u);

    cb_reserve_back(cb_gsum, 1);
    uint32_t gsum_ptr = get_write_ptr(cb_gsum);
    if (vc == 0u) {
        noc_semaphore_wait(sem1, 4u);
        noc_semaphore_set(sem1, 0u);
        volatile tt_l1_ptr float* slots = reinterpret_cast<volatile tt_l1_ptr float*>(wscr_addr);
        float tot = slots[0] + slots[4] + slots[8] + slots[12];
        *reinterpret_cast<volatile tt_l1_ptr float*>(gsum_ptr) = tot;
        for (uint32_t j = 1u; j < 4u; ++j) {
            noc_async_write(gsum_ptr, get_noc_addr(px[j], py[j], gsum_ptr), 4u);
        }
        noc_async_write_barrier();
        for (uint32_t j = 1u; j < 4u; ++j) {
            noc_semaphore_inc(get_noc_addr(px[j], py[j], sem2_addr), 1u);
        }
    } else {
        noc_semaphore_wait(sem2, 1u);
        noc_semaphore_set(sem2, 0u);
    }
    cb_push_back(cb_gsum, 1);

    cb_wait_front(cb_S_out, 4);
    uint32_t s_l1 = get_read_ptr(cb_S_out);
    for (uint32_t r = 0; r < 4u; ++r) {
        noc_async_write_tile(h * 16u + r * 4u + vc, S_acc, s_l1 + r * f32_tile_bytes);
    }
    cb_wait_front(cb_out_bf16, 1);
    noc_async_write_page(4u * h + vc, out_acc, get_read_ptr(cb_out_bf16));
    noc_async_write_barrier();
    cb_pop_front(cb_S_out, 4);
    cb_pop_front(cb_out_bf16, 1);
}
"""

_PUP_GDN_TREE_READER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE uint32_t tile_row_base(uint32_t r) {
    return (r < 16u) ? (r * 16u) : (512u + (r - 16u) * 16u);
}

FORCE_INLINE uint32_t tile_elem_idx(uint32_t r, uint32_t c) {
    uint32_t fr = r >> 4, lr = r & 15u;
    uint32_t fc = c >> 4, lc = c & 15u;
    return ((fr * 2u + fc) << 8) + (lr << 4) + lc;
}

__attribute__((noinline)) static void write_row_f32(uint32_t* tile_ptr, uint32_t r, const uint32_t* vec32) {
    uint32_t rb = tile_row_base(r);
    for (uint32_t i = 0; i < 16u; ++i) tile_ptr[rb + i] = vec32[i];
    for (uint32_t i = 0; i < 16u; ++i) tile_ptr[rb + 256u + i] = vec32[16u + i];
}

__attribute__((noinline)) static void extract_row_bf16_to_f32(const uint16_t* bf16_tile, uint32_t r, uint32_t* dst32) {
    uint32_t rb_u32 = (r < 16u) ? (r * 8u) : (256u + (r - 16u) * 8u);
    const uint32_t* f0 = reinterpret_cast<const uint32_t*>(bf16_tile) + rb_u32;
    const uint32_t* f1 = f0 + 128u;
    for (uint32_t i = 0; i < 8u; ++i) {
        uint32_t p = f0[i];
        dst32[2u * i + 0u] = (p & 0xffffu) << 16;
        dst32[2u * i + 1u] = (p & 0xffff0000u);
    }
    for (uint32_t i = 0; i < 8u; ++i) {
        uint32_t p = f1[i];
        dst32[16u + 2u * i + 0u] = (p & 0xffffu) << 16;
        dst32[16u + 2u * i + 1u] = (p & 0xffff0000u);
    }
}

void kernel_main() {
    constexpr uint32_t K_TILE_OFF  = get_compile_time_arg_val(0);
    constexpr uint32_t V_TILE_OFF  = get_compile_time_arg_val(1);
    constexpr uint32_t Z_TILE_OFF  = get_compile_time_arg_val(2);
    constexpr uint32_t BA_TILE_OFF = get_compile_time_arg_val(3);
    constexpr uint32_t N_NODES     = get_compile_time_arg_val(4);
    constexpr auto allp_args   = TensorAccessorArgs<5>();
    constexpr auto dram_args   = TensorAccessorArgs<allp_args.next_compile_time_args_offset()>();
    constexpr auto meta_args   = TensorAccessorArgs<dram_args.next_compile_time_args_offset()>();

    const uint32_t h  = get_arg_val<uint32_t>(0);
    const uint32_t vc = get_arg_val<uint32_t>(1);
    const uint32_t kh = h >> 1;

    const uint32_t allp_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t hist_addr   = get_common_arg_val<uint32_t>(1);
    const uint32_t convw_addr  = get_common_arg_val<uint32_t>(2);
    const uint32_t params_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t S_addr      = get_common_arg_val<uint32_t>(4);
    const uint32_t meta_addr   = get_common_arg_val<uint32_t>(5);
    const uint32_t pk_addr     = get_common_arg_val<uint32_t>(6);
    const uint32_t pd_addr     = get_common_arg_val<uint32_t>(7);
    const uint32_t pld_addr    = get_common_arg_val<uint32_t>(8);
    const uint32_t pqkv_addr   = get_common_arg_val<uint32_t>(9);

    constexpr uint32_t cb_in_x    = tt::CBIndex::c_0;  // BF16 X_cur[0..n_tiles-1]
    constexpr uint32_t cb_in_w    = tt::CBIndex::c_1;  // FP32 conv_w[tap][t]
    constexpr uint32_t cb_z       = tt::CBIndex::c_2;  // BF16 Z tile (direct NOC!)
    constexpr uint32_t cb_norm_w  = tt::CBIndex::c_3;  // FP32 norm_w row 0
    constexpr uint32_t cb_scalars = tt::CBIndex::c_4;  // FP32 a, dt, A, b (vc==2)
    constexpr uint32_t cb_S_in    = tt::CBIndex::c_5;  // FP32 S_in (4 tiles)
    constexpr uint32_t cb_sc1     = tt::CBIndex::c_6;  // FP32 all-1.0 tile
    constexpr uint32_t cb_commit  = tt::CBIndex::c_7;  // FP32 8 tiles (commit WY)
    constexpr uint32_t cb_masks   = tt::CBIndex::c_8;  // FP32 12 tiles: ANC_INCL, ANC_STR, P_cur[0..2], P_his[0..2], H_prev[0..3]
    constexpr uint32_t cb_scratch = tt::CBIndex::c_22;

    constexpr uint32_t bf16_tb    = 2048;
    constexpr uint32_t f32_tb     = 4096;
    constexpr uint32_t hist_pb    = 3 * 384 * 4;
    constexpr uint32_t convw_pb   = 4 * 384 * 4;
    constexpr uint32_t params_pb  = 144 * 4;
    constexpr uint32_t meta_pb    = 64 * 4;
    constexpr uint32_t pld_pb     = 32 * 4;

    const auto allp_acc   = TensorAccessor(allp_args,   allp_addr,   bf16_tb);
    const auto hist_acc   = TensorAccessor(dram_args,   hist_addr,   hist_pb);
    const auto convw_acc  = TensorAccessor(dram_args,   convw_addr,  convw_pb);
    const auto params_acc = TensorAccessor(dram_args,   params_addr, params_pb);
    const auto S_acc      = TensorAccessor(dram_args,   S_addr,      f32_tb);
    const auto meta_acc   = TensorAccessor(meta_args,   meta_addr,   meta_pb);
    const auto pk_acc     = TensorAccessor(dram_args,   pk_addr,     f32_tb);
    const auto pd_acc     = TensorAccessor(dram_args,   pd_addr,     f32_tb);
    const auto pld_acc    = TensorAccessor(dram_args,   pld_addr,    pld_pb);
    const auto pqkv_acc   = TensorAccessor(dram_args,   pqkv_addr,   bf16_tb);

    // Scratch layout (16 * 4096 = 65536 B)
    uint32_t sb        = get_write_ptr(cb_scratch);
    uint32_t meta_l1   = sb;                // 256 B
    uint32_t pld_l1    = sb + 256u;         // 128 B
    uint32_t hist_l1   = sb + 512u;         // 4608 B
    uint32_t convw_l1  = sb + 5120u;        // 6144 B
    uint32_t params_l1 = sb + 11264u;       // 576 B
    uint32_t ba_l1     = sb + 11840u;       // 4096 B
    uint32_t zero_l1   = sb + 15936u;       // 4096 B
    uint32_t pk_l1     = sb + 20032u;       // 16384 B
    uint32_t pd_l1     = sb + 36416u;       // 4096 B
    uint32_t pqkv_l1   = sb + 40512u;       // 24576 B

    const uint32_t n_tiles = (vc == 2u) ? 1u : ((vc == 3u) ? 3u : 4u);
    uint32_t ch_tile[4];
    if (vc == 0u) {
        ch_tile[0] = 0u; ch_tile[1] = 1u; ch_tile[2] = 2u; ch_tile[3] = 3u;
    } else if (vc == 1u) {
        ch_tile[0] = 4u; ch_tile[1] = 5u; ch_tile[2] = 6u; ch_tile[3] = 7u;
    } else if (vc == 2u) {
        ch_tile[0] = 10u;
    } else {
        ch_tile[0] = 11u; ch_tile[1] = 8u; ch_tile[2] = 9u;
    }

    // Burst 1: meta + conv_w + params + S_in + hist + direct BF16 all_p -> cb_in_x & cb_z!
    cb_reserve_back(cb_sc1, 1);
    cb_reserve_back(cb_S_in, 4);
    cb_reserve_back(cb_in_x, 4);
    cb_reserve_back(cb_z, 1);
    uint32_t S_in_l1 = get_write_ptr(cb_S_in);
    uint32_t x_bf16  = get_write_ptr(cb_in_x);
    noc_async_read_page(0u, meta_acc, meta_l1);
    noc_async_read_page(h, hist_acc, hist_l1);
    noc_async_read_page(h, convw_acc, convw_l1);
    noc_async_read_page(h, params_acc, params_l1);
    for (uint32_t r = 0; r < 4u; ++r) noc_async_read_page(h * 16u + r * 4u + vc, S_acc, S_in_l1 + r * f32_tb);
    noc_async_read_page(Z_TILE_OFF + 4u * h + vc, allp_acc, get_write_ptr(cb_z));
    if (vc == 0u) {
        for (uint32_t t = 0; t < 4u; ++t) noc_async_read_page(4u * kh + t, allp_acc, x_bf16 + t * bf16_tb);
    } else if (vc == 1u) {
        for (uint32_t t = 0; t < 4u; ++t) noc_async_read_page(K_TILE_OFF + 4u * kh + t, allp_acc, x_bf16 + t * bf16_tb);
    } else if (vc == 2u) {
        noc_async_read_page(BA_TILE_OFF,     allp_acc, ba_l1);
        noc_async_read_page(BA_TILE_OFF + 1, allp_acc, ba_l1 + bf16_tb);
        noc_async_read_page(V_TILE_OFF + 4u * h + 2u, allp_acc, x_bf16);
    } else {
        noc_async_read_page(V_TILE_OFF + 4u * h + 3u, allp_acc, x_bf16 + 0u * bf16_tb);
        noc_async_read_page(V_TILE_OFF + 4u * h + 0u, allp_acc, x_bf16 + 1u * bf16_tb);
        noc_async_read_page(V_TILE_OFF + 4u * h + 1u, allp_acc, x_bf16 + 2u * bf16_tb);
    }
    uint32_t* zp_r = reinterpret_cast<uint32_t*>(zero_l1);
    uint32_t* op_r = reinterpret_cast<uint32_t*>(get_write_ptr(cb_sc1));
    for (uint32_t i = 0; i < 1024u; ++i) { zp_r[i] = 0u; op_r[i] = 0x3f800000u; }
    noc_async_read_barrier();
    cb_push_back(cb_sc1, 1);
    cb_push_back(cb_S_in, 4);
    cb_push_back(cb_in_x, 4);
    cb_push_back(cb_z, 1);

    const uint32_t* meta_u32 = reinterpret_cast<const uint32_t*>(meta_l1);
    const uint32_t qkv_wslot = meta_u32[0] & 1u;
    const uint32_t qkv_rslot = qkv_wslot ^ 1u;
    const uint32_t pqkv_rbase = (qkv_rslot * 8u + h) * 12u;
    const uint32_t pqkv_wbase = (qkv_wslot * 8u + h) * 12u;
    const uint32_t prev_L    = meta_u32[1];
    uint32_t prev_path[8];
    for (uint32_t j = 0; j < 8u; ++j) prev_path[j] = meta_u32[2u + j];
    uint32_t par[32];
    for (uint32_t u = 0; u < N_NODES; ++u) par[u] = meta_u32[10u + u];

    // Save THIS step's BF16 QKV tiles straight from x_bf16 into ping-pong slot pqkv_wbase (async!)
    for (uint32_t t = 0; t < n_tiles; ++t) {
        noc_async_write_page(pqkv_wbase + ch_tile[t], pqkv_acc, x_bf16 + t * bf16_tb);
    }

    // Burst 2: zero local CBs + read prev_wy_* / prev_qkv if prev_L > 0!
    uint64_t zero_noc = get_noc_addr(my_x[0], my_y[0], zero_l1);
    cb_reserve_back(cb_masks, 12);
    uint32_t mk_ptr = get_write_ptr(cb_masks);
    for (uint32_t t = 0; t < 12u; ++t) noc_async_read(zero_noc, mk_ptr + t * f32_tb, f32_tb);
    uint32_t hprev_ptr = mk_ptr + 8u * f32_tb;

    cb_reserve_back(cb_commit, 8);
    uint32_t cm_ptr = get_write_ptr(cb_commit);
    for (uint32_t t = 0; t < 8u; ++t) noc_async_read(zero_noc, cm_ptr + t * f32_tb, f32_tb);

    cb_reserve_back(cb_norm_w, 1);
    uint32_t nw_ptr = get_write_ptr(cb_norm_w);
    noc_async_read(zero_noc, nw_ptr, f32_tb);

    uint32_t wp0 = get_write_ptr(cb_in_w);
    for (uint32_t t = 0; t < 8u; ++t) noc_async_read(zero_noc, wp0 + t * f32_tb, f32_tb);

    uint32_t sc_ptr = 0u;
    if (vc == 2u) {
        cb_reserve_back(cb_scalars, 4);
        sc_ptr = get_write_ptr(cb_scalars);
        for (uint32_t t = 0; t < 4u; ++t) noc_async_read(zero_noc, sc_ptr + t * f32_tb, f32_tb);
    }
    if (prev_L > 0u) {
        noc_async_read_page(h, pld_acc, pld_l1);
        for (uint32_t t = 0; t < 4u; ++t) noc_async_read_page(h * 4u + t, pk_acc, pk_l1 + t * f32_tb);
        noc_async_read_page(h * 4u + vc, pd_acc, pd_l1);
        if (vc == 0u) {
            for (uint32_t t = 0; t < 12u; ++t) noc_async_read_page(pqkv_rbase + t, pqkv_acc, pqkv_l1 + t * bf16_tb);
        } else {
            for (uint32_t t = 0; t < n_tiles; ++t) {
                uint32_t ti = ch_tile[t];
                noc_async_read_page(pqkv_rbase + ti, pqkv_acc, pqkv_l1 + ti * bf16_tb);
            }
        }
    }
    noc_async_read_barrier();

    // Build cb_masks: [0]=ANC_INCL, [1]=ANC_STR, [2..4]=P_cur[0..2], [5..7]=P_his[0..2] -> push ASAP so FPU starts!
    uint32_t* m_incl = reinterpret_cast<uint32_t*>(mk_ptr + 0u * f32_tb);
    uint32_t* m_str  = reinterpret_cast<uint32_t*>(mk_ptr + 1u * f32_tb);
    for (uint32_t u = 0; u < N_NODES; ++u) {
        m_incl[tile_elem_idx(u, u)] = 0x3f800000u;
        uint32_t cur = par[u];
        for (uint32_t hop = 0; cur != 0xFFFFFFFFu && hop < 8u; ++hop) {
            uint32_t e = tile_elem_idx(u, cur);
            m_incl[e] = 0x3f800000u;
            m_str[e]  = 0x3f800000u;
            cur = (cur < N_NODES) ? par[cur] : 0xFFFFFFFFu;
        }
        cur = u;
        int32_t h_off = 0;
        for (int32_t tap = 2; tap >= 0; --tap) {
            if (cur != 0xFFFFFFFFu) {
                cur = par[cur];
                if (cur == 0xFFFFFFFFu) h_off = -1;
            } else {
                --h_off;
            }
            if (cur != 0xFFFFFFFFu) {
                reinterpret_cast<uint32_t*>(mk_ptr + (2u + uint32_t(tap)) * f32_tb)[tile_elem_idx(u, cur)] = 0x3f800000u;
            } else {
                uint32_t hidx = uint32_t(3 + h_off);
                reinterpret_cast<uint32_t*>(mk_ptr + (5u + uint32_t(tap)) * f32_tb)[tile_elem_idx(u, hidx)] = 0x3f800000u;
            }
        }
    }

    // Advance hist_l1 by prev_L tokens (vc==0 updates all 12 tiles & writes DRAM; other vcs update only their n_tiles!)
    uint32_t* hist_mut = reinterpret_cast<uint32_t*>(hist_l1);
    if (prev_L > 0u) {
        uint32_t keep = (prev_L < 3u) ? (3u - prev_L) : 0u;
        uint32_t take = (prev_L < 3u) ? prev_L : 3u;
        uint32_t n_up = (vc == 0u) ? 12u : n_tiles;
        for (uint32_t k_i = 0; k_i < keep; ++k_i) {
            uint32_t* dst = hist_mut + k_i * 384u;
            const uint32_t* src = hist_mut + (k_i + prev_L) * 384u;
            for (uint32_t ui = 0; ui < n_up; ++ui) {
                uint32_t ti = (vc == 0u) ? ui : ch_tile[ui];
                for (uint32_t i = 0; i < 32u; ++i) dst[ti * 32u + i] = src[ti * 32u + i];
            }
        }
        uint32_t p_start = prev_L - take;
        for (uint32_t j = 0; j < take; ++j) {
            uint32_t pr = prev_path[p_start + j];
            uint32_t* dst = hist_mut + (keep + j) * 384u;
            for (uint32_t ui = 0; ui < n_up; ++ui) {
                uint32_t ti = (vc == 0u) ? ui : ch_tile[ui];
                extract_row_bf16_to_f32(reinterpret_cast<const uint16_t*>(pqkv_l1 + ti * bf16_tb), pr, dst + ti * 32u);
            }
        }
        if (vc == 0u) {
            noc_async_write_page(h, hist_acc, hist_l1);
        }
    }

    // Fill H_prev (ONLY 3 rows per tile -> <= 12 row copies total!) into cb_masks[8..11] and push all 12!
    const uint32_t* hist_u32   = reinterpret_cast<const uint32_t*>(hist_l1);
    const uint32_t* convw_u32  = reinterpret_cast<const uint32_t*>(convw_l1);
    const uint32_t* params_u32 = reinterpret_cast<const uint32_t*>(params_l1);
    for (uint32_t t = 0; t < n_tiles; ++t) {
        uint32_t ti = ch_tile[t];
        uint32_t* h_tile = reinterpret_cast<uint32_t*>(hprev_ptr + t * f32_tb);
        for (uint32_t hr = 0; hr < 3u; ++hr) {
            write_row_f32(h_tile, hr, hist_u32 + hr * 384u + ti * 32u);
        }
    }
    cb_push_back(cb_masks, 12);

    // Push scalars for vc==2 (only N_NODES scalar values!)
    if (vc == 2u) {
        uint32_t fc = h >> 4, lc = h & 15u;
        const uint16_t* b_tile = reinterpret_cast<const uint16_t*>(ba_l1);
        const uint16_t* a_tile = reinterpret_cast<const uint16_t*>(ba_l1 + bf16_tb);
        for (uint32_t u = 0; u < N_NODES; ++u) {
            uint32_t rb = tile_row_base(u);
            uint32_t ba_off = rb + (fc << 8) + lc;
            reinterpret_cast<uint32_t*>(sc_ptr + 0u * f32_tb)[rb] = uint32_t(a_tile[ba_off]) << 16;
            reinterpret_cast<uint32_t*>(sc_ptr + 1u * f32_tb)[rb] = params_u32[1];
            reinterpret_cast<uint32_t*>(sc_ptr + 2u * f32_tb)[rb] = params_u32[0];
            reinterpret_cast<uint32_t*>(sc_ptr + 3u * f32_tb)[rb] = uint32_t(b_tile[ba_off]) << 16;
        }
        cb_push_back(cb_scalars, 4);
    }

    // Push conv1d weights (ALWAYS 4-tile aligned on 8-page cb_in_w -> zero wrap bug!)
    for (uint32_t tap = 0; tap < 4u; ++tap) {
        cb_reserve_back(cb_in_w, 4);
        uint32_t wp = get_write_ptr(cb_in_w);
        for (uint32_t t = 0; t < n_tiles; ++t) {
            write_row_f32(reinterpret_cast<uint32_t*>(wp + t * f32_tb), 0u, convw_u32 + tap * 384u + ch_tile[t] * 32u);
        }
        cb_push_back(cb_in_w, 4);
    }

    // Populate cb_commit (0=ZERO, 1=SUF_MASK, 2=COMMIT_LD, 3=COMMIT_DEL, 4..7=COMMIT_KT) -> push for Phase 2A!
    if (prev_L > 0u) {
        const uint32_t* pld_u32 = reinterpret_cast<const uint32_t*>(pld_l1);
        const uint32_t* pd_tile = reinterpret_cast<const uint32_t*>(pd_l1);
        uint32_t* suf_m  = reinterpret_cast<uint32_t*>(cm_ptr + 1u * f32_tb);
        uint32_t* cm_ld  = reinterpret_cast<uint32_t*>(cm_ptr + 2u * f32_tb);
        uint32_t* cm_del = reinterpret_cast<uint32_t*>(cm_ptr + 3u * f32_tb);
        for (uint32_t j = 0; j < prev_L; ++j) {
            uint32_t pr = prev_path[j];
            uint32_t row_j = j + 1u;
            suf_m[tile_elem_idx(0u, row_j)] = 0x3f800000u;
            for (uint32_t m = j + 1u; m < prev_L; ++m) {
                suf_m[tile_elem_idx(row_j, m + 1u)] = 0x3f800000u;
            }
            cm_ld[tile_row_base(row_j)] = pld_u32[pr];
            uint32_t srb = tile_row_base(pr);
            uint32_t drb = tile_row_base(row_j);
            for (uint32_t i = 0; i < 16u; ++i) cm_del[drb + i]        = pd_tile[srb + i];
            for (uint32_t i = 0; i < 16u; ++i) cm_del[drb + 256u + i] = pd_tile[srb + 256u + i];
            for (uint32_t t = 0; t < 4u; ++t) {
                const uint32_t* pk_t = reinterpret_cast<const uint32_t*>(pk_l1 + t * f32_tb);
                uint32_t* kt_dst     = reinterpret_cast<uint32_t*>(cm_ptr + (4u + t) * f32_tb);
                for (uint32_t i = 0; i < 16u; ++i) kt_dst[tile_elem_idx(i,       row_j)] = pk_t[srb + i];
                for (uint32_t i = 0; i < 16u; ++i) kt_dst[tile_elem_idx(16u + i, row_j)] = pk_t[srb + 256u + i];
            }
        }
    }
    cb_push_back(cb_commit, 8);

    write_row_f32(reinterpret_cast<uint32_t*>(nw_ptr), 0u, params_u32 + 2u + vc * 32u);
    cb_push_back(cb_norm_w, 1);
    noc_async_write_barrier();
}
"""

_PUP_GDN_TREE_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/negative.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/log1p.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"

__attribute__((noinline)) static void wy_pack1(uint32_t cb_out) {
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, 1);
}

void kernel_main() {
    const uint32_t vc = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_in_x     = tt::CBIndex::c_0;
    constexpr uint32_t cb_in_w     = tt::CBIndex::c_1;
    constexpr uint32_t cb_z        = tt::CBIndex::c_2;
    constexpr uint32_t cb_norm_w   = tt::CBIndex::c_3;
    constexpr uint32_t cb_scalars  = tt::CBIndex::c_4;
    constexpr uint32_t cb_S_in     = tt::CBIndex::c_5;
    constexpr uint32_t cb_sc1      = tt::CBIndex::c_6;
    constexpr uint32_t cb_commit   = tt::CBIndex::c_7;
    constexpr uint32_t cb_masks    = tt::CBIndex::c_8;
    constexpr uint32_t cb_q        = tt::CBIndex::c_9;
    constexpr uint32_t cb_k_T      = tt::CBIndex::c_10;
    constexpr uint32_t cb_v        = tt::CBIndex::c_11;
    constexpr uint32_t cb_ld       = tt::CBIndex::c_12;
    constexpr uint32_t cb_beta     = tt::CBIndex::c_13;
    constexpr uint32_t cb_A_mat    = tt::CBIndex::c_14;
    constexpr uint32_t cb_del_out  = tt::CBIndex::c_15;
    constexpr uint32_t cb_out_f32  = tt::CBIndex::c_16;
    constexpr uint32_t cb_tmp      = tt::CBIndex::c_17;
    constexpr uint32_t cb_tmp2     = tt::CBIndex::c_18;
    constexpr uint32_t cb_stmp     = tt::CBIndex::c_19;
    constexpr uint32_t cb_S_out    = tt::CBIndex::c_20;
    constexpr uint32_t cb_out_bf16 = tt::CBIndex::c_21;
    constexpr uint32_t cb_red1     = tt::CBIndex::c_23;
    constexpr uint32_t cb_q_norm   = tt::CBIndex::c_24;
    constexpr uint32_t cb_k_norm   = tt::CBIndex::c_25;
    constexpr uint32_t cb_psum     = tt::CBIndex::c_26;
    constexpr uint32_t cb_gsum     = tt::CBIndex::c_27;
    constexpr uint32_t cb_vsend    = tt::CBIndex::c_29;
    constexpr uint32_t cb_B_mat    = tt::CBIndex::c_30;
    constexpr uint32_t cb_R0       = tt::CBIndex::c_31;

    constexpr uint32_t INV_SQRT_128_BITS = 0x3db504f3u;
    constexpr uint32_t INV_128_BITS      = 0x3c000000u;
    constexpr uint32_t EPS_1E6_BITS      = 0x358637bdu;

    compute_kernel_hw_startup(cb_in_x, cb_in_w, cb_B_mat);
    cb_wait_front(cb_sc1, 1);

    // ===== PHASE 1: Unified Hardware-FPU Tree Conv1d (ALWAYS 4-tile CB alignment!) =====
    const uint32_t n_tiles = (vc == 2u) ? 1u : ((vc == 3u) ? 3u : 4u);
    cb_wait_front(cb_in_x, 4);
    reconfig_data_format_srca(cb_in_x);
    copy_init(cb_in_x);
    cb_reserve_back(cb_B_mat, 4);
    tile_regs_acquire();
    for (uint32_t t = 0; t < n_tiles; ++t) copy_tile(cb_in_x, t, t);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < n_tiles; ++t) pack_tile<true>(t, cb_B_mat, t);
    tile_regs_release();
    cb_pop_front(cb_in_x, 4);
    cb_push_back(cb_B_mat, 4);
    reconfig_data_format(cb_masks, cb_B_mat);

    cb_wait_front(cb_B_mat, 4);
    cb_wait_front(cb_masks, 12);
    cb_reserve_back(cb_tmp, 4);
    PACK((llk_pack_reconfig_l1_acc(0)));
    for (uint32_t tap = 0; tap < 4u; ++tap) {
        cb_wait_front(cb_in_w, 4);
        uint32_t src_cb = cb_B_mat;
        if (tap < 3u) {
            matmul_init(cb_masks, cb_B_mat);
            cb_reserve_back(cb_tmp2, 4);
            tile_regs_acquire();
            for (uint32_t t = 0; t < n_tiles; ++t) {
                matmul_tiles(cb_masks, cb_B_mat, 2u + tap, t,      t);
                matmul_tiles(cb_masks, cb_masks, 5u + tap, 8u + t, t);
            }
            tile_regs_commit();
            tile_regs_wait();
            PACK((llk_pack_reconfig_l1_acc(0)));
            for (uint32_t t = 0; t < n_tiles; ++t) pack_tile<true>(t, cb_tmp2, t);
            tile_regs_release();
            cb_push_back(cb_tmp2, 4);
            cb_wait_front(cb_tmp2, 4);
            src_cb = cb_tmp2;
        }
        mul_bcast_rows_init(src_cb, cb_in_w);
        tile_regs_acquire();
        for (uint32_t t = 0; t < n_tiles; ++t) mul_tiles_bcast_rows(src_cb, cb_in_w, t, t, t);
        tile_regs_commit();
        tile_regs_wait();
        if (tap > 0u) PACK((llk_pack_reconfig_l1_acc(1)));
        for (uint32_t t = 0; t < n_tiles; ++t) pack_tile<true>(t, cb_tmp, t);
        PACK((llk_pack_reconfig_l1_acc(0)));
        tile_regs_release();
        cb_pop_front(cb_in_w, 4);
        if (tap < 3u) cb_pop_front(cb_tmp2, 4);
    }
    PACK((llk_pack_reconfig_l1_acc(0)));
    cb_pop_front(cb_B_mat, 4);
    cb_push_back(cb_tmp, 4);
    cb_wait_front(cb_tmp, 4);

    if (vc == 0u || vc == 1u) {
        cb_reserve_back(cb_q, 4);
        copy_init(cb_tmp);
        for (uint32_t t = 0; t < 4u; ++t) {
            tile_regs_acquire();
            copy_tile(cb_tmp, t, 0);
            copy_dest_values_init();
            copy_dest_values<DataFormat::Float32>(0, 1);
            sigmoid_tile_init<false>();
            sigmoid_tile<VectorMode::RC, false>(1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_q);
            tile_regs_release();
        }
        cb_push_back(cb_q, 4);
        cb_pop_front(cb_tmp, 4);
        cb_wait_front(cb_q, 4);

        cb_reserve_back(cb_red1, 1);
        tile_regs_acquire();
        copy_init(cb_q);
        for (uint32_t t = 0; t < 4u; ++t) copy_tile(cb_q, t, t);
        mul_binary_tile_init();
        for (uint32_t t = 0; t < 4u; ++t) mul_binary_tile(t, t, t);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(2, 3, 2);
        add_binary_tile(0, 2, 0);
        wy_pack1(cb_red1);
        cb_wait_front(cb_red1, 1);

        cb_reserve_back(cb_stmp, 1);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red1, cb_sc1, cb_stmp);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red1, cb_sc1, 0, 0, 0);
        reduce_uninit();
        binop_with_scalar_tile_init();
        add_unary_tile(0, EPS_1E6_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        if (vc == 0u) {
            binop_with_scalar_tile_init();
            mul_unary_tile(0, INV_SQRT_128_BITS);
        }
        wy_pack1(cb_stmp);
        cb_pop_front(cb_red1, 1);
        cb_wait_front(cb_stmp, 1);

        uint32_t cb_dst = (vc == 0u) ? cb_q_norm : cb_k_norm;
        cb_reserve_back(cb_dst, 4);
        mul_bcast_cols_init(cb_q, cb_stmp);
        tile_regs_acquire();
        for (uint32_t t = 0; t < 4u; ++t) mul_tiles_bcast_cols(cb_q, cb_stmp, t, 0, t);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < 4u; ++t) pack_tile(t, cb_dst);
        tile_regs_release();
        cb_push_back(cb_dst, 4);
        cb_pop_front(cb_stmp, 1);
        cb_pop_front(cb_q, 4);

        if (vc == 1u) {
            cb_wait_front(cb_k_norm, 4);
            cb_reserve_back(cb_k_T, 4);
            transpose_init(cb_k_norm);
            tile_regs_acquire();
            for (uint32_t t = 0; t < 4u; ++t) transpose_tile(cb_k_norm, t, t);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < 4u; ++t) pack_tile(t, cb_k_T);
            tile_regs_release();
            cb_push_back(cb_k_T, 4);
        }
    } else {
        if (vc == 2u) {
            cb_wait_front(cb_scalars, 4);
            copy_init(cb_scalars);
            cb_reserve_back(cb_ld, 1);
            cb_reserve_back(cb_beta, 1);
            tile_regs_acquire();
            for (uint32_t t = 0; t < 4u; ++t) copy_tile(cb_scalars, t, t);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            copy_dest_values_init();
            copy_dest_values<DataFormat::Float32>(0, 1);
            relu_tile_init();
            relu_tile(0);
            abs_tile_init();
            abs_tile(1);
            negative_tile_init();
            negative_tile(1);
            exp_tile_init();
            exp_tile(1, VectorMode::RC);
            log1p_tile_init();
            log1p_tile(1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 0);
            negative_tile_init();
            negative_tile(0);
            sigmoid_tile_init<false>();
            sigmoid_tile<VectorMode::RC, false>(3);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_ld);
            pack_tile(3, cb_beta);
            tile_regs_release();
            cb_push_back(cb_ld, 1);
            cb_push_back(cb_beta, 1);
            cb_pop_front(cb_scalars, 4);
        }
        copy_init(cb_tmp);
        for (uint32_t j = 0; j < n_tiles; ++j) {
            uint32_t dst_cb = (j == 0u) ? cb_v : cb_vsend;
            if (j == 0u) cb_reserve_back(cb_v, 1);
            if (j == 1u) cb_reserve_back(cb_vsend, 2);
            tile_regs_acquire();
            copy_tile(cb_tmp, j, 0);
            copy_dest_values_init();
            copy_dest_values<DataFormat::Float32>(0, 1);
            sigmoid_tile_init<false>();
            sigmoid_tile<VectorMode::RC, false>(1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, dst_cb);
            tile_regs_release();
            if (j == 0u) cb_push_back(cb_v, 1);
            if (j == 2u) cb_push_back(cb_vsend, 2);
        }
        cb_pop_front(cb_tmp, 4);
    }

    // ===== PHASE 2A: Branchless 1-shot commit of previous accepted path (prev_L <= 4) into S_cur -> cb_tmp(4) & cb_S_out(4) =====
    cb_wait_front(cb_commit, 8);
    cb_wait_front(cb_S_in, 4);

    // exp_suf = exp(SUF_MASK @ COMMIT_LD) -> cb_stmp ((0,0)=g_win, (j,0)=scale_j)
    matmul_init(cb_commit, cb_commit);
    cb_reserve_back(cb_stmp, 1);
    tile_regs_acquire();
    matmul_tiles(cb_commit, cb_commit, 1, 2, 0);
    exp_tile_init();
    exp_tile(0, VectorMode::RC);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_stmp);
    tile_regs_release();
    cb_push_back(cb_stmp, 1);
    cb_wait_front(cb_stmp, 1);

    // Delta_scaled = COMMIT_DEL * exp_suf (bcast_cols) -> cb_tmp2
    mul_bcast_cols_init(cb_commit, cb_stmp);
    cb_reserve_back(cb_tmp2, 1);
    tile_regs_acquire();
    mul_tiles_bcast_cols(cb_commit, cb_stmp, 3, 0, 0);
    wy_pack1(cb_tmp2);
    cb_wait_front(cb_tmp2, 1);

    // S_cur = g_win * S_in + COMMIT_KT @ Delta_scaled -> cb_tmp(4) AND cb_S_out(4)
    cb_reserve_back(cb_tmp, 4);
    cb_reserve_back(cb_S_out, 4);
    mul_bcast_scalar_init(cb_S_in, cb_stmp);
    PACK((llk_pack_reconfig_l1_acc(0)));
    tile_regs_acquire();
    for (uint32_t r = 0; r < 4u; ++r) mul_tiles_bcast_scalar(cb_S_in, cb_stmp, r, 0, r);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t r = 0; r < 4u; ++r) pack_tile<true>(r, cb_tmp, r);
    for (uint32_t r = 0; r < 4u; ++r) pack_tile<true>(r, cb_S_out, r);
    tile_regs_release();

    matmul_init(cb_commit, cb_tmp2);
    tile_regs_acquire();
    for (uint32_t r = 0; r < 4u; ++r) matmul_tiles(cb_commit, cb_tmp2, 4u + r, 0, r);
    tile_regs_commit();
    tile_regs_wait();
    PACK((llk_pack_reconfig_l1_acc(1)));
    for (uint32_t r = 0; r < 4u; ++r) pack_tile<true>(r, cb_tmp, r);
    for (uint32_t r = 0; r < 4u; ++r) pack_tile<true>(r, cb_S_out, r);
    PACK((llk_pack_reconfig_l1_acc(0)));
    tile_regs_release();
    cb_push_back(cb_tmp, 4);
    cb_push_back(cb_S_out, 4);
    cb_pop_front(cb_tmp2, 1);
    cb_pop_front(cb_stmp, 1);
    cb_pop_front(cb_S_in, 4);

    // ===== PHASE 2B: Wait for Phase 1 4-core NOC exchange -> Loop-Free 12-Op Exact WY Tree GDN =====
    cb_wait_front(cb_q_norm, 4);
    cb_wait_front(cb_k_norm, 4);
    cb_wait_front(cb_k_T, 4);
    cb_wait_front(cb_ld, 1);
    cb_wait_front(cb_beta, 1);
    cb_wait_front(cb_v, 1);
    cb_wait_front(cb_tmp, 4);

    // 1. cum_ld = ANC_INCL @ cb_ld -> cb_stmp; g_vec = exp(cum_ld) -> cb_red1
    matmul_init(cb_masks, cb_ld);
    cb_reserve_back(cb_stmp, 1);
    cb_reserve_back(cb_red1, 1);
    tile_regs_acquire();
    matmul_tiles(cb_masks, cb_ld, 0, 0, 0);
    copy_dest_values_init();
    copy_dest_values<DataFormat::Float32>(0, 1);
    exp_tile_init();
    exp_tile(1, VectorMode::RC);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_stmp);
    pack_tile(1, cb_red1);
    tile_regs_release();
    cb_push_back(cb_stmp, 1);
    cb_push_back(cb_red1, 1);
    cb_wait_front(cb_stmp, 1);
    cb_wait_front(cb_red1, 1);

    // 2. cum_ld_T = transpose(cum_ld) -> cb_tmp2; tmp_u = 1 * bcast_cols(cum_ld) -> cb_R0
    transpose_init(cb_stmp);
    cb_reserve_back(cb_tmp2, 1);
    tile_regs_acquire();
    transpose_tile(cb_stmp, 0, 0);
    wy_pack1(cb_tmp2);

    mul_bcast_cols_init(cb_sc1, cb_stmp);
    cb_reserve_back(cb_R0, 1);
    tile_regs_acquire();
    mul_tiles_bcast_cols(cb_sc1, cb_stmp, 0, 0, 0);
    wy_pack1(cb_R0);
    cb_pop_front(cb_stmp, 1);
    cb_pop_front(cb_commit, 8);
    cb_wait_front(cb_tmp2, 1);
    cb_wait_front(cb_R0, 1);

    // 3. tmp_j = 1 * bcast_rows(cum_ld_T) -> cb_stmp; diff = tmp_u - tmp_j (SFPU) -> cb_tmp2; exp(diff*ANC_INCL) -> cb_stmp
    mul_bcast_rows_init(cb_sc1, cb_tmp2);
    cb_reserve_back(cb_stmp, 1);
    tile_regs_acquire();
    mul_tiles_bcast_rows(cb_sc1, cb_tmp2, 0, 0, 0);
    wy_pack1(cb_stmp);
    cb_pop_front(cb_tmp2, 1);
    cb_wait_front(cb_stmp, 1);

    copy_init(cb_R0);
    cb_reserve_back(cb_tmp2, 1);
    tile_regs_acquire();
    copy_tile(cb_R0, 0, 0);
    copy_tile(cb_stmp, 0, 1);
    sub_binary_tile_init();
    sub_binary_tile(0, 1, 0);
    wy_pack1(cb_tmp2);
    cb_pop_front(cb_R0, 1);
    cb_pop_front(cb_stmp, 1);
    cb_wait_front(cb_tmp2, 1);

    mul_init(cb_tmp2, cb_masks);
    cb_reserve_back(cb_stmp, 1);
    tile_regs_acquire();
    mul_tiles(cb_tmp2, cb_masks, 0, 0, 0);
    exp_tile_init();
    exp_tile(0, VectorMode::RC);
    wy_pack1(cb_stmp);
    cb_pop_front(cb_tmp2, 1);
    cb_wait_front(cb_stmp, 1);

    // G_incl = cb_stmp * ANC_INCL -> cb_B_mat; G_str = cb_stmp * ANC_STR -> cb_A_mat
    mul_init(cb_stmp, cb_masks);
    cb_reserve_back(cb_B_mat, 1);
    cb_reserve_back(cb_A_mat, 1);
    tile_regs_acquire();
    mul_tiles(cb_stmp, cb_masks, 0, 0, 0);
    mul_tiles(cb_stmp, cb_masks, 0, 1, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_B_mat);
    pack_tile(1, cb_A_mat);
    tile_regs_release();
    cb_pop_front(cb_stmp, 1);
    cb_pop_front(cb_masks, 12);
    cb_push_back(cb_B_mat, 1);
    cb_push_back(cb_A_mat, 1);
    cb_wait_front(cb_B_mat, 1);
    cb_wait_front(cb_A_mat, 1);

    // 4. QK = Q @ K^T, KK = K @ K^T -> multiply with G_incl / G_str!
    matmul_init(cb_q_norm, cb_k_T);
    cb_reserve_back(cb_stmp, 1);
    cb_reserve_back(cb_tmp2, 1);
    tile_regs_acquire();
    for (uint32_t r = 0; r < 4u; ++r) {
        matmul_tiles(cb_q_norm, cb_k_T, r, r, 0);
        matmul_tiles(cb_k_norm, cb_k_T, r, r, 1);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_stmp);
    pack_tile(1, cb_tmp2);
    tile_regs_release();
    cb_push_back(cb_stmp, 1);
    cb_push_back(cb_tmp2, 1);
    cb_wait_front(cb_stmp, 1);
    cb_wait_front(cb_tmp2, 1);

    // B = QK * G_incl -> cb_B_mat; A_raw = KK * G_str -> cb_stmp
    mul_init(cb_stmp, cb_B_mat);
    cb_reserve_back(cb_B_mat, 1);
    tile_regs_acquire();
    mul_tiles(cb_stmp, cb_B_mat, 0, 0, 0);
    wy_pack1(cb_B_mat);
    cb_pop_front(cb_stmp, 1);
    cb_pop_front(cb_B_mat, 1);

    cb_reserve_back(cb_stmp, 1);
    tile_regs_acquire();
    mul_tiles(cb_tmp2, cb_A_mat, 0, 0, 0);
    wy_pack1(cb_stmp);
    cb_pop_front(cb_tmp2, 1);
    cb_pop_front(cb_A_mat, 1);
    cb_wait_front(cb_stmp, 1);

    mul_bcast_cols_init(cb_stmp, cb_beta);
    cb_reserve_back(cb_A_mat, 1);
    tile_regs_acquire();
    mul_tiles_bcast_cols(cb_stmp, cb_beta, 0, 0, 0);
    wy_pack1(cb_A_mat);
    cb_pop_front(cb_stmp, 1);

    // 5. QS0 = Q @ S_cur -> cb_out_f32 (temp), KS0 = K @ S_cur -> cb_tmp2
    matmul_init(cb_q_norm, cb_tmp);
    cb_reserve_back(cb_out_f32, 1);
    cb_reserve_back(cb_tmp2, 1);
    tile_regs_acquire();
    for (uint32_t r = 0; r < 4u; ++r) {
        matmul_tiles(cb_q_norm, cb_tmp, r, r, 0);
        matmul_tiles(cb_k_norm, cb_tmp, r, r, 1);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out_f32);
    pack_tile(1, cb_tmp2);
    tile_regs_release();
    cb_pop_front(cb_tmp, 4);
    cb_push_back(cb_out_f32, 1);
    cb_push_back(cb_tmp2, 1);
    cb_wait_front(cb_out_f32, 1);
    cb_wait_front(cb_tmp2, 1);

    // g_QS0 = QS0 * g_vec -> cb_q[0]; R0 = (V - KS0 * g_vec) * beta -> cb_R0 & cb_tmp2
    cb_reserve_back(cb_q, 1);
    cb_reserve_back(cb_stmp, 1);
    tile_regs_acquire();
    mul_bcast_cols_init(cb_out_f32, cb_red1);
    mul_tiles_bcast_cols(cb_out_f32, cb_red1, 0, 0, 0);
    mul_tiles_bcast_cols(cb_tmp2, cb_red1, 0, 0, 1);
    copy_init(cb_v);
    copy_tile(cb_v, 0, 2);
    sub_binary_tile_init();
    sub_binary_tile(2, 1, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_q);
    pack_tile(1, cb_stmp);
    tile_regs_release();
    cb_pop_front(cb_out_f32, 1);
    cb_pop_front(cb_tmp2, 1);
    cb_pop_front(cb_red1, 1);
    cb_push_back(cb_q, 1);
    cb_push_back(cb_stmp, 1);
    cb_wait_front(cb_stmp, 1);

    mul_bcast_cols_init(cb_stmp, cb_beta);
    cb_reserve_back(cb_R0, 1);
    cb_reserve_back(cb_tmp2, 1);
    tile_regs_acquire();
    mul_tiles_bcast_cols(cb_stmp, cb_beta, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_R0);
    pack_tile(0, cb_tmp2);
    tile_regs_release();
    cb_pop_front(cb_stmp, 1);
    cb_push_back(cb_R0, 1);
    cb_push_back(cb_tmp2, 1);

    // 6. Exact 3-iteration Depth-3 Nilpotent Solve: Delta = R0 - A @ Delta (SFPU sub -> no sub_init LLK!)
    cb_wait_front(cb_A_mat, 1);
    cb_wait_front(cb_R0, 1);
    for (uint32_t it = 0; it < 3u; ++it) {
        cb_wait_front(cb_tmp2, 1);
        matmul_init(cb_A_mat, cb_tmp2);
        cb_reserve_back(cb_stmp, 1);
        tile_regs_acquire();
        matmul_tiles(cb_A_mat, cb_tmp2, 0, 0, 0);
        wy_pack1(cb_stmp);
        cb_pop_front(cb_tmp2, 1);
        cb_wait_front(cb_stmp, 1);

        copy_init(cb_R0);
        cb_reserve_back(cb_tmp2, 1);
        if (it == 2u) cb_reserve_back(cb_del_out, 1);
        tile_regs_acquire();
        copy_tile(cb_R0, 0, 0);
        copy_tile(cb_stmp, 0, 1);
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_tmp2);
        if (it == 2u) pack_tile(0, cb_del_out);
        tile_regs_release();
        cb_pop_front(cb_stmp, 1);
        cb_push_back(cb_tmp2, 1);
        if (it == 2u) cb_push_back(cb_del_out, 1);
    }
    cb_pop_front(cb_A_mat, 1);
    cb_pop_front(cb_R0, 1);

    // 7. O = g_QS0 (cb_q[0]) + B @ Delta (cb_tmp2) -> cb_out_f32; O^2 -> cb_red1 -> REDUCE_ROW -> cb_psum!
    cb_wait_front(cb_B_mat, 1);
    cb_wait_front(cb_tmp2, 1);
    cb_wait_front(cb_q, 1);
    matmul_init(cb_B_mat, cb_tmp2);
    cb_reserve_back(cb_stmp, 1);
    tile_regs_acquire();
    matmul_tiles(cb_B_mat, cb_tmp2, 0, 0, 0);
    wy_pack1(cb_stmp);
    cb_pop_front(cb_B_mat, 1);
    cb_pop_front(cb_tmp2, 1);
    cb_wait_front(cb_stmp, 1);

    copy_init(cb_q);
    cb_reserve_back(cb_out_f32, 1);
    cb_reserve_back(cb_red1, 1);
    tile_regs_acquire();
    copy_tile(cb_q, 0, 0);
    copy_tile(cb_stmp, 0, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    copy_dest_values_init();
    copy_dest_values<DataFormat::Float32>(0, 1);
    mul_binary_tile_init();
    mul_binary_tile(1, 1, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out_f32);
    pack_tile(1, cb_red1);
    tile_regs_release();
    cb_pop_front(cb_q, 1);
    cb_pop_front(cb_stmp, 1);
    cb_push_back(cb_out_f32, 1);
    cb_push_back(cb_red1, 1);
    cb_wait_front(cb_out_f32, 1);
    cb_wait_front(cb_red1, 1);

    // ===== PHASE 3: Vectorized 32-row 4-core RMSNorm + norm_w * SiLU(z) -> cb_out_bf16 =====
    cb_reserve_back(cb_psum, 1);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red1, cb_sc1, cb_psum);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red1, cb_sc1, 0, 0, 0);
    reduce_uninit();
    wy_pack1(cb_psum);
    cb_pop_front(cb_red1, 1);

    cb_wait_front(cb_gsum, 1);
    cb_reserve_back(cb_stmp, 1);
    copy_init(cb_gsum);
    tile_regs_acquire();
    copy_tile(cb_gsum, 0, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, INV_128_BITS);
    add_unary_tile(0, EPS_1E6_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    wy_pack1(cb_stmp);
    cb_pop_front(cb_gsum, 1);
    cb_wait_front(cb_stmp, 1);

    cb_wait_front(cb_norm_w, 1);
    cb_wait_front(cb_z, 1);
    mul_bcast_cols_init(cb_out_f32, cb_stmp);
    cb_reserve_back(cb_tmp, 1);
    tile_regs_acquire();
    mul_tiles_bcast_cols(cb_out_f32, cb_stmp, 0, 0, 0);
    wy_pack1(cb_tmp);
    cb_pop_front(cb_stmp, 1);
    cb_wait_front(cb_tmp, 1);

    // Unpack BF16 cb_z -> FP32 cb_stmp BEFORE tile_regs_acquire (never reconfig_data_format inside acquire!)
    reconfig_data_format_srca(cb_z);
    copy_init(cb_z);
    cb_reserve_back(cb_stmp, 1);
    tile_regs_acquire();
    copy_tile(cb_z, 0, 0);
    wy_pack1(cb_stmp);
    cb_wait_front(cb_stmp, 1);
    reconfig_data_format_srca(cb_tmp);

    cb_reserve_back(cb_out_bf16, 1);
    pack_reconfig_data_format(cb_out_bf16);
    tile_regs_acquire();
    mul_bcast_rows_init(cb_tmp, cb_norm_w);
    mul_tiles_bcast_rows(cb_tmp, cb_norm_w, 0, 0, 0);
    copy_init(cb_stmp);
    copy_tile(cb_stmp, 0, 1);
    copy_dest_values_init();
    copy_dest_values<DataFormat::Float32>(1, 2);
    sigmoid_tile_init<false>();
    sigmoid_tile<VectorMode::RC, false>(2);
    mul_binary_tile_init();
    mul_binary_tile(1, 2, 1);
    mul_binary_tile(0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out_bf16);
    tile_regs_release();
    cb_push_back(cb_out_bf16, 1);

    cb_pop_front(cb_tmp, 1);
    cb_pop_front(cb_stmp, 1);
    cb_pop_front(cb_norm_w, 1);
    cb_pop_front(cb_z, 1);
    cb_pop_front(cb_out_f32, 1);
    cb_pop_front(cb_q_norm, 4);
    cb_pop_front(cb_k_norm, 4);
    cb_pop_front(cb_k_T, 4);
    cb_pop_front(cb_ld, 1);
    cb_pop_front(cb_beta, 1);
    cb_pop_front(cb_v, 1);
    cb_pop_front(cb_sc1, 1);
}
"""

_PUP_GDN_TREE_WRITER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE uint32_t tile_row_base_w(uint32_t r) {
    return (r < 16u) ? (r * 16u) : (512u + (r - 16u) * 16u);
}

void kernel_main() {
    constexpr uint32_t N_NODES = get_compile_time_arg_val(0);
    constexpr auto dram_args = TensorAccessorArgs<1>();
    constexpr auto out_args  = TensorAccessorArgs<dram_args.next_compile_time_args_offset()>();

    const uint32_t h  = get_arg_val<uint32_t>(0);
    const uint32_t vc = get_arg_val<uint32_t>(1);
    uint32_t px[4], py[4];
    for (uint32_t j = 0; j < 4u; ++j) {
        px[j] = get_arg_val<uint32_t>(2u + j * 2u);
        py[j] = get_arg_val<uint32_t>(3u + j * 2u);
    }
    const uint32_t S_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t sem0_id  = get_common_arg_val<uint32_t>(2);
    const uint32_t sem1_id  = get_common_arg_val<uint32_t>(3);
    const uint32_t sem2_id  = get_common_arg_val<uint32_t>(4);
    const uint32_t pk_addr  = get_common_arg_val<uint32_t>(5);
    const uint32_t pd_addr  = get_common_arg_val<uint32_t>(6);
    const uint32_t pld_addr = get_common_arg_val<uint32_t>(7);

    constexpr uint32_t cb_k_T      = tt::CBIndex::c_10;
    constexpr uint32_t cb_v        = tt::CBIndex::c_11;
    constexpr uint32_t cb_ld       = tt::CBIndex::c_12;
    constexpr uint32_t cb_beta     = tt::CBIndex::c_13;
    constexpr uint32_t cb_del_out  = tt::CBIndex::c_15;
    constexpr uint32_t cb_S_out    = tt::CBIndex::c_20;
    constexpr uint32_t cb_out_bf16 = tt::CBIndex::c_21;
    constexpr uint32_t cb_q_norm   = tt::CBIndex::c_24;
    constexpr uint32_t cb_k_norm   = tt::CBIndex::c_25;
    constexpr uint32_t cb_psum     = tt::CBIndex::c_26;
    constexpr uint32_t cb_gsum     = tt::CBIndex::c_27;
    constexpr uint32_t cb_wscr     = tt::CBIndex::c_28;
    constexpr uint32_t cb_vsend    = tt::CBIndex::c_29;
    constexpr uint32_t f32_tb      = 4096;
    constexpr uint32_t bf16_tb     = 2048;
    constexpr uint32_t pld_pb      = 32 * 4;

    const auto S_acc   = TensorAccessor(dram_args, S_addr,   f32_tb);
    const auto out_acc = TensorAccessor(out_args,  out_addr, bf16_tb);
    const auto pk_acc  = TensorAccessor(dram_args, pk_addr,  f32_tb);
    const auto pd_acc  = TensorAccessor(dram_args, pd_addr,  f32_tb);
    const auto pld_acc = TensorAccessor(dram_args, pld_addr, pld_pb);

    uint32_t sem0_addr = get_semaphore(sem0_id);
    uint32_t sem1_addr = get_semaphore(sem1_id);
    uint32_t sem2_addr = get_semaphore(sem2_id);
    volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem0_addr);
    volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem1_addr);
    volatile tt_l1_ptr uint32_t* sem2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem2_addr);

    uint32_t wscr_addr = get_write_ptr(cb_wscr);
    uint32_t z_page    = wscr_addr + f32_tb;
    uint32_t* zp       = reinterpret_cast<uint32_t*>(z_page);
    for (uint32_t i = 0; i < 1024u; i += 4u) {
        zp[i] = 0u; zp[i+1] = 0u; zp[i+2] = 0u; zp[i+3] = 0u;
    }
    cb_reserve_back(cb_gsum, 1);
    uint32_t gs_base = get_write_ptr(cb_gsum);
    noc_async_read(get_noc_addr(my_x[0], my_y[0], z_page), gs_base, f32_tb);
    noc_async_read_barrier();

    // ===== PHASE 1 L1 NOC Exchange + Save prev_wy_k (vc==1) & prev_wy_ld (vc==2) =====
    if (vc == 0u) {
        cb_wait_front(cb_q_norm, 4);
        uint32_t qp = get_read_ptr(cb_q_norm);
        for (uint32_t j = 1u; j < 4u; ++j) noc_async_write(qp, get_noc_addr(px[j], py[j], qp), 4u * f32_tb);
        noc_async_write_barrier();
        for (uint32_t j = 1u; j < 4u; ++j) noc_semaphore_inc(get_noc_addr(px[j], py[j], sem0_addr), 1u);
        noc_semaphore_wait(sem0, 3u);
        noc_semaphore_set(sem0, 0u);
        cb_reserve_back(cb_k_norm, 4); cb_push_back(cb_k_norm, 4);
        cb_reserve_back(cb_k_T, 4);    cb_push_back(cb_k_T, 4);
        cb_reserve_back(cb_ld, 1);     cb_push_back(cb_ld, 1);
        cb_reserve_back(cb_beta, 1);   cb_push_back(cb_beta, 1);
        cb_reserve_back(cb_v, 1);      cb_push_back(cb_v, 1);
    } else if (vc == 1u) {
        cb_wait_front(cb_k_norm, 4);
        cb_wait_front(cb_k_T, 4);
        uint32_t kp  = get_read_ptr(cb_k_norm);
        uint32_t ktp = get_read_ptr(cb_k_T);
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (j == 1u) continue;
            noc_async_write(kp,  get_noc_addr(px[j], py[j], kp),  4u * f32_tb);
            noc_async_write(ktp, get_noc_addr(px[j], py[j], ktp), 4u * f32_tb);
        }
        noc_async_write_barrier();
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (j != 1u) noc_semaphore_inc(get_noc_addr(px[j], py[j], sem0_addr), 1u);
        }
        noc_semaphore_wait(sem0, 3u);
        noc_semaphore_set(sem0, 0u);
        // Safe after sem0: all 4 cores have finished Reader Burst 2 reads of prev_wy_k.
        for (uint32_t t = 0; t < 4u; ++t) noc_async_write_page(h * 4u + t, pk_acc, kp + t * f32_tb);
        cb_reserve_back(cb_q_norm, 4); cb_push_back(cb_q_norm, 4);
        cb_reserve_back(cb_ld, 1);     cb_push_back(cb_ld, 1);
        cb_reserve_back(cb_beta, 1);   cb_push_back(cb_beta, 1);
        cb_reserve_back(cb_v, 1);      cb_push_back(cb_v, 1);
    } else if (vc == 2u) {
        cb_wait_front(cb_ld, 1);
        cb_wait_front(cb_beta, 1);
        uint32_t ldp = get_read_ptr(cb_ld);
        uint32_t bp  = get_read_ptr(cb_beta);
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (j == 2u) continue;
            noc_async_write(ldp, get_noc_addr(px[j], py[j], ldp), f32_tb);
            noc_async_write(bp,  get_noc_addr(px[j], py[j], bp),  f32_tb);
        }
        noc_async_write_barrier();
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (j != 2u) noc_semaphore_inc(get_noc_addr(px[j], py[j], sem0_addr), 1u);
        }
        noc_semaphore_wait(sem0, 3u);
        noc_semaphore_set(sem0, 0u);
        // Safe after sem0: all 4 cores have finished Reader Burst 2 reads of prev_wy_ld.
        uint32_t ld_pack_off = wscr_addr + 768u;
        uint32_t* ld_pack = reinterpret_cast<uint32_t*>(ld_pack_off);
        const uint32_t* ld_tile = reinterpret_cast<const uint32_t*>(ldp);
        for (uint32_t u = 0; u < 32u; ++u) ld_pack[u] = ld_tile[tile_row_base_w(u)];
        noc_async_write_page(h, pld_acc, ld_pack_off);
        cb_reserve_back(cb_q_norm, 4); cb_push_back(cb_q_norm, 4);
        cb_reserve_back(cb_k_norm, 4); cb_push_back(cb_k_norm, 4);
        cb_reserve_back(cb_k_T, 4);    cb_push_back(cb_k_T, 4);
    } else {
        cb_wait_front(cb_vsend, 2);
        uint32_t vsp  = get_read_ptr(cb_vsend);
        uint32_t vdst = get_write_ptr(cb_v);
        noc_async_write(vsp,          get_noc_addr(px[0], py[0], vdst), f32_tb);
        noc_async_write(vsp + f32_tb, get_noc_addr(px[1], py[1], vdst), f32_tb);
        noc_async_write_barrier();
        for (uint32_t j = 0u; j < 3u; ++j) noc_semaphore_inc(get_noc_addr(px[j], py[j], sem0_addr), 1u);
        cb_pop_front(cb_vsend, 2);
        noc_semaphore_wait(sem0, 3u);
        noc_semaphore_set(sem0, 0u);
        cb_reserve_back(cb_q_norm, 4); cb_push_back(cb_q_norm, 4);
        cb_reserve_back(cb_k_norm, 4); cb_push_back(cb_k_norm, 4);
        cb_reserve_back(cb_k_T, 4);    cb_push_back(cb_k_T, 4);
        cb_reserve_back(cb_ld, 1);     cb_push_back(cb_ld, 1);
        cb_reserve_back(cb_beta, 1);   cb_push_back(cb_beta, 1);
    }

    // Stream S_cur (only 16 KiB!) to DRAM while Compute runs Phase 2B!
    cb_wait_front(cb_S_out, 4);
    uint32_t s_l1 = get_read_ptr(cb_S_out);
    for (uint32_t r = 0; r < 4u; ++r) noc_async_write_page(h * 16u + r * 4u + vc, S_acc, s_l1 + r * f32_tb);

    // Stream Delta (4 KiB!) to prev_wy_d DRAM while Compute finishes O & psum!
    cb_wait_front(cb_del_out, 1);
    noc_async_write_page(h * 4u + vc, pd_acc, get_read_ptr(cb_del_out));

    // ===== PHASE 3: 32-row 4-core RMSNorm NOC reduction + out_bf16 write =====
    cb_wait_front(cb_psum, 1);
    const uint32_t* ps_tile = reinterpret_cast<const uint32_t*>(get_read_ptr(cb_psum));
    uint32_t my_ps_off = wscr_addr + 512u;
    volatile tt_l1_ptr float* my_ps = reinterpret_cast<volatile tt_l1_ptr float*>(my_ps_off);
    for (uint32_t u = 0; u < N_NODES; ++u) my_ps[u] = *reinterpret_cast<const float*>(ps_tile + tile_row_base_w(u));
    cb_pop_front(cb_psum, 1);
    noc_async_write(my_ps_off, get_noc_addr(px[0], py[0], wscr_addr + vc * 128u), 128u);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(px[0], py[0], sem1_addr), 1u);

    uint32_t g_arr_off = wscr_addr + 640u;
    if (vc == 0u) {
        noc_semaphore_wait(sem1, 4u);
        noc_semaphore_set(sem1, 0u);
        volatile tt_l1_ptr float* s0 = reinterpret_cast<volatile tt_l1_ptr float*>(wscr_addr + 0u);
        volatile tt_l1_ptr float* s1 = reinterpret_cast<volatile tt_l1_ptr float*>(wscr_addr + 128u);
        volatile tt_l1_ptr float* s2 = reinterpret_cast<volatile tt_l1_ptr float*>(wscr_addr + 256u);
        volatile tt_l1_ptr float* s3 = reinterpret_cast<volatile tt_l1_ptr float*>(wscr_addr + 384u);
        volatile tt_l1_ptr float* gd = reinterpret_cast<volatile tt_l1_ptr float*>(g_arr_off);
        for (uint32_t u = 0; u < N_NODES; ++u) gd[u] = s0[u] + s1[u] + s2[u] + s3[u];
        for (uint32_t j = 1u; j < 4u; ++j) noc_async_write(g_arr_off, get_noc_addr(px[j], py[j], g_arr_off), 128u);
        noc_async_write_barrier();
        for (uint32_t j = 1u; j < 4u; ++j) noc_semaphore_inc(get_noc_addr(px[j], py[j], sem2_addr), 1u);
    } else {
        noc_semaphore_wait(sem2, 1u);
        noc_semaphore_set(sem2, 0u);
    }
    volatile tt_l1_ptr float* gd_in = reinterpret_cast<volatile tt_l1_ptr float*>(g_arr_off);
    float* gs_tile = reinterpret_cast<float*>(gs_base);
    for (uint32_t u = 0; u < N_NODES; ++u) gs_tile[tile_row_base_w(u)] = gd_in[u];
    cb_push_back(cb_gsum, 1);

    cb_wait_front(cb_out_bf16, 1);
    noc_async_write_page(4u * h + vc, out_acc, get_read_ptr(cb_out_bf16));
    noc_async_write_barrier();
    cb_pop_front(cb_S_out, 4);
    cb_pop_front(cb_del_out, 1);
    cb_pop_front(cb_out_bf16, 1);
}
"""

_PUP_SWIGLU_READER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_g = get_compile_time_arg_val(0);
    constexpr uint32_t cb_u = get_compile_time_arg_val(1);
    constexpr uint32_t half_t = get_compile_time_arg_val(2);
    constexpr auto in_args = TensorAccessorArgs<3>();

    const uint32_t c0 = get_arg_val<uint32_t>(0);
    const uint32_t c1 = get_arg_val<uint32_t>(1);
    if (c0 >= c1) return;

    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t tb = get_tile_size(cb_g);
    const auto in_acc = TensorAccessor(in_args, in_addr, tb);

    const uint32_t nt = c1 - c0;
    cb_reserve_back(cb_g, nt);
    cb_reserve_back(cb_u, nt);
    uint32_t lg = get_write_ptr(cb_g);
    uint32_t lu = get_write_ptr(cb_u);
    for (uint32_t c = c0; c < c1; ++c) {
        noc_async_read_tile(c, in_acc, lg);
        noc_async_read_tile(half_t + c, in_acc, lu);
        lg += tb;
        lu += tb;
    }
    noc_async_read_barrier();
    cb_push_back(cb_g, nt);
    cb_push_back(cb_u, nt);
}
"""

_PUP_SWIGLU_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t cb_g   = get_compile_time_arg_val(0);
    constexpr uint32_t cb_u   = get_compile_time_arg_val(1);
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(2);
    constexpr uint32_t cb_out = get_compile_time_arg_val(3);

    const uint32_t c0 = get_arg_val<uint32_t>(0);
    const uint32_t c1 = get_arg_val<uint32_t>(1);
    if (c0 >= c1) return;
    const uint32_t nt = c1 - c0;

    compute_kernel_hw_startup(cb_g, cb_u, cb_tmp);
    cb_wait_front(cb_g, nt);
    cb_reserve_back(cb_tmp, nt);
    reconfig_data_format_srca(cb_g);
    pack_reconfig_data_format(cb_tmp);
    copy_init(cb_g);
    silu_tile_init();
    for (uint32_t off = 0; off < nt; off += 4) {
        uint32_t n = (nt - off < 4) ? (nt - off) : 4;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            copy_tile(cb_g, off + i, i);
            silu_tile(i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) pack_tile(i, cb_tmp);
        tile_regs_release();
    }
    cb_pop_front(cb_g, nt);
    cb_push_back(cb_tmp, nt);

    cb_wait_front(cb_tmp, nt);
    cb_wait_front(cb_u, nt);
    cb_reserve_back(cb_out, nt);
    reconfig_data_format(cb_tmp, cb_u);
    pack_reconfig_data_format(cb_out);
    mul_init(cb_tmp, cb_u);
    for (uint32_t off = 0; off < nt; off += 4) {
        uint32_t n = (nt - off < 4) ? (nt - off) : 4;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) mul_tiles(cb_tmp, cb_u, off + i, off + i, i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) pack_tile(i, cb_out);
        tile_regs_release();
    }
    cb_pop_front(cb_tmp, nt);
    cb_pop_front(cb_u, nt);
    cb_push_back(cb_out, nt);
}
"""

_PUP_SWIGLU_WRITER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr auto out_args = TensorAccessorArgs<1>();

    const uint32_t c0 = get_arg_val<uint32_t>(0);
    const uint32_t c1 = get_arg_val<uint32_t>(1);
    if (c0 >= c1) return;

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t tb = get_tile_size(cb_out);
    const auto out_acc = TensorAccessor(out_args, out_addr, tb);

    const uint32_t nt = c1 - c0;
    cb_wait_front(cb_out, nt);
    uint32_t lo = get_read_ptr(cb_out);
    for (uint32_t c = c0; c < c1; ++c) {
        noc_async_write_tile(c, out_acc, lo);
        lo += tb;
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, nt);
}
"""

_PUP_PRE_CONV_READER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t W_all_t = get_compile_time_arg_val(0);
    constexpr auto all_args   = TensorAccessorArgs<1>();
    constexpr auto w_args     = TensorAccessorArgs<all_args.next_compile_time_args_offset()>();
    constexpr auto sh_args    = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto mask_args  = TensorAccessorArgs<sh_args.next_compile_time_args_offset()>();

    const uint32_t idx0  = get_arg_val<uint32_t>(0);
    const uint32_t idx1  = get_arg_val<uint32_t>(1);
    const uint32_t seq_t = get_common_arg_val<uint32_t>(4);
    if (idx0 >= idx1) return;

    constexpr uint32_t cb_shift = tt::CBIndex::c_0;
    constexpr uint32_t cb_mask  = tt::CBIndex::c_1;
    constexpr uint32_t cb_w     = tt::CBIndex::c_2;
    constexpr uint32_t cb_xcur  = tt::CBIndex::c_3;
    constexpr uint32_t cb_xprev = tt::CBIndex::c_4;

    constexpr uint32_t bf16_tb = 2048;
    constexpr uint32_t f32_tb  = 4096;
    const auto all_acc  = TensorAccessor(all_args,  get_common_arg_val<uint32_t>(0), bf16_tb);
    const auto w_acc    = TensorAccessor(w_args,    get_common_arg_val<uint32_t>(1), f32_tb);
    const auto sh_acc   = TensorAccessor(sh_args,   get_common_arg_val<uint32_t>(2), bf16_tb);
    const auto mask_acc = TensorAccessor(mask_args, get_common_arg_val<uint32_t>(3), f32_tb);

    cb_reserve_back(cb_shift, 6);
    uint32_t shp = get_write_ptr(cb_shift);
    for (uint32_t s = 0; s < 6; ++s) noc_async_read_tile(s, sh_acc, shp + s * bf16_tb);
    const uint32_t rem = seq_t & 31u;
    if (rem != 0) {
        cb_reserve_back(cb_mask, 1);
        noc_async_read_tile(rem, mask_acc, get_write_ptr(cb_mask));
    }
    noc_async_read_barrier();
    cb_push_back(cb_shift, 6);
    if (rem != 0) cb_push_back(cb_mask, 1);

    for (uint32_t idx = idx0; idx < idx1; ++idx) {
        uint32_t tr = idx >> 6;
        uint32_t tc = idx & 63u;
        if ((tr << 5) >= seq_t) continue;
        cb_reserve_back(cb_w, 4);
        cb_reserve_back(cb_xcur, 1);
        uint32_t wp = get_write_ptr(cb_w);
        for (uint32_t tap = 0; tap < 4; ++tap) {
            noc_async_read_tile(tap * 64u + tc, w_acc, wp + tap * f32_tb);
        }
        noc_async_read_tile(tr * W_all_t + tc, all_acc, get_write_ptr(cb_xcur));
        if (tr > 0) {
            cb_reserve_back(cb_xprev, 1);
            noc_async_read_tile((tr - 1u) * W_all_t + tc, all_acc, get_write_ptr(cb_xprev));
        }
        noc_async_read_barrier();
        cb_push_back(cb_w, 4);
        cb_push_back(cb_xcur, 1);
        if (tr > 0) cb_push_back(cb_xprev, 1);
    }
}
"""

_PUP_PRE_CONV_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    const uint32_t idx0  = get_arg_val<uint32_t>(0);
    const uint32_t idx1  = get_arg_val<uint32_t>(1);
    const uint32_t seq_t = get_common_arg_val<uint32_t>(0);
    if (idx0 >= idx1) return;

    constexpr uint32_t cb_shift = tt::CBIndex::c_0;
    constexpr uint32_t cb_mask  = tt::CBIndex::c_1;
    constexpr uint32_t cb_w     = tt::CBIndex::c_2;
    constexpr uint32_t cb_xcur  = tt::CBIndex::c_3;
    constexpr uint32_t cb_xprev = tt::CBIndex::c_4;
    constexpr uint32_t cb_tmp   = tt::CBIndex::c_5;
    constexpr uint32_t cb_acc   = tt::CBIndex::c_6;
    constexpr uint32_t cb_out   = tt::CBIndex::c_16;

    const uint32_t rem = seq_t & 31u;
    const uint32_t last_tr = (seq_t > 0) ? ((seq_t - 1u) >> 5) : 0u;

    compute_kernel_hw_startup(cb_shift, cb_xcur, cb_tmp);
    cb_wait_front(cb_shift, 6);
    if (rem != 0) cb_wait_front(cb_mask, 1);

    for (uint32_t idx = idx0; idx < idx1; ++idx) {
        uint32_t tr = idx >> 6;
        if ((tr << 5) >= seq_t) {
            pack_reconfig_data_format(cb_out);
            cb_reserve_back(cb_out, 1);
            tile_regs_acquire();
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 1);
            continue;
        }
        cb_wait_front(cb_w, 4);
        cb_wait_front(cb_xcur, 1);
        if (tr > 0) cb_wait_front(cb_xprev, 1);

        // Tap 3 (d=0): X_cur -> FP32 cb_tmp -> * w[3] -> cb_acc (l1_acc=0)
        cb_reserve_back(cb_acc, 1);
        PACK((llk_pack_reconfig_l1_acc(0)));

        reconfig_data_format_srca(cb_xcur);
        pack_reconfig_data_format(cb_tmp);
        copy_init(cb_xcur);
        cb_reserve_back(cb_tmp, 1);
        tile_regs_acquire();
        copy_tile(cb_xcur, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_tmp);
        tile_regs_release();
        cb_push_back(cb_tmp, 1);
        cb_wait_front(cb_tmp, 1);

        reconfig_data_format(cb_tmp, cb_w);
        pack_reconfig_data_format(cb_acc);
        mul_init(cb_tmp, cb_w);
        tile_regs_acquire();
        mul_tiles(cb_tmp, cb_w, 0, 3, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, cb_acc, 0);
        tile_regs_release();
        cb_pop_front(cb_tmp, 1);

        // Taps 2, 1, 0 (d=1, 2, 3): (L_d @ X_cur + U_d @ X_prev) * w[3-d] accumulated into cb_acc!
        for (uint32_t d = 1; d <= 3; ++d) {
            uint32_t l_idx = (d - 1u) * 2u;
            uint32_t u_idx = l_idx + 1u;
            uint32_t w_idx = 3u - d;

            reconfig_data_format(cb_shift, cb_xcur);
            pack_reconfig_data_format(cb_tmp);
            matmul_init(cb_shift, cb_xcur);
            cb_reserve_back(cb_tmp, 1);
            tile_regs_acquire();
            matmul_tiles(cb_shift, cb_xcur, l_idx, 0, 0);
            if (tr > 0) matmul_tiles(cb_shift, cb_xprev, u_idx, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_tmp);
            tile_regs_release();
            cb_push_back(cb_tmp, 1);
            cb_wait_front(cb_tmp, 1);

            reconfig_data_format(cb_tmp, cb_w);
            pack_reconfig_data_format(cb_acc);
            mul_init(cb_tmp, cb_w);
            tile_regs_acquire();
            mul_tiles(cb_tmp, cb_w, 0, w_idx, 0);
            tile_regs_commit();
            tile_regs_wait();
            PACK((llk_pack_reconfig_l1_acc(1)));
            pack_tile<true>(0, cb_acc, 0);
            PACK((llk_pack_reconfig_l1_acc(0)));
            tile_regs_release();
            cb_pop_front(cb_tmp, 1);
        }
        PACK((llk_pack_reconfig_l1_acc(0)));
        cb_push_back(cb_acc, 1);
        cb_wait_front(cb_acc, 1);

        // SiLU + optional exact tail-row mask -> pack BF16 to cb_out!
        if (tr == last_tr && rem != 0) {
            reconfig_data_format_srca(cb_acc);
            pack_reconfig_data_format(cb_tmp);
            copy_init(cb_acc);
            cb_reserve_back(cb_tmp, 1);
            tile_regs_acquire();
            copy_tile(cb_acc, 0, 0);
            silu_tile_init();
            silu_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_tmp);
            tile_regs_release();
            cb_push_back(cb_tmp, 1);
            cb_wait_front(cb_tmp, 1);

            reconfig_data_format(cb_tmp, cb_mask);
            pack_reconfig_data_format(cb_out);
            mul_init(cb_tmp, cb_mask);
            cb_reserve_back(cb_out, 1);
            tile_regs_acquire();
            mul_tiles(cb_tmp, cb_mask, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            cb_pop_front(cb_tmp, 1);
            cb_push_back(cb_out, 1);
        } else {
            reconfig_data_format_srca(cb_acc);
            pack_reconfig_data_format(cb_out);
            copy_init(cb_acc);
            cb_reserve_back(cb_out, 1);
            tile_regs_acquire();
            copy_tile(cb_acc, 0, 0);
            silu_tile_init();
            silu_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 1);
        }
        cb_pop_front(cb_acc, 1);
        cb_pop_front(cb_w, 4);
        cb_pop_front(cb_xcur, 1);
        if (tr > 0) cb_pop_front(cb_xprev, 1);
    }
    cb_pop_front(cb_shift, 6);
    if (rem != 0) cb_pop_front(cb_mask, 1);
}
"""

_PUP_PRE_CONV_WRITER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto q_args = TensorAccessorArgs<0>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();

    const uint32_t idx0 = get_arg_val<uint32_t>(0);
    const uint32_t idx1 = get_arg_val<uint32_t>(1);
    if (idx0 >= idx1) return;

    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t bf16_tb = 2048;
    const auto q_acc = TensorAccessor(q_args, get_common_arg_val<uint32_t>(0), bf16_tb);
    const auto k_acc = TensorAccessor(k_args, get_common_arg_val<uint32_t>(1), bf16_tb);
    const auto v_acc = TensorAccessor(v_args, get_common_arg_val<uint32_t>(2), bf16_tb);

    for (uint32_t idx = idx0; idx < idx1; ++idx) {
        uint32_t tr = idx >> 6;
        uint32_t tc = idx & 63u;
        cb_wait_front(cb_out, 1);
        uint32_t ptr = get_read_ptr(cb_out);
        if (tc < 16u) {
            noc_async_write_tile(tr * 16u + tc, q_acc, ptr);
        } else if (tc < 32u) {
            noc_async_write_tile(tr * 16u + (tc - 16u), k_acc, ptr);
        } else {
            noc_async_write_tile(tr * 32u + (tc - 32u), v_acc, ptr);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1);
    }
    noc_async_write_barrier();
}
"""

_PUP_PRE_BA_HIST_READER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE void extract_row_r_bf16_tile_to_f32(const uint16_t* tile, uint32_t r, uint32_t* dst32) {
    uint32_t fy = (r >> 4) & 1u;
    uint32_t ry = r & 15u;
    uint32_t f0 = (fy << 1) * 256u + ry * 16u;
    uint32_t f1 = ((fy << 1) + 1u) * 256u + ry * 16u;
    for (uint32_t c = 0; c < 16; ++c) dst32[c] = uint32_t(tile[f0 + c]) << 16;
    for (uint32_t c = 0; c < 16; ++c) dst32[16 + c] = uint32_t(tile[f1 + c]) << 16;
}

FORCE_INLINE void fill_col_bcast_tile_f32(uint32_t* tile, const uint32_t* vec8) {
    for (uint32_t i = 0; i < 1024; ++i) tile[i] = 0u;
    for (uint32_t r = 0; r < 16; ++r) {
        for (uint32_t c = 0; c < 8; ++c) {
            tile[r * 16u + c] = vec8[c];
            tile[512u + r * 16u + c] = vec8[c];
        }
    }
}

void kernel_main() {
    constexpr uint32_t W_all_t = get_compile_time_arg_val(0);
    constexpr auto all_args    = TensorAccessorArgs<1>();
    constexpr auto params_args = TensorAccessorArgs<all_args.next_compile_time_args_offset()>();
    constexpr auto hist_args   = TensorAccessorArgs<params_args.next_compile_time_args_offset()>();
    constexpr auto mask_args   = TensorAccessorArgs<hist_args.next_compile_time_args_offset()>();

    const uint32_t h   = get_arg_val<uint32_t>(0);
    const uint32_t tr0 = get_arg_val<uint32_t>(1);
    const uint32_t tr1 = get_arg_val<uint32_t>(2);
    const uint32_t kh  = h >> 1;

    const uint32_t all_addr    = get_common_arg_val<uint32_t>(0);
    const uint32_t params_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t hist_addr   = get_common_arg_val<uint32_t>(2);
    const uint32_t mask_addr   = get_common_arg_val<uint32_t>(3);
    const uint32_t seq_t       = get_common_arg_val<uint32_t>(4);

    constexpr uint32_t cb_a    = tt::CBIndex::c_0;
    constexpr uint32_t cb_b    = tt::CBIndex::c_1;
    constexpr uint32_t cb_dtb  = tt::CBIndex::c_2;
    constexpr uint32_t cb_eal  = tt::CBIndex::c_3;
    constexpr uint32_t cb_mask = tt::CBIndex::c_4;
    constexpr uint32_t cb_scr  = tt::CBIndex::c_5;

    constexpr uint32_t bf16_tb = 2048;
    constexpr uint32_t f32_tb  = 4096;
    constexpr uint32_t hist_pb = 3 * 384 * 4;
    constexpr uint32_t par_pb  = 144 * 4;

    const auto all_acc  = TensorAccessor(all_args,    all_addr,    bf16_tb);
    const auto par_acc  = TensorAccessor(params_args, params_addr, par_pb);
    const auto hist_acc = TensorAccessor(hist_args,   hist_addr,   hist_pb);
    const auto mask_acc = TensorAccessor(mask_args,   mask_addr,   f32_tb);

    uint32_t scr = get_write_ptr(cb_scr);
    uint32_t par_l1  = scr;
    uint32_t hist_l1 = scr + 8 * par_pb;
    uint32_t tmp_l1  = hist_l1 + hist_pb;

    // 1. Read all 8 heads' params to build dt_bias & exp_alog row-broadcast tiles
    for (uint32_t i = 0; i < 8; ++i) noc_async_read_page(i, par_acc, par_l1 + i * par_pb);
    const uint32_t rem = seq_t & 31u;
    if (rem != 0) {
        cb_reserve_back(cb_mask, 1);
        noc_async_read_tile(rem, mask_acc, get_write_ptr(cb_mask));
    }
    noc_async_read_barrier();
    if (rem != 0) cb_push_back(cb_mask, 1);

    uint32_t eal_v[8], dtb_v[8];
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(par_l1 + i * par_pb);
        eal_v[i] = p[0];
        dtb_v[i] = p[1];
    }
    cb_reserve_back(cb_dtb, 1);
    cb_reserve_back(cb_eal, 1);
    fill_col_bcast_tile_f32(reinterpret_cast<uint32_t*>(get_write_ptr(cb_dtb)), dtb_v);
    fill_col_bcast_tile_f32(reinterpret_cast<uint32_t*>(get_write_ptr(cb_eal)), eal_v);
    cb_push_back(cb_dtb, 1);
    cb_push_back(cb_eal, 1);

    // 2. Push b, a tiles for assigned tile-rows [tr0, tr1)
    for (uint32_t tr = tr0; tr < tr1; ++tr) {
        if ((tr << 5) >= seq_t) continue;
        cb_reserve_back(cb_b, 1);
        cb_reserve_back(cb_a, 1);
        noc_async_read_tile(tr * W_all_t + 96u, all_acc, get_write_ptr(cb_b));
        noc_async_read_tile(tr * W_all_t + 97u, all_acc, get_write_ptr(cb_a));
        noc_async_read_barrier();
        cb_push_back(cb_b, 1);
        cb_push_back(cb_a, 1);
    }

    // 3. Extract last 3 unpadded rows [seq_t-3, seq_t-2, seq_t-1] of head h's Q, K, V into conv_hist page h!
    uint32_t* h_dst = reinterpret_cast<uint32_t*>(hist_l1);
    for (uint32_t tap = 0; tap < 3; ++tap) {
        int32_t tok = int32_t(seq_t) - 3 + int32_t(tap);
        uint32_t* tap_dst = h_dst + tap * 384u;
        if (tok < 0) {
            for (uint32_t i = 0; i < 384u; ++i) tap_dst[i] = 0u;
            continue;
        }
        uint32_t tr = uint32_t(tok) >> 5;
        uint32_t rr = uint32_t(tok) & 31u;
        uint32_t base = tr * W_all_t;
        for (uint32_t t = 0; t < 4; ++t) {
            noc_async_read_tile(base + 4u * kh + t,        all_acc, tmp_l1 + (0u + t) * bf16_tb);
            noc_async_read_tile(base + 16u + 4u * kh + t,  all_acc, tmp_l1 + (4u + t) * bf16_tb);
            noc_async_read_tile(base + 32u + 4u * h + t,   all_acc, tmp_l1 + (8u + t) * bf16_tb);
        }
        noc_async_read_barrier();
        for (uint32_t t = 0; t < 12; ++t) {
            extract_row_r_bf16_tile_to_f32(
                reinterpret_cast<const uint16_t*>(tmp_l1 + t * bf16_tb), rr, tap_dst + t * 32u);
        }
    }
    noc_async_write_page(h, hist_acc, hist_l1);
    noc_async_write_barrier();
}
"""

_PUP_PRE_BA_HIST_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/negative.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/log1p.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    const uint32_t tr0   = get_arg_val<uint32_t>(1);
    const uint32_t tr1   = get_arg_val<uint32_t>(2);
    const uint32_t seq_t = get_common_arg_val<uint32_t>(0);

    constexpr uint32_t cb_a    = tt::CBIndex::c_0;
    constexpr uint32_t cb_b    = tt::CBIndex::c_1;
    constexpr uint32_t cb_dtb  = tt::CBIndex::c_2;
    constexpr uint32_t cb_eal  = tt::CBIndex::c_3;
    constexpr uint32_t cb_mask = tt::CBIndex::c_4;
    constexpr uint32_t cb_g    = tt::CBIndex::c_16;
    constexpr uint32_t cb_beta = tt::CBIndex::c_17;

    const uint32_t rem = seq_t & 31u;
    const uint32_t last_tr = (seq_t > 0) ? ((seq_t - 1u) >> 5) : 0u;

    compute_kernel_hw_startup(cb_a, cb_dtb, cb_g);
    cb_wait_front(cb_dtb, 1);
    cb_wait_front(cb_eal, 1);
    if (rem != 0) cb_wait_front(cb_mask, 1);

    for (uint32_t tr = tr0; tr < tr1; ++tr) {
        if ((tr << 5) >= seq_t) {
            pack_reconfig_data_format(cb_g);
            cb_reserve_back(cb_g, 1);
            cb_reserve_back(cb_beta, 1);
            tile_regs_acquire();
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_g);
            pack_tile(0, cb_beta);
            tile_regs_release();
            cb_push_back(cb_g, 1);
            cb_push_back(cb_beta, 1);
            continue;
        }
        cb_wait_front(cb_b, 1);
        cb_wait_front(cb_a, 1);
        cb_reserve_back(cb_g, 1);
        cb_reserve_back(cb_beta, 1);
        pack_reconfig_data_format(cb_g);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_a);
        copy_init(cb_a);
        copy_tile(cb_a, 0, 0);
        reconfig_data_format_srca(cb_dtb);
        copy_init(cb_dtb);
        copy_tile(cb_dtb, 0, 1);
        reconfig_data_format_srca(cb_eal);
        copy_init(cb_eal);
        copy_tile(cb_eal, 0, 2);
        reconfig_data_format_srca(cb_b);
        copy_init(cb_b);
        copy_tile(cb_b, 0, 3);

        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        copy_dest_values_init();
        copy_dest_values<DataFormat::Float32>(0, 1);
        relu_tile_init();
        relu_tile(0);
        abs_tile_init();
        abs_tile(1);
        negative_tile_init();
        negative_tile(1);
        exp_tile_init();
        exp_tile(1);
        log1p_tile_init();
        log1p_tile(1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        negative_tile_init();
        negative_tile(0);
        sigmoid_tile_init<false>();
        sigmoid_tile<VectorMode::RC, false>(3);

        if (tr == last_tr && rem != 0) {
            reconfig_data_format_srca(cb_mask);
            copy_init(cb_mask);
            copy_tile(cb_mask, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            mul_binary_tile(3, 1, 3);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_g);
        pack_tile(3, cb_beta);
        tile_regs_release();
        cb_push_back(cb_g, 1);
        cb_push_back(cb_beta, 1);
        cb_pop_front(cb_a, 1);
        cb_pop_front(cb_b, 1);
    }
    cb_pop_front(cb_dtb, 1);
    cb_pop_front(cb_eal, 1);
    if (rem != 0) cb_pop_front(cb_mask, 1);
}
"""

_PUP_PRE_BA_HIST_WRITER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto g_args = TensorAccessorArgs<0>();
    constexpr auto b_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();

    const uint32_t tr0 = get_arg_val<uint32_t>(1);
    const uint32_t tr1 = get_arg_val<uint32_t>(2);
    if (tr0 >= tr1) return;

    constexpr uint32_t cb_g    = tt::CBIndex::c_16;
    constexpr uint32_t cb_beta = tt::CBIndex::c_17;
    constexpr uint32_t f32_tb  = 4096;
    const auto g_acc = TensorAccessor(g_args, get_common_arg_val<uint32_t>(0), f32_tb);
    const auto b_acc = TensorAccessor(b_args, get_common_arg_val<uint32_t>(1), f32_tb);

    for (uint32_t tr = tr0; tr < tr1; ++tr) {
        cb_wait_front(cb_g, 1);
        cb_wait_front(cb_beta, 1);
        noc_async_write_tile(tr, g_acc, get_read_ptr(cb_g));
        noc_async_write_tile(tr, b_acc, get_read_ptr(cb_beta));
        noc_async_writes_flushed();
        cb_pop_front(cb_g, 1);
        cb_pop_front(cb_beta, 1);
    }
    noc_async_write_barrier();
}
"""

_PUP_PRE_NG_READER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t W_all_t = get_compile_time_arg_val(0);
    constexpr uint32_t T_t     = get_compile_time_arg_val(1);
    constexpr auto o_args   = TensorAccessorArgs<2>();
    constexpr auto all_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    constexpr auto nw_args  = TensorAccessorArgs<all_args.next_compile_time_args_offset()>();
    constexpr auto kc_args  = TensorAccessorArgs<nw_args.next_compile_time_args_offset()>();

    const uint32_t w0 = get_arg_val<uint32_t>(0);
    const uint32_t w1 = get_arg_val<uint32_t>(1);
    if (w0 >= w1) return;

    constexpr uint32_t cb_o     = tt::CBIndex::c_0;
    constexpr uint32_t cb_z     = tt::CBIndex::c_1;
    constexpr uint32_t cb_nw    = tt::CBIndex::c_2;
    constexpr uint32_t cb_sc128 = tt::CBIndex::c_3;

    constexpr uint32_t f32_tb  = 4096;
    constexpr uint32_t bf16_tb = 2048;
    const auto o_acc   = TensorAccessor(o_args,   get_common_arg_val<uint32_t>(0), f32_tb);
    const auto all_acc = TensorAccessor(all_args, get_common_arg_val<uint32_t>(1), bf16_tb);
    const auto nw_acc  = TensorAccessor(nw_args,  get_common_arg_val<uint32_t>(2), f32_tb);
    const auto kc_acc  = TensorAccessor(kc_args,  get_common_arg_val<uint32_t>(3), f32_tb);

    cb_reserve_back(cb_nw, 4);
    cb_reserve_back(cb_sc128, 1);
    uint32_t nwp = get_write_ptr(cb_nw);
    for (uint32_t c = 0; c < 4; ++c) noc_async_read_tile(c, nw_acc, nwp + c * f32_tb);
    noc_async_read_tile(2u, kc_acc, get_write_ptr(cb_sc128));
    noc_async_read_barrier();
    cb_push_back(cb_nw, 4);
    cb_push_back(cb_sc128, 1);

    for (uint32_t w = w0; w < w1; ++w) {
        uint32_t tr = w >> 3;
        uint32_t h  = w & 7u;
        cb_reserve_back(cb_o, 4);
        cb_reserve_back(cb_z, 4);
        uint32_t op = get_write_ptr(cb_o);
        uint32_t zp = get_write_ptr(cb_z);
        uint32_t o_base = (h * T_t + tr) * 4u;
        uint32_t z_base = tr * W_all_t + 64u + h * 4u;
        for (uint32_t c = 0; c < 4; ++c) {
            noc_async_read_tile(o_base + c, o_acc,   op + c * f32_tb);
            noc_async_read_tile(z_base + c, all_acc, zp + c * bf16_tb);
        }
        noc_async_read_barrier();
        cb_push_back(cb_o, 4);
        cb_push_back(cb_z, 4);
    }
}
"""

_PUP_PRE_NG_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    const uint32_t w0 = get_arg_val<uint32_t>(0);
    const uint32_t w1 = get_arg_val<uint32_t>(1);
    if (w0 >= w1) return;

    constexpr uint32_t cb_o     = tt::CBIndex::c_0;
    constexpr uint32_t cb_z     = tt::CBIndex::c_1;
    constexpr uint32_t cb_nw    = tt::CBIndex::c_2;
    constexpr uint32_t cb_sc128 = tt::CBIndex::c_3;
    constexpr uint32_t cb_red1  = tt::CBIndex::c_4;
    constexpr uint32_t cb_stmp  = tt::CBIndex::c_5;
    constexpr uint32_t cb_tmp   = tt::CBIndex::c_6;
    constexpr uint32_t cb_tmp2  = tt::CBIndex::c_7;
    constexpr uint32_t cb_out   = tt::CBIndex::c_16;
    constexpr uint32_t EPS_1E6_BITS = 0x358637bdu;

    compute_kernel_hw_startup(cb_o, cb_nw, cb_tmp);
    cb_wait_front(cb_nw, 4);
    cb_wait_front(cb_sc128, 1);

    for (uint32_t w = w0; w < w1; ++w) {
        cb_wait_front(cb_o, 4);
        cb_wait_front(cb_z, 4);

        reconfig_data_format_srca(cb_o);
        pack_reconfig_data_format(cb_red1);
        cb_reserve_back(cb_red1, 1);
        tile_regs_acquire();
        copy_init(cb_o);
        for (uint32_t c = 0; c < 4; ++c) copy_tile(cb_o, c, c);
        mul_binary_tile_init();
        for (uint32_t c = 0; c < 4; ++c) mul_binary_tile(c, c, c);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(2, 3, 2);
        add_binary_tile(0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_red1);
        tile_regs_release();
        cb_push_back(cb_red1, 1);
        cb_wait_front(cb_red1, 1);

        reconfig_data_format(cb_red1, cb_sc128);
        pack_reconfig_data_format(cb_stmp);
        cb_reserve_back(cb_stmp, 1);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red1, cb_sc128, cb_stmp);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red1, cb_sc128, 0, 0, 0);
        reduce_uninit();
        binop_with_scalar_tile_init();
        add_unary_tile(0, EPS_1E6_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_stmp);
        tile_regs_release();
        cb_push_back(cb_stmp, 1);
        cb_pop_front(cb_red1, 1);
        cb_wait_front(cb_stmp, 1);

        reconfig_data_format(cb_o, cb_stmp);
        pack_reconfig_data_format(cb_tmp);
        cb_reserve_back(cb_tmp, 4);
        mul_bcast_cols_init(cb_o, cb_stmp);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; ++c) mul_tiles_bcast_cols(cb_o, cb_stmp, c, 0, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 4; ++c) pack_tile(c, cb_tmp);
        tile_regs_release();
        cb_push_back(cb_tmp, 4);
        cb_pop_front(cb_stmp, 1);
        cb_pop_front(cb_o, 4);
        cb_wait_front(cb_tmp, 4);

        reconfig_data_format(cb_tmp, cb_nw);
        pack_reconfig_data_format(cb_tmp2);
        mul_init(cb_tmp, cb_nw);
        cb_reserve_back(cb_tmp2, 4);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; ++c) mul_tiles(cb_tmp, cb_nw, c, c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 4; ++c) pack_tile(c, cb_tmp2);
        tile_regs_release();
        cb_push_back(cb_tmp2, 4);
        cb_pop_front(cb_tmp, 4);
        cb_wait_front(cb_tmp2, 4);

        reconfig_data_format_srca(cb_z);
        pack_reconfig_data_format(cb_tmp);
        copy_init(cb_z);
        cb_reserve_back(cb_tmp, 4);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; ++c) copy_tile(cb_z, c, c);
        silu_tile_init();
        for (uint32_t c = 0; c < 4; ++c) silu_tile(c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 4; ++c) pack_tile(c, cb_tmp);
        tile_regs_release();
        cb_push_back(cb_tmp, 4);
        cb_pop_front(cb_z, 4);
        cb_wait_front(cb_tmp, 4);

        reconfig_data_format(cb_tmp2, cb_tmp);
        pack_reconfig_data_format(cb_out);
        mul_init(cb_tmp2, cb_tmp);
        cb_reserve_back(cb_out, 4);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; ++c) mul_tiles(cb_tmp2, cb_tmp, c, c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 4; ++c) pack_tile(c, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 4);
        cb_pop_front(cb_tmp2, 4);
        cb_pop_front(cb_tmp, 4);
    }
    cb_pop_front(cb_nw, 4);
    cb_pop_front(cb_sc128, 1);
}
"""

_PUP_PRE_NG_WRITER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    const uint32_t w0 = get_arg_val<uint32_t>(0);
    const uint32_t w1 = get_arg_val<uint32_t>(1);
    if (w0 >= w1) return;

    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t bf16_tb = 2048;
    const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0), bf16_tb);

    for (uint32_t w = w0; w < w1; ++w) {
        uint32_t tr = w >> 3;
        uint32_t h  = w & 7u;
        cb_wait_front(cb_out, 4);
        uint32_t op = get_read_ptr(cb_out);
        uint32_t base = tr * 32u + h * 4u;
        for (uint32_t c = 0; c < 4; ++c) {
            noc_async_write_tile(base + c, out_acc, op + c * bf16_tb);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 4);
    }
    noc_async_write_barrier();
}
"""

_PUP_DEC_SWIGLU_SH_READER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t nt = get_compile_time_arg_val(0); // 6 pairs per core on grid16!
    const uint32_t gu_addr = get_common_arg_val<uint32_t>(0);

    constexpr uint32_t cb_g = tt::CBIndex::c_0;
    constexpr uint32_t cb_u = tt::CBIndex::c_1;
    constexpr uint32_t bf16_tb = 2048;

    cb_reserve_back(cb_g, nt);
    cb_reserve_back(cb_u, nt);
    uint32_t lg = get_write_ptr(cb_g);
    uint32_t lu = get_write_ptr(cb_u);
    uint64_t self_base = get_noc_addr(my_x[0], my_y[0], gu_addr);
    for (uint32_t t = 0; t < nt; ++t) {
        noc_async_read(self_base + (2u * t)      * bf16_tb, lg + t * bf16_tb, bf16_tb);
        noc_async_read(self_base + (2u * t + 1u) * bf16_tb, lu + t * bf16_tb, bf16_tb);
    }
    noc_async_read_barrier();
    cb_push_back(cb_g, nt);
    cb_push_back(cb_u, nt);
}
"""

_PUP_DEC_SWIGLU_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t cb_g   = get_compile_time_arg_val(0);
    constexpr uint32_t cb_u   = get_compile_time_arg_val(1);
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(2);
    constexpr uint32_t cb_out = get_compile_time_arg_val(3);
    constexpr uint32_t nt     = get_compile_time_arg_val(4); // 6 tiles

    compute_kernel_hw_startup(cb_g, cb_u, cb_tmp);
    cb_wait_front(cb_g, nt);
    cb_reserve_back(cb_tmp, nt);
    reconfig_data_format_srca(cb_g);
    pack_reconfig_data_format(cb_tmp);
    copy_init(cb_g);
    silu_tile_init();
    for (uint32_t off = 0; off < nt; off += 4u) {
        uint32_t n = (nt - off < 4u) ? (nt - off) : 4u;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            copy_tile(cb_g, off + i, i);
            silu_tile(i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) pack_tile(i, cb_tmp);
        tile_regs_release();
    }
    cb_pop_front(cb_g, nt);
    cb_push_back(cb_tmp, nt);

    cb_wait_front(cb_tmp, nt);
    cb_wait_front(cb_u, nt);
    cb_reserve_back(cb_out, nt);
    reconfig_data_format(cb_tmp, cb_u);
    pack_reconfig_data_format(cb_out);
    mul_init(cb_tmp, cb_u);
    for (uint32_t off = 0; off < nt; off += 4u) {
        uint32_t n = (nt - off < 4u) ? (nt - off) : 4u;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) mul_tiles(cb_tmp, cb_u, off + i, off + i, i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) pack_tile(i, cb_out);
        tile_regs_release();
    }
    cb_pop_front(cb_tmp, nt);
    cb_pop_front(cb_u, nt);
    cb_push_back(cb_out, nt);
}
"""

_PUP_DEC_SWIGLU_SH_WRITER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t nt = get_compile_time_arg_val(0); // 6 tiles
    const uint32_t dst_x    = get_arg_val<uint32_t>(0);
    const uint32_t dst_y    = get_arg_val<uint32_t>(1);
    const uint32_t dst_half = get_arg_val<uint32_t>(2);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);

    constexpr uint32_t cb_out = tt::CBIndex::c_3;
    constexpr uint32_t bf16_tb = 2048;

    cb_wait_front(cb_out, nt);
    noc_async_write(
        get_read_ptr(cb_out),
        get_noc_addr(dst_x, dst_y, out_addr + dst_half * nt * bf16_tb),
        nt * bf16_tb);
    noc_async_write_barrier();
    cb_pop_front(cb_out, nt);
}
"""

_PUP_DEC_RMS_READER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t nt = get_compile_time_arg_val(0);
    constexpr auto w_args  = TensorAccessorArgs<1>();
    constexpr auto kc_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();

    const uint32_t c       = get_arg_val<uint32_t>(0);
    const uint32_t h_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t d_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t w_addr  = get_common_arg_val<uint32_t>(2);
    const uint32_t kc_addr = get_common_arg_val<uint32_t>(3);

    constexpr uint32_t cb_h   = tt::CBIndex::c_0;
    constexpr uint32_t cb_d   = tt::CBIndex::c_1;
    constexpr uint32_t cb_w   = tt::CBIndex::c_2;
    constexpr uint32_t cb_sc1 = tt::CBIndex::c_3;
    constexpr uint32_t bf16_tb = 2048;
    constexpr uint32_t f32_tb  = 4096;

    const auto w_acc  = TensorAccessor(w_args,  w_addr,  bf16_tb);
    const auto kc_acc = TensorAccessor(kc_args, kc_addr, f32_tb);

    cb_reserve_back(cb_h, nt);
    cb_reserve_back(cb_d, nt);
    cb_reserve_back(cb_w, nt);
    cb_reserve_back(cb_sc1, 1);

    uint64_t h_noc = get_noc_addr(my_x[0], my_y[0], h_addr);
    uint64_t d_noc = get_noc_addr(my_x[0], my_y[0], d_addr);
    noc_async_read(h_noc, get_write_ptr(cb_h), nt * bf16_tb);
    noc_async_read(d_noc, get_write_ptr(cb_d), nt * bf16_tb);
    uint32_t wp = get_write_ptr(cb_w);
    uint32_t w_base = c * nt;
    for (uint32_t t = 0; t < nt; ++t) noc_async_read_tile(w_base + t, w_acc, wp + t * bf16_tb);
    noc_async_read_tile(1u, kc_acc, get_write_ptr(cb_sc1));
    noc_async_read_barrier();

    cb_push_back(cb_h, nt);
    cb_push_back(cb_d, nt);
    cb_push_back(cb_w, nt);
    cb_push_back(cb_sc1, 1);
}
"""

_PUP_DEC_RMS_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t nt = get_compile_time_arg_val(0);
    constexpr uint32_t cb_h    = tt::CBIndex::c_0;
    constexpr uint32_t cb_d    = tt::CBIndex::c_1;
    constexpr uint32_t cb_w    = tt::CBIndex::c_2;
    constexpr uint32_t cb_sc1  = tt::CBIndex::c_3;
    constexpr uint32_t cb_red1 = tt::CBIndex::c_4;
    constexpr uint32_t cb_psum = tt::CBIndex::c_5;
    constexpr uint32_t cb_gsum = tt::CBIndex::c_6;
    constexpr uint32_t cb_inv  = tt::CBIndex::c_7;
    constexpr uint32_t cb_hfp  = tt::CBIndex::c_8;
    constexpr uint32_t cb_tmp  = tt::CBIndex::c_9;
    constexpr uint32_t cb_hout = tt::CBIndex::c_16;
    constexpr uint32_t cb_nout = tt::CBIndex::c_17;
    constexpr uint32_t INV_4096_BITS = 0x39800000u;
    constexpr uint32_t EPS_1E6_BITS  = 0x358637bdu;

    compute_kernel_hw_startup(cb_h, cb_d, cb_hout);
    cb_wait_front(cb_h, nt);
    cb_wait_front(cb_d, nt);
    cb_wait_front(cb_sc1, 1);

    // 1. h_out = h + delta -> pack BF16 to cb_hout AND FP32 to cb_hfp
    reconfig_data_format(cb_h, cb_d);
    add_init(cb_h, cb_d);
    cb_reserve_back(cb_hout, nt);
    cb_reserve_back(cb_hfp, nt);
    for (uint32_t off = 0; off < nt; off += 4) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4; ++i) add_tiles(cb_h, cb_d, off + i, off + i, i);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_hout);
        for (uint32_t i = 0; i < 4; ++i) pack_tile(i, cb_hout);
        pack_reconfig_data_format(cb_hfp);
        for (uint32_t i = 0; i < 4; ++i) pack_tile(i, cb_hfp);
        tile_regs_release();
    }
    cb_pop_front(cb_h, nt);
    cb_pop_front(cb_d, nt);
    cb_push_back(cb_hout, nt);
    cb_push_back(cb_hfp, nt);
    cb_wait_front(cb_hfp, nt);

    // 2. Partial sum of squares over local 16 tiles -> cb_red1 -> reduce_tile -> cb_psum
    reconfig_data_format_srca(cb_hfp);
    pack_reconfig_data_format(cb_red1);
    cb_reserve_back(cb_red1, 1);
    PACK((llk_pack_reconfig_l1_acc(0)));
    for (uint32_t off = 0; off < nt; off += 4) {
        tile_regs_acquire();
        copy_init(cb_hfp);
        for (uint32_t i = 0; i < 4; ++i) copy_tile(cb_hfp, off + i, i);
        mul_binary_tile_init();
        for (uint32_t i = 0; i < 4; ++i) mul_binary_tile(i, i, i);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(2, 3, 2);
        add_binary_tile(0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        if (off == 4) PACK((llk_pack_reconfig_l1_acc(1)));
        pack_tile<true>(0, cb_red1, 0);
        tile_regs_release();
    }
    PACK((llk_pack_reconfig_l1_acc(0)));
    cb_push_back(cb_red1, 1);
    cb_wait_front(cb_red1, 1);

    reconfig_data_format(cb_red1, cb_sc1);
    pack_reconfig_data_format(cb_psum);
    cb_reserve_back(cb_psum, 1);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red1, cb_sc1, cb_psum);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red1, cb_sc1, 0, 0, 0);
    reduce_uninit();
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_psum);
    tile_regs_release();
    cb_pop_front(cb_red1, 1);
    cb_pop_front(cb_sc1, 1);
    cb_push_back(cb_psum, 1);

    // 3. Wait for global sum S in cb_gsum[0] from writer -> inv_rms = rsqrt(S/4096 + 1e-6)
    cb_wait_front(cb_gsum, 1);
    reconfig_data_format_srca(cb_gsum);
    pack_reconfig_data_format(cb_inv);
    cb_reserve_back(cb_inv, 1);
    copy_init(cb_gsum);
    tile_regs_acquire();
    copy_tile(cb_gsum, 0, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, INV_4096_BITS);
    add_unary_tile(0, EPS_1E6_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_inv);
    tile_regs_release();
    cb_pop_front(cb_gsum, 1);
    cb_push_back(cb_inv, 1);
    cb_wait_front(cb_inv, 1);

    // 4. n_out = (h_fp32 * inv_rms_scalar) * w_bf16 -> pack BF16 to cb_nout
    cb_wait_front(cb_w, nt);
    cb_reserve_back(cb_nout, nt);
    for (uint32_t off = 0; off < nt; off += 4) {
        reconfig_data_format(cb_hfp, cb_inv);
        pack_reconfig_data_format(cb_tmp);
        mul_bcast_scalar_init(cb_hfp, cb_inv);
        cb_reserve_back(cb_tmp, 4);
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4; ++i) mul_tiles_bcast_scalar(cb_hfp, cb_inv, off + i, 0, i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 4; ++i) pack_tile(i, cb_tmp);
        tile_regs_release();
        cb_push_back(cb_tmp, 4);
        cb_wait_front(cb_tmp, 4);

        reconfig_data_format(cb_tmp, cb_w);
        pack_reconfig_data_format(cb_nout);
        mul_init(cb_tmp, cb_w);
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4; ++i) mul_tiles(cb_tmp, cb_w, i, off + i, i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 4; ++i) pack_tile(i, cb_nout);
        tile_regs_release();
        cb_pop_front(cb_tmp, 4);
    }
    cb_pop_front(cb_hfp, nt);
    cb_pop_front(cb_w, nt);
    cb_pop_front(cb_inv, 1);
    cb_push_back(cb_nout, nt);
}
"""

_PUP_DEC_RMS_WRITER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t nt = get_compile_time_arg_val(0);
    const uint32_t c         = get_arg_val<uint32_t>(0);
    const uint32_t hout_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t nout_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t sem0_id   = get_common_arg_val<uint32_t>(2);
    const uint32_t sem1_id   = get_common_arg_val<uint32_t>(3);
    // common args 4..19 hold (noc_x[0..7], noc_y[0..7]) of the 8 grid8 cores
    const uint32_t c0_x = get_common_arg_val<uint32_t>(4);
    const uint32_t c0_y = get_common_arg_val<uint32_t>(12);

    constexpr uint32_t cb_psum = tt::CBIndex::c_5;
    constexpr uint32_t cb_gsum = tt::CBIndex::c_6;
    constexpr uint32_t cb_scr  = tt::CBIndex::c_10;
    constexpr uint32_t cb_hout = tt::CBIndex::c_16;
    constexpr uint32_t cb_nout = tt::CBIndex::c_17;
    constexpr uint32_t bf16_tb = 2048;

    uint32_t sem0_addr = get_semaphore(sem0_id);
    uint32_t sem1_addr = get_semaphore(sem1_id);
    volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem0_addr);
    volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem1_addr);
    uint32_t scr_addr = get_write_ptr(cb_scr);

    // 1. Copy h_out (local L1 -> h_out_addr)
    cb_wait_front(cb_hout, nt);
    noc_async_write(get_read_ptr(cb_hout), get_noc_addr(my_x[0], my_y[0], hout_addr), nt * bf16_tb);

    // 2. Cross-core 8-float sum via core 0
    cb_wait_front(cb_psum, 1);
    uint32_t psum_ptr = get_read_ptr(cb_psum);
    noc_async_write(psum_ptr, get_noc_addr(c0_x, c0_y, scr_addr + c * 16u), 4u);
    noc_async_write_barrier();
    cb_pop_front(cb_psum, 1);
    noc_semaphore_inc(get_noc_addr(c0_x, c0_y, sem0_addr), 1u);

    cb_reserve_back(cb_gsum, 1);
    uint32_t gsum_ptr = get_write_ptr(cb_gsum);
    if (c == 0) {
        noc_semaphore_wait(sem0, 8u);
        noc_semaphore_set(sem0, 0u);
        float tot = 0.0f;
        volatile tt_l1_ptr float* slots = reinterpret_cast<volatile tt_l1_ptr float*>(scr_addr);
        for (uint32_t k = 0; k < 8; ++k) tot += slots[k * 4u];
        *reinterpret_cast<volatile tt_l1_ptr float*>(gsum_ptr) = tot;
        for (uint32_t k = 1; k < 8; ++k) {
            uint32_t kx = get_common_arg_val<uint32_t>(4u + k);
            uint32_t ky = get_common_arg_val<uint32_t>(12u + k);
            noc_async_write(gsum_ptr, get_noc_addr(kx, ky, gsum_ptr), 4u);
        }
        noc_async_write_barrier();
        for (uint32_t k = 1; k < 8; ++k) {
            uint32_t kx = get_common_arg_val<uint32_t>(4u + k);
            uint32_t ky = get_common_arg_val<uint32_t>(12u + k);
            noc_semaphore_inc(get_noc_addr(kx, ky, sem1_addr), 1u);
        }
    } else {
        noc_semaphore_wait(sem1, 1u);
        noc_semaphore_set(sem1, 0u);
    }
    cb_push_back(cb_gsum, 1);
    cb_pop_front(cb_hout, nt);

    // 3. Copy n_out (local L1 -> n_out_addr)
    cb_wait_front(cb_nout, nt);
    noc_async_write(get_read_ptr(cb_nout), get_noc_addr(my_x[0], my_y[0], nout_addr), nt * bf16_tb);
    noc_async_write_barrier();
    cb_pop_front(cb_nout, nt);
}
"""

_PUP_DEC_ATTN_PREP_READER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto qkv_args = TensorAccessorArgs<0>();
    constexpr auto qn_args  = TensorAccessorArgs<qkv_args.next_compile_time_args_offset()>();
    constexpr auto kn_args  = TensorAccessorArgs<qn_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<kn_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto kc_args  = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();

    const uint32_t c = get_arg_val<uint32_t>(0); // 0..3 = Q heads, 4 = K head
    constexpr uint32_t bf16_tb = 2048;
    constexpr uint32_t f32_tb  = 4096;
    const auto qkv_acc = TensorAccessor(qkv_args, get_common_arg_val<uint32_t>(0), bf16_tb);
    const auto qn_acc  = TensorAccessor(qn_args,  get_common_arg_val<uint32_t>(1), bf16_tb);
    const auto kn_acc  = TensorAccessor(kn_args,  get_common_arg_val<uint32_t>(2), bf16_tb);
    const auto cos_acc = TensorAccessor(cos_args, get_common_arg_val<uint32_t>(3), bf16_tb);
    const auto sin_acc = TensorAccessor(sin_args, get_common_arg_val<uint32_t>(4), bf16_tb);
    const auto kc_acc  = TensorAccessor(kc_args,  get_common_arg_val<uint32_t>(5), f32_tb);
    const uint32_t v_sh_addr = get_common_arg_val<uint32_t>(6);

    constexpr uint32_t cb_x   = tt::CBIndex::c_0;
    constexpr uint32_t cb_w   = tt::CBIndex::c_1;
    constexpr uint32_t cb_cos = tt::CBIndex::c_2;
    constexpr uint32_t cb_sin = tt::CBIndex::c_3;
    constexpr uint32_t cb_sc1 = tt::CBIndex::c_4;

    cb_reserve_back(cb_x, 8);
    cb_reserve_back(cb_w, 8);
    cb_reserve_back(cb_cos, 2);
    cb_reserve_back(cb_sin, 2);
    cb_reserve_back(cb_sc1, 1);

    uint32_t xp = get_write_ptr(cb_x);
    uint32_t wp = get_write_ptr(cb_w);
    uint32_t cp = get_write_ptr(cb_cos);
    uint32_t sp = get_write_ptr(cb_sin);
    uint32_t x_base = (c < 4u) ? (c * 8u) : 64u;
    for (uint32_t t = 0; t < 8u; ++t) {
        noc_async_read_tile(x_base + t, qkv_acc, xp + t * bf16_tb);
        if (c < 4u) noc_async_read_tile(t, qn_acc, wp + t * bf16_tb);
        else        noc_async_read_tile(t, kn_acc, wp + t * bf16_tb);
    }
    noc_async_read_tile(0u, cos_acc, cp);
    noc_async_read_tile(1u, cos_acc, cp + bf16_tb);
    noc_async_read_tile(0u, sin_acc, sp);
    noc_async_read_tile(1u, sin_acc, sp + bf16_tb);
    noc_async_read_tile(1u, kc_acc,  get_write_ptr(cb_sc1));
    if (c == 0u) {
        for (uint32_t t = 0; t < 8u; ++t) {
            noc_async_read_tile(72u + t, qkv_acc, v_sh_addr + t * bf16_tb);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_x, 8);
    cb_push_back(cb_w, 8);
    cb_push_back(cb_cos, 2);
    cb_push_back(cb_sin, 2);
    cb_push_back(cb_sc1, 1);
}
"""

_PUP_DEC_ATTN_PREP_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t cb_x    = tt::CBIndex::c_0;
    constexpr uint32_t cb_w    = tt::CBIndex::c_1;
    constexpr uint32_t cb_cos  = tt::CBIndex::c_2;
    constexpr uint32_t cb_sin  = tt::CBIndex::c_3;
    constexpr uint32_t cb_sc1  = tt::CBIndex::c_4;
    constexpr uint32_t cb_xfp  = tt::CBIndex::c_5;
    constexpr uint32_t cb_red1 = tt::CBIndex::c_6;
    constexpr uint32_t cb_inv  = tt::CBIndex::c_7;
    constexpr uint32_t cb_norm = tt::CBIndex::c_8;
    constexpr uint32_t cb_tmp  = tt::CBIndex::c_9;
    constexpr uint32_t cb_out  = tt::CBIndex::c_16;
    constexpr uint32_t INV_256_BITS = 0x3b800000u;
    constexpr uint32_t EPS_1E6_BITS = 0x358637bdu;

    compute_kernel_hw_startup(cb_x, cb_w, cb_xfp);
    cb_wait_front(cb_x, 8);
    cb_wait_front(cb_sc1, 1);

    // 1. Copy BF16 x -> FP32 cb_xfp[0..7] & accumulate sum-of-squares -> cb_red1
    reconfig_data_format_srca(cb_x);
    cb_reserve_back(cb_xfp, 8);
    cb_reserve_back(cb_red1, 1);
    PACK((llk_pack_reconfig_l1_acc(0)));
    for (uint32_t off = 0; off < 8u; off += 4u) {
        copy_init(cb_x);
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4u; ++i) copy_tile(cb_x, off + i, i);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_xfp);
        for (uint32_t i = 0; i < 4u; ++i) pack_tile(i, cb_xfp);
        tile_regs_release();

        tile_regs_acquire();
        copy_init(cb_x);
        for (uint32_t i = 0; i < 4u; ++i) copy_tile(cb_x, off + i, i);
        mul_binary_tile_init();
        for (uint32_t i = 0; i < 4u; ++i) mul_binary_tile(i, i, i);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(2, 3, 2);
        add_binary_tile(0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_red1);
        if (off == 4u) PACK((llk_pack_reconfig_l1_acc(1)));
        pack_tile<true>(0, cb_red1, 0);
        PACK((llk_pack_reconfig_l1_acc(0)));
        tile_regs_release();
    }
    cb_pop_front(cb_x, 8);
    cb_push_back(cb_xfp, 8);
    cb_push_back(cb_red1, 1);
    cb_wait_front(cb_xfp, 8);
    cb_wait_front(cb_red1, 1);

    // 2. inv_rms = rsqrt(sum(x^2)/256 + 1e-6) -> cb_inv
    reconfig_data_format(cb_red1, cb_sc1);
    pack_reconfig_data_format(cb_inv);
    cb_reserve_back(cb_inv, 1);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red1, cb_sc1, cb_inv);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red1, cb_sc1, 0, 0, 0);
    reduce_uninit();
    binop_with_scalar_tile_init();
    mul_unary_tile(0, INV_256_BITS);
    add_unary_tile(0, EPS_1E6_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_inv);
    tile_regs_release();
    cb_pop_front(cb_red1, 1);
    cb_pop_front(cb_sc1, 1);
    cb_push_back(cb_inv, 1);
    cb_wait_front(cb_inv, 1);

    // 3. cb_norm[0..7] = cb_xfp[0..7] * inv_rms
    reconfig_data_format(cb_xfp, cb_inv);
    pack_reconfig_data_format(cb_norm);
    mul_bcast_scalar_init(cb_xfp, cb_inv);
    cb_reserve_back(cb_norm, 8);
    for (uint32_t off = 0; off < 8u; off += 4u) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4u; ++i) mul_tiles_bcast_scalar(cb_xfp, cb_inv, off + i, 0, i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 4u; ++i) pack_tile(i, cb_norm);
        tile_regs_release();
    }
    cb_pop_front(cb_xfp, 8);
    cb_pop_front(cb_inv, 1);
    cb_push_back(cb_norm, 8);
    cb_wait_front(cb_norm, 8);
    cb_wait_front(cb_w, 8);
    cb_wait_front(cb_cos, 2);
    cb_wait_front(cb_sin, 2);

    // 4a. Tiles 0..1: y = norm * w -> FP32 cb_tmp[0..1], then exact 64d partial RoPE -> BF16 cb_out[0..1]
    cb_reserve_back(cb_tmp, 2);
    reconfig_data_format(cb_norm, cb_w);
    pack_reconfig_data_format(cb_tmp);
    mul_init(cb_norm, cb_w);
    tile_regs_acquire();
    mul_tiles(cb_norm, cb_w, 0, 0, 0);
    mul_tiles(cb_norm, cb_w, 1, 1, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_tmp);
    pack_tile(1, cb_tmp);
    tile_regs_release();
    cb_push_back(cb_tmp, 2);
    cb_wait_front(cb_tmp, 2);

    cb_reserve_back(cb_out, 8);
    reconfig_data_format(cb_tmp, cb_cos);
    pack_reconfig_data_format(cb_out);
    tile_regs_acquire();
    mul_init(cb_tmp, cb_cos);
    mul_tiles(cb_tmp, cb_cos, 0, 0, 0); // x0 * cos0
    mul_tiles(cb_tmp, cb_cos, 1, 1, 2); // x1 * cos1
    mul_init(cb_tmp, cb_sin);
    mul_tiles(cb_tmp, cb_sin, 1, 0, 1); // x1 * sin0
    mul_tiles(cb_tmp, cb_sin, 0, 1, 3); // x0 * sin1
    sub_binary_tile_init();
    sub_binary_tile(0, 1, 0);           // out0 = x0*cos0 - x1*sin0
    add_binary_tile_init();
    add_binary_tile(2, 3, 2);           // out1 = x1*cos1 + x0*sin1
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    pack_tile(2, cb_out);
    tile_regs_release();
    cb_pop_front(cb_tmp, 2);
    cb_pop_front(cb_cos, 2);
    cb_pop_front(cb_sin, 2);

    // 4b. Tiles 2..7 (pass-through dims 64..255): norm * w -> BF16 cb_out[2..7]
    reconfig_data_format(cb_norm, cb_w);
    pack_reconfig_data_format(cb_out);
    mul_init(cb_norm, cb_w);
    tile_regs_acquire();
    mul_tiles(cb_norm, cb_w, 2, 2, 0);
    mul_tiles(cb_norm, cb_w, 3, 3, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    pack_tile(1, cb_out);
    tile_regs_release();

    tile_regs_acquire();
    for (uint32_t i = 0; i < 4u; ++i) mul_tiles(cb_norm, cb_w, 4u + i, 4u + i, i);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < 4u; ++i) pack_tile(i, cb_out);
    tile_regs_release();

    cb_pop_front(cb_norm, 8);
    cb_pop_front(cb_w, 8);
    cb_push_back(cb_out, 8);
}
"""

_PUP_DEC_ATTN_PREP_WRITER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto qd_args = TensorAccessorArgs<0>();
    const uint32_t c         = get_arg_val<uint32_t>(0);
    const uint32_t qd_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t k_sh_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t sem0_id   = get_common_arg_val<uint32_t>(2);
    const uint32_t c0_x      = get_common_arg_val<uint32_t>(3);
    const uint32_t c0_y      = get_common_arg_val<uint32_t>(4);

    constexpr uint32_t cb_wscr = tt::CBIndex::c_10;
    constexpr uint32_t cb_out  = tt::CBIndex::c_16;
    constexpr uint32_t bf16_tb = 2048;
    constexpr uint32_t head_b  = 8u * bf16_tb;

    cb_wait_front(cb_out, 8);
    uint32_t op = get_read_ptr(cb_out);

    if (c == 4u) {
        noc_async_write(op, get_noc_addr(c0_x, c0_y, k_sh_addr), head_b);
        noc_async_write_barrier();
        cb_pop_front(cb_out, 8);
        return;
    }

    uint32_t scr_addr  = get_write_ptr(cb_wscr);
    uint32_t sem0_addr = get_semaphore(sem0_id);
    volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem0_addr);

    if (c > 0u) {
        noc_async_write(op, get_noc_addr(c0_x, c0_y, scr_addr + (c - 1u) * head_b), head_b);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(c0_x, c0_y, sem0_addr), 1u);
        cb_pop_front(cb_out, 8);
        return;
    }

    // Core 0: wait for Q heads 1..3, pack their row-0 into rows 1..3 of our 8 tiles, write q_dram!
    noc_semaphore_wait(sem0, 3u);
    noc_semaphore_set(sem0, 0u);
    for (uint32_t h = 1u; h < 4u; ++h) {
        uint32_t src_head = scr_addr + (h - 1u) * head_b;
        uint32_t dst_f0 = h * 8u;
        uint32_t dst_f1 = 128u + h * 8u;
        for (uint32_t t = 0; t < 8u; ++t) {
            const uint32_t* st = reinterpret_cast<const uint32_t*>(src_head + t * bf16_tb);
            uint32_t* dt       = reinterpret_cast<uint32_t*>(op + t * bf16_tb);
            for (uint32_t i = 0; i < 8u; ++i) dt[dst_f0 + i] = st[i];
            for (uint32_t i = 0; i < 8u; ++i) dt[dst_f1 + i] = st[128u + i];
        }
    }
    const auto qd_acc = TensorAccessor(qd_args, qd_addr, bf16_tb);
    for (uint32_t t = 0; t < 8u; ++t) noc_async_write_tile(t, qd_acc, op + t * bf16_tb);
    noc_async_write_barrier();
    cb_pop_front(cb_out, 8);
}
"""

_PUP_DEC_ATTN_GATE_READER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto ao_args  = TensorAccessorArgs<0>();
    constexpr auto qkv_args = TensorAccessorArgs<ao_args.next_compile_time_args_offset()>();

    const uint32_t c    = get_arg_val<uint32_t>(0);
    const uint32_t h    = c >> 1;
    const uint32_t half = c & 1u;
    const uint32_t ao_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t qkv_addr = get_common_arg_val<uint32_t>(1);

    constexpr uint32_t cb_a = tt::CBIndex::c_0;
    constexpr uint32_t cb_g = tt::CBIndex::c_1;
    constexpr uint32_t bf16_tb = 2048;
    const auto ao_acc  = TensorAccessor(ao_args,  ao_addr,  bf16_tb);
    const auto qkv_acc = TensorAccessor(qkv_args, qkv_addr, bf16_tb);

    cb_reserve_back(cb_a, 4);
    cb_reserve_back(cb_g, 4);
    uint32_t ap = get_write_ptr(cb_a);
    uint32_t gp = get_write_ptr(cb_g);
    for (uint32_t t = 0; t < 4; ++t) {
        noc_async_read_tile(half * 4u + t,        ao_acc,  ap + t * bf16_tb);
        noc_async_read_tile(32u + c * 4u + t,     qkv_acc, gp + t * bf16_tb);
    }
    noc_async_read_barrier();

    // Move row h (h in 0..3) of each sdpa_o tile into row 0 (and zero rows 1..31) so it aligns with gate row 0
    if (h > 0) {
        uint32_t off0 = h * 16u;
        uint32_t off1 = 256u + h * 16u;
        for (uint32_t t = 0; t < 4; ++t) {
            uint16_t* tile = reinterpret_cast<uint16_t*>(ap + t * bf16_tb);
            for (uint32_t i = 0; i < 16; ++i) tile[i] = tile[off0 + i];
            for (uint32_t i = 0; i < 16; ++i) tile[256u + i] = tile[off1 + i];
        }
    }
    for (uint32_t t = 0; t < 4; ++t) {
        uint16_t* tile = reinterpret_cast<uint16_t*>(ap + t * bf16_tb);
        for (uint32_t r = 1; r < 16; ++r) {
            for (uint32_t i = 0; i < 16; ++i) {
                tile[r * 16u + i] = 0u;
                tile[256u + r * 16u + i] = 0u;
            }
        }
        uint32_t* bot = reinterpret_cast<uint32_t*>(tile + 512u);
        for (uint32_t i = 0; i < 256u; ++i) bot[i] = 0u;
    }
    cb_push_back(cb_a, 4);
    cb_push_back(cb_g, 4);
}
"""

_PUP_DEC_ATTN_GATE_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t cb_a   = tt::CBIndex::c_0;
    constexpr uint32_t cb_g   = tt::CBIndex::c_1;
    constexpr uint32_t cb_sig = tt::CBIndex::c_2;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    compute_kernel_hw_startup(cb_g, cb_a, cb_sig);
    cb_wait_front(cb_g, 4);
    cb_reserve_back(cb_sig, 4);
    reconfig_data_format_srca(cb_g);
    pack_reconfig_data_format(cb_sig);
    copy_init(cb_g);
    tile_regs_acquire();
    for (uint32_t i = 0; i < 4; ++i) copy_tile(cb_g, i, i);
    sigmoid_tile_init<false>();
    for (uint32_t i = 0; i < 4; ++i) sigmoid_tile<VectorMode::R, false>(i);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < 4; ++i) pack_tile(i, cb_sig);
    tile_regs_release();
    cb_pop_front(cb_g, 4);
    cb_push_back(cb_sig, 4);

    cb_wait_front(cb_a, 4);
    cb_wait_front(cb_sig, 4);
    cb_reserve_back(cb_out, 4);
    reconfig_data_format(cb_a, cb_sig);
    pack_reconfig_data_format(cb_out);
    mul_init(cb_a, cb_sig);
    tile_regs_acquire();
    for (uint32_t i = 0; i < 4; ++i) mul_tiles(cb_a, cb_sig, i, i, i);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < 4; ++i) pack_tile(i, cb_out);
    tile_regs_release();
    cb_pop_front(cb_a, 4);
    cb_pop_front(cb_sig, 4);
    cb_push_back(cb_out, 4);
}
"""

_PUP_DEC_ATTN_GATE_WRITER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t bf16_tb = 2048;

    cb_wait_front(cb_out, 4);
    noc_async_write(get_read_ptr(cb_out), get_noc_addr(my_x[0], my_y[0], out_addr), 4u * bf16_tb);
    noc_async_write_barrier();
    cb_pop_front(cb_out, 4);
}
"""

_PUP_DEC_ARGMAX_READER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE int32_t bf16_to_ord(uint16_t u) {
    return (u & 0x8000u) ? int32_t(~(u & 0x7fffu)) : int32_t(u);
}

void kernel_main() {
    constexpr uint32_t tpc         = get_compile_time_arg_val(0); // 61 (8c quarter or 16c half)
    constexpr uint32_t part_cols   = get_compile_time_arg_val(1); // 15616 or 31232
    constexpr uint32_t vocab_local = get_compile_time_arg_val(2); // 62080
    constexpr uint32_t n_cores     = get_compile_time_arg_val(3); // 8 or 16
    constexpr uint32_t col_base    = get_compile_time_arg_val(4); // 0, 15616, 31232, 46848
    constexpr uint32_t has_prev    = get_compile_time_arg_val(5); // 0 or 1
    constexpr uint32_t has_lg1     = get_compile_time_arg_val(6); // 0 or 1
    constexpr auto val_args  = TensorAccessorArgs<7>();
    constexpr auto idx_args  = TensorAccessorArgs<val_args.next_compile_time_args_offset()>();
    constexpr auto pval_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr auto pidx_args = TensorAccessorArgs<pval_args.next_compile_time_args_offset()>();

    const uint32_t k        = get_arg_val<uint32_t>(0);
    const uint32_t lg0_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t lg1_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t val_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t sem0_id  = get_common_arg_val<uint32_t>(4);
    const uint32_t c0_x     = get_common_arg_val<uint32_t>(5);
    const uint32_t c0_y     = get_common_arg_val<uint32_t>(6);
    const uint32_t card_off = get_common_arg_val<uint32_t>(7);
    const uint32_t pv_addr  = get_common_arg_val<uint32_t>(8);
    const uint32_t pi_addr  = get_common_arg_val<uint32_t>(9);

    constexpr uint32_t cb_scr = tt::CBIndex::c_0;
    constexpr uint32_t bf16_tb = 2048;
    uint32_t scr_addr = get_write_ptr(cb_scr);
    uint32_t sem0_addr = get_semaphore(sem0_id);
    volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem0_addr);

    int32_t  best_ord = -2147483647 - 1;
    uint32_t best_col = 0u;
    uint32_t best_u16 = 0xff80u; // -inf bf16

    auto check_u16 = [&](uint16_t u, uint32_t col) {
        if ((u & 0x7fffu) > 0x7f80u) return;
        int32_t o = bf16_to_ord(u);
        if (o > best_ord || (o == best_ord && col < best_col)) {
            best_ord = o; best_col = col; best_u16 = u;
        }
    };

    auto scan_half = [&](uint32_t base_addr, uint32_t col_start) {
        for (uint32_t t = 0; t < tpc; ++t) {
            uint32_t tc0 = col_start + t * 32u;
            if (tc0 >= vocab_local) break;
            if (tc0 + 32u <= vocab_local) {
                const uint32_t* f0 = reinterpret_cast<const uint32_t*>(base_addr + t * bf16_tb);
                const uint32_t* f1 = f0 + 128u;
                for (uint32_t i = 0; i < 8u; ++i) {
                    uint32_t p = f0[i];
                    check_u16(uint16_t(p & 0xffffu), tc0 + 2u * i);
                    check_u16(uint16_t(p >> 16),     tc0 + 2u * i + 1u);
                }
                for (uint32_t i = 0; i < 8u; ++i) {
                    uint32_t p = f1[i];
                    check_u16(uint16_t(p & 0xffffu), tc0 + 16u + 2u * i);
                    check_u16(uint16_t(p >> 16),     tc0 + 16u + 2u * i + 1u);
                }
            } else {
                const uint16_t* tile = reinterpret_cast<const uint16_t*>(base_addr + t * bf16_tb);
                for (uint32_t i = 0; i < 16u; ++i) {
                    uint32_t col = tc0 + i;
                    if (col >= vocab_local) break;
                    check_u16(tile[i], col);
                }
                for (uint32_t i = 0; i < 16u; ++i) {
                    uint32_t col = tc0 + 16u + i;
                    if (col >= vocab_local) break;
                    check_u16(tile[256u + i], col);
                }
            }
        }
    };

    scan_half(lg0_addr, col_base + k * tpc * 32u);
    if constexpr (has_lg1 != 0u) {
        scan_half(lg1_addr, col_base + part_cols + k * tpc * 32u);
    }

    volatile tt_l1_ptr uint32_t* my_pkt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_addr + 512u);
    my_pkt[0] = uint32_t(best_ord);
    my_pkt[1] = best_col;
    my_pkt[2] = best_u16;
    noc_async_write(scr_addr + 512u, get_noc_addr(c0_x, c0_y, scr_addr + k * 16u), 12u);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(c0_x, c0_y, sem0_addr), 1u);

    if (k == 0) {
        noc_semaphore_wait(sem0, n_cores);
        noc_semaphore_set(sem0, 0u);
        volatile tt_l1_ptr uint32_t* slots = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_addr);
        int32_t  g_ord = -2147483647 - 1;
        uint32_t g_col = 0u;
        uint32_t g_u16 = 0xff80u;
        if constexpr (has_prev != 0u) {
            const auto pval_acc = TensorAccessor(pval_args, pv_addr, 2u);
            const auto pidx_acc = TensorAccessor(pidx_args, pi_addr, 4u);
            noc_async_read_page(0u, pval_acc, scr_addr + 1152u);
            noc_async_read_page(0u, pidx_acc, scr_addr + 1216u);
            noc_async_read_barrier();
            uint16_t pu = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr_addr + 1152u);
            uint32_t pg = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_addr + 1216u);
            g_ord = bf16_to_ord(pu);
            g_col = pg - card_off;
            g_u16 = pu;
        }
        for (uint32_t j = 0; j < n_cores; ++j) {
            int32_t  o = int32_t(slots[j * 4u + 0u]);
            uint32_t c = slots[j * 4u + 1u];
            uint32_t u = slots[j * 4u + 2u];
            if (o > g_ord || (o == g_ord && c < g_col)) {
                g_ord = o; g_col = c; g_u16 = u;
            }
        }
        *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr_addr + 1024u) = uint16_t(g_u16);
        *reinterpret_cast<volatile tt_l1_ptr int32_t*>(scr_addr + 1088u)  = int32_t(card_off + g_col);
        const auto val_acc = TensorAccessor(val_args, val_addr, 2u);
        const auto idx_acc = TensorAccessor(idx_args, idx_addr, 4u);
        noc_async_write_page(0u, val_acc, scr_addr + 1024u);
        noc_async_write_page(0u, idx_acc, scr_addr + 1088u);
        noc_async_write_barrier();
    }
}
"""

_PUP_DEC_ARGMAX_PAIR_READER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE int32_t bf16_to_ord(uint16_t u) {
    return (u & 0x8000u) ? int32_t(~(u & 0x7fffu)) : int32_t(u);
}

void kernel_main() {
    constexpr uint32_t tpc         = get_compile_time_arg_val(0);
    constexpr uint32_t part_cols   = get_compile_time_arg_val(1);
    constexpr uint32_t vocab_local = get_compile_time_arg_val(2);
    constexpr uint32_t n_cores     = get_compile_time_arg_val(3);
    constexpr uint32_t n_rows      = get_compile_time_arg_val(4);
    constexpr uint32_t col_base    = get_compile_time_arg_val(5);
    constexpr uint32_t has_prev    = get_compile_time_arg_val(6);
    constexpr uint32_t has_lg1     = get_compile_time_arg_val(7);
    constexpr auto pair_args = TensorAccessorArgs<8>();
    constexpr auto prev_args = TensorAccessorArgs<pair_args.next_compile_time_args_offset()>();

    const uint32_t k         = get_arg_val<uint32_t>(0);
    const uint32_t lg0_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t lg1_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t pair_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t sem0_id   = get_common_arg_val<uint32_t>(3);
    const uint32_t c0_x      = get_common_arg_val<uint32_t>(4);
    const uint32_t c0_y      = get_common_arg_val<uint32_t>(5);
    const uint32_t card_off  = get_common_arg_val<uint32_t>(6);
    const uint32_t prev_addr = get_common_arg_val<uint32_t>(7);

    constexpr uint32_t cb_scr = tt::CBIndex::c_0;
    constexpr uint32_t bf16_tb = 2048;
    constexpr uint32_t pkt_u32 = ((n_rows * 2u + 3u) & ~3u);
    constexpr uint32_t pkt_bytes = pkt_u32 * 4u;
    uint32_t scr_addr = get_write_ptr(cb_scr);
    uint32_t sem0_addr = get_semaphore(sem0_id);
    volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem0_addr);

    int32_t  best_ord[32];
    uint32_t best_col[32];
    for (uint32_t r = 0; r < n_rows; ++r) {
        best_ord[r] = -2147483647 - 1;
        best_col[r] = 0u;
    }

    auto scan_slice = [&](uint32_t base_addr, uint32_t col_start) {
        for (uint32_t t = 0; t < tpc; ++t) {
            uint32_t tc0 = col_start + t * 32u;
            if (tc0 >= vocab_local) break;
            if (tc0 + 32u <= vocab_local) {
                const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(base_addr + t * bf16_tb);
                for (uint32_t r = 0; r < n_rows; ++r) {
                    int32_t bo = best_ord[r];
                    uint32_t bc = best_col[r];
                    uint32_t rb_u32 = (r < 16u) ? (r * 8u) : (256u + (r - 16u) * 8u);
                    const uint32_t* f0 = tile_u32 + rb_u32;
                    const uint32_t* f1 = tile_u32 + 128u + rb_u32;
                    for (uint32_t i = 0; i < 8u; ++i) {
                        uint32_t p = f0[i];
                        uint16_t u0 = uint16_t(p & 0xffffu);
                        if ((u0 & 0x7fffu) <= 0x7f80u) {
                            int32_t o = bf16_to_ord(u0);
                            uint32_t c = tc0 + 2u * i;
                            if (o > bo || (o == bo && c < bc)) { bo = o; bc = c; }
                        }
                        uint16_t u1 = uint16_t(p >> 16);
                        if ((u1 & 0x7fffu) <= 0x7f80u) {
                            int32_t o = bf16_to_ord(u1);
                            uint32_t c = tc0 + 2u * i + 1u;
                            if (o > bo || (o == bo && c < bc)) { bo = o; bc = c; }
                        }
                    }
                    for (uint32_t i = 0; i < 8u; ++i) {
                        uint32_t p = f1[i];
                        uint16_t u0 = uint16_t(p & 0xffffu);
                        if ((u0 & 0x7fffu) <= 0x7f80u) {
                            int32_t o = bf16_to_ord(u0);
                            uint32_t c = tc0 + 16u + 2u * i;
                            if (o > bo || (o == bo && c < bc)) { bo = o; bc = c; }
                        }
                        uint16_t u1 = uint16_t(p >> 16);
                        if ((u1 & 0x7fffu) <= 0x7f80u) {
                            int32_t o = bf16_to_ord(u1);
                            uint32_t c = tc0 + 16u + 2u * i + 1u;
                            if (o > bo || (o == bo && c < bc)) { bo = o; bc = c; }
                        }
                    }
                    best_ord[r] = bo;
                    best_col[r] = bc;
                }
            } else {
                const uint16_t* tile = reinterpret_cast<const uint16_t*>(base_addr + t * bf16_tb);
                for (uint32_t r = 0; r < n_rows; ++r) {
                    int32_t bo = best_ord[r];
                    uint32_t bc = best_col[r];
                    uint32_t r0 = (r < 16u) ? (r * 16u) : (512u + (r - 16u) * 16u);
                    for (uint32_t i = 0; i < 16u; ++i) {
                        uint32_t c = tc0 + i;
                        if (c >= vocab_local) break;
                        uint16_t u = tile[r0 + i];
                        if ((u & 0x7fffu) <= 0x7f80u) {
                            int32_t o = bf16_to_ord(u);
                            if (o > bo || (o == bo && c < bc)) { bo = o; bc = c; }
                        }
                    }
                    for (uint32_t i = 0; i < 16u; ++i) {
                        uint32_t c = tc0 + 16u + i;
                        if (c >= vocab_local) break;
                        uint16_t u = tile[256u + r0 + i];
                        if ((u & 0x7fffu) <= 0x7f80u) {
                            int32_t o = bf16_to_ord(u);
                            if (o > bo || (o == bo && c < bc)) { bo = o; bc = c; }
                        }
                    }
                    best_ord[r] = bo;
                    best_col[r] = bc;
                }
            }
        }
    };

    scan_slice(lg0_addr, col_base + k * tpc * 32u);
    if constexpr (has_lg1 != 0u) {
        scan_slice(lg1_addr, col_base + part_cols + k * tpc * 32u);
    }

    uint32_t my_off = scr_addr + 4096u;
    volatile tt_l1_ptr uint32_t* my_pkt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(my_off);
    for (uint32_t r = 0; r < n_rows; ++r) {
        my_pkt[r * 2u + 0u] = uint32_t(best_ord[r]);
        my_pkt[r * 2u + 1u] = best_col[r];
    }
    noc_async_write(my_off, get_noc_addr(c0_x, c0_y, scr_addr + k * pkt_bytes), pkt_bytes);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(c0_x, c0_y, sem0_addr), 1u);

    if (k == 0u) {
        noc_semaphore_wait(sem0, n_cores);
        noc_semaphore_set(sem0, 0u);
        volatile tt_l1_ptr uint32_t* slots = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_addr);
        uint32_t prev_off = scr_addr + 4608u;
        volatile tt_l1_ptr uint32_t* prev_pkt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(prev_off);
        if constexpr (has_prev != 0u) {
            const auto prev_acc = TensorAccessor(prev_args, prev_addr, 16u);
            for (uint32_t r = 0; r < n_rows; ++r) {
                noc_async_read_page(r, prev_acc, prev_off + r * 16u);
            }
            noc_async_read_barrier();
        }
        uint32_t out_off = scr_addr + 5120u;
        volatile tt_l1_ptr uint32_t* out_pkt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_off);
        const auto pair_acc = TensorAccessor(pair_args, pair_addr, 16u);
        for (uint32_t r = 0; r < n_rows; ++r) {
            int32_t  g_ord = -2147483647 - 1;
            uint32_t g_col = 0u;
            if constexpr (has_prev != 0u) {
                g_ord = int32_t(prev_pkt[r * 4u + 0u]);
                g_col = prev_pkt[r * 4u + 1u] - card_off;
            }
            for (uint32_t j = 0; j < n_cores; ++j) {
                int32_t  o = int32_t(slots[j * pkt_u32 + r * 2u + 0u]);
                uint32_t c = slots[j * pkt_u32 + r * 2u + 1u];
                if (o > g_ord || (o == g_ord && c < g_col)) {
                    g_ord = o; g_col = c;
                }
            }
            out_pkt[r * 4u + 0u] = uint32_t(g_ord);
            out_pkt[r * 4u + 1u] = card_off + g_col;
            out_pkt[r * 4u + 2u] = 0u;
            out_pkt[r * 4u + 3u] = 0u;
            noc_async_write_page(r, pair_acc, out_off + r * 16u);
        }
        noc_async_write_barrier();
    }
}
"""

_PUP_SELECT_TP_WINNER_READER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t tp             = get_compile_time_arg_val(0);
    constexpr uint32_t n_rows         = get_compile_time_arg_val(1);
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(2);
    constexpr auto gath_args = TensorAccessorArgs<3>();
    constexpr auto out_args  = TensorAccessorArgs<gath_args.next_compile_time_args_offset()>();

    const uint32_t gath_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr  = get_common_arg_val<uint32_t>(1);

    constexpr uint32_t cb_scr = tt::CBIndex::c_0;
    uint32_t scr_addr = get_write_ptr(cb_scr);
    const auto gath_acc = TensorAccessor(gath_args, gath_addr, 16u);
    const auto out_acc  = TensorAccessor(out_args,  out_addr,  out_page_bytes);

    uint32_t n_pages = tp * n_rows;
    for (uint32_t p = 0; p < n_pages; ++p) {
        noc_async_read_page(p, gath_acc, scr_addr + p * 16u);
    }
    noc_async_read_barrier();

    volatile tt_l1_ptr uint32_t* in_u32  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_addr);
    uint32_t out_off = scr_addr + 2048u;
    volatile tt_l1_ptr uint32_t* out_u32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_off);
    for (uint32_t r = 0; r < n_rows; ++r) {
        int32_t  best_o = -2147483647 - 1;
        uint32_t best_i = 0u;
        for (uint32_t c = 0; c < tp; ++c) {
            uint32_t base = (c * n_rows + r) * 4u;
            int32_t  o   = int32_t(in_u32[base + 0u]);
            uint32_t idx = in_u32[base + 1u];
            if (o > best_o || (o == best_o && idx < best_i)) {
                best_o = o;
                best_i = idx;
            }
        }
        out_u32[r] = best_i;
    }
    noc_async_write_page(0u, out_acc, out_off);
    noc_async_write_barrier();
}
"""

_PUP_NOOP_COMPUTE_CPP = r"""
#include "api/compute/compute_kernel_api.h"
void kernel_main() {}
"""

_PUP_ATTN_PREP_TREE_READER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto qkv_args = TensorAccessorArgs<0>();
    constexpr auto qn_args  = TensorAccessorArgs<qkv_args.next_compile_time_args_offset()>();
    constexpr auto kn_args  = TensorAccessorArgs<qn_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<kn_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto kc_args  = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
    constexpr auto vc_args  = TensorAccessorArgs<kc_args.next_compile_time_args_offset()>();

    const uint32_t c = get_arg_val<uint32_t>(0);
    constexpr uint32_t bf16_tb = 2048;
    constexpr uint32_t f32_tb  = 4096;
    const auto qkv_acc = TensorAccessor(qkv_args, get_common_arg_val<uint32_t>(0), bf16_tb);
    const auto qn_acc  = TensorAccessor(qn_args,  get_common_arg_val<uint32_t>(1), bf16_tb);
    const auto kn_acc  = TensorAccessor(kn_args,  get_common_arg_val<uint32_t>(2), bf16_tb);
    const auto cos_acc = TensorAccessor(cos_args, get_common_arg_val<uint32_t>(3), bf16_tb);
    const auto sin_acc = TensorAccessor(sin_args, get_common_arg_val<uint32_t>(4), bf16_tb);
    const auto kc_acc  = TensorAccessor(kc_args,  get_common_arg_val<uint32_t>(5), f32_tb);
    const auto vc_acc  = TensorAccessor(vc_args,  get_common_arg_val<uint32_t>(6), bf16_tb);
    const uint32_t kv_slot_tile = get_common_arg_val<uint32_t>(7);

    constexpr uint32_t cb_x    = tt::CBIndex::c_0;
    constexpr uint32_t cb_w    = tt::CBIndex::c_1;
    constexpr uint32_t cb_cos  = tt::CBIndex::c_2;
    constexpr uint32_t cb_sin  = tt::CBIndex::c_3;
    constexpr uint32_t cb_sc1  = tt::CBIndex::c_4;
    constexpr uint32_t cb_wscr = tt::CBIndex::c_10;

    cb_reserve_back(cb_x, 8);
    cb_reserve_back(cb_w, 8);
    cb_reserve_back(cb_cos, 2);
    cb_reserve_back(cb_sin, 2);
    cb_reserve_back(cb_sc1, 1);

    uint32_t xp = get_write_ptr(cb_x);
    uint32_t wp = get_write_ptr(cb_w);
    uint32_t cp = get_write_ptr(cb_cos);
    uint32_t sp = get_write_ptr(cb_sin);
    uint32_t vp = get_write_ptr(cb_wscr);
    uint32_t x_base = (c < 4u) ? (c * 8u) : 64u;
    for (uint32_t t = 0; t < 8u; ++t) {
        noc_async_read_tile(x_base + t, qkv_acc, xp + t * bf16_tb);
        if (c < 4u) noc_async_read_tile(t, qn_acc, wp + t * bf16_tb);
        else        noc_async_read_tile(t, kn_acc, wp + t * bf16_tb);
    }
    noc_async_read_tile(0u, cos_acc, cp);
    noc_async_read_tile(1u, cos_acc, cp + bf16_tb);
    noc_async_read_tile(0u, sin_acc, sp);
    noc_async_read_tile(1u, sin_acc, sp + bf16_tb);
    noc_async_read_tile(1u, kc_acc,  get_write_ptr(cb_sc1));
    if (c == 0u) {
        for (uint32_t t = 0; t < 8u; ++t) noc_async_read_tile(72u + t, qkv_acc, vp + t * bf16_tb);
    }
    noc_async_read_barrier();
    cb_push_back(cb_x, 8);
    cb_push_back(cb_w, 8);
    cb_push_back(cb_cos, 2);
    cb_push_back(cb_sin, 2);
    cb_push_back(cb_sc1, 1);
    if (c == 0u) {
        for (uint32_t t = 0; t < 8u; ++t) noc_async_write_tile(kv_slot_tile * 8u + t, vc_acc, vp + t * bf16_tb);
        noc_async_write_barrier();
    }
}
"""

_PUP_ATTN_PREP_TREE_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t cb_x    = tt::CBIndex::c_0;
    constexpr uint32_t cb_w    = tt::CBIndex::c_1;
    constexpr uint32_t cb_cos  = tt::CBIndex::c_2;
    constexpr uint32_t cb_sin  = tt::CBIndex::c_3;
    constexpr uint32_t cb_sc1  = tt::CBIndex::c_4;
    constexpr uint32_t cb_xfp  = tt::CBIndex::c_5;
    constexpr uint32_t cb_red1 = tt::CBIndex::c_6;
    constexpr uint32_t cb_inv  = tt::CBIndex::c_7;
    constexpr uint32_t cb_norm = tt::CBIndex::c_8;
    constexpr uint32_t cb_tmp  = tt::CBIndex::c_9;
    constexpr uint32_t cb_out  = tt::CBIndex::c_16;
    constexpr uint32_t INV_256_BITS = 0x3b800000u;
    constexpr uint32_t EPS_1E6_BITS = 0x358637bdu;

    compute_kernel_hw_startup(cb_x, cb_w, cb_xfp);
    cb_wait_front(cb_x, 8);
    cb_wait_front(cb_sc1, 1);

    reconfig_data_format_srca(cb_x);
    cb_reserve_back(cb_xfp, 8);
    cb_reserve_back(cb_red1, 1);
    PACK((llk_pack_reconfig_l1_acc(0)));
    for (uint32_t off = 0; off < 8u; off += 4u) {
        copy_init(cb_x);
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4u; ++i) copy_tile(cb_x, off + i, i);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_xfp);
        for (uint32_t i = 0; i < 4u; ++i) pack_tile(i, cb_xfp);
        tile_regs_release();

        tile_regs_acquire();
        copy_init(cb_x);
        for (uint32_t i = 0; i < 4u; ++i) copy_tile(cb_x, off + i, i);
        mul_binary_tile_init();
        for (uint32_t i = 0; i < 4u; ++i) mul_binary_tile(i, i, i);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(2, 3, 2);
        add_binary_tile(0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_red1);
        if (off == 4u) PACK((llk_pack_reconfig_l1_acc(1)));
        pack_tile<true>(0, cb_red1, 0);
        PACK((llk_pack_reconfig_l1_acc(0)));
        tile_regs_release();
    }
    cb_pop_front(cb_x, 8);
    cb_push_back(cb_xfp, 8);
    cb_push_back(cb_red1, 1);
    cb_wait_front(cb_xfp, 8);
    cb_wait_front(cb_red1, 1);

    reconfig_data_format(cb_red1, cb_sc1);
    pack_reconfig_data_format(cb_inv);
    cb_reserve_back(cb_inv, 1);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red1, cb_sc1, cb_inv);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red1, cb_sc1, 0, 0, 0);
    reduce_uninit();
    binop_with_scalar_tile_init();
    mul_unary_tile(0, INV_256_BITS);
    add_unary_tile(0, EPS_1E6_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_inv);
    tile_regs_release();
    cb_pop_front(cb_red1, 1);
    cb_pop_front(cb_sc1, 1);
    cb_push_back(cb_inv, 1);
    cb_wait_front(cb_inv, 1);

    // 32-row per-row RMS scaling via mul_bcast_cols
    reconfig_data_format(cb_xfp, cb_inv);
    pack_reconfig_data_format(cb_norm);
    mul_bcast_cols_init(cb_xfp, cb_inv);
    cb_reserve_back(cb_norm, 8);
    for (uint32_t off = 0; off < 8u; off += 4u) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4u; ++i) mul_tiles_bcast_cols(cb_xfp, cb_inv, off + i, 0, i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 4u; ++i) pack_tile(i, cb_norm);
        tile_regs_release();
    }
    cb_pop_front(cb_xfp, 8);
    cb_pop_front(cb_inv, 1);
    cb_push_back(cb_norm, 8);
    cb_wait_front(cb_norm, 8);
    cb_wait_front(cb_w, 8);
    cb_wait_front(cb_cos, 2);
    cb_wait_front(cb_sin, 2);

    // Tiles 0..1: y = norm * w (row-broadcast) -> cb_tmp[0..1], then 64d partial RoPE with per-row cos/sin
    cb_reserve_back(cb_tmp, 2);
    reconfig_data_format(cb_norm, cb_w);
    pack_reconfig_data_format(cb_tmp);
    mul_bcast_rows_init(cb_norm, cb_w);
    tile_regs_acquire();
    mul_tiles_bcast_rows(cb_norm, cb_w, 0, 0, 0);
    mul_tiles_bcast_rows(cb_norm, cb_w, 1, 1, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_tmp);
    pack_tile(1, cb_tmp);
    tile_regs_release();
    cb_push_back(cb_tmp, 2);
    cb_wait_front(cb_tmp, 2);

    cb_reserve_back(cb_out, 8);
    reconfig_data_format(cb_tmp, cb_cos);
    pack_reconfig_data_format(cb_out);
    tile_regs_acquire();
    mul_init(cb_tmp, cb_cos);
    mul_tiles(cb_tmp, cb_cos, 0, 0, 0);
    mul_tiles(cb_tmp, cb_cos, 1, 1, 2);
    mul_init(cb_tmp, cb_sin);
    mul_tiles(cb_tmp, cb_sin, 1, 0, 1);
    mul_tiles(cb_tmp, cb_sin, 0, 1, 3);
    sub_binary_tile_init();
    sub_binary_tile(0, 1, 0);
    add_binary_tile_init();
    add_binary_tile(2, 3, 2);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    pack_tile(2, cb_out);
    tile_regs_release();
    cb_pop_front(cb_tmp, 2);
    cb_pop_front(cb_cos, 2);
    cb_pop_front(cb_sin, 2);

    reconfig_data_format(cb_norm, cb_w);
    pack_reconfig_data_format(cb_out);
    mul_bcast_rows_init(cb_norm, cb_w);
    tile_regs_acquire();
    mul_tiles_bcast_rows(cb_norm, cb_w, 2, 2, 0);
    mul_tiles_bcast_rows(cb_norm, cb_w, 3, 3, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    pack_tile(1, cb_out);
    tile_regs_release();

    tile_regs_acquire();
    for (uint32_t i = 0; i < 4u; ++i) mul_tiles_bcast_rows(cb_norm, cb_w, 4u + i, 4u + i, i);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < 4u; ++i) pack_tile(i, cb_out);
    tile_regs_release();

    cb_pop_front(cb_norm, 8);
    cb_pop_front(cb_w, 8);
    cb_push_back(cb_out, 8);
}
"""

_PUP_ATTN_PREP_TREE_WRITER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto qd_args = TensorAccessorArgs<0>();
    constexpr auto kc_args = TensorAccessorArgs<qd_args.next_compile_time_args_offset()>();
    const uint32_t c            = get_arg_val<uint32_t>(0);
    const uint32_t qd_addr      = get_common_arg_val<uint32_t>(0);
    const uint32_t kc_addr      = get_common_arg_val<uint32_t>(1);
    const uint32_t kv_slot_tile = get_common_arg_val<uint32_t>(2);

    constexpr uint32_t cb_out  = tt::CBIndex::c_16;
    constexpr uint32_t bf16_tb = 2048;
    cb_wait_front(cb_out, 8);
    uint32_t op = get_read_ptr(cb_out);
    if (c < 4u) {
        const auto qd_acc = TensorAccessor(qd_args, qd_addr, bf16_tb);
        for (uint32_t t = 0; t < 8u; ++t) noc_async_write_tile(c * 8u + t, qd_acc, op + t * bf16_tb);
    } else {
        const auto kc_acc = TensorAccessor(kc_args, kc_addr, bf16_tb);
        for (uint32_t t = 0; t < 8u; ++t) noc_async_write_tile(kv_slot_tile * 8u + t, kc_acc, op + t * bf16_tb);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, 8);
}
"""

_PUP_ATTN_GATE_TREE_READER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto ao_args  = TensorAccessorArgs<0>();
    constexpr auto qkv_args = TensorAccessorArgs<ao_args.next_compile_time_args_offset()>();
    const uint32_t c        = get_arg_val<uint32_t>(0);
    const uint32_t ao_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t qkv_addr = get_common_arg_val<uint32_t>(1);

    constexpr uint32_t cb_a = tt::CBIndex::c_0;
    constexpr uint32_t cb_g = tt::CBIndex::c_1;
    constexpr uint32_t bf16_tb = 2048;
    const auto ao_acc  = TensorAccessor(ao_args,  ao_addr,  bf16_tb);
    const auto qkv_acc = TensorAccessor(qkv_args, qkv_addr, bf16_tb);

    cb_reserve_back(cb_a, 4);
    cb_reserve_back(cb_g, 4);
    uint32_t ap = get_write_ptr(cb_a);
    uint32_t gp = get_write_ptr(cb_g);
    for (uint32_t t = 0; t < 4u; ++t) {
        noc_async_read_tile(c * 4u + t,       ao_acc,  ap + t * bf16_tb);
        noc_async_read_tile(32u + c * 4u + t, qkv_acc, gp + t * bf16_tb);
    }
    noc_async_read_barrier();
    cb_push_back(cb_a, 4);
    cb_push_back(cb_g, 4);
}
"""

_PUP_ATTN_GATE_TREE_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t cb_a   = tt::CBIndex::c_0;
    constexpr uint32_t cb_g   = tt::CBIndex::c_1;
    constexpr uint32_t cb_sig = tt::CBIndex::c_2;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    compute_kernel_hw_startup(cb_g, cb_a, cb_sig);
    cb_wait_front(cb_g, 4);
    cb_reserve_back(cb_sig, 4);
    reconfig_data_format_srca(cb_g);
    pack_reconfig_data_format(cb_sig);
    copy_init(cb_g);
    tile_regs_acquire();
    for (uint32_t i = 0; i < 4u; ++i) copy_tile(cb_g, i, i);
    sigmoid_tile_init<false>();
    for (uint32_t i = 0; i < 4u; ++i) sigmoid_tile<VectorMode::RC, false>(i);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < 4u; ++i) pack_tile(i, cb_sig);
    tile_regs_release();
    cb_pop_front(cb_g, 4);
    cb_push_back(cb_sig, 4);

    cb_wait_front(cb_a, 4);
    cb_wait_front(cb_sig, 4);
    cb_reserve_back(cb_out, 4);
    reconfig_data_format(cb_a, cb_sig);
    pack_reconfig_data_format(cb_out);
    mul_init(cb_a, cb_sig);
    tile_regs_acquire();
    for (uint32_t i = 0; i < 4u; ++i) mul_tiles(cb_a, cb_sig, i, i, i);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < 4u; ++i) pack_tile(i, cb_out);
    tile_regs_release();
    cb_pop_front(cb_a, 4);
    cb_pop_front(cb_sig, 4);
    cb_push_back(cb_out, 4);
}
"""

_PUP_KV_COMMIT_READER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE uint32_t kv_row_base_u32(uint32_t r) {
    return (r < 16u) ? (r * 8u) : (256u + (r - 16u) * 8u);
}

void kernel_main() {
    constexpr auto k_args    = TensorAccessorArgs<0>();
    constexpr auto v_args    = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto meta_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();

    const uint32_t c            = get_arg_val<uint32_t>(0); // 0 = K_cache, 1 = V_cache
    const uint32_t k_addr       = get_common_arg_val<uint32_t>(0);
    const uint32_t v_addr       = get_common_arg_val<uint32_t>(1);
    const uint32_t meta_addr    = get_common_arg_val<uint32_t>(2);
    const uint32_t kv_slot_tile = get_common_arg_val<uint32_t>(3);

    constexpr uint32_t cb_scr  = tt::CBIndex::c_0;
    constexpr uint32_t bf16_tb = 2048;
    constexpr uint32_t meta_pb = 64;
    const auto meta_acc = TensorAccessor(meta_args, meta_addr, meta_pb);

    uint32_t scr   = get_write_ptr(cb_scr);
    uint32_t src_b = scr;
    uint32_t d0_b  = scr + 8u * bf16_tb;
    uint32_t d1_b  = scr + 16u * bf16_tb;
    uint32_t m_b   = scr + 24u * bf16_tb;

    noc_async_read_page(0u, meta_acc, m_b);
    noc_async_read_barrier();
    const uint32_t* meta = reinterpret_cast<const uint32_t*>(m_b);
    const uint32_t cur_pos = meta[0];
    const uint32_t L       = meta[1];
    if (L == 0u) return;

    const auto kv_acc = (c == 0u) ? TensorAccessor(k_args, k_addr, bf16_tb)
                                  : TensorAccessor(v_args, v_addr, bf16_tb);
    const uint32_t t0 = cur_pos >> 5;
    const uint32_t t1 = (cur_pos + L - 1u) >> 5;
    for (uint32_t t = 0; t < 8u; ++t) {
        noc_async_read_tile(kv_slot_tile * 8u + t, kv_acc, src_b + t * bf16_tb);
        noc_async_read_tile(t0 * 8u + t,           kv_acc, d0_b  + t * bf16_tb);
        if (t1 != t0) noc_async_read_tile(t1 * 8u + t, kv_acc, d1_b + t * bf16_tb);
    }
    noc_async_read_barrier();

    for (uint32_t j = 0; j < L; ++j) {
        uint32_t sr = meta[2u + j];
        uint32_t dp = cur_pos + j;
        uint32_t dr = dp & 31u;
        uint32_t db = ((dp >> 5) == t0) ? d0_b : d1_b;
        uint32_t s_rb = kv_row_base_u32(sr);
        uint32_t d_rb = kv_row_base_u32(dr);
        for (uint32_t t = 0; t < 8u; ++t) {
            const uint32_t* st = reinterpret_cast<const uint32_t*>(src_b + t * bf16_tb);
            uint32_t* dt       = reinterpret_cast<uint32_t*>(db    + t * bf16_tb);
            for (uint32_t i = 0; i < 8u; ++i) dt[d_rb + i]        = st[s_rb + i];
            for (uint32_t i = 0; i < 8u; ++i) dt[d_rb + 128u + i] = st[s_rb + 128u + i];
        }
    }
    for (uint32_t t = 0; t < 8u; ++t) {
        noc_async_write_tile(t0 * 8u + t, kv_acc, d0_b + t * bf16_tb);
        if (t1 != t0) noc_async_write_tile(t1 * 8u + t, kv_acc, d1_b + t * bf16_tb);
    }
    noc_async_write_barrier();
}
"""

_PUP_MTP_TOPK_READER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE int32_t bf16_to_ord_tk(uint16_t u) {
    return (u & 0x8000u) ? int32_t(~(u & 0x7fffu)) : int32_t(u);
}

void kernel_main() {
    constexpr uint32_t tpc         = get_compile_time_arg_val(0);
    constexpr uint32_t vocab_local = get_compile_time_arg_val(1);
    constexpr uint32_t n_cores     = get_compile_time_arg_val(2);
    constexpr uint32_t n_rows      = get_compile_time_arg_val(3);
    constexpr uint32_t col_base    = get_compile_time_arg_val(4);
    constexpr uint32_t has_prev    = get_compile_time_arg_val(5);
    constexpr uint32_t K           = get_compile_time_arg_val(6);
    constexpr auto out_args  = TensorAccessorArgs<7>();
    constexpr auto prev_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    const uint32_t k         = get_arg_val<uint32_t>(0);
    const uint32_t lg_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t sem0_id   = get_common_arg_val<uint32_t>(2);
    const uint32_t c0_x      = get_common_arg_val<uint32_t>(3);
    const uint32_t c0_y      = get_common_arg_val<uint32_t>(4);
    const uint32_t card_off  = get_common_arg_val<uint32_t>(5);
    const uint32_t prev_addr = get_common_arg_val<uint32_t>(6);

    constexpr uint32_t cb_scr    = tt::CBIndex::c_0;
    constexpr uint32_t bf16_tb   = 2048;
    constexpr uint32_t row_u32   = K * 2u;
    constexpr uint32_t row_bytes = row_u32 * 4u;
    constexpr uint32_t pkt_u32   = n_rows * row_u32;
    constexpr uint32_t pkt_bytes = pkt_u32 * 4u;
    uint32_t scr_addr  = get_write_ptr(cb_scr);
    uint32_t sem0_addr = get_semaphore(sem0_id);
    volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem0_addr);

    int32_t  t_ord[16][12];
    uint16_t t_u16[16][12];
    uint32_t t_col[16][12];
    for (uint32_t r = 0; r < n_rows; ++r) {
        for (uint32_t j = 0; j < K; ++j) {
            t_ord[r][j] = -2147483647 - 1;
            t_u16[r][j] = 0xff80u;
            t_col[r][j] = 0u;
        }
    }

    auto insert_cand = [&](uint32_t r, uint16_t u, uint32_t c) {
        if ((u & 0x7fffu) > 0x7f80u) return;
        int32_t o = bf16_to_ord_tk(u);
        if (o < t_ord[r][K - 1u] || (o == t_ord[r][K - 1u] && c >= t_col[r][K - 1u])) return;
        uint32_t pos = K - 1u;
        while (pos > 0u && (o > t_ord[r][pos - 1u] || (o == t_ord[r][pos - 1u] && c < t_col[r][pos - 1u]))) {
            t_ord[r][pos] = t_ord[r][pos - 1u];
            t_u16[r][pos] = t_u16[r][pos - 1u];
            t_col[r][pos] = t_col[r][pos - 1u];
            --pos;
        }
        t_ord[r][pos] = o;
        t_u16[r][pos] = u;
        t_col[r][pos] = c;
    };

    const uint32_t col_start = col_base + k * tpc * 32u;
    for (uint32_t t = 0; t < tpc; ++t) {
        uint32_t tc0 = col_start + t * 32u;
        if (tc0 >= vocab_local) break;
        const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(lg_addr + t * bf16_tb);
        if (tc0 + 32u <= vocab_local) {
            for (uint32_t r = 0; r < n_rows; ++r) {
                uint32_t rb = (r < 16u) ? (r * 8u) : (256u + (r - 16u) * 8u);
                const uint32_t* f0 = tile_u32 + rb;
                const uint32_t* f1 = tile_u32 + 128u + rb;
                for (uint32_t i = 0; i < 8u; ++i) {
                    uint32_t p = f0[i];
                    insert_cand(r, uint16_t(p & 0xffffu), tc0 + 2u * i);
                    insert_cand(r, uint16_t(p >> 16),     tc0 + 2u * i + 1u);
                }
                for (uint32_t i = 0; i < 8u; ++i) {
                    uint32_t p = f1[i];
                    insert_cand(r, uint16_t(p & 0xffffu), tc0 + 16u + 2u * i);
                    insert_cand(r, uint16_t(p >> 16),     tc0 + 16u + 2u * i + 1u);
                }
            }
        } else {
            const uint16_t* tile = reinterpret_cast<const uint16_t*>(lg_addr + t * bf16_tb);
            for (uint32_t r = 0; r < n_rows; ++r) {
                uint32_t r0 = (r < 16u) ? (r * 16u) : (512u + (r - 16u) * 16u);
                for (uint32_t i = 0; i < 16u; ++i) {
                    uint32_t c = tc0 + i;
                    if (c >= vocab_local) break;
                    insert_cand(r, tile[r0 + i], c);
                }
                for (uint32_t i = 0; i < 16u; ++i) {
                    uint32_t c = tc0 + 16u + i;
                    if (c >= vocab_local) break;
                    insert_cand(r, tile[256u + r0 + i], c);
                }
            }
        }
    }

    uint32_t my_off = scr_addr + n_cores * pkt_bytes;
    volatile tt_l1_ptr uint32_t* my_pkt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(my_off);
    for (uint32_t r = 0; r < n_rows; ++r) {
        for (uint32_t j = 0; j < K; ++j) {
            my_pkt[r * row_u32 + j * 2u + 0u] = uint32_t(t_u16[r][j]);
            my_pkt[r * row_u32 + j * 2u + 1u] = card_off + t_col[r][j];
        }
    }
    noc_async_write(my_off, get_noc_addr(c0_x, c0_y, scr_addr + k * pkt_bytes), pkt_bytes);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(c0_x, c0_y, sem0_addr), 1u);

    if (k == 0u) {
        noc_semaphore_wait(sem0, n_cores);
        noc_semaphore_set(sem0, 0u);
        volatile tt_l1_ptr uint32_t* slots = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_addr);
        uint32_t prev_off = my_off + pkt_bytes;
        volatile tt_l1_ptr uint32_t* prev_pkt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(prev_off);
        if constexpr (has_prev != 0u) {
            const auto prev_acc = TensorAccessor(prev_args, prev_addr, row_bytes);
            for (uint32_t r = 0; r < n_rows; ++r) noc_async_read_page(r, prev_acc, prev_off + r * row_bytes);
            noc_async_read_barrier();
        }
        uint32_t out_off = prev_off + pkt_bytes;
        volatile tt_l1_ptr uint32_t* out_pkt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_off);
        const auto out_acc = TensorAccessor(out_args, out_addr, row_bytes);
        for (uint32_t r = 0; r < n_rows; ++r) {
            int32_t  g_ord[12];
            uint16_t g_u16[12];
            uint32_t g_col[12];
            for (uint32_t j = 0; j < K; ++j) {
                g_ord[j] = -2147483647 - 1; g_u16[j] = 0xff80u; g_col[j] = 0u;
            }
            auto ins_g = [&](uint16_t u, uint32_t gc) {
                if ((u & 0x7fffu) > 0x7f80u) return;
                int32_t o = bf16_to_ord_tk(u);
                if (o < g_ord[K - 1u] || (o == g_ord[K - 1u] && gc >= g_col[K - 1u])) return;
                uint32_t p = K - 1u;
                while (p > 0u && (o > g_ord[p - 1u] || (o == g_ord[p - 1u] && gc < g_col[p - 1u]))) {
                    g_ord[p] = g_ord[p - 1u]; g_u16[p] = g_u16[p - 1u]; g_col[p] = g_col[p - 1u];
                    --p;
                }
                g_ord[p] = o; g_u16[p] = u; g_col[p] = gc;
            };
            if constexpr (has_prev != 0u) {
                for (uint32_t j = 0; j < K; ++j) {
                    ins_g(uint16_t(prev_pkt[r * row_u32 + j * 2u + 0u] >> 16), prev_pkt[r * row_u32 + j * 2u + 1u]);
                }
            }
            for (uint32_t c_i = 0; c_i < n_cores; ++c_i) {
                uint32_t base = c_i * pkt_u32 + r * row_u32;
                for (uint32_t j = 0; j < K; ++j) {
                    ins_g(uint16_t(slots[base + j * 2u + 0u]), slots[base + j * 2u + 1u]);
                }
            }
            for (uint32_t j = 0; j < K; ++j) {
                out_pkt[r * row_u32 + j * 2u + 0u] = uint32_t(g_u16[j]) << 16;
                out_pkt[r * row_u32 + j * 2u + 1u] = g_col[j];
            }
            noc_async_write_page(r, out_acc, out_off + r * row_bytes);
        }
        noc_async_write_barrier();
    }
}
"""

_PUP_DEC_ARGMAX_PAIR_64C_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE int32_t bf16_to_ord64(uint16_t u) {
    return (u & 0x8000u) ? int32_t(~(u & 0x7fffu)) : int32_t(u);
}

void kernel_main() {
    constexpr uint32_t tpc         = get_compile_time_arg_val(0);
    constexpr uint32_t vocab_local = get_compile_time_arg_val(1);
    constexpr uint32_t n_rows      = get_compile_time_arg_val(2);
    constexpr uint32_t col_base    = get_compile_time_arg_val(3);
    constexpr uint32_t has_prev    = get_compile_time_arg_val(4);
    constexpr uint32_t is_writer   = get_compile_time_arg_val(5);
    constexpr auto pair_args = TensorAccessorArgs<6>();
    constexpr auto prev_args = TensorAccessorArgs<pair_args.next_compile_time_args_offset()>();

    const uint32_t x         = get_arg_val<uint32_t>(0);
    const uint32_t y         = get_arg_val<uint32_t>(1);
    const uint32_t sx        = get_arg_val<uint32_t>(2);
    const uint32_t sy        = get_arg_val<uint32_t>(3);
    const uint32_t lg_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t pair_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t sem0_id   = get_common_arg_val<uint32_t>(2);
    const uint32_t sem1_id   = get_common_arg_val<uint32_t>(3);
    const uint32_t c0_x      = get_common_arg_val<uint32_t>(4);
    const uint32_t c0_y      = get_common_arg_val<uint32_t>(5);
    const uint32_t card_off  = get_common_arg_val<uint32_t>(6);
    const uint32_t prev_addr = get_common_arg_val<uint32_t>(7);

    constexpr uint32_t cb_tiles  = tt::CBIndex::c_0;
    constexpr uint32_t cb_scr    = tt::CBIndex::c_1;
    constexpr uint32_t bf16_tb   = 2048;
    constexpr uint32_t pkt_u32   = ((n_rows * 2u + 3u) & ~3u);
    constexpr uint32_t pkt_bytes = pkt_u32 * 4u;

    const uint32_t tile_l1   = get_write_ptr(cb_tiles);
    const uint32_t scr_addr  = get_write_ptr(cb_scr);
    const uint32_t sem0_addr = get_semaphore(sem0_id);
    const uint32_t sem1_addr = get_semaphore(sem1_id);
    volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem0_addr);
    volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem1_addr);

    const uint32_t c_t0  = (y * tpc) >> 3;
    const uint32_t c_t1  = ((y + 1u) * tpc) >> 3;
    const uint32_t c_mid = (c_t0 + c_t1) >> 1;
    const uint32_t my_t0 = (is_writer == 0u) ? c_t0 : c_mid;
    const uint32_t my_t1 = (is_writer == 0u) ? c_mid : c_t1;
    const uint32_t my_cnt = my_t1 - my_t0;

    uint32_t scan_base = lg_addr + my_t0 * bf16_tb;
    if (y > 0u && my_cnt > 0u) {
        scan_base = tile_l1 + is_writer * 4u * bf16_tb;
        noc_async_read(get_noc_addr(sx, sy, lg_addr + my_t0 * bf16_tb), scan_base, my_cnt * bf16_tb);
        noc_async_read_barrier();
    }

    int32_t  best_ord[32];
    uint32_t best_col[32];
    for (uint32_t r = 0; r < n_rows; ++r) {
        best_ord[r] = -2147483647 - 1;
        best_col[r] = 0u;
    }

    const uint32_t shard_col0 = col_base + (x * tpc + my_t0) * 32u;
    for (uint32_t t = 0; t < my_cnt; ++t) {
        uint32_t tc0 = shard_col0 + t * 32u;
        if (tc0 >= vocab_local) break;
        if (tc0 + 32u <= vocab_local) {
            const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(scan_base + t * bf16_tb);
            for (uint32_t r = 0; r < n_rows; ++r) {
                int32_t bo = best_ord[r];
                uint32_t bc = best_col[r];
                uint32_t rb_u32 = (r < 16u) ? (r * 8u) : (256u + (r - 16u) * 8u);
                const uint32_t* f0 = tile_u32 + rb_u32;
                const uint32_t* f1 = tile_u32 + 128u + rb_u32;
                for (uint32_t i = 0; i < 8u; ++i) {
                    uint32_t p = f0[i];
                    uint16_t u0 = uint16_t(p & 0xffffu);
                    if ((u0 & 0x7fffu) <= 0x7f80u) {
                        int32_t o = bf16_to_ord64(u0);
                        uint32_t c = tc0 + 2u * i;
                        if (o > bo || (o == bo && c < bc)) { bo = o; bc = c; }
                    }
                    uint16_t u1 = uint16_t(p >> 16);
                    if ((u1 & 0x7fffu) <= 0x7f80u) {
                        int32_t o = bf16_to_ord64(u1);
                        uint32_t c = tc0 + 2u * i + 1u;
                        if (o > bo || (o == bo && c < bc)) { bo = o; bc = c; }
                    }
                }
                for (uint32_t i = 0; i < 8u; ++i) {
                    uint32_t p = f1[i];
                    uint16_t u0 = uint16_t(p & 0xffffu);
                    if ((u0 & 0x7fffu) <= 0x7f80u) {
                        int32_t o = bf16_to_ord64(u0);
                        uint32_t c = tc0 + 16u + 2u * i;
                        if (o > bo || (o == bo && c < bc)) { bo = o; bc = c; }
                    }
                    uint16_t u1 = uint16_t(p >> 16);
                    if ((u1 & 0x7fffu) <= 0x7f80u) {
                        int32_t o = bf16_to_ord64(u1);
                        uint32_t c = tc0 + 16u + 2u * i + 1u;
                        if (o > bo || (o == bo && c < bc)) { bo = o; bc = c; }
                    }
                }
                best_ord[r] = bo;
                best_col[r] = bc;
            }
        } else {
            const uint16_t* tile = reinterpret_cast<const uint16_t*>(scan_base + t * bf16_tb);
            for (uint32_t r = 0; r < n_rows; ++r) {
                int32_t bo = best_ord[r];
                uint32_t bc = best_col[r];
                uint32_t r0 = (r < 16u) ? (r * 16u) : (512u + (r - 16u) * 16u);
                for (uint32_t i = 0; i < 16u; ++i) {
                    uint32_t c = tc0 + i;
                    if (c >= vocab_local) break;
                    uint16_t u = tile[r0 + i];
                    if ((u & 0x7fffu) <= 0x7f80u) {
                        int32_t o = bf16_to_ord64(u);
                        if (o > bo || (o == bo && c < bc)) { bo = o; bc = c; }
                    }
                }
                for (uint32_t i = 0; i < 16u; ++i) {
                    uint32_t c = tc0 + 16u + i;
                    if (c >= vocab_local) break;
                    uint16_t u = tile[256u + r0 + i];
                    if ((u & 0x7fffu) <= 0x7f80u) {
                        int32_t o = bf16_to_ord64(u);
                        if (o > bo || (o == bo && c < bc)) { bo = o; bc = c; }
                    }
                }
                best_ord[r] = bo;
                best_col[r] = bc;
            }
        }
    }

    const uint32_t my_off = scr_addr + (24u + is_writer) * pkt_bytes;
    volatile tt_l1_ptr uint32_t* my_pkt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(my_off);
    for (uint32_t r = 0; r < n_rows; ++r) {
        my_pkt[2u * r + 0u] = uint32_t(best_ord[r]);
        my_pkt[2u * r + 1u] = card_off + best_col[r];
    }
    const uint32_t col_slot = (y * 2u + is_writer) * pkt_bytes;
    noc_async_write(my_off, get_noc_addr(sx, sy, scr_addr + col_slot), pkt_bytes);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(sx, sy, sem0_addr), 1u);

    if constexpr (is_writer == 0u) {
        if (y == 0u) {
            noc_semaphore_wait(sem0, 16u);
            noc_semaphore_set(sem0, 0u);
            volatile tt_l1_ptr uint32_t* slots = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_addr);
            for (uint32_t r = 0; r < n_rows; ++r) {
                int32_t bo = -2147483647 - 1;
                uint32_t bc = 0u;
                for (uint32_t s = 0; s < 16u; ++s) {
                    int32_t o = int32_t(slots[s * pkt_u32 + 2u * r + 0u]);
                    uint32_t c = slots[s * pkt_u32 + 2u * r + 1u];
                    if (o > bo || (o == bo && c < bc)) { bo = o; bc = c; }
                }
                my_pkt[2u * r + 0u] = uint32_t(bo);
                my_pkt[2u * r + 1u] = bc;
            }
            noc_async_write(my_off, get_noc_addr(c0_x, c0_y, scr_addr + (16u + x) * pkt_bytes), pkt_bytes);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(c0_x, c0_y, sem1_addr), 1u);

            if (x == 0u) {
                noc_semaphore_wait(sem1, 8u);
                noc_semaphore_set(sem1, 0u);
                const uint32_t prev_off = scr_addr + 26u * pkt_bytes;
                const uint32_t out_off  = scr_addr + 28u * pkt_bytes;
                volatile tt_l1_ptr uint32_t* prev_pkt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(prev_off);
                volatile tt_l1_ptr uint32_t* out_pkt  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_off);
                if constexpr (has_prev != 0u) {
                    const auto prev_acc = TensorAccessor(prev_args, prev_addr, 16u);
                    for (uint32_t r = 0; r < n_rows; ++r) noc_async_read_page(r, prev_acc, prev_off + r * 16u);
                    noc_async_read_barrier();
                }
                const auto pair_acc = TensorAccessor(pair_args, pair_addr, 16u);
                for (uint32_t r = 0; r < n_rows; ++r) {
                    int32_t bo = -2147483647 - 1;
                    uint32_t bc = 0u;
                    if constexpr (has_prev != 0u) {
                        bo = int32_t(prev_pkt[r * 4u + 0u]);
                        bc = prev_pkt[r * 4u + 1u];
                    }
                    for (uint32_t c_i = 0; c_i < 8u; ++c_i) {
                        uint32_t base = (16u + c_i) * pkt_u32;
                        int32_t o = int32_t(slots[base + 2u * r + 0u]);
                        uint32_t c = slots[base + 2u * r + 1u];
                        if (o > bo || (o == bo && c < bc)) { bo = o; bc = c; }
                    }
                    out_pkt[r * 4u + 0u] = uint32_t(bo);
                    out_pkt[r * 4u + 1u] = bc;
                    out_pkt[r * 4u + 2u] = 0u;
                    out_pkt[r * 4u + 3u] = 0u;
                    noc_async_write_page(r, pair_acc, out_off + r * 16u);
                }
                noc_async_write_barrier();
            }
        }
    }
}
"""

_PUP_MTP_TOPK_64C_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE int32_t bf16_to_ord_tk64(uint16_t u) {
    return (u & 0x8000u) ? int32_t(~(u & 0x7fffu)) : int32_t(u);
}

void kernel_main() {
    constexpr uint32_t tpc         = get_compile_time_arg_val(0);
    constexpr uint32_t vocab_local = get_compile_time_arg_val(1);
    constexpr uint32_t n_rows      = get_compile_time_arg_val(2);
    constexpr uint32_t col_base    = get_compile_time_arg_val(3);
    constexpr uint32_t has_prev    = get_compile_time_arg_val(4);
    constexpr uint32_t K           = get_compile_time_arg_val(5);
    constexpr uint32_t is_writer   = get_compile_time_arg_val(6);
    constexpr auto out_args  = TensorAccessorArgs<7>();
    constexpr auto prev_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    const uint32_t x         = get_arg_val<uint32_t>(0);
    const uint32_t y         = get_arg_val<uint32_t>(1);
    const uint32_t sx        = get_arg_val<uint32_t>(2);
    const uint32_t sy        = get_arg_val<uint32_t>(3);
    const uint32_t lg_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t sem0_id   = get_common_arg_val<uint32_t>(2);
    const uint32_t sem1_id   = get_common_arg_val<uint32_t>(3);
    const uint32_t c0_x      = get_common_arg_val<uint32_t>(4);
    const uint32_t c0_y      = get_common_arg_val<uint32_t>(5);
    const uint32_t card_off  = get_common_arg_val<uint32_t>(6);
    const uint32_t prev_addr = get_common_arg_val<uint32_t>(7);

    constexpr uint32_t cb_tiles  = tt::CBIndex::c_0;
    constexpr uint32_t cb_scr    = tt::CBIndex::c_1;
    constexpr uint32_t bf16_tb   = 2048;
    constexpr uint32_t row_u32   = K * 2u;
    constexpr uint32_t row_bytes = row_u32 * 4u;
    constexpr uint32_t pkt_u32   = n_rows * row_u32;
    constexpr uint32_t pkt_bytes = pkt_u32 * 4u;

    const uint32_t tile_l1   = get_write_ptr(cb_tiles);
    const uint32_t scr_addr  = get_write_ptr(cb_scr);
    const uint32_t sem0_addr = get_semaphore(sem0_id);
    const uint32_t sem1_addr = get_semaphore(sem1_id);
    volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem0_addr);
    volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem1_addr);

    const uint32_t c_t0  = (y * tpc) >> 3;
    const uint32_t c_t1  = ((y + 1u) * tpc) >> 3;
    const uint32_t c_mid = (c_t0 + c_t1) >> 1;
    const uint32_t my_t0 = (is_writer == 0u) ? c_t0 : c_mid;
    const uint32_t my_t1 = (is_writer == 0u) ? c_mid : c_t1;
    const uint32_t my_cnt = my_t1 - my_t0;

    uint32_t scan_base = lg_addr + my_t0 * bf16_tb;
    if (y > 0u && my_cnt > 0u) {
        scan_base = tile_l1 + is_writer * 4u * bf16_tb;
        noc_async_read(get_noc_addr(sx, sy, lg_addr + my_t0 * bf16_tb), scan_base, my_cnt * bf16_tb);
        noc_async_read_barrier();
    }

    int32_t  t_ord[16][12];
    uint16_t t_u16[16][12];
    uint32_t t_col[16][12];
    for (uint32_t r = 0; r < n_rows; ++r) {
        for (uint32_t j = 0; j < K; ++j) {
            t_ord[r][j] = -2147483647 - 1;
            t_u16[r][j] = 0xff80u;
            t_col[r][j] = 0u;
        }
    }

    auto insert_cand = [&](uint32_t r, uint16_t u, uint32_t c) {
        if ((u & 0x7fffu) > 0x7f80u) return;
        int32_t o = bf16_to_ord_tk64(u);
        if (o < t_ord[r][K - 1u] || (o == t_ord[r][K - 1u] && c >= t_col[r][K - 1u])) return;
        uint32_t pos = K - 1u;
        while (pos > 0u && (o > t_ord[r][pos - 1u] || (o == t_ord[r][pos - 1u] && c < t_col[r][pos - 1u]))) {
            t_ord[r][pos] = t_ord[r][pos - 1u];
            t_u16[r][pos] = t_u16[r][pos - 1u];
            t_col[r][pos] = t_col[r][pos - 1u];
            --pos;
        }
        t_ord[r][pos] = o;
        t_u16[r][pos] = u;
        t_col[r][pos] = c;
    };

    const uint32_t shard_col0 = col_base + (x * tpc + my_t0) * 32u;
    for (uint32_t t = 0; t < my_cnt; ++t) {
        uint32_t tc0 = shard_col0 + t * 32u;
        if (tc0 >= vocab_local) break;
        if (tc0 + 32u <= vocab_local) {
            const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(scan_base + t * bf16_tb);
            for (uint32_t r = 0; r < n_rows; ++r) {
                uint32_t rb = (r < 16u) ? (r * 8u) : (256u + (r - 16u) * 8u);
                const uint32_t* f0 = tile_u32 + rb;
                const uint32_t* f1 = tile_u32 + 128u + rb;
                for (uint32_t i = 0; i < 8u; ++i) {
                    uint32_t p = f0[i];
                    insert_cand(r, uint16_t(p & 0xffffu), tc0 + 2u * i);
                    insert_cand(r, uint16_t(p >> 16),     tc0 + 2u * i + 1u);
                }
                for (uint32_t i = 0; i < 8u; ++i) {
                    uint32_t p = f1[i];
                    insert_cand(r, uint16_t(p & 0xffffu), tc0 + 16u + 2u * i);
                    insert_cand(r, uint16_t(p >> 16),     tc0 + 16u + 2u * i + 1u);
                }
            }
        } else {
            const uint16_t* tile = reinterpret_cast<const uint16_t*>(scan_base + t * bf16_tb);
            for (uint32_t r = 0; r < n_rows; ++r) {
                uint32_t r0 = (r < 16u) ? (r * 16u) : (512u + (r - 16u) * 16u);
                for (uint32_t i = 0; i < 16u; ++i) {
                    uint32_t c = tc0 + i;
                    if (c >= vocab_local) break;
                    insert_cand(r, tile[r0 + i], c);
                }
                for (uint32_t i = 0; i < 16u; ++i) {
                    uint32_t c = tc0 + 16u + i;
                    if (c >= vocab_local) break;
                    insert_cand(r, tile[256u + r0 + i], c);
                }
            }
        }
    }

    const uint32_t my_off = scr_addr + (24u + is_writer) * pkt_bytes;
    volatile tt_l1_ptr uint32_t* my_pkt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(my_off);
    for (uint32_t r = 0; r < n_rows; ++r) {
        for (uint32_t j = 0; j < K; ++j) {
            my_pkt[r * row_u32 + j * 2u + 0u] = uint32_t(t_u16[r][j]);
            my_pkt[r * row_u32 + j * 2u + 1u] = card_off + t_col[r][j];
        }
    }
    const uint32_t col_slot = (y * 2u + is_writer) * pkt_bytes;
    noc_async_write(my_off, get_noc_addr(sx, sy, scr_addr + col_slot), pkt_bytes);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(sx, sy, sem0_addr), 1u);

    if constexpr (is_writer == 0u) {
        if (y == 0u) {
            noc_semaphore_wait(sem0, 16u);
            noc_semaphore_set(sem0, 0u);
            volatile tt_l1_ptr uint32_t* slots = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_addr);
            for (uint32_t r = 0; r < n_rows; ++r) {
                int32_t  g_ord[12];
                uint16_t g_u16[12];
                uint32_t g_col[12];
                for (uint32_t j = 0; j < K; ++j) {
                    g_ord[j] = -2147483647 - 1; g_u16[j] = 0xff80u; g_col[j] = 0u;
                }
                auto ins_g = [&](uint16_t u, uint32_t gc) {
                    if ((u & 0x7fffu) > 0x7f80u) return;
                    int32_t o = bf16_to_ord_tk64(u);
                    if (o < g_ord[K - 1u] || (o == g_ord[K - 1u] && gc >= g_col[K - 1u])) return;
                    uint32_t p = K - 1u;
                    while (p > 0u && (o > g_ord[p - 1u] || (o == g_ord[p - 1u] && gc < g_col[p - 1u]))) {
                        g_ord[p] = g_ord[p - 1u]; g_u16[p] = g_u16[p - 1u]; g_col[p] = g_col[p - 1u];
                        --p;
                    }
                    g_ord[p] = o; g_u16[p] = u; g_col[p] = gc;
                };
                for (uint32_t s = 0; s < 16u; ++s) {
                    uint32_t base = s * pkt_u32 + r * row_u32;
                    for (uint32_t j = 0; j < K; ++j) {
                        uint16_t uv = uint16_t(slots[base + j * 2u + 0u]);
                        if (uv == 0xff80u) break;
                        ins_g(uv, slots[base + j * 2u + 1u]);
                    }
                }
                for (uint32_t j = 0; j < K; ++j) {
                    my_pkt[r * row_u32 + j * 2u + 0u] = uint32_t(g_u16[j]);
                    my_pkt[r * row_u32 + j * 2u + 1u] = g_col[j];
                }
            }
            noc_async_write(my_off, get_noc_addr(c0_x, c0_y, scr_addr + (16u + x) * pkt_bytes), pkt_bytes);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(c0_x, c0_y, sem1_addr), 1u);

            if (x == 0u) {
                noc_semaphore_wait(sem1, 8u);
                noc_semaphore_set(sem1, 0u);
                const uint32_t prev_off = scr_addr + 26u * pkt_bytes;
                const uint32_t out_off  = scr_addr + 27u * pkt_bytes;
                volatile tt_l1_ptr uint32_t* prev_pkt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(prev_off);
                volatile tt_l1_ptr uint32_t* out_pkt  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_off);
                if constexpr (has_prev != 0u) {
                    const auto prev_acc = TensorAccessor(prev_args, prev_addr, row_bytes);
                    for (uint32_t r = 0; r < n_rows; ++r) noc_async_read_page(r, prev_acc, prev_off + r * row_bytes);
                    noc_async_read_barrier();
                }
                const auto out_acc = TensorAccessor(out_args, out_addr, row_bytes);
                for (uint32_t r = 0; r < n_rows; ++r) {
                    int32_t  g_ord[12];
                    uint16_t g_u16[12];
                    uint32_t g_col[12];
                    for (uint32_t j = 0; j < K; ++j) {
                        g_ord[j] = -2147483647 - 1; g_u16[j] = 0xff80u; g_col[j] = 0u;
                    }
                    auto ins_g = [&](uint16_t u, uint32_t gc) {
                        if ((u & 0x7fffu) > 0x7f80u) return;
                        int32_t o = bf16_to_ord_tk64(u);
                        if (o < g_ord[K - 1u] || (o == g_ord[K - 1u] && gc >= g_col[K - 1u])) return;
                        uint32_t p = K - 1u;
                        while (p > 0u && (o > g_ord[p - 1u] || (o == g_ord[p - 1u] && gc < g_col[p - 1u]))) {
                            g_ord[p] = g_ord[p - 1u]; g_u16[p] = g_u16[p - 1u]; g_col[p] = g_col[p - 1u];
                            --p;
                        }
                        g_ord[p] = o; g_u16[p] = u; g_col[p] = gc;
                    };
                    if constexpr (has_prev != 0u) {
                        for (uint32_t j = 0; j < K; ++j) {
                            ins_g(uint16_t(prev_pkt[r * row_u32 + j * 2u + 0u] >> 16), prev_pkt[r * row_u32 + j * 2u + 1u]);
                        }
                    }
                    for (uint32_t c_i = 0; c_i < 8u; ++c_i) {
                        uint32_t base = (16u + c_i) * pkt_u32 + r * row_u32;
                        for (uint32_t j = 0; j < K; ++j) {
                            ins_g(uint16_t(slots[base + j * 2u + 0u]), slots[base + j * 2u + 1u]);
                        }
                    }
                    for (uint32_t j = 0; j < K; ++j) {
                        out_pkt[r * row_u32 + j * 2u + 0u] = uint32_t(g_u16[j]) << 16;
                        out_pkt[r * row_u32 + j * 2u + 1u] = g_col[j];
                    }
                    noc_async_write_page(r, out_acc, out_off + r * row_bytes);
                }
                noc_async_write_barrier();
            }
        }
    }
}
"""

_VAE_WSHARD_RM_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_scr = get_compile_time_arg_val(0);
    constexpr uint32_t stick_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t lat_w = get_compile_time_arg_val(2);
    constexpr uint32_t w_local = get_compile_time_arg_val(3);
    constexpr uint32_t BATCH = get_compile_time_arg_val(4);
    constexpr auto src_args = TensorAccessorArgs<5>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();

    const uint32_t s_start = get_arg_val<uint32_t>(0);
    const uint32_t s_end = get_arg_val<uint32_t>(1);
    if (s_start >= s_end) return;

    const auto src_acc = TensorAccessor(src_args, get_common_arg_val<uint32_t>(0), stick_bytes);
    const auto dst_acc = TensorAccessor(dst_args, get_common_arg_val<uint32_t>(1), stick_bytes);
    const uint32_t w_off = get_common_arg_val<uint32_t>(2);

    cb_reserve_back(cb_scr, BATCH);
    const uint32_t l1_base = get_write_ptr(cb_scr);
    for (uint32_t s = s_start; s < s_end; s += BATCH) {
        const uint32_t cnt = ((s_end - s) < BATCH) ? (s_end - s) : BATCH;
        uint32_t l1 = l1_base;
        for (uint32_t i = 0; i < cnt; ++i) {
            const uint32_t dst_idx = s + i;
            const uint32_t y = dst_idx / w_local;
            const uint32_t xl = dst_idx - y * w_local;
            uint32_t xg = w_off + xl;
            if (xg >= lat_w) xg = lat_w - 1;
            noc_async_read_page(y * lat_w + xg, src_acc, l1);
            l1 += stick_bytes;
        }
        noc_async_read_barrier();
        l1 = l1_base;
        for (uint32_t i = 0; i < cnt; ++i) {
            noc_async_write_page(s + i, dst_acc, l1);
            l1 += stick_bytes;
        }
        noc_async_write_barrier();
    }
}
"""

_VAE_GN_P1_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_x    = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ones = get_compile_time_arg_val(1);
    constexpr uint32_t C_t     = get_compile_time_arg_val(2);
    constexpr uint32_t ROW_BLK = get_compile_time_arg_val(3);
    constexpr auto x_args    = TensorAccessorArgs<4>();
    constexpr auto ones_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end   = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;

    const uint32_t tb_x = get_tile_size(cb_x);
    const uint32_t tb_1 = get_tile_size(cb_ones);
    const auto x_acc    = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), tb_x);
    const auto ones_acc = TensorAccessor(ones_args, get_common_arg_val<uint32_t>(1), tb_1);

    cb_reserve_back(cb_ones, 1);
    noc_async_read_page(0, ones_acc, get_write_ptr(cb_ones));
    noc_async_read_barrier();
    cb_push_back(cb_ones, 1);

    for (uint32_t r = r_start; r < r_end; r += ROW_BLK) {
        const uint32_t nr = ((r_end - r) < ROW_BLK) ? (r_end - r) : ROW_BLK;
        const uint32_t nt = nr * C_t;
        cb_reserve_back(cb_x, nt);
        uint32_t lx = get_write_ptr(cb_x);
        const uint32_t base = r * C_t;
        for (uint32_t i = 0; i < nt; ++i) {
            noc_async_read_page(base + i, x_acc, lx);
            lx += tb_x;
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, nt);
    }
}
"""

_VAE_GN_P1_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"

void kernel_main() {
    constexpr uint32_t cb_x    = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ones = get_compile_time_arg_val(1);
    constexpr uint32_t cb_sum  = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sq   = get_compile_time_arg_val(3);
    constexpr uint32_t cb_osum = get_compile_time_arg_val(4);
    constexpr uint32_t cb_osq  = get_compile_time_arg_val(5);
    constexpr uint32_t C_t     = get_compile_time_arg_val(6);
    constexpr uint32_t ROW_BLK = get_compile_time_arg_val(7);

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end   = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;

    compute_kernel_hw_startup(cb_x, cb_x, cb_sum);
    cb_wait_front(cb_ones, 1);
    cb_reserve_back(cb_sum, C_t);
    cb_reserve_back(cb_sq, C_t);
    pack_reconfig_data_format(cb_sum);

    constexpr uint32_t DST = 4;
    for (uint32_t r = r_start; r < r_end; r += ROW_BLK) {
        const uint32_t nr = ((r_end - r) < ROW_BLK) ? (r_end - r) : ROW_BLK;
        const uint32_t nt = nr * C_t;
        cb_wait_front(cb_x, nt);

        reconfig_data_format_srca(cb_x);
        copy_init(cb_x);
        if (r == r_start) PACK((llk_pack_reconfig_l1_acc(0)));
        for (uint32_t rr = 0; rr < nr; ++rr) {
            if (r == r_start && rr == 1) PACK((llk_pack_reconfig_l1_acc(1)));
            const uint32_t rbase = rr * C_t;
            for (uint32_t c = 0; c < C_t; c += DST) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < DST; ++i) copy_tile(cb_x, rbase + c + i, i);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < DST; ++i) pack_tile<true>(i, cb_sum, c + i);
                tile_regs_release();
            }
        }
        if (r == r_start && nr == 1) PACK((llk_pack_reconfig_l1_acc(1)));

        reconfig_data_format(cb_x, cb_x);
        mul_init(cb_x, cb_x);
        if (r == r_start) PACK((llk_pack_reconfig_l1_acc(0)));
        for (uint32_t rr = 0; rr < nr; ++rr) {
            if (r == r_start && rr == 1) PACK((llk_pack_reconfig_l1_acc(1)));
            const uint32_t rbase = rr * C_t;
            for (uint32_t c = 0; c < C_t; c += DST) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < DST; ++i) mul_tiles(cb_x, cb_x, rbase + c + i, rbase + c + i, i);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < DST; ++i) pack_tile<true>(i, cb_sq, c + i);
                tile_regs_release();
            }
        }
        if (r == r_start && nr == 1) PACK((llk_pack_reconfig_l1_acc(1)));
        cb_pop_front(cb_x, nt);
    }
    PACK((llk_pack_reconfig_l1_acc(0)));
    cb_push_back(cb_sum, C_t);
    cb_push_back(cb_sq, C_t);
    cb_wait_front(cb_sum, C_t);
    cb_wait_front(cb_sq, C_t);

    reconfig_data_format(cb_ones, cb_sum);
    pack_reconfig_data_format(cb_osum);
    matmul_init(cb_ones, cb_sum);
    cb_reserve_back(cb_osum, C_t);
    for (uint32_t c = 0; c < C_t; c += DST) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < DST; ++i) matmul_tiles(cb_ones, cb_sum, 0, c + i, i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < DST; ++i) pack_tile(i, cb_osum);
        tile_regs_release();
    }
    cb_pop_front(cb_sum, C_t);
    cb_push_back(cb_osum, C_t);

    cb_reserve_back(cb_osq, C_t);
    for (uint32_t c = 0; c < C_t; c += DST) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < DST; ++i) matmul_tiles(cb_ones, cb_sq, 0, c + i, i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < DST; ++i) pack_tile(i, cb_osq);
        tile_regs_release();
    }
    cb_pop_front(cb_sq, C_t);
    cb_push_back(cb_osq, C_t);
    cb_pop_front(cb_ones, 1);
}
"""

_VAE_GN_P1_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_osum = get_compile_time_arg_val(0);
    constexpr uint32_t cb_osq  = get_compile_time_arg_val(1);
    constexpr uint32_t cb_scr  = get_compile_time_arg_val(2);
    constexpr uint32_t C_t     = get_compile_time_arg_val(3);
    constexpr uint32_t NG      = get_compile_time_arg_val(4);
    constexpr auto st_args     = TensorAccessorArgs<5>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end   = get_arg_val<uint32_t>(1);
    const uint32_t core_k  = get_arg_val<uint32_t>(2);
    if (r_start >= r_end) return;

    const uint32_t st_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t sem0_id   = get_common_arg_val<uint32_t>(1);
    const uint32_t c0_x      = get_common_arg_val<uint32_t>(2);
    const uint32_t c0_y      = get_common_arg_val<uint32_t>(3);
    const uint32_t n_active  = get_common_arg_val<uint32_t>(4);

    constexpr uint32_t fp32_tb = 4096u;
    constexpr uint32_t pkt_bytes = NG * 2u * 4u;
    constexpr uint32_t c_per_g = (C_t * 32u) / NG;

    cb_wait_front(cb_osum, C_t);
    cb_wait_front(cb_osq, C_t);
    const uint32_t osum_l1 = get_read_ptr(cb_osum);
    const uint32_t osq_l1  = get_read_ptr(cb_osq);

    float g_sum[32];
    float g_sq[32];
    for (uint32_t g = 0; g < NG; ++g) { g_sum[g] = 0.0f; g_sq[g] = 0.0f; }

    for (uint32_t ct = 0; ct < C_t; ++ct) {
        const float* ts = reinterpret_cast<const float*>(osum_l1 + ct * fp32_tb);
        const float* tq = reinterpret_cast<const float*>(osq_l1  + ct * fp32_tb);
        for (uint32_t j = 0; j < 16u; ++j) {
            uint32_t ch = ct * 32u + j;
            uint32_t g = ch / c_per_g;
            g_sum[g] += ts[j];
            g_sq[g]  += tq[j];
        }
        for (uint32_t j = 0; j < 16u; ++j) {
            uint32_t ch = ct * 32u + 16u + j;
            uint32_t g = ch / c_per_g;
            g_sum[g] += ts[256u + j];
            g_sq[g]  += tq[256u + j];
        }
    }
    cb_pop_front(cb_osum, C_t);
    cb_pop_front(cb_osq, C_t);

    const uint32_t scr_base = get_write_ptr(cb_scr);
    const uint32_t my_off   = scr_base + 112u * pkt_bytes;
    volatile tt_l1_ptr float* my_pkt = reinterpret_cast<volatile tt_l1_ptr float*>(my_off);
    for (uint32_t g = 0; g < NG; ++g) {
        my_pkt[g]      = g_sum[g];
        my_pkt[NG + g] = g_sq[g];
    }
    const uint32_t sem0_addr = get_semaphore(sem0_id);
    noc_async_write(my_off, get_noc_addr(c0_x, c0_y, scr_base + core_k * pkt_bytes), pkt_bytes);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(c0_x, c0_y, sem0_addr), 1u);

    if (core_k == 0u) {
        volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem0_addr);
        noc_semaphore_wait(sem0, n_active);
        noc_semaphore_set(sem0, 0u);
        for (uint32_t g = 0; g < NG; ++g) { g_sum[g] = 0.0f; g_sq[g] = 0.0f; }
        for (uint32_t k = 0; k < n_active; ++k) {
            const volatile tt_l1_ptr float* pk =
                reinterpret_cast<const volatile tt_l1_ptr float*>(scr_base + k * pkt_bytes);
            for (uint32_t g = 0; g < NG; ++g) {
                g_sum[g] += pk[g];
                g_sq[g]  += pk[NG + g];
            }
        }
        const uint32_t out_t0 = my_off + pkt_bytes;
        const uint32_t out_t1 = out_t0 + fp32_tb;
        float* t0 = reinterpret_cast<float*>(out_t0);
        float* t1 = reinterpret_cast<float*>(out_t1);
        for (uint32_t i = 0; i < 16u; ++i) {
            t0[i]        = g_sum[i];
            t0[256u + i] = g_sum[16u + i];
            t1[i]        = g_sq[i];
            t1[256u + i] = g_sq[16u + i];
        }
        const auto st_acc = TensorAccessor(st_args, st_addr, fp32_tb);
        noc_async_write_page(0u, st_acc, out_t0);
        noc_async_write_page(1u, st_acc, out_t1);
        noc_async_write_barrier();
    }
}
"""

_VAE_GN_P2_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE float inv_sqrt_f32_exact(float x) {
    union { float f; uint32_t u; } v;
    v.f = x;
    v.u = 0x5f3759dfu - (v.u >> 1);
    float y = v.f;
    float x2 = 0.5f * x;
    y = y * (1.5f - x2 * y * y);
    y = y * (1.5f - x2 * y * y);
    y = y * (1.5f - x2 * y * y);
    y = y * (1.5f - x2 * y * y);
    return y;
}

void kernel_main() {
    constexpr uint32_t cb_x    = get_compile_time_arg_val(0);
    constexpr uint32_t cb_a    = get_compile_time_arg_val(1);
    constexpr uint32_t cb_b    = get_compile_time_arg_val(2);
    constexpr uint32_t cb_scr  = get_compile_time_arg_val(3);
    constexpr uint32_t C_t     = get_compile_time_arg_val(4);
    constexpr uint32_t NG      = get_compile_time_arg_val(5);
    constexpr uint32_t N_CARDS = get_compile_time_arg_val(6);
    constexpr uint32_t ROW_BLK = get_compile_time_arg_val(7);
    constexpr auto x_args  = TensorAccessorArgs<8>();
    constexpr auto st_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto gb_args = TensorAccessorArgs<st_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end   = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;

    const uint32_t tb_x = get_tile_size(cb_x);
    constexpr uint32_t fp32_tb = 4096u;
    constexpr uint32_t C_dim = C_t * 32u;
    constexpr uint32_t gb_bytes = C_dim * 4u;
    constexpr uint32_t c_per_g = C_dim / NG;

    const auto x_acc  = TensorAccessor(x_args,  get_common_arg_val<uint32_t>(0), tb_x);
    const auto st_acc = TensorAccessor(st_args, get_common_arg_val<uint32_t>(1), fp32_tb);
    const auto gb_acc = TensorAccessor(gb_args, get_common_arg_val<uint32_t>(2), gb_bytes);
    union { uint32_t u; float f; } inv_n_u, eps_u;
    inv_n_u.u = get_common_arg_val<uint32_t>(3);
    eps_u.u   = get_common_arg_val<uint32_t>(4);
    const float inv_n = inv_n_u.f;
    const float eps   = eps_u.f;

    const uint32_t scr_base = get_write_ptr(cb_scr);
    for (uint32_t t = 0; t < N_CARDS * 2u; ++t) {
        noc_async_read_page(t, st_acc, scr_base + t * fp32_tb);
    }
    const uint32_t gam_off = scr_base + N_CARDS * 2u * fp32_tb;
    const uint32_t bet_off = gam_off + gb_bytes;
    noc_async_read_page(0u, gb_acc, gam_off);
    noc_async_read_page(1u, gb_acc, bet_off);
    noc_async_read_barrier();

    float mean[32];
    float rstd[32];
    for (uint32_t g = 0; g < NG; ++g) { mean[g] = 0.0f; rstd[g] = 0.0f; }
    for (uint32_t d = 0; d < N_CARDS; ++d) {
        const float* t0 = reinterpret_cast<const float*>(scr_base + (d * 2u) * fp32_tb);
        const float* t1 = reinterpret_cast<const float*>(scr_base + (d * 2u + 1u) * fp32_tb);
        for (uint32_t i = 0; i < 16u; ++i) {
            mean[i]       += t0[i];
            mean[16u + i] += t0[256u + i];
            rstd[i]       += t1[i];
            rstd[16u + i] += t1[256u + i];
        }
    }
    for (uint32_t g = 0; g < NG; ++g) {
        float mu = mean[g] * inv_n;
        float ex2 = rstd[g] * inv_n;
        float var = ex2 - mu * mu;
        if (var < 0.0f) var = 0.0f;
        mean[g] = mu;
        rstd[g] = inv_sqrt_f32_exact(var + eps);
    }

    const float* gam = reinterpret_cast<const float*>(gam_off);
    const float* bet = reinterpret_cast<const float*>(bet_off);
    cb_reserve_back(cb_a, C_t);
    cb_reserve_back(cb_b, C_t);
    const uint32_t la0 = get_write_ptr(cb_a);
    const uint32_t lb0 = get_write_ptr(cb_b);
    for (uint32_t ct = 0; ct < C_t; ++ct) {
        float* ta = reinterpret_cast<float*>(la0 + ct * fp32_tb);
        float* tb = reinterpret_cast<float*>(lb0 + ct * fp32_tb);
        for (uint32_t j = 0; j < 16u; ++j) {
            uint32_t c0 = ct * 32u + j;
            uint32_t g0 = c0 / c_per_g;
            float a0 = rstd[g0] * gam[c0];
            float b0 = bet[c0] - mean[g0] * a0;
            ta[j] = a0; ta[512u + j] = a0;
            tb[j] = b0; tb[512u + j] = b0;

            uint32_t c1 = ct * 32u + 16u + j;
            uint32_t g1 = c1 / c_per_g;
            float a1 = rstd[g1] * gam[c1];
            float b1 = bet[c1] - mean[g1] * a1;
            ta[256u + j] = a1; ta[768u + j] = a1;
            tb[256u + j] = b1; tb[768u + j] = b1;
        }
    }
    cb_push_back(cb_a, C_t);
    cb_push_back(cb_b, C_t);

    for (uint32_t r = r_start; r < r_end; r += ROW_BLK) {
        const uint32_t nr = ((r_end - r) < ROW_BLK) ? (r_end - r) : ROW_BLK;
        const uint32_t nt = nr * C_t;
        cb_reserve_back(cb_x, nt);
        uint32_t lx = get_write_ptr(cb_x);
        const uint32_t base = r * C_t;
        for (uint32_t i = 0; i < nt; ++i) {
            noc_async_read_page(base + i, x_acc, lx);
            lx += tb_x;
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, nt);
    }
}
"""

_VAE_GN_P2_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/bcast.h"

void kernel_main() {
    constexpr uint32_t cb_x       = get_compile_time_arg_val(0);
    constexpr uint32_t cb_a       = get_compile_time_arg_val(1);
    constexpr uint32_t cb_b       = get_compile_time_arg_val(2);
    constexpr uint32_t cb_tmp     = get_compile_time_arg_val(3);
    constexpr uint32_t cb_out     = get_compile_time_arg_val(4);
    constexpr uint32_t C_t        = get_compile_time_arg_val(5);
    constexpr uint32_t ROW_BLK    = get_compile_time_arg_val(6);
    constexpr uint32_t APPLY_SILU = get_compile_time_arg_val(7);

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end   = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;

    compute_kernel_hw_startup(cb_x, cb_a, cb_tmp);
    cb_wait_front(cb_a, C_t);
    cb_wait_front(cb_b, C_t);

    constexpr uint32_t DST = 4;
    for (uint32_t r = r_start; r < r_end; r += ROW_BLK) {
        const uint32_t nr = ((r_end - r) < ROW_BLK) ? (r_end - r) : ROW_BLK;
        const uint32_t nt = nr * C_t;
        cb_wait_front(cb_x, nt);
        cb_reserve_back(cb_tmp, nt);
        reconfig_data_format(cb_x, cb_a);
        pack_reconfig_data_format(cb_tmp);
        mul_bcast_rows_init(cb_x, cb_a);
        for (uint32_t rr = 0; rr < nr; ++rr) {
            const uint32_t rbase = rr * C_t;
            for (uint32_t c = 0; c < C_t; c += DST) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < DST; ++i) mul_tiles_bcast_rows(cb_x, cb_a, rbase + c + i, c + i, i);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < DST; ++i) pack_tile(i, cb_tmp);
                tile_regs_release();
            }
        }
        cb_pop_front(cb_x, nt);
        cb_push_back(cb_tmp, nt);
        cb_wait_front(cb_tmp, nt);

        cb_reserve_back(cb_out, nt);
        reconfig_data_format(cb_tmp, cb_b);
        pack_reconfig_data_format(cb_out);
        add_bcast_rows_init(cb_tmp, cb_b);
        if constexpr (APPLY_SILU != 0) silu_tile_init();
        for (uint32_t rr = 0; rr < nr; ++rr) {
            const uint32_t rbase = rr * C_t;
            for (uint32_t c = 0; c < C_t; c += DST) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < DST; ++i) {
                    add_tiles_bcast_rows(cb_tmp, cb_b, rbase + c + i, c + i, i);
                    if constexpr (APPLY_SILU != 0) silu_tile(i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < DST; ++i) pack_tile(i, cb_out);
                tile_regs_release();
            }
        }
        cb_pop_front(cb_tmp, nt);
        cb_push_back(cb_out, nt);
    }
    cb_pop_front(cb_a, C_t);
    cb_pop_front(cb_b, C_t);
}
"""

_VAE_GN_P2_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out  = get_compile_time_arg_val(0);
    constexpr uint32_t C_t     = get_compile_time_arg_val(1);
    constexpr uint32_t ROW_BLK = get_compile_time_arg_val(2);
    constexpr auto out_args    = TensorAccessorArgs<3>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end   = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;

    const uint32_t tb_out = get_tile_size(cb_out);
    const auto out_acc    = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0), tb_out);

    for (uint32_t r = r_start; r < r_end; r += ROW_BLK) {
        const uint32_t nr = ((r_end - r) < ROW_BLK) ? (r_end - r) : ROW_BLK;
        const uint32_t nt = nr * C_t;
        cb_wait_front(cb_out, nt);
        uint32_t lout = get_read_ptr(cb_out);
        const uint32_t base = r * C_t;
        for (uint32_t i = 0; i < nt; ++i) {
            noc_async_write_page(base + i, out_acc, lout);
            lout += tb_out;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, nt);
    }
    noc_async_write_barrier();
}
"""

_FLUX3_KERNEL_SOURCES = {
    "f3_vae_wshard_rm_reader.cpp": _VAE_WSHARD_RM_READER_CPP,
    "f3_vae_gn_p1_reader.cpp": _VAE_GN_P1_READER_CPP,
    "f3_vae_gn_p1_compute.cpp": _VAE_GN_P1_COMPUTE_CPP,
    "f3_vae_gn_p1_writer.cpp": _VAE_GN_P1_WRITER_CPP,
    "f3_vae_gn_p2_reader.cpp": _VAE_GN_P2_READER_CPP,
    "f3_vae_gn_p2_compute.cpp": _VAE_GN_P2_COMPUTE_CPP,
    "f3_vae_gn_p2_writer.cpp": _VAE_GN_P2_WRITER_CPP,
    "f3_acm_reader.cpp": _ACM_READER_CPP,
    "f3_acm_compute.cpp": _ACM_COMPUTE_CPP,
    "f3_acm_writer.cpp": _ACM_WRITER_CPP,
    "f3_ln_reader.cpp": _LN_READER_CPP,
    "f3_ln_compute.cpp": _LN_COMPUTE_CPP,
    "f3_ln_writer.cpp": _LN_WRITER_CPP,
    "f3_acmln_reader.cpp": _FUSED_ACMLN_READER_CPP,
    "f3_acmln_v2_compute.cpp": _FUSED_ACMLN_V2_COMPUTE_CPP,
    "f3_acmln_writer.cpp": _FUSED_ACMLN_WRITER_CPP,
    "f3_pup_gdn_tp4_reader.cpp": _PUP_GDN_TP4_READER_CPP,
    "f3_pup_gdn_compute.cpp": _PUP_GDN_COMPUTE_CPP,
    "f3_pup_gdn_tp4_writer.cpp": _PUP_GDN_TP4_WRITER_CPP,
    "f3_pup_swiglu_reader.cpp": _PUP_SWIGLU_READER_CPP,
    "f3_pup_swiglu_compute.cpp": _PUP_SWIGLU_COMPUTE_CPP,
    "f3_pup_swiglu_writer.cpp": _PUP_SWIGLU_WRITER_CPP,
    "f3_pup_pre_conv_reader.cpp": _PUP_PRE_CONV_READER_CPP,
    "f3_pup_pre_conv_compute.cpp": _PUP_PRE_CONV_COMPUTE_CPP,
    "f3_pup_pre_conv_writer.cpp": _PUP_PRE_CONV_WRITER_CPP,
    "f3_pup_pre_ba_reader.cpp": _PUP_PRE_BA_HIST_READER_CPP,
    "f3_pup_pre_ba_compute.cpp": _PUP_PRE_BA_HIST_COMPUTE_CPP,
    "f3_pup_pre_ba_writer.cpp": _PUP_PRE_BA_HIST_WRITER_CPP,
    "f3_pup_pre_ng_reader.cpp": _PUP_PRE_NG_READER_CPP,
    "f3_pup_pre_ng_compute.cpp": _PUP_PRE_NG_COMPUTE_CPP,
    "f3_pup_pre_ng_writer.cpp": _PUP_PRE_NG_WRITER_CPP,
    "f3_pup_dec_swiglu_sh_reader.cpp": _PUP_DEC_SWIGLU_SH_READER_CPP,
    "f3_pup_dec_swiglu_compute.cpp": _PUP_DEC_SWIGLU_COMPUTE_CPP,
    "f3_pup_dec_swiglu_sh_writer.cpp": _PUP_DEC_SWIGLU_SH_WRITER_CPP,
    "f3_pup_dec_rms_reader.cpp": _PUP_DEC_RMS_READER_CPP,
    "f3_pup_dec_rms_compute.cpp": _PUP_DEC_RMS_COMPUTE_CPP,
    "f3_pup_dec_rms_writer.cpp": _PUP_DEC_RMS_WRITER_CPP,
    "f3_pup_dec_attn_prep_reader.cpp": _PUP_DEC_ATTN_PREP_READER_CPP,
    "f3_pup_dec_attn_prep_compute.cpp": _PUP_DEC_ATTN_PREP_COMPUTE_CPP,
    "f3_pup_dec_attn_prep_writer.cpp": _PUP_DEC_ATTN_PREP_WRITER_CPP,
    "f3_pup_dec_attn_gate_reader.cpp": _PUP_DEC_ATTN_GATE_READER_CPP,
    "f3_pup_dec_attn_gate_compute.cpp": _PUP_DEC_ATTN_GATE_COMPUTE_CPP,
    "f3_pup_dec_attn_gate_writer.cpp": _PUP_DEC_ATTN_GATE_WRITER_CPP,
    "f3_pup_dec_argmax_reader.cpp": _PUP_DEC_ARGMAX_READER_CPP,
    "f3_pup_dec_argmax_pair_reader.cpp": _PUP_DEC_ARGMAX_PAIR_READER_CPP,
    "f3_pup_select_tp_winner_reader.cpp": _PUP_SELECT_TP_WINNER_READER_CPP,
    "f3_pup_gdn_tree_reader.cpp": _PUP_GDN_TREE_READER_CPP,
    "f3_pup_gdn_tree_compute.cpp": _PUP_GDN_TREE_COMPUTE_CPP,
    "f3_pup_gdn_tree_writer.cpp": _PUP_GDN_TREE_WRITER_CPP,
    "f3_pup_attn_prep_tree_reader.cpp": _PUP_ATTN_PREP_TREE_READER_CPP,
    "f3_pup_attn_prep_tree_compute.cpp": _PUP_ATTN_PREP_TREE_COMPUTE_CPP,
    "f3_pup_attn_prep_tree_writer.cpp": _PUP_ATTN_PREP_TREE_WRITER_CPP,
    "f3_pup_attn_gate_tree_reader.cpp": _PUP_ATTN_GATE_TREE_READER_CPP,
    "f3_pup_attn_gate_tree_compute.cpp": _PUP_ATTN_GATE_TREE_COMPUTE_CPP,
    "f3_pup_kv_commit_reader.cpp": _PUP_KV_COMMIT_READER_CPP,
    "f3_pup_mtp_topk_reader.cpp": _PUP_MTP_TOPK_READER_CPP,
    "f3_pup_dec_argmax_pair_64c.cpp": _PUP_DEC_ARGMAX_PAIR_64C_CPP,
    "f3_pup_mtp_topk_64c.cpp": _PUP_MTP_TOPK_64C_CPP,
    "f3_pup_noop_compute.cpp": _PUP_NOOP_COMPUTE_CPP,
}


def ensure_flux3_kernel_files(kernel_dir: str = FLUX3_KERNEL_DIR) -> dict[str, str]:
    os.makedirs(kernel_dir, exist_ok=True)
    paths: dict[str, str] = {}
    for fname, src in _FLUX3_KERNEL_SOURCES.items():
        fpath = os.path.join(kernel_dir, fname)
        if not os.path.exists(fpath) or open(fpath, "r", encoding="utf-8").read() != src:
            with open(fpath, "w", encoding="utf-8") as f:
                f.write(src)
        paths[fname] = fpath
    return paths


class Flux3MeshKernels:
    """MeshProgramDescriptor Blackhole C++ kernels for TP=4 FLUX 3 Transformer + 9B PUP."""

    def __init__(self, mesh, dim: int = 3072, eps: float = FLUX3_LN_EPS, kernel_dir: str = FLUX3_KERNEL_DIR):
        self.mesh = mesh
        self.dim = dim
        self.eps = eps
        self.mesh_cols = int(mesh.shape[1]) if hasattr(mesh, "shape") else 1
        self.paths = ensure_flux3_kernel_files(kernel_dir)
        grid = mesh.compute_with_storage_grid_size()
        self.nx = int(grid.x)
        self.ny = int(grid.y)
        self.ncores = self.nx * self.ny
        self.core_grid = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.nx - 1, self.ny - 1))]
        )
        self.gdn_cores = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(PUP_GDN_HEADS_PER_CARD - 1, 0))]
        )
        self.gdn_rt = [(ttnn.CoreCoord(h, 0), [h]) for h in range(PUP_GDN_HEADS_PER_CARD)]
        self.attn_prep_cores = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(PUP_DEC_ATTN_PREP_CORES - 1, 0))]
        )
        self.attn_prep_rt = [(ttnn.CoreCoord(c, 0), [c]) for c in range(PUP_DEC_ATTN_PREP_CORES)]
        g32_full, g32_rem = divmod(PUP_GDN_CORES_32, self.nx)
        g32_ranges = []
        if g32_full > 0:
            g32_ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.nx - 1, g32_full - 1)))
        if g32_rem > 0:
            g32_ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, g32_full), ttnn.CoreCoord(g32_rem - 1, g32_full)))
        self.gdn32_cores = ttnn.CoreRangeSet(g32_ranges)
        g32_coords = [ttnn.CoreCoord(k % self.nx, k // self.nx) for k in range(PUP_GDN_CORES_32)]
        if hasattr(mesh, "worker_core_from_logical_core"):
            g32_phys = [mesh.worker_core_from_logical_core(c) for c in g32_coords]
            g32_xy = [(int(c.x), int(c.y)) for c in g32_phys]
        else:
            g32_xy = [(int(c.x), int(c.y)) for c in g32_coords]
        self.gdn32_rt = []
        self.gdn32_c_rt = []
        for k, coord in enumerate(g32_coords):
            h = k // PUP_GDN_V_SPLITS
            vc = k % PUP_GDN_V_SPLITS
            peers = []
            for j in range(PUP_GDN_V_SPLITS):
                px, py = g32_xy[h * PUP_GDN_V_SPLITS + j]
                peers.extend((px, py))
            self.gdn32_rt.append((coord, [h, vc] + peers))
            self.gdn32_c_rt.append((coord, [vc]))
        self.core0_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
        self.grid8 = self.gdn_cores
        self.grid8_rt = self.gdn_rt
        self.grid8_swiglu_c_rt = [
            (ttnn.CoreCoord(h, 0), [0, PUP_DEC_SWIGLU_TILES_PER_CORE]) for h in range(PUP_GDN_HEADS_PER_CARD)
        ]
        g16_full, g16_rem = divmod(PUP_DEC_ARGMAX_CORES, self.nx)
        g16_ranges = []
        if g16_full > 0:
            g16_ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.nx - 1, g16_full - 1)))
        if g16_rem > 0:
            g16_ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, g16_full), ttnn.CoreCoord(g16_rem - 1, g16_full)))
        self.grid16 = ttnn.CoreRangeSet(g16_ranges)
        self.grid16_coords = [
            ttnn.CoreCoord(k % self.nx, k // self.nx) for k in range(PUP_DEC_ARGMAX_CORES)
        ]
        self.grid16_rt = [(coord, [k]) for k, coord in enumerate(self.grid16_coords)]
        if hasattr(mesh, "worker_core_from_logical_core"):
            g8_phys = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(h, 0)) for h in range(PUP_GDN_HEADS_PER_CARD)]
            self.grid8_noc_x = [int(c.x) for c in g8_phys]
            self.grid8_noc_y = [int(c.y) for c in g8_phys]
            c0_phys = g8_phys[0]
            self.core0_noc_xy = (int(c0_phys.x), int(c0_phys.y))
        else:
            self.grid8_noc_x = list(range(PUP_GDN_HEADS_PER_CARD))
            self.grid8_noc_y = [0] * PUP_GDN_HEADS_PER_CARD
            self.core0_noc_xy = (0, 0)
        if self.nx >= PUP_GDN_HEADS_PER_CARD and self.ny >= PUP_ARGMAX_64C_Y:
            self.grid64 = ttnn.CoreRangeSet(
                [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(PUP_GDN_HEADS_PER_CARD - 1, PUP_ARGMAX_64C_Y - 1))]
            )
            self.grid64_rt = [
                (ttnn.CoreCoord(x, y), [x, y, self.grid8_noc_x[x], self.grid8_noc_y[x]])
                for y in range(PUP_ARGMAX_64C_Y)
                for x in range(PUP_GDN_HEADS_PER_CARD)
            ]
        else:
            self.grid64 = None
            self.grid64_rt = []
        self.sc_dev = ttnn.from_torch(
            torch.full((1, 1, TILE_SIZE, TILE_SIZE), 1.0 / float(dim), dtype=torch.float32),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self.eps_dev = ttnn.from_torch(
            torch.full((1, 1, TILE_SIZE, TILE_SIZE), float(eps), dtype=torch.float32),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        gdn_c_h = torch.zeros((1, 1, TILE_SIZE, PUP_GDN_CONST_TILES * TILE_SIZE), dtype=torch.float32)
        gdn_c_h[:, :, :, TILE_SIZE : PUP_GDN_CONST_INV128_IDX * TILE_SIZE] = 1.0
        gdn_c_h[:, :, :, PUP_GDN_CONST_INV128_IDX * TILE_SIZE : PUP_GDN_CONST_EPS_IDX * TILE_SIZE] = (
            1.0 / PUP_GDN_VD_DIM
        )
        gdn_c_h[:, :, :, PUP_GDN_CONST_EPS_IDX * TILE_SIZE : PUP_GDN_CONST_TILES * TILE_SIZE] = float(eps)
        self.gdn_consts_dev = ttnn.from_torch(
            gdn_c_h,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        # Pre-built shift matrices [L1, U1, L2, U2, L3, U3] (BF16 exact 0/1) & row masks [0..32] (FP32) for on-card GDN prefill
        sh_h = torch.zeros((1, 1, TILE_SIZE, PUP_GDN_PRE_SHIFT_TILES * TILE_SIZE), dtype=torch.bfloat16)
        for d_off in range(1, PUP_GDN_HEAD_TILES):
            l_off = (d_off - 1) * 2 * TILE_SIZE
            u_off = l_off + TILE_SIZE
            for r in range(d_off, TILE_SIZE):
                sh_h[0, 0, r, l_off + r - d_off] = 1.0
            for r in range(d_off):
                sh_h[0, 0, r, u_off + TILE_SIZE - d_off + r] = 1.0
        self.gdn_shift_dev = ttnn.from_torch(
            sh_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        rm_h = torch.zeros((1, 1, TILE_SIZE, PUP_GDN_PRE_MASK_TILES * TILE_SIZE), dtype=torch.float32)
        for m_rows in range(1, PUP_GDN_PRE_MASK_TILES):
            rm_h[0, 0, :m_rows, m_rows * TILE_SIZE : (m_rows + 1) * TILE_SIZE] = 1.0
        self.gdn_row_masks_dev = ttnn.from_torch(
            rm_h, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self._rt_rows: dict[int, list] = {}
        self._meta_cache: dict[tuple, tuple] = {}

    def close(self) -> None:
        self._meta_cache.clear()
        for t in (self.sc_dev, self.eps_dev, self.gdn_consts_dev, self.gdn_shift_dev, self.gdn_row_masks_dev):
            if t is not None and t.is_allocated():
                ttnn.deallocate(t)

    def _row_rt(self, num_tile_rows: int) -> list:
        rt = self._rt_rows.get(num_tile_rows)
        if rt is None:
            base, rem = divmod(num_tile_rows, self.ncores)
            rt, cur = [], 0
            for y in range(self.ny):
                for x in range(self.nx):
                    nr = base + (1 if (y * self.nx + x) < rem else 0)
                    rt.append((ttnn.CoreCoord(x, y), [cur, cur + nr]))
                    cur += nr
            self._rt_rows[num_tile_rows] = rt
        return rt

    def _cb(self, idx: int, fmt, page: int, pages: int, core_ranges=None) -> ttnn.CBDescriptor:
        return ttnn.CBDescriptor(
            total_size=page * pages,
            core_ranges=core_ranges or self.core_grid,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)],
        )

    @staticmethod
    def build_seg3_tables(m_img, m_ref, m_txt):
        s_i, sc_i, g_i = m_img
        s_t, sc_t, g_t = m_txt
        s_r, sc_r, g_r = m_ref if m_ref is not None else (s_i, sc_i, g_i)
        parts = []
        for a, b, c in ((s_i, s_r, s_t), (sc_i, sc_r, sc_t), (g_i, g_r, g_t)):
            ra = ttnn.repeat(a, (1, TILE_SIZE, 1))
            rb = ttnn.repeat(b, (1, TILE_SIZE, 1))
            rc = ttnn.repeat(c, (1, TILE_SIZE, 1))
            cat = ttnn.concat([ra, rb, rc], dim=1)
            ttnn.deallocate(ra)
            ttnn.deallocate(rb)
            ttnn.deallocate(rc)
            parts.append(cat)
        return parts[0], parts[1], parts[2]

    @staticmethod
    def build_seg1_tables(m_seg):
        s, sc, g = m_seg
        return (
            ttnn.repeat(s, (1, TILE_SIZE, 1)),
            ttnn.repeat(sc, (1, TILE_SIZE, 1)),
            ttnn.repeat(g, (1, TILE_SIZE, 1)),
        )

    def layernorm_seg3(self, x_3d, w_tbl, b_tbl, n_img: int, n_ref: int, out_dtype, sp_mode: bool = False):
        seq_len = int(x_3d.shape[-2])
        dim = int(x_3d.shape[-1])
        st = (seq_len + TILE_SIZE - 1) // TILE_SIZE
        w_t = dim // TILE_SIZE
        r_img_end = n_img // TILE_SIZE
        r_ref_end = (n_img + n_ref) // TILE_SIZE
        out_bit = 1 if out_dtype == ttnn.bfloat8_b else 0
        out_page = BFP8_TILE_BYTES if out_bit else BF16_TILE_BYTES

        out = (
            ttnn.empty_like(x_3d, dtype=out_dtype)
            if sp_mode and hasattr(ttnn, "empty_like")
            else ttnn.empty(
                tuple(x_3d.shape),
                dtype=out_dtype,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        )
        key = ("f3_ln_seg3_v2", st, w_t, r_img_end, r_ref_end, out_bit)
        cached = self._meta_cache.get(key)
        if cached is None:
            rt = self._row_rt(st)
            r_ct = (
                [LN_CB_X, LN_CB_W, LN_CB_B, LN_CB_SC, LN_CB_EPS, w_t, r_img_end, r_ref_end]
                + ttnn.TensorAccessorArgs(x_3d).get_compile_time_args()
                + ttnn.TensorAccessorArgs(w_tbl).get_compile_time_args()
                + ttnn.TensorAccessorArgs(b_tbl).get_compile_time_args()
                + ttnn.TensorAccessorArgs(self.sc_dev).get_compile_time_args()
                + ttnn.TensorAccessorArgs(self.eps_dev).get_compile_time_args()
            )
            w_ct = [LN_CB_OUT, w_t] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
            c_ct = [
                LN_CB_X, LN_CB_W, LN_CB_B, LN_CB_SC, LN_CB_EPS, LN_CB_MEAN, LN_CB_RSTD,
                LN_CB_XC, LN_CB_TMP, LN_CB_OUT, w_t, r_img_end, r_ref_end, LN_CB_ACC, LN_CB_NORM,
            ]
            cbs = [
                self._cb(LN_CB_X, ttnn.bfloat16, BF16_TILE_BYTES, w_t),
                self._cb(LN_CB_W, ttnn.bfloat16, BF16_TILE_BYTES, w_t),
                self._cb(LN_CB_B, ttnn.bfloat16, BF16_TILE_BYTES, w_t),
                self._cb(LN_CB_SC, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(LN_CB_EPS, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(LN_CB_MEAN, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(LN_CB_RSTD, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(LN_CB_XC, ttnn.float32, FP32_TILE_BYTES, w_t),
                self._cb(LN_CB_TMP, ttnn.float32, FP32_TILE_BYTES, FLUX3_LN_SCRATCH_PAGES),
                self._cb(LN_CB_ACC, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(LN_CB_NORM, ttnn.float32, FP32_TILE_BYTES, FLUX3_LN_SCRATCH_PAGES),
                self._cb(LN_CB_OUT, out_dtype, out_page, FLUX3_LN_OUT_PAGES),
            ]
            cached = (rt, r_ct, c_ct, w_ct, cbs, _stable_prog_hash(key))
            self._meta_cache[key] = cached
        rt, r_ct, c_ct, w_ct, cbs, prog_hash = cached
        xa, wa, ba = _dev_addrs(x_3d), _dev_addrs(w_tbl), _dev_addrs(b_tbl)
        sca, epsa, oa = _dev_addrs(self.sc_dev), _dev_addrs(self.eps_dev), _dev_addrs(out)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            seg_off = (d * st) if sp_mode else 0
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_ln_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=r_ct,
                runtime_args=rt,
                common_runtime_args=[xa[d], wa[d], ba[d], sca[d], epsa[d], seg_off],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_ln_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=w_ct,
                runtime_args=rt,
                common_runtime_args=[oa[d]],
                config=ttnn.WriterConfigDescriptor(),
            )
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_ln_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=c_ct,
                runtime_args=rt,
                common_runtime_args=[seg_off],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                    dst_full_sync_en=False,
                ),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        return ttnn.generic_op([x_3d, w_tbl, b_tbl, self.sc_dev, self.eps_dev, out], mpd)

    def addcmul_seg3(
        self, x_3d, p_3d, g_tbl, n_img: int, n_ref: int, sp_mode: bool = False, slice_x_sp: bool = False
    ):
        seq_len = int(p_3d.shape[-2])
        dim = int(p_3d.shape[-1])
        st = (seq_len + TILE_SIZE - 1) // TILE_SIZE
        w_t = dim // TILE_SIZE
        r_img_end = n_img // TILE_SIZE
        r_ref_end = (n_img + n_ref) // TILE_SIZE
        p_bit = 1 if p_3d.dtype == ttnn.bfloat8_b else 0
        p_page = BFP8_TILE_BYTES if p_bit else BF16_TILE_BYTES

        out = (
            ttnn.empty_like(p_3d, dtype=ttnn.bfloat16)
            if sp_mode and hasattr(ttnn, "empty_like")
            else ttnn.empty(
                tuple(p_3d.shape),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        )
        key = ("f3_acm_seg3_v2", st, w_t, r_img_end, r_ref_end, p_bit)
        cached = self._meta_cache.get(key)
        if cached is None:
            rt = self._row_rt(st)
            r_ct = (
                [ACM_CB_X, ACM_CB_P, ACM_CB_G, w_t, r_img_end, r_ref_end]
                + ttnn.TensorAccessorArgs(x_3d).get_compile_time_args()
                + ttnn.TensorAccessorArgs(p_3d).get_compile_time_args()
                + ttnn.TensorAccessorArgs(g_tbl).get_compile_time_args()
            )
            w_ct = [ACM_CB_OUT, w_t] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
            c_ct = [ACM_CB_X, ACM_CB_P, ACM_CB_G, ACM_CB_TMP, ACM_CB_OUT, w_t, r_img_end, r_ref_end]
            cbs = [
                self._cb(ACM_CB_X, ttnn.bfloat16, BF16_TILE_BYTES, FLUX3_ACM_STREAM_PAGES),
                self._cb(ACM_CB_P, p_3d.dtype, p_page, FLUX3_ACM_STREAM_PAGES),
                self._cb(ACM_CB_G, ttnn.bfloat16, BF16_TILE_BYTES, w_t * DOUBLE_BUF),
                self._cb(ACM_CB_TMP, ttnn.bfloat16, BF16_TILE_BYTES, FLUX3_ACM_STREAM_PAGES),
                self._cb(ACM_CB_OUT, ttnn.bfloat16, BF16_TILE_BYTES, FLUX3_ACM_STREAM_PAGES),
            ]
            cached = (rt, r_ct, c_ct, w_ct, cbs, _stable_prog_hash(key))
            self._meta_cache[key] = cached
        rt, r_ct, c_ct, w_ct, cbs, prog_hash = cached
        xa, pa, ga, oa = _dev_addrs(x_3d), _dev_addrs(p_3d), _dev_addrs(g_tbl), _dev_addrs(out)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            seg_off = (d * st) if sp_mode else 0
            x_off = (d * st) if slice_x_sp else 0
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_acm_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=r_ct,
                runtime_args=rt,
                common_runtime_args=[xa[d], pa[d], ga[d], seg_off, x_off],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_acm_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=w_ct,
                runtime_args=rt,
                common_runtime_args=[oa[d]],
                config=ttnn.WriterConfigDescriptor(),
            )
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_acm_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=c_ct,
                runtime_args=rt,
                common_runtime_args=[seg_off],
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
        ttnn.generic_op([x_3d, p_3d, g_tbl, out], mpd)
        return out

    def _get_seg3_mcast_plan(self, st: int, r_img_end: int, r_ref_end: int, sp_mode: bool):
        key = ("seg3_mc", st, r_img_end, r_ref_end, int(sp_mode))
        cached = self._meta_cache.get(key)
        if cached is not None:
            return cached
        base_rt = self._row_rt(st)
        can_mc = hasattr(self.mesh, "worker_core_from_logical_core")
        per_dev_rt: list = []
        per_dev_mc: list[list[int]] = []
        for d in range(self.mesh_cols):
            seg_off = (d * st) if sp_mode else 0
            mc = None
            if can_mc:
                summary = []
                for coord, (rs, re) in base_rt:
                    if rs >= re:
                        summary.append((int(coord.x), int(coord.y), 0, -1))
                    else:
                        g0 = seg_off + rs
                        g1 = seg_off + re - 1
                        s0 = 0 if g0 < r_img_end else (1 if g0 < r_ref_end else 2)
                        s1 = 0 if g1 < r_img_end else (1 if g1 < r_ref_end else 2)
                        summary.append((int(coord.x), int(coord.y), 1 if s0 == s1 else 2, s0 if s0 == s1 else -1))
                mc = plan_rle_row_mcast(summary, self.nx, self.ny)
            if mc is not None:
                y0, y1, num_rx = mc["y0"], mc["y1"], mc["num_rx"]
                c0 = self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(0, y0))
                c1 = self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(self.nx - 1, y1))
                per_dev_mc.append([int(c0.x), int(c0.y), int(c1.x), int(c1.y), int(num_rx)])
                d_rt = []
                for coord, (rs, re) in base_rt:
                    cx, cy = int(coord.x), int(coord.y)
                    role = 1 if (cy == y0 and cx == 0) else (2 if (y0 <= cy <= y1) else 0)
                    d_rt.append((coord, [rs, re, role]))
                per_dev_rt.append(d_rt)
            else:
                per_dev_mc.append([0, 0, 0, 0, 0])
                per_dev_rt.append([(coord, [rs, re, 0]) for coord, (rs, re) in base_rt])
        cached = (per_dev_rt, per_dev_mc)
        self._meta_cache[key] = cached
        return cached

    def addcmul_layernorm_seg3_v2(
        self, x_3d, p_3d, g_tbl, w_tbl, b_tbl, n_img: int, n_ref: int, out_dtype,
        sp_mode: bool = False, slice_x_sp: bool = False,
    ):
        seq_len = int(p_3d.shape[-2])
        dim = int(p_3d.shape[-1])
        st = (seq_len + TILE_SIZE - 1) // TILE_SIZE
        w_t = dim // TILE_SIZE
        r_img_end = n_img // TILE_SIZE
        r_ref_end = (n_img + n_ref) // TILE_SIZE
        out_bit = 1 if out_dtype == ttnn.bfloat8_b else 0
        out_page = BFP8_TILE_BYTES if out_bit else BF16_TILE_BYTES
        p_bit = 1 if p_3d.dtype == ttnn.bfloat8_b else 0
        p_page = BFP8_TILE_BYTES if p_bit else BF16_TILE_BYTES

        out_x = (
            ttnn.empty_like(p_3d, dtype=ttnn.bfloat16)
            if sp_mode and hasattr(ttnn, "empty_like")
            else ttnn.empty(
                tuple(p_3d.shape),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        )
        out_xc = (
            ttnn.empty_like(p_3d, dtype=out_dtype)
            if sp_mode and hasattr(ttnn, "empty_like")
            else ttnn.empty(
                tuple(p_3d.shape),
                dtype=out_dtype,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        )
        key = ("f3_acmln_v4_mcast", st, w_t, r_img_end, r_ref_end, out_bit, p_bit, FLUX3_FUSED_BATCH)
        cached = self._meta_cache.get(key)
        if cached is None:
            rt = self._row_rt(st)
            r_ct = (
                [
                    FUSED_CB_G, FUSED_CB_W, FUSED_CB_B, FUSED_CB_X, FUSED_CB_P, FUSED_CB_SC, FUSED_CB_EPS,
                    w_t, r_img_end, r_ref_end, FLUX3_FUSED_BATCH,
                ]
                + ttnn.TensorAccessorArgs(x_3d).get_compile_time_args()
                + ttnn.TensorAccessorArgs(p_3d).get_compile_time_args()
                + ttnn.TensorAccessorArgs(g_tbl).get_compile_time_args()
                + ttnn.TensorAccessorArgs(w_tbl).get_compile_time_args()
                + ttnn.TensorAccessorArgs(b_tbl).get_compile_time_args()
                + ttnn.TensorAccessorArgs(self.sc_dev).get_compile_time_args()
                + ttnn.TensorAccessorArgs(self.eps_dev).get_compile_time_args()
            )
            w_ct = (
                [FUSED_CB_OUT_X, FUSED_CB_OUT_XC, w_t, FLUX3_FUSED_BATCH]
                + ttnn.TensorAccessorArgs(out_x).get_compile_time_args()
                + ttnn.TensorAccessorArgs(out_xc).get_compile_time_args()
            )
            c_ct = [
                FUSED_CB_G, FUSED_CB_W, FUSED_CB_B, FUSED_CB_X, FUSED_CB_P, FUSED_CB_SC, FUSED_CB_EPS,
                FUSED_CB_MEAN, FUSED_CB_RSTD, FUSED_CB_ACC, FUSED_CB_TMP, FUSED_CB_NORM, FUSED_CB_XNEW, FUSED_CB_XC,
                FUSED_CB_OUT_X, FUSED_CB_OUT_XC, w_t, r_img_end, r_ref_end, FLUX3_FUSED_BATCH,
            ]
            cbs = [
                self._cb(FUSED_CB_G, ttnn.bfloat16, BF16_TILE_BYTES, w_t),
                self._cb(FUSED_CB_W, ttnn.bfloat16, BF16_TILE_BYTES, w_t),
                self._cb(FUSED_CB_B, ttnn.bfloat16, BF16_TILE_BYTES, w_t),
                self._cb(FUSED_CB_X, ttnn.bfloat16, BF16_TILE_BYTES, FLUX3_FUSED_IO_PAGES),
                self._cb(FUSED_CB_P, p_3d.dtype, p_page, FLUX3_FUSED_IO_PAGES),
                self._cb(FUSED_CB_SC, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(FUSED_CB_EPS, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(FUSED_CB_MEAN, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(FUSED_CB_RSTD, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(FUSED_CB_ACC, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(FUSED_CB_TMP, ttnn.float32, FP32_TILE_BYTES, FLUX3_FUSED_BATCH),
                self._cb(FUSED_CB_NORM, ttnn.float32, FP32_TILE_BYTES, FLUX3_FUSED_BATCH),
                self._cb(FUSED_CB_XNEW, ttnn.bfloat16, BF16_TILE_BYTES, w_t),
                self._cb(FUSED_CB_XC, ttnn.float32, FP32_TILE_BYTES, w_t),
                self._cb(FUSED_CB_OUT_X, ttnn.bfloat16, BF16_TILE_BYTES, FLUX3_FUSED_IO_PAGES),
                self._cb(FUSED_CB_OUT_XC, out_dtype, out_page, FLUX3_FUSED_IO_PAGES),
            ]
            sems = [
                ttnn.SemaphoreDescriptor(
                    id=FLUX3_MCAST_SEM_READY, core_type=ttnn.CoreType.WORKER,
                    core_ranges=self.core_grid, initial_value=0,
                ),
                ttnn.SemaphoreDescriptor(
                    id=FLUX3_MCAST_SEM_DONE, core_type=ttnn.CoreType.WORKER,
                    core_ranges=self.core_grid, initial_value=0,
                ),
            ]
            cached = (rt, r_ct, c_ct, w_ct, cbs, sems, _stable_prog_hash(key))
            self._meta_cache[key] = cached
        rt, r_ct, c_ct, w_ct, cbs, sems, prog_hash = cached
        per_dev_rt, per_dev_mc = self._get_seg3_mcast_plan(st, r_img_end, r_ref_end, sp_mode)
        xa, pa, ga = _dev_addrs(x_3d), _dev_addrs(p_3d), _dev_addrs(g_tbl)
        wa, ba = _dev_addrs(w_tbl), _dev_addrs(b_tbl)
        sca, epsa = _dev_addrs(self.sc_dev), _dev_addrs(self.eps_dev)
        oxa, oxca = _dev_addrs(out_x), _dev_addrs(out_xc)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            seg_off = (d * st) if sp_mode else 0
            x_off = (d * st) if slice_x_sp else 0
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_acmln_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=r_ct,
                runtime_args=per_dev_rt[d],
                common_runtime_args=[
                    xa[d], pa[d], ga[d], wa[d], ba[d], sca[d], epsa[d], seg_off, x_off, *per_dev_mc[d],
                ],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_acmln_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=w_ct,
                runtime_args=rt,
                common_runtime_args=[oxa[d], oxca[d]],
                config=ttnn.WriterConfigDescriptor(),
            )
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_acmln_v2_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=c_ct,
                runtime_args=rt,
                common_runtime_args=[seg_off],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                    dst_full_sync_en=False,
                ),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=sems, cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ttnn.generic_op(
            [x_3d, p_3d, g_tbl, w_tbl, b_tbl, self.sc_dev, self.eps_dev, out_x, out_xc],
            mpd,
        )
        return out_x, out_xc

    def pup_gdn_step_tp4(self, all_p, conv_hist, conv_w, gdn_params, state_s, out_buf) -> None:
        """Launch 32-core/card (4x8 V-split) fused FP32 HiFi4 Qwen3.5 GDN decode kernel across all 4 cards."""
        in_mc = all_p.memory_config()
        out_mc = out_buf.memory_config()
        in_bt = (int(in_mc.buffer_type == ttnn.BufferType.L1), str(in_mc.memory_layout))
        out_bt = (int(out_mc.buffer_type == ttnn.BufferType.L1), str(out_mc.memory_layout))
        key = ("f3_pup_gdn_tp4_v7b_32c_fused_ovl", PUP_GDN_CORES_32, in_bt, out_bt)
        cached = self._meta_cache.get(key)
        if cached is None:
            r_ct = (
                [PUP_GDN_K_TILE_OFF, PUP_GDN_V_TILE_OFF, PUP_GDN_Z_TILE_OFF, PUP_GDN_BA_TILE_OFF]
                + ttnn.TensorAccessorArgs(all_p).get_compile_time_args()
                + ttnn.TensorAccessorArgs(conv_hist).get_compile_time_args()
                + ttnn.TensorAccessorArgs(conv_w).get_compile_time_args()
                + ttnn.TensorAccessorArgs(gdn_params).get_compile_time_args()
                + ttnn.TensorAccessorArgs(state_s).get_compile_time_args()
                + ttnn.TensorAccessorArgs(self.gdn_consts_dev).get_compile_time_args()
            )
            w_ct = (
                ttnn.TensorAccessorArgs(state_s).get_compile_time_args()
                + ttnn.TensorAccessorArgs(out_buf).get_compile_time_args()
            )
            cb_specs = [
                (PUP_GDN_CB_IN_X, PUP_GDN_HEAD_TILES * DOUBLE_BUF, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_IN_W, PUP_GDN_HEAD_TILES * DOUBLE_BUF, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_Z, 1, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_NORM_W, 1, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_SCALARS, PUP_GDN_HEAD_TILES, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_S_IN, PUP_GDN_HEAD_TILES, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_SC1, 1, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_Q, PUP_GDN_HEAD_TILES, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_V, 1, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_D, 1, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_BETA, 1, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_K_COL, PUP_GDN_HEAD_TILES, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_DELTA, 1, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_OUT_F32, 1, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_TMP, PUP_GDN_HEAD_TILES, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_TMP2, 1, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_STMP, DOUBLE_BUF, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_S_OUT, PUP_GDN_HEAD_TILES, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_OUT_BF16, 1, ttnn.bfloat16, BF16_TILE_BYTES),
                (PUP_GDN_CB_SCRATCH, PUP_GDN_SCRATCH_PAGES, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_RED1, 1, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_Q_NORM, PUP_GDN_HEAD_TILES, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_K_NORM, PUP_GDN_HEAD_TILES, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_PSUM, 1, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_GSUM, 1, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_W_SCR, 1, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_VSEND, DOUBLE_BUF, ttnn.float32, FP32_TILE_BYTES),
            ]
            cbs = [self._cb(idx, dt, psz, npg, core_ranges=self.gdn32_cores) for idx, npg, dt, psz in cb_specs]
            sems = [
                ttnn.SemaphoreDescriptor(
                    id=PUP_GDN_SEM0_ID, core_type=ttnn.CoreType.WORKER, core_ranges=self.gdn32_cores, initial_value=0,
                ),
                ttnn.SemaphoreDescriptor(
                    id=PUP_GDN_SEM1_ID, core_type=ttnn.CoreType.WORKER, core_ranges=self.gdn32_cores, initial_value=0,
                ),
                ttnn.SemaphoreDescriptor(
                    id=PUP_GDN_SEM2_ID, core_type=ttnn.CoreType.WORKER, core_ranges=self.gdn32_cores, initial_value=0,
                ),
            ]
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_gdn_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.gdn32_cores,
                compile_time_args=[],
                runtime_args=self.gdn32_c_rt,
                common_runtime_args=[],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                    dst_full_sync_en=False,
                ),
            )
            cached = (r_ct, w_ct, cbs, sems, comp, _stable_prog_hash(key))
            self._meta_cache[key] = cached
        r_ct, w_ct, cbs, sems, comp, prog_hash = cached
        aa = _dev_addrs(all_p)
        ha = _dev_addrs(conv_hist)
        ca = _dev_addrs(conv_w)
        pa = _dev_addrs(gdn_params)
        sa = _dev_addrs(state_s)
        oa = _dev_addrs(out_buf)
        kca = _dev_addrs(self.gdn_consts_dev)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_gdn_tp4_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.gdn32_cores,
                compile_time_args=r_ct,
                runtime_args=self.gdn32_rt,
                common_runtime_args=[aa[d], ha[d], ca[d], pa[d], sa[d], kca[d]],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_gdn_tp4_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.gdn32_cores,
                compile_time_args=w_ct,
                runtime_args=self.gdn32_rt,
                common_runtime_args=[sa[d], oa[d], PUP_GDN_SEM0_ID, PUP_GDN_SEM1_ID, PUP_GDN_SEM2_ID],
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=sems, cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ttnn.generic_op([all_p, conv_hist, conv_w, gdn_params, state_s, self.gdn_consts_dev, out_buf], mpd)

    def pup_swiglu_l1(self, gu_l1):
        """Fused 1-op L1 SwiGLU for 1-row PUP decode: [1, 1, 32, 2*M] -> [1, 1, 32, M] BF16 L1."""
        m_half = int(gu_l1.shape[-1]) // 2
        half_t = m_half // TILE_SIZE
        out = ttnn.empty(
            (1, 1, TILE_SIZE, m_half),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        in_bt = int(gu_l1.memory_config().buffer_type == ttnn.BufferType.L1)
        key = ("f3_pup_swiglu_l1", half_t, in_bt)
        cached = self._meta_cache.get(key)
        if cached is None:
            rt = self._row_rt(half_t)
            max_nt = max((r[1][1] - r[1][0] for r in rt), default=1)
            r_ct = [PUP_SWIGLU_CB_G, PUP_SWIGLU_CB_U, half_t] + ttnn.TensorAccessorArgs(gu_l1).get_compile_time_args()
            w_ct = [PUP_SWIGLU_CB_OUT] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
            c_ct = [PUP_SWIGLU_CB_G, PUP_SWIGLU_CB_U, PUP_SWIGLU_CB_TMP, PUP_SWIGLU_CB_OUT]
            cbs = [
                self._cb(PUP_SWIGLU_CB_G, ttnn.bfloat16, BF16_TILE_BYTES, max_nt),
                self._cb(PUP_SWIGLU_CB_U, ttnn.bfloat16, BF16_TILE_BYTES, max_nt),
                self._cb(PUP_SWIGLU_CB_TMP, ttnn.bfloat16, BF16_TILE_BYTES, max_nt),
                self._cb(PUP_SWIGLU_CB_OUT, ttnn.bfloat16, BF16_TILE_BYTES, max_nt),
            ]
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_swiglu_compute.cpp"],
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
            cached = (rt, r_ct, w_ct, cbs, comp, _stable_prog_hash(key))
            self._meta_cache[key] = cached
        rt, r_ct, w_ct, cbs, comp, prog_hash = cached
        ia = _dev_addrs(gu_l1)
        oa = _dev_addrs(out)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_swiglu_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid,
                compile_time_args=r_ct,
                runtime_args=rt,
                common_runtime_args=[ia[d]],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_swiglu_writer.cpp"],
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
        return ttnn.generic_op([gu_l1, out], mpd)

    def pup_gdn_pre_conv_tp4(self, all_dev, conv_w_pre, seq_t: int):
        """100% tile-native FPU 4-tap causal conv1d + SiLU + seq_t masking -> (q_act, k_act, v_act) BF16 TILE."""
        tp_pad = int(all_dev.shape[-2])
        w_all_t = int(all_dev.shape[-1]) // TILE_SIZE
        t_tiles = tp_pad // TILE_SIZE
        q_act = ttnn.empty((1, tp_pad, PUP_GDN_PRE_Q_TILES * TILE_SIZE), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        k_act = ttnn.empty((1, tp_pad, PUP_GDN_PRE_K_TILES * TILE_SIZE), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        v_act = ttnn.empty((1, tp_pad, PUP_GDN_PRE_V_TILES * TILE_SIZE), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        key = ("f3_pup_pre_conv_v1", t_tiles, w_all_t)
        cached = self._meta_cache.get(key)
        if cached is None:
            rt = self._row_rt(t_tiles * PUP_GDN_PRE_QKV_TILES)
            r_ct = (
                [w_all_t]
                + ttnn.TensorAccessorArgs(all_dev).get_compile_time_args()
                + ttnn.TensorAccessorArgs(conv_w_pre).get_compile_time_args()
                + ttnn.TensorAccessorArgs(self.gdn_shift_dev).get_compile_time_args()
                + ttnn.TensorAccessorArgs(self.gdn_row_masks_dev).get_compile_time_args()
            )
            w_ct = (
                ttnn.TensorAccessorArgs(q_act).get_compile_time_args()
                + ttnn.TensorAccessorArgs(k_act).get_compile_time_args()
                + ttnn.TensorAccessorArgs(v_act).get_compile_time_args()
            )
            cbs = [
                self._cb(PUP_PRE_CONV_CB_SHIFT, ttnn.bfloat16, BF16_TILE_BYTES, PUP_GDN_PRE_SHIFT_TILES),
                self._cb(PUP_PRE_CONV_CB_MASK, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(PUP_PRE_CONV_CB_W, ttnn.float32, FP32_TILE_BYTES, PUP_GDN_HEAD_TILES * DOUBLE_BUF),
                self._cb(PUP_PRE_CONV_CB_XCUR, ttnn.bfloat16, BF16_TILE_BYTES, DOUBLE_BUF),
                self._cb(PUP_PRE_CONV_CB_XPREV, ttnn.bfloat16, BF16_TILE_BYTES, DOUBLE_BUF),
                self._cb(PUP_PRE_CONV_CB_TMP, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF),
                self._cb(PUP_PRE_CONV_CB_ACC, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF),
                self._cb(PUP_PRE_CONV_CB_OUT, ttnn.bfloat16, BF16_TILE_BYTES, DOUBLE_BUF),
            ]
            cached = (rt, r_ct, w_ct, cbs, _stable_prog_hash(key))
            self._meta_cache[key] = cached
        rt, r_ct, w_ct, cbs, prog_hash = cached
        aa, wa = _dev_addrs(all_dev), _dev_addrs(conv_w_pre)
        sa, ma = _dev_addrs(self.gdn_shift_dev), _dev_addrs(self.gdn_row_masks_dev)
        qa, ka, va = _dev_addrs(q_act), _dev_addrs(k_act), _dev_addrs(v_act)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_pre_conv_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid, compile_time_args=r_ct, runtime_args=rt,
                common_runtime_args=[aa[d], wa[d], sa[d], ma[d], int(seq_t)],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_pre_conv_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid, compile_time_args=w_ct, runtime_args=rt,
                common_runtime_args=[qa[d], ka[d], va[d]],
                config=ttnn.WriterConfigDescriptor(),
            )
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_pre_conv_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid, compile_time_args=[], runtime_args=rt,
                common_runtime_args=[int(seq_t)],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                    fp32_dest_acc_en=True, dst_full_sync_en=False,
                ),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ttnn.generic_op([all_dev, conv_w_pre, self.gdn_shift_dev, self.gdn_row_masks_dev, q_act, k_act, v_act], mpd)
        return q_act, k_act, v_act

    def pup_gdn_pre_ba_hist_tp4(self, all_dev, gdn_params, conv_hist, seq_t: int):
        """Compute exact FP32 (g, beta) [1, T, 8] masked for t>=seq_t AND update conv_hist in place on 8 cores."""
        tp_pad = int(all_dev.shape[-2])
        w_all_t = int(all_dev.shape[-1]) // TILE_SIZE
        t_tiles = tp_pad // TILE_SIZE
        g_out = ttnn.empty((1, tp_pad, PUP_GDN_HEADS_PER_CARD), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        b_out = ttnn.empty((1, tp_pad, PUP_GDN_HEADS_PER_CARD), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        key = ("f3_pup_pre_ba_v1", t_tiles, w_all_t)
        cached = self._meta_cache.get(key)
        if cached is None:
            base, rem = divmod(t_tiles, PUP_GDN_HEADS_PER_CARD)
            rt, cur = [], 0
            for h in range(PUP_GDN_HEADS_PER_CARD):
                nr = base + (1 if h < rem else 0)
                rt.append((ttnn.CoreCoord(h, 0), [h, cur, cur + nr]))
                cur += nr
            r_ct = (
                [w_all_t]
                + ttnn.TensorAccessorArgs(all_dev).get_compile_time_args()
                + ttnn.TensorAccessorArgs(gdn_params).get_compile_time_args()
                + ttnn.TensorAccessorArgs(conv_hist).get_compile_time_args()
                + ttnn.TensorAccessorArgs(self.gdn_row_masks_dev).get_compile_time_args()
            )
            w_ct = (
                ttnn.TensorAccessorArgs(g_out).get_compile_time_args()
                + ttnn.TensorAccessorArgs(b_out).get_compile_time_args()
            )
            cbs = [
                self._cb(PUP_PRE_BA_CB_A, ttnn.bfloat16, BF16_TILE_BYTES, DOUBLE_BUF, core_ranges=self.gdn_cores),
                self._cb(PUP_PRE_BA_CB_B, ttnn.bfloat16, BF16_TILE_BYTES, DOUBLE_BUF, core_ranges=self.gdn_cores),
                self._cb(PUP_PRE_BA_CB_DTB, ttnn.float32, FP32_TILE_BYTES, 1, core_ranges=self.gdn_cores),
                self._cb(PUP_PRE_BA_CB_EAL, ttnn.float32, FP32_TILE_BYTES, 1, core_ranges=self.gdn_cores),
                self._cb(PUP_PRE_BA_CB_MASK, ttnn.float32, FP32_TILE_BYTES, 1, core_ranges=self.gdn_cores),
                self._cb(PUP_PRE_BA_CB_SCR, ttnn.float32, FP32_TILE_BYTES, PUP_PRE_BA_SCRATCH_PAGES, core_ranges=self.gdn_cores),
                self._cb(PUP_PRE_BA_CB_G, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF, core_ranges=self.gdn_cores),
                self._cb(PUP_PRE_BA_CB_BETA, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF, core_ranges=self.gdn_cores),
            ]
            cached = (rt, r_ct, w_ct, cbs, _stable_prog_hash(key))
            self._meta_cache[key] = cached
        rt, r_ct, w_ct, cbs, prog_hash = cached
        aa, pa, ha = _dev_addrs(all_dev), _dev_addrs(gdn_params), _dev_addrs(conv_hist)
        ma, ga, ba = _dev_addrs(self.gdn_row_masks_dev), _dev_addrs(g_out), _dev_addrs(b_out)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_pre_ba_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.gdn_cores, compile_time_args=r_ct, runtime_args=rt,
                common_runtime_args=[aa[d], pa[d], ha[d], ma[d], int(seq_t)],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_pre_ba_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.gdn_cores, compile_time_args=w_ct, runtime_args=rt,
                common_runtime_args=[ga[d], ba[d]],
                config=ttnn.WriterConfigDescriptor(),
            )
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_pre_ba_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.gdn_cores, compile_time_args=[], runtime_args=rt,
                common_runtime_args=[int(seq_t)],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                    fp32_dest_acc_en=True, dst_full_sync_en=False,
                ),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ttnn.generic_op([all_dev, gdn_params, conv_hist, self.gdn_row_masks_dev, g_out, b_out], mpd)
        return g_out, b_out

    def pup_gdn_pre_norm_gate_tp4(self, o_hm, all_dev, norm_w_pre):
        """Fused FP32 RMSNorm + silu(z) gate + head-concat: o_hm [8, T, 128] -> o_gated [1, 1, T, 1024] BF16 TILE."""
        tp_pad = int(all_dev.shape[-2])
        w_all_t = int(all_dev.shape[-1]) // TILE_SIZE
        t_tiles = tp_pad // TILE_SIZE
        out = ttnn.empty(
            (1, 1, tp_pad, PUP_GDN_HEADS_PER_CARD * PUP_GDN_HEAD_TILES * TILE_SIZE),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        key = ("f3_pup_pre_ng_v1", t_tiles, w_all_t)
        cached = self._meta_cache.get(key)
        if cached is None:
            rt = self._row_rt(t_tiles * PUP_GDN_HEADS_PER_CARD)
            r_ct = (
                [w_all_t, t_tiles]
                + ttnn.TensorAccessorArgs(o_hm).get_compile_time_args()
                + ttnn.TensorAccessorArgs(all_dev).get_compile_time_args()
                + ttnn.TensorAccessorArgs(norm_w_pre).get_compile_time_args()
                + ttnn.TensorAccessorArgs(self.gdn_consts_dev).get_compile_time_args()
            )
            w_ct = ttnn.TensorAccessorArgs(out).get_compile_time_args()
            cbs = [
                self._cb(PUP_PRE_NG_CB_O, ttnn.float32, FP32_TILE_BYTES, PUP_GDN_HEAD_TILES * DOUBLE_BUF),
                self._cb(PUP_PRE_NG_CB_Z, ttnn.bfloat16, BF16_TILE_BYTES, PUP_GDN_HEAD_TILES * DOUBLE_BUF),
                self._cb(PUP_PRE_NG_CB_NW, ttnn.float32, FP32_TILE_BYTES, PUP_GDN_HEAD_TILES),
                self._cb(PUP_PRE_NG_CB_SC128, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(PUP_PRE_NG_CB_RED1, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(PUP_PRE_NG_CB_STMP, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(PUP_PRE_NG_CB_TMP, ttnn.float32, FP32_TILE_BYTES, PUP_GDN_HEAD_TILES),
                self._cb(PUP_PRE_NG_CB_TMP2, ttnn.float32, FP32_TILE_BYTES, PUP_GDN_HEAD_TILES),
                self._cb(PUP_PRE_NG_CB_OUT, ttnn.bfloat16, BF16_TILE_BYTES, PUP_GDN_HEAD_TILES * DOUBLE_BUF),
            ]
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_pre_ng_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid, compile_time_args=[], runtime_args=rt,
                common_runtime_args=[],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                    fp32_dest_acc_en=True, dst_full_sync_en=False,
                ),
            )
            cached = (rt, r_ct, w_ct, cbs, comp, _stable_prog_hash(key))
            self._meta_cache[key] = cached
        rt, r_ct, w_ct, cbs, comp, prog_hash = cached
        oha, aa, nwa = _dev_addrs(o_hm), _dev_addrs(all_dev), _dev_addrs(norm_w_pre)
        kca, oa = _dev_addrs(self.gdn_consts_dev), _dev_addrs(out)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_pre_ng_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid, compile_time_args=r_ct, runtime_args=rt,
                common_runtime_args=[oha[d], aa[d], nwa[d], kca[d]],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_pre_ng_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.core_grid, compile_time_args=w_ct, runtime_args=rt,
                common_runtime_args=[oa[d]],
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ttnn.generic_op([o_hm, all_dev, norm_w_pre, self.gdn_consts_dev, out], mpd)
        return out

    def pup_swiglu_sh16_to_sh8(self, gu_sh16, out_mem):
        """Fused 16-core local-L1 SwiGLU reading local gu_sh16 [32,6144] -> 8-core WIDTH_SHARDED [32,3072]."""
        nt = PUP_DEC_SWIGLU_TILES_PER_CORE_16
        out = ttnn.empty(
            (1, 1, TILE_SIZE, PUP_DEC_SWIGLU_HALF_COLS),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=out_mem,
        )
        key = ("f3_pup_dec_swiglu_sh16_to_8_v3_16c", nt)
        cached = self._meta_cache.get(key)
        if cached is None:
            w_rt = [
                (coord, [self.grid8_noc_x[k // 2], self.grid8_noc_y[k // 2], k & 1])
                for k, coord in enumerate(self.grid16_coords)
            ]
            c_ct = [PUP_SWIGLU_CB_G, PUP_SWIGLU_CB_U, PUP_SWIGLU_CB_TMP, PUP_SWIGLU_CB_OUT, nt]
            cbs = [
                self._cb(PUP_SWIGLU_CB_G, ttnn.bfloat16, BF16_TILE_BYTES, nt, core_ranges=self.grid16),
                self._cb(PUP_SWIGLU_CB_U, ttnn.bfloat16, BF16_TILE_BYTES, nt, core_ranges=self.grid16),
                self._cb(PUP_SWIGLU_CB_TMP, ttnn.bfloat16, BF16_TILE_BYTES, nt, core_ranges=self.grid16),
                self._cb(PUP_SWIGLU_CB_OUT, ttnn.bfloat16, BF16_TILE_BYTES, nt, core_ranges=self.grid16),
            ]
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_dec_swiglu_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.grid16, compile_time_args=c_ct, runtime_args=[],
                common_runtime_args=[],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                    fp32_dest_acc_en=True, dst_full_sync_en=False,
                ),
            )
            cached = (w_rt, cbs, comp, _stable_prog_hash(key))
            self._meta_cache[key] = cached
        w_rt, cbs, comp, prog_hash = cached
        ga, oa = _dev_addrs(gu_sh16), _dev_addrs(out)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_dec_swiglu_sh_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.grid16, compile_time_args=[nt], runtime_args=[],
                common_runtime_args=[ga[d]],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_dec_swiglu_sh_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.grid16, compile_time_args=[nt], runtime_args=w_rt,
                common_runtime_args=[oa[d]],
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        return ttnn.generic_op([gu_sh16, out], mpd)

    def pup_add_rmsnorm_sh8(self, h_sh8, delta_sh8, w_tiled, out_mem):
        """Fused 8-core L1 residual add + FP32 RMSNorm: (h_sh8 + delta_sh8) -> (h_out_sh8, norm_out_sh8)."""
        nt = PUP_DEC_RMS_TILES_PER_CORE
        h_out = ttnn.empty(
            (1, 1, TILE_SIZE, PUP_DEC_RMS_DIM),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=out_mem,
        )
        n_out = ttnn.empty(
            (1, 1, TILE_SIZE, PUP_DEC_RMS_DIM),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=out_mem,
        )
        key = ("f3_pup_dec_add_rms_sh8_v1", nt)
        cached = self._meta_cache.get(key)
        if cached is None:
            r_ct = (
                [nt]
                + ttnn.TensorAccessorArgs(w_tiled).get_compile_time_args()
                + ttnn.TensorAccessorArgs(self.gdn_consts_dev).get_compile_time_args()
            )
            cbs = [
                self._cb(PUP_DEC_RMS_CB_H, ttnn.bfloat16, BF16_TILE_BYTES, nt, core_ranges=self.grid8),
                self._cb(PUP_DEC_RMS_CB_D, ttnn.bfloat16, BF16_TILE_BYTES, nt, core_ranges=self.grid8),
                self._cb(PUP_DEC_RMS_CB_W, ttnn.bfloat16, BF16_TILE_BYTES, nt, core_ranges=self.grid8),
                self._cb(PUP_DEC_RMS_CB_SC1, ttnn.float32, FP32_TILE_BYTES, 1, core_ranges=self.grid8),
                self._cb(PUP_DEC_RMS_CB_RED1, ttnn.float32, FP32_TILE_BYTES, 1, core_ranges=self.grid8),
                self._cb(PUP_DEC_RMS_CB_PSUM, ttnn.float32, FP32_TILE_BYTES, 1, core_ranges=self.grid8),
                self._cb(PUP_DEC_RMS_CB_GSUM, ttnn.float32, FP32_TILE_BYTES, 1, core_ranges=self.grid8),
                self._cb(PUP_DEC_RMS_CB_INV, ttnn.float32, FP32_TILE_BYTES, 1, core_ranges=self.grid8),
                self._cb(PUP_DEC_RMS_CB_HFP, ttnn.float32, FP32_TILE_BYTES, nt, core_ranges=self.grid8),
                self._cb(PUP_DEC_RMS_CB_TMP, ttnn.float32, FP32_TILE_BYTES, PUP_GDN_HEAD_TILES, core_ranges=self.grid8),
                self._cb(PUP_DEC_RMS_CB_SCR, ttnn.float32, FP32_TILE_BYTES, 1, core_ranges=self.grid8),
                self._cb(PUP_DEC_RMS_CB_HOUT, ttnn.bfloat16, BF16_TILE_BYTES, nt, core_ranges=self.grid8),
                self._cb(PUP_DEC_RMS_CB_NOUT, ttnn.bfloat16, BF16_TILE_BYTES, nt, core_ranges=self.grid8),
            ]
            sems = [
                ttnn.SemaphoreDescriptor(
                    id=PUP_DEC_RMS_SEM0_ID, core_type=ttnn.CoreType.WORKER, core_ranges=self.grid8, initial_value=0,
                ),
                ttnn.SemaphoreDescriptor(
                    id=PUP_DEC_RMS_SEM1_ID, core_type=ttnn.CoreType.WORKER, core_ranges=self.grid8, initial_value=0,
                ),
            ]
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_dec_rms_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.grid8, compile_time_args=[nt], runtime_args=[],
                common_runtime_args=[],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                    fp32_dest_acc_en=True, dst_full_sync_en=False,
                ),
            )
            cached = (r_ct, cbs, sems, comp, _stable_prog_hash(key))
            self._meta_cache[key] = cached
        r_ct, cbs, sems, comp, prog_hash = cached
        ha, da, wa = _dev_addrs(h_sh8), _dev_addrs(delta_sh8), _dev_addrs(w_tiled)
        kca, hoa, noa = _dev_addrs(self.gdn_consts_dev), _dev_addrs(h_out), _dev_addrs(n_out)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_dec_rms_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.grid8, compile_time_args=r_ct, runtime_args=self.grid8_rt,
                common_runtime_args=[ha[d], da[d], wa[d], kca[d]],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_dec_rms_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.grid8, compile_time_args=[nt], runtime_args=self.grid8_rt,
                common_runtime_args=(
                    [hoa[d], noa[d], PUP_DEC_RMS_SEM0_ID, PUP_DEC_RMS_SEM1_ID]
                    + self.grid8_noc_x
                    + self.grid8_noc_y
                ),
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=sems, cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ttnn.generic_op([h_sh8, delta_sh8, w_tiled, self.gdn_consts_dev, h_out, n_out], mpd)
        return h_out, n_out

    def pup_attn_prep_l1(self, qkv_sh8, q_norm, k_norm, cos_l1, sin_l1, kv_sh_mem, q_out=None):
        """Fused 5-core FPU/SFPU decode Attn prep: slice Q/K/V + FP32 QK-RMSNorm + 64d partial-RoPE -> (q_dram, k_sh, v_sh)."""
        q_dram = (
            q_out
            if q_out is not None
            else ttnn.empty(
                (1, 1, PUP_DEC_ATTN_NH_LOCAL, PUP_DEC_ATTN_HD),
                dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        )
        k_sh = ttnn.empty(
            (1, 1, TILE_SIZE, PUP_DEC_ATTN_HD),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=kv_sh_mem,
        )
        v_sh = ttnn.empty(
            (1, 1, TILE_SIZE, PUP_DEC_ATTN_HD),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=kv_sh_mem,
        )
        qkv_mc = qkv_sh8.memory_config()
        key = ("f3_pup_dec_attn_prep_v2_5c_fpu", int(qkv_mc.buffer_type == ttnn.BufferType.L1), str(qkv_mc.memory_layout))
        cached = self._meta_cache.get(key)
        if cached is None:
            r_ct = (
                ttnn.TensorAccessorArgs(qkv_sh8).get_compile_time_args()
                + ttnn.TensorAccessorArgs(q_norm).get_compile_time_args()
                + ttnn.TensorAccessorArgs(k_norm).get_compile_time_args()
                + ttnn.TensorAccessorArgs(cos_l1).get_compile_time_args()
                + ttnn.TensorAccessorArgs(sin_l1).get_compile_time_args()
                + ttnn.TensorAccessorArgs(self.gdn_consts_dev).get_compile_time_args()
            )
            w_ct = ttnn.TensorAccessorArgs(q_dram).get_compile_time_args()
            cbs = [
                self._cb(PUP_DEC_ATTN_PREP_CB_X, ttnn.bfloat16, BF16_TILE_BYTES, PUP_DEC_ATTN_PREP_TILES, core_ranges=self.attn_prep_cores),
                self._cb(PUP_DEC_ATTN_PREP_CB_W, ttnn.bfloat16, BF16_TILE_BYTES, PUP_DEC_ATTN_PREP_TILES, core_ranges=self.attn_prep_cores),
                self._cb(PUP_DEC_ATTN_PREP_CB_COS, ttnn.bfloat16, BF16_TILE_BYTES, PUP_DEC_ATTN_PREP_ROPE_TILES, core_ranges=self.attn_prep_cores),
                self._cb(PUP_DEC_ATTN_PREP_CB_SIN, ttnn.bfloat16, BF16_TILE_BYTES, PUP_DEC_ATTN_PREP_ROPE_TILES, core_ranges=self.attn_prep_cores),
                self._cb(PUP_DEC_ATTN_PREP_CB_SC1, ttnn.float32, FP32_TILE_BYTES, 1, core_ranges=self.attn_prep_cores),
                self._cb(PUP_DEC_ATTN_PREP_CB_XFP, ttnn.float32, FP32_TILE_BYTES, PUP_DEC_ATTN_PREP_TILES, core_ranges=self.attn_prep_cores),
                self._cb(PUP_DEC_ATTN_PREP_CB_RED1, ttnn.float32, FP32_TILE_BYTES, 1, core_ranges=self.attn_prep_cores),
                self._cb(PUP_DEC_ATTN_PREP_CB_INV, ttnn.float32, FP32_TILE_BYTES, 1, core_ranges=self.attn_prep_cores),
                self._cb(PUP_DEC_ATTN_PREP_CB_NORM, ttnn.float32, FP32_TILE_BYTES, PUP_DEC_ATTN_PREP_TILES, core_ranges=self.attn_prep_cores),
                self._cb(PUP_DEC_ATTN_PREP_CB_TMP, ttnn.float32, FP32_TILE_BYTES, PUP_DEC_ATTN_PREP_ROPE_TILES, core_ranges=self.attn_prep_cores),
                self._cb(PUP_DEC_ATTN_PREP_CB_WSCR, ttnn.bfloat16, BF16_TILE_BYTES, PUP_DEC_ATTN_PREP_SCR_PAGES, core_ranges=self.attn_prep_cores),
                self._cb(PUP_DEC_ATTN_PREP_CB_OUT, ttnn.bfloat16, BF16_TILE_BYTES, PUP_DEC_ATTN_PREP_TILES, core_ranges=self.attn_prep_cores),
            ]
            sems = [
                ttnn.SemaphoreDescriptor(
                    id=PUP_DEC_ATTN_PREP_SEM0_ID,
                    core_type=ttnn.CoreType.WORKER,
                    core_ranges=self.attn_prep_cores,
                    initial_value=0,
                ),
            ]
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_dec_attn_prep_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.attn_prep_cores, compile_time_args=[], runtime_args=[],
                common_runtime_args=[],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                    fp32_dest_acc_en=True, dst_full_sync_en=False,
                ),
            )
            cached = (r_ct, w_ct, cbs, sems, comp, _stable_prog_hash(key))
            self._meta_cache[key] = cached
        r_ct, w_ct, cbs, sems, comp, prog_hash = cached
        qkva, qna, kna = _dev_addrs(qkv_sh8), _dev_addrs(q_norm), _dev_addrs(k_norm)
        ca, sa, kca = _dev_addrs(cos_l1), _dev_addrs(sin_l1), _dev_addrs(self.gdn_consts_dev)
        qda, ksa, vsa = _dev_addrs(q_dram), _dev_addrs(k_sh), _dev_addrs(v_sh)
        c0_x, c0_y = self.core0_noc_xy
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_dec_attn_prep_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.attn_prep_cores, compile_time_args=r_ct, runtime_args=self.attn_prep_rt,
                common_runtime_args=[qkva[d], qna[d], kna[d], ca[d], sa[d], kca[d], vsa[d]],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_dec_attn_prep_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.attn_prep_cores, compile_time_args=w_ct, runtime_args=self.attn_prep_rt,
                common_runtime_args=[qda[d], ksa[d], PUP_DEC_ATTN_PREP_SEM0_ID, c0_x, c0_y],
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=sems, cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ttnn.generic_op([qkv_sh8, q_norm, k_norm, cos_l1, sin_l1, self.gdn_consts_dev, q_dram, k_sh, v_sh], mpd)
        return q_dram, k_sh, v_sh

    def pup_attn_gate_sh8(self, sdpa_o, qkv_sh8, out_mem):
        """Fused 8-core decode Attn flatten + sigmoid(gate) multiply -> WIDTH_SHARDED [32, 1024] L1."""
        out = ttnn.empty(
            (1, 1, TILE_SIZE, PUP_DEC_ATTN_GATE_DIM),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=out_mem,
        )
        ao_mc, qkv_mc = sdpa_o.memory_config(), qkv_sh8.memory_config()
        key = (
            "f3_pup_dec_attn_gate_v1",
            int(ao_mc.buffer_type == ttnn.BufferType.L1), str(ao_mc.memory_layout),
            int(qkv_mc.buffer_type == ttnn.BufferType.L1), str(qkv_mc.memory_layout),
        )
        cached = self._meta_cache.get(key)
        if cached is None:
            r_ct = (
                ttnn.TensorAccessorArgs(sdpa_o).get_compile_time_args()
                + ttnn.TensorAccessorArgs(qkv_sh8).get_compile_time_args()
            )
            cbs = [
                self._cb(PUP_DEC_ATTN_GATE_CB_A, ttnn.bfloat16, BF16_TILE_BYTES, PUP_DEC_ATTN_GATE_TILES, core_ranges=self.grid8),
                self._cb(PUP_DEC_ATTN_GATE_CB_G, ttnn.bfloat16, BF16_TILE_BYTES, PUP_DEC_ATTN_GATE_TILES, core_ranges=self.grid8),
                self._cb(PUP_DEC_ATTN_GATE_CB_SIG, ttnn.bfloat16, BF16_TILE_BYTES, PUP_DEC_ATTN_GATE_TILES, core_ranges=self.grid8),
                self._cb(PUP_DEC_ATTN_GATE_CB_OUT, ttnn.bfloat16, BF16_TILE_BYTES, PUP_DEC_ATTN_GATE_TILES, core_ranges=self.grid8),
            ]
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_dec_attn_gate_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.grid8, compile_time_args=[], runtime_args=[],
                common_runtime_args=[],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                    fp32_dest_acc_en=True, dst_full_sync_en=False,
                ),
            )
            cached = (r_ct, cbs, comp, _stable_prog_hash(key))
            self._meta_cache[key] = cached
        r_ct, cbs, comp, prog_hash = cached
        aoa, qkva, oa = _dev_addrs(sdpa_o), _dev_addrs(qkv_sh8), _dev_addrs(out)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_dec_attn_gate_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.grid8, compile_time_args=r_ct, runtime_args=self.grid8_rt,
                common_runtime_args=[aoa[d], qkva[d]],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_dec_attn_gate_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.grid8, compile_time_args=[], runtime_args=[],
                common_runtime_args=[oa[d]],
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ttnn.generic_op([sdpa_o, qkv_sh8, out], mpd)
        return out

    def pup_argmax_max_l1(
        self, lg0_sh, lg1_sh=None, vocab_local: int = PUP_DEC_ARGMAX_VOCAB_LOCAL,
        col_base: int = 0, prev_val=None, prev_idx=None,
    ):
        """Fused 8- or 16-core L1 argmax+max over 1 or 2 WIDTH_SHARDED logit slices (optionally folding prev_val/prev_idx)."""
        part_cols = int(lg0_sh.shape[-1])
        lg_spec = lg0_sh.memory_config().shard_spec
        n_cores = int(lg_spec.grid.num_cores()) if lg_spec is not None else PUP_DEC_ARGMAX_CORES
        use_8c = n_cores == PUP_DEC_ARGMAX_CORES_8
        grid = self.grid8 if use_8c else self.grid16
        rt_args = self.grid8_rt if use_8c else self.grid16_rt
        tpc = (part_cols // TILE_SIZE) // n_cores
        has_prev = int(prev_val is not None and prev_idx is not None)
        has_lg1 = int(lg1_sh is not None)
        val_out = ttnn.empty(
            (1, 1, 1, 1), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh, memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        idx_out = ttnn.empty(
            (1, 1, 1, 1), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh, memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        pv_t = prev_val if has_prev else val_out
        pi_t = prev_idx if has_prev else idx_out
        lg1_t = lg1_sh if has_lg1 else lg0_sh
        key = ("f3_pup_dec_argmax_l1_v4", n_cores, tpc, part_cols, int(vocab_local), int(col_base), has_prev, has_lg1)
        cached = self._meta_cache.get(key)
        if cached is None:
            r_ct = (
                [tpc, part_cols, int(vocab_local), n_cores, int(col_base), has_prev, has_lg1]
                + ttnn.TensorAccessorArgs(val_out).get_compile_time_args()
                + ttnn.TensorAccessorArgs(idx_out).get_compile_time_args()
                + ttnn.TensorAccessorArgs(pv_t).get_compile_time_args()
                + ttnn.TensorAccessorArgs(pi_t).get_compile_time_args()
            )
            cbs = [
                self._cb(0, ttnn.bfloat16, BF16_TILE_BYTES, PUP_DEC_ARGMAX_SCR_PAGES, core_ranges=grid),
            ]
            sems = [
                ttnn.SemaphoreDescriptor(
                    id=PUP_DEC_ARGMAX_SEM0_ID, core_type=ttnn.CoreType.WORKER, core_ranges=grid, initial_value=0,
                ),
            ]
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_noop_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=grid, compile_time_args=[], runtime_args=[],
                common_runtime_args=[],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                    fp32_dest_acc_en=False, dst_full_sync_en=False,
                ),
            )
            cached = (r_ct, cbs, sems, comp, _stable_prog_hash(key))
            self._meta_cache[key] = cached
        r_ct, cbs, sems, comp, prog_hash = cached
        l0a, l1a = _dev_addrs(lg0_sh), _dev_addrs(lg1_t)
        va, ia = _dev_addrs(val_out), _dev_addrs(idx_out)
        pva, pia = _dev_addrs(pv_t), _dev_addrs(pi_t)
        c0_x, c0_y = self.core0_noc_xy
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_dec_argmax_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=grid, compile_time_args=r_ct, runtime_args=rt_args,
                common_runtime_args=[
                    l0a[d], l1a[d], va[d], ia[d], PUP_DEC_ARGMAX_SEM0_ID, c0_x, c0_y,
                    d * int(vocab_local), pva[d], pia[d],
                ],
                config=ttnn.ReaderConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, comp], semaphores=sems, cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        io_tensors = [lg0_sh, val_out, idx_out]
        if has_lg1:
            io_tensors.append(lg1_sh)
        if has_prev:
            io_tensors.extend([prev_val, prev_idx])
        ttnn.generic_op(io_tensors, mpd)
        return val_out, idx_out

    def pup_argmax_pair_l1(
        self, lg0_sh, lg1_sh=None, vocab_local: int = PUP_DEC_ARGMAX_VOCAB_LOCAL,
        n_rows: int = 1, col_base: int = 0, prev_pair=None,
    ):
        """Fused 8/16-core L1 single- or dual-slice argmax over n_rows (1..16) -> 16B-aligned [1, 1, n_rows, 4] UINT32 RM."""
        if not (1 <= int(n_rows) <= PUP_DEC_ARGMAX_MAX_ROWS):
            raise ValueError(f"pup_argmax_pair_l1 n_rows={n_rows} must be in [1, {PUP_DEC_ARGMAX_MAX_ROWS}]")
        part_cols = int(lg0_sh.shape[-1])
        lg_spec = lg0_sh.memory_config().shard_spec
        n_cores = int(lg_spec.grid.num_cores()) if lg_spec is not None else PUP_DEC_ARGMAX_CORES_8
        use_8c = n_cores == PUP_DEC_ARGMAX_CORES_8
        grid = self.grid8 if use_8c else self.grid16
        rt_args = self.grid8_rt if use_8c else self.grid16_rt
        tpc = (part_cols // TILE_SIZE) // n_cores
        has_prev = int(prev_pair is not None)
        has_lg1 = int(lg1_sh is not None)
        pair_out = ttnn.empty(
            (1, 1, int(n_rows), PUP_DEC_ARGMAX_PAIR_COLS),
            dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh, memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        prev_t = prev_pair if has_prev else pair_out
        if (
            use_8c
            and not has_lg1
            and int(n_rows) > 1
            and self.grid64 is not None
            and tpc <= PUP_ARGMAX_64C_Y * PUP_ARGMAX_64C_TILE_CB_PAGES
        ):
            key = ("f3_pup_dec_argmax_pair_64c_v1", tpc, int(vocab_local), int(n_rows), int(col_base), has_prev)
            cached = self._meta_cache.get(key)
            if cached is None:
                ta_args = (
                    ttnn.TensorAccessorArgs(pair_out).get_compile_time_args()
                    + ttnn.TensorAccessorArgs(prev_t).get_compile_time_args()
                )
                r_ct = [tpc, int(vocab_local), int(n_rows), int(col_base), has_prev, 0] + ta_args
                w_ct = [tpc, int(vocab_local), int(n_rows), int(col_base), has_prev, 1] + ta_args
                cbs = [
                    self._cb(0, ttnn.bfloat16, BF16_TILE_BYTES, PUP_ARGMAX_64C_TILE_CB_PAGES, core_ranges=self.grid64),
                    self._cb(1, ttnn.bfloat16, BF16_TILE_BYTES, PUP_ARGMAX_64C_SCR_PAGES, core_ranges=self.grid64),
                ]
                sems = [
                    ttnn.SemaphoreDescriptor(
                        id=PUP_DEC_ARGMAX_SEM0_ID, core_type=ttnn.CoreType.WORKER, core_ranges=self.grid64, initial_value=0,
                    ),
                    ttnn.SemaphoreDescriptor(
                        id=PUP_DEC_ARGMAX_SEM1_ID, core_type=ttnn.CoreType.WORKER, core_ranges=self.grid64, initial_value=0,
                    ),
                ]
                comp = ttnn.KernelDescriptor(
                    kernel_source=self.paths["f3_pup_noop_compute.cpp"],
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.grid64, compile_time_args=[], runtime_args=[], common_runtime_args=[],
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                        fp32_dest_acc_en=False, dst_full_sync_en=False,
                    ),
                )
                cached = (r_ct, w_ct, cbs, sems, comp, _stable_prog_hash(key))
                self._meta_cache[key] = cached
            r_ct, w_ct, cbs, sems, comp, prog_hash = cached
            l0a, pa, pva = _dev_addrs(lg0_sh), _dev_addrs(pair_out), _dev_addrs(prev_t)
            c0_x, c0_y = self.core0_noc_xy
            mpd = ttnn.MeshProgramDescriptor()
            for d in range(self.mesh_cols):
                cargs = [
                    l0a[d], pa[d], PUP_DEC_ARGMAX_SEM0_ID, PUP_DEC_ARGMAX_SEM1_ID,
                    c0_x, c0_y, d * int(vocab_local), pva[d],
                ]
                reader = ttnn.KernelDescriptor(
                    kernel_source=self.paths["f3_pup_dec_argmax_pair_64c.cpp"],
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.grid64, compile_time_args=r_ct, runtime_args=self.grid64_rt,
                    common_runtime_args=cargs, config=ttnn.ReaderConfigDescriptor(),
                )
                writer = ttnn.KernelDescriptor(
                    kernel_source=self.paths["f3_pup_dec_argmax_pair_64c.cpp"],
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.grid64, compile_time_args=w_ct, runtime_args=self.grid64_rt,
                    common_runtime_args=cargs, config=ttnn.WriterConfigDescriptor(),
                )
                prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=sems, cbs=cbs)
                prog.custom_program_hash = prog_hash
                coord = ttnn.MeshCoordinate(0, d)
                mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
            io_tensors = [lg0_sh, pair_out] + ([prev_pair] if has_prev else [])
            ttnn.generic_op(io_tensors, mpd)
            return pair_out
        lg1_t = lg1_sh if has_lg1 else lg0_sh
        key = (
            "f3_pup_dec_argmax_pair_v2", n_cores, tpc, part_cols,
            int(vocab_local), int(n_rows), int(col_base), has_prev, has_lg1,
        )
        cached = self._meta_cache.get(key)
        if cached is None:
            r_ct = (
                [tpc, part_cols, int(vocab_local), n_cores, int(n_rows), int(col_base), has_prev, has_lg1]
                + ttnn.TensorAccessorArgs(pair_out).get_compile_time_args()
                + ttnn.TensorAccessorArgs(prev_t).get_compile_time_args()
            )
            cbs = [
                self._cb(0, ttnn.bfloat16, BF16_TILE_BYTES, PUP_DEC_ARGMAX_SCR_PAGES, core_ranges=grid),
            ]
            sems = [
                ttnn.SemaphoreDescriptor(
                    id=PUP_DEC_ARGMAX_SEM0_ID, core_type=ttnn.CoreType.WORKER, core_ranges=grid, initial_value=0,
                ),
            ]
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_noop_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=grid, compile_time_args=[], runtime_args=[],
                common_runtime_args=[],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                    fp32_dest_acc_en=False, dst_full_sync_en=False,
                ),
            )
            cached = (r_ct, cbs, sems, comp, _stable_prog_hash(key))
            self._meta_cache[key] = cached
        r_ct, cbs, sems, comp, prog_hash = cached
        l0a, l1a, pa, pva = _dev_addrs(lg0_sh), _dev_addrs(lg1_t), _dev_addrs(pair_out), _dev_addrs(prev_t)
        c0_x, c0_y = self.core0_noc_xy
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_dec_argmax_pair_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=grid, compile_time_args=r_ct, runtime_args=rt_args,
                common_runtime_args=[
                    l0a[d], l1a[d], pa[d], PUP_DEC_ARGMAX_SEM0_ID, c0_x, c0_y, d * int(vocab_local), pva[d],
                ],
                config=ttnn.ReaderConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, comp], semaphores=sems, cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        io_tensors = [lg0_sh, pair_out]
        if has_lg1:
            io_tensors.append(lg1_sh)
        if has_prev:
            io_tensors.append(prev_pair)
        ttnn.generic_op(io_tensors, mpd)
        return pair_out

    def pup_select_tp_winner(self, gathered_pairs, tp: int, n_rows: int = 1):
        """1-core RISC-V global winner selection across tp gathered [1, 1, tp*n_rows, 4] UINT32 pairs -> [1, n_rows]."""
        out_page_bytes = int(n_rows) * PUP_DEC_ARGMAX_UINT32_BYTES
        out_ids = ttnn.empty(
            (1, int(n_rows)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh, memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        g_mc = gathered_pairs.memory_config()
        key = (
            "f3_pup_select_tp_winner_v1", int(tp), int(n_rows),
            int(g_mc.buffer_type == ttnn.BufferType.L1), str(g_mc.memory_layout),
        )
        cached = self._meta_cache.get(key)
        if cached is None:
            core0 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
            r_ct = (
                [int(tp), int(n_rows), out_page_bytes]
                + ttnn.TensorAccessorArgs(gathered_pairs).get_compile_time_args()
                + ttnn.TensorAccessorArgs(out_ids).get_compile_time_args()
            )
            cbs = [
                self._cb(0, ttnn.bfloat16, BF16_TILE_BYTES, PUP_DEC_ARGMAX_SCR_PAGES, core_ranges=core0),
            ]
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_noop_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core0, compile_time_args=[], runtime_args=[],
                common_runtime_args=[],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                    fp32_dest_acc_en=False, dst_full_sync_en=False,
                ),
            )
            cached = (core0, r_ct, cbs, comp, _stable_prog_hash(key))
            self._meta_cache[key] = cached
        core0, r_ct, cbs, comp, prog_hash = cached
        ga, oa = _dev_addrs(gathered_pairs), _dev_addrs(out_ids)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_select_tp_winner_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core0, compile_time_args=r_ct, runtime_args=[],
                common_runtime_args=[ga[d], oa[d]],
                config=ttnn.ReaderConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, comp], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ttnn.generic_op([gathered_pairs, out_ids], mpd)
        return out_ids

    def pup_gdn_verify_tree_tp4(
        self,
        all_p,
        conv_hist,
        conv_w,
        gdn_params,
        state_s,
        tree_meta,
        prev_wy_k,
        prev_wy_d,
        prev_wy_ld,
        prev_qkv,
        out_buf,
        n_nodes: int = 31,
    ) -> None:
        """32-core/card loop-free exact WY FP32 HiFi4 Qwen3.5 GDN tree verifier (N <= 31, depth <= 3)."""
        n_n = int(n_nodes)
        if not (1 <= n_n < PUP_TREE_SLOTS):
            raise ValueError(f"pup_gdn_verify_tree_tp4 n_nodes={n_n} must be in [1, {PUP_TREE_SLOTS - 1}]")
        in_mc, out_mc = all_p.memory_config(), out_buf.memory_config()
        meta_mc = tree_meta.memory_config()
        key = (
            "f3_pup_gdn_tree_wy_v6", PUP_GDN_CORES_32, n_n,
            int(in_mc.buffer_type == ttnn.BufferType.L1), str(in_mc.memory_layout),
            int(out_mc.buffer_type == ttnn.BufferType.L1), str(out_mc.memory_layout),
            int(meta_mc.buffer_type == ttnn.BufferType.L1),
        )
        cached = self._meta_cache.get(key)
        if cached is None:
            r_ct = (
                [PUP_GDN_K_TILE_OFF, PUP_GDN_V_TILE_OFF, PUP_GDN_Z_TILE_OFF, PUP_GDN_BA_TILE_OFF, n_n]
                + ttnn.TensorAccessorArgs(all_p).get_compile_time_args()
                + ttnn.TensorAccessorArgs(state_s).get_compile_time_args()
                + ttnn.TensorAccessorArgs(tree_meta).get_compile_time_args()
            )
            w_ct = (
                [n_n]
                + ttnn.TensorAccessorArgs(state_s).get_compile_time_args()
                + ttnn.TensorAccessorArgs(out_buf).get_compile_time_args()
            )
            cb_specs = [
                (PUP_GDN_CB_IN_X, PUP_GDN_HEAD_TILES, ttnn.bfloat16, BF16_TILE_BYTES),
                (PUP_GDN_CB_IN_W, PUP_GDN_HEAD_TILES * DOUBLE_BUF, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_Z, 1, ttnn.bfloat16, BF16_TILE_BYTES),
                (PUP_GDN_CB_NORM_W, 1, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_SCALARS, PUP_GDN_HEAD_TILES, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_S_IN, PUP_GDN_HEAD_TILES, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_SC1, 1, ttnn.float32, FP32_TILE_BYTES),
                (PUP_TREE_CB_COMMIT, PUP_TREE_WY_COMMIT_PAGES, ttnn.float32, FP32_TILE_BYTES),
                (PUP_TREE_CB_MASKS, PUP_TREE_WY_MASK_PAGES, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_Q, PUP_GDN_HEAD_TILES, ttnn.float32, FP32_TILE_BYTES),
                (PUP_TREE_CB_K_T, PUP_GDN_HEAD_TILES, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_V, 1, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_D, 1, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_BETA, 1, ttnn.float32, FP32_TILE_BYTES),
                (PUP_TREE_CB_A_MAT, DOUBLE_BUF, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_DELTA, 1, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_OUT_F32, 1, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_TMP, PUP_GDN_HEAD_TILES, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_TMP2, PUP_GDN_HEAD_TILES, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_STMP, DOUBLE_BUF, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_S_OUT, PUP_GDN_HEAD_TILES, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_OUT_BF16, 1, ttnn.bfloat16, BF16_TILE_BYTES),
                (PUP_GDN_CB_SCRATCH, PUP_TREE_WY_SCR_PAGES, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_RED1, 1, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_Q_NORM, PUP_GDN_HEAD_TILES, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_K_NORM, PUP_GDN_HEAD_TILES, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_PSUM, 1, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_GSUM, 1, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_W_SCR, DOUBLE_BUF, ttnn.float32, FP32_TILE_BYTES),
                (PUP_GDN_CB_VSEND, DOUBLE_BUF, ttnn.float32, FP32_TILE_BYTES),
                (PUP_TREE_CB_B_MAT, PUP_GDN_HEAD_TILES, ttnn.float32, FP32_TILE_BYTES),
                (PUP_TREE_CB_R0, 1, ttnn.float32, FP32_TILE_BYTES),
            ]
            cbs = [self._cb(idx, dt, psz, npg, core_ranges=self.gdn32_cores) for idx, npg, dt, psz in cb_specs]
            sems = [
                ttnn.SemaphoreDescriptor(
                    id=sid, core_type=ttnn.CoreType.WORKER, core_ranges=self.gdn32_cores, initial_value=0,
                )
                for sid in (PUP_GDN_SEM0_ID, PUP_GDN_SEM1_ID, PUP_GDN_SEM2_ID)
            ]
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_gdn_tree_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.gdn32_cores, compile_time_args=[],
                runtime_args=self.gdn32_c_rt, common_runtime_args=[],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                    fp32_dest_acc_en=True, dst_full_sync_en=False,
                ),
            )
            cached = (r_ct, w_ct, cbs, sems, comp, _stable_prog_hash(key))
            self._meta_cache[key] = cached
        r_ct, w_ct, cbs, sems, comp, prog_hash = cached
        aa, ha, ca, pa = _dev_addrs(all_p), _dev_addrs(conv_hist), _dev_addrs(conv_w), _dev_addrs(gdn_params)
        sa, oa, ma = _dev_addrs(state_s), _dev_addrs(out_buf), _dev_addrs(tree_meta)
        pka, pda, plda, pqkva = _dev_addrs(prev_wy_k), _dev_addrs(prev_wy_d), _dev_addrs(prev_wy_ld), _dev_addrs(prev_qkv)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_gdn_tree_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.gdn32_cores, compile_time_args=r_ct, runtime_args=self.gdn32_rt,
                common_runtime_args=[
                    aa[d], ha[d], ca[d], pa[d], sa[d], ma[d],
                    pka[d], pda[d], plda[d], pqkva[d],
                ],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_gdn_tree_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.gdn32_cores, compile_time_args=w_ct, runtime_args=self.gdn32_rt,
                common_runtime_args=[
                    sa[d], oa[d], PUP_GDN_SEM0_ID, PUP_GDN_SEM1_ID, PUP_GDN_SEM2_ID,
                    pka[d], pda[d], plda[d],
                ],
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=sems, cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ttnn.generic_op(
            [
                all_p, conv_hist, conv_w, gdn_params, state_s,
                tree_meta, prev_wy_k, prev_wy_d, prev_wy_ld, prev_qkv, out_buf,
            ],
            mpd,
        )

    def pup_attn_prep_tree_l1(
        self, qkv_sh8, q_norm, k_norm, cos_32, sin_32, k_cache, v_cache, q_tree_out, kv_slot_tile: int
    ) -> None:
        """5-core 32-row FPU Attn prep: QK-RMSNorm + per-row 64d RoPE -> q_tree_out [1,4,32,256] + K/V tree slot."""
        qkv_mc = qkv_sh8.memory_config()
        key = ("f3_pup_attn_prep_tree_v1", int(qkv_mc.buffer_type == ttnn.BufferType.L1), str(qkv_mc.memory_layout))
        cached = self._meta_cache.get(key)
        if cached is None:
            r_ct = (
                ttnn.TensorAccessorArgs(qkv_sh8).get_compile_time_args()
                + ttnn.TensorAccessorArgs(q_norm).get_compile_time_args()
                + ttnn.TensorAccessorArgs(k_norm).get_compile_time_args()
                + ttnn.TensorAccessorArgs(cos_32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(sin_32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(self.gdn_consts_dev).get_compile_time_args()
                + ttnn.TensorAccessorArgs(v_cache).get_compile_time_args()
            )
            w_ct = (
                ttnn.TensorAccessorArgs(q_tree_out).get_compile_time_args()
                + ttnn.TensorAccessorArgs(k_cache).get_compile_time_args()
            )
            cbs = [
                self._cb(PUP_DEC_ATTN_PREP_CB_X, ttnn.bfloat16, BF16_TILE_BYTES, PUP_DEC_ATTN_PREP_TILES, core_ranges=self.attn_prep_cores),
                self._cb(PUP_DEC_ATTN_PREP_CB_W, ttnn.bfloat16, BF16_TILE_BYTES, PUP_DEC_ATTN_PREP_TILES, core_ranges=self.attn_prep_cores),
                self._cb(PUP_DEC_ATTN_PREP_CB_COS, ttnn.bfloat16, BF16_TILE_BYTES, PUP_DEC_ATTN_PREP_ROPE_TILES, core_ranges=self.attn_prep_cores),
                self._cb(PUP_DEC_ATTN_PREP_CB_SIN, ttnn.bfloat16, BF16_TILE_BYTES, PUP_DEC_ATTN_PREP_ROPE_TILES, core_ranges=self.attn_prep_cores),
                self._cb(PUP_DEC_ATTN_PREP_CB_SC1, ttnn.float32, FP32_TILE_BYTES, 1, core_ranges=self.attn_prep_cores),
                self._cb(PUP_DEC_ATTN_PREP_CB_XFP, ttnn.float32, FP32_TILE_BYTES, PUP_DEC_ATTN_PREP_TILES, core_ranges=self.attn_prep_cores),
                self._cb(PUP_DEC_ATTN_PREP_CB_RED1, ttnn.float32, FP32_TILE_BYTES, 1, core_ranges=self.attn_prep_cores),
                self._cb(PUP_DEC_ATTN_PREP_CB_INV, ttnn.float32, FP32_TILE_BYTES, 1, core_ranges=self.attn_prep_cores),
                self._cb(PUP_DEC_ATTN_PREP_CB_NORM, ttnn.float32, FP32_TILE_BYTES, PUP_DEC_ATTN_PREP_TILES, core_ranges=self.attn_prep_cores),
                self._cb(PUP_DEC_ATTN_PREP_CB_TMP, ttnn.float32, FP32_TILE_BYTES, PUP_DEC_ATTN_PREP_ROPE_TILES, core_ranges=self.attn_prep_cores),
                self._cb(PUP_DEC_ATTN_PREP_CB_WSCR, ttnn.bfloat16, BF16_TILE_BYTES, PUP_DEC_ATTN_PREP_TILES, core_ranges=self.attn_prep_cores),
                self._cb(PUP_DEC_ATTN_PREP_CB_OUT, ttnn.bfloat16, BF16_TILE_BYTES, PUP_DEC_ATTN_PREP_TILES, core_ranges=self.attn_prep_cores),
            ]
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_attn_prep_tree_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.attn_prep_cores, compile_time_args=[], runtime_args=[],
                common_runtime_args=[],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                    fp32_dest_acc_en=True, dst_full_sync_en=False,
                ),
            )
            cached = (r_ct, w_ct, cbs, comp, _stable_prog_hash(key))
            self._meta_cache[key] = cached
        r_ct, w_ct, cbs, comp, prog_hash = cached
        qkva, qna, kna = _dev_addrs(qkv_sh8), _dev_addrs(q_norm), _dev_addrs(k_norm)
        ca, sa, kca = _dev_addrs(cos_32), _dev_addrs(sin_32), _dev_addrs(self.gdn_consts_dev)
        qda, kda, vda = _dev_addrs(q_tree_out), _dev_addrs(k_cache), _dev_addrs(v_cache)
        slot_t = int(kv_slot_tile)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_attn_prep_tree_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.attn_prep_cores, compile_time_args=r_ct, runtime_args=self.attn_prep_rt,
                common_runtime_args=[qkva[d], qna[d], kna[d], ca[d], sa[d], kca[d], vda[d], slot_t],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_attn_prep_tree_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.attn_prep_cores, compile_time_args=w_ct, runtime_args=self.attn_prep_rt,
                common_runtime_args=[qda[d], kda[d], slot_t],
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ttnn.generic_op([qkv_sh8, q_norm, k_norm, cos_32, sin_32, self.gdn_consts_dev, q_tree_out, k_cache, v_cache], mpd)

    def pup_attn_gate_tree_sh8(self, sdpa_o, qkv_sh8, out_mem):
        """8-core 32-row Attn gate multiply -> WIDTH_SHARDED [32, 1024] L1."""
        out = ttnn.empty(
            (1, 1, TILE_SIZE, PUP_DEC_ATTN_GATE_DIM),
            dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=out_mem,
        )
        ao_mc, qkv_mc = sdpa_o.memory_config(), qkv_sh8.memory_config()
        key = (
            "f3_pup_attn_gate_tree_v1",
            int(ao_mc.buffer_type == ttnn.BufferType.L1), str(ao_mc.memory_layout),
            int(qkv_mc.buffer_type == ttnn.BufferType.L1), str(qkv_mc.memory_layout),
        )
        cached = self._meta_cache.get(key)
        if cached is None:
            r_ct = (
                ttnn.TensorAccessorArgs(sdpa_o).get_compile_time_args()
                + ttnn.TensorAccessorArgs(qkv_sh8).get_compile_time_args()
            )
            cbs = [
                self._cb(PUP_DEC_ATTN_GATE_CB_A, ttnn.bfloat16, BF16_TILE_BYTES, PUP_DEC_ATTN_GATE_TILES, core_ranges=self.grid8),
                self._cb(PUP_DEC_ATTN_GATE_CB_G, ttnn.bfloat16, BF16_TILE_BYTES, PUP_DEC_ATTN_GATE_TILES, core_ranges=self.grid8),
                self._cb(PUP_DEC_ATTN_GATE_CB_SIG, ttnn.bfloat16, BF16_TILE_BYTES, PUP_DEC_ATTN_GATE_TILES, core_ranges=self.grid8),
                self._cb(PUP_DEC_ATTN_GATE_CB_OUT, ttnn.bfloat16, BF16_TILE_BYTES, PUP_DEC_ATTN_GATE_TILES, core_ranges=self.grid8),
            ]
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_attn_gate_tree_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.grid8, compile_time_args=[], runtime_args=[],
                common_runtime_args=[],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                    fp32_dest_acc_en=True, dst_full_sync_en=False,
                ),
            )
            cached = (r_ct, cbs, comp, _stable_prog_hash(key))
            self._meta_cache[key] = cached
        r_ct, cbs, comp, prog_hash = cached
        aoa, qkva, oa = _dev_addrs(sdpa_o), _dev_addrs(qkv_sh8), _dev_addrs(out)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_attn_gate_tree_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.grid8, compile_time_args=r_ct, runtime_args=self.grid8_rt,
                common_runtime_args=[aoa[d], qkva[d]],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_dec_attn_gate_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.grid8, compile_time_args=[], runtime_args=[],
                common_runtime_args=[oa[d]],
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ttnn.generic_op([sdpa_o, qkv_sh8, out], mpd)
        return out

    def pup_kv_commit_path(self, k_cache, v_cache, commit_meta, kv_slot_tile: int) -> None:
        """2-core K/V cache commit: copies L <= 6 accepted rows from kv_slot_tile -> cur_pos..cur_pos+L-1."""
        m_mc = commit_meta.memory_config()
        key = ("f3_pup_kv_commit_v1", int(m_mc.buffer_type == ttnn.BufferType.L1))
        cached = self._meta_cache.get(key)
        if cached is None:
            grid2 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
            rt2 = [(ttnn.CoreCoord(c, 0), [c]) for c in range(PUP_KV_COMMIT_CORES)]
            r_ct = (
                ttnn.TensorAccessorArgs(k_cache).get_compile_time_args()
                + ttnn.TensorAccessorArgs(v_cache).get_compile_time_args()
                + ttnn.TensorAccessorArgs(commit_meta).get_compile_time_args()
            )
            cbs = [self._cb(0, ttnn.bfloat16, BF16_TILE_BYTES, PUP_KV_COMMIT_SCR_PAGES, core_ranges=grid2)]
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_noop_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=grid2, compile_time_args=[], runtime_args=[], common_runtime_args=[],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                    fp32_dest_acc_en=False, dst_full_sync_en=False,
                ),
            )
            cached = (grid2, rt2, r_ct, cbs, comp, _stable_prog_hash(key))
            self._meta_cache[key] = cached
        grid2, rt2, r_ct, cbs, comp, prog_hash = cached
        ka, va, ma = _dev_addrs(k_cache), _dev_addrs(v_cache), _dev_addrs(commit_meta)
        slot_t = int(kv_slot_tile)
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_kv_commit_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=grid2, compile_time_args=r_ct, runtime_args=rt2,
                common_runtime_args=[ka[d], va[d], ma[d], slot_t],
                config=ttnn.ReaderConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, comp], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ttnn.generic_op([k_cache, v_cache, commit_meta], mpd)

    def pup_mtp_topk_l1(
        self, lg_sh, vocab_local: int = PUP_DEC_ARGMAX_VOCAB_LOCAL,
        n_rows: int = 1, col_base: int = 0, prev_topk=None, topk_k: int = PUP_MTP_TOPK_K,
    ):
        """8-core L1 incremental Top-K (K <= 12) over n_rows (1..16) -> [1, 1, n_rows, 2*K] UINT32 RM."""
        nr = int(n_rows)
        kk = int(topk_k)
        if not (1 <= nr <= PUP_MTP_TOPK_MAX_ROWS):
            raise ValueError(f"pup_mtp_topk_l1 n_rows={nr} must be in [1, {PUP_MTP_TOPK_MAX_ROWS}]")
        if not (1 <= kk <= PUP_MTP_TOPK_K):
            raise ValueError(f"pup_mtp_topk_l1 topk_k={kk} must be in [1, {PUP_MTP_TOPK_K}]")
        part_cols = int(lg_sh.shape[-1])
        lg_spec = lg_sh.memory_config().shard_spec
        n_cores = int(lg_spec.grid.num_cores()) if lg_spec is not None else PUP_DEC_ARGMAX_CORES_8
        grid = self.grid8 if n_cores == PUP_DEC_ARGMAX_CORES_8 else self.grid16
        rt_args = self.grid8_rt if n_cores == PUP_DEC_ARGMAX_CORES_8 else self.grid16_rt
        tpc = (part_cols // TILE_SIZE) // n_cores
        has_prev = int(prev_topk is not None)
        out_tk = ttnn.empty(
            (1, 1, nr, kk * 2), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh, memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        prev_t = prev_topk if has_prev else out_tk
        if (
            n_cores == PUP_DEC_ARGMAX_CORES_8
            and self.grid64 is not None
            and tpc <= PUP_ARGMAX_64C_Y * PUP_ARGMAX_64C_TILE_CB_PAGES
        ):
            key = ("f3_pup_mtp_topk_64c_v2", tpc, int(vocab_local), nr, int(col_base), has_prev, kk)
            cached = self._meta_cache.get(key)
            if cached is None:
                ta_args = (
                    ttnn.TensorAccessorArgs(out_tk).get_compile_time_args()
                    + ttnn.TensorAccessorArgs(prev_t).get_compile_time_args()
                )
                r_ct = [tpc, int(vocab_local), nr, int(col_base), has_prev, kk, 0] + ta_args
                w_ct = [tpc, int(vocab_local), nr, int(col_base), has_prev, kk, 1] + ta_args
                cbs = [
                    self._cb(0, ttnn.bfloat16, BF16_TILE_BYTES, PUP_ARGMAX_64C_TILE_CB_PAGES, core_ranges=self.grid64),
                    self._cb(1, ttnn.bfloat16, BF16_TILE_BYTES, PUP_TOPK_64C_SCR_PAGES, core_ranges=self.grid64),
                ]
                sems = [
                    ttnn.SemaphoreDescriptor(
                        id=PUP_DEC_ARGMAX_SEM0_ID, core_type=ttnn.CoreType.WORKER, core_ranges=self.grid64, initial_value=0,
                    ),
                    ttnn.SemaphoreDescriptor(
                        id=PUP_DEC_ARGMAX_SEM1_ID, core_type=ttnn.CoreType.WORKER, core_ranges=self.grid64, initial_value=0,
                    ),
                ]
                comp = ttnn.KernelDescriptor(
                    kernel_source=self.paths["f3_pup_noop_compute.cpp"],
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.grid64, compile_time_args=[], runtime_args=[], common_runtime_args=[],
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                        fp32_dest_acc_en=False, dst_full_sync_en=False,
                    ),
                )
                cached = (r_ct, w_ct, cbs, sems, comp, _stable_prog_hash(key))
                self._meta_cache[key] = cached
            r_ct, w_ct, cbs, sems, comp, prog_hash = cached
            la, oa, pva = _dev_addrs(lg_sh), _dev_addrs(out_tk), _dev_addrs(prev_t)
            c0_x, c0_y = self.core0_noc_xy
            mpd = ttnn.MeshProgramDescriptor()
            for d in range(self.mesh_cols):
                cargs = [
                    la[d], oa[d], PUP_DEC_ARGMAX_SEM0_ID, PUP_DEC_ARGMAX_SEM1_ID,
                    c0_x, c0_y, d * int(vocab_local), pva[d],
                ]
                reader = ttnn.KernelDescriptor(
                    kernel_source=self.paths["f3_pup_mtp_topk_64c.cpp"],
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.grid64, compile_time_args=r_ct, runtime_args=self.grid64_rt,
                    common_runtime_args=cargs, config=ttnn.ReaderConfigDescriptor(),
                )
                writer = ttnn.KernelDescriptor(
                    kernel_source=self.paths["f3_pup_mtp_topk_64c.cpp"],
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=self.grid64, compile_time_args=w_ct, runtime_args=self.grid64_rt,
                    common_runtime_args=cargs, config=ttnn.WriterConfigDescriptor(),
                )
                prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=sems, cbs=cbs)
                prog.custom_program_hash = prog_hash
                coord = ttnn.MeshCoordinate(0, d)
                mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
            io_ts = [lg_sh, out_tk] + ([prev_topk] if has_prev else [])
            ttnn.generic_op(io_ts, mpd)
            return out_tk
        key = ("f3_pup_mtp_topk_v2", n_cores, tpc, int(vocab_local), nr, int(col_base), has_prev, kk)
        cached = self._meta_cache.get(key)
        if cached is None:
            r_ct = (
                [tpc, int(vocab_local), n_cores, nr, int(col_base), has_prev, kk]
                + ttnn.TensorAccessorArgs(out_tk).get_compile_time_args()
                + ttnn.TensorAccessorArgs(prev_t).get_compile_time_args()
            )
            cbs = [self._cb(0, ttnn.bfloat16, BF16_TILE_BYTES, PUP_MTP_TOPK_SCR_PAGES, core_ranges=grid)]
            sems = [
                ttnn.SemaphoreDescriptor(
                    id=PUP_DEC_ARGMAX_SEM0_ID, core_type=ttnn.CoreType.WORKER, core_ranges=grid, initial_value=0,
                ),
            ]
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_noop_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=grid, compile_time_args=[], runtime_args=[], common_runtime_args=[],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                    fp32_dest_acc_en=False, dst_full_sync_en=False,
                ),
            )
            cached = (r_ct, cbs, sems, comp, _stable_prog_hash(key))
            self._meta_cache[key] = cached
        r_ct, cbs, sems, comp, prog_hash = cached
        la, oa, pva = _dev_addrs(lg_sh), _dev_addrs(out_tk), _dev_addrs(prev_t)
        c0_x, c0_y = self.core0_noc_xy
        mpd = ttnn.MeshProgramDescriptor()
        for d in range(self.mesh_cols):
            reader = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_mtp_topk_reader.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=grid, compile_time_args=r_ct, runtime_args=rt_args,
                common_runtime_args=[la[d], oa[d], PUP_DEC_ARGMAX_SEM0_ID, c0_x, c0_y, d * int(vocab_local), pva[d]],
                config=ttnn.ReaderConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, comp], semaphores=sems, cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        io_ts = [lg_sh, out_tk] + ([prev_topk] if has_prev else [])
        ttnn.generic_op(io_ts, mpd)
        return out_tk


# ---- Zero-L1_SMALL Conv3d FLUX 3 VAE Decoder + Encoder (Mesh-Replicated, Shard-0 Readback) ----

def _iter_modules(mod):
    seen = set()
    stack = [mod]
    while stack:
        m = stack.pop()
        if id(m) in seen:
            continue
        seen.add(id(m))
        yield m
        for v in getattr(m, "__dict__", {}).values():
            if hasattr(v, "__dict__") and not isinstance(v, (torch.Tensor,)):
                stack.append(v)
            elif isinstance(v, (list, tuple)):
                for x in v:
                    if hasattr(x, "__dict__") and not isinstance(x, (torch.Tensor,)):
                        stack.append(x)
            elif isinstance(v, dict):
                for x in v.values():
                    if hasattr(x, "__dict__") and not isinstance(x, (torch.Tensor,)):
                        stack.append(x)


def _safe_dealloc(t) -> None:
    if t is not None and t.is_allocated():
        ttnn.deallocate(t)


def _safe_tile_reshape(x, target_shape: list[int], width_dim: int):
    if width_dim % TILE_SIZE == 0:
        return x.reshape(target_shape), False
    x_rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT) if x.layout != ttnn.ROW_MAJOR_LAYOUT else x
    x_view = x_rm.reshape(target_shape)
    x_tile = ttnn.to_layout(x_view, ttnn.TILE_LAYOUT)
    if x_rm is not x and x_rm.is_allocated():
        ttnn.deallocate(x_rm)
    return x_tile, True


def patch_gn_welford_pristine(vae_mod, arch) -> None:
    """Patch GroupNorm (Welford HiFi4/FP32 + in-place SiLU) and VaeAttention with leak-free non-32-W reshape."""
    kc_gn = ttnn.init_device_compute_kernel_config(
        arch,
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
    )
    for m in _iter_modules(vae_mod):
        if hasattr(m, "core_grid") and hasattr(m, "num_virtual_cols") and hasattr(m, "forward"):
            def make_welf_fwd(mod):
                def welf_fwd(x, num_out_blocks=-1, compute_kernel_config=None):
                    del compute_kernel_config
                    b, h, w, c = (int(d) for d in x.shape)
                    ht = (h * w + TILE_SIZE - 1) // TILE_SIZE
                    nvc = min(max(1, int(mod.num_virtual_cols)), max(1, c // TILE_SIZE))
                    chosen = ttnn.CoreGrid(x=1, y=1)
                    best_cores = 0
                    for gx in GN_GRID_X_CANDIDATES:
                        if gx < nvc or gx % nvc != 0:
                            continue
                        vr_base = gx // nvc
                        for gy in range(GN_MAX_GRID_Y, 0, -1):
                            vr = vr_base * gy
                            if vr <= ht and ht % vr == 0 and gx * gy > best_cores:
                                best_cores = gx * gy
                                chosen = ttnn.CoreGrid(x=gx, y=gy)
                    x4, x4_owned = _safe_tile_reshape(x, [b, 1, w * h, c], width_dim=w)
                    y_raw = ttnn.group_norm(
                        x4,
                        weight=mod.weight.data,
                        bias=mod.bias.data,
                        input_mask=mod.mask.data,
                        num_groups=mod.num_padded_groups,
                        epsilon=mod.eps,
                        core_grid=chosen,
                        inplace=False,
                        num_out_blocks=num_out_blocks,
                        output_layout=ttnn.TILE_LAYOUT,
                        use_welford=True,
                        compute_kernel_config=kc_gn,
                    )
                    if x4_owned and x4.is_allocated():
                        ttnn.deallocate(x4)
                    if mod.activation_fn == "silu":
                        ttnn.silu(y_raw, output_tensor=y_raw)
                    y, y_owned = _safe_tile_reshape(y_raw, [b, h, w, c], width_dim=w)
                    if y_owned and y_raw.is_allocated():
                        ttnn.deallocate(y_raw)
                    return y
                return welf_fwd
            m.forward = make_welf_fwd(m)
        elif hasattr(m, "to_qkv") and hasattr(m, "to_out") and hasattr(m, "_sdpa_program_config") and getattr(m, "_ccl_manager", None) is None:
            def make_attn_fwd(mod):
                def attn_fwd(x):
                    identity = x
                    xn = mod.norm.forward(x)
                    q, k, v = mod.to_qkv.forward(xn, compute_kernel_config=mod._mm_compute_kernel_config)
                    ttnn.deallocate(xn)
                    n, h, w, c = (int(d) for d in q.shape)
                    q4, q_own = _safe_tile_reshape(q, [n, 1, h * w, c], width_dim=w)
                    k4, k_own = _safe_tile_reshape(k, [n, 1, h * w, c], width_dim=w)
                    v4, v_own = _safe_tile_reshape(v, [n, 1, h * w, c], width_dim=w)
                    if q_own:
                        ttnn.deallocate(q)
                    if k_own:
                        ttnn.deallocate(k)
                    if v_own:
                        ttnn.deallocate(v)
                    sdpa_out = ttnn.transformer.scaled_dot_product_attention(
                        q4, k4, v4,
                        is_causal=False,
                        program_config=mod._sdpa_program_config,
                        compute_kernel_config=mod._sdpa_compute_kernel_config,
                    )
                    ttnn.deallocate(q4)
                    ttnn.deallocate(k4)
                    ttnn.deallocate(v4)
                    proj = mod.to_out.forward(sdpa_out, compute_kernel_config=mod._mm_compute_kernel_config)
                    ttnn.deallocate(sdpa_out)
                    proj4, p_own = _safe_tile_reshape(proj, [n, h, w, c], width_dim=w)
                    if p_own:
                        ttnn.deallocate(proj)
                    res = ttnn.add(proj4, identity)
                    ttnn.deallocate(proj4)
                    return res
                return attn_fwd
            m.forward = make_attn_fwd(m)


_BF16_TO_U8_LUT: np.ndarray | None = None
BF16_LUT_ENTRIES = 65536


def _get_bf16_to_u8_lut() -> np.ndarray:
    """Build exact 64 KiB uint16(bf16)->uint8 LUT once (bit-identical to FP32 round-half-even postprocess)."""
    global _BF16_TO_U8_LUT
    if _BF16_TO_U8_LUT is None:
        u16 = torch.arange(BF16_LUT_ENTRIES, dtype=torch.int32).to(torch.uint16)
        f32 = u16.view(torch.bfloat16).to(torch.float32)
        f32 = torch.nan_to_num(f32, nan=0.0, posinf=1.0, neginf=-1.0)
        f32.mul_(DENORM_HALF).add_(DENORM_HALF).clamp_(CLAMP_MIN, CLAMP_MAX).mul_(UINT8_SCALE).round_()
        _BF16_TO_U8_LUT = f32.to(torch.uint8).numpy().copy()
    return _BF16_TO_U8_LUT


def postprocess_bf16_rm_to_u8(x_bf16: torch.Tensor, height: int, width: int) -> np.ndarray:
    """Bit-exact 64 KiB LUT mirror of Flux3ImageProcessor.postprocess on BF16 ROW_MAJOR D2H."""
    n_px = height * width
    n_el = n_px * RGB_CHANNELS
    if x_bf16.dtype == torch.bfloat16:
        lut = _get_bf16_to_u8_lut()
        u16_np = x_bf16.view(torch.uint16).numpy()
        if x_bf16.numel() == n_el:
            src = u16_np.reshape(height, width, RGB_CHANNELS)
        else:
            stride_c = x_bf16.numel() // n_px
            src = u16_np.reshape(height, width, stride_c)[:, :, :RGB_CHANNELS]
        return np.take(lut, src)
    if x_bf16.numel() == n_el:
        flat = x_bf16.reshape(n_el).to(torch.float32)
    else:
        stride_c = x_bf16.numel() // n_px
        flat = x_bf16.reshape(n_px, stride_c)[:, :RGB_CHANNELS].contiguous().reshape(n_el).to(torch.float32)
    flat.mul_(DENORM_HALF).add_(DENORM_HALF).clamp_(CLAMP_MIN, CLAMP_MAX).mul_(UINT8_SCALE).round_()
    return flat.to(torch.uint8).reshape(height, width, RGB_CHANNELS).numpy()


def _patch_vae_rm_conv_out_and_upsample(vae) -> None:
    """Keep conv_out in compact ROW_MAJOR [1, H, W, 3] (13.7 MB vs 147 MB tiled) and convert TILE->RM before upsample."""
    for blk in getattr(vae, "up_blocks", ()):
        up = getattr(blk, "upsampler", None)
        if up is None:
            continue

        def _make_up_fwd(mod):
            def _up_fwd(x):
                converted = x.layout != ttnn.ROW_MAJOR_LAYOUT
                x_rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT) if converted else x
                x_up = ttnn.upsample(x_rm, scale_factor=LATENT_PATCH_SIZE)
                if converted:
                    _safe_dealloc(x_rm)
                out = mod.conv.forward(x_up)
                _safe_dealloc(x_up)
                return out
            return _up_fwd

        up.forward = _make_up_fwd(up)

    conv_out = getattr(vae, "conv_out", None)
    if conv_out is not None and getattr(conv_out, "_use_conv3d", False):
        def _make_conv_out_rm_fwd(mod):
            def _conv_out_rm_fwd(x):
                if mod._needs_neighbor_pad:
                    from models.tt_dit.models.vae.vae import _get_neighbor_pad_num_links
                    ccl = mod._ctx.ccl_manager
                    x_rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT) if x.layout != ttnn.ROW_MAJOR_LAYOUT else x
                    x_un = ttnn.unsqueeze(x_rm, 0)
                    dims, pad_left, pad_right, axes, sems, links = [], [], [], [], [], []
                    if mod._h_sharded:
                        dims.append(NP_DIM_H)
                        pad_left.append(mod._h_halo[0])
                        pad_right.append(mod._h_halo[1])
                        axes.append(mod._ctx.h_mesh_axis)
                        sems.append(ccl.get_np_ping_pong_semaphore(mod._ctx.h_mesh_axis))
                        links.append(_get_neighbor_pad_num_links(ccl, x_un, NP_DIM_H))
                    if mod._w_sharded:
                        dims.append(NP_DIM_W)
                        pad_left.append(mod._w_halo[0])
                        pad_right.append(mod._w_halo[1])
                        axes.append(mod._ctx.w_mesh_axis)
                        sems.append(ccl.get_np_ping_pong_semaphore(mod._ctx.w_mesh_axis))
                        links.append(_get_neighbor_pad_num_links(ccl, x_un, NP_DIM_W))
                    x_np = ccl.neighbor_pad(
                        x_un, dims=dims, pad_left=pad_left, pad_right=pad_right,
                        padding_mode="zeros", axes=axes, neighbor_sems=sems, num_links=links,
                    )
                    if x_rm is not x:
                        _safe_dealloc(x_rm)
                    x = ttnn.squeeze(x_np, 0)
                return mod.inner.forward(x)
            return _conv_out_rm_fwd

        conv_out.forward = _make_conv_out_rm_fwd(conv_out)


def ondev_postprocess_uint8(out_nhwc):
    """Exact on-device mirror of Flux3ImageProcessor.postprocess -> uint8."""
    x = ttnn.multiply(out_nhwc, DENORM_HALF)
    x = ttnn.add(x, DENORM_HALF, output_tensor=x)
    x_clamped = ttnn.clamp(x, min=CLAMP_MIN, max=CLAMP_MAX)
    ttnn.deallocate(x)
    x_f32 = ttnn.typecast(x_clamped, ttnn.float32)
    ttnn.deallocate(x_clamped)
    x_f32 = ttnn.multiply(x_f32, UINT8_SCALE, output_tensor=x_f32)
    x_rounded = ttnn.round(x_f32)
    ttnn.deallocate(x_f32)
    u8 = ttnn.typecast(x_rounded, ttnn.uint8)
    ttnn.deallocate(x_rounded)
    return u8


def _patch_vae_mid_attn_sharded_q(vae) -> None:
    """Keep VAE mid-block attention Q local on w_parallel=4, AG only K/V along W -> 4x less SDPA/QKV/out."""
    from models.tt_dit.models.vae.vae import _VaeSpatialGroupNorm, _all_gather_hw

    mid_attns = getattr(getattr(vae, "mid_block", None), "attentions", ())
    for attn in mid_attns:
        ctx = getattr(attn, "_ctx", None)
        if ctx is None or (ctx.w_factor <= 1 and ctx.h_factor <= 1):
            continue
        attn.norm = _VaeSpatialGroupNorm(
            num_groups=VAE_MID_ATTN_NUM_GROUPS,
            num_channels=VAE_MID_ATTN_CHANNELS,
            eps=VAE_MID_ATTN_EPS,
            ctx=ctx,
            activation_fn=None,
        )
        grid = ctx.device.compute_with_storage_grid_size()
        kc_sdpa = ttnn.init_device_compute_kernel_config(
            ctx.device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
        )

        def _make_sharded_q_fwd(mod, sdpa_kc, dev_grid):
            def _sharded_q_fwd(x):
                identity = x
                x_n = mod.norm.forward(x)
                q, k, v = mod.to_qkv.forward(x_n, compute_kernel_config=mod._mm_compute_kernel_config)
                _safe_dealloc(x_n)
                n, h, w, c = (int(d) for d in q.shape)
                q_seq = h * w
                q_f = q.reshape([n, 1, q_seq, c])
                use_fast_ag = (
                    (mod._ctx.h_factor <= 1)
                    and (mod._ctx.w_factor > 1)
                    and (q_seq % TILE_SIZE == 0)
                    and hasattr(ttnn.experimental, "high_bw_all_gather")
                )
                if use_fast_ag:
                    k_f = k.reshape([n, 1, q_seq, c])
                    v_f = v.reshape([n, 1, q_seq, c])
                    if k_f.layout != ttnn.TILE_LAYOUT:
                        k_f = ttnn.to_layout(k_f, ttnn.TILE_LAYOUT)
                    if v_f.layout != ttnn.TILE_LAYOUT:
                        v_f = ttnn.to_layout(v_f, ttnn.TILE_LAYOUT)
                    k_all = mod._ctx.ccl_manager.all_gather(
                        k_f, dim=VAE_WPAR_SHARD_DIM, mesh_axis=mod._ctx.w_mesh_axis, use_hyperparams=True,
                    )
                    v_all = mod._ctx.ccl_manager.all_gather(
                        v_f, dim=VAE_WPAR_SHARD_DIM, mesh_axis=mod._ctx.w_mesh_axis, use_hyperparams=True,
                    )
                    _safe_dealloc(k_f)
                    _safe_dealloc(v_f)
                else:
                    k_g = _all_gather_hw(mod._ctx, k)
                    v_g = _all_gather_hw(mod._ctx, v)
                    _safe_dealloc(k)
                    _safe_dealloc(v)
                    _, hg, wg, _ = (int(d) for d in k_g.shape)
                    k_all = k_g.reshape([n, 1, hg * wg, c])
                    v_all = v_g.reshape([n, 1, hg * wg, c])
                k_seq = int(k_all.shape[2])
                qc = next((ch for ch in VAE_MID_ATTN_SDPA_CHUNKS if (q_seq % ch) == 0), TILE_SIZE)
                kc = next((ch for ch in VAE_MID_ATTN_SDPA_CHUNKS if (k_seq % ch) == 0), TILE_SIZE)
                sdpa_pc = ttnn.SDPAProgramConfig(
                    compute_with_storage_grid_size=(dev_grid.x, dev_grid.y),
                    q_chunk_size=qc,
                    k_chunk_size=kc,
                    exp_approx_mode=False,
                )
                out_a = ttnn.transformer.scaled_dot_product_attention(
                    q_f, k_all, v_all, is_causal=False, program_config=sdpa_pc, compute_kernel_config=sdpa_kc,
                )
                _safe_dealloc(q_f)
                _safe_dealloc(k_all)
                _safe_dealloc(v_all)
                proj = mod.to_out.forward(out_a, compute_kernel_config=mod._mm_compute_kernel_config)
                _safe_dealloc(out_a)
                proj4 = proj.reshape([n, h, w, c])
                res = ttnn.add(proj4, identity)
                _safe_dealloc(proj4)
                return res
            return _sharded_q_fwd

        attn.forward = _make_sharded_q_fwd(attn, kc_sdpa, grid)


def _wshard_rm_edge_pad_ondev(z4_rm, vae, lat_h: int, lat_w: int, pad_w_lat: int, mesh):
    """On-card W-sharding + edge-padding of replicated ROW_MAJOR [1, lat_h, lat_w, 32] (0 host roundtrip)."""
    lat_w_pad = lat_w + pad_w_lat
    n_cards = int(mesh.shape[1])
    w_local = lat_w_pad // n_cards
    tpl_cache = getattr(vae, "_z_sh_tpl_cache", None)
    if tpl_cache is None:
        tpl_cache = {}
        vae._z_sh_tpl_cache = tpl_cache
    tkey = (lat_h, lat_w_pad)
    tpl = tpl_cache.get(tkey)
    if tpl is None or not tpl.is_allocated():
        tpl = ttnn.from_torch(
            torch.zeros((1, lat_h, lat_w_pad, LATENT_MEAN_CH), dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=VAE_WPAR_SHARD_DIM),
        )
        tpl_cache[tkey] = tpl
    z_sh_rm = ttnn.empty_like(tpl)

    paths = getattr(vae, "_wshard_paths", None)
    if paths is None:
        paths = ensure_flux3_kernel_files()
        vae._wshard_paths = paths
    meta_cache = getattr(vae, "_wshard_meta", None)
    if meta_cache is None:
        meta_cache = {}
        vae._wshard_meta = meta_cache

    mkey = ("vae_wshard_rm_v1", lat_h, lat_w, w_local)
    cached = meta_cache.get(mkey)
    if cached is None:
        grid = mesh.compute_with_storage_grid_size()
        nx, ny = int(grid.x), int(grid.y)
        ncores = nx * ny
        core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nx - 1, ny - 1))})
        total_sticks = lat_h * w_local
        base, rem = divmod(total_sticks, ncores)
        rt, cur = [], 0
        for y in range(ny):
            for x in range(nx):
                cnt = base + (1 if (y * nx + x) < rem else 0)
                rt.append((ttnn.CoreCoord(x, y), [cur, cur + cnt]))
                cur += cnt
        r_ct = (
            [0, VAE_WSHARD_STICK_BYTES, lat_w, w_local, VAE_WSHARD_BATCH]
            + ttnn.TensorAccessorArgs(z4_rm).get_compile_time_args()
            + ttnn.TensorAccessorArgs(z_sh_rm).get_compile_time_args()
        )
        cbs = [
            ttnn.CBDescriptor(
                total_size=VAE_WSHARD_STICK_BYTES * VAE_WSHARD_BATCH,
                core_ranges=core_grid,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(
                        buffer_index=0, data_format=ttnn.bfloat16, page_size=VAE_WSHARD_STICK_BYTES,
                    )
                ],
            )
        ]
        comp = ttnn.KernelDescriptor(
            kernel_source=paths["f3_pup_noop_compute.cpp"],
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_grid,
            compile_time_args=[],
            runtime_args=[],
            common_runtime_args=[],
            config=ttnn.ComputeConfigDescriptor(),
        )
        cached = (core_grid, rt, r_ct, cbs, comp, _stable_prog_hash(mkey))
        meta_cache[mkey] = cached
    core_grid, rt, r_ct, cbs, comp, prog_hash = cached
    sa, da = _dev_addrs(z4_rm), _dev_addrs(z_sh_rm)
    mpd = ttnn.MeshProgramDescriptor()
    for d in range(n_cards):
        reader = ttnn.KernelDescriptor(
            kernel_source=paths["f3_vae_wshard_rm_reader.cpp"],
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_grid,
            compile_time_args=r_ct,
            runtime_args=rt,
            common_runtime_args=[sa[d], da[d], d * w_local],
            config=ttnn.ReaderConfigDescriptor(),
        )
        prog = ttnn.ProgramDescriptor(kernels=[reader, comp], semaphores=[], cbs=cbs)
        prog.custom_program_hash = prog_hash
        coord = ttnn.MeshCoordinate(0, d)
        mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
    ttnn.generic_op([z4_rm, z_sh_rm], mpd)
    return z_sh_rm


def build_flux3_vae_decoder(mesh, vae_state_dict: dict):
    """Build Conv3d FLUX 3 VAE Decoder (w_parallel=4 w/ DistributedGroupNorm at TP=4 -> ~193ms, else TP=1)."""
    from models.tt_dit.models.vae.vae_flux2 import Flux2VaeDecoder
    from models.tt_dit.parallel.config import Flux2VaeParallelConfig, ParallelFactor
    from models.tt_dit.parallel.manager import CCLManager

    grid = mesh.compute_with_storage_grid_size()
    use_wpar = int(mesh.shape[1]) == VAE_WPAR_FACTOR
    ccl_mgr = (
        CCLManager(mesh_device=mesh, num_links=VAE_WPAR_CCL_LINKS, topology=ttnn.Topology.Ring)
        if use_wpar
        else None
    )
    pc = Flux2VaeParallelConfig(
        tp_parallel=None,
        h_parallel=ParallelFactor(factor=1, mesh_axis=0),
        w_parallel=ParallelFactor(factor=VAE_WPAR_FACTOR if use_wpar else 1, mesh_axis=1),
    )
    vae = Flux2VaeDecoder(device=mesh, parallel_config=pc, ccl_manager=ccl_mgr, use_conv3d=True)
    vae._use_wpar = use_wpar
    vae._ccl_mgr = ccl_mgr

    def set_c3d(mod, key):
        ci, co, hb, wb = (
            VAE_WPAR_CONV_OUT_BLOCKING if (use_wpar and key == "conv_out") else VAE_DEC_CONV3D_BLOCKINGS[key]
        )
        mod.inner.conv_config = ttnn.Conv3dConfig(
            weights_dtype=ttnn.bfloat16,
            T_out_block=1,
            H_out_block=hb,
            W_out_block=wb,
            C_out_block=co,
            C_in_block=ci,
            compute_with_storage_grid_size=(grid.x, grid.y),
        )

    set_c3d(vae.conv_in, "conv_in")
    for rb in vae.mid_block.resnets:
        set_c3d(rb.conv1, "up0_512_512")
        set_c3d(rb.conv2, "up0_512_512")
    for rb in vae.up_blocks[0].resnets:
        set_c3d(rb.conv1, "up0_512_512")
        set_c3d(rb.conv2, "up0_512_512")
    set_c3d(vae.up_blocks[0].upsampler.conv, "up1_512_512")
    for rb in vae.up_blocks[1].resnets:
        set_c3d(rb.conv1, "up1_512_512")
        set_c3d(rb.conv2, "up1_512_512")
    set_c3d(vae.up_blocks[1].upsampler.conv, "up1up_512_512")
    set_c3d(vae.up_blocks[2].resnets[0].conv1, "up2_512_256")
    set_c3d(vae.up_blocks[2].resnets[0].conv2, "up2_256_256")
    for rb in vae.up_blocks[2].resnets[1:]:
        set_c3d(rb.conv1, "up2_256_256")
        set_c3d(rb.conv2, "up2_256_256")
    set_c3d(vae.up_blocks[2].upsampler.conv, "up2up_256_256")
    set_c3d(vae.up_blocks[VAE_UP3_IDX].resnets[0].conv1, "up3_256_128")
    set_c3d(vae.up_blocks[VAE_UP3_IDX].resnets[0].conv2, "up3_128_128")
    for rb in vae.up_blocks[VAE_UP3_IDX].resnets[1:]:
        set_c3d(rb.conv1, "up3_128_128")
        set_c3d(rb.conv2, "up3_128_128")
    set_c3d(vae.conv_out, "conv_out")

    if use_wpar:
        _patch_vae_mid_attn_sharded_q(vae)
    vae.load_torch_state_dict(dict(vae_state_dict), strict=True)

    kc_conv = ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    kc_conv_out = ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    kc_gn_hi = ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
    )
    for m in _iter_modules(vae):
        if use_wpar and type(m).__name__ == "DistributedGroupNorm":
            for attr in ("compute_kernel_config", "_compute_kernel_config"):
                if hasattr(m, attr):
                    setattr(m, attr, kc_gn_hi)
            continue
        for attr in ("compute_kernel_config", "_compute_kernel_config", "compute_config"):
            if hasattr(m, attr):
                setattr(m, attr, kc_conv)
    vae.conv_out.inner.compute_kernel_config = kc_conv_out
    if not use_wpar:
        patch_gn_welford_pristine(vae, mesh.arch())
    elif os.environ.get("H3_VAE_FAST_GN", "1").strip() != "0":
        _patch_vae_fast_dist_gn(vae, vae_state_dict, mesh)
    _patch_vae_rm_conv_out_and_upsample(vae)
    v_eps = ttnn.add(vae.bn_running_var.data, vae.bn_eps)
    vae._bn_std_cached = ttnn.sqrt(v_eps)
    _safe_dealloc(v_eps)
    return vae


def _patch_vae_fast_dist_gn(vae, vae_state_dict: dict, mesh) -> None:
    """Replace slow 1-vcol DistributedGroupNorm with 110-core 2-pass FP32 Blackhole GroupNorm (+ fused SiLU)."""
    n_cards = int(mesh.shape[1])
    if n_cards <= 1 or getattr(vae, "_ccl_mgr", None) is None:
        return
    grid = mesh.compute_with_storage_grid_size()
    nx, ny = int(grid.x), int(grid.y)
    ncores = nx * ny
    core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nx - 1, ny - 1))})
    c0_noc = mesh.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
    c0_x, c0_y = int(c0_noc.x), int(c0_noc.y)
    paths = ensure_flux3_kernel_files()
    rep_map = ttnn.ReplicateTensorToMesh(mesh)
    sh2d_map = ttnn.ShardTensor2dMesh(mesh, dims=(None, VAE_WPAR_SHARD_DIM), mesh_shape=(1, n_cards))

    vae._gn_ones = ttnn.from_torch(
        torch.ones((1, 1, TILE_SIZE, TILE_SIZE), dtype=torch.float32),
        dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep_map,
    )
    vae._gn_stats_local = ttnn.from_torch(
        torch.zeros((1, 1, TILE_SIZE * n_cards, VAE_GN_STATS_COLS), dtype=torch.float32),
        dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=sh2d_map,
    )
    vae._gn_all_stats = ttnn.from_torch(
        torch.zeros((1, 1, TILE_SIZE * n_cards, VAE_GN_STATS_COLS), dtype=torch.float32),
        dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep_map,
    )
    meta_cache: dict[tuple, Any] = {}
    vae._fast_gn_meta = meta_cache

    def _mk_cb(buf_idx: int, dt, page_bytes: int, n_pages: int):
        return ttnn.CBDescriptor(
            total_size=page_bytes * n_pages,
            core_ranges=core_grid,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=buf_idx, data_format=dt, page_size=page_bytes)],
        )

    def _get_rt(r_t: int):
        rkey = ("rt", r_t)
        cached = meta_cache.get(rkey)
        if cached is not None:
            return cached
        base, rem = divmod(r_t, ncores)
        rt_p1, rt_p2 = [], []
        cur = 0
        n_active = 0
        for y in range(ny):
            for x_c in range(nx):
                k = y * nx + x_c
                cnt = base + (1 if k < rem else 0)
                if cnt > 0:
                    n_active += 1
                coord = ttnn.CoreCoord(x_c, y)
                rt_p1.append((coord, [cur, cur + cnt, k]))
                rt_p2.append((coord, [cur, cur + cnt]))
                cur += cnt
        cached = (rt_p1, rt_p2, n_active)
        meta_cache[rkey] = cached
        return cached

    def _patch_one(mod, sd_prefix: str) -> None:
        target = getattr(mod, "inner", mod) if type(mod).__name__ == "_VaeSpatialGroupNorm" else mod
        wk, bk = f"{sd_prefix}.weight", f"{sd_prefix}.bias"
        if type(target).__name__ != "DistributedGroupNorm" or wk not in vae_state_dict or bk not in vae_state_dict:
            return
        mod = target
        w_f32 = vae_state_dict[wk].detach().to(torch.float32).reshape(1, -1)
        b_f32 = vae_state_dict[bk].detach().to(torch.float32).reshape(1, -1)
        gb_host = torch.cat([w_f32, b_f32], dim=0).contiguous()
        gb_dev = ttnn.from_torch(
            gb_host, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep_map,
        )
        mod._fast_gn_gb = gb_dev
        orig_fwd = mod.forward
        apply_silu = 1 if (getattr(mod, "fused_activation", None) == "silu" or getattr(mod, "activation_fn", None) == "silu") else 0
        eps_u32 = struct.unpack("<I", struct.pack("<f", float(mod.eps)))[0]

        def _fast_fwd(x, num_out_blocks=-1, compute_kernel_config=None):
            b_sz, h, w, c = (int(d) for d in x.shape)
            hw = h * w
            c_t = c // TILE_SIZE
            if (
                b_sz != 1
                or num_out_blocks != -1
                or x.layout != ttnn.TILE_LAYOUT
                or x.dtype != ttnn.bfloat16
                or (hw % TILE_SIZE) != 0
                or (c % TILE_SIZE) != 0
                or c_t > VAE_GN_MAX_CT
                or int(mod.num_local_groups) != VAE_GN_NUM_GROUPS
            ):
                return orig_fwd(x, num_out_blocks=num_out_blocks, compute_kernel_config=compute_kernel_config)
            r_t = hw // TILE_SIZE
            row_blk = max(1, VAE_GN_ROW_TILE_BUDGET // c_t)
            rt_p1, rt_p2, n_active = _get_rt(r_t)
            ones_d = vae._gn_ones
            st_loc = vae._gn_stats_local
            st_all = vae._gn_all_stats

            k1 = ("f3_vae_gn_p1_v1", c_t, row_blk)
            c1 = meta_cache.get(k1)
            if c1 is None:
                r1_ct = (
                    [VAE_GN_P1_CB_X, VAE_GN_P1_CB_ONES, c_t, row_blk]
                    + ttnn.TensorAccessorArgs(x).get_compile_time_args()
                    + ttnn.TensorAccessorArgs(ones_d).get_compile_time_args()
                )
                comp1_ct = [
                    VAE_GN_P1_CB_X, VAE_GN_P1_CB_ONES, VAE_GN_P1_CB_SUM, VAE_GN_P1_CB_SQ,
                    VAE_GN_P1_CB_OSUM, VAE_GN_P1_CB_OSQ, c_t, row_blk,
                ]
                w1_ct = (
                    [VAE_GN_P1_CB_OSUM, VAE_GN_P1_CB_OSQ, VAE_GN_P1_CB_SCR, c_t, VAE_GN_NUM_GROUPS]
                    + ttnn.TensorAccessorArgs(st_loc).get_compile_time_args()
                )
                cbs1 = [
                    _mk_cb(VAE_GN_P1_CB_X, ttnn.bfloat16, BF16_TILE_BYTES, DOUBLE_BUF * row_blk * c_t),
                    _mk_cb(VAE_GN_P1_CB_ONES, ttnn.float32, FP32_TILE_BYTES, 1),
                    _mk_cb(VAE_GN_P1_CB_SUM, ttnn.float32, FP32_TILE_BYTES, c_t),
                    _mk_cb(VAE_GN_P1_CB_SQ, ttnn.float32, FP32_TILE_BYTES, c_t),
                    _mk_cb(VAE_GN_P1_CB_OSUM, ttnn.float32, FP32_TILE_BYTES, c_t),
                    _mk_cb(VAE_GN_P1_CB_OSQ, ttnn.float32, FP32_TILE_BYTES, c_t),
                    _mk_cb(VAE_GN_P1_CB_SCR, ttnn.float32, FP32_TILE_BYTES, VAE_GN_P1_SCR_PAGES),
                ]
                sems1 = [
                    ttnn.SemaphoreDescriptor(
                        id=VAE_GN_SEM0_ID, core_type=ttnn.CoreType.WORKER, core_ranges=core_grid, initial_value=0,
                    )
                ]
                c1 = (r1_ct, comp1_ct, w1_ct, cbs1, sems1, _stable_prog_hash(k1))
                meta_cache[k1] = c1
            r1_ct, comp1_ct, w1_ct, cbs1, sems1, h1 = c1
            xa, oa, sla = _dev_addrs(x), _dev_addrs(ones_d), _dev_addrs(st_loc)
            mpd1 = ttnn.MeshProgramDescriptor()
            for d in range(n_cards):
                rd1 = ttnn.KernelDescriptor(
                    kernel_source=paths["f3_vae_gn_p1_reader.cpp"],
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_grid, compile_time_args=r1_ct, runtime_args=rt_p2,
                    common_runtime_args=[xa[d], oa[d]], config=ttnn.ReaderConfigDescriptor(),
                )
                cp1 = ttnn.KernelDescriptor(
                    kernel_source=paths["f3_vae_gn_p1_compute.cpp"],
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_grid, compile_time_args=comp1_ct, runtime_args=rt_p2,
                    common_runtime_args=[],
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                        fp32_dest_acc_en=True, dst_full_sync_en=False,
                    ),
                )
                wr1 = ttnn.KernelDescriptor(
                    kernel_source=paths["f3_vae_gn_p1_writer.cpp"],
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_grid, compile_time_args=w1_ct, runtime_args=rt_p1,
                    common_runtime_args=[sla[d], VAE_GN_SEM0_ID, c0_x, c0_y, n_active],
                    config=ttnn.WriterConfigDescriptor(),
                )
                p1 = ttnn.ProgramDescriptor(kernels=[rd1, wr1, cp1], semaphores=sems1, cbs=cbs1)
                p1.custom_program_hash = h1
                coord = ttnn.MeshCoordinate(0, d)
                mpd1[ttnn.MeshCoordinateRange(coord, coord)] = p1
            ttnn.generic_op([x, ones_d, st_loc], mpd1)

            sems_ag = vae._ccl_mgr.get_ag_ping_pong_semaphore(1)
            ttnn.experimental.all_gather_async(
                st_loc,
                dim=VAE_WPAR_SHARD_DIM,
                cluster_axis=1,
                mesh_device=mesh,
                topology=ttnn.Topology.Ring,
                multi_device_global_semaphore=sems_ag,
                persistent_output_tensor=st_all,
                num_links=1,
            )

            out = ttnn.empty_like(x)
            k2 = ("f3_vae_gn_p2_v1", c_t, row_blk, apply_silu)
            c2 = meta_cache.get(k2)
            if c2 is None:
                r2_ct = (
                    [VAE_GN_P2_CB_X, VAE_GN_P2_CB_A, VAE_GN_P2_CB_B, VAE_GN_P2_CB_SCR, c_t, VAE_GN_NUM_GROUPS, n_cards, row_blk]
                    + ttnn.TensorAccessorArgs(x).get_compile_time_args()
                    + ttnn.TensorAccessorArgs(st_all).get_compile_time_args()
                    + ttnn.TensorAccessorArgs(gb_dev).get_compile_time_args()
                )
                comp2_ct = [
                    VAE_GN_P2_CB_X, VAE_GN_P2_CB_A, VAE_GN_P2_CB_B, VAE_GN_P2_CB_TMP, VAE_GN_P2_CB_OUT,
                    c_t, row_blk, apply_silu,
                ]
                w2_ct = (
                    [VAE_GN_P2_CB_OUT, c_t, row_blk]
                    + ttnn.TensorAccessorArgs(out).get_compile_time_args()
                )
                cbs2 = [
                    _mk_cb(VAE_GN_P2_CB_X, ttnn.bfloat16, BF16_TILE_BYTES, DOUBLE_BUF * row_blk * c_t),
                    _mk_cb(VAE_GN_P2_CB_A, ttnn.float32, FP32_TILE_BYTES, c_t),
                    _mk_cb(VAE_GN_P2_CB_B, ttnn.float32, FP32_TILE_BYTES, c_t),
                    _mk_cb(VAE_GN_P2_CB_TMP, ttnn.float32, FP32_TILE_BYTES, row_blk * c_t),
                    _mk_cb(VAE_GN_P2_CB_SCR, ttnn.float32, FP32_TILE_BYTES, VAE_GN_P2_SCR_PAGES),
                    _mk_cb(VAE_GN_P2_CB_OUT, ttnn.bfloat16, BF16_TILE_BYTES, DOUBLE_BUF * row_blk * c_t),
                ]
                c2 = (r2_ct, comp2_ct, w2_ct, cbs2, _stable_prog_hash(k2))
                meta_cache[k2] = c2
            r2_ct, comp2_ct, w2_ct, cbs2, h2 = c2
            n_per_grp = float(hw * n_cards * (c // VAE_GN_NUM_GROUPS))
            inv_n_u32 = struct.unpack("<I", struct.pack("<f", 1.0 / n_per_grp))[0]
            saa, gba, outa = _dev_addrs(st_all), _dev_addrs(gb_dev), _dev_addrs(out)
            mpd2 = ttnn.MeshProgramDescriptor()
            for d in range(n_cards):
                rd2 = ttnn.KernelDescriptor(
                    kernel_source=paths["f3_vae_gn_p2_reader.cpp"],
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_grid, compile_time_args=r2_ct, runtime_args=rt_p2,
                    common_runtime_args=[xa[d], saa[d], gba[d], inv_n_u32, eps_u32],
                    config=ttnn.ReaderConfigDescriptor(),
                )
                cp2 = ttnn.KernelDescriptor(
                    kernel_source=paths["f3_vae_gn_p2_compute.cpp"],
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_grid, compile_time_args=comp2_ct, runtime_args=rt_p2,
                    common_runtime_args=[],
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                        fp32_dest_acc_en=True, dst_full_sync_en=False,
                    ),
                )
                wr2 = ttnn.KernelDescriptor(
                    kernel_source=paths["f3_vae_gn_p2_writer.cpp"],
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=core_grid, compile_time_args=w2_ct, runtime_args=rt_p2,
                    common_runtime_args=[outa[d]], config=ttnn.WriterConfigDescriptor(),
                )
                p2 = ttnn.ProgramDescriptor(kernels=[rd2, wr2, cp2], semaphores=[], cbs=cbs2)
                p2.custom_program_hash = h2
                coord = ttnn.MeshCoordinate(0, d)
                mpd2[ttnn.MeshCoordinateRange(coord, coord)] = p2
            ttnn.generic_op([x, st_all, gb_dev, out], mpd2)
            return out

        mod.forward = _fast_fwd

    for i, rb in enumerate(vae.mid_block.resnets):
        _patch_one(rb.norm1, f"decoder.mid_block.resnets.{i}.norm1")
        _patch_one(rb.norm2, f"decoder.mid_block.resnets.{i}.norm2")
    for u, ub in enumerate(vae.up_blocks):
        for r, rb in enumerate(ub.resnets):
            _patch_one(rb.norm1, f"decoder.up_blocks.{u}.resnets.{r}.norm1")
            _patch_one(rb.norm2, f"decoder.up_blocks.{u}.resnets.{r}.norm2")
    _patch_one(vae.conv_norm_out, "decoder.conv_norm_out")


def decode_flux3_vae_wpar_device(vae, lat_dev, height: int, width: int, mesh):
    """Run 4-card w_parallel FLUX 3 VAE Decoder on-device and return (out_nhwc_rm, pad_w_lat)."""
    lat_h = height // VAE_LAT_DOWNSAMPLE
    lat_w = width // VAE_LAT_DOWNSAMPLE
    pad_w_lat = (VAE_WPAR_FACTOR - (lat_w % VAE_WPAR_FACTOR)) % VAE_WPAR_FACTOR
    zs = zn = z_rm = zp = z_sh_rm = z_sh = x = None
    try:
        bn_std = getattr(vae, "_bn_std_cached", None)
        if bn_std is None:
            v_eps = ttnn.add(vae.bn_running_var.data, vae.bn_eps)
            bn_std = ttnn.sqrt(v_eps)
            _safe_dealloc(v_eps)
            vae._bn_std_cached = bn_std
        zs = ttnn.multiply(lat_dev, bn_std)
        zn = ttnn.add(zs, vae.bn_running_mean.data)
        _safe_dealloc(zs)
        zs = None
        z_rm = ttnn.to_layout(zn, ttnn.ROW_MAJOR_LAYOUT)
        _safe_dealloc(zn)
        zn = None
        z6 = z_rm.reshape([1, lat_h // LATENT_PATCH_SIZE, lat_w // LATENT_PATCH_SIZE, LATENT_MEAN_CH, LATENT_PATCH_SIZE, LATENT_PATCH_SIZE])
        zp = ttnn.permute(z6, VAE_UNPATCH_PERMUTE)
        _safe_dealloc(z_rm)
        z_rm = None
        z4 = zp.reshape([1, lat_h, lat_w, LATENT_MEAN_CH])
        z_sh_rm = _wshard_rm_edge_pad_ondev(z4, vae, lat_h, lat_w, pad_w_lat, mesh)
        _safe_dealloc(zp)
        zp = None
        z_sh = ttnn.to_layout(z_sh_rm, ttnn.TILE_LAYOUT)
        _safe_dealloc(z_sh_rm)
        z_sh_rm = None
        x = vae.post_quant_conv.forward(z_sh)
        _safe_dealloc(z_sh)
        z_sh = None
        x_nxt = vae.conv_in.forward(x)
        _safe_dealloc(x)
        x = x_nxt
        x_nxt = vae.mid_block.forward(x)
        _safe_dealloc(x)
        x = x_nxt
        for blk in vae.up_blocks:
            x_nxt = blk.forward(x)
            _safe_dealloc(x)
            x = x_nxt
        x_nxt = vae.conv_norm_out.forward(x)
        _safe_dealloc(x)
        x = x_nxt
        out = vae.conv_out.forward(x)
        _safe_dealloc(x)
        x = None
        _, hl, wl, _ = (int(d) for d in out.shape)
        out_flat = ttnn.reshape(out, (1, 1, hl, wl * RGB_CHANNELS))
        if (
            out_flat is not out
            and hasattr(out_flat, "buffer_address")
            and hasattr(out, "buffer_address")
            and out_flat.buffer_address() != out.buffer_address()
        ):
            _safe_dealloc(out)
        return out_flat, pad_w_lat
    except BaseException:
        for t_ in (zs, zn, z_rm, zp, z_sh_rm, z_sh, x):
            _safe_dealloc(t_)
        raise


def readback_flux3_vae_wpar_u8(out_dev, width: int, pad_w_lat: int, mesh, pool=None, dealloc_out: bool = True) -> np.ndarray:
    """Readback 4-card w_parallel ROW_MAJOR [1, 1, H, W_local*3] or [1, H, W_local, 3] BF16 -> RGB uint8 via LUT."""
    out_f = None
    try:
        _, d1, d2, d3 = (int(d) for d in out_dev.shape)
        if d1 == 1 and d3 % RGB_CHANNELS == 0:
            hl, wl = d2, d3 // RGB_CHANNELS
            shards = ttnn.get_device_tensors(out_dev)
        else:
            hl, wl = d1, d2
            out_f = ttnn.reshape(out_dev, (1, 1, hl, wl * RGB_CHANNELS))
            shards = ttnn.get_device_tensors(out_f)
        full_u8 = np.empty((hl, wl * len(shards), RGB_CHANNELS), dtype=np.uint8)
        _get_bf16_to_u8_lut()

        def _d2h_and_u8(args):
            ci, sh = args
            full_u8[:, ci * wl : (ci + 1) * wl, :] = postprocess_bf16_rm_to_u8(ttnn.to_torch(sh), height=hl, width=wl)

        if pool is not None:
            list(pool.map(_d2h_and_u8, enumerate(shards)))
        else:
            for ci, sh in enumerate(shards):
                _d2h_and_u8((ci, sh))
        _safe_dealloc(out_f)
        out_f = None
        if dealloc_out:
            _safe_dealloc(out_dev)
        ttnn.synchronize_device(mesh)
        if pad_w_lat > 0:
            full_u8 = np.ascontiguousarray(full_u8[:, :width, :])
        return full_u8
    finally:
        _safe_dealloc(out_f)
        if dealloc_out:
            _safe_dealloc(out_dev)


def decode_flux3_vae_wpar(vae, lat_dev, height: int, width: int, mesh, pool=None) -> np.ndarray:
    """Decode denoised FLUX 3 latent tokens -> RGB uint8 (4-card w_parallel w/o _all_gather_hw, or TP=1)."""
    lat_h = height // VAE_LAT_DOWNSAMPLE
    lat_w = width // VAE_LAT_DOWNSAMPLE
    use_wpar = bool(getattr(vae, "_use_wpar", False))
    if not use_wpar:
        z_dev = out_nhwc = out_flat = None
        try:
            z_dev = vae.preprocess_and_unpatchify(lat_dev, height=lat_h, width=lat_w)
            out_nhwc = vae.forward(z_dev, traced=False)
            _safe_dealloc(z_dev)
            z_dev = None
            out_flat = ttnn.reshape(out_nhwc, (1, 1, height, width * RGB_CHANNELS))
            sh0 = ttnn.get_device_tensors(out_flat)[0] if int(mesh.shape[1]) > 1 else out_flat
            bf16_host = ttnn.to_torch(sh0)
            _safe_dealloc(out_flat)
            out_flat = None
            _safe_dealloc(out_nhwc)
            out_nhwc = None
            ttnn.synchronize_device(mesh)
            return postprocess_bf16_rm_to_u8(bf16_host, height=height, width=width)
        finally:
            for t_ in (z_dev, out_flat, out_nhwc):
                _safe_dealloc(t_)

    out, pad_w_lat = decode_flux3_vae_wpar_device(vae, lat_dev, height=height, width=width, mesh=mesh)
    return readback_flux3_vae_wpar_u8(out, width=width, pad_w_lat=pad_w_lat, mesh=mesh, pool=pool, dealloc_out=True)


def build_flux3_vae_encoder(mesh, vae_state_dict: dict):
    """Build zero-L1_SMALL 100%-Conv3d Flux2VaeEncoder on MeshDevice(1, tp)."""
    from models.tt_dit.layers.linear import Linear
    from models.tt_dit.layers.module import Module, ModuleList, Parameter
    from models.tt_dit.models.vae.vae import (
        VaeContext,
        VaeConv2d,
        VaeMidBlock,
        VaeNormDescGroup,
        VaeResnetBlock,
        _norm,
    )
    from models.tt_dit.utils.substate import pop_substate, rename_substate

    class _Conv3dDownsampler(Module):
        def __init__(self, *, num_channels: int, ctx: VaeContext):
            super().__init__()
            grid = ctx.device.compute_with_storage_grid_size()
            c_blk = min(CONV3D_DS_MAX_C_BLK, num_channels)
            self.num_channels = num_channels
            self._ctx = ctx
            self.conv_config = ttnn.Conv3dConfig(
                weights_dtype=ttnn.bfloat16,
                T_out_block=1,
                H_out_block=CONV3D_DS_H_BLK,
                W_out_block=CONV3D_DS_W_BLK,
                C_out_block=c_blk,
                C_in_block=c_blk,
                compute_with_storage_grid_size=(grid.x, grid.y),
            )
            self.weight = Parameter(
                total_shape=[CONV3D_KERNEL_ELEMS * num_channels, num_channels],
                device=ctx.device,
                pad_value=0,
            )
            self.bias = Parameter(total_shape=[1, num_channels], device=ctx.device, pad_value=0)
            self.compute_kernel_config = ttnn.init_device_compute_kernel_config(
                ctx.device.arch(),
                math_fidelity=ttnn.MathFidelity.HiFi2,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=True,
            )

        def _prepare_torch_state(self, state):
            if "conv.weight" in state:
                state["weight"] = state.pop("conv.weight")
            if "conv.bias" in state:
                state["bias"] = state.pop("conv.bias")
            if "weight" in state:
                w = state["weight"].unsqueeze(2)
                w_tt = ttnn.from_torch(w, dtype=ttnn.bfloat16, pad_value=0)
                prep = ttnn.experimental.prepare_conv3d_weights(
                    weight_tensor=w_tt,
                    C_in_block=self.conv_config.C_in_block,
                    device=self._ctx.device,
                )
                sh0 = ttnn.get_device_tensors(prep)[0] if hasattr(ttnn, "get_device_tensors") else prep
                state["weight"] = ttnn.to_torch(sh0)
            if "bias" in state:
                state["bias"] = state["bias"].reshape(1, -1)

        def forward(self, x):
            n, h, w, c = x.shape
            x_rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT) if x.layout != ttnn.ROW_MAJOR_LAYOUT else x
            x_pad = ttnn.pad(x_rm, STRIDE2_PAD_SPEC, value=0.0)
            if x_rm is not x:
                _safe_dealloc(x_rm)
            x_5d = ttnn.reshape(x_pad, (n, 1, h + 1, w + 1, c))
            y = ttnn.experimental.conv3d(
                input_tensor=x_5d,
                weight_tensor=self.weight.data,
                bias_tensor=self.bias.data,
                device=self._ctx.device,
                config=self.conv_config,
                output_channels=self.num_channels,
                kernel_size=CONV3D_KERNEL_3X3,
                stride=CONV3D_STRIDE_2,
                padding=CONV3D_PAD_ZERO,
                padding_mode="zeros",
                dtype=ttnn.bfloat16,
                compute_kernel_config=self.compute_kernel_config,
            )
            _safe_dealloc(x_pad)
            _, _, h2, w2, c2 = y.shape
            y4 = ttnn.reshape(y, (n, h2, w2, c2))
            y_tile = ttnn.to_layout(y4, ttnn.TILE_LAYOUT)
            _safe_dealloc(y)
            return y_tile

    class _Conv3dDownBlock(Module):
        def __init__(self, *, in_channels, out_channels, num_layers, downsample, norm, ctx):
            super().__init__()
            self.resnets = ModuleList(
                VaeResnetBlock(
                    in_channels=in_channels if i == 0 else out_channels,
                    out_channels=out_channels,
                    norm=norm,
                    ctx=ctx,
                )
                for i in range(num_layers)
            )
            self.downsampler = _Conv3dDownsampler(num_channels=out_channels, ctx=ctx) if downsample else None

        def forward(self, x):
            for blk in self.resnets:
                x_next = blk.forward(x)
                _safe_dealloc(x)
                x = x_next
            if self.downsampler is not None:
                x_next = self.downsampler.forward(x)
                _safe_dealloc(x)
                x = x_next
            return x

    class _Flux2VaeEncoder(Module):
        def __init__(self, *, device, block_out_channels=(128, 256, 512, 512), layers_per_block=2, z_channels=32):
            super().__init__()
            ctx = VaeContext(
                tp_axis=None, device=device, ccl_manager=None,
                h_mesh_axis=None, h_factor=1, w_mesh_axis=None, w_factor=1, use_conv3d=True,
            )
            self._ctx = ctx
            grid = device.compute_with_storage_grid_size()
            norm_desc = VaeNormDescGroup(num_groups=DEFAULT_NORM_GROUPS, eps=DEFAULT_NORM_EPS)
            self.conv_in = VaeConv2d(CONV3D_IN_PAD_CH, block_out_channels[0], kernel_size=3, padding=1, ctx=ctx)
            ch_pairs = [(block_out_channels[0], block_out_channels[0])] + list(itertools.pairwise(block_out_channels))
            self.down_blocks = ModuleList(
                _Conv3dDownBlock(
                    in_channels=ch_in, out_channels=ch_out, num_layers=layers_per_block,
                    downsample=(i != len(block_out_channels) - 1),
                    norm=norm_desc, ctx=ctx,
                )
                for i, (ch_in, ch_out) in enumerate(ch_pairs)
            )
            self.mid_block = VaeMidBlock(num_channels=block_out_channels[-1], norm=norm_desc, ctx=ctx)
            self.conv_norm_out = _norm(norm_desc, num_channels=block_out_channels[-1], ctx=ctx, activation_fn="silu")
            self.conv_out = VaeConv2d(
                block_out_channels[-1], 2 * z_channels, kernel_size=3, padding=1, tensor_parallel=False, ctx=ctx
            )
            self.quant_conv = Linear(2 * z_channels, 2 * z_channels, mesh_device=ctx.device)
            bn_size = (LATENT_PATCH_SIZE ** 2) * z_channels
            self.bn_running_mean = Parameter(total_shape=[bn_size], device=ctx.device)
            self.bn_running_var = Parameter(total_shape=[bn_size], device=ctx.device)
            self.bn_eps = DEFAULT_BN_EPS
            self._bn_std = None

            def _set_c3d(mod, key):
                ci, co, hb, wb = VAE_ENC_CONV3D_BLOCKINGS[key]
                mod.inner.conv_config = ttnn.Conv3dConfig(
                    weights_dtype=ttnn.bfloat16,
                    T_out_block=1,
                    H_out_block=hb,
                    W_out_block=wb,
                    C_out_block=co,
                    C_in_block=ci,
                    compute_with_storage_grid_size=(grid.x, grid.y),
                )

            _set_c3d(self.conv_in, "conv_in")
            _set_c3d(self.down_blocks[DOWN1_IDX].resnets[0].conv1, "down1_c1")
            _set_c3d(self.down_blocks[DOWN2_IDX].resnets[0].conv1, "down2_c1")
            _set_c3d(self.conv_out, "conv_out")
            fb_ci, fb_co, fb_hb, fb_wb = VAE_ENC_FALLBACK_BLOCKING
            for m in _iter_modules(self):
                inner = getattr(m, "inner", None)
                cfg = getattr(inner, "conv_config", None) if inner is not None else None
                if inner is not None and (
                    cfg is None or (int(getattr(cfg, "H_out_block", 0)) <= 1 and int(getattr(cfg, "W_out_block", 0)) <= 1)
                ):
                    c_in_blk = min(fb_ci, int(getattr(cfg, "C_in_block", fb_ci))) if cfg is not None else fb_ci
                    inner.conv_config = ttnn.Conv3dConfig(
                        weights_dtype=ttnn.bfloat16,
                        T_out_block=1,
                        H_out_block=fb_hb,
                        W_out_block=fb_wb,
                        C_out_block=fb_co,
                        C_in_block=c_in_blk,
                        compute_with_storage_grid_size=(grid.x, grid.y),
                    )

            kc_h2 = ttnn.init_device_compute_kernel_config(
                device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
                fp32_dest_acc_en=True, packer_l1_acc=True,
            )
            kc_h4 = ttnn.init_device_compute_kernel_config(
                device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                fp32_dest_acc_en=True, packer_l1_acc=True,
            )
            for m in _iter_modules(self):
                if hasattr(m, "compute_kernel_config"):
                    m.compute_kernel_config = kc_h2
            self.conv_in.inner.compute_kernel_config = kc_h4
            self.conv_out.inner.compute_kernel_config = kc_h4

        def _prepare_torch_state(self, state):
            pop_substate(state, "decoder")
            pop_substate(state, "post_quant_conv")
            if "quant_conv.weight" in state:
                state["quant_conv.weight"] = state["quant_conv.weight"].squeeze(-1).squeeze(-1)
            if "bn.running_mean" in state:
                state["bn_running_mean"] = state.pop("bn.running_mean")
            if "bn.running_var" in state:
                state["bn_running_var"] = state.pop("bn.running_var")
            state.pop("bn.num_batches_tracked", None)
            rename_substate(state, "encoder", "")
            if "conv_in.weight" in state:
                w = state["conv_in.weight"]
                if w.shape[1] < CONV3D_IN_PAD_CH:
                    kh, kw = w.shape[-2], w.shape[-1]
                    pad = torch.zeros((w.shape[0], CONV3D_IN_PAD_CH - w.shape[1], kh, kw), dtype=w.dtype)
                    state["conv_in.weight"] = torch.cat([w, pad], dim=1)
            for k in list(state.keys()):
                if ".downsamplers.0." in k:
                    state[k.replace(".downsamplers.0.", ".downsampler.")] = state.pop(k)

        def forward(self, img_nhwc_bf16: torch.Tensor):
            return self.encode_image_to_tokens(img_nhwc_bf16)

        def encode_image_to_tokens(self, img_nhwc_bf16: torch.Tensor, shard_batch: bool = False):
            if self._bn_std is None:
                v_eps = ttnn.add(self.bn_running_var.data, self.bn_eps)
                self._bn_std = ttnn.sqrt(v_eps)
                _safe_dealloc(v_eps)
            b, h, w, c = img_nhwc_bf16.shape
            if c < CONV3D_IN_PAD_CH:
                pad_buf = torch.zeros((b, h, w, CONV3D_IN_PAD_CH), dtype=img_nhwc_bf16.dtype)
                pad_buf[..., :c] = img_nhwc_bf16
                img_in = pad_buf
            else:
                img_in = img_nhwc_bf16.contiguous()
            mapper = (
                ttnn.ShardTensorToMesh(self._ctx.device, dim=0)
                if shard_batch
                else ttnn.ReplicateTensorToMesh(self._ctx.device)
            )
            x = ttnn.from_torch(
                img_in,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self._ctx.device,
                mesh_mapper=mapper,
            )
            moments = mean = mean_rm = p_perm = toks = sub = None
            try:
                x_next = self.conv_in.forward(x)
                _safe_dealloc(x)
                x = x_next
                for blk in self.down_blocks:
                    x = blk.forward(x)
                x_next = self.mid_block.forward(x)
                _safe_dealloc(x)
                x = x_next
                x_next = self.conv_norm_out.forward(x)
                _safe_dealloc(x)
                x = x_next
                x_next = self.conv_out.forward(x)
                _safe_dealloc(x)
                x = x_next
                moments = self.quant_conv.forward(x)
                _safe_dealloc(x)
                x = None
                h8, w8 = int(moments.shape[1]), int(moments.shape[2])
                mean = ttnn.slice(moments, [0, 0, 0, 0], [1, h8, w8, LATENT_MEAN_CH])
                _safe_dealloc(moments)
                moments = None
                mean_rm = ttnn.to_layout(mean, ttnn.ROW_MAJOR_LAYOUT)
                _safe_dealloc(mean)
                mean = None
                p = mean_rm.reshape(
                    [1, h8 // LATENT_PATCH_SIZE, LATENT_PATCH_SIZE, w8 // LATENT_PATCH_SIZE, LATENT_PATCH_SIZE, LATENT_MEAN_CH]
                )
                p_perm = ttnn.permute(p, PATCH_PERMUTE_ORDER)
                _safe_dealloc(mean_rm)
                mean_rm = None
                toks_rm = p_perm.reshape([1, (h8 // LATENT_PATCH_SIZE) * (w8 // LATENT_PATCH_SIZE), LATENT_PACKED_CH])
                toks = ttnn.to_layout(toks_rm, ttnn.TILE_LAYOUT)
                _safe_dealloc(p_perm)
                p_perm = None
                sub = ttnn.subtract(toks, self.bn_running_mean.data)
                _safe_dealloc(toks)
                toks = None
                normed = ttnn.divide(sub, self._bn_std)
                _safe_dealloc(sub)
                sub = None
                return normed
            except Exception:
                for t_ in (x, moments, mean, mean_rm, p_perm, toks, sub):
                    _safe_dealloc(t_)
                raise

    venc = _Flux2VaeEncoder(device=mesh)
    venc.load_torch_state_dict(dict(vae_state_dict), strict=True)
    patch_gn_welford_pristine(venc, mesh.arch())
    return venc
