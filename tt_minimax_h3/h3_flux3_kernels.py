#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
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
VAE_WPAR_FACTOR = 4
VAE_WPAR_CCL_LINKS = 2
VAE_WPAR_CONV_OUT_BLOCKING = (128, 32, 32, 16)
VAE_WPAR_SHARD_DIM = 2
VAE_D2H_WORKERS = 4
VAE_LAT_DOWNSAMPLE = 8
VAE_UNPATCH_PERMUTE = [0, 1, 4, 2, 5, 3]
VAE_ENC_FALLBACK_BLOCKING = (128, 64, 8, 8)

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
PUP_GDN_K_TILE_OFF = 16
PUP_GDN_CONST_TILES = 4
PUP_GDN_CONST_INV128_IDX = 2
PUP_GDN_CONST_EPS_IDX = 3
PUP_GDN_VD_DIM = 128.0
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
            uint32_t g0 = get_write_ptr(cb_g);
            uint32_t w0 = get_write_ptr(cb_w);
            uint32_t b0 = get_write_ptr(cb_b);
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

    const uint32_t h  = get_arg_val<uint32_t>(0);
    const uint32_t kh = h >> 1;

    const uint32_t allp_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t hist_addr   = get_common_arg_val<uint32_t>(1);
    const uint32_t convw_addr  = get_common_arg_val<uint32_t>(2);
    const uint32_t params_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t S_addr      = get_common_arg_val<uint32_t>(4);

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
    constexpr auto consts_args = TensorAccessorArgs<S_args.next_compile_time_args_offset()>();
    const uint32_t consts_addr = get_common_arg_val<uint32_t>(5);
    const auto consts_acc = TensorAccessor(consts_args, consts_addr, f32_tile_bytes);

    uint32_t scratch_base = get_write_ptr(cb_scratch);
    uint32_t hist_l1   = scratch_base;
    uint32_t convw_l1  = scratch_base + 4608;
    uint32_t params_l1 = scratch_base + 10752;
    uint32_t new_l1    = scratch_base + 11328;
    uint32_t ba_l1     = scratch_base + 12864;
    uint32_t qkvz_l1   = scratch_base + 16960;

    // Issue ALL DRAM/L1 DMA reads upfront (including 64 KiB S_in + zero/const tile fills -> 0 CPU zero loops!)
    cb_reserve_back(cb_S_in, 16);
    uint32_t S_ptr = get_write_ptr(cb_S_in);
    for (uint32_t idx = 0; idx < 16; ++idx) {
        noc_async_read_tile(h * 16 + idx, S_acc, S_ptr + idx * f32_tile_bytes);
    }
    cb_reserve_back(cb_sc1, 1);
    cb_reserve_back(cb_sc128, 1);
    cb_reserve_back(cb_eps, 1);
    noc_async_read_tile(1, consts_acc, get_write_ptr(cb_sc1));
    noc_async_read_tile(2, consts_acc, get_write_ptr(cb_sc128));
    noc_async_read_tile(3, consts_acc, get_write_ptr(cb_eps));

    uint32_t xp0 = get_write_ptr(cb_in_x);
    uint32_t wp0 = get_write_ptr(cb_in_w);
    cb_reserve_back(cb_z, 4);
    cb_reserve_back(cb_norm_w, 4);
    cb_reserve_back(cb_scalars, 4);
    uint32_t z_ptr  = get_write_ptr(cb_z);
    uint32_t nw_ptr = get_write_ptr(cb_norm_w);
    uint32_t sc_ptr = get_write_ptr(cb_scalars);
    for (uint32_t t = 0; t < 4; ++t) {
        noc_async_read_tile(0, consts_acc, xp0    + t * f32_tile_bytes);
        noc_async_read_tile(0, consts_acc, wp0    + t * f32_tile_bytes);
        noc_async_read_tile(0, consts_acc, z_ptr  + t * f32_tile_bytes);
        noc_async_read_tile(0, consts_acc, nw_ptr + t * f32_tile_bytes);
        noc_async_read_tile(0, consts_acc, sc_ptr + t * f32_tile_bytes);
    }

    noc_async_read_page(h, hist_acc, hist_l1);
    noc_async_read_page(h, convw_acc, convw_l1);
    noc_async_read_page(h, params_acc, params_l1);
    noc_async_read_tile(BA_TILE_OFF,     allp_acc, ba_l1);
    noc_async_read_tile(BA_TILE_OFF + 1, allp_acc, ba_l1 + bf16_tile_bytes);
    for (uint32_t t = 0; t < 4; ++t) {
        noc_async_read_tile(4 * kh + t,               allp_acc, qkvz_l1 + (0 + t)  * bf16_tile_bytes);
        noc_async_read_tile(K_TILE_OFF + 4 * kh + t,  allp_acc, qkvz_l1 + (4 + t)  * bf16_tile_bytes);
        noc_async_read_tile(V_TILE_OFF + 4 * h + t,   allp_acc, qkvz_l1 + (8 + t)  * bf16_tile_bytes);
        noc_async_read_tile(Z_TILE_OFF + 4 * h + t,   allp_acc, qkvz_l1 + (12 + t) * bf16_tile_bytes);
    }

    noc_async_read_barrier();
    cb_push_back(cb_sc1, 1);
    cb_push_back(cb_sc128, 1);
    cb_push_back(cb_eps, 1);
    cb_push_back(cb_S_in, 16);

    uint32_t* qkv_new = reinterpret_cast<uint32_t*>(new_l1);
    for (uint32_t t = 0; t < 12; ++t) {
        extract_row0_bf16_tile_to_f32(
            reinterpret_cast<const uint16_t*>(qkvz_l1 + t * bf16_tile_bytes),
            qkv_new + t * 32);
    }

    uint32_t ba_off = (h < 16) ? h : (256 + (h - 16));
    uint32_t b_bits = uint32_t(reinterpret_cast<const uint16_t*>(ba_l1)[ba_off]) << 16;
    uint32_t a_bits = uint32_t(reinterpret_cast<const uint16_t*>(ba_l1 + bf16_tile_bytes)[ba_off]) << 16;
    const uint32_t* params_u32 = reinterpret_cast<const uint32_t*>(params_l1);
    // Only scalar [0] needed per tile (BroadcastType::SCALAR in compute -> 4 stores instead of 4096!)
    *reinterpret_cast<uint32_t*>(sc_ptr + 0 * f32_tile_bytes) = a_bits;
    *reinterpret_cast<uint32_t*>(sc_ptr + 1 * f32_tile_bytes) = params_u32[1];
    *reinterpret_cast<uint32_t*>(sc_ptr + 2 * f32_tile_bytes) = params_u32[0];
    *reinterpret_cast<uint32_t*>(sc_ptr + 3 * f32_tile_bytes) = b_bits;
    cb_push_back(cb_scalars, 4);

    for (uint32_t t = 0; t < 4; ++t) {
        uint32_t* zt = reinterpret_cast<uint32_t*>(z_ptr + t * f32_tile_bytes);
        uint32_t tmp32[32];
        extract_row0_bf16_tile_to_f32(
            reinterpret_cast<const uint16_t*>(qkvz_l1 + (12 + t) * bf16_tile_bytes),
            tmp32);
        write_row0_only_f32(zt, tmp32);
    }
    cb_push_back(cb_z, 4);

    for (uint32_t t = 0; t < 4; ++t) {
        uint32_t* nwt = reinterpret_cast<uint32_t*>(nw_ptr + t * f32_tile_bytes);
        write_row0_only_f32(nwt, params_u32 + 2 + t * 32);
    }
    cb_push_back(cb_norm_w, 4);

    const uint32_t* hist_u32  = reinterpret_cast<const uint32_t*>(hist_l1);
    const uint32_t* convw_u32 = reinterpret_cast<const uint32_t*>(convw_l1);
    for (uint32_t vec = 0; vec < 3; ++vec) {
        uint32_t voff = vec * 128;
        for (uint32_t tap = 0; tap < 4; ++tap) {
            const uint32_t* x_src = (tap < 3) ? (hist_u32 + tap * 384 + voff) : (qkv_new + voff);
            const uint32_t* w_src = convw_u32 + tap * 384 + voff;
            cb_reserve_back(cb_in_x, 4);
            cb_reserve_back(cb_in_w, 4);
            uint32_t xp = get_write_ptr(cb_in_x);
            uint32_t wp = get_write_ptr(cb_in_w);
            for (uint32_t t = 0; t < 4; ++t) {
                write_row0_only_f32(reinterpret_cast<uint32_t*>(xp + t * f32_tile_bytes), x_src + t * 32);
                write_row0_only_f32(reinterpret_cast<uint32_t*>(wp + t * f32_tile_bytes), w_src + t * 32);
            }
            cb_push_back(cb_in_x, 4);
            cb_push_back(cb_in_w, 4);
        }
    }

    uint32_t* h_mut = reinterpret_cast<uint32_t*>(hist_l1);
    for (uint32_t i = 0; i < 2 * 384; ++i) h_mut[i] = h_mut[i + 384];
    for (uint32_t i = 0; i < 384; ++i) h_mut[2 * 384 + i] = qkv_new[i];
    noc_async_write_page(h, hist_acc, hist_l1);
    noc_async_write_barrier();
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
    constexpr uint32_t cb_in_x      = tt::CBIndex::c_0;
    constexpr uint32_t cb_in_w      = tt::CBIndex::c_1;
    constexpr uint32_t cb_z         = tt::CBIndex::c_2;
    constexpr uint32_t cb_norm_w    = tt::CBIndex::c_3;
    constexpr uint32_t cb_scalars   = tt::CBIndex::c_4;
    constexpr uint32_t cb_S_in      = tt::CBIndex::c_5;
    constexpr uint32_t cb_sc1       = tt::CBIndex::c_6;
    constexpr uint32_t cb_sc128     = tt::CBIndex::c_7;
    constexpr uint32_t cb_eps       = tt::CBIndex::c_8;
    constexpr uint32_t cb_q         = tt::CBIndex::c_9;
    constexpr uint32_t cb_k         = tt::CBIndex::c_10;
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

    constexpr uint32_t INV_SQRT_128_BITS = 0x3db504f3u;
    constexpr uint32_t EPS_1E6_BITS      = 0x358637bdu;

    compute_kernel_hw_startup(cb_in_x, cb_in_w, cb_tmp);

    cb_wait_front(cb_sc1, 1);
    cb_wait_front(cb_sc128, 1);
    cb_wait_front(cb_eps, 1);

    cb_wait_front(cb_scalars, 4);
    reconfig_data_format_srca(cb_scalars);
    pack_reconfig_data_format(cb_d);
    copy_init(cb_scalars);
    cb_reserve_back(cb_d, 1);
    cb_reserve_back(cb_beta, 1);
    tile_regs_acquire();
    copy_tile(cb_scalars, 0, 0);
    copy_tile(cb_scalars, 1, 1);
    copy_tile(cb_scalars, 2, 2);
    copy_tile(cb_scalars, 3, 3);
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
    exp_tile_init();
    exp_tile(0);
    sigmoid_tile_init<false>();
    sigmoid_tile<VectorMode::RC, false>(3);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_d);
    pack_tile(3, cb_beta);
    tile_regs_release();
    cb_push_back(cb_d, 1);
    cb_push_back(cb_beta, 1);
    cb_pop_front(cb_scalars, 4);
    cb_wait_front(cb_d, 1);
    cb_wait_front(cb_beta, 1);

    const uint32_t out_cbs[3] = {cb_q, cb_k, cb_v};
    for (uint32_t vec = 0; vec < 3; ++vec) {
        reconfig_data_format(cb_in_x, cb_in_w);
        pack_reconfig_data_format(cb_tmp);
        mul_init(cb_in_x, cb_in_w);
        cb_reserve_back(cb_tmp, 4);
        PACK((llk_pack_reconfig_l1_acc(0)));
        for (uint32_t tap = 0; tap < 4; ++tap) {
            cb_wait_front(cb_in_x, 4);
            cb_wait_front(cb_in_w, 4);
            tile_regs_acquire();
            for (uint32_t t = 0; t < 4; ++t) mul_tiles(cb_in_x, cb_in_w, t, t, t);
            tile_regs_commit();
            tile_regs_wait();
            if (tap == 1) PACK((llk_pack_reconfig_l1_acc(1)));
            for (uint32_t t = 0; t < 4; ++t) pack_tile<true>(t, cb_tmp, t);
            tile_regs_release();
            cb_pop_front(cb_in_x, 4);
            cb_pop_front(cb_in_w, 4);
        }
        PACK((llk_pack_reconfig_l1_acc(0)));
        cb_push_back(cb_tmp, 4);
        cb_wait_front(cb_tmp, 4);

        reconfig_data_format_srca(cb_tmp);
        pack_reconfig_data_format(out_cbs[vec]);
        cb_reserve_back(out_cbs[vec], 4);
        copy_init(cb_tmp);
        tile_regs_acquire();
        for (uint32_t t = 0; t < 4; ++t) copy_tile(cb_tmp, t, t);
        silu_tile_init();
        for (uint32_t t = 0; t < 4; ++t) silu_tile(t);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < 4; ++t) pack_tile(t, out_cbs[vec]);
        tile_regs_release();
        cb_push_back(out_cbs[vec], 4);
        cb_pop_front(cb_tmp, 4);
    }
    cb_wait_front(cb_q, 4);
    cb_wait_front(cb_k, 4);
    cb_wait_front(cb_v, 4);

    auto l2_norm_4tiles = [&](uint32_t cb_vec, bool apply_q_scale) {
        reconfig_data_format_srca(cb_vec);
        pack_reconfig_data_format(cb_red1);
        cb_reserve_back(cb_red1, 1);
        tile_regs_acquire();
        copy_init(cb_vec);
        copy_tile(cb_vec, 0, 0);
        copy_tile(cb_vec, 1, 1);
        copy_tile(cb_vec, 2, 2);
        copy_tile(cb_vec, 3, 3);
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 0);
        mul_binary_tile(1, 1, 1);
        mul_binary_tile(2, 2, 2);
        mul_binary_tile(3, 3, 3);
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
        if (apply_q_scale) {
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

        reconfig_data_format(cb_vec, cb_stmp);
        pack_reconfig_data_format(cb_tmp);
        cb_reserve_back(cb_tmp, 4);
        mul_bcast_cols_init(cb_vec, cb_stmp);
        tile_regs_acquire();
        for (uint32_t t = 0; t < 4; ++t) mul_tiles_bcast_cols(cb_vec, cb_stmp, t, 0, t);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < 4; ++t) pack_tile(t, cb_tmp);
        tile_regs_release();
        cb_push_back(cb_tmp, 4);
        cb_pop_front(cb_stmp, 1);
        cb_pop_front(cb_vec, 4);
        cb_wait_front(cb_tmp, 4);

        reconfig_data_format_srca(cb_tmp);
        pack_reconfig_data_format(cb_vec);
        cb_reserve_back(cb_vec, 4);
        copy_init(cb_tmp);
        tile_regs_acquire();
        for (uint32_t t = 0; t < 4; ++t) copy_tile(cb_tmp, t, t);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < 4; ++t) pack_tile(t, cb_vec);
        tile_regs_release();
        cb_push_back(cb_vec, 4);
        cb_pop_front(cb_tmp, 4);
        cb_wait_front(cb_vec, 4);
    };

    l2_norm_4tiles(cb_q, true);
    l2_norm_4tiles(cb_k, false);

    reconfig_data_format_srca(cb_q);
    pack_reconfig_data_format(cb_red1);
    cb_reserve_back(cb_red1, 1);
    tile_regs_acquire();
    copy_init(cb_q);
    copy_tile(cb_q, 0, 0); copy_tile(cb_k, 0, 1);
    copy_tile(cb_q, 1, 2); copy_tile(cb_k, 1, 3);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    mul_binary_tile(2, 3, 2);
    add_binary_tile_init();
    add_binary_tile(0, 2, 0);
    copy_init(cb_q);
    copy_tile(cb_q, 2, 1); copy_tile(cb_k, 2, 2);
    mul_binary_tile_init();
    mul_binary_tile(1, 2, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    copy_init(cb_q);
    copy_tile(cb_q, 3, 1); copy_tile(cb_k, 3, 2);
    mul_binary_tile_init();
    mul_binary_tile(1, 2, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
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

    reconfig_data_format_srca(cb_k);
    pack_reconfig_data_format(cb_k_col);
    cb_reserve_back(cb_k_col, 4);
    transpose_init(cb_k);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 4; ++t) transpose_tile(cb_k, t, t);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < 4; ++t) pack_tile(t, cb_k_col);
    tile_regs_release();
    cb_push_back(cb_k_col, 4);
    cb_wait_front(cb_k_col, 4);

    cb_wait_front(cb_S_in, 16);
    reconfig_data_format(cb_q, cb_S_in);
    pack_reconfig_data_format(cb_tmp);
    matmul_init(cb_q, cb_S_in);

    cb_reserve_back(cb_tmp, 4);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4; ++c)
        for (uint32_t r = 0; r < 4; ++r)
            matmul_tiles(cb_q, cb_S_in, r, r * 4 + c, c);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t c = 0; c < 4; ++c) pack_tile(c, cb_tmp);
    tile_regs_release();
    cb_push_back(cb_tmp, 4);

    cb_reserve_back(cb_tmp2, 4);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4; ++c)
        for (uint32_t r = 0; r < 4; ++r)
            matmul_tiles(cb_k, cb_S_in, r, r * 4 + c, c);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t c = 0; c < 4; ++c) pack_tile(c, cb_tmp2);
    tile_regs_release();
    cb_push_back(cb_tmp2, 4);

    cb_wait_front(cb_tmp, 4);
    cb_wait_front(cb_tmp2, 4);

    cb_reserve_back(cb_delta, 4);
    reconfig_data_format(cb_tmp2, cb_d);
    pack_reconfig_data_format(cb_delta);
    // Compute d * (k @ S) -> cb_delta (4 tiles FPU scalar bcast), then v - d*(k@S) -> cb_tmp2, then * beta -> cb_delta
    mul_bcast_scalar_init(cb_tmp2, cb_d);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4; ++c) mul_tiles_bcast_scalar(cb_tmp2, cb_d, c, 0, c);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t c = 0; c < 4; ++c) pack_tile(c, cb_delta);
    tile_regs_release();
    cb_push_back(cb_delta, 4);
    cb_pop_front(cb_tmp2, 4);
    cb_wait_front(cb_delta, 4);

    reconfig_data_format(cb_v, cb_delta);
    pack_reconfig_data_format(cb_tmp2);
    sub_init(cb_v, cb_delta);
    cb_reserve_back(cb_tmp2, 4);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4; ++c) sub_tiles(cb_v, cb_delta, c, c, c);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t c = 0; c < 4; ++c) pack_tile(c, cb_tmp2);
    tile_regs_release();
    cb_push_back(cb_tmp2, 4);
    cb_pop_front(cb_delta, 4);
    cb_wait_front(cb_tmp2, 4);

    reconfig_data_format(cb_tmp2, cb_beta);
    pack_reconfig_data_format(cb_delta);
    mul_bcast_scalar_init(cb_tmp2, cb_beta);
    cb_reserve_back(cb_delta, 4);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4; ++c) mul_tiles_bcast_scalar(cb_tmp2, cb_beta, c, 0, c);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t c = 0; c < 4; ++c) pack_tile(c, cb_delta);
    tile_regs_release();
    cb_push_back(cb_delta, 4);
    cb_pop_front(cb_tmp2, 4);
    cb_wait_front(cb_delta, 4);

    reconfig_data_format(cb_delta, cb_stmp);
    pack_reconfig_data_format(cb_tmp2);
    cb_reserve_back(cb_tmp2, 4);
    mul_bcast_cols_init(cb_delta, cb_stmp);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4; ++c) mul_tiles_bcast_cols(cb_delta, cb_stmp, c, 0, c);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t c = 0; c < 4; ++c) pack_tile(c, cb_tmp2);
    tile_regs_release();
    cb_push_back(cb_tmp2, 4);
    cb_pop_front(cb_stmp, 1);
    cb_wait_front(cb_tmp2, 4);

    // out_f32 = d * (q @ S) + (q.k) * delta using FPU scalar bcast + l1_acc!
    reconfig_data_format(cb_tmp, cb_d);
    pack_reconfig_data_format(cb_out_f32);
    mul_bcast_scalar_init(cb_tmp, cb_d);
    cb_reserve_back(cb_out_f32, 4);
    PACK((llk_pack_reconfig_l1_acc(0)));
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4; ++c) mul_tiles_bcast_scalar(cb_tmp, cb_d, c, 0, c);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t c = 0; c < 4; ++c) pack_tile<true>(c, cb_out_f32, c);
    tile_regs_release();
    reconfig_data_format_srca(cb_tmp2);
    copy_init(cb_tmp2);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4; ++c) copy_tile(cb_tmp2, c, c);
    tile_regs_commit();
    tile_regs_wait();
    PACK((llk_pack_reconfig_l1_acc(1)));
    for (uint32_t c = 0; c < 4; ++c) pack_tile<true>(c, cb_out_f32, c);
    tile_regs_release();
    PACK((llk_pack_reconfig_l1_acc(0)));
    cb_push_back(cb_out_f32, 4);
    cb_pop_front(cb_tmp, 4);
    cb_pop_front(cb_tmp2, 4);
    cb_wait_front(cb_out_f32, 4);

    // S_out[r, 0..3] = d * S_in[r, 0..3] + k_col[r] @ delta[0..3] using 100% FPU scalar bcast + l1_acc!
    for (uint32_t r = 0; r < 4; ++r) {
        cb_reserve_back(cb_S_out, 4);
        reconfig_data_format(cb_S_in, cb_d);
        pack_reconfig_data_format(cb_S_out);
        mul_bcast_scalar_init(cb_S_in, cb_d);
        PACK((llk_pack_reconfig_l1_acc(0)));
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; ++c) mul_tiles_bcast_scalar(cb_S_in, cb_d, r * 4 + c, 0, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 4; ++c) pack_tile<true>(c, cb_S_out, c);
        tile_regs_release();

        reconfig_data_format(cb_k_col, cb_delta);
        matmul_init(cb_k_col, cb_delta);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; ++c) matmul_tiles(cb_k_col, cb_delta, r, c, c);
        tile_regs_commit();
        tile_regs_wait();
        PACK((llk_pack_reconfig_l1_acc(1)));
        for (uint32_t c = 0; c < 4; ++c) pack_tile<true>(c, cb_S_out, c);
        tile_regs_release();
        PACK((llk_pack_reconfig_l1_acc(0)));
        cb_push_back(cb_S_out, 4);
    }

    reconfig_data_format_srca(cb_out_f32);
    pack_reconfig_data_format(cb_red1);
    cb_reserve_back(cb_red1, 1);
    tile_regs_acquire();
    copy_init(cb_out_f32);
    copy_tile(cb_out_f32, 0, 0);
    copy_tile(cb_out_f32, 1, 1);
    copy_tile(cb_out_f32, 2, 2);
    copy_tile(cb_out_f32, 3, 3);
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 0);
    mul_binary_tile(1, 1, 1);
    mul_binary_tile(2, 2, 2);
    mul_binary_tile(3, 3, 3);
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

    reconfig_data_format(cb_out_f32, cb_stmp);
    pack_reconfig_data_format(cb_tmp);
    cb_reserve_back(cb_tmp, 4);
    mul_bcast_cols_init(cb_out_f32, cb_stmp);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4; ++c) mul_tiles_bcast_cols(cb_out_f32, cb_stmp, c, 0, c);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t c = 0; c < 4; ++c) pack_tile(c, cb_tmp);
    tile_regs_release();
    cb_push_back(cb_tmp, 4);
    cb_pop_front(cb_stmp, 1);
    cb_wait_front(cb_tmp, 4);

    cb_wait_front(cb_norm_w, 4);
    cb_wait_front(cb_z, 4);
    // out_bf16 = (cb_tmp * cb_norm_w) * silu(cb_z) in 3 batched 4-tile passes!
    reconfig_data_format(cb_tmp, cb_norm_w);
    pack_reconfig_data_format(cb_tmp2);
    mul_init(cb_tmp, cb_norm_w);
    cb_reserve_back(cb_tmp2, 4);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4; ++c) mul_tiles(cb_tmp, cb_norm_w, c, c, c);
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
    cb_wait_front(cb_tmp, 4);

    reconfig_data_format(cb_tmp2, cb_tmp);
    pack_reconfig_data_format(cb_out_bf16);
    mul_init(cb_tmp2, cb_tmp);
    cb_reserve_back(cb_out_bf16, 4);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4; ++c) mul_tiles(cb_tmp2, cb_tmp, c, c, c);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t c = 0; c < 4; ++c) pack_tile(c, cb_out_bf16);
    tile_regs_release();
    cb_push_back(cb_out_bf16, 4);
    cb_pop_front(cb_tmp2, 4);

    cb_pop_front(cb_tmp, 4);
    cb_pop_front(cb_norm_w, 4);
    cb_pop_front(cb_z, 4);
    cb_pop_front(cb_out_f32, 4);
    cb_pop_front(cb_delta, 4);
    cb_pop_front(cb_k_col, 4);
    cb_pop_front(cb_S_in, 16);
    cb_pop_front(cb_d, 1);
    cb_pop_front(cb_beta, 1);
    cb_pop_front(cb_q, 4);
    cb_pop_front(cb_k, 4);
    cb_pop_front(cb_v, 4);
    cb_pop_front(cb_sc1, 1);
    cb_pop_front(cb_sc128, 1);
    cb_pop_front(cb_eps, 1);
}
"""

_PUP_GDN_TP4_WRITER_CPP = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto S_args   = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<S_args.next_compile_time_args_offset()>();

    const uint32_t h        = get_arg_val<uint32_t>(0);
    const uint32_t S_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);

    constexpr uint32_t cb_S_out    = tt::CBIndex::c_20;
    constexpr uint32_t cb_out_bf16 = tt::CBIndex::c_21;
    constexpr uint32_t f32_tile_bytes  = 4096;
    constexpr uint32_t bf16_tile_bytes = 2048;

    const auto S_acc   = TensorAccessor(S_args,   S_addr,   f32_tile_bytes);
    const auto out_acc = TensorAccessor(out_args, out_addr, bf16_tile_bytes);

    for (uint32_t r = 0; r < 4; ++r) {
        cb_wait_front(cb_S_out, 4);
        uint32_t l1_addr = get_read_ptr(cb_S_out);
        for (uint32_t c = 0; c < 4; ++c) {
            noc_async_write_tile(h * 16 + r * 4 + c, S_acc, l1_addr + c * f32_tile_bytes);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_S_out, 4);
    }

    cb_wait_front(cb_out_bf16, 4);
    uint32_t out_l1 = get_read_ptr(cb_out_bf16);
    for (uint32_t c = 0; c < 4; ++c) {
        noc_async_write_tile(4 * h + c, out_acc, out_l1 + c * bf16_tile_bytes);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out_bf16, 4);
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

_FLUX3_KERNEL_SOURCES = {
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
        self._rt_rows: dict[int, list] = {}
        self._meta_cache: dict[tuple, tuple] = {}

    def close(self) -> None:
        self._meta_cache.clear()
        for t in (self.sc_dev, self.eps_dev, self.gdn_consts_dev):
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
        key = ("f3_acmln_v3", st, w_t, r_img_end, r_ref_end, out_bit, p_bit, FLUX3_FUSED_BATCH)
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
            cached = (rt, r_ct, c_ct, w_ct, cbs, _stable_prog_hash(key))
            self._meta_cache[key] = cached
        rt, r_ct, c_ct, w_ct, cbs, prog_hash = cached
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
                runtime_args=rt,
                common_runtime_args=[xa[d], pa[d], ga[d], wa[d], ba[d], sca[d], epsa[d], seg_off, x_off],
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
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            coord = ttnn.MeshCoordinate(0, d)
            mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
        ttnn.generic_op(
            [x_3d, p_3d, g_tbl, w_tbl, b_tbl, self.sc_dev, self.eps_dev, out_x, out_xc],
            mpd,
        )
        return out_x, out_xc

    def pup_gdn_step_tp4(self, all_p, conv_hist, conv_w, gdn_params, state_s, out_buf) -> None:
        """Launch 8-core/card fused FP32 Qwen3.5 GDN decode kernel across all 4 cards (updates S & conv_hist in place)."""
        in_bt = int(all_p.memory_config().buffer_type == ttnn.BufferType.L1)
        out_bt = int(out_buf.memory_config().buffer_type == ttnn.BufferType.L1)
        key = ("f3_pup_gdn_tp4_v3_dma_bcast", PUP_GDN_HEADS_PER_CARD, in_bt, out_bt)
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
                (0, 4, ttnn.float32, FP32_TILE_BYTES),
                (1, 4, ttnn.float32, FP32_TILE_BYTES),
                (2, 4, ttnn.float32, FP32_TILE_BYTES),
                (3, 4, ttnn.float32, FP32_TILE_BYTES),
                (4, 4, ttnn.float32, FP32_TILE_BYTES),
                (5, 16, ttnn.float32, FP32_TILE_BYTES),
                (6, 1, ttnn.float32, FP32_TILE_BYTES),
                (7, 1, ttnn.float32, FP32_TILE_BYTES),
                (8, 1, ttnn.float32, FP32_TILE_BYTES),
                (9, 4, ttnn.float32, FP32_TILE_BYTES),
                (10, 4, ttnn.float32, FP32_TILE_BYTES),
                (11, 4, ttnn.float32, FP32_TILE_BYTES),
                (12, 1, ttnn.float32, FP32_TILE_BYTES),
                (13, 1, ttnn.float32, FP32_TILE_BYTES),
                (14, 4, ttnn.float32, FP32_TILE_BYTES),
                (15, 4, ttnn.float32, FP32_TILE_BYTES),
                (16, 4, ttnn.float32, FP32_TILE_BYTES),
                (17, 4, ttnn.float32, FP32_TILE_BYTES),
                (18, 4, ttnn.float32, FP32_TILE_BYTES),
                (19, 2, ttnn.float32, FP32_TILE_BYTES),
                (20, 8, ttnn.float32, FP32_TILE_BYTES),
                (21, 4, ttnn.bfloat16, BF16_TILE_BYTES),
                (22, 13, ttnn.float32, FP32_TILE_BYTES),
                (23, 1, ttnn.float32, FP32_TILE_BYTES),
            ]
            cbs = [self._cb(idx, dt, psz, npg, core_ranges=self.gdn_cores) for idx, npg, dt, psz in cb_specs]
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_gdn_compute.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.gdn_cores,
                compile_time_args=[],
                runtime_args=[],
                common_runtime_args=[],
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                    dst_full_sync_en=False,
                ),
            )
            cached = (r_ct, w_ct, cbs, comp, _stable_prog_hash(key))
            self._meta_cache[key] = cached
        r_ct, w_ct, cbs, comp, prog_hash = cached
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
                core_ranges=self.gdn_cores,
                compile_time_args=r_ct,
                runtime_args=self.gdn_rt,
                common_runtime_args=[aa[d], ha[d], ca[d], pa[d], sa[d], kca[d]],
                config=ttnn.ReaderConfigDescriptor(),
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=self.paths["f3_pup_gdn_tp4_writer.cpp"],
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=self.gdn_cores,
                compile_time_args=w_ct,
                runtime_args=self.gdn_rt,
                common_runtime_args=[sa[d], oa[d]],
                config=ttnn.WriterConfigDescriptor(),
            )
            prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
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


def postprocess_bf16_rm_to_u8(x_bf16: torch.Tensor, height: int, width: int) -> np.ndarray:
    """Exact float32 round-half-even mirror of Flux3ImageProcessor.postprocess on BF16 ROW_MAJOR D2H."""
    n_px = height * width
    n_el = n_px * RGB_CHANNELS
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
    _patch_vae_rm_conv_out_and_upsample(vae)
    v_eps = ttnn.add(vae.bn_running_var.data, vae.bn_eps)
    vae._bn_std_cached = ttnn.sqrt(v_eps)
    _safe_dealloc(v_eps)
    return vae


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

    zs = zn = z_rm = zp = z_sh = x = out = out_f = None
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
        z4_h = ttnn.to_torch(ttnn.get_device_tensors(z4)[0])
        _safe_dealloc(zp)
        zp = None

        pad_w_lat = (VAE_WPAR_FACTOR - (lat_w % VAE_WPAR_FACTOR)) % VAE_WPAR_FACTOR
        if pad_w_lat > 0:
            edge = z4_h[:, :, -1:, :].expand(1, lat_h, pad_w_lat, LATENT_MEAN_CH)
            z4_h = torch.cat((z4_h, edge), dim=VAE_WPAR_SHARD_DIM)
        z_sh = ttnn.from_torch(
            z4_h.contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=VAE_WPAR_SHARD_DIM),
        )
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
        out_f = ttnn.reshape(out, (1, 1, hl, wl * RGB_CHANNELS))
        shards = ttnn.get_device_tensors(out_f)
        hs = list(pool.map(ttnn.to_torch, shards)) if pool is not None else [ttnn.to_torch(s) for s in shards]
        _safe_dealloc(out_f)
        out_f = None
        _safe_dealloc(out)
        out = None
        ttnn.synchronize_device(mesh)
        full = torch.cat([t.reshape(hl, wl, RGB_CHANNELS) for t in hs], dim=1)
        if pad_w_lat > 0:
            full = full[:, :width, :].contiguous()
        return postprocess_bf16_rm_to_u8(full, height=height, width=width)
    finally:
        for t_ in (zs, zn, z_rm, zp, z_sh, x, out_f, out):
            _safe_dealloc(t_)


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
                if cfg is not None and int(getattr(cfg, "H_out_block", 0)) <= 1 and int(getattr(cfg, "W_out_block", 0)) <= 1:
                    inner.conv_config = ttnn.Conv3dConfig(
                        weights_dtype=ttnn.bfloat16,
                        T_out_block=1,
                        H_out_block=fb_hb,
                        W_out_block=fb_wb,
                        C_out_block=fb_co,
                        C_in_block=min(fb_ci, int(getattr(cfg, "C_in_block", fb_ci))),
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
