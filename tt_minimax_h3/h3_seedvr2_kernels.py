#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""h3_seedvr2_kernels.py -- Custom Blackhole P150 (11x10) C++ ttnn.generic_op kernels for SeedVR2-7B.

Zero ttnn wheel rebuild -- JIT-compiled RISC-V Tensix C++ kernels via MeshProgramDescriptor / ProgramDescriptor:
  1. VAE Fused ROW_MAJOR GroupNorm + exact SiLU + Direct Causal Carry Buffer (SeedVRVAEBlackholeKernels):
     - seedvr_rm_gn_stats: Single DRAM read of [1, T, H, W, C] ROW_MAJOR BF16, L1 tilize_block + FP32 L1-acc
       sum(x) & sum(x^2) -> [ncores, T, 2, C] FP32 partial stats -> exact FP64 group (scale_c, shift_c).
     - seedvr_rm_gn_apply_silu_carry: Single DRAM read of x + L1 tilize_block + DST-fused (x*scale + shift -> silu)
       + L1 untilize_block writing directly into pre-allocated [1, T+carry_pad, H, W, C] ROW_MAJOR conv3d input
       buffer (copying old carry -> rows 0..2*HW and writing tail 2 frames -> carry in-place on-the-fly!).
     - Eliminates slice + tilize + group_norm + silu + untilize + concat([carry, h]) + copy(h[-2:], carry)
       (7 DRAM passes -> 2 passes, zero 2K/1K tile intermediates, safe on 2K 128ch/256ch & 1K 256ch/512ch).
  2. DiT L1-Pinned Full-FP32 Fused Bias + AddCMul + RMSNorm + AdaLN (SeedVRDiTBlackholeKernels):
     - seedvr_dit_bias_acmrms_ada: Fuses y = x + gate * (raw + bias); h = rmsnorm_fp32(y) * scale + shift
       with all 96 width tiles (dim=3072) of bias/gate/scale/shift/xnew 100% L1-pinned + single-tile L1-acc
       variance + DEST_TO_SRCA register fusion across 4x P150 TP=4 MeshDevice.
     - seedvr_dit_rms_ada (block 0 entry) and seedvr_dit_bias_addcmul (block 35 exit).
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import threading
from typing import Any
import uuid

import numpy as np

# ---- Named Hardware & Kernel Constants (Rule 2a) -------------------------------------------------
TILE_SIZE = 32
BF16_BYTES = 2
FP32_BYTES = 4
BF16_TILE_BYTES = TILE_SIZE * TILE_SIZE * BF16_BYTES  # 2048 B
FP32_TILE_BYTES = TILE_SIZE * TILE_SIZE * FP32_BYTES  # 4096 B
DOUBLE_BUF = 2
CAUSAL_CARRY_FRAMES = 2
STATS_NDIM = 4
STATS_PAIR = 2
VAE_SUPPORTED_CS = (128, 256, 512)
DIT_DIM = 3072
DIT_BATCH_T = 4
DIT_IO_PAGES = 8  # Double-buffered 4-tile IO
PROG_HASH_BYTES = 8
KERNEL_CACHE_SUBDIR = "h3_seedvr2_bh_kernels_v1"
KERNEL_DIR_MODE = 0o700
TMP_NONCE_HEX_CHARS = 8

# CB indices for VAE stats kernel
VAE_S_CB_RM_IN = 0
VAE_S_CB_XT = 1
VAE_S_CB_S1 = 2
VAE_S_CB_S2 = 3
VAE_S_CB_OUT_RM = 4

# CB indices for VAE apply+silu+carry kernel
VAE_A_CB_RM_IN = 0
VAE_A_CB_XT = 1
VAE_A_CB_SC = 2
VAE_A_CB_SH = 3
VAE_A_CB_RM_OUT = 5
VAE_A_CB_CARRY = 6

# CB indices for DiT fused bias+acmrms+ada kernel
DIT_CB_BIAS = 0
DIT_CB_GATE = 1
DIT_CB_SCALE = 2
DIT_CB_SHIFT = 3
DIT_CB_X = 4
DIT_CB_P = 5
DIT_CB_SC = 6
DIT_CB_EPS = 7
DIT_CB_RSTD = 8
DIT_CB_ACC = 9
DIT_CB_ACC2 = 10
DIT_CB_XNEW = 11
DIT_CB_OUT_X = 12
DIT_CB_OUT_H = 13


class SeedVR2KernelError(Exception):
    """Domain error for SeedVR2 Blackhole C++ kernel geometry or execution."""


def _stable_prog_hash(key: tuple[Any, ...]) -> int:
    h = hashlib.blake2b(repr(key).encode("utf-8"), digest_size=PROG_HASH_BYTES).digest()
    return int.from_bytes(h, "little", signed=False)


def _default_kernel_dir() -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    return base / KERNEL_CACHE_SUBDIR


def _dealloc_on_error(ttnn_mod: Any, *tensors: Any) -> None:
    for t in tensors:
        if t is None:
            continue
        try:
            if not hasattr(t, "is_allocated") or t.is_allocated():
                ttnn_mod.deallocate(t)
        except Exception:
            pass


def _mesh_dev_addrs(ttnn_mod: Any, t: Any, n_devs: int) -> list[int]:
    if hasattr(ttnn_mod, "get_device_tensors"):
        return [int(d.buffer_address()) for d in ttnn_mod.get_device_tensors(t)]
    return [int(t.buffer_address())] * max(1, int(n_devs))


def _single_dev_addr(ttnn_mod: Any, t: Any) -> int:
    if hasattr(ttnn_mod, "get_device_tensors"):
        return int(ttnn_mod.get_device_tensors(t)[0].buffer_address())
    return int(t.buffer_address())


def _to_torch_single(ttnn_mod: Any, t: Any) -> Any:
    if hasattr(ttnn_mod, "get_device_tensors"):
        return ttnn_mod.to_torch(ttnn_mod.get_device_tensors(t)[0])
    return ttnn_mod.to_torch(t)


def partition_work_units(total_units: int, n_cores: int) -> list[tuple[int, int]]:
    """Evenly partition total_units across n_cores returning [(start, count), ...] covering [0, total_units)."""
    if total_units < 0 or n_cores < 1:
        raise SeedVR2KernelError(f"invalid work partition: total={total_units}, n_cores={n_cores}")
    q, rem = divmod(total_units, n_cores)
    out: list[tuple[int, int]] = []
    cur = 0
    for idx in range(n_cores):
        cnt = q + (1 if idx < rem else 0)
        out.append((cur, cnt))
        cur += cnt
    return out


# ==================================================================================================
# C++ KERNEL SOURCES: 1. VAE Fused ROW_MAJOR GroupNorm Stats + Apply/SiLU/Carry
# ==================================================================================================

_VAE_GN_STATS_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_rm_in = get_compile_time_arg_val(0);
    constexpr uint32_t C_t = get_compile_time_arg_val(1);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(2);
    constexpr auto x_args = TensorAccessorArgs<3>();

    const uint32_t tr_start = get_arg_val<uint32_t>(0);
    const uint32_t tr_count = get_arg_val<uint32_t>(1);
    if (tr_count == 0) return;

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t T = get_common_arg_val<uint32_t>(1);
    const uint32_t HW = get_common_arg_val<uint32_t>(2);
    const auto x_acc = TensorAccessor(x_args, x_addr, row_bytes);

    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t f_base = t * HW;
        for (uint32_t k = 0; k < tr_count; ++k) {
            const uint32_t r0 = f_base + (tr_start + k) * 32u;
            cb_reserve_back(cb_rm_in, C_t);
            uint32_t l1 = get_write_ptr(cb_rm_in);
            for (uint32_t r = 0; r < 32u; ++r) {
                noc_async_read_page(r0 + r, x_acc, l1);
                l1 += row_bytes;
            }
            noc_async_read_barrier();
            cb_push_back(cb_rm_in, C_t);
        }
    }
}
"""

_VAE_GN_STATS_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tilize.h"
#include "api/compute/untilize.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"

void kernel_main() {
    constexpr uint32_t cb_rm_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_xt = get_compile_time_arg_val(1);
    constexpr uint32_t cb_s1 = get_compile_time_arg_val(2);
    constexpr uint32_t cb_s2 = get_compile_time_arg_val(3);
    constexpr uint32_t cb_out_rm = get_compile_time_arg_val(4);
    constexpr uint32_t C_t = get_compile_time_arg_val(5);
    constexpr uint32_t DST = 4u;

    const uint32_t tr_count = get_arg_val<uint32_t>(1);
    if (tr_count == 0) return;
    const uint32_t T = get_common_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_rm_in, cb_rm_in, cb_xt);

    for (uint32_t t = 0; t < T; ++t) {
        cb_reserve_back(cb_s1, C_t);
        cb_reserve_back(cb_s2, C_t);
        for (uint32_t k = 0; k < tr_count; ++k) {
            cb_wait_front(cb_rm_in, C_t);
            cb_reserve_back(cb_xt, C_t);
            reconfig_data_format_srca(cb_rm_in);
            pack_reconfig_data_format(cb_xt);
            tilize_init(cb_rm_in, C_t, cb_xt);
            tilize_block(cb_rm_in, C_t, cb_xt);
            tilize_uninit(cb_rm_in, cb_xt);
            cb_pop_front(cb_rm_in, C_t);
            cb_push_back(cb_xt, C_t);

            cb_wait_front(cb_xt, C_t);
            // Accumulate s1 = sum(x) in FP32 L1 CB
            reconfig_data_format_srca(cb_xt);
            pack_reconfig_data_format(cb_s1);
            copy_init(cb_xt);
            PACK((llk_pack_reconfig_l1_acc(k > 0 ? 1 : 0)));
            for (uint32_t c = 0; c < C_t; c += DST) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < DST; ++i) copy_tile(cb_xt, c + i, i);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < DST; ++i) pack_tile<true>(i, cb_s1, c + i);
                tile_regs_release();
            }

            // Accumulate s2 = sum(x * x) in FP32 L1 CB
            reconfig_data_format(cb_xt, cb_xt);
            pack_reconfig_data_format(cb_s2);
            mul_init(cb_xt, cb_xt);
            PACK((llk_pack_reconfig_l1_acc(k > 0 ? 1 : 0)));
            for (uint32_t c = 0; c < C_t; c += DST) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < DST; ++i) mul_tiles(cb_xt, cb_xt, c + i, c + i, i);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < DST; ++i) pack_tile<true>(i, cb_s2, c + i);
                tile_regs_release();
            }
            PACK((llk_pack_reconfig_l1_acc(0)));
            cb_pop_front(cb_xt, C_t);
        }
        cb_push_back(cb_s1, C_t);
        cb_push_back(cb_s2, C_t);

        // Untilize s1 then s2 into cb_out_rm (FP32 32xC) for exact writer 32-row reduction
        cb_wait_front(cb_s1, C_t);
        cb_reserve_back(cb_out_rm, C_t);
        reconfig_data_format_srca(cb_s1);
        pack_reconfig_data_format(cb_out_rm);
        untilize_init(cb_s1);
        untilize_block(cb_s1, C_t, cb_out_rm);
        untilize_uninit(cb_s1);
        cb_pop_front(cb_s1, C_t);
        cb_push_back(cb_out_rm, C_t);

        cb_wait_front(cb_s2, C_t);
        cb_reserve_back(cb_out_rm, C_t);
        reconfig_data_format_srca(cb_s2);
        pack_reconfig_data_format(cb_out_rm);
        untilize_init(cb_s2);
        untilize_block(cb_s2, C_t, cb_out_rm);
        untilize_uninit(cb_s2);
        cb_pop_front(cb_s2, C_t);
        cb_push_back(cb_out_rm, C_t);
    }
}
"""

_VAE_GN_STATS_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out_rm = get_compile_time_arg_val(0);
    constexpr uint32_t C_t = get_compile_time_arg_val(1);
    constexpr uint32_t C = C_t * 32u;
    constexpr uint32_t out_row_bytes = C * 4u;
    constexpr auto out_args = TensorAccessorArgs<2>();

    const uint32_t core_id = get_arg_val<uint32_t>(0);
    const uint32_t tr_count = get_arg_val<uint32_t>(1);
    if (tr_count == 0) return;

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t T = get_common_arg_val<uint32_t>(1);
    const auto out_acc = TensorAccessor(out_args, out_addr, out_row_bytes);

    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t which = 0; which < 2u; ++which) {
            cb_wait_front(cb_out_rm, C_t);
            volatile float* ptr = reinterpret_cast<volatile float*>(get_read_ptr(cb_out_rm));
            // Sum all 32 rows into row 0 in-place (exact IEEE-754 FP32; runs only 2*T times per core!)
            for (uint32_t c = 0; c < C; ++c) {
                float acc = ptr[c];
                for (uint32_t r = 1; r < 32u; ++r) {
                    acc += ptr[r * C + c];
                }
                ptr[c] = acc;
            }
            const uint32_t page_id = (core_id * T + t) * 2u + which;
            noc_async_write_page(page_id, out_acc, get_read_ptr(cb_out_rm));
            noc_async_write_barrier();
            cb_pop_front(cb_out_rm, C_t);
        }
    }
}
"""

_VAE_GN_APPLY_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_rm_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(1);
    constexpr uint32_t cb_sh = get_compile_time_arg_val(2);
    constexpr uint32_t cb_carry = get_compile_time_arg_val(3);
    constexpr uint32_t C_t = get_compile_time_arg_val(4);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t HAS_CARRY = get_compile_time_arg_val(6);
    constexpr auto x_args = TensorAccessorArgs<7>();
    constexpr auto sc_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto sh_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();
    constexpr auto ca_args = TensorAccessorArgs<sh_args.next_compile_time_args_offset()>();

    const uint32_t tr_start = get_arg_val<uint32_t>(0);
    const uint32_t tr_count = get_arg_val<uint32_t>(1);
    if (tr_count == 0) return;

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t sc_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t sh_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t ca_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t T = get_common_arg_val<uint32_t>(4);
    const uint32_t HW = get_common_arg_val<uint32_t>(5);
    const uint32_t tb = get_tile_size(cb_sc);

    const auto x_acc = TensorAccessor(x_args, x_addr, row_bytes);
    const auto sc_acc = TensorAccessor(sc_args, sc_addr, tb);
    const auto sh_acc = TensorAccessor(sh_args, sh_addr, tb);

    // Phase 0: stream disjoint slice of carry[0..1] into cb_carry so writer copies it into out[0..1] BEFORE overwrite
    if constexpr (HAS_CARRY == 1) {
        const auto ca_acc = TensorAccessor(ca_args, ca_addr, row_bytes);
        for (uint32_t cf = 0; cf < 2u; ++cf) {
            const uint32_t c_base = cf * HW;
            for (uint32_t k = 0; k < tr_count; ++k) {
                const uint32_t r0 = c_base + (tr_start + k) * 32u;
                cb_reserve_back(cb_carry, C_t);
                uint32_t l1 = get_write_ptr(cb_carry);
                for (uint32_t r = 0; r < 32u; ++r) {
                    noc_async_read_page(r0 + r, ca_acc, l1);
                    l1 += row_bytes;
                }
                noc_async_read_barrier();
                cb_push_back(cb_carry, C_t);
            }
        }
    }

    // Phase 1: stream per-frame scale/shift tiles + ROW_MAJOR pixels
    for (uint32_t t = 0; t < T; ++t) {
        cb_reserve_back(cb_sc, C_t);
        cb_reserve_back(cb_sh, C_t);
        uint32_t lsc = get_write_ptr(cb_sc);
        uint32_t lsh = get_write_ptr(cb_sh);
        const uint32_t t_base = t * C_t;
        for (uint32_t c = 0; c < C_t; ++c) {
            noc_async_read_page(t_base + c, sc_acc, lsc);
            noc_async_read_page(t_base + c, sh_acc, lsh);
            lsc += tb;
            lsh += tb;
        }
        noc_async_read_barrier();
        cb_push_back(cb_sc, C_t);
        cb_push_back(cb_sh, C_t);

        const uint32_t f_base = t * HW;
        for (uint32_t k = 0; k < tr_count; ++k) {
            const uint32_t r0 = f_base + (tr_start + k) * 32u;
            cb_reserve_back(cb_rm_in, C_t);
            uint32_t l1 = get_write_ptr(cb_rm_in);
            for (uint32_t r = 0; r < 32u; ++r) {
                noc_async_read_page(r0 + r, x_acc, l1);
                l1 += row_bytes;
            }
            noc_async_read_barrier();
            cb_push_back(cb_rm_in, C_t);
        }
    }
}
"""

_VAE_GN_APPLY_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tilize.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"

void kernel_main() {
    constexpr uint32_t cb_rm_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_xt = get_compile_time_arg_val(1);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sh = get_compile_time_arg_val(3);
    constexpr uint32_t cb_rm_out = get_compile_time_arg_val(4);
    constexpr uint32_t C_t = get_compile_time_arg_val(5);
    constexpr uint32_t APPLY_SILU = get_compile_time_arg_val(6);
    constexpr uint32_t DST = 4u;

    const uint32_t tr_count = get_arg_val<uint32_t>(1);
    if (tr_count == 0) return;
    const uint32_t T = get_common_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_rm_in, cb_sc, cb_xt);

    for (uint32_t t = 0; t < T; ++t) {
        cb_wait_front(cb_sc, C_t);
        cb_wait_front(cb_sh, C_t);
        for (uint32_t k = 0; k < tr_count; ++k) {
            cb_wait_front(cb_rm_in, C_t);
            cb_reserve_back(cb_xt, C_t);
            reconfig_data_format_srca(cb_rm_in);
            pack_reconfig_data_format(cb_xt);
            tilize_init(cb_rm_in, C_t, cb_xt);
            tilize_block(cb_rm_in, C_t, cb_xt);
            tilize_uninit(cb_rm_in, cb_xt);
            cb_pop_front(cb_rm_in, C_t);
            cb_push_back(cb_xt, C_t);

            cb_wait_front(cb_xt, C_t);
            cb_reserve_back(cb_rm_out, C_t);
            pack_reconfig_data_format(cb_rm_out);
            pack_untilize_dest_init<DST, C_t>(cb_rm_out);
            for (uint32_t c = 0; c < C_t; c += DST) {
                tile_regs_acquire();
                reconfig_data_format(cb_xt, cb_sc);
                mul_init(cb_xt, cb_sc);
                for (uint32_t i = 0; i < DST; ++i) mul_tiles(cb_xt, cb_sc, c + i, c + i, i);
                reconfig_data_format(cb_sh, cb_sh);
                add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sh);
                for (uint32_t i = 0; i < DST; ++i) {
                    add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sh, c + i, i);
                }
                if constexpr (APPLY_SILU == 1) {
                    silu_tile_init();
                    for (uint32_t i = 0; i < DST; ++i) silu_tile(i);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_untilize_dest<DST, C_t>(cb_rm_out, 1, c / DST);
                tile_regs_release();
            }
            pack_untilize_uninit(cb_rm_out);
            cb_pop_front(cb_xt, C_t);
            cb_push_back(cb_rm_out, C_t);
        }
        cb_pop_front(cb_sc, C_t);
        cb_pop_front(cb_sh, C_t);
    }
}
"""

_VAE_GN_APPLY_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_rm_out = get_compile_time_arg_val(0);
    constexpr uint32_t cb_carry = get_compile_time_arg_val(1);
    constexpr uint32_t C_t = get_compile_time_arg_val(2);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t HAS_CARRY = get_compile_time_arg_val(4);
    constexpr uint32_t UPDATE_CARRY = get_compile_time_arg_val(5);
    constexpr auto out_args = TensorAccessorArgs<6>();
    constexpr auto ca_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    const uint32_t tr_start = get_arg_val<uint32_t>(0);
    const uint32_t tr_count = get_arg_val<uint32_t>(1);
    if (tr_count == 0) return;

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t ca_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t T = get_common_arg_val<uint32_t>(2);
    const uint32_t HW = get_common_arg_val<uint32_t>(3);
    const auto out_acc = TensorAccessor(out_args, out_addr, row_bytes);

    // Phase 0: write old carry[0..1] into out[0..1] BEFORE any tail frame overwrites carry_rm!
    if constexpr (HAS_CARRY == 1) {
        for (uint32_t cf = 0; cf < 2u; ++cf) {
            const uint32_t o_base = cf * HW;
            for (uint32_t k = 0; k < tr_count; ++k) {
                const uint32_t r0 = o_base + (tr_start + k) * 32u;
                cb_wait_front(cb_carry, C_t);
                uint32_t l1 = get_read_ptr(cb_carry);
                for (uint32_t r = 0; r < 32u; ++r) {
                    noc_async_write_page(r0 + r, out_acc, l1);
                    l1 += row_bytes;
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_carry, C_t);
            }
        }
        noc_async_write_barrier();
    }

    const uint32_t out_f_off = (HAS_CARRY == 1) ? 2u : 0u;

    // Phase 1: write normalized+silu frames to out[t + out_f_off] and optionally mirror tail 2 frames -> carry_rm!
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t o_base = (t + out_f_off) * HW;
        const bool mirror_carry = (UPDATE_CARRY == 1) && (T >= 2u) && (t + 2u >= T);
        const uint32_t c_base = mirror_carry ? ((t + 2u - T) * HW) : 0u;
        for (uint32_t k = 0; k < tr_count; ++k) {
            const uint32_t off = (tr_start + k) * 32u;
            cb_wait_front(cb_rm_out, C_t);
            const uint32_t l1_base = get_read_ptr(cb_rm_out);
            uint32_t l1 = l1_base;
            for (uint32_t r = 0; r < 32u; ++r) {
                noc_async_write_page(o_base + off + r, out_acc, l1);
                l1 += row_bytes;
            }
            if constexpr (UPDATE_CARRY == 1) {
                if (mirror_carry) {
                    const auto ca_acc = TensorAccessor(ca_args, ca_addr, row_bytes);
                    uint32_t l1c = l1_base;
                    for (uint32_t r = 0; r < 32u; ++r) {
                        noc_async_write_page(c_base + off + r, ca_acc, l1c);
                        l1c += row_bytes;
                    }
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_rm_out, C_t);
        }
    }
    noc_async_write_barrier();
}
"""


# ==================================================================================================
# C++ KERNEL SOURCES: 2. DiT L1-Pinned Full-FP32 Bias + AddCMul + RMSNorm + AdaLN (W_t=96)
# ==================================================================================================

_DIT_BIAS_ACMRMS_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_bias = get_compile_time_arg_val(0);
    constexpr uint32_t cb_gate = get_compile_time_arg_val(1);
    constexpr uint32_t cb_scale = get_compile_time_arg_val(2);
    constexpr uint32_t cb_shift = get_compile_time_arg_val(3);
    constexpr uint32_t cb_x = get_compile_time_arg_val(4);
    constexpr uint32_t cb_p = get_compile_time_arg_val(5);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(6);
    constexpr uint32_t cb_eps = get_compile_time_arg_val(7);
    constexpr uint32_t W_t = get_compile_time_arg_val(8);
    constexpr uint32_t BATCH = get_compile_time_arg_val(9);
    constexpr uint32_t MODE = get_compile_time_arg_val(10);  // 0=bias+acmrms+ada, 1=rms+ada only, 2=bias+addcmul only
    constexpr auto x_args = TensorAccessorArgs<11>();
    constexpr auto p_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto sc_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto eps_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_count = get_arg_val<uint32_t>(1);
    if (r_count == 0) return;

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t p_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t s_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t sc_addr = get_common_arg_val<uint32_t>(6);
    const uint32_t eps_addr = get_common_arg_val<uint32_t>(7);

    const uint32_t tb = get_tile_size(cb_x);
    const auto x_acc = TensorAccessor(x_args, x_addr, tb);
    const auto p_acc = TensorAccessor(p_args, p_addr, tb);
    const auto b_acc = TensorAccessor(b_args, b_addr, tb);
    const auto g_acc = TensorAccessor(g_args, g_addr, tb);
    const auto w_acc = TensorAccessor(w_args, w_addr, tb);
    const auto s_acc = TensorAccessor(s_args, s_addr, tb);

    // Pin 1/D scale & eps tiles ONCE (for modes 0 & 1)
    if constexpr (MODE != 2) {
        const uint32_t tb_fp32 = get_tile_size(cb_sc);
        const auto sc_acc = TensorAccessor(sc_args, sc_addr, tb_fp32);
        const auto eps_acc = TensorAccessor(eps_args, eps_addr, tb_fp32);
        cb_reserve_back(cb_sc, 1);
        cb_reserve_back(cb_eps, 1);
        noc_async_read_page(0, sc_acc, get_write_ptr(cb_sc));
        noc_async_read_page(0, eps_acc, get_write_ptr(cb_eps));
        noc_async_read_barrier();
        cb_push_back(cb_sc, 1);
        cb_push_back(cb_eps, 1);
    }

    // Pin ALL W_t (96) tiles of active 1D vectors in L1 SRAM ONCE for the entire core!
    if constexpr (MODE != 1) {
        cb_reserve_back(cb_bias, W_t);
        cb_reserve_back(cb_gate, W_t);
        uint32_t lb = get_write_ptr(cb_bias);
        uint32_t lg = get_write_ptr(cb_gate);
        for (uint32_t c = 0; c < W_t; ++c) {
            noc_async_read_page(c, b_acc, lb);
            noc_async_read_page(c, g_acc, lg);
            lb += tb;
            lg += tb;
        }
        noc_async_read_barrier();
        cb_push_back(cb_bias, W_t);
        cb_push_back(cb_gate, W_t);
    }
    if constexpr (MODE != 2) {
        cb_reserve_back(cb_scale, W_t);
        cb_reserve_back(cb_shift, W_t);
        uint32_t lw = get_write_ptr(cb_scale);
        uint32_t ls = get_write_ptr(cb_shift);
        for (uint32_t c = 0; c < W_t; ++c) {
            noc_async_read_page(c, w_acc, lw);
            noc_async_read_page(c, s_acc, ls);
            lw += tb;
            ls += tb;
        }
        noc_async_read_barrier();
        cb_push_back(cb_scale, W_t);
        cb_push_back(cb_shift, W_t);
    }

    // Stream assigned tile-rows double-buffered
    for (uint32_t r = r_start; r < r_start + r_count; ++r) {
        const uint32_t row_base = r * W_t;
        for (uint32_t c = 0; c < W_t; c += BATCH) {
            cb_reserve_back(cb_x, BATCH);
            uint32_t lx = get_write_ptr(cb_x);
            if constexpr (MODE != 1) {
                cb_reserve_back(cb_p, BATCH);
                uint32_t lp = get_write_ptr(cb_p);
                for (uint32_t i = 0; i < BATCH; ++i) {
                    noc_async_read_page(row_base + c + i, x_acc, lx);
                    noc_async_read_page(row_base + c + i, p_acc, lp);
                    lx += tb;
                    lp += tb;
                }
                noc_async_read_barrier();
                cb_push_back(cb_x, BATCH);
                cb_push_back(cb_p, BATCH);
            } else {
                for (uint32_t i = 0; i < BATCH; ++i) {
                    noc_async_read_page(row_base + c + i, x_acc, lx);
                    lx += tb;
                }
                noc_async_read_barrier();
                cb_push_back(cb_x, BATCH);
            }
        }
    }
}
"""

_DIT_BIAS_ACMRMS_COMPUTE_CPP = r"""
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t cb_bias = get_compile_time_arg_val(0);
    constexpr uint32_t cb_gate = get_compile_time_arg_val(1);
    constexpr uint32_t cb_scale = get_compile_time_arg_val(2);
    constexpr uint32_t cb_shift = get_compile_time_arg_val(3);
    constexpr uint32_t cb_x = get_compile_time_arg_val(4);
    constexpr uint32_t cb_p = get_compile_time_arg_val(5);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(6);
    constexpr uint32_t cb_eps = get_compile_time_arg_val(7);
    constexpr uint32_t cb_rstd = get_compile_time_arg_val(8);
    constexpr uint32_t cb_acc = get_compile_time_arg_val(9);
    constexpr uint32_t cb_acc2 = get_compile_time_arg_val(10);
    constexpr uint32_t cb_xnew = get_compile_time_arg_val(11);
    constexpr uint32_t cb_out_x = get_compile_time_arg_val(12);
    constexpr uint32_t cb_out_h = get_compile_time_arg_val(13);
    constexpr uint32_t W_t = get_compile_time_arg_val(14);
    constexpr uint32_t BATCH = get_compile_time_arg_val(15);
    constexpr uint32_t MODE = get_compile_time_arg_val(16);
    constexpr uint32_t DST = 4u;

    const uint32_t r_count = get_arg_val<uint32_t>(1);
    if (r_count == 0) return;

    compute_kernel_hw_startup(cb_x, cb_x, (MODE == 1) ? cb_out_h : cb_out_x);

    if constexpr (MODE != 2) {
        cb_wait_front(cb_sc, 1);
        cb_wait_front(cb_eps, 1);
        cb_wait_front(cb_scale, W_t);
        cb_wait_front(cb_shift, W_t);
    }
    if constexpr (MODE != 1) {
        cb_wait_front(cb_bias, W_t);
        cb_wait_front(cb_gate, W_t);
    }

    for (uint32_t ri = 0; ri < r_count; ++ri) {
        // Phase 1: compute x_new (or load x directly in MODE==1) into L1-pinned cb_xnew + stream cb_out_x
        if constexpr (MODE != 2) {
            cb_reserve_back(cb_xnew, W_t);
        }
        for (uint32_t c = 0; c < W_t; c += BATCH) {
            cb_wait_front(cb_x, BATCH);
            if constexpr (MODE == 1) {
                // MODE 1 (rms+ada only): copy x into L1 cb_xnew
                reconfig_data_format_srca(cb_x);
                pack_reconfig_data_format(cb_xnew);
                copy_init(cb_x);
                for (uint32_t b = 0; b < BATCH; b += DST) {
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < DST; ++i) copy_tile(cb_x, b + i, i);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < DST; ++i) pack_tile(i, cb_xnew);
                    tile_regs_release();
                }
                cb_pop_front(cb_x, BATCH);
            } else {
                // MODE 0 & 2: x_new = x + gate * (p + bias) all in FP32 DST via DEST_TO_SRCA!
                cb_wait_front(cb_p, BATCH);
                cb_reserve_back(cb_out_x, BATCH);
                pack_reconfig_data_format(cb_out_x);
                for (uint32_t b = 0; b < BATCH; b += DST) {
                    tile_regs_acquire();
                    reconfig_data_format(cb_p, cb_bias);
                    add_init(cb_p, cb_bias);
                    for (uint32_t i = 0; i < DST; ++i) add_tiles(cb_p, cb_bias, b + i, c + b + i, i);
                    reconfig_data_format(cb_gate, cb_gate);
                    mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_gate);
                    for (uint32_t i = 0; i < DST; ++i) {
                        mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_gate, c + b + i, i);
                    }
                    reconfig_data_format(cb_x, cb_x);
                    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_x);
                    for (uint32_t i = 0; i < DST; ++i) {
                        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_x, b + i, i);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < DST; ++i) {
                        if constexpr (MODE == 0) pack_tile(i, cb_xnew);
                        pack_tile(i, cb_out_x);
                    }
                    tile_regs_release();
                }
                cb_pop_front(cb_x, BATCH);
                cb_pop_front(cb_p, BATCH);
                cb_push_back(cb_out_x, BATCH);
            }
        }

        if constexpr (MODE != 2) {
            cb_push_back(cb_xnew, W_t);
            cb_wait_front(cb_xnew, W_t);

            // Phase 2: Full-FP32 RMSNorm variance via single-tile L1 packer accumulation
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

            // Phase 3: out_h = (x_new * rstd) * scale + shift all in FP32 DST via DEST_TO_SRCA!
            pack_reconfig_data_format(cb_out_h);
            for (uint32_t c = 0; c < W_t; c += BATCH) {
                cb_reserve_back(cb_out_h, BATCH);
                for (uint32_t b = 0; b < BATCH; b += DST) {
                    tile_regs_acquire();
                    reconfig_data_format(cb_xnew, cb_rstd);
                    mul_bcast_cols_init(cb_xnew, cb_rstd);
                    for (uint32_t i = 0; i < DST; ++i) mul_tiles_bcast_cols(cb_xnew, cb_rstd, c + b + i, 0, i);
                    reconfig_data_format(cb_scale, cb_scale);
                    mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_scale);
                    for (uint32_t i = 0; i < DST; ++i) {
                        mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_scale, c + b + i, i);
                    }
                    reconfig_data_format(cb_shift, cb_shift);
                    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_shift);
                    for (uint32_t i = 0; i < DST; ++i) {
                        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_shift, c + b + i, i);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < DST; ++i) pack_tile(i, cb_out_h);
                    tile_regs_release();
                }
                cb_push_back(cb_out_h, BATCH);
            }
            cb_pop_front(cb_xnew, W_t);
            cb_pop_front(cb_rstd, 1);
        }
    }

    if constexpr (MODE != 2) {
        cb_pop_front(cb_sc, 1);
        cb_pop_front(cb_eps, 1);
        cb_pop_front(cb_scale, W_t);
        cb_pop_front(cb_shift, W_t);
    }
    if constexpr (MODE != 1) {
        cb_pop_front(cb_bias, W_t);
        cb_pop_front(cb_gate, W_t);
    }
}
"""

_DIT_BIAS_ACMRMS_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out_h = get_compile_time_arg_val(1);
    constexpr uint32_t W_t = get_compile_time_arg_val(2);
    constexpr uint32_t BATCH = get_compile_time_arg_val(3);
    constexpr uint32_t MODE = get_compile_time_arg_val(4);
    constexpr auto ox_args = TensorAccessorArgs<5>();
    constexpr auto oh_args = TensorAccessorArgs<ox_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_count = get_arg_val<uint32_t>(1);
    if (r_count == 0) return;

    const uint32_t ox_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t oh_addr = get_common_arg_val<uint32_t>(1);

    for (uint32_t r = r_start; r < r_start + r_count; ++r) {
        const uint32_t row_base = r * W_t;
        if constexpr (MODE != 1) {
            const uint32_t tb_ox = get_tile_size(cb_out_x);
            const auto ox_acc = TensorAccessor(ox_args, ox_addr, tb_ox);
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
        }
        if constexpr (MODE != 2) {
            const uint32_t tb_oh = get_tile_size(cb_out_h);
            const auto oh_acc = TensorAccessor(oh_args, oh_addr, tb_oh);
            for (uint32_t c = 0; c < W_t; c += BATCH) {
                cb_wait_front(cb_out_h, BATCH);
                uint32_t lout = get_read_ptr(cb_out_h);
                for (uint32_t i = 0; i < BATCH; ++i) {
                    noc_async_write_page(row_base + c + i, oh_acc, lout);
                    lout += tb_oh;
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_out_h, BATCH);
            }
        }
    }
    noc_async_write_barrier();
}
"""

_KERNEL_SOURCES: dict[str, str] = {
    "seedvr_vae_gn_stats_reader.cpp": _VAE_GN_STATS_READER_CPP,
    "seedvr_vae_gn_stats_compute.cpp": _VAE_GN_STATS_COMPUTE_CPP,
    "seedvr_vae_gn_stats_writer.cpp": _VAE_GN_STATS_WRITER_CPP,
    "seedvr_vae_gn_apply_reader.cpp": _VAE_GN_APPLY_READER_CPP,
    "seedvr_vae_gn_apply_compute.cpp": _VAE_GN_APPLY_COMPUTE_CPP,
    "seedvr_vae_gn_apply_writer.cpp": _VAE_GN_APPLY_WRITER_CPP,
    "seedvr_dit_bias_acmrms_reader.cpp": _DIT_BIAS_ACMRMS_READER_CPP,
    "seedvr_dit_bias_acmrms_compute.cpp": _DIT_BIAS_ACMRMS_COMPUTE_CPP,
    "seedvr_dit_bias_acmrms_writer.cpp": _DIT_BIAS_ACMRMS_WRITER_CPP,
}


def _reject_symlink_ancestors(path: Path) -> None:
    cur = path
    while True:
        if cur.is_symlink():
            raise SeedVR2KernelError(f"refusing symlink kernel cache path/ancestor: {cur}")
        if cur.parent == cur:
            break
        cur = cur.parent


def ensure_seedvr2_kernel_files(kernel_dir: str | Path | None = None) -> dict[str, str]:
    """Materialize SeedVR2 C++ kernel sources atomically into a private cache dir (refuses symlinks)."""
    root = Path(kernel_dir) if kernel_dir is not None else _default_kernel_dir()
    _reject_symlink_ancestors(root)
    root.mkdir(parents=True, exist_ok=True, mode=KERNEL_DIR_MODE)
    os.chmod(root, KERNEL_DIR_MODE)
    paths: dict[str, str] = {}
    for fname, src in _KERNEL_SOURCES.items():
        dst = root / fname
        if dst.is_symlink():
            raise SeedVR2KernelError(f"refusing symlink kernel source file: {dst}")
        if not dst.exists() or dst.read_text(encoding="utf-8") != src:
            nonce = uuid.uuid4().hex[:TMP_NONCE_HEX_CHARS]
            tmp = root / f".{fname}.tmp_{os.getpid()}_{threading.get_ident()}_{nonce}"
            if tmp.is_symlink():
                raise SeedVR2KernelError(f"refusing symlink temp kernel file: {tmp}")
            try:
                tmp.write_text(src, encoding="utf-8")
                os.replace(tmp, dst)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        paths[fname] = str(dst)
    return paths


def compute_gn_affine_from_partials_f64(
    partials_ncores_t_2_c: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    *,
    num_groups: int,
    hw: int,
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact float64 per-frame GroupNorm (scale_c, shift_c) from [ncores, T, 2, C] partial sums."""
    arr = np.asarray(partials_ncores_t_2_c, dtype=np.float64)
    if arr.ndim != STATS_NDIM or arr.shape[2] != STATS_PAIR:
        raise SeedVR2KernelError(f"expected partials [ncores, T, 2, C], got {arr.shape}")
    _nc, t_sz, _, c_sz = arr.shape
    if c_sz % num_groups != 0 or hw <= 0:
        raise SeedVR2KernelError(f"invalid GroupNorm geometry C={c_sz}, G={num_groups}, HW={hw}")
    cpg = c_sz // num_groups
    inv_n = 1.0 / float(hw * cpg)
    # Sum across cores -> [T, 2, C] -> reshape [T, 2, G, cpg] -> sum over cpg
    s_tot = arr.sum(axis=0)
    s1 = s_tot[:, 0, :].reshape(t_sz, num_groups, cpg).sum(axis=2)
    s2 = s_tot[:, 1, :].reshape(t_sz, num_groups, cpg).sum(axis=2)
    mean = s1 * inv_n
    var = np.maximum(s2 * inv_n - mean * mean, 0.0)
    rstd = 1.0 / np.sqrt(var + float(eps))
    mean_c = np.repeat(mean, cpg, axis=1)
    rstd_c = np.repeat(rstd, cpg, axis=1)
    g64 = np.asarray(gamma, dtype=np.float64).reshape(1, c_sz)
    b64 = np.asarray(beta, dtype=np.float64).reshape(1, c_sz)
    scale_c = (rstd_c * g64).astype(np.float32)
    shift_c = (b64 - mean_c * (rstd_c * g64)).astype(np.float32)
    return scale_c, shift_c


def _core_list_and_range(ttnn_mod: Any, device: Any) -> tuple[list[Any], Any, int]:
    grid = device.compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    cr = ttnn_mod.CoreRange(ttnn_mod.CoreCoord(0, 0), ttnn_mod.CoreCoord(gx - 1, gy - 1))
    crs = ttnn_mod.CoreRangeSet([cr])
    coords = [ttnn_mod.CoreCoord(x, y) for y in range(gy) for x in range(gx)]
    return coords, crs, gx * gy


def _make_cb(ttnn_mod: Any, crs: Any, idx: int, fmt: Any, page_bytes: int, pages: int) -> Any:
    return ttnn_mod.CBDescriptor(
        total_size=pages * page_bytes,
        core_ranges=crs,
        format_descriptors=[ttnn_mod.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page_bytes)],
    )


def _run_generic_single_or_mesh(ttnn_mod: Any, device: Any, io_tensors: list[Any], prog: Any) -> None:
    if hasattr(device, "get_num_devices") and int(device.get_num_devices()) >= 1:
        mpd = ttnn_mod.MeshProgramDescriptor()
        shape = device.shape
        r_hi = int(shape[0]) - 1
        c_hi = int(shape[1]) - 1
        mpd[ttnn_mod.MeshCoordinateRange(ttnn_mod.MeshCoordinate(0, 0), ttnn_mod.MeshCoordinate(r_hi, c_hi))] = prog
        ttnn_mod.generic_op(io_tensors, mpd)
    else:
        ttnn_mod.generic_op(io_tensors, prog)


# ==================================================================================================
# 1. SeedVRVAEBlackholeKernels (Single-Device / 1x1 MeshDevice)
# ==================================================================================================

class SeedVRVAEBlackholeKernels:
    """Fused Blackhole C++ ROW_MAJOR GroupNorm + exact SiLU + Direct Carry-Buffer execution."""

    def __init__(self, device: Any, ttnn_mod: Any, torch_mod: Any, *, kernel_dir: str | Path | None = None) -> None:
        self.device = device
        self.ttnn = ttnn_mod
        self.torch = torch_mod
        self.paths = ensure_seedvr2_kernel_files(kernel_dir)
        self.coords, self.crs, self.ncores = _core_list_and_range(ttnn_mod, device)
        self._comp_cfg = ttnn_mod.ComputeConfigDescriptor(
            math_fidelity=ttnn_mod.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )

    def can_run(self, t_sz: int, h_sz: int, w_sz: int, c_sz: int, num_groups: int) -> bool:
        hw = h_sz * w_sz
        return (
            t_sz >= 1
            and hw >= TILE_SIZE
            and (hw % TILE_SIZE) == 0
            and c_sz in VAE_SUPPORTED_CS
            and (c_sz % TILE_SIZE) == 0
            and (c_sz % num_groups) == 0
        )

    def rm_gn_silu_carry(
        self,
        x_rm: Any,
        gamma: Any,
        beta: Any,
        *,
        num_groups: int,
        eps: float,
        apply_silu: bool = True,
        carry_rm: Any = None,
        update_carry: bool = False,
        inplace: bool = False,
    ) -> Any:
        """Run fused ROW_MAJOR GroupNorm(+SiLU) directly into [1, T(+2), H, W, C] ROW_MAJOR output (or in-place when carry_rm=None)."""
        ttnn = self.ttnn
        torch = self.torch
        b_sz, t_sz, h_sz, w_sz, c_sz = (int(d) for d in x_rm.shape)
        if b_sz != 1 or not self.can_run(t_sz, h_sz, w_sz, c_sz, num_groups):
            raise SeedVR2KernelError(f"unsupported VAE GN shape {tuple(x_rm.shape)}, G={num_groups}")
        hw = h_sz * w_sz
        n_trows = hw // TILE_SIZE
        c_t = c_sz // TILE_SIZE
        row_bytes = c_sz * BF16_BYTES
        has_carry = carry_rm is not None
        if inplace and has_carry:
            raise SeedVR2KernelError("inplace=True cannot be combined with carry_rm (output T+2 > input T)")
        if has_carry:
            exp_carry_shape = (1, CAUSAL_CARRY_FRAMES, h_sz, w_sz, c_sz)
            if tuple(int(d) for d in carry_rm.shape) != exp_carry_shape:
                raise SeedVR2KernelError(f"carry_rm shape {tuple(carry_rm.shape)} != expected {exp_carry_shape}")
            if getattr(carry_rm, "layout", ttnn.ROW_MAJOR_LAYOUT) != ttnn.ROW_MAJOR_LAYOUT:
                raise SeedVR2KernelError(f"carry_rm must be ROW_MAJOR_LAYOUT, got {getattr(carry_rm, 'layout', None)}")

        parts = partition_work_units(n_trows, self.ncores)
        active_cores = min(self.ncores, n_trows)

        # ---- Pass 1: Stats [active_cores, T, 2, C] FP32 (excludes idle cores with cnt=0!) ----
        stats_dev = ttnn.empty(
            (active_cores * t_sz * 2, c_sz),
            dtype=ttnn.float32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        sc_dev = sh_dev = out_dev = None
        try:
            r_ct = [VAE_S_CB_RM_IN, c_t, row_bytes] + ttnn.TensorAccessorArgs(x_rm).get_compile_time_args()
            c_ct = [VAE_S_CB_RM_IN, VAE_S_CB_XT, VAE_S_CB_S1, VAE_S_CB_S2, VAE_S_CB_OUT_RM, c_t]
            w_ct = [VAE_S_CB_OUT_RM, c_t] + ttnn.TensorAccessorArgs(stats_dev).get_compile_time_args()

            r_rt = [[coord, [st, cnt]] for coord, (st, cnt) in zip(self.coords, parts)]
            c_rt = [[coord, [st, cnt]] for coord, (st, cnt) in zip(self.coords, parts)]
            w_rt = [[coord, [cid, cnt]] for cid, (coord, (_st, cnt)) in enumerate(zip(self.coords, parts))]

            cbs_s = [
                _make_cb(ttnn, self.crs, VAE_S_CB_RM_IN, ttnn.bfloat16, BF16_TILE_BYTES, DOUBLE_BUF * c_t),
                _make_cb(ttnn, self.crs, VAE_S_CB_XT, ttnn.bfloat16, BF16_TILE_BYTES, c_t),
                _make_cb(ttnn, self.crs, VAE_S_CB_S1, ttnn.float32, FP32_TILE_BYTES, c_t),
                _make_cb(ttnn, self.crs, VAE_S_CB_S2, ttnn.float32, FP32_TILE_BYTES, c_t),
                _make_cb(ttnn, self.crs, VAE_S_CB_OUT_RM, ttnn.float32, FP32_TILE_BYTES, c_t),
            ]
            prog_s = ttnn.ProgramDescriptor(
                kernels=[
                    ttnn.KernelDescriptor(
                        kernel_source=self.paths["seedvr_vae_gn_stats_reader.cpp"],
                        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                        core_ranges=self.crs,
                        compile_time_args=r_ct,
                        runtime_args=r_rt,
                        common_runtime_args=[_single_dev_addr(ttnn, x_rm), t_sz, hw],
                        config=ttnn.ReaderConfigDescriptor(),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=self.paths["seedvr_vae_gn_stats_compute.cpp"],
                        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                        core_ranges=self.crs,
                        compile_time_args=c_ct,
                        runtime_args=c_rt,
                        common_runtime_args=[t_sz],
                        config=self._comp_cfg,
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=self.paths["seedvr_vae_gn_stats_writer.cpp"],
                        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                        core_ranges=self.crs,
                        compile_time_args=w_ct,
                        runtime_args=w_rt,
                        common_runtime_args=[_single_dev_addr(ttnn, stats_dev), t_sz],
                        config=ttnn.WriterConfigDescriptor(),
                    ),
                ],
                cbs=cbs_s,
                semaphores=[],
            )
            prog_s.custom_program_hash = _stable_prog_hash(("seedvr_vae_gn_stats_v1", c_t))
            _run_generic_single_or_mesh(ttnn, self.device, [x_rm, stats_dev], prog_s)
            stats_np = _to_torch_single(ttnn, stats_dev).float().numpy().reshape(active_cores, t_sz, 2, c_sz)
            _dealloc_on_error(ttnn, stats_dev)
            stats_dev = None

            # Compute exact FP64 per-frame (scale_c, shift_c) and upload expanded [T, 32, C] TILE_LAYOUT BF16
            g_np = gamma.detach().cpu().float().numpy() if hasattr(gamma, "detach") else np.asarray(gamma, dtype=np.float32)
            b_np = beta.detach().cpu().float().numpy() if hasattr(beta, "detach") else np.asarray(beta, dtype=np.float32)
            sc_f32, sh_f32 = compute_gn_affine_from_partials_f64(
                stats_np, g_np, b_np, num_groups=num_groups, hw=hw, eps=eps
            )
            sc_t = torch.from_numpy(sc_f32).reshape(t_sz, 1, c_sz).expand(t_sz, TILE_SIZE, c_sz).contiguous()
            sh_t = torch.from_numpy(sh_f32).reshape(t_sz, 1, c_sz).expand(t_sz, TILE_SIZE, c_sz).contiguous()
            sc_dev = ttnn.from_torch(sc_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)
            sh_dev = ttnn.from_torch(sh_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)

            # ---- Pass 2: Apply + SiLU + Carry Copy/Update directly into out_dev (or in-place into x_rm!) ----
            out_t = t_sz + (CAUSAL_CARRY_FRAMES if has_carry else 0)
            out_dev_owned = not inplace
            if inplace:
                out_dev = x_rm
            else:
                out_dev = ttnn.empty(
                    (1, out_t, h_sz, w_sz, c_sz),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            ca_ref = carry_rm if has_carry else x_rm
            has_c_bit = 1 if has_carry else 0
            upd_c_bit = 1 if (has_carry and update_carry and t_sz >= CAUSAL_CARRY_FRAMES) else 0
            silu_bit = 1 if apply_silu else 0

            ar_ct = (
                [VAE_A_CB_RM_IN, VAE_A_CB_SC, VAE_A_CB_SH, VAE_A_CB_CARRY, c_t, row_bytes, has_c_bit]
                + ttnn.TensorAccessorArgs(x_rm).get_compile_time_args()
                + ttnn.TensorAccessorArgs(sc_dev).get_compile_time_args()
                + ttnn.TensorAccessorArgs(sh_dev).get_compile_time_args()
                + ttnn.TensorAccessorArgs(ca_ref).get_compile_time_args()
            )
            ac_ct = [VAE_A_CB_RM_IN, VAE_A_CB_XT, VAE_A_CB_SC, VAE_A_CB_SH, VAE_A_CB_RM_OUT, c_t, silu_bit]
            aw_ct = (
                [VAE_A_CB_RM_OUT, VAE_A_CB_CARRY, c_t, row_bytes, has_c_bit, upd_c_bit]
                + ttnn.TensorAccessorArgs(out_dev).get_compile_time_args()
                + ttnn.TensorAccessorArgs(ca_ref).get_compile_time_args()
            )
            rt_pairs = [[coord, [st, cnt]] for coord, (st, cnt) in zip(self.coords, parts)]
            cbs_a = [
                _make_cb(ttnn, self.crs, VAE_A_CB_RM_IN, ttnn.bfloat16, BF16_TILE_BYTES, DOUBLE_BUF * c_t),
                _make_cb(ttnn, self.crs, VAE_A_CB_XT, ttnn.bfloat16, BF16_TILE_BYTES, c_t),
                _make_cb(ttnn, self.crs, VAE_A_CB_SC, ttnn.bfloat16, BF16_TILE_BYTES, c_t),
                _make_cb(ttnn, self.crs, VAE_A_CB_SH, ttnn.bfloat16, BF16_TILE_BYTES, c_t),
                _make_cb(ttnn, self.crs, VAE_A_CB_RM_OUT, ttnn.bfloat16, BF16_TILE_BYTES, DOUBLE_BUF * c_t),
            ]
            if has_carry:
                cbs_a.append(_make_cb(ttnn, self.crs, VAE_A_CB_CARRY, ttnn.bfloat16, BF16_TILE_BYTES, DOUBLE_BUF * c_t))

            prog_a = ttnn.ProgramDescriptor(
                kernels=[
                    ttnn.KernelDescriptor(
                        kernel_source=self.paths["seedvr_vae_gn_apply_reader.cpp"],
                        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                        core_ranges=self.crs,
                        compile_time_args=ar_ct,
                        runtime_args=rt_pairs,
                        common_runtime_args=[
                            _single_dev_addr(ttnn, x_rm),
                            _single_dev_addr(ttnn, sc_dev),
                            _single_dev_addr(ttnn, sh_dev),
                            _single_dev_addr(ttnn, ca_ref),
                            t_sz,
                            hw,
                        ],
                        config=ttnn.ReaderConfigDescriptor(),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=self.paths["seedvr_vae_gn_apply_compute.cpp"],
                        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                        core_ranges=self.crs,
                        compile_time_args=ac_ct,
                        runtime_args=rt_pairs,
                        common_runtime_args=[t_sz],
                        config=self._comp_cfg,
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=self.paths["seedvr_vae_gn_apply_writer.cpp"],
                        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                        core_ranges=self.crs,
                        compile_time_args=aw_ct,
                        runtime_args=rt_pairs,
                        common_runtime_args=[
                            _single_dev_addr(ttnn, out_dev),
                            _single_dev_addr(ttnn, ca_ref),
                            t_sz,
                            hw,
                        ],
                        config=ttnn.WriterConfigDescriptor(),
                    ),
                ],
                cbs=cbs_a,
                semaphores=[],
            )
            prog_a.custom_program_hash = _stable_prog_hash(("seedvr_vae_gn_apply_v2", c_t, silu_bit, has_c_bit, upd_c_bit))
            io_a = [x_rm, sc_dev, sh_dev] + ([out_dev] if out_dev_owned else []) + ([carry_rm] if has_carry else [])
            _run_generic_single_or_mesh(ttnn, self.device, io_a, prog_a)
            _dealloc_on_error(ttnn, sc_dev, sh_dev)
            sc_dev = sh_dev = None
            res = out_dev
            out_dev = None
            return res
        except BaseException:
            _dealloc_on_error(ttnn, stats_dev, sc_dev, sh_dev, out_dev if (not inplace) else None)
            raise


# ==================================================================================================
# 2. SeedVRDiTBlackholeKernels (4x P150 TP=4 MeshDevice)
# ==================================================================================================

class SeedVRDiTBlackholeKernels:
    """L1-pinned Full-FP32 Blackhole C++ fused Bias + AddCMul + RMSNorm + AdaLN for SeedVR2-7B TP=4 DiT."""

    def __init__(
        self,
        mesh: Any,
        ttnn_mod: Any,
        torch_mod: Any,
        *,
        dim: int = DIT_DIM,
        eps: float = 1e-6,
        kernel_dir: str | Path | None = None,
    ) -> None:
        if (dim % (DIT_BATCH_T * TILE_SIZE)) != 0:
            raise SeedVR2KernelError(f"DiT dim must be multiple of {DIT_BATCH_T * TILE_SIZE}, got {dim}")
        self.mesh = mesh
        self.ttnn = ttnn_mod
        self.torch = torch_mod
        self.dim = int(dim)
        self.w_t = self.dim // TILE_SIZE
        self.eps = float(eps)
        self.n_devs = int(mesh.get_num_devices()) if hasattr(mesh, "get_num_devices") else 1
        self.paths = ensure_seedvr2_kernel_files(kernel_dir)
        self.coords, self.crs, self.ncores = _core_list_and_range(ttnn_mod, mesh)
        self._comp_cfg = ttnn_mod.ComputeConfigDescriptor(
            math_fidelity=ttnn_mod.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        # Replicated 1-tile 1/dim and eps scalars in FP32
        sc_t = torch_mod.full((1, 1, TILE_SIZE, TILE_SIZE), 1.0 / float(self.dim), dtype=torch_mod.float32)
        ep_t = torch_mod.full((1, 1, TILE_SIZE, TILE_SIZE), self.eps, dtype=torch_mod.float32)
        rep = ttnn_mod.ReplicateTensorToMesh(mesh) if self.n_devs > 1 else None
        kw = {"mesh_mapper": rep} if rep is not None else {}
        self.sc_dev = ttnn_mod.from_torch(sc_t, dtype=ttnn_mod.float32, layout=ttnn_mod.TILE_LAYOUT, device=mesh, **kw)
        self.eps_dev = ttnn_mod.from_torch(ep_t, dtype=ttnn_mod.float32, layout=ttnn_mod.TILE_LAYOUT, device=mesh, **kw)
        self._rt_cache: dict[int, list[Any]] = {}

    def close(self) -> None:
        _dealloc_on_error(self.ttnn, self.sc_dev, self.eps_dev)
        self.sc_dev = self.eps_dev = None
        self._rt_cache.clear()

    def _row_rt(self, n_tile_rows: int) -> list[Any]:
        rt = self._rt_cache.get(n_tile_rows)
        if rt is None:
            parts = partition_work_units(n_tile_rows, self.ncores)
            rt = [[coord, [st, cnt]] for coord, (st, cnt) in zip(self.coords, parts)]
            self._rt_cache[n_tile_rows] = rt
        return rt

    def _run_mode(
        self,
        mode: int,
        x_4d: Any,
        p_4d: Any | None,
        bias_t: Any | None,
        gate_t: Any | None,
        scale_t: Any | None,
        shift_t: Any | None,
    ) -> tuple[Any | None, Any | None]:
        ttnn = self.ttnn
        seq_len = int(x_4d.shape[-2])
        if int(x_4d.shape[-1]) != self.dim:
            raise SeedVR2KernelError(f"expected dim={self.dim}, got {tuple(x_4d.shape)}")
        n_tr = (seq_len + TILE_SIZE - 1) // TILE_SIZE
        rt = self._row_rt(n_tr)

        out_x = None
        out_h = None
        try:
            if mode != 1:
                out_x = ttnn.empty_like(x_4d)
            if mode != 2:
                out_h = ttnn.empty_like(x_4d)

            p_ref = p_4d if p_4d is not None else x_4d
            b_ref = bias_t if bias_t is not None else x_4d
            g_ref = gate_t if gate_t is not None else x_4d
            w_ref = scale_t if scale_t is not None else x_4d
            s_ref = shift_t if shift_t is not None else x_4d
            ox_ref = out_x if out_x is not None else x_4d
            oh_ref = out_h if out_h is not None else x_4d

            r_ct = (
                [DIT_CB_BIAS, DIT_CB_GATE, DIT_CB_SCALE, DIT_CB_SHIFT, DIT_CB_X, DIT_CB_P, DIT_CB_SC, DIT_CB_EPS, self.w_t, DIT_BATCH_T, mode]
                + ttnn.TensorAccessorArgs(x_4d).get_compile_time_args()
                + ttnn.TensorAccessorArgs(p_ref).get_compile_time_args()
                + ttnn.TensorAccessorArgs(b_ref).get_compile_time_args()
                + ttnn.TensorAccessorArgs(g_ref).get_compile_time_args()
                + ttnn.TensorAccessorArgs(w_ref).get_compile_time_args()
                + ttnn.TensorAccessorArgs(s_ref).get_compile_time_args()
                + ttnn.TensorAccessorArgs(self.sc_dev).get_compile_time_args()
                + ttnn.TensorAccessorArgs(self.eps_dev).get_compile_time_args()
            )
            c_ct = [
                DIT_CB_BIAS, DIT_CB_GATE, DIT_CB_SCALE, DIT_CB_SHIFT, DIT_CB_X, DIT_CB_P, DIT_CB_SC, DIT_CB_EPS,
                DIT_CB_RSTD, DIT_CB_ACC, DIT_CB_ACC2, DIT_CB_XNEW, DIT_CB_OUT_X, DIT_CB_OUT_H,
                self.w_t, DIT_BATCH_T, mode,
            ]
            w_ct = (
                [DIT_CB_OUT_X, DIT_CB_OUT_H, self.w_t, DIT_BATCH_T, mode]
                + ttnn.TensorAccessorArgs(ox_ref).get_compile_time_args()
                + ttnn.TensorAccessorArgs(oh_ref).get_compile_time_args()
            )
            cbs = [_make_cb(ttnn, self.crs, DIT_CB_X, ttnn.bfloat16, BF16_TILE_BYTES, DIT_IO_PAGES)]
            if mode != 1:
                cbs.extend([
                    _make_cb(ttnn, self.crs, DIT_CB_BIAS, ttnn.bfloat16, BF16_TILE_BYTES, self.w_t),
                    _make_cb(ttnn, self.crs, DIT_CB_GATE, ttnn.bfloat16, BF16_TILE_BYTES, self.w_t),
                    _make_cb(ttnn, self.crs, DIT_CB_P, ttnn.bfloat16, BF16_TILE_BYTES, DIT_IO_PAGES),
                    _make_cb(ttnn, self.crs, DIT_CB_OUT_X, ttnn.bfloat16, BF16_TILE_BYTES, DIT_IO_PAGES),
                ])
            if mode != 2:
                cbs.extend([
                    _make_cb(ttnn, self.crs, DIT_CB_SCALE, ttnn.bfloat16, BF16_TILE_BYTES, self.w_t),
                    _make_cb(ttnn, self.crs, DIT_CB_SHIFT, ttnn.bfloat16, BF16_TILE_BYTES, self.w_t),
                    _make_cb(ttnn, self.crs, DIT_CB_SC, ttnn.float32, FP32_TILE_BYTES, 1),
                    _make_cb(ttnn, self.crs, DIT_CB_EPS, ttnn.float32, FP32_TILE_BYTES, 1),
                    _make_cb(ttnn, self.crs, DIT_CB_RSTD, ttnn.float32, FP32_TILE_BYTES, 1),
                    _make_cb(ttnn, self.crs, DIT_CB_ACC, ttnn.float32, FP32_TILE_BYTES, 1),
                    _make_cb(ttnn, self.crs, DIT_CB_ACC2, ttnn.float32, FP32_TILE_BYTES, 1),
                    _make_cb(ttnn, self.crs, DIT_CB_XNEW, ttnn.bfloat16, BF16_TILE_BYTES, self.w_t),
                    _make_cb(ttnn, self.crs, DIT_CB_OUT_H, ttnn.bfloat16, BF16_TILE_BYTES, DIT_IO_PAGES),
                ])

            xa = _mesh_dev_addrs(ttnn, x_4d, self.n_devs)
            pa = _mesh_dev_addrs(ttnn, p_ref, self.n_devs)
            ba = _mesh_dev_addrs(ttnn, b_ref, self.n_devs)
            ga = _mesh_dev_addrs(ttnn, g_ref, self.n_devs)
            wa = _mesh_dev_addrs(ttnn, w_ref, self.n_devs)
            sa = _mesh_dev_addrs(ttnn, s_ref, self.n_devs)
            sca = _mesh_dev_addrs(ttnn, self.sc_dev, self.n_devs)
            epa = _mesh_dev_addrs(ttnn, self.eps_dev, self.n_devs)
            oxa = _mesh_dev_addrs(ttnn, ox_ref, self.n_devs)
            oha = _mesh_dev_addrs(ttnn, oh_ref, self.n_devs)

            phash = _stable_prog_hash(("seedvr_dit_bias_acmrms_v1", self.w_t, mode))
            mpd = ttnn.MeshProgramDescriptor()
            shape = self.mesh.shape if hasattr(self.mesh, "shape") else (1, 1)
            cols = int(shape[1])
            for d_idx in range(self.n_devs):
                prog = ttnn.ProgramDescriptor(
                    kernels=[
                        ttnn.KernelDescriptor(
                            kernel_source=self.paths["seedvr_dit_bias_acmrms_reader.cpp"],
                            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                            core_ranges=self.crs,
                            compile_time_args=r_ct,
                            runtime_args=rt,
                            common_runtime_args=[xa[d_idx], pa[d_idx], ba[d_idx], ga[d_idx], wa[d_idx], sa[d_idx], sca[d_idx], epa[d_idx]],
                            config=ttnn.ReaderConfigDescriptor(),
                        ),
                        ttnn.KernelDescriptor(
                            kernel_source=self.paths["seedvr_dit_bias_acmrms_compute.cpp"],
                            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                            core_ranges=self.crs,
                            compile_time_args=c_ct,
                            runtime_args=rt,
                            common_runtime_args=[],
                            config=self._comp_cfg,
                        ),
                        ttnn.KernelDescriptor(
                            kernel_source=self.paths["seedvr_dit_bias_acmrms_writer.cpp"],
                            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                            core_ranges=self.crs,
                            compile_time_args=w_ct,
                            runtime_args=rt,
                            common_runtime_args=[oxa[d_idx], oha[d_idx]],
                            config=ttnn.WriterConfigDescriptor(),
                        ),
                    ],
                    cbs=cbs,
                    semaphores=[],
                )
                prog.custom_program_hash = phash
                rc = d_idx // cols
                cc = d_idx % cols
                coord = ttnn.MeshCoordinate(rc, cc)
                mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog

            io_list: list[Any] = [x_4d]
            for opt in (p_4d, bias_t, gate_t, scale_t, shift_t, self.sc_dev, self.eps_dev, out_x, out_h):
                if opt is not None:
                    io_list.append(opt)
            ttnn.generic_op(io_list, mpd)
            return out_x, out_h
        except BaseException:
            _dealloc_on_error(ttnn, out_x, out_h)
            raise

    def bias_acmrms_ada(self, x_4d: Any, p_4d: Any, bias_t: Any, gate_t: Any, scale_t: Any, shift_t: Any) -> tuple[Any, Any]:
        """Fused y = x + gate * (p + bias); h = rmsnorm_fp32(y) * scale + shift."""
        ox, oh = self._run_mode(0, x_4d, p_4d, bias_t, gate_t, scale_t, shift_t)
        return ox, oh

    def rms_ada(self, x_4d: Any, scale_t: Any, shift_t: Any) -> Any:
        """Fused h = rmsnorm_fp32(x) * scale + shift (block 0 entry)."""
        _ox, oh = self._run_mode(1, x_4d, None, None, None, scale_t, shift_t)
        return oh

    def bias_addcmul(self, x_4d: Any, p_4d: Any, bias_t: Any, gate_t: Any) -> Any:
        """Fused z = x + gate * (p + bias) (block 35 exit)."""
        ox, _oh = self._run_mode(2, x_4d, p_4d, bias_t, gate_t, None, None)
        return ox
