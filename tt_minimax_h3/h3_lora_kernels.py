#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""h3_lora_kernels.py -- Custom Blackhole P150 C++ ttnn.generic_op backward kernels for LoRA Turbo.

Implements 17 fused L1 FP32/BF16 backward & optimizer kernels (zero ttnn wheel rebuild, dynamic grid):
  K1  fp32_to_bf16_hilo: Reuses verified vit_split_bf16_pair (UnpackToDestFp32, CHUNK=2, max_abs=0.0).
  K2  dswiglu_fp32: Tile-parallel L1 fused SwiGLU backward (15 ops -> 1 op).
  K3  rms_bwd_fp32: 2-pass streaming row-parallel L1 RMSNorm backward (5-step xor butterfly, <=128 KB L1).
  K4  rope_half_fp32: 16x16 face-aware row-parallel L1 RoPE (+sin / -sin adjoint) for HDIM=128, ROT=96, HALF=48.
  K5  softmax_xp_max_fp32 / softmax_xp_hilo_max_fp32: L1-pinned exact softmax + tail-col mask -> (P_hi, P_lo, row_max).
  K6  adam_step_fp32_to_bf16: Fused on-card FP32 Adam update + BF16 adapter emit.
  K7  ds_hilo_fp32 / ds_hilo_from_pair_fp32: Fused P * (dP - Dd) -> (dS_hi, dS_lo).
  K8  rms_mod_bwd_fp32: Fused xhat + inv + (dh * mod) + RMSNorm backward.
  K9  xhat_mul_fp32 / K10 dsum_dot_fp32: Fused Q/K norm & attention dot-sum.
  K11 rope_rms_bwd_128_fp32 / K12 qk_norm_rope_hilo_128_fp32: 1-pass L1-pinned Q/K norm+RoPE+hilo/bwd.
  K13 dswiglu_hilo_cat_fp32 / K14 mul_hilo_fp32: Fused SwiGLU-hilo-concat & mul-hilo.
  K15 rms_mod_bwd_ag_res_fp32: 1-read L1-pinned 4-shard FP32 all_gather sum + rms_mod_bwd + residual + tail mask.
  K16 split_heads_hilo_128_fp32 / K17 merge_qkv_hilo_128_fp32: Zero-untilize tile-reindex head split/merge + hilo.
"""
from __future__ import annotations

import hashlib
import math
import os
import struct
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import h3_weight_cache as wc  # noqa: E402

# ---- Named Hardware & Kernel Constants (Rule 2a) -------------------------------------------------
TILE_SIZE = 32
NDIM_4D = 4
BF16_BYTES = 2
FP32_BYTES = 4
BF16_TILE_BYTES = TILE_SIZE * TILE_SIZE * BF16_BYTES  # 2048 B
FP32_TILE_BYTES = TILE_SIZE * TILE_SIZE * FP32_BYTES  # 4096 B
DOUBLE_BUF = 2
NUM_CIRCULAR_BUFFERS = 64
L1_MAX_BYTES = 1460 * 1024
HID_DIM = 5376
HEAD_DIM = 128
ROT_DIM = 96
HALF_ROT = 48
HEAD_TILES = HEAD_DIM // TILE_SIZE  # 4
QKV_PARTS = 3
HILO_CHUNK = 2
DSWIGLU_CHUNK = 1
STREAM_CHUNK = 4
SOFTMAX_PIN_MAX_WT = 64
DSWIGLU_IN_CBS = 3
DSWIGLU_OUT_CBS = 2
RMS_STREAM_CBS = 4
RMS_SINGLE_CBS = 5
ROPE_TENSOR_CBS = 5
SOFTMAX_FIXED_CBS = 7
PROG_HASH_BYTES = 8
CACHE_MAX_ENTRIES = 64
KERNEL_CACHE_SUBDIR = "h3_lora_bh_kernels_v1"
KERNEL_FILE_MODE = 0o600
VALID_KERNEL_NAMES = (
    "fp32_to_bf16_hilo",
    "dswiglu_fp32",
    "rms_bwd_fp32",
    "rope_half_fp32",
    "softmax_xp_max_fp32",
)


class LoraKernelError(Exception):
    """Domain error for Blackhole P150 LoRA backward C++ kernels."""


def _stable_prog_hash(key: tuple[Any, ...]) -> int:
    digest = hashlib.blake2b(repr(key).encode("utf-8"), digest_size=PROG_HASH_BYTES).digest()
    return int.from_bytes(digest, "little", signed=False)


def _float_to_u32(val: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", float(val)))[0])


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


def _dev_addrs(ttnn_mod: Any, t: Any, n_devs: int) -> list[int]:
    if hasattr(ttnn_mod, "get_device_tensors"):
        return [int(d.buffer_address()) for d in ttnn_mod.get_device_tensors(t)]
    return [int(t.buffer_address())] * max(1, int(n_devs))


def _validate_4d(
    t: Any,
    label: str,
    *,
    align_s2: bool = False,
    align_s3: bool = False,
    exact_s3: int | None = None,
) -> tuple[int, int, int, int]:
    """Validate a 4D tensor shape: positive dims, optional 32-tile alignment on s2/s3, optional exact s3."""
    shp = getattr(t, "shape", None)
    if shp is None or len(shp) != NDIM_4D:
        raise LoraKernelError(f"{label} must be 4D, got shape={shp!r}")
    dims: list[int] = []
    for d in shp:
        if isinstance(d, bool):
            raise LoraKernelError(f"{label} contains bool dimension in shape={shp!r}")
        dims.append(int(d))
    s0, s1, s2, s3 = dims
    if s0 <= 0 or s1 <= 0 or s2 <= 0 or s3 <= 0:
        raise LoraKernelError(f"{label} has non-positive dimension: {(s0, s1, s2, s3)}")
    if align_s2 and (s2 % TILE_SIZE) != 0:
        raise LoraKernelError(f"{label} s2={s2} must be a multiple of {TILE_SIZE}")
    if align_s3 and (s3 % TILE_SIZE) != 0:
        raise LoraKernelError(f"{label} s3={s3} must be a multiple of {TILE_SIZE}")
    if exact_s3 is not None and s3 != int(exact_s3):
        raise LoraKernelError(f"{label} s3={s3} != expected {int(exact_s3)}")
    return (s0, s1, s2, s3)


def _require_shape(t: Any, expected: tuple[int, ...], label: str) -> tuple[int, ...]:
    """Validate a secondary operand tensor has exact shape equal to expected."""
    shp = getattr(t, "shape", None)
    if shp is None or len(shp) != len(expected):
        raise LoraKernelError(f"{label} shape {shp!r} != expected {tuple(expected)}")
    got = tuple(int(d) for d in shp)
    exp = tuple(int(d) for d in expected)
    if got != exp:
        raise LoraKernelError(f"{label} shape {got} != expected {exp}")
    return got


def _resolve_tail_valid(valid: int, dim_size: int, label: str) -> int:
    """Validate tail mask length: 0 (disabled) or strictly in (dim_size - TILE_SIZE, dim_size]; fail closed otherwise."""
    if isinstance(valid, bool) or not isinstance(valid, int):
        raise LoraKernelError(f"{label} must be an int, got {valid!r}")
    if valid == 0:
        return 0
    lo = int(dim_size) - TILE_SIZE
    hi = int(dim_size)
    if valid <= lo or valid > hi:
        raise LoraKernelError(f"{label}={valid} must be 0 or in ({lo}, {hi}]")
    return valid % TILE_SIZE


def _validate_adam_scalars(
    *, b1: float, b2: float, inv_c1: float, inv_c2: float, lr: float, eps: float
) -> None:
    """Validate finite numeric domain for K6 adam_step_fp32_to_bf16 hyperparameters."""
    for name, val in (
        ("b1", b1),
        ("b2", b2),
        ("inv_c1", inv_c1),
        ("inv_c2", inv_c2),
        ("lr", lr),
        ("eps", eps),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise LoraKernelError(f"adam_step_fp32_to_bf16.{name} must be finite, got {val!r}")
    if not (0.0 < float(b1) < 1.0):
        raise LoraKernelError(f"adam_step_fp32_to_bf16.b1 must be in (0, 1), got {b1!r}")
    if not (0.0 < float(b2) < 1.0):
        raise LoraKernelError(f"adam_step_fp32_to_bf16.b2 must be in (0, 1), got {b2!r}")
    if float(inv_c1) <= 0.0:
        raise LoraKernelError(f"adam_step_fp32_to_bf16.inv_c1 must be > 0, got {inv_c1!r}")
    if float(inv_c2) <= 0.0:
        raise LoraKernelError(f"adam_step_fp32_to_bf16.inv_c2 must be > 0, got {inv_c2!r}")
    if float(lr) < 0.0:
        raise LoraKernelError(f"adam_step_fp32_to_bf16.lr must be >= 0, got {lr!r}")
    if float(eps) < 0.0:
        raise LoraKernelError(f"adam_step_fp32_to_bf16.eps must be >= 0, got {eps!r}")


def _rt_signature(rt: list[Any]) -> tuple[Any, ...]:
    """Canonical value-based signature of per-core runtime args (immune to id() pointer reuse)."""
    return tuple(
        (
            (int(coord.x), int(coord.y)) if (hasattr(coord, "x") and hasattr(coord, "y")) else coord,
            tuple(int(v) for v in args),
        )
        for coord, args in rt
    )


def estimate_kernel_l1_bytes(kernel_name: str, width: int) -> int:
    """Return static circular-buffer L1 footprint (bytes) for a kernel at the given logical width."""
    if kernel_name not in VALID_KERNEL_NAMES:
        raise LoraKernelError(f"Unknown kernel {kernel_name!r}; expected one of {VALID_KERNEL_NAMES}")
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0 or (width % TILE_SIZE) != 0:
        raise LoraKernelError(f"width must be a positive multiple of {TILE_SIZE}, got {width!r}")
    w_t = width // TILE_SIZE
    if kernel_name == "fp32_to_bf16_hilo":
        return HILO_CHUNK * DOUBLE_BUF * FP32_TILE_BYTES + (HILO_CHUNK + 2 * HILO_CHUNK * DOUBLE_BUF) * BF16_TILE_BYTES
    if kernel_name == "dswiglu_fp32":
        return (DSWIGLU_IN_CBS * DOUBLE_BUF + 1 + DSWIGLU_OUT_CBS * DOUBLE_BUF) * DSWIGLU_CHUNK * FP32_TILE_BYTES
    if kernel_name == "rms_bwd_fp32":
        return (RMS_STREAM_CBS * STREAM_CHUNK * DOUBLE_BUF + RMS_SINGLE_CBS) * FP32_TILE_BYTES
    if kernel_name == "rope_half_fp32":
        if width != HEAD_DIM:
            raise LoraKernelError(f"rope_half_fp32 requires width={HEAD_DIM}, got {width}")
        return ROPE_TENSOR_CBS * HEAD_TILES * DOUBLE_BUF * FP32_TILE_BYTES
    s_tiles = w_t if w_t <= SOFTMAX_PIN_MAX_WT else DOUBLE_BUF
    return (s_tiles + (SOFTMAX_FIXED_CBS - 1) + STREAM_CHUNK * DOUBLE_BUF) * FP32_TILE_BYTES


def _write_kernel_sources_atomic(kernel_dir: Path, sources: dict[str, str]) -> dict[str, str]:
    """Safely create a 0o700 O_NOFOLLOW cache dir and atomically write C++ sources (CWE-22/59)."""
    raw = Path(os.path.abspath(str(kernel_dir)))
    cur = raw
    while True:
        if cur.is_symlink():
            raise LoraKernelError(f"Refusing symlink kernel_dir path component: {cur}")
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    try:
        safe_dir = wc.ensure_private_cache_dir(raw)
    except Exception as exc:
        raise LoraKernelError(f"Invalid kernel_dir {kernel_dir}: {exc}") from exc
    paths: dict[str, str] = {}
    for fname, body in sources.items():
        dst = safe_dir / fname
        if dst.is_symlink():
            raise LoraKernelError(f"Refusing symlink kernel source file: {dst}")
        encoded = body.encode("utf-8")
        if dst.is_file():
            try:
                if dst.read_bytes() == encoded:
                    paths[fname] = str(dst)
                    continue
            except OSError:
                pass
        fd, tmp_name = tempfile.mkstemp(prefix=f".{fname}.", suffix=".tmp", dir=str(safe_dir))
        try:
            os.fchmod(fd, KERNEL_FILE_MODE)
            with os.fdopen(fd, "wb") as fh:
                fh.write(encoded)
            os.replace(tmp_name, dst)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        paths[fname] = str(dst)
    return paths


# ---- Pure Reference Oracles (Torch CPU; used by card-free tests & silicon PCC gates) -------------
def ref_fp32_to_bf16_hilo(x: Any) -> tuple[Any, Any]:
    import torch

    xf = x.float()
    hi = xf.to(torch.bfloat16)
    lo = (xf - hi.float()).to(torch.bfloat16)
    return hi, lo


def ref_dswiglu_fp32(dsw: Any, gt: Any, up: Any) -> tuple[Any, Any]:
    import torch

    dsw_f, gt_f, up_f = dsw.float(), gt.float(), up.float()
    sg = torch.sigmoid(gt_f)
    d_up = dsw_f * gt_f * sg
    d_gt = dsw_f * up_f * sg * (1.0 + gt_f * (1.0 - sg))
    return d_gt, d_up


def ref_rms_bwd_fp32(d: Any, xhat: Any, inv: Any, gain: Any) -> Any:
    dn = d.float() * gain.float()
    mean_dot = (dn * xhat.float()).mean(dim=-1, keepdim=True)
    return (dn - xhat.float() * mean_dot) * inv.float()


def ref_rope_half_fp32(t: Any, cos: Any, sin: Any, *, adjoint: bool = False) -> Any:
    import torch

    tf, cf, sf = t.float(), cos.float(), sin.float()
    tj = torch.cat([-tf[..., HALF_ROT:ROT_DIM], tf[..., :HALF_ROT], torch.zeros_like(tf[..., ROT_DIM:])], dim=-1)
    return tf * cf + tj * (-sf if adjoint else sf)


def ref_softmax_xp_max_fp32(s: Any) -> tuple[Any, Any]:
    import torch

    sf = s.float()
    rmax = sf.amax(dim=-1, keepdim=True)
    e = torch.exp(sf - rmax)
    z = e.sum(dim=-1, keepdim=True)
    return e / z, rmax


# ---- C++ Kernel Sources (Blackhole P150, ttnn 0.81.1, noc_async_{read,write}_page) ---------------
_HILO_READER_CPP = r"""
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
            noc_async_read_page(idx++, in_acc, l1);
            l1 += tb;
        }
        noc_async_read_barrier();
        cb_push_back(cb_in, n);
        done += n;
    }
}
"""

_HILO_COMPUTE_CPP = r"""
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

_HILO_WRITER_CPP = r"""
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

_DSWIGLU_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_dsw = get_compile_time_arg_val(0);
    constexpr uint32_t cb_gt = get_compile_time_arg_val(1);
    constexpr uint32_t cb_up = get_compile_time_arg_val(2);
    constexpr auto dsw_args = TensorAccessorArgs<3>();
    constexpr auto gt_args = TensorAccessorArgs<dsw_args.next_compile_time_args_offset()>();
    constexpr auto up_args = TensorAccessorArgs<gt_args.next_compile_time_args_offset()>();

    const uint32_t start_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) return;

    const uint32_t tb = get_tile_size(cb_dsw);
    const auto dsw_acc = TensorAccessor(dsw_args, get_common_arg_val<uint32_t>(0), tb);
    const auto gt_acc = TensorAccessor(gt_args, get_common_arg_val<uint32_t>(1), tb);
    const auto up_acc = TensorAccessor(up_args, get_common_arg_val<uint32_t>(2), tb);

    for (uint32_t i = 0; i < num_tiles; ++i) {
        const uint32_t idx = start_tile + i;
        cb_reserve_back(cb_dsw, 1);
        cb_reserve_back(cb_gt, 1);
        cb_reserve_back(cb_up, 1);
        noc_async_read_page(idx, dsw_acc, get_write_ptr(cb_dsw));
        noc_async_read_page(idx, gt_acc, get_write_ptr(cb_gt));
        noc_async_read_page(idx, up_acc, get_write_ptr(cb_up));
        noc_async_read_barrier();
        cb_push_back(cb_dsw, 1);
        cb_push_back(cb_gt, 1);
        cb_push_back(cb_up, 1);
    }
}
"""

_DSWIGLU_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"

void kernel_main() {
    constexpr uint32_t cb_dsw = get_compile_time_arg_val(0);
    constexpr uint32_t cb_gt = get_compile_time_arg_val(1);
    constexpr uint32_t cb_up = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sg = get_compile_time_arg_val(3);
    constexpr uint32_t cb_dgt = get_compile_time_arg_val(4);
    constexpr uint32_t cb_dup = get_compile_time_arg_val(5);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) return;

    compute_kernel_hw_startup(cb_dsw, cb_gt, cb_dgt);
    reconfig_data_format_srca(cb_dsw);
    pack_reconfig_data_format(cb_dgt);

    constexpr uint32_t NEG_ONE_F32 = 0xBF800000u;
    constexpr uint32_t POS_ONE_F32 = 0x3F800000u;

    for (uint32_t i = 0; i < num_tiles; ++i) {
        cb_wait_front(cb_dsw, 1);
        cb_wait_front(cb_gt, 1);
        cb_wait_front(cb_up, 1);

        // Stage 1: sg = sigmoid(gt), d_up = dsw * gt * sg
        cb_reserve_back(cb_sg, 1);
        cb_reserve_back(cb_dup, 1);
        tile_regs_acquire();
        copy_init(cb_gt);
        copy_tile(cb_gt, 0, 0);
        sigmoid_tile_init();
        sigmoid_tile(0);
        copy_tile(cb_gt, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 1);
        copy_init(cb_dsw);
        copy_tile(cb_dsw, 0, 2);
        mul_binary_tile(2, 1, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sg);
        pack_tile(1, cb_dup);
        tile_regs_release();
        cb_push_back(cb_sg, 1);
        cb_push_back(cb_dup, 1);

        // Stage 2: d_gt = dsw * up * sg * (1 + gt * (1 - sg))
        cb_wait_front(cb_sg, 1);
        cb_reserve_back(cb_dgt, 1);
        tile_regs_acquire();
        copy_init(cb_sg);
        copy_tile(cb_sg, 0, 0);
        copy_tile(cb_sg, 0, 1);
        binop_with_scalar_tile_init();
        mul_unary_tile(1, NEG_ONE_F32);
        add_unary_tile(1, POS_ONE_F32);
        copy_init(cb_gt);
        copy_tile(cb_gt, 0, 2);
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 1);
        binop_with_scalar_tile_init();
        add_unary_tile(1, POS_ONE_F32);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        copy_init(cb_dsw);
        copy_tile(cb_dsw, 0, 1);
        copy_init(cb_up);
        copy_tile(cb_up, 0, 2);
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 1);
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_dgt);
        tile_regs_release();
        cb_pop_front(cb_sg, 1);
        cb_pop_front(cb_dsw, 1);
        cb_pop_front(cb_gt, 1);
        cb_pop_front(cb_up, 1);
        cb_push_back(cb_dgt, 1);
    }
}
"""

_DSWIGLU_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_dgt = get_compile_time_arg_val(0);
    constexpr uint32_t cb_dup = get_compile_time_arg_val(1);
    constexpr auto dgt_args = TensorAccessorArgs<2>();
    constexpr auto dup_args = TensorAccessorArgs<dgt_args.next_compile_time_args_offset()>();

    const uint32_t start_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) return;

    const uint32_t tb = get_tile_size(cb_dgt);
    const auto dgt_acc = TensorAccessor(dgt_args, get_common_arg_val<uint32_t>(0), tb);
    const auto dup_acc = TensorAccessor(dup_args, get_common_arg_val<uint32_t>(1), tb);

    for (uint32_t i = 0; i < num_tiles; ++i) {
        const uint32_t idx = start_tile + i;
        cb_wait_front(cb_dup, 1);
        noc_async_write_page(idx, dup_acc, get_read_ptr(cb_dup));
        noc_async_writes_flushed();
        cb_pop_front(cb_dup, 1);

        cb_wait_front(cb_dgt, 1);
        noc_async_write_page(idx, dgt_acc, get_read_ptr(cb_dgt));
        noc_async_writes_flushed();
        cb_pop_front(cb_dgt, 1);
    }
    noc_async_write_barrier();
}
"""


_RMS_BWD_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void bcast_fp32_row0_inplace(uint32_t l1_addr) {
    uint64_t* p = reinterpret_cast<uint64_t*>(l1_addr);
    for (uint32_t r = 1; r < 16u; ++r) {
        uint64_t* f0 = p + r * 8u;
        uint64_t* f1 = p + 128u + r * 8u;
        for (uint32_t k = 0; k < 8u; ++k) {
            f0[k] = p[k];
            f1[k] = p[128u + k];
        }
    }
    for (uint32_t r = 0; r < 16u; ++r) {
        uint64_t* f2 = p + 256u + r * 8u;
        uint64_t* f3 = p + 384u + r * 8u;
        for (uint32_t k = 0; k < 8u; ++k) {
            f2[k] = p[k];
            f3[k] = p[128u + k];
        }
    }
}

static FORCE_INLINE void bcast_fp32_col0_inplace(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    uint64_t* p64 = reinterpret_cast<uint64_t*>(l1_addr);
    for (uint32_t r = 0; r < 16u; ++r) {
        const uint32_t vt = p[r * 16u];
        const uint32_t vb = p[512u + r * 16u];
        const uint64_t vt64 = (uint64_t(vt) << 32) | uint64_t(vt);
        const uint64_t vb64 = (uint64_t(vb) << 32) | uint64_t(vb);
        uint64_t* f0 = p64 + r * 8u;
        uint64_t* f1 = p64 + 128u + r * 8u;
        uint64_t* f2 = p64 + 256u + r * 8u;
        uint64_t* f3 = p64 + 384u + r * 8u;
        for (uint32_t k = 0; k < 8u; ++k) {
            f0[k] = vt64;
            f1[k] = vt64;
            f2[k] = vb64;
            f3[k] = vb64;
        }
    }
}

void kernel_main() {
    constexpr uint32_t cb_d = get_compile_time_arg_val(0);
    constexpr uint32_t cb_xh = get_compile_time_arg_val(1);
    constexpr uint32_t cb_inv = get_compile_time_arg_val(2);
    constexpr uint32_t cb_gain = get_compile_time_arg_val(3);
    constexpr uint32_t W_t = get_compile_time_arg_val(4);
    constexpr uint32_t PRE_BCAST_GAIN = get_compile_time_arg_val(5);
    constexpr auto d_args = TensorAccessorArgs<6>();
    constexpr auto xh_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();
    constexpr auto inv_args = TensorAccessorArgs<xh_args.next_compile_time_args_offset()>();
    constexpr auto gain_args = TensorAccessorArgs<inv_args.next_compile_time_args_offset()>();
    constexpr uint32_t CHUNK = (W_t % 4u == 0u) ? 4u : ((W_t % 2u == 0u) ? 2u : 1u);

    const uint32_t start_tr = get_arg_val<uint32_t>(0);
    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    const uint32_t tb = get_tile_size(cb_d);
    const auto d_acc = TensorAccessor(d_args, get_common_arg_val<uint32_t>(0), tb);
    const auto xh_acc = TensorAccessor(xh_args, get_common_arg_val<uint32_t>(1), tb);
    const auto inv_acc = TensorAccessor(inv_args, get_common_arg_val<uint32_t>(2), tb);
    const auto gain_acc = TensorAccessor(gain_args, get_common_arg_val<uint32_t>(3), tb);

    for (uint32_t r = 0; r < num_tr; ++r) {
        const uint32_t tr = start_tr + r;
        const uint32_t base = tr * W_t;
        // Pass 1: chunk-4 pipelined stream of d, xhat, gain
        for (uint32_t c = 0; c < W_t; c += CHUNK) {
            const uint32_t n = (W_t - c < CHUNK) ? (W_t - c) : CHUNK;
            cb_reserve_back(cb_d, n);
            cb_reserve_back(cb_xh, n);
            cb_reserve_back(cb_gain, n);
            const uint32_t ld = get_write_ptr(cb_d);
            const uint32_t lxh = get_write_ptr(cb_xh);
            const uint32_t lg = get_write_ptr(cb_gain);
            for (uint32_t k = 0; k < n; ++k) {
                noc_async_read_page(base + c + k, d_acc, ld + k * tb);
                noc_async_read_page(base + c + k, xh_acc, lxh + k * tb);
                noc_async_read_page(c + k, gain_acc, lg + k * tb);
            }
            noc_async_read_barrier();
            if constexpr (PRE_BCAST_GAIN == 0) {
                for (uint32_t k = 0; k < n; ++k) bcast_fp32_row0_inplace(lg + k * tb);
            }
            cb_push_back(cb_d, n);
            cb_push_back(cb_xh, n);
            cb_push_back(cb_gain, n);
        }
        // Pass 2: read inv once per row-tile, then chunk-4 stream of d, xhat, gain
        cb_reserve_back(cb_inv, 1);
        uint32_t li = get_write_ptr(cb_inv);
        noc_async_read_page(tr, inv_acc, li);
        noc_async_read_barrier();
        bcast_fp32_col0_inplace(li);
        cb_push_back(cb_inv, 1);

        for (uint32_t c = 0; c < W_t; c += CHUNK) {
            const uint32_t n = (W_t - c < CHUNK) ? (W_t - c) : CHUNK;
            cb_reserve_back(cb_d, n);
            cb_reserve_back(cb_xh, n);
            cb_reserve_back(cb_gain, n);
            const uint32_t ld = get_write_ptr(cb_d);
            const uint32_t lxh = get_write_ptr(cb_xh);
            const uint32_t lg = get_write_ptr(cb_gain);
            for (uint32_t k = 0; k < n; ++k) {
                noc_async_read_page(base + c + k, d_acc, ld + k * tb);
                noc_async_read_page(base + c + k, xh_acc, lxh + k * tb);
                noc_async_read_page(c + k, gain_acc, lg + k * tb);
            }
            noc_async_read_barrier();
            if constexpr (PRE_BCAST_GAIN == 0) {
                for (uint32_t k = 0; k < n; ++k) bcast_fp32_row0_inplace(lg + k * tb);
            }
            cb_push_back(cb_d, n);
            cb_push_back(cb_xh, n);
            cb_push_back(cb_gain, n);
        }
    }
}
"""

_RMS_BWD_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

void kernel_main() {
    constexpr uint32_t cb_d = get_compile_time_arg_val(0);
    constexpr uint32_t cb_xh = get_compile_time_arg_val(1);
    constexpr uint32_t cb_inv = get_compile_time_arg_val(2);
    constexpr uint32_t cb_gain = get_compile_time_arg_val(3);
    constexpr uint32_t cb_hold = get_compile_time_arg_val(4);
    constexpr uint32_t cb_to_perm = get_compile_time_arg_val(5);
    constexpr uint32_t cb_from_perm = get_compile_time_arg_val(6);
    constexpr uint32_t cb_mean = get_compile_time_arg_val(7);
    constexpr uint32_t cb_out = get_compile_time_arg_val(8);
    constexpr uint32_t W_t = get_compile_time_arg_val(9);
    constexpr uint32_t INV_D_BITS = get_compile_time_arg_val(10);

    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    compute_kernel_hw_startup(cb_d, cb_xh, cb_out);
    reconfig_data_format_srca(cb_d);
    pack_reconfig_data_format(cb_out);

    for (uint32_t r = 0; r < num_tr; ++r) {
        // Pass 1: acc = sum_c (d * gain * xhat)
        for (uint32_t c = 0; c < W_t; ++c) {
            cb_wait_front(cb_d, 1);
            cb_wait_front(cb_xh, 1);
            cb_wait_front(cb_gain, 1);
            if (c > 0) cb_wait_front(cb_hold, 1);
            cb_reserve_back(cb_hold, 1);
            if (c == W_t - 1) cb_reserve_back(cb_to_perm, 1);
            tile_regs_acquire();
            copy_init(cb_d);
            copy_tile(cb_d, 0, 0);
            copy_init(cb_gain);
            copy_tile(cb_gain, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            copy_init(cb_xh);
            copy_tile(cb_xh, 0, 1);
            mul_binary_tile(0, 1, 0);
            if (c > 0) {
                copy_init(cb_hold);
                copy_tile(cb_hold, 0, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_hold);
            if (c == W_t - 1) pack_tile(0, cb_to_perm);
            tile_regs_release();
            cb_pop_front(cb_d, 1);
            cb_pop_front(cb_xh, 1);
            cb_pop_front(cb_gain, 1);
            if (c > 0) cb_pop_front(cb_hold, 1);
            cb_push_back(cb_hold, 1);
            if (c == W_t - 1) cb_push_back(cb_to_perm, 1);
        }

        // 5-step butterfly sum -> mean = sum * (1/D)
        for (uint32_t step = 0; step < 5; ++step) {
            cb_wait_front(cb_hold, 1);
            cb_wait_front(cb_from_perm, 1);
            tile_regs_acquire();
            copy_init(cb_hold);
            copy_tile(cb_hold, 0, 0);
            copy_init(cb_from_perm);
            copy_tile(cb_from_perm, 0, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            if (step == 4) {
                binop_with_scalar_tile_init();
                mul_unary_tile(0, INV_D_BITS);
            }
            tile_regs_commit();
            tile_regs_wait();
            if (step < 4) {
                cb_reserve_back(cb_hold, 1);
                cb_reserve_back(cb_to_perm, 1);
                pack_tile(0, cb_hold);
                pack_tile(0, cb_to_perm);
                tile_regs_release();
                cb_pop_front(cb_hold, 1);
                cb_pop_front(cb_from_perm, 1);
                cb_push_back(cb_hold, 1);
                cb_push_back(cb_to_perm, 1);
            } else {
                cb_reserve_back(cb_mean, 1);
                pack_tile(0, cb_mean);
                tile_regs_release();
                cb_pop_front(cb_hold, 1);
                cb_pop_front(cb_from_perm, 1);
                cb_push_back(cb_mean, 1);
            }
        }

        // Pass 2: out = (d * gain - xhat * mean) * inv
        cb_wait_front(cb_mean, 1);
        cb_wait_front(cb_inv, 1);
        for (uint32_t c = 0; c < W_t; ++c) {
            cb_wait_front(cb_d, 1);
            cb_wait_front(cb_xh, 1);
            cb_wait_front(cb_gain, 1);
            cb_reserve_back(cb_out, 1);
            tile_regs_acquire();
            copy_init(cb_d);
            copy_tile(cb_d, 0, 0);
            copy_init(cb_gain);
            copy_tile(cb_gain, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);  // reg0 = dn
            copy_init(cb_xh);
            copy_tile(cb_xh, 0, 1);
            copy_init(cb_mean);
            copy_tile(cb_mean, 0, 2);
            mul_binary_tile(1, 2, 1);  // reg1 = xhat * mean
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);  // reg0 = dn - xhat * mean
            copy_init(cb_inv);
            copy_tile(cb_inv, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);  // reg0 = (dn - xhat * mean) * inv
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            cb_pop_front(cb_d, 1);
            cb_pop_front(cb_xh, 1);
            cb_pop_front(cb_gain, 1);
            cb_push_back(cb_out, 1);
        }
        cb_pop_front(cb_mean, 1);
        cb_pop_front(cb_inv, 1);
    }
}
"""

_RMS_BWD_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void xor_perm_fp32_tile(uint32_t src_l1, uint32_t dst_l1, uint32_t stride) {
    if (stride == 16u) {
        const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
        uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
        for (uint32_t i = 0; i < 128u; ++i) {
            d[i] = s[128u + i];
            d[128u + i] = s[i];
            d[256u + i] = s[384u + i];
            d[384u + i] = s[256u + i];
        }
    } else if (stride >= 2u) {
        const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
        uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
        const uint32_t s64 = stride >> 1;
        for (uint32_t r = 0; r < 64u; ++r) {
            const uint64_t* sr = s + r * 8u;
            uint64_t* dr = d + r * 8u;
            for (uint32_t c = 0; c < 8u; ++c) dr[c] = sr[c ^ s64];
        }
    } else {
        const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
        uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
        for (uint32_t i = 0; i < 512u; ++i) {
            const uint64_t v = s[i];
            d[i] = (v >> 32) | (v << 32);
        }
    }
}

void kernel_main() {
    constexpr uint32_t cb_to_perm = get_compile_time_arg_val(0);
    constexpr uint32_t cb_from_perm = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t W_t = get_compile_time_arg_val(3);
    constexpr auto out_args = TensorAccessorArgs<4>();

    const uint32_t start_tr = get_arg_val<uint32_t>(0);
    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    const uint32_t tb = get_tile_size(cb_out);
    const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0), tb);
    static constexpr uint32_t STRIDES[5] = {16u, 8u, 4u, 2u, 1u};

    for (uint32_t r = 0; r < num_tr; ++r) {
        for (uint32_t s = 0; s < 5u; ++s) {
            cb_wait_front(cb_to_perm, 1);
            cb_reserve_back(cb_from_perm, 1);
            xor_perm_fp32_tile(get_read_ptr(cb_to_perm), get_write_ptr(cb_from_perm), STRIDES[s]);
            cb_pop_front(cb_to_perm, 1);
            cb_push_back(cb_from_perm, 1);
        }
        const uint32_t base = (start_tr + r) * W_t;
        constexpr uint32_t CHUNK = (W_t % 4u == 0u) ? 4u : ((W_t % 2u == 0u) ? 2u : 1u);
        for (uint32_t c = 0; c < W_t; c += CHUNK) {
            const uint32_t n = (W_t - c < CHUNK) ? (W_t - c) : CHUNK;
            cb_wait_front(cb_out, n);
            const uint32_t lo = get_read_ptr(cb_out);
            for (uint32_t k = 0; k < n; ++k) {
                noc_async_write_page(base + c + k, out_acc, lo + k * tb);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, n);
        }
    }
    noc_async_write_barrier();
}
"""

_ROPE_HALF_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void copy_f02_from_f13_xor(uint32_t src_l1, uint32_t dst_l1, uint64_t sign_mask) {
    const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
    uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
    for (uint32_t i = 0; i < 128u; ++i) {
        d[i] = s[128u + i] ^ sign_mask;
        d[256u + i] = s[384u + i] ^ sign_mask;
    }
}

static FORCE_INLINE void copy_f13_from_f02_xor(uint32_t src_l1, uint32_t dst_l1, uint64_t sign_mask) {
    const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
    uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
    for (uint32_t i = 0; i < 128u; ++i) {
        d[128u + i] = s[i] ^ sign_mask;
        d[384u + i] = s[256u + i] ^ sign_mask;
    }
}

static FORCE_INLINE void copy_f02_from_f02_xor(uint32_t src_l1, uint32_t dst_l1, uint64_t sign_mask) {
    const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
    uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
    for (uint32_t i = 0; i < 128u; ++i) {
        d[i] = s[i] ^ sign_mask;
        d[256u + i] = s[256u + i] ^ sign_mask;
    }
}

static FORCE_INLINE void copy_f13_from_f13_xor(uint32_t src_l1, uint32_t dst_l1, uint64_t sign_mask) {
    const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
    uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
    for (uint32_t i = 0; i < 128u; ++i) {
        d[128u + i] = s[128u + i] ^ sign_mask;
        d[384u + i] = s[384u + i] ^ sign_mask;
    }
}

static FORCE_INLINE void zero_tile_l1(uint32_t dst_l1) {
    uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
    for (uint32_t i = 0; i < 512u; ++i) d[i] = 0ULL;
}

void kernel_main() {
    constexpr uint32_t cb_t = get_compile_time_arg_val(0);
    constexpr uint32_t cb_tj = get_compile_time_arg_val(1);
    constexpr uint32_t cb_cos = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sin = get_compile_time_arg_val(3);
    constexpr uint32_t ADJOINT = get_compile_time_arg_val(4);
    constexpr auto t_args = TensorAccessorArgs<5>();
    constexpr auto cos_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();

    const uint32_t start_tr = get_arg_val<uint32_t>(0);
    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    const uint32_t tb = get_tile_size(cb_t);
    const auto t_acc = TensorAccessor(t_args, get_common_arg_val<uint32_t>(0), tb);
    const auto cos_acc = TensorAccessor(cos_args, get_common_arg_val<uint32_t>(1), tb);
    const auto sin_acc = TensorAccessor(sin_args, get_common_arg_val<uint32_t>(2), tb);
    const uint32_t S_T = get_common_arg_val<uint32_t>(3);

    constexpr uint32_t HD_T = 4u;
    constexpr uint64_t SIGN_FLIP = 0x8000000080000000ULL;
    constexpr uint64_t SIGN_LO = (ADJOINT != 0u) ? 0ULL : SIGN_FLIP;
    constexpr uint64_t SIGN_HI = (ADJOINT != 0u) ? SIGN_FLIP : 0ULL;

    for (uint32_t r = 0; r < num_tr; ++r) {
        const uint32_t tr = start_tr + r;
        const uint32_t st = tr % S_T;
        const uint32_t t_base = tr * HD_T;
        const uint32_t cs_base = st * HD_T;

        cb_reserve_back(cb_t, HD_T);
        cb_reserve_back(cb_tj, HD_T);
        cb_reserve_back(cb_cos, HD_T);
        cb_reserve_back(cb_sin, HD_T);
        const uint32_t lt = get_write_ptr(cb_t);
        const uint32_t lj = get_write_ptr(cb_tj);
        const uint32_t lc = get_write_ptr(cb_cos);
        const uint32_t ls = get_write_ptr(cb_sin);
        for (uint32_t d = 0; d < HD_T; ++d) {
            noc_async_read_page(t_base + d, t_acc, lt + d * tb);
            noc_async_read_page(cs_base + d, cos_acc, lc + d * tb);
            noc_async_read_page(cs_base + d, sin_acc, ls + d * tb);
        }
        noc_async_read_barrier();

        // Exact 16x16 face permutation for HDIM=128, ROT=96, HALF=48:
        // T0.F0/F2 (0..15)  <- T1.F1/F3 (48..63) ^ SIGN_LO
        // T0.F1/F3 (16..31) <- T2.F0/F2 (64..79) ^ SIGN_LO
        // T1.F0/F2 (32..47) <- T2.F1/F3 (80..95) ^ SIGN_LO
        // T1.F1/F3 (48..63) <- T0.F0/F2 (0..15)  ^ SIGN_HI
        // T2.F0/F2 (64..79) <- T0.F1/F3 (16..31) ^ SIGN_HI
        // T2.F1/F3 (80..95) <- T1.F0/F2 (32..47) ^ SIGN_HI
        // T3 (96..127)      <- 0
        copy_f02_from_f13_xor(lt + 1u * tb, lj + 0u * tb, SIGN_LO);
        copy_f13_from_f02_xor(lt + 2u * tb, lj + 0u * tb, SIGN_LO);
        copy_f02_from_f13_xor(lt + 2u * tb, lj + 1u * tb, SIGN_LO);
        copy_f13_from_f02_xor(lt + 0u * tb, lj + 1u * tb, SIGN_HI);
        copy_f02_from_f13_xor(lt + 0u * tb, lj + 2u * tb, SIGN_HI);
        copy_f13_from_f02_xor(lt + 1u * tb, lj + 2u * tb, SIGN_HI);
        zero_tile_l1(lj + 3u * tb);

        cb_push_back(cb_t, HD_T);
        cb_push_back(cb_tj, HD_T);
        cb_push_back(cb_cos, HD_T);
        cb_push_back(cb_sin, HD_T);
    }
}
"""

_ROPE_HALF_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"

void kernel_main() {
    constexpr uint32_t cb_t = get_compile_time_arg_val(0);
    constexpr uint32_t cb_tj = get_compile_time_arg_val(1);
    constexpr uint32_t cb_cos = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sin = get_compile_time_arg_val(3);
    constexpr uint32_t cb_out = get_compile_time_arg_val(4);
    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    constexpr uint32_t HD_T = 4u;
    compute_kernel_hw_startup(cb_t, cb_cos, cb_out);
    reconfig_data_format_srca(cb_t);
    pack_reconfig_data_format(cb_out);

    for (uint32_t r = 0; r < num_tr; ++r) {
        cb_wait_front(cb_t, HD_T);
        cb_wait_front(cb_tj, HD_T);
        cb_wait_front(cb_cos, HD_T);
        cb_wait_front(cb_sin, HD_T);
        cb_reserve_back(cb_out, HD_T);
        for (uint32_t d = 0; d < HD_T; ++d) {
            tile_regs_acquire();
            copy_init(cb_t);
            copy_tile(cb_t, d, 0);
            copy_init(cb_cos);
            copy_tile(cb_cos, d, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            copy_init(cb_tj);
            copy_tile(cb_tj, d, 1);
            copy_init(cb_sin);
            copy_tile(cb_sin, d, 2);
            mul_binary_tile(1, 2, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
        }
        cb_pop_front(cb_t, HD_T);
        cb_pop_front(cb_tj, HD_T);
        cb_pop_front(cb_cos, HD_T);
        cb_pop_front(cb_sin, HD_T);
        cb_push_back(cb_out, HD_T);
    }
}
"""

_ROPE_HALF_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr auto out_args = TensorAccessorArgs<1>();
    const uint32_t start_tr = get_arg_val<uint32_t>(0);
    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    constexpr uint32_t HD_T = 4u;
    const uint32_t tb = get_tile_size(cb_out);
    const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0), tb);

    for (uint32_t r = 0; r < num_tr; ++r) {
        const uint32_t base = (start_tr + r) * HD_T;
        cb_wait_front(cb_out, HD_T);
        const uint32_t lo = get_read_ptr(cb_out);
        for (uint32_t d = 0; d < HD_T; ++d) {
            noc_async_write_page(base + d, out_acc, lo + d * tb);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, HD_T);
    }
    noc_async_write_barrier();
}
"""

_SOFTMAX_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void mask_tail_cols_fp32_tile(uint32_t tile_l1, uint32_t valid_in_last, uint32_t neg_inf_bits) {
    uint32_t* p = reinterpret_cast<uint32_t*>(tile_l1);
    for (uint32_t cc = valid_in_last; cc < 32u; ++cc) {
        if (cc < 16u) {
            for (uint32_t rr = 0; rr < 16u; ++rr) {
                p[rr * 16u + cc] = neg_inf_bits;
                p[512u + rr * 16u + cc] = neg_inf_bits;
            }
        } else {
            const uint32_t c2 = cc - 16u;
            for (uint32_t rr = 0; rr < 16u; ++rr) {
                p[256u + rr * 16u + c2] = neg_inf_bits;
                p[768u + rr * 16u + c2] = neg_inf_bits;
            }
        }
    }
}

void kernel_main() {
    constexpr uint32_t cb_s = get_compile_time_arg_val(0);
    constexpr uint32_t W_t = get_compile_time_arg_val(1);
    constexpr uint32_t PIN_S = get_compile_time_arg_val(2);
    constexpr uint32_t VALID_IN_LAST = get_compile_time_arg_val(3);
    constexpr uint32_t NEG_INF_BITS = get_compile_time_arg_val(4);
    constexpr auto s_args = TensorAccessorArgs<5>();

    const uint32_t start_tr = get_arg_val<uint32_t>(0);
    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    const uint32_t tb = get_tile_size(cb_s);
    const auto s_acc = TensorAccessor(s_args, get_common_arg_val<uint32_t>(0), tb);

    for (uint32_t r = 0; r < num_tr; ++r) {
        const uint32_t base = (start_tr + r) * W_t;
        if constexpr (PIN_S != 0) {
            cb_reserve_back(cb_s, W_t);
            const uint32_t ls = get_write_ptr(cb_s);
            for (uint32_t c = 0; c < W_t; ++c) {
                noc_async_read_page(base + c, s_acc, ls + c * tb);
            }
            noc_async_read_barrier();
            if constexpr (VALID_IN_LAST > 0u) {
                mask_tail_cols_fp32_tile(ls + (W_t - 1u) * tb, VALID_IN_LAST, NEG_INF_BITS);
            }
            cb_push_back(cb_s, W_t);
        } else {
            for (uint32_t pass = 0; pass < 3u; ++pass) {
                for (uint32_t c = 0; c < W_t; ++c) {
                    cb_reserve_back(cb_s, 1);
                    const uint32_t lw = get_write_ptr(cb_s);
                    noc_async_read_page(base + c, s_acc, lw);
                    noc_async_read_barrier();
                    if constexpr (VALID_IN_LAST > 0u) {
                        if (c == W_t - 1u) mask_tail_cols_fp32_tile(lw, VALID_IN_LAST, NEG_INF_BITS);
                    }
                    cb_push_back(cb_s, 1);
                }
            }
        }
    }
}
"""

_SPLIT_HEADS_HILO_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t CHUNK = get_compile_time_arg_val(1);
    constexpr uint32_t H_t = get_compile_time_arg_val(2);
    constexpr uint32_t N_HEADS = get_compile_time_arg_val(3);
    constexpr auto in_args = TensorAccessorArgs<4>();
    constexpr auto do_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr uint32_t W_T = N_HEADS * 4u;

    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t n_tiles = get_arg_val<uint32_t>(1);
    if (n_tiles == 0) return;

    const uint32_t tb = get_tile_size(cb_in);
    const auto in_acc = TensorAccessor(in_args, get_common_arg_val<uint32_t>(0), tb);
    const auto do_acc = TensorAccessor(do_args, get_common_arg_val<uint32_t>(1), tb);

    for (uint32_t i = 0; i < n_tiles; i += CHUNK) {
        const uint32_t n = (n_tiles - i < CHUNK) ? (n_tiles - i) : CHUNK;
        cb_reserve_back(cb_in, n);
        const uint32_t l1 = get_write_ptr(cb_in);
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t dst_idx = start + i + k;
            const uint32_t c = dst_idx & 3u;
            const uint32_t tmp = dst_idx >> 2;
            const uint32_t h = tmp / H_t;
            const uint32_t ht = tmp - h * H_t;
            const uint32_t src_idx = ht * W_T + h * 4u + c;
            noc_async_read_page(src_idx, in_acc, l1 + k * tb);
        }
        noc_async_read_barrier();
        for (uint32_t k = 0; k < n; ++k) {
            noc_async_write_page(start + i + k, do_acc, l1 + k * tb);
        }
        noc_async_writes_flushed();
        cb_push_back(cb_in, n);
    }
    noc_async_write_barrier();
}
"""

_MERGE_QKV_HILO_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t CHUNK = get_compile_time_arg_val(1);
    constexpr uint32_t H_t = get_compile_time_arg_val(2);
    constexpr uint32_t N_HEADS = get_compile_time_arg_val(3);
    constexpr auto q_args = TensorAccessorArgs<4>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr uint32_t PART_T = N_HEADS * 4u;
    constexpr uint32_t W_T = 3u * PART_T;

    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t n_tiles = get_arg_val<uint32_t>(1);
    if (n_tiles == 0) return;

    const uint32_t tb = get_tile_size(cb_in);
    const auto q_acc = TensorAccessor(q_args, get_common_arg_val<uint32_t>(0), tb);
    const auto k_acc = TensorAccessor(k_args, get_common_arg_val<uint32_t>(1), tb);
    const auto v_acc = TensorAccessor(v_args, get_common_arg_val<uint32_t>(2), tb);

    for (uint32_t i = 0; i < n_tiles; i += CHUNK) {
        const uint32_t n = (n_tiles - i < CHUNK) ? (n_tiles - i) : CHUNK;
        cb_reserve_back(cb_in, n);
        const uint32_t l1 = get_write_ptr(cb_in);
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t dst_idx = start + i + k;
            const uint32_t ht = dst_idx / W_T;
            const uint32_t col = dst_idx - ht * W_T;
            uint32_t part = 0u;
            uint32_t rem = col;
            if (rem >= 2u * PART_T) {
                part = 2u;
                rem -= 2u * PART_T;
            } else if (rem >= PART_T) {
                part = 1u;
                rem -= PART_T;
            }
            const uint32_t h = rem >> 2;
            const uint32_t c = rem & 3u;
            const uint32_t src_idx = (h * H_t + ht) * 4u + c;
            if (part == 0u) {
                noc_async_read_page(src_idx, q_acc, l1 + k * tb);
            } else if (part == 1u) {
                noc_async_read_page(src_idx, k_acc, l1 + k * tb);
            } else {
                noc_async_read_page(src_idx, v_acc, l1 + k * tb);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_in, n);
    }
}
"""

_SOFTMAX_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"

void kernel_main() {
    constexpr uint32_t cb_s = get_compile_time_arg_val(0);
    constexpr uint32_t cb_hold = get_compile_time_arg_val(1);
    constexpr uint32_t cb_to_perm = get_compile_time_arg_val(2);
    constexpr uint32_t cb_from_perm = get_compile_time_arg_val(3);
    constexpr uint32_t cb_rmax = get_compile_time_arg_val(4);
    constexpr uint32_t cb_rmax_out = get_compile_time_arg_val(5);
    constexpr uint32_t cb_inv_z = get_compile_time_arg_val(6);
    constexpr uint32_t cb_p_out = get_compile_time_arg_val(7);
    constexpr uint32_t W_t = get_compile_time_arg_val(8);
    constexpr uint32_t PIN_S = get_compile_time_arg_val(9);

    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    compute_kernel_hw_startup(cb_s, cb_hold, cb_p_out);
    reconfig_data_format_srca(cb_s);
    pack_reconfig_data_format(cb_p_out);

    for (uint32_t r = 0; r < num_tr; ++r) {
        if constexpr (PIN_S != 0) cb_wait_front(cb_s, W_t);

        // Pass 1: exact row max across W_t tiles
        for (uint32_t c = 0; c < W_t; ++c) {
            if constexpr (PIN_S == 0) cb_wait_front(cb_s, 1);
            if (c > 0) cb_wait_front(cb_hold, 1);
            cb_reserve_back(cb_hold, 1);
            if (c == W_t - 1) cb_reserve_back(cb_to_perm, 1);
            tile_regs_acquire();
            copy_init(cb_s);
            copy_tile(cb_s, (PIN_S != 0) ? c : 0u, 0);
            if (c > 0) {
                copy_init(cb_hold);
                copy_tile(cb_hold, 0, 1);
                binary_max_tile_init();
                binary_max_tile(0, 1, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_hold);
            if (c == W_t - 1) pack_tile(0, cb_to_perm);
            tile_regs_release();
            if constexpr (PIN_S == 0) cb_pop_front(cb_s, 1);
            if (c > 0) cb_pop_front(cb_hold, 1);
            cb_push_back(cb_hold, 1);
            if (c == W_t - 1) cb_push_back(cb_to_perm, 1);
        }
        for (uint32_t step = 0; step < 5u; ++step) {
            cb_wait_front(cb_hold, 1);
            cb_wait_front(cb_from_perm, 1);
            tile_regs_acquire();
            copy_init(cb_hold);
            copy_tile(cb_hold, 0, 0);
            copy_init(cb_from_perm);
            copy_tile(cb_from_perm, 0, 1);
            binary_max_tile_init();
            binary_max_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            if (step < 4u) {
                cb_reserve_back(cb_hold, 1);
                cb_reserve_back(cb_to_perm, 1);
                pack_tile(0, cb_hold);
                pack_tile(0, cb_to_perm);
                tile_regs_release();
                cb_pop_front(cb_hold, 1);
                cb_pop_front(cb_from_perm, 1);
                cb_push_back(cb_hold, 1);
                cb_push_back(cb_to_perm, 1);
            } else {
                cb_reserve_back(cb_rmax, 1);
                cb_reserve_back(cb_rmax_out, 1);
                pack_tile(0, cb_rmax);
                pack_tile(0, cb_rmax_out);
                tile_regs_release();
                cb_pop_front(cb_hold, 1);
                cb_pop_front(cb_from_perm, 1);
                cb_push_back(cb_rmax, 1);
                cb_push_back(cb_rmax_out, 1);
            }
        }

        // Pass 2: Z = sum_c exp(s - rmax) -> 1/Z
        cb_wait_front(cb_rmax, 1);
        if constexpr (PIN_S != 0) cb_reserve_back(cb_exp, W_t);
        for (uint32_t c = 0; c < W_t; ++c) {
            if constexpr (PIN_S == 0) cb_wait_front(cb_s, 1);
            if (c > 0) cb_wait_front(cb_hold, 1);
            cb_reserve_back(cb_hold, 1);
            if (c == W_t - 1) cb_reserve_back(cb_to_perm, 1);
            tile_regs_acquire();
            copy_init(cb_s);
            copy_tile(cb_s, (PIN_S != 0) ? c : 0u, 0);
            copy_init(cb_rmax);
            copy_tile(cb_rmax, 0, 1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            exp_tile_init<false>();
            exp_tile<false>(0);
            if (c > 0) {
                copy_init(cb_hold);
                copy_tile(cb_hold, 0, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 1);
                tile_regs_commit();
                tile_regs_wait();
                if constexpr (PIN_S != 0) pack_tile(0, cb_exp);
                pack_tile(1, cb_hold);
                if (c == W_t - 1) pack_tile(1, cb_to_perm);
            } else {
                tile_regs_commit();
                tile_regs_wait();
                if constexpr (PIN_S != 0) pack_tile(0, cb_exp);
                pack_tile(0, cb_hold);
                if (c == W_t - 1) pack_tile(0, cb_to_perm);
            }
            tile_regs_release();
            if constexpr (PIN_S == 0) cb_pop_front(cb_s, 1);
            if (c > 0) cb_pop_front(cb_hold, 1);
            cb_push_back(cb_hold, 1);
            if (c == W_t - 1) cb_push_back(cb_to_perm, 1);
        }
        if constexpr (PIN_S != 0) {
            cb_push_back(cb_exp, W_t);
            cb_pop_front(cb_s, W_t);
        }
        for (uint32_t step = 0; step < 5u; ++step) {
            cb_wait_front(cb_hold, 1);
            cb_wait_front(cb_from_perm, 1);
            tile_regs_acquire();
            copy_init(cb_hold);
            copy_tile(cb_hold, 0, 0);
            copy_init(cb_from_perm);
            copy_tile(cb_from_perm, 0, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            if (step == 4u) {
                recip_tile_init();
                recip_tile(0);
            }
            tile_regs_commit();
            tile_regs_wait();
            if (step < 4u) {
                cb_reserve_back(cb_hold, 1);
                cb_reserve_back(cb_to_perm, 1);
                pack_tile(0, cb_hold);
                pack_tile(0, cb_to_perm);
                tile_regs_release();
                cb_pop_front(cb_hold, 1);
                cb_pop_front(cb_from_perm, 1);
                cb_push_back(cb_hold, 1);
                cb_push_back(cb_to_perm, 1);
            } else {
                cb_reserve_back(cb_inv_z, 1);
                pack_tile(0, cb_inv_z);
                tile_regs_release();
                cb_pop_front(cb_hold, 1);
                cb_pop_front(cb_from_perm, 1);
                cb_push_back(cb_inv_z, 1);
            }
        }

        // Pass 3: P = exp(s - rmax) * inv_z
        cb_wait_front(cb_inv_z, 1);
        for (uint32_t c = 0; c < W_t; ++c) {
            if constexpr (PIN_S == 0) cb_wait_front(cb_s, 1);
            cb_reserve_back(cb_p_out, 1);
            tile_regs_acquire();
            copy_init(cb_s);
            copy_tile(cb_s, (PIN_S != 0) ? c : 0u, 0);
            copy_init(cb_rmax);
            copy_tile(cb_rmax, 0, 1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            exp_tile_init<false>();
            exp_tile<false>(0);
            copy_init(cb_inv_z);
            copy_tile(cb_inv_z, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_p_out);
            tile_regs_release();
            if constexpr (PIN_S == 0) cb_pop_front(cb_s, 1);
            cb_push_back(cb_p_out, 1);
        }
        cb_pop_front(cb_rmax, 1);
        cb_pop_front(cb_inv_z, 1);
        if constexpr (PIN_S != 0) cb_pop_front(cb_s, W_t);
    }
}
"""

_SOFTMAX_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void xor_perm_fp32_tile(uint32_t src_l1, uint32_t dst_l1, uint32_t stride) {
    if (stride == 16u) {
        const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
        uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
        for (uint32_t i = 0; i < 128u; ++i) {
            d[i] = s[128u + i];
            d[128u + i] = s[i];
            d[256u + i] = s[384u + i];
            d[384u + i] = s[256u + i];
        }
    } else if (stride >= 2u) {
        const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
        uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
        const uint32_t s64 = stride >> 1;
        for (uint32_t r = 0; r < 64u; ++r) {
            const uint64_t* sr = s + r * 8u;
            uint64_t* dr = d + r * 8u;
            for (uint32_t c = 0; c < 8u; ++c) dr[c] = sr[c ^ s64];
        }
    } else {
        const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
        uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
        for (uint32_t i = 0; i < 512u; ++i) {
            const uint64_t v = s[i];
            d[i] = (v >> 32) | (v << 32);
        }
    }
}

void kernel_main() {
    constexpr uint32_t cb_to_perm = get_compile_time_arg_val(0);
    constexpr uint32_t cb_from_perm = get_compile_time_arg_val(1);
    constexpr uint32_t cb_rmax_out = get_compile_time_arg_val(2);
    constexpr uint32_t cb_p_out = get_compile_time_arg_val(3);
    constexpr uint32_t W_t = get_compile_time_arg_val(4);
    constexpr auto p_args = TensorAccessorArgs<5>();
    constexpr auto rmax_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();

    const uint32_t start_tr = get_arg_val<uint32_t>(0);
    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    const uint32_t tb = get_tile_size(cb_p_out);
    const auto p_acc = TensorAccessor(p_args, get_common_arg_val<uint32_t>(0), tb);
    const auto rmax_acc = TensorAccessor(rmax_args, get_common_arg_val<uint32_t>(1), tb);
    static constexpr uint32_t STRIDES[5] = {16u, 8u, 4u, 2u, 1u};

    for (uint32_t r = 0; r < num_tr; ++r) {
        const uint32_t tr = start_tr + r;
        // Butterfly 1: row max
        for (uint32_t s = 0; s < 5u; ++s) {
            cb_wait_front(cb_to_perm, 1);
            cb_reserve_back(cb_from_perm, 1);
            xor_perm_fp32_tile(get_read_ptr(cb_to_perm), get_write_ptr(cb_from_perm), STRIDES[s]);
            cb_pop_front(cb_to_perm, 1);
            cb_push_back(cb_from_perm, 1);
        }
        cb_wait_front(cb_rmax_out, 1);
        noc_async_write_page(tr, rmax_acc, get_read_ptr(cb_rmax_out));
        noc_async_writes_flushed();
        cb_pop_front(cb_rmax_out, 1);

        // Butterfly 2: exp sum Z
        for (uint32_t s = 0; s < 5u; ++s) {
            cb_wait_front(cb_to_perm, 1);
            cb_reserve_back(cb_from_perm, 1);
            xor_perm_fp32_tile(get_read_ptr(cb_to_perm), get_write_ptr(cb_from_perm), STRIDES[s]);
            cb_pop_front(cb_to_perm, 1);
            cb_push_back(cb_from_perm, 1);
        }

        // Write P tiles in chunk-4 pipelined batches
        const uint32_t base = tr * W_t;
        constexpr uint32_t CHUNK = (W_t % 4u == 0u) ? 4u : ((W_t % 2u == 0u) ? 2u : 1u);
        for (uint32_t c = 0; c < W_t; c += CHUNK) {
            const uint32_t n = (W_t - c < CHUNK) ? (W_t - c) : CHUNK;
            cb_wait_front(cb_p_out, n);
            const uint32_t lp = get_read_ptr(cb_p_out);
            for (uint32_t k = 0; k < n; ++k) {
                noc_async_write_page(base + c + k, p_acc, lp + k * tb);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_p_out, n);
        }
    }
    noc_async_write_barrier();
}
"""

_ADAM_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_p = get_compile_time_arg_val(0);
    constexpr uint32_t cb_m = get_compile_time_arg_val(1);
    constexpr uint32_t cb_v = get_compile_time_arg_val(2);
    constexpr uint32_t cb_g = get_compile_time_arg_val(3);
    constexpr auto p_args = TensorAccessorArgs<4>();
    constexpr auto m_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();

    const uint32_t start_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) return;

    const uint32_t tb = get_tile_size(cb_p);
    const auto p_acc = TensorAccessor(p_args, get_common_arg_val<uint32_t>(0), tb);
    const auto m_acc = TensorAccessor(m_args, get_common_arg_val<uint32_t>(1), tb);
    const auto v_acc = TensorAccessor(v_args, get_common_arg_val<uint32_t>(2), tb);
    const auto g_acc = TensorAccessor(g_args, get_common_arg_val<uint32_t>(3), tb);

    for (uint32_t i = 0; i < num_tiles; ++i) {
        const uint32_t tid = start_tile + i;
        cb_reserve_back(cb_p, 1);
        cb_reserve_back(cb_m, 1);
        cb_reserve_back(cb_v, 1);
        cb_reserve_back(cb_g, 1);
        noc_async_read_page(tid, p_acc, get_write_ptr(cb_p));
        noc_async_read_page(tid, m_acc, get_write_ptr(cb_m));
        noc_async_read_page(tid, v_acc, get_write_ptr(cb_v));
        noc_async_read_page(tid, g_acc, get_write_ptr(cb_g));
        noc_async_read_barrier();
        cb_push_back(cb_p, 1);
        cb_push_back(cb_m, 1);
        cb_push_back(cb_v, 1);
        cb_push_back(cb_g, 1);
    }
}
"""

_ADAM_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/recip.h"

void kernel_main() {
    constexpr uint32_t cb_p = get_compile_time_arg_val(0);
    constexpr uint32_t cb_m = get_compile_time_arg_val(1);
    constexpr uint32_t cb_v = get_compile_time_arg_val(2);
    constexpr uint32_t cb_g = get_compile_time_arg_val(3);
    constexpr uint32_t cb_mtmp = get_compile_time_arg_val(4);
    constexpr uint32_t cb_vtmp = get_compile_time_arg_val(5);
    constexpr uint32_t cb_p_out = get_compile_time_arg_val(6);
    constexpr uint32_t cb_m_out = get_compile_time_arg_val(7);
    constexpr uint32_t cb_v_out = get_compile_time_arg_val(8);
    constexpr uint32_t cb_p_bf16 = get_compile_time_arg_val(9);
    constexpr uint32_t B1_BITS = get_compile_time_arg_val(10);
    constexpr uint32_t ONE_M_B1_BITS = get_compile_time_arg_val(11);
    constexpr uint32_t B2_BITS = get_compile_time_arg_val(12);
    constexpr uint32_t ONE_M_B2_BITS = get_compile_time_arg_val(13);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(14);

    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    const uint32_t inv_c2_bits = get_arg_val<uint32_t>(2);
    const uint32_t lr_over_c1_bits = get_arg_val<uint32_t>(3);
    if (num_tiles == 0) return;

    compute_kernel_hw_startup(cb_p, cb_m, cb_p_out);
    reconfig_data_format_srca(cb_p);

    for (uint32_t i = 0; i < num_tiles; ++i) {
        cb_wait_front(cb_p, 1);
        cb_wait_front(cb_m, 1);
        cb_wait_front(cb_v, 1);
        cb_wait_front(cb_g, 1);
        cb_reserve_back(cb_m_out, 1);
        cb_reserve_back(cb_v_out, 1);
        cb_reserve_back(cb_mtmp, 1);
        cb_reserve_back(cb_vtmp, 1);

        // Batch 1: m_new = b1*m + (1-b1)*g; v_new = b2*v + (1-b2)*g^2
        pack_reconfig_data_format(cb_m_out);
        tile_regs_acquire();
        copy_init(cb_m);
        copy_tile(cb_m, 0, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, B1_BITS);
        copy_init(cb_g);
        copy_tile(cb_g, 0, 1);
        binop_with_scalar_tile_init();
        mul_unary_tile(1, ONE_M_B1_BITS);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);

        copy_init(cb_v);
        copy_tile(cb_v, 0, 1);
        binop_with_scalar_tile_init();
        mul_unary_tile(1, B2_BITS);
        copy_init(cb_g);
        copy_tile(cb_g, 0, 2);
        mul_binary_tile_init();
        mul_binary_tile(2, 2, 2);
        binop_with_scalar_tile_init();
        mul_unary_tile(2, ONE_M_B2_BITS);
        add_binary_tile_init();
        add_binary_tile(1, 2, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_m_out);
        pack_tile(0, cb_mtmp);
        pack_tile(1, cb_v_out);
        pack_tile(1, cb_vtmp);
        tile_regs_release();

        cb_pop_front(cb_m, 1);
        cb_pop_front(cb_v, 1);
        cb_pop_front(cb_g, 1);
        cb_push_back(cb_m_out, 1);
        cb_push_back(cb_v_out, 1);
        cb_push_back(cb_mtmp, 1);
        cb_push_back(cb_vtmp, 1);

        // Batch 2: p_new = p - (lr/c1)*m_new / (sqrt(v_new/c2) + eps) -> FP32 + BF16
        cb_wait_front(cb_mtmp, 1);
        cb_wait_front(cb_vtmp, 1);
        cb_reserve_back(cb_p_out, 1);
        cb_reserve_back(cb_p_bf16, 1);
        tile_regs_acquire();
        copy_init(cb_vtmp);
        copy_tile(cb_vtmp, 0, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_c2_bits);
        sqrt_tile_init();
        sqrt_tile(0);
        binop_with_scalar_tile_init();
        add_unary_tile(0, EPS_BITS);
        recip_tile_init();
        recip_tile(0);

        copy_init(cb_mtmp);
        copy_tile(cb_mtmp, 0, 1);
        binop_with_scalar_tile_init();
        mul_unary_tile(1, lr_over_c1_bits);
        mul_binary_tile_init();
        mul_binary_tile(1, 0, 1);

        copy_init(cb_p);
        copy_tile(cb_p, 0, 0);
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_p_out);
        pack_tile(0, cb_p_out);
        pack_reconfig_data_format(cb_p_bf16);
        pack_tile(0, cb_p_bf16);
        tile_regs_release();

        cb_pop_front(cb_p, 1);
        cb_pop_front(cb_mtmp, 1);
        cb_pop_front(cb_vtmp, 1);
        cb_push_back(cb_p_out, 1);
        cb_push_back(cb_p_bf16, 1);
    }
}
"""

_ADAM_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_p_out = get_compile_time_arg_val(0);
    constexpr uint32_t cb_m_out = get_compile_time_arg_val(1);
    constexpr uint32_t cb_v_out = get_compile_time_arg_val(2);
    constexpr uint32_t cb_p_bf16 = get_compile_time_arg_val(3);
    constexpr auto po_args = TensorAccessorArgs<4>();
    constexpr auto mo_args = TensorAccessorArgs<po_args.next_compile_time_args_offset()>();
    constexpr auto vo_args = TensorAccessorArgs<mo_args.next_compile_time_args_offset()>();
    constexpr auto pb_args = TensorAccessorArgs<vo_args.next_compile_time_args_offset()>();

    const uint32_t start_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) return;

    const uint32_t tb4 = get_tile_size(cb_p_out);
    const uint32_t tb2 = get_tile_size(cb_p_bf16);
    const auto po_acc = TensorAccessor(po_args, get_common_arg_val<uint32_t>(0), tb4);
    const auto mo_acc = TensorAccessor(mo_args, get_common_arg_val<uint32_t>(1), tb4);
    const auto vo_acc = TensorAccessor(vo_args, get_common_arg_val<uint32_t>(2), tb4);
    const auto pb_acc = TensorAccessor(pb_args, get_common_arg_val<uint32_t>(3), tb2);

    for (uint32_t i = 0; i < num_tiles; ++i) {
        const uint32_t tid = start_tile + i;
        cb_wait_front(cb_m_out, 1);
        cb_wait_front(cb_v_out, 1);
        noc_async_write_page(tid, mo_acc, get_read_ptr(cb_m_out));
        noc_async_write_page(tid, vo_acc, get_read_ptr(cb_v_out));
        noc_async_writes_flushed();
        cb_pop_front(cb_m_out, 1);
        cb_pop_front(cb_v_out, 1);

        cb_wait_front(cb_p_out, 1);
        cb_wait_front(cb_p_bf16, 1);
        noc_async_write_page(tid, po_acc, get_read_ptr(cb_p_out));
        noc_async_write_page(tid, pb_acc, get_read_ptr(cb_p_bf16));
        noc_async_writes_flushed();
        cb_pop_front(cb_p_out, 1);
        cb_pop_front(cb_p_bf16, 1);
    }
    noc_async_write_barrier();
}
"""

_DS_HILO_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void bcast_col0_fp32_tile(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    for (uint32_t r = 0; r < 16u; ++r) {
        const uint32_t v0 = p[r * 16u];
        const uint32_t v2 = p[512u + r * 16u];
        uint32_t* f0 = p + r * 16u;
        uint32_t* f1 = p + 256u + r * 16u;
        uint32_t* f2 = p + 512u + r * 16u;
        uint32_t* f3 = p + 768u + r * 16u;
        for (uint32_t c = 0; c < 16u; ++c) {
            f0[c] = v0;
            f1[c] = v0;
            f2[c] = v2;
            f3[c] = v2;
        }
    }
}

void kernel_main() {
    constexpr uint32_t cb_p = get_compile_time_arg_val(0);
    constexpr uint32_t cb_dp = get_compile_time_arg_val(1);
    constexpr uint32_t cb_d = get_compile_time_arg_val(2);
    constexpr uint32_t W_t = get_compile_time_arg_val(3);
    constexpr auto p_args = TensorAccessorArgs<4>();
    constexpr auto dp_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto d_args = TensorAccessorArgs<dp_args.next_compile_time_args_offset()>();

    const uint32_t start_tr = get_arg_val<uint32_t>(0);
    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    const uint32_t tb = get_tile_size(cb_p);
    const auto p_acc = TensorAccessor(p_args, get_common_arg_val<uint32_t>(0), tb);
    const auto dp_acc = TensorAccessor(dp_args, get_common_arg_val<uint32_t>(1), tb);
    const auto d_acc = TensorAccessor(d_args, get_common_arg_val<uint32_t>(2), tb);

    for (uint32_t r = 0; r < num_tr; ++r) {
        const uint32_t tr = start_tr + r;
        cb_reserve_back(cb_d, 1);
        const uint32_t d_ptr = get_write_ptr(cb_d);
        noc_async_read_page(tr, d_acc, d_ptr);
        noc_async_read_barrier();
        bcast_col0_fp32_tile(d_ptr);
        cb_push_back(cb_d, 1);

        const uint32_t base = tr * W_t;
        constexpr uint32_t CHUNK = (W_t % 4u == 0u) ? 4u : ((W_t % 2u == 0u) ? 2u : 1u);
        for (uint32_t c = 0; c < W_t; c += CHUNK) {
            const uint32_t n = (W_t - c < CHUNK) ? (W_t - c) : CHUNK;
            cb_reserve_back(cb_p, n);
            cb_reserve_back(cb_dp, n);
            const uint32_t lp = get_write_ptr(cb_p);
            const uint32_t ldp = get_write_ptr(cb_dp);
            for (uint32_t k = 0; k < n; ++k) {
                noc_async_read_page(base + c + k, p_acc, lp + k * tb);
                noc_async_read_page(base + c + k, dp_acc, ldp + k * tb);
            }
            noc_async_read_barrier();
            cb_push_back(cb_p, n);
            cb_push_back(cb_dp, n);
        }
    }
}
"""

_DS_HILO_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"

void kernel_main() {
    constexpr uint32_t cb_p = get_compile_time_arg_val(0);
    constexpr uint32_t cb_dp = get_compile_time_arg_val(1);
    constexpr uint32_t cb_d = get_compile_time_arg_val(2);
    constexpr uint32_t cb_ds_tmp = get_compile_time_arg_val(3);
    constexpr uint32_t cb_hi_tmp = get_compile_time_arg_val(4);
    constexpr uint32_t cb_hi = get_compile_time_arg_val(5);
    constexpr uint32_t cb_lo = get_compile_time_arg_val(6);
    constexpr uint32_t W_t = get_compile_time_arg_val(7);

    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    compute_kernel_hw_startup(cb_p, cb_dp, cb_ds_tmp);

    for (uint32_t r = 0; r < num_tr; ++r) {
        cb_wait_front(cb_d, 1);
        for (uint32_t c = 0; c < W_t; ++c) {
            cb_wait_front(cb_p, 1);
            cb_wait_front(cb_dp, 1);
            cb_reserve_back(cb_ds_tmp, 1);
            cb_reserve_back(cb_hi_tmp, 1);
            cb_reserve_back(cb_hi, 1);

            reconfig_data_format_srca(cb_dp);
            tile_regs_acquire();
            copy_init(cb_dp);
            copy_tile(cb_dp, 0, 0);
            copy_init(cb_d);
            copy_tile(cb_d, 0, 1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            copy_init(cb_p);
            copy_tile(cb_p, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_ds_tmp);
            pack_tile(0, cb_ds_tmp);
            pack_reconfig_data_format(cb_hi);
            pack_tile(0, cb_hi);
            pack_tile(0, cb_hi_tmp);
            tile_regs_release();

            cb_pop_front(cb_p, 1);
            cb_pop_front(cb_dp, 1);
            cb_push_back(cb_ds_tmp, 1);
            cb_push_back(cb_hi_tmp, 1);
            cb_push_back(cb_hi, 1);

            cb_wait_front(cb_ds_tmp, 1);
            cb_wait_front(cb_hi_tmp, 1);
            cb_reserve_back(cb_lo, 1);
            pack_reconfig_data_format(cb_lo);
            tile_regs_acquire();
            reconfig_data_format_srca(cb_ds_tmp);
            copy_init(cb_ds_tmp);
            copy_tile(cb_ds_tmp, 0, 0);
            reconfig_data_format_srca(cb_hi_tmp);
            copy_init(cb_hi_tmp);
            copy_tile(cb_hi_tmp, 0, 1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_lo);
            tile_regs_release();

            cb_pop_front(cb_ds_tmp, 1);
            cb_pop_front(cb_hi_tmp, 1);
            cb_push_back(cb_lo, 1);
        }
        cb_pop_front(cb_d, 1);
    }
}
"""

_DS_HILO_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_hi = get_compile_time_arg_val(0);
    constexpr uint32_t cb_lo = get_compile_time_arg_val(1);
    constexpr uint32_t W_t = get_compile_time_arg_val(2);
    constexpr auto hi_args = TensorAccessorArgs<3>();
    constexpr auto lo_args = TensorAccessorArgs<hi_args.next_compile_time_args_offset()>();

    const uint32_t start_tr = get_arg_val<uint32_t>(0);
    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    const uint32_t tb = get_tile_size(cb_hi);
    const auto hi_acc = TensorAccessor(hi_args, get_common_arg_val<uint32_t>(0), tb);
    const auto lo_acc = TensorAccessor(lo_args, get_common_arg_val<uint32_t>(1), tb);

    for (uint32_t r = 0; r < num_tr; ++r) {
        const uint32_t base = (start_tr + r) * W_t;
        constexpr uint32_t CHUNK = (W_t % 4u == 0u) ? 4u : ((W_t % 2u == 0u) ? 2u : 1u);
        for (uint32_t c = 0; c < W_t; c += CHUNK) {
            const uint32_t n = (W_t - c < CHUNK) ? (W_t - c) : CHUNK;
            cb_wait_front(cb_hi, n);
            cb_wait_front(cb_lo, n);
            const uint32_t lh = get_read_ptr(cb_hi);
            const uint32_t ll = get_read_ptr(cb_lo);
            for (uint32_t k = 0; k < n; ++k) {
                noc_async_write_page(base + c + k, hi_acc, lh + k * tb);
                noc_async_write_page(base + c + k, lo_acc, ll + k * tb);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_hi, n);
            cb_pop_front(cb_lo, n);
        }
    }
    noc_async_write_barrier();
}
"""

_SOFTMAX_HILO_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"

void kernel_main() {
    constexpr uint32_t cb_s = get_compile_time_arg_val(0);
    constexpr uint32_t cb_hold = get_compile_time_arg_val(1);
    constexpr uint32_t cb_to_perm = get_compile_time_arg_val(2);
    constexpr uint32_t cb_from_perm = get_compile_time_arg_val(3);
    constexpr uint32_t cb_rmax = get_compile_time_arg_val(4);
    constexpr uint32_t cb_rmax_out = get_compile_time_arg_val(5);
    constexpr uint32_t cb_inv_z = get_compile_time_arg_val(6);
    constexpr uint32_t cb_p_tmp = get_compile_time_arg_val(7);
    constexpr uint32_t cb_ph_tmp = get_compile_time_arg_val(8);
    constexpr uint32_t cb_p_hi = get_compile_time_arg_val(9);
    constexpr uint32_t cb_p_lo = get_compile_time_arg_val(10);
    constexpr uint32_t cb_exp = get_compile_time_arg_val(11);
    constexpr uint32_t W_t = get_compile_time_arg_val(12);
    constexpr uint32_t PIN_S = get_compile_time_arg_val(13);

    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    compute_kernel_hw_startup(cb_s, cb_hold, cb_p_tmp);

    for (uint32_t r = 0; r < num_tr; ++r) {
        reconfig_data_format_srca(cb_s);
        pack_reconfig_data_format(cb_hold);
        if constexpr (PIN_S != 0) cb_wait_front(cb_s, W_t);

        for (uint32_t c = 0; c < W_t; ++c) {
            if constexpr (PIN_S == 0) cb_wait_front(cb_s, 1);
            if (c > 0) cb_wait_front(cb_hold, 1);
            cb_reserve_back(cb_hold, 1);
            if (c == W_t - 1) cb_reserve_back(cb_to_perm, 1);
            tile_regs_acquire();
            copy_init(cb_s);
            copy_tile(cb_s, (PIN_S != 0) ? c : 0u, 0);
            if (c > 0) {
                copy_init(cb_hold);
                copy_tile(cb_hold, 0, 1);
                binary_max_tile_init();
                binary_max_tile(0, 1, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_hold);
            if (c == W_t - 1) pack_tile(0, cb_to_perm);
            tile_regs_release();
            if constexpr (PIN_S == 0) cb_pop_front(cb_s, 1);
            if (c > 0) cb_pop_front(cb_hold, 1);
            cb_push_back(cb_hold, 1);
            if (c == W_t - 1) cb_push_back(cb_to_perm, 1);
        }
        for (uint32_t step = 0; step < 5u; ++step) {
            cb_wait_front(cb_hold, 1);
            cb_wait_front(cb_from_perm, 1);
            tile_regs_acquire();
            copy_init(cb_hold);
            copy_tile(cb_hold, 0, 0);
            copy_init(cb_from_perm);
            copy_tile(cb_from_perm, 0, 1);
            binary_max_tile_init();
            binary_max_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            if (step < 4u) {
                cb_reserve_back(cb_hold, 1);
                cb_reserve_back(cb_to_perm, 1);
                pack_tile(0, cb_hold);
                pack_tile(0, cb_to_perm);
                tile_regs_release();
                cb_pop_front(cb_hold, 1);
                cb_pop_front(cb_from_perm, 1);
                cb_push_back(cb_hold, 1);
                cb_push_back(cb_to_perm, 1);
            } else {
                cb_reserve_back(cb_rmax, 1);
                cb_reserve_back(cb_rmax_out, 1);
                pack_tile(0, cb_rmax);
                pack_tile(0, cb_rmax_out);
                tile_regs_release();
                cb_pop_front(cb_hold, 1);
                cb_pop_front(cb_from_perm, 1);
                cb_push_back(cb_rmax, 1);
                cb_push_back(cb_rmax_out, 1);
            }
        }

        cb_wait_front(cb_rmax, 1);
        if constexpr (PIN_S != 0) cb_reserve_back(cb_exp, W_t);
        for (uint32_t c = 0; c < W_t; ++c) {
            if constexpr (PIN_S == 0) cb_wait_front(cb_s, 1);
            if (c > 0) cb_wait_front(cb_hold, 1);
            cb_reserve_back(cb_hold, 1);
            if (c == W_t - 1) cb_reserve_back(cb_to_perm, 1);
            tile_regs_acquire();
            copy_init(cb_s);
            copy_tile(cb_s, (PIN_S != 0) ? c : 0u, 0);
            copy_init(cb_rmax);
            copy_tile(cb_rmax, 0, 1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            exp_tile_init<false>();
            exp_tile<false>(0);
            if (c > 0) {
                copy_init(cb_hold);
                copy_tile(cb_hold, 0, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 1);
                tile_regs_commit();
                tile_regs_wait();
                if constexpr (PIN_S != 0) pack_tile(0, cb_exp);
                pack_tile(1, cb_hold);
                if (c == W_t - 1) pack_tile(1, cb_to_perm);
            } else {
                tile_regs_commit();
                tile_regs_wait();
                if constexpr (PIN_S != 0) pack_tile(0, cb_exp);
                pack_tile(0, cb_hold);
                if (c == W_t - 1) pack_tile(0, cb_to_perm);
            }
            tile_regs_release();
            if constexpr (PIN_S == 0) cb_pop_front(cb_s, 1);
            if (c > 0) cb_pop_front(cb_hold, 1);
            cb_push_back(cb_hold, 1);
            if (c == W_t - 1) cb_push_back(cb_to_perm, 1);
        }
        if constexpr (PIN_S != 0) {
            cb_push_back(cb_exp, W_t);
            cb_pop_front(cb_s, W_t);
        }
        for (uint32_t step = 0; step < 5u; ++step) {
            cb_wait_front(cb_hold, 1);
            cb_wait_front(cb_from_perm, 1);
            tile_regs_acquire();
            copy_init(cb_hold);
            copy_tile(cb_hold, 0, 0);
            copy_init(cb_from_perm);
            copy_tile(cb_from_perm, 0, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            if (step == 4u) {
                recip_tile_init();
                recip_tile(0);
            }
            tile_regs_commit();
            tile_regs_wait();
            if (step < 4u) {
                cb_reserve_back(cb_hold, 1);
                cb_reserve_back(cb_to_perm, 1);
                pack_tile(0, cb_hold);
                pack_tile(0, cb_to_perm);
                tile_regs_release();
                cb_pop_front(cb_hold, 1);
                cb_pop_front(cb_from_perm, 1);
                cb_push_back(cb_hold, 1);
                cb_push_back(cb_to_perm, 1);
            } else {
                cb_reserve_back(cb_inv_z, 1);
                pack_tile(0, cb_inv_z);
                tile_regs_release();
                cb_pop_front(cb_hold, 1);
                cb_pop_front(cb_from_perm, 1);
                cb_push_back(cb_inv_z, 1);
            }
        }

        // Pass 3: P = exp_pinned * inv_z (ZERO 2nd exp when PIN_S != 0!) -> directly emit (P_hi, P_lo) BF16
        cb_wait_front(cb_inv_z, 1);
        if constexpr (PIN_S != 0) cb_wait_front(cb_exp, W_t);
        for (uint32_t c = 0; c < W_t; ++c) {
            if constexpr (PIN_S == 0) cb_wait_front(cb_s, 1);
            cb_reserve_back(cb_p_tmp, 1);
            cb_reserve_back(cb_ph_tmp, 1);
            cb_reserve_back(cb_p_hi, 1);
            reconfig_data_format_srca(cb_inv_z);
            tile_regs_acquire();
            if constexpr (PIN_S != 0) {
                copy_init(cb_exp);
                copy_tile(cb_exp, c, 0);
            } else {
                copy_init(cb_s);
                copy_tile(cb_s, 0u, 0);
                copy_init(cb_rmax);
                copy_tile(cb_rmax, 0, 1);
                sub_binary_tile_init();
                sub_binary_tile(0, 1, 0);
                exp_tile_init<false>();
                exp_tile<false>(0);
            }
            copy_init(cb_inv_z);
            copy_tile(cb_inv_z, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_p_tmp);
            pack_tile(0, cb_p_tmp);
            pack_reconfig_data_format(cb_p_hi);
            pack_tile(0, cb_p_hi);
            pack_tile(0, cb_ph_tmp);
            tile_regs_release();
            if constexpr (PIN_S == 0) cb_pop_front(cb_s, 1);
            cb_push_back(cb_p_tmp, 1);
            cb_push_back(cb_ph_tmp, 1);
            cb_push_back(cb_p_hi, 1);

            cb_wait_front(cb_p_tmp, 1);
            cb_wait_front(cb_ph_tmp, 1);
            cb_reserve_back(cb_p_lo, 1);
            pack_reconfig_data_format(cb_p_lo);
            tile_regs_acquire();
            reconfig_data_format_srca(cb_p_tmp);
            copy_init(cb_p_tmp);
            copy_tile(cb_p_tmp, 0, 0);
            reconfig_data_format_srca(cb_ph_tmp);
            copy_init(cb_ph_tmp);
            copy_tile(cb_ph_tmp, 0, 1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_p_lo);
            tile_regs_release();
            cb_pop_front(cb_p_tmp, 1);
            cb_pop_front(cb_ph_tmp, 1);
            cb_push_back(cb_p_lo, 1);
        }
        cb_pop_front(cb_rmax, 1);
        cb_pop_front(cb_inv_z, 1);
        if constexpr (PIN_S != 0) cb_pop_front(cb_exp, W_t);
    }
}
"""

_SOFTMAX_HILO_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void xor_perm_fp32_tile(uint32_t src_l1, uint32_t dst_l1, uint32_t stride) {
    if (stride == 16u) {
        const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
        uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
        for (uint32_t i = 0; i < 128u; ++i) {
            d[i] = s[128u + i];
            d[128u + i] = s[i];
            d[256u + i] = s[384u + i];
            d[384u + i] = s[256u + i];
        }
    } else if (stride >= 2u) {
        const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
        uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
        const uint32_t s64 = stride >> 1;
        for (uint32_t r = 0; r < 64u; ++r) {
            const uint64_t* sr = s + r * 8u;
            uint64_t* dr = d + r * 8u;
            for (uint32_t c = 0; c < 8u; ++c) dr[c] = sr[c ^ s64];
        }
    } else {
        const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
        uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
        for (uint32_t i = 0; i < 512u; ++i) {
            const uint64_t v = s[i];
            d[i] = (v >> 32) | (v << 32);
        }
    }
}

void kernel_main() {
    constexpr uint32_t cb_to_perm = get_compile_time_arg_val(0);
    constexpr uint32_t cb_from_perm = get_compile_time_arg_val(1);
    constexpr uint32_t cb_rmax_out = get_compile_time_arg_val(2);
    constexpr uint32_t cb_p_hi = get_compile_time_arg_val(3);
    constexpr uint32_t cb_p_lo = get_compile_time_arg_val(4);
    constexpr uint32_t W_t = get_compile_time_arg_val(5);
    constexpr auto ph_args = TensorAccessorArgs<6>();
    constexpr auto pl_args = TensorAccessorArgs<ph_args.next_compile_time_args_offset()>();
    constexpr auto rmax_args = TensorAccessorArgs<pl_args.next_compile_time_args_offset()>();

    const uint32_t start_tr = get_arg_val<uint32_t>(0);
    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    const uint32_t tb2 = get_tile_size(cb_p_hi);
    const uint32_t tb4 = get_tile_size(cb_rmax_out);
    const auto ph_acc = TensorAccessor(ph_args, get_common_arg_val<uint32_t>(0), tb2);
    const auto pl_acc = TensorAccessor(pl_args, get_common_arg_val<uint32_t>(1), tb2);
    const auto rmax_acc = TensorAccessor(rmax_args, get_common_arg_val<uint32_t>(2), tb4);
    static constexpr uint32_t STRIDES[5] = {16u, 8u, 4u, 2u, 1u};
    constexpr uint32_t CHUNK = (W_t % 4u == 0u) ? 4u : ((W_t % 2u == 0u) ? 2u : 1u);

    for (uint32_t r = 0; r < num_tr; ++r) {
        const uint32_t tr = start_tr + r;
        for (uint32_t s = 0; s < 5u; ++s) {
            cb_wait_front(cb_to_perm, 1);
            cb_reserve_back(cb_from_perm, 1);
            xor_perm_fp32_tile(get_read_ptr(cb_to_perm), get_write_ptr(cb_from_perm), STRIDES[s]);
            cb_pop_front(cb_to_perm, 1);
            cb_push_back(cb_from_perm, 1);
        }
        cb_wait_front(cb_rmax_out, 1);
        noc_async_write_page(tr, rmax_acc, get_read_ptr(cb_rmax_out));
        noc_async_writes_flushed();
        cb_pop_front(cb_rmax_out, 1);

        for (uint32_t s = 0; s < 5u; ++s) {
            cb_wait_front(cb_to_perm, 1);
            cb_reserve_back(cb_from_perm, 1);
            xor_perm_fp32_tile(get_read_ptr(cb_to_perm), get_write_ptr(cb_from_perm), STRIDES[s]);
            cb_pop_front(cb_to_perm, 1);
            cb_push_back(cb_from_perm, 1);
        }

        const uint32_t base = tr * W_t;
        for (uint32_t c = 0; c < W_t; c += CHUNK) {
            const uint32_t n = (W_t - c < CHUNK) ? (W_t - c) : CHUNK;
            cb_wait_front(cb_p_hi, n);
            cb_wait_front(cb_p_lo, n);
            const uint32_t lh = get_read_ptr(cb_p_hi);
            const uint32_t ll = get_read_ptr(cb_p_lo);
            for (uint32_t k = 0; k < n; ++k) {
                noc_async_write_page(base + c + k, ph_acc, lh + k * tb2);
                noc_async_write_page(base + c + k, pl_acc, ll + k * tb2);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_p_hi, n);
            cb_pop_front(cb_p_lo, n);
        }
    }
    noc_async_write_barrier();
}
"""

_DS_PAIR_HILO_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void bcast_col0_fp32_tile(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    uint64_t* p64 = reinterpret_cast<uint64_t*>(l1_addr);
    for (uint32_t r = 0; r < 16u; ++r) {
        const uint32_t v0 = p[r * 16u];
        const uint32_t v2 = p[512u + r * 16u];
        const uint64_t v0_64 = (uint64_t(v0) << 32) | uint64_t(v0);
        const uint64_t v2_64 = (uint64_t(v2) << 32) | uint64_t(v2);
        uint64_t* f0 = p64 + r * 8u;
        uint64_t* f1 = p64 + 128u + r * 8u;
        uint64_t* f2 = p64 + 256u + r * 8u;
        uint64_t* f3 = p64 + 384u + r * 8u;
        for (uint32_t k = 0; k < 8u; ++k) {
            f0[k] = v0_64;
            f1[k] = v0_64;
            f2[k] = v2_64;
            f3[k] = v2_64;
        }
    }
}

void kernel_main() {
    constexpr uint32_t cb_ph = get_compile_time_arg_val(0);
    constexpr uint32_t cb_pl = get_compile_time_arg_val(1);
    constexpr uint32_t cb_dp = get_compile_time_arg_val(2);
    constexpr uint32_t cb_d = get_compile_time_arg_val(3);
    constexpr uint32_t W_t = get_compile_time_arg_val(4);
    constexpr auto ph_args = TensorAccessorArgs<5>();
    constexpr auto pl_args = TensorAccessorArgs<ph_args.next_compile_time_args_offset()>();
    constexpr auto dp_args = TensorAccessorArgs<pl_args.next_compile_time_args_offset()>();
    constexpr auto d_args = TensorAccessorArgs<dp_args.next_compile_time_args_offset()>();
    constexpr uint32_t CHUNK = (W_t % 4u == 0u) ? 4u : ((W_t % 2u == 0u) ? 2u : 1u);

    const uint32_t start_tr = get_arg_val<uint32_t>(0);
    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    const uint32_t tb2 = get_tile_size(cb_ph);
    const uint32_t tb4 = get_tile_size(cb_dp);
    const auto ph_acc = TensorAccessor(ph_args, get_common_arg_val<uint32_t>(0), tb2);
    const auto pl_acc = TensorAccessor(pl_args, get_common_arg_val<uint32_t>(1), tb2);
    const auto dp_acc = TensorAccessor(dp_args, get_common_arg_val<uint32_t>(2), tb4);
    const auto d_acc = TensorAccessor(d_args, get_common_arg_val<uint32_t>(3), tb4);

    for (uint32_t r = 0; r < num_tr; ++r) {
        const uint32_t tr = start_tr + r;
        cb_reserve_back(cb_d, 1);
        const uint32_t d_ptr = get_write_ptr(cb_d);
        noc_async_read_page(tr, d_acc, d_ptr);
        noc_async_read_barrier();
        bcast_col0_fp32_tile(d_ptr);
        cb_push_back(cb_d, 1);

        const uint32_t base = tr * W_t;
        for (uint32_t c = 0; c < W_t; c += CHUNK) {
            const uint32_t n = (W_t - c < CHUNK) ? (W_t - c) : CHUNK;
            cb_reserve_back(cb_ph, n);
            cb_reserve_back(cb_pl, n);
            cb_reserve_back(cb_dp, n);
            const uint32_t lph = get_write_ptr(cb_ph);
            const uint32_t lpl = get_write_ptr(cb_pl);
            const uint32_t ldp = get_write_ptr(cb_dp);
            for (uint32_t k = 0; k < n; ++k) {
                noc_async_read_page(base + c + k, ph_acc, lph + k * tb2);
                noc_async_read_page(base + c + k, pl_acc, lpl + k * tb2);
                noc_async_read_page(base + c + k, dp_acc, ldp + k * tb4);
            }
            noc_async_read_barrier();
            cb_push_back(cb_ph, n);
            cb_push_back(cb_pl, n);
            cb_push_back(cb_dp, n);
        }
    }
}
"""

_DS_PAIR_HILO_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"

void kernel_main() {
    constexpr uint32_t cb_ph = get_compile_time_arg_val(0);
    constexpr uint32_t cb_pl = get_compile_time_arg_val(1);
    constexpr uint32_t cb_dp = get_compile_time_arg_val(2);
    constexpr uint32_t cb_d = get_compile_time_arg_val(3);
    constexpr uint32_t cb_ds_tmp = get_compile_time_arg_val(4);
    constexpr uint32_t cb_hi_tmp = get_compile_time_arg_val(5);
    constexpr uint32_t cb_hi = get_compile_time_arg_val(6);
    constexpr uint32_t cb_lo = get_compile_time_arg_val(7);
    constexpr uint32_t W_t = get_compile_time_arg_val(8);

    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    compute_kernel_hw_startup(cb_dp, cb_d, cb_ds_tmp);

    for (uint32_t r = 0; r < num_tr; ++r) {
        cb_wait_front(cb_d, 1);
        for (uint32_t c = 0; c < W_t; ++c) {
            cb_wait_front(cb_ph, 1);
            cb_wait_front(cb_pl, 1);
            cb_wait_front(cb_dp, 1);
            cb_reserve_back(cb_ds_tmp, 1);
            cb_reserve_back(cb_hi_tmp, 1);
            cb_reserve_back(cb_hi, 1);

            tile_regs_acquire();
            reconfig_data_format_srca(cb_dp);
            copy_init(cb_dp);
            copy_tile(cb_dp, 0, 0);
            copy_init(cb_d);
            copy_tile(cb_d, 0, 1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            reconfig_data_format_srca(cb_ph);
            copy_init(cb_ph);
            copy_tile(cb_ph, 0, 1);
            copy_init(cb_pl);
            copy_tile(cb_pl, 0, 2);
            add_binary_tile_init();
            add_binary_tile(1, 2, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_ds_tmp);
            pack_tile(0, cb_ds_tmp);
            pack_reconfig_data_format(cb_hi);
            pack_tile(0, cb_hi);
            pack_tile(0, cb_hi_tmp);
            tile_regs_release();

            cb_pop_front(cb_ph, 1);
            cb_pop_front(cb_pl, 1);
            cb_pop_front(cb_dp, 1);
            cb_push_back(cb_ds_tmp, 1);
            cb_push_back(cb_hi_tmp, 1);
            cb_push_back(cb_hi, 1);

            cb_wait_front(cb_ds_tmp, 1);
            cb_wait_front(cb_hi_tmp, 1);
            cb_reserve_back(cb_lo, 1);
            pack_reconfig_data_format(cb_lo);
            tile_regs_acquire();
            reconfig_data_format_srca(cb_ds_tmp);
            copy_init(cb_ds_tmp);
            copy_tile(cb_ds_tmp, 0, 0);
            reconfig_data_format_srca(cb_hi_tmp);
            copy_init(cb_hi_tmp);
            copy_tile(cb_hi_tmp, 0, 1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_lo);
            tile_regs_release();

            cb_pop_front(cb_ds_tmp, 1);
            cb_pop_front(cb_hi_tmp, 1);
            cb_push_back(cb_lo, 1);
        }
        cb_pop_front(cb_d, 1);
    }
}
"""

_RMS_MOD_BWD_AG_RES_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_dh = get_compile_time_arg_val(0);
    constexpr uint32_t cb_mod = get_compile_time_arg_val(1);
    constexpr uint32_t cb_x_pin = get_compile_time_arg_val(2);
    constexpr uint32_t cb_gain = get_compile_time_arg_val(3);
    constexpr uint32_t cb_res = get_compile_time_arg_val(4);
    constexpr uint32_t W_t = get_compile_time_arg_val(5);
    constexpr uint32_t H_t = get_compile_time_arg_val(6);
    constexpr uint32_t N_SHARDS = get_compile_time_arg_val(7);
    constexpr auto dh_args = TensorAccessorArgs<8>();
    constexpr auto mod_args = TensorAccessorArgs<dh_args.next_compile_time_args_offset()>();
    constexpr auto x_args = TensorAccessorArgs<mod_args.next_compile_time_args_offset()>();
    constexpr auto gain_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto res_args = TensorAccessorArgs<gain_args.next_compile_time_args_offset()>();
    constexpr uint32_t CHUNK = (W_t % 2u == 0u) ? 2u : 1u;
    constexpr uint32_t RES_CHUNK = (W_t % 4u == 0u) ? 4u : CHUNK;
    constexpr uint32_t SHARD_STRIDE = H_t * W_t;

    const uint32_t start_tr = get_arg_val<uint32_t>(0);
    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    const uint32_t tb4 = get_tile_size(cb_dh);
    const uint32_t tb2 = get_tile_size(cb_x_pin);
    const uint32_t tb_mod = get_tile_size(cb_mod);
    const auto dh_acc = TensorAccessor(dh_args, get_common_arg_val<uint32_t>(0), tb4);
    const auto mod_acc = TensorAccessor(mod_args, get_common_arg_val<uint32_t>(1), tb_mod);
    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(2), tb2);
    const auto gain_acc = TensorAccessor(gain_args, get_common_arg_val<uint32_t>(3), tb4);
    const auto res_acc = TensorAccessor(res_args, get_common_arg_val<uint32_t>(4), tb4);

    for (uint32_t r = 0; r < num_tr; ++r) {
        const uint32_t base = (start_tr + r) * W_t;
        // Pass 1: single DRAM read of dh_ag[0..N_SHARDS-1], mod, x (pinned in L1), gain
        for (uint32_t c = 0; c < W_t; c += CHUNK) {
            const uint32_t n = (W_t - c < CHUNK) ? (W_t - c) : CHUNK;
            cb_reserve_back(cb_dh, n * N_SHARDS);
            cb_reserve_back(cb_mod, n);
            cb_reserve_back(cb_x_pin, n);
            cb_reserve_back(cb_gain, n);
            const uint32_t ldh = get_write_ptr(cb_dh);
            const uint32_t lm = get_write_ptr(cb_mod);
            const uint32_t lx = get_write_ptr(cb_x_pin);
            const uint32_t lg = get_write_ptr(cb_gain);
            for (uint32_t k = 0; k < n; ++k) {
                const uint32_t idx = base + c + k;
                for (uint32_t s = 0; s < N_SHARDS; ++s) {
                    noc_async_read_page(s * SHARD_STRIDE + idx, dh_acc, ldh + (k * N_SHARDS + s) * tb4);
                }
                noc_async_read_page(idx, mod_acc, lm + k * tb_mod);
                noc_async_read_page(idx, x_acc, lx + k * tb2);
                noc_async_read_page(c + k, gain_acc, lg + k * tb4);
            }
            noc_async_read_barrier();
            cb_push_back(cb_dh, n * N_SHARDS);
            cb_push_back(cb_mod, n);
            cb_push_back(cb_x_pin, n);
            cb_push_back(cb_gain, n);
        }
        // Pass 2: stream residual tensor ONLY (x and dn stay pinned in L1 SRAM)
        for (uint32_t c = 0; c < W_t; c += RES_CHUNK) {
            const uint32_t n = (W_t - c < RES_CHUNK) ? (W_t - c) : RES_CHUNK;
            cb_reserve_back(cb_res, n);
            const uint32_t lres = get_write_ptr(cb_res);
            for (uint32_t k = 0; k < n; ++k) {
                noc_async_read_page(base + c + k, res_acc, lres + k * tb4);
            }
            noc_async_read_barrier();
            cb_push_back(cb_res, n);
        }
    }
}
"""

_RMS_MOD_BWD_AG_RES_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/recip.h"

void kernel_main() {
    constexpr uint32_t cb_dh = get_compile_time_arg_val(0);
    constexpr uint32_t cb_mod = get_compile_time_arg_val(1);
    constexpr uint32_t cb_x_pin = get_compile_time_arg_val(2);
    constexpr uint32_t cb_gain = get_compile_time_arg_val(3);
    constexpr uint32_t cb_res = get_compile_time_arg_val(4);
    constexpr uint32_t cb_dn_pin = get_compile_time_arg_val(5);
    constexpr uint32_t cb_hx2 = get_compile_time_arg_val(6);
    constexpr uint32_t cb_hdx = get_compile_time_arg_val(7);
    constexpr uint32_t cb_to_perm = get_compile_time_arg_val(8);
    constexpr uint32_t cb_from_perm = get_compile_time_arg_val(9);
    constexpr uint32_t cb_inv = get_compile_time_arg_val(10);
    constexpr uint32_t cb_coeff = get_compile_time_arg_val(11);
    constexpr uint32_t cb_out = get_compile_time_arg_val(12);
    constexpr uint32_t W_t = get_compile_time_arg_val(13);
    constexpr uint32_t N_SHARDS = get_compile_time_arg_val(14);
    constexpr uint32_t INV_D_BITS = get_compile_time_arg_val(15);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(16);
    constexpr uint32_t MOD_IS_BF16 = get_compile_time_arg_val(17);

    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    compute_kernel_hw_startup(cb_dh, cb_mod, cb_out);
    pack_reconfig_data_format(cb_out);

    for (uint32_t r = 0; r < num_tr; ++r) {
        // Pass 1: exact IEEE FP32 N_SHARDS sum + dn=dh_sum*mod*gain pinned in L1 + sum(x^2), sum(dn*x)
        for (uint32_t c = 0; c < W_t; ++c) {
            cb_wait_front(cb_dh, N_SHARDS);
            cb_wait_front(cb_mod, 1);
            cb_wait_front(cb_x_pin, c + 1);
            cb_wait_front(cb_gain, 1);
            if (c > 0) {
                cb_wait_front(cb_hx2, 1);
                cb_wait_front(cb_hdx, 1);
            }
            cb_reserve_back(cb_dn_pin, 1);
            cb_reserve_back(cb_hx2, 1);
            cb_reserve_back(cb_hdx, 1);
            if (c == W_t - 1) cb_reserve_back(cb_to_perm, 1);

            tile_regs_acquire();
            // Group BF16 unpacks together -> only 2 srca data-format reconfigs per tile instead of 4
            reconfig_data_format_srca(cb_x_pin);
            copy_init(cb_x_pin);
            copy_tile(cb_x_pin, c, 0);
            if constexpr (MOD_IS_BF16 != 0u) {
                copy_init(cb_mod);
                copy_tile(cb_mod, 0, 3);
            }

            reconfig_data_format_srca(cb_dh);
            copy_init(cb_dh);
            copy_tile(cb_dh, 0, 1);
            for (uint32_t s = 1u; s < N_SHARDS; ++s) {
                copy_init(cb_dh);
                copy_tile(cb_dh, s, 2);
                add_binary_tile_init();
                add_binary_tile(1, 2, 1);
            }
            if constexpr (MOD_IS_BF16 == 0u) {
                copy_init(cb_mod);
                copy_tile(cb_mod, 0, 3);
            }
            mul_binary_tile_init();
            mul_binary_tile(1, 3, 1);  // reg1 = dh_sum * mod

            copy_init(cb_gain);
            copy_tile(cb_gain, 0, 2);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);  // reg1 = dn = dh_sum * mod * gain
            mul_binary_tile(1, 0, 3);  // reg3 = dn * x (reg1 preserved for L1 pin)
            mul_binary_tile(0, 0, 0);  // reg0 = x * x

            if (c > 0) {
                copy_init(cb_hx2);
                copy_tile(cb_hx2, 0, 2);
                add_binary_tile_init();
                add_binary_tile(0, 2, 0);
                copy_init(cb_hdx);
                copy_tile(cb_hdx, 0, 2);
                add_binary_tile_init();
                add_binary_tile(3, 2, 3);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(1, cb_dn_pin);
            pack_tile(0, cb_hx2);
            pack_tile(3, cb_hdx);
            if (c == W_t - 1) pack_tile(0, cb_to_perm);
            tile_regs_release();

            cb_pop_front(cb_dh, N_SHARDS);
            cb_pop_front(cb_mod, 1);
            cb_pop_front(cb_gain, 1);
            if (c > 0) {
                cb_pop_front(cb_hx2, 1);
                cb_pop_front(cb_hdx, 1);
            }
            cb_push_back(cb_dn_pin, 1);
            cb_push_back(cb_hx2, 1);
            cb_push_back(cb_hdx, 1);
            if (c == W_t - 1) cb_push_back(cb_to_perm, 1);
        }

        // Butterfly 1: inv = 1 / sqrt(sum_x2 / D + eps)
        reconfig_data_format_srca(cb_hx2);
        for (uint32_t step = 0; step < 5u; ++step) {
            cb_wait_front(cb_hx2, 1);
            cb_wait_front(cb_from_perm, 1);
            tile_regs_acquire();
            copy_init(cb_hx2);
            copy_tile(cb_hx2, 0, 0);
            copy_init(cb_from_perm);
            copy_tile(cb_from_perm, 0, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            if (step == 4u) {
                binop_with_scalar_tile_init();
                mul_unary_tile(0, INV_D_BITS);
                add_unary_tile(0, EPS_BITS);
                sqrt_tile_init();
                sqrt_tile(0);
                recip_tile_init();
                recip_tile(0);
            }
            tile_regs_commit();
            tile_regs_wait();
            if (step < 4u) {
                cb_reserve_back(cb_hx2, 1);
                cb_reserve_back(cb_to_perm, 1);
                pack_tile(0, cb_hx2);
                pack_tile(0, cb_to_perm);
                tile_regs_release();
                cb_pop_front(cb_hx2, 1);
                cb_pop_front(cb_from_perm, 1);
                cb_push_back(cb_hx2, 1);
                cb_push_back(cb_to_perm, 1);
            } else {
                cb_reserve_back(cb_inv, 1);
                pack_tile(0, cb_inv);
                tile_regs_release();
                cb_pop_front(cb_hx2, 1);
                cb_pop_front(cb_from_perm, 1);
                cb_push_back(cb_inv, 1);
            }
        }

        // Seed Butterfly 2 with hdx -> to_perm
        cb_wait_front(cb_hdx, 1);
        cb_reserve_back(cb_to_perm, 1);
        tile_regs_acquire();
        copy_init(cb_hdx);
        copy_tile(cb_hdx, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_to_perm);
        tile_regs_release();
        cb_push_back(cb_to_perm, 1);

        // Butterfly 2: coeff = (sum_dx / D) * inv^2
        cb_wait_front(cb_inv, 1);
        for (uint32_t step = 0; step < 5u; ++step) {
            cb_wait_front(cb_hdx, 1);
            cb_wait_front(cb_from_perm, 1);
            tile_regs_acquire();
            copy_init(cb_hdx);
            copy_tile(cb_hdx, 0, 0);
            copy_init(cb_from_perm);
            copy_tile(cb_from_perm, 0, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            if (step == 4u) {
                binop_with_scalar_tile_init();
                mul_unary_tile(0, INV_D_BITS);
                copy_init(cb_inv);
                copy_tile(cb_inv, 0, 1);
                mul_binary_tile_init();
                mul_binary_tile(1, 1, 1);
                mul_binary_tile(0, 1, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            if (step < 4u) {
                cb_reserve_back(cb_hdx, 1);
                cb_reserve_back(cb_to_perm, 1);
                pack_tile(0, cb_hdx);
                pack_tile(0, cb_to_perm);
                tile_regs_release();
                cb_pop_front(cb_hdx, 1);
                cb_pop_front(cb_from_perm, 1);
                cb_push_back(cb_hdx, 1);
                cb_push_back(cb_to_perm, 1);
            } else {
                cb_reserve_back(cb_coeff, 1);
                pack_tile(0, cb_coeff);
                tile_regs_release();
                cb_pop_front(cb_hdx, 1);
                cb_pop_front(cb_from_perm, 1);
                cb_push_back(cb_coeff, 1);
            }
        }

        // Pass 2: out = (dn_pin - x_pin * coeff) * inv + res (0 DRAM re-reads of dh/mod/x/gain!)
        cb_wait_front(cb_coeff, 1);
        cb_wait_front(cb_dn_pin, W_t);
        cb_wait_front(cb_x_pin, W_t);
        for (uint32_t c = 0; c < W_t; ++c) {
            cb_wait_front(cb_res, 1);
            cb_reserve_back(cb_out, 1);

            tile_regs_acquire();
            reconfig_data_format_srca(cb_x_pin);
            copy_init(cb_x_pin);
            copy_tile(cb_x_pin, c, 0);
            reconfig_data_format_srca(cb_coeff);
            copy_init(cb_coeff);
            copy_tile(cb_coeff, 0, 2);
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 0);  // reg0 = x * coeff
            copy_init(cb_dn_pin);
            copy_tile(cb_dn_pin, c, 1);
            sub_binary_tile_init();
            sub_binary_tile(1, 0, 0);  // reg0 = dn - x * coeff
            copy_init(cb_inv);
            copy_tile(cb_inv, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);  // reg0 = (dn - x * coeff) * inv
            copy_init(cb_res);
            copy_tile(cb_res, 0, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);  // reg0 = dxn + res
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();

            cb_pop_front(cb_res, 1);
            cb_push_back(cb_out, 1);
        }
        cb_pop_front(cb_x_pin, W_t);
        cb_pop_front(cb_dn_pin, W_t);
        cb_pop_front(cb_inv, 1);
        cb_pop_front(cb_coeff, 1);
    }
}
"""

_RMS_MOD_BWD_AG_RES_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void xor_perm_fp32_tile(uint32_t src_l1, uint32_t dst_l1, uint32_t stride) {
    if (stride == 16u) {
        const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
        uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
        for (uint32_t i = 0; i < 128u; ++i) {
            d[i] = s[128u + i];
            d[128u + i] = s[i];
            d[256u + i] = s[384u + i];
            d[384u + i] = s[256u + i];
        }
    } else if (stride >= 2u) {
        const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
        uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
        const uint32_t s64 = stride >> 1;
        for (uint32_t r = 0; r < 64u; ++r) {
            const uint64_t* sr = s + r * 8u;
            uint64_t* dr = d + r * 8u;
            for (uint32_t c = 0; c < 8u; ++c) dr[c] = sr[c ^ s64];
        }
    } else {
        const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
        uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
        for (uint32_t i = 0; i < 512u; ++i) {
            const uint64_t v = s[i];
            d[i] = (v >> 32) | (v << 32);
        }
    }
}

static FORCE_INLINE void zero_tail_rows_fp32_tile(uint32_t tile_l1, uint32_t valid_in_last) {
    uint64_t* p = reinterpret_cast<uint64_t*>(tile_l1);
    for (uint32_t rr = valid_in_last; rr < 32u; ++rr) {
        if (rr < 16u) {
            const uint32_t o0 = rr * 8u;
            const uint32_t o1 = 128u + rr * 8u;
            for (uint32_t i = 0; i < 8u; ++i) { p[o0 + i] = 0ull; p[o1 + i] = 0ull; }
        } else {
            const uint32_t r2 = rr - 16u;
            const uint32_t o2 = 256u + r2 * 8u;
            const uint32_t o3 = 384u + r2 * 8u;
            for (uint32_t i = 0; i < 8u; ++i) { p[o2 + i] = 0ull; p[o3 + i] = 0ull; }
        }
    }
}

void kernel_main() {
    constexpr uint32_t cb_to_perm = get_compile_time_arg_val(0);
    constexpr uint32_t cb_from_perm = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t W_t = get_compile_time_arg_val(3);
    constexpr uint32_t LAST_TR = get_compile_time_arg_val(4);
    constexpr uint32_t VALID_IN_LAST = get_compile_time_arg_val(5);
    constexpr auto out_args = TensorAccessorArgs<6>();
    constexpr uint32_t CHUNK = (W_t % 4u == 0u) ? 4u : ((W_t % 2u == 0u) ? 2u : 1u);

    const uint32_t start_tr = get_arg_val<uint32_t>(0);
    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    const uint32_t tb = get_tile_size(cb_out);
    const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0), tb);
    static constexpr uint32_t STRIDES[5] = {16u, 8u, 4u, 2u, 1u};

    for (uint32_t r = 0; r < num_tr; ++r) {
        for (uint32_t bfly = 0; bfly < 2u; ++bfly) {
            for (uint32_t s = 0; s < 5u; ++s) {
                cb_wait_front(cb_to_perm, 1);
                cb_reserve_back(cb_from_perm, 1);
                xor_perm_fp32_tile(get_read_ptr(cb_to_perm), get_write_ptr(cb_from_perm), STRIDES[s]);
                cb_pop_front(cb_to_perm, 1);
                cb_push_back(cb_from_perm, 1);
            }
        }
        const uint32_t gr = start_tr + r;
        const uint32_t base = gr * W_t;
        const bool mask_this = (VALID_IN_LAST > 0u) && (gr == LAST_TR);
        for (uint32_t c = 0; c < W_t; c += CHUNK) {
            const uint32_t n = (W_t - c < CHUNK) ? (W_t - c) : CHUNK;
            cb_wait_front(cb_out, n);
            const uint32_t lo = get_read_ptr(cb_out);
            for (uint32_t k = 0; k < n; ++k) {
                if (mask_this) {
                    zero_tail_rows_fp32_tile(lo + k * tb, VALID_IN_LAST);
                }
                noc_async_write_page(base + c + k, out_acc, lo + k * tb);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, n);
        }
    }
    noc_async_write_barrier();
}
"""

_RMS_MOD_BWD_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_dh = get_compile_time_arg_val(0);
    constexpr uint32_t cb_mod = get_compile_time_arg_val(1);
    constexpr uint32_t cb_x = get_compile_time_arg_val(2);
    constexpr uint32_t cb_gain = get_compile_time_arg_val(3);
    constexpr uint32_t W_t = get_compile_time_arg_val(4);
    constexpr auto dh_args = TensorAccessorArgs<5>();
    constexpr auto mod_args = TensorAccessorArgs<dh_args.next_compile_time_args_offset()>();
    constexpr auto x_args = TensorAccessorArgs<mod_args.next_compile_time_args_offset()>();
    constexpr auto gain_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr uint32_t CHUNK = (W_t % 4u == 0u) ? 4u : ((W_t % 2u == 0u) ? 2u : 1u);

    const uint32_t start_tr = get_arg_val<uint32_t>(0);
    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    const uint32_t tb4 = get_tile_size(cb_dh);
    const uint32_t tb2 = get_tile_size(cb_x);
    const uint32_t tb_mod = get_tile_size(cb_mod);
    const auto dh_acc = TensorAccessor(dh_args, get_common_arg_val<uint32_t>(0), tb4);
    const auto mod_acc = TensorAccessor(mod_args, get_common_arg_val<uint32_t>(1), tb_mod);
    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(2), tb2);
    const auto gain_acc = TensorAccessor(gain_args, get_common_arg_val<uint32_t>(3), tb4);

    for (uint32_t r = 0; r < num_tr; ++r) {
        const uint32_t base = (start_tr + r) * W_t;
        for (uint32_t pass = 0; pass < 2u; ++pass) {
            for (uint32_t c = 0; c < W_t; c += CHUNK) {
                const uint32_t n = (W_t - c < CHUNK) ? (W_t - c) : CHUNK;
                cb_reserve_back(cb_dh, n);
                cb_reserve_back(cb_mod, n);
                cb_reserve_back(cb_x, n);
                cb_reserve_back(cb_gain, n);
                const uint32_t ldh = get_write_ptr(cb_dh);
                const uint32_t lm = get_write_ptr(cb_mod);
                const uint32_t lx = get_write_ptr(cb_x);
                const uint32_t lg = get_write_ptr(cb_gain);
                for (uint32_t k = 0; k < n; ++k) {
                    noc_async_read_page(base + c + k, dh_acc, ldh + k * tb4);
                    noc_async_read_page(base + c + k, mod_acc, lm + k * tb_mod);
                    noc_async_read_page(base + c + k, x_acc, lx + k * tb2);
                    noc_async_read_page(c + k, gain_acc, lg + k * tb4);
                }
                noc_async_read_barrier();
                cb_push_back(cb_dh, n);
                cb_push_back(cb_mod, n);
                cb_push_back(cb_x, n);
                cb_push_back(cb_gain, n);
            }
        }
    }
}
"""

_RMS_MOD_BWD_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/recip.h"

void kernel_main() {
    constexpr uint32_t cb_dh = get_compile_time_arg_val(0);
    constexpr uint32_t cb_mod = get_compile_time_arg_val(1);
    constexpr uint32_t cb_x = get_compile_time_arg_val(2);
    constexpr uint32_t cb_gain = get_compile_time_arg_val(3);
    constexpr uint32_t cb_hx2 = get_compile_time_arg_val(4);
    constexpr uint32_t cb_hdx = get_compile_time_arg_val(5);
    constexpr uint32_t cb_to_perm = get_compile_time_arg_val(6);
    constexpr uint32_t cb_from_perm = get_compile_time_arg_val(7);
    constexpr uint32_t cb_inv = get_compile_time_arg_val(8);
    constexpr uint32_t cb_coeff = get_compile_time_arg_val(9);
    constexpr uint32_t cb_out = get_compile_time_arg_val(10);
    constexpr uint32_t W_t = get_compile_time_arg_val(11);
    constexpr uint32_t INV_D_BITS = get_compile_time_arg_val(12);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(13);

    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    compute_kernel_hw_startup(cb_dh, cb_mod, cb_out);
    pack_reconfig_data_format(cb_out);

    for (uint32_t r = 0; r < num_tr; ++r) {
        // Pass 1: accumulate sum(x^2) and sum(dh*mod*gain*x) simultaneously in L1
        for (uint32_t c = 0; c < W_t; ++c) {
            cb_wait_front(cb_dh, 1);
            cb_wait_front(cb_mod, 1);
            cb_wait_front(cb_x, 1);
            cb_wait_front(cb_gain, 1);
            if (c > 0) {
                cb_wait_front(cb_hx2, 1);
                cb_wait_front(cb_hdx, 1);
            }
            cb_reserve_back(cb_hx2, 1);
            cb_reserve_back(cb_hdx, 1);
            if (c == W_t - 1) cb_reserve_back(cb_to_perm, 1);

            tile_regs_acquire();
            reconfig_data_format_srca(cb_x);
            copy_init(cb_x);
            copy_tile(cb_x, 0, 0);
            reconfig_data_format_srca(cb_mod);
            copy_init(cb_mod);
            copy_tile(cb_mod, 0, 2);
            reconfig_data_format_srca(cb_dh);
            copy_init(cb_dh);
            copy_tile(cb_dh, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);
            copy_init(cb_gain);
            copy_tile(cb_gain, 0, 2);
            mul_binary_tile(1, 2, 1);  // reg1 = dn = dh*mod*gain
            mul_binary_tile(1, 0, 1);  // reg1 = dn * x
            mul_binary_tile(0, 0, 0);  // reg0 = x * x
            if (c > 0) {
                copy_init(cb_hx2);
                copy_tile(cb_hx2, 0, 2);
                add_binary_tile_init();
                add_binary_tile(0, 2, 0);
                copy_init(cb_hdx);
                copy_tile(cb_hdx, 0, 2);
                add_binary_tile(1, 2, 1);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_hx2);
            pack_tile(1, cb_hdx);
            if (c == W_t - 1) pack_tile(0, cb_to_perm);
            tile_regs_release();

            cb_pop_front(cb_dh, 1);
            cb_pop_front(cb_mod, 1);
            cb_pop_front(cb_x, 1);
            cb_pop_front(cb_gain, 1);
            if (c > 0) {
                cb_pop_front(cb_hx2, 1);
                cb_pop_front(cb_hdx, 1);
            }
            cb_push_back(cb_hx2, 1);
            cb_push_back(cb_hdx, 1);
            if (c == W_t - 1) cb_push_back(cb_to_perm, 1);
        }

        // Butterfly 1: inv = 1 / sqrt(sum_x2 / D + eps)
        reconfig_data_format_srca(cb_hx2);
        for (uint32_t step = 0; step < 5u; ++step) {
            cb_wait_front(cb_hx2, 1);
            cb_wait_front(cb_from_perm, 1);
            tile_regs_acquire();
            copy_init(cb_hx2);
            copy_tile(cb_hx2, 0, 0);
            copy_init(cb_from_perm);
            copy_tile(cb_from_perm, 0, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            if (step == 4u) {
                binop_with_scalar_tile_init();
                mul_unary_tile(0, INV_D_BITS);
                add_unary_tile(0, EPS_BITS);
                sqrt_tile_init();
                sqrt_tile(0);
                recip_tile_init();
                recip_tile(0);
            }
            tile_regs_commit();
            tile_regs_wait();
            if (step < 4u) {
                cb_reserve_back(cb_hx2, 1);
                cb_reserve_back(cb_to_perm, 1);
                pack_tile(0, cb_hx2);
                pack_tile(0, cb_to_perm);
                tile_regs_release();
                cb_pop_front(cb_hx2, 1);
                cb_pop_front(cb_from_perm, 1);
                cb_push_back(cb_hx2, 1);
                cb_push_back(cb_to_perm, 1);
            } else {
                cb_reserve_back(cb_inv, 1);
                pack_tile(0, cb_inv);
                tile_regs_release();
                cb_pop_front(cb_hx2, 1);
                cb_pop_front(cb_from_perm, 1);
                cb_push_back(cb_inv, 1);
            }
        }

        // Seed Butterfly 2 with hdx -> to_perm
        cb_wait_front(cb_hdx, 1);
        cb_reserve_back(cb_to_perm, 1);
        tile_regs_acquire();
        copy_init(cb_hdx);
        copy_tile(cb_hdx, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_to_perm);
        tile_regs_release();
        cb_push_back(cb_to_perm, 1);

        // Butterfly 2: coeff = (sum_dx / D) * inv^2
        cb_wait_front(cb_inv, 1);
        for (uint32_t step = 0; step < 5u; ++step) {
            cb_wait_front(cb_hdx, 1);
            cb_wait_front(cb_from_perm, 1);
            tile_regs_acquire();
            copy_init(cb_hdx);
            copy_tile(cb_hdx, 0, 0);
            copy_init(cb_from_perm);
            copy_tile(cb_from_perm, 0, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            if (step == 4u) {
                binop_with_scalar_tile_init();
                mul_unary_tile(0, INV_D_BITS);
                copy_init(cb_inv);
                copy_tile(cb_inv, 0, 1);
                mul_binary_tile_init();
                mul_binary_tile(1, 1, 1);
                mul_binary_tile(0, 1, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            if (step < 4u) {
                cb_reserve_back(cb_hdx, 1);
                cb_reserve_back(cb_to_perm, 1);
                pack_tile(0, cb_hdx);
                pack_tile(0, cb_to_perm);
                tile_regs_release();
                cb_pop_front(cb_hdx, 1);
                cb_pop_front(cb_from_perm, 1);
                cb_push_back(cb_hdx, 1);
                cb_push_back(cb_to_perm, 1);
            } else {
                cb_reserve_back(cb_coeff, 1);
                pack_tile(0, cb_coeff);
                tile_regs_release();
                cb_pop_front(cb_hdx, 1);
                cb_pop_front(cb_from_perm, 1);
                cb_push_back(cb_coeff, 1);
            }
        }

        // Pass 2: out = (dh*mod*gain - x*coeff) * inv
        cb_wait_front(cb_coeff, 1);
        for (uint32_t c = 0; c < W_t; ++c) {
            cb_wait_front(cb_dh, 1);
            cb_wait_front(cb_mod, 1);
            cb_wait_front(cb_x, 1);
            cb_wait_front(cb_gain, 1);
            cb_reserve_back(cb_out, 1);

            tile_regs_acquire();
            reconfig_data_format_srca(cb_x);
            copy_init(cb_x);
            copy_tile(cb_x, 0, 0);
            reconfig_data_format_srca(cb_mod);
            copy_init(cb_mod);
            copy_tile(cb_mod, 0, 2);
            reconfig_data_format_srca(cb_dh);
            copy_init(cb_dh);
            copy_tile(cb_dh, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);
            copy_init(cb_gain);
            copy_tile(cb_gain, 0, 2);
            mul_binary_tile(1, 2, 1);  // reg1 = dn
            copy_init(cb_coeff);
            copy_tile(cb_coeff, 0, 2);
            mul_binary_tile(0, 2, 0);  // reg0 = x * coeff
            sub_binary_tile_init();
            sub_binary_tile(1, 0, 0);  // reg0 = dn - x * coeff
            copy_init(cb_inv);
            copy_tile(cb_inv, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);  // reg0 = (dn - x * coeff) * inv
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();

            cb_pop_front(cb_dh, 1);
            cb_pop_front(cb_mod, 1);
            cb_pop_front(cb_x, 1);
            cb_pop_front(cb_gain, 1);
            cb_push_back(cb_out, 1);
        }
        cb_pop_front(cb_inv, 1);
        cb_pop_front(cb_coeff, 1);
    }
}
"""

_RMS_MOD_BWD_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void xor_perm_fp32_tile(uint32_t src_l1, uint32_t dst_l1, uint32_t stride) {
    if (stride == 16u) {
        const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
        uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
        for (uint32_t i = 0; i < 128u; ++i) {
            d[i] = s[128u + i];
            d[128u + i] = s[i];
            d[256u + i] = s[384u + i];
            d[384u + i] = s[256u + i];
        }
    } else if (stride >= 2u) {
        const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
        uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
        const uint32_t s64 = stride >> 1;
        for (uint32_t r = 0; r < 64u; ++r) {
            const uint64_t* sr = s + r * 8u;
            uint64_t* dr = d + r * 8u;
            for (uint32_t c = 0; c < 8u; ++c) dr[c] = sr[c ^ s64];
        }
    } else {
        const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
        uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
        for (uint32_t i = 0; i < 512u; ++i) {
            const uint64_t v = s[i];
            d[i] = (v >> 32) | (v << 32);
        }
    }
}

void kernel_main() {
    constexpr uint32_t cb_to_perm = get_compile_time_arg_val(0);
    constexpr uint32_t cb_from_perm = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t W_t = get_compile_time_arg_val(3);
    constexpr auto out_args = TensorAccessorArgs<4>();
    constexpr uint32_t CHUNK = (W_t % 4u == 0u) ? 4u : ((W_t % 2u == 0u) ? 2u : 1u);

    const uint32_t start_tr = get_arg_val<uint32_t>(0);
    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    const uint32_t tb = get_tile_size(cb_out);
    const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0), tb);
    static constexpr uint32_t STRIDES[5] = {16u, 8u, 4u, 2u, 1u};

    for (uint32_t r = 0; r < num_tr; ++r) {
        for (uint32_t bfly = 0; bfly < 2u; ++bfly) {
            for (uint32_t s = 0; s < 5u; ++s) {
                cb_wait_front(cb_to_perm, 1);
                cb_reserve_back(cb_from_perm, 1);
                xor_perm_fp32_tile(get_read_ptr(cb_to_perm), get_write_ptr(cb_from_perm), STRIDES[s]);
                cb_pop_front(cb_to_perm, 1);
                cb_push_back(cb_from_perm, 1);
            }
        }
        const uint32_t base = (start_tr + r) * W_t;
        for (uint32_t c = 0; c < W_t; c += CHUNK) {
            const uint32_t n = (W_t - c < CHUNK) ? (W_t - c) : CHUNK;
            cb_wait_front(cb_out, n);
            const uint32_t lo = get_read_ptr(cb_out);
            for (uint32_t k = 0; k < n; ++k) {
                noc_async_write_page(base + c + k, out_acc, lo + k * tb);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, n);
        }
    }
    noc_async_write_barrier();
}
"""

_XHAT_MUL_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_gain = get_compile_time_arg_val(1);
    constexpr auto x_args = TensorAccessorArgs<2>();
    constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr uint32_t HD_T = 4u;

    const uint32_t start_tr = get_arg_val<uint32_t>(0);
    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    const uint32_t tb2 = get_tile_size(cb_x);
    const uint32_t tb4 = get_tile_size(cb_gain);
    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), tb2);
    const auto g_acc = TensorAccessor(g_args, get_common_arg_val<uint32_t>(1), tb4);

    cb_reserve_back(cb_gain, HD_T);
    const uint32_t lg = get_write_ptr(cb_gain);
    for (uint32_t d = 0; d < HD_T; ++d) {
        noc_async_read_page(d, g_acc, lg + d * tb4);
    }
    noc_async_read_barrier();
    cb_push_back(cb_gain, HD_T);

    for (uint32_t r = 0; r < num_tr; ++r) {
        const uint32_t base = (start_tr + r) * HD_T;
        cb_reserve_back(cb_x, HD_T);
        const uint32_t lx = get_write_ptr(cb_x);
        for (uint32_t d = 0; d < HD_T; ++d) {
            noc_async_read_page(base + d, x_acc, lx + d * tb2);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, HD_T);
    }
}
"""

_XHAT_MUL_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/recip.h"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_gain = get_compile_time_arg_val(1);
    constexpr uint32_t cb_hold = get_compile_time_arg_val(2);
    constexpr uint32_t cb_to_perm = get_compile_time_arg_val(3);
    constexpr uint32_t cb_from_perm = get_compile_time_arg_val(4);
    constexpr uint32_t cb_inv = get_compile_time_arg_val(5);
    constexpr uint32_t cb_inv_out = get_compile_time_arg_val(6);
    constexpr uint32_t cb_xh_out = get_compile_time_arg_val(7);
    constexpr uint32_t cb_nq_out = get_compile_time_arg_val(8);
    constexpr uint32_t INV_D_BITS = get_compile_time_arg_val(9);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(10);
    constexpr uint32_t HD_T = 4u;

    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    compute_kernel_hw_startup(cb_gain, cb_hold, cb_xh_out);
    pack_reconfig_data_format(cb_xh_out);
    cb_wait_front(cb_gain, HD_T);

    for (uint32_t r = 0; r < num_tr; ++r) {
        cb_wait_front(cb_x, HD_T);
        cb_reserve_back(cb_hold, 1);
        cb_reserve_back(cb_to_perm, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_x);
        copy_init(cb_x);
        copy_tile(cb_x, 0, 0);
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 0);
        for (uint32_t d = 1; d < HD_T; ++d) {
            copy_init(cb_x);
            copy_tile(cb_x, d, 1);
            mul_binary_tile_init();
            mul_binary_tile(1, 1, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_hold);
        pack_tile(0, cb_to_perm);
        tile_regs_release();
        cb_push_back(cb_hold, 1);
        cb_push_back(cb_to_perm, 1);

        reconfig_data_format_srca(cb_hold);
        for (uint32_t step = 0; step < 5u; ++step) {
            cb_wait_front(cb_hold, 1);
            cb_wait_front(cb_from_perm, 1);
            tile_regs_acquire();
            copy_init(cb_hold);
            copy_tile(cb_hold, 0, 0);
            copy_init(cb_from_perm);
            copy_tile(cb_from_perm, 0, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            if (step == 4u) {
                binop_with_scalar_tile_init();
                mul_unary_tile(0, INV_D_BITS);
                add_unary_tile(0, EPS_BITS);
                sqrt_tile_init();
                sqrt_tile(0);
                recip_tile_init();
                recip_tile(0);
            }
            tile_regs_commit();
            tile_regs_wait();
            if (step < 4u) {
                cb_reserve_back(cb_hold, 1);
                cb_reserve_back(cb_to_perm, 1);
                pack_tile(0, cb_hold);
                pack_tile(0, cb_to_perm);
                tile_regs_release();
                cb_pop_front(cb_hold, 1);
                cb_pop_front(cb_from_perm, 1);
                cb_push_back(cb_hold, 1);
                cb_push_back(cb_to_perm, 1);
            } else {
                cb_reserve_back(cb_inv, 1);
                cb_reserve_back(cb_inv_out, 1);
                pack_tile(0, cb_inv);
                pack_tile(0, cb_inv_out);
                tile_regs_release();
                cb_pop_front(cb_hold, 1);
                cb_pop_front(cb_from_perm, 1);
                cb_push_back(cb_inv, 1);
                cb_push_back(cb_inv_out, 1);
            }
        }

        cb_wait_front(cb_inv, 1);
        cb_reserve_back(cb_xh_out, HD_T);
        cb_reserve_back(cb_nq_out, HD_T);
        for (uint32_t d = 0; d < HD_T; ++d) {
            tile_regs_acquire();
            reconfig_data_format_srca(cb_x);
            copy_init(cb_x);
            copy_tile(cb_x, d, 0);
            reconfig_data_format_srca(cb_inv);
            copy_init(cb_inv);
            copy_tile(cb_inv, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            copy_init(cb_gain);
            copy_tile(cb_gain, d, 1);
            mul_binary_tile(0, 1, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_xh_out);
            pack_tile(1, cb_nq_out);
            tile_regs_release();
        }
        cb_pop_front(cb_x, HD_T);
        cb_pop_front(cb_inv, 1);
        cb_push_back(cb_xh_out, HD_T);
        cb_push_back(cb_nq_out, HD_T);
    }
    cb_pop_front(cb_gain, HD_T);
}
"""

_XHAT_MUL_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void xor_perm_fp32_tile(uint32_t src_l1, uint32_t dst_l1, uint32_t stride) {
    if (stride == 16u) {
        const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
        uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
        for (uint32_t i = 0; i < 128u; ++i) {
            d[i] = s[128u + i];
            d[128u + i] = s[i];
            d[256u + i] = s[384u + i];
            d[384u + i] = s[256u + i];
        }
    } else if (stride >= 2u) {
        const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
        uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
        const uint32_t s64 = stride >> 1;
        for (uint32_t r = 0; r < 64u; ++r) {
            const uint64_t* sr = s + r * 8u;
            uint64_t* dr = d + r * 8u;
            for (uint32_t c = 0; c < 8u; ++c) dr[c] = sr[c ^ s64];
        }
    } else {
        const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
        uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
        for (uint32_t i = 0; i < 512u; ++i) {
            const uint64_t v = s[i];
            d[i] = (v >> 32) | (v << 32);
        }
    }
}

void kernel_main() {
    constexpr uint32_t cb_to_perm = get_compile_time_arg_val(0);
    constexpr uint32_t cb_from_perm = get_compile_time_arg_val(1);
    constexpr uint32_t cb_inv_out = get_compile_time_arg_val(2);
    constexpr uint32_t cb_xh_out = get_compile_time_arg_val(3);
    constexpr uint32_t cb_nq_out = get_compile_time_arg_val(4);
    constexpr auto inv_args = TensorAccessorArgs<5>();
    constexpr auto xh_args = TensorAccessorArgs<inv_args.next_compile_time_args_offset()>();
    constexpr auto nq_args = TensorAccessorArgs<xh_args.next_compile_time_args_offset()>();
    constexpr uint32_t HD_T = 4u;

    const uint32_t start_tr = get_arg_val<uint32_t>(0);
    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    const uint32_t tb = get_tile_size(cb_xh_out);
    const auto inv_acc = TensorAccessor(inv_args, get_common_arg_val<uint32_t>(0), tb);
    const auto xh_acc = TensorAccessor(xh_args, get_common_arg_val<uint32_t>(1), tb);
    const auto nq_acc = TensorAccessor(nq_args, get_common_arg_val<uint32_t>(2), tb);
    static constexpr uint32_t STRIDES[5] = {16u, 8u, 4u, 2u, 1u};

    for (uint32_t r = 0; r < num_tr; ++r) {
        const uint32_t tr = start_tr + r;
        for (uint32_t s = 0; s < 5u; ++s) {
            cb_wait_front(cb_to_perm, 1);
            cb_reserve_back(cb_from_perm, 1);
            xor_perm_fp32_tile(get_read_ptr(cb_to_perm), get_write_ptr(cb_from_perm), STRIDES[s]);
            cb_pop_front(cb_to_perm, 1);
            cb_push_back(cb_from_perm, 1);
        }
        cb_wait_front(cb_inv_out, 1);
        noc_async_write_page(tr, inv_acc, get_read_ptr(cb_inv_out));
        noc_async_writes_flushed();
        cb_pop_front(cb_inv_out, 1);

        const uint32_t base = tr * HD_T;
        cb_wait_front(cb_xh_out, HD_T);
        cb_wait_front(cb_nq_out, HD_T);
        const uint32_t lxh = get_read_ptr(cb_xh_out);
        const uint32_t lnq = get_read_ptr(cb_nq_out);
        for (uint32_t d = 0; d < HD_T; ++d) {
            noc_async_write_page(base + d, xh_acc, lxh + d * tb);
            noc_async_write_page(base + d, nq_acc, lnq + d * tb);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_xh_out, HD_T);
        cb_pop_front(cb_nq_out, HD_T);
    }
    noc_async_write_barrier();
}
"""

_DSUM_DOT_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_a = get_compile_time_arg_val(0);
    constexpr uint32_t cb_b = get_compile_time_arg_val(1);
    constexpr auto a_args = TensorAccessorArgs<2>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr uint32_t HD_T = 4u;

    const uint32_t start_tr = get_arg_val<uint32_t>(0);
    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    const uint32_t tb = get_tile_size(cb_a);
    const auto a_acc = TensorAccessor(a_args, get_common_arg_val<uint32_t>(0), tb);
    const auto b_acc = TensorAccessor(b_args, get_common_arg_val<uint32_t>(1), tb);

    for (uint32_t r = 0; r < num_tr; ++r) {
        const uint32_t base = (start_tr + r) * HD_T;
        cb_reserve_back(cb_a, HD_T);
        cb_reserve_back(cb_b, HD_T);
        const uint32_t la = get_write_ptr(cb_a);
        const uint32_t lb = get_write_ptr(cb_b);
        for (uint32_t d = 0; d < HD_T; ++d) {
            noc_async_read_page(base + d, a_acc, la + d * tb);
            noc_async_read_page(base + d, b_acc, lb + d * tb);
        }
        noc_async_read_barrier();
        cb_push_back(cb_a, HD_T);
        cb_push_back(cb_b, HD_T);
    }
}
"""

_DSUM_DOT_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"

void kernel_main() {
    constexpr uint32_t cb_a = get_compile_time_arg_val(0);
    constexpr uint32_t cb_b = get_compile_time_arg_val(1);
    constexpr uint32_t cb_hold = get_compile_time_arg_val(2);
    constexpr uint32_t cb_to_perm = get_compile_time_arg_val(3);
    constexpr uint32_t cb_from_perm = get_compile_time_arg_val(4);
    constexpr uint32_t cb_out = get_compile_time_arg_val(5);
    constexpr uint32_t HD_T = 4u;

    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    compute_kernel_hw_startup(cb_a, cb_b, cb_out);
    reconfig_data_format_srca(cb_a);
    pack_reconfig_data_format(cb_out);

    for (uint32_t r = 0; r < num_tr; ++r) {
        cb_wait_front(cb_a, HD_T);
        cb_wait_front(cb_b, HD_T);
        cb_reserve_back(cb_hold, 1);
        cb_reserve_back(cb_to_perm, 1);
        tile_regs_acquire();
        copy_init(cb_a);
        copy_tile(cb_a, 0, 0);
        copy_init(cb_b);
        copy_tile(cb_b, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        for (uint32_t d = 1; d < HD_T; ++d) {
            copy_init(cb_a);
            copy_tile(cb_a, d, 1);
            copy_init(cb_b);
            copy_tile(cb_b, d, 2);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_hold);
        pack_tile(0, cb_to_perm);
        tile_regs_release();
        cb_pop_front(cb_a, HD_T);
        cb_pop_front(cb_b, HD_T);
        cb_push_back(cb_hold, 1);
        cb_push_back(cb_to_perm, 1);

        for (uint32_t step = 0; step < 5u; ++step) {
            cb_wait_front(cb_hold, 1);
            cb_wait_front(cb_from_perm, 1);
            tile_regs_acquire();
            copy_init(cb_hold);
            copy_tile(cb_hold, 0, 0);
            copy_init(cb_from_perm);
            copy_tile(cb_from_perm, 0, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            if (step < 4u) {
                cb_reserve_back(cb_hold, 1);
                cb_reserve_back(cb_to_perm, 1);
                pack_tile(0, cb_hold);
                pack_tile(0, cb_to_perm);
                tile_regs_release();
                cb_pop_front(cb_hold, 1);
                cb_pop_front(cb_from_perm, 1);
                cb_push_back(cb_hold, 1);
                cb_push_back(cb_to_perm, 1);
            } else {
                cb_reserve_back(cb_out, 1);
                pack_tile(0, cb_out);
                tile_regs_release();
                cb_pop_front(cb_hold, 1);
                cb_pop_front(cb_from_perm, 1);
                cb_push_back(cb_out, 1);
            }
        }
    }
}
"""

_DSUM_DOT_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void xor_perm_fp32_tile(uint32_t src_l1, uint32_t dst_l1, uint32_t stride) {
    if (stride == 16u) {
        const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
        uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
        for (uint32_t i = 0; i < 128u; ++i) {
            d[i] = s[128u + i];
            d[128u + i] = s[i];
            d[256u + i] = s[384u + i];
            d[384u + i] = s[256u + i];
        }
    } else if (stride >= 2u) {
        const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
        uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
        const uint32_t s64 = stride >> 1;
        for (uint32_t r = 0; r < 64u; ++r) {
            const uint64_t* sr = s + r * 8u;
            uint64_t* dr = d + r * 8u;
            for (uint32_t c = 0; c < 8u; ++c) dr[c] = sr[c ^ s64];
        }
    } else {
        const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
        uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
        for (uint32_t i = 0; i < 512u; ++i) {
            const uint64_t v = s[i];
            d[i] = (v >> 32) | (v << 32);
        }
    }
}

void kernel_main() {
    constexpr uint32_t cb_to_perm = get_compile_time_arg_val(0);
    constexpr uint32_t cb_from_perm = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr auto out_args = TensorAccessorArgs<3>();

    const uint32_t start_tr = get_arg_val<uint32_t>(0);
    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    const uint32_t tb = get_tile_size(cb_out);
    const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0), tb);
    static constexpr uint32_t STRIDES[5] = {16u, 8u, 4u, 2u, 1u};

    for (uint32_t r = 0; r < num_tr; ++r) {
        const uint32_t tr = start_tr + r;
        for (uint32_t s = 0; s < 5u; ++s) {
            cb_wait_front(cb_to_perm, 1);
            cb_reserve_back(cb_from_perm, 1);
            xor_perm_fp32_tile(get_read_ptr(cb_to_perm), get_write_ptr(cb_from_perm), STRIDES[s]);
            cb_pop_front(cb_to_perm, 1);
            cb_push_back(cb_from_perm, 1);
        }
        cb_wait_front(cb_out, 1);
        noc_async_write_page(tr, out_acc, get_read_ptr(cb_out));
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1);
    }
    noc_async_write_barrier();
}
"""

_ROPE_RMS_BWD_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void copy_f02_from_f13_xor(uint32_t src_l1, uint32_t dst_l1, uint64_t sign_mask) {
    const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
    uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
    for (uint32_t i = 0; i < 128u; ++i) {
        d[i] = s[128u + i] ^ sign_mask;
        d[256u + i] = s[384u + i] ^ sign_mask;
    }
}

static FORCE_INLINE void copy_f13_from_f02_xor(uint32_t src_l1, uint32_t dst_l1, uint64_t sign_mask) {
    const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
    uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
    for (uint32_t i = 0; i < 128u; ++i) {
        d[128u + i] = s[i] ^ sign_mask;
        d[384u + i] = s[256u + i] ^ sign_mask;
    }
}

static FORCE_INLINE void copy_f02_from_f02_xor(uint32_t src_l1, uint32_t dst_l1, uint64_t sign_mask) {
    const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
    uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
    for (uint32_t i = 0; i < 128u; ++i) {
        d[i] = s[i] ^ sign_mask;
        d[256u + i] = s[256u + i] ^ sign_mask;
    }
}

static FORCE_INLINE void copy_f13_from_f13_xor(uint32_t src_l1, uint32_t dst_l1, uint64_t sign_mask) {
    const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
    uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
    for (uint32_t i = 0; i < 128u; ++i) {
        d[128u + i] = s[128u + i] ^ sign_mask;
        d[384u + i] = s[384u + i] ^ sign_mask;
    }
}

static FORCE_INLINE void zero_tile(uint32_t dst_l1) {
    uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
    for (uint32_t i = 0; i < 512u; ++i) d[i] = 0ULL;
}

static FORCE_INLINE void bcast_fp32_col0_inplace(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    uint64_t* p64 = reinterpret_cast<uint64_t*>(l1_addr);
    for (uint32_t r = 0; r < 16u; ++r) {
        const uint32_t vt = p[r * 16u];
        const uint32_t vb = p[512u + r * 16u];
        const uint64_t vt64 = (uint64_t(vt) << 32) | uint64_t(vt);
        const uint64_t vb64 = (uint64_t(vb) << 32) | uint64_t(vb);
        uint64_t* f0 = p64 + r * 8u;
        uint64_t* f1 = p64 + 128u + r * 8u;
        uint64_t* f2 = p64 + 256u + r * 8u;
        uint64_t* f3 = p64 + 384u + r * 8u;
        for (uint32_t k = 0; k < 8u; ++k) {
            f0[k] = vt64;
            f1[k] = vt64;
            f2[k] = vb64;
            f3[k] = vb64;
        }
    }
}

void kernel_main() {
    constexpr uint32_t cb_d = get_compile_time_arg_val(0);
    constexpr uint32_t cb_dj = get_compile_time_arg_val(1);
    constexpr uint32_t cb_cos = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sin = get_compile_time_arg_val(3);
    constexpr uint32_t cb_xh = get_compile_time_arg_val(4);
    constexpr uint32_t cb_inv = get_compile_time_arg_val(5);
    constexpr uint32_t cb_gain = get_compile_time_arg_val(6);
    constexpr auto d_args = TensorAccessorArgs<7>();
    constexpr auto cos_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto xh_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
    constexpr auto inv_args = TensorAccessorArgs<xh_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<inv_args.next_compile_time_args_offset()>();
    constexpr uint32_t HD_T = 4u;
    constexpr uint64_t SIGN_FLIP = 0x8000000080000000ULL;

    const uint32_t start_tr = get_arg_val<uint32_t>(0);
    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    const uint32_t tb = get_tile_size(cb_d);
    const auto d_acc = TensorAccessor(d_args, get_common_arg_val<uint32_t>(0), tb);
    const auto cos_acc = TensorAccessor(cos_args, get_common_arg_val<uint32_t>(1), tb);
    const auto sin_acc = TensorAccessor(sin_args, get_common_arg_val<uint32_t>(2), tb);
    const auto xh_acc = TensorAccessor(xh_args, get_common_arg_val<uint32_t>(3), tb);
    const auto inv_acc = TensorAccessor(inv_args, get_common_arg_val<uint32_t>(4), tb);
    const auto g_acc = TensorAccessor(g_args, get_common_arg_val<uint32_t>(5), tb);
    const uint32_t s_tiles = get_common_arg_val<uint32_t>(6);

    // Pin 4 FP32 gain tiles once in L1
    cb_reserve_back(cb_gain, HD_T);
    const uint32_t lg = get_write_ptr(cb_gain);
    for (uint32_t d = 0; d < HD_T; ++d) noc_async_read_page(d, g_acc, lg + d * tb);
    noc_async_read_barrier();
    cb_push_back(cb_gain, HD_T);

    for (uint32_t r = 0; r < num_tr; ++r) {
        const uint32_t tr = start_tr + r;
        const uint32_t s_tr = tr % s_tiles;
        const uint32_t base = tr * HD_T;
        const uint32_t cs_base = s_tr * HD_T;

        cb_reserve_back(cb_d, HD_T);
        cb_reserve_back(cb_dj, HD_T);
        cb_reserve_back(cb_cos, HD_T);
        cb_reserve_back(cb_sin, HD_T);
        cb_reserve_back(cb_xh, HD_T);
        cb_reserve_back(cb_inv, 1);

        const uint32_t ld = get_write_ptr(cb_d);
        const uint32_t ldj = get_write_ptr(cb_dj);
        const uint32_t lc = get_write_ptr(cb_cos);
        const uint32_t ls = get_write_ptr(cb_sin);
        const uint32_t lxh = get_write_ptr(cb_xh);
        const uint32_t li = get_write_ptr(cb_inv);

        for (uint32_t d = 0; d < HD_T; ++d) {
            noc_async_read_page(base + d, d_acc, ld + d * tb);
            noc_async_read_page(cs_base + d, cos_acc, lc + d * tb);
            noc_async_read_page(cs_base + d, sin_acc, ls + d * tb);
            noc_async_read_page(base + d, xh_acc, lxh + d * tb);
        }
        noc_async_read_page(tr, inv_acc, li);
        noc_async_read_barrier();

        // Adjoint (-sin): invert tj sign relative to +sin -> +t[48:96] on [0:48], -t[0:48] on [48:96]
        copy_f02_from_f13_xor(ld + 1u * tb, ldj + 0u * tb, 0ULL);
        copy_f13_from_f02_xor(ld + 2u * tb, ldj + 0u * tb, 0ULL);
        copy_f02_from_f13_xor(ld + 2u * tb, ldj + 1u * tb, 0ULL);
        copy_f13_from_f02_xor(ld + 0u * tb, ldj + 1u * tb, SIGN_FLIP);
        copy_f02_from_f13_xor(ld + 0u * tb, ldj + 2u * tb, SIGN_FLIP);
        copy_f13_from_f02_xor(ld + 1u * tb, ldj + 2u * tb, SIGN_FLIP);
        zero_tile(ldj + 3u * tb);
        bcast_fp32_col0_inplace(li);

        cb_push_back(cb_d, HD_T);
        cb_push_back(cb_dj, HD_T);
        cb_push_back(cb_cos, HD_T);
        cb_push_back(cb_sin, HD_T);
        cb_push_back(cb_xh, HD_T);
        cb_push_back(cb_inv, 1);
    }
}
"""

_ROPE_RMS_BWD_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

void kernel_main() {
    constexpr uint32_t cb_d = get_compile_time_arg_val(0);
    constexpr uint32_t cb_dj = get_compile_time_arg_val(1);
    constexpr uint32_t cb_cos = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sin = get_compile_time_arg_val(3);
    constexpr uint32_t cb_xh = get_compile_time_arg_val(4);
    constexpr uint32_t cb_inv = get_compile_time_arg_val(5);
    constexpr uint32_t cb_gain = get_compile_time_arg_val(6);
    constexpr uint32_t cb_dn = get_compile_time_arg_val(7);
    constexpr uint32_t cb_hold = get_compile_time_arg_val(8);
    constexpr uint32_t cb_to_perm = get_compile_time_arg_val(9);
    constexpr uint32_t cb_from_perm = get_compile_time_arg_val(10);
    constexpr uint32_t cb_mean = get_compile_time_arg_val(11);
    constexpr uint32_t cb_out = get_compile_time_arg_val(12);
    constexpr uint32_t INV_D_BITS = get_compile_time_arg_val(13);
    constexpr uint32_t APPLY_SCALE = get_compile_time_arg_val(14);
    constexpr uint32_t SCALE_BITS = get_compile_time_arg_val(15);
    constexpr uint32_t HD_T = 4u;

    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    compute_kernel_hw_startup(cb_d, cb_cos, cb_out);
    reconfig_data_format_srca(cb_d);
    pack_reconfig_data_format(cb_out);
    cb_wait_front(cb_gain, HD_T);

    for (uint32_t r = 0; r < num_tr; ++r) {
        cb_wait_front(cb_d, HD_T);
        cb_wait_front(cb_dj, HD_T);
        cb_wait_front(cb_cos, HD_T);
        cb_wait_front(cb_sin, HD_T);
        cb_wait_front(cb_xh, HD_T);
        cb_wait_front(cb_inv, 1);

        // Stage 1: adjoint RoPE + scale + gain -> cb_dn[0..3] and sum(dn * xhat) -> cb_hold
        cb_reserve_back(cb_dn, HD_T);
        for (uint32_t d = 0; d < HD_T; ++d) {
            if (d > 0) cb_wait_front(cb_hold, 1);
            cb_reserve_back(cb_hold, 1);
            if (d == HD_T - 1) cb_reserve_back(cb_to_perm, 1);

            tile_regs_acquire();
            copy_init(cb_d);
            copy_tile(cb_d, d, 0);
            if constexpr (APPLY_SCALE != 0) {
                binop_with_scalar_tile_init();
                mul_unary_tile(0, SCALE_BITS);
            }
            copy_init(cb_cos);
            copy_tile(cb_cos, d, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);

            copy_init(cb_dj);
            copy_tile(cb_dj, d, 1);
            if constexpr (APPLY_SCALE != 0) {
                binop_with_scalar_tile_init();
                mul_unary_tile(1, SCALE_BITS);
            }
            copy_init(cb_sin);
            copy_tile(cb_sin, d, 2);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);

            add_binary_tile_init();
            add_binary_tile(0, 1, 0);  // reg0 = rope_adj(d * scale)
            copy_init(cb_gain);
            copy_tile(cb_gain, d, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);  // reg0 = dn = rope_adj * gain

            copy_init(cb_xh);
            copy_tile(cb_xh, d, 1);
            mul_binary_tile(0, 1, 1);  // reg1 = dn * xhat
            if (d > 0) {
                copy_init(cb_hold);
                copy_tile(cb_hold, 0, 2);
                add_binary_tile_init();
                add_binary_tile(1, 2, 1);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_dn);
            pack_tile(1, cb_hold);
            if (d == HD_T - 1) pack_tile(1, cb_to_perm);
            tile_regs_release();

            if (d > 0) cb_pop_front(cb_hold, 1);
            cb_push_back(cb_hold, 1);
            if (d == HD_T - 1) cb_push_back(cb_to_perm, 1);
        }
        cb_push_back(cb_dn, HD_T);
        cb_pop_front(cb_d, HD_T);
        cb_pop_front(cb_dj, HD_T);
        cb_pop_front(cb_cos, HD_T);
        cb_pop_front(cb_sin, HD_T);

        // Stage 2: 5-step butterfly -> mean = sum / 128
        for (uint32_t step = 0; step < 5u; ++step) {
            cb_wait_front(cb_hold, 1);
            cb_wait_front(cb_from_perm, 1);
            tile_regs_acquire();
            copy_init(cb_hold);
            copy_tile(cb_hold, 0, 0);
            copy_init(cb_from_perm);
            copy_tile(cb_from_perm, 0, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            if (step == 4u) {
                binop_with_scalar_tile_init();
                mul_unary_tile(0, INV_D_BITS);
            }
            tile_regs_commit();
            tile_regs_wait();
            if (step < 4u) {
                cb_reserve_back(cb_hold, 1);
                cb_reserve_back(cb_to_perm, 1);
                pack_tile(0, cb_hold);
                pack_tile(0, cb_to_perm);
                tile_regs_release();
                cb_pop_front(cb_hold, 1);
                cb_pop_front(cb_from_perm, 1);
                cb_push_back(cb_hold, 1);
                cb_push_back(cb_to_perm, 1);
            } else {
                cb_reserve_back(cb_mean, 1);
                pack_tile(0, cb_mean);
                tile_regs_release();
                cb_pop_front(cb_hold, 1);
                cb_pop_front(cb_from_perm, 1);
                cb_push_back(cb_mean, 1);
            }
        }

        // Stage 3: out[d] = (dn[d] - xhat[d] * mean) * inv from L1-pinned cb_dn & cb_xh
        cb_wait_front(cb_dn, HD_T);
        cb_wait_front(cb_mean, 1);
        cb_reserve_back(cb_out, HD_T);
        for (uint32_t d = 0; d < HD_T; ++d) {
            tile_regs_acquire();
            copy_init(cb_dn);
            copy_tile(cb_dn, d, 0);
            copy_init(cb_xh);
            copy_tile(cb_xh, d, 1);
            copy_init(cb_mean);
            copy_tile(cb_mean, 0, 2);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            copy_init(cb_inv);
            copy_tile(cb_inv, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
        }
        cb_pop_front(cb_dn, HD_T);
        cb_pop_front(cb_xh, HD_T);
        cb_pop_front(cb_mean, 1);
        cb_pop_front(cb_inv, 1);
        cb_push_back(cb_out, HD_T);
    }
    cb_pop_front(cb_gain, HD_T);
}
"""

_ROPE_RMS_BWD_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void xor_perm_fp32_tile(uint32_t src_l1, uint32_t dst_l1, uint32_t stride) {
    if (stride == 16u) {
        const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
        uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
        for (uint32_t i = 0; i < 128u; ++i) {
            d[i] = s[128u + i];
            d[128u + i] = s[i];
            d[256u + i] = s[384u + i];
            d[384u + i] = s[256u + i];
        }
    } else if (stride >= 2u) {
        const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
        uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
        const uint32_t s64 = stride >> 1;
        for (uint32_t r = 0; r < 64u; ++r) {
            const uint64_t* sr = s + r * 8u;
            uint64_t* dr = d + r * 8u;
            for (uint32_t c = 0; c < 8u; ++c) dr[c] = sr[c ^ s64];
        }
    } else {
        const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
        uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
        for (uint32_t i = 0; i < 512u; ++i) {
            const uint64_t v = s[i];
            d[i] = (v >> 32) | (v << 32);
        }
    }
}

void kernel_main() {
    constexpr uint32_t cb_to_perm = get_compile_time_arg_val(0);
    constexpr uint32_t cb_from_perm = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr auto out_args = TensorAccessorArgs<3>();
    constexpr uint32_t HD_T = 4u;

    const uint32_t start_tr = get_arg_val<uint32_t>(0);
    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    const uint32_t tb = get_tile_size(cb_out);
    const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0), tb);
    static constexpr uint32_t STRIDES[5] = {16u, 8u, 4u, 2u, 1u};

    for (uint32_t r = 0; r < num_tr; ++r) {
        for (uint32_t s = 0; s < 5u; ++s) {
            cb_wait_front(cb_to_perm, 1);
            cb_reserve_back(cb_from_perm, 1);
            xor_perm_fp32_tile(get_read_ptr(cb_to_perm), get_write_ptr(cb_from_perm), STRIDES[s]);
            cb_pop_front(cb_to_perm, 1);
            cb_push_back(cb_from_perm, 1);
        }
        const uint32_t base = (start_tr + r) * HD_T;
        cb_wait_front(cb_out, HD_T);
        const uint32_t lo = get_read_ptr(cb_out);
        for (uint32_t d = 0; d < HD_T; ++d) noc_async_write_page(base + d, out_acc, lo + d * tb);
        noc_async_writes_flushed();
        cb_pop_front(cb_out, HD_T);
    }
    noc_async_write_barrier();
}
"""

_QK_NORM_ROPE_HILO_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_gain = get_compile_time_arg_val(1);
    constexpr uint32_t cb_cos = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sin = get_compile_time_arg_val(3);
    constexpr auto x_args = TensorAccessorArgs<4>();
    constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr uint32_t HD_T = 4u;

    const uint32_t start_tr = get_arg_val<uint32_t>(0);
    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    const uint32_t tb2 = get_tile_size(cb_x);
    const uint32_t tb4 = get_tile_size(cb_gain);
    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), tb2);
    const auto g_acc = TensorAccessor(g_args, get_common_arg_val<uint32_t>(1), tb4);
    const auto cos_acc = TensorAccessor(cos_args, get_common_arg_val<uint32_t>(2), tb4);
    const auto sin_acc = TensorAccessor(sin_args, get_common_arg_val<uint32_t>(3), tb4);
    const uint32_t s_tiles = get_common_arg_val<uint32_t>(4);

    // Pin 4 FP32 gain tiles once in L1
    cb_reserve_back(cb_gain, HD_T);
    const uint32_t lg = get_write_ptr(cb_gain);
    for (uint32_t d = 0; d < HD_T; ++d) noc_async_read_page(d, g_acc, lg + d * tb4);
    noc_async_read_barrier();
    cb_push_back(cb_gain, HD_T);

    for (uint32_t r = 0; r < num_tr; ++r) {
        const uint32_t tr = start_tr + r;
        const uint32_t base = tr * HD_T;
        const uint32_t cs_base = (tr % s_tiles) * HD_T;

        cb_reserve_back(cb_x, HD_T);
        cb_reserve_back(cb_cos, HD_T);
        cb_reserve_back(cb_sin, HD_T);
        const uint32_t lx = get_write_ptr(cb_x);
        const uint32_t lc = get_write_ptr(cb_cos);
        const uint32_t ls = get_write_ptr(cb_sin);
        for (uint32_t d = 0; d < HD_T; ++d) {
            noc_async_read_page(base + d, x_acc, lx + d * tb2);
            noc_async_read_page(cs_base + d, cos_acc, lc + d * tb4);
            noc_async_read_page(cs_base + d, sin_acc, ls + d * tb4);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, HD_T);
        cb_push_back(cb_cos, HD_T);
        cb_push_back(cb_sin, HD_T);
    }
}
"""

_QK_NORM_ROPE_HILO_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/recip.h"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_gain = get_compile_time_arg_val(1);
    constexpr uint32_t cb_cos = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sin = get_compile_time_arg_val(3);
    constexpr uint32_t cb_hold = get_compile_time_arg_val(4);
    constexpr uint32_t cb_to_perm = get_compile_time_arg_val(5);
    constexpr uint32_t cb_from_perm = get_compile_time_arg_val(6);
    constexpr uint32_t cb_inv = get_compile_time_arg_val(7);
    constexpr uint32_t cb_inv_out = get_compile_time_arg_val(8);
    constexpr uint32_t cb_xh_out = get_compile_time_arg_val(9);
    constexpr uint32_t cb_nq_to_rot = get_compile_time_arg_val(10);
    constexpr uint32_t cb_nq_hold = get_compile_time_arg_val(11);
    constexpr uint32_t cb_nj_from_rot = get_compile_time_arg_val(12);
    constexpr uint32_t cb_tmp_f32 = get_compile_time_arg_val(13);
    constexpr uint32_t cb_hi_tmp = get_compile_time_arg_val(14);
    constexpr uint32_t cb_hi_out = get_compile_time_arg_val(15);
    constexpr uint32_t cb_lo_out = get_compile_time_arg_val(16);
    constexpr uint32_t INV_D_BITS = get_compile_time_arg_val(17);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(18);
    constexpr uint32_t APPLY_SCALE = get_compile_time_arg_val(19);
    constexpr uint32_t SCALE_BITS = get_compile_time_arg_val(20);
    constexpr uint32_t HD_T = 4u;

    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    compute_kernel_hw_startup(cb_gain, cb_hold, cb_xh_out);
    cb_wait_front(cb_gain, HD_T);

    for (uint32_t r = 0; r < num_tr; ++r) {
        pack_reconfig_data_format(cb_hold);
        cb_wait_front(cb_x, HD_T);

        // Pass 1: sum(x^2) across 4 pinned BF16 tiles
        cb_reserve_back(cb_hold, 1);
        cb_reserve_back(cb_to_perm, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_x);
        copy_init(cb_x);
        copy_tile(cb_x, 0, 0);
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 0);
        for (uint32_t d = 1; d < HD_T; ++d) {
            copy_init(cb_x);
            copy_tile(cb_x, d, 1);
            mul_binary_tile_init();
            mul_binary_tile(1, 1, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_hold);
        pack_tile(0, cb_to_perm);
        tile_regs_release();
        cb_push_back(cb_hold, 1);
        cb_push_back(cb_to_perm, 1);

        // 5-step butterfly -> inv = 1 / sqrt(sum/128 + eps)
        reconfig_data_format_srca(cb_hold);
        for (uint32_t step = 0; step < 5u; ++step) {
            cb_wait_front(cb_hold, 1);
            cb_wait_front(cb_from_perm, 1);
            tile_regs_acquire();
            copy_init(cb_hold);
            copy_tile(cb_hold, 0, 0);
            copy_init(cb_from_perm);
            copy_tile(cb_from_perm, 0, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            if (step == 4u) {
                binop_with_scalar_tile_init();
                mul_unary_tile(0, INV_D_BITS);
                add_unary_tile(0, EPS_BITS);
                sqrt_tile_init();
                sqrt_tile(0);
                recip_tile_init();
                recip_tile(0);
            }
            tile_regs_commit();
            tile_regs_wait();
            if (step < 4u) {
                cb_reserve_back(cb_hold, 1);
                cb_reserve_back(cb_to_perm, 1);
                pack_tile(0, cb_hold);
                pack_tile(0, cb_to_perm);
                tile_regs_release();
                cb_pop_front(cb_hold, 1);
                cb_pop_front(cb_from_perm, 1);
                cb_push_back(cb_hold, 1);
                cb_push_back(cb_to_perm, 1);
            } else {
                cb_reserve_back(cb_inv, 1);
                cb_reserve_back(cb_inv_out, 1);
                pack_tile(0, cb_inv);
                pack_tile(0, cb_inv_out);
                tile_regs_release();
                cb_pop_front(cb_hold, 1);
                cb_pop_front(cb_from_perm, 1);
                cb_push_back(cb_inv, 1);
                cb_push_back(cb_inv_out, 1);
            }
        }

        // Pass 2: emit xhat -> cb_xh_out and nq = xhat*gain -> (cb_nq_to_rot, cb_nq_hold)
        cb_wait_front(cb_inv, 1);
        cb_reserve_back(cb_xh_out, HD_T);
        cb_reserve_back(cb_nq_to_rot, HD_T);
        cb_reserve_back(cb_nq_hold, HD_T);
        for (uint32_t d = 0; d < HD_T; ++d) {
            tile_regs_acquire();
            reconfig_data_format_srca(cb_x);
            copy_init(cb_x);
            copy_tile(cb_x, d, 0);
            reconfig_data_format_srca(cb_inv);
            copy_init(cb_inv);
            copy_tile(cb_inv, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);  // reg0 = xhat
            copy_init(cb_gain);
            copy_tile(cb_gain, d, 1);
            mul_binary_tile(0, 1, 1);  // reg1 = nq = xhat * gain
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_xh_out);
            pack_tile(1, cb_nq_to_rot);
            pack_tile(1, cb_nq_hold);
            tile_regs_release();
        }
        cb_pop_front(cb_x, HD_T);
        cb_pop_front(cb_inv, 1);
        cb_push_back(cb_xh_out, HD_T);
        cb_push_back(cb_nq_to_rot, HD_T);
        cb_push_back(cb_nq_hold, HD_T);

        // Pass 3: forward RoPE (+sin) * scale -> (hi, lo) BF16
        cb_wait_front(cb_nq_hold, HD_T);
        cb_wait_front(cb_nj_from_rot, HD_T);
        cb_wait_front(cb_cos, HD_T);
        cb_wait_front(cb_sin, HD_T);
        cb_reserve_back(cb_hi_out, HD_T);
        cb_reserve_back(cb_lo_out, HD_T);
        for (uint32_t d = 0; d < HD_T; ++d) {
            cb_reserve_back(cb_tmp_f32, 1);
            cb_reserve_back(cb_hi_tmp, 1);
            tile_regs_acquire();
            reconfig_data_format_srca(cb_nq_hold);
            copy_init(cb_nq_hold);
            copy_tile(cb_nq_hold, d, 0);
            copy_init(cb_cos);
            copy_tile(cb_cos, d, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            copy_init(cb_nj_from_rot);
            copy_tile(cb_nj_from_rot, d, 1);
            copy_init(cb_sin);
            copy_tile(cb_sin, d, 2);
            mul_binary_tile(1, 2, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            if constexpr (APPLY_SCALE != 0) {
                binop_with_scalar_tile_init();
                mul_unary_tile(0, SCALE_BITS);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_tmp_f32);
            pack_tile(0, cb_tmp_f32);
            pack_reconfig_data_format(cb_hi_out);
            pack_tile(0, cb_hi_out);
            pack_tile(0, cb_hi_tmp);
            tile_regs_release();
            cb_push_back(cb_tmp_f32, 1);
            cb_push_back(cb_hi_tmp, 1);

            cb_wait_front(cb_tmp_f32, 1);
            cb_wait_front(cb_hi_tmp, 1);
            pack_reconfig_data_format(cb_lo_out);
            tile_regs_acquire();
            reconfig_data_format_srca(cb_tmp_f32);
            copy_init(cb_tmp_f32);
            copy_tile(cb_tmp_f32, 0, 0);
            reconfig_data_format_srca(cb_hi_tmp);
            copy_init(cb_hi_tmp);
            copy_tile(cb_hi_tmp, 0, 1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_lo_out);
            tile_regs_release();
            cb_pop_front(cb_tmp_f32, 1);
            cb_pop_front(cb_hi_tmp, 1);
        }
        cb_pop_front(cb_nq_hold, HD_T);
        cb_pop_front(cb_nj_from_rot, HD_T);
        cb_pop_front(cb_cos, HD_T);
        cb_pop_front(cb_sin, HD_T);
        cb_push_back(cb_hi_out, HD_T);
        cb_push_back(cb_lo_out, HD_T);
    }
    cb_pop_front(cb_gain, HD_T);
}
"""

_QK_NORM_ROPE_HILO_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void xor_perm_fp32_tile(uint32_t src_l1, uint32_t dst_l1, uint32_t stride) {
    if (stride == 16u) {
        const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
        uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
        for (uint32_t i = 0; i < 128u; ++i) {
            d[i] = s[128u + i];
            d[128u + i] = s[i];
            d[256u + i] = s[384u + i];
            d[384u + i] = s[256u + i];
        }
    } else if (stride >= 2u) {
        const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
        uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
        const uint32_t s64 = stride >> 1;
        for (uint32_t r = 0; r < 64u; ++r) {
            const uint64_t* sr = s + r * 8u;
            uint64_t* dr = d + r * 8u;
            for (uint32_t c = 0; c < 8u; ++c) dr[c] = sr[c ^ s64];
        }
    } else {
        const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
        uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
        for (uint32_t i = 0; i < 512u; ++i) {
            const uint64_t v = s[i];
            d[i] = (v >> 32) | (v << 32);
        }
    }
}

static FORCE_INLINE void copy_f02_from_f13_xor(uint32_t src_l1, uint32_t dst_l1, uint64_t sign_mask) {
    const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
    uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
    for (uint32_t i = 0; i < 128u; ++i) {
        d[i] = s[128u + i] ^ sign_mask;
        d[256u + i] = s[384u + i] ^ sign_mask;
    }
}

static FORCE_INLINE void copy_f13_from_f02_xor(uint32_t src_l1, uint32_t dst_l1, uint64_t sign_mask) {
    const uint64_t* s = reinterpret_cast<const uint64_t*>(src_l1);
    uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
    for (uint32_t i = 0; i < 128u; ++i) {
        d[128u + i] = s[i] ^ sign_mask;
        d[384u + i] = s[256u + i] ^ sign_mask;
    }
}

static FORCE_INLINE void zero_tile(uint32_t dst_l1) {
    uint64_t* d = reinterpret_cast<uint64_t*>(dst_l1);
    for (uint32_t i = 0; i < 512u; ++i) d[i] = 0ULL;
}

void kernel_main() {
    constexpr uint32_t cb_to_perm = get_compile_time_arg_val(0);
    constexpr uint32_t cb_from_perm = get_compile_time_arg_val(1);
    constexpr uint32_t cb_inv_out = get_compile_time_arg_val(2);
    constexpr uint32_t cb_xh_out = get_compile_time_arg_val(3);
    constexpr uint32_t cb_nq_to_rot = get_compile_time_arg_val(4);
    constexpr uint32_t cb_nj_from_rot = get_compile_time_arg_val(5);
    constexpr uint32_t cb_hi_out = get_compile_time_arg_val(6);
    constexpr uint32_t cb_lo_out = get_compile_time_arg_val(7);
    constexpr auto inv_args = TensorAccessorArgs<8>();
    constexpr auto xh_args = TensorAccessorArgs<inv_args.next_compile_time_args_offset()>();
    constexpr auto hi_args = TensorAccessorArgs<xh_args.next_compile_time_args_offset()>();
    constexpr auto lo_args = TensorAccessorArgs<hi_args.next_compile_time_args_offset()>();
    constexpr uint32_t HD_T = 4u;
    constexpr uint64_t SIGN_FLIP = 0x8000000080000000ULL;

    const uint32_t start_tr = get_arg_val<uint32_t>(0);
    const uint32_t num_tr = get_arg_val<uint32_t>(1);
    if (num_tr == 0) return;

    const uint32_t tb4 = get_tile_size(cb_xh_out);
    const uint32_t tb2 = get_tile_size(cb_hi_out);
    const auto inv_acc = TensorAccessor(inv_args, get_common_arg_val<uint32_t>(0), tb4);
    const auto xh_acc = TensorAccessor(xh_args, get_common_arg_val<uint32_t>(1), tb4);
    const auto hi_acc = TensorAccessor(hi_args, get_common_arg_val<uint32_t>(2), tb2);
    const auto lo_acc = TensorAccessor(lo_args, get_common_arg_val<uint32_t>(3), tb2);
    static constexpr uint32_t STRIDES[5] = {16u, 8u, 4u, 2u, 1u};

    for (uint32_t r = 0; r < num_tr; ++r) {
        const uint32_t tr = start_tr + r;
        const uint32_t base = tr * HD_T;
        for (uint32_t s = 0; s < 5u; ++s) {
            cb_wait_front(cb_to_perm, 1);
            cb_reserve_back(cb_from_perm, 1);
            xor_perm_fp32_tile(get_read_ptr(cb_to_perm), get_write_ptr(cb_from_perm), STRIDES[s]);
            cb_pop_front(cb_to_perm, 1);
            cb_push_back(cb_from_perm, 1);
        }
        cb_wait_front(cb_inv_out, 1);
        noc_async_write_page(tr, inv_acc, get_read_ptr(cb_inv_out));
        noc_async_writes_flushed();
        cb_pop_front(cb_inv_out, 1);

        // Forward (+sin) 16x16 RoPE face permutation on L1 nq -> nj
        cb_wait_front(cb_nq_to_rot, HD_T);
        cb_reserve_back(cb_nj_from_rot, HD_T);
        const uint32_t lnq = get_read_ptr(cb_nq_to_rot);
        const uint32_t lnj = get_write_ptr(cb_nj_from_rot);
        copy_f02_from_f13_xor(lnq + 1u * tb4, lnj + 0u * tb4, SIGN_FLIP);
        copy_f13_from_f02_xor(lnq + 2u * tb4, lnj + 0u * tb4, SIGN_FLIP);
        copy_f02_from_f13_xor(lnq + 2u * tb4, lnj + 1u * tb4, SIGN_FLIP);
        copy_f13_from_f02_xor(lnq + 0u * tb4, lnj + 1u * tb4, 0ULL);
        copy_f02_from_f13_xor(lnq + 0u * tb4, lnj + 2u * tb4, 0ULL);
        copy_f13_from_f02_xor(lnq + 1u * tb4, lnj + 2u * tb4, 0ULL);
        zero_tile(lnj + 3u * tb4);
        cb_pop_front(cb_nq_to_rot, HD_T);
        cb_push_back(cb_nj_from_rot, HD_T);

        // Write xhat while compute finishes Pass 3 (RoPE + hilo)!
        cb_wait_front(cb_xh_out, HD_T);
        const uint32_t lxh = get_read_ptr(cb_xh_out);
        for (uint32_t d = 0; d < HD_T; ++d) noc_async_write_page(base + d, xh_acc, lxh + d * tb4);
        noc_async_writes_flushed();
        cb_pop_front(cb_xh_out, HD_T);

        cb_wait_front(cb_hi_out, HD_T);
        cb_wait_front(cb_lo_out, HD_T);
        const uint32_t lhi = get_read_ptr(cb_hi_out);
        const uint32_t llo = get_read_ptr(cb_lo_out);
        for (uint32_t d = 0; d < HD_T; ++d) {
            noc_async_write_page(base + d, hi_acc, lhi + d * tb2);
            noc_async_write_page(base + d, lo_acc, llo + d * tb2);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_hi_out, HD_T);
        cb_pop_front(cb_lo_out, HD_T);
    }
    noc_async_write_barrier();
}
"""

_DSWIGLU_HILO_CAT_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_dsw = get_compile_time_arg_val(0);
    constexpr uint32_t cb_gt = get_compile_time_arg_val(1);
    constexpr uint32_t cb_up = get_compile_time_arg_val(2);
    constexpr uint32_t W_t = get_compile_time_arg_val(3);
    constexpr auto dsw_args = TensorAccessorArgs<4>();
    constexpr auto f1_args = TensorAccessorArgs<dsw_args.next_compile_time_args_offset()>();

    const uint32_t start_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) return;

    const uint32_t tb4 = get_tile_size(cb_dsw);
    const uint32_t tb2 = get_tile_size(cb_gt);
    const auto dsw_acc = TensorAccessor(dsw_args, get_common_arg_val<uint32_t>(0), tb4);
    const auto f1_acc = TensorAccessor(f1_args, get_common_arg_val<uint32_t>(1), tb2);

    uint32_t tr = start_tile / W_t;
    uint32_t c = start_tile - tr * W_t;
    const uint32_t W2 = 2u * W_t;

    for (uint32_t i = 0; i < num_tiles; ++i) {
        const uint32_t dsw_tid = start_tile + i;
        const uint32_t f1_gt_tid = tr * W2 + c;
        const uint32_t f1_up_tid = f1_gt_tid + W_t;
        cb_reserve_back(cb_dsw, 1);
        cb_reserve_back(cb_gt, 1);
        cb_reserve_back(cb_up, 1);
        noc_async_read_page(dsw_tid, dsw_acc, get_write_ptr(cb_dsw));
        noc_async_read_page(f1_gt_tid, f1_acc, get_write_ptr(cb_gt));
        noc_async_read_page(f1_up_tid, f1_acc, get_write_ptr(cb_up));
        noc_async_read_barrier();
        cb_push_back(cb_dsw, 1);
        cb_push_back(cb_gt, 1);
        cb_push_back(cb_up, 1);
        ++c;
        if (c == W_t) {
            c = 0u;
            ++tr;
        }
    }
}
"""

_DSWIGLU_HILO_CAT_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"

void kernel_main() {
    constexpr uint32_t cb_dsw = get_compile_time_arg_val(0);
    constexpr uint32_t cb_gt = get_compile_time_arg_val(1);
    constexpr uint32_t cb_up = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sg = get_compile_time_arg_val(3);
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(4);
    constexpr uint32_t cb_hi_tmp = get_compile_time_arg_val(5);
    constexpr uint32_t cb_gt_hi = get_compile_time_arg_val(6);
    constexpr uint32_t cb_gt_lo = get_compile_time_arg_val(7);
    constexpr uint32_t cb_up_hi = get_compile_time_arg_val(8);
    constexpr uint32_t cb_up_lo = get_compile_time_arg_val(9);
    constexpr uint32_t ONE_BITS = 0x3f800000u;
    constexpr uint32_t NEG_ONE_BITS = 0xbf800000u;

    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) return;

    compute_kernel_hw_startup(cb_dsw, cb_sg, cb_tmp);

    for (uint32_t i = 0; i < num_tiles; ++i) {
        cb_wait_front(cb_dsw, 1);
        cb_wait_front(cb_gt, 1);
        cb_wait_front(cb_up, 1);

        // Batch 1: sg = sigmoid(gt), d_up = dsw * gt * sg -> (up_hi, tmp, hi_tmp)
        cb_reserve_back(cb_sg, 1);
        cb_reserve_back(cb_tmp, 1);
        cb_reserve_back(cb_hi_tmp, 1);
        cb_reserve_back(cb_up_hi, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_gt);
        copy_init(cb_gt);
        copy_tile(cb_gt, 0, 0);
        copy_tile(cb_gt, 0, 1);
        sigmoid_tile_init();
        sigmoid_tile(0);  // reg0 = sg
        mul_binary_tile_init();
        mul_binary_tile(1, 0, 1);  // reg1 = gt * sg
        reconfig_data_format_srca(cb_dsw);
        copy_init(cb_dsw);
        copy_tile(cb_dsw, 0, 2);
        mul_binary_tile(1, 2, 1);  // reg1 = d_up
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_sg);
        pack_tile(0, cb_sg);
        pack_tile(1, cb_tmp);
        pack_reconfig_data_format(cb_up_hi);
        pack_tile(1, cb_up_hi);
        pack_tile(1, cb_hi_tmp);
        tile_regs_release();
        cb_push_back(cb_sg, 1);
        cb_push_back(cb_tmp, 1);
        cb_push_back(cb_hi_tmp, 1);
        cb_push_back(cb_up_hi, 1);

        // Batch 1b: d_up_lo = tmp - hi_tmp
        cb_wait_front(cb_tmp, 1);
        cb_wait_front(cb_hi_tmp, 1);
        cb_reserve_back(cb_up_lo, 1);
        pack_reconfig_data_format(cb_up_lo);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_tmp);
        copy_init(cb_tmp);
        copy_tile(cb_tmp, 0, 0);
        reconfig_data_format_srca(cb_hi_tmp);
        copy_init(cb_hi_tmp);
        copy_tile(cb_hi_tmp, 0, 1);
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_up_lo);
        tile_regs_release();
        cb_pop_front(cb_tmp, 1);
        cb_pop_front(cb_hi_tmp, 1);
        cb_push_back(cb_up_lo, 1);

        // Batch 2: d_gt = dsw * up * sg * (1 + gt * (1 - sg)) -> (gt_hi, tmp, hi_tmp)
        cb_wait_front(cb_sg, 1);
        cb_reserve_back(cb_tmp, 1);
        cb_reserve_back(cb_hi_tmp, 1);
        cb_reserve_back(cb_gt_hi, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_gt);
        copy_init(cb_gt);
        copy_tile(cb_gt, 0, 0);
        reconfig_data_format_srca(cb_sg);
        copy_init(cb_sg);
        copy_tile(cb_sg, 0, 1);
        copy_tile(cb_sg, 0, 2);
        binop_with_scalar_tile_init();
        mul_unary_tile(2, NEG_ONE_BITS);
        add_unary_tile(2, ONE_BITS);  // reg2 = 1 - sg
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);     // reg0 = gt * (1 - sg)
        binop_with_scalar_tile_init();
        add_unary_tile(0, ONE_BITS);  // reg0 = 1 + gt*(1 - sg)
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);     // reg0 = sg * (1 + gt*(1 - sg))
        copy_init(cb_dsw);
        copy_tile(cb_dsw, 0, 1);
        reconfig_data_format_srca(cb_up);
        copy_init(cb_up);
        copy_tile(cb_up, 0, 2);
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 1);     // reg1 = dsw * up
        mul_binary_tile(0, 1, 0);     // reg0 = d_gt
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_tmp);
        pack_tile(0, cb_tmp);
        pack_reconfig_data_format(cb_gt_hi);
        pack_tile(0, cb_gt_hi);
        pack_tile(0, cb_hi_tmp);
        tile_regs_release();
        cb_pop_front(cb_dsw, 1);
        cb_pop_front(cb_gt, 1);
        cb_pop_front(cb_up, 1);
        cb_pop_front(cb_sg, 1);
        cb_push_back(cb_tmp, 1);
        cb_push_back(cb_hi_tmp, 1);
        cb_push_back(cb_gt_hi, 1);

        // Batch 2b: d_gt_lo = tmp - hi_tmp
        cb_wait_front(cb_tmp, 1);
        cb_wait_front(cb_hi_tmp, 1);
        cb_reserve_back(cb_gt_lo, 1);
        pack_reconfig_data_format(cb_gt_lo);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_tmp);
        copy_init(cb_tmp);
        copy_tile(cb_tmp, 0, 0);
        reconfig_data_format_srca(cb_hi_tmp);
        copy_init(cb_hi_tmp);
        copy_tile(cb_hi_tmp, 0, 1);
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_gt_lo);
        tile_regs_release();
        cb_pop_front(cb_tmp, 1);
        cb_pop_front(cb_hi_tmp, 1);
        cb_push_back(cb_gt_lo, 1);
    }
}
"""

_DSWIGLU_HILO_CAT_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_gt_hi = get_compile_time_arg_val(0);
    constexpr uint32_t cb_gt_lo = get_compile_time_arg_val(1);
    constexpr uint32_t cb_up_hi = get_compile_time_arg_val(2);
    constexpr uint32_t cb_up_lo = get_compile_time_arg_val(3);
    constexpr uint32_t W_t = get_compile_time_arg_val(4);
    constexpr auto hi_args = TensorAccessorArgs<5>();
    constexpr auto lo_args = TensorAccessorArgs<hi_args.next_compile_time_args_offset()>();

    const uint32_t start_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) return;

    const uint32_t tb = get_tile_size(cb_gt_hi);
    const auto hi_acc = TensorAccessor(hi_args, get_common_arg_val<uint32_t>(0), tb);
    const auto lo_acc = TensorAccessor(lo_args, get_common_arg_val<uint32_t>(1), tb);

    uint32_t tr = start_tile / W_t;
    uint32_t c = start_tile - tr * W_t;
    const uint32_t W2 = 2u * W_t;

    for (uint32_t i = 0; i < num_tiles; ++i) {
        const uint32_t gt_tid = tr * W2 + c;
        const uint32_t up_tid = gt_tid + W_t;

        cb_wait_front(cb_up_hi, 1);
        cb_wait_front(cb_up_lo, 1);
        noc_async_write_page(up_tid, hi_acc, get_read_ptr(cb_up_hi));
        noc_async_write_page(up_tid, lo_acc, get_read_ptr(cb_up_lo));
        noc_async_writes_flushed();
        cb_pop_front(cb_up_hi, 1);
        cb_pop_front(cb_up_lo, 1);

        cb_wait_front(cb_gt_hi, 1);
        cb_wait_front(cb_gt_lo, 1);
        noc_async_write_page(gt_tid, hi_acc, get_read_ptr(cb_gt_hi));
        noc_async_write_page(gt_tid, lo_acc, get_read_ptr(cb_gt_lo));
        noc_async_writes_flushed();
        cb_pop_front(cb_gt_hi, 1);
        cb_pop_front(cb_gt_lo, 1);

        ++c;
        if (c == W_t) {
            c = 0u;
            ++tr;
        }
    }
    noc_async_write_barrier();
}
"""

_MUL_HILO_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_a = get_compile_time_arg_val(0);
    constexpr uint32_t cb_b = get_compile_time_arg_val(1);
    constexpr uint32_t CHUNK = get_compile_time_arg_val(2);
    constexpr auto a_args = TensorAccessorArgs<3>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();

    const uint32_t start_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) return;

    const uint32_t tba = get_tile_size(cb_a);
    const uint32_t tbb = get_tile_size(cb_b);
    const auto a_acc = TensorAccessor(a_args, get_common_arg_val<uint32_t>(0), tba);
    const auto b_acc = TensorAccessor(b_args, get_common_arg_val<uint32_t>(1), tbb);

    uint32_t done = 0;
    while (done < num_tiles) {
        const uint32_t n = (num_tiles - done < CHUNK) ? (num_tiles - done) : CHUNK;
        cb_reserve_back(cb_a, n);
        cb_reserve_back(cb_b, n);
        const uint32_t la = get_write_ptr(cb_a);
        const uint32_t lb = get_write_ptr(cb_b);
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_read_page(start_tile + done + i, a_acc, la + i * tba);
            noc_async_read_page(start_tile + done + i, b_acc, lb + i * tbb);
        }
        noc_async_read_barrier();
        cb_push_back(cb_a, n);
        cb_push_back(cb_b, n);
        done += n;
    }
}
"""

_MUL_HILO_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"

void kernel_main() {
    constexpr uint32_t cb_a = get_compile_time_arg_val(0);
    constexpr uint32_t cb_b = get_compile_time_arg_val(1);
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(2);
    constexpr uint32_t cb_hi_tmp = get_compile_time_arg_val(3);
    constexpr uint32_t cb_hi = get_compile_time_arg_val(4);
    constexpr uint32_t cb_lo = get_compile_time_arg_val(5);
    constexpr uint32_t CHUNK = get_compile_time_arg_val(6);

    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) return;

    compute_kernel_hw_startup(cb_a, cb_tmp, cb_hi);

    uint32_t done = 0;
    while (done < num_tiles) {
        const uint32_t n = (num_tiles - done < CHUNK) ? (num_tiles - done) : CHUNK;
        cb_wait_front(cb_a, n);
        cb_wait_front(cb_b, n);
        cb_reserve_back(cb_tmp, n);
        cb_reserve_back(cb_hi_tmp, n);
        cb_reserve_back(cb_hi, n);

        tile_regs_acquire();
        reconfig_data_format_srca(cb_a);
        copy_init(cb_a);
        for (uint32_t i = 0; i < n; ++i) copy_tile(cb_a, i, i);
        reconfig_data_format_srca(cb_b);
        copy_init(cb_b);
        for (uint32_t i = 0; i < n; ++i) copy_tile(cb_b, i, CHUNK + i);
        mul_binary_tile_init();
        for (uint32_t i = 0; i < n; ++i) mul_binary_tile(i, CHUNK + i, i);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_tmp);
        for (uint32_t i = 0; i < n; ++i) pack_tile(i, cb_tmp);
        pack_reconfig_data_format(cb_hi);
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile(i, cb_hi);
            pack_tile(i, cb_hi_tmp);
        }
        tile_regs_release();

        cb_pop_front(cb_a, n);
        cb_pop_front(cb_b, n);
        cb_push_back(cb_tmp, n);
        cb_push_back(cb_hi_tmp, n);
        cb_push_back(cb_hi, n);

        cb_wait_front(cb_tmp, n);
        cb_wait_front(cb_hi_tmp, n);
        cb_reserve_back(cb_lo, n);
        pack_reconfig_data_format(cb_lo);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_tmp);
        copy_init(cb_tmp);
        for (uint32_t i = 0; i < n; ++i) copy_tile(cb_tmp, i, i);
        reconfig_data_format_srca(cb_hi_tmp);
        copy_init(cb_hi_tmp);
        for (uint32_t i = 0; i < n; ++i) copy_tile(cb_hi_tmp, i, CHUNK + i);
        sub_binary_tile_init();
        for (uint32_t i = 0; i < n; ++i) sub_binary_tile(i, CHUNK + i, i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) pack_tile(i, cb_lo);
        tile_regs_release();

        cb_pop_front(cb_tmp, n);
        cb_pop_front(cb_hi_tmp, n);
        cb_push_back(cb_lo, n);
        done += n;
    }
}
"""


KERNEL_SOURCES: dict[str, str] = {
    "lora_hilo_reader.cpp": _HILO_READER_CPP,
    "lora_hilo_compute.cpp": _HILO_COMPUTE_CPP,
    "lora_hilo_writer.cpp": _HILO_WRITER_CPP,
    "lora_dswiglu_reader.cpp": _DSWIGLU_READER_CPP,
    "lora_dswiglu_compute.cpp": _DSWIGLU_COMPUTE_CPP,
    "lora_dswiglu_writer.cpp": _DSWIGLU_WRITER_CPP,
    "lora_rms_bwd_reader.cpp": _RMS_BWD_READER_CPP,
    "lora_rms_bwd_compute.cpp": _RMS_BWD_COMPUTE_CPP,
    "lora_rms_bwd_writer.cpp": _RMS_BWD_WRITER_CPP,
    "lora_rope_half_reader.cpp": _ROPE_HALF_READER_CPP,
    "lora_rope_half_compute.cpp": _ROPE_HALF_COMPUTE_CPP,
    "lora_rope_half_writer.cpp": _ROPE_HALF_WRITER_CPP,
    "lora_softmax_reader.cpp": _SOFTMAX_READER_CPP,
    "lora_softmax_compute.cpp": _SOFTMAX_COMPUTE_CPP,
    "lora_softmax_writer.cpp": _SOFTMAX_WRITER_CPP,
    "lora_adam_reader.cpp": _ADAM_READER_CPP,
    "lora_adam_compute.cpp": _ADAM_COMPUTE_CPP,
    "lora_adam_writer.cpp": _ADAM_WRITER_CPP,
    "lora_ds_hilo_reader.cpp": _DS_HILO_READER_CPP,
    "lora_ds_hilo_compute.cpp": _DS_HILO_COMPUTE_CPP,
    "lora_ds_hilo_writer.cpp": _DS_HILO_WRITER_CPP,
    "lora_softmax_hilo_compute.cpp": _SOFTMAX_HILO_COMPUTE_CPP,
    "lora_softmax_hilo_writer.cpp": _SOFTMAX_HILO_WRITER_CPP,
    "lora_ds_pair_hilo_reader.cpp": _DS_PAIR_HILO_READER_CPP,
    "lora_ds_pair_hilo_compute.cpp": _DS_PAIR_HILO_COMPUTE_CPP,
    "lora_rms_mod_bwd_reader.cpp": _RMS_MOD_BWD_READER_CPP,
    "lora_rms_mod_bwd_compute.cpp": _RMS_MOD_BWD_COMPUTE_CPP,
    "lora_rms_mod_bwd_writer.cpp": _RMS_MOD_BWD_WRITER_CPP,
    "lora_xhat_mul_reader.cpp": _XHAT_MUL_READER_CPP,
    "lora_xhat_mul_compute.cpp": _XHAT_MUL_COMPUTE_CPP,
    "lora_xhat_mul_writer.cpp": _XHAT_MUL_WRITER_CPP,
    "lora_dsum_dot_reader.cpp": _DSUM_DOT_READER_CPP,
    "lora_dsum_dot_compute.cpp": _DSUM_DOT_COMPUTE_CPP,
    "lora_dsum_dot_writer.cpp": _DSUM_DOT_WRITER_CPP,
    "lora_rope_rms_bwd_reader.cpp": _ROPE_RMS_BWD_READER_CPP,
    "lora_rope_rms_bwd_compute.cpp": _ROPE_RMS_BWD_COMPUTE_CPP,
    "lora_rope_rms_bwd_writer.cpp": _ROPE_RMS_BWD_WRITER_CPP,
    "lora_qk_norm_rope_hilo_reader.cpp": _QK_NORM_ROPE_HILO_READER_CPP,
    "lora_qk_norm_rope_hilo_compute.cpp": _QK_NORM_ROPE_HILO_COMPUTE_CPP,
    "lora_qk_norm_rope_hilo_writer.cpp": _QK_NORM_ROPE_HILO_WRITER_CPP,
    "lora_dswiglu_hilo_cat_reader.cpp": _DSWIGLU_HILO_CAT_READER_CPP,
    "lora_dswiglu_hilo_cat_compute.cpp": _DSWIGLU_HILO_CAT_COMPUTE_CPP,
    "lora_dswiglu_hilo_cat_writer.cpp": _DSWIGLU_HILO_CAT_WRITER_CPP,
    "lora_mul_hilo_reader.cpp": _MUL_HILO_READER_CPP,
    "lora_mul_hilo_compute.cpp": _MUL_HILO_COMPUTE_CPP,
    "lora_rms_mod_bwd_ag_res_reader.cpp": _RMS_MOD_BWD_AG_RES_READER_CPP,
    "lora_rms_mod_bwd_ag_res_compute.cpp": _RMS_MOD_BWD_AG_RES_COMPUTE_CPP,
    "lora_rms_mod_bwd_ag_res_writer.cpp": _RMS_MOD_BWD_AG_RES_WRITER_CPP,
    "lora_split_heads_hilo_reader.cpp": _SPLIT_HEADS_HILO_READER_CPP,
    "lora_merge_qkv_hilo_reader.cpp": _MERGE_QKV_HILO_READER_CPP,
}

# Named circular buffer indices (Rule 2a)
HILO_CB_IN = 0
HILO_CB_AH_TMP = 1
HILO_CB_AH = 2
HILO_CB_AL = 3
DSW_CB_DSW = 0
DSW_CB_GT = 1
DSW_CB_UP = 2
DSW_CB_SG = 3
DSW_CB_DGT = 4
DSW_CB_DUP = 5
RMS_CB_D = 0
RMS_CB_XH = 1
RMS_CB_INV = 2
RMS_CB_GAIN = 3
RMS_CB_HOLD = 4
RMS_CB_TO_PERM = 5
RMS_CB_FROM_PERM = 6
RMS_CB_MEAN = 7
RMS_CB_OUT = 8
ROPE_CB_T = 0
ROPE_CB_TJ = 1
ROPE_CB_COS = 2
ROPE_CB_SIN = 3
ROPE_CB_OUT = 4
SMX_CB_S = 0
SMX_CB_HOLD = 1
SMX_CB_TO_PERM = 2
SMX_CB_FROM_PERM = 3
SMX_CB_RMAX = 4
SMX_CB_RMAX_OUT = 5
SMX_CB_INV_Z = 6
SMX_CB_P_OUT = 7
ADAM_CB_P = 0
ADAM_CB_M = 1
ADAM_CB_V = 2
ADAM_CB_G = 3
ADAM_CB_MTMP = 4
ADAM_CB_VTMP = 5
ADAM_CB_P_OUT = 6
ADAM_CB_M_OUT = 7
ADAM_CB_V_OUT = 8
ADAM_CB_P_BF16 = 9
DSH_CB_P = 0
DSH_CB_DP = 1
DSH_CB_D = 2
DSH_CB_DS_TMP = 3
DSH_CB_HI_TMP = 4
DSH_CB_HI = 5
DSH_CB_LO = 6
SMXH_CB_P_TMP = 7
SMXH_CB_PH_TMP = 8
SMXH_CB_P_HI = 9
SMXH_CB_P_LO = 10
SMXH_CB_EXP = 11
DSPH_CB_PH = 0
DSPH_CB_PL = 1
DSPH_CB_DP = 2
DSPH_CB_D = 3
DSPH_CB_DS_TMP = 4
DSPH_CB_HI_TMP = 5
DSPH_CB_HI = 6
DSPH_CB_LO = 7
RMSM_CB_DH = 0
RMSM_CB_MOD = 1
RMSM_CB_X = 2
RMSM_CB_GAIN = 3
RMSM_CB_HX2 = 4
RMSM_CB_HDX = 5
RMSM_CB_TO_PERM = 6
RMSM_CB_FROM_PERM = 7
RMSM_CB_INV = 8
RMSM_CB_COEFF = 9
RMSM_CB_OUT = 10
XHM_CB_X = 0
XHM_CB_GAIN = 1
XHM_CB_HOLD = 2
XHM_CB_TO_PERM = 3
XHM_CB_FROM_PERM = 4
XHM_CB_INV = 5
XHM_CB_INV_OUT = 6
XHM_CB_XH_OUT = 7
XHM_CB_NQ_OUT = 8
DSD_CB_A = 0
DSD_CB_B = 1
DSD_CB_HOLD = 2
DSD_CB_TO_PERM = 3
DSD_CB_FROM_PERM = 4
DSD_CB_OUT = 5
RR_CB_D = 0
RR_CB_DJ = 1
RR_CB_COS = 2
RR_CB_SIN = 3
RR_CB_XH = 4
RR_CB_INV = 5
RR_CB_GAIN = 6
RR_CB_DN = 7
RR_CB_HOLD = 8
RR_CB_TO_PERM = 9
RR_CB_FROM_PERM = 10
RR_CB_MEAN = 11
RR_CB_OUT = 12
QKR_CB_X = 0
QKR_CB_GAIN = 1
QKR_CB_COS = 2
QKR_CB_SIN = 3
QKR_CB_HOLD = 4
QKR_CB_TO_PERM = 5
QKR_CB_FROM_PERM = 6
QKR_CB_INV = 7
QKR_CB_INV_OUT = 8
QKR_CB_XH_OUT = 9
QKR_CB_NQ_TO_ROT = 10
QKR_CB_NQ_HOLD = 11
QKR_CB_NJ_FROM_ROT = 12
QKR_CB_TMP_F32 = 13
QKR_CB_HI_TMP = 14
QKR_CB_HI_OUT = 15
QKR_CB_LO_OUT = 16
DSWC_CB_DSW = 0
DSWC_CB_GT = 1
DSWC_CB_UP = 2
DSWC_CB_SG = 3
DSWC_CB_TMP = 4
DSWC_CB_HI_TMP = 5
DSWC_CB_GT_HI = 6
DSWC_CB_GT_LO = 7
DSWC_CB_UP_HI = 8
DSWC_CB_UP_LO = 9
MH_CB_A = 0
MH_CB_B = 1
MH_CB_TMP = 2
MH_CB_HI_TMP = 3
MH_CB_HI = 4
MH_CB_LO = 5
RMSMAG_CB_DH = 0
RMSMAG_CB_MOD = 1
RMSMAG_CB_X_PIN = 2
RMSMAG_CB_GAIN = 3
RMSMAG_CB_RES = 4
RMSMAG_CB_DN_PIN = 5
RMSMAG_CB_HX2 = 6
RMSMAG_CB_HDX = 7
RMSMAG_CB_TO_PERM = 8
RMSMAG_CB_FROM_PERM = 9
RMSMAG_CB_INV = 10
RMSMAG_CB_COEFF = 11
RMSMAG_CB_OUT = 12
RMSMAG_AG_CHUNK = 2
RMSMAG_PIN_MAX_WT = 168
RMSMAG_MAX_SHARDS = 8
SELFTEST_FFN_C = 3584
SELFTEST_SMX_SP = 2048


class LoraBlackholeKernels:
    """JIT-compiled Blackhole P150 C++ backward kernels with atomic private cache and rollback."""

    def __init__(self, mesh: Any, *, kernel_dir: Path | None = None, ttnn_mod: Any = None) -> None:
        self.mesh = mesh
        self._ttnn = ttnn_mod
        kdir = Path(kernel_dir) if kernel_dir is not None else _default_kernel_dir()
        self.paths = _write_kernel_sources_atomic(kdir, KERNEL_SOURCES)
        self._meta_cache: OrderedDict[Any, Any] = OrderedDict()
        self._rt_cache: OrderedDict[int, list[Any]] = OrderedDict()
        self._comp_cache: OrderedDict[Any, Any] = OrderedDict()
        self._dev_ranges: list[Any] | None = None
        self._full_mesh_range: Any = None
        self._reader_cfg: Any = None
        self._writer_cfg: Any = None
        self._src_file_type: Any = None
        if mesh is not None:
            ttnn = self._get_ttnn()
            self._reader_cfg = ttnn.ReaderConfigDescriptor()
            self._writer_cfg = ttnn.WriterConfigDescriptor()
            self._src_file_type = ttnn.KernelDescriptor.SourceType.FILE_PATH
            grid = mesh.compute_with_storage_grid_size()
            self.nx, self.ny = int(grid.x), int(grid.y)
            self.ncores = self.nx * self.ny
            self.core_grid = ttnn.CoreRangeSet(
                {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.nx - 1, self.ny - 1))}
            )
            ms = mesh.shape
            try:
                self.mesh_cols = int(ms[1])
            except (IndexError, TypeError):
                self.mesh_cols = int(ms[0])
            if self.mesh_cols > 0:
                self._full_mesh_range = ttnn.MeshCoordinateRange(
                    ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, self.mesh_cols - 1)
                )
        else:
            self.nx = self.ny = self.ncores = 0
            self.core_grid = None
            self.mesh_cols = 0

    def _get_ttnn(self) -> Any:
        if self._ttnn is None:
            import ttnn  # type: ignore[import-not-found]
            self._ttnn = ttnn
        return self._ttnn

    def _get_dev_ranges(self) -> list[Any]:
        if self._dev_ranges is None:
            ttnn = self._get_ttnn()
            self._dev_ranges = [
                ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, d), ttnn.MeshCoordinate(0, d))
                for d in range(self.mesh_cols)
            ]
        return self._dev_ranges

    def _tile_rt(self, total_units: int) -> list[Any]:
        hit = self._rt_cache.get(total_units)
        if hit is not None:
            self._rt_cache.move_to_end(total_units)
            return hit
        ttnn = self._get_ttnn()
        base, rem = divmod(int(total_units), self.ncores)
        rt, cur = [], 0
        for y in range(self.ny):
            for x in range(self.nx):
                nt = base + (1 if (y * self.nx + x) < rem else 0)
                rt.append((ttnn.CoreCoord(x, y), [cur, nt]))
                cur += nt
        self._rt_cache[total_units] = rt
        while len(self._rt_cache) > CACHE_MAX_ENTRIES:
            self._rt_cache.popitem(last=False)
        return rt

    def _cb(self, idx: int, fmt: Any, page: int, pages: int) -> Any:
        key = ("cb", idx, fmt, page, pages)
        hit = self._meta_cache.get(key)
        if hit is not None:
            return hit
        ttnn = self._get_ttnn()
        desc = ttnn.CBDescriptor(
            total_size=page * pages,
            core_ranges=self.core_grid,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)],
        )
        self._meta_cache[key] = desc
        return desc

    def _unpack_fp32_cfg(self, fp32_cbs: tuple[int, ...]) -> Any:
        key = ("cfg", fp32_cbs)
        hit = self._meta_cache.get(key)
        if hit is not None:
            return hit
        ttnn = self._get_ttnn()
        cfg = ttnn.ComputeConfigDescriptor()
        cfg.math_fidelity = ttnn.MathFidelity.HiFi4
        cfg.fp32_dest_acc_en = True
        cfg.math_approx_mode = False
        fp32_set = set(fp32_cbs)
        cfg.unpack_to_dest_mode = [
            ttnn.UnpackToDestMode.UnpackToDestFp32 if cb in fp32_set else ttnn.UnpackToDestMode.Default
            for cb in range(NUM_CIRCULAR_BUFFERS)
        ]
        self._meta_cache[key] = cfg
        return cfg

    def _tile_rt_extra(self, total_units: int, extra: list[int]) -> list[Any]:
        base_rt = self._tile_rt(total_units)
        return [(coord, [args[0], args[1], *extra]) for coord, args in base_rt]

    def _empty_like_dtype(self, ref: Any, dtype: Any, shape: tuple[int, ...] | None = None) -> Any:
        ttnn = self._get_ttnn()
        shp = tuple(ref.shape) if shape is None else tuple(shape)
        return ttnn.empty(
            shp,
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def _run_mpd(
        self,
        io_tensors: list[Any],
        *,
        r_src: str,
        w_src: str,
        c_src: str,
        r_ct: list[int],
        w_ct: list[int],
        c_ct: list[int],
        cbs: list[Any],
        c_cfg: Any,
        rt: list[Any],
        r_common_per_dev: list[list[int]],
        w_common_per_dev: list[list[int]],
        prog_hash: int,
        c_rt: list[Any] | None = None,
    ) -> None:
        ttnn = self._get_ttnn()
        src_type = self._src_file_type if self._src_file_type is not None else ttnn.KernelDescriptor.SourceType.FILE_PATH
        r_cfg = self._reader_cfg if self._reader_cfg is not None else ttnn.ReaderConfigDescriptor()
        w_cfg = self._writer_cfg if self._writer_cfg is not None else ttnn.WriterConfigDescriptor()
        if c_rt is None:
            ckey = (c_src, prog_hash, tuple(c_ct), _rt_signature(rt))
            comp = self._comp_cache.get(ckey)
            if comp is not None:
                self._comp_cache.move_to_end(ckey)
            else:
                comp = ttnn.KernelDescriptor(
                    kernel_source=self.paths[c_src],
                    source_type=src_type,
                    core_ranges=self.core_grid,
                    compile_time_args=c_ct,
                    runtime_args=rt,
                    config=c_cfg,
                )
                self._comp_cache[ckey] = comp
                while len(self._comp_cache) > CACHE_MAX_ENTRIES:
                    self._comp_cache.popitem(last=False)
        else:
            comp = ttnn.KernelDescriptor(
                kernel_source=self.paths[c_src],
                source_type=src_type,
                core_ranges=self.core_grid,
                compile_time_args=c_ct,
                runtime_args=c_rt,
                config=c_cfg,
            )
        mpd = ttnn.MeshProgramDescriptor()
        uniform_args = (
            self._full_mesh_range is not None
            and len(r_common_per_dev) == self.mesh_cols
            and len(w_common_per_dev) == self.mesh_cols
            and all(rc == r_common_per_dev[0] for rc in r_common_per_dev[1:])
            and all(wc_ == w_common_per_dev[0] for wc_ in w_common_per_dev[1:])
        )
        if uniform_args:
            rk = ttnn.KernelDescriptor(
                kernel_source=self.paths[r_src],
                source_type=src_type,
                core_ranges=self.core_grid,
                compile_time_args=r_ct,
                runtime_args=rt,
                common_runtime_args=r_common_per_dev[0],
                config=r_cfg,
            )
            wk = ttnn.KernelDescriptor(
                kernel_source=self.paths[w_src],
                source_type=src_type,
                core_ranges=self.core_grid,
                compile_time_args=w_ct,
                runtime_args=rt,
                common_runtime_args=w_common_per_dev[0],
                config=w_cfg,
            )
            prog = ttnn.ProgramDescriptor(kernels=[rk, wk, comp], semaphores=[], cbs=cbs)
            prog.custom_program_hash = prog_hash
            mpd[self._full_mesh_range] = prog
        else:
            dev_ranges = self._get_dev_ranges()
            for d in range(self.mesh_cols):
                rk = ttnn.KernelDescriptor(
                    kernel_source=self.paths[r_src],
                    source_type=src_type,
                    core_ranges=self.core_grid,
                    compile_time_args=r_ct,
                    runtime_args=rt,
                    common_runtime_args=r_common_per_dev[d],
                    config=r_cfg,
                )
                wk = ttnn.KernelDescriptor(
                    kernel_source=self.paths[w_src],
                    source_type=src_type,
                    core_ranges=self.core_grid,
                    compile_time_args=w_ct,
                    runtime_args=rt,
                    common_runtime_args=w_common_per_dev[d],
                    config=w_cfg,
                )
                prog = ttnn.ProgramDescriptor(kernels=[rk, wk, comp], semaphores=[], cbs=cbs)
                prog.custom_program_hash = prog_hash
                mpd[dev_ranges[d]] = prog
        ttnn.generic_op(io_tensors, mpd)

    def fp32_to_bf16_hilo(self, x_f32: Any) -> tuple[Any, Any]:
        """Single-pass L1 exact FP32 -> (hi_bf16, lo_bf16) split (max_abs == 0.0 vs torch RNE)."""
        s0, s1, s2, s3 = _validate_4d(x_f32, "fp32_to_bf16_hilo.x_f32")
        ttnn = self._get_ttnn()
        n_tiles = s0 * s1 * ((s2 + TILE_SIZE - 1) // TILE_SIZE) * ((s3 + TILE_SIZE - 1) // TILE_SIZE)
        ah = al = None
        try:
            ah = self._empty_like_dtype(x_f32, ttnn.bfloat16)
            al = self._empty_like_dtype(x_f32, ttnn.bfloat16)
            r_ct = [HILO_CB_IN, HILO_CHUNK] + ttnn.TensorAccessorArgs(x_f32).get_compile_time_args()
            w_ct = (
                [HILO_CB_AH, HILO_CB_AL, HILO_CHUNK]
                + ttnn.TensorAccessorArgs(ah).get_compile_time_args()
                + ttnn.TensorAccessorArgs(al).get_compile_time_args()
            )
            c_ct = [HILO_CB_IN, HILO_CB_AH_TMP, HILO_CB_AH, HILO_CB_AL, HILO_CHUNK]
            cbs = [
                self._cb(HILO_CB_IN, ttnn.float32, FP32_TILE_BYTES, HILO_CHUNK * DOUBLE_BUF),
                self._cb(HILO_CB_AH_TMP, ttnn.bfloat16, BF16_TILE_BYTES, HILO_CHUNK),
                self._cb(HILO_CB_AH, ttnn.bfloat16, BF16_TILE_BYTES, HILO_CHUNK * DOUBLE_BUF),
                self._cb(HILO_CB_AL, ttnn.bfloat16, BF16_TILE_BYTES, HILO_CHUNK * DOUBLE_BUF),
            ]
            xa = _dev_addrs(ttnn, x_f32, self.mesh_cols)
            aha = _dev_addrs(ttnn, ah, self.mesh_cols)
            ala = _dev_addrs(ttnn, al, self.mesh_cols)
            self._run_mpd(
                [x_f32, ah, al],
                r_src="lora_hilo_reader.cpp",
                w_src="lora_hilo_writer.cpp",
                c_src="lora_hilo_compute.cpp",
                r_ct=r_ct,
                w_ct=w_ct,
                c_ct=c_ct,
                cbs=cbs,
                c_cfg=self._unpack_fp32_cfg((HILO_CB_IN,)),
                rt=self._tile_rt(n_tiles),
                r_common_per_dev=[[xa[d]] for d in range(self.mesh_cols)],
                w_common_per_dev=[[aha[d], ala[d]] for d in range(self.mesh_cols)],
                prog_hash=_stable_prog_hash(("lora_hilo_v1",)),
            )
            return ah, al
        except BaseException:
            _dealloc_on_error(ttnn, ah, al)
            raise

    def dswiglu_fp32(self, dsw: Any, gt: Any, up: Any) -> tuple[Any, Any]:
        """Fused L1 FP32 SwiGLU backward returning (d_gt, d_up)."""
        s0, s1, s2, s3 = _validate_4d(dsw, "dswiglu_fp32.dsw")
        _require_shape(gt, (s0, s1, s2, s3), "dswiglu_fp32.gt")
        _require_shape(up, (s0, s1, s2, s3), "dswiglu_fp32.up")
        ttnn = self._get_ttnn()
        n_tiles = s0 * s1 * ((s2 + TILE_SIZE - 1) // TILE_SIZE) * ((s3 + TILE_SIZE - 1) // TILE_SIZE)
        d_gt = d_up = None
        try:
            d_gt = self._empty_like_dtype(dsw, ttnn.float32)
            d_up = self._empty_like_dtype(dsw, ttnn.float32)
            r_ct = (
                [DSW_CB_DSW, DSW_CB_GT, DSW_CB_UP]
                + ttnn.TensorAccessorArgs(dsw).get_compile_time_args()
                + ttnn.TensorAccessorArgs(gt).get_compile_time_args()
                + ttnn.TensorAccessorArgs(up).get_compile_time_args()
            )
            w_ct = (
                [DSW_CB_DGT, DSW_CB_DUP]
                + ttnn.TensorAccessorArgs(d_gt).get_compile_time_args()
                + ttnn.TensorAccessorArgs(d_up).get_compile_time_args()
            )
            c_ct = [DSW_CB_DSW, DSW_CB_GT, DSW_CB_UP, DSW_CB_SG, DSW_CB_DGT, DSW_CB_DUP]
            cbs = [
                self._cb(DSW_CB_DSW, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF),
                self._cb(DSW_CB_GT, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF),
                self._cb(DSW_CB_UP, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF),
                self._cb(DSW_CB_SG, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(DSW_CB_DGT, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF),
                self._cb(DSW_CB_DUP, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF),
            ]
            da, ga, ua = _dev_addrs(ttnn, dsw, self.mesh_cols), _dev_addrs(ttnn, gt, self.mesh_cols), _dev_addrs(ttnn, up, self.mesh_cols)
            dgta, dupa = _dev_addrs(ttnn, d_gt, self.mesh_cols), _dev_addrs(ttnn, d_up, self.mesh_cols)
            self._run_mpd(
                [dsw, gt, up, d_gt, d_up],
                r_src="lora_dswiglu_reader.cpp",
                w_src="lora_dswiglu_writer.cpp",
                c_src="lora_dswiglu_compute.cpp",
                r_ct=r_ct,
                w_ct=w_ct,
                c_ct=c_ct,
                cbs=cbs,
                c_cfg=self._unpack_fp32_cfg((DSW_CB_DSW, DSW_CB_GT, DSW_CB_UP, DSW_CB_SG)),
                rt=self._tile_rt(n_tiles),
                r_common_per_dev=[[da[d], ga[d], ua[d]] for d in range(self.mesh_cols)],
                w_common_per_dev=[[dgta[d], dupa[d]] for d in range(self.mesh_cols)],
                prog_hash=_stable_prog_hash(("lora_dswiglu_v1",)),
            )
            return d_gt, d_up
        except BaseException:
            _dealloc_on_error(ttnn, d_gt, d_up)
            raise

    def rms_bwd_fp32(self, d: Any, xhat: Any, inv: Any, gain: Any) -> Any:
        """2-pass streaming L1 FP32 RMSNorm backward (<= 128 KB L1 for HDIM=128 and HID=5376)."""
        s0, s1, s2, s3 = _validate_4d(d, "rms_bwd_fp32.d", align_s2=True, align_s3=True)
        _require_shape(xhat, (s0, s1, s2, s3), "rms_bwd_fp32.xhat")
        _require_shape(inv, (s0, s1, s2, 1), "rms_bwd_fp32.inv")
        gain_shp = _validate_4d(gain, "rms_bwd_fp32.gain", exact_s3=s3)
        if gain_shp[0] != 1 or gain_shp[1] != 1 or gain_shp[2] not in (1, TILE_SIZE):
            raise LoraKernelError(f"rms_bwd_fp32.gain shape {gain_shp} != expected (1, 1, 1|{TILE_SIZE}, {s3})")
        ttnn = self._get_ttnn()
        n_tr = s0 * s1 * (s2 // TILE_SIZE)
        w_t = s3 // TILE_SIZE
        out = None
        pre_bcast = 1 if gain_shp[2] == TILE_SIZE else 0
        try:
            out = self._empty_like_dtype(d, ttnn.float32)
            r_ct = (
                [RMS_CB_D, RMS_CB_XH, RMS_CB_INV, RMS_CB_GAIN, w_t, pre_bcast]
                + ttnn.TensorAccessorArgs(d).get_compile_time_args()
                + ttnn.TensorAccessorArgs(xhat).get_compile_time_args()
                + ttnn.TensorAccessorArgs(inv).get_compile_time_args()
                + ttnn.TensorAccessorArgs(gain).get_compile_time_args()
            )
            w_ct = [RMS_CB_TO_PERM, RMS_CB_FROM_PERM, RMS_CB_OUT, w_t] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
            c_ct = [
                RMS_CB_D, RMS_CB_XH, RMS_CB_INV, RMS_CB_GAIN,
                RMS_CB_HOLD, RMS_CB_TO_PERM, RMS_CB_FROM_PERM, RMS_CB_MEAN, RMS_CB_OUT,
                w_t, _float_to_u32(1.0 / float(s3)),
            ]
            cbs = [
                self._cb(RMS_CB_D, ttnn.float32, FP32_TILE_BYTES, STREAM_CHUNK * DOUBLE_BUF),
                self._cb(RMS_CB_XH, ttnn.float32, FP32_TILE_BYTES, STREAM_CHUNK * DOUBLE_BUF),
                self._cb(RMS_CB_INV, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(RMS_CB_GAIN, ttnn.float32, FP32_TILE_BYTES, STREAM_CHUNK * DOUBLE_BUF),
                self._cb(RMS_CB_HOLD, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(RMS_CB_TO_PERM, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(RMS_CB_FROM_PERM, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(RMS_CB_MEAN, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(RMS_CB_OUT, ttnn.float32, FP32_TILE_BYTES, STREAM_CHUNK * DOUBLE_BUF),
            ]
            da, xa, ia, ga = (
                _dev_addrs(ttnn, d, self.mesh_cols),
                _dev_addrs(ttnn, xhat, self.mesh_cols),
                _dev_addrs(ttnn, inv, self.mesh_cols),
                _dev_addrs(ttnn, gain, self.mesh_cols),
            )
            oa = _dev_addrs(ttnn, out, self.mesh_cols)
            self._run_mpd(
                [d, xhat, inv, gain, out],
                r_src="lora_rms_bwd_reader.cpp",
                w_src="lora_rms_bwd_writer.cpp",
                c_src="lora_rms_bwd_compute.cpp",
                r_ct=r_ct,
                w_ct=w_ct,
                c_ct=c_ct,
                cbs=cbs,
                c_cfg=self._unpack_fp32_cfg((RMS_CB_D, RMS_CB_XH, RMS_CB_INV, RMS_CB_GAIN, RMS_CB_HOLD, RMS_CB_FROM_PERM, RMS_CB_MEAN)),
                rt=self._tile_rt(n_tr),
                r_common_per_dev=[[da[k], xa[k], ia[k], ga[k]] for k in range(self.mesh_cols)],
                w_common_per_dev=[[oa[k]] for k in range(self.mesh_cols)],
                prog_hash=_stable_prog_hash(("lora_rms_bwd_v3", w_t, pre_bcast)),
            )
            return out
        except BaseException:
            _dealloc_on_error(ttnn, out)
            raise

    def rope_half_fp32(self, t: Any, cos: Any, sin: Any, *, adjoint: bool = False) -> Any:
        """16x16 face-aware L1 FP32 RoPE (+sin or -sin adjoint) for HDIM=128, ROT=96, HALF=48."""
        s0, s1, s2, _s3 = _validate_4d(t, "rope_half_fp32.t", align_s2=True, exact_s3=HEAD_DIM)
        _require_shape(cos, (1, 1, s2, HEAD_DIM), "rope_half_fp32.cos")
        _require_shape(sin, (1, 1, s2, HEAD_DIM), "rope_half_fp32.sin")
        ttnn = self._get_ttnn()
        s_t = s2 // TILE_SIZE
        n_tr = s0 * s1 * s_t
        adj_bit = 1 if adjoint else 0
        out = None
        try:
            out = self._empty_like_dtype(t, ttnn.float32)
            r_ct = (
                [ROPE_CB_T, ROPE_CB_TJ, ROPE_CB_COS, ROPE_CB_SIN, adj_bit]
                + ttnn.TensorAccessorArgs(t).get_compile_time_args()
                + ttnn.TensorAccessorArgs(cos).get_compile_time_args()
                + ttnn.TensorAccessorArgs(sin).get_compile_time_args()
            )
            w_ct = [ROPE_CB_OUT] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
            c_ct = [ROPE_CB_T, ROPE_CB_TJ, ROPE_CB_COS, ROPE_CB_SIN, ROPE_CB_OUT]
            cbs = [
                self._cb(ROPE_CB_T, ttnn.float32, FP32_TILE_BYTES, HEAD_TILES * DOUBLE_BUF),
                self._cb(ROPE_CB_TJ, ttnn.float32, FP32_TILE_BYTES, HEAD_TILES * DOUBLE_BUF),
                self._cb(ROPE_CB_COS, ttnn.float32, FP32_TILE_BYTES, HEAD_TILES * DOUBLE_BUF),
                self._cb(ROPE_CB_SIN, ttnn.float32, FP32_TILE_BYTES, HEAD_TILES * DOUBLE_BUF),
                self._cb(ROPE_CB_OUT, ttnn.float32, FP32_TILE_BYTES, HEAD_TILES * DOUBLE_BUF),
            ]
            ta, ca, sa = (
                _dev_addrs(ttnn, t, self.mesh_cols),
                _dev_addrs(ttnn, cos, self.mesh_cols),
                _dev_addrs(ttnn, sin, self.mesh_cols),
            )
            oa = _dev_addrs(ttnn, out, self.mesh_cols)
            self._run_mpd(
                [t, cos, sin, out],
                r_src="lora_rope_half_reader.cpp",
                w_src="lora_rope_half_writer.cpp",
                c_src="lora_rope_half_compute.cpp",
                r_ct=r_ct,
                w_ct=w_ct,
                c_ct=c_ct,
                cbs=cbs,
                c_cfg=self._unpack_fp32_cfg((ROPE_CB_T, ROPE_CB_TJ, ROPE_CB_COS, ROPE_CB_SIN)),
                rt=self._tile_rt(n_tr),
                r_common_per_dev=[[ta[k], ca[k], sa[k], s_t] for k in range(self.mesh_cols)],
                w_common_per_dev=[[oa[k]] for k in range(self.mesh_cols)],
                prog_hash=_stable_prog_hash(("lora_rope_half_v1", adj_bit)),
            )
            return out
        except BaseException:
            _dealloc_on_error(ttnn, out)
            raise

    def softmax_xp_max_fp32(self, s_f32: Any, valid_cols: int = 0, neg_inf: float = -1e9) -> tuple[Any, Any]:
        """3-pass streaming L1 exact FP32 softmax returning (P [1,hc,Sp,Sp], row_max [1,hc,Sp,1])."""
        s0, s1, s2, s3 = _validate_4d(s_f32, "softmax_xp_max_fp32.s_f32", align_s2=True, align_s3=True)
        valid_in_last = _resolve_tail_valid(valid_cols, s3, "softmax_xp_max_fp32.valid_cols")
        ttnn = self._get_ttnn()
        n_tr = s0 * s1 * (s2 // TILE_SIZE)
        w_t = s3 // TILE_SIZE
        pin_s = 1 if w_t <= SOFTMAX_PIN_MAX_WT else 0
        s_pages = w_t if pin_s else DOUBLE_BUF
        neg_inf_u = _float_to_u32(neg_inf)
        p_out = rmax_out = None
        try:
            p_out = self._empty_like_dtype(s_f32, ttnn.float32)
            rmax_out = self._empty_like_dtype(s_f32, ttnn.float32, shape=(s0, s1, s2, 1))
            r_ct = [SMX_CB_S, w_t, pin_s, valid_in_last, neg_inf_u] + ttnn.TensorAccessorArgs(s_f32).get_compile_time_args()
            w_ct = (
                [SMX_CB_TO_PERM, SMX_CB_FROM_PERM, SMX_CB_RMAX_OUT, SMX_CB_P_OUT, w_t]
                + ttnn.TensorAccessorArgs(p_out).get_compile_time_args()
                + ttnn.TensorAccessorArgs(rmax_out).get_compile_time_args()
            )
            c_ct = [
                SMX_CB_S, SMX_CB_HOLD, SMX_CB_TO_PERM, SMX_CB_FROM_PERM,
                SMX_CB_RMAX, SMX_CB_RMAX_OUT, SMX_CB_INV_Z, SMX_CB_P_OUT,
                w_t, pin_s,
            ]
            cbs = [
                self._cb(SMX_CB_S, ttnn.float32, FP32_TILE_BYTES, s_pages),
                self._cb(SMX_CB_HOLD, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(SMX_CB_TO_PERM, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(SMX_CB_FROM_PERM, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(SMX_CB_RMAX, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(SMX_CB_RMAX_OUT, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(SMX_CB_INV_Z, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(SMX_CB_P_OUT, ttnn.float32, FP32_TILE_BYTES, STREAM_CHUNK * DOUBLE_BUF),
            ]
            sa = _dev_addrs(ttnn, s_f32, self.mesh_cols)
            pa, ma = _dev_addrs(ttnn, p_out, self.mesh_cols), _dev_addrs(ttnn, rmax_out, self.mesh_cols)
            self._run_mpd(
                [s_f32, p_out, rmax_out],
                r_src="lora_softmax_reader.cpp",
                w_src="lora_softmax_writer.cpp",
                c_src="lora_softmax_compute.cpp",
                r_ct=r_ct,
                w_ct=w_ct,
                c_ct=c_ct,
                cbs=cbs,
                c_cfg=self._unpack_fp32_cfg((SMX_CB_S, SMX_CB_HOLD, SMX_CB_FROM_PERM, SMX_CB_RMAX, SMX_CB_INV_Z)),
                rt=self._tile_rt(n_tr),
                r_common_per_dev=[[sa[k]] for k in range(self.mesh_cols)],
                w_common_per_dev=[[pa[k], ma[k]] for k in range(self.mesh_cols)],
                prog_hash=_stable_prog_hash(("lora_softmax_v3", w_t, pin_s, valid_in_last, neg_inf_u)),
            )
            return p_out, rmax_out
        except BaseException:
            _dealloc_on_error(ttnn, p_out, rmax_out)
            raise

    def adam_step_fp32_to_bf16(
        self,
        p_f32: Any,
        m_f32: Any,
        v_f32: Any,
        g_f32: Any,
        *,
        b1: float,
        b2: float,
        inv_c1: float,
        inv_c2: float,
        lr: float,
        eps: float,
    ) -> tuple[Any, Any, Any, Any]:
        """Single-pass L1 fused FP32 Adam step returning (p_new_f32, m_new_f32, v_new_f32, p_new_bf16)."""
        s0, s1, s2, s3 = _validate_4d(p_f32, "adam_step_fp32_to_bf16.p_f32")
        _require_shape(m_f32, (s0, s1, s2, s3), "adam_step_fp32_to_bf16.m_f32")
        _require_shape(v_f32, (s0, s1, s2, s3), "adam_step_fp32_to_bf16.v_f32")
        _require_shape(g_f32, (s0, s1, s2, s3), "adam_step_fp32_to_bf16.g_f32")
        _validate_adam_scalars(b1=b1, b2=b2, inv_c1=inv_c1, inv_c2=inv_c2, lr=lr, eps=eps)
        ttnn = self._get_ttnn()
        n_tiles = s0 * s1 * ((s2 + TILE_SIZE - 1) // TILE_SIZE) * ((s3 + TILE_SIZE - 1) // TILE_SIZE)
        p_out = m_out = v_out = p_bf16 = None
        try:
            p_out = self._empty_like_dtype(p_f32, ttnn.float32)
            m_out = self._empty_like_dtype(p_f32, ttnn.float32)
            v_out = self._empty_like_dtype(p_f32, ttnn.float32)
            p_bf16 = self._empty_like_dtype(p_f32, ttnn.bfloat16)
            r_ct = (
                [ADAM_CB_P, ADAM_CB_M, ADAM_CB_V, ADAM_CB_G]
                + ttnn.TensorAccessorArgs(p_f32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(m_f32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(v_f32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(g_f32).get_compile_time_args()
            )
            w_ct = (
                [ADAM_CB_P_OUT, ADAM_CB_M_OUT, ADAM_CB_V_OUT, ADAM_CB_P_BF16]
                + ttnn.TensorAccessorArgs(p_out).get_compile_time_args()
                + ttnn.TensorAccessorArgs(m_out).get_compile_time_args()
                + ttnn.TensorAccessorArgs(v_out).get_compile_time_args()
                + ttnn.TensorAccessorArgs(p_bf16).get_compile_time_args()
            )
            b1_u = _float_to_u32(b1)
            omb1_u = _float_to_u32(1.0 - b1)
            b2_u = _float_to_u32(b2)
            omb2_u = _float_to_u32(1.0 - b2)
            eps_u = _float_to_u32(eps)
            c_ct = [
                ADAM_CB_P, ADAM_CB_M, ADAM_CB_V, ADAM_CB_G,
                ADAM_CB_MTMP, ADAM_CB_VTMP,
                ADAM_CB_P_OUT, ADAM_CB_M_OUT, ADAM_CB_V_OUT, ADAM_CB_P_BF16,
                b1_u, omb1_u, b2_u, omb2_u, eps_u,
            ]
            cbs = [
                self._cb(ADAM_CB_P, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF),
                self._cb(ADAM_CB_M, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF),
                self._cb(ADAM_CB_V, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF),
                self._cb(ADAM_CB_G, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF),
                self._cb(ADAM_CB_MTMP, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(ADAM_CB_VTMP, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(ADAM_CB_P_OUT, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF),
                self._cb(ADAM_CB_M_OUT, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF),
                self._cb(ADAM_CB_V_OUT, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF),
                self._cb(ADAM_CB_P_BF16, ttnn.bfloat16, BF16_TILE_BYTES, DOUBLE_BUF),
            ]
            pa, ma, va, ga = (
                _dev_addrs(ttnn, p_f32, self.mesh_cols),
                _dev_addrs(ttnn, m_f32, self.mesh_cols),
                _dev_addrs(ttnn, v_f32, self.mesh_cols),
                _dev_addrs(ttnn, g_f32, self.mesh_cols),
            )
            poa, moa, voa, pba = (
                _dev_addrs(ttnn, p_out, self.mesh_cols),
                _dev_addrs(ttnn, m_out, self.mesh_cols),
                _dev_addrs(ttnn, v_out, self.mesh_cols),
                _dev_addrs(ttnn, p_bf16, self.mesh_cols),
            )
            c_rt = self._tile_rt_extra(n_tiles, [_float_to_u32(inv_c2), _float_to_u32(float(lr) * float(inv_c1))])
            self._run_mpd(
                [p_f32, m_f32, v_f32, g_f32, p_out, m_out, v_out, p_bf16],
                r_src="lora_adam_reader.cpp",
                w_src="lora_adam_writer.cpp",
                c_src="lora_adam_compute.cpp",
                r_ct=r_ct,
                w_ct=w_ct,
                c_ct=c_ct,
                cbs=cbs,
                c_cfg=self._unpack_fp32_cfg((ADAM_CB_P, ADAM_CB_M, ADAM_CB_V, ADAM_CB_G, ADAM_CB_MTMP, ADAM_CB_VTMP)),
                rt=self._tile_rt(n_tiles),
                c_rt=c_rt,
                r_common_per_dev=[[pa[k], ma[k], va[k], ga[k]] for k in range(self.mesh_cols)],
                w_common_per_dev=[[poa[k], moa[k], voa[k], pba[k]] for k in range(self.mesh_cols)],
                prog_hash=_stable_prog_hash(("lora_adam_v1", b1_u, b2_u, eps_u)),
            )
            return p_out, m_out, v_out, p_bf16
        except BaseException:
            _dealloc_on_error(ttnn, p_out, m_out, v_out, p_bf16)
            raise

    def ds_hilo_fp32(self, p_f32: Any, dp_f32: Any, d_f32: Any) -> tuple[Any, Any]:
        """Fused L1 dS = P * (dP - D) -> (dS_hi, dS_lo) BF16 with zero intermediate DRAM write."""
        s0, s1, s2, s3 = _validate_4d(p_f32, "ds_hilo_fp32.p_f32", align_s2=True, align_s3=True)
        _require_shape(dp_f32, (s0, s1, s2, s3), "ds_hilo_fp32.dp_f32")
        _require_shape(d_f32, (s0, s1, s2, 1), "ds_hilo_fp32.d_f32")
        ttnn = self._get_ttnn()
        n_tr = s0 * s1 * (s2 // TILE_SIZE)
        w_t = s3 // TILE_SIZE
        dsh = dsl = None
        try:
            dsh = self._empty_like_dtype(p_f32, ttnn.bfloat16)
            dsl = self._empty_like_dtype(p_f32, ttnn.bfloat16)
            r_ct = (
                [DSH_CB_P, DSH_CB_DP, DSH_CB_D, w_t]
                + ttnn.TensorAccessorArgs(p_f32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(dp_f32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(d_f32).get_compile_time_args()
            )
            w_ct = (
                [DSH_CB_HI, DSH_CB_LO, w_t]
                + ttnn.TensorAccessorArgs(dsh).get_compile_time_args()
                + ttnn.TensorAccessorArgs(dsl).get_compile_time_args()
            )
            c_ct = [DSH_CB_P, DSH_CB_DP, DSH_CB_D, DSH_CB_DS_TMP, DSH_CB_HI_TMP, DSH_CB_HI, DSH_CB_LO, w_t]
            cbs = [
                self._cb(DSH_CB_P, ttnn.float32, FP32_TILE_BYTES, STREAM_CHUNK * DOUBLE_BUF),
                self._cb(DSH_CB_DP, ttnn.float32, FP32_TILE_BYTES, STREAM_CHUNK * DOUBLE_BUF),
                self._cb(DSH_CB_D, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(DSH_CB_DS_TMP, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(DSH_CB_HI_TMP, ttnn.bfloat16, BF16_TILE_BYTES, 1),
                self._cb(DSH_CB_HI, ttnn.bfloat16, BF16_TILE_BYTES, STREAM_CHUNK * DOUBLE_BUF),
                self._cb(DSH_CB_LO, ttnn.bfloat16, BF16_TILE_BYTES, STREAM_CHUNK * DOUBLE_BUF),
            ]
            pa, dpa, da = (
                _dev_addrs(ttnn, p_f32, self.mesh_cols),
                _dev_addrs(ttnn, dp_f32, self.mesh_cols),
                _dev_addrs(ttnn, d_f32, self.mesh_cols),
            )
            ha, la = _dev_addrs(ttnn, dsh, self.mesh_cols), _dev_addrs(ttnn, dsl, self.mesh_cols)
            self._run_mpd(
                [p_f32, dp_f32, d_f32, dsh, dsl],
                r_src="lora_ds_hilo_reader.cpp",
                w_src="lora_ds_hilo_writer.cpp",
                c_src="lora_ds_hilo_compute.cpp",
                r_ct=r_ct,
                w_ct=w_ct,
                c_ct=c_ct,
                cbs=cbs,
                c_cfg=self._unpack_fp32_cfg((DSH_CB_P, DSH_CB_DP, DSH_CB_D, DSH_CB_DS_TMP)),
                rt=self._tile_rt(n_tr),
                r_common_per_dev=[[pa[k], dpa[k], da[k]] for k in range(self.mesh_cols)],
                w_common_per_dev=[[ha[k], la[k]] for k in range(self.mesh_cols)],
                prog_hash=_stable_prog_hash(("lora_ds_hilo_v2", w_t)),
            )
            return dsh, dsl
        except BaseException:
            _dealloc_on_error(ttnn, dsh, dsl)
            raise

    def softmax_xp_hilo_max_fp32(
        self, s_f32: Any, valid_cols: int = 0, neg_inf: float = -1e9
    ) -> tuple[Any, Any, Any]:
        """3-pass L1 exact FP32 softmax emitting (P_hi_bf16, P_lo_bf16, row_max_f32) with optional tail-col mask."""
        s0, s1, s2, s3 = _validate_4d(s_f32, "softmax_xp_hilo_max_fp32.s_f32", align_s2=True, align_s3=True)
        valid_in_last = _resolve_tail_valid(valid_cols, s3, "softmax_xp_hilo_max_fp32.valid_cols")
        ttnn = self._get_ttnn()
        n_tr = s0 * s1 * (s2 // TILE_SIZE)
        w_t = s3 // TILE_SIZE
        pin_s = 1 if w_t <= SOFTMAX_PIN_MAX_WT else 0
        s_pages = w_t if pin_s else DOUBLE_BUF
        neg_inf_u = _float_to_u32(neg_inf)
        p_hi = p_lo = rmax_out = None
        try:
            p_hi = self._empty_like_dtype(s_f32, ttnn.bfloat16)
            p_lo = self._empty_like_dtype(s_f32, ttnn.bfloat16)
            rmax_out = self._empty_like_dtype(s_f32, ttnn.float32, shape=(s0, s1, s2, 1))
            r_ct = [SMX_CB_S, w_t, pin_s, valid_in_last, neg_inf_u] + ttnn.TensorAccessorArgs(s_f32).get_compile_time_args()
            w_ct = (
                [SMX_CB_TO_PERM, SMX_CB_FROM_PERM, SMX_CB_RMAX_OUT, SMXH_CB_P_HI, SMXH_CB_P_LO, w_t]
                + ttnn.TensorAccessorArgs(p_hi).get_compile_time_args()
                + ttnn.TensorAccessorArgs(p_lo).get_compile_time_args()
                + ttnn.TensorAccessorArgs(rmax_out).get_compile_time_args()
            )
            c_ct = [
                SMX_CB_S, SMX_CB_HOLD, SMX_CB_TO_PERM, SMX_CB_FROM_PERM,
                SMX_CB_RMAX, SMX_CB_RMAX_OUT, SMX_CB_INV_Z,
                SMXH_CB_P_TMP, SMXH_CB_PH_TMP, SMXH_CB_P_HI, SMXH_CB_P_LO,
                SMXH_CB_EXP, w_t, pin_s,
            ]
            exp_pages = w_t if pin_s else 1
            cbs = [
                self._cb(SMX_CB_S, ttnn.float32, FP32_TILE_BYTES, s_pages),
                self._cb(SMX_CB_HOLD, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(SMX_CB_TO_PERM, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(SMX_CB_FROM_PERM, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(SMX_CB_RMAX, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(SMX_CB_RMAX_OUT, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(SMX_CB_INV_Z, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(SMXH_CB_P_TMP, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(SMXH_CB_PH_TMP, ttnn.bfloat16, BF16_TILE_BYTES, 1),
                self._cb(SMXH_CB_P_HI, ttnn.bfloat16, BF16_TILE_BYTES, STREAM_CHUNK * DOUBLE_BUF),
                self._cb(SMXH_CB_P_LO, ttnn.bfloat16, BF16_TILE_BYTES, STREAM_CHUNK * DOUBLE_BUF),
                self._cb(SMXH_CB_EXP, ttnn.float32, FP32_TILE_BYTES, exp_pages),
            ]
            sa = _dev_addrs(ttnn, s_f32, self.mesh_cols)
            pha, pla, ma = (
                _dev_addrs(ttnn, p_hi, self.mesh_cols),
                _dev_addrs(ttnn, p_lo, self.mesh_cols),
                _dev_addrs(ttnn, rmax_out, self.mesh_cols),
            )
            self._run_mpd(
                [s_f32, p_hi, p_lo, rmax_out],
                r_src="lora_softmax_reader.cpp",
                w_src="lora_softmax_hilo_writer.cpp",
                c_src="lora_softmax_hilo_compute.cpp",
                r_ct=r_ct,
                w_ct=w_ct,
                c_ct=c_ct,
                cbs=cbs,
                c_cfg=self._unpack_fp32_cfg(
                    (SMX_CB_S, SMX_CB_HOLD, SMX_CB_FROM_PERM, SMX_CB_RMAX, SMX_CB_INV_Z, SMXH_CB_P_TMP, SMXH_CB_EXP)
                ),
                rt=self._tile_rt(n_tr),
                r_common_per_dev=[[sa[k]] for k in range(self.mesh_cols)],
                w_common_per_dev=[[pha[k], pla[k], ma[k]] for k in range(self.mesh_cols)],
                prog_hash=_stable_prog_hash(("lora_softmax_hilo_v3", w_t, pin_s, valid_in_last, neg_inf_u)),
            )
            return p_hi, p_lo, rmax_out
        except BaseException:
            _dealloc_on_error(ttnn, p_hi, p_lo, rmax_out)
            raise

    def ds_hilo_from_pair_fp32(self, p_hi: Any, p_lo: Any, dp_f32: Any, d_f32: Any) -> tuple[Any, Any]:
        """Fused L1 dS = (P_hi + P_lo) * (dP - D) -> (dS_hi, dS_lo) BF16 with zero P_f32 DRAM traffic."""
        s0, s1, s2, s3 = _validate_4d(dp_f32, "ds_hilo_from_pair_fp32.dp_f32", align_s2=True, align_s3=True)
        _require_shape(p_hi, (s0, s1, s2, s3), "ds_hilo_from_pair_fp32.p_hi")
        _require_shape(p_lo, (s0, s1, s2, s3), "ds_hilo_from_pair_fp32.p_lo")
        _require_shape(d_f32, (s0, s1, s2, 1), "ds_hilo_from_pair_fp32.d_f32")
        ttnn = self._get_ttnn()
        n_tr = s0 * s1 * (s2 // TILE_SIZE)
        w_t = s3 // TILE_SIZE
        dsh = dsl = None
        try:
            dsh = self._empty_like_dtype(dp_f32, ttnn.bfloat16)
            dsl = self._empty_like_dtype(dp_f32, ttnn.bfloat16)
            r_ct = (
                [DSPH_CB_PH, DSPH_CB_PL, DSPH_CB_DP, DSPH_CB_D, w_t]
                + ttnn.TensorAccessorArgs(p_hi).get_compile_time_args()
                + ttnn.TensorAccessorArgs(p_lo).get_compile_time_args()
                + ttnn.TensorAccessorArgs(dp_f32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(d_f32).get_compile_time_args()
            )
            w_ct = (
                [DSPH_CB_HI, DSPH_CB_LO, w_t]
                + ttnn.TensorAccessorArgs(dsh).get_compile_time_args()
                + ttnn.TensorAccessorArgs(dsl).get_compile_time_args()
            )
            c_ct = [
                DSPH_CB_PH, DSPH_CB_PL, DSPH_CB_DP, DSPH_CB_D,
                DSPH_CB_DS_TMP, DSPH_CB_HI_TMP, DSPH_CB_HI, DSPH_CB_LO, w_t,
            ]
            cbs = [
                self._cb(DSPH_CB_PH, ttnn.bfloat16, BF16_TILE_BYTES, STREAM_CHUNK * DOUBLE_BUF),
                self._cb(DSPH_CB_PL, ttnn.bfloat16, BF16_TILE_BYTES, STREAM_CHUNK * DOUBLE_BUF),
                self._cb(DSPH_CB_DP, ttnn.float32, FP32_TILE_BYTES, STREAM_CHUNK * DOUBLE_BUF),
                self._cb(DSPH_CB_D, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(DSPH_CB_DS_TMP, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(DSPH_CB_HI_TMP, ttnn.bfloat16, BF16_TILE_BYTES, 1),
                self._cb(DSPH_CB_HI, ttnn.bfloat16, BF16_TILE_BYTES, STREAM_CHUNK * DOUBLE_BUF),
                self._cb(DSPH_CB_LO, ttnn.bfloat16, BF16_TILE_BYTES, STREAM_CHUNK * DOUBLE_BUF),
            ]
            pha, pla, dpa, da = (
                _dev_addrs(ttnn, p_hi, self.mesh_cols),
                _dev_addrs(ttnn, p_lo, self.mesh_cols),
                _dev_addrs(ttnn, dp_f32, self.mesh_cols),
                _dev_addrs(ttnn, d_f32, self.mesh_cols),
            )
            ha, la = _dev_addrs(ttnn, dsh, self.mesh_cols), _dev_addrs(ttnn, dsl, self.mesh_cols)
            self._run_mpd(
                [p_hi, p_lo, dp_f32, d_f32, dsh, dsl],
                r_src="lora_ds_pair_hilo_reader.cpp",
                w_src="lora_ds_hilo_writer.cpp",
                c_src="lora_ds_pair_hilo_compute.cpp",
                r_ct=r_ct,
                w_ct=w_ct,
                c_ct=c_ct,
                cbs=cbs,
                c_cfg=self._unpack_fp32_cfg((DSPH_CB_DP, DSPH_CB_D, DSPH_CB_DS_TMP)),
                rt=self._tile_rt(n_tr),
                r_common_per_dev=[[pha[k], pla[k], dpa[k], da[k]] for k in range(self.mesh_cols)],
                w_common_per_dev=[[ha[k], la[k]] for k in range(self.mesh_cols)],
                prog_hash=_stable_prog_hash(("lora_ds_pair_hilo_v1", w_t)),
            )
            return dsh, dsl
        except BaseException:
            _dealloc_on_error(ttnn, dsh, dsl)
            raise

    def rms_mod_bwd_fp32(self, dh_f32: Any, mod_t: Any, x_bf16: Any, gain_32_f32: Any, eps: float = 1e-5) -> Any:
        """Fused L1 xhat+inv + (dh*mod) + RMSNorm backward from BF16 x & BF16/FP32 mod + [1,1,32,D] FP32 gain."""
        s0, s1, s2, s3 = _validate_4d(dh_f32, "rms_mod_bwd_fp32.dh_f32", align_s2=True, align_s3=True)
        _require_shape(mod_t, (s0, s1, s2, s3), "rms_mod_bwd_fp32.mod_t")
        _require_shape(x_bf16, (s0, s1, s2, s3), "rms_mod_bwd_fp32.x_bf16")
        _require_shape(gain_32_f32, (1, 1, TILE_SIZE, s3), "rms_mod_bwd_fp32.gain_32_f32")
        ttnn = self._get_ttnn()
        n_tr = s0 * s1 * (s2 // TILE_SIZE)
        w_t = s3 // TILE_SIZE
        mod_is_bf16 = mod_t.dtype == ttnn.bfloat16
        out = None
        try:
            out = self._empty_like_dtype(dh_f32, ttnn.float32)
            r_ct = (
                [RMSM_CB_DH, RMSM_CB_MOD, RMSM_CB_X, RMSM_CB_GAIN, w_t]
                + ttnn.TensorAccessorArgs(dh_f32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(mod_t).get_compile_time_args()
                + ttnn.TensorAccessorArgs(x_bf16).get_compile_time_args()
                + ttnn.TensorAccessorArgs(gain_32_f32).get_compile_time_args()
            )
            w_ct = [RMSM_CB_TO_PERM, RMSM_CB_FROM_PERM, RMSM_CB_OUT, w_t] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
            inv_d_u = _float_to_u32(1.0 / float(s3))
            eps_u = _float_to_u32(eps)
            c_ct = [
                RMSM_CB_DH, RMSM_CB_MOD, RMSM_CB_X, RMSM_CB_GAIN,
                RMSM_CB_HX2, RMSM_CB_HDX, RMSM_CB_TO_PERM, RMSM_CB_FROM_PERM,
                RMSM_CB_INV, RMSM_CB_COEFF, RMSM_CB_OUT,
                w_t, inv_d_u, eps_u,
            ]
            mod_fmt = ttnn.bfloat16 if mod_is_bf16 else ttnn.float32
            mod_tb = BF16_TILE_BYTES if mod_is_bf16 else FP32_TILE_BYTES
            cbs = [
                self._cb(RMSM_CB_DH, ttnn.float32, FP32_TILE_BYTES, STREAM_CHUNK * DOUBLE_BUF),
                self._cb(RMSM_CB_MOD, mod_fmt, mod_tb, STREAM_CHUNK * DOUBLE_BUF),
                self._cb(RMSM_CB_X, ttnn.bfloat16, BF16_TILE_BYTES, STREAM_CHUNK * DOUBLE_BUF),
                self._cb(RMSM_CB_GAIN, ttnn.float32, FP32_TILE_BYTES, STREAM_CHUNK * DOUBLE_BUF),
                self._cb(RMSM_CB_HX2, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(RMSM_CB_HDX, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(RMSM_CB_TO_PERM, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(RMSM_CB_FROM_PERM, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(RMSM_CB_INV, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(RMSM_CB_COEFF, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(RMSM_CB_OUT, ttnn.float32, FP32_TILE_BYTES, STREAM_CHUNK * DOUBLE_BUF),
            ]
            dha, ma, xa, ga = (
                _dev_addrs(ttnn, dh_f32, self.mesh_cols),
                _dev_addrs(ttnn, mod_t, self.mesh_cols),
                _dev_addrs(ttnn, x_bf16, self.mesh_cols),
                _dev_addrs(ttnn, gain_32_f32, self.mesh_cols),
            )
            oa = _dev_addrs(ttnn, out, self.mesh_cols)
            fp32_cbs = (
                (RMSM_CB_DH, RMSM_CB_GAIN, RMSM_CB_HX2, RMSM_CB_HDX, RMSM_CB_FROM_PERM, RMSM_CB_INV, RMSM_CB_COEFF)
                if mod_is_bf16
                else (RMSM_CB_DH, RMSM_CB_MOD, RMSM_CB_GAIN, RMSM_CB_HX2, RMSM_CB_HDX, RMSM_CB_FROM_PERM, RMSM_CB_INV, RMSM_CB_COEFF)
            )
            self._run_mpd(
                [dh_f32, mod_t, x_bf16, gain_32_f32, out],
                r_src="lora_rms_mod_bwd_reader.cpp",
                w_src="lora_rms_mod_bwd_writer.cpp",
                c_src="lora_rms_mod_bwd_compute.cpp",
                r_ct=r_ct,
                w_ct=w_ct,
                c_ct=c_ct,
                cbs=cbs,
                c_cfg=self._unpack_fp32_cfg(fp32_cbs),
                rt=self._tile_rt(n_tr),
                r_common_per_dev=[[dha[k], ma[k], xa[k], ga[k]] for k in range(self.mesh_cols)],
                w_common_per_dev=[[oa[k]] for k in range(self.mesh_cols)],
                prog_hash=_stable_prog_hash(("lora_rms_mod_bwd_v2", w_t, eps_u, int(mod_is_bf16))),
            )
            return out
        except BaseException:
            _dealloc_on_error(ttnn, out)
            raise

    def xhat_mul_fp32(self, x_bf16: Any, gain_32_f32: Any, eps: float = 1e-5) -> tuple[Any, Any, Any]:
        """Single-pass L1-pinned Q/K RMSNorm from BF16 [1,H,Sp,128] -> (xhat_f32, inv_f32, xhat*gain_f32)."""
        s0, s1, s2, _s3 = _validate_4d(x_bf16, "xhat_mul_fp32.x_bf16", align_s2=True, exact_s3=HEAD_DIM)
        _require_shape(gain_32_f32, (1, 1, TILE_SIZE, HEAD_DIM), "xhat_mul_fp32.gain_32_f32")
        ttnn = self._get_ttnn()
        n_tr = s0 * s1 * (s2 // TILE_SIZE)
        xh = inv = nq = None
        try:
            xh = self._empty_like_dtype(x_bf16, ttnn.float32)
            inv = self._empty_like_dtype(x_bf16, ttnn.float32, shape=(s0, s1, s2, 1))
            nq = self._empty_like_dtype(x_bf16, ttnn.float32)
            r_ct = (
                [XHM_CB_X, XHM_CB_GAIN]
                + ttnn.TensorAccessorArgs(x_bf16).get_compile_time_args()
                + ttnn.TensorAccessorArgs(gain_32_f32).get_compile_time_args()
            )
            w_ct = (
                [XHM_CB_TO_PERM, XHM_CB_FROM_PERM, XHM_CB_INV_OUT, XHM_CB_XH_OUT, XHM_CB_NQ_OUT]
                + ttnn.TensorAccessorArgs(inv).get_compile_time_args()
                + ttnn.TensorAccessorArgs(xh).get_compile_time_args()
                + ttnn.TensorAccessorArgs(nq).get_compile_time_args()
            )
            inv_d_u = _float_to_u32(1.0 / float(HEAD_DIM))
            eps_u = _float_to_u32(eps)
            c_ct = [
                XHM_CB_X, XHM_CB_GAIN, XHM_CB_HOLD, XHM_CB_TO_PERM, XHM_CB_FROM_PERM,
                XHM_CB_INV, XHM_CB_INV_OUT, XHM_CB_XH_OUT, XHM_CB_NQ_OUT,
                inv_d_u, eps_u,
            ]
            cbs = [
                self._cb(XHM_CB_X, ttnn.bfloat16, BF16_TILE_BYTES, HEAD_TILES * DOUBLE_BUF),
                self._cb(XHM_CB_GAIN, ttnn.float32, FP32_TILE_BYTES, HEAD_TILES),
                self._cb(XHM_CB_HOLD, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(XHM_CB_TO_PERM, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(XHM_CB_FROM_PERM, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(XHM_CB_INV, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(XHM_CB_INV_OUT, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(XHM_CB_XH_OUT, ttnn.float32, FP32_TILE_BYTES, HEAD_TILES * DOUBLE_BUF),
                self._cb(XHM_CB_NQ_OUT, ttnn.float32, FP32_TILE_BYTES, HEAD_TILES * DOUBLE_BUF),
            ]
            xa, ga = _dev_addrs(ttnn, x_bf16, self.mesh_cols), _dev_addrs(ttnn, gain_32_f32, self.mesh_cols)
            ia, xha, nqa = (
                _dev_addrs(ttnn, inv, self.mesh_cols),
                _dev_addrs(ttnn, xh, self.mesh_cols),
                _dev_addrs(ttnn, nq, self.mesh_cols),
            )
            self._run_mpd(
                [x_bf16, gain_32_f32, inv, xh, nq],
                r_src="lora_xhat_mul_reader.cpp",
                w_src="lora_xhat_mul_writer.cpp",
                c_src="lora_xhat_mul_compute.cpp",
                r_ct=r_ct,
                w_ct=w_ct,
                c_ct=c_ct,
                cbs=cbs,
                c_cfg=self._unpack_fp32_cfg((XHM_CB_GAIN, XHM_CB_HOLD, XHM_CB_FROM_PERM, XHM_CB_INV)),
                rt=self._tile_rt(n_tr),
                r_common_per_dev=[[xa[k], ga[k]] for k in range(self.mesh_cols)],
                w_common_per_dev=[[ia[k], xha[k], nqa[k]] for k in range(self.mesh_cols)],
                prog_hash=_stable_prog_hash(("lora_xhat_mul_v1", eps_u)),
            )
            return xh, inv, nq
        except BaseException:
            _dealloc_on_error(ttnn, xh, inv, nq)
            raise

    def dsum_dot_fp32(self, a_f32: Any, b_f32: Any) -> Any:
        """Exact L1 FP32 row dot-product sum_d(a * b) for [1, H, Sp, 128] -> [1, H, Sp, 1]."""
        s0, s1, s2, _s3 = _validate_4d(a_f32, "dsum_dot_fp32.a_f32", align_s2=True, exact_s3=HEAD_DIM)
        _require_shape(b_f32, (s0, s1, s2, HEAD_DIM), "dsum_dot_fp32.b_f32")
        ttnn = self._get_ttnn()
        n_tr = s0 * s1 * (s2 // TILE_SIZE)
        out = None
        try:
            out = self._empty_like_dtype(a_f32, ttnn.float32, shape=(s0, s1, s2, 1))
            r_ct = (
                [DSD_CB_A, DSD_CB_B]
                + ttnn.TensorAccessorArgs(a_f32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(b_f32).get_compile_time_args()
            )
            w_ct = [DSD_CB_TO_PERM, DSD_CB_FROM_PERM, DSD_CB_OUT] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
            c_ct = [DSD_CB_A, DSD_CB_B, DSD_CB_HOLD, DSD_CB_TO_PERM, DSD_CB_FROM_PERM, DSD_CB_OUT]
            cbs = [
                self._cb(DSD_CB_A, ttnn.float32, FP32_TILE_BYTES, HEAD_TILES * DOUBLE_BUF),
                self._cb(DSD_CB_B, ttnn.float32, FP32_TILE_BYTES, HEAD_TILES * DOUBLE_BUF),
                self._cb(DSD_CB_HOLD, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(DSD_CB_TO_PERM, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(DSD_CB_FROM_PERM, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(DSD_CB_OUT, ttnn.float32, FP32_TILE_BYTES, 1),
            ]
            aa, ba = _dev_addrs(ttnn, a_f32, self.mesh_cols), _dev_addrs(ttnn, b_f32, self.mesh_cols)
            oa = _dev_addrs(ttnn, out, self.mesh_cols)
            self._run_mpd(
                [a_f32, b_f32, out],
                r_src="lora_dsum_dot_reader.cpp",
                w_src="lora_dsum_dot_writer.cpp",
                c_src="lora_dsum_dot_compute.cpp",
                r_ct=r_ct,
                w_ct=w_ct,
                c_ct=c_ct,
                cbs=cbs,
                c_cfg=self._unpack_fp32_cfg((DSD_CB_A, DSD_CB_B, DSD_CB_HOLD, DSD_CB_FROM_PERM)),
                rt=self._tile_rt(n_tr),
                r_common_per_dev=[[aa[k], ba[k]] for k in range(self.mesh_cols)],
                w_common_per_dev=[[oa[k]] for k in range(self.mesh_cols)],
                prog_hash=_stable_prog_hash(("lora_dsum_dot_v1",)),
            )
            return out
        except BaseException:
            _dealloc_on_error(ttnn, out)
            raise

    def rope_rms_bwd_128_fp32(
        self, d_rot: Any, xhat: Any, inv: Any, gain_32: Any, cos: Any, sin: Any, *, scale: float = 1.0
    ) -> Any:
        """Fused 1-pass L1-pinned scale + adjoint RoPE (-sin) + RMSNorm backward for HDIM=128."""
        s0, s1, s2, _s3 = _validate_4d(d_rot, "rope_rms_bwd_128_fp32.d_rot", align_s2=True, exact_s3=HEAD_DIM)
        _require_shape(xhat, (s0, s1, s2, HEAD_DIM), "rope_rms_bwd_128_fp32.xhat")
        _require_shape(inv, (s0, s1, s2, 1), "rope_rms_bwd_128_fp32.inv")
        _require_shape(gain_32, (1, 1, TILE_SIZE, HEAD_DIM), "rope_rms_bwd_128_fp32.gain_32")
        _require_shape(cos, (1, 1, s2, HEAD_DIM), "rope_rms_bwd_128_fp32.cos")
        _require_shape(sin, (1, 1, s2, HEAD_DIM), "rope_rms_bwd_128_fp32.sin")
        ttnn = self._get_ttnn()
        s_t = s2 // TILE_SIZE
        n_tr = s0 * s1 * s_t
        apply_sc = 1 if abs(float(scale) - 1.0) > 0.0 else 0
        sc_u = _float_to_u32(scale)
        inv_d_u = _float_to_u32(1.0 / float(HEAD_DIM))
        out = None
        try:
            out = self._empty_like_dtype(d_rot, ttnn.float32)
            r_ct = (
                [RR_CB_D, RR_CB_DJ, RR_CB_COS, RR_CB_SIN, RR_CB_XH, RR_CB_INV, RR_CB_GAIN]
                + ttnn.TensorAccessorArgs(d_rot).get_compile_time_args()
                + ttnn.TensorAccessorArgs(cos).get_compile_time_args()
                + ttnn.TensorAccessorArgs(sin).get_compile_time_args()
                + ttnn.TensorAccessorArgs(xhat).get_compile_time_args()
                + ttnn.TensorAccessorArgs(inv).get_compile_time_args()
                + ttnn.TensorAccessorArgs(gain_32).get_compile_time_args()
            )
            w_ct = [RR_CB_TO_PERM, RR_CB_FROM_PERM, RR_CB_OUT] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
            c_ct = [
                RR_CB_D, RR_CB_DJ, RR_CB_COS, RR_CB_SIN, RR_CB_XH, RR_CB_INV, RR_CB_GAIN,
                RR_CB_DN, RR_CB_HOLD, RR_CB_TO_PERM, RR_CB_FROM_PERM, RR_CB_MEAN, RR_CB_OUT,
                inv_d_u, apply_sc, sc_u,
            ]
            cbs = [
                self._cb(RR_CB_D, ttnn.float32, FP32_TILE_BYTES, HEAD_TILES * DOUBLE_BUF),
                self._cb(RR_CB_DJ, ttnn.float32, FP32_TILE_BYTES, HEAD_TILES * DOUBLE_BUF),
                self._cb(RR_CB_COS, ttnn.float32, FP32_TILE_BYTES, HEAD_TILES * DOUBLE_BUF),
                self._cb(RR_CB_SIN, ttnn.float32, FP32_TILE_BYTES, HEAD_TILES * DOUBLE_BUF),
                self._cb(RR_CB_XH, ttnn.float32, FP32_TILE_BYTES, HEAD_TILES * DOUBLE_BUF),
                self._cb(RR_CB_INV, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF),
                self._cb(RR_CB_GAIN, ttnn.float32, FP32_TILE_BYTES, HEAD_TILES),
                self._cb(RR_CB_DN, ttnn.float32, FP32_TILE_BYTES, HEAD_TILES),
                self._cb(RR_CB_HOLD, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(RR_CB_TO_PERM, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(RR_CB_FROM_PERM, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(RR_CB_MEAN, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(RR_CB_OUT, ttnn.float32, FP32_TILE_BYTES, HEAD_TILES * DOUBLE_BUF),
            ]
            da, ca, sa = (
                _dev_addrs(ttnn, d_rot, self.mesh_cols),
                _dev_addrs(ttnn, cos, self.mesh_cols),
                _dev_addrs(ttnn, sin, self.mesh_cols),
            )
            xha, ia, ga = (
                _dev_addrs(ttnn, xhat, self.mesh_cols),
                _dev_addrs(ttnn, inv, self.mesh_cols),
                _dev_addrs(ttnn, gain_32, self.mesh_cols),
            )
            oa = _dev_addrs(ttnn, out, self.mesh_cols)
            self._run_mpd(
                [d_rot, cos, sin, xhat, inv, gain_32, out],
                r_src="lora_rope_rms_bwd_reader.cpp",
                w_src="lora_rope_rms_bwd_writer.cpp",
                c_src="lora_rope_rms_bwd_compute.cpp",
                r_ct=r_ct,
                w_ct=w_ct,
                c_ct=c_ct,
                cbs=cbs,
                c_cfg=self._unpack_fp32_cfg(
                    (RR_CB_D, RR_CB_DJ, RR_CB_COS, RR_CB_SIN, RR_CB_XH, RR_CB_INV, RR_CB_GAIN, RR_CB_DN, RR_CB_HOLD, RR_CB_FROM_PERM, RR_CB_MEAN)
                ),
                rt=self._tile_rt(n_tr),
                r_common_per_dev=[[da[k], ca[k], sa[k], xha[k], ia[k], ga[k], s_t] for k in range(self.mesh_cols)],
                w_common_per_dev=[[oa[k]] for k in range(self.mesh_cols)],
                prog_hash=_stable_prog_hash(("lora_rope_rms_bwd_v1", apply_sc, sc_u)),
            )
            return out
        except BaseException:
            _dealloc_on_error(ttnn, out)
            raise

    def qk_norm_rope_hilo_128_fp32(
        self, x_bf16: Any, gain_32: Any, cos: Any, sin: Any, *, scale: float = 1.0, eps: float = 1e-5
    ) -> tuple[Any, Any, Any, Any]:
        """Fused L1 Q/K RMSNorm + forward RoPE (+sin) * scale + hilo split -> (xhat, inv, hi_bf16, lo_bf16)."""
        s0, s1, s2, _s3 = _validate_4d(x_bf16, "qk_norm_rope_hilo_128_fp32.x_bf16", align_s2=True, exact_s3=HEAD_DIM)
        _require_shape(gain_32, (1, 1, TILE_SIZE, HEAD_DIM), "qk_norm_rope_hilo_128_fp32.gain_32")
        _require_shape(cos, (1, 1, s2, HEAD_DIM), "qk_norm_rope_hilo_128_fp32.cos")
        _require_shape(sin, (1, 1, s2, HEAD_DIM), "qk_norm_rope_hilo_128_fp32.sin")
        ttnn = self._get_ttnn()
        s_t = s2 // TILE_SIZE
        n_tr = s0 * s1 * s_t
        apply_sc = 1 if abs(float(scale) - 1.0) > 0.0 else 0
        sc_u = _float_to_u32(scale)
        inv_d_u = _float_to_u32(1.0 / float(HEAD_DIM))
        eps_u = _float_to_u32(eps)
        xh = inv = hi = lo = None
        try:
            xh = self._empty_like_dtype(x_bf16, ttnn.float32)
            inv = self._empty_like_dtype(x_bf16, ttnn.float32, shape=(s0, s1, s2, 1))
            hi = self._empty_like_dtype(x_bf16, ttnn.bfloat16)
            lo = self._empty_like_dtype(x_bf16, ttnn.bfloat16)
            r_ct = (
                [QKR_CB_X, QKR_CB_GAIN, QKR_CB_COS, QKR_CB_SIN]
                + ttnn.TensorAccessorArgs(x_bf16).get_compile_time_args()
                + ttnn.TensorAccessorArgs(gain_32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(cos).get_compile_time_args()
                + ttnn.TensorAccessorArgs(sin).get_compile_time_args()
            )
            w_ct = (
                [
                    QKR_CB_TO_PERM, QKR_CB_FROM_PERM, QKR_CB_INV_OUT, QKR_CB_XH_OUT,
                    QKR_CB_NQ_TO_ROT, QKR_CB_NJ_FROM_ROT, QKR_CB_HI_OUT, QKR_CB_LO_OUT,
                ]
                + ttnn.TensorAccessorArgs(inv).get_compile_time_args()
                + ttnn.TensorAccessorArgs(xh).get_compile_time_args()
                + ttnn.TensorAccessorArgs(hi).get_compile_time_args()
                + ttnn.TensorAccessorArgs(lo).get_compile_time_args()
            )
            c_ct = [
                QKR_CB_X, QKR_CB_GAIN, QKR_CB_COS, QKR_CB_SIN,
                QKR_CB_HOLD, QKR_CB_TO_PERM, QKR_CB_FROM_PERM, QKR_CB_INV, QKR_CB_INV_OUT,
                QKR_CB_XH_OUT, QKR_CB_NQ_TO_ROT, QKR_CB_NQ_HOLD, QKR_CB_NJ_FROM_ROT,
                QKR_CB_TMP_F32, QKR_CB_HI_TMP, QKR_CB_HI_OUT, QKR_CB_LO_OUT,
                inv_d_u, eps_u, apply_sc, sc_u,
            ]
            cbs = [
                self._cb(QKR_CB_X, ttnn.bfloat16, BF16_TILE_BYTES, HEAD_TILES * DOUBLE_BUF),
                self._cb(QKR_CB_GAIN, ttnn.float32, FP32_TILE_BYTES, HEAD_TILES),
                self._cb(QKR_CB_COS, ttnn.float32, FP32_TILE_BYTES, HEAD_TILES * DOUBLE_BUF),
                self._cb(QKR_CB_SIN, ttnn.float32, FP32_TILE_BYTES, HEAD_TILES * DOUBLE_BUF),
                self._cb(QKR_CB_HOLD, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(QKR_CB_TO_PERM, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(QKR_CB_FROM_PERM, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(QKR_CB_INV, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(QKR_CB_INV_OUT, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(QKR_CB_XH_OUT, ttnn.float32, FP32_TILE_BYTES, HEAD_TILES * DOUBLE_BUF),
                self._cb(QKR_CB_NQ_TO_ROT, ttnn.float32, FP32_TILE_BYTES, HEAD_TILES),
                self._cb(QKR_CB_NQ_HOLD, ttnn.float32, FP32_TILE_BYTES, HEAD_TILES),
                self._cb(QKR_CB_NJ_FROM_ROT, ttnn.float32, FP32_TILE_BYTES, HEAD_TILES),
                self._cb(QKR_CB_TMP_F32, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(QKR_CB_HI_TMP, ttnn.bfloat16, BF16_TILE_BYTES, 1),
                self._cb(QKR_CB_HI_OUT, ttnn.bfloat16, BF16_TILE_BYTES, HEAD_TILES * DOUBLE_BUF),
                self._cb(QKR_CB_LO_OUT, ttnn.bfloat16, BF16_TILE_BYTES, HEAD_TILES * DOUBLE_BUF),
            ]
            xa, ga, ca, sa = (
                _dev_addrs(ttnn, x_bf16, self.mesh_cols),
                _dev_addrs(ttnn, gain_32, self.mesh_cols),
                _dev_addrs(ttnn, cos, self.mesh_cols),
                _dev_addrs(ttnn, sin, self.mesh_cols),
            )
            ia, xha, hia, loa = (
                _dev_addrs(ttnn, inv, self.mesh_cols),
                _dev_addrs(ttnn, xh, self.mesh_cols),
                _dev_addrs(ttnn, hi, self.mesh_cols),
                _dev_addrs(ttnn, lo, self.mesh_cols),
            )
            self._run_mpd(
                [x_bf16, gain_32, cos, sin, inv, xh, hi, lo],
                r_src="lora_qk_norm_rope_hilo_reader.cpp",
                w_src="lora_qk_norm_rope_hilo_writer.cpp",
                c_src="lora_qk_norm_rope_hilo_compute.cpp",
                r_ct=r_ct,
                w_ct=w_ct,
                c_ct=c_ct,
                cbs=cbs,
                c_cfg=self._unpack_fp32_cfg(
                    (
                        QKR_CB_GAIN, QKR_CB_COS, QKR_CB_SIN, QKR_CB_HOLD, QKR_CB_FROM_PERM,
                        QKR_CB_INV, QKR_CB_NQ_HOLD, QKR_CB_NJ_FROM_ROT, QKR_CB_TMP_F32,
                    )
                ),
                rt=self._tile_rt(n_tr),
                r_common_per_dev=[[xa[k], ga[k], ca[k], sa[k], s_t] for k in range(self.mesh_cols)],
                w_common_per_dev=[[ia[k], xha[k], hia[k], loa[k]] for k in range(self.mesh_cols)],
                prog_hash=_stable_prog_hash(("lora_qk_norm_rope_hilo_v1", eps_u, apply_sc, sc_u)),
            )
            return xh, inv, hi, lo
        except BaseException:
            _dealloc_on_error(ttnn, xh, inv, hi, lo)
            raise

    def dswiglu_hilo_cat_fp32(self, dsw_f32: Any, f1_bf16: Any) -> tuple[Any, Any]:
        """Fused L1 slice(f1) + cast + dSwiGLU + concat + hilo -> (d_f1_hi, d_f1_lo) BF16 (7 ops -> 1)."""
        s0, s1, s2, s3 = _validate_4d(dsw_f32, "dswiglu_hilo_cat_fp32.dsw_f32", align_s2=True, align_s3=True)
        _require_shape(f1_bf16, (s0, s1, s2, 2 * s3), "dswiglu_hilo_cat_fp32.f1_bf16")
        ttnn = self._get_ttnn()
        w_t = s3 // TILE_SIZE
        n_tiles = s0 * s1 * (s2 // TILE_SIZE) * w_t
        hi = lo = None
        try:
            hi = self._empty_like_dtype(f1_bf16, ttnn.bfloat16)
            lo = self._empty_like_dtype(f1_bf16, ttnn.bfloat16)
            r_ct = (
                [DSWC_CB_DSW, DSWC_CB_GT, DSWC_CB_UP, w_t]
                + ttnn.TensorAccessorArgs(dsw_f32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(f1_bf16).get_compile_time_args()
            )
            w_ct = (
                [DSWC_CB_GT_HI, DSWC_CB_GT_LO, DSWC_CB_UP_HI, DSWC_CB_UP_LO, w_t]
                + ttnn.TensorAccessorArgs(hi).get_compile_time_args()
                + ttnn.TensorAccessorArgs(lo).get_compile_time_args()
            )
            c_ct = [
                DSWC_CB_DSW, DSWC_CB_GT, DSWC_CB_UP, DSWC_CB_SG,
                DSWC_CB_TMP, DSWC_CB_HI_TMP,
                DSWC_CB_GT_HI, DSWC_CB_GT_LO, DSWC_CB_UP_HI, DSWC_CB_UP_LO,
            ]
            cbs = [
                self._cb(DSWC_CB_DSW, ttnn.float32, FP32_TILE_BYTES, DOUBLE_BUF),
                self._cb(DSWC_CB_GT, ttnn.bfloat16, BF16_TILE_BYTES, DOUBLE_BUF),
                self._cb(DSWC_CB_UP, ttnn.bfloat16, BF16_TILE_BYTES, DOUBLE_BUF),
                self._cb(DSWC_CB_SG, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(DSWC_CB_TMP, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(DSWC_CB_HI_TMP, ttnn.bfloat16, BF16_TILE_BYTES, 1),
                self._cb(DSWC_CB_GT_HI, ttnn.bfloat16, BF16_TILE_BYTES, DOUBLE_BUF),
                self._cb(DSWC_CB_GT_LO, ttnn.bfloat16, BF16_TILE_BYTES, DOUBLE_BUF),
                self._cb(DSWC_CB_UP_HI, ttnn.bfloat16, BF16_TILE_BYTES, DOUBLE_BUF),
                self._cb(DSWC_CB_UP_LO, ttnn.bfloat16, BF16_TILE_BYTES, DOUBLE_BUF),
            ]
            da, fa = _dev_addrs(ttnn, dsw_f32, self.mesh_cols), _dev_addrs(ttnn, f1_bf16, self.mesh_cols)
            ha, la = _dev_addrs(ttnn, hi, self.mesh_cols), _dev_addrs(ttnn, lo, self.mesh_cols)
            self._run_mpd(
                [dsw_f32, f1_bf16, hi, lo],
                r_src="lora_dswiglu_hilo_cat_reader.cpp",
                w_src="lora_dswiglu_hilo_cat_writer.cpp",
                c_src="lora_dswiglu_hilo_cat_compute.cpp",
                r_ct=r_ct,
                w_ct=w_ct,
                c_ct=c_ct,
                cbs=cbs,
                c_cfg=self._unpack_fp32_cfg((DSWC_CB_DSW, DSWC_CB_SG, DSWC_CB_TMP)),
                rt=self._tile_rt(n_tiles),
                r_common_per_dev=[[da[k], fa[k]] for k in range(self.mesh_cols)],
                w_common_per_dev=[[ha[k], la[k]] for k in range(self.mesh_cols)],
                prog_hash=_stable_prog_hash(("lora_dswiglu_hilo_cat_v1", w_t)),
            )
            return hi, lo
        except BaseException:
            _dealloc_on_error(ttnn, hi, lo)
            raise

    def mul_hilo_fp32(self, a_f32: Any, b_t: Any) -> tuple[Any, Any]:
        """Fused L1 (a_f32 * b_{bf16|f32}) -> (hi_bf16, lo_bf16) eliminating intermediate FP32 DRAM traffic."""
        s0, s1, s2, s3 = _validate_4d(a_f32, "mul_hilo_fp32.a_f32")
        _require_shape(b_t, (s0, s1, s2, s3), "mul_hilo_fp32.b_t")
        ttnn = self._get_ttnn()
        n_tiles = s0 * s1 * ((s2 + TILE_SIZE - 1) // TILE_SIZE) * ((s3 + TILE_SIZE - 1) // TILE_SIZE)
        b_is_bf16 = b_t.dtype == ttnn.bfloat16
        hi = lo = None
        try:
            hi = self._empty_like_dtype(a_f32, ttnn.bfloat16)
            lo = self._empty_like_dtype(a_f32, ttnn.bfloat16)
            r_ct = (
                [MH_CB_A, MH_CB_B, HILO_CHUNK]
                + ttnn.TensorAccessorArgs(a_f32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(b_t).get_compile_time_args()
            )
            w_ct = (
                [MH_CB_HI, MH_CB_LO, HILO_CHUNK]
                + ttnn.TensorAccessorArgs(hi).get_compile_time_args()
                + ttnn.TensorAccessorArgs(lo).get_compile_time_args()
            )
            c_ct = [MH_CB_A, MH_CB_B, MH_CB_TMP, MH_CB_HI_TMP, MH_CB_HI, MH_CB_LO, HILO_CHUNK]
            b_fmt = ttnn.bfloat16 if b_is_bf16 else ttnn.float32
            b_tb = BF16_TILE_BYTES if b_is_bf16 else FP32_TILE_BYTES
            cbs = [
                self._cb(MH_CB_A, ttnn.float32, FP32_TILE_BYTES, HILO_CHUNK * DOUBLE_BUF),
                self._cb(MH_CB_B, b_fmt, b_tb, HILO_CHUNK * DOUBLE_BUF),
                self._cb(MH_CB_TMP, ttnn.float32, FP32_TILE_BYTES, HILO_CHUNK),
                self._cb(MH_CB_HI_TMP, ttnn.bfloat16, BF16_TILE_BYTES, HILO_CHUNK),
                self._cb(MH_CB_HI, ttnn.bfloat16, BF16_TILE_BYTES, HILO_CHUNK * DOUBLE_BUF),
                self._cb(MH_CB_LO, ttnn.bfloat16, BF16_TILE_BYTES, HILO_CHUNK * DOUBLE_BUF),
            ]
            aa, ba = _dev_addrs(ttnn, a_f32, self.mesh_cols), _dev_addrs(ttnn, b_t, self.mesh_cols)
            ha, la = _dev_addrs(ttnn, hi, self.mesh_cols), _dev_addrs(ttnn, lo, self.mesh_cols)
            fp32_cbs = (MH_CB_A, MH_CB_TMP) if b_is_bf16 else (MH_CB_A, MH_CB_B, MH_CB_TMP)
            self._run_mpd(
                [a_f32, b_t, hi, lo],
                r_src="lora_mul_hilo_reader.cpp",
                w_src="lora_hilo_writer.cpp",
                c_src="lora_mul_hilo_compute.cpp",
                r_ct=r_ct,
                w_ct=w_ct,
                c_ct=c_ct,
                cbs=cbs,
                c_cfg=self._unpack_fp32_cfg(fp32_cbs),
                rt=self._tile_rt(n_tiles),
                r_common_per_dev=[[aa[k], ba[k]] for k in range(self.mesh_cols)],
                w_common_per_dev=[[ha[k], la[k]] for k in range(self.mesh_cols)],
                prog_hash=_stable_prog_hash(("lora_mul_hilo_v1", int(b_is_bf16))),
            )
            return hi, lo
        except BaseException:
            _dealloc_on_error(ttnn, hi, lo)
            raise

    def rms_mod_bwd_ag_res_fp32(
        self,
        dh_ag_f32: Any,
        mod_t: Any,
        x_bf16: Any,
        gain_32_f32: Any,
        res_f32: Any,
        eps: float = 1e-5,
        valid_rows: int = 0,
    ) -> Any:
        """1-read L1-pinned fused FP32 N-shard all_gather sum + (dh*mod) + RMSNorm bwd + residual add + tail zero."""
        n_shards, s1, s2, s3 = _validate_4d(
            dh_ag_f32, "rms_mod_bwd_ag_res_fp32.dh_ag_f32", align_s2=True, align_s3=True
        )
        if n_shards > RMSMAG_MAX_SHARDS or s1 != 1 or (s3 // TILE_SIZE) > RMSMAG_PIN_MAX_WT:
            raise LoraKernelError(
                f"rms_mod_bwd_ag_res_fp32 invalid shape dh_ag={(n_shards, s1, s2, s3)} gain={tuple(gain_32_f32.shape)}"
            )
        _require_shape(mod_t, (1, 1, s2, s3), "rms_mod_bwd_ag_res_fp32.mod_t")
        _require_shape(x_bf16, (1, 1, s2, s3), "rms_mod_bwd_ag_res_fp32.x_bf16")
        _require_shape(gain_32_f32, (1, 1, TILE_SIZE, s3), "rms_mod_bwd_ag_res_fp32.gain_32_f32")
        _require_shape(res_f32, (1, 1, s2, s3), "rms_mod_bwd_ag_res_fp32.res_f32")
        valid_in_last = _resolve_tail_valid(valid_rows, s2, "rms_mod_bwd_ag_res_fp32.valid_rows")
        ttnn = self._get_ttnn()
        h_t = s2 // TILE_SIZE
        w_t = s3 // TILE_SIZE
        mod_is_bf16 = mod_t.dtype == ttnn.bfloat16
        out = None
        try:
            out = self._empty_like_dtype(res_f32, ttnn.float32)
            r_ct = (
                [RMSMAG_CB_DH, RMSMAG_CB_MOD, RMSMAG_CB_X_PIN, RMSMAG_CB_GAIN, RMSMAG_CB_RES, w_t, h_t, n_shards]
                + ttnn.TensorAccessorArgs(dh_ag_f32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(mod_t).get_compile_time_args()
                + ttnn.TensorAccessorArgs(x_bf16).get_compile_time_args()
                + ttnn.TensorAccessorArgs(gain_32_f32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(res_f32).get_compile_time_args()
            )
            w_ct = (
                [RMSMAG_CB_TO_PERM, RMSMAG_CB_FROM_PERM, RMSMAG_CB_OUT, w_t, h_t - 1, valid_in_last]
                + ttnn.TensorAccessorArgs(out).get_compile_time_args()
            )
            inv_d_u = _float_to_u32(1.0 / float(s3))
            eps_u = _float_to_u32(eps)
            c_ct = [
                RMSMAG_CB_DH, RMSMAG_CB_MOD, RMSMAG_CB_X_PIN, RMSMAG_CB_GAIN, RMSMAG_CB_RES,
                RMSMAG_CB_DN_PIN, RMSMAG_CB_HX2, RMSMAG_CB_HDX, RMSMAG_CB_TO_PERM, RMSMAG_CB_FROM_PERM,
                RMSMAG_CB_INV, RMSMAG_CB_COEFF, RMSMAG_CB_OUT,
                w_t, n_shards, inv_d_u, eps_u, int(mod_is_bf16),
            ]
            mod_fmt = ttnn.bfloat16 if mod_is_bf16 else ttnn.float32
            mod_tb = BF16_TILE_BYTES if mod_is_bf16 else FP32_TILE_BYTES
            cbs = [
                self._cb(RMSMAG_CB_DH, ttnn.float32, FP32_TILE_BYTES, RMSMAG_AG_CHUNK * n_shards * DOUBLE_BUF),
                self._cb(RMSMAG_CB_MOD, mod_fmt, mod_tb, RMSMAG_AG_CHUNK * DOUBLE_BUF),
                self._cb(RMSMAG_CB_X_PIN, ttnn.bfloat16, BF16_TILE_BYTES, w_t),
                self._cb(RMSMAG_CB_GAIN, ttnn.float32, FP32_TILE_BYTES, RMSMAG_AG_CHUNK * DOUBLE_BUF),
                self._cb(RMSMAG_CB_RES, ttnn.float32, FP32_TILE_BYTES, STREAM_CHUNK * DOUBLE_BUF),
                self._cb(RMSMAG_CB_DN_PIN, ttnn.float32, FP32_TILE_BYTES, w_t),
                self._cb(RMSMAG_CB_HX2, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(RMSMAG_CB_HDX, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(RMSMAG_CB_TO_PERM, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(RMSMAG_CB_FROM_PERM, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(RMSMAG_CB_INV, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(RMSMAG_CB_COEFF, ttnn.float32, FP32_TILE_BYTES, 1),
                self._cb(RMSMAG_CB_OUT, ttnn.float32, FP32_TILE_BYTES, STREAM_CHUNK * DOUBLE_BUF),
            ]
            dha, ma, xa, ga, resa = (
                _dev_addrs(ttnn, dh_ag_f32, self.mesh_cols),
                _dev_addrs(ttnn, mod_t, self.mesh_cols),
                _dev_addrs(ttnn, x_bf16, self.mesh_cols),
                _dev_addrs(ttnn, gain_32_f32, self.mesh_cols),
                _dev_addrs(ttnn, res_f32, self.mesh_cols),
            )
            oa = _dev_addrs(ttnn, out, self.mesh_cols)
            fp32_cbs = [
                RMSMAG_CB_DH, RMSMAG_CB_GAIN, RMSMAG_CB_RES, RMSMAG_CB_DN_PIN,
                RMSMAG_CB_HX2, RMSMAG_CB_HDX, RMSMAG_CB_FROM_PERM, RMSMAG_CB_INV, RMSMAG_CB_COEFF,
            ]
            if not mod_is_bf16:
                fp32_cbs.append(RMSMAG_CB_MOD)
            self._run_mpd(
                [dh_ag_f32, mod_t, x_bf16, gain_32_f32, res_f32, out],
                r_src="lora_rms_mod_bwd_ag_res_reader.cpp",
                w_src="lora_rms_mod_bwd_ag_res_writer.cpp",
                c_src="lora_rms_mod_bwd_ag_res_compute.cpp",
                r_ct=r_ct,
                w_ct=w_ct,
                c_ct=c_ct,
                cbs=cbs,
                c_cfg=self._unpack_fp32_cfg(tuple(fp32_cbs)),
                rt=self._tile_rt(h_t),
                r_common_per_dev=[[dha[k], ma[k], xa[k], ga[k], resa[k]] for k in range(self.mesh_cols)],
                w_common_per_dev=[[oa[k]] for k in range(self.mesh_cols)],
                prog_hash=_stable_prog_hash(
                    ("lora_rms_mod_bwd_ag_res_v2", w_t, h_t, n_shards, eps_u, int(mod_is_bf16), valid_in_last)
                ),
            )
            return out
        except BaseException:
            _dealloc_on_error(ttnn, out)
            raise

    def split_heads_hilo_128_fp32(self, datt_f32: Any, num_heads: int) -> tuple[Any, Any, Any]:
        """Zero-untilize tile-reindex [1,1,Sp,H*128] -> (dO_f32, dO_hi_bf16, dO_lo_bf16) [1,H,Sp,128]."""
        if isinstance(num_heads, bool) or not isinstance(num_heads, int) or num_heads <= 0:
            raise LoraKernelError(f"split_heads_hilo_128_fp32 num_heads must be positive int, got {num_heads!r}")
        nh = int(num_heads)
        s0, s1, s2, s3 = _validate_4d(
            datt_f32, "split_heads_hilo_128_fp32.datt_f32", align_s2=True, exact_s3=nh * HEAD_DIM
        )
        if s0 != 1 or s1 != 1:
            raise LoraKernelError(f"split_heads_hilo_128_fp32 invalid shape {(s0, s1, s2, s3)} for H={nh}")
        ttnn = self._get_ttnn()
        h_t = s2 // TILE_SIZE
        n_tiles = nh * h_t * HEAD_TILES
        do_f32 = ah = al = None
        try:
            out_shape = (1, nh, s2, HEAD_DIM)
            do_f32 = self._empty_like_dtype(datt_f32, ttnn.float32, shape=out_shape)
            ah = self._empty_like_dtype(datt_f32, ttnn.bfloat16, shape=out_shape)
            al = self._empty_like_dtype(datt_f32, ttnn.bfloat16, shape=out_shape)
            r_ct = (
                [HILO_CB_IN, HILO_CHUNK, h_t, nh]
                + ttnn.TensorAccessorArgs(datt_f32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(do_f32).get_compile_time_args()
            )
            w_ct = (
                [HILO_CB_AH, HILO_CB_AL, HILO_CHUNK]
                + ttnn.TensorAccessorArgs(ah).get_compile_time_args()
                + ttnn.TensorAccessorArgs(al).get_compile_time_args()
            )
            c_ct = [HILO_CB_IN, HILO_CB_AH_TMP, HILO_CB_AH, HILO_CB_AL, HILO_CHUNK]
            cbs = [
                self._cb(HILO_CB_IN, ttnn.float32, FP32_TILE_BYTES, HILO_CHUNK * DOUBLE_BUF),
                self._cb(HILO_CB_AH_TMP, ttnn.bfloat16, BF16_TILE_BYTES, HILO_CHUNK),
                self._cb(HILO_CB_AH, ttnn.bfloat16, BF16_TILE_BYTES, HILO_CHUNK * DOUBLE_BUF),
                self._cb(HILO_CB_AL, ttnn.bfloat16, BF16_TILE_BYTES, HILO_CHUNK * DOUBLE_BUF),
            ]
            ia = _dev_addrs(ttnn, datt_f32, self.mesh_cols)
            doa = _dev_addrs(ttnn, do_f32, self.mesh_cols)
            aha = _dev_addrs(ttnn, ah, self.mesh_cols)
            ala = _dev_addrs(ttnn, al, self.mesh_cols)
            self._run_mpd(
                [datt_f32, do_f32, ah, al],
                r_src="lora_split_heads_hilo_reader.cpp",
                w_src="lora_hilo_writer.cpp",
                c_src="lora_hilo_compute.cpp",
                r_ct=r_ct,
                w_ct=w_ct,
                c_ct=c_ct,
                cbs=cbs,
                c_cfg=self._unpack_fp32_cfg((HILO_CB_IN,)),
                rt=self._tile_rt(n_tiles),
                r_common_per_dev=[[ia[k], doa[k]] for k in range(self.mesh_cols)],
                w_common_per_dev=[[aha[k], ala[k]] for k in range(self.mesh_cols)],
                prog_hash=_stable_prog_hash(("lora_split_heads_hilo_v1", h_t, nh)),
            )
            return do_f32, ah, al
        except BaseException:
            _dealloc_on_error(ttnn, do_f32, ah, al)
            raise

    def merge_qkv_hilo_128_fp32(self, dq_f32: Any, dk_f32: Any, dv_f32: Any) -> tuple[Any, Any]:
        """Zero-untilize tile-reindex (dq,dk,dv) [1,H,Sp,128] -> (dqkv_hi,dqkv_lo) [1,1,Sp,3*H*128]."""
        s0, nh, s2, _s3 = _validate_4d(
            dq_f32, "merge_qkv_hilo_128_fp32.dq_f32", align_s2=True, exact_s3=HEAD_DIM
        )
        if s0 != 1:
            raise LoraKernelError(f"merge_qkv_hilo_128_fp32 expects batch=1, got {(s0, nh, s2, HEAD_DIM)}")
        _require_shape(dk_f32, (1, nh, s2, HEAD_DIM), "merge_qkv_hilo_128_fp32.dk_f32")
        _require_shape(dv_f32, (1, nh, s2, HEAD_DIM), "merge_qkv_hilo_128_fp32.dv_f32")
        ttnn = self._get_ttnn()
        h_t = s2 // TILE_SIZE
        n_tiles = QKV_PARTS * nh * h_t * HEAD_TILES
        ah = al = None
        try:
            out_shape = (1, 1, s2, QKV_PARTS * nh * HEAD_DIM)
            ah = self._empty_like_dtype(dq_f32, ttnn.bfloat16, shape=out_shape)
            al = self._empty_like_dtype(dq_f32, ttnn.bfloat16, shape=out_shape)
            r_ct = (
                [HILO_CB_IN, HILO_CHUNK, h_t, nh]
                + ttnn.TensorAccessorArgs(dq_f32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(dk_f32).get_compile_time_args()
                + ttnn.TensorAccessorArgs(dv_f32).get_compile_time_args()
            )
            w_ct = (
                [HILO_CB_AH, HILO_CB_AL, HILO_CHUNK]
                + ttnn.TensorAccessorArgs(ah).get_compile_time_args()
                + ttnn.TensorAccessorArgs(al).get_compile_time_args()
            )
            c_ct = [HILO_CB_IN, HILO_CB_AH_TMP, HILO_CB_AH, HILO_CB_AL, HILO_CHUNK]
            cbs = [
                self._cb(HILO_CB_IN, ttnn.float32, FP32_TILE_BYTES, HILO_CHUNK * DOUBLE_BUF),
                self._cb(HILO_CB_AH_TMP, ttnn.bfloat16, BF16_TILE_BYTES, HILO_CHUNK),
                self._cb(HILO_CB_AH, ttnn.bfloat16, BF16_TILE_BYTES, HILO_CHUNK * DOUBLE_BUF),
                self._cb(HILO_CB_AL, ttnn.bfloat16, BF16_TILE_BYTES, HILO_CHUNK * DOUBLE_BUF),
            ]
            qa = _dev_addrs(ttnn, dq_f32, self.mesh_cols)
            ka = _dev_addrs(ttnn, dk_f32, self.mesh_cols)
            va = _dev_addrs(ttnn, dv_f32, self.mesh_cols)
            aha = _dev_addrs(ttnn, ah, self.mesh_cols)
            ala = _dev_addrs(ttnn, al, self.mesh_cols)
            self._run_mpd(
                [dq_f32, dk_f32, dv_f32, ah, al],
                r_src="lora_merge_qkv_hilo_reader.cpp",
                w_src="lora_hilo_writer.cpp",
                c_src="lora_hilo_compute.cpp",
                r_ct=r_ct,
                w_ct=w_ct,
                c_ct=c_ct,
                cbs=cbs,
                c_cfg=self._unpack_fp32_cfg((HILO_CB_IN,)),
                rt=self._tile_rt(n_tiles),
                r_common_per_dev=[[qa[k], ka[k], va[k]] for k in range(self.mesh_cols)],
                w_common_per_dev=[[aha[k], ala[k]] for k in range(self.mesh_cols)],
                prog_hash=_stable_prog_hash(("lora_merge_qkv_hilo_v1", h_t, nh)),
            )
            return ah, al
        except BaseException:
            _dealloc_on_error(ttnn, ah, al)
            raise

    def close(self) -> None:
        self._meta_cache.clear()
        self._rt_cache.clear()
        self._comp_cache.clear()
        self._dev_ranges = None


def _selftest() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="h3_lora_kernels card-free selftest")
    ap.add_argument("--selftest", action="store_true")
    ap.parse_args()
    for name, w in (
        ("fp32_to_bf16_hilo", HID_DIM),
        ("dswiglu_fp32", SELFTEST_FFN_C),
        ("rms_bwd_fp32", HEAD_DIM),
        ("rms_bwd_fp32", HID_DIM),
        ("rope_half_fp32", HEAD_DIM),
        ("softmax_xp_max_fp32", SELFTEST_SMX_SP),
    ):
        l1 = estimate_kernel_l1_bytes(name, w)
        if not (0 < l1 < L1_MAX_BYTES):
            raise LoraKernelError(f"{name}@{w} L1 {l1} >= {L1_MAX_BYTES}")
    with tempfile.TemporaryDirectory(prefix="h3_lora_k_st_") as td:
        drv = LoraBlackholeKernels(mesh=None, kernel_dir=Path(td) / "kcache")
        if len(drv.paths) != len(KERNEL_SOURCES):
            raise LoraKernelError("missing written kernel sources")
        drv.close()
    print("h3_lora_kernels selftest PASS")
    return 0


if __name__ == "__main__":
    sys.exit(_selftest())
