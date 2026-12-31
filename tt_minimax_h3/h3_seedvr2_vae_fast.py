#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""h3_seedvr2_vae_fast.py -- ColdStore-safe accelerated SeedVR2 Causal 3D VAE runner & patcher.

Patches models.tt_vae_decoder in-process before running SeedVR2 VAE encode/decode (leaving
/mnt/host-HDDdata/ColdStore/seedvr/ strictly immutable):
  1. 1x1x1 pointwise SeedVRCausalConv3d -> ttnn.experimental.minimal_matmul (3.47x faster, -7.4 s/clip).
  2. Hardware per-frame/chunked ttnn.group_norm + in-place silu + multicore untilize on 1K 512ch,
     2K 128ch, and owned 2K 256ch (memory-safe against 16.32 GiB carry bank).
  3. Per-shape Class-A Conv3dConfig blocking table (bit-identical T/H/W/C_out tuning).
  4. Persistent multi-clip encode-batch & decode-batch modes reusing compacted carry buffers in-place
     (0.00 s compact_carries & load_torch on shots 2..N), async D2H uint8 writer, and on-card 3->32 pad.
"""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import stat
import sys
import time
from typing import Any, Sequence

# ---- Named Silicon & Pipeline Constants (Rule 2a) ------------------------------------------------
TILE_ALIGN = 32
FAST_VAE_ENV_VAR = "H3_SEEDVR2_FAST_VAE"
BH_KERNELS_ENV_VAR = "H3_SEEDVR2_BH_KERNELS"
NO_FUSED_FLAG = "--no-fused-gn-silu"
SINGLE_BATCH = 1
DEFAULT_OUT_CHANNELS = 3
DEFAULT_ENC_OUT_CHANNELS = 32
# Hardware GroupNorm thresholds (bf16 elems; 2 B/elem) verified on Blackhole P150:
# - bt_single (B*T in batch axis, 0 slice/concat): safe up to HW <= 600k & elems <= 1.1B (1K 512ch: 235 -> 61.9 ms = 3.80x!)
# - perframe_t1: safe up to 1.1B unowned (2K 128ch: 176.6 ms) and 2.2B owned (2K 256ch norm2: 341 -> 217.7 ms!)
PERFRAME_MAX_ELEMS = 1_100_000_000
PERFRAME_OWNED_MAX_ELEMS = 2_200_000_000
BT_SINGLE_MIN_HW = 200_000
BT_SINGLE_MAX_HW = 600_000
BT_SINGLE_MIN_C = 512
BT_SINGLE_MAX_ELEMS = 1_100_000_000
BT_SINGLE_VALID_BATCHES = (2, 4)
# t2_halves (T=2 x 2) fused GN+SiLU -> Conv3d carry-concat (eliminates gn concat + conv carry slice, PCC=1.000000)
T2_HALVES_BATCH = 2
T2_HALVES_TARGET_T = 4
T2_HALVES_MIN_HW = 200_000
T2_HALVES_VALID_CS = (128, 256)
T2_HALVES_MAX_ELEMS = PERFRAME_MAX_ELEMS
CAUSAL_TIME_PAD = 2
DEFAULT_FP32_SLAB_BYTES = 128 * 1024 * 1024
RGB_CHANNELS = 3
SLAB_ELEM_BYTES = 8
# Blackhole FP32-dest (subblock_h * subblock_w <= 4) minimal_matmul config for 1x1x1 pointwise convs
PW_MM_CFG_TUP = (8, 8, 8, 1, 4)
POINTWISE_KERNEL = (1, 1, 1)
UNIT_STRIDE = (1, 1, 1)
DEFAULT_CONV_CIN_BLK = 64
CONV_OUT_CIN_BLK = 128
CONV_OUT_IN_CH = 128
CONV_OUT_OUT_CH = 32
DEFAULT_CONV_COUT_BLK = 128
DEFAULT_CONV_T_BLK = 1
CLASS_A_T_BLK_PAIR = 2
DEFAULT_CONV_H_BLK = 8
DEFAULT_CONV_W_BLK = 16
# Measured Class-A (bit-identical, PCC=1.000000) Conv3dConfig overrides keyed by (in_ch, out_ch, h_out, w_out) -> (C_out, T, H, W).
# C_in_block stays fixed at min(64, C_in) so prepared weights never change; Blackhole M_t=8 (4,8,8) reads 6 frames once instead of 8 (1.08x-1.58x over (2,8,16)).
CONV3D_CLASS_A_TABLE: dict[tuple[int, int, int, int], tuple[int, int, int, int]] = {
    (128, 128, 1056, 1920): (128, 4, 8, 8),
    (256, 256, 1056, 1920): (128, 4, 8, 8),
    (256, 128, 1056, 1920): (128, 4, 8, 8),
    (128, 32, 1056, 1920): (32, 1, 8, 16),
    (512, 512, 528, 960): (128, 4, 8, 8),
    (512, 256, 528, 960): (128, 4, 8, 8),
    (256, 256, 528, 960): (128, 4, 8, 8),
    (256, 512, 528, 960): (128, 4, 8, 8),
    (128, 256, 1056, 1920): (128, 4, 8, 8),
    (32, 128, 1056, 1920): (128, 2, 4, 32),
}

MANIFEST_MAX_ITEMS = 1024
MANIFEST_MAX_BYTES = 4 * 1024 * 1024
CLIP_READY_PREFIX = "SEEDVR2_CLIP_READY"
BACKPRESSURE_POLL_S = 1.0
BACKPRESSURE_MAX_WAIT_S = 1800.0
SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
DEFAULT_L1_SMALL = 32768
DEFAULT_SCALING_FACTOR = 0.9152
DEFAULT_SEED = 666
LOGVAR_MIN = -30.0
LOGVAR_MAX = 20.0
LATENT_CH_HALF = 16
LATENT_MOMENT_CH = 32
UINT8_SCALE = 127.5
UINT8_MAX = 255
DOD_UPSAMPLE_FACTOR = 2
DOD_INIT_LAT_T_REQUIRED = 1
DOD_MS_PER_S = 1000.0
BTHWC_H_AXIS = 2
BTHWC_W_AXIS = 3
POSTERIOR_STD_HALF = 0.5
STOP_EXIT_CODE = 4
BAD_ARG_EXIT_CODE = 2
GIB_BYTES = 1024 ** 3


class SeedVR2VAEFastError(Exception):
    """Domain error for SeedVR2 fast VAE configuration, manifest validation, or patching."""


class _FusedHalves:
    """Deferred 2-frame GroupNorm+SiLU halves handed directly into SeedVRCausalConv3d carry-concat."""

    __slots__ = ("halves", "keep", "shape")

    def __init__(self, halves: list[Any], keep: list[Any], shape: tuple[int, int, int, int, int]) -> None:
        self.halves = halves
        self.keep = keep
        self.shape = shape


class _PrePaddedCarry:
    """Pre-padded [1, T+2, H, W, C] ROW_MAJOR tensor from C++ rm_gn_silu_carry (carry already prepended & updated)."""

    __slots__ = ("tensor", "t_out", "shape")

    def __init__(self, tensor: Any, t_out: int, shape: tuple[int, int, int, int, int]) -> None:
        self.tensor = tensor
        self.t_out = int(t_out)
        self.shape = shape


def _conv_supports_fused_carry(conv: Any, vae_mod: Any, ttnn_mod: Any, exp_ns: Any, *, mem: Any) -> bool:
    """Return True iff conv can accept a pre-padded [carry|h] tensor directly into experimental.conv3d."""
    active_mem = getattr(vae_mod, "ACTIVE", "ACTIVE")
    return (
        conv is not None
        and mem == active_mem
        and int(getattr(conv, "time_pad", 0)) == CAUSAL_TIME_PAD
        and getattr(conv, "carry", None) is not None
        and not hasattr(conv.carry, "numel")
        and getattr(conv, "t_parallel_axis", None) is None
        and getattr(conv, "spatial_pad", "internal") == "internal"
        and tuple(getattr(conv, "stride", ())) == UNIT_STRIDE
        and tuple(getattr(conv, "kernel_size", ())) != POINTWISE_KERNEL
        and int(getattr(conv, "groups", 1)) == 1
        and getattr(conv, "padding_mode", "zeros") == "zeros"
        and not bool(getattr(vae_mod, "CARRY_HOST", False))
        and callable(getattr(exp_ns, "conv3d", None))
        and getattr(conv, "weight", None) is not None
    )


def _safe_free(ttnn_mod: Any, *tensors: Any) -> int:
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


def should_use_untilize_multicore(h: int, w: int, c: int, ttnn_mod: Any) -> bool:
    """Return True iff (H*W) and C are tile-aligned and ttnn.untilize is available."""
    if isinstance(h, bool) or isinstance(w, bool) or isinstance(c, bool):
        return False
    hi, wi, ci = int(h), int(w), int(c)
    if hi <= 0 or wi <= 0 or ci <= 0:
        return False
    return ((hi * wi) % TILE_ALIGN) == 0 and (ci % TILE_ALIGN) == 0 and callable(getattr(ttnn_mod, "untilize", None))


def select_gn_strategy(t_sz: int, h_sz: int, w_sz: int, c_sz: int, *, own_input: bool = False) -> str:
    """Choose memory-safe hardware GroupNorm+SiLU strategy ('bt_single', 't2_halves', 'perframe_t1', or 'twopass')."""
    ti, hi, wi, ci = int(t_sz), int(h_sz), int(w_sz), int(c_sz)
    hw = hi * wi
    elems = ti * hw * ci
    # Only use B*T single-call at power-of-2 T in (2, 4) dividing grid_y=8 and 1K spatial sizes (C>=512, 200k<=HW<=600k);
    # C=256 and odd T=5 overflow L1 static CBs (2.18 MB > 1.57 MB) on Blackhole P150!
    if ti in BT_SINGLE_VALID_BATCHES and BT_SINGLE_MIN_HW <= hw <= BT_SINGLE_MAX_HW and ci >= BT_SINGLE_MIN_C and elems <= BT_SINGLE_MAX_ELEMS:
        return "bt_single"
    limit = PERFRAME_OWNED_MAX_ELEMS if own_input else PERFRAME_MAX_ELEMS
    if ti == T2_HALVES_TARGET_T and hw >= T2_HALVES_MIN_HW and ci in T2_HALVES_VALID_CS and elems <= T2_HALVES_MAX_ELEMS:
        return "t2_halves"
    if elems <= limit:
        return "perframe_t1"
    return "twopass"


def select_conv3d_class_a_blocking(
    in_ch: int,
    out_ch: int,
    t_out: int,
    h_out: int,
    w_out: int,
) -> tuple[int, int, int, int]:
    """Return validated Class-A (C_out_block, T_out_block, H_out_block, W_out_block) for runtime shape."""
    ci, co, to, ho, wo = int(in_ch), int(out_ch), int(t_out), int(h_out), int(w_out)
    cand = CONV3D_CLASS_A_TABLE.get((ci, co, ho, wo))
    if cand is not None:
        co_b, tb, hb, wb = cand
        if co_b >= 1 and (co % co_b) == 0 and 1 <= tb <= to and (to % tb) == 0 and 1 <= hb <= ho and 1 <= wb <= wo:
            return (co_b, tb, hb, wb)
    # Portrait-symmetric lookup: keep (hb, wb) UNSWAPPED to preserve Blackhole ROW_MAJOR W-contiguity!
    cand_t = CONV3D_CLASS_A_TABLE.get((ci, co, wo, ho))
    if cand_t is not None:
        co_b, tb, hb, wb = cand_t
        if (
            co_b >= 1
            and (co % co_b) == 0
            and 1 <= tb <= to
            and (to % tb) == 0
            and 1 <= hb <= ho
            and 1 <= wb <= wo
            and (ho % hb) == 0
            and (wo % wb) == 0
        ):
            return (co_b, tb, hb, wb)
    is_conv_out = (ci == CONV_OUT_IN_CH and co == CONV_OUT_OUT_CH)
    tb_def = (
        DEFAULT_CONV_T_BLK
        if is_conv_out
        else (
            CLASS_A_T_BLK_PAIR
            if (to >= CLASS_A_T_BLK_PAIR and (to % CLASS_A_T_BLK_PAIR) == 0 and ho >= DEFAULT_CONV_H_BLK and wo >= DEFAULT_CONV_W_BLK)
            else min(DEFAULT_CONV_T_BLK, max(1, to))
        )
    )
    return (
        min(DEFAULT_CONV_COUT_BLK, co),
        tb_def,
        min(DEFAULT_CONV_H_BLK, max(1, ho)),
        min(DEFAULT_CONV_W_BLK, max(1, wo)),
    )


def _reject_symlink(path: Path, label: str) -> None:
    cur = path
    while True:
        if cur.is_symlink():
            raise SeedVR2VAEFastError(f"refusing symlink {label}: {cur}")
        if cur.parent == cur:
            break
        cur = cur.parent


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _reject_symlink(path, "json output")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp_{os.getpid()}")
    _reject_symlink(tmp, "json tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def load_vae_batch_manifest(manifest_path: str | Path) -> list[dict[str, Any]]:
    """Validate and load a persistent VAE batch manifest JSON file (CWE-22/59 safe)."""
    mp = Path(os.path.abspath(str(manifest_path)))
    _reject_symlink(mp, "vae batch manifest")
    if not mp.is_file() or mp.stat().st_size > MANIFEST_MAX_BYTES:
        raise SeedVR2VAEFastError(f"invalid or oversized vae batch manifest: {mp}")
    try:
        raw = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SeedVR2VAEFastError(f"malformed vae batch manifest {mp}: {exc}") from exc
    if not isinstance(raw, list) or not raw or len(raw) > MANIFEST_MAX_ITEMS:
        raise SeedVR2VAEFastError(f"vae batch manifest must list 1..{MANIFEST_MAX_ITEMS} items")
    out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_outs: set[str] = set()
    for idx, row in enumerate(raw):
        if not isinstance(row, dict):
            raise SeedVR2VAEFastError(f"manifest row {idx} must be a dict")
        jid = str(row.get("job_id") or f"s{idx:03d}")
        if not SAFE_JOB_ID_RE.fullmatch(jid) or jid in seen_ids:
            raise SeedVR2VAEFastError(f"invalid or duplicate job_id in manifest row {idx}: {jid!r}")
        raw_in = str(row.get("input") or "").strip()
        raw_out = str(row.get("out") or "").strip()
        if not raw_in or not raw_out or "\x00" in raw_in or "\x00" in raw_out:
            raise SeedVR2VAEFastError(f"empty or invalid input/out path in manifest row {idx}")
        inp = Path(os.path.abspath(raw_in))
        outp = Path(os.path.abspath(raw_out))
        _reject_symlink(inp, f"input[{jid}]")
        _reject_symlink(outp, f"out[{jid}]")
        if str(outp) in seen_outs:
            raise SeedVR2VAEFastError(f"duplicate output path in manifest row {idx}: {outp}")
        dims: dict[str, int] = {}
        for dk in ("src_w", "src_h", "frames", "res_w", "res_h"):
            dv = row.get(dk)
            if isinstance(dv, bool) or not isinstance(dv, int) or dv <= 0:
                raise SeedVR2VAEFastError(f"manifest row {idx} ({jid}) {dk} must be positive int, got {dv!r}")
            dims[dk] = int(dv)
        seen_ids.add(jid)
        seen_outs.add(str(outp))
        out.append({
            "job_id": jid,
            "input": str(inp),
            "out": str(outp),
            **dims,
        })
    return out


def _stop_requested(spec: str | None) -> str | None:
    if not spec:
        return None
    for p in str(spec).split(","):
        p_c = p.strip()
        if p_c and Path(p_c).exists():
            return p_c
    return None


def _patch_pointwise_and_class_a_conv3d(vae_mod: Any, ttnn_mod: Any) -> bool:
    """Route 1x1x1 stride-1 SeedVRCausalConv3d through minimal_matmul and apply Class-A Conv3dConfig table."""
    conv_cls = getattr(vae_mod, "SeedVRCausalConv3d", None)
    exp_ns = getattr(ttnn_mod, "experimental", None)
    if conv_cls is None or exp_ns is None or not callable(getattr(exp_ns, "minimal_matmul", None)):
        return False

    orig_load = conv_cls.load_torch
    orig_call = conv_cls.__call__
    reorder_fn = getattr(vae_mod, "reorder_depth_to_space_out_channels", None)
    disabled_mem = getattr(vae_mod, "DISABLED", "DISABLED")
    active_mem = getattr(vae_mod, "ACTIVE", "ACTIVE")
    mm_cfg_cls = getattr(ttnn_mod, "MinimalMatmulConfig", None)
    init_ck_fn = getattr(ttnn_mod, "init_device_compute_kernel_config", None)
    conv_cfg_cls = getattr(ttnn_mod, "Conv3dConfig", None)

    def _is_pointwise(self) -> bool:
        return (
            tuple(getattr(self, "kernel_size", ())) == POINTWISE_KERNEL
            and tuple(getattr(self, "stride", ())) == UNIT_STRIDE
            and getattr(self, "spatial_pad", "internal") == "internal"
        )

    def _load_patched(self, weight: Any, bias: Any = None, *, depth_to_space: Any = None) -> None:
        _safe_free(ttnn_mod, getattr(self, "_pw_weight", None), getattr(self, "_pw_bias", None))
        self._pw_weight = None
        self._pw_bias = None
        self._pw_mm_cfg = None
        self._pw_ck = None
        if not _is_pointwise(self):
            # Enable FP32 packer_l1_acc=True on all 3x3x3 conv3d kernels (proven PCC=1.0 on Blackhole P150)
            wh_ck_cls = getattr(ttnn_mod, "WormholeComputeKernelConfig", None)
            if callable(wh_ck_cls):
                fid = getattr(vae_mod, "MATH_FIDELITY", ttnn_mod.MathFidelity.HiFi2)
                fp32_acc = bool(getattr(vae_mod, "FP32_DEST_ACC", True))
                self.compute_kernel_config = wh_ck_cls(
                    math_fidelity=fid,
                    math_approx_mode=False,
                    fp32_dest_acc_en=fp32_acc,
                    packer_l1_acc=True,
                )
            # conv_out (128 -> 32, 3x3x3): C_in_block=128 fits easily in 1.46 MB L1 and runs 3.10x faster (112.6 -> 36.3 ms, PCC=0.999996)!
            if (
                callable(conv_cfg_cls)
                and int(getattr(self, "in_channels", 0)) == CONV_OUT_IN_CH
                and int(getattr(self, "out_channels", 0)) == CONV_OUT_OUT_CH
                and tuple(getattr(self, "stride", ())) == UNIT_STRIDE
            ):
                cur = self.conv_config
                self.conv_config = conv_cfg_cls(
                    weights_dtype=cur.weights_dtype,
                    output_layout=cur.output_layout,
                    T_out_block=cur.T_out_block,
                    H_out_block=cur.H_out_block,
                    W_out_block=cur.W_out_block,
                    C_out_block=cur.C_out_block,
                    C_in_block=CONV_OUT_CIN_BLK,
                    compute_with_storage_grid_size=cur.compute_with_storage_grid_size,
                )
            return orig_load(self, weight, bias, depth_to_space=depth_to_space)

        # Apply exact same channel padding & depth-to-space reordering as ColdStore SeedVRCausalConv3d.load_torch
        w_cur = weight
        b_cur = bias
        if int(self.in_channels) != int(self.unpadded_in_channels):
            import torch
            w_cur = torch.nn.functional.pad(
                w_cur, (0, 0, 0, 0, 0, 0, 0, int(self.in_channels) - int(self.unpadded_in_channels))
            )
        if int(self.out_channels) != int(self.unpadded_out_channels):
            import torch
            pad_o = int(self.out_channels) - int(self.unpadded_out_channels)
            w_cur = torch.nn.functional.pad(w_cur, (0, 0, 0, 0, 0, 0, 0, 0, 0, pad_o))
            if b_cur is not None:
                b_cur = torch.nn.functional.pad(b_cur, (0, pad_o))
        if depth_to_space is not None and callable(reorder_fn):
            w_cur = reorder_fn(w_cur, depth_to_space)
            if b_cur is not None:
                b_cur = reorder_fn(b_cur, depth_to_space)

        w2d = w_cur[:, :, 0, 0, 0]
        w_t = w2d.t().contiguous().reshape(1, 1, int(self.in_channels), int(self.out_channels)) if hasattr(w2d, "t") else w2d.T.reshape(1, 1, int(self.in_channels), int(self.out_channels))
        pw_w = pw_b = pw_cfg = pw_ck = None
        try:
            pw_w = ttnn_mod.from_torch(
                w_t,
                dtype=self.dtype,
                layout=ttnn_mod.TILE_LAYOUT,
                device=self.mesh_device,
                memory_config=ttnn_mod.DRAM_MEMORY_CONFIG,
            )
            if b_cur is not None:
                b4 = b_cur.reshape(1, 1, 1, int(self.out_channels))
                if hasattr(b4, "contiguous"):
                    b4 = b4.contiguous()
                pw_b = ttnn_mod.from_torch(
                    b4,
                    dtype=self.dtype,
                    layout=ttnn_mod.TILE_LAYOUT,
                    device=self.mesh_device,
                    memory_config=ttnn_mod.DRAM_MEMORY_CONFIG,
                )
            if callable(mm_cfg_cls):
                mb, kb, nb, sh, sw = PW_MM_CFG_TUP
                pw_cfg = mm_cfg_cls(
                    M_block_size=mb,
                    K_block_size=kb,
                    N_block_size=nb,
                    subblock_h=sh,
                    subblock_w=sw,
                    compute_with_storage_grid_size=self.mesh_device.compute_with_storage_grid_size(),
                )
            if callable(init_ck_fn):
                fid = getattr(vae_mod, "MATH_FIDELITY", ttnn_mod.MathFidelity.HiFi2)
                fp32_acc = bool(getattr(vae_mod, "FP32_DEST_ACC", True))
                pw_ck = init_ck_fn(
                    self.mesh_device.arch(),
                    math_fidelity=fid,
                    math_approx_mode=False,
                    fp32_dest_acc_en=fp32_acc,
                    packer_l1_acc=True,
                )
        except BaseException:
            _safe_free(ttnn_mod, pw_w, pw_b)
            raise
        self._pw_weight = pw_w
        self._pw_bias = pw_b
        self._pw_mm_cfg = pw_cfg
        self._pw_ck = pw_ck

    def _call_patched(self, x_BTHWC: Any, *, mem: str = disabled_mem, own: bool = False) -> Any:
        # C++ fused rm_gn_silu_carry fast path: carry already prepended & updated in-place -> 0 concat, 0 slice, 0 copy!
        if isinstance(x_BTHWC, _PrePaddedCarry):
            pkt = x_BTHWC
            _b, _t, h_s, w_s, _c = pkt.shape
            try:
                if callable(conv_cfg_cls) and tuple(getattr(self, "stride", ())) == UNIT_STRIDE:
                    co_b, tb, hb, wb = select_conv3d_class_a_blocking(self.in_channels, self.out_channels, pkt.t_out, h_s, w_s)
                    cur = self.conv_config
                    if (cur.C_out_block, cur.T_out_block, cur.H_out_block, cur.W_out_block) != (co_b, tb, hb, wb):
                        self.conv_config = conv_cfg_cls(
                            weights_dtype=cur.weights_dtype,
                            output_layout=cur.output_layout,
                            T_out_block=tb,
                            H_out_block=hb,
                            W_out_block=wb,
                            C_out_block=co_b,
                            C_in_block=cur.C_in_block,
                            compute_with_storage_grid_size=cur.compute_with_storage_grid_size,
                        )
                return ttnn_mod.experimental.conv3d(
                    input_tensor=pkt.tensor,
                    weight_tensor=self.weight,
                    bias_tensor=self.bias,
                    device=self.mesh_device,
                    config=self.conv_config,
                    output_channels=self.out_channels,
                    kernel_size=list(self.kernel_size),
                    stride=list(self.stride),
                    padding=list(self.padding),
                    padding_mode="zeros",
                    dtype=self.dtype,
                    groups=1,
                    compute_kernel_config=getattr(self, "compute_kernel_config", None),
                )
            finally:
                _safe_free(ttnn_mod, pkt.tensor)

        # Fused t2_halves carry-concat fast path: skips GN concat (-35.4 ms) AND conv carry slice (-15.5 ms), PCC=1.000000!
        if isinstance(x_BTHWC, _FusedHalves):
            halves_obj = x_BTHWC
            carry_ok = (
                mem == active_mem
                and int(getattr(self, "time_pad", 0)) == CAUSAL_TIME_PAD
                and getattr(self, "carry", None) is not None
                and not hasattr(self.carry, "numel")
                and getattr(self, "t_parallel_axis", None) is None
                and getattr(self, "spatial_pad", "internal") == "internal"
                and tuple(getattr(self, "stride", ())) == UNIT_STRIDE
                and int(getattr(self, "groups", 1)) == 1
                and getattr(self, "padding_mode", "zeros") == "zeros"
                and not bool(getattr(vae_mod, "CARRY_HOST", False))
                and not _is_pointwise(self)
                and callable(getattr(exp_ns, "conv3d", None))
                and getattr(self, "weight", None) is not None
            )
            if carry_ok and len(halves_obj.halves) == T2_HALVES_BATCH:
                h01, h23 = halves_obj.halves
                _b, t_s, h_s, w_s, _c = halves_obj.shape
                if callable(conv_cfg_cls) and tuple(getattr(self, "stride", ())) == UNIT_STRIDE:
                    co_b, tb, hb, wb = select_conv3d_class_a_blocking(self.in_channels, self.out_channels, t_s, h_s, w_s)
                    cur = self.conv_config
                    if (cur.C_out_block, cur.T_out_block, cur.H_out_block, cur.W_out_block) != (co_b, tb, hb, wb):
                        self.conv_config = conv_cfg_cls(
                            weights_dtype=cur.weights_dtype,
                            output_layout=cur.output_layout,
                            T_out_block=tb,
                            H_out_block=hb,
                            W_out_block=wb,
                            C_out_block=co_b,
                            C_in_block=cur.C_in_block,
                            compute_with_storage_grid_size=cur.compute_with_storage_grid_size,
                        )
                x_cat = None
                freed_h = False
                try:
                    x_cat = ttnn_mod.concat([self.carry, h01, h23], dim=1)
                    if (
                        bool(getattr(vae_mod, "CARRY_INPLACE", False))
                        and list(self.carry.shape) == list(h23.shape)
                        and callable(getattr(ttnn_mod, "copy", None))
                    ):
                        try:
                            ttnn_mod.copy(h23, self.carry)
                        except Exception:
                            self.reset_carry()
                            self.carry = ttnn_mod.clone(h23)
                    else:
                        self.reset_carry()
                        self.carry = ttnn_mod.clone(h23)
                    if own:
                        _safe_free(ttnn_mod, *halves_obj.halves, *halves_obj.keep)
                        freed_h = True
                    return ttnn_mod.experimental.conv3d(
                        input_tensor=x_cat,
                        weight_tensor=self.weight,
                        bias_tensor=self.bias,
                        device=self.mesh_device,
                        config=self.conv_config,
                        output_channels=self.out_channels,
                        kernel_size=list(self.kernel_size),
                        stride=list(self.stride),
                        padding=list(self.padding),
                        padding_mode="zeros",
                        dtype=self.dtype,
                        groups=1,
                        compute_kernel_config=getattr(self, "compute_kernel_config", None),
                    )
                finally:
                    _safe_free(ttnn_mod, x_cat)
                    if own and not freed_h:
                        _safe_free(ttnn_mod, *halves_obj.halves, *halves_obj.keep)
            # Non-fused fallback: materialize 4-frame tensor once and free halves even on exception
            x_plain = None
            try:
                x_plain = ttnn_mod.concat(halves_obj.halves, dim=1)
            finally:
                if own:
                    _safe_free(ttnn_mod, *halves_obj.halves, *halves_obj.keep)
            x_BTHWC = x_plain
            own = True
            materialized_plain = True
        else:
            materialized_plain = False

        pw_w = getattr(self, "_pw_weight", None)
        if pw_w is not None:
            b_sz, t_sz, h_sz, w_sz, c_in = (int(d) for d in x_BTHWC.shape)
            m_rows = b_sz * t_sz * h_sz * w_sz
            c_out = int(self.out_channels)
            xt = yt = y_rm = None
            x_freed = False
            try:
                x4 = ttnn_mod.reshape(x_BTHWC, (1, 1, m_rows, c_in))
                xt = ttnn_mod.tilize_with_zero_padding(x4, use_multicore=True)
                if own:
                    _safe_free(ttnn_mod, x_BTHWC)
                    x_freed = True
                yt = ttnn_mod.experimental.minimal_matmul(
                    xt,
                    pw_w,
                    bias_tensor=self._pw_bias,
                    config=self._pw_mm_cfg,
                    compute_kernel_config=self._pw_ck,
                )
                _safe_free(ttnn_mod, xt)
                xt = None
                if should_use_untilize_multicore(b_sz * t_sz * h_sz, w_sz, c_out, ttnn_mod):
                    y_rm = ttnn_mod.untilize(yt, use_multicore=True)
                else:
                    y_rm = ttnn_mod.to_layout(yt, ttnn_mod.ROW_MAJOR_LAYOUT)
                _safe_free(ttnn_mod, yt)
                yt = None
                out_5d = ttnn_mod.reshape(y_rm, (b_sz, t_sz, h_sz, w_sz, c_out))
                y_rm = None
                return out_5d
            except BaseException:
                _safe_free(ttnn_mod, xt, yt, y_rm)
                if own and not x_freed:
                    _safe_free(ttnn_mod, x_BTHWC)
                raise

        try:
            # Class-A Conv3dConfig override for stride-1 3x3x3 convs (keeps C_in_block fixed -> bit-identical PCC=1.0)
            if callable(conv_cfg_cls) and tuple(getattr(self, "stride", ())) == UNIT_STRIDE and tuple(getattr(self, "kernel_size", ())) != POINTWISE_KERNEL:
                _b, t_s, h_s, w_s, _c = (int(d) for d in x_BTHWC.shape)
                co_b, tb, hb, wb = select_conv3d_class_a_blocking(self.in_channels, self.out_channels, t_s, h_s, w_s)
                cur = self.conv_config
                if (cur.C_out_block, cur.T_out_block, cur.H_out_block, cur.W_out_block) != (co_b, tb, hb, wb):
                    self.conv_config = conv_cfg_cls(
                        weights_dtype=cur.weights_dtype,
                        output_layout=cur.output_layout,
                        T_out_block=tb,
                        H_out_block=hb,
                        W_out_block=wb,
                        C_out_block=co_b,
                        C_in_block=cur.C_in_block,
                        compute_with_storage_grid_size=cur.compute_with_storage_grid_size,
                    )
            return orig_call(self, x_BTHWC, mem=mem, own=own)
        except BaseException:
            if materialized_plain:
                _safe_free(ttnn_mod, x_BTHWC)
            raise

    conv_cls.load_torch = _load_patched
    conv_cls.__call__ = _call_patched
    return True


def patch_tt_vae_decoder(vae_mod: Any, ttnn_mod: Any, *, enabled: bool = True) -> dict[str, Any]:
    """Install fused per-frame GroupNorm(+SiLU), 1x1x1 minimal_matmul, and Class-A conv3d blocking in-process."""
    if not enabled:
        return {"patched": False, "reason": "disabled"}
    if getattr(vae_mod, "_h3_fast_vae_patched", False):
        return {"patched": True, "reason": "already_patched"}

    gn_cls = getattr(vae_mod, "SeedVRGroupNorm", None)
    res_cls = getattr(vae_mod, "SeedVRResnetBlock3D", None)
    dec_cls = getattr(vae_mod, "SeedVRDecoder3D", None)
    enc_cls = getattr(vae_mod, "SeedVREncoder3D", None)
    if gn_cls is None or res_cls is None:
        raise SeedVR2VAEFastError("models.tt_vae_decoder missing SeedVRGroupNorm or SeedVRResnetBlock3D")

    orig_gn_call = gn_cls.__call__
    tap_fn = getattr(vae_mod, "_tap", lambda _name, t: t)
    free_fn = getattr(vae_mod, "_free", lambda *ts: _safe_free(ttnn_mod, *ts))
    disabled_mem = getattr(vae_mod, "DISABLED", "DISABLED")
    active_mem = getattr(vae_mod, "ACTIVE", "ACTIVE")
    out_ch = getattr(vae_mod, "OUT_CHANNELS", DEFAULT_OUT_CHANNELS)
    enc_out_ch = getattr(vae_mod, "ENC_OUT_CHANNELS", DEFAULT_ENC_OUT_CHANNELS)
    fp32_slab_bytes = int(getattr(vae_mod, "FP32_SLAB_BYTES", DEFAULT_FP32_SLAB_BYTES))

    def _twopass_fused_silu(self, x_BTHWC: Any, *, apply_silu: bool, own_input: bool = False) -> Any:
        """Two-pass per-frame GroupNorm keeping y in TILE_LAYOUT across SiLU and exiting via single aligned untilize."""
        b_sz, t_sz, h_sz, w_sz, c_sz = (int(d) for d in x_BTHWC.shape)
        n_frames = b_sz * t_sz
        hw = h_sz * w_sz
        g_cnt = int(self.num_groups)
        cpg = c_sz // g_cnt
        x_in = x_BTHWC
        x_in_owned = False
        if getattr(x_in, "layout", ttnn_mod.ROW_MAJOR_LAYOUT) != ttnn_mod.ROW_MAJOR_LAYOUT:
            x_in = ttnn_mod.to_layout(x_in, ttnn_mod.ROW_MAJOR_LAYOUT)
            x_in_owned = x_in is not x_BTHWC
        x4 = ttnn_mod.reshape(x_in, (n_frames, 1, hw, c_sz))
        rows = max(TILE_ALIGN, (fp32_slab_bytes // max(1, n_frames * c_sz * SLAB_ELEM_BYTES)) // TILE_ALIGN * TILE_ALIGN)
        s1c = s2c = None
        try:
            for start in range(0, hw, rows):
                stop = min(start + rows, hw)
                sl = ttnn_mod.tilize_with_zero_padding(x4[:, :, start:stop, :], use_multicore=True)
                slf = ttnn_mod.typecast(sl, ttnn_mod.float32)
                _safe_free(ttnn_mod, sl)
                sq = ttnn_mod.multiply(slf, slf)
                p1 = ttnn_mod.sum(slf, dim=2, keepdim=True, compute_kernel_config=self.reduce_kernel_config)
                p2 = ttnn_mod.sum(sq, dim=2, keepdim=True, compute_kernel_config=self.reduce_kernel_config)
                _safe_free(ttnn_mod, slf, sq)
                if s1c is None:
                    s1c, s2c = p1, p2
                else:
                    ns1 = ttnn_mod.add(s1c, p1)
                    ns2 = ttnn_mod.add(s2c, p2)
                    _safe_free(ttnn_mod, s1c, s2c, p1, p2)
                    s1c, s2c = ns1, ns2

            s1 = self._group_reduce(s1c, n_frames, g_cnt, cpg)
            s2 = self._group_reduce(s2c, n_frames, g_cnt, cpg)
            _safe_free(ttnn_mod, s1c, s2c)
            s1c = s2c = None

            inv_n = 1.0 / float(self.shard_count * h_sz * w_sz * cpg)
            mean = ttnn_mod.multiply(s1, inv_n)
            m2 = ttnn_mod.multiply(s2, inv_n)
            mean_sq = ttnn_mod.multiply(mean, mean)
            var = ttnn_mod.subtract(m2, mean_sq)
            var_eps = ttnn_mod.add(var, self.eps)
            inv = ttnn_mod.rsqrt(var_eps)
            inv_exp = self._expand(inv, n_frames, g_cnt, cpg, c_sz)
            scale_c = ttnn_mod.multiply(inv_exp, self.affine_w)
            mean_exp = self._expand(mean, n_frames, g_cnt, cpg, c_sz)
            mean_sc = ttnn_mod.multiply(mean_exp, scale_c)
            shift_c = ttnn_mod.subtract(self.affine_b, mean_sc)
            _safe_free(ttnn_mod, s1, s2, mean, m2, mean_sq, var, var_eps, inv, inv_exp, mean_exp, mean_sc)

            xt = ttnn_mod.tilize_with_zero_padding(x4, use_multicore=True)
            if x_in_owned:
                _safe_free(ttnn_mod, x_in)
                x_in_owned = False
            if own_input:
                _safe_free(ttnn_mod, x_BTHWC)
            y_tile = None
            if hasattr(ttnn_mod, "multiply_") and hasattr(ttnn_mod, "add_"):
                mul_done = False
                try:
                    ttnn_mod.multiply_(xt, scale_c)
                    mul_done = True
                    ttnn_mod.add_(xt, shift_c)
                    _safe_free(ttnn_mod, scale_c, shift_c)
                    y_tile = xt
                except (RuntimeError, TypeError):
                    if mul_done:
                        y_tile = ttnn_mod.add(xt, shift_c)
                        _safe_free(ttnn_mod, xt, scale_c, shift_c)
                    else:
                        y_tile = None
            if y_tile is None:
                y = ttnn_mod.multiply(xt, scale_c)
                _safe_free(ttnn_mod, xt, scale_c)
                y_tile = ttnn_mod.add(y, shift_c)
                _safe_free(ttnn_mod, y, shift_c)
            if apply_silu:
                try:
                    ttnn_mod.silu(y_tile, output_tensor=y_tile)
                except (RuntimeError, TypeError):
                    ys = ttnn_mod.silu(y_tile)
                    _safe_free(ttnn_mod, y_tile)
                    y_tile = ys
            if should_use_untilize_multicore(h_sz, w_sz, c_sz, ttnn_mod):
                y_rm = ttnn_mod.untilize(y_tile, use_multicore=True)
            else:
                y_rm = ttnn_mod.to_layout(y_tile, ttnn_mod.ROW_MAJOR_LAYOUT)
            _safe_free(ttnn_mod, y_tile)
            return ttnn_mod.reshape(y_rm, (b_sz, t_sz, h_sz, w_sz, c_sz))
        finally:
            _safe_free(ttnn_mod, s1c, s2c)
            if x_in_owned:
                _safe_free(ttnn_mod, x_in)

    bh_kernels_enabled = os.environ.get(BH_KERNELS_ENV_VAR, "1").strip().lower() not in ("0", "false", "no", "off")
    bh_kernel_cache: dict[int, Any] = {}
    bh_warned = [False]

    def _get_bh_vae_kernels(gn_obj: Any, x_tensor: Any) -> Any | None:
        if not bh_kernels_enabled:
            return None
        if not (callable(getattr(ttnn_mod, "generic_op", None)) and hasattr(ttnn_mod, "ProgramDescriptor") and hasattr(ttnn_mod, "CBDescriptor")):
            return None
        dev = getattr(gn_obj, "mesh_device", None)
        if dev is None and callable(getattr(x_tensor, "device", None)):
            try:
                dev = x_tensor.device()
            except Exception:
                dev = None
        if dev is None:
            return None
        key = id(dev)
        if key in bh_kernel_cache:
            return bh_kernel_cache[key]
        try:
            import torch as _torch_mod
            tools_dir = str(Path(__file__).resolve().parent)
            if tools_dir not in sys.path:
                sys.path.insert(0, tools_dir)
            import h3_seedvr2_kernels as _ks

            vk = _ks.SeedVRVAEBlackholeKernels(dev, ttnn_mod, _torch_mod)
            bh_kernel_cache[key] = vk
            return vk
        except Exception as exc:
            bh_kernel_cache[key] = None
            if not bh_warned[0]:
                bh_warned[0] = True
                print(f"[vae-fast] WARN: Blackhole C++ VAE kernels unavailable ({exc}); using ttnn fallback", flush=True)
            return None

    def _forward_fused_silu(
        self,
        x_BTHWC: Any,
        *,
        apply_silu: bool = False,
        own_input: bool = False,
        return_halves: bool = False,
        next_conv: Any = None,
        mem: str | None = None,
    ) -> Any:
        if (
            getattr(self, "shard_count", SINGLE_BATCH) != SINGLE_BATCH
            or getattr(self, "_torch_wb", None) is None
            or getattr(vae_mod, "_TAP_DIR", None) is not None
        ):
            out = orig_gn_call(self, x_BTHWC)
            if own_input:
                _safe_free(ttnn_mod, x_BTHWC)
            if not apply_silu:
                return out
            h = ttnn_mod.silu(out)
            _safe_free(ttnn_mod, out)
            return ttnn_mod.to_layout(h, ttnn_mod.ROW_MAJOR_LAYOUT)

        b_sz, t_sz, h_sz, w_sz, c_sz = (int(d) for d in x_BTHWC.shape)
        if b_sz != SINGLE_BATCH:
            out = orig_gn_call(self, x_BTHWC)
            if own_input:
                _safe_free(ttnn_mod, x_BTHWC)
            if not apply_silu:
                return out
            h = ttnn_mod.silu(out)
            _safe_free(ttnn_mod, out)
            return ttnn_mod.to_layout(h, ttnn_mod.ROW_MAJOR_LAYOUT)

        # Wave 5 C++ Blackhole kernel fast path: 2-pass ROW_MAJOR GN+SiLU(+direct carry buffer / zero-DRAM in-place)
        vk = _get_bh_vae_kernels(self, x_BTHWC)
        if (
            vk is not None
            and getattr(x_BTHWC, "layout", ttnn_mod.ROW_MAJOR_LAYOUT) == ttnn_mod.ROW_MAJOR_LAYOUT
            and vk.can_run(t_sz, h_sz, w_sz, c_sz, int(self.num_groups))
        ):
            elems = t_sz * h_sz * w_sz * c_sz
            gamma_h, beta_h = self._torch_wb
            exp_ns_v = getattr(ttnn_mod, "experimental", None)
            can_cpp_carry = (
                return_halves
                and t_sz >= CAUSAL_TIME_PAD
                and elems <= PERFRAME_MAX_ELEMS
                and bool(getattr(vae_mod, "CARRY_INPLACE", False))
                and _conv_supports_fused_carry(next_conv, vae_mod, ttnn_mod, exp_ns_v, mem=mem)
                and list(next_conv.carry.shape) == [SINGLE_BATCH, CAUSAL_TIME_PAD, h_sz, w_sz, c_sz]
            )
            try:
                if can_cpp_carry:
                    out_pad = vk.rm_gn_silu_carry(
                        x_BTHWC,
                        gamma_h,
                        beta_h,
                        num_groups=int(self.num_groups),
                        eps=float(self.eps),
                        apply_silu=bool(apply_silu),
                        carry_rm=next_conv.carry,
                        update_carry=True,
                        inplace=False,
                    )
                    if own_input:
                        _safe_free(ttnn_mod, x_BTHWC)
                    return _PrePaddedCarry(out_pad, t_sz, (b_sz, t_sz, h_sz, w_sz, c_sz))
                if own_input:
                    # Zero-DRAM in-place C++ GN+SiLU (handles 2K 256ch even with shortcut_out live!)
                    return vk.rm_gn_silu_carry(
                        x_BTHWC,
                        gamma_h,
                        beta_h,
                        num_groups=int(self.num_groups),
                        eps=float(self.eps),
                        apply_silu=bool(apply_silu),
                        carry_rm=None,
                        update_carry=False,
                        inplace=True,
                    )
                if elems <= PERFRAME_MAX_ELEMS:
                    return vk.rm_gn_silu_carry(
                        x_BTHWC,
                        gamma_h,
                        beta_h,
                        num_groups=int(self.num_groups),
                        eps=float(self.eps),
                        apply_silu=bool(apply_silu),
                        carry_rm=None,
                        update_carry=False,
                        inplace=False,
                    )
            except Exception as exc:
                if not bh_warned[0]:
                    bh_warned[0] = True
                    print(f"[vae-fast] WARN: C++ rm_gn_silu_carry failed ({exc}); falling back to ttnn path", flush=True)

        strat = select_gn_strategy(t_sz, h_sz, w_sz, c_sz, own_input=own_input)
        if strat == "twopass" and hasattr(self, "affine_w") and hasattr(self, "_group_reduce"):
            return _twopass_fused_silu(self, x_BTHWC, apply_silu=apply_silu, own_input=own_input)

        x_in = x_BTHWC
        x_in_owned = False
        if getattr(x_in, "layout", ttnn_mod.ROW_MAJOR_LAYOUT) != ttnn_mod.ROW_MAJOR_LAYOUT:
            x_in = ttnn_mod.to_layout(x_in, ttnn_mod.ROW_MAJOR_LAYOUT)
            x_in_owned = x_in is not x_BTHWC

        hw = h_sz * w_sz
        use_untilize = should_use_untilize_multicore(h_sz, w_sz, c_sz, ttnn_mod)

        # Single-call B*T hardware GroupNorm+SiLU (0 slice, 0 concat — 1K 512ch 235 -> 61.9 ms = 3.80x!)
        # Keep x_in/x_BTHWC alive until group_norm succeeds so any exotic-shape L1 CB overflow falls back cleanly to perframe_t1.
        if strat == "bt_single":
            xt = gf = sf = srm = None
            bt_fallback = False
            try:
                grid_bt, _nvc_bt, pw_bt, pb_bt, mask_bt = self._pack_for(t_sz, hw)
                x4 = ttnn_mod.reshape(x_in, (t_sz, 1, hw, c_sz))
                xt = ttnn_mod.tilize_with_zero_padding(x4, use_multicore=True)
                try:
                    gf = ttnn_mod.group_norm(
                        xt,
                        num_groups=self.num_groups,
                        input_mask=mask_bt,
                        weight=pw_bt,
                        bias=pb_bt,
                        epsilon=self.eps,
                        num_out_blocks=-1,
                        memory_config=ttnn_mod.DRAM_MEMORY_CONFIG,
                        output_layout=ttnn_mod.TILE_LAYOUT,
                        core_grid=grid_bt,
                        inplace=False,
                        use_welford=True,
                    )
                except RuntimeError:
                    _safe_free(ttnn_mod, xt)
                    xt = None
                    bad_pk = self._packed.pop((t_sz, hw), None)
                    if bad_pk is not None:
                        _safe_free(ttnn_mod, *bad_pk[2:])
                    bt_fallback = True
                if not bt_fallback:
                    _safe_free(ttnn_mod, xt)
                    xt = None
                    if x_in_owned:
                        _safe_free(ttnn_mod, x_in)
                        x_in_owned = False
                    if own_input:
                        _safe_free(ttnn_mod, x_BTHWC)
                    if apply_silu:
                        try:
                            ttnn_mod.silu(gf, output_tensor=gf)
                            sf = gf
                        except (RuntimeError, TypeError):
                            sf = ttnn_mod.silu(gf)
                            _safe_free(ttnn_mod, gf)
                        gf = None
                    else:
                        sf = gf
                        gf = None
                    if use_untilize:
                        srm = ttnn_mod.untilize(sf, use_multicore=True)
                    else:
                        srm = ttnn_mod.to_layout(sf, ttnn_mod.ROW_MAJOR_LAYOUT)
                    _safe_free(ttnn_mod, sf)
                    sf = None
                    out_bt = ttnn_mod.reshape(srm, (b_sz, t_sz, h_sz, w_sz, c_sz))
                    srm = None
                    return out_bt
            except BaseException:
                _safe_free(ttnn_mod, xt, gf, sf, srm)
                if x_in_owned:
                    _safe_free(ttnn_mod, x_in)
                raise

        # 2-frame halves hardware GroupNorm+SiLU (1k_256: 46.5ms, 2k_128: 140.3ms; 2k_256 > 1.1B stays perframe_t1);
        # when return_halves=True, hands [h01, h23] directly to conv3d carry-concat (0 gn concat, 0 conv carry slice!).
        if strat == "t2_halves":
            halves: list[Any] = []
            keep_h: list[Any] = []
            cur_h: list[Any] = []
            t2_fallback = False
            freed_x_in = False
            try:
                grid_2, _nvc_2, pw_2, pb_2, mask_2 = self._pack_for(T2_HALVES_BATCH, hw)
                for h_idx, ti in enumerate((0, T2_HALVES_BATCH)):
                    cur_h.clear()
                    xh = ttnn_mod.slice(x_in, [0, ti, 0, 0, 0], [SINGLE_BATCH, ti + T2_HALVES_BATCH, h_sz, w_sz, c_sz])
                    cur_h.append(xh)
                    xh_4d = ttnn_mod.reshape(xh, (T2_HALVES_BATCH, 1, hw, c_sz))
                    cur_h.append(xh_4d)
                    xht = ttnn_mod.tilize_with_zero_padding(xh_4d, use_multicore=True)
                    cur_h.append(xht)
                    _safe_free(ttnn_mod, xh, xh_4d)
                    try:
                        gf = ttnn_mod.group_norm(
                            xht,
                            num_groups=self.num_groups,
                            input_mask=mask_2,
                            weight=pw_2,
                            bias=pb_2,
                            epsilon=self.eps,
                            num_out_blocks=-1,
                            memory_config=ttnn_mod.DRAM_MEMORY_CONFIG,
                            output_layout=ttnn_mod.TILE_LAYOUT,
                            core_grid=grid_2,
                            inplace=False,
                            use_welford=True,
                        )
                    except RuntimeError:
                        if h_idx == 0:
                            _safe_free(ttnn_mod, *cur_h, *halves, *keep_h)
                            cur_h.clear()
                            halves.clear()
                            keep_h.clear()
                            bad_pk = self._packed.pop((T2_HALVES_BATCH, hw), None)
                            if bad_pk is not None:
                                _safe_free(ttnn_mod, *bad_pk[2:])
                            t2_fallback = True
                            break
                        raise
                    cur_h.append(gf)
                    _safe_free(ttnn_mod, xht)
                    if h_idx == 1:
                        if x_in_owned:
                            _safe_free(ttnn_mod, x_in)
                            x_in_owned = False
                        if own_input:
                            _safe_free(ttnn_mod, x_BTHWC)
                            freed_x_in = True
                    if apply_silu:
                        try:
                            ttnn_mod.silu(gf, output_tensor=gf)
                            sf = gf
                        except (RuntimeError, TypeError):
                            sf = ttnn_mod.silu(gf)
                            cur_h.append(sf)
                            _safe_free(ttnn_mod, gf)
                    else:
                        sf = gf
                    if use_untilize:
                        srm = ttnn_mod.untilize(sf, use_multicore=True)
                    else:
                        srm = ttnn_mod.to_layout(sf, ttnn_mod.ROW_MAJOR_LAYOUT)
                    cur_h.append(srm)
                    _safe_free(ttnn_mod, sf)
                    fr = ttnn_mod.reshape(srm, (SINGLE_BATCH, T2_HALVES_BATCH, h_sz, w_sz, c_sz))
                    keep_h.append(srm)
                    halves.append(fr)
                    cur_h.clear()
                if not t2_fallback:
                    if x_in_owned:
                        _safe_free(ttnn_mod, x_in)
                        x_in_owned = False
                    if own_input and not freed_x_in:
                        _safe_free(ttnn_mod, x_BTHWC)
                    if return_halves:
                        res_h = _FusedHalves(halves, keep_h, (b_sz, t_sz, h_sz, w_sz, c_sz))
                        halves = []
                        keep_h = []
                        return res_h
                    out_h = ttnn_mod.concat(halves, dim=1)
                    _safe_free(ttnn_mod, *halves, *keep_h)
                    halves.clear()
                    keep_h.clear()
                    return out_h
            except BaseException:
                _safe_free(ttnn_mod, *cur_h, *halves, *keep_h)
                if x_in_owned:
                    _safe_free(ttnn_mod, x_in)
                raise

        grid, _nvc, pw, pb, mask = self._pack_for(SINGLE_BATCH, hw)

        frames: list[Any] = []
        keep: list[Any] = []
        cur_owned: list[Any] = []
        try:
            for ti in range(t_sz):
                cur_owned.clear()
                if t_sz == SINGLE_BATCH:
                    xf = x_in
                else:
                    xf = ttnn_mod.slice(x_in, [0, ti, 0, 0, 0], [SINGLE_BATCH, ti + 1, h_sz, w_sz, c_sz])
                    cur_owned.append(xf)
                xf_4d = ttnn_mod.reshape(xf, (SINGLE_BATCH, 1, hw, c_sz))
                if t_sz > SINGLE_BATCH:
                    cur_owned.append(xf_4d)
                xft = ttnn_mod.tilize_with_zero_padding(xf_4d, use_multicore=True)
                cur_owned.append(xft)
                if t_sz > SINGLE_BATCH:
                    _safe_free(ttnn_mod, xf, xf_4d)
                elif own_input:
                    _safe_free(ttnn_mod, x_BTHWC)
                gf = ttnn_mod.group_norm(
                    xft,
                    num_groups=self.num_groups,
                    input_mask=mask,
                    weight=pw,
                    bias=pb,
                    epsilon=self.eps,
                    num_out_blocks=-1,
                    memory_config=ttnn_mod.DRAM_MEMORY_CONFIG,
                    output_layout=ttnn_mod.TILE_LAYOUT,
                    core_grid=grid,
                    inplace=False,
                    use_welford=True,
                )
                cur_owned.append(gf)
                _safe_free(ttnn_mod, xft)
                if apply_silu:
                    try:
                        ttnn_mod.silu(gf, output_tensor=gf)
                        sf = gf
                    except (RuntimeError, TypeError):
                        sf = ttnn_mod.silu(gf)
                        cur_owned.append(sf)
                        _safe_free(ttnn_mod, gf)
                else:
                    sf = gf
                if use_untilize:
                    srm = ttnn_mod.untilize(sf, use_multicore=True)
                else:
                    srm = ttnn_mod.to_layout(sf, ttnn_mod.ROW_MAJOR_LAYOUT)
                cur_owned.append(srm)
                _safe_free(ttnn_mod, sf)
                fr = ttnn_mod.reshape(srm, (SINGLE_BATCH, 1, h_sz, w_sz, c_sz))
                if t_sz == SINGLE_BATCH:
                    cur_owned.clear()
                    return fr
                keep.append(srm)
                frames.append(fr)
                cur_owned.clear()

            if t_sz > SINGLE_BATCH and own_input:
                _safe_free(ttnn_mod, x_BTHWC)
            out = ttnn_mod.concat(frames, dim=1)
            _safe_free(ttnn_mod, *frames, *keep)
            frames.clear()
            keep.clear()
            return out
        except BaseException:
            _safe_free(ttnn_mod, *cur_owned, *frames, *keep)
            raise
        finally:
            if x_in_owned:
                _safe_free(ttnn_mod, x_in)

    def _gn_call(self, x_BTHWC: Any, core_grid=None) -> Any:
        if core_grid is not None:
            return orig_gn_call(self, x_BTHWC, core_grid)
        return self.forward_fused_silu(x_BTHWC, apply_silu=False)

    pw_patched = _patch_pointwise_and_class_a_conv3d(vae_mod, ttnn_mod)

    def _resnet_call(self, x: Any, *, mem: str = disabled_mem, own: bool = False) -> Any:
        n = self.name
        residual = x
        owned = own
        shortcut_out = None
        if self.conv_shortcut is not None:
            shortcut_out = tap_fn(f"{n}.conv_shortcut", self.conv_shortcut(x, mem=mem))
        own_x_for_norm1 = bool(shortcut_out is not None and owned)
        can_fuse = bool(pw_patched and mem == active_mem and getattr(vae_mod, "_TAP_DIR", None) is None)
        h = self.norm1.forward_fused_silu(
            x, apply_silu=True, own_input=own_x_for_norm1, return_halves=can_fuse, next_conv=self.conv1, mem=mem
        )
        if shortcut_out is not None:
            if owned and h is not x:
                free_fn(x)
            residual, owned = shortcut_out, True
        h = tap_fn(f"{n}.conv1", self.conv1(h, mem=mem, own=True))
        h_in = h
        h = self.norm2.forward_fused_silu(
            h_in, apply_silu=True, own_input=True, return_halves=can_fuse, next_conv=self.conv2, mem=mem
        )
        if not isinstance(h, (_FusedHalves, _PrePaddedCarry)):
            h = tap_fn(f"{n}.dropout", h)
        if h is not h_in:
            free_fn(h_in)
        h = tap_fn(f"{n}.conv2", self.conv2(h, mem=mem, own=True))
        out = ttnn_mod.add(residual, h)
        free_fn(h)
        if owned:
            free_fn(residual)
        return out

    gn_cls.forward_fused_silu = _forward_fused_silu
    gn_cls.__call__ = _gn_call
    res_cls.__call__ = _resnet_call

    if dec_cls is not None:
        _patch_dec_call_and_compact(
            dec_cls,
            vae_mod,
            ttnn_mod,
            pw_patched=pw_patched,
            tap_fn=tap_fn,
            free_fn=free_fn,
            disabled_mem=disabled_mem,
            active_mem=active_mem,
            out_ch=int(out_ch),
        )

    if enc_cls is not None:
        def _enc_call(self, x_BTHWC: Any, *, mem: str = disabled_mem) -> Any:
            exp_in = getattr(self.conv_in, "in_channels", None)
            if exp_in is not None and int(x_BTHWC.shape[-1]) != int(exp_in):
                raise SeedVR2VAEFastError(f"encoder video channels {x_BTHWC.shape[-1]} != conv_in.in_channels {exp_in}")
            x = tap_fn("conv_in", self.conv_in(x_BTHWC, mem=mem))
            for blk in self.down_blocks:
                x = blk(x, mem=mem)
            x = tap_fn("mid_block.resnets.0", self.mid_resnets[0](x, mem=mem))
            if self.mid_attn is not None:
                x = self.mid_attn(x)
            x = tap_fn("mid_block.resnets.1", self.mid_resnets[1](x, mem=mem))
            x_prev = x
            can_fuse_out = bool(pw_patched and mem == active_mem and getattr(vae_mod, "_TAP_DIR", None) is None)
            x_act = self.norm_out.forward_fused_silu(
                x_prev, apply_silu=True, own_input=True, return_halves=can_fuse_out, next_conv=self.conv_out, mem=mem
            )
            if not isinstance(x_act, (_FusedHalves, _PrePaddedCarry)):
                x_act = tap_fn("conv_act", x_act)
            if x_act is not x_prev:
                free_fn(x_prev)
            if isinstance(x_act, (_FusedHalves, _PrePaddedCarry)):
                x_pad = self.conv_out(x_act, mem=mem, own=True)
            else:
                x_pad = self.conv_out(x_act, mem=mem)
                free_fn(x_act)
            if int(x_pad.shape[-1]) > int(enc_out_ch):
                x = x_pad[:, :, :, :, :enc_out_ch]
                free_fn(x_pad)
            else:
                x = x_pad
            tap_fn("conv_out", x)
            return tap_fn("encoder", x)

        enc_cls.__call__ = _enc_call

    vae_mod._h3_fast_vae_patched = True
    return {"patched": True, "reason": "applied", "pointwise_mm": pw_patched}


def _iter_decoder_norms(dec_obj: Any):
    """Yield every SeedVRGroupNorm module inside a SeedVRDecoder3D instance."""
    for r in getattr(dec_obj, "mid_resnets", ()):
        yield r.norm1
        yield r.norm2
    ma = getattr(dec_obj, "mid_attn", None)
    if ma is not None and hasattr(ma, "group_norm"):
        yield ma.group_norm
    for blk in getattr(dec_obj, "up_blocks", ()):
        for r in getattr(blk, "resnets", ()):
            yield r.norm1
            yield r.norm2
    if hasattr(dec_obj, "norm_out"):
        yield dec_obj.norm_out


def _clear_decoder_gn_packed(dec_obj: Any, ttnn_mod: Any) -> int:
    """Deallocate and clear all cached GroupNorm _packed buffers on a decoder."""
    cleared = 0
    for nm in _iter_decoder_norms(dec_obj):
        pk = getattr(nm, "_packed", None)
        if isinstance(pk, dict) and pk:
            for _k, tup in pk.items():
                _safe_free(ttnn_mod, *tup[2:])
                cleared += 1
            pk.clear()
    return cleared


def collect_decoder_carry_specs(
    dec_obj: Any,
    batch: int,
    h_lat: int,
    w_lat: int,
) -> list[tuple[Any, tuple[int, int, int, int, int]]]:
    """Deterministically collect (conv, (B, time_pad, H, W, C_in)) for every causal conv in SeedVRDecoder3D."""
    specs: list[tuple[Any, tuple[int, int, int, int, int]]] = []

    def _add(conv: Any, h: int, w: int) -> None:
        if conv is None:
            return
        tp = int(getattr(conv, "time_pad", 0) or 0)
        if tp > 0:
            specs.append((conv, (int(batch), tp, int(h), int(w), int(conv.in_channels))))

    def _add_resnet(r: Any, h: int, w: int) -> None:
        _add(getattr(r, "conv1", None), h, w)
        _add(getattr(r, "conv2", None), h, w)
        _add(getattr(r, "conv_shortcut", None), h, w)

    cur_h, cur_w = int(h_lat), int(w_lat)
    _add(getattr(dec_obj, "conv_in", None), cur_h, cur_w)
    for r in getattr(dec_obj, "mid_resnets", ()):
        _add_resnet(r, cur_h, cur_w)
    for blk in getattr(dec_obj, "up_blocks", ()):
        for r in getattr(blk, "resnets", ()):
            _add_resnet(r, cur_h, cur_w)
        up = getattr(blk, "upsampler", None)
        if up is not None:
            _add(getattr(up, "upscale_conv", None), cur_h, cur_w)
            cur_h *= DOD_UPSAMPLE_FACTOR
            cur_w *= DOD_UPSAMPLE_FACTOR
            _add(getattr(up, "conv", None), cur_h, cur_w)
    _add(getattr(dec_obj, "conv_out", None), cur_h, cur_w)
    return specs


def preallocate_decoder_carries(
    dec_obj: Any,
    ttnn_mod: Any,
    batch: int,
    h_lat: int,
    w_lat: int,
) -> tuple[int, int]:
    """DoD static carry pre-allocation: allocate all causal carries DESC in DRAM (0 B host RAM, ~0.7 ms)."""
    empty_fn = getattr(ttnn_mod, "empty", None)
    if not callable(empty_fn):
        raise SeedVR2VAEFastError("ttnn.empty unavailable for DoD carry pre-allocation")
    _clear_decoder_gn_packed(dec_obj, ttnn_mod)
    reset_fn = getattr(dec_obj, "reset_carry", None)
    if callable(reset_fn):
        reset_fn()
    specs = collect_decoder_carry_specs(dec_obj, batch, h_lat, w_lat)
    specs.sort(key=lambda cs: -(cs[1][0] * cs[1][1] * cs[1][2] * cs[1][3] * cs[1][4]))
    allocated: list[tuple[Any, Any]] = []
    total_bytes = 0
    try:
        for conv, shape in specs:
            buf = empty_fn(
                shape,
                dtype=conv.dtype,
                layout=ttnn_mod.ROW_MAJOR_LAYOUT,
                device=dec_obj.mesh_device,
                memory_config=ttnn_mod.DRAM_MEMORY_CONFIG,
            )
            conv.carry = buf
            allocated.append((conv, buf))
            vol_fn = getattr(buf, "volume", None)
            esz_fn = getattr(buf, "element_size", None)
            if callable(vol_fn) and callable(esz_fn):
                total_bytes += int(vol_fn()) * int(esz_fn())
    except BaseException:
        for conv, buf in allocated:
            _safe_free(ttnn_mod, buf)
            conv.carry = None
        dec_obj._h3_prealloc_carries = []
        if callable(reset_fn):
            try:
                reset_fn()
            except Exception:
                pass
        raise
    dec_obj._h3_prealloc_carries = allocated
    return len(specs), total_bytes


def _dec_call_entry_prealloc(
    dec_obj: Any,
    z_BTHWC: Any,
    mem: Any,
    vae_mod: Any,
    ttnn_mod: Any,
) -> None:
    """Engage DoD static carry pre-allocation on chunk 0 (T=1, CARRY_INPLACE, unsharded, empty carries)."""
    init_mem = getattr(vae_mod, "INITIALIZING", None)
    if (
        init_mem is None
        or mem != init_mem
        or int(z_BTHWC.shape[1]) != DOD_INIT_LAT_T_REQUIRED
        or not bool(getattr(vae_mod, "CARRY_INPLACE", False))
        or bool(getattr(vae_mod, "CARRY_HOST", False))
        or getattr(dec_obj, "t_parallel_axis", None) is not None
        or not hasattr(dec_obj, "mesh_device")
    ):
        return
    convs_fn = getattr(dec_obj, "_convs", None)
    if not callable(convs_fn):
        return
    convs = list(convs_fn())
    if not convs or any(getattr(c, "carry", None) is not None for c in convs):
        return
    try:
        t0 = time.perf_counter()
        n_c, b_c = preallocate_decoder_carries(
            dec_obj, ttnn_mod, int(z_BTHWC.shape[0]), int(z_BTHWC.shape[BTHWC_H_AXIS]), int(z_BTHWC.shape[BTHWC_W_AXIS])
        )
        dec_obj._h3_carries_preallocated = True
        dec_obj._h3_carries_prealloc_count = int(n_c)
        print(
            f"[vae-fast] DoD preallocated {n_c} carries ({b_c / GIB_BYTES:.2f} GiB) in "
            f"{(time.perf_counter() - t0) * DOD_MS_PER_S:.1f} ms (0 B host RAM)",
            flush=True,
        )
    except Exception as exc:
        dec_obj._h3_carries_preallocated = False
        print(f"[vae-fast] WARN: DoD carry prealloc skipped ({type(exc).__name__}: {exc}); will compact_carries()", flush=True)


def _patch_dec_call_and_compact(
    dec_cls: Any,
    vae_mod: Any,
    ttnn_mod: Any,
    *,
    pw_patched: bool,
    tap_fn: Any,
    free_fn: Any,
    disabled_mem: Any,
    active_mem: Any,
    out_ch: int,
) -> None:
    orig_compact = getattr(dec_cls, "compact_carries", None)
    orig_reset = getattr(dec_cls, "reset_carry", None)

    def _dec_call(self, z_BTHWC: Any, *, mem: str = disabled_mem) -> Any:
        exp_in = getattr(self.conv_in, "in_channels", None)
        if exp_in is not None and int(z_BTHWC.shape[-1]) != int(exp_in):
            raise SeedVR2VAEFastError(f"decoder latent channels {z_BTHWC.shape[-1]} != conv_in.in_channels {exp_in}")
        if getattr(self, "t_parallel_axis", None) is not None:
            vae_mod.SHARD_HEAD_PAD_NOW = 0
        _dec_call_entry_prealloc(self, z_BTHWC, mem, vae_mod, ttnn_mod)
        x = tap_fn("conv_in", self.conv_in(z_BTHWC, mem=mem))
        x = tap_fn("mid_block.resnets.0", self.mid_resnets[0](x, mem=mem))
        if self.mid_attn is not None:
            x = self.mid_attn(x)
        x = tap_fn("mid_block.resnets.1", self.mid_resnets[1](x, mem=mem))
        for blk in self.up_blocks:
            x = blk(x, mem=mem, own=True)
        x_prev = x
        can_fuse_out = bool(pw_patched and mem == active_mem and getattr(vae_mod, "_TAP_DIR", None) is None)
        x_act = self.norm_out.forward_fused_silu(
            x_prev, apply_silu=True, own_input=True, return_halves=can_fuse_out, next_conv=self.conv_out, mem=mem
        )
        if not isinstance(x_act, (_FusedHalves, _PrePaddedCarry)):
            x_act = tap_fn("conv_act", x_act)
        if x_act is not x_prev:
            free_fn(x_prev)
        if isinstance(x_act, (_FusedHalves, _PrePaddedCarry)):
            x_pad = self.conv_out(x_act, mem=mem, own=True)
        else:
            x_pad = self.conv_out(x_act, mem=mem)
            free_fn(x_act)
        if int(x_pad.shape[-1]) > int(out_ch):
            x = x_pad[:, :, :, :, :out_ch]
            free_fn(x_pad)
        else:
            x = x_pad
        tap_fn("conv_out", x)
        return tap_fn("decoder", x)

    dec_cls.__call__ = _dec_call

    if callable(orig_reset):
        def _reset_carry_clear_dod(self) -> None:
            self._h3_carries_preallocated = False
            self._h3_carries_prealloc_count = 0
            self._h3_prealloc_carries = []
            orig_reset(self)

        dec_cls.reset_carry = _reset_carry_clear_dod

    if callable(orig_compact):
        def _compact_with_packed_defrag(self) -> int:
            if (
                bool(getattr(self, "_h3_carries_preallocated", False))
                and bool(getattr(vae_mod, "CARRY_INPLACE", False))
                and not bool(getattr(vae_mod, "CARRY_HOST", False))
                and getattr(self, "t_parallel_axis", None) is None
            ):
                convs_fn = getattr(self, "_convs", None)
                convs = [c for c in convs_fn() if int(getattr(c, "time_pad", 0) or 0) > 0] if callable(convs_fn) else []
                exp_n = int(getattr(self, "_h3_carries_prealloc_count", 0))
                pre_pairs = list(getattr(self, "_h3_prealloc_carries", ()) or ())
                if (
                    convs
                    and len(convs) == exp_n
                    and len(pre_pairs) == exp_n
                    and all(
                        c.carry is orig_buf
                        and orig_buf is not None
                        and not hasattr(orig_buf, "numel")
                        and (not hasattr(orig_buf, "is_allocated") or orig_buf.is_allocated())
                        for c, orig_buf in pre_pairs
                    )
                ):
                    self._compact_stats = {
                        "tensors": len(convs),
                        "device_bytes": 0,
                        "host_bytes": 0,
                        "host_dtype_effective": "prealloc_dod",
                        "order_effective": "desc_prealloc",
                        "branch_effective": "single",
                    }
                    return 0
            self._h3_carries_preallocated = False
            self._h3_prealloc_carries = []

            saved_keys: list[tuple[Any, list[tuple[int, int]]]] = []
            for nm in _iter_decoder_norms(self):
                pk = getattr(nm, "_packed", None)
                if isinstance(pk, dict) and pk:
                    saved_keys.append((nm, list(pk.keys())))
                    for _k, tup in pk.items():
                        _safe_free(ttnn_mod, *tup[2:])
                    pk.clear()
            moved = orig_compact(self)
            for nm, keys in saved_keys:
                seen_keys: set[tuple[int, int]] = set()
                for nb, hw_k in keys:
                    if (nb, hw_k) not in seen_keys:
                        nm._pack_for(nb, hw_k)
                        seen_keys.add((nb, hw_k))
                    ch_n = int(getattr(nm, "num_channels", 0))
                    if (
                        hw_k >= T2_HALVES_MIN_HW
                        and ch_n in T2_HALVES_VALID_CS
                        and (T2_HALVES_TARGET_T * hw_k * ch_n) <= T2_HALVES_MAX_ELEMS
                        and (T2_HALVES_BATCH, hw_k) not in seen_keys
                    ):
                        nm._pack_for(T2_HALVES_BATCH, hw_k)
                        seen_keys.add((T2_HALVES_BATCH, hw_k))
            return moved

        dec_cls.compact_carries = _compact_with_packed_defrag


def _write_done_marker(done_dir: Path | None, stage: str, job_id: str, artifact: Path) -> None:
    if done_dir is None:
        return
    if stage not in ("encode", "decode") or not SAFE_JOB_ID_RE.fullmatch(job_id):
        raise SeedVR2VAEFastError(f"invalid done marker stage/job_id: {stage!r}/{job_id!r}")
    _reject_symlink(done_dir, "done_dir")
    raw_marker = done_dir / f"ckpt_{stage}_{job_id}.done"
    _reject_symlink(raw_marker, "done marker")
    base_res = done_dir.resolve()
    if not raw_marker.resolve().is_relative_to(base_res):
        raise SeedVR2VAEFastError(f"done marker escaped done_dir: {raw_marker}")
    _atomic_write_json(raw_marker, {"stage": stage, "job_id": job_id, "artifact": artifact.name, "size": artifact.stat().st_size, "ts": time.time()})


def _unlink_if_regular(path: Path) -> bool:
    """Safely remove a completed stage input artifact (never follows symlinks)."""
    try:
        if path.is_symlink() or not path.is_file():
            return False
        path.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def _wait_decode_backpressure(out_dir: Path, max_out_bytes: int, stop_spec: str | None) -> bool:
    """Pause decode before creating another RGB24 file if unpulled out_*.rgb24 bytes exceed cap; raises on deadline."""
    if max_out_bytes <= 0:
        return True
    deadline = time.monotonic() + BACKPRESSURE_MAX_WAIT_S
    while True:
        if _stop_requested(stop_spec):
            return False
        total = 0
        try:
            entries = list(out_dir.iterdir())
        except OSError:
            entries = []
        for entry in entries:
            try:
                if (
                    entry.name.startswith("out_")
                    and (entry.name.endswith(".rgb24") or entry.name.endswith(".rgb"))
                    and not entry.is_symlink()
                    and entry.is_file()
                ):
                    total += entry.stat().st_size
            except FileNotFoundError:
                continue
            except OSError:
                continue
        if total < max_out_bytes:
            return True
        if time.monotonic() >= deadline:
            raise SeedVR2VAEFastError(
                f"decode backpressure timed out after {BACKPRESSURE_MAX_WAIT_S:.0f}s "
                f"({total} B unpulled out_*.rgb24 >= cap {max_out_bytes} B)"
            )
        time.sleep(BACKPRESSURE_POLL_S)


def _run_encode_batch(args: argparse.Namespace, vae_mod: Any, ttnn_mod: Any) -> int:
    """Persistent 1-card multi-clip VAE encoder: opens device & loads weights ONCE across all clips."""
    import torch

    if int(args.chunk) < 1:
        raise SeedVR2VAEFastError(f"encode-batch requires --chunk >= 1, got {args.chunk!r}")
    jobs = load_vae_batch_manifest(args.batch_manifest)
    done_dir = Path(os.path.abspath(args.done_dir)) if args.done_dir else None
    if done_dir is not None:
        _reject_symlink(done_dir, "done_dir")

    vae_mod.FP32_DEST_ACC = True
    vae_mod.MATH_FIDELITY = getattr(ttnn_mod.MathFidelity, args.math_fidelity)
    vae_mod.CARRY_HOST = False
    mesh = ttnn_mod.open_mesh_device(ttnn_mod.MeshShape(1, 1), l1_small_size=int(args.l1_small_size))
    oncard_pad_ok = True
    try:
        t_ld = time.perf_counter()
        sd = _load_vae_state_dict(args.ckpt, fallback_ckpt=getattr(args, "fallback_ckpt", None))
        enc = vae_mod.SeedVREncoder3D(mesh)
        enc.load_torch(sd)
        del sd
        print(f"[vae-fast] encode-batch ready ({len(jobs)} clips) in {time.perf_counter() - t_ld:.2f}s", flush=True)

        for idx, jb in enumerate(jobs):
            if _stop_requested(args.stop_file):
                return STOP_EXIT_CODE
            vid = torch.load(jb["input"], map_location="cpu", weights_only=True)
            _b, t_tot, _h, _w, c_ch = vid.shape
            if int(t_tot) < 1:
                raise SeedVR2VAEFastError(f"empty video tensor for {jb['job_id']}: {list(vid.shape)}")
            pad_c = int(enc.conv_in.in_channels) - int(c_ch)
            enc.reset_carry()
            outs: list[Any] = []
            per_chunk: list[float] = []
            first = True
            t_pos = 0
            stopped = False
            while t_pos < t_tot:
                if _stop_requested(args.stop_file):
                    stopped = True
                    break
                n_fr = min(int(args.chunk) + (1 if first else 0), t_tot - t_pos)
                tc = time.perf_counter()
                xc = vid[:, t_pos : t_pos + n_fr].bfloat16()
                x_t = o = None
                try:
                    if pad_c > 0 and oncard_pad_ok and (int(c_ch) % 2 == 0):
                        x_raw = None
                        try:
                            x_raw = ttnn_mod.from_torch(
                                xc, dtype=ttnn_mod.bfloat16, layout=ttnn_mod.ROW_MAJOR_LAYOUT,
                                device=mesh, memory_config=ttnn_mod.DRAM_MEMORY_CONFIG,
                            )
                            x_t = ttnn_mod.pad(x_raw, ((0, 0), (0, 0), (0, 0), (0, 0), (0, pad_c)), value=0.0)
                            _safe_free(ttnn_mod, x_raw)
                        except (RuntimeError, TypeError):
                            _safe_free(ttnn_mod, x_raw)
                            oncard_pad_ok = False
                    if x_t is None:
                        if pad_c > 0:
                            xc = torch.nn.functional.pad(xc, (0, pad_c))
                        x_t = ttnn_mod.from_torch(
                            xc, dtype=ttnn_mod.bfloat16, layout=ttnn_mod.ROW_MAJOR_LAYOUT,
                            device=mesh, memory_config=ttnn_mod.DRAM_MEMORY_CONFIG,
                        )
                    o = enc(x_t, mem=vae_mod.INITIALIZING if first else vae_mod.ACTIVE)
                    _safe_free(ttnn_mod, x_t)
                    x_t = None
                    oc = ttnn_mod.to_torch(ttnn_mod.get_device_tensors(o)[0]).float()
                    _safe_free(ttnn_mod, o)
                    o = None
                finally:
                    _safe_free(ttnn_mod, x_t, o)
                outs.append(oc)
                per_chunk.append(time.perf_counter() - tc)
                t_pos += n_fr
                first = False

            complete = bool(t_pos >= t_tot and outs)
            out_p = Path(jb["out"])
            if complete:
                ml = torch.cat(outs, dim=1)
                if int(ml.shape[-1]) != LATENT_MOMENT_CH:
                    raise SeedVR2VAEFastError(f"encoder output channels {ml.shape[-1]} != {LATENT_MOMENT_CH}")
                mean, logvar = ml[..., :LATENT_CH_HALF], ml[..., LATENT_CH_HALF:]
                logvar = logvar.clamp(LOGVAR_MIN, LOGVAR_MAX)
                gen = torch.Generator().manual_seed(int(args.seed))
                latent = (mean + torch.exp(POSTERIOR_STD_HALF * logvar) * torch.randn(mean.shape, generator=gen)) if int(args.use_sample) else mean
                latent = latent * float(args.scaling_factor)
                tmp_pt = out_p.with_name(f".{out_p.name}.tmp_{os.getpid()}")
                _reject_symlink(tmp_pt, "tmp latent")
                try:
                    torch.save(latent, tmp_pt)
                    os.replace(tmp_pt, out_p)
                except BaseException:
                    tmp_pt.unlink(missing_ok=True)
                    raise
                meta = {
                    "phase": "encode", "chunks": len(outs), "per_chunk_s": per_chunk,
                    "in_shape": list(vid.shape), "latent_shape": list(latent.shape),
                    "complete": True,
                }
                _atomic_write_json(out_p.with_suffix(".json"), meta)
                _write_done_marker(done_dir, "encode", jb["job_id"], out_p)
                if getattr(args, "gc_inputs", False):
                    _unlink_if_regular(Path(jb["input"]))
                print(
                    f"[vae-fast] encode {idx + 1}/{len(jobs)} ({jb['job_id']}) done in {sum(per_chunk):.2f}s",
                    flush=True,
                )
            else:
                _atomic_write_json(out_p.with_suffix(".json"), {"phase": "encode", "complete": False})
                if stopped or _stop_requested(args.stop_file):
                    return STOP_EXIT_CODE
                raise SeedVR2VAEFastError(
                    f"encode-batch incomplete for {jb['job_id']}: encoded {t_pos}/{t_tot} frames (outs={len(outs)})"
                )
    finally:
        ttnn_mod.close_mesh_device(mesh)
    return 0


def _run_decode_batch(args: argparse.Namespace, vae_mod: Any, ttnn_mod: Any) -> int:
    """Persistent 1-card multi-clip VAE decoder reusing compacted carry slots in-place + async D2H writer."""
    import torch

    if int(args.chunk) < 1 or int(args.first_extra) < 0:
        raise SeedVR2VAEFastError(f"decode-batch requires --chunk >= 1 and --first-extra >= 0, got {args.chunk}/{args.first_extra}")
    jobs = load_vae_batch_manifest(args.batch_manifest)
    done_dir = Path(os.path.abspath(args.done_dir)) if args.done_dir else None
    if done_dir is not None:
        _reject_symlink(done_dir, "done_dir")

    vae_mod.FP32_DEST_ACC = True
    vae_mod.MATH_FIDELITY = getattr(ttnn_mod.MathFidelity, args.math_fidelity)
    vae_mod.CARRY_HOST = False
    mesh = ttnn_mod.open_mesh_device(ttnn_mod.MeshShape(1, 1), l1_small_size=int(args.l1_small_size))
    try:
        t_ld = time.perf_counter()
        sd = _load_vae_state_dict(args.ckpt, fallback_ckpt=getattr(args, "fallback_ckpt", None))
        dec = vae_mod.SeedVRDecoder3D(mesh)
        dec.load_torch(sd)
        del sd
        print(f"[vae-fast] decode-batch ready ({len(jobs)} clips) in {time.perf_counter() - t_ld:.2f}s", flush=True)

        compacted_key: tuple[int, int, int, int, int] | None = None
        max_out_b = int(getattr(args, "max_out_bytes", 0) or 0)
        for idx, jb in enumerate(jobs):
            if _stop_requested(args.stop_file):
                return STOP_EXIT_CODE
            out_p = Path(jb["out"])
            if max_out_b > 0 and not _wait_decode_backpressure(out_p.parent, max_out_b, args.stop_file):
                return STOP_EXIT_CODE
            z = torch.load(jb["input"], map_location="cpu", weights_only=True)
            b_lat, t_lat, h_lat, w_lat, c_lat = (int(d) for d in z.shape)
            if t_lat < 1:
                raise SeedVR2VAEFastError(f"empty latent tensor for {jb['job_id']}: {list(z.shape)}")
            z = z.float() / float(args.scaling_factor)
            pad_c = int(dec.conv_in.in_channels) - c_lat
            if pad_c > 0:
                z = torch.nn.functional.pad(z, (0, pad_c))
            z_t = ttnn_mod.from_torch(
                z, dtype=ttnn_mod.bfloat16, layout=ttnn_mod.ROW_MAJOR_LAYOUT,
                device=mesh, memory_config=ttnn_mod.DRAM_MEMORY_CONFIG,
            )
            del z
            stopped = False
            frames_written = 0
            per_chunk: list[float] = []
            t_pos = 0
            got_bytes = 0
            exp_bytes = int(jb["frames"]) * int(jb["res_w"]) * int(jb["res_h"]) * RGB_CHANNELS
            need_compact = True
            complete = False
            try:
                first_n_lat = min(int(args.chunk) + int(args.first_extra), t_lat)
                cur_key = (b_lat, h_lat, w_lat, int(dec.conv_in.in_channels), first_n_lat)
                carry_inplace_on = bool(getattr(vae_mod, "CARRY_INPLACE", False))
                # Reuse compacted carry buffers in-place ONLY when CARRY_INPLACE is verified True and geometry matches.
                need_compact = (not carry_inplace_on) or (compacted_key != cur_key)
                if need_compact:
                    dec.reset_carry()

                out_p = Path(jb["out"])
                _reject_symlink(out_p, f"decode_out[{jb['job_id']}]")
                out_p.parent.mkdir(parents=True, exist_ok=True)
                tmp_out = out_p.with_name(f".{out_p.name}.tmp_{os.getpid()}")
                _reject_symlink(tmp_out, f"decode_tmp[{jb['job_id']}]")
                first = True
                try:
                    with open(tmp_out, "wb") as raw, ThreadPoolExecutor(max_workers=1, thread_name_prefix="vae-d2h") as w_pool:
                        pending_write: Future[int] | None = None

                        def _convert_and_write(px_t: Any) -> int:
                            u8 = ((px_t[0] + 1.0) * UINT8_SCALE).clamp(0, UINT8_MAX).to(torch.uint8).numpy()
                            raw.write(u8.tobytes())
                            return int(u8.shape[0])

                        try:
                            while t_pos < t_lat:
                                if _stop_requested(args.stop_file):
                                    stopped = True
                                    break
                                n_lat = min(int(args.chunk) + (int(args.first_extra) if first else 0), t_lat - t_pos)
                                tc = time.perf_counter()
                                z_sl = o = None
                                try:
                                    z_sl = z_t[:, t_pos : t_pos + n_lat, :, :, :] if n_lat < t_lat else z_t
                                    o = dec(z_sl, mem=vae_mod.INITIALIZING if first else vae_mod.ACTIVE)
                                    if z_sl is not z_t:
                                        _safe_free(ttnn_mod, z_sl)
                                        z_sl = None
                                    px = ttnn_mod.to_torch(ttnn_mod.get_device_tensors(o)[0]).float()
                                    _safe_free(ttnn_mod, o)
                                    o = None
                                finally:
                                    if z_sl is not None and z_sl is not z_t:
                                        _safe_free(ttnn_mod, z_sl)
                                    _safe_free(ttnn_mod, o)
                                if pending_write is not None:
                                    frames_written += pending_write.result()
                                pending_write = w_pool.submit(_convert_and_write, px)
                                per_chunk.append(time.perf_counter() - tc)
                                t_pos += n_lat
                                if first and need_compact:
                                    mv = dec.compact_carries()
                                    compacted_key = cur_key if bool(getattr(vae_mod, "CARRY_INPLACE", False)) else None
                                    print(f"[vae-fast] compacted carries ONCE ({mv / GIB_BYTES:.2f} GiB) for key={cur_key}", flush=True)
                                first = False
                            if pending_write is not None:
                                frames_written += pending_write.result()
                                pending_write = None
                            raw.flush()
                            os.fsync(raw.fileno())
                        finally:
                            if pending_write is not None:
                                try:
                                    frames_written += pending_write.result()
                                except Exception:
                                    pass
                            _safe_free(ttnn_mod, z_t)
                            z_t = None

                    got_bytes = tmp_out.stat().st_size if tmp_out.is_file() else 0
                    complete = bool(t_pos >= t_lat and frames_written == int(jb["frames"]) and got_bytes == exp_bytes)
                    if complete:
                        os.replace(tmp_out, out_p)
                    else:
                        tmp_out.unlink(missing_ok=True)
                except BaseException:
                    tmp_out.unlink(missing_ok=True)
                    raise
            finally:
                _safe_free(ttnn_mod, z_t)

            steady = per_chunk[1:] or per_chunk
            steady_mean = (sum(steady) / len(steady)) if steady else 0.0
            meta = {
                "phase": "decode", "chunks": len(per_chunk), "per_chunk_s": per_chunk,
                "frames_written": frames_written, "latent_frames_done": t_pos, "latent_frames": t_lat,
                "bytes": out_p.stat().st_size if (complete and out_p.is_file()) else 0,
                "cold_s": per_chunk[0] if per_chunk else None,
                "steady_mean_s": steady_mean if steady else None,
                "reused_carries": not need_compact,
                "complete": complete,
            }
            _atomic_write_json(out_p.with_suffix(".json"), meta)
            if complete:
                _write_done_marker(done_dir, "decode", jb["job_id"], out_p)
                if getattr(args, "gc_inputs", False):
                    _unlink_if_regular(Path(jb["input"]))
                print(f"{CLIP_READY_PREFIX} {jb['job_id']} {out_p.name}", flush=True)
                print(
                    f"[vae-fast] decode {idx + 1}/{len(jobs)} ({jb['job_id']}) done in {sum(per_chunk):.2f}s "
                    f"(steady={steady_mean:.2f}s/chk reused_carries={not need_compact})",
                    flush=True,
                )
            else:
                if stopped or _stop_requested(args.stop_file):
                    return STOP_EXIT_CODE
                raise SeedVR2VAEFastError(
                    f"decode-batch truncated for {jb['job_id']}: frames={frames_written}/{jb['frames']} "
                    f"bytes={got_bytes}/{exp_bytes} latent={t_pos}/{t_lat}"
                )
    finally:
        ttnn_mod.close_mesh_device(mesh)
    return 0


def _load_vae_state_dict(ckpt_path: str | Path, *, fallback_ckpt: str | Path | None = None) -> dict[str, Any]:
    """Load VAE weights from NVMe .safetensors (zero pickle) with manifest invalidation + .pth fallback on error."""
    raw_p = Path(os.path.abspath(str(ckpt_path)))
    _reject_symlink(raw_p, "vae_ckpt")
    if raw_p.suffix.lower() == ".safetensors":
        try:
            o_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
            fd = os.open(str(raw_p), o_flags)
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_size <= 0:
                    raise ValueError(f"invalid safetensors VAE cache file: {raw_p}")
            finally:
                os.close(fd)
            from safetensors.torch import load_file

            sd = load_file(str(raw_p), device="cpu")
            if not isinstance(sd, dict) or not sd:
                raise ValueError("empty safetensors VAE state_dict")
            return sd
        except Exception as exc:
            tools_dir = str(Path(__file__).resolve().parent)
            if tools_dir not in sys.path:
                sys.path.insert(0, tools_dir)
            try:
                import h3_weight_cache as wc

                wc.invalidate_manifest(raw_p.parent)
            except Exception:
                pass
            if fallback_ckpt:
                print(
                    f"[vae-fast] WARN: safetensors load failed ({exc}); invalidated manifest and falling back to {fallback_ckpt}",
                    flush=True,
                )
                return _load_vae_state_dict(fallback_ckpt, fallback_ckpt=None)
            raise SeedVR2VAEFastError(f"safetensors VAE load failed on {raw_p}: {exc}") from exc
    ckpt_p = raw_p.resolve()
    if not ckpt_p.is_file():
        raise SeedVR2VAEFastError(f"missing vae ckpt: {ckpt_p}")
    import torch

    sd = torch.load(str(ckpt_p), map_location="cpu", weights_only=True)
    return sd.get("state_dict", sd) if isinstance(sd, dict) else sd


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    env_flag = os.environ.get(FAST_VAE_ENV_VAR, "1").strip().lower() not in ("0", "false", "no", "off")
    use_fast = env_flag
    if NO_FUSED_FLAG in args:
        use_fast = False
        args = [a for a in args if a != NO_FUSED_FLAG]

    import ttnn
    import models.tt_vae_decoder as vae_mod

    res = patch_tt_vae_decoder(vae_mod, ttnn, enabled=use_fast)
    print(f"[vae-fast] patched: {res}", flush=True)

    if args and args[0] in ("encode-batch", "decode-batch"):
        ap = argparse.ArgumentParser(description="Persistent multi-clip SeedVR2 fast VAE worker.")
        ap.add_argument("phase", choices=("encode-batch", "decode-batch"))
        ap.add_argument("--batch-manifest", required=True)
        ap.add_argument("--ckpt", required=True)
        ap.add_argument("--fallback-ckpt", default=None, help="ColdStore .pth fallback if NVMe .safetensors is corrupt")
        ap.add_argument("--math-fidelity", default="HiFi2")
        ap.add_argument("--chunk", type=int, default=4)
        ap.add_argument("--first-extra", type=int, default=1)
        ap.add_argument("--l1-small-size", type=int, default=DEFAULT_L1_SMALL)
        ap.add_argument("--scaling-factor", type=float, default=DEFAULT_SCALING_FACTOR)
        ap.add_argument("--use-sample", type=int, default=1)
        ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
        ap.add_argument("--stop-file", default=None)
        ap.add_argument("--done-dir", default=None)
        ap.add_argument("--gc-inputs", action="store_true", help="unlink stage input file right after atomic done marker")
        ap.add_argument("--max-out-bytes", type=int, default=0, help="decode backpressure cap on unpulled out_*.rgb24 bytes (0=unlimited)")
        pa = ap.parse_args(args)
        try:
            return _run_encode_batch(pa, vae_mod, ttnn) if pa.phase == "encode-batch" else _run_decode_batch(pa, vae_mod, ttnn)
        except SeedVR2VAEFastError as exc:
            print(f"h3_seedvr2_vae_fast: FAIL: {exc}", file=sys.stderr)
            return BAD_ARG_EXIT_CODE

    import e2e_clip

    sys.argv = [sys.argv[0], *args]
    return int(e2e_clip.main() or 0)


if __name__ == "__main__":
    sys.exit(main())
