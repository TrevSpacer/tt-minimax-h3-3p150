# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""DP=2 Blackhole P150 (ttnn 0.81.1) Video VAE Encoder for MiniMax H3 (I2V anchors + Blender ref2va videos).

Wraps Tenstorrent's tt_dit MiniMaxH3Encoder3d with:
  - Automatic key translation from ComfyUI's minimax_h3_video_vae_fp16.safetensors
    (encoder.down.i.block.j / nin_shortcut / downsample.conv -> diffusers down_blocks/resnets/conv_shortcut)
  - Exact quant_conv -> conv_out folding (prepare_encoder_state, zero extra op)
  - Both 1-frame (I2V anchor, temporal_taps=1) and 17-frame (Blender ref2va clip, temporal_taps=3)
    encoders permanently resident on Cards 0,1 (~500 MiB/card total out of 18 GiB free DRAM!)
  - DP=2 wave execution: encodes 2 spatial 256x256 tiles simultaneously across Cards 0 & 1 with ZERO CCL.
"""

from __future__ import annotations

import collections
import os
import re
import sys
import time
from typing import Any

import safetensors.torch as st
import torch
import ttnn

TT_DIT_SRC = "./tt_metal_src"
if TT_DIT_SRC not in sys.path:
    sys.path.insert(0, TT_DIT_SRC)

from concurrent.futures import ThreadPoolExecutor

from models.tt_dit.models.vae.minimax_h3.encoder_minimax_h3 import MiniMaxH3Encoder3d  # noqa: E402
from models.tt_dit.models.vae.minimax_h3.vae_minimax_h3 import prepare_encoder_state  # noqa: E402
from models.tt_dit.utils.conv3d import register_conv3d_configs  # noqa: E402

IN_DEV_CACHE_MAX = 4
# Tile-aligned M-block configs for b3_res0 & b5_res0 1x1x1 shortcuts (missing from upstream conv_minimax_h3.py!)
H3_SHORTCUT_K1_BLOCKINGS = {
    (256, 512, (1, 1, 1)): (64, 128, 1, 8, 4),
    (512, 1024, (1, 1, 1)): (64, 128, 1, 8, 4),
}
register_conv3d_configs(H3_SHORTCUT_K1_BLOCKINGS)

# Blackhole P150 Wave 5 stride-1 3x3x3 resnet M-block overrides for 17f video encoder (keeps strided downsamplers L1-safe!)
CONV3D_KERNEL3 = (3, 3, 3)
CONV3D_STRIDE1 = (1, 1, 1)
H3_ENC17_RESNET_BLOCKINGS: dict[tuple[int, int], tuple[int, int, int]] = {
    (128, 128): (6, 8, 8),
    (256, 256): (3, 8, 8),
    (512, 512): (5, 4, 8),
    (1024, 1024): (5, 8, 8),
}

TILE_HW = 256
IMAGE_FRAMES = 1
IMAGE_BATCH_FRAMES = 8
VIDEO_CLIP_FRAMES = 17
TILE_BCTHW_NDIM = 5
IMAGE_TAPS = 1
VIDEO_TAPS = 3
IN_CHANNELS = 3
MOMENT_CHANNELS = 48
BLOCK_OUT_CHANNELS = (128, 256, 256, 512, 512, 1024)
LAYERS_PER_BLOCK = 2
SPATIAL_DOWNSAMPLE = (2, 2, 2, 2, 1, 1)
TEMPORAL_DOWNSAMPLE = (1, 2, 2, 1, 1, 1)
BCTHW_TO_BTHWC = (0, 2, 3, 4, 1)
BTHWC_TO_BCTHW = (0, 4, 1, 2, 3)
CTHW_TO_THWC = (1, 2, 3, 0)

_RE_BLOCK = re.compile(r"^encoder\.down\.(\d+)\.block\.(\d+)\.(.+)$")
_RE_DOWN = re.compile(r"^encoder\.down\.(\d+)\.downsample\.(.+)$")


def _translate_comfy_encoder_state(raw_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Translate ComfyUI minimax_h3_video_vae_fp16.safetensors keys into tt_dit/diffusers layout."""
    out: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if k.startswith("quant_conv."):
            out[k] = v.float()
            continue
        if not k.startswith("encoder."):
            continue
        m_blk = _RE_BLOCK.match(k)
        if m_blk:
            lvl, idx, rest = m_blk.groups()
            rest = rest.replace("nin_shortcut.", "conv_shortcut.")
            out[f"encoder.down_blocks.{lvl}.resnets.{idx}.{rest}"] = v.float()
            continue
        m_dn = _RE_DOWN.match(k)
        if m_dn:
            lvl, rest = m_dn.groups()
            out[f"encoder.down_blocks.{lvl}.downsamplers.0.{rest}"] = v.float()
            continue
        out[k] = v.float()
    return prepare_encoder_state(out)


def _iter_tt_submodules(root: Any) -> list[Any]:
    """Walk tt_dit Module/ModuleList/dict graph without touching upstream models/tt_dit code."""
    seen: set[int] = set()
    out: list[Any] = []

    def _visit(obj: Any) -> None:
        if torch.is_tensor(obj) or isinstance(obj, getattr(ttnn, "Tensor", ())):
            return
        oid = id(obj)
        if oid in seen:
            return
        seen.add(oid)
        out.append(obj)
        if isinstance(obj, dict):
            for val in obj.values():
                _visit(val)
            return
        if isinstance(obj, (list, tuple)):
            for item in obj:
                _visit(item)
            return
        if hasattr(obj, "__iter__") and not isinstance(obj, (str, bytes)):
            try:
                for item in obj:
                    _visit(item)
            except TypeError:
                pass
        if hasattr(obj, "__dict__"):
            for val in vars(obj).values():
                if hasattr(val, "__dict__") or isinstance(val, (list, tuple, dict)):
                    _visit(val)

    _visit(root)
    return out


def _optimize_encoder_convs(enc: MiniMaxH3Encoder3d, mesh: ttnn.MeshDevice, *, num_frames: int) -> int:
    """Enable Blackhole packer_l1_acc=True on all encoder convs and stride-1 3x3x3 resnet T-blockings on 17f clips."""
    if os.environ.get("H7_ENC_WAVE5_OPT", "1").strip().lower() in ("0", "false", "no", "off"):
        return 0
    ck_l1 = ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    updated = 0
    apply_resnet_17f = int(num_frames) == VIDEO_CLIP_FRAMES
    for mod in _iter_tt_submodules(enc):
        if not (hasattr(mod, "conv_config") and hasattr(mod, "compute_kernel_config")):
            continue
        mod.compute_kernel_config = ck_l1
        updated += 1
        if not apply_resnet_17f:
            continue
        if tuple(getattr(mod, "kernel_size", ())) != CONV3D_KERNEL3 or tuple(getattr(mod, "stride", ())) != CONV3D_STRIDE1:
            continue
        key = (int(getattr(mod, "in_channels", 0)), int(getattr(mod, "out_channels", 0)))
        blk = H3_ENC17_RESNET_BLOCKINGS.get(key)
        if blk is None:
            continue
        cur = mod.conv_config
        mod.conv_config = ttnn.Conv3dConfig(
            weights_dtype=cur.weights_dtype,
            output_layout=cur.output_layout,
            T_out_block=blk[0],
            H_out_block=blk[1],
            W_out_block=blk[2],
            C_out_block=cur.C_out_block,
            C_in_block=cur.C_in_block,
            compute_with_storage_grid_size=cur.compute_with_storage_grid_size,
        )
    return updated


class H3FastVAEEncoder:
    """Resident DP=2 Blackhole P150 Video VAE Encoder (1f keyframe + 17f Blender ref2va clips)."""

    def __init__(
        self,
        ckpt: str,
        *,
        mesh: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.bfloat16,
        load_video_encoder: bool = True,
        verbose: bool = True,
    ) -> None:
        self.ckpt = ckpt
        self.mesh = mesh
        self.dtype = dtype
        self.ndev = mesh.get_num_devices()
        self.verbose = verbose
        self._d2h_pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=self.ndev, thread_name_prefix="h7-enc-d2h")
            if self.ndev >= 2
            else None
        )
        self._prep_pool: ThreadPoolExecutor | None = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="h7-enc-prep"
        )
        # Bounded 2-slot pre-faulted host ping-pong buffers per (T_enc, H, W, out_c) shape -> 0 page-faults across waves
        self._prep_bufs: dict[tuple[int, int, int, int], list[torch.Tensor]] = {}
        self._d2h_host_bufs: dict[tuple[int, int, int, int], ttnn.Tensor] = {}
        self._in_dev_cache: collections.OrderedDict[tuple[int, int, int, int], ttnn.Tensor] = collections.OrderedDict()
        self.enc_1f = None
        self.enc_17f = None

        t0 = time.perf_counter()
        try:
            raw_sd = st.load_file(ckpt)
            enc_state = _translate_comfy_encoder_state(raw_sd)
            del raw_sd

            # Suppress harmless models.tt_dit.utils.conv3d fallback config chatter during encoder init (keeps errors loud).
            _loguru_logger = None
            if os.environ.get("H7_QUIET_CONV3D_FALLBACK", "1").strip() != "0":
                try:
                    from loguru import logger as _loguru_logger
                    _loguru_logger.disable("models.tt_dit.utils.conv3d")
                except Exception:
                    _loguru_logger = None
            try:
                # temporal_taps=1 has zero cross-frame coupling, so packing 4 tiles along T runs 8 tiles/DP=2 wave (2.5x faster)!
                self.enc_1f = self._build(num_frames=IMAGE_BATCH_FRAMES, temporal_taps=IMAGE_TAPS)
                self.enc_1f.load_torch_state_dict(dict(enc_state))

                self.enc_17f = None
                if load_video_encoder:
                    self.enc_17f = self._build(num_frames=VIDEO_CLIP_FRAMES, temporal_taps=VIDEO_TAPS)
                    self.enc_17f.load_torch_state_dict(dict(enc_state))
            finally:
                if _loguru_logger is not None:
                    try:
                        _loguru_logger.enable("models.tt_dit.utils.conv3d")
                    except Exception:
                        pass
        except BaseException:
            self.close()
            raise

        self.load_s = time.perf_counter() - t0
        if verbose:
            modes = "1f+17f" if self.enc_17f is not None else "1f"
            print(f"[h7-enc-fast] resident DP={self.ndev} Video VAE Encoder ({modes}) in {self.load_s:.2f}s", flush=True)

    def _build(self, *, num_frames: int, temporal_taps: int) -> MiniMaxH3Encoder3d:
        enc = MiniMaxH3Encoder3d(
            num_frames=num_frames,
            height=TILE_HW,
            width=TILE_HW,
            in_channels=IN_CHANNELS,
            out_channels=MOMENT_CHANNELS,
            block_out_channels=BLOCK_OUT_CHANNELS,
            layers_per_block=LAYERS_PER_BLOCK,
            spatial_downsample_factors=SPATIAL_DOWNSAMPLE,
            temporal_downsample_factors=TEMPORAL_DOWNSAMPLE,
            temporal_taps=temporal_taps,
            mesh_device=self.mesh,
            dtype=self.dtype,
            parallel_config=None,
            ccl_manager=None,
            pixel_norm=None,
        )
        _optimize_encoder_convs(enc, self.mesh, num_frames=num_frames)
        return enc

    def _pick_encoder(self, num_frames: int, height: int, width: int) -> MiniMaxH3Encoder3d:
        if height != TILE_HW or width != TILE_HW:
            raise ValueError(f"H3FastVAEEncoder expects {TILE_HW}x{TILE_HW} tiles, got {height}x{width}")
        if num_frames == IMAGE_FRAMES:
            return self.enc_1f
        if num_frames == VIDEO_CLIP_FRAMES and self.enc_17f is not None:
            return self.enc_17f
        raise ValueError(f"H3FastVAEEncoder supports T in ({IMAGE_FRAMES}, {VIDEO_CLIP_FRAMES}), got T={num_frames}")

    def _get_prep_buf(self, shape: tuple[int, int, int, int, int], slot: int) -> torch.Tensor:
        _, t_dim, h_dim, w_dim, c_dim = shape
        key = (int(t_dim), int(h_dim), int(w_dim), int(c_dim))
        bufs = getattr(self, "_prep_bufs", None)
        if bufs is None:
            bufs = {}
            self._prep_bufs = bufs
        pair = bufs.get(key)
        if pair is None:
            with torch.inference_mode(False):
                pair = [
                    torch.zeros(shape, dtype=torch.bfloat16),
                    torch.zeros(shape, dtype=torch.bfloat16),
                ]
            bufs[key] = pair
        return pair[slot & 1]

    def _prep_wave_host(
        self, tiles_bcthw: list[torch.Tensor], in_c: int, frames_per_card: int, slot: int = 0
    ) -> tuple[torch.Tensor, int]:
        """Prepare channel-padded [ndev, T_enc, H, W, in_c] BF16 wave in a pre-faulted host buffer (0 page-faults, 0 temp allocs!)."""
        n_real = len(tiles_bcthw)
        _, c_in, t_len, h_len, w_len = tiles_bcthw[0].shape
        out_c = max(c_in, in_c)
        if t_len == IMAGE_FRAMES and frames_per_card > 1:
            batch = self._get_prep_buf((self.ndev, frames_per_card, h_len, w_len, out_c), slot)
            wave_sz = self.ndev * frames_per_card
            for k in range(n_real):
                d_idx = k // frames_per_card
                f_idx = k % frames_per_card
                batch[d_idx, f_idx, :, :, :c_in].copy_(tiles_bcthw[k][0, :, 0].permute(1, 2, 0))
            for k in range(n_real, wave_sz):
                d_idx = k // frames_per_card
                f_idx = k % frames_per_card
                batch[d_idx, f_idx].zero_()
            return batch, n_real
        padded = list(tiles_bcthw)
        while len(padded) < self.ndev:
            padded.append(padded[-1])
        batch = self._get_prep_buf((self.ndev, t_len, h_len, w_len, out_c), slot)
        for d_idx in range(self.ndev):
            batch[d_idx, :, :, :, :c_in].copy_(padded[d_idx][0].permute(*CTHW_TO_THWC))
        return batch, n_real

    def _run_wave_host_ready(
        self,
        enc: MiniMaxH3Encoder3d,
        batch: torch.Tensor,
        n_real: int,
        frames_per_card: int,
        *,
        in_dev: ttnn.Tensor | None = None,
        in_dev_preloaded: bool = False,
        mapper: Any = None,
    ) -> list[torch.Tensor]:
        shard_mapper = mapper if mapper is not None else ttnn.ShardTensorToMesh(self.mesh, dim=0)
        own_x_dev = in_dev is None
        if in_dev is not None and in_dev_preloaded:
            x_dev = in_dev
        elif in_dev is not None and hasattr(ttnn, "copy_host_to_device_tensor"):
            x_host = ttnn.from_torch(
                batch,
                dtype=self.dtype,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=shard_mapper,
            )
            ttnn.copy_host_to_device_tensor(x_host, in_dev)
            x_dev = in_dev
        else:
            x_dev = ttnn.from_torch(
                batch,
                dtype=self.dtype,
                device=self.mesh,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=shard_mapper,
            )
            own_x_dev = True
        out_dev = None
        try:
            out_dev = enc(x_dev)
        finally:
            if own_x_dev:
                try:
                    if not hasattr(x_dev, "is_allocated") or x_dev.is_allocated():
                        ttnn.deallocate(x_dev)
                except Exception:
                    pass

        try:
            d2h_bufs = getattr(self, "_d2h_host_bufs", None)
            _ndev, b_t, b_h, b_w, _b_c = batch.shape
            d2h_key = (int(b_t), int(b_h), int(b_w), int(frames_per_card))
            use_fast_d2h = (
                d2h_bufs is not None
                and hasattr(ttnn, "copy_device_to_host_tensor")
            )
            if use_fast_d2h:
                host_buf = d2h_bufs.get(d2h_key)
                if host_buf is None:
                    host_buf = out_dev.cpu()
                    d2h_bufs[d2h_key] = host_buf
                else:
                    ttnn.copy_device_to_host_tensor(out_dev, host_buf, blocking=True)
                devs = ttnn.get_device_tensors(host_buf)
            else:
                devs = ttnn.get_device_tensors(out_dev)
            results = []
            pool = getattr(self, "_d2h_pool", None)
            if frames_per_card > 1:
                n_devs_used = min(self.ndev, (n_real + frames_per_card - 1) // frames_per_card)

                def _fetch_1f(d_idx: int) -> torch.Tensor:
                    return ttnn.to_torch(devs[d_idx])[..., :MOMENT_CHANNELS].permute(*BTHWC_TO_BCTHW).float()

                if pool is not None and n_devs_used > 1:
                    host_devs = list(pool.map(_fetch_1f, range(n_devs_used)))
                else:
                    host_devs = [_fetch_1f(d_idx) for d_idx in range(n_devs_used)]
                for k in range(n_real):
                    d_idx = k // frames_per_card
                    f_idx = k % frames_per_card
                    results.append(host_devs[d_idx][:, :, f_idx : f_idx + 1].contiguous())
            else:
                def _fetch_17f(d_idx: int) -> torch.Tensor:
                    t_bthwc = ttnn.to_torch(devs[d_idx])
                    return t_bthwc[..., :MOMENT_CHANNELS].permute(*BTHWC_TO_BCTHW).float().contiguous()

                if pool is not None and n_real > 1:
                    results = list(pool.map(_fetch_17f, range(n_real)))
                else:
                    results = [_fetch_17f(d_idx) for d_idx in range(n_real)]
            return results
        finally:
            if out_dev is not None:
                try:
                    if not hasattr(out_dev, "is_allocated") or out_dev.is_allocated():
                        ttnn.deallocate(out_dev)
                except Exception:
                    pass

    def encode_tiles_batch(self, tiles_bcthw: list[torch.Tensor] | torch.Tensor) -> list[torch.Tensor]:
        """Encode normalized [1, 3, T, 256, 256] tiles (or packed [N, 3, T, 256, 256]) across Cards 0..N-1."""
        if torch.is_tensor(tiles_bcthw):
            if tiles_bcthw.ndim != TILE_BCTHW_NDIM:
                raise ValueError(
                    f"H3FastVAEEncoder expected {TILE_BCTHW_NDIM}D packed tensor [N, {IN_CHANNELS}, T, {TILE_HW}, {TILE_HW}], "
                    f"got shape {tuple(tiles_bcthw.shape)}"
                )
            if tiles_bcthw.shape[0] == 0:
                return []
            tiles_list = [tiles_bcthw[i : i + 1] for i in range(int(tiles_bcthw.shape[0]))]
        else:
            if not tiles_bcthw:
                return []
            tiles_list = tiles_bcthw
        if tiles_list[0].ndim != TILE_BCTHW_NDIM:
            raise ValueError(
                f"H3FastVAEEncoder tile[0] shape {tuple(tiles_list[0].shape)} must be {TILE_BCTHW_NDIM}D "
                f"(1, {IN_CHANNELS}, T, {TILE_HW}, {TILE_HW})"
            )
        _, _, t_len, h_len, w_len = tiles_list[0].shape
        for ti, tile in enumerate(tiles_list):
            if (
                tile.ndim != TILE_BCTHW_NDIM
                or int(tile.shape[0]) != 1
                or int(tile.shape[1]) != IN_CHANNELS
                or tuple(tile.shape[2:]) != (t_len, h_len, w_len)
            ):
                raise ValueError(
                    f"H3FastVAEEncoder tile[{ti}] shape {tuple(tile.shape)} mismatches expected (1, {IN_CHANNELS}, {t_len}, {h_len}, {w_len})"
                )
        enc = self._pick_encoder(t_len, h_len, w_len)
        in_c = enc.conv_in.in_channels
        frames_per_card = IMAGE_BATCH_FRAMES if t_len == IMAGE_FRAMES else 1
        wave_sz = self.ndev * frames_per_card
        waves = [tiles_list[i : i + wave_sz] for i in range(0, len(tiles_list), wave_sz)]
        mapper = ttnn.ShardTensorToMesh(self.mesh, dim=0)

        def _get_or_alloc_in_dev(batch: torch.Tensor) -> tuple[ttnn.Tensor | None, bool]:
            if not hasattr(ttnn, "copy_host_to_device_tensor"):
                return None, False
            cache = getattr(self, "_in_dev_cache", None)
            if cache is None or not isinstance(cache, collections.OrderedDict):
                cache = collections.OrderedDict()
                self._in_dev_cache = cache
            _ndev, b_t, b_h, b_w, b_c = batch.shape
            key = (int(b_t), int(b_h), int(b_w), int(b_c))
            buf = cache.get(key)
            if buf is not None and (not hasattr(buf, "is_allocated") or buf.is_allocated()):
                cache.move_to_end(key)
                return buf, False
            buf = ttnn.from_torch(
                batch,
                dtype=self.dtype,
                device=self.mesh,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=mapper,
            )
            cache[key] = buf
            cache.move_to_end(key)
            while len(cache) > IN_DEV_CACHE_MAX:
                _old_k, old_buf = cache.popitem(last=False)
                try:
                    ttnn.deallocate(old_buf)
                except Exception:
                    pass
            return buf, True

        if len(waves) == 1:
            batch, n_real = self._prep_wave_host(waves[0], in_c, frames_per_card, slot=0)
            in_dev, preloaded = _get_or_alloc_in_dev(batch)
            return self._run_wave_host_ready(
                enc, batch, n_real, frames_per_card, in_dev=in_dev, in_dev_preloaded=preloaded, mapper=mapper
            )
        outputs: list[torch.Tensor] = []
        fut = None
        pool = getattr(self, "_prep_pool", None)
        if pool is None:
            pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h7-enc-prep")
            self._prep_pool = pool
        try:
            fut = pool.submit(self._prep_wave_host, waves[0], in_c, frames_per_card, 0)
            for w_idx in range(len(waves)):
                batch, n_real = fut.result()
                fut = None
                if w_idx + 1 < len(waves):
                    fut = pool.submit(self._prep_wave_host, waves[w_idx + 1], in_c, frames_per_card, (w_idx + 1) & 1)
                in_dev, preloaded = _get_or_alloc_in_dev(batch)
                outputs.extend(
                    self._run_wave_host_ready(
                        enc, batch, n_real, frames_per_card, in_dev=in_dev, in_dev_preloaded=preloaded, mapper=mapper
                    )
                )
        finally:
            if fut is not None:
                try:
                    fut.result()
                except Exception:
                    pass
        return outputs

    def release_caches(self) -> None:
        """Deallocate persistent device input staging buffers (safe to call on cross-engine switches)."""
        in_dev_cache = getattr(self, "_in_dev_cache", None)
        if in_dev_cache is not None:
            for buf in list(in_dev_cache.values()):
                try:
                    if not hasattr(buf, "is_allocated") or buf.is_allocated():
                        ttnn.deallocate(buf)
                except Exception:
                    pass
            in_dev_cache.clear()

    def close(self) -> None:
        # Modules hold device tensors that release cleanly when mesh closes
        self.enc_1f = None
        self.enc_17f = None
        if getattr(self, "_prep_pool", None) is not None:
            self._prep_pool.shutdown(wait=True)
            self._prep_pool = None
        if getattr(self, "_d2h_pool", None) is not None:
            self._d2h_pool.shutdown(wait=True)
            self._d2h_pool = None
        self.release_caches()
        if getattr(self, "_d2h_host_bufs", None) is not None:
            self._d2h_host_bufs.clear()
        if getattr(self, "_prep_bufs", None) is not None:
            self._prep_bufs.clear()
