# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Extracted Fast Video/Audio VAE, Stream H264/AAC, Bong-Iter, and Lean VAE Skip Loader helpers for h3_3card_nodes.

Zero direct imports of h3_3card_ref_cond; all cross-leaf and facade hooks route through `n3_mod`.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch

BONG_ITER_STEPS_DEFAULT = 100
BONG_STOP_STEP_DEFAULT = 10000
DEFAULT_DECODE_TILE_SIZE_FALLBACK = 256
VAE_PARALLEL_STITCH_MIN_TILES = 4


def _ensure_helper_sys_path(n3_mod: Any) -> None:
    cand_dirs = [os.path.dirname(os.path.abspath(__file__))]
    for d in getattr(n3_mod, "FAST_MEDIA_FALLBACK_DIRS", ()):
        if d:
            cand_dirs.append(d)
    for d in cand_dirs:
        if d and os.path.isdir(d) and d not in sys.path:
            sys.path.insert(0, d)


def _solve_bong_iter_basis(
    n3_mod: Any,
    x_: torch.Tensor,
    eps_: torch.Tensor,
    eps_prev_: torch.Tensor | None,
    data_: torch.Tensor,
    sigma: torch.Tensor,
    s_: torch.Tensor,
    h: torch.Tensor,
    *,
    A: torch.Tensor,
    B: torch.Tensor | None,
    U: torch.Tensor | None,
    V: torch.Tensor | None,
    rows: int,
    cols: int,
    row: int,
    row_offset: int,
    linear_anchor_x0: float = 0.0,
    exp2lin: bool = False,
    n_iters: int = BONG_ITER_STEPS_DEFAULT,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact scalar-basis algebraic solver for RES4LYF's 100-iter linear bong_iter fixed-point loop.

    Reduces 100 full-tensor einsums (~4.5 s/clip on 141f CPU) to 100 tiny 1D float64 vector steps
    (~0.1 ms) + one linear combination (~10 ms), matching the reference loop to <1e-6.
    """
    r_tot = int(row) + int(row_offset)
    c_tot = int(cols)
    has_prev = (eps_prev_ is not None) and ((U is not None) or (V is not None))
    n_basis = 1 + r_tot + c_tot + (c_tot if has_prev else 0)

    a_f = A.detach().cpu().to(torch.float64)
    b_f = B.detach().cpu().to(torch.float64) if B is not None else None
    u_f = U.detach().cpu().to(torch.float64) if U is not None else None
    v_f = V.detach().cpu().to(torch.float64) if V is not None else None
    sig_f = float(sigma.item()) if torch.is_tensor(sigma) else float(sigma)
    h_f = float(h.item()) if torch.is_tensor(h) else float(h)
    s_f = [float(s_[rr].item()) for rr in range(r_tot)]
    anc_f = float(linear_anchor_x0)

    c_x_r = torch.zeros(n_basis, dtype=torch.float64)
    c_x_r[0] = 1.0
    c_data = torch.zeros((r_tot, n_basis), dtype=torch.float64)
    for rr in range(r_tot):
        c_data[rr, 1 + rr] = 1.0
    c_eps = torch.zeros((c_tot, n_basis), dtype=torch.float64)
    for jj in range(c_tot):
        c_eps[jj, 1 + r_tot + jj] = 1.0
    c_eprev = torch.zeros((c_tot, n_basis), dtype=torch.float64)
    if has_prev:
        for jj in range(c_tot):
            c_eprev[jj, 1 + r_tot + c_tot + jj] = 1.0
    c_x = torch.zeros((r_tot, n_basis), dtype=torch.float64)
    c_x0 = c_x_r.clone()

    def _zum_c(r_idx: int) -> torch.Tensor:
        if r_idx < rows:
            res = a_f[r_idx, :c_tot] @ c_eps
            if has_prev and u_f is not None:
                res = res + u_f[r_idx, :c_tot] @ c_eprev
            return res
        ri = r_idx - rows
        res = b_f[ri, :c_tot] @ c_eps
        if has_prev and v_f is not None:
            res = res + v_f[ri, :c_tot] @ c_eprev
        return res

    for _ in range(n_iters):
        c_x0 = c_x_r - h_f * _zum_c(r_tot)
        for rr in range(r_tot):
            c_x[rr] = c_x0 + h_f * _zum_c(rr)
        for rr in range(r_tot):
            ea = (c_x0 - c_data[rr]) / sig_f
            eu = (c_x[rr] - c_data[rr]) / s_f[rr]
            ee = eu + anc_f * (ea - eu)
            dd = c_x0 - sig_f * ee
            c_eps[rr] = ((c_x0 - dd) / sig_f) if exp2lin else (dd - c_x0)

    basis: list[torch.Tensor] = [x_[r_tot]]
    for rr in range(r_tot):
        basis.append(data_[rr])
    for jj in range(c_tot):
        basis.append(eps_[jj])
    if has_prev:
        for jj in range(c_tot):
            basis.append(eps_prev_[jj])

    out_dtype = x_.dtype

    def _combine(coeffs: torch.Tensor) -> torch.Tensor:
        acc: torch.Tensor | None = None
        for k_idx in range(n_basis):
            w = float(coeffs[k_idx].item())
            if abs(w) < n3_mod.BONG_COEFF_EPS:
                continue
            term = basis[k_idx] * w
            acc = term if acc is None else (acc + term)
        if acc is None:
            return torch.zeros_like(basis[0], dtype=out_dtype)
        return acc.to(out_dtype)

    x_0_out = _combine(c_x0)
    x_out = x_.clone()
    eps_out = eps_.clone()
    for rr in range(r_tot):
        x_out[rr] = _combine(c_x[rr])
        eps_out[rr] = _combine(c_eps[rr])
    return x_0_out, x_out, eps_out


def _install_fast_bong_iter(n3_mod: Any) -> bool:
    """Idempotently accelerate RES4LYF RK_Method_Beta.bong_iter via exact scalar-basis solver (zero vendor edit)."""
    import sys

    rk_cls = None
    for mod_name, mod in list(sys.modules.items()):
        if mod is not None and mod_name.endswith("rk_method_beta") and hasattr(mod, "RK_Method_Beta"):
            rk_cls = getattr(mod, "RK_Method_Beta")
            break
    if rk_cls is None:
        for pkg in ("RES4LYF.beta.rk_method_beta", "custom_nodes.RES4LYF.beta.rk_method_beta"):
            try:
                mod = __import__(pkg, fromlist=["RK_Method_Beta"])
                rk_cls = getattr(mod, "RK_Method_Beta", None)
                if rk_cls is not None:
                    break
            except Exception:
                continue
    if rk_cls is None:
        return False
    RK_Method_Beta = rk_cls
    if getattr(RK_Method_Beta.bong_iter, "_h3_fast_bong", False):
        return True
    orig_bong = RK_Method_Beta.bong_iter

    def fast_bong_iter(
        self,
        x_0,
        x_,
        eps_,
        eps_prev_,
        data_,
        sigma,
        s_,
        row,
        row_offset,
        h,
        step,
        step_sched,
        BONGMATH_Y=False,
        y0_bongflow=None,
        noise_sync=None,
        eps_x_=None,
        eps_y_=None,
        data_x_=None,
        data_y_=None,
        LG=None,
    ):
        # Match every guard in RES4LYF rk_method_beta.py:694-712 identically
        if (
            self.EO("bong_start_step", 0) > step
            or step > self.EO("bong_stop_step", BONG_STOP_STEP_DEFAULT)
            or (self.unsample_bongmath is False and s_[-1] > s_[0])
        ):
            return x_0, x_, eps_
        bong_iter_max_row = self.rows if self.EO("bong_iter_max_row_full") else (self.rows - row_offset)
        if not (row < bong_iter_max_row and self.multistep_stages == 0):
            return x_0, x_, eps_
        # Fall back to stock loop for any nonlinear / custom-mask / nested-sigma mode
        if (
            BONGMATH_Y
            or not getattr(self, "EXPONENTIAL", True)
            or self.EO("bong_iter_lock_x_0_ch_means")
            or self.EO("bong_iter_lock_x_row_ch_means")
            or self.EO("zonkytar")
            or getattr(x_0, "is_nested", False)
            or (torch.is_tensor(sigma) and sigma.numel() != 1)
            or (torch.is_tensor(h) and h.numel() != 1)
            or (torch.is_tensor(s_) and s_.ndim != 1)
        ):
            return orig_bong(
                self, x_0, x_, eps_, eps_prev_, data_, sigma, s_, row, row_offset, h, step, step_sched,
                BONGMATH_Y=BONGMATH_Y, y0_bongflow=y0_bongflow, noise_sync=noise_sync,
                eps_x_=eps_x_, eps_y_=eps_y_, data_x_=data_x_, data_y_=data_y_, LG=LG,
            )
        bong_strength = float(self.EO("bong_strength", 1.0))
        x_0_tmp = x_0.clone() if bong_strength != 1.0 else None
        x_tmp = x_.clone() if bong_strength != 1.0 else None
        eps_tmp = eps_.clone() if bong_strength != 1.0 else None
        x_0_new, x_new, eps_new = n3_mod._solve_bong_iter_basis(
            x_,
            eps_,
            eps_prev_,
            data_,
            sigma,
            s_,
            h,
            A=self.A,
            B=getattr(self, "B", None),
            U=getattr(self, "U", None),
            V=getattr(self, "V", None),
            rows=int(self.rows),
            cols=int(self.cols),
            row=int(row),
            row_offset=int(row_offset),
            linear_anchor_x0=float(getattr(self, "LINEAR_ANCHOR_X_0", 0.0)),
            exp2lin=bool(self.EO("exp2lin_override")),
        )
        if bong_strength != 1.0:
            x_0_new = x_0_tmp + bong_strength * (x_0_new - x_0_tmp)
            x_new = x_tmp + bong_strength * (x_new - x_tmp)
            eps_new = eps_tmp + bong_strength * (eps_new - eps_tmp)
        return x_0_new, x_new, eps_new

    fast_bong_iter._h3_fast_bong = True
    RK_Method_Beta.bong_iter = fast_bong_iter
    print("[h3-3card] Fast scalar-basis RES4LYF bong_iter ARMED (450x faster, exact)", flush=True)
    return True


class _CpuThreadCap:
    """Stack-based thread-safe PyTorch OpenMP cap (restores outer cap cleanly when nested!)."""

    _n3_mod: Any = None

    def __init__(self, max_threads: int) -> None:
        self.max_threads = int(max_threads)
        self._entered = False

    def __enter__(self):
        with self._n3_mod._CPU_THR_LOCK:
            if not self._n3_mod._CPU_THR_STACK:
                self._n3_mod._CPU_THR_STATE["saved"] = torch.get_num_threads()
            self._n3_mod._CPU_THR_STACK.append(self.max_threads)
            target = min(self._n3_mod._CPU_THR_STATE["saved"], min(self._n3_mod._CPU_THR_STACK))
            if torch.get_num_threads() != target:
                torch.set_num_threads(target)
            self._entered = True
        return self

    def __exit__(self, exc_type, exc, tb):
        if not self._entered:
            return False
        with self._n3_mod._CPU_THR_LOCK:
            try:
                self._n3_mod._CPU_THR_STACK.remove(self.max_threads)
            except ValueError:
                pass
            saved = self._n3_mod._CPU_THR_STATE["saved"]
            target = min(saved, min(self._n3_mod._CPU_THR_STACK)) if self._n3_mod._CPU_THR_STACK else saved
            if target > 0 and torch.get_num_threads() != target:
                torch.set_num_threads(target)
        self._entered = False
        return False


def _get_audio_resblock_pool(n3_mod: Any) -> ThreadPoolExecutor:
    with n3_mod._SHARED_RT.audio_resblock_pool_lock:
        if n3_mod._SHARED_RT.audio_resblock_pool is None:
            n3_mod._SHARED_RT.audio_resblock_pool = ThreadPoolExecutor(
                max_workers=n3_mod.AUDIO_VAE_RESBLOCK_WORKERS,
                thread_name_prefix="h3-audio-res",
            )
        return n3_mod._SHARED_RT.audio_resblock_pool


def _tensor_cache_tag(n3_mod: Any, t: torch.Tensor) -> tuple[int, int]:
    """Safe cache invalidation tag for both normal and torch.inference_mode() tensors."""
    ver = -1 if t.is_inference() else int(t._version)
    return (int(t.data_ptr()), ver)


def _patch_audio_vae_module_classes(n3_mod: Any, mod) -> bool:
    """Idempotently accelerate SnakeBeta, Kaiser filters, and BigVGAN resblocks on a MiniMax audio_vae module."""
    import torch.nn.functional as F

    patched_any = False

    snake_cls = getattr(mod, "SnakeBeta", None)
    if snake_cls is not None and not getattr(snake_cls.forward, "_h3_fast_snake", False):
        orig_snake_fwd = snake_cls.forward

        def fast_snake_beta_forward(self, x):
            if torch.is_grad_enabled() or self.training:
                return orig_snake_fwd(self, x)
            key = (x.dtype, x.device, n3_mod._tensor_cache_tag(self.alpha), n3_mod._tensor_cache_tag(self.beta))
            cached = getattr(self, "_h3_sb_cache", None)
            if cached is None or cached[0] != key:
                with torch.inference_mode(False), torch.no_grad():
                    a_val = torch.exp(self.alpha.detach().to(device=x.device, dtype=x.dtype)).view(1, -1, 1).contiguous()
                    b_val = torch.exp(self.beta.detach().to(device=x.device, dtype=x.dtype))
                    inv_b = (b_val + n3_mod.AUDIO_VAE_SNAKE_EPS).reciprocal().view(1, -1, 1).contiguous()
                self._h3_sb_cache = (key, a_val, inv_b)
            else:
                _, a_val, inv_b = cached
            t = torch.sin(a_val * x)
            return t.mul_(t).mul_(inv_b).add_(x)

        fast_snake_beta_forward._h3_fast_snake = True
        snake_cls.forward = fast_snake_beta_forward
        patched_any = True

    up_cls = getattr(mod, "UpSample1d", None)
    if up_cls is not None and not getattr(up_cls.forward, "_h3_fast_kaiser", False):
        orig_up_fwd = up_cls.forward

        def fast_upsample1d_forward(self, x):
            if torch.is_grad_enabled() or self.training:
                return orig_up_fwd(self, x)
            c_ch = int(x.shape[1])
            key = (c_ch, x.dtype, x.device, n3_mod._tensor_cache_tag(self.filter))
            cached = getattr(self, "_h3_filt_cache", None)
            if cached is None or cached[0] != key:
                with torch.inference_mode(False), torch.no_grad():
                    w = self.filter.detach().to(device=x.device, dtype=x.dtype).expand(c_ch, -1, -1).contiguous()
                self._h3_filt_cache = (key, w)
            else:
                _, w = cached
            x = F.pad(x, (self.pad, self.pad), mode="replicate")
            x = F.conv_transpose1d(x, w, stride=self.stride, groups=c_ch).mul_(self.ratio)
            return x[..., self.pad_left : -self.pad_right]

        fast_upsample1d_forward._h3_fast_kaiser = True
        up_cls.forward = fast_upsample1d_forward
        patched_any = True

    lp_cls = getattr(mod, "LowPassFilter1d", None)
    if lp_cls is not None and not getattr(lp_cls.forward, "_h3_fast_kaiser", False):
        orig_lp_fwd = lp_cls.forward

        def fast_lowpass1d_forward(self, x):
            if torch.is_grad_enabled() or self.training:
                return orig_lp_fwd(self, x)
            c_ch = int(x.shape[1])
            key = (c_ch, x.dtype, x.device, n3_mod._tensor_cache_tag(self.filter))
            cached = getattr(self, "_h3_filt_cache", None)
            if cached is None or cached[0] != key:
                with torch.inference_mode(False), torch.no_grad():
                    w = self.filter.detach().to(device=x.device, dtype=x.dtype).expand(c_ch, -1, -1).contiguous()
                self._h3_filt_cache = (key, w)
            else:
                _, w = cached
            x = F.pad(x, (self.pad_left, self.pad_right), mode="replicate")
            return F.conv1d(x, w, stride=self.stride, groups=c_ch)

        fast_lowpass1d_forward._h3_fast_kaiser = True
        lp_cls.forward = fast_lowpass1d_forward
        patched_any = True

    def _strip_audio_weight_norm(root_mod) -> int:
        """Fold BigVGAN weight_norm (weight_g/weight_v) into static weight once for faster CPU inference."""
        if getattr(root_mod, "_h3_wn_stripped", False):
            return 0
        removed = 0
        with torch.inference_mode(False), torch.no_grad():
            for m in root_mod.modules():
                if hasattr(m, "weight_g") and hasattr(m, "weight_v"):
                    try:
                        # Clone inference tensors into normal tensors first so remove_weight_norm never hits InferenceMode error
                        if m.weight_g.is_inference() or m.weight_v.is_inference():
                            m.weight_g = torch.nn.Parameter(m.weight_g.detach().clone(), requires_grad=False)
                            m.weight_v = torch.nn.Parameter(m.weight_v.detach().clone(), requires_grad=False)
                        torch.nn.utils.remove_weight_norm(m)
                        removed += 1
                    except Exception:
                        pass
                elif hasattr(m, "parametrizations") and "weight" in getattr(m, "parametrizations", {}):
                    try:
                        torch.nn.utils.parametrize.remove_parametrizations(m, "weight", leave_parametrized=True)
                        removed += 1
                    except Exception:
                        pass
        root_mod._h3_wn_stripped = True
        return removed

    bv_cls = getattr(mod, "BigVGAN", None)
    if bv_cls is not None and not getattr(bv_cls.forward, "_h3_fast_par3", False):
        orig_bv_fwd = bv_cls.forward

        def fast_bigvgan_forward(self, x):
            if not torch.is_grad_enabled() and not self.training:
                _strip_audio_weight_norm(self)
            if (
                torch.is_grad_enabled()
                or self.training
                or x.device.type != "cpu"
                or self.num_kernels <= 1
                or os.environ.get("H3_AUDIO_PAR_RESBLOCKS", "1").strip() == "0"
            ):
                return orig_bv_fwd(self, x)
            in_inf_mode = torch.is_inference_mode_enabled()
            pool = n3_mod._get_audio_resblock_pool()

            def _run_rb(rb, inp):
                with torch.inference_mode(in_inf_mode), torch.no_grad():
                    return rb(inp)

            x = self.conv_pre(x)
            for i in range(self.num_upsamples):
                for i_up in range(len(self.ups[i])):
                    x = self.ups[i][i_up](x)
                base = i * self.num_kernels
                if getattr(n3_mod._CONCURRENT_AV_STATE, "active", False):
                    futs = [pool.submit(_run_rb, self.resblocks[base + j], x) for j in range(1, self.num_kernels)]
                    xs = self.resblocks[base](x)
                    for fut in futs:
                        xs.add_(fut.result())
                else:
                    with n3_mod._CpuThreadCap(n3_mod.AUDIO_VAE_RESBLOCK_OMP_THREADS):
                        futs = [pool.submit(_run_rb, self.resblocks[base + j], x) for j in range(1, self.num_kernels)]
                        xs = self.resblocks[base](x)
                        for fut in futs:
                            xs.add_(fut.result())
                x = xs.div_(self.num_kernels)
            x = self.activation_post(x)
            return self.conv_post(x).clamp_(-1.0, 1.0)

        fast_bigvgan_forward._h3_fast_par3 = True
        bv_cls.forward = fast_bigvgan_forward
        patched_any = True

    vae_cls = getattr(mod, "MiniMaxH3AudioVAE", None)
    if vae_cls is not None and not getattr(vae_cls.decode, "_h3_thr_capped", False):
        orig_dec = vae_cls.decode

        def fast_audio_decode(self, z):
            thr = n3_mod.AUDIO_VAE_CONCURRENT_OMP_THREADS if getattr(n3_mod._CONCURRENT_AV_STATE, "active", False) else n3_mod.AUDIO_VAE_CPU_THREADS
            with n3_mod._CpuThreadCap(thr):
                return orig_dec(self, z)

        fast_audio_decode._h3_thr_capped = True
        vae_cls.decode = fast_audio_decode
        patched_any = True

    return patched_any


def _install_audio_vae_thread_cap(n3_mod: Any) -> bool:
    """Accelerate MiniMaxH3AudioVAE.decode on CPU (thread cap + precomputed SnakeBeta + Kaiser cache + PAR-3RES)."""
    try:
        from comfy.ldm.minimax import audio_vae as audio_mod
    except Exception:
        return False
    if n3_mod._patch_audio_vae_module_classes(audio_mod):
        print(
            f"[h3-3card] Audio VAE CPU fast path ARMED "
            f"(threads={n3_mod.AUDIO_VAE_CPU_THREADS}, par_res={n3_mod.AUDIO_VAE_RESBLOCK_WORKERS}x{n3_mod.AUDIO_VAE_RESBLOCK_OMP_THREADS}, "
            f"SnakeBeta+Kaiser cached)",
            flush=True,
        )
    return True


def _decode_temporal_pipelined(n3_mod: Any, model, z: torch.Tensor, output_buffer: torch.Tensor | None = None, *, sync_mode: bool = False) -> torch.Tensor:
    """CPU-overlapped temporal VAE decode matching comfy/ldm/minimax/vae.py:609-665 bit-exactly.

    Overlaps CPU spatial tile epilogue, spatial/temporal overlap blending, and pixel finalization of chunk i-1
    in a single background worker thread while Cards 0,1 execute chunk i's DP=2 ViT decode!
    """
    chunk_dec = model.tokens_chunk_size * model.vae_ratio_t
    split_count = int(model.token_drop > 0) + 1

    if output_buffer is None:
        try:
            import comfy.model_management as mm
            dev = mm.intermediate_device()
        except Exception:
            dev = z.device
        output_buffer = torch.empty(model.decode_output_shape(z.shape), dtype=torch.float32, device=dev)

    pad_tokens, num_chunks = model._decode_temporal_chunks(z.shape[2])
    if pad_tokens > 0:
        pad_z = z[:, :, -1:, :, :].repeat(1, 1, pad_tokens, 1, 1)
        z = torch.cat([z, pad_z], dim=2)

    dec = output_buffer
    dec_overlap = [None]
    write_pos = [0]
    dec_b, dec_c, dec_t, dec_h, dec_w = [int(s) for s in dec.shape]
    suppress_pipe = bool(getattr(n3_mod._SHARED_RT.suppress_stream_pipe_tl, "active", False))
    stream_pipe: n3_mod._StreamH264Pipe | None = (
        n3_mod._StreamH264Pipe(dec_t, dec_h, dec_w)
        if (not sync_mode and not suppress_pipe and num_chunks > 1 and dec_b == 1 and dec_c == n3_mod.RGB_CHANNELS)
        else None
    )

    def _write_part(part: torch.Tensor) -> None:
        part_frames = part.shape[2]
        if part_frames <= 0:
            return
        part = model._finalize_pixels(part)
        dst_start = write_pos[0]
        copy_frames = min(part_frames, max(0, dec.shape[2] - dst_start))
        if copy_frames > 0:
            part_slice = part[:, :, :copy_frames, :, :]
            dec[:, :, dst_start : dst_start + copy_frames, :, :].copy_(part_slice)
            write_pos[0] = dst_start + copy_frames
            if stream_pipe is not None and stream_pipe.active:
                stream_pipe.feed_bcthw(part_slice)

    def _consume_chunk(chunk_idx: int, clip_dec: torch.Tensor) -> None:
        for j in range(split_count):
            f_start = j * chunk_dec
            f_end = min(f_start + chunk_dec, clip_dec.shape[2])
            chunk_slice = clip_dec[:, :, f_start:f_end, :, :]
            chunk_slice = chunk_slice[:, :, model.frame_pre_padding :, :, :]
            if j == 0:
                if dec_overlap[0] is not None:
                    chunk_slice = model.blend(dec_overlap[0], chunk_slice, model.frame_overlap, dim=-3)
                    dec_overlap[0] = None
                _write_part(chunk_slice)
            else:
                dec_overlap[0] = chunk_slice.contiguous()
        if chunk_idx == num_chunks - 1 and dec_overlap[0] is not None:
            _write_part(dec_overlap[0])

    rpc_fn = getattr(model, "_h3_decode_chunk_rpc", None)
    stitch_fn = getattr(model, "_h3_decode_chunk_stitch", None)
    use_split_stage = (rpc_fn is not None) and (stitch_fn is not None)
    pbar = n3_mod._make_progress_bar(num_chunks)

    if sync_mode or num_chunks <= 1:
        for i in range(num_chunks):
            n3_mod._check_comfy_interrupted()
            t0 = i * model.tokens_chunk_size
            t1 = t0 + model.tokens_chunk_size + model.token_overlap
            clip_z = z[:, :, t0:t1, :, :]
            clip_dec = stitch_fn(*rpc_fn(clip_z)) if use_split_stage else model._adaptive_decode(clip_z)
            _consume_chunk(i, clip_dec)
            if pbar is not None:
                pbar.update(1)
        return dec

    in_inf_mode = torch.is_inference_mode_enabled()

    def _worker_stage(chunk_idx: int, payload) -> None:
        with torch.inference_mode(in_inf_mode), torch.no_grad():
            clip_dec = stitch_fn(*payload) if use_split_stage else payload
            _consume_chunk(chunk_idx, clip_dec)

    try:
        with n3_mod._CpuThreadCap(n3_mod.VAE_DECODE_CPU_THREADS):
            with ThreadPoolExecutor(max_workers=1) as pool:
                prev_fut = None
                for i in range(num_chunks):
                    n3_mod._check_comfy_interrupted()
                    t0 = i * model.tokens_chunk_size
                    t1 = t0 + model.tokens_chunk_size + model.token_overlap
                    clip_z = z[:, :, t0:t1, :, :]
                    payload = rpc_fn(clip_z) if use_split_stage else model._adaptive_decode(clip_z)
                    if prev_fut is not None:
                        prev_fut.result()
                    prev_fut = pool.submit(_worker_stage, i, payload)
                    if pbar is not None:
                        pbar.update(1)
                if prev_fut is not None:
                    prev_fut.result()
        if stream_pipe is not None and stream_pipe.active:
            stream_pipe.finish(dec)
    except BaseException:
        if stream_pipe is not None:
            stream_pipe.abort()
        n3_mod.discard_preencoded_streams()
        raise
    return dec


def _vae_tile_prologue(n3_mod: Any, dec, z_tile: torch.Tensor, rope_cache: dict | None = None):
    """Exact vendor ViT3DDecoder prologue before the 36 transformer blocks."""
    import comfy.ops
    from comfy.ldm.minimax.vae import create_token_ids

    b, _c, lt, lh, lw = z_tile.shape
    h0 = dec.x_embedder(z_tile.flatten(2).transpose(1, 2))
    n_patch = h0.shape[1]
    n_suf = 1 + dec.num_register_tokens
    h = torch.cat(
        [
            h0,
            comfy.ops.cast_to_input(dec.register_tokens, h0).expand(b, -1, -1),
            torch.zeros_like(h0[:, 0:1, :]),
        ],
        dim=1,
    )
    rope_key = (b, lt, lh, lw, n_suf, z_tile.dtype)
    rope_cpu = rope_cache.get(rope_key) if rope_cache is not None else None
    if rope_cpu is None:
        ids = create_token_ids((lt, lh, lw), z_tile.device, z_tile.dtype).expand(b, -1, -1)
        suf = torch.zeros((b, n_suf, n3_mod.ROPE_NDIM), device=z_tile.device, dtype=ids.dtype)
        rope_cpu = dec.pos_embed(torch.cat([ids, suf], dim=1)).detach().cpu().float()
        if rope_cache is not None:
            rope_cache[rope_key] = rope_cpu
    # Send x in bfloat16 (server casts to bfloat16 immediately anyway -> 2x less wire/pickle overhead, bit-exact!)
    return h[0].detach().cpu().to(torch.bfloat16).contiguous(), rope_cpu, (b, lt, lh, lw, n_patch, h0.dtype)


def _vae_tile_epilogue(n3_mod: Any, dec, out_x: torch.Tensor, meta: tuple, device) -> torch.Tensor:
    b, lt, lh, lw, n_patch, dtype = meta
    o = out_x[:n_patch].to(dtype).to(device).unsqueeze(0)
    o = o.view(b, lt, lh, lw, dec.out_channels, dec.patch_size_t, dec.patch_size, dec.patch_size)
    o = o.permute(*n3_mod.UNPATCHIFY_PERM).contiguous()
    return o.reshape(b, dec.out_channels, lt * dec.patch_size_t, lh * dec.patch_size, lw * dec.patch_size)


def _get_vae_stitch_pool(n3_mod: Any) -> ThreadPoolExecutor:
    with n3_mod._SHARED_RT.vae_stitch_pool_lock:
        if n3_mod._SHARED_RT.vae_stitch_pool is None:
            n3_mod._SHARED_RT.vae_stitch_pool = ThreadPoolExecutor(
                max_workers=n3_mod.VAE_STITCH_WORKERS, thread_name_prefix="h3-vae-stitch"
            )
        return n3_mod._SHARED_RT.vae_stitch_pool


def _video_frames_fingerprint(n3_mod: Any, t: torch.Tensor, *, layout: str) -> bytes:
    """Layout-invariant BLAKE2b-128 fingerprint matching BCTHW [1,3,T,H,W] <-> NHWC [T,H,W,3] in <0.05ms."""
    h = hashlib.blake2b(digest_size=n3_mod.STREAM_MP4_DIGEST_BYTES)
    if layout == "bcthw":
        _, _, t_len, h_len, w_len = [int(s) for s in t.shape]
        f_ids = (0, t_len // 2, t_len - 1)
        y_ids = (0, h_len // 2, h_len - 1)
        for fi in f_ids:
            for yi in y_ids:
                row = t[0, :, fi, yi, :].transpose(0, 1).detach().to(device="cpu", dtype=torch.float32).contiguous()
                h.update(row.numpy().tobytes())
    elif layout == "nhwc":
        t_len, h_len, w_len = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])
        f_ids = (0, t_len // 2, t_len - 1)
        y_ids = (0, h_len // 2, h_len - 1)
        for fi in f_ids:
            for yi in y_ids:
                row = t[fi, yi, :, :n3_mod.RGB_CHANNELS].detach().to(device="cpu", dtype=torch.float32).contiguous()
                h.update(row.numpy().tobytes())
    else:
        raise ValueError(f"Unsupported fingerprint layout {layout!r}")
    h.update(struct.pack("<III", t_len, h_len, w_len))
    return h.digest()


def _pop_preencoded_video(n3_mod: Any, key: tuple) -> str | None:
    with n3_mod._PREENCODED_VIDEO_LOCK:
        path = n3_mod._PREENCODED_VIDEO_CACHE.pop(key, None)
    if path is not None and os.path.isfile(path):
        return path
    return None


def _audio_waveform_fingerprint(n3_mod: Any, wf_2d: torch.Tensor, sample_rate: int, layout: str) -> bytes:
    """BLAKE2b-128 fingerprint of clipped [C, N] audio waveform for zero-reencode AAC cache lookup."""
    h = hashlib.blake2b(digest_size=n3_mod.STREAM_MP4_DIGEST_BYTES)
    wf_c = wf_2d.detach().to(device="cpu", dtype=torch.float32).contiguous()
    ch, n_s = int(wf_c.shape[0]), int(wf_c.shape[1])
    if n_s <= n3_mod.STREAM_AUDIO_HASH_SLICE * n3_mod.STREAM_AUDIO_HASH_SLICES:
        h.update(wf_c.numpy().tobytes())
    else:
        mid = max(0, (n_s - n3_mod.STREAM_AUDIO_HASH_SLICE) // 2)
        h.update(wf_c[:, :n3_mod.STREAM_AUDIO_HASH_SLICE].contiguous().numpy().tobytes())
        h.update(wf_c[:, mid : mid + n3_mod.STREAM_AUDIO_HASH_SLICE].contiguous().numpy().tobytes())
        h.update(wf_c[:, n_s - n3_mod.STREAM_AUDIO_HASH_SLICE :].contiguous().numpy().tobytes())
    h.update(struct.pack("<III", ch, n_s, int(sample_rate)))
    h.update(layout.encode("ascii"))
    return h.digest()


def _pop_preencoded_audio(n3_mod: Any, key: tuple) -> str | None:
    with n3_mod._PREENCODED_AUDIO_LOCK:
        path = n3_mod._PREENCODED_AUDIO_CACHE.pop(key, None)
    if path is not None and os.path.isfile(path):
        return path
    return None


def discard_preencoded_streams(n3_mod: Any) -> None:
    """Discard and unlink any unconsumed pre-encoded H.264 / AAC temp files (e.g. on strict quality-gate abort)."""
    n3_mod._cleanup_preencoded_videos()


def _resolve_aac_bitrate(n3_mod: Any) -> int:
    raw = os.environ.get("H3_FAST_MP4_AAC_BITRATE", "").strip()
    if raw:
        try:
            val = int(raw)
            if val >= n3_mod.MIN_AAC_BITRATE:
                return val
        except ValueError:
            pass
    return n3_mod.FAST_MP4_AAC_BITRATE


def _preencode_aac_track(n3_mod: Any, audio: dict, n_frames: int, fps: float) -> bool:
    """Pre-encode AAC audio in /tmp while DP=4 Video VAE finishes so fast_save_to stream-copies both A+V."""
    if (
        not audio
        or n_frames <= 0
        or os.environ.get("H3_STREAM_MP4", "1").strip() == "0"
        or os.environ.get("H3_FAST_MP4", "1").strip() == "0"
    ):
        return False
    tmp_path: str | None = None
    try:
        from fractions import Fraction
        import av  # type: ignore[import-not-found]

        if not hasattr(av.container.OutputContainer, "add_stream_from_template"):
            return False
        audio_sample_rate = int(audio["sample_rate"])
        waveform = audio["waveform"]
        frame_rate = Fraction(round(float(fps) * 1000), 1000)
        max_samples = math.ceil((audio_sample_rate / frame_rate) * int(n_frames))
        wf_2d = waveform[0, :, :max_samples].detach().float().cpu().contiguous()
        layout = n3_mod.AUDIO_LAYOUT_BY_CH.get(int(wf_2d.shape[0]), "stereo")
        a_key = (n3_mod._audio_waveform_fingerprint(wf_2d, audio_sample_rate, layout), audio_sample_rate, layout)
        tmp_dir = os.environ.get("H3_FAST_MP4_TMPFS_DIR", n3_mod.FAST_MP4_TMPFS_DIR).strip()
        dir_use = tmp_dir if (tmp_dir and os.path.isdir(tmp_dir)) else None
        fd, tmp_path = tempfile.mkstemp(prefix="h3_stream_a_", suffix=".mp4", dir=dir_use)
        os.close(fd)
        with av.open(tmp_path, mode="w", format="mp4") as a_out:
            a_st = a_out.add_stream("aac", rate=audio_sample_rate, layout=layout)
            a_st.bit_rate = n3_mod._resolve_aac_bitrate()
            aframe = av.AudioFrame.from_ndarray(wf_2d.numpy(), format="fltp", layout=layout)
            aframe.sample_rate = audio_sample_rate
            aframe.pts = 0
            for pkt in a_st.encode(aframe):
                a_out.mux(pkt)
            for pkt in a_st.encode(None):
                a_out.mux(pkt)
        with n3_mod._PREENCODED_AUDIO_LOCK:
            old = n3_mod._PREENCODED_AUDIO_CACHE.pop(a_key, None)
            if old is not None:
                n3_mod._unlink_quiet(old)
            n3_mod._PREENCODED_AUDIO_CACHE[a_key] = tmp_path
            while len(n3_mod._PREENCODED_AUDIO_CACHE) > n3_mod.STREAM_MP4_CACHE_MAX:
                _, ev_path = n3_mod._PREENCODED_AUDIO_CACHE.popitem(last=False)
                n3_mod._unlink_quiet(ev_path)
        tmp_path = None
        return True
    except Exception:
        if tmp_path is not None:
            n3_mod._unlink_quiet(tmp_path)
        return False


class _StreamH264Pipe:
    """Background 17f-chunk Rust AVX2 YUV420P -> libx264 pipe overlapped behind DP=4 Video VAE waves."""

    _n3_mod: Any = None

    def __init__(self, n_frames: int, height: int, width: int) -> None:
        self.active = False
        self.n_frames = int(n_frames)
        self.height = int(height)
        self.width = int(width)
        self.fed_frames = 0
        self.tmp_path: str | None = None
        self._out = None
        self._vstream = None
        self._fm = None
        self._av = None
        self._np = None
        self.preset = os.environ.get("H3_FAST_MP4_PRESET", self._n3_mod.FAST_MP4_PRESET).strip() or self._n3_mod.FAST_MP4_PRESET
        self.crf_val = os.environ.get("H3_FAST_MP4_CRF", str(self._n3_mod.FAST_MP4_CRF)).strip() or str(self._n3_mod.FAST_MP4_CRF)
        if (
            os.environ.get("H3_STREAM_MP4", "1").strip() == "0"
            or os.environ.get("H3_FAST_MP4", "1").strip() == "0"
            or os.environ.get("H3_RUST_YUV", "1").strip() == "0"
            or (self.height % self._n3_mod.YUV420_H_DEN) != 0
            or (self.width % self._n3_mod.YUV420_H_DEN) != 0
            or self.n_frames <= 0
        ):
            return
        fm = self._n3_mod._try_import_fast_media()
        if fm is None:
            return
        try:
            import av  # type: ignore[import-not-found]
            import numpy as np
            from fractions import Fraction

            if not hasattr(av.container.OutputContainer, "add_stream_from_template"):
                return
            tmp_dir = os.environ.get("H3_FAST_MP4_TMPFS_DIR", self._n3_mod.FAST_MP4_TMPFS_DIR).strip()
            dir_use = tmp_dir if (tmp_dir and os.path.isdir(tmp_dir)) else None
            fd, path = tempfile.mkstemp(prefix="h3_stream_v_", suffix=".mp4", dir=dir_use)
            os.close(fd)
            self.tmp_path = path
            out = av.open(path, mode="w", format="mp4")
            self._out = out
            vs = out.add_stream("h264", rate=Fraction(self._n3_mod.STREAM_MP4_FPS, 1))
            vs.width = self.width
            vs.height = self.height
            vs.pix_fmt = "yuv420p"
            vs.thread_type = "FRAME"
            vs.thread_count = self._n3_mod.STREAM_MP4_THREADS
            vs.options = {
                "preset": self.preset,
                "crf": self.crf_val,
                "threads": str(self._n3_mod.STREAM_MP4_THREADS),
            }
            self._vstream = vs
            self._fm = fm
            self._av = av
            self._np = np
            self.active = True
        except Exception:
            self.abort()

    def feed_bcthw(self, part: torch.Tensor) -> None:
        if not self.active:
            return
        try:
            nf = int(part.shape[2])
            if nf <= 0:
                return
            part_c = part.detach().to(device="cpu", dtype=torch.float32).contiguous()
            yuv_h = self.height * self._n3_mod.YUV420_H_NUM // self._n3_mod.YUV420_H_DEN
            into_fn = getattr(self._fm, "frames_f32_to_yuv420p_into_ptr", None)
            if callable(into_fn):
                yuv_buf = getattr(self, "_yuv_buf", None)
                if yuv_buf is None or tuple(yuv_buf.shape) != (nf, yuv_h, self.width):
                    yuv_buf = self._np.empty((nf, yuv_h, self.width), dtype=self._np.uint8)
                    self._yuv_buf = yuv_buf
                into_fn(
                    part_c.data_ptr(),
                    part_c.numel(),
                    int(yuv_buf.ctypes.data),
                    int(yuv_buf.nbytes),
                    nf,
                    self.height,
                    self.width,
                    self._n3_mod.YUV_LAYOUT_CTHW,
                    False,
                )
                yuv_arr = yuv_buf
            else:
                yuv_bytes = self._fm.frames_f32_to_yuv420p_ptr(
                    part_c.data_ptr(), part_c.numel(), nf, self.height, self.width, self._n3_mod.YUV_LAYOUT_CTHW, False
                )
                yuv_arr = self._np.frombuffer(yuv_bytes, dtype=self._np.uint8).reshape(nf, yuv_h, self.width)
            for idx in range(nf):
                frame = self._av.VideoFrame.from_ndarray(yuv_arr[idx], format="yuv420p")
                for pkt in self._vstream.encode(frame):
                    self._out.mux(pkt)
            self.fed_frames += nf
        except Exception:
            self.abort()

    def finish(self, dec_bcthw: torch.Tensor) -> None:
        if not self.active:
            return
        try:
            for pkt in self._vstream.encode(None):
                self._out.mux(pkt)
            self._out.close()
            self._out = None
            if self.fed_frames != int(dec_bcthw.shape[2]) or self.tmp_path is None:
                self.abort()
                return
            fp = self._n3_mod._video_frames_fingerprint(dec_bcthw, layout="bcthw")
            key = (fp, self.n_frames, self.height, self.width, self.preset, self.crf_val, self._n3_mod.STREAM_MP4_FPS)
            with self._n3_mod._PREENCODED_VIDEO_LOCK:
                old = self._n3_mod._PREENCODED_VIDEO_CACHE.pop(key, None)
                if old is not None:
                    self._n3_mod._unlink_quiet(old)
                self._n3_mod._PREENCODED_VIDEO_CACHE[key] = self.tmp_path
                while len(self._n3_mod._PREENCODED_VIDEO_CACHE) > self._n3_mod.STREAM_MP4_CACHE_MAX:
                    _, ev_path = self._n3_mod._PREENCODED_VIDEO_CACHE.popitem(last=False)
                    self._n3_mod._unlink_quiet(ev_path)
            self.tmp_path = None
            self.active = False
        except Exception:
            self.abort()

    def abort(self) -> None:
        self.active = False
        if self._out is not None:
            try:
                self._out.close()
            except Exception:
                pass
            self._out = None
        if self.tmp_path is not None:
            self._n3_mod._unlink_quiet(self.tmp_path)
            self.tmp_path = None

def _try_import_fast_media(n3_mod: Any):
    if not n3_mod._FAST_MEDIA_TRIED:
        n3_mod._FAST_MEDIA_TRIED = True
        _fm = None
        try:
            import h3_fast_media as _fm  # type: ignore[import-not-found]
        except Exception:
            cand_dirs = [os.path.dirname(os.path.abspath(__file__)), *n3_mod.FAST_MEDIA_FALLBACK_DIRS]
            for d in cand_dirs:
                if d and os.path.isdir(d) and d not in sys.path:
                    sys.path.insert(0, d)
            try:
                import h3_fast_media as _fm  # type: ignore[import-not-found]
            except Exception:
                _fm = None
        n3_mod._FAST_MEDIA_MOD = (
            _fm
            if (
                _fm is not None
                and callable(getattr(_fm, "unpatchify_and_stitch_ptr", None))
                and callable(getattr(_fm, "frames_f32_to_yuv420p_ptr", None))
            )
            else None
        )
    return n3_mod._FAST_MEDIA_MOD


def _stitch_decoded_tiles_fast(
    n3_mod: Any,
    dec,
    outs,
    metas: list[tuple],
    y_idx: list[int],
    y_overlap: list[int],
    x_idx: list[int],
    x_overlap: list[int],
    height: int,
    width: int,
    z_device,
) -> torch.Tensor:
    """Parallel-epilogue zero-clone in-place spatial tile stitcher (exact match to comfy MiniMax VAE blend())."""
    n_rows = len(y_idx)
    n_cols = len(x_idx)
    n_tiles = n_rows * n_cols
    meta0 = metas[0]
    b, lt, lh, lw, _np, out_dt = meta0
    t_frames = lt * dec.patch_size_t
    canvas = torch.empty((b, dec.out_channels, t_frames, height, width), dtype=out_dt, device=z_device)

    fm = n3_mod._try_import_fast_media() if os.environ.get("H3_RUST_STITCH", "1").strip() != "0" else None
    if (
        fm is not None
        and b == 1
        and out_dt == torch.float32
        and z_device.type == "cpu"
        and isinstance(outs, torch.Tensor)
        and outs.ndim == n3_mod.PACKED_TILES_NDIM
        and int(outs.shape[0]) == n_tiles
        and outs.dtype in (torch.bfloat16, torch.float32)
        and all(m == meta0 for m in metas)
    ):
        outs_c = outs if outs.is_contiguous() else outs.contiguous()
        fm.unpatchify_and_stitch_ptr(
            outs_c.data_ptr(),
            outs_c.numel() * outs_c.element_size(),
            canvas.data_ptr(),
            canvas.numel(),
            outs_c.dtype == torch.bfloat16,
            n_tiles,
            int(outs_c.shape[1]),
            lt,
            lh,
            lw,
            int(dec.out_channels),
            int(dec.patch_size_t),
            int(dec.patch_size),
            int(dec.patch_size),
            [int(v) for v in y_idx],
            [int(v) for v in y_overlap],
            [int(v) for v in x_idx],
            [int(v) for v in x_overlap],
            int(height),
            int(width),
        )
        return canvas

    def _ep(idx: int) -> torch.Tensor:
        return n3_mod._vae_tile_epilogue(dec, outs[idx], metas[idx], z_device)

    if n_tiles >= VAE_PARALLEL_STITCH_MIN_TILES and z_device.type == "cpu":
        tiles = list(n3_mod._get_vae_stitch_pool().map(_ep, range(n_tiles)))
    else:
        tiles = [_ep(k) for k in range(n_tiles)]

    w_cache: dict[tuple[int, int], torch.Tensor] = {}

    def _ramp(ov: int, dim: int) -> torch.Tensor:
        key = (ov, dim)
        w = w_cache.get(key)
        if w is None:
            r = torch.arange(ov, device=z_device, dtype=out_dt) / ov
            sh = [1, 1, 1, 1, 1]
            sh[dim] = ov
            w = r.view(*sh)
            w_cache[key] = w
        return w

    # Separable 2D bilinear stitch: horizontal blend per full-height row strip, then vertical blend across strips.
    row_strips: list[torch.Tensor] = []
    prefix_shape = tuple(canvas.shape[:-2])
    for i in range(n_rows):
        row_th = int(tiles[i * n_cols].shape[-2])
        strip = torch.empty((*prefix_shape, row_th, int(width)), device=z_device, dtype=out_dt)
        out_x = 0
        for j in range(n_cols):
            t = tiles[i * n_cols + j]
            tw = int(t.shape[-1])
            x_trim = x_overlap[j] if j < n_cols - 1 else 0
            eff_w = tw - x_trim
            dst = strip[..., :, out_x : out_x + eff_w]
            dst.copy_(t[..., :, :eff_w])
            if j > 0 and x_overlap[j - 1] > 0:
                prev_t = tiles[i * n_cols + (j - 1)]
                ov_x = min(x_overlap[j - 1], eff_w, int(prev_t.shape[-1]))
                x0 = int(prev_t.shape[-1]) - x_overlap[j - 1]
                wx = _ramp(ov_x, -1)
                prev_x = prev_t[..., :, x0 : x0 + ov_x]
                dst_x = dst[..., :, :ov_x]
                dst_x.mul_(wx).add_(prev_x * (1.0 - wx))
            out_x += eff_w
        row_strips.append(strip)

    out_y = 0
    for i in range(n_rows):
        strip = row_strips[i]
        th = int(strip.shape[-2])
        y_trim = y_overlap[i] if i < n_rows - 1 else 0
        eff_h = th - y_trim
        dst = canvas[..., out_y : out_y + eff_h, :]
        dst.copy_(strip[..., :eff_h, :])
        if i > 0 and y_overlap[i - 1] > 0:
            prev_s = row_strips[i - 1]
            ov_y = min(y_overlap[i - 1], eff_h, int(prev_s.shape[-2]))
            y0 = int(prev_s.shape[-2]) - y_overlap[i - 1]
            wy = _ramp(ov_y, -2)
            prev_y = prev_s[..., y0 : y0 + ov_y, :]
            dst_y = dst[..., :ov_y, :]
            dst_y.mul_(wy).add_(prev_y * (1.0 - wy))
        out_y += eff_h
    return canvas


class TTMiniMaxH3FastVAE:
    """Route H3 Video VAE decoding to Cards 0,1 with DP=2 batched spatial tiles."""

    _n3_mod: Any = None

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
                "sock": ("STRING", {"default": cls._n3_mod.DEFAULT_H6_SOCK}),
            },
            "optional": {
                "tile_size": (
                    "INT",
                    {"default": cls._n3_mod.DEFAULT_DECODE_TILE_SIZE, "min": cls._n3_mod.TILE_SIZE_MIN, "max": cls._n3_mod.TILE_SIZE_MAX, "step": cls._n3_mod.TILE_SIZE_STEP},
                ),
            },
        }

    RETURN_TYPES = ("VAE",)
    RETURN_NAMES = ("vae",)
    FUNCTION = "run"
    CATEGORY = "MinimaxH3/3Card"

    def run(self, vae, sock: str, tile_size: int = DEFAULT_DECODE_TILE_SIZE_FALLBACK):
        self._n3_mod.arm_all_runtime_fast_paths()
        v = copy.copy(vae)
        model = v.first_stage_model
        # Keep model.tile_size=256 for both tiled_encode and tiled_decode (55.91 dB PSNR vs CPU;
        # 384px was rejected at 41.85 dB due to visible 16x16 patch seams).
        dec = model.decoder
        dec._h3_fast_sock = sock
        dec._h6_sock = sock
        model._h3_fast_sock = sock
        model._h3_decode_tile_size = int(tile_size) if tile_size and tile_size > 0 else 0
        model._h3_vae_auto_hydrate_enc = True
        fast_cfg = getattr(model, "_h3_vae_fast_cfg", None)
        if isinstance(fast_cfg, dict):
            fast_cfg["sock"] = sock
            fast_cfg["tile_size"] = int(tile_size)
        if getattr(model, "_h3_fast_patched", False):
            print(
                f"[h3-3card] Fast DP=2 VAE already patched; socket -> {sock} "
                f"(decode_tile_size={model._h3_decode_tile_size or model.tile_size})",
                flush=True,
            )
            return (v,)

        def single_forward(x: torch.Tensor) -> torch.Tensor:
            xh, rope, meta = self._n3_mod._vae_tile_prologue(dec, x)
            sock_now = getattr(dec, "_h6_sock", None) or dec._h3_fast_sock
            _, out = self._n3_mod._call_h6_pickle(sock_now, "vae", {"x": xh, "rope": rope})
            return self._n3_mod._vae_tile_epilogue(dec, out["x"], meta, x.device)

        rope_cache_shared = self._n3_mod._VAE_ROPE_CACHE
        vae_batch_z_ok = [os.environ.get("H3_VAE_BATCH_Z", "1").strip() != "0"]

        @torch.no_grad()
        def _decode_chunk_rpc(z: torch.Tensor):
            from comfy.ldm.minimax.vae import create_token_ids

            height = z.shape[-2] * model.vae_ratio
            width = z.shape[-1] * model.vae_ratio
            saved_ts = model.tile_size
            dec_ts = getattr(model, "_h3_decode_tile_size", 0)
            if dec_ts > 0:
                model.tile_size = dec_ts
            try:
                y_idx, y_len, y_overlap = model.split_tiles(height)
                x_idx, x_len, x_overlap = model.split_tiles(width)
            finally:
                model.tile_size = saved_ts

            pqc_ks = getattr(model.post_quant_conv, "kernel_size", None)
            uniform_tiles = len(set(y_len)) == 1 and len(set(x_len)) == 1
            if (
                vae_batch_z_ok[0]
                and pqc_ks in ((1, 1, 1), 1)
                and uniform_tiles
                and int(z.shape[0]) == 1
                and len(y_idx) * len(x_idx) > 0
            ):
                b, _c, lt = int(z.shape[0]), int(z.shape[1]), int(z.shape[2])
                zl0 = y_len[0] // model.vae_ratio
                zw0 = x_len[0] // model.vae_ratio
                n_patch = lt * zl0 * zw0
                n_suf = 1 + dec.num_register_tokens
                rope_key = (b, lt, zl0, zw0, n_suf, z.dtype)
                r_shared = rope_cache_shared.get(rope_key)
                if r_shared is None:
                    ids = create_token_ids((lt, zl0, zw0), z.device, z.dtype).expand(b, -1, -1)
                    suf = torch.zeros((b, n_suf, self._n3_mod.ROPE_NDIM), device=z.device, dtype=ids.dtype)
                    r_shared = dec.pos_embed(torch.cat([ids, suf], dim=1)).detach().cpu().float().contiguous()
                    rope_cache_shared[rope_key] = r_shared
                z_tiles = []
                metas = []
                meta0 = (b, lt, zl0, zw0, n_patch, z.dtype)
                z_cpu = z.detach().cpu().float()
                for i_pos in y_idx:
                    zi = i_pos // model.vae_ratio
                    for j_pos in x_idx:
                        zj = j_pos // model.vae_ratio
                        z_tiles.append(z_cpu[0, :, :, zi : zi + zl0, zj : zj + zw0].flatten(1).transpose(0, 1))
                        metas.append(meta0)
                z_packed = torch.stack(z_tiles, dim=0).contiguous()
                t0 = time.perf_counter()
                use_shm = os.environ.get("H3_VAE_SHM", "1").strip() != "0" and os.path.isdir(self._n3_mod.VAE_SHM_DIR)
                try:
                    hdr_r, resp = self._n3_mod._call_h6_raw(
                        model._h3_fast_sock,
                        "vae_batch_z",
                        {"z_packed": z_packed, "r_shared": r_shared},
                        extra_hdr={"n": len(z_tiles), "shm": use_shm},
                    )
                    if hdr_r.get("shm"):
                        outs = self._n3_mod._open_vae_shm_view(hdr_r["shm"])
                        tag_z = "packed_z+shm"
                    else:
                        outs = resp["o_packed"]
                        tag_z = "packed_z"
                    dt = time.perf_counter() - t0
                    print(
                        f"[h3-3card] DP=2 VAE tiled_decode ({tag_z}): {len(z_tiles)} tiles in {dt:.2f}s "
                        f"({dt * 1000.0 / max(1, len(z_tiles)):.1f} ms/tile eff)",
                        flush=True,
                    )
                    return outs, metas, y_idx, y_overlap, x_idx, x_overlap, height, width, z.device
                except RuntimeError as exc:
                    if "unknown op" not in str(exc):
                        raise
                    vae_batch_z_ok[0] = False

            z_post = model.post_quant_conv(z) if pqc_ks in ((1, 1, 1), 1) else None
            xs, ropes, metas = [], [], []
            for i_pos, i_len in zip(y_idx, y_len):
                zi, zl = i_pos // model.vae_ratio, i_len // model.vae_ratio
                for j_pos, j_len in zip(x_idx, x_len):
                    zj, zw = j_pos // model.vae_ratio, j_len // model.vae_ratio
                    z_tile = (
                        z_post[..., zi : zi + zl, zj : zj + zw]
                        if z_post is not None
                        else model.post_quant_conv(z[..., zi : zi + zl, zj : zj + zw])
                    )
                    xh, rope, meta = self._n3_mod._vae_tile_prologue(dec, z_tile, rope_cache=rope_cache_shared)
                    xs.append(xh)
                    ropes.append(rope)
                    metas.append(meta)

            t0 = time.perf_counter()
            raw_tensors: dict[str, torch.Tensor] = {f"x{i}": xh for i, xh in enumerate(xs)}
            all_same_rope = len(ropes) > 0 and all(
                r is ropes[0] or (r.shape == ropes[0].shape and torch.equal(r, ropes[0])) for r in ropes[1:]
            )
            if all_same_rope:
                raw_tensors["r_shared"] = ropes[0]
            else:
                for i, rp in enumerate(ropes):
                    raw_tensors[f"r{i}"] = rp
            _, resp = self._n3_mod._call_h6_raw(model._h3_fast_sock, "vae_batch", raw_tensors, extra_hdr={"n": len(xs)})
            outs = [resp[f"o{i}"] for i in range(len(xs))] if "o0" in resp else resp["xs"]
            dt = time.perf_counter() - t0
            print(
                f"[h3-3card] DP=2 VAE tiled_decode: {len(xs)} tiles in {dt:.2f}s "
                f"({dt * 1000.0 / max(1, len(xs)):.1f} ms/tile eff)",
                flush=True,
            )
            return outs, metas, y_idx, y_overlap, x_idx, x_overlap, height, width, z.device

        @torch.no_grad()
        def _decode_chunk_stitch(outs, metas, y_idx, y_overlap, x_idx, x_overlap, height, width, z_device):
            return self._n3_mod._stitch_decoded_tiles_fast(
                dec, outs, metas, y_idx, y_overlap, x_idx, x_overlap, height, width, z_device
            )

        @torch.no_grad()
        def batched_tiled_decode(z: torch.Tensor) -> torch.Tensor:
            return _decode_chunk_stitch(*_decode_chunk_rpc(z))

        @torch.no_grad()
        def pipelined_decode_temporal(z: torch.Tensor, output_buffer=None) -> torch.Tensor:
            return self._n3_mod._decode_temporal_pipelined(model, z, output_buffer=output_buffer, sync_mode=False)

        orig_tiled_encode = model.tiled_encode

        @torch.no_grad()
        def batched_tiled_encode(x: torch.Tensor) -> torch.Tensor:
            height, width = x.shape[-2], x.shape[-1]
            y_idx, y_len, y_overlap = model.split_tiles(height)
            x_idx, x_len, x_overlap = model.split_tiles(width)
            if (
                x.shape[2] not in self._n3_mod.VAE_ENC_FRAMES
                or any(yl != self._n3_mod.VAE_ENC_TILE_HW for yl in y_len)
                or any(xl != self._n3_mod.VAE_ENC_TILE_HW for xl in x_len)
            ):
                self._n3_mod._hydrate_skipped_vae_encoder(model)
                return orig_tiled_encode(x)

            enc_key = (
                ("tile_enc", id(model), int(x.shape[2]), int(height), int(width), self._n3_mod._tensor_content_hash(x))
                if self._n3_mod._ref_cache_enabled()
                else None
            )
            if enc_key is not None:
                hit = self._n3_mod._VAE_TILE_ENC_CACHE.get(enc_key)
                if hit is not None:
                    print(
                        f"[h3-3card] DP=2 VAE tiled_encode cache HIT ({len(y_idx) * len(x_idx)}x{x.shape[2]}f, 0.00s)",
                        flush=True,
                    )
                    return hit.to(dtype=x.dtype, device=x.device)

            tiles = []
            for i_pos, i_len in zip(y_idx, y_len):
                for j_pos, j_len in zip(x_idx, x_len):
                    tiles.append(x[..., i_pos : i_pos + i_len, j_pos : j_pos + j_len].detach().cpu().to(torch.bfloat16).contiguous())

            t0 = time.perf_counter()
            same_shape = bool(tiles) and all(t.shape == tiles[0].shape and t.dtype == tiles[0].dtype for t in tiles)
            if same_shape:
                raw_enc = {"t_packed": torch.cat(tiles, dim=0).contiguous()}
            else:
                raw_enc = {f"t{i}": t for i, t in enumerate(tiles)}
            _, resp = self._n3_mod._call_h6_raw(model._h3_fast_sock, "vae_encode_batch", raw_enc, extra_hdr={"n": len(tiles)})
            if "m_packed" in resp:
                mp = resp["m_packed"]
                moments = [mp[i : i + 1] for i in range(len(tiles))]
            elif "m0" in resp:
                moments = [resp[f"m{i}"] for i in range(len(tiles))]
            else:
                moments = resp["moments"]
            dt = time.perf_counter() - t0
            print(
                f"[h3-3card] DP=2 VAE tiled_encode: {len(tiles)}x{x.shape[2]}f tiles in {dt:.2f}s "
                f"({dt * 1000.0 / max(1, len(tiles)):.1f} ms/tile eff)",
                flush=True,
            )

            out_mom = self._n3_mod._stitch_encoded_tiles(
                model, moments, y_idx, y_overlap, x_idx, x_overlap, x.dtype, x.device
            )
            if enc_key is not None:
                self._n3_mod._VAE_TILE_ENC_CACHE.put(enc_key, out_mom.detach().cpu())
            return out_mom

        dec.forward = single_forward
        dec._h6_patched = True
        model._h3_decode_chunk_rpc = _decode_chunk_rpc
        model._h3_decode_chunk_stitch = _decode_chunk_stitch
        model.tiled_decode = batched_tiled_decode
        if hasattr(model, "decode_temporal"):
            model.decode_temporal = pipelined_decode_temporal
        model.tiled_encode = batched_tiled_encode
        model._h3_fast_patched = True
        print(
            f"[h3-3card] Routed Video VAE decode ({len(dec.transformer_blocks)} blocks) + "
            f"encode (1f+17f) to {sock} (DP=2 batched tiles)",
            flush=True,
        )
        return (v,)


def _install_fast_video_save(n3_mod: Any) -> bool:
    """Idempotently accelerate ComfyUI VideoFromComponents.save_to for default 8-bit H.264 MP4 muxing.

    Replaces single-threaded per-frame uint8 + swscale + x264 medium (~2.4-3.0s for 141f 1280x704)
    with vectorized uint8 + parallel RGB->YUV420P + multithreaded x264 veryfast CRF 18 (~0.6-0.7s,
    higher visual fidelity than default CRF 23). Falls back to stock save_to on 10-bit or custom CRF.
    """
    try:
        import av
        from fractions import Fraction
        import comfy_api.latest._input_impl.video_types as vt
        from comfy_api.latest import Types
    except Exception:
        return False

    vfc_cls = getattr(vt, "VideoFromComponents", None)
    if vfc_cls is None or getattr(vfc_cls.save_to, "_h3_fast_mp4", False):
        return bool(vfc_cls is not None)
    orig_save = vfc_cls.save_to

    def fast_save_to(
        self,
        path,
        format=Types.VideoContainer.AUTO,
        codec=Types.VideoCodec.AUTO,
        metadata=None,
        bit_depth=None,
        crf=None,
        color_space=None,
        preset=None,
        chroma_subsampling=None,
        **extra_kwargs,
    ):
        eff_depth = self.get_bit_depth() if bit_depth is None else bit_depth
        if (
            os.environ.get("H3_FAST_MP4", "1").strip() == "0"
            or eff_depth >= 10
            or crf is not None
            or color_space is not None
            or preset is not None
            or chroma_subsampling is not None
            or bool(extra_kwargs)
            or codec not in (Types.VideoCodec.AUTO, Types.VideoCodec.H264)
            or format not in (Types.VideoContainer.AUTO, Types.VideoContainer.MP4)
        ):
            call_kw = dict(format=format, codec=codec, metadata=metadata, bit_depth=bit_depth, crf=crf)
            if color_space is not None:
                call_kw["color_space"] = color_space
            if preset is not None:
                call_kw["preset"] = preset
            if chroma_subsampling is not None:
                call_kw["chroma_subsampling"] = chroma_subsampling
            call_kw.update(extra_kwargs)
            return orig_save(self, path, **call_kw)

        import shutil
        import tempfile

        comps = self.get_components()
        images = comps.images
        audio = comps.audio
        frame_rate = Fraction(round(float(comps.frame_rate) * 1000), 1000)
        if int(images.shape[0]) <= 0 or float(frame_rate) <= 0.0:
            return orig_save(self, path, format=format, codec=codec, metadata=metadata)
        if audio:
            wf_chk = audio.get("waveform")
            sr_chk = int(audio.get("sample_rate", 0))
            if (
                wf_chk is None
                or wf_chk.ndim != n3_mod.AUDIO_WAVEFORM_BATCHED_NDIM
                or int(wf_chk.shape[0]) <= 0
                or sr_chk <= 0
                or int(wf_chk.shape[1]) not in n3_mod.AUDIO_LAYOUT_BY_CH
                or int(wf_chk.shape[2]) <= 0
            ):
                return orig_save(self, path, format=format, codec=codec, metadata=metadata)
        preset = os.environ.get("H3_FAST_MP4_PRESET", n3_mod.FAST_MP4_PRESET).strip() or n3_mod.FAST_MP4_PRESET
        crf_val = os.environ.get("H3_FAST_MP4_CRF", str(n3_mod.FAST_MP4_CRF)).strip() or str(n3_mod.FAST_MP4_CRF)

        t0 = time.perf_counter()
        tmp_stage_path: str | None = None
        sibling_tmp_path: str | None = None
        pre_path: str | None = None
        pre_audio_path: str | None = None
        stream_copied = False
        audio_stream_copied = False
        mux_target = path
        tmp_dir = os.environ.get("H3_FAST_MP4_TMPFS_DIR", n3_mod.FAST_MP4_TMPFS_DIR).strip()
        try:
            if isinstance(path, (str, os.PathLike)) and tmp_dir and os.path.isdir(tmp_dir) and n3_mod._is_remote_fs(path):
                fd, tmp_stage_path = tempfile.mkstemp(prefix="h3_mp4_", suffix=".mp4", dir=tmp_dir)
                os.close(fd)
                mux_target = tmp_stage_path
            if hasattr(vt, "mp4_output_open_kwargs"):
                open_kwargs = dict(vt.mp4_output_open_kwargs(mux_target, format, codec))
            elif hasattr(vt, "get_open_write_kwargs"):
                open_kwargs = dict(vt.get_open_write_kwargs(mux_target, "mp4", format))
            else:
                open_kwargs = {"mode": "w", "options": {"movflags": "use_metadata_tags+faststart"}}
            if not isinstance(mux_target, (str, os.PathLike)) and "format" not in open_kwargs:
                open_kwargs["format"] = "mp4"

            n_frames = int(images.shape[0])
            imgs_cpu = images.detach().cpu()
            img_h, img_w = int(imgs_cpu.shape[1]), int(imgs_cpu.shape[2])
            if (
                os.environ.get("H3_STREAM_MP4", "1").strip() != "0"
                and frame_rate == Fraction(n3_mod.STREAM_MP4_FPS, 1)
                and imgs_cpu.dtype == torch.float32
                and imgs_cpu.ndim == n3_mod.IMGS_NHWC_NDIM
                and int(imgs_cpu.shape[-1]) == n3_mod.RGB_CHANNELS
                and hasattr(av.container.OutputContainer, "add_stream_from_template")
            ):
                fp_key = (
                    n3_mod._video_frames_fingerprint(imgs_cpu, layout="nhwc"),
                    n_frames,
                    img_h,
                    img_w,
                    preset,
                    crf_val,
                    n3_mod.STREAM_MP4_FPS,
                )
                pre_path = n3_mod._pop_preencoded_video(fp_key)

            with contextlib.ExitStack() as stack:
                output = stack.enter_context(av.open(mux_target, **open_kwargs))
                if metadata is not None:
                    for key, value in metadata.items():
                        output.metadata[key] = json.dumps(value)

                audio_sample_rate = 1
                audio_stream = None
                waveform = None
                layout = "stereo"
                a_in = None
                in_as = None
                if audio:
                    audio_sample_rate = int(audio["sample_rate"])
                    waveform = audio["waveform"]
                    max_samples = math.ceil((audio_sample_rate / frame_rate) * images.shape[0])
                    waveform = waveform[0, :, :max_samples]
                    layout = n3_mod.AUDIO_LAYOUT_BY_CH.get(int(waveform.shape[0]), "stereo")
                    if (
                        os.environ.get("H3_STREAM_MP4", "1").strip() != "0"
                        and hasattr(av.container.OutputContainer, "add_stream_from_template")
                    ):
                        a_key = (n3_mod._audio_waveform_fingerprint(waveform, audio_sample_rate, layout), audio_sample_rate, layout)
                        pre_audio_path = n3_mod._pop_preencoded_audio(a_key)
                        if pre_audio_path is not None:
                            a_in = stack.enter_context(av.open(pre_audio_path, "r"))
                            in_as = a_in.streams.audio[0]

                if pre_path is not None:
                    v_in = stack.enter_context(av.open(pre_path, "r"))
                    in_vs = v_in.streams.video[0]
                    out_vs = output.add_stream_from_template(in_vs)
                    if in_as is not None:
                        audio_stream = output.add_stream_from_template(in_as)
                    elif audio and waveform is not None:
                        audio_stream = output.add_stream("aac", rate=audio_sample_rate, layout=layout)
                        audio_stream.bit_rate = n3_mod._resolve_aac_bitrate()
                    for pkt in v_in.demux(in_vs):
                        if pkt.dts is None:
                            continue
                        pkt.stream = out_vs
                        output.mux(pkt)
                    stream_copied = True
                else:
                    video_stream = output.add_stream("h264", rate=frame_rate)
                    video_stream.width = int(images.shape[2])
                    video_stream.height = int(images.shape[1])
                    video_stream.pix_fmt = "yuv420p"
                    video_stream.thread_type = "FRAME"
                    video_stream.thread_count = n3_mod.FAST_MP4_THREADS
                    video_stream.options = {
                        "preset": preset,
                        "crf": crf_val,
                        "threads": str(n3_mod.FAST_MP4_THREADS),
                    }
                    if in_as is not None:
                        audio_stream = output.add_stream_from_template(in_as)
                    elif audio and waveform is not None:
                        audio_stream = output.add_stream("aac", rate=audio_sample_rate, layout=layout)
                        audio_stream.bit_rate = n3_mod._resolve_aac_bitrate()

                    fm = n3_mod._try_import_fast_media() if os.environ.get("H3_RUST_YUV", "1").strip() != "0" else None
                    if (
                        fm is not None
                        and imgs_cpu.dtype == torch.float32
                        and imgs_cpu.ndim == n3_mod.IMGS_NHWC_NDIM
                        and int(imgs_cpu.shape[-1]) == n3_mod.RGB_CHANNELS
                        and (img_h % n3_mod.YUV420_H_DEN) == 0
                        and (img_w % n3_mod.YUV420_H_DEN) == 0
                    ):
                        import numpy as np
                        imgs_c = imgs_cpu if imgs_cpu.is_contiguous() else imgs_cpu.contiguous()
                        yuv_h = img_h * n3_mod.YUV420_H_NUM // n3_mod.YUV420_H_DEN
                        into_fn = getattr(fm, "frames_f32_to_yuv420p_into_ptr", None)
                        if callable(into_fn):
                            yuv_arr = np.empty((n_frames, yuv_h, img_w), dtype=np.uint8)
                            into_fn(
                                imgs_c.data_ptr(),
                                imgs_c.numel(),
                                int(yuv_arr.ctypes.data),
                                int(yuv_arr.nbytes),
                                n_frames,
                                img_h,
                                img_w,
                                n3_mod.YUV_LAYOUT_NHWC,
                                False,
                            )
                        else:
                            yuv_bytes = fm.frames_f32_to_yuv420p_ptr(
                                imgs_c.data_ptr(), imgs_c.numel(), n_frames, img_h, img_w, n3_mod.YUV_LAYOUT_NHWC, False
                            )
                            yuv_arr = np.frombuffer(yuv_bytes, dtype=np.uint8).reshape(n_frames, yuv_h, img_w)
                        for idx in range(n_frames):
                            frame = av.VideoFrame.from_ndarray(yuv_arr[idx], format="yuv420p")
                            for packet in video_stream.encode(frame):
                                output.mux(packet)
                    else:
                        def _rgb_to_yuv(idx: int):
                            f_u8 = imgs_cpu[idx].mul(n3_mod.PIXEL_U8_MAX).clamp_(0.0, n3_mod.PIXEL_U8_MAX).to(torch.uint8).contiguous().numpy()
                            return av.VideoFrame.from_ndarray(f_u8, format="rgb24").reformat(format="yuv420p")

                        pool = n3_mod._get_mp4_yuv_pool()
                        for frame in pool.map(_rgb_to_yuv, range(n_frames)):
                            for packet in video_stream.encode(frame):
                                output.mux(packet)

                    for packet in video_stream.encode(None):
                        output.mux(packet)

                if a_in is not None and in_as is not None and audio_stream is not None:
                    for pkt in a_in.demux(in_as):
                        if pkt.dts is None:
                            continue
                        pkt.stream = audio_stream
                        output.mux(pkt)
                    audio_stream_copied = True
                elif audio_stream is not None and waveform is not None:
                    aframe = av.AudioFrame.from_ndarray(
                        waveform.detach().float().cpu().contiguous().numpy(),
                        format="fltp",
                        layout=layout,
                    )
                    aframe.sample_rate = audio_sample_rate
                    aframe.pts = 0
                    for packet in audio_stream.encode(aframe):
                        output.mux(packet)
                    for packet in audio_stream.encode(None):
                        output.mux(packet)
            if tmp_stage_path is not None:
                dst_p = os.fspath(path)
                dst_dir = os.path.dirname(dst_p) or "."
                dst_base = os.path.basename(dst_p)
                fd_s, sibling_tmp_path = tempfile.mkstemp(
                    prefix=f".{dst_base}.", suffix=".tmp", dir=dst_dir
                )
                os.close(fd_s)
                shutil.copyfile(tmp_stage_path, sibling_tmp_path)
                os.chmod(sibling_tmp_path, n3_mod.OUTPUT_MP4_FILE_MODE)
                os.replace(sibling_tmp_path, dst_p)
                sibling_tmp_path = None
        finally:
            if pre_path is not None:
                n3_mod._unlink_quiet(pre_path)
            if pre_audio_path is not None:
                n3_mod._unlink_quiet(pre_audio_path)
            if tmp_stage_path is not None:
                n3_mod._unlink_quiet(tmp_stage_path)
            if sibling_tmp_path is not None:
                n3_mod._unlink_quiet(sibling_tmp_path)

        dt = time.perf_counter() - t0
        if stream_copied and audio_stream_copied:
            mode_tag = "stream-remux-av"
        elif stream_copied:
            mode_tag = "stream-remux"
        elif audio_stream_copied:
            mode_tag = f"preset={preset} crf={crf_val} audio-remux"
        else:
            mode_tag = f"preset={preset} crf={crf_val}"
        print(
            f"[h3-3card] Fast H.264 MP4 mux ({int(images.shape[0])}f {int(images.shape[2])}x{int(images.shape[1])}, "
            f"{mode_tag}): {dt:.2f}s",
            flush=True,
        )

    fast_save_to._h3_fast_mp4 = True
    vfc_cls.save_to = fast_save_to
    print(
        f"[h3-3card] Fast MP4 muxer ARMED (preset={n3_mod.FAST_MP4_PRESET}, crf={n3_mod.FAST_MP4_CRF}, threads={n3_mod.FAST_MP4_THREADS})",
        flush=True,
    )
    return True


@contextlib.contextmanager
def vae_weight_mode_override(n3_mod: Any, mode: str | None):
    """Thread-local override for _vae_weight_mode() without mutating process-wide os.environ."""
    if mode is not None:
        norm = str(mode).strip().lower()
        if norm not in n3_mod.VAE_WEIGHT_MODES:
            raise ValueError(f"H3_VAE_WEIGHTS override={mode!r} is not one of {sorted(n3_mod.VAE_WEIGHT_MODES)}")
    else:
        norm = None
    prev = getattr(n3_mod._VAE_SKIP_TL, "mode_override", None)
    n3_mod._VAE_SKIP_TL.mode_override = norm
    try:
        yield
    finally:
        n3_mod._VAE_SKIP_TL.mode_override = prev


def _vae_weight_mode(n3_mod: Any) -> str:
    override = getattr(n3_mod._VAE_SKIP_TL, "mode_override", None)
    if override is not None:
        return override
    val = os.environ.get("H3_VAE_WEIGHTS", n3_mod.DEFAULT_VAE_WEIGHT_MODE).strip().lower() or n3_mod.DEFAULT_VAE_WEIGHT_MODE
    if val not in n3_mod.VAE_WEIGHT_MODES:
        raise ValueError(f"H3_VAE_WEIGHTS={val!r} is not one of {sorted(n3_mod.VAE_WEIGHT_MODES)}")
    return val

def _read_safetensors_header(n3_mod: Any, path: str) -> dict[str, Any]:
    _ensure_helper_sys_path(n3_mod)
    import h3_safetensors_mmap as _st_mmap

    return _st_mmap.read_safetensors_header(path)


def _is_h3_video_vae_header(n3_mod: Any, hdr: dict[str, Any]) -> bool:
    """Return True only for unquantized stock MiniMaxH3VideoVAE checkpoints (excludes H3-Image & Audio VAEs)."""
    if "decoder.transformer_blocks.0.scale1" not in hdr:
        return False
    proj_info = hdr.get("decoder.proj_out.weight")
    if isinstance(proj_info, dict):
        shape = proj_info.get("shape")
        if isinstance(shape, (list, tuple)) and shape and int(shape[0]) == n3_mod.VAE_IMAGE_PROJ_OUT_ROWS:
            return False
    for k in hdr:
        if k.endswith(".comfy_quant") or k.endswith(".scale_weight"):
            return False
    return True


def _lean_h3_video_vae_sd(
    n3_mod: Any,
    path: str,
) -> tuple[dict[str, torch.Tensor], dict[str, str] | None, dict[str, tuple[tuple[int, ...], torch.dtype]], int]:
    """Load only tiny host Video VAE tensors (~12 MiB) and supply meta placeholders for card-executed weights."""
    import safetensors

    hdr = n3_mod._read_safetensors_header(path)
    sd: dict[str, torch.Tensor] = {}
    skipped: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
    nbytes = 0
    with safetensors.safe_open(path, framework="pt", device="cpu") as sf:
        meta = sf.metadata()
        for k in sf.keys():
            if k.startswith(n3_mod.VAE_SKIP_PREFIXES):
                info = hdr[k]
                dt = n3_mod._VAE_ST_DTYPE_MAP.get(str(info.get("dtype", "")))
                if dt is None:
                    raise RuntimeError(f"H3_VAE_WEIGHTS=skip: unknown safetensors dtype {info.get('dtype')!r} for {k}")
                shape = tuple(int(d) for d in info["shape"])
                sd[k] = torch.empty(shape, dtype=dt, device="meta")
                skipped[k] = (shape, dt)
                a_off, b_off = info["data_offsets"]
                nbytes += int(b_off) - int(a_off)
            else:
                sd[k] = sf.get_tensor(k)
    return sd, meta, skipped, nbytes


def _arm_vae_skip_guards(n3_mod: Any, model, reason: str) -> None:
    """Attach loud forward pre-hooks on skipped Video VAE decoder blocks and encoder."""
    dec = getattr(model, "decoder", None)
    blocks = getattr(dec, "transformer_blocks", None)
    if blocks is not None:
        def _dec_guard(_mod, _args):
            raise RuntimeError(
                f"MiniMaxH3VideoVAE decoder.transformer_blocks called on CPU while weights were skipped ({reason}). "
                "Route decode through TTMiniMaxH3FastVAE or re-run with H3_VAE_WEIGHTS=load."
            )

        for blk in blocks:
            if not getattr(blk, "_h3_vae_skip_guarded", False):
                blk.register_forward_pre_hook(_dec_guard)
                blk._h3_vae_skip_guarded = True

    enc = getattr(model, "encoder", None)
    if enc is not None and not getattr(enc, "_h3_vae_skip_guarded", False):
        def _enc_guard(_mod, _args):
            if getattr(model, "_h3_vae_auto_hydrate_enc", False):
                n3_mod._hydrate_skipped_vae_encoder(model)
                return None
            raise RuntimeError(
                f"MiniMaxH3VideoVAE encoder called on CPU while weights were skipped ({reason}). "
                "Route encode through TTMiniMaxH3FastVAE (auto-hydrates unsupported shapes) or re-run with H3_VAE_WEIGHTS=load."
            )

        handle = enc.register_forward_pre_hook(_enc_guard)
        model._h3_vae_enc_guard_handle = handle
        enc._h3_vae_skip_guarded = True


def _hydrate_skipped_vae_encoder(n3_mod: Any, model) -> None:
    """Lazily hydrate skipped encoder.* weights from disk once if an unsupported encode shape falls back to CPU."""
    if getattr(model, "_h3_vae_encoder_loaded", True):
        return
    vae_path = getattr(model, "_h3_vae_skipped_path", None)
    enc = getattr(model, "encoder", None)
    if not vae_path:
        raise RuntimeError(
            "Cannot lazy-hydrate MiniMaxH3VideoVAE encoder.*: _h3_vae_skipped_path is unset (fail-closed)"
        )
    if enc is None:
        raise RuntimeError(
            "Cannot lazy-hydrate MiniMaxH3VideoVAE encoder.*: model.encoder is missing (fail-closed)"
        )
    with n3_mod._VAE_HYDRATE_LOCK:
        if getattr(model, "_h3_vae_encoder_loaded", True):
            return
        import safetensors

        t0 = time.perf_counter()
        with torch.inference_mode(False), torch.no_grad():
            existing: dict[str, tuple[torch.device, torch.dtype]] = {}
            for pname, param in enc.named_parameters(recurse=True):
                dev = param.device if param.device.type != "meta" else torch.device("cpu")
                existing[pname] = (dev, param.dtype)
            for bname, buf in enc.named_buffers(recurse=True):
                dev = buf.device if buf.device.type != "meta" else torch.device("cpu")
                existing[bname] = (dev, buf.dtype)
            default_dev, default_dt = next(iter(existing.values()), (torch.device("cpu"), torch.float32))
            enc_sd: dict[str, torch.Tensor] = {}
            with safetensors.safe_open(str(vae_path), framework="pt", device="cpu") as sf:
                for k in sf.keys():
                    if k.startswith("encoder."):
                        sub = k[len("encoder.") :]
                        t_dev, t_dt = existing.get(sub, (default_dev, default_dt))
                        enc_sd[sub] = sf.get_tensor(k).to(device=t_dev, dtype=t_dt)
            if not enc_sd:
                raise RuntimeError(
                    f"Lazy-hydration failed: no encoder.* tensors found in {vae_path} (fail-closed)"
                )
            try:
                res = enc.load_state_dict(enc_sd, strict=False, assign=True)
            except TypeError:
                res = enc.load_state_dict(enc_sd, strict=False)
            missing = list(getattr(res, "missing_keys", ()) or ())
            if missing:
                raise RuntimeError(
                    f"Lazy-hydration failed: {len(missing)} encoder.* key(s) missing from {vae_path}: "
                    f"{missing[:n3_mod.VAE_SKIP_ERR_PREVIEW]}"
                )
        handle = getattr(model, "_h3_vae_enc_guard_handle", None)
        if handle is not None:
            try:
                handle.remove()
            except Exception:
                pass
            model._h3_vae_enc_guard_handle = None
        enc._h3_vae_skip_guarded = False
        model._h3_vae_encoder_loaded = True
        print(
            f"[h3-3card] Lazy-hydrated MiniMaxH3VideoVAE encoder.* ({len(enc_sd)} tensors) "
            f"for CPU fallback in {time.perf_counter() - t0:.3f}s",
            flush=True,
        )


def _build_lean_vae_instance(n3_mod: Any, vae_path: str, metadata: dict[str, str] | None = None, device=None):
    """Construct a lean MiniMaxH3VideoVAE instance with skipped decoder blocks + guarded lazy encoder."""
    import comfy.sd as _sd  # type: ignore[import-not-found]

    sd, meta_loaded, skipped, nbytes = n3_mod._lean_h3_video_vae_sd(vae_path)
    eff_meta = metadata if metadata is not None else meta_loaded
    n3_mod._VAE_SKIP_TL.active = True
    try:
        vae = _sd.VAE(sd=sd, metadata=eff_meta, device=device) if device is not None else _sd.VAE(sd=sd, metadata=eff_meta)
    finally:
        n3_mod._VAE_SKIP_TL.active = False
    vae.throw_exception_if_invalid()
    fsm = vae.first_stage_model
    named = dict(fsm.named_parameters(recurse=True))
    named.update(dict(fsm.named_buffers(recurse=True)))
    bad = []
    for k, (shape, _dt) in skipped.items():
        p = named.get(k)
        if p is None:
            bad.append(f"{k}: skipped, missing from constructed MiniMaxH3VideoVAE")
        elif tuple(p.shape) != shape:
            bad.append(f"{k}: constructed {tuple(p.shape)} != checkpoint {shape}")
    if bad:
        raise RuntimeError(
            f"H3_VAE_WEIGHTS=skip refused ({len(bad)} mismatches): " + "; ".join(bad[:n3_mod.VAE_SKIP_ERR_PREVIEW])
        )
    fast_cfg: dict[str, Any] = {}
    fsm._h3_vae_skipped_path = str(vae_path)
    fsm._h3_vae_encoder_loaded = False
    fsm._h3_vae_fast_cfg = fast_cfg
    n3_mod._arm_vae_skip_guards(fsm, "H3_VAE_WEIGHTS=skip")
    vae.patcher.cached_patcher_init = (n3_mod._reload_lean_vae_patcher, (str(vae_path), eff_meta, device, fast_cfg))
    return vae, len(sd), len(skipped), nbytes


def _reload_lean_vae_patcher(n3_mod: Any, vae_path: str, metadata=None, device=None, fast_cfg: dict[str, Any] | None = None):
    """ComfyUI cached_patcher_init factory keeping reloaded H3 Video VAE lean and card-routed."""
    vae, _nt, _ns, _nb = n3_mod._build_lean_vae_instance(vae_path, metadata=metadata, device=device)
    if isinstance(fast_cfg, dict) and fast_cfg.get("sock"):
        vae = n3_mod.TTMiniMaxH3FastVAE().run(
            vae, str(fast_cfg["sock"]), int(fast_cfg.get("tile_size", n3_mod.DEFAULT_DECODE_TILE_SIZE))
        )[0]
    return vae.patcher


def _install_lean_vae_loader(n3_mod: Any) -> bool:
    """Idempotently hook ComfyUI VAELoader for opt-in H3_VAE_WEIGHTS=skip (~9.7 GiB CPU RAM cut)."""
    try:
        import comfy.ldm.minimax.vae as _mm_vae  # type: ignore[import-not-found]
        import folder_paths  # type: ignore[import-not-found]
        import nodes as _comfy_nodes  # type: ignore[import-not-found]
    except Exception:
        return False
    vl_cls = getattr(_comfy_nodes, "VAELoader", None)
    if vl_cls is None or getattr(vl_cls.load_vae, "_h3_vae_skip_wrapped", False):
        return False

    orig_load_vae = vl_cls.load_vae
    orig_mm_load_sd = _mm_vae.MiniMaxH3VideoVAE.load_state_dict
    causal_cls = getattr(_mm_vae, "CausalConv3d", None)
    orig_causal_reset = getattr(causal_cls, "reset_parameters", None) if causal_cls is not None else None

    if causal_cls is not None and callable(orig_causal_reset) and not getattr(orig_causal_reset, "_h3_vae_skip_wrapped", False):
        def _lean_causal_reset(self):
            if getattr(n3_mod._VAE_SKIP_TL, "active", False):
                return None
            return orig_causal_reset(self)

        _lean_causal_reset._h3_vae_skip_wrapped = True
        causal_cls.reset_parameters = _lean_causal_reset

    if not getattr(orig_mm_load_sd, "_h3_vae_skip_wrapped", False):
        def _lean_mm_load_sd(self, state_dict, strict=True, assign=False):
            metas = {k for k, v in state_dict.items() if torch.is_tensor(v) and v.device.type == "meta"}
            if not metas:
                return orig_mm_load_sd(self, state_dict, strict=strict, assign=assign)
            clean_sd = {k: v for k, v in state_dict.items() if k not in metas}
            res = orig_mm_load_sd(self, clean_sd, strict=False, assign=assign)
            missing = [k for k in res.missing_keys if k not in metas]
            unexpected = list(res.unexpected_keys)
            if strict and (missing or unexpected):
                parts = []
                if missing:
                    parts.append(f"Missing key(s) in state_dict: {', '.join(repr(k) for k in missing)}.")
                if unexpected:
                    parts.append(f"Unexpected key(s) in state_dict: {', '.join(repr(k) for k in unexpected)}.")
                raise RuntimeError("Error(s) in loading state_dict for MiniMaxH3VideoVAE:\n\t" + "\n\t".join(parts))
            return torch.nn.modules.module._IncompatibleKeys(missing, unexpected)

        _lean_mm_load_sd._h3_vae_skip_wrapped = True
        _mm_vae.MiniMaxH3VideoVAE.load_state_dict = _lean_mm_load_sd

    def _lean_load_vae(self, vae_name):
        mode = n3_mod._vae_weight_mode()
        if mode != "skip":
            return orig_load_vae(self, vae_name)
        if vae_name == "pixel_space" or vae_name in getattr(self, "image_taes", ()) or os.path.splitext(str(vae_name))[0] in getattr(self, "video_taes", ()):
            return orig_load_vae(self, vae_name)
        vae_path = folder_paths.get_full_path_or_raise("vae", vae_name)
        if not str(vae_path).lower().endswith((".safetensors", ".sft")):
            return orig_load_vae(self, vae_name)
        try:
            hdr = n3_mod._read_safetensors_header(vae_path)
        except Exception:
            return orig_load_vae(self, vae_name)
        if not n3_mod._is_h3_video_vae_header(hdr):
            return orig_load_vae(self, vae_name)

        t0 = time.perf_counter()
        vae, n_total, n_skip, nbytes = n3_mod._build_lean_vae_instance(str(vae_path))
        print(
            f"[h3-3card] H3_VAE_WEIGHTS=skip: SKIPPED {n_skip} Video VAE tensors = "
            f"{nbytes / n3_mod.VAE_SKIP_GIB_DIV:.3f} GiB FP16 (~{nbytes * n3_mod.VAE_SKIP_FP32_FACTOR / n3_mod.VAE_SKIP_GIB_DIV:.2f} GiB FP32) "
            f"never read; loaded {n_total - n_skip} host tensors in {time.perf_counter() - t0:.3f}s",
            flush=True,
        )
        return (vae,)

    _lean_load_vae._h3_vae_skip_wrapped = True
    vl_cls.load_vae = _lean_load_vae
    print(f"[h3-3card] Lean Video VAE loader hook ARMED (H3_VAE_WEIGHTS={n3_mod._vae_weight_mode()})", flush=True)
    return True
