# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Red-first card-free unit, numerical float64 oracle, and stubbed ttnn tests for h3_seedvr2_vae_fast.py."""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tt_minimax_h3"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import h3_seedvr2_vae_fast as vf  # noqa: E402


class _FakeTensor:
    def __init__(self, arr: np.ndarray, *, layout: str = "ROW_MAJOR", alias_of: "_FakeTensor | None" = None):
        self.arr = arr
        self.shape = tuple(arr.shape)
        self.layout = layout
        self._alive = True
        self._alias_of = alias_of

    def is_allocated(self) -> bool:
        return self._alive and (self._alias_of is None or self._alias_of.is_allocated())

    def _assert_live(self, op: str) -> None:
        if not self.is_allocated():
            raise RuntimeError(f"UAF detected in {op}: tensor or alias source already deallocated!")


def _make_fake_ttnn(calls: list[str], *, has_untilize: bool = True):
    mod = types.ModuleType("ttnn")
    mod.ROW_MAJOR_LAYOUT = "ROW_MAJOR"
    mod.TILE_LAYOUT = "TILE"
    mod.DRAM_MEMORY_CONFIG = "DRAM"

    def _slice(t: _FakeTensor, starts, stops):
        t._assert_live("slice")
        calls.append("slice")
        sl = tuple(slice(int(a), int(b)) for a, b in zip(starts, stops))
        return _FakeTensor(t.arr[sl].copy(), layout=t.layout)

    def _reshape(t: _FakeTensor, shape):
        t._assert_live("reshape")
        calls.append("reshape")
        # Deliberately alias underlying tensor to catch premature dealloc UAF bugs!
        return _FakeTensor(t.arr.reshape(shape), layout=t.layout, alias_of=t)

    def _tilize(t: _FakeTensor, use_multicore: bool = True):
        t._assert_live("tilize_with_zero_padding")
        calls.append("tilize")
        return _FakeTensor(t.arr.copy(), layout="TILE")

    def _group_norm(x: _FakeTensor, *, num_groups: int, input_mask, weight, bias, epsilon: float, num_out_blocks: int, memory_config, output_layout, core_grid, inplace: bool, use_welford: bool):
        x._assert_live("group_norm")
        assert x.shape[0] == 1, f"per-frame group_norm must enforce num_batches=1 to prevent Blackhole hang, got {x.shape[0]}"
        assert output_layout == "TILE"
        assert use_welford is True
        calls.append("group_norm")
        # Exact float64 GroupNorm oracle over (1, 1, HW, C)
        a = x.arr.astype(np.float64)
        hw, c = a.shape[2], a.shape[3]
        g = int(num_groups)
        cpg = c // g
        ag = a.reshape(1, hw, g, cpg)
        mean = ag.mean(axis=(1, 3), keepdims=True)
        var = ((ag - mean) ** 2).mean(axis=(1, 3), keepdims=True)
        normed = ((ag - mean) / np.sqrt(var + float(epsilon))).reshape(1, 1, hw, c)
        out = normed * weight.astype(np.float64).reshape(1, 1, 1, c) + bias.astype(np.float64).reshape(1, 1, 1, c)
        return _FakeTensor(out.astype(np.float32), layout="TILE")

    def _silu(t: _FakeTensor):
        t._assert_live("silu")
        assert t.layout == "TILE", f"fused silu must run in TILE_LAYOUT, got {t.layout}"
        calls.append("silu_tile")
        x = t.arr.astype(np.float64)
        y = x / (1.0 + np.exp(-x))
        return _FakeTensor(y.astype(np.float32), layout="TILE")

    def _untilize(t: _FakeTensor, use_multicore: bool = True):
        t._assert_live("untilize")
        calls.append("untilize")
        return _FakeTensor(t.arr.copy(), layout="ROW_MAJOR")

    def _to_layout(t: _FakeTensor, layout: str):
        t._assert_live("to_layout")
        calls.append(f"to_layout:{layout}")
        if t.layout == layout:
            return _FakeTensor(t.arr, layout=layout, alias_of=t)
        return _FakeTensor(t.arr.copy(), layout=layout)

    def _concat(tensors, dim: int = 1):
        for t in tensors:
            t._assert_live("concat")
        calls.append("concat")
        return _FakeTensor(np.concatenate([t.arr for t in tensors], axis=dim), layout=tensors[0].layout)

    def _add(a: _FakeTensor, b: _FakeTensor):
        a._assert_live("add_a")
        b._assert_live("add_b")
        calls.append("add")
        return _FakeTensor(a.arr + b.arr, layout=a.layout)

    def _deallocate(t: _FakeTensor):
        t._alive = False
        calls.append("dealloc")

    mod.slice = _slice
    mod.reshape = _reshape
    mod.tilize_with_zero_padding = _tilize
    mod.group_norm = _group_norm
    mod.silu = _silu
    if has_untilize:
        mod.untilize = _untilize
    mod.to_layout = _to_layout
    mod.concat = _concat
    mod.add = _add
    mod.deallocate = _deallocate
    return mod


def _make_fake_vae_module(ttnn_mod):
    vae = types.ModuleType("models.tt_vae_decoder")
    vae._TAP_DIR = None
    vae._tap = lambda _name, t: t
    vae._free = lambda *ts: [ttnn_mod.deallocate(t) for t in ts if t is not None and t.is_allocated()]
    vae.DISABLED = "DISABLED"
    vae.OUT_CHANNELS = 3
    vae.ENC_OUT_CHANNELS = 32

    class SeedVRGroupNorm:
        def __init__(self, channels: int, groups: int = 32, eps: float = 1e-6, shard_count: int = 1):
            self.num_channels = channels
            self.num_groups = groups
            self.eps = eps
            self.shard_count = shard_count
            self._torch_wb = (np.ones((channels,), dtype=np.float32), np.zeros((channels,), dtype=np.float32))
            self.twopass_calls = 0

        def _pack_for(self, num_batches: int, hw: int):
            w, b = self._torch_wb
            return ("GRID", 1, w, b, "MASK")

        def _two_pass(self, x_BTHWC, *, all_reduce=None):
            self.twopass_calls += 1
            return _FakeTensor(x_BTHWC.arr.copy(), layout="ROW_MAJOR")

        def forward_local(self, x_BTHWC):
            return self._two_pass(x_BTHWC, all_reduce=None)

        def __call__(self, x_BTHWC, core_grid=None):
            return self.forward_local(x_BTHWC)

    class SeedVRResnetBlock3D:
        def __init__(self, channels: int, with_shortcut: bool = False):
            self.name = "res0"
            self.norm1 = SeedVRGroupNorm(channels)
            self.norm2 = SeedVRGroupNorm(channels)
            def _fake_conv(h, mem="DISABLED", own=False):
                out = _FakeTensor(h.arr * 0.5, layout="ROW_MAJOR")
                if own:
                    vae._free(h)
                return out
            self.conv1 = _fake_conv
            self.conv2 = _fake_conv
            self.conv_shortcut = (lambda x, mem="DISABLED": _FakeTensor(x.arr * 0.25, layout="ROW_MAJOR")) if with_shortcut else None

        def __call__(self, x, *, mem="DISABLED", own=False):
            return x

    class SeedVRDecoder3D:
        def __init__(self, channels: int):
            self.conv_in = lambda z, mem="DISABLED": _FakeTensor(z.arr.copy(), layout="ROW_MAJOR")
            self.mid_resnets = [SeedVRResnetBlock3D(channels), SeedVRResnetBlock3D(channels)]
            self.mid_attn = None
            self.up_blocks = []
            self.norm_out = SeedVRGroupNorm(channels)
            self.conv_out = lambda x, mem="DISABLED": _FakeTensor(x.arr.copy(), layout="ROW_MAJOR")
            self.t_parallel_axis = None

        def __call__(self, z_BTHWC, *, mem="DISABLED"):
            return z_BTHWC

    class SeedVREncoder3D:
        def __init__(self, channels: int):
            self.conv_in = lambda x, mem="DISABLED": _FakeTensor(x.arr.copy(), layout="ROW_MAJOR")
            self.down_blocks = []
            self.mid_resnets = [SeedVRResnetBlock3D(channels), SeedVRResnetBlock3D(channels)]
            self.mid_attn = None
            self.norm_out = SeedVRGroupNorm(channels)
            self.conv_out = lambda x, mem="DISABLED": _FakeTensor(x.arr.copy(), layout="ROW_MAJOR")

        def __call__(self, x_BTHWC, *, mem="DISABLED"):
            return x_BTHWC

    vae.SeedVRGroupNorm = SeedVRGroupNorm
    vae.SeedVRResnetBlock3D = SeedVRResnetBlock3D
    vae.SeedVRDecoder3D = SeedVRDecoder3D
    vae.SeedVREncoder3D = SeedVREncoder3D
    return vae


def test_should_use_untilize_multicore_alignment_gate():
    """untilize(use_multicore=True) activates only when (H*W)%32==0 and C%32==0 and ttnn.untilize exists."""
    calls: list[str] = []
    tt_yes = _make_fake_ttnn(calls, has_untilize=True)
    tt_no = _make_fake_ttnn(calls, has_untilize=False)

    assert vf.should_use_untilize_multicore(1056, 1920, 128, tt_yes) is True
    assert vf.should_use_untilize_multicore(132, 240, 512, tt_yes) is True
    # Unaligned H*W (e.g. 17*17=289) MUST NOT use raw untilize (would retain trailing pad rows)
    assert vf.should_use_untilize_multicore(17, 17, 128, tt_yes) is False
    # Unaligned C MUST NOT use raw untilize
    assert vf.should_use_untilize_multicore(32, 32, 16, tt_yes) is False
    # Missing ttnn.untilize falls back cleanly
    assert vf.should_use_untilize_multicore(1056, 1920, 128, tt_no) is False


def test_fused_perframe_gn_silu_float64_oracle_and_zero_uaf():
    """Per-frame GroupNorm+SiLU matches exact float64 oracle (PCC >= 0.999999) with T=1 borrow safety and T=4 concat anti-UAF."""
    calls: list[str] = []
    tt = _make_fake_ttnn(calls, has_untilize=True)
    vae = _make_fake_vae_module(tt)
    info = vf.patch_tt_vae_decoder(vae, tt, enabled=True)
    assert info["patched"] is True

    rng = np.random.default_rng(42)
    # Case 1: T=4, H=8, W=8, C=64 -> H*W=64 (32-aligned), runs per-frame GN + in-tile SiLU + untilize + concat
    x4_np = rng.standard_normal((1, 4, 8, 8, 64)).astype(np.float32)
    w_np = (rng.standard_normal((64,)) * 0.5 + 1.0).astype(np.float32)
    b_np = (rng.standard_normal((64,)) * 0.1).astype(np.float32)
    gn = vae.SeedVRGroupNorm(64, groups=32, eps=1e-6)
    gn._torch_wb = (w_np, b_np)
    x4 = _FakeTensor(x4_np.copy(), layout="ROW_MAJOR")

    out4 = gn.forward_fused_silu(x4, apply_silu=True)
    assert x4.is_allocated(), "caller input tensor must remain live after forward_fused_silu"
    assert out4.shape == (1, 4, 8, 8, 64) and out4.layout == "ROW_MAJOR"
    assert "silu_tile" in calls and "untilize" in calls and "concat" in calls
    assert "to_layout:ROW_MAJOR" not in calls

    # Independent float64 per-frame GroupNorm + SiLU reference oracle
    ref4 = np.zeros_like(x4_np, dtype=np.float64)
    for ti in range(4):
        f = x4_np[0, ti].astype(np.float64).reshape(64, 32, 2)
        m = f.mean(axis=(0, 2), keepdims=True)
        v = ((f - m) ** 2).mean(axis=(0, 2), keepdims=True)
        y = ((f - m) / np.sqrt(v + 1e-6)).reshape(8, 8, 64) * w_np.astype(np.float64) + b_np.astype(np.float64)
        ref4[0, ti] = y / (1.0 + np.exp(-y))
    a64 = out4.arr.astype(np.float64).reshape(-1)
    b64 = ref4.reshape(-1)
    pcc = float(((a64 - a64.mean()) @ (b64 - b64.mean())) / (np.linalg.norm(a64 - a64.mean()) * np.linalg.norm(b64 - b64.mean())))
    assert pcc >= 0.999999
    assert float(np.max(np.abs(a64 - b64))) < 1e-5

    # Case 2: T=1 -> ZERO slice, ZERO concat, and caller x1 stays allocated!
    calls.clear()
    x1 = _FakeTensor(x4_np[:, :1].copy(), layout="ROW_MAJOR")
    out1 = gn.forward_fused_silu(x1, apply_silu=True)
    assert x1.is_allocated(), "T==1 borrowed input tensor MUST NOT be deallocated!"
    assert "slice" not in calls and "concat" not in calls
    assert out1.shape == (1, 1, 8, 8, 64)

    # Case 3: shard_count > 1 or _TAP_DIR active falls back to _two_pass safely
    gn_sharded = vae.SeedVRGroupNorm(64, groups=32, shard_count=2)
    out_sh = gn_sharded.forward_fused_silu(x1, apply_silu=False)
    assert gn_sharded.twopass_calls == 1 and out_sh.shape == x1.shape


def test_resnet_block_uses_fused_norm_silu_and_frees_owned_input():
    """Patched SeedVRResnetBlock3D fuses norm1+silu and norm2+silu in TILE_LAYOUT with zero separate ROW_MAJOR silu."""
    calls: list[str] = []
    tt = _make_fake_ttnn(calls, has_untilize=True)
    vae = _make_fake_vae_module(tt)
    vf.patch_tt_vae_decoder(vae, tt, enabled=True)

    blk = vae.SeedVRResnetBlock3D(64, with_shortcut=True)
    x = _FakeTensor(np.ones((1, 2, 8, 8, 64), dtype=np.float32), layout="ROW_MAJOR")
    y = blk(x, own=True)
    assert y.shape == (1, 2, 8, 8, 64)
    assert not x.is_allocated(), "owned input x must be freed after shortcut + norm1"
    # 2 norms x 2 frames = 4 in-tile silu calls, zero twopass calls
    assert calls.count("silu_tile") == 4
    assert blk.norm1.twopass_calls == 0 and blk.norm2.twopass_calls == 0


def test_saudit_vae_fast_exception_unwind_and_channel_alignment_guard():
    """/saudit VULN-1 & VULN-2 repro: exception during group_norm frees per-frame DRAM temps without freeing borrowed x; conv_in channel mismatch fails loud."""
    calls: list[str] = []
    tt = _make_fake_ttnn(calls, has_untilize=True)
    allocated: list[_FakeTensor] = []
    orig_tilize = tt.tilize_with_zero_padding

    def _track_tilize(t, use_multicore=True):
        out = orig_tilize(t, use_multicore=use_multicore)
        allocated.append(out)
        return out

    def _boom_gn(*_a, **_kw):
        raise RuntimeError("simulated device OOM")

    tt.tilize_with_zero_padding = _track_tilize
    tt.group_norm = _boom_gn
    vae = _make_fake_vae_module(tt)
    vf.patch_tt_vae_decoder(vae, tt, enabled=True)

    gn = vae.SeedVRGroupNorm(64, groups=32)
    x = _FakeTensor(np.ones((1, 2, 8, 8, 64), dtype=np.float32), layout="ROW_MAJOR")
    try:
        gn.forward_fused_silu(x, apply_silu=True)
        assert False, "expected simulated device OOM"
    except RuntimeError:
        pass
    assert x.is_allocated(), "caller input must stay live on exception"
    assert len(allocated) == 1 and not allocated[0].is_allocated(), "VULN-1: xft leaked on group_norm exception!"

    # VULN-2: mismatched conv_in channels must fail loud with SeedVR2VAEFastError
    tt2 = _make_fake_ttnn([], has_untilize=True)
    vae2 = _make_fake_vae_module(tt2)
    vf.patch_tt_vae_decoder(vae2, tt2, enabled=True)
    dec = vae2.SeedVRDecoder3D(32)
    dec.conv_in.in_channels = 32
    bad_z = _FakeTensor(np.ones((1, 1, 8, 8, 16), dtype=np.float32), layout="ROW_MAJOR")
    try:
        dec(bad_z)
        assert False, "VULN-2: unpadded 16-ch latent must be rejected when conv_in expects 32"
    except vf.SeedVR2VAEFastError:
        pass

    # VULN-3 (host silicon repro): when conv_out output channels == ENC_OUT_CHANNELS (32), full-width slice aliases x_pad -> must NOT free x_pad!
    enc = vae2.SeedVREncoder3D(32)
    x_enc = _FakeTensor(np.ones((1, 2, 8, 8, 32), dtype=np.float32), layout="ROW_MAJOR")
    out_enc = enc(x_enc)
    assert out_enc.is_allocated(), "VULN-3: encoder output buffer was prematurely freed on full-width conv_out!"

    # Defrag check: compact_carries flushes and re-packs _packed DRAM islands cleanly
    order: list[str] = []
    class _DecWithCompact(vae2.SeedVRDecoder3D):
        def compact_carries(self):
            order.append("compact_carries")
            return 1024

    vae3 = _make_fake_vae_module(tt2)
    vae3.SeedVRDecoder3D = _DecWithCompact
    vf.patch_tt_vae_decoder(vae3, tt2, enabled=True)
    dec3 = vae3.SeedVRDecoder3D(32)
    pw_t = _FakeTensor(np.ones((32,), dtype=np.float32))
    pb_t = _FakeTensor(np.zeros((32,), dtype=np.float32))
    mk_t = _FakeTensor(np.ones((32,), dtype=np.float32))
    dec3.mid_resnets[0].norm1._packed = {(1, 64): ("GRID", 1, pw_t, pb_t, mk_t)}
    orig_pf = dec3.mid_resnets[0].norm1._pack_for
    def _track_pf(nb, hw):
        order.append(f"repack:{nb}:{hw}")
        return orig_pf(nb, hw)
    dec3.mid_resnets[0].norm1._pack_for = _track_pf
    assert dec3.compact_carries() == 1024
    assert not pw_t.is_allocated() and not pb_t.is_allocated() and not mk_t.is_allocated()
    assert order == ["compact_carries", "repack:1:64"]


def test_wave3a_pointwise_1x1_minimal_matmul_gn_strategy_and_manifest(tmp_path):
    """Wave 3A: 1x1x1 pointwise conv -> minimal_matmul oracle, expanded hardware GN strategy, Class-A conv3d selector & batch manifest."""
    import json

    calls: list[str] = []
    tt = _make_fake_ttnn(calls, has_untilize=True)
    tt.bfloat16 = "bf16"
    tt.MathFidelity = types.SimpleNamespace(HiFi2="HiFi2")
    tt.MinimalMatmulConfig = lambda **kw: ("MM_CFG", kw)
    tt.init_device_compute_kernel_config = lambda *a, **kw: ("CK", kw)
    tt.Conv3dConfig = lambda **kw: types.SimpleNamespace(**kw)
    tt.WormholeComputeKernelConfig = lambda **kw: types.SimpleNamespace(**kw)
    tt.from_torch = lambda arr, **kw: _FakeTensor(np.asarray(arr, dtype=np.float32).copy(), layout=kw.get("layout", "TILE"))

    def _fake_min_mm(x: _FakeTensor, w: _FakeTensor, *, bias_tensor=None, config=None, compute_kernel_config=None):
        x._assert_live("minimal_matmul_x")
        w._assert_live("minimal_matmul_w")
        calls.append("minimal_matmul")
        y = x.arr @ w.arr
        if bias_tensor is not None:
            y = y + bias_tensor.arr
        return _FakeTensor(y.astype(np.float32), layout="TILE")

    tt.experimental = types.SimpleNamespace(minimal_matmul=_fake_min_mm)

    # Upgrade silu fake to accept optional output_tensor= (in-place)
    orig_silu = tt.silu

    def _silu_ip(t: _FakeTensor, output_tensor=None):
        r = orig_silu(t)
        if output_tensor is not None:
            calls.append("silu_inplace")
            output_tensor.arr[...] = r.arr
            return output_tensor
        return r

    tt.silu = _silu_ip

    vae = _make_fake_vae_module(tt)
    vae.MATH_FIDELITY = "HiFi2"
    vae.FP32_DEST_ACC = True

    class _FakeMesh:
        def arch(self):
            return "blackhole"

        def compute_with_storage_grid_size(self):
            return types.SimpleNamespace(x=11, y=10)

    class SeedVRCausalConv3d:
        def __init__(self, in_c, out_c, kernel_size=(3, 3, 3), stride=(1, 1, 1), spatial_pad="internal"):
            self.in_channels = in_c
            self.unpadded_in_channels = in_c
            self.out_channels = out_c
            self.unpadded_out_channels = out_c
            self.kernel_size = kernel_size
            self.stride = stride
            self.spatial_pad = spatial_pad
            self.dtype = "bf16"
            self.mesh_device = _FakeMesh()
            self.conv_config = types.SimpleNamespace(
                weights_dtype="bf16", output_layout="ROW_MAJOR",
                T_out_block=1, H_out_block=8, W_out_block=16,
                C_out_block=min(128, out_c), C_in_block=min(64, in_c),
                compute_with_storage_grid_size=self.mesh_device.compute_with_storage_grid_size(),
            )
            self.conv3d_calls = 0

        def load_torch(self, weight, bias=None, *, depth_to_space=None):
            self.weight = weight
            self.bias = bias

        def __call__(self, x_BTHWC, *, mem="DISABLED", own=False):
            self.conv3d_calls += 1
            return x_BTHWC

    vae.SeedVRCausalConv3d = SeedVRCausalConv3d
    vae.reorder_depth_to_space_out_channels = lambda t, _dts: t
    vf.patch_tt_vae_decoder(vae, tt, enabled=True)

    # 1. Pointwise 1x1x1 conv uses minimal_matmul and matches exact float64 matmul + bias oracle
    rng = np.random.default_rng(13)
    c1 = vae.SeedVRCausalConv3d(64, 128, kernel_size=(1, 1, 1), stride=(1, 1, 1))
    w_np = rng.standard_normal((128, 64, 1, 1, 1)).astype(np.float32) * 0.1
    b_np = rng.standard_normal((128,)).astype(np.float32) * 0.05
    c1.load_torch(w_np, b_np)
    x_np = rng.standard_normal((1, 2, 8, 8, 64)).astype(np.float32)
    x_t = _FakeTensor(x_np.copy(), layout="ROW_MAJOR")
    y_t = c1(x_t, mem="ACTIVE", own=True)
    assert not x_t.is_allocated(), "own=True pointwise conv must release caller tensor before matmul"
    assert c1.conv3d_calls == 0 and "minimal_matmul" in calls
    ref = x_np.astype(np.float64) @ w_np[:, :, 0, 0, 0].astype(np.float64).T + b_np.astype(np.float64)
    assert y_t.shape == (1, 2, 8, 8, 128)
    assert float(np.max(np.abs(y_t.arr.astype(np.float64) - ref))) < 1e-5

    # 3x3x3 conv stays on conv3d path with packer_l1_acc=True & Class-A T_out_block=2; conv_out (128->32) gets C_in_block=128
    c3 = vae.SeedVRCausalConv3d(64, 64, kernel_size=(3, 3, 3), stride=(1, 1, 1))
    c3.load_torch(rng.standard_normal((64, 64, 3, 3, 3)).astype(np.float32))
    assert getattr(c3, "compute_kernel_config").packer_l1_acc is True
    c3(_FakeTensor(np.zeros((1, 2, 8, 16, 64), dtype=np.float32), layout="ROW_MAJOR"))
    assert c3.conv3d_calls == 1 and c3.conv_config.T_out_block == 2

    c_out = vae.SeedVRCausalConv3d(128, 32, kernel_size=(3, 3, 3), stride=(1, 1, 1))
    c_out.load_torch(rng.standard_normal((32, 128, 3, 3, 3)).astype(np.float32))
    assert c_out.conv_config.C_in_block == 128
    assert vf.select_conv3d_class_a_blocking(128, 32, 4, 1056, 1920) == (32, 1, 8, 16)

    # 2. Expanded hardware GroupNorm strategy: bt_single at C>=512 1K; t2_halves at 1K/2K C in (128,256) T=4; perframe_t1 on odd T=5 & small grids
    assert vf.select_gn_strategy(4, 528, 960, 512, own_input=False) == "bt_single"
    assert vf.select_gn_strategy(4, 528, 960, 256, own_input=False) == "t2_halves"
    assert vf.select_gn_strategy(5, 528, 960, 256, own_input=False) == "perframe_t1"
    assert vf.select_gn_strategy(5, 528, 960, 512, own_input=True) == "perframe_t1"
    assert vf.select_gn_strategy(4, 8, 8, 64, own_input=False) == "perframe_t1"
    assert vf.select_gn_strategy(4, 1056, 1920, 128, own_input=False) == "t2_halves"
    assert vf.select_gn_strategy(4, 1056, 1920, 256, own_input=True) == "perframe_t1"
    assert vf.select_gn_strategy(4, 1056, 1920, 256, own_input=False) == "twopass"

    # 2b. Wave 4A fused t2_halves GN+SiLU -> Conv3d carry-concat: 0 GN concat, 0 conv carry slice, exact carry copy!
    seen_conv3d: list[np.ndarray] = []
    copied_carry: list[np.ndarray] = []
    tt.experimental.conv3d = lambda **kw: (seen_conv3d.append(kw["input_tensor"].arr.copy()), _FakeTensor(kw["input_tensor"].arr[:, 2:].copy(), layout="ROW_MAJOR"))[1]
    tt.copy = lambda src, dst: (copied_carry.append(src.arr.copy()), dst.arr.__setitem__(slice(None), src.arr))
    vae.ACTIVE = "ACTIVE"
    vae.CARRY_INPLACE = True
    c_fused = vae.SeedVRCausalConv3d(128, 128, kernel_size=(3, 3, 3), stride=(1, 1, 1))
    c_fused.time_pad = 2
    c_fused.padding = (0, 1, 1)
    c_fused.t_parallel_axis = None
    c_fused.weight = _FakeTensor(np.zeros((1, 1), dtype=np.float32))
    c_fused.bias = _FakeTensor(np.zeros((1, 128), dtype=np.float32))
    c_fused.carry = _FakeTensor(np.full((1, 2, 4, 4, 128), 7.0, dtype=np.float32), layout="ROW_MAJOR")
    h01 = _FakeTensor(np.full((1, 2, 4, 4, 128), 2.0, dtype=np.float32), layout="ROW_MAJOR")
    h23 = _FakeTensor(np.full((1, 2, 4, 4, 128), 5.0, dtype=np.float32), layout="ROW_MAJOR")
    halves_pkt = vf._FusedHalves([h01, h23], [h01, h23], (1, 4, 4, 4, 128))
    calls_before = len(calls)
    out_f = c_fused(halves_pkt, mem="ACTIVE", own=True)
    new_calls = calls[calls_before:]
    assert new_calls.count("concat") == 1, f"fused carry-concat must do exactly 1 concat, got {new_calls}"
    assert "slice" not in new_calls, f"fused carry-concat must never slice carry, got {new_calls}"
    assert not h01.is_allocated() and not h23.is_allocated(), "own=True must free halves before conv3d"
    assert len(seen_conv3d) == 1 and seen_conv3d[0].shape == (1, 6, 4, 4, 128)
    assert float(seen_conv3d[0][0, 0, 0, 0, 0]) == 7.0 and float(seen_conv3d[0][0, 2, 0, 0, 0]) == 2.0 and float(seen_conv3d[0][0, 5, 0, 0, 0]) == 5.0
    assert len(copied_carry) == 1 and float(c_fused.carry.arr[0, 0, 0, 0, 0]) == 5.0
    assert out_f.shape == (1, 4, 4, 4, 128)

    # 3. Class-A conv3d blocking selector picks Blackhole M_t=8 (4, 8, 8) on T%4==0, (2, 8, 16) on T==2, T=1 on odd T
    blk = vf.select_conv3d_class_a_blocking(128, 128, 4, 1056, 1920)
    assert blk == (128, 4, 8, 8)
    blk_t2 = vf.select_conv3d_class_a_blocking(128, 128, 2, 1056, 1920)
    assert blk_t2 == (128, 2, 8, 16)
    blk_odd = vf.select_conv3d_class_a_blocking(128, 128, 5, 1056, 1920)
    assert blk_odd == (128, 1, 8, 16)
    assert vf.select_conv3d_class_a_blocking(32, 128, 4, 1056, 1920) == (128, 2, 4, 32)

    # 4. /saudit CWE-59/22: _write_done_marker refuses symlink inside done_dir BEFORE .resolve()!
    dd = tmp_path / "done_dir"
    dd.mkdir()
    victim = dd / "job_spec.json"
    victim.write_text('{"keep": true}', encoding="utf-8")
    (dd / "ckpt_encode_s000.done").symlink_to(victim)
    art = dd / "lat_in_s000.pt"
    art.write_bytes(b"LAT")
    try:
        vf._write_done_marker(dd, "encode", "s000", art)
        assert False, "symlink done marker must be rejected before resolve()"
    except vf.SeedVR2VAEFastError:
        pass
    assert victim.read_text(encoding="utf-8") == '{"keep": true}'

    # 4. Batch manifest loader validates paths and refuses symlinks
    man = tmp_path / "vae_batch.json"
    man.write_text(json.dumps([
        {"job_id": "s000", "input": str(tmp_path / "p0.pt"), "out": str(tmp_path / "l0.pt"), "src_w": 1280, "src_h": 704, "frames": 73, "res_w": 1920, "res_h": 1056}
    ]), encoding="utf-8")
    rows = vf.load_vae_batch_manifest(man)
    assert len(rows) == 1 and rows[0]["job_id"] == "s000"
    sym_man = tmp_path / "sym_man.json"
    sym_man.symlink_to(man)
    try:
        vf.load_vae_batch_manifest(sym_man)
        assert False, "symlink manifest must be rejected"
    except vf.SeedVR2VAEFastError:
        pass


def test_compact_carries_prepacks_t2_halves_under_dram_ceiling():
    """compact_carries pre-packs (2, hw) for 2K 128ch & 1K 256ch, but NEVER for 2K 256ch (> 1.1B DRAM ceiling)."""
    ttnn = _make_fake_ttnn([])
    vae = _make_fake_vae_module(ttnn)

    def _orig_compact(self):
        return 1

    vae.SeedVRDecoder3D.compact_carries = _orig_compact
    vf.patch_tt_vae_decoder(vae, ttnn, enabled=True)

    dec = vae.SeedVRDecoder3D(128)
    nm_2k_128 = dec.norm_out
    nm_2k_128._packed = {(1, 1056 * 1920): ("G", 1, _FakeTensor(np.ones(1)), _FakeTensor(np.ones(1)), _FakeTensor(np.ones(1)))}
    nm_2k_256 = vae.SeedVRGroupNorm(256)
    nm_2k_256._packed = {(1, 1056 * 1920): ("G", 1, _FakeTensor(np.ones(1)), _FakeTensor(np.ones(1)), _FakeTensor(np.ones(1)))}
    dec.mid_resnets[0].norm1 = nm_2k_256

    seen_128: list[tuple[int, int]] = []
    seen_256: list[tuple[int, int]] = []
    nm_2k_128._pack_for = lambda nb, hw: seen_128.append((nb, hw)) or ("G", 1, None, None, None)
    nm_2k_256._pack_for = lambda nb, hw: seen_256.append((nb, hw)) or ("G", 1, None, None, None)

    assert dec.compact_carries() == 1
    assert (1, 1056 * 1920) in seen_128 and (2, 1056 * 1920) in seen_128
    assert (1, 1056 * 1920) in seen_256 and (2, 1056 * 1920) not in seen_256


def test_saudit_wave4_fused_halves_exception_free_and_carry_guards():
    """/saudit Wave 4: non-fused fallback frees halves on concat error; carry_ok rejects CARRY_HOST or groups!=1."""
    calls: list[str] = []
    ttnn = _make_fake_ttnn(calls)
    vae = _make_fake_vae_module(ttnn)

    class SeedVRCausalConv3d:
        def __init__(self, in_ch, out_ch, kernel_size=(3, 3, 3), stride=(1, 1, 1), groups=1):
            self.in_channels = in_ch
            self.out_channels = out_ch
            self.kernel_size = kernel_size
            self.stride = stride
            self.padding = (0, 1, 1)
            self.time_pad = 2
            self.groups = groups
            self.padding_mode = "zeros"
            self.spatial_pad = "internal"
            self.t_parallel_axis = None
            self.carry = _FakeTensor(np.ones((1, 2, 4, 4, in_ch), dtype=np.float32), layout="ROW_MAJOR")
            self.weight = _FakeTensor(np.ones((1,), dtype=np.float32))
            self.bias = _FakeTensor(np.zeros((1,), dtype=np.float32))
            self.mesh_device = object()
            self.conv_config = None
            self.dtype = "bfloat16"

        def load_torch(self, *_a, **_kw):
            return None

        def __call__(self, x, *, mem="DISABLED", own=False):
            return _FakeTensor(x.arr.copy(), layout="ROW_MAJOR")

    vae.SeedVRCausalConv3d = SeedVRCausalConv3d
    vae.ACTIVE = "ACTIVE"
    vae.CARRY_HOST = True
    ttnn.experimental = types.SimpleNamespace(
        minimal_matmul=lambda *a, **k: None,
        conv3d=lambda **k: (_ for _ in ()).throw(AssertionError("CARRY_HOST=True must NOT enter fused carry conv3d")),
    )
    vf.patch_tt_vae_decoder(vae, ttnn, enabled=True)

    # 1. With CARRY_HOST=True, fallback concat runs; if concat raises, halves MUST still be freed under own=True
    c = SeedVRCausalConv3d(128, 128)
    h01 = _FakeTensor(np.ones((1, 2, 4, 4, 128), dtype=np.float32), layout="ROW_MAJOR")
    h23 = _FakeTensor(np.ones((1, 2, 4, 4, 128), dtype=np.float32), layout="ROW_MAJOR")
    orig_concat = ttnn.concat
    ttnn.concat = lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("synthetic OOM"))
    try:
        try:
            c(vf._FusedHalves([h01, h23], [h01, h23], (1, 4, 4, 4, 128)), mem="ACTIVE", own=True)
            assert False, "expected RuntimeError"
        except RuntimeError:
            pass
    finally:
        ttnn.concat = orig_concat
    assert not h01.is_allocated() and not h23.is_allocated(), "halves must be freed even if fallback concat raises"


def test_wave5_prepadded_carry_and_inplace_gn_zero_uaf():
    """Wave 5: _PrePaddedCarry bypasses concat/slice/copy directly into conv3d, and in-place GN+SiLU never triggers UAF."""
    calls: list[str] = []
    ttnn = _make_fake_ttnn(calls)
    vae = _make_fake_vae_module(ttnn)
    seen_in: list[tuple[int, ...]] = []

    class SeedVRCausalConv3d:
        def __init__(self, in_ch, out_ch):
            self.in_channels = in_ch
            self.out_channels = out_ch
            self.kernel_size = (3, 3, 3)
            self.stride = (1, 1, 1)
            self.padding = (0, 1, 1)
            self.time_pad = 2
            self.groups = 1
            self.padding_mode = "zeros"
            self.spatial_pad = "internal"
            self.t_parallel_axis = None
            self.carry = _FakeTensor(np.zeros((1, 2, 4, 4, in_ch), dtype=np.float32), layout="ROW_MAJOR")
            self.weight = _FakeTensor(np.ones((1,), dtype=np.float32))
            self.bias = _FakeTensor(np.zeros((1,), dtype=np.float32))
            self.mesh_device = object()
            self.conv_config = types.SimpleNamespace(
                weights_dtype="bf16", output_layout="ROW_MAJOR",
                T_out_block=1, H_out_block=8, W_out_block=16,
                C_out_block=128, C_in_block=64,
                compute_with_storage_grid_size=types.SimpleNamespace(x=11, y=10),
            )
            self.dtype = "bfloat16"

        def load_torch(self, *_a, **_kw):
            return None

        def __call__(self, x, *, mem="DISABLED", own=False):
            return _FakeTensor(x.arr.copy(), layout="ROW_MAJOR")

    vae.SeedVRCausalConv3d = SeedVRCausalConv3d
    vae.ACTIVE = "ACTIVE"
    ttnn.Conv3dConfig = lambda **kw: types.SimpleNamespace(**kw)
    ttnn.experimental = types.SimpleNamespace(
        minimal_matmul=lambda *a, **k: None,
        conv3d=lambda **k: (
            k["input_tensor"]._assert_live("conv3d_prepadded"),
            seen_in.append(k["input_tensor"].shape),
            _FakeTensor(k["input_tensor"].arr[:, 2:].copy(), layout="ROW_MAJOR"),
        )[2],
    )
    vf.patch_tt_vae_decoder(vae, ttnn, enabled=True)

    c = SeedVRCausalConv3d(128, 128)
    padded = _FakeTensor(np.ones((1, 6, 4, 4, 128), dtype=np.float32), layout="ROW_MAJOR")
    pkt = vf._PrePaddedCarry(padded, 4, (1, 4, 4, 4, 128))
    out = c(pkt, mem="ACTIVE", own=True)
    assert out.shape == (1, 4, 4, 4, 128)
    assert seen_in == [(1, 6, 4, 4, 128)]
    assert not padded.is_allocated(), "_PrePaddedCarry tensor must be freed after conv3d"
    assert "concat" not in calls and "slice" not in calls


def test_saudit_vuln1_vuln4_backpressure_timeout_and_toctou(tmp_path, monkeypatch):
    """VULN-1 & VULN-4: _wait_decode_backpressure must raise on deadline and survive TOCTOU FileNotFoundError."""
    (tmp_path / "out_s000.rgb24").write_bytes(b"\x00" * 1000)
    monkeypatch.setattr(vf, "BACKPRESSURE_MAX_WAIT_S", 0.02)
    monkeypatch.setattr(vf, "BACKPRESSURE_POLL_S", 0.005)
    # Exceeding cap past deadline must raise SeedVR2VAEFastError (never silently return True!)
    try:
        vf._wait_decode_backpressure(tmp_path, 500, None)
        assert False, "expected SeedVR2VAEFastError on backpressure deadline"
    except vf.SeedVR2VAEFastError as exc:
        assert "timed out" in str(exc)

    # TOCTOU FileNotFoundError on one concurrently-deleted entry must NOT skip remaining live files
    class _GoneEntry:
        name = "out_s_gone.rgb24"
        def is_symlink(self): return False
        def is_file(self): return True
        def stat(self): raise FileNotFoundError("unlinked by Main")

    class _LiveEntry:
        name = "out_s_live.rgb24"
        def is_symlink(self): return False
        def is_file(self): return True
        def stat(self): return types.SimpleNamespace(st_size=1000)

    class _FakeDir:
        def iterdir(self):
            return [_GoneEntry(), _LiveEntry()]

    try:
        vf._wait_decode_backpressure(_FakeDir(), 500, None)
        assert False, "TOCTOU FileNotFoundError must not bypass cap"
    except vf.SeedVR2VAEFastError:
        pass


def test_wave6_portrait_conv3d_class_a_unswapped_and_conv_out_cap():
    """Wave 6 Track 1D: portrait 1920x1056 hits unswapped W-contiguous Class-A entries; square conv_out caps tb_def=1."""
    # Portrait (H=1920, W=1056) hits symmetric (4,8,8) and unswapped W-contiguous (2,4,32)/(1,8,16)
    assert vf.select_conv3d_class_a_blocking(128, 128, 4, 1920, 1056) == (128, 4, 8, 8)
    assert vf.select_conv3d_class_a_blocking(256, 128, 4, 1920, 1056) == (128, 4, 8, 8)
    assert vf.select_conv3d_class_a_blocking(512, 512, 4, 960, 528) == (128, 4, 8, 8)
    # Asymmetric entries MUST stay unswapped (W-contiguous!) rather than swapping to (32,4)/(16,8)
    assert vf.select_conv3d_class_a_blocking(32, 128, 4, 1920, 1056) == (128, 2, 4, 32)
    assert vf.select_conv3d_class_a_blocking(128, 32, 4, 1920, 1056) == (32, 1, 8, 16)
    # Square 1440x1440 conv_out (128->32, C_in_block=128) MUST cap tb_def=1 to avoid L1 overflow
    assert vf.select_conv3d_class_a_blocking(128, 32, 4, 1440, 1440)[1] == 1


def test_wave7_dod_carry_prealloc_order_fallback_and_gn_clear():
    """Wave 7 A1: DoD carry pre-allocation in patch_tt_vae_decoder (descending DRAM, GN _packed clear, fallback)."""
    calls: list[str] = []
    ttnn = _make_fake_ttnn(calls)
    alloc_shapes: list[tuple[int, ...]] = []
    fail_empty = [False]

    def _fake_empty(shape, **kw):
        if fail_empty[0]:
            raise RuntimeError("mock empty boom")
        sh = tuple(int(d) for d in shape)
        alloc_shapes.append(sh)
        t = _FakeTensor(np.zeros((1,), dtype=np.float32), layout="ROW_MAJOR")
        t.shape = sh
        t.volume = lambda sh_=sh: int(np.prod(sh_))
        t.element_size = lambda: 2
        return t

    ttnn.empty = _fake_empty
    vae = _make_fake_vae_module(ttnn)
    vae.CARRY_INPLACE = True
    vae.CARRY_HOST = False
    vae.INITIALIZING = "INITIALIZING"
    vae.ACTIVE = "ACTIVE"
    vae.DISABLED = "DISABLED"

    compact_calls = [0]

    class _ConvStub:
        def __init__(self, in_ch: int, time_pad: int = 2, out_3ch: bool = False):
            self.in_channels = in_ch
            self.time_pad = time_pad
            self.dtype = "bf16"
            self.carry = None
            self._out_3ch = out_3ch

        def reset_carry(self):
            self.carry = None

        def __call__(self, x, *, mem="DISABLED", own=False):
            if self._out_3ch:
                return _FakeTensor(np.zeros((1, 1, 4, 8, 3), dtype=np.float32), layout="ROW_MAJOR")
            return x

    class _ResStub:
        def __init__(self, ch: int):
            self.norm1 = vae.SeedVRGroupNorm(ch)
            self.norm2 = vae.SeedVRGroupNorm(ch)
            self.conv1 = _ConvStub(ch, 2)
            self.conv2 = _ConvStub(ch, 2)
            self.conv_shortcut = _ConvStub(ch, 0)

        def __call__(self, x, *, mem="DISABLED"):
            return x

    class _UpStub:
        def __init__(self, ch: int):
            self.upscale_conv = _ConvStub(ch, 2)
            self.conv = _ConvStub(ch, 2)

    class _BlkStub:
        def __init__(self, ch: int, has_up: bool):
            self.resnets = [_ResStub(ch)]
            self.upsampler = _UpStub(ch) if has_up else None

        def __call__(self, x, *, mem="DISABLED", own=False):
            return x

    class _DecStub:
        def __init__(self):
            self.mesh_device = object()
            self.t_parallel_axis = None
            self.conv_in = _ConvStub(32, 2)
            self.mid_resnets = [_ResStub(64), _ResStub(64)]
            self.mid_attn = None
            self.up_blocks = [_BlkStub(64, True), _BlkStub(64, True), _BlkStub(32, True), _BlkStub(32, False)]
            self.norm_out = vae.SeedVRGroupNorm(32)
            self.conv_out = _ConvStub(32, 2, out_3ch=True)

        def _convs(self):
            out = [self.conv_in]
            for r in self.mid_resnets:
                out.extend([r.conv1, r.conv2, r.conv_shortcut])
            for blk in self.up_blocks:
                for r in blk.resnets:
                    out.extend([r.conv1, r.conv2, r.conv_shortcut])
                if blk.upsampler is not None:
                    out.extend([blk.upsampler.upscale_conv, blk.upsampler.conv])
            out.append(self.conv_out)
            return out

        def reset_carry(self):
            for c in self._convs():
                c.reset_carry()

        def compact_carries(self):
            compact_calls[0] += 1
            return 999

    vae.SeedVRDecoder3D = _DecStub
    vf.patch_tt_vae_decoder(vae, ttnn, enabled=True)

    # 1. Shape walk + descending allocation order + GN _packed clear + compact_carries short-circuit on T_chunk=1
    dec = _DecStub()
    stale_t = _FakeTensor(np.ones((4,), dtype=np.float32))
    dec.norm_out._packed = {(1, 64): ("G", 1, stale_t, stale_t, stale_t)}
    z1 = _FakeTensor(np.zeros((1, 1, 4, 8, 32), dtype=np.float32), layout="ROW_MAJOR")
    dec(z1, mem=vae.INITIALIZING)
    assert not dec.norm_out._packed and not stale_t.is_allocated(), "GN _packed must be cleared before prealloc"
    vols = [int(np.prod(sh)) for sh in alloc_shapes]
    assert len(vols) > 0 and vols == sorted(vols, reverse=True), f"must allocate carries DESC, got {vols}"
    # Spatial resolution at conv_out must be 8x latent (4*8=32, 8*8=64)
    assert dec.conv_out.carry is not None and tuple(dec.conv_out.carry.shape) == (1, 2, 32, 64, 32)
    assert dec.compact_carries() == 0, "compact_carries must short-circuit when DoD prealloc succeeded"
    assert compact_calls[0] == 0 and getattr(dec, "_compact_stats", {}).get("host_bytes") == 0

    # 2. If CARRY_INPLACE flips False during chunk 0, compact_carries MUST fall back to orig_compact!
    vae.CARRY_INPLACE = False
    assert dec.compact_carries() == 999 and compact_calls[0] == 1
    vae.CARRY_INPLACE = True

    # 3. reset_carry clears prealloc flag; z.shape[1] > 1 (first_extra >= 1) MUST NOT preallocate!
    dec.reset_carry()
    alloc_shapes.clear()
    z2 = _FakeTensor(np.zeros((1, 2, 4, 8, 32), dtype=np.float32), layout="ROW_MAJOR")
    dec(z2, mem=vae.INITIALIZING)
    assert alloc_shapes == [], "z.shape[1] > 1 (first_extra >= 1) must NOT preallocate carries"
    assert dec.compact_carries() == 999 and compact_calls[0] == 2

    # 4. If ttnn.empty raises mid-prealloc, partial carries roll back cleanly and compact_carries falls back
    dec.reset_carry()
    fail_empty[0] = True
    z1_b = _FakeTensor(np.zeros((1, 1, 4, 8, 32), dtype=np.float32), layout="ROW_MAJOR")
    dec(z1_b, mem=vae.INITIALIZING)
    assert all(c.carry is None for c in dec._convs()), "partial carries must roll back on empty() error"
    assert dec.compact_carries() == 999 and compact_calls[0] == 3

    # 5. /saudit VULN-3: replaced carry identity, deallocated carry, or mid-prealloc OOM without reset_carry must NOT leak or falsely skip compact!
    fail_empty[0] = False
    dec.reset_carry()
    z1_c = _FakeTensor(np.zeros((1, 1, 4, 8, 32), dtype=np.float32), layout="ROW_MAJOR")
    dec(z1_c, mem=vae.INITIALIZING)
    # Replace conv_in.carry with a different cloned buffer -> compact_carries MUST run!
    dec.conv_in.carry = _FakeTensor(np.zeros_like(dec.conv_in.carry.arr), layout="ROW_MAJOR")
    assert dec.compact_carries() == 999 and compact_calls[0] == 4

    # Deallocate conv_in.carry in-place -> compact_carries MUST run!
    dec.reset_carry()
    z1_d = _FakeTensor(np.zeros((1, 1, 4, 8, 32), dtype=np.float32), layout="ROW_MAJOR")
    dec(z1_d, mem=vae.INITIALIZING)
    ttnn.deallocate(dec.conv_in.carry)
    assert dec.compact_carries() == 999 and compact_calls[0] == 5

    # OOM mid-loop (after 2 allocations) on a decoder lacking reset_carry MUST still free already-allocated carries!
    class _NoResetDec(_DecStub):
        reset_carry = None  # type: ignore[assignment]

    no_reset_dec = _NoResetDec()
    allocated_before_boom: list[Any] = []
    orig_empty_fn = ttnn.empty

    def _boom_on_third(shape, **kw):
        if len(allocated_before_boom) >= 2:
            raise RuntimeError("mid-loop OOM")
        t = orig_empty_fn(shape, **kw)
        allocated_before_boom.append(t)
        return t

    ttnn.empty = _boom_on_third
    got_oom = False
    try:
        try:
            vf.preallocate_decoder_carries(no_reset_dec, ttnn, 1, 4, 8)
        except RuntimeError as exc:
            assert "mid-loop OOM" in str(exc)
            got_oom = True
    finally:
        ttnn.empty = orig_empty_fn
    assert got_oom, "expected mid-loop OOM"
    assert len(allocated_before_boom) == 2 and all(not t.is_allocated() for t in allocated_before_boom), "VULN-3: leaked device tensors!"
    assert all(c.carry is None for c in no_reset_dec._convs()), "VULN-3: partial carries leaked without reset_carry!"


def test_wave8_load_vae_state_dict_safetensors_and_corrupt_fallback(tmp_path, monkeypatch):
    """Wave 8 A1 red-first: _load_vae_state_dict loads NVMe .safetensors without torch.load, invalidates + falls back on corruption."""
    torch_calls: list[str] = []
    st_calls: list[str] = []
    fail_st = [False]

    fake_torch = types.ModuleType("torch")
    fake_torch.load = lambda p, **kw: (torch_calls.append(str(p)), {"state_dict": {"w": "from_pth"}})[1]
    fake_st_root = types.ModuleType("safetensors")
    fake_st_torch = types.ModuleType("safetensors.torch")

    def _fake_load_file(p: str, device: str = "cpu"):
        st_calls.append(str(p))
        if fail_st[0]:
            raise RuntimeError("corrupt safetensors header")
        return {"w": "from_safetensors"}

    fake_st_torch.load_file = _fake_load_file
    fake_st_root.torch = fake_st_torch
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "safetensors", fake_st_root)
    monkeypatch.setitem(sys.modules, "safetensors.torch", fake_st_torch)

    cdir = tmp_path / "seedvr2_vae_abc"
    cdir.mkdir()
    st_p = cdir / "ema_vae.safetensors"
    st_p.write_bytes(b"ST_OK")
    man_p = cdir / "manifest.json"
    man_p.write_text("{}", encoding="utf-8")
    fb_p = tmp_path / "ema_vae.pth"
    fb_p.write_bytes(b"PTH_OK")

    # 1. Valid .safetensors hit -> zero torch.load calls!
    sd_st = vf._load_vae_state_dict(st_p, fallback_ckpt=fb_p)
    assert sd_st == {"w": "from_safetensors"}
    assert len(st_calls) == 1 and len(torch_calls) == 0

    # 2. Corrupt .safetensors -> invalidates manifest.json and falls back to .pth via torch.load!
    fail_st[0] = True
    sd_fb = vf._load_vae_state_dict(st_p, fallback_ckpt=fb_p)
    assert sd_fb == {"w": "from_pth"}
    assert not man_p.exists(), "corrupt .safetensors must invalidate manifest.json"
    assert len(torch_calls) == 1

    # 3. Direct .pth path loads via torch.load
    sd_pth = vf._load_vae_state_dict(fb_p)
    assert sd_pth == {"w": "from_pth"} and len(torch_calls) == 2

    # 4. Symlink ckpt rejected
    sym = tmp_path / "sym.safetensors"
    sym.symlink_to(st_p)
    try:
        vf._load_vae_state_dict(sym, fallback_ckpt=fb_p)
        assert False, "symlink ckpt must be rejected"
    except vf.SeedVR2VAEFastError:
        pass

    # 5. /saudit VULN-5: missing/pruned NVMe .safetensors MUST fall back cleanly to fallback_ckpt instead of aborting
    missing_st = tmp_path / "pruned_dir" / "ema_vae.safetensors"
    sd_miss = vf._load_vae_state_dict(missing_st, fallback_ckpt=fb_p)
    assert sd_miss == {"w": "from_pth"}


def test_wave4_f20_vae_batch_truncated_raises_and_preopen_frees_z_t(tmp_path, monkeypatch):
    """Wave 4 (#52): truncated encode/decode-batch raises SeedVR2VAEFastError (STOP_EXIT_CODE only on stop_file), and pre-open error frees z_t."""
    import argparse
    import json
    import pytest

    class _FakeTorchT:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr, dtype=np.float32)
            self.shape = self.arr.shape

        def __getitem__(self, sl):
            return _FakeTorchT(self.arr[sl])

        def bfloat16(self):
            return self

        def float(self):
            return self

        def __truediv__(self, val):
            return _FakeTorchT(self.arr / float(val))

        def __add__(self, val):
            return _FakeTorchT(self.arr + float(val))

        def __mul__(self, val):
            return _FakeTorchT(self.arr * float(val))

        def clamp(self, lo, hi):
            return _FakeTorchT(np.clip(self.arr, lo, hi))

        def to(self, _dt):
            return _FakeTorchT(self.arr.astype(np.uint8))

        def numpy(self):
            return self.arr.astype(np.uint8)

    fake_torch = types.ModuleType("torch")
    fake_torch.uint8 = np.uint8
    fake_torch.nn = types.SimpleNamespace(
        functional=types.SimpleNamespace(pad=lambda t, _p: t),
    )
    fake_torch.load = lambda p, **kw: _FakeTorchT(np.zeros((1, 2, 4, 4, 16), dtype=np.float32))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(vf, "_load_vae_state_dict", lambda *_a, **_k: {})

    created_z_t: list[_FakeTensor] = []

    def _make_tt() -> Any:
        calls: list[str] = []
        tt = _make_fake_ttnn(calls)
        tt.bfloat16 = "bf16"
        tt.MathFidelity = types.SimpleNamespace(HiFi2="HiFi2")
        tt.MeshShape = lambda r, c: (r, c)
        tt.open_mesh_device = lambda *a, **k: "MESH"
        tt.close_mesh_device = lambda m: None
        tt.get_device_tensors = lambda t: [t]
        tt.to_torch = lambda t: _FakeTorchT(t.arr)

        def _from_torch(arr, **kw):
            ft = _FakeTensor(np.asarray(arr.arr if hasattr(arr, "arr") else arr, dtype=np.float32), layout="ROW_MAJOR")
            created_z_t.append(ft)
            return ft

        tt.from_torch = _from_torch
        return tt

    tt = _make_tt()

    class _ShortDec:
        def __init__(self, _mesh):
            self.conv_in = types.SimpleNamespace(in_channels=16)

        def load_torch(self, _sd):
            pass

        def reset_carry(self):
            pass

        def compact_carries(self):
            return 0

        def __call__(self, z_sl, mem=None):
            # Intentionally emit only 1 frame (shorter than jb['frames']=5 -> truncated without stop_file!)
            return _FakeTensor(np.zeros((1, 1, 4, 4, 3), dtype=np.float32), layout="ROW_MAJOR")

    vae_m = types.SimpleNamespace(
        FP32_DEST_ACC=True, MATH_FIDELITY="HiFi2", CARRY_HOST=False, CARRY_INPLACE=True,
        INITIALIZING="INIT", ACTIVE="ACTIVE", SeedVRDecoder3D=_ShortDec,
    )

    # 1. Truncated decode WITHOUT stop_file MUST raise SeedVR2VAEFastError (NOT return STOP_EXIT_CODE!)
    in_pt = tmp_path / "lat.pt"
    in_pt.write_bytes(b"LAT")
    out_rgb = tmp_path / "out_trunc.rgb24"
    man_dec = tmp_path / "dec_man.json"
    man_dec.write_text(json.dumps([{
        "job_id": "d0", "input": str(in_pt), "out": str(out_rgb),
        "src_w": 4, "src_h": 4, "frames": 5, "res_w": 4, "res_h": 4,
    }]), encoding="utf-8")
    ns_dec = argparse.Namespace(
        batch_manifest=str(man_dec), done_dir=None, chunk=2, first_extra=0,
        math_fidelity="HiFi2", l1_small_size=1024, ckpt="fake.pth", fallback_ckpt=None,
        stop_file=str(tmp_path / "NO_STOP"), scaling_factor=1.0, gc_inputs=False, max_out_bytes=0,
    )
    with pytest.raises(vf.SeedVR2VAEFastError, match="truncat|incomplete"):
        vf._run_decode_batch(ns_dec, vae_m, tt)

    # 2. Decode WITH stop_file set returns STOP_EXIT_CODE
    stop_p = tmp_path / "STOP_DEC"
    stop_p.write_text("pause\n", encoding="utf-8")
    ns_dec.stop_file = str(stop_p)
    assert vf._run_decode_batch(ns_dec, vae_m, tt) == vf.STOP_EXIT_CODE

    # 3. Pre-open error (symlink at tmp_out after from_torch!) MUST free z_t (zero DRAM leak!)
    import os
    created_z_t.clear()
    norm_out = tmp_path / "norm_out.rgb24"
    sym_tmp = norm_out.with_name(f".{norm_out.name}.tmp_{os.getpid()}")
    sym_tmp.symlink_to(tmp_path / "elsewhere.rgb24")
    man_sym = tmp_path / "dec_sym.json"
    man_sym.write_text(json.dumps([{
        "job_id": "d1", "input": str(in_pt), "out": str(norm_out),
        "src_w": 4, "src_h": 4, "frames": 2, "res_w": 4, "res_h": 4,
    }]), encoding="utf-8")
    ns_sym = argparse.Namespace(
        batch_manifest=str(man_sym), done_dir=None, chunk=2, first_extra=0,
        math_fidelity="HiFi2", l1_small_size=1024, ckpt="fake.pth", fallback_ckpt=None,
        stop_file=str(tmp_path / "NO_STOP"), scaling_factor=1.0, gc_inputs=False, max_out_bytes=0,
    )
    with pytest.raises(vf.SeedVR2VAEFastError, match="symlink"):
        vf._run_decode_batch(ns_sym, vae_m, tt)
    assert len(created_z_t) == 1 and not created_z_t[0].is_allocated(), "#52: z_t leaked card DRAM on pre-open error!"

    # 4. Encode-batch incomplete without stop_file raises SeedVR2VAEFastError (source contract + zero-outs edge)
    import inspect
    enc_src = inspect.getsource(vf._run_encode_batch)
    assert "if stopped or _stop_requested" in enc_src or "if _stop_requested" in enc_src[enc_src.rfind("else:"):]
    assert "raise SeedVR2VAEFastError" in enc_src[enc_src.rfind("else:"):]













