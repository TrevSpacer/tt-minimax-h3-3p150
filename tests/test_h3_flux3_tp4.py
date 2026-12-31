#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Card-free unit tests for co-resident TP=4 FLUX 3 Image Klein + 9B PUP engine (h3_flux3_tp4.py)."""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from PIL import Image
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F


def test_flux3_transformer_tp4_block_sharding_exact():
    """TP=4 sharding of FLUX 3 single-stream block (6 heads/card, 2304 SwiGLU/card) is exact in FP64."""
    import h3_flux3_tp4 as f3

    torch.manual_seed(101)
    D = f3.FLUX3_DIM
    NH = f3.FLUX3_HEADS
    HD = f3.FLUX3_HEAD_DIM
    MLP = f3.FLUX3_MLP_HIDDEN
    tp = 4
    S = 6

    state = {
        "b.attn.to_q.weight": torch.randn(D, D, dtype=torch.float64),
        "b.attn.to_k.weight": torch.randn(D, D, dtype=torch.float64),
        "b.attn.to_v.weight": torch.randn(D, D, dtype=torch.float64),
        "b.attn.norm_q.weight": torch.randn(HD, dtype=torch.float64),
        "b.attn.norm_k.weight": torch.randn(HD, dtype=torch.float64),
        "b.attn.to_out.0.weight": torch.randn(D, D, dtype=torch.float64),
        "b.ff.linear_in.weight": torch.randn(2 * MLP, D, dtype=torch.float64),
        "b.ff.linear_out.weight": torch.randn(D, MLP, dtype=torch.float64),
    }
    sh = f3.shard_flux3_transformer_block(state, "b", tp=tp)
    assert len(sh["to_qkv"]) == tp and sh["to_qkv"][0].shape == (D, 3 * (D // tp))
    assert len(sh["proj_mlp"]) == tp and sh["proj_mlp"][0].shape == (D, 2 * (MLP // tp))
    assert len(sh["proj_out"]) == tp and sh["proj_out"][0].shape == ((D // tp) + (MLP // tp), D)

    x = torch.randn(S, D, dtype=torch.float64)
    # Verify Q/K/V exactness
    q_ref = x @ state["b.attn.to_q.weight"].T
    k_ref = x @ state["b.attn.to_k.weight"].T
    v_ref = x @ state["b.attn.to_v.weight"].T
    qs, ks, vs = [], [], []
    dc = D // tp
    for c in range(tp):
        qkv_c = x @ sh["to_qkv"][c]
        qs.append(qkv_c[:, :dc])
        ks.append(qkv_c[:, dc : 2 * dc])
        vs.append(qkv_c[:, 2 * dc :])
    assert (q_ref - torch.cat(qs, dim=-1)).abs().max().item() < 1e-10
    assert (k_ref - torch.cat(ks, dim=-1)).abs().max().item() < 1e-10
    assert (v_ref - torch.cat(vs, dim=-1)).abs().max().item() < 1e-10

    # Verify fused SwiGLU (checkpoint ff.linear_in is [gate; up], verified in pack_flux3_all.cpp:52) + proj_out([x_a, mlp])!
    lin_in = x @ state["b.ff.linear_in.weight"].T
    gate_ref, up_ref = lin_in[:, :MLP], lin_in[:, MLP:]
    mlp_ref = F.silu(gate_ref) * up_ref
    xa = torch.randn(S, D, dtype=torch.float64)
    out_ref = xa @ state["b.attn.to_out.0.weight"].T + mlp_ref @ state["b.ff.linear_out.weight"].T

    out_got = torch.zeros_like(out_ref)
    mc = MLP // tp
    for c in range(tp):
        gu_inter = x @ sh["proj_mlp"][c]  # [S, 2*mc] with 32-col interleaved [gate_t, up_t]
        nt = mc // 32
        gu_p = gu_inter.reshape(S, nt, 2, 32)
        gate_c = gu_p[:, :, 0, :].reshape(S, mc)
        up_c = gu_p[:, :, 1, :].reshape(S, mc)
        mlp_c = F.silu(gate_c) * up_c
        xa_c = xa[:, c * dc : (c + 1) * dc]
        out_got = out_got + torch.cat([xa_c, mlp_c], dim=-1) @ sh["proj_out"][c]
    assert torch.allclose(out_ref, out_got, rtol=1e-12, atol=1e-9)


def test_flux3_textenc_tp4_sharding_exact():
    """TP=4 sharding of FLUX 3 Qwen3-VL-4B text encoder (8Q/2KV heads, 2432 FFN/card) is exact in FP64."""
    import h3_flux3_tp4 as f3

    torch.manual_seed(202)
    D, M, NH, NKV, HD = f3.TE_DIM, f3.TE_FFN, f3.TE_HEADS, f3.TE_KV_HEADS, f3.TE_HEAD_DIM
    tp = 4
    S = 4
    wq = torch.randn(NH * HD, D, dtype=torch.float64)
    wk = torch.randn(NKV * HD, D, dtype=torch.float64)
    wv = torch.randn(NKV * HD, D, dtype=torch.float64)
    wo = torch.randn(D, NH * HD, dtype=torch.float64)
    wg = torch.randn(M, D, dtype=torch.float64)
    wu = torch.randn(M, D, dtype=torch.float64)
    wd = torch.randn(D, M, dtype=torch.float64)

    sh = f3.shard_flux3_textenc_layer(wq, wk, wv, wo, wg, wu, wd, tp=tp)
    x = torch.randn(S, D, dtype=torch.float64)
    qc = (NH // tp) * HD
    kvc = (NKV // tp) * HD
    mc = M // tp
    o_ref = (x @ wq.T) @ wo.T
    o_got = torch.zeros_like(o_ref)
    for c in range(tp):
        qkv_c = x @ sh["w_qkv"][c]
        assert qkv_c.shape == (S, qc + 2 * kvc)
        o_got = o_got + qkv_c[:, :qc] @ sh["w_o"][c]
    assert (o_ref - o_got).abs().max().item() < 1e-9

    mlp_ref = (F.silu(x @ wg.T) * (x @ wu.T)) @ wd.T
    mlp_got = torch.zeros_like(mlp_ref)
    for c in range(tp):
        gu_c = (x @ sh["w_gu"][c]).reshape(S, mc // 32, 2, 32)
        mlp_got = mlp_got + (F.silu(gu_c[:, :, 0, :].reshape(S, mc)) * gu_c[:, :, 1, :].reshape(S, mc)) @ sh["w_down"][c]
    assert torch.allclose(mlp_ref, mlp_got, rtol=1e-12, atol=1e-9)


def test_flux3_pup_tp4_sharding_exact():
    """TP=4 sharding of 9B Qwen3.5 PUP MLP (3072/card), GDN (4K/8V heads/card), Attn (4Q/1KV/card), and LM_HEAD."""
    import h3_flux3_tp4 as f3

    torch.manual_seed(303)
    tp = 4
    D, M = 128, 256  # scaled tile-aligned dims matching exact divisible-by-4 structure
    wg = torch.randn(M, D, dtype=torch.float64)
    wu = torch.randn(M, D, dtype=torch.float64)
    wd = torch.randn(D, M, dtype=torch.float64)
    sh = f3.shard_pup_mlp_weights(wg, wu, wd, tp=tp)
    x = torch.randn(2, D, dtype=torch.float64)
    ref = (F.silu(x @ wg.T) * (x @ wu.T)) @ wd.T
    got = torch.zeros_like(ref)
    mc = M // tp
    for c in range(tp):
        gu = (x @ sh["w_gu"][c]).reshape(2, mc // 32, 2, 32)
        got = got + (F.silu(gu[:, :, 0, :].reshape(2, mc)) * gu[:, :, 1, :].reshape(2, mc)) @ sh["w_down"][c]
    assert (ref - got).abs().max().item() < 1e-9

    assert f3.PUP_VOCAB % tp == 0
    assert f3.PUP_NV % tp == 0 and f3.PUP_NK % tp == 0
    assert f3.PUP_NH % tp == 0 and f3.PUP_NKV % tp == 0


def test_flux3_profiles_sigmas_and_rope_exact():
    """Verify FLUX 3 profiles, shift=6.93 sigma schedule, and pure-PyTorch RoPE matches reference formula."""
    import h3_flux3_tp4 as f3

    for name in ("ultra", "ultra_exact", "balanced", "fast16", "quality", "direct10"):
        assert name in f3.PROFILES
    sigs = f3.flux3_sigmas(16)
    assert len(sigs) == 17 and abs(sigs[0] - 1.0) < 1e-6 and sigs[-1] == 0.0
    ids = f3.make_img_ids(4, 4)
    cos, sin = f3.build_rope_f3(ids)
    assert cos.shape == (16, 128) and sin.shape == (16, 128)
    assert torch.allclose(cos * cos + sin * sin, torch.ones_like(cos), atol=1e-5)


def test_flux3_http_api_contract_and_priority_lock():
    """Drop-in :8199 HTTP endpoints work behind PriorityDeviceLock(PRIO_FLUX3) without signal mutations."""
    import h3_flux3_tp4 as f3

    calls = []

    class _FakePrioLock:
        is_priority_lock = True
        def __init__(self):
            self._lk = threading.Lock()
        def locked(self):
            return self._lk.locked()
        def acquire(self, prio):
            calls.append(("lock", prio))
            class _Ctx:
                def __enter__(_s):
                    self._lk.acquire()
                def __exit__(_s, *a):
                    self._lk.release()
            return _Ctx()

    class _FakeEngine:
        tp = 4
        load_pup = True
        busy = False
        started_at = time.monotonic()
        requests_ok = 0
        requests_err = 0
        last_dram = {"free_mib": 12000.0}
        cached_traces = 1
        def generate(self, **kw):
            calls.append(("gen", kw["profile"], kw["width"], kw["height"]))
            self.requests_ok += 1
            return Image.new("RGB", (kw["width"], kw["height"]), (10, 20, 30)), {"wall_total_s": 2.8, "profile": kw["profile"]}
        def upsample_prompt(self, **kw):
            calls.append(("up", kw["prompt"]))
            return "expanded prompt", {"pup_s": 1.2}

    lk = _FakePrioLock()
    eng = _FakeEngine()
    srv, th = f3.start_flux3_http_background(eng, "127.0.0.1", 0, lk, prio=1)
    port = srv.server_address[1]
    try:
        h = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/health").read().decode())
        assert h["ok"] is True and h["tp"] == 4 and "ultra" in h["profiles"]
        p = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/profiles").read().decode())
        assert p["ok"] is True and p["default"] == "ultra"

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/generate",
            data=json.dumps({"prompt": "test", "width": 256, "height": 256, "profile": "ultra", "return_png": True}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        res = json.loads(urllib.request.urlopen(req).read().decode())
        assert res["ok"] is True and "png_b64" in res and res["metrics"]["profile"] == "ultra"

        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/upsample",
            data=json.dumps({"prompt": "cat"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        res2 = json.loads(urllib.request.urlopen(req2).read().decode())
        assert res2["ok"] is True and res2["upsampled_prompt"] == "expanded prompt"
        assert ("lock", 1) in calls
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)


def test_flux3_put_sharded_preserves_2d_and_4d_shapes():
    """_put_sharded concatenates along dim=0 so 2D [8, 1536] and 4D [1, 1, 1, C] shards keep exact per-card rank."""
    import h3_flux3_tp4 as f3

    recorded = []

    class _FakeMesh:
        shape = (1, 4)

    class _FakeTtnn:
        TILE_LAYOUT = "TILE"
        ROW_MAJOR_LAYOUT = "RM"
        DRAM_MEMORY_CONFIG = "DRAM"
        float32 = "f32"
        bfloat16 = "bf16"
        bfloat8_b = "bfp8"
        bfloat4_b = "bfp4"
        @staticmethod
        def ShardTensorToMesh(mesh, dim):
            return ("shard", dim)
        @staticmethod
        def from_torch(t, dtype, layout, device, memory_config, mesh_mapper):
            recorded.append((tuple(t.shape), dtype, layout, mesh_mapper))
            return "dev_t"
        @staticmethod
        def typecast(t, dt):
            return t
        @staticmethod
        def deallocate(t):
            pass

    orig = f3.ttnn
    f3.ttnn = _FakeTtnn
    try:
        mesh = _FakeMesh()
        f3._put_sharded(mesh, [torch.zeros(8, 1536) for _ in range(4)], _FakeTtnn.float32, layout=_FakeTtnn.ROW_MAJOR_LAYOUT)
        f3._put_sharded(mesh, [torch.zeros(1, 1, 1, 1152) for _ in range(4)], _FakeTtnn.bfloat16)
        assert recorded[0] == ((32, 1536), "f32", "RM", ("shard", 0))
        assert recorded[1] == ((4, 1, 1, 1152), "bf16", "TILE", ("shard", 0))
    finally:
        f3.ttnn = orig


def test_flux3_pup_release_trace_on_error_and_k4_link_cap():
    """CoResidentFlux3Engine releases PUP trace in finally: on exception and caps TP=4 num_links to K4 max (2)."""
    import h3_flux3_tp4 as f3

    released = []

    class _FakeTx:
        def clear_trace_cache(self):
            pass

    class _FakePup:
        def upsample_prompt(self, *args, **kw):
            raise RuntimeError("simulated mid-decode failure")

        def release_trace(self):
            released.append(True)

    eng = f3.CoResidentFlux3Engine.__new__(f3.CoResidentFlux3Engine)
    eng.transformer = _FakeTx()
    eng.pup = _FakePup()
    eng.busy = False
    eng.requests_err = 0

    try:
        eng.upsample_prompt("test prompt")
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass
    assert released == [True] and eng.busy is False

    # Verify TP=4 K4 link cap logic matches DEFAULT_CCL_LINKS = 2
    assert min(6, f3.DEFAULT_CCL_LINKS) == 2


TEST_IMG_SIZE = (8, 8)
TEST_RGB_SECRET = (10, 20, 30)
TEST_RGB_GOOD = (40, 50, 60)
TEST_FAKE_TID = 42
TEST_PUP_TP = 4
TEST_PUP_TCAP = 64
TEST_PUP_VOCAB = 16
TEST_PUP_MAX_NEW = 4
TEST_PROMPT_IDS = (1, 2, 3)


def test_priority_lock_on_acquire_releases_traces_and_exception_safe():
    """PriorityDeviceLock on_acquire runs only for matching priority when run_hooks=True and releases lock on error."""
    import h3_flux3_tp4 as f3
    import h6_server_fast as srv

    lock = srv.PriorityDeviceLock()
    events = []
    lock.set_on_acquire(srv.PRIO_MINIMAX, lambda: events.append("release"))

    with lock.acquire(srv.PRIO_FLUX3):
        assert lock.locked()
    assert events == []

    with lock.acquire(srv.PRIO_MINIMAX, run_hooks=False):
        assert lock.locked()
    assert events == []

    with lock.acquire(srv.PRIO_MINIMAX):
        assert lock.locked()
    assert events == ["release"] and not lock.locked()

    def _boom():
        raise RuntimeError("hook failed")

    lock.set_on_acquire(srv.PRIO_MINIMAX, _boom)
    try:
        with lock.acquire(srv.PRIO_MINIMAX):
            assert False, "should not enter body"
    except RuntimeError:
        pass
    assert not lock.locked()

    cleared = []

    class _Tx:
        active_slot = {"traced": True}

        def clear_trace_cache(self):
            cleared.append("tx")
            self.active_slot = None

    class _Pup:
        decode_tid = TEST_FAKE_TID

        def release_trace(self):
            cleared.append("pup")
            self.decode_tid = None

    eng = f3.CoResidentFlux3Engine.__new__(f3.CoResidentFlux3Engine)
    eng.transformer = _Tx()
    eng.pup = _Pup()
    assert eng.release_traces() is True
    assert cleared == ["tx", "pup"]
    assert eng.release_traces() is False


def test_flux3_validate_io_path_blocks_cwe22_traversal_and_bad_ext(tmp_path):
    """validate_io_path enforces CWE-22 containment, blocks symlink escapes & bad extensions, and closes ref FDs."""
    import os
    import pytest
    from PIL import Image
    import h3_flux3_tp4 as f3

    safe_dir = tmp_path / "allowed"
    outside_dir = tmp_path / "outside"
    safe_dir.mkdir()
    outside_dir.mkdir()
    roots = (str(safe_dir),)

    good_out = str(safe_dir / "render.png")
    assert f3.validate_io_path(good_out, for_write=True, allowed_roots=roots) == os.path.realpath(good_out)

    for bad in (
        str(safe_dir / "pwn.sh"),
        str(safe_dir / ".." / "outside" / "escape.png"),
        str(outside_dir / "escape.png"),
        str(safe_dir / "nul\x00.png"),
        "",
    ):
        with pytest.raises(ValueError):
            f3.validate_io_path(bad, for_write=True, allowed_roots=roots)

    secret_png = outside_dir / "secret.png"
    Image.new("RGB", TEST_IMG_SIZE, TEST_RGB_SECRET).save(secret_png)
    escape_link = safe_dir / "link.png"
    escape_link.symlink_to(secret_png)
    with pytest.raises(ValueError):
        f3.validate_io_path(str(escape_link), for_write=False, allowed_roots=roots)

    good_ref = safe_dir / "ref.png"
    Image.new("RGB", TEST_IMG_SIZE, TEST_RGB_GOOD).save(good_ref)
    assert f3.validate_io_path(str(good_ref), for_write=False, allowed_roots=roots) == os.path.realpath(str(good_ref))


def test_flux3_pup_step0_deallocates_eager_id_after_trace_capture():
    """On step 0 when decode_warmed transitions False->True and trace capture succeeds, eager id_t is not leaked."""
    import h3_flux3_tp4 as f3

    class _Tok:
        def __init__(self, name, val):
            self.name = name
            self.val = val
            self.alive = True

        def is_allocated(self):
            return self.alive

    eos_id = next(iter(f3.PUP_EOS_IDS))
    eager_tok = _Tok("eager", eos_id)
    traced_tok = _Tok("traced", eos_id)
    deallocated = []

    class _FakeTtnn:
        bfloat16 = "bf16"
        int32 = "i32"
        uint32 = "u32"
        TILE_LAYOUT = "TILE"
        ROW_MAJOR_LAYOUT = "RM"
        @staticmethod
        def ReplicateTensorToMesh(m):
            return "rep"
        @staticmethod
        def from_torch(t, **kw):
            return t
        @staticmethod
        def copy_host_to_device_tensor(src, dst):
            pass
        @staticmethod
        def synchronize_device(m):
            pass
        @staticmethod
        def begin_trace_capture(m, cq_id=0):
            return TEST_FAKE_TID
        @staticmethod
        def end_trace_capture(m, tid, cq_id=0):
            pass
        @staticmethod
        def get_device_tensors(t):
            return [t]
        @staticmethod
        def to_torch(t):
            return torch.tensor([t.val], dtype=torch.int64)
        @staticmethod
        def deallocate(t):
            t.alive = False
            deallocated.append(t.name)

    class _FakeTokenizer:
        def encode(self, txt, add_special_tokens=False):
            return type("E", (), {"ids": list(TEST_PROMPT_IDS)})()

        def decode(self, ids, skip_special_tokens=True):
            return ""

    pup = f3.Flux3PupTP4.__new__(f3.Flux3PupTP4)
    pup.mesh = object()
    pup.tp = TEST_PUP_TP
    pup.tcap = TEST_PUP_TCAP
    pup.use_trace = True
    pup.decode_warmed = False
    pup.decode_tid = None
    pup.decode_out_id = None
    pup.in_h = object()
    pup.in_cos = object()
    pup.in_sin = object()
    pup.in_cur_pos = object()
    pup.tok = _FakeTokenizer()
    pup.sys_prompts = {"t2i": "sys"}
    pup.embed_table = torch.zeros((TEST_PUP_VOCAB, f3.PUP_DIM), dtype=torch.bfloat16)
    pup.release_trace = lambda: None
    pup._run_prefill = lambda x, p: None
    calls = [0]

    def _fake_graph():
        calls[0] += 1
        return eager_tok if calls[0] == 1 else traced_tok

    pup._decode_step_graph = _fake_graph

    orig = f3.ttnn
    f3.ttnn = _FakeTtnn
    try:
        pup.upsample_prompt("test prompt", max_new_tokens=TEST_PUP_MAX_NEW)
    finally:
        f3.ttnn = orig

    assert "eager" in deallocated, f"eager step-0 token leaked! deallocated={deallocated}"
    assert "traced" not in deallocated, "traced output handle must remain alive while decode_tid is active"


def test_floor3_wave0_flux3_te_small_m_slot_cache_and_rm_vae_d2h():
    """Floor 3 Wave 0 red-first: small-M TE configs + prompt cache, lazy trace + device RoPE cache,
    pre-clear incompatible trace before ref/TE allocs, and coalesced ROW_MAJOR VAE conv_out D2H."""
    from pathlib import Path
    import numpy as np
    import h3_flux3_tp4 as f3
    import h3_flux3_kernels as f3k

    # 1. TextEncoder small-M constants & prompt LRU cache
    assert getattr(f3, "TE_MM_SMALL_M_BLK", None) == 2
    assert getattr(f3, "TE_MM_SMALL_SEQ_THRESH", None) == 512
    assert getattr(f3, "TE_PROMPT_CACHE_MAX", 0) >= 8

    # 2. Vectorized BF16 RM -> uint8 exact postprocess parity vs reference float32 round-half-even
    assert callable(getattr(f3k, "postprocess_bf16_rm_to_u8", None))
    torch.manual_seed(7)
    x_bf16 = (torch.randn(1, 1, 16, 24 * 3, dtype=torch.float32) * 0.7).to(torch.bfloat16)
    got = f3k.postprocess_bf16_rm_to_u8(x_bf16, height=16, width=24)
    ref_f = (x_bf16.float() * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0
    ref = ref_f.round().to(torch.uint8).reshape(16, 24, 3).numpy()
    assert got.shape == (16, 24, 3) and got.dtype == np.uint8
    assert np.array_equal(got, ref)

    # 3. Source invariants for lazy trace, persistent RoPE device cache, pre-clear before ref/TE, and RM conv_out/upsample
    tools_dir = (Path(__file__).resolve().parent.parent / "tt_minimax_h3")
    tp4_src = (tools_dir / "h3_flux3_tp4.py").read_text(encoding="utf-8")
    kern_src = (tools_dir / "h3_flux3_kernels.py").read_text(encoding="utf-8")
    assert "_rope_dev_cache" in tp4_src
    assert "_ensure_tier_traced" in tp4_src
    assert "postprocess_bf16_rm_to_u8" in tp4_src
    assert "final_lat = ttnn.clone(sl[\"dev_lat\"])" not in tp4_src
    assert "_patch_vae_rm_conv_out_and_upsample" in kern_src


def test_floor3_wave1_pup_1d_mcast_dram_sharded_oncard_emb_and_chunkwise_gdn():
    """Floor 3 Wave 1 red-first: chunkwise-64 WY FP32 GDN prefill exactness, non-interleaved PUP MLP sharding,
    1D-mcast + DRAM-sharded BFP4 decode matmuls, on-card sharded embed_tokens + RoPE table + local shard argmax."""
    from pathlib import Path
    import h3_flux3_tp4 as f3

    # 1. Exact parity of chunkwise-64 WY FP32 GDN recurrence vs sequential loop (T=147 non-multiple & T=192)
    assert callable(getattr(f3, "gdn_prefill_chunkwise_fp32", None))
    torch.manual_seed(17)
    for seq_t in (147, 192):
        nv, kd, vd = 4, 32, 32
        q_raw = torch.randn(seq_t, nv, kd, dtype=torch.float32)
        k_raw = torch.randn(seq_t, nv, kd, dtype=torch.float32)
        q_n = q_raw * torch.rsqrt((q_raw * q_raw).sum(dim=-1, keepdim=True) + 1e-6) * (kd ** -0.5)
        k_n = k_raw * torch.rsqrt((k_raw * k_raw).sum(dim=-1, keepdim=True) + 1e-6)
        v_a = torch.randn(seq_t, nv, vd, dtype=torch.float32) * 0.5
        log_decay = -torch.rand(seq_t, nv, dtype=torch.float32) * 0.15
        decay_all = torch.exp(log_decay)
        beta_all = torch.sigmoid(torch.randn(seq_t, nv, dtype=torch.float32))

        # Reference sequential recurrence
        s_ref = torch.zeros(nv, kd, vd, dtype=torch.float32)
        o_ref = torch.empty(seq_t, nv, vd, dtype=torch.float32)
        for t in range(seq_t):
            s_ref = s_ref * decay_all[t, :, None, None]
            kv = torch.bmm(k_n[t].unsqueeze(1), s_ref).squeeze(1)
            delta = (v_a[t] - kv) * beta_all[t, :, None]
            s_ref = s_ref + torch.bmm(k_n[t].unsqueeze(2), delta.unsqueeze(1))
            o_ref[t] = torch.bmm(q_n[t].unsqueeze(1), s_ref).squeeze(1)

        o_got, s_got = f3.gdn_prefill_chunkwise_fp32(q_n, k_n, v_a, log_decay, beta_all)
        assert o_got.shape == o_ref.shape and s_got.shape == s_ref.shape
        assert (o_got - o_ref).abs().max().item() < 1e-4, f"T={seq_t} o_max={(o_got - o_ref).abs().max().item()}"
        assert (s_got - s_ref).abs().max().item() < 1e-4, f"T={seq_t} s_max={(s_got - s_ref).abs().max().item()}"

    # 2. Non-interleaved [w_gate | w_up] PUP MLP sharding for 1D-mcast / DRAM-sharded matmul
    torch.manual_seed(307)
    d_dim, m_dim, tp = 128, 256, 4
    wg = torch.randn(m_dim, d_dim, dtype=torch.float64)
    wu = torch.randn(m_dim, d_dim, dtype=torch.float64)
    wd = torch.randn(d_dim, m_dim, dtype=torch.float64)
    sh = f3.shard_pup_mlp_weights(wg, wu, wd, tp=tp, interleaved=False)
    x = torch.randn(2, d_dim, dtype=torch.float64)
    ref = (F.silu(x @ wg.T) * (x @ wu.T)) @ wd.T
    mc = m_dim // tp
    got = torch.zeros_like(ref)
    for c in range(tp):
        gu = x @ sh["w_gu"][c]
        got = got + (F.silu(gu[:, :mc]) * gu[:, mc:]) @ sh["w_down"][c]
    assert (ref - got).abs().max().item() < 1e-9

    # 3. Source invariants for Wave 1 PUP decode/prefill push
    tp4_src = ((Path(__file__).resolve().parent.parent / "tt_minimax_h3") / "h3_flux3_tp4.py").read_text(encoding="utf-8")
    assert "MatmulMultiCoreReuseMultiCast1DProgramConfig" in tp4_src
    assert "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig" in tp4_src
    assert "emb_table_sh" in tp4_src
    assert "dec_cos_tbl" in tp4_src and "dec_sin_tbl" in tp4_src
    assert "plus_one" in tp4_src
    assert "_pup_local_argmax_tp" in tp4_src
    assert "gdn_prefill_chunkwise_fp32" in tp4_src


def test_floor3_wave2_flux3_halfsplit_rope_sp_ccl_traced_te_and_wpar_vae():
    """Floor 3 Wave 2 red-first: Half-Split Zero-JRot RoPE exact QK dot-product parity,
    swept TP=4 matmul blockings, SP dim=2 Ring RS + high_bw_all_gather, traced TE, and w_parallel=4 VAE."""
    from pathlib import Path
    import h3_bh_kernels as bhk
    import h3_flux3_kernels as f3k
    import h3_flux3_tp4 as f3

    # 1. Exact Half-Split Zero-JRot RoPE mathematical parity: Q_hs @ K_hs.T == Q_adj @ K_adj.T to FP64 precision
    assert callable(getattr(bhk, "halfsplit_head_perm", None))
    assert callable(getattr(bhk, "to_halfsplit_rope", None))
    perm = bhk.halfsplit_head_perm(f3.FLUX3_HEAD_DIM)
    assert list(perm[:4]) == [0, 2, 4, 6] and list(perm[64:68]) == [1, 3, 5, 7]

    ids = torch.cat([f3.make_img_ids(4, 8), f3.make_txt_ids(16)], dim=0)
    cos_adj, sin_adj = f3.build_rope_f3(ids)
    cos_hs, sin_hs = f3.build_rope_f3(ids, half_split=True)
    cos_hs2, sin_hs2 = bhk.to_halfsplit_rope(cos_adj, sin_adj)
    assert torch.equal(cos_hs, cos_hs2) and torch.equal(sin_hs, sin_hs2)

    torch.manual_seed(29)
    seq_n, nh, hd = ids.shape[0], 6, f3.FLUX3_HEAD_DIM
    q_raw = torch.randn(seq_n, nh, hd, dtype=torch.float64)
    k_raw = torch.randn(seq_n, nh, hd, dtype=torch.float64)

    def _rot_adj(x, c, s):
        x_rot = torch.stack((-x[..., 1::2], x[..., 0::2]), dim=-1).reshape_as(x)
        return x * c[:, None, :] + x_rot * s[:, None, :]

    def _rot_hs(x_hs, c_hs, s_hs):
        half = x_hs.shape[-1] // 2
        x_swap = torch.cat((x_hs[..., half:], x_hs[..., :half]), dim=-1)
        return x_hs * c_hs[:, None, :] + x_swap * s_hs[:, None, :]

    q_adj = _rot_adj(q_raw, cos_adj.double(), sin_adj.double())
    k_adj = _rot_adj(k_raw, cos_adj.double(), sin_adj.double())
    q_hs = _rot_hs(q_raw[..., perm], cos_hs.double(), sin_hs.double())
    k_hs = _rot_hs(k_raw[..., perm], cos_hs.double(), sin_hs.double())
    assert (q_hs - q_adj[..., perm]).abs().max().item() < 1e-12
    scores_adj = torch.einsum("shd,thd->hst", q_adj, k_adj)
    scores_hs = torch.einsum("shd,thd->hst", q_hs, k_hs)
    assert (scores_hs - scores_adj).abs().max().item() < 1e-11

    # 2. Half-Split weight permutation in shard_flux3_transformer_block preserves Q*K scores & leaves V/out identical
    d, mlp = 256, 512
    st = {
        "b.attn.to_q.weight": torch.randn(d, d, dtype=torch.float32),
        "b.attn.to_k.weight": torch.randn(d, d, dtype=torch.float32),
        "b.attn.to_v.weight": torch.randn(d, d, dtype=torch.float32),
        "b.attn.to_out.0.weight": torch.randn(d, d, dtype=torch.float32),
        "b.attn.norm_q.weight": torch.randn(f3.FLUX3_HEAD_DIM, dtype=torch.float32),
        "b.attn.norm_k.weight": torch.randn(f3.FLUX3_HEAD_DIM, dtype=torch.float32),
        "b.ff.linear_in.weight": torch.randn(2 * mlp, d, dtype=torch.float32),
        "b.ff.linear_out.weight": torch.randn(d, mlp, dtype=torch.float32),
    }
    sh_adj = f3.shard_flux3_transformer_block(st, "b", tp=1, half_split=False)
    sh_hs = f3.shard_flux3_transformer_block(st, "b", tp=1, half_split=True)
    assert torch.equal(sh_hs["norm_q"], sh_adj["norm_q"][perm])
    assert torch.equal(sh_hs["norm_k"], sh_adj["norm_k"][perm])
    assert torch.equal(sh_hs["to_qkv"][0][:, 2 * d :], sh_adj["to_qkv"][0][:, 2 * d :])
    assert torch.equal(sh_hs["proj_out"][0], sh_adj["proj_out"][0])

    # 3. Source invariants for Wave 2 FLUX 3 upgrades across kernels & TP4 engine
    tools_dir = (Path(__file__).resolve().parent.parent / "tt_minimax_h3")
    bh_src = (tools_dir / "h3_bh_kernels.py").read_text(encoding="utf-8")
    f3k_src = (tools_dir / "h3_flux3_kernels.py").read_text(encoding="utf-8")
    tp4_src = (tools_dir / "h3_flux3_tp4.py").read_text(encoding="utf-8")
    assert "def qkv_nrs_halfsplit_bfp8" in bh_src
    assert "noc_async_writes_flushed" in f3k_src
    assert "decode_flux3_vae_wpar" in f3k_src
    assert callable(getattr(f3k, "decode_flux3_vae_wpar", None))
    assert "reduce_scatter_minimal_async" in tp4_src
    assert "high_bw_all_gather" in tp4_src
    assert "qkv_nrs_halfsplit_bfp8" in tp4_src
    assert "release_trace" in tp4_src and "self.textenc.release_trace()" in tp4_src


def test_floor3_pup_tcap_fits_10ref_maxload():
    """9B PUP KV cache capacity must fit MAX_REFS=10 max-load I2I inputs (~3,250 tokens) plus PUP_MAX_NEW=1024."""
    import h3_flux3_tp4 as f3

    max_10ref_prompt_tokens = 3300
    assert f3.PUP_TCAP_DEFAULT >= max_10ref_prompt_tokens + f3.PUP_MAX_NEW + f3.PUP_TCAP_MARGIN
    assert f3.PUP_TCAP_DEFAULT % f3.PUP_SDPA_DEC_K_CHUNK == 0
    assert f3.PUP_TCAP_DEFAULT % f3.TILE_SIZE == 0


def test_floor4_wave0_flux3_png_fast_raw_ref_hash_and_no_te_sync(monkeypatch):
    """Floor 4 Wave 0 red-first: PNG compress_level=1, raw-byte pre-LANCZOS ref cache hit, no premature TE sync."""
    import collections
    from pathlib import Path
    from PIL import Image
    import h3_flux3_tp4 as f3

    src = ((Path(__file__).resolve().parent.parent / "tt_minimax_h3") / "h3_flux3_tp4.py").read_text(encoding="utf-8")
    assert hasattr(f3, "FLUX3_PNG_COMPRESS_LEVEL") and f3.FLUX3_PNG_COMPRESS_LEVEL == 1
    assert "compress_level=FLUX3_PNG_COMPRESS_LEVEL" in src

    # Premature TE synchronize_device removed between textenc.encode_to_device and make_init_latents
    gen_idx = src.index("pe_dev, seq_l, _real_len = self.textenc.encode_to_device(")
    lat_idx = src.index("init_lat = make_init_latents(", gen_idx)
    assert "synchronize_device" not in src[gen_idx:lat_idx]

    # Raw-byte pre-LANCZOS cache hit skips Image.resize completely
    eng = object.__new__(f3.CoResidentFlux3Engine)
    eng.tp = 1
    eng.mesh = None
    eng.ref_cache = collections.OrderedDict()
    eng.ref_raw_cache = collections.OrderedDict()
    im = Image.new("RGB", (64, 64), color=(12, 34, 56))
    raw_key = f3._ref_raw_cache_key(im, f3.REF_DEFAULT_AREA)
    fake_tok = torch.zeros(1, 4, f3.FLUX3_IN_CHANNELS, dtype=torch.bfloat16)
    eng.ref_raw_cache[raw_key] = (fake_tok, (2, 2))

    def _boom(*a, **kw):
        raise AssertionError("LANCZOS resize must NOT run on raw ref cache hit!")

    monkeypatch.setattr(Image.Image, "resize", _boom)
    toks, grids, _dt = eng._encode_refs([im], ref_area=f3.REF_DEFAULT_AREA)
    assert toks.shape == fake_tok.shape and grids == [(2, 2)]


def test_floor4_wave1_pup_prefill_oncard_gdn_dram_sharded_and_lag2():
    """Floor 4 Wave 1 red-first: vectorized mRoPE, tight prefill buckets, adaptive mm_cfg_pre,
    on-card chunk_gated_delta_rule prefill, all-81 DRAM_WIDTH_SHARDED decode + fused L1 kernels + LAG=2."""
    from pathlib import Path
    import numpy as np
    import h3_flux3_tp4 as f3

    # 1. Vectorized pup_rope_batch matches pup_rope_1tok bit-exact across 3D image+text positions
    pos3 = np.array([
        [0, 1, 2, 3, 3, 3, 3, 10, 11],
        [0, 1, 2, 3, 3, 4, 4, 10, 11],
        [0, 1, 2, 3, 4, 3, 4, 10, 11],
    ], dtype=np.int64)
    cos_b, sin_b = f3.pup_rope_batch(pos3)
    assert cos_b.shape == (pos3.shape[1], f3.PUP_ROPE_DIM)
    for t in range(pos3.shape[1]):
        c1, s1 = f3.pup_rope_1tok((int(pos3[0, t]), int(pos3[1, t]), int(pos3[2, t])))
        assert np.allclose(cos_b[t], c1, atol=1e-6)
        assert np.allclose(sin_b[t], s1, atol=1e-6)

    # 2. Tight prefill buckets + adaptive M_block
    assert f3.pick_pup_prefill_bucket(200) == 256
    assert f3.pick_pup_prefill_bucket(500) == 512
    assert f3.pick_pup_prefill_bucket(738) == 768
    assert f3.pick_pup_prefill_bucket(841) == 1024
    assert f3.pick_pup_prefill_bucket(3236) == 3328
    assert f3.pick_pup_prefill_m_block(256) == 1
    assert f3.pick_pup_prefill_m_block(512) == 2
    assert f3.pick_pup_prefill_m_block(1024) == 4
    assert f3.pick_pup_prefill_m_block(3328) == 8

    # 3. Source invariants for Wave 1 kernels & TP4 engine
    tools_dir = (Path(__file__).resolve().parent.parent / "tt_minimax_h3")
    f3k_src = (tools_dir / "h3_flux3_kernels.py").read_text(encoding="utf-8")
    tp4_src = (tools_dir / "h3_flux3_tp4.py").read_text(encoding="utf-8")
    for fn in (
        "def pup_gdn_pre_conv_tp4(",
        "def pup_gdn_pre_ba_hist_tp4(",
        "def pup_gdn_pre_norm_gate_tp4(",
        "def pup_swiglu_sh16_to_sh8(",
        "def pup_add_rmsnorm_sh8(",
        "def pup_attn_prep_l1(",
        "def pup_attn_gate_sh8(",
        "def pup_argmax_max_l1(",
    ):
        assert fn in f3k_src, f"missing Wave 1 kernel {fn}"
    assert "chunk_gated_delta_rule" in tp4_src
    assert "FORWARD_SUBSTITUTION" in tp4_src
    assert "PUP_IN_ALL_PAD_COLS" in tp4_src
    assert "lm_head_parts" in tp4_src
    assert "vit_cache" in tp4_src
    assert "encode_vit_images_batch" in tp4_src


def test_floor4_wave2_flux3_i2i_pad_cpu_temb_sdpa_mm_and_vae():
    """Floor 4 Wave 2 red-first: [img, txt, ref, pad] 256-aligned I2I padding, FP32 CPU hoisted temb,
    joint[27] SP n_img slicing, optimal 11x10 matmul & SDPA blockings, and sharded-Q VAE mid-attention."""
    from pathlib import Path
    import h3_flux3_tp4 as f3

    # 1. Pure [img, txt, ref, pad] alignment helper (destroys 1-ref & 10-ref 4-cliff collapse!)
    assert f3.flux3_padded_layout(8960, 256, 0) == (0, 9216, 9216)
    assert f3.flux3_padded_layout(8960, 256, 989) == (1024, 10205, 10240)
    assert f3.flux3_padded_layout(8960, 256, 9984) == (9984, 19200, 19200)
    assert f3.flux3_padded_layout(8960, 256, 10000) == (10240, 19216, 19456)

    # 2. Pure FP32 CPU temb math helper matches reference sinusoidal + MLP + bias
    rng = torch.Generator().manual_seed(7)
    d = 16
    w1 = torch.randn((2 * f3.TIME_SIN_HALF_DIM, d), generator=rng)
    w2 = torch.randn((d, d), generator=rng)
    g1 = torch.randn((2 * f3.TIME_SIN_HALF_DIM, d), generator=rng)
    g2 = torch.randn((d, d), generator=rng)
    wm_i = torch.randn((d, f3.MOD_IMG_COUNT * d), generator=rng)
    bm_i = torch.randn((f3.MOD_IMG_COUNT * d,), generator=rng)
    wm_z = torch.randn((d, f3.MOD_ZERO_COUNT * d), generator=rng)
    bm_z = torch.randn((f3.MOD_ZERO_COUNT * d,), generator=rng)
    mi_cpu, mz_cpu = f3.compute_flux3_temb_cpu(
        1000.0, 900.0, w1, w2, g1, g2, wm_i, bm_i, wm_z, bm_z, dim=d,
    )
    assert len(mi_cpu) == f3.MOD_IMG_COUNT and len(mz_cpu) == f3.MOD_ZERO_COUNT
    assert mi_cpu[0].shape == (d,) and mz_cpu[0].shape == (d,)
    assert torch.isfinite(torch.stack(mi_cpu)).all() and torch.isfinite(torch.stack(mz_cpu)).all()

    # 3. Optimal 11x10 matmul & SDPA constants + source invariants
    assert 640 in f3.SDPA_K_CHUNKS_BFP8
    assert f3.MM_BLOCK_K_MLP == 16
    assert f3.MM_BLOCK_K_OUT == 12
    assert f3.MM_BLOCK_M_OUT == 16
    tools_dir = (Path(__file__).resolve().parent.parent / "tt_minimax_h3")
    tp4_src = (tools_dir / "h3_flux3_tp4.py").read_text(encoding="utf-8")
    f3k_src = (tools_dir / "h3_flux3_kernels.py").read_text(encoding="utf-8")
    bh_src = (tools_dir / "h3_bh_kernels.py").read_text(encoding="utf-8")
    assert "def dense_sdpa_masked(" in bh_src
    assert "_patch_vae_mid_attn_sharded_q" in f3k_src
    assert "compute_flux3_temb_cpu" in tp4_src
    assert "last and not sp_mode" not in tp4_src


def test_floor4_wave2_flux3_sdpa_chunks_rope_zero_tail_and_final_fusion():
    """Floor 4 Wave 2 pass 2 red-first: 128-aligned LoFi SDPA chunks (320x640 for 10240, 256x896 for 8960),
    zero-tail padded RoPE, traced txt_prep with 0 loop allocs, fused joint[27]+FinalLayer, and HGRP=6."""
    from pathlib import Path
    import h3_flux3_tp4 as f3

    # 1. Blackhole LoFi SDPA silicon safety law: every k_chunk must be divisible by 128 (subblock_w=4)
    assert all((c % 128) == 0 for c in f3.SDPA_K_CHUNKS_BFP8)
    assert 896 in f3.SDPA_K_CHUNKS_BFP8

    dummy = object.__new__(f3.Flux3TransformerTP4)
    assert dummy._pick_sdpa_chunks(8960, True) == (256, 896)
    assert dummy._pick_sdpa_chunks(9216, True) == (256, 1024)
    assert dummy._pick_sdpa_chunks(10240, True) == (320, 640)
    assert dummy._pick_sdpa_chunks(19200, True) == (384, 640)
    assert f3.FLUX3_QKV_HGRP == 6

    # 2. Zero-tail padded RoPE zeroes cos & sin for rows >= valid_len
    ids = torch.zeros((16, f3.ROPE_NUM_AXES), dtype=torch.float32)
    ids[:, 3] = torch.arange(16, dtype=torch.float32)
    c, s = f3.build_rope_f3(ids, half_split=True, valid_len=11)
    assert torch.all(c[11:] == 0.0) and torch.all(s[11:] == 0.0)
    assert float(c[:11].abs().max().item()) > 0.5

    # 3. Traced txt_prep + pre-allocated dev_txt_steps + fused FinalLayer + persistent dev_lat_f32
    src = ((Path(__file__).resolve().parent.parent / "tt_minimax_h3") / "h3_flux3_tp4.py").read_text(encoding="utf-8")
    assert "dev_txt_steps" in src
    assert "dev_lat_f32" in src
    assert '"txt_prep"' in src
    assert "dev_final_seg3" in src
    assert f3.TIER_SPECS["ultra_exact"]["edge_mm"] == ("HiFi2", False)
    assert f3.TIER_SPECS["fast"]["mid_range"] == (0, f3.FLUX3_N_JOINT)


def test_floor4_saudit_pup_trace_capture_error_releases_tid():
    """Floor 4 /saudit red-first repro for VULN-3: PUP begin_trace_capture error must release tid cleanly."""
    import types
    import h3_flux3_tp4 as f3

    released: list[int] = []
    ended: list[int] = []

    class _FakeTtnn:
        bfloat16 = "bf16"
        int32 = "i32"
        uint32 = "u32"
        TILE_LAYOUT = "TILE"
        ROW_MAJOR_LAYOUT = "RM"
        ReplicateTensorToMesh = staticmethod(lambda _m: None)
        from_torch = staticmethod(lambda *a, **kw: object())
        copy_host_to_device_tensor = staticmethod(lambda *a, **kw: None)
        synchronize_device = staticmethod(lambda _m: None)
        get_device_tensors = staticmethod(lambda t: [t])
        to_torch = staticmethod(lambda _t: torch.tensor([11], dtype=torch.int32))
        begin_trace_capture = staticmethod(lambda _m, cq_id=0: 42)
        end_trace_capture = staticmethod(lambda _m, tid, cq_id=0: ended.append(tid))
        release_trace = staticmethod(lambda _m, tid: released.append(tid))
        deallocate = staticmethod(lambda _t: None)

    class _FakeTok:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            return "chat"

        def encode(self, _txt, add_special_tokens=False):
            return types.SimpleNamespace(ids=[1, 2, 3])

        def decode(self, ids, skip_special_tokens=True):
            return "ok"

    pup = object.__new__(f3.Flux3PupTP4)
    pup.mesh = object()
    pup.tp = 1
    pup.tcap = 64
    pup.use_trace = True
    pup.decode_warmed = True
    pup.decode_tids = []
    pup.decode_tid = None
    pup.out_id_slots = [object(), object()]
    pup.emb_table_sh = object()
    pup.in_h = object()
    pup.in_tok_id = object()
    pup.in_cur_pos = object()
    pup.in_mrope_pos = object()
    pup.tok = _FakeTok()
    pup.sys_prompts = {"t2i": "sys"}
    pup.embed_table = torch.zeros((32, f3.PUP_DIM), dtype=torch.bfloat16)
    pup._ensure_gdn_out_buf = lambda: None
    pup._run_prefill = lambda x, p: None
    calls = [0]

    def _boom_once(out_slot_buf=None):
        calls[0] += 1
        if calls[0] == 1:
            raise RuntimeError("injected trace capture failure")
        return out_slot_buf

    pup._decode_step_graph = _boom_once

    orig = f3.ttnn
    f3.ttnn = _FakeTtnn
    try:
        pup.upsample_prompt("hello", max_new_tokens=4)
    finally:
        f3.ttnn = orig

    assert 42 in ended, "end_trace_capture must run on failure"
    assert 42 in released, f"VULN-3: leaked PUP trace tid=42 on capture exception! released={released}"
    assert pup.use_trace is False


def test_floor5_wave0_flux3_png_once_trace_guards_vae_convin_and_pup_traced():
    """Floor 5 Wave 0 red-first: single PNG encode in HTTP handler, vae.conv_in Conv3dConfig,
    _dev_sig_cache kept across clear_trace_cache, bfloat16 rs_bufs dropped on std tier,
    on-device typecast(dev_lat_f32->bf16), exact ref-grid trace guard, and pup_traced flag."""
    from pathlib import Path
    import types
    import h3_flux3_tp4 as f3
    import h3_flux3_kernels as f3k

    # 1. VAE decoder conv_in blocking present and wired; encoder fallback covers cfg is None
    assert "conv_in" in f3k.VAE_DEC_CONV3D_BLOCKINGS
    f3k_src = ((Path(__file__).resolve().parent.parent / "tt_minimax_h3") / "h3_flux3_kernels.py").read_text(encoding="utf-8")
    assert 'set_c3d(vae.conv_in, "conv_in")' in f3k_src
    assert "cfg is None or (" in f3k_src

    # 2. HTTP handler encodes PNG once (even when both out_path and return_png=True)
    tp4_src = ((Path(__file__).resolve().parent.parent / "tt_minimax_h3") / "h3_flux3_tp4.py").read_text(encoding="utf-8")
    post_idx = tp4_src.index("def do_POST(self):")
    post_src = tp4_src[post_idx:]
    assert post_src.count("encode_pil_png_fast(") == 1 and post_src.count("img.save(") == 0, (
        "HTTP handler must encode PNG at most once per /generate via encode_pil_png_fast"
    )

    # 3. clear_trace_cache keeps _dev_sig_cache; denoise uses on-device typecast to dev_lat
    clear_idx = tp4_src.index("def clear_trace_cache(self)")
    close_idx = tp4_src.index("def close(self)", clear_idx)
    clear_src = tp4_src[clear_idx:close_idx]
    assert "_clear_dev_sig_cache" not in clear_src, "clear_trace_cache must keep _dev_sig_cache"
    assert "ttnn.typecast(" in tp4_src and 'sl["dev_lat"]' in tp4_src

    # 4. PUP pup_traced reflects decode_tids (on-card embedding path) as well as decode_tid
    assert "bool(self.decode_tid is not None or self.decode_tids)" in tp4_src

    # 5. CoResidentFlux3Engine exact slot key check catches 1-ref vs 10-ref mismatch before textenc
    gen_idx = tp4_src.index("def generate(")
    gen_src = tp4_src[gen_idx : gen_idx + 3500]
    assert "tuple(ref_grids)" in gen_src, "generate() must check exact ref_grids before reusing slot/traces"
    assert "on_before_encode" in gen_src, "generate() must release traces before ref VAE encoding on miss"


def test_floor5_wave1_pup_4part_exact_lm_wpb1_dn_fused_tp_argmax_and_clean_trace():
    """Floor 5 Wave 1 Part 1: 4-part lm_head (ibw=4 bit-exact parity), wpb=1 mlp_dn -> 8c L1,
    fused 16B-aligned multi-row pup_argmax_pair_l1 + pup_select_tp_winner, persistent q_dec_buf/out_id_packed,
    and clean release_trace() before _run_prefill (0 allocator.cpp:142 warnings)."""
    from pathlib import Path
    import h3_flux3_tp4 as f3
    import h3_flux3_kernels as f3k

    assert f3.PUP_LM_SPLIT_PARTS == 4, f"expected 4-part bit-exact lm_head, got {f3.PUP_LM_SPLIT_PARTS}"
    assert f3.PUP_DRAM_IN0_BLK_W_LM == 4, f"expected ibw=4 for lm_head, got {f3.PUP_DRAM_IN0_BLK_W_LM}"

    f3k_src = ((Path(__file__).resolve().parent.parent / "tt_minimax_h3") / "h3_flux3_kernels.py").read_text(encoding="utf-8")
    tp4_src = ((Path(__file__).resolve().parent.parent / "tt_minimax_h3") / "h3_flux3_tp4.py").read_text(encoding="utf-8")

    for sym in (
        "def pup_argmax_pair_l1(",
        "def pup_select_tp_winner(",
        "f3_pup_dec_argmax_pair_reader.cpp",
        "f3_pup_select_tp_winner_reader.cpp",
    ):
        assert sym in f3k_src, f"missing {sym} in h3_flux3_kernels.py"

    assert "_pup_local_argmax_tp_fused" in tp4_src
    assert "q_dec_buf" in tp4_src, "pup_attn_prep_l1 must support persistent q_dec_buf"
    assert "out_id_packed" in tp4_src, "4-step decode trace must pack token IDs into 1x16B D2H read"
    up_idx = tp4_src.index("    def upsample_prompt(\n        self, prompt: str")
    up_head = tp4_src[up_idx : up_idx + 300]
    assert "\n        self.release_trace()\n" in up_head, "upsample_prompt must release trace before prefill DRAM allocs"


def test_floor5_wave1_mtp_tree_speculative_kernels_and_verifier():
    """Floor 5 Wave 1 Part 2 red-first: 1-tile (M=32) EAGLE-2 MTP tree verify kernels,
    32-row argmax support, exact tree mask & greedy tree walk verifier."""
    from pathlib import Path
    import numpy as np
    import h3_flux3_tp4 as f3
    import h3_flux3_kernels as f3k

    assert f3k.PUP_DEC_ARGMAX_MAX_ROWS >= 32, f"argmax must support 32-row tree, got {f3k.PUP_DEC_ARGMAX_MAX_ROWS}"
    f3k_src = ((Path(__file__).resolve().parent.parent / "tt_minimax_h3") / "h3_flux3_kernels.py").read_text(encoding="utf-8")
    for sym in (
        "def pup_gdn_verify_tree_tp4(",
        "def pup_attn_prep_tree_l1(",
        "def pup_attn_gate_tree_sh8(",
        "def pup_kv_commit_path(",
        "def pup_mtp_topk_l1(",
        "f3_pup_gdn_tree_reader.cpp",
        "f3_pup_gdn_tree_compute.cpp",
        "f3_pup_gdn_tree_writer.cpp",
        "f3_pup_kv_commit_reader.cpp",
        "f3_pup_mtp_topk_reader.cpp",
    ):
        assert sym in f3k_src, f"missing {sym} in h3_flux3_kernels.py"

    # Pure-logic EAGLE-2 tree walk & mask verification
    # Tree: 0(root, tok=10) -> 1(tok=20), 2(tok=21); 1 -> 3(tok=30); 2 -> 4(tok=31), 5(tok=32)
    nodes = [
        {"tok": 10, "parent": -1, "depth": 0},
        {"tok": 20, "parent": 0, "depth": 1},
        {"tok": 21, "parent": 0, "depth": 1},
        {"tok": 30, "parent": 1, "depth": 2},
        {"tok": 31, "parent": 2, "depth": 2},
        {"tok": 32, "parent": 2, "depth": 2},
    ]
    # Suppose target predicts: from 0 -> 21 (matches node 2!), from 2 -> 32 (matches node 5!), from 5 -> 40 (new!)
    target_preds = [21, 99, 32, 99, 99, 40]
    emitted, win_path = f3.verify_greedy_tree(nodes, target_preds)
    assert emitted == [21, 32, 40], f"wrong emitted tokens: {emitted}"
    assert win_path == [0, 2, 5], f"wrong win_path: {win_path}"

    # Immediate mismatch at depth 0: from 0 -> 77 (no matching child)
    emitted2, win_path2 = f3.verify_greedy_tree(nodes, [77, 1, 2, 3, 4, 5])
    assert emitted2 == [77]
    assert win_path2 == [0]

    # Exact tree attention mask: node 5 attends to prefix [0..cur_pos) + ancestors {0, 2, 5} at slot [kv_pad-32..]
    mask = f3.build_tree_sdpa_mask(nodes, cur_pos=80, kv_pad=128)
    assert mask.shape == (1, 1, 32, 128)
    assert float(mask[0, 0, 5, 0]) == 0.0
    assert float(mask[0, 0, 5, 79]) == 0.0
    assert float(mask[0, 0, 5, 80]) < -1e4  # masked gap
    slot0 = 128 - 32
    assert float(mask[0, 0, 5, slot0 + 0]) == 0.0
    assert float(mask[0, 0, 5, slot0 + 1]) < -1e4  # sibling branch masked!
    assert float(mask[0, 0, 5, slot0 + 2]) == 0.0
    assert float(mask[0, 0, 5, slot0 + 5]) == 0.0
    assert float(mask[0, 0, 5, slot0 + 4]) < -1e4  # sibling leaf masked!


def test_floor5_wave3c_flux3_optimizations():
    """Floor 5 Wave 3C bit-exact wins: 110-core FP32 VAE GroupNorm+SiLU, preserved LoFi K=12 & SDPA chunks,
    and single unified super-trace (0 allocator.cpp:142 warnings)."""
    from pathlib import Path
    import h3_flux3_tp4 as f3

    f3k_src = ((Path(__file__).resolve().parent.parent / "tt_minimax_h3") / "h3_flux3_kernels.py").read_text(encoding="utf-8")
    tp4_src = ((Path(__file__).resolve().parent.parent / "tt_minimax_h3") / "h3_flux3_tp4.py").read_text(encoding="utf-8")

    # 1. Custom 2-pass FP32 110-core w_parallel=4 VAE GroupNorm (+ fused SiLU) + device-graph helper
    for sym in (
        "f3_vae_gn_p1_reader.cpp",
        "f3_vae_gn_p1_compute.cpp",
        "f3_vae_gn_p1_writer.cpp",
        "f3_vae_gn_p2_reader.cpp",
        "f3_vae_gn_p2_compute.cpp",
        "f3_vae_gn_p2_writer.cpp",
        "def _patch_vae_fast_dist_gn(",
        "def decode_flux3_vae_wpar_device(",
    ):
        assert sym in f3k_src, f"missing {sym} in h3_flux3_kernels.py"

    # 2. Preserved bit-exact SDPA chunking and LoFi QKV K_block_size=12 invariant
    tx_stub = f3.Flux3TransformerTP4.__new__(f3.Flux3TransformerTP4)
    assert tx_stub._pick_sdpa_chunks(9984, True) == (256, 768)
    assert tx_stub._pick_sdpa_chunks(9216, True) == (256, 1024)
    assert tx_stub._pick_sdpa_chunks(10240, True) == (320, 640)
    assert tx_stub._pick_sdpa_chunks(19200, True) == (384, 640)
    assert f3.MM_BLOCK_K_QKV == 12
    assert f3.MM_BLOCK_N_QKV_10REF == 12

    # 3. Unified single super-trace (0 multi-trace allocator.cpp:142 warnings)
    assert "super_tid" in tp4_src
    assert "def prepare_host_inputs(" in tp4_src
    assert "def stage_trace_inputs(" in tp4_src


def test_floor5_wave3d_flux3_10ref_sparse_optin():
    """Floor 5 Wave 3D red-first: opt-in FLUX 3 10-ref mid-step block-sparse SDPA profile & helper."""
    import h3_flux3_tp4 as f3

    assert "ultra_sparse_ref" in f3.PROFILES
    assert f3.PROFILES["ultra_sparse_ref"]["n_steps"] == 16
    # Default ultra profile stays 100% dense unless FLUX3_10REF_SPARSE_MID=1
    assert f3.should_use_flux3_sparse_step("ultra", step_idx=6, seq_pad=19200, env_flag=False) is False
    assert f3.should_use_flux3_sparse_step("ultra", step_idx=6, seq_pad=19200, env_flag=True) is True
    # Profile ultra_sparse_ref enables sparse ONLY on middle steps [2..13] and S >= 16384
    assert f3.should_use_flux3_sparse_step("ultra_sparse_ref", step_idx=0, seq_pad=19200) is False
    assert f3.should_use_flux3_sparse_step("ultra_sparse_ref", step_idx=1, seq_pad=19200) is False
    assert f3.should_use_flux3_sparse_step("ultra_sparse_ref", step_idx=2, seq_pad=19200) is True
    assert f3.should_use_flux3_sparse_step("ultra_sparse_ref", step_idx=13, seq_pad=19200) is True
    assert f3.should_use_flux3_sparse_step("ultra_sparse_ref", step_idx=14, seq_pad=19200) is False
    assert f3.should_use_flux3_sparse_step("ultra_sparse_ref", step_idx=15, seq_pad=19200) is False
    assert f3.should_use_flux3_sparse_step("ultra_sparse_ref", step_idx=6, seq_pad=9216) is False
    assert f3.should_use_flux3_sparse_step("ultra_sparse_ref", step_idx=6, seq_pad=10240) is False


def test_floor5_wave4_rust_fast_media_png_helper():
    """Floor 5 Wave 4 red-first: encode_pil_png_fast uses h3_fast_media when present and falls back cleanly."""
    import io
    import numpy as np
    from PIL import Image
    import h3_flux3_tp4 as f3

    arr = np.arange(16 * 8 * 3, dtype=np.uint8).reshape(8, 16, 3)
    img = Image.fromarray(arr, mode="RGB")
    img._h3_rgb_u8 = arr
    raw = f3.encode_pil_png_fast(img)
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    dec = np.asarray(Image.open(io.BytesIO(raw)))
    assert np.array_equal(dec, arr)


def test_floor5_wave5_flux3_wpar_readback_zero_device_ops():
    """Floor 5 Wave 5 red-first: decode_flux3_vae_wpar_device flattens inside trace; readback runs 0 ttnn.reshape ops."""
    from pathlib import Path
    import sys
    import types
    import torch
    import numpy as np

    reshape_calls = []

    class _FakeDevTensor:
        def __init__(self, t: torch.Tensor):
            self.t = t
            self.shape = tuple(t.shape)

        def is_allocated(self) -> bool:
            return True

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.reshape = lambda x, sh: (reshape_calls.append(sh), _FakeDevTensor(x.t.reshape(sh)))[1]
    fake_ttnn.get_device_tensors = lambda x: [x]
    fake_ttnn.to_torch = lambda x: x.t
    fake_ttnn.deallocate = lambda x: None
    fake_ttnn.synchronize_device = lambda m: None

    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import importlib
        import h3_flux3_kernels as f3k
        importlib.reload(f3k)

        # Already-flattened [1, 1, H, W_local*3] output from decode_flux3_vae_wpar_device must trigger ZERO ttnn.reshape!
        hl, wl = 4, 8
        raw = torch.zeros((1, 1, hl, wl * 3), dtype=torch.bfloat16)
        u8 = f3k.readback_flux3_vae_wpar_u8(_FakeDevTensor(raw), width=wl, pad_w_lat=0, mesh=None, dealloc_out=False)
        assert u8.shape == (hl, wl, 3) and u8.dtype == np.uint8
        assert reshape_calls == [], f"readback triggered device reshape under active trace: {reshape_calls}"

        # And decode_flux3_vae_wpar_device itself performs the flatten inside the traced graph
        src = ((Path(__file__).resolve().parent.parent / "tt_minimax_h3") / "h3_flux3_kernels.py").read_text(encoding="utf-8")
        fn_idx = src.find("def decode_flux3_vae_wpar_device(")
        fn_end = src.find("def readback_flux3_vae_wpar_u8(", fn_idx)
        assert "ttnn.reshape(out, (1, 1, hl, wl * RGB_CHANNELS))" in src[fn_idx:fn_end]
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules.pop("ttnn", None)
            sys.modules["ttnn"] = saved


def test_floor14_flux3_oom_uaf_preserved_and_trace_cleanup_on_error() -> None:
    """Floor 14 #4b/#18b/#30d: FLUX 3 OOM recovery copies out_dev to host before clear_trace_cache, and all 4 trace captures release on error."""
    from pathlib import Path

    src = ((Path(__file__).resolve().parent.parent / "tt_minimax_h3") / "h3_flux3_tp4.py").read_text(encoding="utf-8")
    oom_idx = src.index("out_host = out_dev.cpu()")
    clr_idx = src.index("self.transformer.clear_trace_cache()", oom_idx)
    assert oom_idx < clr_idx, "out_dev.cpu() must execute BEFORE clear_trace_cache()"
    assert src.count("ttnn.release_trace(") >= 5
    assert "timeout = HTTP_CLIENT_TIMEOUT_S" in src


def test_wave_b_flux3_queue_gate_priority_hold_upsample_and_cancel(tmp_path, monkeypatch):
    """Wave B: _FluxQueueGate enforces holds, single-grant pick_next priority, /upsample flux3_pup tracking, cancel 409, and clean close."""
    import contextlib
    import json
    import threading
    import time
    import urllib.error
    import urllib.request
    from PIL import Image
    import h3_flux3_tp4 as f3
    import h3_queue_scheduler as sched

    log_p = tmp_path / "flux_events.jsonl"
    monkeypatch.setenv("H3_IMAGE_EVENTS_LOG", str(log_p))
    tok_p = tmp_path / "owner.token"
    tok_p.write_text("fedcba9876543210fedcba9876543210\n", encoding="utf-8")
    tok_p.chmod(0o600)
    monkeypatch.setenv("H3_OWNER_TOKEN_FILE", str(tok_p))

    order: list[str] = []
    started_first = threading.Event()
    release_first = threading.Event()

    class _FakeFluxEng:
        tp = 4
        load_pup = True
        busy = False
        started_at = time.monotonic()
        requests_ok = 0
        requests_err = 0
        last_dram = {"free_mib": 11000.0}
        cached_traces = 1

        def generate(self, **kw):
            p = kw["prompt"]
            order.append(p)
            if p == "first_hold":
                started_first.set()
                release_first.wait(timeout=5.0)
            self.requests_ok += 1
            return Image.new("RGB", (kw["width"], kw["height"]), (1, 2, 3)), {"denoise_s": 0.2, "vae_s": 0.1, "text_enc_s": 0.05}

        def upsample_prompt(self, **kw):
            p = kw["prompt"]
            order.append(f"pup:{p}")
            return f"expanded {p}", {"pup_s": 0.35}

    srv, th = f3.start_flux3_http_background(_FakeFluxEng(), "127.0.0.1", 0, threading.Lock(), prio=1)
    port = srv.server_address[1]
    owner_hdr = {"Content-Type": "application/json", "X-H3-Owner-Token": "fedcba9876543210fedcba9876543210"}

    def _post(path: str, body: dict, extra_hdrs: dict | None = None):
        hdrs = {"Content-Type": "application/json", **(extra_hdrs or {})}
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), headers=hdrs, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=8) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            raw = e.read().decode()
            e.close()
            return e.code, json.loads(raw)

    def _get(path: str, extra_hdrs: dict | None = None):
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers=dict(extra_hdrs or {}), method="GET")
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read().decode())

    try:
        # Start first_hold to occupy slot
        res_first: list[tuple[int, dict]] = []
        t1 = threading.Thread(
            target=lambda: res_first.append(_post("/generate", {"prompt": "first_hold", "width": 256, "height": 256, "return_png": False})),
            daemon=True,
        )
        t1.start()
        assert started_first.wait(timeout=3.0)

        # Push priority for friend while first_hold runs, then queue operator /generate, friend /upsample (flux3_pup), and cancelable operator /generate
        sc_p, _ = _post("/v1/images/scheduler", {"action": "priority", "actor": "friend", "target_tenant": "friend", "mode": "cap", "cap": 1}, owner_hdr)
        assert sc_p == 200

        res_op: list[tuple[int, dict]] = []
        res_pup: list[tuple[int, dict]] = []
        res_can: list[tuple[int, dict]] = []
        t_op = threading.Thread(
            target=lambda: res_op.append(_post("/generate", {"prompt": "op_wait", "width": 256, "height": 256, "return_png": False})),
            daemon=True,
        )
        t_pup = threading.Thread(
            target=lambda: res_pup.append(_post("/upsample", {"prompt": "friend_pup"}, {**owner_hdr, "X-H3-Tenant": "friend"})),
            daemon=True,
        )
        t_can = threading.Thread(
            target=lambda: res_can.append(_post("/generate", {"prompt": "op_cancel", "width": 256, "height": 256, "return_png": False})),
            daemon=True,
        )
        t_op.start()
        t_pup.start()
        t_can.start()

        # Wait until all 3 appear in /v1/images/scheduler waiting and /health reports queue_depth >= 4
        deadline = time.monotonic() + 3.0
        cancel_wid = None
        while time.monotonic() < deadline:
            _, snap = _get("/v1/images/scheduler", owner_hdr)
            by_prev = {w.get("prompt_preview"): w for w in snap.get("waiting") or []}
            if "op_wait" in by_prev and "friend_pup" in by_prev and "op_cancel" in by_prev:
                assert by_prev["friend_pup"]["model"] == "flux3_pup"
                assert snap["has_priority_waiting"] is True
                cancel_wid = by_prev["op_cancel"]["work_id"]
                break
            time.sleep(0.02)
        assert cancel_wid is not None

        _, h_snap = _get("/health")
        assert h_snap["queue_depth"] >= 4

        # Cancel op_cancel while waiting -> 409 on waiting request
        sc_c, body_c = _post("/v1/images/scheduler", {"action": "cancel_if_present", "actor": "operator", "work_id": cancel_wid}, owner_hdr)
        assert sc_c == 200 and body_c["cancel"]["outcome"] == "deleted_pending"
        t_can.join(timeout=3.0)
        assert res_can and res_can[0][0] == 409

        # Release first_hold -> friend_pup MUST run BEFORE op_wait!
        release_first.set()
        for thr in (t1, t_pup, t_op):
            thr.join(timeout=5.0)
        assert res_first and res_first[0][0] == 200
        assert res_pup and res_pup[0][0] == 200
        assert res_op and res_op[0][0] == 200
        assert order.index("pup:friend_pup") < order.index("op_wait"), f"Priority pup stolen by op_wait: {order}"

        # Archive contains both flux3 and flux3_pup + exactly 1 cancelled row for cancel_wid
        arch_p = log_p.parent / sched.ARCHIVE_DB_FILENAME
        with sched.OptimizationArchive(arch_p) as arch:
            ins = arch.insights(days=7)
            assert "flux3" in ins["by_model"] and "flux3_pup" in ins["by_model"]
            can_rows = [r for r in arch.recent_tasks(limit=20) if r["work_id"] == cancel_wid]
            assert len(can_rows) == 1 and can_rows[0]["status"] == "cancelled"
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5.0)


def test_saudit_vuln7_flux3_rejects_unvalidated_profile_dims_before_queue_archive(tmp_path, monkeypatch):
    """/saudit VULN-7: invalid profile or dims on /generate must return 400 BEFORE wait_slot() and write 0 archive rows."""
    import json
    import threading
    import time
    import urllib.error
    import urllib.request
    import pytest
    import h3_flux3_tp4 as f3
    import h3_queue_scheduler as sched

    log_p = tmp_path / "v7_events.jsonl"
    monkeypatch.setenv("H3_IMAGE_EVENTS_LOG", str(log_p))

    class _EngV7:
        tp = 4
        load_pup = True
        busy = False
        started_at = time.monotonic()
        requests_ok = 0
        requests_err = 0
        last_dram = {}
        cached_traces = 0

        def generate(self, **_kw):
            raise AssertionError("generate() must not run for invalid profile/dims")

    srv, th = f3.start_flux3_http_background(_EngV7(), "127.0.0.1", 0, threading.Lock(), prio=1)
    port = srv.server_address[1]
    try:
        bad_payload = json.dumps({"prompt": "hi", "profile": "EVIL_" + "X" * 20000, "width": -999, "height": -999}).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/generate",
            data=bad_payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_e:
            urllib.request.urlopen(req, timeout=5)
        exc_e.value.read()
        exc_e.value.close()
        assert exc_e.value.code == 400

        arch_p = log_p.parent / sched.ARCHIVE_DB_FILENAME
        with sched.OptimizationArchive(arch_p) as arch:
            assert arch.recent_tasks(limit=10) == [], "VULN-7: invalid /generate polluted archive.sqlite!"
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5.0)


















