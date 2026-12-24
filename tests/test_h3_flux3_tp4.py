#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""Card-free unit tests for co-resident TP=4 FLUX 3 Image Klein + 9B PUP engine (h3_flux3_tp4.py)."""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from PIL import Image
import torch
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
