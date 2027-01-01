# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Card-free h6_stack_fast, h6_server_fast, checkpoint/LoRA hot-swap, NVMe weight cache, and telemetry unit tests."""

from __future__ import annotations

import json
import os
import socket
import sys

import pytest
torch = pytest.importorskip("torch")

TOOLS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "comfyui")
ENGINE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tt_minimax_h3")
for _p in (ENGINE_DIR, TOOLS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def test_h6_restart_ctx_invalidation_and_server_guard():
    """Red-first gate: server restarts must invalidate client ctx_lru/seen before rope_freqs skip,
    and h6_server_fast must reply ok=False on ctx ValueError instead of crashing the resident daemon."""
    import ast
    from pathlib import Path

    srv_path = Path(ENGINE_DIR) / "h6_server_fast.py" if "ENGINE_DIR" in globals() else Path(ENGINE_DIR) / "h6_server_fast.py"
    nodes_path = Path(TOOLS_DIR) / "h6_nodes.py"

    # 1. Server side: eng.set_context(...) must be inside a try/except ValueError handler,
    #    and the client request try-block must isolate unexpected Exception instead of exiting main().
    srv_src = srv_path.read_text(encoding="utf-8")
    srv_tree = ast.parse(srv_src)
    set_ctx_guarded = False
    client_loop_exception_guarded = False
    for node in ast.walk(srv_tree):
        if isinstance(node, ast.Try):
            has_val_err = any(
                isinstance(h.type, ast.Name) and h.type.id == "ValueError"
                or (isinstance(h.type, ast.Tuple) and any(isinstance(e, ast.Name) and e.id == "ValueError" for e in h.type.elts))
                for h in node.handlers
            )
            if has_val_err:
                for sub in ast.walk(ast.Module(body=node.body, type_ignores=[])):
                    if isinstance(sub, ast.Attribute) and sub.attr == "set_context":
                        set_ctx_guarded = True
            has_exc = any(
                isinstance(h.type, ast.Name) and h.type.id == "Exception"
                for h in node.handlers
            )
            if has_exc:
                for sub in ast.walk(ast.Module(body=node.body, type_ignores=[])):
                    if isinstance(sub, ast.Constant) and sub.value == "set_profile":
                        client_loop_exception_guarded = True
    assert set_ctx_guarded, "h6_server_fast.py must catch ValueError around eng.set_context() to avoid daemon crash"
    assert client_loop_exception_guarded, "h6_server_fast.py request loop must catch Exception to isolate bad clients"

    # 2. Client side: fwd() must refresh _Card.connect() even when srv_oncard is already set,
    #    _fast_both_fwd must refresh connection before skipping rope_freqs, and patch() must track _Card.ident.
    nodes_src = nodes_path.read_text(encoding="utf-8")
    assert "if _OC[\"ok\"] and _Card.srv_oncard is None and _OC.get(\"sock\"):" not in nodes_src, (
        "fwd() must not gate _Card.connect() on _Card.srv_oncard is None (stale ctx_lru after h3-ckpt restart)"
    )
    assert 'seen.get("ident")' in nodes_src or 'seen["ident"]' in nodes_src, (
        "patch() must track _Card.ident in seen so cached ComfyUI models resend ctx after server restart"
    )
    # Locate _fast_both_fwd and verify _Card.connect runs before consulting _Card.ctx_lru
    fb_start = nodes_src.index("def _fast_both_fwd(")
    fb_end = nodes_src.index("def fwd(", fb_start)
    fb_body = nodes_src[fb_start:fb_end]
    assert "_Card.connect(" in fb_body and fb_body.index("_Card.connect(") < fb_body.index("_Card.ctx_lru"), (
        "_fast_both_fwd must call _Card.connect() before checking sig in _Card.ctx_lru"
    )


def test_h6_server_partial_timeout_drops_and_profile_file_updates_ready():
    """Red-first gate (P1 #8 + P2 #14): partial-frame socket.timeout must raise ConnectionError (never desync),
    and .profile file switch must update h6.ready."""
    import importlib
    import inspect
    import struct
    import types
    from pathlib import Path

    ttnn_stub = types.ModuleType("ttnn")
    ttnn_stub.__file__ = ""
    ttnn_stub.__getattr__ = lambda _n: object()  # type: ignore[method-assign]
    stubs = {
        "ttnn": ttnn_stub,
        "h6_stack_fast": types.SimpleNamespace(CTX_CACHE_MAX=4, DEFAULT_RS_NUM_LINKS=6, H3FastStack=object, ONCARD_MODES=("off", "final", "both"), PROFILES=("bfp8_sparse",)),
        "h7_vae_fast": types.SimpleNamespace(H3FastVAEDecoder=object),
        "h7_vae_enc_fast": types.SimpleNamespace(H3FastVAEEncoder=object),
    }
    saved = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    try:
        import h6_server_fast as srv  # noqa: E402
        importlib.reload(srv)

        class _IdleTimeoutSock:
            def gettimeout(self):
                return 5.0
            def settimeout(self, _t):
                pass
            def recv_into(self, _mv, _n):
                raise socket.timeout("idle")

        with pytest.raises(socket.timeout):
            srv._recv(_IdleTimeoutSock())

        class _PartialHdrTimeoutSock:
            def __init__(self):
                self.calls = 0
            def gettimeout(self):
                return 5.0
            def settimeout(self, _t):
                pass
            def recv_into(self, mv, _n):
                self.calls += 1
                if self.calls == 1:
                    mv[0:2] = b"\x10\x00"
                    return 2
                raise socket.timeout("stalled mid-header")

        with pytest.raises(ConnectionError, match="partial"):
            srv._recv(_PartialHdrTimeoutSock())

        class _MidBodyTimeoutSock:
            def __init__(self):
                self.chunks = [struct.pack("<I", 10), struct.pack("<Q", 0)]
            def gettimeout(self):
                return 5.0
            def settimeout(self, _t):
                pass
            def recv_into(self, mv, n):
                if self.chunks:
                    b = self.chunks.pop(0)
                    k = min(len(b), n)
                    mv[:k] = b[:k]
                    return k
                raise socket.timeout("stalled mid-body")

        with pytest.raises(ConnectionError, match="partial"):
            srv._recv(_MidBodyTimeoutSock())

        # .profile file switch handler must update ready_info["profile"] and write a.ready
        src = Path(inspect.getsourcefile(srv)).read_text(encoding="utf-8")
        pf_start = src.index("if os.path.exists(profile_file):")
        pf_end = src.index("return False", pf_start)
        pf_body = src[pf_start:pf_end]
        assert 'ready_info["profile"] = eng.profile' in pf_body and (
            "_atomic_write_json(a.ready, ready_info" in pf_body
            or "_atomic_write_json(a.ready, ready_snap" in pf_body
        )
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_tp4_stack_config_fabric_and_links():
    """Red-first gate (4-card K4): H3FastStack must accept tp in (2, 4), cap K4 links to 2,
    use FABRIC_1D_RING for tp=4, and provide tile-divisible swept TP=4 MinimalMatmulConfig constants."""
    import importlib.util
    import types
    from pathlib import Path

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.__path__ = []
    fake_ttnn.bfloat16 = "bf16"
    fake_ttnn.bfloat8_b = "bfp8"
    fake_ttnn.float32 = "f32"
    fake_ttnn.int32 = "i32"
    fake_ttnn.uint32 = "u32"
    fake_ttnn.TILE_LAYOUT = "TILE"
    fake_ttnn.ROW_MAJOR_LAYOUT = "RM"
    fake_ttnn.DRAM_MEMORY_CONFIG = "DRAM"
    fake_ttnn.Topology = types.SimpleNamespace(Linear="L", Ring="R")
    fake_ttnn.FabricConfig = types.SimpleNamespace(FABRIC_1D="1D", FABRIC_1D_RING="1DR", DISABLED="OFF")
    fake_ttnn.MathFidelity = types.SimpleNamespace(LoFi="LoFi", HiFi2="HiFi2", HiFi4="HiFi4")
    fake_ttnn.device = types.SimpleNamespace(Arch=types.SimpleNamespace(BLACKHOLE="BH"))
    fake_ttnn.MeshDevice = object
    fake_ttnn.Tensor = object
    fake_ttnn.SDPAProgramConfig = object
    fake_ttnn.MinimalMatmulConfig = lambda **kw: kw
    fake_ttnn.DataType = object
    fake_mods = {
        "ttnn": fake_ttnn,
        "models": types.ModuleType("models"),
        "models.tt_dit": types.ModuleType("models.tt_dit"),
        "models.tt_dit.models": types.ModuleType("models.tt_dit.models"),
        "models.tt_dit.models.transformers": types.ModuleType("models.tt_dit.models.transformers"),
        "models.tt_dit.models.transformers.minimax_h3": types.ModuleType("models.tt_dit.models.transformers.minimax_h3"),
        "models.tt_dit.models.transformers.minimax_h3.adaln_tilerow": types.SimpleNamespace(
            tilerow_remap=lambda *a, **k: (None, None)
        ),
        "models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3": types.SimpleNamespace(
            prepare_rope_tables=lambda *a, **k: (None, None),
            rope_channel_permutation=lambda *a, **k: None,
        ),
        "models.tt_dit.utils": types.ModuleType("models.tt_dit.utils"),
        "models.tt_dit.utils.mochi": types.SimpleNamespace(get_rot_transformation_mat=lambda: torch.eye(32)),
        "models.tt_dit.utils.tensor": types.SimpleNamespace(prepare_for_fused_swiglu=lambda w, **k: w),
        "h3_bh_kernels": types.SimpleNamespace(
            H3BlackholeKernels=object,
            SPARSE_ADAPTIVE_DELTA_LOGIT=1.0,
            SPARSE_HDIM_SQRT=128.0**0.5,
            adaptive_k_min_for_plan=lambda p, k: k,
            build_multiref_route_plan=lambda *a, **k: {},
        ),
    }
    saved = {k: sys.modules.get(k) for k in fake_mods}
    try:
        sys.modules.update(fake_mods)
        spec = importlib.util.spec_from_file_location("_h6_tp4_test", str(eng_dir / "h6_stack_fast.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        assert hasattr(mod, "VALID_TP_SIZES") and tuple(mod.VALID_TP_SIZES) == (2, 4)
        assert hasattr(mod, "K4_MAX_LINKS") and int(mod.K4_MAX_LINKS) == 2
        assert hasattr(mod, "MM_CFG_TP4_LOFI_FC1")
        _, fc1_k, fc1_n, _, _ = mod.MM_CFG_TP4_LOFI_FC1
        assert (168 % fc1_k) == 0 and (224 % fc1_n) == 0 and (fc1_n % 2) == 0
        _, qkv_k, qkv_n, _, _ = mod.MM_CFG_TP4_LOFI_QKV
        assert (168 % qkv_k) == 0 and (56 % qkv_n) == 0
        _, fc2_k, fc2_n, _, _ = mod.MM_CFG_TP4_LOFI_FC2
        assert (112 % fc2_k) == 0 and (168 % fc2_n) == 0
        src_text = (eng_dir / "h6_stack_fast.py").read_text(encoding="utf-8")
        assert "FABRIC_1D_RING" in src_text
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_priority_device_lock_prefers_minimax_over_flux3():
    """Red-first gate (unified 4-card scheduler): PriorityDeviceLock must let PRIO_MINIMAX (0)
    preempt queued PRIO_FLUX3 (1) waiters and always release cleanly on exception."""
    import importlib.util
    import threading
    import time
    import types
    from pathlib import Path

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    fake_mods = {
        "h6_stack_fast": types.SimpleNamespace(
            CTX_CACHE_MAX=4, DEFAULT_RS_NUM_LINKS=6, ONCARD_MODES=("both",), PROFILES=("bfp8_sparse",), H3FastStack=object
        ),
        "h7_vae_enc_fast": types.SimpleNamespace(H3FastVAEEncoder=object),
        "h7_vae_fast": types.SimpleNamespace(H3FastVAEDecoder=object),
    }
    saved = {k: sys.modules.get(k) for k in fake_mods}
    try:
        sys.modules.update(fake_mods)
        spec = importlib.util.spec_from_file_location("_srv_prio_test", str(eng_dir / "h6_server_fast.py"))
        srv = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(srv)

        assert hasattr(srv, "PriorityDeviceLock")
        assert srv.PRIO_MINIMAX < srv.PRIO_FLUX3
        lock = srv.PriorityDeviceLock()

        order: list[str] = []
        flux_waiting = threading.Event()
        h3_waiting = threading.Event()

        def _flux_worker():
            flux_waiting.set()
            with lock.acquire(srv.PRIO_FLUX3):
                order.append("flux")

        def _h3_worker():
            h3_waiting.set()
            with lock.acquire(srv.PRIO_MINIMAX):
                order.append("minimax")

        with lock.acquire(srv.PRIO_MINIMAX):
            t_flux = threading.Thread(target=_flux_worker)
            t_flux.start()
            flux_waiting.wait(timeout=2.0)
            time.sleep(0.03)
            t_h3 = threading.Thread(target=_h3_worker)
            t_h3.start()
            h3_waiting.wait(timeout=2.0)
            time.sleep(0.03)
        t_flux.join(timeout=2.0)
        t_h3.join(timeout=2.0)
        assert order == ["minimax", "flux"], f"Expected MiniMax H3 to preempt queued FLUX 3, got {order}"

        with pytest.raises(RuntimeError, match="boom"):
            with lock.acquire(srv.PRIO_MINIMAX):
                raise RuntimeError("boom")
        with lock.acquire(srv.PRIO_FLUX3):
            order.append("flux_after_err")
        assert order[-1] == "flux_after_err"
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_pristine_bf16_coresidency_auto_enables_ram_swap_and_bfp8_image(monkeypatch):
    """Track 2 red-first: pristine_bf16 + co-resident --image-ckpt must auto-enable ram_swap + bfp8_sparse image to avoid 1.95 GiB DRAM OOM."""
    import importlib
    import types

    fake_stack = types.ModuleType("h6_stack_fast")
    fake_stack.CTX_CACHE_MAX = 8
    fake_stack.DEFAULT_RS_NUM_LINKS = 2
    fake_stack.ONCARD_MODES = ("off", "final", "both")
    fake_stack.PROFILES = ("bfp8_sparse", "pristine", "pristine_bf16")
    fake_stack.H3FastStack = object
    fake_dec = types.ModuleType("h7_vae_fast")
    fake_dec.H3FastVAEDecoder = object
    fake_enc = types.ModuleType("h7_vae_enc_fast")
    fake_enc.H3FastVAEEncoder = object
    monkeypatch.setitem(sys.modules, "h6_stack_fast", fake_stack)
    monkeypatch.setitem(sys.modules, "h7_vae_fast", fake_dec)
    monkeypatch.setitem(sys.modules, "h7_vae_enc_fast", fake_enc)
    sys.modules.pop("h6_server_fast", None)
    srv = importlib.import_module("h6_server_fast")

    use_swap, dmode, img_prof = srv._resolve_image_coresidency("pristine_bf16", "/path/img.safetensors", False)
    assert use_swap is True
    assert dmode == "ram_swap"
    assert img_prof == "bfp8_sparse"

    # Normal bfp8_sparse keeps Mode A all_resident untouched
    use_swap2, dmode2, img_prof2 = srv._resolve_image_coresidency("bfp8_sparse", "/path/img.safetensors", False)
    assert use_swap2 is False
    assert dmode2 == "all_resident"
    assert img_prof2 == "bfp8_sparse"

    # Explicit --dit-ram-swap still honored on non-bf16
    use_swap3, dmode3, img_prof3 = srv._resolve_image_coresidency("pristine", "/path/img.safetensors", True)
    assert use_swap3 is True
    assert dmode3 == "ram_swap"
    assert img_prof3 == "pristine"

    # No image_ckpt keeps all_resident and no swap
    use_swap4, dmode4, img_prof4 = srv._resolve_image_coresidency("pristine_bf16", None, False)
    assert use_swap4 is False
    assert dmode4 == "all_resident"
    assert img_prof4 == "pristine_bf16"

    # Optional H6_IMAGE_PROFILE override lets :8199 run pristine HiFi2 independently of Video bfp8_sparse
    monkeypatch.setenv("H6_IMAGE_PROFILE", "pristine")
    use_swap5, dmode5, img_prof5 = srv._resolve_image_coresidency("bfp8_sparse", "/path/img.safetensors", False)
    assert use_swap5 is False
    assert dmode5 == "all_resident"
    assert img_prof5 == "pristine"

    # Under pristine_bf16 Video Gold Master, H6_IMAGE_PROFILE=pristine still uses ram_swap safely (never BF16 double-load)
    use_swap6, dmode6, img_prof6 = srv._resolve_image_coresidency("pristine_bf16", "/path/img.safetensors", False)
    assert use_swap6 is True
    assert dmode6 == "ram_swap"
    assert img_prof6 == "pristine"

    # Reject unsupported H6_IMAGE_PROFILE or pristine_bf16 double-load
    monkeypatch.setenv("H6_IMAGE_PROFILE", "invalid_prof")
    with pytest.raises(ValueError, match="H6_IMAGE_PROFILE"):
        srv._resolve_image_coresidency("bfp8_sparse", "/path/img.safetensors", False)
    monkeypatch.setenv("H6_IMAGE_PROFILE", "pristine_bf16")
    with pytest.raises(ValueError, match="H6_IMAGE_PROFILE"):
        srv._resolve_image_coresidency("bfp8_sparse", "/path/img.safetensors", False)

    # Verify run_image_pdd_loop gates ROW_MAJOR mods on _can_use_bh_fast() and allocates owned tiled mods
    # (never evicting earlier PDD steps through the 2-entry _stage_step_mods LRU when profile=='pristine').
    from pathlib import Path

    stack_src = Path(ENGINE_DIR, "h6_stack_fast.py").read_text(encoding="utf-8")
    assert "use_rm = self._can_use_bh_fast() and self._can_use_rm_mod()" in stack_src
    pdd_idx = stack_src.index("def run_image_pdd_loop(")
    pdd_body = stack_src[pdd_idx : pdd_idx + 7000]
    assert "self._stage_step_mods(" not in pdd_body


def test_floor9_server_switch_ckpt_path_allowlist_and_cwe22(monkeypatch, tmp_path) -> None:
    """Track 2 red-first: switch_ckpt RPC strictly allow-lists fl2va/ref2va inside base_ckpt dir (CWE-22 safe)."""
    import importlib
    import types

    fake_stack = types.ModuleType("h6_stack_fast")
    fake_stack.CTX_CACHE_MAX = 8
    fake_stack.DEFAULT_RS_NUM_LINKS = 2
    fake_stack.ONCARD_MODES = ("off", "final", "both")
    fake_stack.PROFILES = ("bfp8_sparse", "pristine", "pristine_bf16")
    fake_stack.H3FastStack = object
    fake_dec = types.ModuleType("h7_vae_fast")
    fake_dec.H3FastVAEDecoder = object
    fake_enc = types.ModuleType("h7_vae_enc_fast")
    fake_enc.H3FastVAEEncoder = object
    monkeypatch.setitem(sys.modules, "h6_stack_fast", fake_stack)
    monkeypatch.setitem(sys.modules, "h7_vae_fast", fake_dec)
    monkeypatch.setitem(sys.modules, "h7_vae_enc_fast", fake_enc)
    sys.modules.pop("h6_server_fast", None)
    srv = importlib.import_module("h6_server_fast")

    fl_p = tmp_path / "minimax_h3_fl2va_pruned_bf16.safetensors"
    rf_p = tmp_path / "minimax_h3_ref2va_pruned_bf16.safetensors"
    fl_p.write_bytes(b"fl")
    rf_p.write_bytes(b"rf")

    assert srv._resolve_switch_ckpt_path("fl2va", str(fl_p)) == str(fl_p.resolve())
    assert srv._resolve_switch_ckpt_path("ref2va", str(fl_p)) == str(rf_p.resolve())
    assert srv._resolve_switch_ckpt_path(str(rf_p), str(fl_p)) == str(rf_p.resolve())

    for bad in ("../escape.safetensors", "/etc/passwd", "image", "", str(tmp_path / "other.safetensors")):
        with pytest.raises(ValueError):
            srv._resolve_switch_ckpt_path(bad, str(fl_p))


def test_floor9_weight_cache_manifest_validation_cwe22_and_corrupt_rebuild(tmp_path) -> None:
    """Track 3 red-first: h3_weight_cache validates manifest, sizes, mtime/size, CWE-22 containment, and corrupt files."""
    import h3_weight_cache as wc

    src = tmp_path / "model.safetensors"
    src.write_bytes(b"0123456789abcdef")
    root = tmp_path / "cache_root"

    cdir = wc.resolve_cache_dir(root, src, component="dit", sig={"tp": 4, "profile": "bfp8_sparse"})
    assert str(cdir).startswith(str(root.resolve()))

    # Missing manifest -> invalid
    assert wc.validate_cache_dir(cdir, src, expected_files=("b0_qkv.tensorbin",), sig={"tp": 4, "profile": "bfp8_sparse"}) is False

    # Write tensor + atomic manifest -> valid
    cdir.mkdir(parents=True, exist_ok=True)
    tpath = wc.safe_tensor_path(cdir, "b0_qkv.tensorbin")
    tpath.write_bytes(b"ABCD1234")
    wc.write_manifest_atomic(cdir, src, files=("b0_qkv.tensorbin",), sig={"tp": 4, "profile": "bfp8_sparse"})
    assert wc.validate_cache_dir(cdir, src, expected_files=("b0_qkv.tensorbin",), sig={"tp": 4, "profile": "bfp8_sparse"}) is True

    # Truncated tensor -> MUST fail validation
    tpath.write_bytes(b"AB")
    assert wc.validate_cache_dir(cdir, src, expected_files=("b0_qkv.tensorbin",), sig={"tp": 4, "profile": "bfp8_sparse"}) is False
    tpath.write_bytes(b"ABCD1234")

    # Signature mismatch -> MUST fail validation
    assert wc.validate_cache_dir(cdir, src, expected_files=("b0_qkv.tensorbin",), sig={"tp": 2, "profile": "bfp8_sparse"}) is False

    # CWE-22 traversal in tensor name -> MUST raise ValueError
    for bad_name in ("../escape.tensorbin", "/tmp/evil.tensorbin", "sub/a.tensorbin", ""):
        with pytest.raises(ValueError):
            wc.safe_tensor_path(cdir, bad_name)


def test_floor9_cancellation_drops_socket_resets_oc_and_cleans_streams(monkeypatch, tmp_path) -> None:
    """Track 4 red-first: mid-render interruption drops h6 sockets, cleans /tmp/h3_stream_* files, and DecodeAV supports -16 LUFS."""
    import h3_3card_nodes as c3
    import numpy as np

    opt = c3.TTMiniMaxH3DecodeAV.INPUT_TYPES()["optional"]
    assert list(opt.keys()) == ["fps", "normalize_lufs"]

    # 1. Verify _call_h6_raw drops pooled socket even on BaseException (e.g., KeyboardInterrupt / InterruptProcessing)
    dropped: list[str] = []
    closed = [0]

    class _FakeSock:
        def sendall(self, _b):
            raise KeyboardInterrupt("user cancel")
        def close(self):
            closed[0] += 1

    monkeypatch.setattr(c3._H6SockPool, "acquire", classmethod(lambda cls, p: (_FakeSock(), True)))
    monkeypatch.setattr(c3._H6SockPool, "drop", classmethod(lambda cls, p: dropped.append(p)))
    with pytest.raises(KeyboardInterrupt):
        c3._call_h6_raw("/tmp/fake_h6.sock", "vae_batch_z", {"x": torch.zeros((1, 2), dtype=torch.bfloat16)})
    assert dropped == ["/tmp/fake_h6.sock"]

    # 2. Verify TTMiniMaxH3DecodeAV applies -16 LUFS BEFORE _preencode_aac_track and cleans streams on cancel
    preencoded_peaks: list[float] = []
    sr = 32000
    t = np.arange(sr, dtype=np.float32) / float(sr)
    quiet_wf = torch.from_numpy(
        np.stack([0.02 * np.sin(2 * np.pi * 800 * t), 0.02 * np.sin(2 * np.pi * 801 * t)], axis=0)[None, :, :]
    )

    class _FakeVVae:
        def decode(self, z):
            return torch.zeros((1, 24, 64, 64, 3), dtype=torch.float32)

    monkeypatch.setattr(c3, "arm_all_runtime_fast_paths", lambda: None)
    monkeypatch.setattr(c3, "_decode_audio_latent_exact", lambda _a, _s: {"waveform": quiet_wf.clone(), "sample_rate": sr})
    monkeypatch.setattr(c3, "_preencode_aac_track", lambda aud, _nf, _fps: (preencoded_peaks.append(float(aud["waveform"].abs().max())), True)[1])
    monkeypatch.setattr(c3, "_build_comfy_video_from_components", lambda imgs, aud, fps: ("VID", imgs, aud))

    node = c3.TTMiniMaxH3DecodeAV()
    _vid, _imgs, out_aud = node.decode({"samples": torch.zeros((1, 24, 1, 4, 4))}, _FakeVVae(), object(), fps=24.0, normalize_lufs=-16.0)
    assert float(out_aud["waveform"].abs().max()) > 0.12, "normalize_lufs=-16.0 did not boost quiet audio"

    # Cancellation inside video decode MUST call discard_preencoded_streams()
    discarded = [0]
    monkeypatch.setattr(c3, "discard_preencoded_streams", lambda: discarded.__setitem__(0, discarded[0] + 1))

    class _CancelVVae:
        def decode(self, _z):
            raise KeyboardInterrupt("mid-decode cancel")

    with pytest.raises(KeyboardInterrupt):
        node.decode({"samples": torch.zeros((1, 24, 1, 4, 4))}, _CancelVVae(), object(), fps=24.0, normalize_lufs=0.0)
    assert discarded[0] == 1


def test_floor9_h6_stack_switch_ckpt_in_place_dma_zero_alloc_and_validation(monkeypatch, tmp_path) -> None:
    """Track 2 red-first: H3FastStack.switch_ckpt swaps weights in-place via copy_host_to_device_tensor with 0 allocs."""
    from collections import OrderedDict
    from pathlib import Path
    import test_h3_image_floor6 as f6

    class _FakeTT:
        def __init__(self, tag: str, val: float = 0.0):
            self.tag = tag
            self.val = float(val)
            self.allocated = True
        def cpu(self):
            return _FakeTT(f"host:{self.tag}", self.val)
        def is_allocated(self):
            return self.allocated

    copied: list[tuple[str, str, float]] = []
    deallocs: list[str] = []
    smod = f6._load_mod_with_stubs("_h6_st_f9_swap", Path(ENGINE_DIR) / "h6_stack_fast.py")
    smod.ttnn.synchronize_device = lambda _m: None
    smod.ttnn.deallocate = lambda t: (setattr(t, "allocated", False), deallocs.append(getattr(t, "tag", "?")))[0]
    smod.ttnn.copy_host_to_device_tensor = lambda src, dst: (
        setattr(dst, "val", src.val),
        copied.append((src.tag, dst.tag, src.val)),
    )[0]

    p_fl = tmp_path / "minimax_h3_fl2va_pruned_bf16.safetensors"
    p_rf = tmp_path / "minimax_h3_ref2va_pruned_bf16.safetensors"
    p_fl.write_bytes(b"fl")
    p_rf.write_bytes(b"rf")

    def _make_bundle(val: float):
        return {
            "W": [{"n1": _FakeTT(f"h_n1_{val}", val), "qkv": _FakeTT(f"h_qkv_{val}", val)}],
            "oc_dev": {"nw": _FakeTT(f"h_nw_{val}", val), "vw": _FakeTT(f"h_vw_{val}", val)},
            "tr_w": {
                "cond_w": _FakeTT(f"h_cw_{val}", val),
                "cond_b": _FakeTT(f"h_cb_{val}", val),
                "final_n": _FakeTT(f"h_fn_{val}", val),
                "blocks": [{"n1": _FakeTT(f"h_tr_n1_{val}", val)}],
            },
            "adaln": [(torch.full((6, 8), val), torch.full((6,), val))],
            "norm1_host": [torch.full((4,), val)],
            "norm2_host": [torch.full((4,), val)],
            "_adaln_w_all": torch.full((6, 8), val),
            "_adaln_b_all": torch.full((6,), val),
            "_norm1_stack": torch.full((1, 1, 4), val),
            "_norm2_stack": torch.full((1, 1, 4), val),
            "_adaln_wb_fold_t": torch.full((9, 6), val),
            "oc_w": {"norm_w": torch.full((4,), val)},
            "adaln_t_table": torch.full((4, 8), val),
            "rope_inv_freq": torch.full((4,), val),
        }

    stk = object.__new__(smod.H3FastStack)
    stk.ckpt = str(p_fl.resolve())
    stk.mesh = "mesh"
    stk.lora = None
    stk.nblocks = 1
    stk.audio_enabled = True
    stk.pdd_steps = 1
    stk.oc_level = "both"
    stk._blocks_on_device = True
    stk._out_lofi_loaded = False
    stk._step_traces = {}
    stk._host_swap_w = []
    stk.W = [{"n1": _FakeTT("dev_n1", 1.0), "qkv": _FakeTT("dev_qkv", 1.0)}]
    stk.oc_dev = {"nw": _FakeTT("dev_nw", 1.0), "vw": _FakeTT("dev_vw", 1.0)}
    stk.tr_w = {
        "cond_w": _FakeTT("dev_cw", 1.0),
        "cond_b": _FakeTT("dev_cb", 1.0),
        "final_n": _FakeTT("dev_fn", 1.0),
        "blocks": [{"n1": _FakeTT("dev_tr_n1", 1.0)}],
    }
    stk.adaln = [(torch.full((6, 8), 1.0), torch.full((6,), 1.0))]
    stk.norm1_host = [torch.full((4,), 1.0)]
    stk.norm2_host = [torch.full((4,), 1.0)]
    stk._adaln_w_all = torch.full((6, 8), 1.0)
    stk._adaln_b_all = torch.full((6,), 1.0)
    stk._norm1_stack = torch.full((1, 1, 4), 1.0)
    stk._norm2_stack = torch.full((1, 1, 4), 1.0)
    stk._adaln_wb_fold_t = torch.full((9, 6), 1.0)
    stk.oc_w = {"norm_w": torch.full((4,), 1.0)}
    stk.adaln_t_table = torch.full((4, 8), 1.0)
    stk.rope_inv_freq = torch.full((4,), 1.0)
    stk._ctx_cache = {"geom_keep": {"tag": "preserved"}}
    stk._mod_dev_cache = {"m1": _FakeTT("mod1", 1.0)}
    stk._mod_rm_dev_cache = {"mr1": _FakeTT("modrm1", 1.0)}
    stk._txt_sp_cache = OrderedDict([("t1", _FakeTT("txt1", 1.0))])
    stk._route_cache = {}
    stk._route_caches = OrderedDict([("r1", {"routes": {0: _FakeTT("rt1", 1.0)}})])
    stk._route_cache_key = "r1"
    stk._ckpt_host_bundles = {}
    stk.st = None

    monkeypatch.setattr(stk, "_build_host_bundle_from_ckpt", lambda path: _make_bundle(2.0))
    monkeypatch.setattr(stk, "_reopen_st", lambda path: None)

    orig_ids = (id(stk.W[0]["qkv"]), id(stk.oc_dev["vw"]), id(stk.tr_w["cond_w"]))
    res = stk.switch_ckpt(str(p_rf))
    assert res["ok"] is True
    assert res["ckpt"] == str(p_rf.resolve())
    assert (id(stk.W[0]["qkv"]), id(stk.oc_dev["vw"]), id(stk.tr_w["cond_w"])) == orig_ids  # ZERO device reallocs!
    assert stk.W[0]["qkv"].val == 2.0
    assert stk.oc_dev["vw"].val == 2.0
    assert stk.tr_w["cond_w"].val == 2.0
    assert float(stk.oc_w["norm_w"][0]) == 2.0
    assert stk._ctx_cache == {"geom_keep": {"tag": "preserved"}}  # Geometry cache preserved!
    assert not stk._mod_dev_cache and not stk._mod_rm_dev_cache and not stk._txt_sp_cache and not stk._route_caches

    # Switch back -> hits cached fl2va bundle (ZERO _build_host_bundle_from_ckpt call!)
    monkeypatch.setattr(stk, "_build_host_bundle_from_ckpt", lambda _p: (_ for _ in ()).throw(AssertionError("should hit bundle cache")))
    res2 = stk.switch_ckpt(str(p_fl))
    assert res2["cached_bundle"] is True
    assert stk.W[0]["qkv"].val == 1.0
    assert stk.tr_w["cond_w"].val == 1.0

    # Active LoRA must refuse hot-swap cleanly
    stk.lora = object()
    with pytest.raises(ValueError, match="(?i)lora"):
        stk.switch_ckpt(str(p_rf))


def test_saudit_floor9_vuln1_vuln2_mode_b_and_out_lofi_stale_weight_corruption(monkeypatch, tmp_path) -> None:
    """/saudit VULN-1 & VULN-2 red-first: Mode B _host_swap_w and post-lofi cached bundle must never corrupt swapped weights."""
    from collections import OrderedDict
    from pathlib import Path
    import test_h3_image_floor6 as f6

    class _FakeTT:
        def __init__(self, tag: str, val: float):
            self.tag = tag
            self.val = float(val)
        def cpu(self):
            return _FakeTT(f"h:{self.tag}", self.val)
        def is_allocated(self):
            return True

    smod = f6._load_mod_with_stubs("_h6_st_f9_saudit", Path(ENGINE_DIR) / "h6_stack_fast.py")
    smod.ttnn.synchronize_device = lambda _m: None
    smod.ttnn.deallocate = lambda _t: None
    smod.ttnn.copy_host_to_device_tensor = lambda src, dst: setattr(dst, "val", src.val)

    p_fl = tmp_path / "minimax_h3_fl2va_pruned_bf16.safetensors"
    p_rf = tmp_path / "minimax_h3_ref2va_pruned_bf16.safetensors"
    p_fl.write_bytes(b"fl")
    p_rf.write_bytes(b"rf")

    def _bundle(val: float, with_lofi: bool):
        blk = {"n1": _FakeTT("n1", val), "qkv": _FakeTT("qkv", val), "out": _FakeTT("out", val), "fc1": _FakeTT("fc1", val), "fc2": _FakeTT("fc2", val)}
        if with_lofi:
            blk["out_lofi"] = _FakeTT("out_lofi", val)
        return {
            "W": [blk], "oc_dev": {}, "tr_w": {}, "adaln": [], "norm1_host": [], "norm2_host": [],
            "_adaln_w_all": None, "_adaln_b_all": None, "_norm1_stack": None, "_norm2_stack": None,
            "_adaln_wb_fold_t": None, "oc_w": {}, "adaln_t_table": None, "rope_inv_freq": None,
        }

    stk = object.__new__(smod.H3FastStack)
    stk.ckpt = str(p_fl.resolve())
    stk.mesh = "mesh"
    stk.lora = None
    stk.nblocks = 1
    stk.audio_enabled = True
    stk.pdd_steps = 1
    stk.oc_level = "off"
    stk.oc_dev = {}
    stk.tr_w = {}
    stk._blocks_on_device = True
    stk._out_lofi_loaded = False
    stk._step_traces = {}
    stk.W = [{"n1": _FakeTT("d_n1", 1.0), "qkv": _FakeTT("d_qkv", 1.0), "out": _FakeTT("d_out", 1.0), "fc1": _FakeTT("d_fc1", 1.0), "fc2": _FakeTT("d_fc2", 1.0)}]
    # VULN-2 setup: Mode B previously populated _host_swap_w with fl2va (1.0), then reloaded to device
    stk._host_swap_w = [{"qkv": _FakeTT("sw_qkv", 1.0), "out": _FakeTT("sw_out", 1.0), "fc1": _FakeTT("sw_fc1", 1.0), "fc2": _FakeTT("sw_fc2", 1.0)}]
    stk.adaln = []; stk.norm1_host = []; stk.norm2_host = []
    stk._adaln_w_all = stk._adaln_b_all = stk._norm1_stack = stk._norm2_stack = stk._adaln_wb_fold_t = None
    stk.oc_w = {}; stk.adaln_t_table = None; stk.rope_inv_freq = None
    stk._ctx_cache = {}; stk._mod_dev_cache = {}; stk._mod_rm_dev_cache = {}; stk._txt_sp_cache = OrderedDict()
    stk._route_cache = {}; stk._route_caches = OrderedDict(); stk._route_cache_key = None
    stk._ckpt_host_bundles = {}
    stk.st = None

    rebuild_calls = [0]
    def _fake_build(path: str):
        rebuild_calls[0] += 1
        val = 2.0 if "ref2va" in path else 1.0
        return _bundle(val, with_lofi=stk._out_lofi_loaded)

    monkeypatch.setattr(stk, "_build_host_bundle_from_ckpt", _fake_build)
    monkeypatch.setattr(stk, "_reopen_st", lambda _p: None)

    # Switch fl2va -> ref2va while _blocks_on_device=True and _host_swap_w non-empty (VULN-2!)
    stk.switch_ckpt(str(p_rf))
    assert stk._host_swap_w[0]["qkv"].val == 2.0, "VULN-2: stale fl2va weights stayed in _host_swap_w after ref2va switch!"

    # VULN-1 setup: load out_lofi on ref2va (2.0), then switch back to cached fl2va bundle (built before out_lofi!)
    stk.W[0]["out_lofi"] = _FakeTT("d_out_lofi", 2.0)
    stk._out_lofi_loaded = True
    stk.switch_ckpt(str(p_fl))
    assert stk.W[0]["out_lofi"].val == 1.0, "VULN-1: stale ref2va out_lofi weights survived switch to fl2va!"


def test_saudit_floor9_vuln3_weight_cache_rejects_manifest_symlink_and_enforces_mode(tmp_path) -> None:
    """/saudit VULN-3 red-first: h3_weight_cache creates 0o700 cache dir and reads manifest via O_NOFOLLOW fd."""
    import stat as stat_mod
    import h3_weight_cache as wc

    src = tmp_path / "m.safetensors"
    src.write_bytes(b"12345678")
    root = tmp_path / "wcache"
    cdir = wc.resolve_cache_dir(root, src, component="dit", sig={"tp": 4})
    cdir.mkdir(parents=True, exist_ok=True)
    tp = wc.safe_tensor_path(cdir, "b0_qkv.tensorbin")
    tp.write_bytes(b"DATA")
    wc.write_manifest_atomic(cdir, src, files=("b0_qkv.tensorbin",), sig={"tp": 4})

    # Cache dir mode must not be group/world writable (0o700)
    mode = stat_mod.S_IMODE(cdir.stat().st_mode)
    assert (mode & 0o077) == 0, f"VULN-3: weight cache dir has overly permissive mode {oct(mode)}"

    # Replace manifest with symlink -> MUST be rejected even if target is valid JSON
    real_m = tmp_path / "external_manifest.json"
    real_m.write_text((cdir / wc.MANIFEST_FILENAME).read_text(encoding="utf-8"), encoding="utf-8")
    (cdir / wc.MANIFEST_FILENAME).unlink()
    (cdir / wc.MANIFEST_FILENAME).symlink_to(real_m)
    assert wc.validate_cache_dir(cdir, src, expected_files=("b0_qkv.tensorbin",), sig={"tp": 4}) is False


def test_floor10_alt_ckpt_loads_from_nvme_flatbuffer_cache_and_warmup_flag(monkeypatch, tmp_path) -> None:
    """Refinement #2+#4 red-first: _build_host_bundle_from_ckpt loads host tensors from NVMe flatbuffer cache; --warmup-h3-shapes."""
    import importlib
    from pathlib import Path
    import types
    import h3_weight_cache as wc
    import test_h3_image_floor6 as f6

    smod = f6._load_mod_with_stubs("_h6_st_f10_nvme", Path(ENGINE_DIR) / "h6_stack_fast.py")
    monkeypatch.setenv("H3_WEIGHT_CACHE", "1")
    monkeypatch.setenv("H3_WEIGHT_CACHE_DIR", str(tmp_path / "cache"))

    alt_ckpt = tmp_path / "minimax_h3_ref2va_pruned_bf16.safetensors"
    alt_ckpt.write_bytes(b"FAKE_ALT_CKPT_HEADER")

    eng = object.__new__(smod.H3FastStack)
    eng.tp = 4
    eng.nblocks = 1
    eng.w_dt = "bfp8"
    eng.is_bfp8 = True
    eng.profile = "bfp8_sparse"
    eng.use_halfsplit_rope = True
    eng.oc_level = "both"
    eng.audio_enabled = True
    eng.pdd_steps = 1
    eng.lora = None
    eng.lofi_sdpa_start = 2
    eng.lofi_sdpa_end = 47
    eng._out_lofi_loaded = False
    eng.tr_w = {"cond_w": "X"}
    eng.mesh = "MESH"

    sig, files = eng._dit_weight_cache_spec(want_tr=True, ckpt_path=str(alt_ckpt))
    cdir = wc.resolve_cache_dir(tmp_path / "cache", alt_ckpt, component="dit", sig=sig)
    cdir.mkdir(parents=True, exist_ok=True, mode=0o700)
    for fn in files:
        (cdir / fn).write_bytes(b"TENSORBIN_PAYLOAD")
    wc.write_manifest_atomic(cdir, alt_ckpt, files=files, sig=sig)

    load_calls: list[tuple[str, object]] = []
    monkeypatch.setattr(
        smod.ttnn,
        "load_tensor",
        lambda path, device=None: (load_calls.append((Path(path).name, device)), f"HOST:{Path(path).name}")[1],
        raising=False,
    )
    monkeypatch.setattr(eng, "_validate_alt_ckpt_compat", lambda _st: None)
    monkeypatch.setattr(
        eng,
        "_load_host_side_weights_from_st",
        lambda _st: {
            "adaln": [],
            "norm1_host": [],
            "norm2_host": [],
            "adaln_t_table": None,
            "rope_inv_freq": None,
            "oc_w": {},
            "adaln_w_all": None,
            "adaln_b_all": None,
            "adaln_wb_fold_t": None,
            "norm1_stack": None,
            "norm2_stack": None,
        },
    )

    class _DummySt:
        def __init__(self, _p):
            self.h = {}

        def get(self, k):
            raise AssertionError(f"Should NOT read raw safetensors block weight {k!r} on NVMe cache HIT!")

        def close(self):
            pass

    monkeypatch.setattr(smod, "SafetensorsMmap", _DummySt)

    bundle = eng._build_host_bundle_from_ckpt(str(alt_ckpt))
    assert len(load_calls) == len(files)
    assert all(dev is None for _, dev in load_calls), "Alt-ckpt host load MUST pass device=None!"
    assert bundle["W"][0]["qkv"] == "HOST:b0_qkv.tensorbin"
    assert bundle["oc_dev"]["nw"] == "HOST:oc_nw.tensorbin"
    assert bundle["tr_w"]["cond_w"] == "HOST:tr_cond_w.tensorbin"

    # Refinement #4: h6_server_fast defines PRIO_WARMUP > PRIO_IMAGE and --warmup-h3-shapes helper
    fake_stack = types.ModuleType("h6_stack_fast")
    fake_stack.PROFILES = ("bfp8_sparse", "pristine", "pristine_bf16")
    fake_stack.ONCARD_MODES = ("off", "io", "both")
    fake_stack.CTX_CACHE_MAX = 2
    fake_stack.DEFAULT_RS_NUM_LINKS = 2
    fake_stack.H3FastStack = object
    fake_vae = types.ModuleType("h7_vae_fast")
    fake_vae.H3FastVAEDecoder = object
    fake_enc = types.ModuleType("h7_vae_enc_fast")
    fake_enc.H3FastVAEEncoder = object
    monkeypatch.setitem(sys.modules, "h6_stack_fast", fake_stack)
    monkeypatch.setitem(sys.modules, "h7_vae_fast", fake_vae)
    monkeypatch.setitem(sys.modules, "h7_vae_enc_fast", fake_enc)
    monkeypatch.delitem(sys.modules, "h6_server_fast", raising=False)
    srv = importlib.import_module("h6_server_fast")
    assert srv.PRIO_WARMUP > srv.PRIO_IMAGE > srv.PRIO_MINIMAX
    assert callable(getattr(srv, "_run_h3_background_warmup", None))


def test_saudit_floor10_warmup_cleans_ctx_cache_and_skips_offloaded_mode_b(monkeypatch) -> None:
    """/saudit VULN-2 red-first: warmup_synthetic_step frees synthetic ctx_cache entry; bg warmup skips offloaded Mode B."""
    import contextlib
    import importlib
    from pathlib import Path
    import types
    import torch
    import test_h3_image_floor6 as f6

    smod = f6._load_mod_with_stubs("_h6_st_f10_saudit", Path(ENGINE_DIR) / "h6_stack_fast.py")
    eng = object.__new__(smod.H3FastStack)
    eng.audio_enabled = False
    eng.adaln = [(torch.zeros(6, 512), torch.zeros(6))]
    eng.oc_w = {}
    eng._ctx_cache = {}
    eng._txt_sp_cache = {"k": "v"}
    eng._sig = None
    freed_entries: list = []

    def _fake_set_ctx(rope, mod_segs, n_rows, s_tot, rope_hash=""):
        sig = (s_tot, n_rows, tuple(mod_segs), rope_hash)
        eng._sig = sig
        eng._ctx_cache[sig] = {"cos_tt": "DEV_COS"}

    eng.set_context = _fake_set_ctx
    eng.oc_level = "both"
    eng.S = 0
    eng._rebuild_sparse_plan = lambda: None
    eng.set_oncard = lambda d, s: smod.H3FastStack.set_oncard(eng, d, s)
    eng.run_io = lambda *a, **kw: {}
    eng.evict_large_ccl_bufs = lambda: None
    eng._free_ctx_entry = lambda e: freed_entries.append(e)

    eng.warmup_synthetic_step(33217, image_mode=True)
    assert eng._ctx_cache == {}, f"VULN-2: warmup left synthetic context pinned in _ctx_cache: {eng._ctx_cache}"
    assert len(freed_entries) == 1, "VULN-2: warmup did not deallocate synthetic context entry!"
    assert eng._sig is None

    # Video warmup (audio_enabled=True) must also pass real set_oncard ordering ([text, audio, video]) and clean up
    eng.audio_enabled = True
    eng.oc_w = {"pa_w": torch.zeros(3072, 128)}
    eng.warmup_synthetic_step(39488, image_mode=False)
    assert eng._ctx_cache == {}
    assert len(freed_entries) == 2
    assert eng._sig is None

    # Mode B guard: _run_h3_background_warmup must NOT invoke offloaded img_eng (_blocks_on_device=False)
    fake_stack = types.ModuleType("h6_stack_fast")
    fake_stack.PROFILES = ("bfp8_sparse", "pristine", "pristine_bf16")
    fake_stack.ONCARD_MODES = ("off", "io", "both")
    fake_stack.CTX_CACHE_MAX = 2
    fake_stack.DEFAULT_RS_NUM_LINKS = 2
    fake_stack.H3FastStack = object
    fake_vae = types.ModuleType("h7_vae_fast")
    fake_vae.H3FastVAEDecoder = object
    fake_enc = types.ModuleType("h7_vae_enc_fast")
    fake_enc.H3FastVAEEncoder = object
    monkeypatch.setitem(sys.modules, "h6_stack_fast", fake_stack)
    monkeypatch.setitem(sys.modules, "h7_vae_fast", fake_vae)
    monkeypatch.setitem(sys.modules, "h7_vae_enc_fast", fake_enc)
    monkeypatch.delitem(sys.modules, "h6_server_fast", raising=False)
    srv = importlib.import_module("h6_server_fast")
    monkeypatch.setattr(srv, "WARMUP_START_DELAY_S", 0.0)

    img_called = [0]

    class _OffloadedImgEng:
        _stats = {"requests": 0}
        dit = types.SimpleNamespace(
            _blocks_on_device=False,
            warmup_synthetic_step=lambda *a, **kw: img_called.__setitem__(0, img_called[0] + 1),
        )

        def generate(self, *a, **kw):
            img_called[0] += 1
            return b"", {}

    class _DummyLock:
        @contextlib.contextmanager
        def acquire(self, _prio, run_hooks=True):
            yield

    vid_eng = types.SimpleNamespace(
        _blocks_on_device=True,
        warmup_synthetic_step=lambda *a, **kw: 0.01,
        dram_free_mib=lambda: 10500.0,
    )
    srv._run_h3_background_warmup(vid_eng, _OffloadedImgEng(), _DummyLock(), [False], "/tmp/_unused_ready.json", {})
    assert img_called[0] == 0, f"VULN-2: warmup ran on offloaded Mode B Image DiT ({img_called[0]} calls)!"


def test_floor11_nvme_tensor_disk_cache_security_and_parity(tmp_path) -> None:
    """Floor 11 Track 1.2 red-first: 0o700 O_NOFOLLOW zero-pickle BLAKE2b NVMe cache roundtrips bit-exact & rejects attacks."""
    import os
    import stat
    import torch
    import h3_weight_cache as wc

    cache_dir = tmp_path / "ref_nvme_cache"
    cache = wc.NvmeTensorDiskCache(cache_dir, namespace="ref_vid", max_entries=3, max_total_bytes=64 * 1024 * 1024)

    t1 = torch.randn(1, 24, 5, 16, 16, dtype=torch.float32)
    t2 = torch.randn(4, 16, 32, dtype=torch.bfloat16)
    key = "a" * 32
    assert cache.get(key) is None
    cache.put(key, {"z": t1, "ds": t2}, meta={"tag": "blender_clip1"})

    # Verify 0o700 permissions on directory
    st_dir = os.lstat(cache_dir)
    assert stat.S_IMODE(st_dir.st_mode) == 0o700

    loaded = cache.get(key)
    assert loaded is not None
    tensors, meta = loaded
    assert meta == {"tag": "blender_clip1"}
    assert float((tensors["z"] - t1).abs().max().item()) == 0.0
    assert tensors["ds"].dtype == torch.bfloat16
    assert float((tensors["ds"].float() - t2.float()).abs().max().item()) == 0.0

    # Reject path traversal keys (CWE-22) and symlinks (O_NOFOLLOW)
    with pytest.raises(ValueError):
        cache.put("../escape", {"z": t1})
    assert cache.get("../escape") is None

    evil_target = tmp_path / "outside.bin"
    evil_target.write_bytes(b"SECRET")
    sym_key = "b" * 32
    os.symlink(evil_target, cache_dir / f"ref_vid_{sym_key}.h3bin")
    assert cache.get(sym_key) is None

    # Bounded LRU eviction when exceeding max_entries=3 (excluding untouched non-regular symlink)
    for i in range(4):
        cache.put(f"{i:032x}", {"z": torch.full((4,), float(i), dtype=torch.float32)})
    reg_files = [p for p in cache_dir.glob("ref_vid_*.h3bin") if not p.is_symlink()]
    assert len(reg_files) <= 3
    assert evil_target.read_bytes() == b"SECRET"


def test_floor11_alt_ckpt_materialize_and_fabric_pkt_gate(monkeypatch) -> None:
    """Floor 11 Track 2 red-first: materialize_alt_ckpt_bundles replaces mmap host tensors with owned CPU buffers, 0 DRAM loss; fabric pkt env default=4352."""
    import contextlib
    from pathlib import Path
    import test_h3_image_floor6 as f6

    smod = f6._load_mod_with_stubs("_h6_st_f11_mat", Path(ENGINE_DIR) / "h6_stack_fast.py")

    # Fabric packet resolver defaults to 4352 B for BFP8 and allows explicit override (4352 or 8192)
    monkeypatch.delenv("H6_FABRIC_PKT_BYTES", raising=False)
    assert smod.resolve_fabric_pkt_bytes("bfp8_sparse") == 4352
    monkeypatch.setenv("H6_FABRIC_PKT_BYTES", "8192")
    assert smod.resolve_fabric_pkt_bytes("bfp8_sparse") == 8192
    monkeypatch.setenv("H6_FABRIC_PKT_BYTES", "99999")
    with pytest.raises(ValueError):
        smod.resolve_fabric_pkt_bytes("bfp8_sparse")
    monkeypatch.delenv("H6_FABRIC_PKT_BYTES", raising=False)

    # Materialize alt-ckpt host bundle converts mmap-loaded tensors via to(mesh)->cpu()->deallocate without leaking DRAM
    deallocated: list[str] = []

    class _FakeHostTensor:
        def __init__(self, name: str, owned: bool = False):
            self.name = name
            self.owned = owned

        def to(self, mesh):
            return _FakeDevTensor(self.name)

    class _FakeDevTensor:
        def __init__(self, name: str):
            self.name = name

        def cpu(self):
            return _FakeHostTensor(self.name, owned=True)

    monkeypatch.setattr(smod.ttnn, "deallocate", lambda t: deallocated.append(t.name), raising=False)
    monkeypatch.setattr(smod.ttnn, "synchronize_device", lambda m: None, raising=False)

    eng = object.__new__(smod.H3FastStack)
    eng.mesh = "MESH"
    eng.ckpt = "/m/fl2va.safetensors"
    eng._ckpt_host_bundles = {
        "/m/fl2va.safetensors": {
            "W": [{"qkv": _FakeHostTensor("fl_qkv", owned=True)}],
            "oc_dev": {},
            "tr_w": {},
            "_materialized": True,
        },
        "/m/ref2va.safetensors": {
            "W": [{"qkv": _FakeHostTensor("ref_qkv", owned=False)}],
            "oc_dev": {"nw": _FakeHostTensor("ref_nw", owned=False)},
            "tr_w": {"cond_w": _FakeHostTensor("ref_cw", owned=False), "blocks": [{"qkv": _FakeHostTensor("ref_tr", owned=False)}]},
            "_materialized": False,
        },
    }

    class _Lock:
        @contextlib.contextmanager
        def acquire(self, _prio, run_hooks=True):
            yield

    res = eng.materialize_alt_ckpt_bundles(dev_lock=_Lock(), prio=10, stop_flag=[False])
    assert res["materialized_bundles"] == 1
    b_ref = eng._ckpt_host_bundles["/m/ref2va.safetensors"]
    assert b_ref["_materialized"] is True
    assert b_ref["W"][0]["qkv"].owned is True
    assert b_ref["oc_dev"]["nw"].owned is True
    assert b_ref["tr_w"]["cond_w"].owned is True
    assert b_ref["tr_w"]["blocks"][0]["qkv"].owned is True
    assert set(deallocated) == {"ref_qkv", "ref_nw", "ref_cw", "ref_tr"}


def test_saudit_nvme_disk_cache_bool_shape_ndim_and_optin(tmp_path, monkeypatch) -> None:
    """saudit VULN-1 red-first repro: reject JSON bool shape / excessive ndim and default NVMe ref cache to opt-in."""
    import json
    import struct
    import h3_weight_cache as wc

    monkeypatch.delenv("H3_REF_NVME_CACHE", raising=False)
    assert wc.ref_nvme_cache_enabled() is False

    cache = wc.NvmeTensorDiskCache(tmp_path / "nvme_c", namespace="ref_vid")
    key = "c" * 32
    cache.put(key, {"z": torch.zeros((1, 4), dtype=torch.float32)})
    # Forge a tampered .h3bin with JSON bool in shape ([true, 4]) — isinstance(True, int) is True in Python!
    bad_hdr = json.dumps(
        {"v": 1, "meta": {}, "tensors": [{"name": "z", "dtype": "float32", "shape": [True, 4], "offset": 0, "nbytes": 16}]},
        separators=(",", ":"),
    ).encode("utf-8")
    bad_blob = b"H3TBIN01" + struct.pack("<I", len(bad_hdr)) + bad_hdr + (b"\x00" * 16)
    (tmp_path / "nvme_c" / f"ref_vid_{key}.h3bin").write_bytes(bad_blob)
    assert cache.get(key) is None


def test_saudit_materialize_alt_ckpt_concurrent_switch_guard(monkeypatch) -> None:
    """saudit VULN-3 red-first repro: materialize_alt_ckpt_bundles must abort if bundle evicted or ckpt switched mid-run."""
    import contextlib
    from pathlib import Path
    import test_h3_image_floor6 as f6

    smod = f6._load_mod_with_stubs("_h6_st_saudit_mat", Path(ENGINE_DIR) / "h6_stack_fast.py")

    class _H:
        def __init__(self, n: str):
            self.n = n
            self.owned = False

        def to(self, _m):
            return _D(self.n)

    class _D:
        def __init__(self, n: str):
            self.n = n

        def cpu(self):
            h = _H(self.n)
            h.owned = True
            return h

    monkeypatch.setattr(smod.ttnn, "deallocate", lambda _t: None, raising=False)
    monkeypatch.setattr(smod.ttnn, "synchronize_device", lambda _m: None, raising=False)

    eng = object.__new__(smod.H3FastStack)
    eng.mesh = "MESH"
    eng.ckpt = "/m/fl2va.safetensors"
    stale_bundle = {
        "W": [{"qkv": _H("b0")}, {"qkv": _H("b1")}],
        "oc_dev": {"nw": _H("nw")},
        "tr_w": {},
        "_materialized": False,
    }
    eng._ckpt_host_bundles = {"/m/ref2va.safetensors": stale_bundle}

    acqs = [0]

    class _RacingLock:
        is_priority_lock = True

        @contextlib.contextmanager
        def acquire(self, _prio, run_hooks=True):
            acqs[0] += 1
            if acqs[0] == 2:
                # Simulate concurrent switch_ckpt / _ensure_out_lofi clearing the bundle between chunks
                eng._ckpt_host_bundles.clear()
                eng.ckpt = "/m/ref2va.safetensors"
            yield

    res = eng.materialize_alt_ckpt_bundles(dev_lock=_RacingLock(), prio=10, batch_blocks=1)
    assert res["materialized_bundles"] == 0
    assert stale_bundle["_materialized"] is False
    assert stale_bundle["W"][1]["qkv"].owned is False


def test_floor12_passive_pcie_telemetry_nvme_budgets_and_stale_prune(tmp_path: Path, monkeypatch) -> None:
    """Floor 12 Items 3 & 10 red-first: passive sysfs PCIe/AER/fan parser, per-namespace NVMe caps, and safe stale prune."""
    import h3_weight_cache as wc

    # 1. Fake sysfs layout: card 0 healthy Gen4 x16, card 1 degraded Gen1 x8 + nonfatal AER
    cls = tmp_path / "sysfs_tt"
    for cid, spd, wid, cor, nf, fan in (
        (0, "16.0 GT/s PCIe", "16", "TOTAL_ERR_COR 1\n", "TOTAL_ERR_NONFATAL 0\n", "4067\n"),
        (1, "2.5 GT/s PCIe", "8", "TOTAL_ERR_COR 2\n", "TOTAL_ERR_NONFATAL 3\n", None),
    ):
        dev = cls / f"tenstorrent!{cid}" / "device"
        hw = dev / "hwmon" / f"hwmon{cid + 1}"
        hw.mkdir(parents=True)
        (dev / "current_link_speed").write_text(spd + "\n", encoding="utf-8")
        (dev / "current_link_width").write_text(wid + "\n", encoding="utf-8")
        (dev / "max_link_speed").write_text("32.0 GT/s PCIe\n", encoding="utf-8")
        (dev / "aer_dev_correctable").write_text(cor, encoding="utf-8")
        (dev / "aer_dev_nonfatal").write_text(nf, encoding="utf-8")
        if fan is not None:
            (hw / "fan1_input").write_text(fan, encoding="utf-8")

    tel = wc.collect_passive_pcie_telemetry(str(cls))
    assert len(tel["pcie_links"]) == 2
    assert tel["degraded_links"] == 1
    assert tel["aer_cor_total"] == 3
    assert tel["aer_nonfatal_total"] == 3
    assert tel["fan_rpms"] == {"0": 4067, "1": None}

    # 2. Per-namespace NVMe budget defaults (8 GiB qwen_vit vs 2 GiB compact latents) + env override
    monkeypatch.delenv("H3_REF_NVME_MAX_GIB", raising=False)
    monkeypatch.delenv("H3_REF_NVME_MAX_GIB_QWEN_VIT", raising=False)
    assert wc.get_ref_nvme_max_bytes("qwen_vit") == 8 * 1024**3
    assert wc.get_ref_nvme_max_bytes("img_ref") == 2 * 1024**3
    monkeypatch.setenv("H3_REF_NVME_MAX_GIB", "4")
    assert wc.get_ref_nvme_max_bytes("img_ref") == 4 * 1024**3

    # 3. NvmeTensorDiskCache stats() + summarize_ref_nvme_cache
    import torch

    ref_root = tmp_path / "ref_nvme"
    dc = wc.NvmeTensorDiskCache(ref_root, namespace="img_ref")
    k_hex = "a" * 32
    t_in = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    dc.put(k_hex, {"z": t_in})
    got = dc.get(k_hex)
    assert got is not None and torch.equal(got[0]["z"], t_in)
    st = dc.stats()
    assert st["hits"] == 1 and st["writes"] == 1 and st["entries"] == 1 and st["bytes"] > 0
    summary = wc.summarize_ref_nvme_cache(ref_root)
    assert summary["entries"] == 1 and summary["bytes"] > 0

    # 4. Safe stale weight-cache inspection + prune (dry-run vs prune_stale=True)
    w_root = tmp_path / "weights"
    w_root.mkdir()
    src_live = tmp_path / "live.safetensors"
    src_live.write_bytes(b"live_model_bytes")
    src_stale = tmp_path / "stale.safetensors"
    src_stale.write_bytes(b"old_bytes")

    d_live = wc.resolve_cache_dir(w_root, src_live, component="dit", sig={"p": "bfp8"})
    d_live.mkdir(parents=True)
    (d_live / "w0.tensorbin").write_bytes(b"1234")
    wc.write_manifest_atomic(d_live, src_live, files=["w0.tensorbin"], sig={"p": "bfp8"})

    d_stale = wc.resolve_cache_dir(w_root, src_stale, component="dit", sig={"p": "bfp8"})
    d_stale.mkdir(parents=True)
    (d_stale / "w0.tensorbin").write_bytes(b"5678")
    wc.write_manifest_atomic(d_stale, src_stale, files=["w0.tensorbin"], sig={"p": "bfp8"})
    # Mutate stale source size so manifest no longer matches
    src_stale.write_bytes(b"new_longer_bytes_xyz")

    rep_dry = wc.inspect_and_prune_weight_caches(w_root, ref_root, prune_stale=False)
    assert len(rep_dry["stale_weight_dirs"]) == 1
    assert rep_dry["pruned_weight_dirs"] == []
    assert d_stale.is_dir() and d_live.is_dir()

    rep_prune = wc.inspect_and_prune_weight_caches(w_root, ref_root, prune_stale=True)
    assert len(rep_prune["pruned_weight_dirs"]) == 1
    assert not d_stale.exists() and d_live.is_dir()


def test_floor12_ref_audio_nvme_persistence(tmp_path: Path, monkeypatch) -> None:
    """Floor 12 Item 7 red-first: _encode_ref_audio_cached persists to NVMe ref_aud namespace with max_abs == 0.0."""
    import torch
    import h3_3card_nodes as c3

    monkeypatch.setenv("H3_REF_NVME_CACHE", "1")
    monkeypatch.setenv("H3_REF_NVME_CACHE_DIR", str(tmp_path / "ref_nvme"))
    monkeypatch.setenv("H3_REF_CACHE", "1")
    c3._REF_AUD_LATENT_CACHE.clear()
    if hasattr(c3._SHARED_RT, "nvme_ref_caches"):
        c3._SHARED_RT.nvme_ref_caches.clear()

    calls = [0]

    class _FakeAudioVae:
        audio_sample_rate = 32000

        def encode(self, wav):
            calls[0] += 1
            return torch.linspace(-1.0, 1.0, 64, dtype=torch.float32).reshape(1, 8, 8)

    vae = _FakeAudioVae()
    aud = {"waveform": torch.sin(torch.linspace(0.0, 10.0, 640)).reshape(1, 1, 640), "sample_rate": 32000}
    z1, l1 = c3._encode_ref_audio_cached(vae, aud)
    assert calls[0] == 1 and l1 == 8

    # Clear RAM cache to simulate restart -> MUST hit NVMe with 0 encode calls and max_abs == 0.0
    c3._REF_AUD_LATENT_CACHE.clear()
    z2, l2 = c3._encode_ref_audio_cached(vae, aud)
    assert calls[0] == 1, "Expected NVMe ref_aud hit after RAM clear"
    assert l2 == l1 and float((z1 - z2).abs().max().item()) == 0.0


def test_floor12_h6_server_extended_warmup_and_live_stats_rpc(tmp_path: Path) -> None:
    """Floor 12 Items 21 & 22: warmup telemetry fields + --warmup-extended + live stats RPC schema."""
    import contextlib
    import importlib.util
    from pathlib import Path
    import sys
    import types

    # Load h6_server_fast with lightweight stubs (no ttnn required on CI host)
    stubs = {
        "h6_stack_fast": types.SimpleNamespace(
            CTX_CACHE_MAX=4, DEFAULT_RS_NUM_LINKS=2, ONCARD_MODES=("off", "both"), PROFILES=("bfp8_sparse", "pristine_bf16"), H3FastStack=object
        ),
        "h7_vae_enc_fast": types.SimpleNamespace(H3FastVAEEncoder=object),
        "h7_vae_fast": types.SimpleNamespace(H3FastVAEDecoder=object),
    }
    saved = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    try:
        eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
        spec = importlib.util.spec_from_file_location("_h6_srv_f12_test", eng_dir / "h6_server_fast.py")
        srv_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(srv_mod)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    class _FakeLock:
        @contextlib.contextmanager
        def acquire(self, _prio, run_hooks=True):
            yield

    warmed_s: list[int] = []
    img_sizes: list[str] = []

    class _FakeEng:
        _blocks_on_device = True

        def materialize_alt_ckpt_bundles(self, **_kw):
            return {"materialized_bundles": 1, "materialized_tensors": 532, "elapsed_s": 1.234}

        def warmup_synthetic_step(self, s_len, image_mode=False):
            warmed_s.append(int(s_len))
            return 0.05

        def evict_large_ccl_bufs(self):
            pass

        def dram_free_mib(self):
            return 10400.0

    class _FakeImgDit:
        _blocks_on_device = True

        def warmup_synthetic_step(self, s_len, image_mode=True):
            warmed_s.append(int(s_len))
            return 0.05

        def evict_large_ccl_bufs(self):
            pass

    class _FakeImgEng:
        dit = _FakeImgDit()
        _stats = {"requests": 0, "last_s": 0.0}

        def generate(self, _p, *, size, **_kw):
            img_sizes.append(size)
            return b"", {}

    ready_p = tmp_path / "h6.ready"
    ready_info: dict = {}
    orig_delay = srv_mod.WARMUP_START_DELAY_S
    srv_mod.WARMUP_START_DELAY_S = 0.0
    try:
        srv_mod._run_h3_background_warmup(
            _FakeEng(),
            _FakeImgEng(),
            _FakeLock(),
            [False],
            str(ready_p),
            ready_info,
            run_shape_warmup=True,
            materialize_alt=True,
            warmup_extended=True,
        )
    finally:
        srv_mod.WARMUP_START_DELAY_S = orig_delay

    assert ready_info["alt_ckpt_materialized"] is True
    assert ready_info["alt_ckpt_materialize_s"] == 1.23
    assert "warmup_elapsed_s" in ready_info and ready_info["warmup_elapsed_s"] >= 0.0
    assert "img_4096_16mp" in ready_info["warmed_shapes"]
    assert "vid_ref2va_141f" in ready_info["warmed_shapes"]
    assert "4096x4096" in img_sizes

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    src_srv = (eng_dir / "h6_server_fast.py").read_text(encoding="utf-8")
    assert "--warmup-extended" in src_srv
    assert 'op in ("stat", "stats")' in src_srv
    assert '"ckpt_swaps"' in src_srv and '"uptime_s"' in src_srv


def test_floor12_public_sync_audit_detects_private_drift_and_spdx(tmp_path: Path) -> None:
    """Floor 12 Item 30: local 3-repo sync/audit helper catches private strings, cross-repo drift, and missing SPDX."""
    from pathlib import Path

    if not (Path(TOOLS_DIR) / "h3_public_sync_audit.py").is_file():
        return
    import h3_public_sync_audit as psa

    r1 = tmp_path / "r1"
    r2 = tmp_path / "r2"
    for r in (r1, r2):
        (r / "tt_minimax_h3").mkdir(parents=True)
        (r / "LICENSE").write_text("Apache License 2.0\n", encoding="utf-8")
        (r / "tt_minimax_h3" / "mod.py").write_text(
            "# Copyright 2026 TrevSpacer\n# SPDX-License-Identifier: Apache-2.0\nX = 1\n",
            encoding="utf-8",
        )
    rep_ok = psa.audit_public_repos({"r1": r1, "r2": r2})
    assert rep_ok["ok"] is True

    # Introduce private IP + cross-repo drift + missing SPDX
    fake_lan_ip = "192." + "168.1.10"
    (r2 / "tt_minimax_h3" / "mod.py").write_text(f"HOST = '{fake_lan_ip}'\n", encoding="utf-8")
    rep_bad = psa.audit_public_repos({"r1": r1, "r2": r2})
    assert rep_bad["ok"] is False
    assert len(rep_bad["repos"]["r2"]["private_hits"]) >= 1
    assert "tt_minimax_h3/mod.py" in rep_bad["repos"]["r2"]["missing_spdx"]
    assert len(rep_bad["cross_repo_drift"]) == 1


def test_floor12_h3_switch_ckpt_rpc_fast_path(tmp_path: Path) -> None:
    """Floor 12 Item 5: h3_switch_ckpt.sh uses sub-second h6.sock switch_ckpt RPC when hot_swap_ckpt=true & profile matches."""
    import json
    import os
    from pathlib import Path
    import socket
    import stat
    import struct
    import subprocess
    import threading

    script_p = Path(TOOLS_DIR) / "h3_switch_ckpt.sh"
    if not script_p.is_file():
        script_p = Path(TOOLS_DIR).parent / "scripts" / "h3-ckpt.sh"
    assert script_p.is_file(), f"missing h3_switch_ckpt.sh / scripts/h3-ckpt.sh near {TOOLS_DIR}"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    systemctl_log = tmp_path / "systemctl.log"
    fake_sc = fake_bin / "systemctl"
    fake_sc.write_text(
        f"#!/usr/bin/env bash\necho \"$*\" >> {systemctl_log}\n"
        "if [ \"$1\" = \"--user\" ] && [ \"$2\" = \"is-active\" ]; then exit 0; fi\nexit 0\n",
        encoding="utf-8",
    )
    os.chmod(fake_sc, stat.S_IRWXU)

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    fl_ckpt = model_dir / "minimax_h3_fl2va_pruned_bf16.safetensors"
    rf_ckpt = model_dir / "minimax_h3_ref2va_pruned_bf16.safetensors"
    fl_ckpt.write_bytes(b"fl")
    rf_ckpt.write_bytes(b"rf")

    ready_p = tmp_path / "h6.ready"
    ready_p.write_text(
        json.dumps({"ckpt": str(fl_ckpt), "profile": "bfp8_sparse", "hot_swap_ckpt": True}),
        encoding="utf-8",
    )
    sock_p = tmp_path / "h6.sock"
    rpc_seen: list[dict] = []

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_p))
    srv.listen(1)

    def _serve_one() -> None:
        conn, _ = srv.accept()
        try:
            hl = struct.unpack("<I", conn.recv(4))[0]
            _bl = struct.unpack("<Q", conn.recv(8))[0]
            req = json.loads(conn.recv(hl).decode("utf-8"))
            rpc_seen.append(req)
            ack = json.dumps({"ok": True, "ckpt": str(rf_ckpt), "swapped": True}).encode("utf-8")
            conn.sendall(struct.pack("<I", len(ack)) + struct.pack("<Q", 0) + ack)
        finally:
            conn.close()
            srv.close()

    th = threading.Thread(target=_serve_one, daemon=True)
    th.start()
    env = dict(os.environ)
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
    env["H3_READY_FILE"] = str(ready_p)
    env["H3_SOCK_FILE"] = str(sock_p)
    env["H3_MODEL_DIR"] = str(model_dir)
    proc = subprocess.run(
        ["bash", str(script_p), "ref2va", "bfp8_sparse", "--force"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    th.join(timeout=5.0)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "RPC hot-swap OK" in proc.stdout
    assert rpc_seen == [{"op": "switch_ckpt", "target": "ref2va"}]
    assert "restart" not in systemctl_log.read_text(encoding="utf-8")


def test_saudit_floor12_weight_cache_corrupt_manifest_types_do_not_crash(tmp_path: Path) -> None:
    """/saudit VULN-2 red-first: manifest.json with source_size=null must not crash inspect_and_prune_weight_caches."""
    import json
    import h3_weight_cache as wc

    w_root = tmp_path / "weights"
    w_root.mkdir()
    src = tmp_path / "real.safetensors"
    src.write_bytes(b"abc")
    bad_dir = w_root / "dit_deadbeef1234567890abcd"
    bad_dir.mkdir()
    (bad_dir / "manifest.json").write_text(
        json.dumps({"source_real": str(src), "source_size": None, "source_mtime_ns": None}),
        encoding="utf-8",
    )
    rep = wc.inspect_and_prune_weight_caches(w_root, tmp_path / "ref", prune_stale=False)
    assert rep["weight_root"] == str(w_root)
    assert len(rep["active_weight_dirs"]) + len(rep["stale_weight_dirs"]) == 1


def test_warmup_preserves_live_video_oncard_layout_and_ready_mtime(tmp_path, monkeypatch) -> None:
    """Red-first: bg warmup must never clobber a live video client's oncard layout/context or bump h6.ready mtime."""
    import contextlib
    import importlib
    import json
    import os
    from pathlib import Path
    import types
    import torch
    import test_h3_image_floor6 as f6

    smod = f6._load_mod_with_stubs("_h6_st_warmup_race", Path(ENGINE_DIR) / "h6_stack_fast.py")
    eng = object.__new__(smod.H3FastStack)
    eng.audio_enabled = True
    eng.adaln = [(torch.zeros(6, 512), torch.zeros(6))]
    eng.oc_w = {"pa_w": torch.zeros(3072, 128)}
    eng.oc_level = "both"
    eng._ctx_cache = {}
    eng._txt_sp_cache = {}
    eng._sig = None
    eng.S = 0
    eng.oc_kinds = None
    eng.oc_vseg = None
    eng.oc_aseg = None
    eng.oc_ref_meta = None
    eng.sparse_plan = None
    freed_entries: list = []

    def _fake_set_ctx(rope, mod_segs, n_rows, s_tot, rope_hash=""):
        sig = (s_tot, n_rows, tuple(mod_segs), rope_hash)
        eng._sig = sig
        eng.S = s_tot
        eng._ctx_cache[sig] = {"S": s_tot, "cos_tt": f"COS_{s_tot}"}

    eng.set_context = _fake_set_ctx
    eng._apply_ctx_entry = lambda e: [setattr(eng, k, v) for k, v in e.items()]
    eng._rebuild_sparse_plan = lambda: setattr(eng, "sparse_plan", {"S": eng.S})
    eng.set_oncard = lambda d, s: smod.H3FastStack.set_oncard(eng, d, s)
    eng.run_io = lambda *a, **kw: {}
    eng.evict_large_ccl_bufs = lambda: None
    eng._free_ctx_entry = lambda e: freed_entries.append(e)

    # 1. Idle engine warmup must NOT leave lingering synthetic 38016/189 oc_kinds/oc_vseg/oc_aseg
    eng.warmup_synthetic_step(39488, image_mode=False)
    assert eng._sig is None
    assert eng.oc_kinds is None and eng.oc_vseg is None and eng.oc_aseg is None and eng.sparse_plan is None

    # 2. Armed live 5f client (2640 video / 16 audio rows) must survive warmup_synthetic_step intact
    live_s = 1024 + 16 + 2640
    live_sig = (live_s, 1, ((0, live_s, 0),), "live_5f_hash")
    eng._sig = live_sig
    eng.S = live_s
    eng._ctx_cache[live_sig] = {"S": live_s, "cos_tt": "LIVE_5F_COS"}
    eng._txt_sp_cache["live_txt"] = "LIVE_TXT_TENSOR"
    eng.set_oncard(
        {"kinds": [(0, 1024, "text"), (1024, 1040, "audio"), (1040, live_s, "video")], "final": [[1040, live_s, 0], [1024, 1040, 0]]},
        live_s,
    )
    eng.warmup_synthetic_step(39488, image_mode=False)
    assert eng._sig == live_sig
    assert eng.S == live_s
    assert eng.cos_tt == "LIVE_5F_COS"
    assert eng.oc_vseg == (1040, live_s, 0)
    assert eng.oc_aseg == (1024, 1040, 0)
    assert eng._txt_sp_cache.get("live_txt") == "LIVE_TXT_TENSOR"

    # 3. _run_h3_background_warmup must skip video warmup when live client is armed AND preserve ready_path mtime_ns
    fake_stack = types.ModuleType("h6_stack_fast")
    fake_stack.PROFILES = ("bfp8_sparse", "pristine", "pristine_bf16")
    fake_stack.ONCARD_MODES = ("off", "io", "both")
    fake_stack.CTX_CACHE_MAX = 2
    fake_stack.DEFAULT_RS_NUM_LINKS = 2
    fake_stack.H3FastStack = object
    fake_vae = types.ModuleType("h7_vae_fast")
    fake_vae.H3FastVAEDecoder = object
    fake_enc = types.ModuleType("h7_vae_enc_fast")
    fake_enc.H3FastVAEEncoder = object
    monkeypatch.setitem(sys.modules, "h6_stack_fast", fake_stack)
    monkeypatch.setitem(sys.modules, "h7_vae_fast", fake_vae)
    monkeypatch.setitem(sys.modules, "h7_vae_enc_fast", fake_enc)
    monkeypatch.delitem(sys.modules, "h6_server_fast", raising=False)
    srv = importlib.import_module("h6_server_fast")
    monkeypatch.setattr(srv, "WARMUP_START_DELAY_S", 0.0)

    ready_p = tmp_path / "h6.ready"
    ready_p.write_text(json.dumps({"ckpt": "fl2va"}), encoding="utf-8")
    pinned_ns = 1_700_000_000_123_456_000
    os.utime(ready_p, ns=(pinned_ns, pinned_ns))
    orig_mtime = os.stat(ready_p).st_mtime_ns

    vid_warmup_calls = [0]

    class _DummyLock:
        @contextlib.contextmanager
        def acquire(self, _prio, run_hooks=True):
            yield

    vid_eng = types.SimpleNamespace(
        _blocks_on_device=True,
        _sig=live_sig,
        oc_kinds=[(0, 1024, "text"), (1024, 1040, "audio"), (1040, live_s, "video")],
        warmup_synthetic_step=lambda *a, **kw: (vid_warmup_calls.__setitem__(0, vid_warmup_calls[0] + 1), 0.01)[1],
        dram_free_mib=lambda: 10050.0,
    )
    img_eng = types.SimpleNamespace(
        _stats={"requests": 0},
        dit=types.SimpleNamespace(_blocks_on_device=True, warmup_synthetic_step=lambda *a, **kw: 0.01),
        generate=lambda *a, **kw: (b"", {}),
    )
    srv._run_h3_background_warmup(
        vid_eng,
        img_eng,
        _DummyLock(),
        [False],
        str(ready_p),
        {"ckpt": "fl2va"},
        run_shape_warmup=True,
        warmup_extended=True,
    )
    assert vid_warmup_calls[0] == 0, f"Background warmup ran {vid_warmup_calls[0]} video step(s) while live video client was armed!"
    assert os.stat(ready_p).st_mtime_ns == orig_mtime, "Background warmup bumped h6.ready mtime_ns (breaks h6_nodes socket ident)!"
    updated = json.loads(ready_p.read_text(encoding="utf-8"))
    assert "img_2048_4mp" in updated.get("warmed_shapes", [])


def test_passive_card_health_therm_trip_heartbeat_and_hw_safety(tmp_path: Path) -> None:
    """Red-first: passive sysfs therm_trip_count/heartbeat/aer_fatal/fan-stall detection and hw_safety gate."""
    import h3_golden_compare as gc
    import h3_weight_cache as wc

    def _make_card(
        cls_dir: Path,
        cid: int,
        *,
        card_type: str = "p150a",
        therm_trip: int = 0,
        hb: int = 1000,
        fw: str = "19.15.0.0",
        temp_mc: int = 42000,
        fan_rpm: int | None = 4000,
        aer_nf: int = 0,
        aer_fatal: int = 0,
    ) -> None:
        node = cls_dir / f"tenstorrent!{cid}"
        dev = node / "device"
        hw = dev / "hwmon" / f"hwmon{cid + 1}"
        hw.mkdir(parents=True, exist_ok=True)
        (node / "tt_card_type").write_text(f"{card_type}\n", encoding="utf-8")
        (node / "tt_therm_trip_count").write_text(f"{therm_trip}\n", encoding="utf-8")
        (node / "tt_heartbeat").write_text(f"{hb}\n", encoding="utf-8")
        (node / "tt_fw_bundle_ver").write_text(f"{fw}\n", encoding="utf-8")
        (dev / "current_link_speed").write_text("16.0 GT/s PCIe\n", encoding="utf-8")
        (dev / "current_link_width").write_text("16\n", encoding="utf-8")
        (dev / "max_link_speed").write_text("32.0 GT/s PCIe\n", encoding="utf-8")
        (dev / "aer_dev_correctable").write_text("TOTAL_ERR_COR 0\n", encoding="utf-8")
        (dev / "aer_dev_nonfatal").write_text(f"TOTAL_ERR_NONFATAL {aer_nf}\n", encoding="utf-8")
        (dev / "aer_dev_fatal").write_text(f"TOTAL_ERR_FATAL {aer_fatal}\n", encoding="utf-8")
        (hw / "temp1_input").write_text(f"{temp_mc}\n", encoding="utf-8")
        if fan_rpm is not None:
            (hw / "fan1_input").write_text(f"{fan_rpm}\n", encoding="utf-8")

    # 1. Healthy 2-card cluster (heartbeat advancing, therm_trip=0)
    cls_ok = tmp_path / "sysfs_ok"
    _make_card(cls_ok, 0, card_type="p150a", hb=100, fan_rpm=4067)
    _make_card(cls_ok, 1, card_type="p150b", hb=200, fan_rpm=None)
    t0 = wc.collect_passive_pcie_telemetry(str(cls_ok))
    _make_card(cls_ok, 0, card_type="p150a", hb=105, fan_rpm=4067)
    _make_card(cls_ok, 1, card_type="p150b", hb=205, fan_rpm=None)
    t1 = wc.collect_passive_pcie_telemetry(str(cls_ok))
    assert t1["therm_trip_total"] == 0
    assert t1["aer_fatal_total"] == 0
    verdict_ok = wc.evaluate_passive_card_faults(t1, prev_telemetry=t0, edac_ue=0, expected_cards=2)
    assert verdict_ok["ok"] is True
    assert verdict_ok["needs_reset"] is False
    assert verdict_ok["needs_dmc_reset"] is False
    assert verdict_ok["faults"] == []

    # 2. Latched red-light therm_trip_count=2 triggers needs_dmc_reset + fails hw_safety
    cls_trip = tmp_path / "sysfs_trip"
    _make_card(cls_trip, 0, card_type="p150a", therm_trip=0, hb=500, fan_rpm=4067)
    _make_card(cls_trip, 1, card_type="p150a", therm_trip=2, hb=501, fan_rpm=5106)
    t_trip = wc.collect_passive_pcie_telemetry(str(cls_trip))
    assert t_trip["therm_trip_total"] == 2
    verdict_trip = wc.evaluate_passive_card_faults(t_trip, expected_cards=2)
    assert verdict_trip["ok"] is False
    assert verdict_trip["needs_reset"] is True
    assert verdict_trip["needs_dmc_reset"] is True
    assert any("therm_trip_count=2" in f for f in verdict_trip["faults"])

    hw = gc.evaluate_hw_safety(temp_c=45.0, ue=0, a142=0, leaked=0, pcie=t_trip)
    assert hw["passed"] is False
    assert hw["therm_trip_total"] == 2
    assert any("therm_trip_total=2" in f for f in hw["failures"])

    # 3. Frozen heartbeat, stalled p150a fan, dead FW, fatal AER all detected
    cls_bad = tmp_path / "sysfs_bad"
    _make_card(cls_bad, 0, card_type="p150a", hb=777, fan_rpm=0, fw="255.255.255.255", aer_fatal=1)
    t_bad_0 = wc.collect_passive_pcie_telemetry(str(cls_bad))
    t_bad_1 = wc.collect_passive_pcie_telemetry(str(cls_bad))
    v_bad = wc.evaluate_passive_card_faults(t_bad_1, prev_telemetry=t_bad_0, edac_ue=1, expected_cards=2)
    assert v_bad["ok"] is False and v_bad["needs_reset"] is True and v_bad["needs_dmc_reset"] is True
    joined = " ".join(v_bad["faults"])
    for needle in ("missing_cards", "frozen_heartbeat", "fan_stalled_0rpm", "dead_fw", "aer_fatal=1", "edac_ue=1"):
        assert needle in joined, f"Expected {needle} in {v_bad['faults']}"


def test_lora_hotswap_set_lora_lru_rollback_lofi_and_server_rpc(monkeypatch, tmp_path) -> None:
    """Phase 3: H3FastStack.set_lora 3-slot RAM LRU, post-_ensure_out_lofi rollback, static self.lora refusal, no-op switch_ckpt, and h6_server_fast RPCs (zero h18_lora_merge import)."""
    from collections import OrderedDict
    from pathlib import Path
    import test_h3_image_floor6 as f6

    class _FakeTT:
        def __init__(self, tag: str, val: float):
            self.tag = tag
            self.val = float(val)

        def cpu(self):
            return _FakeTT(f"h:{self.tag}", self.val)

        def is_allocated(self):
            return True

    smod = f6._load_mod_with_stubs("_h6_st_lora_p3", Path(ENGINE_DIR) / "h6_stack_fast.py")
    smod.ttnn.synchronize_device = lambda _m: None
    smod.ttnn.deallocate = lambda _t: None
    fail_on_val = {"v": None}

    def _copy_h2d(src, dst):
        if fail_on_val["v"] is not None and src.val == fail_on_val["v"]:
            raise RuntimeError("injected mid-DMA fault")
        dst.val = src.val

    smod.ttnn.copy_host_to_device_tensor = _copy_h2d

    p_fl = tmp_path / "minimax_h3_fl2va_pruned_bf16.safetensors"
    p_rf = tmp_path / "minimax_h3_ref2va_pruned_bf16.safetensors"
    lora_a = tmp_path / "proj_a.safetensors"
    lora_b = tmp_path / "proj_b.safetensors"
    lora_c = tmp_path / "proj_c.safetensors"
    lora_d = tmp_path / "proj_d.safetensors"
    for p in (p_fl, p_rf, lora_a, lora_b, lora_c, lora_d):
        p.write_bytes(b"stub")

    def _bundle(val: float, with_lofi: bool = False):
        blk = {
            "n1": _FakeTT("n1", 1.0), "n2": _FakeTT("n2", 1.0),
            "qn": _FakeTT("qn", 1.0), "kn": _FakeTT("kn", 1.0),
            "qn32": _FakeTT("qn32", 1.0), "kn32": _FakeTT("kn32", 1.0),
            "qkv": _FakeTT("qkv", val), "out": _FakeTT("out", val),
            "fc1": _FakeTT("fc1", val), "fc2": _FakeTT("fc2", val),
        }
        if with_lofi:
            blk["out_lofi"] = _FakeTT("out_lofi", val)
        return {
            "W": [blk], "oc_dev": {}, "tr_w": {},
            "adaln": [], "norm1_host": [], "norm2_host": [],
            "_adaln_w_all": None, "_adaln_b_all": None, "_norm1_stack": None, "_norm2_stack": None,
            "_adaln_wb_fold_t": None, "oc_w": {}, "adaln_t_table": None, "rope_inv_freq": None,
        }

    stk = object.__new__(smod.H3FastStack)
    stk.ckpt = str(p_fl.resolve())
    stk.mesh = "mesh"
    stk.lora = None
    stk.nblocks = 1
    stk.tp = 4
    stk.hc = 14
    stk.hd_c = 1792
    stk.ffn_c = 3584
    stk.w_dt = smod.ttnn.bfloat16
    stk.audio_enabled = True
    stk.pdd_steps = 1
    stk.oc_level = "off"
    stk.oc_dev = {}
    stk.tr_w = {}
    stk._blocks_on_device = True
    stk._out_lofi_loaded = False
    stk.lofi_sdpa_start = 10
    stk.lofi_sdpa_end = 40
    stk._step_traces = {}
    stk.W = [{k: _FakeTT(f"d_{k}", 1.0) for k in ("n1", "n2", "qn", "kn", "qn32", "kn32", "qkv", "out", "fc1", "fc2")}]
    stk._host_swap_w = []
    stk.adaln = []; stk.norm1_host = []; stk.norm2_host = []
    stk._adaln_w_all = stk._adaln_b_all = stk._norm1_stack = stk._norm2_stack = stk._adaln_wb_fold_t = None
    stk.oc_w = {}; stk.adaln_t_table = None; stk.rope_inv_freq = None
    stk._ctx_cache = {}; stk._mod_dev_cache = {}; stk._mod_rm_dev_cache = {}; stk._txt_sp_cache = OrderedDict()
    stk._route_cache = {}; stk._route_caches = OrderedDict()
    stk._ag_bufs = {}; stk._rs_bufs = {}; stk._own_mesh = False
    stk._ckpt_host_bundles = {}
    stk.st = None

    monkeypatch.setattr(stk, "_build_host_bundle_from_ckpt", lambda _p: _bundle(1.0, stk._out_lofi_loaded))
    monkeypatch.setattr(stk, "_reopen_st", lambda _p: None)
    val_map = {str(lora_a.resolve()): 2.0, str(lora_b.resolve()): 3.0, str(lora_c.resolve()): 4.0, str(lora_d.resolve()): 5.0}
    monkeypatch.setattr(stk, "_build_lora_host_bundle", lambda lp, sc, prev_bundle, premerged_cpu=None: _bundle(val_map[lp], stk._out_lofi_loaded))

    # 1. Main -> LoRA A -> LoRA B -> Main (0 reallocs, exact restore, object.__new__ safe)
    qkv_id = id(stk.W[0]["qkv"])
    r_a = stk.set_lora(str(lora_a), 1.0, lora_id="proj_a")
    assert r_a["ok"] is True and stk.W[0]["qkv"].val == 2.0 and id(stk.W[0]["qkv"]) == qkv_id
    assert getattr(stk, "_active_lora_id", "") == "proj_a"
    assert stk.lora is None  # static CLI --lora untouched

    # No-op switch_ckpt(same ckpt) must preserve _active_lora_id
    r_noop = stk.switch_ckpt(str(p_fl))
    assert r_noop["ok"] is True and stk._active_lora_id == "proj_a"

    # 2. Fill 3-slot LRU (A, B, C) then load D -> LRU bounded to MAX_LORA_HOST_BUNDLES=3
    stk.set_lora(str(lora_b), 1.0, lora_id="proj_b")
    stk.set_lora(str(lora_c), 1.0, lora_id="proj_c")
    stk.set_lora(str(lora_d), 1.0, lora_id="proj_d")
    assert len(stk._lora_host_bundles) == smod.MAX_LORA_HOST_BUNDLES == 3

    # 3. Post-_ensure_out_lofi cache clear + injected mid-DMA failure on D->A rolls back to D cleanly without poisoning _ckpt_host_bundles
    stk._ckpt_host_bundles.clear()
    stk._lora_host_bundles.clear()
    fail_on_val["v"] = 2.0
    with pytest.raises(RuntimeError, match="mid-DMA"):
        stk.set_lora(str(lora_a), 1.0, lora_id="proj_a")
    fail_on_val["v"] = None
    assert stk.W[0]["qkv"].val == 5.0
    assert stk._active_lora_id == "proj_d"
    assert str(p_fl.resolve()) not in stk._ckpt_host_bundles  # NEVER poisoned with LoRA D weights!

    # 4. Return to Main rebuilds clean Main when absent from _ckpt_host_bundles
    r_main = stk.set_lora("", 1.0, lora_id="")
    assert r_main["ok"] is True and stk.W[0]["qkv"].val == 1.0 and stk._active_lora_id == ""

    # 5. Static CLI --lora refuses runtime set_lora
    stk.lora = object()
    with pytest.raises(ValueError, match="(?i)lora"):
        stk.set_lora(str(lora_a), 1.0, lora_id="proj_a")
    stk.lora = None

    # 6. close() clears _lora_host_bundles
    stk.close()
    assert len(stk._lora_host_bundles) == 0


def test_h6_server_fast_lora_discovery_cwe22_and_zero_new_stack_imports(monkeypatch, tmp_path) -> None:
    """Phase 3: h6_server_fast adds zero new top-level h6_stack_fast imports and enforces CWE-22 LoRA allowlist."""
    import ast
    import importlib.util
    import types
    from pathlib import Path

    srv_path = Path(ENGINE_DIR) / "h6_server_fast.py"
    tree = ast.parse(srv_path.read_text(encoding="utf-8"))
    stack_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "h6_stack_fast":
            stack_imports.update(alias.name for alias in node.names)
    assert stack_imports == {"CTX_CACHE_MAX", "DEFAULT_RS_NUM_LINKS", "ONCARD_MODES", "PROFILES", "H3FastStack"}

    st_stack = types.ModuleType("h6_stack_fast")
    st_stack.CTX_CACHE_MAX = 4
    st_stack.DEFAULT_RS_NUM_LINKS = 2
    st_stack.ONCARD_MODES = ("off", "final", "both")
    st_stack.PROFILES = ("bfp8_sparse", "pristine")
    st_stack.H3FastStack = object
    st_enc = types.ModuleType("h7_vae_enc_fast")
    st_enc.H3FastVAEEncoder = object
    st_dec = types.ModuleType("h7_vae_fast")
    st_dec.H3FastVAEDecoder = object
    monkeypatch.setitem(sys.modules, "h6_stack_fast", st_stack)
    monkeypatch.setitem(sys.modules, "h7_vae_enc_fast", st_enc)
    monkeypatch.setitem(sys.modules, "h7_vae_fast", st_dec)
    spec = importlib.util.spec_from_file_location("_h6_srv_lora_p3", srv_path)
    srv_mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(srv_mod)
    root = tmp_path / "loras"
    root.mkdir()
    good = root / "char1.safetensors"
    good.write_bytes(b"0" * 16)
    outside = tmp_path / "secret.safetensors"
    outside.write_bytes(b"secret")
    esc_link = root / "escape.safetensors"
    esc_link.symlink_to(outside)

    found = srv_mod.discover_allowed_loras((str(root),))
    ids = [item["id"] for item in found]
    assert "char1" in ids or "char1.safetensors" in ids
    assert not any("escape" in x for x in ids)
    assert all(str(tmp_path) not in json.dumps(item) for item in found)  # zero raw host paths!

    # Normalization of None / "" / "none" / "None (Main Model)" -> ("", "")
    for blank in (None, "", "none", "None (Main Model)"):
        assert srv_mod.resolve_allowed_lora_path(blank, (str(root),)) == ("", "")

    # Traversal & symlink escape refused
    for bad in ("../secret.safetensors", "/etc/passwd", "escape.safetensors", 123):
        with pytest.raises(ValueError):
            srv_mod.resolve_allowed_lora_path(bad, (str(root),))

    # VULN-2 / VULN-5 Repro: empty/dot segments rejected, TOCTOU symlink swap caught by revalidate_allowed_lora_path,
    # and _sanitize_lora_rpc_error strips raw host paths from RPC error messages.
    for bad_seg in ("proj//a", "proj/./a", "proj/a/"):
        with pytest.raises(ValueError):
            srv_mod.resolve_allowed_lora_path(bad_seg, (str(root),))

    lid, rp = srv_mod.resolve_allowed_lora_path("char1", (str(root),))
    assert lid == "char1" and rp == str(good.resolve())
    # Swap regular file with an escaping symlink between resolve and dev_lock acquisition
    good.unlink()
    good.symlink_to(outside)
    with pytest.raises(ValueError):
        srv_mod.revalidate_allowed_lora_path(lid, (str(root),))

    raw_err = FileNotFoundError(f"truncated safetensors in {rp!r} vs ckpt './comfy/models/fl2va.safetensors'")
    sanitized = srv_mod._sanitize_lora_rpc_error(
        raw_err,
        logical_id=lid,
        real_lora_path=rp,
        ckpt_path="./comfy/models/fl2va.safetensors",
        allowed_dirs=(str(root),),
    )
    assert str(tmp_path) not in sanitized
    assert "./comfy/models" not in sanitized
    assert "char1" in sanitized

    # Floor 20 Wave 1 (#7): revalidate_allowed_lora_path with expected_real_path uses 0 os.walk calls
    good.unlink()
    good.write_bytes(b"0" * 32)
    walk_calls = [0]
    orig_walk = os.walk

    def _counting_walk(*a, **kw):
        walk_calls[0] += 1
        return orig_walk(*a, **kw)

    monkeypatch.setattr(os, "walk", _counting_walk)
    lid2, rp2 = srv_mod.resolve_allowed_lora_path("char1", (str(root),))
    assert walk_calls[0] == 1
    rp_chk, st_chk = srv_mod.revalidate_allowed_lora_path(lid2, (str(root),), expected_real_path=rp2)
    assert rp_chk == rp2 and st_chk.st_size == 32 and walk_calls[0] == 1


def test_floor20_wave1_lora_zero_scale_max_bundles_and_client_timeout(monkeypatch, tmp_path) -> None:
    """Floor 20 Wave 1 (#3/#5/#8/#9): scale==0.0 shortcuts to Main, H3_MAX_LORA_HOST_BUNDLES honored, list/set_server_lora hardened."""
    import importlib.util
    import types
    from collections import OrderedDict
    from pathlib import Path
    import h3_3card_nodes as c3

    # 1. list_server_loras fail_open with short timeout returns quickly on missing socket
    res_off = c3.list_server_loras(str(tmp_path / "missing.sock"), timeout_s=0.1, fail_open=True)
    assert res_off["ok"] is False and res_off["loras"] == []

    # 2. set_server_lora forwards non-empty LoRAs to server even when active_lora matches (so server checks mtime/size),
    #    normalizes .safetensors suffix, and short-circuits Main -> Main
    rpc_calls: list[tuple[str, dict | None]] = []

    def _fake_rpc(_sock, op, payload=None, extra_hdr=None, timeout_s=None):
        rpc_calls.append((op, extra_hdr))
        if op == "stat":
            return {"ok": True, "active_lora": "char1", "active_lora_scale": None}, None
        return {"ok": True, "active_lora": extra_hdr["lora"], "active_lora_scale": extra_hdr["scale"]}, None

    monkeypatch.setattr(c3, "_call_h6_pickle", _fake_rpc)
    ack = c3.set_server_lora("/fake.sock", "char1.safetensors", 1.0)
    assert ack["ok"] is True
    assert rpc_calls[-1] == ("set_lora", {"lora": "char1", "scale": 1.0})

    # 3. H3FastStack.set_lora scale == 0.0 shortcuts to clean Main with 0 _build_lora_host_bundle calls & respects H3_MAX_LORA_HOST_BUNDLES
    class _FakeT:
        def __init__(self, val: float):
            self.val = val

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.bfloat16 = "bf16"
    fake_ttnn.bfp8_b = "bfp8_b"
    fake_ttnn.copy_host_to_device_tensor = lambda src, dst: setattr(dst, "val", src.val)
    fake_ttnn.synchronize_device = lambda _m: None
    fake_ttnn.deallocate = lambda _t: None
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)
    for mod_nm in (
        "models", "models.tt_dit", "models.tt_dit.models", "models.tt_dit.models.transformers",
        "models.tt_dit.models.transformers.minimax_h3", "models.tt_dit.models.transformers.minimax_h3.adaln_tilerow",
        "models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3",
        "models.tt_dit.utils", "models.tt_dit.utils.mochi", "models.tt_dit.utils.tensor",
    ):
        m = types.ModuleType(mod_nm)
        m.tilerow_remap = lambda *a, **k: None
        m.prepare_rope_tables = lambda *a, **k: None
        m.rope_channel_permutation = lambda *a, **k: None
        m.get_rot_transformation_mat = lambda *a, **k: None
        m.prepare_for_fused_swiglu = lambda *a, **k: None
        monkeypatch.setitem(sys.modules, mod_nm, m)

    spec = importlib.util.spec_from_file_location("_h6_stk_f20", Path(ENGINE_DIR) / "h6_stack_fast.py")
    smod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(smod)

    monkeypatch.setenv("H3_MAX_LORA_HOST_BUNDLES", "1")
    assert smod._max_lora_host_bundles() == 1

    p_fl = tmp_path / "fl2va.safetensors"
    p_fl.write_bytes(b"fl")
    lora_a = tmp_path / "a.safetensors"
    lora_b = tmp_path / "b.safetensors"
    lora_a.write_bytes(b"la")
    lora_b.write_bytes(b"lb")

    def _bundle(val: float) -> dict:
        return {"W": [{"qkv": _FakeT(val)}], "oc_dev": {}, "tr_w": {}, "_materialized": True}

    stk = object.__new__(smod.H3FastStack)
    stk.lora = None
    stk.ckpt = str(p_fl)
    stk.mesh = object()
    stk.W = [{"qkv": _FakeT(1.0)}]
    stk.oc_level = "off"
    stk.oc_dev = {}
    stk.tr_w = {}
    stk._out_lofi_loaded = False
    stk._ckpt_host_bundles = {str(p_fl.resolve()): _bundle(1.0)}
    stk._lora_host_bundles = OrderedDict()
    stk.release_traces = lambda: None
    stk._free_route_cache = lambda: None
    stk._snapshot_active_bundle = lambda: _bundle(stk.W[0]["qkv"].val)
    builds = [0]

    def _fake_build(lp, sc, _prev, premerged_cpu=None):
        builds[0] += 1
        return _bundle(2.0 if lp == str(lora_a.resolve()) else 3.0)

    stk._build_lora_host_bundle = _fake_build
    stk.set_lora(str(lora_a), 1.0, lora_id="a")
    assert stk.W[0]["qkv"].val == 2.0 and builds[0] == 1
    # scale == 0.0 shortcuts to Main with 0 new builds & 0 new LRU entries
    r0 = stk.set_lora(str(lora_b), 0.0, lora_id="b")
    assert r0["ok"] is True and stk.W[0]["qkv"].val == 1.0 and stk._active_lora_id == "" and builds[0] == 1
    # H3_MAX_LORA_HOST_BUNDLES=1 caps LRU to 1
    stk.set_lora(str(lora_b), 1.0, lora_id="b")
    assert len(stk._lora_host_bundles) == 1
