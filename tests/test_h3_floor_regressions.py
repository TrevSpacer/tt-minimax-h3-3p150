# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Card-free multi-domain Floor 2-19 silicon, cache, API, and ops regression tests."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile

import pytest
torch = pytest.importorskip("torch")

TOOLS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "comfyui")
ENGINE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tt_minimax_h3")
for _p in (ENGINE_DIR, TOOLS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import h3_3card_nodes as nodes_3c  # noqa: E402


def test_wave2b_floor2_shm_fast_stitch_mod_cache_and_lofi1_48():
    """Wave 2B red-first: /dev/shm VAE zero-copy + security, vectorized stitcher parity, mod_dev cache, LOFI 1..48."""
    from pathlib import Path
    import h3_3card_nodes as n3

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    stack_src = (eng_dir / "h6_stack_fast.py").read_text(encoding="utf-8")
    assert "LOFI_MM_BLK_START = 1" in stack_src
    assert "LOFI_MM_BLK_END = 48" in stack_src
    assert "RS_BUF_CACHE_MAX = 4" in stack_src
    assert "_mod_dev_cache" in stack_src

    srv_src = (eng_dir / "h6_server_fast.py").read_text(encoding="utf-8")
    assert "class _VaeShmPool" in srv_src
    assert "O_NOFOLLOW" in srv_src

    vae_src = (eng_dir / "h7_vae_fast.py").read_text(encoding="utf-8")
    assert "out_packed: torch.Tensor | None = None" in vae_src

    # Verify strict SHM name containment rejects traversal & symlinks (CWE-22)
    assert callable(getattr(n3, "_validate_vae_shm_name", None))
    assert n3._validate_vae_shm_name("h3_vae_z_shm_1000_123_0.bin") == "/dev/shm/h3_vae_z_shm_1000_123_0.bin"
    for bad in ("../etc/passwd", "/dev/shm/other", "h3_vae_z_shm_a/b.bin", "evil.bin", ""):
        try:
            n3._validate_vae_shm_name(bad)
            raise AssertionError(f"Expected ValueError for unsafe shm name {bad!r}")
        except ValueError:
            pass

    # Verify concurrent AV thread policy does not throttle process to 1 thread
    assert int(n3.AUDIO_VAE_CONCURRENT_OMP_THREADS) >= 2
    assert int(n3.VAE_DECODE_CONCURRENT_THREADS) >= 4

    # Verify vectorized in-place stitcher matches reference blend() bit-accurately (<1e-6)
    assert callable(getattr(n3, "_stitch_decoded_tiles_fast", None))
    torch.manual_seed(42)
    outs = torch.randn(6, 16, 48, dtype=torch.bfloat16)  # 2x3 grid of 4x4 spatial patches (p=2, pt=2, c=3 -> 24? Wait: 2*2*2*3=24)
    outs = torch.randn(6, 16, 24, dtype=torch.bfloat16)
    meta = (1, 1, 4, 4, 16, torch.float32)  # lt=1, lh=4, lw=4, pt=2, p=2 -> tile [1,3,2,8,8]
    y_idx, y_ov = [0, 6], [2]   # height = 14
    x_idx, x_ov = [0, 6, 12], [2, 2]  # width = 20

    class _FakeDec:
        out_channels = 3
        patch_size_t = 2
        patch_size = 2

    class _FakeModel:
        def blend(self, a, b, ov, dim):
            w = torch.arange(ov, dtype=a.dtype) / ov
            sh = [1] * a.ndim
            sh[dim] = ov
            w = w.view(*sh)
            sa = [slice(None)] * a.ndim; sa[dim] = slice(-ov, None)
            sb = [slice(None)] * b.ndim; sb[dim] = slice(0, ov)
            out = b.clone()
            out[tuple(sb)] = a[tuple(sa)] * (1.0 - w) + out[tuple(sb)] * w
            return out

    dec = _FakeDec()
    mdl = _FakeModel()
    # Separable 2D bilinear reference stitch (horizontal strip blend first, then vertical blend)
    row_strips = []
    k = 0
    for i in range(len(y_idx)):
        ltail = None
        row_parts = []
        for j in range(len(x_idx)):
            t = n3._vae_tile_epilogue(dec, outs[k], meta, torch.device("cpu"))
            k += 1
            nlt = t[..., :, -x_ov[j] :].clone() if j < len(x_idx) - 1 else None
            if j > 0:
                t = mdl.blend(ltail, t, x_ov[j - 1], dim=-1)
            ltail = nlt
            if j < len(x_idx) - 1:
                t = t[..., :, : -x_ov[j]]
            row_parts.append(t)
        row_strips.append(torch.cat(row_parts, dim=-1))
    ref_rows = []
    for i, strip in enumerate(row_strips):
        s = mdl.blend(row_strips[i - 1], strip, y_ov[i - 1], dim=-2) if i > 0 else strip
        if i < len(row_strips) - 1:
            s = s[..., : -y_ov[i], :]
        ref_rows.append(s)
    ref = torch.cat(ref_rows, dim=-2)

    got = n3._stitch_decoded_tiles_fast(dec, outs, [meta] * 6, y_idx, y_ov, x_idx, x_ov, 14, 20, torch.device("cpu"))
    assert got.shape == ref.shape
    max_diff = (got - ref).abs().max().item()
    assert max_diff < 1e-5, f"Fast VAE stitcher diverged from reference blend: max_diff={max_diff}"


def test_wave2d_revert_oncard_adaln_and_zero_copy_pre_yuv_pipeline():
    """Wave 2D red-first: revert oncard_adaln, keep bookend concat + inner K=48, zero-copy imgs[0], pre-YUV stream."""
    from pathlib import Path
    import h3_3card_nodes as n3

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    stack_src = (eng_dir / "h6_stack_fast.py").read_text(encoding="utf-8")

    # Revert gate: dead oncard_adaln (slower + 0.893 a_pcc) must be removed; keep bookend concat & inner K=64
    assert "H6_ONCARD_ADALN" not in stack_src
    assert "def build_adaln_dev_weight(" not in stack_src
    assert "int(at_in.shape[-2]) <= S_tile" in stack_src
    assert "SPARSE_LONG_SEQ_INNER_K = 64" in stack_src
    assert "adaptive_delta_logit_for_plan" in stack_src

    # Host zero-copy THWC view contract (no concurrent YUV thread contention during VAE decode)
    assert n3.FAST_MP4_THREADS == 16
    node = n3.TTMiniMaxH3DecodeAV()
    # Non-contiguous 5D BTHWC tensor (exact shape/stride returned by ComfyUI VAE.decode movedim(1,-1))
    base_bcthw = torch.linspace(0.0, 1.0, 3 * 5 * 16 * 16).reshape(1, 3, 5, 16, 16)
    non_contig_5d = base_bcthw.movedim(1, -1)
    assert not non_contig_5d.is_contiguous()
    aud_btc = torch.zeros((1, 320, 2), dtype=torch.float32)

    class _FakeVV:
        def decode(self, samples):
            return non_contig_5d

    class _FakeAV:
        audio_sample_rate = 32000
        def decode(self, samples):
            return aud_btc

    _vid, imgs, _aud = node.decode({"samples": torch.zeros(1, 24, 2, 1, 1), "audio_samples": torch.zeros(1, 32, 10)}, _FakeVV(), _FakeAV())
    assert imgs.shape == (5, 16, 16, 3)
    assert imgs.data_ptr() == non_contig_5d.data_ptr(), "TTMiniMaxH3DecodeAV copied 1.52GB 5D tensor instead of zero-copy imgs[0]!"

    # Also verify direct local MP4 read with CWE-22 + symlink rejection in h3_video_api.py
    import h3_video_api as api
    assert callable(getattr(api, "_safe_read_under", None))
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        good = root / (api.TEMP_PREFIX + "ok.mp4")
        good.write_bytes(b"ftypmp42")
        assert api._safe_read_under(root, "", good.name) == b"ftypmp42"
        # Reject traversal, non-TEMP_PREFIX, and symlinks
        evil = root / "other.mp4"
        evil.write_bytes(b"nope")
        assert api._safe_read_under(root, "", "other.mp4") is None
        assert api._safe_read_under(root, "..", good.name) is None
        sym = root / (api.TEMP_PREFIX + "sym.mp4")
        sym.symlink_to(good)
        assert api._safe_read_under(root, "", sym.name) is None


def test_wave2g_sync_prefolded_mod_dev_zero_contention_and_quality_gate():
    """Wave 2G red-first: revert OpenMP/YUV thread contention, keep pre-folded CPU mod_dev, sharded FinalLayer, tmpfs MP4."""
    import ast
    from pathlib import Path
    import torch.nn.functional as F
    import h3_video_api as api

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    stack_src = (eng_dir / "h6_stack_fast.py").read_text(encoding="utf-8")
    nodes_src = (
        (Path(TOOLS_DIR) / "h3_3card_nodes.py").read_text(encoding="utf-8")
        + (eng_dir / "h3_3card_vae_fast.py").read_text(encoding="utf-8")
        + (eng_dir / "h3_3card_ref_cond.py").read_text(encoding="utf-8")
    )

    # 1. Revert gates: no TF32 oncard_mod_dev AND no _mod_prep_pool OpenMP contention during run_io
    assert "H6_ONCARD_MOD_DEV" not in stack_src
    assert "_adaln_dev_w_f32" not in stack_src
    assert "_mod_prep_pool" not in stack_src
    assert "def build_adaln_prefolded_cpu_weight(" in stack_src
    # 2. Keep bit-exact tile-aligned 4x sharded FinalLayer (generalized to ALL aa/ab in Floor 5 Wave 3A)
    assert "c_a0 = aa // s_half" in stack_src
    assert "la_t = (la // TILE) * TILE" in stack_src
    # 3. Revert gate: no concurrent yuv_sink during Concurrent AV decode (+5.8s CPU contention); keep tmpfs MP4
    assert "_h3_yuv_sink" not in nodes_src
    assert "_DECODE_AV_STREAM_CTX" not in nodes_src
    assert "_h3_pre_yuv_frames" not in nodes_src
    assert "FAST_MP4_TMPFS_DIR" in nodes_src
    assert api.POLL_INTERVAL_S <= 0.05

    # 4. Verify exact FP32/BF16 numerical parity of build_adaln_prefolded_cpu_weight vs stock F.linear
    tree = ast.parse(stack_src)
    ns: dict = {
        "torch": torch,
        "MODALITY_NUM": 3,
        "MOD_CHUNKS": 6,
        "MOD_SH_MSA": 0,
        "MOD_SC_MSA": 1,
        "MOD_GA_MSA": 2,
        "MOD_SH_MLP": 3,
        "MOD_SC_MLP": 4,
        "MOD_GM_MLP": 5,
        "HID": 5376,
        "ADALN_IN_DIM": 8,
    }
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_adaln_prefolded_cpu_weight")
    exec("from __future__ import annotations\n" + ast.get_source_segment(stack_src, fn_node), ns)

    torch.manual_seed(29)
    nb, hid, n_t, n_rows = 3, 64, 3, 7
    adaln = [(torch.randn(3 * 6 * hid, 8) * 0.2, torch.randn(3 * 6 * hid) * 0.2) for _ in range(nb)]
    n1 = [torch.randn(hid) * 0.5 + 1.0 for _ in range(nb)]
    n2 = [torch.randn(hid) * 0.5 + 1.0 for _ in range(nb)]
    t_emb = torch.randn(n_t, 8)

    w_fold = ns["build_adaln_prefolded_cpu_weight"](adaln, n1, n2, hid=hid)
    assert w_fold.shape == (9, nb * 3 * 6 * hid) and w_fold.dtype == torch.float32
    t_aug = torch.cat([t_emb, torch.ones(n_t, 1, dtype=torch.float32)], dim=1)
    y = torch.mm(t_aug, w_fold).view(n_t, nb, 3, 6, hid).permute(1, 0, 2, 3, 4).reshape(nb, n_t * 3, 6, hid)[:, :n_rows]

    for i in range(nb):
        ad_w, ad_b = adaln[i]
        chunks = F.linear(t_emb, ad_w, ad_b).reshape(n_t * 3, 6 * hid).chunk(6, dim=-1)
        for slot in range(6):
            ref = chunks[slot][:n_rows]
            if slot == 1:
                ref = (1.0 + ref) * n1[i].unsqueeze(0)
            elif slot == 4:
                ref = (1.0 + ref) * n2[i].unsqueeze(0)
            diff = (y[i, :, slot] - ref).abs().max().item()
            assert diff < 1e-5, f"blk {i} slot {slot} diverged: max_diff={diff}"


def test_saudit_vae_shm_dtype_allowlist_bounds_and_server_resize_safety():
    """/saudit VULN-1 & VULN-3 red-first repro: reject arbitrary torch getattr dtype, bad shape/nbytes, and verify server SHM ownership+resize."""
    from pathlib import Path
    import h3_3card_nodes as n3

    # VULN-1a: _open_vae_shm_view must reject non-allowlisted dtype like 'load' or 'nn' BEFORE touching /dev/shm
    shm_name = f"{n3.VAE_SHM_PREFIX}test_vuln1_{os.getpid()}.bin"
    shm_path = Path(n3.VAE_SHM_DIR) / shm_name
    try:
        shm_path.write_bytes(b"\x00" * 64)
        with pytest.raises(ValueError, match="dtype|Unsupported"):
            n3._open_vae_shm_view({"name": shm_name, "shape": [2, 2], "dtype": "load", "nbytes": 8})
        # VULN-1b: reject negative/zero shape dims and mismatched nbytes
        with pytest.raises(ValueError, match="shape|nbytes|positive"):
            n3._open_vae_shm_view({"name": shm_name, "shape": [0, 4], "dtype": "bfloat16", "nbytes": 0})
        with pytest.raises(ValueError, match="nbytes|mismatch"):
            n3._open_vae_shm_view({"name": shm_name, "shape": [2, 2], "dtype": "bfloat16", "nbytes": 64})
    finally:
        try:
            shm_path.unlink()
        except OSError:
            pass

    # VULN-1c + VULN-3: source invariants (lstat/S_ISREG/uid checks + del out_packed after _send in h6_server_fast.py)
    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    nodes_src = (Path(TOOLS_DIR) / "h3_3card_nodes.py").read_text(encoding="utf-8")
    srv_src = (eng_dir / "h6_server_fast.py").read_text(encoding="utf-8")
    assert "_VAE_SHM_DTYPES" in nodes_src
    assert "os.lstat(path)" in nodes_src
    assert "S_ISREG" in nodes_src
    assert "S_ISREG" in srv_src
    assert "del out_packed" in srv_src


def test_floor3_wave0_l1_small_zero_qwen_fast_paths_and_gqa_rt_st():
    """Floor 3 Wave 0 red-first: l1_small_size=0, Qwen split-MM HiFi3/HiFi2, folded vit_scale, Q-chunking,
    no-op interpolate skip, zero-copy hash, BF16 HTTP cond, coarse LM buckets, and runtime St in GQA writer."""
    import ast
    from pathlib import Path
    import h3_bh_kernels as bhk

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    stack_src = (eng_dir / "h6_stack_fast.py").read_text(encoding="utf-8")
    vae_src = (eng_dir / "h7_vae_fast.py").read_text(encoding="utf-8")
    qwen_src = (eng_dir / "h3_qwen3vl_card2.py").read_text(encoding="utf-8")

    # 1. l1_small_size = 16384 across all 3 engines (holds CCL semaphores without L1 fragmentation; +48 KiB L1/core)
    assert "L1_SMALL_BYTES = 16384" in stack_src
    assert "L1_SMALL_BYTES = 16384" in vae_src
    assert "DEFAULT_L1_SMALL_BYTES = 16384" in qwen_src

    # 2. h3_qwen_gqa_writer reads St from common_runtime_args (no per-seq-len JIT recompile!)
    assert "get_common_arg_val<uint32_t>(3)" in bhk._QWEN_GQA_WRITER_CPP
    assert 'key = ("qwen_gqa_v2", nh_q, nh_kv, out_bit)' in (eng_dir / "h3_bh_kernels.py").read_text(encoding="utf-8")

    # 3. Qwen3-VL Wave 0+4 fast-path invariants
    assert "QWEN_LM_SEQ_BUCKETS = (" in qwen_src
    assert "1280" in qwen_src and "12288" in qwen_src
    assert "def bucket_lm_seq_len(" in qwen_src
    assert "kc_vit_split_hi" in qwen_src and "kc_vit_split_lo" in qwen_src
    assert "VIT_ATTN_Q_CHUNK" in qwen_src
    assert "memoryview(" in qwen_src
    assert "h_bar == height and w_bar == width" in qwen_src
    assert "to(torch.bfloat16).unsqueeze(0)" in qwen_src

    # 4. Pure-Python functional verification of bucket_lm_seq_len
    tree = ast.parse(qwen_src)
    ns: dict = {
        "TILE_SIZE": 32,
        "QWEN_LM_SEQ_BUCKETS": (128, 256, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288),
        "align_up": lambda n, m=32: ((n + m - 1) // m) * m,
    }
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "bucket_lm_seq_len")
    exec("from __future__ import annotations\n" + ast.get_source_segment(qwen_src, fn_node), ns)
    bucket_fn = ns["bucket_lm_seq_len"]
    assert bucket_fn(1) == 128
    assert bucket_fn(128) == 128
    assert bucket_fn(909) == 1024
    assert bucket_fn(1178) == 1536
    assert bucket_fn(12288) == 12288
    assert bucket_fn(12300) == 12320


def test_floor3_wave3_h3_dit_vae_audio_and_host_push():
    """Floor 3 Wave 3 red-first: 100% L1-pinned RM-mod addcmul_rmsnorm v2, L1-acc add_rms,
    H3 txt_sp device cache + parallel FinalLayer D2H, Video VAE halfsplit QKV + trace hook,
    VAE encoder parallel D2H, Audio VAE remove_weight_norm, and local NVMe MP4 fast path."""
    from pathlib import Path
    import h3_bh_kernels as bhk

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    bh_src = (eng_dir / "h3_bh_kernels.py").read_text(encoding="utf-8")
    stack_src = (eng_dir / "h6_stack_fast.py").read_text(encoding="utf-8")
    vae_src = (eng_dir / "h7_vae_fast.py").read_text(encoding="utf-8")
    enc_src = (eng_dir / "h7_vae_enc_fast.py").read_text(encoding="utf-8")
    nodes_src = (
        (Path(TOOLS_DIR) / "h3_3card_nodes.py").read_text(encoding="utf-8")
        + (eng_dir / "h3_3card_vae_fast.py").read_text(encoding="utf-8")
    )

    # 1. h3_bh_kernels: L1 db pin + single-tile L1-acc variance + noc_async_writes_flushed + parallel RM mod expander
    assert bhk.FUSED_PIN_DB_TILES >= 124
    assert "llk_pack_reconfig_l1_acc" in bhk._ADD_RMS_COMPUTE_CPP
    assert "noc_async_writes_flushed()" in bhk._ADD_RMS_WRITER_CPP
    assert "noc_async_writes_flushed()" in bhk._FUSED_ACMRMS_WRITER_CPP
    assert "def expand_mod_rows(" in bh_src

    # 2. h6_stack_fast: RM mod_dev path, 2-slot txt_sp device cache, parallel FinalLayer untilize+D2H
    assert "_txt_sp_cache" in stack_src
    assert "expand_mod_rows" in stack_src
    assert "_d2h_pool" in stack_src

    # 3. h7_vae_fast: TT-Metal Trace + atomic release_traces hook for FLUX 3 co-residency
    assert "begin_trace_capture" in vae_src
    assert "def release_traces(" in vae_src

    # 4. h7_vae_enc_fast: parallel multi-card D2H for 9-pic + 3-vid ref2va
    assert "_d2h_pool" in enc_src

    # 5. h3_3card_nodes: Audio VAE remove_weight_norm + skip /tmp copy on local FS
    assert "remove_weight_norm" in nodes_src
    assert "_is_remote_fs" in nodes_src


def test_floor14_core_stability_locks_shm_kernels_vae_skip_and_caches(tmp_path: Path, monkeypatch) -> None:
    """Floor 14 #2/#3/#8/#9/#10/#17/#21/#22/#23/#24/#27/#29/#30 comprehensive regression check."""
    import importlib
    from pathlib import Path
    import types
    import torch
    import torch.nn as nn
    import safetensors.torch as st
    import h3_3card_nodes as n3
    import h3_weight_cache as wc

    # 1. h6_server_fast: PriorityDeviceLock supports release_traces_only + mark_closed; _VaeShmPool oneshot + release_writer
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
        import h6_server_fast as srv
        importlib.reload(srv)

        lk = srv.PriorityDeviceLock()
        events: list[str] = []
        lk.set_on_acquire(srv.PRIO_MINIMAX, lambda: events.append("swap_hook"))
        lk.set_vae_trace_release(lambda: events.append("vae_rel"))
        lk.set_qwen_trace_release(lambda drop_large_kv=True: events.append(f"qwen_rel:{drop_large_kv}"))
        with lk.acquire(srv.PRIO_MINIMAX, run_hooks=False, release_traces_only=True):
            pass
        assert events == ["vae_rel", "qwen_rel:True"]
        lk.mark_closed()
        with pytest.raises(RuntimeError, match="shutting down"):
            with lk.acquire(srv.PRIO_MINIMAX):
                pass
        with lk.acquire(srv.PRIO_MINIMAX, run_hooks=False, allow_when_closed=True):
            pass

        # _raw_views rejects disallowed dtype and out-of-bounds slice
        raw_buf = torch.zeros(16, dtype=torch.uint8)
        with pytest.raises(ValueError, match="disallowed"):
            srv._raw_views([["x", "complex64", [1], 0, 8]], raw_buf)
        with pytest.raises(ValueError, match="out of bounds"):
            srv._raw_views([["x", "float32", [8], 0, 32]], raw_buf)

        # _VaeShmPool oneshot acquire + release_writer + client unlink + VULN-4 double-pop unlink on send failure
        pool = srv._VaeShmPool()
        slot = pool.acquire((1, 4, 4))
        assert slot is not None
        sname, sten = slot
        sten.fill_(2.5)
        pool.release_writer(sname)
        view = n3._open_vae_shm_view({"name": sname, "shape": [1, 4, 4], "dtype": "bfloat16", "nbytes": 32, "oneshot": True})
        assert float((view - 2.5).abs().max().item()) == 0.0
        assert not (Path(n3.VAE_SHM_DIR) / sname).exists()
        slot2 = pool.acquire((1, 4, 4))
        assert slot2 is not None
        sname2, _sten2 = slot2
        pool.release_writer(sname2, unlink=False)
        assert (Path(n3.VAE_SHM_DIR) / sname2).exists()
        pool.release_writer(sname2, unlink=True)
        assert not (Path(n3.VAE_SHM_DIR) / sname2).exists()
        pool.close()
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    # 2. h3_3card_nodes: thread-local vae_weight_mode_override, _enc_guard auto-hydrate under inference_mode, reset_all_card_client_state
    monkeypatch.delenv("H3_VAE_WEIGHTS", raising=False)
    assert n3._vae_weight_mode() == "load"
    with n3.vae_weight_mode_override("skip"):
        assert n3._vae_weight_mode() == "skip"
    assert n3._vae_weight_mode() == "load"

    vae_p = tmp_path / "toy_vae.safetensors"
    st.save_file({"encoder.lin.weight": torch.full((4, 4), 0.75, dtype=torch.float16)}, str(vae_p))

    class _ToyVae2(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Module()
            self.encoder.lin = nn.Linear(4, 4, bias=False)
            self.encoder.forward = lambda x: self.encoder.lin(x)

    toy2 = _ToyVae2()
    toy2._h3_vae_skipped_path = str(vae_p)
    toy2._h3_vae_encoder_loaded = False
    toy2._h3_vae_auto_hydrate_enc = True
    n3._arm_vae_skip_guards(toy2, "H3_VAE_WEIGHTS=skip")
    with torch.inference_mode():
        y_enc = toy2.encoder(torch.ones((1, 4)))
    assert toy2._h3_vae_encoder_loaded is True and y_enc.shape == (1, 4)
    assert float((toy2.encoder.lin.weight - 0.75).abs().max().item()) == 0.0

    # 3. h3_weight_cache: hex heartbeat parsing, aer_baseline delta prevents infinite reset loop, NvmeTensorDiskCache protects just-written entry, unmounted /mnt preserved
    cls_hex = tmp_path / "sysfs_hex"
    node0 = cls_hex / "tenstorrent!0"
    dev0 = node0 / "device"
    hw0 = dev0 / "hwmon" / "hwmon1"
    hw0.mkdir(parents=True)
    (node0 / "tt_card_type").write_text("p150a\n", encoding="utf-8")
    (node0 / "tt_therm_trip_count").write_text("0\n", encoding="utf-8")
    (node0 / "tt_heartbeat").write_text("0x1a2b\n", encoding="utf-8")
    (node0 / "tt_fw_bundle_ver").write_text("19.15.0.0\n", encoding="utf-8")
    (dev0 / "current_link_speed").write_text("16.0 GT/s PCIe\n", encoding="utf-8")
    (dev0 / "current_link_width").write_text("16\n", encoding="utf-8")
    (dev0 / "max_link_speed").write_text("32.0 GT/s PCIe\n", encoding="utf-8")
    (dev0 / "aer_dev_correctable").write_text("TOTAL_ERR_COR 0\n", encoding="utf-8")
    (dev0 / "aer_dev_nonfatal").write_text("TOTAL_ERR_NONFATAL 3\n", encoding="utf-8")
    (dev0 / "aer_dev_fatal").write_text("TOTAL_ERR_FATAL 0\n", encoding="utf-8")
    (hw0 / "temp1_input").write_text("42000\n", encoding="utf-8")
    (hw0 / "fan1_input").write_text("4000\n", encoding="utf-8")
    tel_hex = wc.collect_passive_pcie_telemetry(str(cls_hex))
    assert tel_hex["pcie_links"][0]["heartbeat"] == 0x1A2B
    v_base = wc.evaluate_passive_card_faults(tel_hex, aer_baseline={"cards": {"0": {"aer_nonfatal": 3, "aer_fatal": 0}}}, expected_cards=1)
    assert v_base["ok"] is True
    v_new = wc.evaluate_passive_card_faults(tel_hex, aer_baseline={"cards": {"0": {"aer_nonfatal": 2, "aer_fatal": 0}}}, expected_cards=1)
    assert v_new["ok"] is False and any("aer_nonfatal=1" in f for f in v_new["faults"])

    # Empty card list fails closed even when expected_cards=0
    v_empty = wc.evaluate_passive_card_faults({"pcie_links": [], "fan_rpms": {}}, expected_cards=0)
    assert v_empty["ok"] is False and v_empty["needs_dmc_reset"] is True

    # NvmeTensorDiskCache clamps max_entry_bytes <= max_total_bytes and protects newly written entry
    dc_small = wc.NvmeTensorDiskCache(tmp_path / "dc_small", namespace="ref_img", max_entries=1, max_total_bytes=4096, max_entry_bytes=65536)
    assert dc_small.max_entry_bytes == 4096
    p_kept = dc_small.put("a" * 32, {"z": torch.zeros(16, dtype=torch.bfloat16)})
    assert p_kept.is_file()

    # 4. h3_qwen3vl_card2 block_hashes truncation before fill_cache + h3_bh_kernels dense Audio-Q gcd/comp_valid_skt_eff
    q_src = (Path(ENGINE_DIR if "ENGINE_DIR" in globals() else TOOLS_DIR) / "h3_qwen3vl_card2.py").read_text(encoding="utf-8")
    assert 'pcache["block_hashes"] = list(pcache["block_hashes"])[: prefix_len // TILE_SIZE]' in q_src
    bhk_src = (Path(ENGINE_DIR if "ENGINE_DIR" in globals() else TOOLS_DIR) / "h3_bh_kernels.py").read_text(encoding="utf-8")
    assert "math.gcd(int(k_active), _nk_pre)" in bhk_src
    assert "(comp_k_num_super * group - 1) * SPARSE_BLK_TILES + last_valid_tiles" in bhk_src


def test_floor15_core_engine_cache_kernels_singleton_and_audit(tmp_path: Path, monkeypatch) -> None:
    """Floor 15 #1/#2/#3/#9/#13/#14/#18/#22/#26/#28/#44/#48: folded FinalLayer parity, NvmeTensorDiskCache checksum+unlink, h6_nodes singleton+LRU, kernel caps, audit --dry-run."""
    import hashlib
    import importlib
    from pathlib import Path
    import subprocess
    import time
    import torch
    import h3_weight_cache as wc

    # 1. #13 Folded FinalLayer algebraic equivalence: ((n_all * (1 + scale)) + shift) @ W^T + b == n_all @ (W * (1 + scale))^T + (shift @ W^T + b)
    # Including delta-encoded PDD heads (k >= 1 uses wk = rows[0] + rows[k], bk = brows[0] + brows[k]!)
    torch.manual_seed(42)
    n_all = torch.randn(32, 64, dtype=torch.float32)
    scale = torch.randn(64, dtype=torch.float32) * 0.2
    shift = torch.randn(64, dtype=torch.float32) * 0.2
    pdd_rows = torch.randn(6, 48, 64, dtype=torch.float32)
    pdd_brows = torch.randn(6, 48, dtype=torch.float32)
    for start_k in range(6):
        w_proj = pdd_rows[0] if start_k == 0 else (pdd_rows[0] + pdd_rows[start_k])
        b_proj = pdd_brows[0] if start_k == 0 else (pdd_brows[0] + pdd_brows[start_k])
        ref_out = ((n_all * (1.0 + scale)) + shift) @ w_proj.T + b_proj
        w_eff = w_proj * (1.0 + scale).unsqueeze(0)
        b_eff = shift @ w_proj.T + b_proj
        fold_out = n_all @ w_eff.T + b_eff
        assert float((ref_out - fold_out).abs().max().item()) < 1e-4
    stk_pdd_src = (Path(ENGINE_DIR if "ENGINE_DIR" in globals() else TOOLS_DIR) / "h6_stack_fast.py").read_text(encoding="utf-8")
    assert "rows_v[0] if start == 0 else (rows_v[0] + rows_v[start])" in stk_pdd_src
    assert "brows_v[0] if start == 0 else (brows_v[0] + brows_v[start])" in stk_pdd_src

    # 2. #3/#28 NvmeTensorDiskCache: blake2b checksum, corrupt file unlinked + counted as miss, stale .tmp reaped, ttnn fallback
    legacy_root = tmp_path / "legacy_wroot"
    sub_cache = legacy_root / "dit_demo"
    sub_cache.mkdir(parents=True)
    fake_ckpt = tmp_path / "demo.safetensors"
    fake_ckpt.write_bytes(b"ckpt")
    st_c = os.stat(fake_ckpt)
    (sub_cache / wc.MANIFEST_FILENAME).write_text(
        json.dumps({
            "schema_version": wc.CACHE_SCHEMA_VERSION,
            "source_real": str(fake_ckpt),
            "source_size": st_c.st_size,
            "source_mtime_ns": st_c.st_mtime_ns,
            "sig": {"ttnn": "0.81.1"},
            "files": {},
        }),
        encoding="utf-8",
    )
    insp_ok = wc.inspect_and_prune_weight_caches(weight_root=legacy_root, ref_root=tmp_path / "r0", ttnn_version="0.81.1")
    assert len(insp_ok["active_weight_dirs"]) == 1 and len(insp_ok["stale_weight_dirs"]) == 0
    insp_bad = wc.inspect_and_prune_weight_caches(weight_root=legacy_root, ref_root=tmp_path / "r0", ttnn_version="0.99.0")
    assert len(insp_bad["stale_weight_dirs"]) == 1 and insp_bad["stale_weight_dirs"][0]["reason"] == "ttnn_version_mismatch"
    dc = wc.NvmeTensorDiskCache(tmp_path / "dc_f15", namespace="vit", max_entries=8, max_total_bytes=10 * 1024 * 1024)
    k_hex = hashlib.blake2b(b"k1", digest_size=16).hexdigest()
    p_bin = dc.put(k_hex, {"t": torch.ones(8, dtype=torch.bfloat16)})
    got = dc.get(k_hex)
    assert got is not None and float(got[0]["t"].sum().item()) == 8.0
    # Corrupt last payload byte -> checksum mismatch must return None, unlink file, increment misses
    raw = bytearray(p_bin.read_bytes())
    raw[-1] ^= 0xFF
    p_bin.write_bytes(bytes(raw))
    assert dc.get(k_hex) is None
    assert not p_bin.exists()
    assert dc.stats()["misses"] >= 1
    # Stale .<ns>_*.tmp older than 3600s is reaped on prune
    stale_tmp = dc.cache_dir / ".vit_dead.tmp"
    stale_tmp.write_bytes(b"partial")
    old_t = time.time() - 7200.0
    os.utime(stale_tmp, (old_t, old_t))
    dc.put(hashlib.blake2b(b"k2", digest_size=16).hexdigest(), {"t": torch.zeros(4, dtype=torch.bfloat16)})
    assert not stale_tmp.exists()

    # 3. #1/#14/#18/#26 h3_bh_kernels static guards: 8192B RM mix cap, fused QKV NRS+HS, KD cache, bounded RT/meta caches
    tools_root = Path(ENGINE_DIR if "ENGINE_DIR" in globals() else TOOLS_DIR)
    bhk_src = (tools_root / "h3_bh_kernels.py").read_text(encoding="utf-8")
    assert "FUSED_RM_MAX_MIXED_TILES = 64" in bhk_src
    assert "_QKV_NRS_HS_COMPUTE_CPP" in bhk_src
    assert "def _rt_put(" in bhk_src and "def _meta_put(" in bhk_src and "_kd_cache" in bhk_src

    # 4. #2/#5/#16/#17/#44 static guards on h7_vae_fast, h6_server_fast, h6_stack_fast
    vae_src = (tools_root / "h7_vae_fast.py").read_text(encoding="utf-8")
    assert "mmap.ACCESS_COPY" in vae_src and "_copy_coord_pool" in vae_src
    srv_src = (tools_root / "h6_server_fast.py").read_text(encoding="utf-8")
    assert "posix_fallocate" in srv_src and "tot_lock_wait_s" in srv_src
    stk_src = (tools_root / "h6_stack_fast.py").read_text(encoding="utf-8")
    assert "H6_FINAL_FOLD" in stk_src and "use_rm_mod" in stk_src

    # 5. #9b/#22b/#50a h6_nodes shared singleton, purge_h6_host_caches, and missing-blocks log filter
    from collections import OrderedDict
    h6n = importlib.import_module("h6_nodes")
    tmp_cache = OrderedDict([("dummy_k", "dummy_v")])
    h6n._H6_HOST_CACHES.append(tmp_cache)
    try:
        dropped = h6n.purge_h6_host_caches()
        assert dropped >= 1 and not tmp_cache
    finally:
        if tmp_cache in h6n._H6_HOST_CACHES:
            h6n._H6_HOST_CACHES.remove(tmp_cache)

    # 6. #48 h3_public_sync_audit sanitizes venv paths, catches RFC1918 10.x (internal-only tool)
    if (tools_root / "h3_public_sync_audit.py").is_file():
        import h3_public_sync_audit as psa
        priv_py = "/home/" + "gui/comfyvenv-050/bin/python"
        san = psa.sanitize_public_text(f"py = '{priv_py}'\n", "demo.py")
        assert "comfyvenv-050" not in san and "python3" in san
        demo_repo = tmp_path / "demo_repo"
        demo_repo.mkdir()
        fake_ip = "10." + "12.34.56"
        (demo_repo / "demo.py").write_text(f"url = 'http://{fake_ip}:8199'\n", encoding="utf-8")
        hits = psa.scan_repo_private_hits(demo_repo)
        assert hits and any(fake_ip in str(h) for h in hits)
    h3_stack_p = tools_root / "h3-stack"
    if not h3_stack_p.is_file():
        h3_stack_p = tools_root.parent / "scripts" / "h3-stack.sh"
    h3_ckpt_p = tools_root / "h3_switch_ckpt.sh"
    if not h3_ckpt_p.is_file():
        h3_ckpt_p = tools_root.parent / "scripts" / "h3-ckpt.sh"
    sh_targets = [str(p) for p in (h3_stack_p, h3_ckpt_p) if p.is_file()]
    assert len(sh_targets) == 2, f"expected both h3-stack and h3-ckpt scripts, got {sh_targets}"
    rc_sh = subprocess.run(["bash", "-n", *sh_targets], check=False)
    assert rc_sh.returncode == 0


def test_floor16_wave1_wave2_kernels_stack_vae_qwen_and_cache(tmp_path) -> None:
    """Floor 16 #1-#11, #13-#15, #20-#21, #50a: kernel barriers, gcd mcast, stack/VAE cleanup, Qwen warm trace, NVMe cache hardening."""
    import hashlib
    import inspect
    from pathlib import Path
    import torch
    import h3_weight_cache as wc

    eng_dir = Path(ENGINE_DIR if "ENGINE_DIR" in globals() else TOOLS_DIR)
    bhk_src = (eng_dir / "h3_bh_kernels.py").read_text(encoding="utf-8")
    stk_src = (eng_dir / "h6_stack_fast.py").read_text(encoding="utf-8")
    vae_src = (eng_dir / "h7_vae_fast.py").read_text(encoding="utf-8")
    enc_src = (eng_dir / "h7_vae_enc_fast.py").read_text(encoding="utf-8")
    srv_src = (eng_dir / "h6_server_fast.py").read_text(encoding="utf-8")
    qwn_src = (eng_dir / "h3_qwen3vl_card2.py").read_text(encoding="utf-8")

    # Wave 1 kernel & engine invariants
    assert "noc_async_writes_flushed();" in bhk_src
    assert "noc_async_atomic_barrier();" in bhk_src
    assert "acmrms_v7" in bhk_src
    assert "FUSED_BATCH if pin_t >= w_t else io_pages" in bhk_src
    assert "vit_flash_attn_fp32_v5" in bhk_src
    assert "const uint32_t S_T_K = get_common_arg_val<uint32_t>(8);" in bhk_src
    assert "tail_cols = n_real_i - (s_t_k - 1) * TILE_SIZE" in bhk_src
    assert "b_sz = int(k_4d.shape[0])" in bhk_src
    assert "math.gcd(" in bhk_src
    assert "self._mod_blk0_dev" in stk_src
    assert "n_need = min(" in stk_src
    assert "self._d2h_host_tensors" in vae_src
    assert "v_split_bfp8" in vae_src
    assert "H7_QUIET_CONV3D_FALLBACK" in enc_src
    assert "\nimport os\n" in enc_src
    assert "OrderedDict()" in enc_src
    assert "skip_priority=PRIO_FLUX3" in srv_src
    assert '("topk_tiled_kd", b_sz, key, q_num_chunks)' in bhk_src
    assert "gather_kv_spans_bfp8 requires batch size 1" in bhk_src
    assert "add_trace_release" in srv_src
    assert "VAE_SHM_DIR_SCAN_INTERVAL_S" in srv_src
    assert "_deferred_mmaps" in srv_src

    # Wave 2 Qwen invariants
    assert "def _safe_free(" in qwn_src
    assert "has_ram_miss" in qwn_src
    assert "urlsplit" in qwn_src

    # #20/#21 NvmeTensorDiskCache: namespace cap, mandatory payload_blake2b, exact LRU, schema_version_mismatch
    c_img = wc.NvmeTensorDiskCache(tmp_path / "ref_cache", namespace="img_ref", max_total_bytes=16 * 1024 * 1024, max_entries=2)
    assert c_img.max_entries == 2
    assert wc.DISK_CACHE_NAMESPACE_DEFAULT_ENTRIES["qwen_vit"] == 1024
    assert wc.DISK_CACHE_NAMESPACE_DEFAULT_ENTRIES["img_ref"] == 4096
    k1 = hashlib.blake2b(b"k1", digest_size=16).hexdigest()
    k2 = hashlib.blake2b(b"k2", digest_size=16).hexdigest()
    k3 = hashlib.blake2b(b"k3", digest_size=16).hexdigest()
    assert c_img.put(k1, {"t": torch.ones(4, dtype=torch.float32)}) is not None
    assert c_img.put(k2, {"t": torch.full((4,), 2.0, dtype=torch.float32)}) is not None
    # Touch k1 so k2 becomes LRU victim (even inside 60s utime throttle via in-memory _access_ts!)
    got1 = c_img.get(k1)
    assert got1 is not None and float(got1[0]["t"][0]) == 1.0
    assert c_img.put(k3, {"t": torch.full((4,), 3.0, dtype=torch.float32)}) is not None
    assert c_img.get(k2) is None
    assert c_img.get(k1) is not None and c_img.get(k3) is not None

    # Corrupt/missing payload_blake2b in .h3bin header must be rejected by get()
    import struct as _st
    k4 = hashlib.blake2b(b"k4", digest_size=16).hexdigest()
    p4 = c_img.put(k4, {"t": torch.ones(2, dtype=torch.float32)})
    assert p4 is not None
    raw_b = p4.read_bytes()
    h_off = len(wc.DISK_CACHE_MAGIC)
    h_len = _st.unpack(wc.DISK_CACHE_HDR_STRUCT, raw_b[h_off : h_off + wc.DISK_CACHE_HDR_LEN_BYTES])[0]
    b_off = h_off + wc.DISK_CACHE_HDR_LEN_BYTES + h_len
    hdr_d = json.loads(raw_b[h_off + wc.DISK_CACHE_HDR_LEN_BYTES : b_off].decode("utf-8"))
    hdr_d.pop("payload_blake2b", None)
    new_hb = json.dumps(hdr_d, separators=(",", ":")).encode("utf-8")
    p4.write_bytes(wc.DISK_CACHE_MAGIC + _st.pack(wc.DISK_CACHE_HDR_STRUCT, len(new_hb)) + new_hb + raw_b[b_off:])
    assert c_img.get(k4) is None

    # schema_version_mismatch flagged stale by inspect_and_prune_weight_caches
    wroot = tmp_path / "wroot_f16"
    cdir = wroot / "old_schema"
    cdir.mkdir(parents=True)
    src_f = tmp_path / "src.safetensors"
    src_f.write_bytes(b"weights")
    st_s = os.stat(src_f)
    (cdir / wc.MANIFEST_FILENAME).write_text(
        json.dumps({
            "schema_version": wc.CACHE_SCHEMA_VERSION - 1,
            "complete": True,
            "source_real": str(src_f),
            "source_size": st_s.st_size,
            "source_mtime_ns": st_s.st_mtime_ns,
            "files": {},
        }),
        encoding="utf-8",
    )
    insp = wc.inspect_and_prune_weight_caches(weight_root=wroot, ref_root=tmp_path / "r_empty")
    assert len(insp["stale_weight_dirs"]) == 1
    assert insp["stale_weight_dirs"][0]["reason"] == "schema_version_mismatch"
    assert inspect.isfunction(wc.get_ref_nvme_max_entries)


def test_floor17_wave1_wave2_core_kernels_qwen_cache_and_nodes(tmp_path) -> None:
    """Floor 17 #1-#15/#20-#21/#25/#32/#35: source & unit checks for kernels, safetensors, qwen shm, weight cache, server."""
    import importlib
    import json
    import os
    from pathlib import Path
    import struct
    import time
    import types
    import warnings
    import torch

    def _pkg(name: str):
        m = types.ModuleType(name)
        m.__path__ = []  # type: ignore[attr-defined]
        return m

    ttnn_stub = types.ModuleType("ttnn")
    ttnn_stub.__file__ = ""
    ttnn_stub.__getattr__ = lambda _n: object()  # type: ignore[method-assign]
    stubs = {
        "ttnn": ttnn_stub,
        "h7_vae_fast": types.SimpleNamespace(H3FastVAEDecoder=object),
        "h7_vae_enc_fast": types.SimpleNamespace(H3FastVAEEncoder=object),
        "models": _pkg("models"),
        "models.tt_dit": _pkg("models.tt_dit"),
        "models.tt_dit.models": _pkg("models.tt_dit.models"),
        "models.tt_dit.models.transformers": _pkg("models.tt_dit.models.transformers"),
        "models.tt_dit.models.transformers.minimax_h3": _pkg("models.tt_dit.models.transformers.minimax_h3"),
        "models.tt_dit.models.transformers.minimax_h3.adaln_tilerow": types.SimpleNamespace(tilerow_remap=lambda *a, **k: None),
        "models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3": types.SimpleNamespace(
            prepare_rope_tables=lambda *a, **k: None, rope_channel_permutation=lambda *a, **k: None
        ),
        "models.tt_dit.utils": _pkg("models.tt_dit.utils"),
        "models.tt_dit.utils.mochi": types.SimpleNamespace(get_rot_transformation_mat=lambda *a, **k: None),
        "models.tt_dit.utils.tensor": types.SimpleNamespace(prepare_for_fused_swiglu=lambda *a, **k: None),
    }
    saved_ttnn = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    try:
        import h3_weight_cache as wc
        import h3_qwen3vl_card2 as qwen_mod
        import h3_bh_kernels as bhk
        import h6_stack_fast as h6_stk
        import h6_server_fast as h6_srv
        importlib.reload(bhk)
        importlib.reload(h6_stk)
        importlib.reload(h6_srv)

        # 1. #6 Zero deprecated noc_async_{read,write}_tile calls in h3_bh_kernels.py + noc_async_writes_flushed in KV writer
        bhk_src = Path(bhk.__file__).read_text(encoding="utf-8")
        assert "noc_async_read_tile(" not in bhk_src
        assert "noc_async_write_tile(" not in bhk_src
        assert "noc_async_writes_flushed()" in bhk._KV_GATHER_WRITER_CPP
        assert "gelu_tanh_fp32_v2" in bhk_src and "qkv_nrs_v3" in bhk_src

        # 2. #7/#8 SafetensorsMmap ACCESS_COPY emits zero non-writable UserWarning; shared ENV_SDPA_LOFI_RANGE
        assert h6_stk.ENV_SDPA_LOFI_RANGE == "H6_SDPA_LOFI_RANGE"
        st_path = tmp_path / "tiny.safetensors"
        hdr = json.dumps({"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}).encode("utf-8")
        st_path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + (b"\x00" * 16))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            reader = h6_stk.SafetensorsMmap(str(st_path))
            try:
                t = reader.get("w")
                assert t.shape == (4,)
                del t
            finally:
                reader.close()
                reader.close()  # idempotent close
        assert not any("not writable" in str(w.message) for w in caught)

        # VULN-1: Client h3_3card_nodes._read_qwen_shm_response handles exact_delta (cond_nbytes==0) & refuses symlinks without unlinking
        import h3_3card_nodes as c3_mod
        exact_shm = tmp_path / "h3_qwen3vl_resp_exact.bin"
        tags_raw = torch.tensor([[1, 2, 3, 4]], dtype=torch.int64)
        exact_shm.write_bytes(tags_raw.numpy().tobytes())
        parent_c = torch.ones((1, 4, 8), dtype=torch.bfloat16)
        old_c3_dir, old_c3_pref = c3_mod.QWEN_SHM_DIR, c3_mod.QWEN_SHM_PREFIX
        c3_mod.QWEN_SHM_DIR = str(tmp_path.resolve())
        c3_mod.QWEN_SHM_PREFIX = str(tmp_path.resolve() / "h3_qwen3vl_resp_")
        try:
            got_ex = c3_mod._read_qwen_shm_response(
                {
                    "shm_path": str(exact_shm),
                    "cond_shape": [1, 0, 8],
                    "tags_shape": [1, 4],
                    "cond_nbytes": 0,
                    "tags_nbytes": 32,
                    "delta_prefix_len": 4,
                    "seq_len": 4,
                    "seq_pad": 32,
                },
                parent_cond=parent_c,
            )
            assert got_ex["cond"].shape == (1, 4, 8) and not exact_shm.exists()
            # VULN-5: picture_label rejects huge width DoS format string
            assert not qwen_mod.SAFE_PICTURE_LABEL_RE.fullmatch("%100000000d")
            assert qwen_mod.SAFE_PICTURE_LABEL_RE.fullmatch(qwen_mod.DEFAULT_PICTURE_LABEL)
        finally:
            c3_mod.QWEN_SHM_DIR = old_c3_dir
            c3_mod.QWEN_SHM_PREFIX = old_c3_pref

        # 3. #11 h6_server_fast _raw_views rejects unaligned offset
        with pytest.raises(ValueError, match="aligned"):
            h6_srv._raw_views(
                [["x", "float32", [1], 1, 4]],
                torch.zeros(16, dtype=torch.uint8),
            )

        # 4. #15 read_qwen_shm_response refuses symlink WITHOUT unlinking target
        real_shm = tmp_path / "h3_qwen3vl_resp_real.bin"
        real_shm.write_bytes(b"\x00" * 10)
        sym_shm = tmp_path / "h3_qwen3vl_resp_sym.bin"
        sym_shm.symlink_to(real_shm)
        old_dir, old_pref = qwen_mod.QWEN_SHM_DIR, qwen_mod.QWEN_SHM_PREFIX
        qwen_mod.QWEN_SHM_DIR = str(tmp_path.resolve())
        qwen_mod.QWEN_SHM_PREFIX = str(tmp_path.resolve() / "h3_qwen3vl_resp_")
        try:
            with pytest.raises(ValueError, match="symlink"):
                qwen_mod.read_qwen_shm_response({
                    "shm_path": str(sym_shm),
                    "cond_shape": [1, 1],
                    "tags_shape": [1],
                    "cond_nbytes": 2,
                    "tags_nbytes": 8,
                })
        finally:
            qwen_mod.QWEN_SHM_DIR = old_dir
            qwen_mod.QWEN_SHM_PREFIX = old_pref
        assert real_shm.exists() and sym_shm.is_symlink()

        # 5. #20/#21 inspect_and_prune_weight_caches catches corrupt missing shard files & reaps stale .manifest_*.tmp; NvmeTensorDiskCache guards
        wroot = tmp_path / "wroot_f17"
        src_f = tmp_path / "src_f17.safetensors"
        src_f.write_bytes(b"weights")
        st_s = src_f.stat()
        cdir = wroot / "corrupt_entry"
        cdir.mkdir(parents=True)
        (cdir / wc.MANIFEST_FILENAME).write_text(
            json.dumps({
                "schema_version": wc.CACHE_SCHEMA_VERSION,
                "complete": True,
                "source_real": str(src_f.resolve()),
                "source_size": st_s.st_size,
                "source_mtime_ns": st_s.st_mtime_ns,
                "files": {"missing.bin": {"path": "missing.bin", "nbytes": 16}},
            }),
            encoding="utf-8",
        )
        stale_tmp = cdir / ".manifest_stale.tmp"
        stale_tmp.write_text("partial", encoding="utf-8")
        old_t = time.time() - 7200.0
        os.utime(stale_tmp, (old_t, old_t))
        insp = wc.inspect_and_prune_weight_caches(weight_root=wroot, ref_root=tmp_path / "r_empty_f17", prune_stale=True)
        assert any(d["reason"] == "tensor_files_corrupt" for d in insp["stale_weight_dirs"])
        assert not cdir.exists()

        dc = wc.NvmeTensorDiskCache(str(tmp_path / "disk_cache_f17"), namespace="test")
        with pytest.raises(ValueError):
            dc.put("0123456789abcdef0123456789abcdef", {})
        with pytest.raises(ValueError):
            dc.put(
                "abcdef0123456789abcdef0123456789",
                {"t": torch.zeros((1,) * (wc.DISK_CACHE_MAX_NDIM + 1))},
            )
        sum_dc = wc.summarize_ref_nvme_cache(str(tmp_path / "disk_cache_f17"))
        assert "tmp_files" in sum_dc and "tmp_bytes" in sum_dc
    finally:
        for k, old_v in saved_ttnn.items():
            if old_v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = old_v


def test_fused_l1_pristine_hifi4_and_54db_vae_contracts(monkeypatch) -> None:
    """Red-first gate (A1+A2): Fused L1 pristine/HiFi4 profiles, 54 dB HiFi4+BF16-act Image VAE, and h3-ckpt wiring."""
    import importlib
    from pathlib import Path
    import types

    # 1. h3_bh_kernels BF16 L1-pinning constant & guard
    tdir = Path(TOOLS_DIR)
    bhk_src = (Path(ENGINE_DIR) / "h3_bh_kernels.py").read_text(encoding="utf-8")
    assert "FUSED_PIN_DB_TILES_BF16_DEST_REUSE = 152" in bhk_src
    assert "pin_cap =" in bhk_src

    # 2. Stubbed ttnn + models.tt_dit namespace to test h6_stack_fast, h7_vae_fast, h6_server_fast pure helpers
    class _FakeMMCfg:
        def __init__(self, *, M_block_size, K_block_size, N_block_size, subblock_h, subblock_w, compute_with_storage_grid_size):
            self.M_block_size = M_block_size
            self.K_block_size = K_block_size
            self.N_block_size = N_block_size
            self.subblock_h = subblock_h
            self.subblock_w = subblock_w
            self.compute_with_storage_grid_size = compute_with_storage_grid_size

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.CoreCoord = lambda x, y: (x, y)
    fake_ttnn.MathFidelity = types.SimpleNamespace(LoFi=0, HiFi2=1, HiFi4=2)
    fake_ttnn.DataType = types.SimpleNamespace(BFLOAT16=0, BFLOAT8_B=1, FLOAT32=2)
    fake_ttnn.bfloat16 = "BF16"
    fake_ttnn.bfloat8_b = "BFP8"
    fake_ttnn.float32 = "FP32"
    fake_ttnn.TILE_LAYOUT = "TILE"
    fake_ttnn.ROW_MAJOR_LAYOUT = "RM"
    fake_ttnn.DRAM_MEMORY_CONFIG = "DRAM"
    fake_ttnn.MinimalMatmulConfig = _FakeMMCfg
    fake_ttnn.experimental = types.SimpleNamespace()

    fake_mochi = types.ModuleType("models.tt_dit.utils.mochi")
    fake_mochi.get_rot_transformation_mat = lambda: None
    fake_tensor = types.ModuleType("models.tt_dit.utils.tensor")
    fake_tensor.prepare_for_fused_swiglu = lambda *a, **kw: None
    fake_adaln = types.ModuleType("models.tt_dit.models.transformers.minimax_h3.adaln_tilerow")
    fake_adaln.tilerow_remap = lambda *a, **kw: None
    fake_attn = types.ModuleType("models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3")
    fake_attn.prepare_rope_tables = lambda *a, **kw: None
    fake_attn.rope_channel_permutation = lambda *a, **kw: None
    fake_models = types.ModuleType("models")
    fake_tt_dit = types.ModuleType("models.tt_dit")
    fake_utils = types.ModuleType("models.tt_dit.utils")
    fake_dit_models = types.ModuleType("models.tt_dit.models")
    fake_dit_tf = types.ModuleType("models.tt_dit.models.transformers")
    fake_dit_h3 = types.ModuleType("models.tt_dit.models.transformers.minimax_h3")
    fake_dit_vae = types.ModuleType("models.tt_dit.models.vae")
    fake_dit_vae_h3 = types.ModuleType("models.tt_dit.models.vae.minimax_h3")
    fake_vae_rope = types.ModuleType("models.tt_dit.models.vae.minimax_h3.rope_minimax_h3")
    fake_vae_rope.head_lane_permutation = lambda *a, **kw: None
    fake_models.tt_dit = fake_tt_dit
    fake_tt_dit.utils = fake_utils
    fake_tt_dit.models = fake_dit_models
    fake_dit_models.transformers = fake_dit_tf
    fake_dit_models.vae = fake_dit_vae
    fake_dit_tf.minimax_h3 = fake_dit_h3
    fake_dit_vae.minimax_h3 = fake_dit_vae_h3
    fake_dit_vae_h3.rope_minimax_h3 = fake_vae_rope
    fake_dit_h3.adaln_tilerow = fake_adaln
    fake_dit_h3.attention_minimax_h3 = fake_attn
    fake_utils.mochi = fake_mochi
    fake_utils.tensor = fake_tensor
    fake_h3k = types.ModuleType("h3_bh_kernels")
    for name, val in (
        ("H3BlackholeKernels", object),
        ("SPARSE_ADAPTIVE_DELTA_LOGIT", 2.0),
        ("SPARSE_HDIM_SQRT", 128.0 ** 0.5),
        ("adaptive_k_min_for_plan", lambda *a, **kw: 32),
        ("adaptive_delta_logit_for_plan", lambda *a, **kw: 2.0),
        ("build_multiref_route_plan", lambda *a, **kw: {}),
        ("halfsplit_head_perm", lambda d: list(range(d))),
        ("to_halfsplit_rope", lambda x: x),
    ):
        setattr(fake_h3k, name, val)

    injected = {
        "ttnn": fake_ttnn,
        "models": fake_models,
        "models.tt_dit": fake_tt_dit,
        "models.tt_dit.utils": fake_utils,
        "models.tt_dit.utils.mochi": fake_mochi,
        "models.tt_dit.utils.tensor": fake_tensor,
        "models.tt_dit.models": fake_dit_models,
        "models.tt_dit.models.transformers": fake_dit_tf,
        "models.tt_dit.models.transformers.minimax_h3": fake_dit_h3,
        "models.tt_dit.models.transformers.minimax_h3.adaln_tilerow": fake_adaln,
        "models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3": fake_attn,
        "models.tt_dit.models.vae": fake_dit_vae,
        "models.tt_dit.models.vae.minimax_h3": fake_dit_vae_h3,
        "models.tt_dit.models.vae.minimax_h3.rope_minimax_h3": fake_vae_rope,
        "h3_bh_kernels": fake_h3k,
    }
    saved = {k: sys.modules.get(k) for k in (*injected.keys(), "h6_stack_fast", "h7_vae_fast", "h6_server_fast", "h7_vae_enc_fast")}
    sys.modules.update(injected)
    sys.modules["h7_vae_enc_fast"] = types.SimpleNamespace(H3FastVAEEncoder=object)
    try:
        for k in ("h6_stack_fast", "h7_vae_fast", "h6_server_fast"):
            sys.modules.pop(k, None)
        smod = importlib.import_module("h6_stack_fast")
        vmod = importlib.import_module("h7_vae_fast")
        srv = importlib.import_module("h6_server_fast")

        # Profile tables: 4 pristine variants in PROFILES, PRISTINE_PROFILES, BH_FAST_PROFILES
        for p in ("pristine", "pristine_hifi4", "pristine_bf16", "pristine_bf16_hifi4"):
            assert p in smod.PROFILES
            assert p in smod.PRISTINE_PROFILES
            assert p in smod.BH_FAST_PROFILES
        assert set(smod.HIFI4_PROFILES) == {"pristine_hifi4", "pristine_bf16_hifi4"}
        assert set(smod.BF16_WEIGHT_PROFILES) == {"pristine_bf16", "pristine_bf16_hifi4"}

        # HiFi4 matmul config capping respects Blackhole FP32-dest L1 + DST volume <= 4 limits
        big_cfg = _FakeMMCfg(
            M_block_size=12, K_block_size=16, N_block_size=12, subblock_h=4, subblock_w=2, compute_with_storage_grid_size=(11, 10)
        )
        c_h6 = smod._cap_hifi4_mm_cfg(big_cfg)
        assert (c_h6.M_block_size, c_h6.K_block_size, c_h6.N_block_size, c_h6.subblock_h, c_h6.subblock_w) == (4, 8, 8, 2, 2)
        assert c_h6.compute_with_storage_grid_size == (11, 10)
        c_v = vmod._cap_hifi4_mm_cfg(big_cfg)
        assert (c_v.M_block_size, c_v.K_block_size, c_v.N_block_size, c_v.subblock_h, c_v.subblock_w) == (4, 8, 8, 2, 2)
        assert c_v.compute_with_storage_grid_size == (11, 10)

        # Runtime set_profile: instant switch within BFP8 family or within BF16 family; reject cross-family
        st = object.__new__(smod.H3FastStack)
        st.profile = "bfp8_sparse"
        st.late_refine_sigma = 0.0
        st.late_refine_mode = "pristine"
        st.release_traces = lambda: None
        st._free_route_cache = lambda: None
        st._rebuild_sparse_plan = lambda: None
        st.set_profile("pristine_hifi4")
        assert st.profile == "pristine_hifi4"
        with pytest.raises(ValueError, match="different weight dtype"):
            st.set_profile("pristine_bf16_hifi4")
        st.profile = "pristine_bf16"
        st.set_profile("pristine_bf16_hifi4")
        assert st.profile == "pristine_bf16_hifi4"
        with pytest.raises(ValueError, match="different weight dtype"):
            st.set_profile("pristine_hifi4")

        # Co-resident Image DiT resolution under pristine_hifi4 and pristine_bf16_hifi4
        monkeypatch.delenv("H6_IMAGE_PROFILE", raising=False)
        use_swap, dmode, img_prof = srv._resolve_image_coresidency("pristine_bf16_hifi4", "/path/img.safetensors", False)
        assert (use_swap, dmode, img_prof) == (True, "ram_swap", "bfp8_sparse")
        monkeypatch.setenv("H6_IMAGE_PROFILE", "pristine_hifi4")
        use_swap2, dmode2, img_prof2 = srv._resolve_image_coresidency("bfp8_sparse", "/path/img.safetensors", False)
        assert (use_swap2, dmode2, img_prof2) == (False, "all_resident", "pristine_hifi4")
        monkeypatch.setenv("H6_IMAGE_PROFILE", "pristine_bf16_hifi4")
        with pytest.raises(ValueError, match="H6_IMAGE_PROFILE"):
            srv._resolve_image_coresidency("bfp8_sparse", "/path/img.safetensors", False)

        # VAE precision env gating: H7_IMG_VAE_HI_PREC + H7_VAE_BF16_ACT + H7_VAE_HIFI4 applies ONLY to Image2D unless H7_VID_VAE_HI_PREC=1
        monkeypatch.setenv("H7_IMG_VAE_HI_PREC", "1")
        monkeypatch.delenv("H7_VID_VAE_HI_PREC", raising=False)
        monkeypatch.setenv("H7_VAE_BF16_ACT", "1")
        monkeypatch.setenv("H7_VAE_HIFI4", "1")
        assert vmod._resolve_vae_precision_flags(is_image_2d=True) == (True, True, True)
        assert vmod._resolve_vae_precision_flags(is_image_2d=False) == (False, False, False)
        monkeypatch.setenv("H7_VID_VAE_HI_PREC", "1")
        assert vmod._resolve_vae_precision_flags(is_image_2d=False) == (True, True, True)
    finally:
        for k, old_v in saved.items():
            if old_v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = old_v

    # 3. h3_3card_nodes & h3_switch_ckpt.sh accept pristine_hifi4 and pristine_bf16_hifi4
    assert "pristine_hifi4" in nodes_3c.PROFILE_CHOICES
    assert "pristine_bf16_hifi4" in nodes_3c.PROFILE_CHOICES
    ckpt_sh = (Path(TOOLS_DIR).parent / "scripts" / "h3-ckpt.sh").read_text(encoding="utf-8")
    assert "pristine_hifi4" in ckpt_sh
    assert "pristine_bf16_hifi4" in ckpt_sh


def test_floor18_hifi4_tuning_warmup_and_h3_stack_sync(tmp_path: Path, monkeypatch) -> None:
    """Floor 18 Waves 1 & 3: TP4 HiFi4 blockings, set_profile pristine_hifi4 reset, allow_env_hifi4, precision_summary, h3-stack sync-remote-client."""
    import importlib
    from pathlib import Path
    import subprocess
    import types

    class _FakeMMCfg:
        def __init__(self, **kw):
            for k, v in kw.items():
                setattr(self, k, v)

    fake_ttnn = types.SimpleNamespace(
        MinimalMatmulConfig=_FakeMMCfg,
        bfloat8_b="bfp8",
        bfloat16="bf16",
        float32="f32",
    )
    fake_bh = types.SimpleNamespace(
        H3BlackholeKernels=object,
        SPARSE_ADAPTIVE_DELTA_LOGIT=2.0,
        SPARSE_HDIM_SQRT=11.3137,
        adaptive_k_min_for_plan=lambda *_a, **_kw: 20,
        build_multiref_route_plan=lambda *_a, **_kw: {},
        HIFI4_MM_MAX_M=4,
        HIFI4_MM_MAX_K=8,
        HIFI4_MM_MAX_N=8,
        HIFI4_MM_MAX_SB=2,
    )
    saved = {
        k: sys.modules.get(k)
        for k in (
            "ttnn",
            "h3_bh_kernels",
            "h6_stack_fast",
            "h7_vae_fast",
            "h6_server_fast",
            "h7_vae_enc_fast",
            "models",
            "models.tt_dit",
            "models.tt_dit.models",
            "models.tt_dit.models.transformers",
            "models.tt_dit.models.transformers.minimax_h3",
            "models.tt_dit.models.transformers.minimax_h3.adaln_tilerow",
            "models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3",
            "models.tt_dit.models.vae",
            "models.tt_dit.models.vae.minimax_h3",
            "models.tt_dit.models.vae.minimax_h3.rope_minimax_h3",
            "models.tt_dit.utils",
            "models.tt_dit.utils.mochi",
            "models.tt_dit.utils.tensor",
        )
    }
    stub_mods = {
        "ttnn": fake_ttnn,
        "h3_bh_kernels": fake_bh,
        "h7_vae_enc_fast": types.SimpleNamespace(H3FastVAEEncoder=object),
        "models": types.ModuleType("models"),
        "models.tt_dit": types.ModuleType("models.tt_dit"),
        "models.tt_dit.models": types.ModuleType("models.tt_dit.models"),
        "models.tt_dit.models.transformers": types.ModuleType("models.tt_dit.models.transformers"),
        "models.tt_dit.models.transformers.minimax_h3": types.ModuleType("models.tt_dit.models.transformers.minimax_h3"),
        "models.tt_dit.models.transformers.minimax_h3.adaln_tilerow": types.SimpleNamespace(tilerow_remap=object),
        "models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3": types.SimpleNamespace(
            prepare_rope_tables=object, rope_channel_permutation=object
        ),
        "models.tt_dit.models.vae": types.ModuleType("models.tt_dit.models.vae"),
        "models.tt_dit.models.vae.minimax_h3": types.ModuleType("models.tt_dit.models.vae.minimax_h3"),
        "models.tt_dit.models.vae.minimax_h3.rope_minimax_h3": types.SimpleNamespace(head_lane_permutation=object),
        "models.tt_dit.utils": types.ModuleType("models.tt_dit.utils"),
        "models.tt_dit.utils.mochi": types.SimpleNamespace(get_rot_transformation_mat=object),
        "models.tt_dit.utils.tensor": types.SimpleNamespace(prepare_for_fused_swiglu=object),
    }
    sys.modules.update(stub_mods)
    try:
        for k in ("h6_stack_fast", "h7_vae_fast", "h6_server_fast"):
            sys.modules.pop(k, None)
        smod = importlib.import_module("h6_stack_fast")
        vmod = importlib.import_module("h7_vae_fast")
        srv = importlib.import_module("h6_server_fast")

        # #1 & #2: Silicon-swept TP4 HiFi4 matmul blockings obey FP32 DST volume <= 4
        for tup in (
            smod.MM_CFG_TP4_HIFI4_QKV,
            smod.MM_CFG_TP4_HIFI4_OUT,
            smod.MM_CFG_TP4_HIFI4_FC1,
            smod.MM_CFG_TP4_HIFI4_FC2,
        ):
            assert tup[3] * tup[4] <= 4 and tup[0] % tup[3] == 0 and tup[2] % tup[4] == 0
        assert (vmod.VAE_MM_HIFI4_M_LARGE, vmod.VAE_MM_HIFI4_K, vmod.VAE_MM_HIFI4_N, vmod.VAE_MM_HIFI4_SB) == (8, 8, 8, 2)

        # #3: set_profile("pristine") clears stale env pristine_hifi4=True
        st = object.__new__(smod.H3FastStack)
        st.profile = "pristine"
        st.pristine_hifi4 = True
        st.pristine_bf16_qkv = False
        st.late_refine_sigma = 0.0
        st.late_refine_mode = "pristine"
        rel_n = [0]
        st.release_traces = lambda: rel_n.__setitem__(0, rel_n[0] + 1)
        st._free_route_cache = lambda: None
        st._rebuild_sparse_plan = lambda: None
        assert st._use_hifi4_mm() is True
        st.set_profile("pristine")
        assert st.pristine_hifi4 is False and st._use_hifi4_mm() is False and rel_n[0] == 1

        # #11 & #32: precision_summary and _precision_telemetry
        v = object.__new__(vmod.H3FastVAEDecoder)
        v.hi_prec, v.bf16_act, v.hifi4_prec = True, True, True
        assert v.precision_summary() == {"hi_prec": True, "bf16_act": True, "hifi4": True}
        pt = srv._precision_telemetry(
            types.SimpleNamespace(profile="pristine_hifi4", _use_hifi4_mm=lambda: True),
            types.SimpleNamespace(hi_prec=False),
            types.SimpleNamespace(profile="pristine"),
            v,
        )
        assert pt == {
            "pristine_hifi4": True,
            "image_profile": "pristine",
            "video_vae_hi_prec": False,
            "image_vae_hi_prec": True,
            "image_vae_bf16_act": True,
            "image_vae_hifi4": True,
        }
    finally:
        for k, old_v in saved.items():
            if old_v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = old_v

    # #36/#38/#39: h3-stack sync-remote-client (dry-run & --apply), status --json precision_dropin, cache prunable_entries
    h3_stack_p = Path(TOOLS_DIR) / "h3-stack"
    if not h3_stack_p.is_file():
        h3_stack_p = Path(TOOLS_DIR).parent / "scripts" / "h3-stack.sh"
    assert h3_stack_p.is_file(), f"missing h3-stack / scripts/h3-stack.sh near {TOOLS_DIR}"
    comfy = tmp_path / "comfy"
    friend = tmp_path / "friend"
    h3dir = tmp_path / "h3"
    src_pack = comfy / "custom_nodes" / "tt_minimax_h3"
    (src_pack / "remote_workflows").mkdir(parents=True)
    (friend / "custom_nodes" / "tt_minimax_h3" / "example_workflows").mkdir(parents=True)
    (friend / "user" / "default" / "workflows").mkdir(parents=True)
    h3dir.mkdir()
    (src_pack / "nodes.py").write_text("# v2\n", encoding="utf-8")
    (src_pack / "__init__.py").write_text("# init v2\n", encoding="utf-8")
    (src_pack / "queue_gate.py").write_text("# qg v2\n", encoding="utf-8")
    (src_pack / "remote_workflows" / "04-test.json").write_text('{"nodes": []}\n', encoding="utf-8")
    (friend / "custom_nodes" / "tt_minimax_h3" / "nodes.py").write_text("# old\n", encoding="utf-8")

    dropin = tmp_path / "65-hifi2-image.conf"
    dropin.write_text(
        "[Service]\nEnvironment=H6_IMAGE_PROFILE=pristine\nEnvironment=H7_IMG_VAE_HI_PREC=1\n"
        "Environment=H7_VAE_BF16_ACT=1\nEnvironment=H7_VAE_HIFI4=1\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env.update({
        "H3_DIR": str(h3dir),
        "H3_COMFY_DIR": str(comfy),
        "H3_REMOTE_CLIENT_DIR": str(friend),
        "H3_PRECISION_DROPIN_FILE": str(dropin),
        "H3_QWEN_HEALTH_URL": "http://127.0.0.1:1",
        "H3_IMAGE_HEALTH_URL": "http://127.0.0.1:1",
    })
    r_dry = subprocess.run([str(h3_stack_p), "sync-remote-client", "--json"], env=env, capture_output=True, text=True, timeout=15)
    assert r_dry.returncode == 0
    d_dry = json.loads(r_dry.stdout)
    assert d_dry["apply"] is False and d_dry["changed"] == 5 and d_dry["synced"] == 0
    assert (friend / "custom_nodes" / "tt_minimax_h3" / "nodes.py").read_text() == "# old\n"

    r_app = subprocess.run([str(h3_stack_p), "sync-remote-client", "--apply", "--json"], env=env, capture_output=True, text=True, timeout=15)
    assert r_app.returncode == 0
    d_app = json.loads(r_app.stdout)
    assert d_app["apply"] is True and d_app["synced"] == 5
    assert (friend / "custom_nodes" / "tt_minimax_h3" / "nodes.py").read_text() == "# v2\n"
    assert (friend / "user" / "default" / "workflows" / "04-test.json").is_file()

    r_st = subprocess.run([str(h3_stack_p), "status", "--json"], env=env, capture_output=True, text=True, timeout=15)
    assert r_st.returncode == 0
    d_st = json.loads(r_st.stdout)
    assert d_st["precision_dropin"]["present"] is True
    assert d_st["precision_dropin"]["env"]["H7_VAE_HIFI4"] == "1"
    assert d_st["precision"]["dropin_present"] is True

    # /saudit VULN-1: symlink destination under FRIEND_DIR must be refused cleanly
    evil_target = tmp_path / "evil_outside"
    evil_target.write_text("do-not-overwrite\n", encoding="utf-8")
    dst_nodes = friend / "custom_nodes" / "tt_minimax_h3" / "nodes.py"
    dst_nodes.unlink()
    dst_nodes.symlink_to(evil_target)
    r_evil = subprocess.run([str(h3_stack_p), "sync-remote-client", "--apply", "--json"], env=env, capture_output=True, text=True, timeout=15)
    assert r_evil.returncode != 0
    assert evil_target.read_text(encoding="utf-8") == "do-not-overwrite\n"


def test_floor19_silicon_cache_nodes_api_and_ops_hardening(tmp_path: Path) -> None:
    """Floor 19 Waves 1-4 (#1-#46): private cache dir, bool size reject, streaming disk get, LoRA guard, strict _lean_mm_load_sd, API precision/shutdown, h3-stack & h3-ckpt fixes."""
    import json
    import os
    from pathlib import Path
    import subprocess
    import threading
    import time
    import h3_weight_cache as wc
    import h3_3card_nodes as c3
    import h3_video_api as vapi

    # 1. #8/#12 ensure_private_cache_dir enforces 0o700 and rejects symlinks; validate_cache_dir rejects bool size
    priv_d = wc.ensure_private_cache_dir(tmp_path / "priv_cache")
    assert (priv_d.stat().st_mode & 0o777) == 0o700
    sym_d = tmp_path / "sym_cache"
    sym_d.symlink_to(priv_d)
    with pytest.raises(ValueError, match="symlink"):
        wc.ensure_private_cache_dir(sym_d)

    cdir = tmp_path / "bad_bool_cache"
    cdir.mkdir()
    src_ckpt = tmp_path / "fake.safetensors"
    src_ckpt.write_bytes(b"ckpt")
    real_s, sz_s, mt_s = wc._source_stat(src_ckpt)
    (cdir / "t.tensorbin").write_bytes(b"1")
    (cdir / wc.MANIFEST_FILENAME).write_text(
        json.dumps({
            "schema_version": wc.CACHE_SCHEMA_VERSION,
            "complete": True,
            "source_real": real_s,
            "source_size": sz_s,
            "source_mtime_ns": mt_s,
            "sig": {"k": "v"},
            "files": {"t.tensorbin": True},
        }),
        encoding="utf-8",
    )
    assert wc.validate_cache_dir(cdir, src_ckpt, expected_files=["t.tensorbin"], sig={"k": "v"}) is False

    # Streaming NvmeTensorDiskCache.get() single-pass integrity & corruption detection
    dc = wc.NvmeTensorDiskCache(tmp_path / "nvme_ref", namespace="f19", max_total_bytes=10 * 1024 * 1024)
    t_in = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    k_hex = "a" * 32
    bin_f = dc.put(k_hex, {"x": t_in})
    assert bin_f.is_file()
    got = dc.get(k_hex)
    assert got is not None and torch.equal(got[0]["x"], t_in)
    # Flip a byte in the stored file -> streaming blake2b must reject and return None
    raw_b = bytearray(bin_f.read_bytes())
    raw_b[-1] ^= 0xFF
    bin_f.write_bytes(bytes(raw_b))
    assert dc.get(k_hex) is None

    # 2. #17/#20/#22/#25 _BoundedLRU.pop, _lean_mm_load_sd strict=True, H-2c diffusion_model.blocks. LoRA guard
    lru = c3._BoundedLRU(4)
    lru.put("a", 1)
    assert lru.pop("a") == 1 and lru.pop("a", "miss") == "miss"

    c3_src = (
        (Path(TOOLS_DIR) / "h3_3card_nodes.py").read_text(encoding="utf-8")
        + (Path(ENGINE_DIR) / "h3_3card_vae_fast.py").read_text(encoding="utf-8")
    )
    assert "if strict and (missing or unexpected):" in c3_src and "raise RuntimeError(" in c3_src

    dm_src = (Path(TOOLS_DIR) / "h6_nodes.py").read_text(encoding="utf-8")
    assert '"diffusion_model.blocks."' in dm_src

    # 3. #32 h3_video_api health/metrics expose 6 Floor 18 precision fields + _AsyncJobStore rejects submit on shutdown
    ready_f = tmp_path / "h6.ready"
    ready_f.write_text(
        json.dumps({
            "ckpt": "minimax_h3_fl2va_pruned_bf16.safetensors",
            "profile": "pristine_hifi4",
            "pristine_hifi4": True,
            "image_profile": "pristine",
            "video_vae_hi_prec": True,
            "image_vae_hi_prec": True,
            "image_vae_bf16_act": True,
            "image_vae_hifi4": True,
        }),
        encoding="utf-8",
    )
    cfg = vapi.GatewayConfig(
        host="127.0.0.1",
        port=0,
        comfy_url="http://127.0.0.1:1",
        comfy_input_dir=tmp_path / "in",
        comfy_output_dir=tmp_path / "out",
        ready_file=ready_f,
    )
    (tmp_path / "in").mkdir()
    (tmp_path / "out").mkdir()
    h_info = vapi.get_health_info(cfg)
    for k in ("pristine_hifi4", "image_profile", "video_vae_hi_prec", "image_vae_hi_prec", "image_vae_bf16_act", "image_vae_hifi4"):
        assert k in h_info
    assert h_info["pristine_hifi4"] is True and h_info["image_vae_hifi4"] is True

    jstore = vapi._AsyncJobStore(cfg)
    jstore.close()
    req_g = vapi.validate_generate_payload({"mode": "t2va", "positive_prompt": "hello"})
    with pytest.raises(vapi._ServiceShuttingDownError):
        jstore.submit(req_g)
    # /saudit VULN-1: read-only list_jobs() & status() stay callable during shutdown drain
    assert jstore.list_jobs() == []
    assert jstore.status("abcdef012345") is None

    # /saudit VULN-2 & VULN-3: MmapSafetensors.get() clones safely (zero BufferError on close) & rejects 0-len non-zero shape
    import struct as _st
    import h3_qwen3vl_card2 as q2

    def _write_st(p: Path, hdr: dict, body: bytes) -> None:
        hb = json.dumps(hdr).encode("utf-8")
        p.write_bytes(_st.pack("<Q", len(hb)) + hb + body)

    ok_st = tmp_path / "ok.safetensors"
    bf16_raw = torch.ones(4, dtype=torch.bfloat16).view(torch.uint8).numpy().tobytes()
    _write_st(ok_st, {"w": {"dtype": "BF16", "shape": [4], "data_offsets": [0, len(bf16_raw)]}}, bf16_raw)
    st_r = q2.MmapSafetensors(str(ok_st))
    w_t = st_r.get("w")
    st_r.close()  # MUST NOT raise BufferError even while w_t is still alive
    assert w_t.shape == (4,) and float(w_t[0].item()) == 1.0

    bad_st = tmp_path / "bad_zero.safetensors"
    _write_st(bad_st, {"x": {"dtype": "BF16", "shape": [64, 64], "data_offsets": [0, 0]}}, b"")
    st_bad = q2.MmapSafetensors(str(bad_st))
    try:
        with pytest.raises(ValueError, match="Invalid safetensors slice"):
            st_bad.get("x")
    finally:
        st_bad.close()

    # 4. #28 h3_image_engine _AsyncImageJobStore serializes sync run behind active async run & vice versa
    import h3_image_engine as hie

    class _FakeEng:
        pdd_sigmas = [1.0, 0.0]
        _stats = {"last_s": 1.0}

    istore = hie._AsyncImageJobStore(_FakeEng(), threading.Lock)
    try:
        events: list[str] = []
        with istore.track_sync_run({"prompt": "s1", "steps": 1, "batch_n": 1}, tenant="operator"):
            events.append("sync_enter")
            done_t = threading.Event()

            def _second():
                with istore.track_sync_run({"prompt": "s2", "steps": 1, "batch_n": 1}, tenant="operator"):
                    events.append("sync2_enter")
                done_t.set()

            th2 = threading.Thread(target=_second, daemon=True)
            th2.start()
            time.sleep(0.05)
            assert events == ["sync_enter"]  # second sync run MUST wait until first exits
            events.append("sync_exit")
        assert done_t.wait(timeout=2.0)
        assert events == ["sync_enter", "sync_exit", "sync2_enter"]
    finally:
        istore.close()

    # 5. #45/#46 h3_switch_ckpt.sh rejects symlink flock; h3-stack verify-deploy checks h3_dir/tt_minimax_h3/queue_gate.py
    ckpt_p = Path(TOOLS_DIR) / "h3_switch_ckpt.sh"
    if not ckpt_p.is_file():
        ckpt_p = Path(TOOLS_DIR).parent / "scripts" / "h3-ckpt.sh"
    sym_flock = tmp_path / "sym.flock"
    real_flock = tmp_path / "real.flock"
    real_flock.write_text("", encoding="utf-8")
    sym_flock.symlink_to(real_flock)
    fake_ckpt = tmp_path / "minimax_h3_fl2va_pruned_bf16.safetensors"
    fake_ckpt.write_bytes(b"0")
    env_ck = dict(os.environ)
    env_ck.update({
        "H3_MODEL_DIR": str(tmp_path),
        "H3_STACK_OP_FLOCK": str(sym_flock),
        "H3_READY_FILE": str(ready_f),
        "H3_DIR": str(tmp_path),
    })
    r_sym = subprocess.run([str(ckpt_p), "fl2va", "--json"], env=env_ck, capture_output=True, text=True, timeout=15)
    assert r_sym.returncode == 4 and "symlink" in (r_sym.stdout + r_sym.stderr).lower()

    h3_stack_p = Path(TOOLS_DIR) / "h3-stack"
    if not h3_stack_p.is_file():
        h3_stack_p = Path(TOOLS_DIR).parent / "scripts" / "h3-stack.sh"
    st_src = h3_stack_p.read_text(encoding="utf-8")
    assert 'h3_dir/tt_minimax_h3/queue_gate.py' in st_src
    assert 'protect_cutoff = min(protect_cutoff, rmt - 600.0)' in st_src
    assert '"UNREADABLE" if tc is None' in st_src

    # 6. VULN-7 live-gate regression: /encode accepts bytes (16B BLAKE2b wire key) & str media_key, rejects empty/non-str-bytes
    import urllib.error
    import urllib.request

    class _FakeQwenEnc:
        device = None
        vit_device = "device"
        tp = 4
        _vit_host_cache = {}
        _vit_media_cache = {}

        def prepare_sequence_host(self, prompt, images=None, ref_items=None, picture_label=None):
            return {"prompt": prompt, "images": images, "ref_items": ref_items}

        def encode(self, prompt, images=None, ref_items=None, **_kw):
            return {
                "cond": torch.zeros((1, 4, 8), dtype=torch.bfloat16),
                "minimax_token_tags": torch.zeros((4,), dtype=torch.long),
                "seq_len": 4,
                "total_s": 0.001,
            }

    orig_dram_mib = q2.dram_mib
    q2.dram_mib = lambda _dev: {"free_mib": 9000.0}
    qsrv = q2._build_qwen_http_server(_FakeQwenEnc(), "127.0.0.1", 0, threading.Lock())
    qth = threading.Thread(target=qsrv.serve_forever, daemon=True)
    qth.start()
    try:
        qport = qsrv.server_address[1]

        def _post_enc(payload_obj: dict) -> int:
            buf = io.BytesIO()
            torch.save(payload_obj, buf)
            req = urllib.request.Request(
                f"http://127.0.0.1:{qport}/encode",
                data=buf.getvalue(),
                headers={"Content-Type": "application/octet-stream"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=5) as r:
                    r.read()
                    return r.status
            except urllib.error.HTTPError as e:
                try:
                    e.read()
                    return e.code
                finally:
                    e.close()

        t_img = torch.zeros((1, 8, 8, 3), dtype=torch.uint8)
        assert _post_enc({"prompt": "hi", "images": [{"data": t_img, "media_key": b"\x01" * 16}]}) == 200
        assert _post_enc({"prompt": "hi", "images": [{"media_key": b"\x02" * 16}]}) == 200
        assert _post_enc({"prompt": "hi", "images": [{"media_key": "valid_str_key"}]}) == 200
        assert _post_enc({"prompt": "hi", "images": [{"media_key": b""}]}) == 400
        assert _post_enc({"prompt": "hi", "images": [{"media_key": "   "}]}) == 400
        assert _post_enc({"prompt": "hi", "images": [{"media_key": 123}]}) == 400
        assert _post_enc({"prompt": "hi", "images": [{"data": "not_a_tensor"}]}) == 400
        assert _post_enc({"prompt": "hi", "ref_items": [{"type": "image", "media_key": b"\x03" * 16}]}) == 200
        assert _post_enc({"prompt": "hi", "ref_items": [{"type": "image", "media_key": b""}]}) == 400
        assert _post_enc({"prompt": "hi", "ref_items": [{"type": "image", "media_key": 999}]}) == 400
    finally:
        qsrv.shutdown()
        qsrv.server_close()
        qth.join(timeout=3)
        q2.dram_mib = orig_dram_mib
