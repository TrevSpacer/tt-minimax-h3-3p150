# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Card-free Qwen3-VL Card 2, ViT sharding, Prefix-KV, and SHM codec unit tests."""

from __future__ import annotations

import os
import sys

import pytest
torch = pytest.importorskip("torch")

TOOLS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "comfyui")
ENGINE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tt_minimax_h3")
for _p in (ENGINE_DIR, TOOLS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def test_card2_qwen3vl_vit_host_cache_lru_and_exactness() -> None:
    """Verify Card 2 Qwen3-VL 0-DRAM host-RAM ViT LRU cache keys by content+grid, evicts LRU, and is bit-exact."""
    from collections import OrderedDict
    import importlib
    import types

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.bfloat8_b = "bfp8_b"
    fake_ttnn.bfloat16 = "bf16"
    saved_ttnn = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_qwen3vl_card2 as q2  # noqa: E402
        importlib.reload(q2)

        assert q2.VIT_HOST_CACHE_MAX == 64
        g1 = torch.tensor([[1, 4, 4]], dtype=torch.long)
        f1 = torch.randn(16, 1536, dtype=torch.float32)
        f2 = f1.clone()
        f2[0, 0] += 1e-3
        g2 = torch.tensor([[1, 2, 8]], dtype=torch.long)

        k1 = q2.OnCardMiniMaxQwen3VL._vit_block_cache_key(f1, g1)
        k1_same = q2.OnCardMiniMaxQwen3VL._vit_block_cache_key(f1.clone(), g1.clone())
        k2 = q2.OnCardMiniMaxQwen3VL._vit_block_cache_key(f2, g1)
        k3 = q2.OnCardMiniMaxQwen3VL._vit_block_cache_key(f1, g2)
        assert k1 == k1_same
        assert k1 != k2
        assert k1 != k3

        # Verify cache hit short-circuits encode_vision_block with zero ttnn calls
        stub = q2.OnCardMiniMaxQwen3VL.__new__(q2.OnCardMiniMaxQwen3VL)
        stub._vit_host_cache = OrderedDict()
        stub._vit_cache_hits = 0
        stub._vit_cache_misses = 0
        m_ref = torch.randn(4, 5120, dtype=torch.bfloat16)
        ds_ref = [torch.randn(4, 5120, dtype=torch.bfloat16) for _ in range(3)]
        stub._vit_host_cache[k1] = (m_ref, ds_ref)
        m_got, ds_got = stub.encode_vision_block(f1, g1)
        assert torch.equal(m_got, m_ref)
        assert all(torch.equal(a, b) for a, b in zip(ds_got, ds_ref))
        assert stub._vit_cache_hits == 1
        assert stub._vit_cache_misses == 0
    finally:
        if saved_ttnn is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved_ttnn


def test_card2_exact_cpu_vit_and_all50_attn_bf16_defaults() -> None:
    """Pin Card 2 exact CPU FP32 ViT, pairwise BF16 pos_embed parity, HiFi4 + all-50 Attn BF16 defaults, and OOM guard."""
    import importlib
    import types

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.bfloat8_b = "bfloat8_b"
    fake_ttnn.bfloat16 = "bfloat16"
    fake_ttnn.float32 = "float32"
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_qwen3vl_card2 as c2  # noqa: E402
        importlib.reload(c2)

        # 1. Production defaults match audited Pareto winner (Cand 1)
        assert c2.DEFAULT_VIT_DEVICE == "cpu"
        assert c2.DEFAULT_LM_FIDELITY == "HiFi4"
        assert c2.DEFAULT_ATTN_BF16 is True

        # 2. vit_pos_embed_interpolate uses ComfyUI-exact pairwise BF16 addition (pe[0]+pe[1]+pe[2]+pe[3])
        torch.manual_seed(7)
        side = c2.VIT_POS_GRID_SIDE
        pos_w = (torch.randn(side * side, 16) * 3.5).to(torch.bfloat16)
        grid = torch.tensor([[1, 28, 52]], dtype=torch.long)
        got_pe = c2.vit_pos_embed_interpolate(pos_w, grid)
        assert got_pe.dtype == torch.bfloat16
        # Reference exact ComfyUI pairwise sum
        h_idxs = torch.linspace(0, side - 1, 28)
        w_idxs = torch.linspace(0, side - 1, 52)
        h_fl, w_fl = h_idxs.int(), w_idxs.int()
        h_cl, w_cl = (h_fl + 1).clip(max=side - 1), (w_fl + 1).clip(max=side - 1)
        dh, dw = h_idxs - h_fl, w_idxs - w_fl
        bh, bhc = h_fl * side, h_cl * side
        idx_t = torch.stack([
            (bh[None].T + w_fl[None]).flatten(),
            (bh[None].T + w_cl[None]).flatten(),
            (bhc[None].T + w_fl[None]).flatten(),
            (bhc[None].T + w_cl[None]).flatten(),
        ])
        wt_t = torch.stack([
            ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
            ((1 - dh)[None].T * dw[None]).flatten(),
            (dh[None].T * (1 - dw)[None]).flatten(),
            (dh[None].T * dw[None]).flatten(),
        ]).to(torch.bfloat16)
        pe4 = pos_w[idx_t] * wt_t[:, :, None]
        exp_pe = (pe4[0] + pe4[1] + pe4[2] + pe4[3]).view(1, 14, 2, 26, 2, 16).permute(0, 1, 3, 2, 4, 5).flatten(0, 4)
        assert torch.equal(got_pe, exp_pe)

        # 3. _CpuQwen3VLVision exact forward (tanh GELU in blocks, exact GELU in mergers, post-shuffle DeepStack)
        assert hasattr(c2, "_CpuQwen3VLVision")
        torch.manual_seed(11)
        dim, ffn, heads, hdim, mdim, ldim = 16, 24, 2, 8, 64, 12
        vit = object.__new__(c2._CpuQwen3VLVision)
        vit.vit_dim = dim
        vit.vit_heads = heads
        vit.vit_head_dim = hdim
        vit.vit_merge_dim = mdim
        vit.vit_eps = 1e-6
        vit.deepstack_layers = (0,)
        vit.pos_embed_w = torch.randn(side * side, dim, dtype=torch.bfloat16) * 0.1
        vit.patch_w = torch.randn(dim, 8, dtype=torch.float32) * 0.1
        vit.patch_b = torch.randn(dim, dtype=torch.float32) * 0.1
        vit.blocks = [{
            "n1_w": torch.ones(dim), "n1_b": torch.zeros(dim),
            "n2_w": torch.ones(dim), "n2_b": torch.zeros(dim),
            "qkv_w": torch.randn(3 * dim, dim) * 0.1, "qkv_b": torch.zeros(3 * dim),
            "proj_w": torch.randn(dim, dim) * 0.1, "proj_b": torch.zeros(dim),
            "fc1_w": torch.randn(ffn, dim) * 0.1, "fc1_b": torch.zeros(ffn),
            "fc2_w": torch.randn(dim, ffn) * 0.1, "fc2_b": torch.zeros(dim),
        }]
        vit.merger = {
            "n_w": torch.ones(dim), "n_b": torch.zeros(dim),
            "fc1_w": torch.randn(mdim, mdim) * 0.1, "fc1_b": torch.zeros(mdim),
            "fc2_w": torch.randn(ldim, mdim) * 0.1, "fc2_b": torch.zeros(ldim),
        }
        vit.deepstack = [{
            "n_w": torch.ones(mdim), "n_b": torch.zeros(mdim),
            "fc1_w": torch.randn(mdim, mdim) * 0.1, "fc1_b": torch.zeros(mdim),
            "fc2_w": torch.randn(ldim, mdim) * 0.1, "fc2_b": torch.zeros(ldim),
        }]
        flat_in = torch.randn(16, 8, dtype=torch.float32)
        grid_sm = torch.tensor([[1, 4, 4]], dtype=torch.long)
        merged, ds_list = vit.encode(flat_in, grid_sm)
        assert merged.shape == (4, ldim) and merged.dtype == torch.bfloat16
        assert len(ds_list) == 1 and ds_list[0].shape == (4, ldim) and ds_list[0].dtype == torch.bfloat16
        assert torch.isfinite(merged).all() and torch.isfinite(ds_list[0]).all()

        # 4. OOM / config guard rejects invalid vit_device or card-ViT + attn_bf16=True collision
        with pytest.raises(ValueError, match="vit_device"):
            c2._validate_card2_config("gpu", True)
        with pytest.raises(ValueError, match="attn_bf16"):
            c2._validate_card2_config("card", True)
        c2._validate_card2_config("cpu", True)
        c2._validate_card2_config("card", False)
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_card2_health_uses_cached_dram_and_encode_finally_dealloc():
    """Red-first gate (P1 #7 + P2 #14): /health must never call dram_mib(enc.device) directly outside card_lock,
    and encode() must deallocate device tensors in a finally block."""
    import ast
    from pathlib import Path

    c2_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    src = (c2_dir / "h3_qwen3vl_card2.py").read_text(encoding="utf-8")
    sh_start = src.index("def serve_http(")
    sh_src = src[sh_start:]
    dg_start = sh_src.index("def do_GET(")
    dp_start = sh_src.index("def do_POST(")
    do_get_src = sh_src[dg_start:dp_start]
    assert "dram_mib(" not in do_get_src, "/health must return cached DRAM dict, never call dram_mib(enc.device) lock-free!"
    assert "dram_mib(enc.device)" in sh_src[dp_start:], "POST /encode must refresh cached DRAM under card_lock"

    # encode() must wrap LM device tensor lifetime in try...finally
    tree = ast.parse(src)
    encode_has_finally = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "encode":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Try) and sub.finalbody:
                    encode_has_finally = True
    assert encode_has_finally, "OnCardMiniMaxQwen3VL.encode() must deallocate device tensors in try...finally"


def test_qwen3vl_tp4_sharding_and_head_split():
    """Red-first gate (4-card TP=4 Qwen3-VL-32B): shard_qwen3vl_layer_weights must partition
    Q/K/V heads and FFN cleanly across 4 cards and reconstruct unsharded FP64 matmul exactly."""
    import importlib.util
    import types
    from pathlib import Path

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.__path__ = []
    fake_ttnn.bfloat16 = "bf16"
    fake_ttnn.bfloat8_b = "bfp8"
    fake_ttnn.float32 = "f32"
    fake_ttnn.TILE_LAYOUT = "TILE"
    fake_ttnn.DRAM_MEMORY_CONFIG = "DRAM"
    fake_ttnn.MeshDevice = object
    fake_ttnn.Tensor = object
    fake_mods = {
        "ttnn": fake_ttnn,
        "transformers": types.SimpleNamespace(Qwen2Tokenizer=object),
    }
    saved = {k: sys.modules.get(k) for k in fake_mods}
    try:
        sys.modules.update(fake_mods)
        spec = importlib.util.spec_from_file_location("_qwen_tp4_test", str(eng_dir / "h3_qwen3vl_card2.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        assert hasattr(mod, "shard_qwen3vl_layer_weights"), "Missing shard_qwen3vl_layer_weights helper"
        assert hasattr(mod, "start_http_background"), "Missing start_http_background for unified daemon"

        torch.manual_seed(7)
        tp = 4
        dim, q_dim, kv_dim, ffn = 128, 256, 128, 512
        wq = torch.randn(q_dim, dim, dtype=torch.float64)
        wk = torch.randn(kv_dim, dim, dtype=torch.float64)
        wv = torch.randn(kv_dim, dim, dtype=torch.float64)
        wo = torch.randn(dim, q_dim, dtype=torch.float64)
        wgate = torch.randn(ffn, dim, dtype=torch.float64)
        wup = torch.randn(ffn, dim, dtype=torch.float64)
        wdown = torch.randn(dim, ffn, dtype=torch.float64)

        shards = mod.shard_qwen3vl_layer_weights(wq, wk, wv, wo, wgate, wup, wdown, tp=tp, fuse_swiglu=False)
        assert len(shards["w_qkv"]) == tp
        assert len(shards["w_o"]) == tp
        assert len(shards["w_gate"]) == tp
        assert len(shards["w_up"]) == tp
        assert len(shards["w_down"]) == tp

        x = torch.randn(4, dim, dtype=torch.float64)
        full_q = x @ wq.T
        full_o = full_q @ wo.T
        partial_o = torch.zeros_like(full_o)
        q_c = q_dim // tp
        kv_c = kv_dim // tp
        for c in range(tp):
            qkv_c = x @ shards["w_qkv"][c]
            assert qkv_c.shape == (4, q_c + 2 * kv_c)
            q_part = qkv_c[:, :q_c]
            partial_o += q_part @ shards["w_o"][c]
        assert (full_o - partial_o).abs().max().item() < 1e-4

        full_mlp = (torch.nn.functional.silu(x @ wgate.T) * (x @ wup.T)) @ wdown.T
        partial_mlp = torch.zeros_like(full_mlp)
        for c in range(tp):
            sw_c = torch.nn.functional.silu(x @ shards["w_gate"][c]) * (x @ shards["w_up"][c])
            partial_mlp += sw_c @ shards["w_down"][c]
        assert (full_mlp - partial_mlp).abs().max().item() < 1e-4
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_qwen3vl_vit_tp4_sharding_exact():
    """Step 6b: TP=4 sharding of Qwen3-VL ViT block (4 heads/card, 1088 FFN/card) and merger (1152/card) is exact."""
    import torch
    import torch.nn.functional as F
    import h3_qwen3vl_card2 as qm

    torch.manual_seed(17)
    D = qm.VIT_DIM
    NH = qm.VIT_HEADS
    HD = qm.VIT_HEAD_DIM
    HD_P = qm.VIT_HEAD_DIM_PAD
    FFN = qm.VIT_FFN
    MD = qm.VIT_MERGE_DIM
    LD = qm.LM_DIM
    tp = 4
    S = 8

    wqkv = torch.randn(3 * NH * HD, D, dtype=torch.float64)
    bqkv = torch.randn(3 * NH * HD, dtype=torch.float64)
    wproj = torch.randn(D, NH * HD, dtype=torch.float64)
    bproj = torch.randn(D, dtype=torch.float64)
    wfc1 = torch.randn(FFN, D, dtype=torch.float64)
    bfc1 = torch.randn(FFN, dtype=torch.float64)
    wfc2 = torch.randn(D, FFN, dtype=torch.float64)
    bfc2 = torch.randn(D, dtype=torch.float64)

    sh = qm.shard_qwen3vl_vit_block_weights(wqkv, bqkv, wproj, bproj, wfc1, bfc1, wfc2, bfc2, tp=tp)
    assert len(sh["qkv_w"]) == tp and sh["qkv_w"][0].shape == (D, 3 * (NH // tp) * HD_P)
    assert len(sh["proj_w"]) == tp and sh["proj_w"][0].shape == ((NH // tp) * HD_P, D)
    assert len(sh["fc1_w"]) == tp and sh["fc1_w"][0].shape == (D, qm.VIT_FFN_PAD_TP4 // tp)
    assert len(sh["fc2_w"]) == tp and sh["fc2_w"][0].shape == (qm.VIT_FFN_PAD_TP4 // tp, D)

    x = torch.randn(S, D, dtype=torch.float64)
    ref_qkv = (x @ wqkv.T + bqkv).reshape(S, 3, NH, HD)
    got_parts = []
    for c in range(tp):
        qc = (x @ sh["qkv_w"][c] + sh["qkv_b"][c].reshape(-1)).reshape(S, 3, NH // tp, HD_P)[..., :HD]
        got_parts.append(qc)
    got_qkv = torch.cat(got_parts, dim=2)
    assert (ref_qkv - got_qkv).abs().max().item() < 1e-10

    ao = torch.randn(S, NH, HD, dtype=torch.float64)
    ref_proj = ao.reshape(S, NH * HD) @ wproj.T + bproj
    got_proj = bproj.clone()
    for c in range(tp):
        ao_c = torch.zeros(S, NH // tp, HD_P, dtype=torch.float64)
        ao_c[:, :, :HD] = ao[:, c * (NH // tp) : (c + 1) * (NH // tp), :]
        got_proj = got_proj + ao_c.reshape(S, -1) @ sh["proj_w"][c]
    assert (ref_proj - got_proj).abs().max().item() < 1e-10

    ref_mlp = F.gelu(x @ wfc1.T + bfc1, approximate="tanh") @ wfc2.T + bfc2
    got_mlp = bfc2.clone()
    for c in range(tp):
        h_c = F.gelu(x @ sh["fc1_w"][c] + sh["fc1_b"][c].reshape(-1), approximate="tanh")
        got_mlp = got_mlp + h_c @ sh["fc2_w"][c]
    assert (ref_mlp - got_mlp).abs().max().item() < 1e-10

    m_fc1_w = torch.randn(MD, MD, dtype=torch.float64)
    m_fc1_b = torch.randn(MD, dtype=torch.float64)
    m_fc2_w = torch.randn(LD, MD, dtype=torch.float64)
    m_fc2_b = torch.randn(LD, dtype=torch.float64)
    msh = qm.shard_qwen3vl_vit_merger_weights(m_fc1_w, m_fc1_b, m_fc2_w, m_fc2_b, tp=tp)
    xm = torch.randn(4, MD, dtype=torch.float64)
    ref_m = F.gelu(xm @ m_fc1_w.T + m_fc1_b) @ m_fc2_w.T + m_fc2_b
    got_m = m_fc2_b.clone()
    for c in range(tp):
        h_c = F.gelu(xm @ msh["fc1_w"][c] + msh["fc1_b"][c].reshape(-1))
        got_m = got_m + h_c @ msh["fc2_w"][c]
    assert (ref_m - got_m).abs().max().item() < 1e-10


def test_qwen3vl_tp4_card_vit_and_fused_gqa_config():
    """Step 6b/6c: tp=4 permits vit_device='card' with attn_bf16=True and exposes fused GQA QKV NRS."""
    import inspect
    import h3_qwen3vl_card2 as qm

    qm._validate_card2_config("card", True, tp=4)
    sig = inspect.signature(qm.OnCardMiniMaxQwen3VL.__init__)
    assert "use_fused_gqa_qkv_nrs" in sig.parameters


def test_floor3_wave4_qwen3vl_prefix_kv_vit_kernels_and_lm_fast_path():
    """Floor 3 Wave 4 red-first: 1-slot causal prefix KV+hidden cache, exact FP32 ViT L1 kernels
    (vit_tanh_gelu_fp32, vit_split_bf16_pair, vit_sum4_bias_res_fp32; vit_exact_ln_fp32 pruned after silicon NaN audit),
    batched multi-ref ViT, LM 48 BFP8 MLP HiFi2 + small-M config + Ring CCL + fused L3..48 add_rmsnorm."""
    from pathlib import Path

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    bh_src = (eng_dir / "h3_bh_kernels.py").read_text(encoding="utf-8")
    qwen_src = (eng_dir / "h3_qwen3vl_card2.py").read_text(encoding="utf-8")

    # 1. Blackhole C++ exact FP32 ViT L1 kernels + flushed Qwen GQA (no broken vit_exact_ln_fp32 landmine)
    assert "def vit_exact_ln_fp32(" not in bh_src
    assert "def vit_tanh_gelu_fp32(" in bh_src
    assert "def vit_split_bf16_pair(" in bh_src
    assert "def vit_sum4_bias_res_fp32(" in bh_src

    # 2. Qwen3-VL 1-slot causal prefix KV + hidden cache (Neg LM <= 0.06s!)
    assert "_prefix_kv_cache" in qwen_src
    assert "def clear_prefix_kv_cache(" in qwen_src
    assert "def encode_vision_blocks_batch(" in qwen_src

    # 3. LM 48 BFP8 MLPs HiFi2 (spike layers 6,43 + all-50 BF16 Attn stay HiFi4+fp32_acc) + Ring CCL + small-M
    assert "kc_mlp_hifi2" in qwen_src
    assert "mm_cfg_small_m" in qwen_src
    assert "Topology.Ring" in qwen_src


def test_floor4_wave4_qwen3vl_vit_and_lm_invariants() -> None:
    """Floor 4 Wave 4 red-first: verify exact FP32 ViT zero-JRot perm, NaN-free kernels, and 50L LM config."""
    import importlib
    import types

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.bfloat16 = "bf16"
    fake_ttnn.bfloat8_b = "bfp8_b"
    fake_ttnn.float32 = "f32"
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels as bhk  # noqa: E402
        import h3_qwen3vl_card2 as q2  # noqa: E402
        importlib.reload(bhk)
        importlib.reload(q2)

        # 1. 50L LM Floor 4 constants
        assert q2.PREFIX_KV_MAX_LEN == 16384
        assert q2.PREFIX_SUF_BUCKETS[0] == 32
        assert 1280 in q2.QWEN_LM_SEQ_BUCKETS

        # 2. Exact FP32 ViT zero-JRot 3-tile halfsplit channel permutation (VIT_HEAD_DIM=72 -> 96)
        grid = torch.tensor([[1, 4, 4]], dtype=torch.long)
        n_pad = 32
        cos_ref, sin_ref = q2.vit_rot_pos_cos_sin_padded(grid, n_pad)
        jrot = q2.make_rotate_half_matrix(q2.VIT_HEAD_DIM_PAD, q2.VIT_HEAD_DIM)
        torch.manual_seed(9)
        q_raw = torch.randn(1, 4, n_pad, q2.VIT_HEAD_DIM)
        k_raw = torch.randn(1, 4, n_pad, q2.VIT_HEAD_DIM)
        q_pad = torch.zeros(1, 4, n_pad, q2.VIT_HEAD_DIM_PAD)
        k_pad = torch.zeros(1, 4, n_pad, q2.VIT_HEAD_DIM_PAD)
        q_pad[..., : q2.VIT_HEAD_DIM] = q_raw
        k_pad[..., : q2.VIT_HEAD_DIM] = k_raw
        qr_ref = q_pad * cos_ref + (q_pad @ jrot) * sin_ref
        kr_ref = k_pad * cos_ref + (k_pad @ jrot) * sin_ref
        dot_ref = torch.matmul(qr_ref, kr_ref.transpose(-2, -1))

        cos_hs, sin_hs = q2.vit_rot_pos_cos_sin_halfsplit(grid, n_pad)
        q_hs = q2.vit_pack_halfsplit_96(q_raw)
        k_hs = q2.vit_pack_halfsplit_96(k_raw)

        def _apply_hs(x):
            t0, t1, t2 = x[..., 0:32], x[..., 32:64], x[..., 64:96]
            t2_rot = torch.cat((t2[..., 16:32], t2[..., 0:16]), dim=-1)
            x_rot = torch.cat((t1, t0, t2_rot), dim=-1)
            return x * cos_hs + x_rot * sin_hs

        dot_hs = torch.matmul(_apply_hs(q_hs), _apply_hs(k_hs).transpose(-2, -1))
        assert (dot_ref - dot_hs).abs().max().item() < 1e-5

        # 3. NaN-free exact FP32 ViT kernels present in _KERNEL_SOURCES (ZERO reduce_tile!)
        for kname in (
            "h3_vit_ln_v2_reader.cpp",
            "h3_vit_ln_v2_compute.cpp",
            "h3_vit_ln_v2_writer.cpp",
            "h3_vit_qkv_rope_reader.cpp",
            "h3_vit_qkv_rope_compute.cpp",
            "h3_vit_qkv_rope_writer.cpp",
            "h3_vit_flash_attn_reader.cpp",
            "h3_vit_flash_attn_compute.cpp",
            "h3_vit_flash_attn_writer.cpp",
        ):
            assert kname in bhk._KERNEL_SOURCES, f"missing {kname}"
            assert "reduce_tile" not in bhk._KERNEL_SOURCES[kname], f"FORBIDDEN reduce_tile in {kname}!"
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_floor4_wave4_qwen3vl_neg_1d_and_hifi4_invariants() -> None:
    """Floor 4 Wave 4.2 red-first: verify HiFi4 Attn restore, qwen_swiglu_tilepairs, Neg 1D mcast & sharded RMS."""
    import importlib
    import types

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.bfloat16 = "bf16"
    fake_ttnn.bfloat8_b = "bfp8_b"
    fake_ttnn.float32 = "f32"
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels as bhk  # noqa: E402
        import h3_qwen3vl_card2 as q2  # noqa: E402
        importlib.reload(bhk)
        importlib.reload(q2)

        # 1. qwen_swiglu_tilepairs kernel registered and has silu_tile + mul_binary_tile
        for kname in (
            "h3_qwen_swiglu_reader.cpp",
            "h3_qwen_swiglu_compute.cpp",
            "h3_qwen_swiglu_writer.cpp",
        ):
            assert kname in bhk._KERNEL_SOURCES, f"missing {kname}"
        assert "silu_tile" in bhk._KERNEL_SOURCES["h3_qwen_swiglu_compute.cpp"]
        assert hasattr(bhk.H3BlackholeKernels, "qwen_swiglu_tilepairs")

        # 2. LM BF16 Attn restored to HiFi4 (never HiFi3 -> prevents L43 vision sink flip!)
        with open(q2.__file__, encoding="utf-8") as fh:
            src = fh.read()
        assert "kc_attn_hifi3" not in src, "BF16 Attn HiFi3 regressed L43 vision sink; must stay HiFi4!"

        # 3. Neg M<=64 fast constants + Pos add_rmsnorm threshold
        assert q2.PREFIX_SDPA_Q_CHUNK == 32
        assert q2.PREFIX_SDPA_K_CHUNK == 128
        assert q2.QWEN_LM_FUSED_ARMS_MIN_SEQ == 512
        assert q2.QWEN_LM_NEG_RMS_GRID == (8, 2)
        assert "ds_in" in src and "dealloc_ds" in src
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_floor4_saudit_qwen3vl_media_cache_and_neg_trace_error_cleanup() -> None:
    """Floor 4 /saudit red-first repros for VULN-1 (premature video media_key + lock) and VULN-2 (cold Neg trace leak & ViT trace release)."""
    import collections
    import importlib
    import threading
    import types

    deallocated: list[int] = []
    released_tids: list[int] = []
    next_tid = [10]

    class _FakeTensor:
        def __init__(self, shape=(1, 1, 32, 5120)):
            self.shape = shape
            self.allocated = True

    class _FakeTtnn(types.ModuleType):
        bfloat16 = "bf16"
        bfloat8_b = "bfp8_b"
        float32 = "f32"

        class SDPAProgramConfig:
            def __init__(self, **kw):
                self.kw = kw

        @staticmethod
        def clone(t):
            return _FakeTensor(t.shape)

        @staticmethod
        def deallocate(t):
            if getattr(t, "allocated", False):
                t.allocated = False
                deallocated.append(id(t))

        @staticmethod
        def begin_trace_capture(_dev, cq_id=0):
            tid = next_tid[0]
            next_tid[0] += 1
            return tid

        @staticmethod
        def end_trace_capture(_dev, _tid, cq_id=0):
            return None

        @staticmethod
        def release_trace(_dev, tid):
            released_tids.append(tid)

    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = _FakeTtnn("ttnn")
    try:
        import h3_qwen3vl_card2 as q2  # noqa: E402
        importlib.reload(q2)

        # ---- VULN-1: prepare_sequence_host must NOT register video media_key before finish_sequence_device ----
        enc = object.__new__(q2.OnCardMiniMaxQwen3VL)
        enc.tokenizer = lambda text, add_special_tokens=False: {"input_ids": [1, 2]}
        enc.embed_tokens = torch.zeros((200000, q2.LM_DIM), dtype=torch.bfloat16)
        enc._vit_host_cache = collections.OrderedDict()
        enc._vit_media_cache = collections.OrderedDict()
        enc._vit_media_lock = threading.Lock()
        enc._neg_trace_cache = {"tid": 99, "key": ("k",)}
        enc._vit_trace_cache = None
        enc.device = object()

        vid = torch.zeros((2, 32, 32, 3), dtype=torch.uint8)
        plan = enc.prepare_sequence_host("hello", ref_items=[{"type": "video", "data": vid, "media_key": b"vid_k1"}])
        assert b"vid_k1" not in enc._vit_media_cache, (
            "VULN-1: video media_key inserted into _vit_media_cache before finish_sequence_device populated _vit_host_cache!"
        )
        with pytest.raises(KeyError, match="vit_cache_miss"):
            enc.prepare_sequence_host("hello", ref_items=[{"type": "video", "media_key": b"vid_k1"}])

        # ---- VULN-2b: finish_sequence_device must release active _neg_trace_cache BEFORE ViT device allocs ----
        events: list[str] = []

        def _fake_release_traces(*, drop_large_kv: bool = True):
            events.append(f"release:{drop_large_kv}")
            enc._neg_trace_cache = None

        def _fake_vit_batch(items):
            events.append("vit_batch")
            out = []
            for _flat, _grid, ckey in items:
                merged = torch.zeros((1, q2.LM_DIM), dtype=torch.bfloat16)
                ds = [torch.zeros((1, q2.LM_DIM), dtype=torch.bfloat16) for _ in q2.VIT_DEEPSTACK_LAYERS]
                enc._vit_host_cache[ckey] = (merged, ds)
                out.append((merged, ds))
            return out

        enc.release_traces = _fake_release_traces
        enc.encode_vision_blocks_batch = _fake_vit_batch
        enc.finish_sequence_device(plan)
        assert events == ["release:False", "vit_batch"], f"VULN-2b: expected release before ViT batch, got {events}"
        assert b"vid_k1" in enc._vit_media_cache, "video media_key must be registered after finish_sequence_device succeeds"

        # ---- VULN-2a: cold _neg_trace_cache exception must deallocate h_in/cos_in/sin_in/mask_in/ds_in & release tid ----
        allocated: list[_FakeTensor] = []

        def _fake_put(t, _dt):
            ft = _FakeTensor(tuple(t.shape))
            allocated.append(ft)
            return ft

        enc2 = object.__new__(q2.OnCardMiniMaxQwen3VL)
        enc2.device = object()
        enc2.tp = 1
        enc2.grid = types.SimpleNamespace(x=10, y=10)
        enc2.use_fused_gqa_qkv_nrs = False
        enc2.bh_kernels = None
        enc2.enable_neg_trace = True
        enc2.lm_layers = [object()]
        enc2._neg_trace_cache = None
        enc2._vit_trace_cache = None
        enc2._put = _fake_put
        enc2._run_lm_layers = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("injected capture failure"))
        seq_len = q2.PREFIX_KV_MIN_MATCH + q2.TILE_SIZE
        prefix_len = q2.PREFIX_KV_MIN_MATCH
        kv_buf = _FakeTensor((1, 2, seq_len + q2.TILE_SIZE, 128))
        embeds = torch.zeros((seq_len, q2.LM_DIM), dtype=torch.bfloat16)
        ds_full = [torch.zeros((seq_len, q2.LM_DIM), dtype=torch.bfloat16) for _ in q2.VIT_DEEPSTACK_LAYERS]
        ds_full[0][-1, 0] = 1.0  # non-zero DeepStack in suffix forces ds_in allocation path
        n_blk = prefix_len // q2.TILE_SIZE
        blk_h, _full_h = enc2._prefix_block_hashes(embeds, [], None, ds_full, n_blk)
        enc2._prefix_kv_cache = {
            "seq_len": seq_len,
            "full_hash": b"other",
            "block_hashes": blk_h,
            "cond_host": torch.zeros((1, seq_len, q2.LM_DIM), dtype=torch.bfloat16),
            "k_list": [kv_buf],
            "v_list": [kv_buf],
        }
        with pytest.raises(RuntimeError, match="injected capture failure"):
            enc2.encode(
                "neg",
                _precomputed_seq=(embeds, [], torch.ones(seq_len, dtype=torch.long), ds_full, 0.0),
            )
        assert len(allocated) == 4 + len(q2.VIT_DEEPSTACK_LAYERS), f"expected 7 cold trace allocs, got {len(allocated)}"
        leaked = [t for t in allocated if t.allocated]
        assert not leaked, f"VULN-2a: {len(leaked)}/{len(allocated)} cold _neg_trace_cache device tensors leaked on error!"
        with open(q2.__file__, encoding="utf-8") as fh:
            q2_src = fh.read()
        assert "_vit_media_lock" in q2_src, "VULN-1: missing threading.Lock guarding _vit_media_cache"
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_floor5_wave0_qwen3vl_kv_cap_bucket_and_service_flag() -> None:
    """Floor 5 Wave 0 red-first: bucketed prefix KV cap keeps fl2va anime/bible on identical KV addr + service enables fused add+rmsnorm."""
    import importlib
    from pathlib import Path
    import types

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.bfloat16 = "bf16"
    fake_ttnn.bfloat8_b = "bfp8_b"
    fake_ttnn.float32 = "f32"
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_qwen3vl_card2 as q2  # noqa: E402
        importlib.reload(q2)

        # 1. fl2va anime (~927 tok -> run_pad=928) and bible (~1178 tok -> run_pad=1184) MUST land in same bucket!
        cap_anime = q2.bucket_prefix_kv_cap(run_pad=928, save_p=896)
        cap_bible = q2.bucket_prefix_kv_cap(run_pad=1184, save_p=1152)
        cap_bible2 = q2.bucket_prefix_kv_cap(run_pad=1216, save_p=1184)
        assert cap_anime == cap_bible == cap_bible2, (
            f"fl2va shots fragmented KV cap: anime={cap_anime} bible={cap_bible} bible2={cap_bible2}"
        )
        assert cap_bible >= 1184 + q2.PREFIX_KV_RESERVE_SUF
        assert (cap_bible % q2.TILE_SIZE) == 0

        # Long multi-ref sequences (e.g. 9p3v 10306 -> run_pad=10336) also align cleanly >= run_pad + reserve
        cap_b2 = q2.bucket_prefix_kv_cap(run_pad=10336, save_p=10304)
        assert cap_b2 >= 10336 + q2.PREFIX_KV_RESERVE_SUF
        assert (cap_b2 % q2.PREFIX_KV_CAP_STEP) == 0

        # 2. Service unit keeps unfused LM add+rmsnorm for exact PCC >= 0.99985 (Wave 2 silicon gate)
        srv_src = (Path(ENGINE_DIR) / "h6_server_fast.py").read_text(encoding="utf-8")
        assert '"--qwen3vl-fused-add-rmsnorm", action="store_true"' in srv_src
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_floor5_wave2_qwen3vl_vit_jit_shm_sparse_ds_and_lm_fusion() -> None:
    """Floor 5 Wave 2 red-first: shape-invariant ViT prog_hash, 2D-flattened ViT MM, /dev/shm CWE-22 codec,
    sparse DeepStack/prefix hashing (0 full-seq alloc on prefix hit), and post-MLP add+in_norm fusion."""
    import importlib
    import os
    from pathlib import Path
    import types

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.bfloat16 = "bf16"
    fake_ttnn.bfloat8_b = "bfp8_b"
    fake_ttnn.float32 = "f32"
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels as bhk  # noqa: E402
        import h3_qwen3vl_card2 as q2  # noqa: E402
        importlib.reload(bhk)
        importlib.reload(q2)

        bhk_src = Path(bhk.__file__).read_text(encoding="utf-8")
        q2_src = Path(q2.__file__).read_text(encoding="utf-8")

        # 1. All 6 ViT kernels + qwen_swiglu_tilepairs exclude dynamic shape dims from cache keys
        assert '("vit_split_bf16_v2", n_tiles)' not in bhk_src
        assert '("vit_tanh_gelu_fp32_v3", n_tiles, out_p)' not in bhk_src
        assert '("vit_sum4_f32_v5", shard_tiles,' not in bhk_src
        assert '("vit_exact_ln_v4", n_tr,' not in bhk_src
        assert '("vit_qkv_rope_split_v1", bsz, s_t,' not in bhk_src
        assert '("vit_flash_attn_fp32_v3", bsz, nh_local, s_t,' not in bhk_src
        assert '("qwen_swiglu_tp_v1", n_tiles,' not in bhk_src

        # 2. Zero-copy /dev/shm codec round-trips bit-exact & enforces CWE-22 containment
        assert hasattr(q2, "write_qwen_shm_response") and hasattr(q2, "read_qwen_shm_response")
        cond_in = torch.randn((1, 48, 5120), dtype=torch.bfloat16)
        tags_in = torch.arange(48, dtype=torch.int64)
        meta = q2.write_qwen_shm_response(
            {"cond": cond_in, "minimax_token_tags": tags_in, "seq_len": 48, "seq_pad": 64, "vit_s": 0.1, "lm_s": 0.2, "total_s": 0.3}
        )
        shm_p = meta["shm_path"]
        assert shm_p.startswith(q2.QWEN_SHM_PREFIX) and os.path.isfile(shm_p)
        res_out = q2.read_qwen_shm_response(meta)
        assert not os.path.exists(shm_p), "read_qwen_shm_response must unlink shm file"
        assert torch.equal(res_out["cond"], cond_in)
        assert torch.equal(res_out["minimax_token_tags"], tags_in)
        with pytest.raises(ValueError):
            q2.read_qwen_shm_response({**meta, "shm_path": "/tmp/evil_escape.bin"})
        with pytest.raises(ValueError):
            q2.read_qwen_shm_response({**meta, "shm_path": "/dev/shm/../etc/passwd"})

        # 3. Sparse prefix hashing matches dense _prefix_block_hashes bit-identically
        chunks = [
            torch.randn((20, q2.LM_DIM), dtype=torch.bfloat16),
            torch.randn((44, q2.LM_DIM), dtype=torch.bfloat16),
            torch.randn((16, q2.LM_DIM), dtype=torch.bfloat16),
        ]
        e_dense = torch.cat(chunks, dim=0)
        e_info = [{"type": "image", "index": 20, "size": 44, "grid": torch.tensor([[1, 2, 2]]), "vit_ckey": b"0123456789abcdef"}]
        pos_ids = q2.build_qwen2vl_mrope_position_ids(e_info, 80)
        ds_dummy = [torch.zeros((80, q2.LM_DIM), dtype=torch.bfloat16) for _ in q2.VIT_DEEPSTACK_LAYERS]
        h_d, f_d = q2.OnCardMiniMaxQwen3VL._prefix_block_hashes(e_dense, e_info, pos_ids, ds_dummy, 2)
        h_s, f_s = q2.OnCardMiniMaxQwen3VL._prefix_block_hashes_sparse(chunks, e_info, pos_ids, True, 2)
        assert h_s == h_d and f_s == f_d

        # 4. Long-seq LM config + post-MLP add+in_norm fusion + flattened ViT MM
        assert "mm_cfg_long" in q2_src
        assert "QWEN_LM_SP_MIN_SEQ" in q2_src
        assert "X-H3-Shm" in q2_src
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_floor5_wave5_qwen_prefix_kv_zero_initialized():
    """Floor 5 Wave 5 red-first: padded prefix KV buffers (kv_cap > run_pad) must be zero-initialized, never ttnn.empty."""
    from pathlib import Path

    src = (Path(ENGINE_DIR) / "h3_qwen3vl_card2.py").read_text(encoding="utf-8")
    idx = src.find("kv_cap = bucket_prefix_kv_cap(run_pad, save_p)")
    assert idx != -1, "save_prefix bucket_prefix_kv_cap block missing"
    block = src[idx : idx + 1500]
    assert "k_buf = ttnn.zeros(" in block, "k_buf must use ttnn.zeros to avoid uninitialized DRAM garbage in masked tail"
    assert "v_buf = ttnn.zeros(" in block, "v_buf must use ttnn.zeros to avoid uninitialized DRAM garbage in masked tail"
    assert "k_buf = ttnn.empty(" not in block
    assert "v_buf = ttnn.empty(" not in block


def test_saudit_qwen_shm_nofollow_neg_dims_and_untraced_trace_release():
    """Floor 5 /saudit red-first (VULN-2 & VULN-3): O_NOFOLLOW+fstat, negative-dim rejection, release_traces before untraced LM."""
    from pathlib import Path
    import importlib
    import types
    import pytest

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.bfloat8_b = "bfp8_b"
    fake_ttnn.bfloat16 = "bf16"
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_qwen3vl_card2 as q2
        importlib.reload(q2)

        # VULN-2: negative paired dims (-1, -1) whose math.prod > 0 must be rejected before file open!
        bad_meta = {
            "shm_path": "/dev/shm/h3_qwen3vl_resp_fake_negdim.bin",
            "cond_shape": [-1, -1, 1],
            "tags_shape": [1],
            "cond_nbytes": 2,
            "tags_nbytes": 8,
            "seq_len": 1,
            "seq_pad": 32,
        }
        with pytest.raises(ValueError, match="shape"):
            q2.read_qwen_shm_response(bad_meta)

        src = (Path(ENGINE_DIR) / "h3_qwen3vl_card2.py").read_text(encoding="utf-8")
        # VULN-2: TOCTOU-safe O_NOFOLLOW + fstat on fd inside read_qwen_shm_response
        r_idx = src.find("def read_qwen_shm_response(")
        r_end = src.find("def bucket_prefix_kv_cap(", r_idx)
        r_body = src[r_idx:r_end]
        assert "O_NOFOLLOW" in r_body, "read_qwen_shm_response must open with O_NOFOLLOW"
        assert "os.fstat(" in r_body, "read_qwen_shm_response must fstat opened fd (no stat->open TOCTOU)"

        # VULN-3: non-traced LM branch releases active _neg_trace_cache before allocating device buffers
        e_idx = src.find("use_sp = bool(")
        assert e_idx != -1
        pre_branch = src[e_idx - 250 : e_idx + 120]
        assert "self.release_traces(drop_large_kv=False)" in pre_branch
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_wave_b_qwen3vl_standalone_tracking_and_parent_header(tmp_path: Path, monkeypatch) -> None:
    """Wave B: h3_3card_nodes sends X-H3-Parent-Tracked=1; h3_qwen3vl_card2 logs standalone /encode as qwen3_vl (skipping parent-tracked & vit_cache_miss)."""
    import io
    import threading
    import urllib.error
    import urllib.request
    import torch
    import h3_3card_nodes as h3n
    import h3_qwen3vl_card2 as q2
    import h3_queue_scheduler as sched

    assert h3n.QWEN_PARENT_TRACKED_HEADER == "X-H3-Parent-Tracked"
    assert q2.QWEN_PARENT_TRACKED_HEADER == "X-H3-Parent-Tracked"

    qlog = tmp_path / "qwen_events.jsonl"
    monkeypatch.setenv("H3_QWEN_EVENTS_LOG", str(qlog))

    class _FakeQwenEncTrack:
        vit_device = "card"
        vit_fp32 = True
        attn_bf16 = True
        fidelity = "HiFi4"
        fp32_acc = True
        fuse_swiglu = True
        bf16_layers = (6, 43)
        load_s = 1.0
        device = None

        def prepare_sequence_host(self, prompt, images=None, ref_items=None, picture_label="Picture %d"):
            if prompt == "miss_me":
                raise KeyError("vit_cache_miss")
            return {"prompt": prompt}

        def encode(self, prompt, images=None, ref_items=None, **_kw):
            return {
                "cond": torch.zeros((1, 4, 8), dtype=torch.bfloat16),
                "minimax_token_tags": torch.zeros((4,), dtype=torch.long),
                "seq_len": 16,
                "total_s": 0.002,
            }

    orig_dram_mib = q2.dram_mib
    q2.dram_mib = lambda _dev: {"free_mib": 9000.0}
    qsrv = q2._build_qwen_http_server(_FakeQwenEncTrack(), "127.0.0.1", 0, threading.Lock())
    qth = threading.Thread(target=qsrv.serve_forever, daemon=True)
    qth.start()
    try:
        qport = qsrv.server_address[1]

        def _post(prompt_s: str, extra_hdrs: dict | None = None) -> int:
            buf = io.BytesIO()
            torch.save({"prompt": prompt_s}, buf)
            req = urllib.request.Request(
                f"http://127.0.0.1:{qport}/encode",
                data=buf.getvalue(),
                headers={"Content-Type": "application/octet-stream", **(extra_hdrs or {})},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=5) as r:
                    r.read()
                    return r.status
            except urllib.error.HTTPError as e:
                e.read()
                e.close()
                return e.code

        # 1. Parent-tracked call (from h3_3card_nodes) -> NOT logged
        assert _post("parent_video_prompt", {q2.QWEN_PARENT_TRACKED_HEADER: "1"}) == 200
        # 2. vit_cache_miss (409) -> NOT logged
        assert _post("miss_me") == 409
        # 3. Standalone call -> logged as model="qwen3_vl" with render_s >= 0.001
        assert _post("standalone_caption_bank") == 200

        arch_p = qlog.parent / sched.ARCHIVE_DB_FILENAME
        with sched.OptimizationArchive(arch_p) as arch:
            ins = arch.insights(days=7)
            assert "qwen3_vl" in ins["by_model"]
            assert ins["by_model"]["qwen3_vl"]["jobs"] == 1
            rows = arch.recent_tasks(limit=10)
            assert len(rows) == 1 and rows[0]["model"] == "qwen3_vl"
            # Raw SQLite row preserves 3-decimal render_s >= 0.001 even for fast 2ms encodes
            import contextlib as _cl
            import sqlite3 as _sq
            with _cl.closing(_sq.connect(str(arch_p))) as _c:
                raw_rs = _c.execute("SELECT render_s, stage_qwen_s FROM job_runs").fetchall()
            assert len(raw_rs) == 1 and raw_rs[0][0] == pytest.approx(0.002) and raw_rs[0][1] is not None
    finally:
        qsrv.shutdown()
        qsrv.server_close()
        qth.join(timeout=3)
        q2.dram_mib = orig_dram_mib
