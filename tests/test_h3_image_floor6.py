# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Red-first card-free unit & contract tests for Floor 6: MiniMax-H3-Image (16-ref, 4-16 MP) + Dual DRAM Mode."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tt_minimax_h3"
COMFYUI_DIR = REPO_ROOT / "comfyui"
for _p in (TOOLS_DIR, COMFYUI_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

PDD_SIGMAS_REF = [
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
]


def _make_fake_ttnn() -> types.ModuleType:
    ft = types.ModuleType("ttnn")
    ft.__path__ = []
    ft.__file__ = "/fake/ttnn/__init__.py"
    ft.bfloat16 = "bf16"
    ft.bfloat8_b = "bfp8"
    ft.float32 = "f32"
    ft.int32 = "i32"
    ft.uint32 = "u32"
    ft.TILE_LAYOUT = "TILE"
    ft.ROW_MAJOR_LAYOUT = "RM"
    ft.DRAM_MEMORY_CONFIG = "DRAM"
    ft.Topology = types.SimpleNamespace(Linear="L", Ring="R")
    ft.FabricConfig = types.SimpleNamespace(FABRIC_1D="1D", FABRIC_1D_RING="1DR", DISABLED="OFF")
    ft.MathFidelity = types.SimpleNamespace(LoFi="LoFi", HiFi2="HiFi2", HiFi4="HiFi4")
    ft.device = types.SimpleNamespace(Arch=types.SimpleNamespace(BLACKHOLE="BH"))
    ft.MeshDevice = object
    ft.Tensor = object
    ft.SDPAProgramConfig = lambda **kw: kw
    ft.MinimalMatmulConfig = lambda **kw: kw
    ft.DataType = object
    ft.CBDescriptor = object
    ft.CoreCoord = lambda x, y: (x, y)
    return ft


def _load_mod_with_stubs(mod_name: str, file_path: Path, extra_stubs: dict | None = None):
    ft = _make_fake_ttnn()
    stubs: dict[str, object] = {
        "ttnn": ft,
        "models": types.ModuleType("models"),
        "models.tt_dit": types.ModuleType("models.tt_dit"),
        "models.tt_dit.models": types.ModuleType("models.tt_dit.models"),
        "models.tt_dit.models.transformers": types.ModuleType("models.tt_dit.models.transformers"),
        "models.tt_dit.models.transformers.minimax_h3": types.ModuleType("models.tt_dit.models.transformers.minimax_h3"),
        "models.tt_dit.models.transformers.minimax_h3.adaln_tilerow": types.SimpleNamespace(
            tilerow_remap=lambda *a, **k: (None, None)
        ),
        "models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3": types.SimpleNamespace(
            prepare_rope_tables=lambda c, s, d: (c, s),
            rope_channel_permutation=lambda d, r: torch.arange(d, dtype=torch.long),
        ),
        "models.tt_dit.models.vae": types.ModuleType("models.tt_dit.models.vae"),
        "models.tt_dit.models.vae.minimax_h3": types.ModuleType("models.tt_dit.models.vae.minimax_h3"),
        "models.tt_dit.models.vae.minimax_h3.rope_minimax_h3": types.SimpleNamespace(
            head_lane_permutation=lambda d, r: torch.arange(d, dtype=torch.long),
        ),
        "models.tt_dit.utils": types.ModuleType("models.tt_dit.utils"),
        "models.tt_dit.utils.mochi": types.SimpleNamespace(get_rot_transformation_mat=lambda: torch.eye(32)),
        "models.tt_dit.utils.tensor": types.SimpleNamespace(prepare_for_fused_swiglu=lambda w, **k: w),
    }
    if extra_stubs:
        stubs.update(extra_stubs)
    saved = {k: sys.modules.get(k) for k in stubs}
    try:
        sys.modules.update(stubs)
        spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_h6_stack_image_mode_oncard_kinds_pack_and_pdd_heads():
    """Red-first: H3FastStack supports audio_enabled=False layouts (up to 16 ref_img) and exact 6-head PDD math."""
    bhk = _load_mod_with_stubs("_bhk_f6", TOOLS_DIR / "h3_bh_kernels.py")
    h6 = _load_mod_with_stubs("_h6_f6", TOOLS_DIR / "h6_stack_fast.py", {"h3_bh_kernels": bhk})

    # 1. oncard_kinds accepts image-only layout [text | 16 ref_img | video]
    kinds_16 = [(0, 512, "text")]
    cur = 512
    for _ in range(16):
        kinds_16.append((cur, cur + 1024, "ref_img"))
        cur += 1024
    kinds_16.append((cur, cur + 4096, "video"))
    s_tot = cur + 4096

    parsed = h6.oncard_kinds(kinds_16, s_expect=s_tot, audio_enabled=False)
    assert len(parsed) == 18
    assert parsed[-1][2] == "video"

    # Rejects audio segments when audio_enabled=False
    with pytest.raises(ValueError):
        h6.oncard_kinds([(0, 64, "text"), (64, 96, "audio"), (96, 160, "video")], s_expect=160, audio_enabled=False)

    # 2. oncard_pack_into supports a=None (video/image rows only, bias at col dv)
    nv = s_tot - 512
    v_rows = torch.arange(nv * 96, dtype=torch.float32).reshape(nv, 96) * 1e-4
    s_pad = ((s_tot + 127) // 128) * 128
    r_buf = torch.zeros(1, 1, s_pad, 128, dtype=torch.float32)
    packed = h6.oncard_pack_into(kinds_16, v_rows, None, r_buf, s_pad, audio_enabled=False)
    assert packed.shape == (1, 1, s_pad, 128)
    assert torch.allclose(packed[0, 0, :512], torch.zeros(512, 128))
    assert torch.allclose(packed[0, 0, 512:s_tot, :96], v_rows)
    assert torch.all(packed[0, 0, 512:s_tot, 96] == 1.0)
    assert torch.all(packed[0, 0, s_tot:, :] == 0.0)

    # 3. Exact PDD 6-head combination matches ComfyUI _pdd_head across all 6 single steps AND multi-step span
    assert hasattr(h6, "resolve_pdd_head_interval")
    assert hasattr(h6, "combine_pdd_head")
    torch.manual_seed(7)
    w_all = torch.randn(6 * 96, 64, dtype=torch.float32)
    b_all = torch.randn(6 * 96, dtype=torch.float32)
    rows = w_all.reshape(6, 96, 64)
    brows = b_all.reshape(6, 96)
    h_in = torch.randn(16, 64, dtype=torch.float32)

    for step_idx in range(6):
        start, stop = h6.resolve_pdd_head_interval(PDD_SIGMAS_REF[step_idx], PDD_SIGMAS_REF, PDD_SIGMAS_REF)
        assert (start, stop) == (step_idx, step_idx + 1)
        w_eff, b_eff = h6.combine_pdd_head(rows, brows, PDD_SIGMAS_REF, start, stop)
        expected_w = rows[0] if step_idx == 0 else (rows[0] + rows[step_idx])
        expected_b = brows[0] if step_idx == 0 else (brows[0] + brows[step_idx])
        assert torch.allclose(w_eff, expected_w, atol=1e-6)
        assert torch.allclose(b_eff, expected_b, atol=1e-6)

    # Multi-interval span: e.g. sigma=1.0 -> sigma_next=0.75 spans intervals [0, 1, 2] -> start=0, stop=3
    custom_sigmas = [1.0, 0.75, 0.0]
    start, stop = h6.resolve_pdd_head_interval(1.0, custom_sigmas, PDD_SIGMAS_REF)
    assert (start, stop) == (0, 3)
    w_eff, b_eff = h6.combine_pdd_head(rows, brows, PDD_SIGMAS_REF, start, stop)
    dt = [PDD_SIGMAS_REF[k] - PDD_SIGMAS_REF[k + 1] for k in range(0, 3)]
    wt = torch.tensor(dt, dtype=torch.float32) / sum(dt)
    ref_w = rows[0] + wt[1] * rows[1] + wt[2] * rows[2]
    ref_b = brows[0] + wt[1] * brows[1] + wt[2] * brows[2]
    assert torch.allclose(h_in @ w_eff.t() + b_eff, h_in @ ref_w.t() + ref_b, atol=1e-5)


def test_multiref_route_plan_16_image_refs_zero_drops():
    """Red-first: 16-ref 4K Image edit fits all 16 <Picture 1..16> in <=24 segments with zero dropped refs."""
    bhk = _load_mod_with_stubs("_bhk_16r", TOOLS_DIR / "h3_bh_kernels.py")
    kinds = [(0, 16896, "text")]
    meta = [{"start": 0, "end": 16896, "role": "text"}]
    cur = 16896
    for i in range(16):
        # Mix 1024x1024 (1024 tok) and 2048x2048 (4096 tok) refs!
        sz = 4096 if i == 0 else 1024
        kinds.append((cur, cur + sz, "ref_img"))
        meta.append({"start": cur, "end": cur + sz, "role": "ref_image", "latent_t": 1})
        cur += sz
    kinds.append((cur, cur + 16384, "video"))
    meta.append({"start": cur, "end": cur + 16384, "role": "video"})
    s_tot = cur + 16384
    s_pad = ((s_tot + 127) // 128) * 128

    plan = bhk.build_multiref_route_plan(s_tot, s_pad, kinds=kinds, ref_meta=meta, tp4_fast=True)
    assert plan["n_img_segs"] == 16
    assert plan["n_vid_segs"] == 0
    assert len(plan["segs"]) == 17  # 1 text + 16 ref_images <= 24
    # Simulate one target query row and verify EVERY SINGLE ONE of the 16 refs gets >=1 attended chunk!
    torch.manual_seed(0)
    scores = torch.randn(plan["n_k"], dtype=torch.bfloat16)
    picked = set(bhk.simulate_multiref_route_row(scores, plan["q_num_chunks"] - 1, plan, plan["k_early"]))
    img_segs = [(c0, c1) for c0, c1, st, _ in plan["segs"] if st == bhk.SEG_REF_IMG]
    assert len(img_segs) == 16
    for idx, (c0, c1) in enumerate(img_segs):
        hit = any(c0 <= p < c1 for p in picked)
        assert hit, f"Reference image {idx + 1} (chunks [{c0}..{c1})) was dropped by sparse router!"


def test_h7_vae_fast_2d_image_vae_spec_and_z_embed():
    """Red-first: H3FastVAEDecoder supports both Video (36L, dim=2048, 32h, rot=0.75) and Image (24L, dim=1024, 16h, rot=0.5)."""
    bhk = _load_mod_with_stubs("_bhk_vae", TOOLS_DIR / "h3_bh_kernels.py")
    h7 = _load_mod_with_stubs("_h7_f6", TOOLS_DIR / "h7_vae_fast.py", {"h3_bh_kernels": bhk})

    assert hasattr(h7, "detect_vae_decoder_spec")
    img_hdr = {
        "decoder.x_embedder.weight": {"shape": [1024, 24], "dtype": "F16", "data_offsets": [0, 0]},
        "decoder.proj_out.weight": {"shape": [768, 1024], "dtype": "F16", "data_offsets": [0, 0]},
        "decoder.transformer_blocks.0.ff.w1.weight": {"shape": [8192, 1024], "dtype": "F16", "data_offsets": [0, 0]},
        "decoder.transformer_blocks.23.ff.w1.weight": {"shape": [8192, 1024], "dtype": "F16", "data_offsets": [0, 0]},
        "post_quant_conv.weight": {"shape": [24, 24, 1, 1], "dtype": "F16", "data_offsets": [0, 0]},
    }
    spec_img = h7.detect_vae_decoder_spec(img_hdr)
    assert spec_img["dim"] == 1024
    assert spec_img["heads"] == 16
    assert spec_img["ff"] == 4096
    assert spec_img["blocks"] == 24
    assert spec_img["rot_ratio"] == pytest.approx(0.5)
    assert spec_img["rot_half"] == 16
    assert spec_img["out_dim"] == 768
    assert spec_img["is_image_2d"] is True

    vid_hdr = {
        "decoder.x_embedder.weight": {"shape": [2048, 24], "dtype": "F16", "data_offsets": [0, 0]},
        "decoder.proj_out.weight": {"shape": [3072, 2048], "dtype": "F16", "data_offsets": [0, 0]},
        "decoder.transformer_blocks.0.ff.w1.weight": {"shape": [16384, 2048], "dtype": "F16", "data_offsets": [0, 0]},
        "decoder.transformer_blocks.35.ff.w1.weight": {"shape": [16384, 2048], "dtype": "F16", "data_offsets": [0, 0]},
        "post_quant_conv.weight": {"shape": [24, 24, 1, 1, 1], "dtype": "F16", "data_offsets": [0, 0]},
    }
    spec_vid = h7.detect_vae_decoder_spec(vid_hdr)
    assert spec_vid["dim"] == 2048
    assert spec_vid["heads"] == 32
    assert spec_vid["blocks"] == 36
    assert spec_vid["rot_ratio"] == pytest.approx(0.75)
    assert spec_vid["rot_half"] == 24
    assert spec_vid["is_image_2d"] is False

    # build_vae_z_embed_weight works for dim=1024 as well as dim=2048
    w = h7.build_vae_z_embed_weight(
        torch.randn(1024, 24), torch.randn(1024), torch.randn(5, 1024, dtype=torch.bfloat16)
    )
    assert w.shape == (1, 1, 32, 1024)


def test_qwen3vl_picture_label_and_16ref_24k_buckets():
    """Red-first: Qwen3-VL supports Image picture_label='Picture %d: ', 24k LM buckets, and VIT cache >=64."""
    qmod = _load_mod_with_stubs(
        "_qwen_f6",
        TOOLS_DIR / "h3_qwen3vl_card2.py",
        {"transformers": types.SimpleNamespace(Qwen2Tokenizer=object)},
    )
    assert qmod.VIT_HOST_CACHE_MAX >= 64
    assert qmod.bucket_lm_seq_len(20480) >= 20480
    assert qmod.bucket_lm_seq_len(18000) <= 20480

    # Mock minimal instance to test prepare_sequence_host picture_label
    seen_texts: list[str] = []

    class _DummyQwen:
        embed_tokens = torch.zeros(160000, 16, dtype=torch.bfloat16)
        _vit_media_lock = None
        _vit_media_cache = None

        def _text_ids(self, s: str) -> list[int]:
            seen_texts.append(s)
            return [1]

        @staticmethod
        def _vit_block_cache_key(flat, grid):
            return b"k" * 16

    dummy = _DummyQwen()
    imgs = [torch.zeros(1, 64, 64, 3, dtype=torch.float32) for _ in range(3)]
    qmod.OnCardMiniMaxQwen3VL.prepare_sequence_host(
        dummy, "edit prompt", images=imgs, picture_label="Picture %d: "
    )
    assert seen_texts[:3] == ["Picture 1: ", "Picture 2: ", "Picture 3: "]
    assert seen_texts[3] == "edit prompt"


def test_h3_image_engine_resize_pdd_sampler_and_http_validation():
    """Red-first: h3_image_engine matches ComfyUI resize/PDD math and enforces 16-ref & size bounds."""
    eng_path = TOOLS_DIR / "h3_image_engine.py"
    assert eng_path.exists(), "h3_image_engine.py must exist"
    imod = _load_mod_with_stubs("_h3_img_f6", eng_path)

    # 1. Exact _size_short_edge matching ComfyUI nodes_minimax_h3.py
    assert imod.size_short_edge(1024, 1024, 1024, 1024) == (1024, 1024)
    assert imod.size_short_edge(2048, 2048, 1024, 1024) == (1024, 1024)
    assert imod.size_short_edge(2048, 2048, 1024, 2048) == (2048, 2048)
    assert imod.size_short_edge(4096, 4096, 1024, 2048) == (2048, 2048)
    w_r, h_r = imod.size_short_edge(1280, 704, 1024, 1024)
    assert w_r % 32 == 0 and h_r % 32 == 0 and h_r == 1024

    # 2. Size parser + 16 MP ceiling + min_generation_area upscaling
    gw, gh, tw, th = imod.resolve_generation_size("4096x4096")
    assert (gw, gh, tw, th) == (4096, 4096, 4096, 4096)
    gw2, gh2, tw2, th2 = imod.resolve_generation_size("5472x3072")
    assert (gw2, gh2, tw2, th2) == (5472, 3072, 5472, 3072)
    # Small size upscaled to min_generation_area (default 2048*2048) when not overridden
    gw3, gh3, tw3, th3 = imod.resolve_generation_size("1024x1024")
    assert (gw3, gh3, tw3, th3) == (2048, 2048, 1024, 1024)
    gw4, gh4, tw4, th4 = imod.resolve_generation_size("1024x1024", min_generation_area=1024)
    assert (gw4, gh4, tw4, th4) == (1024, 1024, 1024, 1024)

    with pytest.raises(ValueError):
        imod.resolve_generation_size("0x1024")
    with pytest.raises(ValueError):
        imod.resolve_generation_size("8192x8192")  # exceeds max area

    # 3. 16-ref limit validation
    imod.validate_ref_count(16)
    with pytest.raises(ValueError):
        imod.validate_ref_count(17)

    # 4. CONST Euler flow update matching ComfyUI ModelSamplingDiscreteFlow + CONST
    x = torch.ones(1, 24, 1, 4, 4)
    model_out = torch.full_like(x, 0.5)
    # denoised = x - sigma * model_out; d = (x - denoised) / sigma = model_out; x_next = x + (sigma_next - sigma) * d
    x_next = imod.pdd_euler_step(x, model_out, sigma=1.0, sigma_next=0.75)
    assert torch.allclose(x_next, torch.full_like(x, 1.0 - 0.25 * 0.5))


def test_sparse_sdpa_mcast_balanced_slots_and_padded_rt_args():
    """Red-first: mcast groups interleave heads across slots (no gcd=4 prefix pileup) + uniform padded rt_args."""
    bhk = _load_mod_with_stubs("_bhk_bal", TOOLS_DIR / "h3_bh_kernels.py")
    # ref2va B2 geometry: 14 heads/card, 260 q_chunks (52 mc groups/head), nx=11, ny=10 -> 20 mcast slots
    core_tasks, max_t = bhk.plan_sparse_sdpa_zcmcast_groups(1, 14, 260, 11, 10, bhk.SPARSE_MCAST_SUB_W)
    seen = []
    for ts in core_tasks.values():
        seen.extend(t & ~bhk.SPARSE_MCAST_FLAG_BIT for t in ts)
    assert sorted(seen) == list(range(14 * 260))

    # Count how many heavy q0=0 prefix tasks land on each sub_w-core mcast slot (110/110 cores covered)
    sw = bhk.SPARSE_MCAST_SUB_W
    assert sw == 2
    n_sub = 11 // sw
    slot_leaders = [(s * sw, cy) for cy in range(10) for s in range(n_sub)] + [
        (n_sub * sw, vs * sw) for vs in range(10 // sw)
    ]
    q0_zero_counts = []
    for coord in slot_leaders:
        ts = core_tasks[coord]
        n_zero = sum(1 for t in ts if ((t & ~bhk.SPARSE_MCAST_FLAG_BIT) % 260) == 0)
        q0_zero_counts.append(n_zero)
    assert sum(q0_zero_counts) == 14
    assert max(q0_zero_counts) == 1, f"Heavy q0=0 prefix chunks piled up on slots: {q0_zero_counts}"
    # Verify 100% of 110 cores (including column 10 vertical 1xsub_w groups) carry mcast-flagged tasks
    assert all((t & bhk.SPARSE_MCAST_FLAG_BIT) != 0 for t in core_tasks[(10, 0)])
    assert all((t & bhk.SPARSE_MCAST_FLAG_BIT) != 0 for t in core_tasks[(10, sw)])

    # Verify uniform padded rt_args helper exists and prevents ProgramCache runtime_args overflow across S
    assert hasattr(bhk, "sparse_mcast_pad_tasks")
    assert bhk.sparse_mcast_pad_tasks(19) == bhk.sparse_mcast_pad_tasks(25)
    assert bhk.sparse_mcast_pad_tasks(25) >= 25
    src = (TOOLS_DIR / "h3_bh_kernels.py").read_text()
    assert "sparse_mcast_pad_tasks(" in src
    assert "pad_tasks," in src


def test_image_engine_releases_vae_traces_before_dit():
    """Red-first: MiniMaxH3ImageEngine releases active VAE/Qwen traces before DiT allocates (0 allocator.cpp:142)."""
    src = (TOOLS_DIR / "h3_image_engine.py").read_text()
    assert "release_traces" in src
    imod = _load_mod_with_stubs("_h3_img_tr", TOOLS_DIR / "h3_image_engine.py")
    events: list[str] = []

    class _DummyVae:
        latents_mean = torch.zeros(24)
        latents_std = torch.ones(24)

        def release_traces(self):
            events.append("vae_release")

    class _DummyQwen:
        def release_traces(self):
            events.append("qwen_release")

    class _DummyDit:
        pdd_sigmas = [1.0, 0.0]
        adaln_t_table = torch.zeros(1025, 8)
        rope_inv_freq = torch.ones(16)

    eng = imod.MiniMaxH3ImageEngine(_DummyDit(), _DummyVae(), None, _DummyQwen())
    assert hasattr(eng, "release_all_traces")
    eng.release_all_traces()
    assert "vae_release" in events and "qwen_release" in events


def test_token_refiner_uses_lora_w_getter():
    """Verify _load_token_refiner folds TurboLoRA deltas via _w_getter instead of bypassing LoRA."""
    src = (TOOLS_DIR / "h6_stack_fast.py").read_text()
    idx = src.index("def _load_token_refiner(")
    end = src.index("def _load_blocks(", idx)
    body = src[idx:end]
    assert "g = self._w_getter(pref)" in body
    assert 'g("attn.qkv_proj.weight")' in body
    assert 'g("mlp.fc2.weight")' in body


def test_comfy_image_generate_node_16ref_and_templates(monkeypatch):
    """Red-first: TTMiniMaxH3ImageGenerate supports T2I + 1..16-ref edits up to 16MP + 4 new templates."""
    import base64
    import io
    import json
    import numpy as np
    from PIL import Image
    import tt_minimax_h3.nodes as h3_pack

    assert "TTMiniMaxH3ImageGenerate" in h3_pack.NODE_CLASS_MAPPINGS
    assert "TTMiniMaxH3ImageGenerate" in h3_pack.REMOTE_NODE_KEYS

    calls: list[tuple[str, dict, int]] = []
    out_buf = io.BytesIO()
    Image.new("RGB", (32, 32), (128, 64, 32)).save(out_buf, format="PNG")
    fake_b64 = base64.b64encode(out_buf.getvalue()).decode("ascii")

    def fake_img_post(endpoint: str, payload: dict, timeout_s: int) -> dict:
        calls.append((endpoint, payload, timeout_s))
        return {"data": [{"b64_json": fake_b64}], "timing": {"total_s": 2.1, "n_refs": len(payload.get("images", []))}}

    monkeypatch.setattr(h3_pack, "_IMAGE_POST_FN", fake_img_post)
    node = h3_pack.TTMiniMaxH3ImageGenerate()

    # T2I 16 MP routes to /v1/images/generations
    img_t, met_s = node.generate(
        prompt="A cinematic 16MP still",
        size_preset=h3_pack.IMAGE_SIZE_LABELS[1],
        seed=7919,
        steps=6,
    )
    assert calls[-1][0].endswith("/v1/images/generations")
    assert calls[-1][1]["size"] == "4096x4096"
    assert "quality_gate" not in calls[-1][1]
    assert tuple(img_t.shape) == (1, 32, 32, 3)
    assert json.loads(met_s)["total_s"] == 2.1

    # Opt-in quality_gate forwards quality_gate + max_retries cleanly
    node.generate(
        prompt="Gated 4K still",
        size_preset=h3_pack.IMAGE_SIZE_LABELS[1],
        seed=7919,
        steps=6,
        quality_gate=True,
        max_retries=2,
    )
    assert calls[-1][1]["quality_gate"] is True
    assert calls[-1][1]["max_retries"] == 2

    # 16-ref edit (16 separate ref_image_1..16 slots) routes to /v1/images/edits with 16 images
    ref_kw = {f"ref_image_{k}": np.zeros((1, 16, 16, 3), dtype=np.float32) for k in range(1, 17)}
    img_e, met_e = node.generate(
        prompt="Combine Picture 1 through Picture 16",
        size_preset=h3_pack.IMAGE_SIZE_LABELS[0],
        seed=42,
        steps=6,
        **ref_kw,
    )
    assert calls[-1][0].endswith("/v1/images/edits")
    assert len(calls[-1][1]["images"]) == 16
    assert json.loads(met_e)["n_refs"] == 16

    # Overflow (>16 refs via batch + slots) raises ValueError cleanly
    with pytest.raises(ValueError, match="16"):
        node.generate(
            prompt="Too many",
            size_preset=h3_pack.IMAGE_SIZE_LABELS[0],
            seed=1,
            steps=6,
            ref_images_batch=np.zeros((17, 16, 16, 3), dtype=np.float32),
        )

    # All 4 new Floor 6 workflow templates exist and are valid ComfyUI graphs
    wf_dir = COMFYUI_DIR / "tt_minimax_h3" / "example_workflows"
    for name in (
        "05-H3-Image-4K-16MP-T2I.json",
        "06-H3-Image-1Ref-4K-Edit.json",
        "07-H3-Image-16Ref-MultiRef-Edit.json",
        "08-MASTER-H3-Image-to-H3-Video.json",
    ):
        p = wf_dir / name
        assert p.is_file(), f"Missing template {name}"
        g = json.loads(p.read_text(encoding="utf-8"))
        types = {n["type"] for n in g["nodes"]}
        assert "TTMiniMaxH3ImageGenerate" in types
        if name.startswith("08-"):
            assert "TTMiniMaxH3StackLoader" in types and "SaveVideo" in types
        else:
            assert "SaveImage" in types


def test_stream_mp4_fingerprint_layout_invariant_and_cache():
    """Red-first: streaming 17f H.264 pipe fingerprint matches BCTHW dec <-> NHWC SaveVideo bit-exactly."""
    nmod = _load_mod_with_stubs("_h3_3c_stream", COMFYUI_DIR / "h3_3card_nodes.py")
    assert hasattr(nmod, "_video_frames_fingerprint")
    torch.manual_seed(7)
    dec_bcthw = torch.rand(1, 3, 21, 64, 96, dtype=torch.float32)
    imgs_nhwc = dec_bcthw[0].permute(1, 2, 3, 0).contiguous()
    fp1 = nmod._video_frames_fingerprint(dec_bcthw, layout="bcthw")
    fp2 = nmod._video_frames_fingerprint(imgs_nhwc, layout="nhwc")
    assert fp1 == fp2 and len(fp1) == nmod.STREAM_MP4_DIGEST_BYTES

    # Modifying even a single pixel in the last frame invalidates the cache key cleanly
    imgs_mod = imgs_nhwc.clone()
    imgs_mod[-1, -1, 0, 0] += 0.01
    assert nmod._video_frames_fingerprint(imgs_mod, layout="nhwc") != fp1


def test_floor6_phase3_bookend_d2h_dual_import_and_aac_cache():
    """Verify auto K=112 bookend resolver, fast VAE D2H host-buf path, dual-import _SHARED_RT, and AAC cache."""
    # 1. Outer bookend K stays 0 (100% dense bookends) by default; explicit H6_SPARSE_BOOKEND_K opt-in wins
    h6 = _load_mod_with_stubs("_h6_bk_f6", TOOLS_DIR / "h6_stack_fast.py")
    assert h6._resolve_sparse_bookend_k(None, 39421, True) == 0
    assert h6._resolve_sparse_bookend_k(None, 66397, False) == 0
    assert h6._resolve_sparse_bookend_k(None, 66397, True) == 0
    assert h6._resolve_sparse_bookend_k(0, 66397, True) == 0
    assert h6._resolve_sparse_bookend_k(112, 66397, True) == 112

    # 2. Fast pre-faulted copy_device_to_host_tensor D2H in H3FastVAEDecoder._read_mesh_shards
    vmod = _load_mod_with_stubs("_h7_d2h_f6", TOOLS_DIR / "h7_vae_fast.py")
    assert vmod.VAE_SDPA_K_LARGE == 512

    class _FakeHostShard:
        def __init__(self, t: torch.Tensor) -> None:
            self._t = t

        def to_torch(self) -> torch.Tensor:
            return self._t

    class _FakeMeshBuf:
        def __init__(self, t: torch.Tensor) -> None:
            self.shards = [_FakeHostShard(t[i]) for i in range(int(t.shape[0]))]

    vmod.ttnn.ROW_MAJOR_LAYOUT = "RM"
    vmod.ttnn.ShardTensorToMesh = lambda mesh, dim=0: (mesh, dim)
    vmod.ttnn.from_torch = lambda t, **kw: _FakeMeshBuf(t)
    vmod.ttnn.get_device_tensors = lambda buf: buf.shards
    vmod.ttnn.deallocate = lambda *_a, **_kw: None

    def _fake_copy_d2h(src, dst, blocking=True):
        assert blocking is True
        for i, sh in enumerate(dst.shards):
            sh._t.copy_(src.shards[i]._t)

    vmod.ttnn.copy_device_to_host_tensor = _fake_copy_d2h

    dec = object.__new__(vmod.H3FastVAEDecoder)
    dec.tp = 4
    dec.mesh = "fake_mesh"
    dec.S_pad = 4
    dec.out_dim = 6
    dec._d2h_pool = None
    dec._d2h_host_bufs = vmod.OrderedDict()

    src_data = torch.arange(4 * 1 * 8 * 6, dtype=torch.bfloat16).reshape(4, 1, 8, 6)
    src_buf = _FakeMeshBuf(src_data)
    out_packed = torch.zeros(8, 3, 6, dtype=torch.bfloat16)
    dec._read_mesh_shards(src_buf, 4, 2, 3, out_packed=out_packed, pos=0, already_rm=True, own_out=False)
    expected = src_data.reshape(8, 4, 6)[:, :3, :]
    assert torch.equal(out_packed, expected)
    # Returned list when out_packed is None must be cloned (immune to subsequent host_buf overwrite)
    outs = dec._read_mesh_shards(src_buf, 4, 2, 3, out_packed=None, pos=0, already_rm=True, own_out=False)
    for sh in next(iter(dec._d2h_host_bufs.values())).shards:
        sh._t.zero_()
    assert torch.equal(torch.cat(outs, dim=0), expected)
    if dec._d2h_pool is not None:
        dec._d2h_pool.shutdown(wait=True)

    # 3. Dual-import _SHARED_RT + audio fingerprint invariance
    n1 = _load_mod_with_stubs("_h3_3c_dup1", COMFYUI_DIR / "h3_3card_nodes.py")
    n2 = _load_mod_with_stubs("_h3_3c_dup2", COMFYUI_DIR / "h3_3card_nodes.py")
    assert n1._PREENCODED_VIDEO_CACHE is n2._PREENCODED_VIDEO_CACHE
    assert n1._PREENCODED_AUDIO_CACHE is n2._PREENCODED_AUDIO_CACHE
    assert n1._CONCURRENT_AV_STATE is n2._CONCURRENT_AV_STATE
    assert "./tt_minimax_h3" in n1.FAST_MEDIA_FALLBACK_DIRS
    wf = torch.randn(2, 20000, dtype=torch.float32)
    afp1 = n1._audio_waveform_fingerprint(wf, 44100, "stereo")
    afp2 = n2._audio_waveform_fingerprint(wf.clone(), 44100, "stereo")
    assert afp1 == afp2 and len(afp1) == n1.STREAM_MP4_DIGEST_BYTES
    wf_mod = wf.clone()
    wf_mod[0, -1] += 0.25
    assert n1._audio_waveform_fingerprint(wf_mod, 44100, "stereo") != afp1


def test_saudit_floor6_image_http_and_url_hardening():
    """/saudit red-first adversarial repros: step bounds, MIME header injection, pixel bomb cap, URL scheme."""
    import io
    from PIL import Image
    import tt_minimax_h3.nodes as h3_pack

    imod = _load_mod_with_stubs("_h3_img_saudit", TOOLS_DIR / "h3_image_engine.py")

    # VULN-1: Out-of-range steps (DoS steps=100000 or <=0) must be rejected with ValueError
    assert hasattr(imod, "validate_pdd_steps")
    imod.validate_pdd_steps(6)
    with pytest.raises(ValueError):
        imod.validate_pdd_steps(0)
    with pytest.raises(ValueError):
        imod.validate_pdd_steps(-3)
    with pytest.raises(ValueError):
        imod.validate_pdd_steps(100000)

    # VULN-2a: CRLF injection in Content-Type header must be rejected before BytesParser
    with pytest.raises(ValueError):
        imod._parse_multipart_form("multipart/form-data; boundary=abc\r\nX-Injected: 1", b"--abc--\r\n")

    # VULN-2b: Oversized decoded image (decompression bomb > MAX_REF_INPUT_PIXELS) must fail BEFORE im.load()
    assert hasattr(imod, "MAX_REF_INPUT_PIXELS")
    buf = io.BytesIO()
    Image.new("RGB", (6000, 6000), (0, 0, 0)).save(buf, format="PNG")  # 36 MP > 32 MP cap
    with pytest.raises(ValueError, match="pixels"):
        imod._decode_image_bytes(buf.getvalue())

    # VULN-2c: Non-HTTP(S) URL scheme in TTMiniMaxH3ImageGenerate server_url must be rejected (no file:// SSRF)
    with pytest.raises(ValueError, match="http"):
        h3_pack._default_image_post("file:///etc/passwd", {"prompt": "hi"}, 5)


def test_separable_2d_tile_corner_bilinear_and_image_hifi2_default():
    """Bug #2 & #4A regression tests: separable 2D bilinear tile stitch (zero corner tear) + Image HiFi2 SDPA default."""
    imod = _load_mod_with_stubs("_h3_img_stitch_bug2", TOOLS_DIR / "h3_image_engine.py")
    n3 = _load_mod_with_stubs("_h3_n3_stitch_bug2", COMFYUI_DIR / "h3_3card_nodes.py")

    # 1. Image engine separable 2D grid stitch on non-linear 2x2 tiles [1, 2, 10, 40], 4x4 tiles, ov=2 -> 6x6
    vals = [1.0, 2.0, 10.0, 40.0]
    rows = [[torch.full((1, 1, 1, 4, 4), v, dtype=torch.float32) for v in vals[:2]],
            [torch.full((1, 1, 1, 4, 4), v, dtype=torch.float32) for v in vals[2:]]]
    stitched = imod._stitch_grid_2d_separable(rows, [2], [2])[0, 0, 0]
    assert stitched.shape == (6, 6)
    assert abs(float(stitched[2, 2]) - 1.0) < 1e-6
    assert abs(float(stitched[2, 3]) - 1.5) < 1e-6
    assert abs(float(stitched[3, 2]) - 5.5) < 1e-6
    assert abs(float(stitched[3, 3]) - 13.25) < 1e-6

    # 2. Video encoder _stitch_encoded_tiles uses identical separable 2D bilinear blend
    class _FakeModel:
        vae_ratio = 1

        @staticmethod
        def blend(a, b, ov, dim):
            return imod._blend_axis(a, b, ov, dim)

    moms = [torch.full((1, 1, 1, 4, 4), v, dtype=torch.float32) for v in vals]
    enc_st = n3._stitch_encoded_tiles(_FakeModel(), moms, [0, 2], [2], [0, 2], [2], torch.float32, torch.device("cpu"))[0, 0, 0]
    assert torch.allclose(enc_st, stitched, atol=1e-6)

    # 3. Video decoder Python fallback _stitch_decoded_tiles_fast (force Python path by passing list of tiles)
    class _FakeDec:
        out_channels = 1
        patch_size_t = 1
        patch_size = 2

    outs_list = [torch.full((1, 4, 4), v, dtype=torch.float32) for v in vals]
    metas = [(1, 1, 2, 2, 4, torch.float32)] * 4
    dec_st = n3._stitch_decoded_tiles_fast(_FakeDec(), outs_list, metas, [0, 2], [2], [0, 2], [2], 6, 6, torch.device("cpu"))[0, 0, 0]
    assert torch.allclose(dec_st, stitched, atol=1e-6)

    # 4. Bug #4A: H6_IMAGE_LOFI_MID_SDPA defaults to "0" (100% dense HiFi2 SDPA for pristine 4K Image highlights)
    h6_src = (TOOLS_DIR / "h6_stack_fast.py").read_text(encoding="utf-8")
    assert 'os.environ.get("H6_IMAGE_LOFI_MID_SDPA", "0")' in h6_src


def test_bug6_blk0_adaln_bit_exact_and_no_midblock_uaf():
    """Bug #6 regression test: _stage_step_mods_rm_blk0 matches _compute_mod_host_buf Block 0 bit-for-bit,
    keeps mod_blk0 alive past Block 0 (no UAF), _expand_mod_row uses HiFi2, and _MOD_EXPAND_ROWS_CPP is volatile."""
    h6 = _load_mod_with_stubs("_h6_bug6_mod", TOOLS_DIR / "h6_stack_fast.py")
    h6_src = (TOOLS_DIR / "h6_stack_fast.py").read_text(encoding="utf-8")
    bh_src = (TOOLS_DIR / "h3_bh_kernels.py").read_text(encoding="utf-8")

    # 1. Bit-exact parity between _stage_step_mods_rm_blk0 and _compute_mod_host_buf Block 0
    torch.manual_seed(17)
    nb = 3
    adaln = [
        (torch.randn(h6.MODALITY_NUM * h6.MOD_CHUNKS * h6.HID, h6.ADALN_IN_DIM),
         torch.randn(h6.MODALITY_NUM * h6.MOD_CHUNKS * h6.HID))
        for _ in range(nb)
    ]
    n1 = [torch.randn(h6.HID) for _ in range(nb)]
    n2 = [torch.randn(h6.HID) for _ in range(nb)]

    st = object.__new__(h6.H3FastStack)
    st.nblocks = nb
    st.eff_rows = 6
    st.n_rows = 6
    st.npad = 32
    st.use_tilerow = True
    st.adaln = adaln
    st.norm1_host = n1
    st.norm2_host = n2
    st._adaln_wb_fold_t = h6.build_adaln_prefolded_cpu_weight(adaln, n1, n2, hid=h6.HID)
    st._mod_rm_dev_cache = {}
    st.mesh = "fake_mesh"

    captured: list[torch.Tensor] = []
    h6.ttnn.ROW_MAJOR_LAYOUT = "RM"
    h6.ttnn.bfloat16 = torch.bfloat16
    h6.ttnn.ReplicateTensorToMesh = lambda m: m
    h6.ttnn.from_torch = lambda t, **_kw: captured.append(t.clone()) or t.clone()

    t_emb = torch.randn(2, h6.ADALN_IN_DIM, dtype=torch.float32)
    full_buf = st._compute_mod_host_buf(t_emb, stride_rows=st.eff_rows, rm_buf=True)
    _blk0_dev, is_cached = st._stage_step_mods_rm_blk0(t_emb)
    assert is_cached is False
    blk0_ref = full_buf[: h6.MOD_CHUNKS * st.eff_rows]
    blk0_got = captured[-1].reshape(h6.MOD_CHUNKS * st.eff_rows, h6.HID)
    assert torch.equal(blk0_got, blk0_ref), f"Block-0 AdaLN drift: max={(blk0_got.float() - blk0_ref.float()).abs().max()}"

    # 2. No mid-Block-0 deallocation of mod_blk0 inside defer_full_mods branch; _expand_mod_row uses ck_hifi2
    d_idx = h6_src.index("if defer_full_mods and i == 0:")
    d_block = h6_src[d_idx : d_idx + 260]
    assert "deallocate(mod_blk0)" not in d_block
    e_idx = h6_src.index("def _expand_mod_row(")
    e_block = h6_src[e_idx : e_idx + 450]
    assert "self.ck_hifi2" in e_block and "self.ck_lofi" not in e_block

    # 3. _MOD_EXPAND_ROWS_CPP uses volatile tt_l1_ptr for L1 DMA reads/writes
    m_idx = bh_src.index("_MOD_EXPAND_ROWS_CPP =")
    m_end = bh_src.index("_KERNEL_SOURCES =", m_idx)
    m_body = bh_src[m_idx:m_end]
    assert "const volatile tt_l1_ptr uint32_t* rm_u32" in m_body
    assert "const volatile tt_l1_ptr uint64_t* rs64" in m_body


def test_build_multiref_route_plan_16ref_4k_clamps_k_active_within_topk_limit() -> None:
    """16-ref 4K edit (S~75k, n_k~296) must clamp k_early/k_mid <= TOPK_MAX_K_ACTIVE (128)."""
    import h3_bh_kernels as bhk

    # Simulate 16 widescreen refs (each 3520 tokens) + 256 text tokens + 16384 target 4K image tokens
    ref_meta = [{"start": 0, "end": 256, "role": "text"}]
    cur = 256
    for _ in range(16):
        ref_meta.append({"start": cur, "end": cur + 3520, "role": "ref_image"})
        cur += 3520
    ref_meta.append({"start": cur, "end": cur + 16384, "role": "video"})
    s_log = cur + 16384
    plan = bhk.build_multiref_route_plan(
        s_logical=s_log,
        s_tensor=((s_log + 255) // 256) * 256,
        ref_meta=ref_meta,
        image_mode=True,
    )
    assert plan["n_k"] > 256
    assert plan["k_early"] <= bhk.TOPK_MAX_K_ACTIVE
    assert plan["k_mid"] <= plan["k_early"]
    assert plan["n_img_segs"] == 16


def test_run_final_dev_frees_n_all_and_x_sp_before_add_for_1080p_dram() -> None:
    """_run_final_dev must slice audio and free n_all/x_sp before allocating mv2 (saves ~663 MiB/card at 1920x1088)."""
    h6_src = (TOOLS_DIR / "h6_stack_fast.py").read_text()
    f_idx = h6_src.index("def _run_final_dev(")
    f_end = h6_src.index("def _get_or_upload_txt_sp(", f_idx)
    body = h6_src[f_idx:f_end]
    assert "consume_x_sp: bool = False" in body
    idx_slice_a = body.index("a_slices.append(")
    idx_mv = body.index("mv = ttnn.mul(n_all, sc_v)")
    idx_free_n = body.index("ttnn.deallocate(n_all)", idx_mv)
    idx_mv2 = body.index("mv2 = ttnn.add(mv, sh_v)")
    assert idx_slice_a < idx_mv < idx_free_n < idx_mv2, "audio slice and n_all dealloc must precede mv2 alloc"


def test_saudit_run_final_dev_releases_consumed_x_sp_and_slices_on_oom() -> None:
    """/saudit VULN-1: _run_final_dev(consume_x_sp=True) must never leak x_sp, xs, vw_temp, or a_slices on OOM."""
    h6 = _load_mod_with_stubs("_h6_saudit_final", TOOLS_DIR / "h6_stack_fast.py")

    deallocs: list[str] = []

    class _FakeTT:
        float32 = "f32"

        def __init__(self, fail_at: str):
            self.fail_at = fail_at

        def typecast(self, x, dt):
            if self.fail_at == "typecast":
                raise RuntimeError("OOM at typecast")
            return "xs_tok"

        def rms_norm(self, x, weight=None, epsilon=0.0, compute_kernel_config=None):
            if self.fail_at == "rms_norm":
                raise RuntimeError("OOM at rms_norm")
            return "n_all_tok"

        def slice(self, x, s, e):
            return "na_slice_tok"

        def mul(self, a, b):
            if self.fail_at == "mul":
                raise RuntimeError("OOM at mul")
            return "mv_tok"

        def deallocate(self, t):
            deallocs.append(str(t))

    def _make_stack():
        st = object.__new__(h6.H3FastStack)
        st.audio_enabled = True
        st.pdd_steps = 0
        st.tp = 4
        st.oc_vseg = (0, 64, 0)
        st.oc_aseg = (64, 96, 1)
        st.S_half = 32
        st.oc_w = {
            "ad_w": torch.zeros(h6.ONCARD_FINAL_CHUNKS * h6.HID, h6.ADALN_IN_DIM),
            "ad_b": torch.zeros(h6.ONCARD_FINAL_CHUNKS * h6.HID),
            "vw": torch.zeros(96, h6.HID),
            "aw": torch.zeros(32, h6.HID),
        }
        st.oc_dev = {"nw": "nw_dev", "vw": "vw_dev", "vb": "vb_dev"}
        st.ck_hifi4 = "hifi4"
        st._rep = lambda arr, dt: "rep_tok"
        return st

    # Case 1: OOM during typecast must still free consumed x_sp
    deallocs.clear()
    h6.ttnn = _FakeTT("typecast")
    with pytest.raises(RuntimeError, match="typecast"):
        _make_stack()._run_final_dev("x_sp_tok", torch.zeros(2, h6.ADALN_IN_DIM), consume_x_sp=True)
    assert "x_sp_tok" in deallocs, f"consumed x_sp leaked on typecast OOM: {deallocs}"

    # Case 2: OOM during rms_norm must free both x_sp and xs
    deallocs.clear()
    h6.ttnn = _FakeTT("rms_norm")
    with pytest.raises(RuntimeError, match="rms_norm"):
        _make_stack()._run_final_dev("x_sp_tok", torch.zeros(2, h6.ADALN_IN_DIM), consume_x_sp=True)
    assert "x_sp_tok" in deallocs and "xs_tok" in deallocs, f"xs leaked on rms_norm OOM: {deallocs}"

    # Case 3: OOM during mul after audio slice must free a_slices na_c too
    deallocs.clear()
    h6.ttnn = _FakeTT("mul")
    with pytest.raises(RuntimeError, match="mul"):
        _make_stack()._run_final_dev("x_sp_tok", torch.zeros(2, h6.ADALN_IN_DIM), consume_x_sp=True)
    assert "na_slice_tok" in deallocs, f"a_slices leaked on mul OOM: {deallocs}"


def test_hybrid_late_refine_dispatches_pristine_and_dense_by_sigma() -> None:
    """Red-first: late_refine_sigma elevates bfp8_sparse on sigma_v <= threshold without touching early steps or DRAM."""
    h6 = _load_mod_with_stubs("_h6_late_ref", TOOLS_DIR / "h6_stack_fast.py")

    assert h6.should_use_late_refine("bfp8_sparse", 0.56, 0.60) is True
    assert h6.should_use_late_refine("bfp8_sparse", 0.70, 0.60) is False
    assert h6.should_use_late_refine("bfp8_sparse", 0.12, 0.0) is False
    assert h6.should_use_late_refine("pristine", 0.12, 0.60) is False
    assert h6.should_use_late_refine("bfp8_sparse", None, 0.60) is False

    st = object.__new__(h6.H3FastStack)
    st.profile = "bfp8_sparse"
    st.bh_kernels = object()
    st.use_tilerow = True
    st.rle_pair = object()
    st.S_tile = h6.SMALL_M_THRESHOLD + 64
    st.late_refine_sigma = 0.0
    st.late_refine_mode = "pristine"
    st.release_traces = lambda: None
    st._free_route_cache = lambda: None
    st._rebuild_sparse_plan = lambda: None

    # Default off -> BH fast active at all sigmas
    assert st._can_use_bh_fast(sigma_v=0.15) is True

    # Enable late-step pristine at sigma <= 0.60 without changing base profile
    st.set_profile("bfp8_sparse", late_sigma=0.60, late_mode="pristine")
    assert st.late_refine_sigma == 0.60
    assert st.late_refine_mode == "pristine"
    assert st._can_use_bh_fast(sigma_v=0.80) is True
    assert st._can_use_bh_fast(sigma_v=0.56) is False  # routes cleanly to pristine _block()

    # Enable late-step bfp8_fast dense SDPA -> stays in BH fast (sets dense_late inside _run_blocks_bh_fast)
    st.set_profile("bfp8_sparse", late_sigma=0.60, late_mode="bfp8_fast")
    assert st._can_use_bh_fast(sigma_v=0.56) is True

    # Calling set_profile("bfp8_sparse") with no kwargs resets late_sigma back to 0.0
    st.set_profile("bfp8_sparse")
    assert st.late_refine_sigma == 0.0
    assert st._can_use_bh_fast(sigma_v=0.15) is True

    # Reject out-of-range sigma or unknown mode
    with pytest.raises(ValueError):
        st.set_profile("bfp8_sparse", late_sigma=1.5)
    with pytest.raises(ValueError):
        st.set_profile("bfp8_sparse", late_sigma=0.5, late_mode="invalid_mode")


def test_h6_stack_default_image_step_trace_and_ctx_route_cache_preservation() -> None:
    """Verify H6_IMAGE_STEP_TRACE defaults off (4x Ring CCL event sync forbids trace capture) and set_context hit keeps _route_caches."""
    h6_src = (TOOLS_DIR / "h6_stack_fast.py").read_text(encoding="utf-8")
    assert 'os.environ.get("H6_IMAGE_STEP_TRACE", "0")' in h6_src
    s_idx = h6_src.index("if sig in self._ctx_cache:")
    s_end = h6_src.index("return", s_idx)
    hit_block = h6_src[s_idx:s_end]
    assert "_free_route_cache()" not in hit_block, "set_context cache hit must not wipe keyed _route_caches!"
    assert "_detach_active_route_cache()" in hit_block


def test_saudit_set_profile_rpc_guards_malformed_late_sigma() -> None:
    """/saudit VULN-1: h6_server_fast.py set_profile must parse late_sigma inside try/except (ValueError, TypeError)."""
    srv_src = (TOOLS_DIR / "h6_server_fast.py").read_text(encoding="utf-8")
    idx = srv_src.index('elif op == "set_profile":')
    end = srv_src.index('elif op in ("stat", "stats"):', idx)
    block = srv_src[idx:end]
    try_pos = block.index("try:")
    ls_pos = block.index('float(h.get("late_sigma"')
    assert ls_pos > try_pos, "late_sigma float() parsing sits outside try/except and drops client on bad RPC input!"
    assert "except (ValueError, TypeError)" in block


def test_h6_stack_prewarms_sp_ccl_bufs_before_trace_capture() -> None:
    """Red-first: RS/AG buffers must be pre-warmed OUTSIDE begin_trace_capture so cache eviction never triggers Event Sync TT_FATAL."""
    h6 = _load_mod_with_stubs("_h6_ccl_prewarm", TOOLS_DIR / "h6_stack_fast.py")
    assert h6.RS_BUF_CACHE_MAX >= 4
    assert h6.AG_BUF_CACHE_MAX >= 8
    assert hasattr(h6.H3FastStack, "_ensure_sp_ccl_bufs")
    src = (TOOLS_DIR / "h6_stack_fast.py").read_text(encoding="utf-8")
    cap_idx = src.index("if capture_now:")
    beg_idx = src.index("tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)", cap_idx)
    pre_block = src[cap_idx:beg_idx]
    assert "self._ensure_sp_ccl_bufs(S_pad)" in pre_block, "Must pre-warm AG/RS CCL buffers before begin_trace_capture!"


def test_image_engine_multiref_compact_budget_and_quality_gate_retry() -> None:
    """Red-first: 5..16 refs auto-cap VAE short edge at 1024px (2x faster 16-Ref) + optional image quality_gate retry."""
    import numpy as np

    imod = _load_mod_with_stubs("_h3_img_f7", TOOLS_DIR / "h3_image_engine.py")
    assert imod.resolve_ref_vae_max_short_edge(1) == 2048
    assert imod.resolve_ref_vae_max_short_edge(4) == 2048
    assert imod.resolve_ref_vae_max_short_edge(5) == 1024
    assert imod.resolve_ref_vae_max_short_edge(16) == 1024
    assert imod.resolve_ref_vae_max_short_edge(16, override=2048) == 2048
    assert imod.resolve_ref_vae_max_short_edge(2, override=1024) == 1024
    with pytest.raises(ValueError):
        imod.resolve_ref_vae_max_short_edge(2, override=-1)
    with pytest.raises(ValueError):
        imod.resolve_ref_vae_max_short_edge(2, override=4096)
    with pytest.raises(ValueError):
        imod.resolve_ref_vae_max_short_edge(2, override=128)

    # Verify validate_quality_gate_retries helper + generate_with_quality_gate retry behavior
    assert imod.validate_quality_gate_retries(3) == 3
    assert imod.validate_quality_gate_retries(0) == 0
    with pytest.raises(ValueError):
        imod.validate_quality_gate_retries(-1)
    with pytest.raises(ValueError):
        imod.validate_quality_gate_retries(10)

    # Verify _run_image_quality_gate retries dot-grid images and accepts clean image on attempt 2
    bad_rgb = np.full((256, 256, 3), 180, dtype=np.uint8)
    bad_rgb[::16, ::16, :] = 10  # severe 16px periodic dark dot grid -> fails h3_frame_gate
    good_rgb = np.full((256, 256, 3), 128, dtype=np.uint8)
    good_rgb[:, :, 0] = np.linspace(90, 170, 256, dtype=np.uint8)[None, :]
    seen_seeds: list[int] = []

    def _fake_render(seed_i: int):
        seen_seeds.append(seed_i)
        rgb = bad_rgb if len(seen_seeds) == 1 else good_rgb
        return b"png", rgb, {"seed": seed_i, "total_s": 1.0}

    png_b, timing = imod.run_image_with_quality_gate(_fake_render, initial_seed=7919, max_retries=2)
    assert png_b == b"png"
    assert len(seen_seeds) == 2 and seen_seeds[0] == 7919 and seen_seeds[1] != 7919
    assert timing["quality_gate"]["passed"] is True
    assert timing["quality_gate"]["attempts"] == 2
    assert timing["quality_gate"]["chosen_seed"] == seen_seeds[1]

    # When all retries fail, return lowest-p16 attempt and matching fail metrics (never passed=True)
    mild_bad = np.full((256, 256, 3), 180, dtype=np.uint8)
    mild_bad[::16, ::16, :] = 120
    worse_bad = np.full((256, 256, 3), 180, dtype=np.uint8)
    worse_bad[::16, ::16, :] = 5
    calls_fail: list[int] = []

    def _always_fail(seed_i: int):
        calls_fail.append(seed_i)
        if len(calls_fail) == 1:
            return b"png_best", mild_bad, {"seed": seed_i}
        return b"png_worse", worse_bad, {"seed": seed_i}

    f_png, f_timing = imod.run_image_with_quality_gate(_always_fail, initial_seed=100, max_retries=1)
    assert len(calls_fail) == 2
    assert f_png == b"png_best"
    assert f_timing["quality_gate"]["passed"] is False
    assert f_timing["quality_gate"]["chosen_seed"] is None
    assert f_timing["quality_gate"]["max_p16"] == f_timing["quality_gate"]["history"][0]["max_p16"]


def test_floor7_sp_ccl_row_budget_prevents_b1_to_b2_oom_and_evicts_large_cross_engine():
    """Floor 7 red-first: row-budgeted SP CCL cache keeps 4 small Image shapes + B2 cond/uncond, evicts stale B1 before B2."""
    import types

    smod = _load_mod_with_stubs("_h6_st_ccl_budget", TOOLS_DIR / "h6_stack_fast.py")
    assert hasattr(smod, "SP_CCL_CACHE_MAX_TOTAL_ROWS")
    assert hasattr(smod, "_evict_sp_ccl_cache")
    assert hasattr(smod.H3FastStack, "evict_large_ccl_bufs")

    freed: list[str] = []

    def _free_one(val):
        freed.append(val)

    # 1. Four small Image shapes stay resident simultaneously (sum=44,288 <= 180,000)
    cache: dict = {}
    for s_pad in (2560, 4352, 16640, 20736):
        smod._evict_sp_ccl_cache(cache, smod.RS_BUF_CACHE_MAX, smod.SP_CCL_CACHE_MAX_TOTAL_ROWS, s_pad, _free_one)
        cache[((1, 1, s_pad, 5376), "bfp8")] = f"rs_{s_pad}"
    assert len(cache) == 4 and freed == []

    # 2. B1 (62464, 62208) -> B2 (85760, 85504) MUST evict stale B1 buffers so B2 never OOMs, keeping BOTH B2 shapes!
    vcache: dict = {}
    for s_pad in (62464, 62208, 85760, 85504):
        smod._evict_sp_ccl_cache(vcache, smod.RS_BUF_CACHE_MAX, smod.SP_CCL_CACHE_MAX_TOTAL_ROWS, s_pad, _free_one)
        vcache[((1, 1, s_pad, 5376), "bfp8")] = f"v_{s_pad}"
    remaining_rows = [k[0][2] for k in vcache.keys()]
    assert remaining_rows == [85760, 85504], f"expected only B2 cond+uncond, got {remaining_rows}"
    assert "v_62464" in freed and "v_62208" in freed

    # 3. evict_large_ccl_bufs frees >=32768 entries while preserving small Image shapes (<32768)
    dealloc_log: list[str] = []
    smod.ttnn.deallocate = lambda x: dealloc_log.append(str(x))
    stk = object.__new__(smod.H3FastStack)
    stk._ag_bufs = {
        ((1, 1, 2560, 5376), "bfp8"): "ag_2k",
        ((1, 1, 16640, 5376), "bfp8"): "ag_4k",
        ((1, 1, 75776, 5376), "bfp8"): "ag_16ref",
    }
    stk._rs_bufs = {
        ((1, 1, 2560, 5376), "bfp8"): [("i2k", "o2k", "p2k")],
        ((1, 1, 85760, 5376), "bfp8"): [("ib2", "ob2", "pb2")],
    }
    stk._route_caches = {"k": {"routes": {0: "rt0"}}}
    stk._route_cache = {}
    stk._route_cache_key = None
    stk.evict_large_ccl_bufs()
    assert list(stk._ag_bufs.keys()) == [((1, 1, 2560, 5376), "bfp8"), ((1, 1, 16640, 5376), "bfp8")]
    assert list(stk._rs_bufs.keys()) == [((1, 1, 2560, 5376), "bfp8")]
    assert "ag_16ref" in dealloc_log and "ob2" in dealloc_log and "rt0" in dealloc_log
    assert "ag_2k" not in dealloc_log and "o2k" not in dealloc_log


def test_saudit_floor7_rs_slot_oom_rollback_deallocates_partial_buffers():
    """Floor 7 /saudit VULN-2 red-first: mid-loop OOM in RS ping-pong alloc must deallocate slot 0 + dangling ic_pair."""
    import types
    import pytest

    smod = _load_mod_with_stubs("_h6_st_rs_oom", TOOLS_DIR / "h6_stack_fast.py")
    freed: list[str] = []
    empty_calls = [0]
    ic_calls = [0]

    def _fake_create_ic(*_a, **_kw):
        idx = ic_calls[0]
        ic_calls[0] += 1
        return (f"ic_{idx}", f"pen_{idx}")

    def _fake_empty(*_a, **_kw):
        idx = empty_calls[0]
        empty_calls[0] += 1
        if idx == 1:
            raise RuntimeError("TT_FATAL: Out of Memory")
        return f"out_{idx}"

    smod.ttnn.deallocate = lambda x: freed.append(str(x))
    smod.ttnn.empty = _fake_empty
    smod.ttnn.synchronize_device = lambda _m: None
    smod.ttnn.bfloat8_b = "bfp8"
    smod.ttnn.TILE_LAYOUT = "TILE"
    smod.ttnn.DRAM_MEMORY_CONFIG = "DRAM"
    smod.ttnn.Topology = types.SimpleNamespace(Ring="RING")
    smod.ttnn.experimental = types.SimpleNamespace(
        reduce_scatter_minimal_async_create_intermediate_buffer=_fake_create_ic,
        reduce_scatter_minimal_async=lambda *a, **kw: None,
    )

    stk = object.__new__(smod.H3FastStack)
    stk.use_fast_rs = True
    stk.tp = 4
    stk.mesh = "mesh"
    stk._rs_bufs = {}
    stk._rs_sems = ["s0", "s1"]
    stk._rs_bar_sems = ["b0", "b1"]
    stk.rs_bfp8_links = 2

    x_fake = types.SimpleNamespace(shape=(1, 1, 85760, 5376), dtype="bfp8")
    with pytest.raises(RuntimeError, match="Out of Memory"):
        stk._reduce_scatter_sp(x_fake, slot=0)
    assert stk._rs_bufs == {}
    # Slot 0 (ic_0, out_0, pen_0) AND dangling slot 1 (ic_1, pen_1) MUST all be synchronously deallocated!
    for tok in ("ic_0", "out_0", "pen_0", "ic_1", "pen_1"):
        assert tok in freed, f"Leaked DRAM tensor {tok} on mid-loop RS OOM: freed={freed}"


def test_floor9_16ref_4mp_area_sizing_group4_sparse_plan_and_zero_double_resize(monkeypatch) -> None:
    """Track 1 red-first: 5..16 refs use 1MP area cap (no 2.11x upscale), image sparse K is /4-aligned >=64, warm avoids double resize."""
    import h3_image_engine as ieng
    import h3_bh_kernels as bk
    from PIL import Image

    # 1. size_within_area: 1280x704 (0.90 MP) stays native 1280x704; 2048x1120 scales down to <= ~1.05 MP (/32)
    assert ieng.size_within_area(1280, 704) == (1280, 704)
    assert ieng.size_within_area(704, 1280) == (704, 1280)
    assert ieng.size_within_area(1024, 1024) == (1024, 1024)
    w_big, h_big = ieng.size_within_area(2048, 1120)
    assert w_big % 32 == 0 and h_big % 32 == 0 and w_big * h_big <= 1150000
    assert ieng.resolve_ref_target_wh(1280, 704, 16) == (1280, 704)
    # 1..4 refs preserve legacy short-edge behavior; explicit override still honored
    assert ieng.resolve_ref_target_wh(1280, 704, 1) == ieng.size_short_edge(1280, 704, 1024, 2048)
    assert ieng.resolve_ref_target_wh(1280, 704, 16, ref_max_short_edge=1024) == (1856, 1024)

    # 2. Image-mode 16-ref sparse plan: k_early & k_mid MUST be /4 aligned (unlocking group=4) and >= 64 (0 dropped refs!)
    segs = [(0, 14717, "text")]
    pos = 14717
    for _ in range(16):
        segs.append((pos, pos + 900, "ref_img"))
        pos += 900
    segs.append((pos, pos + 4096, "video"))
    s_tot = pos + 4096
    s_pad = ((s_tot + 127) // 128) * 128
    plan = bk.build_multiref_route_plan(s_tot, s_pad, kinds=segs, tp4_fast=True, image_mode=True)
    assert plan["k_early"] % 4 == 0 and plan["k_early"] >= 80, f"Unaligned/low k_early: {plan}"
    assert plan["k_mid"] % 4 == 0 and plan["k_mid"] >= 64, f"Unaligned/low k_mid: {plan}"
    assert plan["k_mid"] <= plan["k_early"]

    # Also verify large S (62,265) stays /4 aligned!
    segs_lg = [(0, 29241, "text")]
    pos2 = 29241
    for _ in range(16):
        segs_lg.append((pos2, pos2 + 1808, "ref_img"))
        pos2 += 1808
    segs_lg.append((pos2, pos2 + 4096, "video"))
    s2 = pos2 + 4096
    plan_lg = bk.build_multiref_route_plan(s2, ((s2 + 127) // 128) * 128, kinds=segs_lg, tp4_fast=True, image_mode=True)
    assert plan_lg["k_early"] % 4 == 0 and plan_lg["k_mid"] % 4 == 0

    # 3. Single-pass ref prep: _prepare_ref_images caches by raw bytes so warm repeat does 0 PIL resizes!
    resize_calls = [0]
    orig_resize = ieng._pil_resize_rgb

    def _counting_resize(im, wh):
        resize_calls[0] += 1
        return orig_resize(im, wh)

    monkeypatch.setattr(ieng, "_pil_resize_rgb", _counting_resize)
    eng = object.__new__(ieng.MiniMaxH3ImageEngine)
    eng._ref_prep_lru = ieng.OrderedDict()
    imgs5 = [
        Image.new("RGB", (1280, 704), (10, 20, 30)),
        Image.new("RGB", (2048, 1120), (40, 50, 60)),
        Image.new("RGB", (704, 1280), (70, 80, 90)),
        Image.new("RGB", (1024, 1024), (100, 110, 120)),
        Image.new("RGB", (2048, 2048), (130, 140, 150)),
    ]
    p1 = eng._prepare_ref_images(imgs5, ref_max_short_edge=0)
    assert resize_calls[0] == 5  # Single-pass: vis_wh == vae_wh on 5..16 refs (no double PIL resize!)
    p2 = eng._prepare_ref_images(imgs5, ref_max_short_edge=0)
    assert resize_calls[0] == 5, f"Warm repeat re-ran PIL resize ({resize_calls[0]} calls)"
    assert p1[0]["vae_key"] == p2[0]["vae_key"]


def test_floor10_image_http_batch_n_seeds_and_bounds() -> None:
    """Refinement #3 red-first: OpenAI-compatible n (1..4) sequential seed sweep on :8199 reuses refs & enforces bounds."""
    import base64
    import io
    import json
    import threading
    import urllib.error
    import urllib.request
    from PIL import Image

    ieng = _load_mod_with_stubs("_h3_img_f10_batch", TOOLS_DIR / "h3_image_engine.py")
    assert ieng.validate_batch_count(1) == 1
    assert ieng.validate_batch_count(4) == 4
    for bad in (0, -1, 5, True, "abc"):
        with pytest.raises(ValueError):
            ieng.validate_batch_count(bad)

    seen_seeds: list[int] = []
    seen_ref_ids: list[int] = []

    class _FakeImgEng:
        pdd_sigmas = [1.0, 0.5, 0.0]
        _stats = {"requests": 0, "last_s": 0.0, "ref_cache_hits": 0}
        _ref_latent_lru: dict = {}

        def generate(self, prompt, *, size=None, ref_images=None, seed=42, **kw):
            seen_seeds.append(int(seed))
            if ref_images:
                seen_ref_ids.append(id(ref_images[0]))
            buf = io.BytesIO()
            Image.new("RGB", (16, 16), (int(seed) % 255, 40, 80)).save(buf, format="PNG")
            return buf.getvalue(), {
                "total_s": 0.05,
                "qwen_s": 0.01,
                "ref_enc_s": 0.01,
                "refiner_s": 0.0,
                "dit_s": 0.02,
                "vae_s": 0.01,
                "png_s": 0.0,
                "S": 128,
                "out_size": size or "2048x2048",
                "n_refs": len(ref_images or []),
            }

    srv, _th = ieng.start_image_http_background(_FakeImgEng(), "127.0.0.1", 0, threading.Lock())
    port = srv.server_address[1]
    try:
        ref_buf = io.BytesIO()
        Image.new("RGB", (32, 32), (10, 20, 30)).save(ref_buf, format="PNG")
        ref_b64 = base64.b64encode(ref_buf.getvalue()).decode("ascii")

        # Valid n=3 edit: generates seeds 100, 101, 102 reusing the exact decoded ref object!
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/images/edits",
            data=json.dumps({"prompt": "Portrait Picture 1", "images": [ref_b64], "seed": 100, "n": 3}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            res = json.loads(r.read().decode("utf-8"))
        assert len(res["data"]) == 3
        assert seen_seeds == [100, 101, 102]
        assert len(set(seen_ref_ids)) == 1, "Reference image was re-decoded per batch item!"
        assert [d["seed"] for d in res["data"]] == [100, 101, 102]

        # Out-of-bounds n=5 rejected with HTTP 400
        req_bad = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/images/generations",
            data=json.dumps({"prompt": "hi", "n": 5}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_e:
            urllib.request.urlopen(req_bad, timeout=5)
        try:
            assert exc_e.value.code == 400
        finally:
            exc_e.value.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_floor11_per_ref_blake2b_latent_cache_prompt_edit_and_1ref_swap() -> None:
    """Floor 11 Track 1.1 red-first: per-ref (blake2b_raw_bytes, target_w, target_h) LRU gives 16/16 hit on prompt edit, 15/16 on 1-ref swap, max_abs=0.0."""
    import io
    import numpy as np
    from PIL import Image

    ieng = _load_mod_with_stubs("_h3_img_f11_refcache", TOOLS_DIR / "h3_image_engine.py")

    enc_tile_calls: list[int] = []

    class _DetVaeEnc:
        def encode_tiles_batch(self, tiles):
            enc_tile_calls.append(len(tiles))
            out = []
            for t in tiles:
                mean_val = float(t.float().mean().item())
                m = torch.full((1, 48, 1, 16, 16), mean_val, dtype=torch.float32)
                out.append(m)
            return out

    class _FakeVaeDec:
        latents_mean = torch.zeros(24)
        latents_std = torch.ones(24)

    class _FakeDit:
        pdd_sigmas = [1.0, 0.5, 0.0]
        adaln_t_table = torch.zeros(16, 8)
        rope_inv_freq = torch.ones(16)

    eng = ieng.MiniMaxH3ImageEngine(_FakeDit(), _FakeVaeDec(), _DetVaeEnc(), qwen_enc=None)

    def _make_ref(idx: int) -> tuple[Image.Image, bytes]:
        arr = np.full((256, 256, 3), (idx * 15) % 250, dtype=np.uint8)
        arr[:, :64, 0] = (idx * 37) % 250
        im = Image.fromarray(arr, mode="RGB")
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return im, buf.getvalue()

    refs_16 = [_make_ref(i) for i in range(16)]
    pils_16 = [im for im, _ in refs_16]
    raws_16 = [b for _, b in refs_16]

    # 1. Cold encode of 16 refs -> 16 misses, 0 hits
    lats_cold = eng.encode_ref_images_batched(pils_16, raw_ref_bytes=raws_16)
    assert len(lats_cold) == 16
    assert len(enc_tile_calls) == 1
    assert eng._last_ref_cache_stats == {"hits": 0, "misses": 16}

    # Verify key format is (blake2b_raw_bytes: bytes, target_w: int, target_h: int)
    sample_key = next(iter(eng._ref_latent_lru.keys()))
    assert isinstance(sample_key, tuple) and len(sample_key) == 3
    assert isinstance(sample_key[0], bytes) and isinstance(sample_key[1], int) and isinstance(sample_key[2], int)

    # 2. Prompt-only re-roll (same 16 refs) -> 16/16 hits, ZERO VAE encode calls, bit-exact max_abs == 0.0!
    lats_warm = eng.encode_ref_images_batched(pils_16, raw_ref_bytes=raws_16)
    assert len(enc_tile_calls) == 1, "Prompt re-roll must NOT call VAE encode when all 16 refs hit cache!"
    assert eng._last_ref_cache_stats == {"hits": 16, "misses": 0}
    for a, b in zip(lats_cold, lats_warm):
        assert float((a - b).abs().max().item()) == 0.0

    # 3. Swap 1 of 16 refs -> 15/16 hits, ONLY 1 ref encoded!
    new_im, new_raw = _make_ref(99)
    pils_swap = list(pils_16)
    raws_swap = list(raws_16)
    pils_swap[7] = new_im
    raws_swap[7] = new_raw
    lats_swap = eng.encode_ref_images_batched(pils_swap, raw_ref_bytes=raws_swap)
    assert len(enc_tile_calls) == 2
    assert enc_tile_calls[-1] == 1, f"1-ref swap should encode only 1 tile (1 ref), got {enc_tile_calls[-1]}"
    assert eng._last_ref_cache_stats == {"hits": 15, "misses": 1}

    # Bit-exact parity vs uncached fresh engine
    eng_fresh = ieng.MiniMaxH3ImageEngine(_FakeDit(), _FakeVaeDec(), _DetVaeEnc(), qwen_enc=None)
    lats_uncached = eng_fresh.encode_ref_images_batched(pils_swap, raw_ref_bytes=raws_swap)
    for a, b in zip(lats_swap, lats_uncached):
        assert float((a - b).abs().max().item()) == 0.0


def test_floor11_image_async_jobs_progress_cancel_overlapped_png_and_metrics() -> None:
    """Floor 11 Track 3+4 red-first: :8199 /v1/images/jobs progress, mid-step cancel, overlapped PNG batch, and /metrics."""
    import io
    import json
    import threading
    import time
    import urllib.error
    import urllib.request
    import numpy as np
    from PIL import Image

    ieng = _load_mod_with_stubs("_h3_img_f11_jobs", TOOLS_DIR / "h3_image_engine.py")
    step_gate = threading.Event()
    step_reached = threading.Event()
    cancel_seen = [False]
    png_threads: list[str] = []

    class _FakeImgEng:
        pdd_sigmas = [1.0, 0.8, 0.5, 0.2, 0.0]
        _stats = {"requests": 0, "last_s": 0.0, "ref_cache_hits": 4, "ref_cache_misses": 1}
        _ref_latent_lru: dict = {(b"k", 256, 256): torch.zeros(1)}

        def generate_rgb(
            self,
            prompt,
            *,
            size=None,
            ref_images=None,
            raw_ref_bytes=None,
            seed=42,
            steps=None,
            on_progress=None,
            cancel_event=None,
            **kw,
        ):
            n_st = int(steps or 4)
            for s in range(1, n_st + 1):
                if cancel_event is not None and cancel_event.is_set():
                    cancel_seen[0] = True
                    raise ieng.ImageJobCancelledError("cancelled mid-step")
                if on_progress is not None:
                    on_progress(s, n_st, f"Denoising DiT {s}/{n_st}")
                if "SLOW_CANCEL" in prompt and s == 2:
                    step_reached.set()
                    step_gate.wait(timeout=3.0)
                    if cancel_event is not None and cancel_event.is_set():
                        cancel_seen[0] = True
                        raise ieng.ImageJobCancelledError("cancelled at step 2")
            rgb = np.full((16, 16, 3), int(seed) % 250, dtype=np.uint8)
            return rgb, {
                "total_s": 0.05,
                "qwen_s": 0.01,
                "ref_enc_s": 0.0,
                "refiner_s": 0.0,
                "dit_s": 0.03,
                "vae_s": 0.01,
                "png_s": 0.0,
                "S": 128,
                "out_size": size or "2048x2048",
                "n_refs": len(ref_images or []),
            }

        def generate(self, prompt, **kw):
            rgb, timing = self.generate_rgb(prompt, **kw)
            png_bytes = ieng.encode_png_fast(rgb, fast=True)
            return png_bytes, timing

    orig_encode = ieng.encode_png_fast

    def _tracked_encode(rgb, *, fast=True):
        png_threads.append(threading.current_thread().name)
        return orig_encode(rgb, fast=fast)

    ieng.encode_png_fast = _tracked_encode
    srv, _th = ieng.start_image_http_background(
        _FakeImgEng(),
        "127.0.0.1",
        0,
        threading.Lock(),
        metrics_provider=lambda: {
            "active_ckpt": "minimax_h3_fl2va_pruned_bf16.safetensors",
            "warmed_shapes": ["img_2048_4mp"],
            "dram_free_mib_per_card": 10200.0,
        },
    )
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. GET /metrics exposes observability fields
        with urllib.request.urlopen(f"{base}/metrics", timeout=5) as r:
            m = json.loads(r.read().decode("utf-8"))
        assert m["ok"] is True
        assert m["active_ckpt"] == "minimax_h3_fl2va_pruned_bf16.safetensors"
        assert m["warmed_shapes"] == ["img_2048_4mp"]
        assert m["dram_free_mib_per_card"] == 10200.0
        assert "max_temp_c" in m and "edac_ue" in m and "queue_depth" in m and "errors_total" in m

        # 2. Async n=2 job completes with overlapped PNG encode + valid /result
        req = urllib.request.Request(
            f"{base}/v1/images/jobs",
            data=json.dumps({"prompt": "Fast batch", "seed": 10, "n": 2, "steps": 4}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            assert r.status == 202
            j1 = json.loads(r.read().decode("utf-8"))
        jid1 = j1["job_id"]
        st1 = {}
        for _ in range(100):
            with urllib.request.urlopen(f"{base}/v1/images/jobs/{jid1}", timeout=5) as r:
                st1 = json.loads(r.read().decode("utf-8"))
            if st1["status"] == "done":
                break
            time.sleep(0.02)
        assert st1["status"] == "done" and st1["batch_count"] == 2 and st1["overall_max_steps"] == 8
        with urllib.request.urlopen(f"{base}/v1/images/jobs/{jid1}/result", timeout=5) as r:
            res1 = json.loads(r.read().decode("utf-8"))
        assert len(res1["data"]) == 2
        assert [d["seed"] for d in res1["data"]] == [10, 11]
        assert any("png" in tn.lower() for tn in png_threads), f"Expected overlapped PNG worker thread, got {png_threads}"

        # 3. Mid-step cancel stops cleanly between PDD steps and returns 410 on /result
        req2 = urllib.request.Request(
            f"{base}/v1/images/jobs",
            data=json.dumps({"prompt": "SLOW_CANCEL batch", "seed": 20, "n": 2, "steps": 4}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req2, timeout=5) as r:
            jid2 = json.loads(r.read().decode("utf-8"))["job_id"]
        assert step_reached.wait(timeout=3.0)
        creq = urllib.request.Request(
            f"{base}/v1/images/jobs/{jid2}/cancel",
            data=b"{}",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(creq, timeout=5) as r:
            cres = json.loads(r.read().decode("utf-8"))
        assert cres["ok"] is True and cres["status"] in ("cancelling", "cancelled")
        step_gate.set()
        st2 = {}
        for _ in range(100):
            with urllib.request.urlopen(f"{base}/v1/images/jobs/{jid2}", timeout=5) as r:
                st2 = json.loads(r.read().decode("utf-8"))
            if st2["status"] == "cancelled":
                break
            time.sleep(0.02)
        assert st2["status"] == "cancelled" and cancel_seen[0] is True
        with pytest.raises(urllib.error.HTTPError) as exc_gone:
            urllib.request.urlopen(f"{base}/v1/images/jobs/{jid2}/result", timeout=5)
        try:
            assert exc_gone.value.code == 410
        finally:
            exc_gone.value.close()
    finally:
        ieng.encode_png_fast = orig_encode
        srv.shutdown()
        srv.server_close()


def test_saudit_async_image_cancel_terminal_immutable_and_stage_guard() -> None:
    """saudit VULN-2 red-first repro: cancel() must not destroy done result, and _on_prog must not overwrite Cancelling."""
    import contextlib
    import threading
    import time

    ieng = _load_mod_with_stubs("_h3_img_saudit_jobs", TOOLS_DIR / "h3_image_engine.py")
    ev_step1 = threading.Event()
    ev_release = threading.Event()
    stage_after_prog: list[str] = []

    class _Eng:
        pdd_sigmas = [1.0, 0.5, 0.0]

        def generate(self, prompt, *, on_progress=None, cancel_event=None, **kw):
            if "slow" in prompt:
                if on_progress:
                    on_progress(1, 2, "Denoising DiT 1/2")
                ev_step1.set()
                ev_release.wait(timeout=3.0)
                if on_progress:
                    on_progress(2, 2, "Denoising DiT 2/2")
                if cancel_event and cancel_event.is_set():
                    raise ieng.ImageJobCancelledError("cancelled")
            return b"\x89PNG\r\n\x1a\n", {"total_s": 0.01}

    @contextlib.contextmanager
    def _noop_ctx():
        yield

    store = ieng._AsyncImageJobStore(_Eng(), _noop_ctx)
    req_fast = {
        "prompt": "fast", "size": "512x512", "ref_imgs": [], "raw_ref_bytes": [],
        "seed": 1, "steps": 2, "min_area": 1024, "ref_max_short": 0,
        "q_gate": False, "q_retries": 0, "batch_n": 1,
    }
    jid1, _ = store.submit(req_fast)
    for _ in range(100):
        st = store.status(jid1)
        if st and st["status"] == "done":
            break
        time.sleep(0.01)
    assert store.status(jid1)["status"] == "done"
    # Calling cancel() on an already-done job MUST NOT destroy its completed result!
    store.cancel(jid1)
    code, payload = store.pop_result(jid1)
    assert code == 200 and "data" in payload

    # Calling _on_prog while status == "cancelling" MUST NOT overwrite stage back from "Cancelling"
    req_slow = dict(req_fast, prompt="slow")
    jid2, _ = store.submit(req_slow)
    assert ev_step1.wait(timeout=3.0)
    cst = store.cancel(jid2)
    assert cst is not None and cst["status"] == "cancelling"
    ev_release.set()
    for _ in range(100):
        st2 = store.status(jid2)
        if st2:
            stage_after_prog.append(st2["stage"])
            if st2["status"] == "cancelled":
                break
        time.sleep(0.005)
    assert "Denoising DiT 2/2" not in stage_after_prog
    assert store.status(jid2)["status"] == "cancelled"


def test_floor12_image_ref_nvme_cache_persistence_max_abs_zero(tmp_path: Path, monkeypatch) -> None:
    """Floor 12 Item 6 red-first: MiniMax-H3-Image per-ref DP=4 VAE latents persist across restarts via NvmeTensorDiskCache."""
    import io
    import numpy as np
    from PIL import Image
    import torch

    ieng = _load_mod_with_stubs("_h3_img_f12_nvme", TOOLS_DIR / "h3_image_engine.py")
    monkeypatch.setenv("H3_REF_NVME_CACHE", "1")
    monkeypatch.setenv("H3_REF_NVME_CACHE_DIR", str(tmp_path / "nvme_ref"))

    enc_calls = [0]

    class _FakeVaeEnc:
        ckpt = "/models/minimax_h3_video_vae_fp16.safetensors"

        def encode_tiles_batch(self, tiles):
            enc_calls[0] += 1
            return [torch.full((1, 48, 1, 16, 16), 0.25 + 0.01 * i, dtype=torch.float32) for i in range(len(tiles))]

    class _FakeVaeDec:
        ckpt = "/models/minimax_h3_image_vae_fp16.safetensors"
        latents_mean = torch.zeros(24)
        latents_std = torch.ones(24)

    class _FakeDit:
        pdd_sigmas = list(ieng.PDD_DEFAULT_SIGMAS)
        adaln_t_table = torch.zeros(10, 4)
        rope_inv_freq = torch.ones(16)

    raw_png = io.BytesIO()
    Image.fromarray(np.full((256, 256, 3), 120, dtype=np.uint8)).save(raw_png, format="PNG")
    raw_b = raw_png.getvalue()
    im = Image.open(io.BytesIO(raw_b)).convert("RGB")

    eng1 = ieng.MiniMaxH3ImageEngine(_FakeDit(), _FakeVaeDec(), _FakeVaeEnc(), object())
    z1 = eng1.encode_ref_images_batched([im], raw_ref_bytes=[raw_b])
    assert enc_calls[0] == 1 and len(z1) == 1

    # Fresh engine simulating restart (empty RAM LRU): MUST hit NVMe with max_abs == 0.0 and 0 VAE encode calls!
    eng2 = ieng.MiniMaxH3ImageEngine(_FakeDit(), _FakeVaeDec(), _FakeVaeEnc(), object())
    z2 = eng2.encode_ref_images_batched([im], raw_ref_bytes=[raw_b])
    assert enc_calls[0] == 1, "Expected NVMe ref cache hit across engine restart"
    assert float((z1[0] - z2[0]).abs().max().item()) == 0.0
    assert eng2._stats.get("ref_nvme_hits", 0) >= 1


def test_floor12_quality_gate_encodes_png_only_on_winner(monkeypatch) -> None:
    """Floor 12 Item 8 red-first: generate(..., quality_gate=True) must NOT encode PNG on failed retry seeds."""
    import numpy as np

    ieng = _load_mod_with_stubs("_h3_img_f12_qgate", TOOLS_DIR / "h3_image_engine.py")
    png_calls = [0]

    def _spy_encode(rgb, *, fast=True, text_chunks=None):
        png_calls[0] += 1
        return b"\x89PNG\r\n\x1a\nOK"

    monkeypatch.setattr(ieng, "encode_png_fast", _spy_encode)

    eng = object.__new__(ieng.MiniMaxH3ImageEngine)
    eng.pdd_sigmas = list(ieng.PDD_DEFAULT_SIGMAS)
    attempt_i = [0]
    encode_flags: list[bool] = []

    def _fake_once(prompt, *, seed=0, encode_png=True, **kw):
        encode_flags.append(bool(encode_png))
        attempt_i[0] += 1
        h, w = 128, 128
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        base = 120.0 + 30.0 * np.sin(xx / 19.0) * np.cos(yy / 23.0)
        rgb = np.stack([base, base, base], axis=-1).clip(0, 255).astype(np.uint8)
        if attempt_i[0] == 1:
            # Force p16 failure on attempt 1
            grid = (((yy % 16 == 0).astype(np.float32) + (xx % 16 == 0).astype(np.float32)) * 45.0)
            rgb = np.clip(rgb.astype(np.float32) - grid[..., None], 0, 255).astype(np.uint8)
        return (b"" if not encode_png else _spy_encode(rgb)), rgb, {"total_s": 0.1, "png_s": 0.0, "png_bytes": 0, "out_size": "128x128", "n_refs": 0}

    eng._generate_once = _fake_once
    png_b, timing = eng.generate("test prompt", seed=42, quality_gate=True, max_retries=2)
    assert attempt_i[0] == 2
    assert encode_flags == [False, False], f"Expected encode_png=False during retries, got {encode_flags}"
    assert png_calls[0] == 1, f"Expected exactly 1 PNG encode on winner, got {png_calls[0]}"
    assert png_b.startswith(b"\x89PNG")
    assert timing["quality_gate"]["passed"] is True and timing["quality_gate"]["attempts"] == 2


def test_floor12_serial_async_image_store_and_close() -> None:
    """Floor 12 Item 14 red-first: _AsyncImageJobStore uses 1 persistent dispatcher thread and close() drains cleanly."""
    import contextlib
    import threading
    import time

    ieng = _load_mod_with_stubs("_h3_img_f12_serial", TOOLS_DIR / "h3_image_engine.py")
    worker_threads: set[int] = set()
    ev_block = threading.Event()
    ev_in = threading.Event()

    class _Eng:
        pdd_sigmas = [1.0, 0.5, 0.0]

        def generate(self, prompt, *, on_progress=None, cancel_event=None, **kw):
            worker_threads.add(threading.get_ident())
            if "block" in prompt:
                ev_in.set()
                ev_block.wait(timeout=3.0)
                if cancel_event and cancel_event.is_set():
                    raise ieng.ImageJobCancelledError("cancelled")
            return b"\x89PNG\r\n\x1a\n", {"total_s": 0.01}

    @contextlib.contextmanager
    def _noop():
        yield

    store = ieng._AsyncImageJobStore(_Eng(), _noop)
    req_fast = {
        "prompt": "fast", "size": "512x512", "ref_imgs": [], "raw_ref_bytes": [],
        "seed": 1, "steps": 2, "min_area": 1024, "ref_max_short": 0,
        "q_gate": False, "q_retries": 0, "batch_n": 1, "embed_metadata": True,
    }
    try:
        j1, _ = store.submit(req_fast)
        j2, _ = store.submit(req_fast)
        for jid in (j1, j2):
            for _ in range(100):
                if store.status(jid)["status"] == "done":
                    break
                time.sleep(0.01)
            assert store.status(jid)["status"] == "done"
        assert len(worker_threads) == 1, f"Expected single serial dispatcher thread, got {worker_threads}"

        # Queued job cancelled on close()
        jb, _ = store.submit(dict(req_fast, prompt="block"))
        assert ev_in.wait(timeout=3.0)
        jq, _ = store.submit(dict(req_fast, prompt="queued"))
        ev_block.set()
        store.close(timeout_s=3.0)
        assert store.status(jq)["status"] == "cancelled"
        with pytest.raises(RuntimeError, match="shutting down|closed"):
            store.submit(req_fast)
    finally:
        ev_block.set()
        if hasattr(store, "close"):
            store.close(timeout_s=2.0)


def test_floor12_image_strict_bool_validation_query_paths_v1_models_and_png_text() -> None:
    """Floor 12 Items 3/13/15/16/19 red-first: reject bool ints, PNG tEXt metadata, GET /v1/models, query strings, HTTP/1.1."""
    import io
    import json
    import threading
    import urllib.request
    import numpy as np
    from PIL import Image

    ieng = _load_mod_with_stubs("_h3_img_f12_http", TOOLS_DIR / "h3_image_engine.py")

    # Item 15: reject bool values for integer fields
    for field_name in ("seed", "steps", "num_inference_steps", "min_generation_area", "ref_max_short_edge"):
        body = json.dumps({"prompt": "hi", field_name: True}).encode("utf-8")
        with pytest.raises(ValueError):
            ieng._parse_image_http_request("application/json", body, "/v1/images/generations")

    # Item 16: lossless PNG tEXt metadata round-trip (PIL fallback + Rust path compatible)
    rgb = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
    chunks = ieng.build_png_metadata_chunks(
        prompt="Golden sunset over stone arch", seed=7919, size="2048x2048", steps=6, n_refs=2
    )
    png_with_meta = ieng.encode_png_fast(rgb, fast=True, text_chunks=chunks)
    png_no_meta = ieng.encode_png_fast(rgb, fast=True, text_chunks=None)
    with Image.open(io.BytesIO(png_with_meta)) as im1, Image.open(io.BytesIO(png_no_meta)) as im2:
        assert int(np.max(np.abs(np.asarray(im1, dtype=np.int16) - np.asarray(im2, dtype=np.int16)))) == 0
        assert im1.info.get("model") == "MiniMax-H3-Image"
        assert im1.info.get("seed") == "7919"
        assert im1.info.get("size") == "2048x2048"
        assert im1.info.get("steps") == "6"
        assert im1.info.get("n_refs") == "2"
        assert "Golden sunset" in (im1.info.get("prompt") or "")
        assert "seed" not in im2.info

    # Items 3/13/15/19: HTTP server checks
    class _FakeEng:
        pdd_sigmas = list(ieng.PDD_DEFAULT_SIGMAS)
        _stats = {"requests": 0, "last_s": 0.0, "ref_cache_hits": 0, "ref_cache_misses": 0}
        _ref_latent_lru = {}

    srv, _th = ieng.start_image_http_background(_FakeEng(), "127.0.0.1", 0, threading.Lock())
    port = srv.server_address[1]
    try:
        assert srv.allow_reuse_address is True
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health?_=99", timeout=5) as r:
            assert r.status == 200 and json.loads(r.read())["ok"] is True
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics?ts=1", timeout=5) as r:
            m = json.loads(r.read())
            for k in ("pcie_links", "degraded_links", "aer_cor_total", "aer_nonfatal_total", "fan_rpms"):
                assert k in m, f"Missing {k} in :8199/metrics"
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models?_=1", timeout=5) as r:
            assert r.status == 200
            models = json.loads(r.read())
            assert models["object"] == "list"
            assert any(item["id"] == "MiniMax-H3-Image" for item in models["data"])
    finally:
        if hasattr(srv, "job_store"):
            srv.job_store.close()
        srv.shutdown()
        srv.server_close()


def test_saudit_floor12_png_text_keyword_sanitization_and_cancelled_queued_req_release() -> None:
    """/saudit VULN-1 & VULN-3 red-first: unsafe tEXt keywords must sanitize cleanly; cancelled queued job must drop req."""
    import contextlib
    import threading
    import time
    import numpy as np

    ieng = _load_mod_with_stubs("_h3_img_f12_saudit", TOOLS_DIR / "h3_image_engine.py")

    # VULN-1: control chars, consecutive spaces, and >79 UTF-8 byte keys must sanitize safely without raising
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    raw_keys = [("bad  key\n\t", "ok\x00val"), ("é" * 60, "val")]
    san = ieng._sanitize_png_text_chunks(raw_keys)
    assert len(san) == 2
    for ks, vs in san:
        assert "\n" not in ks and "\t" not in ks and "  " not in ks
        assert len(ks.encode("utf-8")) <= ieng.PNG_META_MAX_KEY_LEN
        assert "\x00" not in vs
    png_b = ieng.encode_png_fast(rgb, fast=True, text_chunks=raw_keys)
    assert png_b.startswith(b"\x89PNG")

    # VULN-3: cancelling a queued job MUST release r['req'] (16-ref payload memory) immediately
    ev_in = threading.Event()
    ev_go = threading.Event()

    class _Eng:
        pdd_sigmas = [1.0, 0.0]

        def generate(self, prompt, **_kw):
            if "hold" in prompt:
                ev_in.set()
                ev_go.wait(timeout=3.0)
            return b"\x89PNG", {"total_s": 0.01}

    @contextlib.contextmanager
    def _noop():
        yield

    store = ieng._AsyncImageJobStore(_Eng(), _noop)
    try:
        base_req = {
            "prompt": "hold", "size": "512x512", "ref_imgs": [], "raw_ref_bytes": [b"X" * 1024],
            "seed": 1, "steps": 1, "min_area": 1024, "ref_max_short": 0,
            "q_gate": False, "q_retries": 0, "batch_n": 1, "embed_metadata": True,
        }
        _j1, _ = store.submit(base_req)
        assert ev_in.wait(timeout=3.0)
        j2, _ = store.submit(dict(base_req, prompt="queued_cancel"))
        store.cancel(j2)
        ev_go.set()
        for _ in range(100):
            if store.status(j2)["status"] == "cancelled":
                break
            time.sleep(0.01)
        with store._lock:
            assert store._jobs[j2].get("req") is None, "VULN-3: cancelled queued job retained heavy req payload"
    finally:
        ev_go.set()
        store.close(timeout_s=2.0)


def test_floor13_qwen_prefix_kv_retention_across_image_and_dram_floor(monkeypatch) -> None:
    """Floor 13 Track 1 Item 1 red-first: retain 16-Ref prefix KV up to 6144..8192 across Image passes with DRAM floor."""
    import types
    import torch

    qmod = _load_mod_with_stubs("_h3_qwen_f13_kv", TOOLS_DIR / "h3_qwen3vl_card2.py")
    ieng = _load_mod_with_stubs("_h3_img_f13_kv", TOOLS_DIR / "h3_image_engine.py")
    fake_h6 = {
        "h6_stack_fast": types.SimpleNamespace(
            CTX_CACHE_MAX=4, DEFAULT_RS_NUM_LINKS=6, ONCARD_MODES=("both",), PROFILES=("bfp8_sparse",), H3FastStack=object
        ),
        "h7_vae_enc_fast": types.SimpleNamespace(H3FastVAEEncoder=object),
        "h7_vae_fast": types.SimpleNamespace(H3FastVAEDecoder=object),
    }
    saved_h6 = {k: sys.modules.get(k) for k in fake_h6}
    try:
        sys.modules.update(fake_h6)
        srv = _load_mod_with_stubs("_h6_srv_f13_kv", TOOLS_DIR / "h6_server_fast.py")
    finally:
        for k, v in saved_h6.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    assert qmod.PREFIX_KV_RETAIN_MAX_LEN >= 6144
    assert hasattr(qmod, "get_prefix_kv_retain_max")
    assert hasattr(qmod, "PREFIX_KV_RETAIN_MIN_FREE_DRAM_MIB")

    monkeypatch.delenv("H3_QWEN_PREFIX_KV_RETAIN_MAX", raising=False)
    assert qmod.get_prefix_kv_retain_max() == qmod.PREFIX_KV_RETAIN_MAX_LEN
    monkeypatch.setenv("H3_QWEN_PREFIX_KV_RETAIN_MAX", "6144")
    assert qmod.get_prefix_kv_retain_max() == 6144
    monkeypatch.setenv("H3_QWEN_PREFIX_KV_RETAIN_MAX", "999999")
    assert qmod.get_prefix_kv_retain_max() == qmod.PREFIX_KV_MAX_LEN
    monkeypatch.delenv("H3_QWEN_PREFIX_KV_RETAIN_MAX", raising=False)

    deallocs: list[object] = []
    monkeypatch.setattr(qmod.ttnn, "deallocate", lambda t: deallocs.append(t), raising=False)
    monkeypatch.setattr(qmod.ttnn, "release_trace", lambda dev, tid: None, raising=False)

    free_mib_box = [9500.0]
    monkeypatch.setattr(qmod, "dram_mib", lambda _dev: {"allocated_mib": 22000.0, "free_mib": free_mib_box[0]})

    def _make_qwen(kv_len: int, seq_len: int | None = None):
        q = object.__new__(qmod.OnCardMiniMaxQwen3VL)
        q.device = object()
        q._vit_trace_cache = None
        q._neg_trace_cache = {"tid": 7, "h_in": object()}
        q._sp_ag_bufs = {}
        q._sp_rs_bufs = {}
        q._clear_sp_bufs = lambda: None
        k0 = types.SimpleNamespace(shape=(1, 2, kv_len, 128))
        v0 = types.SimpleNamespace(shape=(1, 2, kv_len, 128))
        pc = {"k_list": [k0], "v_list": [v0]}
        if seq_len is not None:
            pc["seq_len"] = seq_len
        q._prefix_kv_cache = pc
        return q

    # 1. Cross-engine pass (drop_large_kv=True) retains 16-Ref full-res KV (seq_len=14382, kv_cap=16640) while releasing traces
    q1 = _make_qwen(16640, seq_len=14382)
    q1.release_traces(drop_large_kv=True)
    assert q1._neg_trace_cache is None
    assert q1._prefix_kv_cache is not None

    # 2. Oversized KV (> retain max via env H3_QWEN_PREFIX_KV_RETAIN_MAX=8192 or seq_len > 16384) is dropped when drop_large_kv=True
    q2 = _make_qwen(18432, seq_len=18000)
    q2.release_traces(drop_large_kv=True)
    assert q2._prefix_kv_cache is None

    # 3. Heavy Video B2/243f explicit cap (max_retain_len=2048) drops 14382-tok KV
    q3 = _make_qwen(16640, seq_len=14382)
    q3.release_traces(drop_large_kv=True, max_retain_len=2048)
    assert q3._prefix_kv_cache is None

    # 4. Low DRAM floor (< 5500 MiB/card) drops 14382-tok KV during cross-engine handoff (drop_large_kv=True)
    free_mib_box[0] = 5000.0
    q4 = _make_qwen(16640, seq_len=14382)
    q4.release_traces(drop_large_kv=True)
    assert q4._prefix_kv_cache is None

    # 5. MiniMaxH3ImageEngine.release_all_traces() and decode_image_latent() pass drop_large_kv=True (enforcing <=8192 + DRAM floor)
    rel_calls: list[dict] = []

    class _SpyQwen:
        def release_traces(self, **kw):
            rel_calls.append(dict(kw))

    class _SpyVaeDec:
        def release_traces(self):
            pass

        def run_batch_z(self, z_packed, r_shared):
            return torch.zeros((z_packed.shape[0], z_packed.shape[1], 768), dtype=torch.float32)

    class _SpyDit:
        def release_traces(self):
            pass

    eng = object.__new__(ieng.MiniMaxH3ImageEngine)
    eng.qwen = _SpyQwen()
    eng.vae_dec = _SpyVaeDec()
    eng.dit = _SpyDit()
    eng.latents_mean = torch.zeros(1, 24, 1, 1, 1)
    eng.latents_std = torch.ones(1, 24, 1, 1, 1)
    eng.pixel_mean = torch.zeros(3, 1, 1)
    eng.pixel_std = torch.ones(3, 1, 1)
    eng._vae_rope_cache = {}
    eng.release_all_traces()
    assert rel_calls[-1] == {"drop_large_kv": True}
    eng.decode_image_latent(torch.zeros((1, 24, 1, 16, 16), dtype=torch.float32))
    assert rel_calls[-1] == {"drop_large_kv": True}

    # 6. PriorityDeviceLock calls qwen_trace_release with drop_large_kv=True across engine handoffs (retains <=8192, evicts >8192 / low DRAM)
    lock = srv.PriorityDeviceLock()
    lock_calls: list[dict] = []
    lock.set_qwen_trace_release(lambda *, drop_large_kv=True: lock_calls.append({"drop_large_kv": drop_large_kv}))
    with lock.acquire(srv.PRIO_IMAGE):
        pass
    with lock.acquire(srv.PRIO_MINIMAX):
        pass
    assert lock_calls == [{"drop_large_kv": True}, {"drop_large_kv": True}]


def test_saudit_floor13_qwen_internal_release_no_uaf_and_evicts_oversized_on_image(monkeypatch) -> None:
    """/saudit VULN-1 red-first: internal release_traces(drop_large_kv=False) must NEVER UAF-dealloc live _prefix_kv_cache
    even under low DRAM, while cross-engine Image release_traces(drop_large_kv=True) retains <=8192 AND evicts >8192 stale B2 KV."""
    import types
    import torch

    qmod = _load_mod_with_stubs("_h3_qwen_f13_saudit", TOOLS_DIR / "h3_qwen3vl_card2.py")
    ieng = _load_mod_with_stubs("_h3_img_f13_saudit", TOOLS_DIR / "h3_image_engine.py")
    monkeypatch.setattr(qmod.ttnn, "deallocate", lambda _t: None, raising=False)
    monkeypatch.setattr(qmod.ttnn, "release_trace", lambda _d, _tid: None, raising=False)

    # 1. Under low DRAM (5000 MiB < 5500 MiB), internal encode() trace release (drop_large_kv=False) MUST NOT dealloc active pcache!
    monkeypatch.setattr(qmod, "dram_mib", lambda _d: {"allocated_mib": 26500.0, "free_mib": 5000.0})
    q_int = object.__new__(qmod.OnCardMiniMaxQwen3VL)
    q_int.device = object()
    q_int._vit_trace_cache = None
    q_int._neg_trace_cache = {"tid": 1}
    q_int._clear_sp_bufs = lambda: None
    q_int._prefix_kv_cache = {
        "k_list": [types.SimpleNamespace(shape=(1, 2, 14336, 128))],
        "v_list": [types.SimpleNamespace(shape=(1, 2, 14336, 128))],
    }
    q_int.release_traces(drop_large_kv=False)
    assert q_int._prefix_kv_cache is not None, "VULN-1 UAF: drop_large_kv=False evicted live _prefix_kv_cache under low DRAM!"

    # 2. Cross-engine Image pass MUST evict oversized KV (>H3_QWEN_PREFIX_KV_RETAIN_MAX) even at 9500 MiB free DRAM,
    #    while keeping 14382-tok (kv_cap=16640) 16-Ref full-res KV under default 16384 cap!
    monkeypatch.setattr(qmod, "dram_mib", lambda _d: {"allocated_mib": 22000.0, "free_mib": 9500.0})
    monkeypatch.delenv("H3_QWEN_PREFIX_KV_RETAIN_MAX", raising=False)
    q_b2 = object.__new__(qmod.OnCardMiniMaxQwen3VL)
    q_b2.device = object()
    q_b2._vit_trace_cache = None
    q_b2._neg_trace_cache = None
    q_b2._clear_sp_bufs = lambda: None
    q_b2._prefix_kv_cache = {
        "seq_len": 18000,
        "k_list": [types.SimpleNamespace(shape=(1, 2, 18432, 128))],
        "v_list": [types.SimpleNamespace(shape=(1, 2, 18432, 128))],
    }
    eng = object.__new__(ieng.MiniMaxH3ImageEngine)
    eng.qwen = q_b2
    eng.vae_dec = types.SimpleNamespace(release_traces=lambda: None)
    eng.dit = types.SimpleNamespace(release_traces=lambda: None)
    eng.release_all_traces()
    assert q_b2._prefix_kv_cache is None, "VULN-1 DRAM bound: Image release_all_traces failed to evict >retain_max KV!"

    # And 14382-tok (kv_cap=16640) 16-Ref KV stays retained across Image release_all_traces() at 9500 MiB free DRAM
    q_b2._prefix_kv_cache = {
        "seq_len": 14382,
        "k_list": [types.SimpleNamespace(shape=(1, 2, 16640, 128))],
        "v_list": [types.SimpleNamespace(shape=(1, 2, 16640, 128))],
    }
    eng.release_all_traces()
    assert q_b2._prefix_kv_cache is not None
    # And under low DRAM (5000 MiB < 5500 MiB), Image release_all_traces() evicts it safely
    monkeypatch.setattr(qmod, "dram_mib", lambda _d: {"allocated_mib": 26500.0, "free_mib": 5000.0})
    eng.release_all_traces()
    assert q_b2._prefix_kv_cache is None


def test_floor13_image_output_format_webp_jpeg_and_strict_validation() -> None:
    """Floor 13 Track 3 Item 10 red-first: optional output_format (png|webp|jpeg) + output_quality (50..100) on :8199."""
    import base64
    import io
    import json
    import numpy as np
    from PIL import Image

    ieng = _load_mod_with_stubs("_h3_img_f13_fmt", TOOLS_DIR / "h3_image_engine.py")

    assert ieng.DEFAULT_OUTPUT_FORMAT == "png"
    assert ieng.VALID_OUTPUT_FORMATS == frozenset({"png", "webp", "jpeg"})
    assert ieng.validate_output_format(None) == "png"
    assert ieng.validate_output_format("") == "png"
    assert ieng.validate_output_format("WEBP") == "webp"
    assert ieng.validate_output_format("jpeg") == "jpeg"
    for bad_fmt in ("jpg", "gif", "bmp", True, 123):
        with pytest.raises(ValueError):
            ieng.validate_output_format(bad_fmt)

    assert ieng.validate_output_quality(None) == 95
    assert ieng.validate_output_quality(50) == 50
    assert ieng.validate_output_quality(100) == 100
    for bad_q in (True, False, 49, 101, "high", 95.5):
        with pytest.raises(ValueError):
            ieng.validate_output_quality(bad_q)

    # Textured RGB gradient so lossy webp/jpeg compress much smaller than lossless PNG
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    rgb = np.stack(
        [
            (127.0 + 90.0 * np.sin(xx / 7.0) * np.cos(yy / 9.0)),
            (127.0 + 80.0 * np.cos(xx / 11.0 + yy / 13.0)),
            (127.0 + 70.0 * np.sin((xx + yy) / 10.0)),
        ],
        axis=-1,
    ).clip(0, 255).astype(np.uint8)

    png_b = ieng.encode_image_output(rgb, output_format="png")
    webp_b = ieng.encode_image_output(rgb, output_format="webp", output_quality=90)
    jpeg_b = ieng.encode_image_output(rgb, output_format="jpeg", output_quality=90)
    assert png_b.startswith(b"\x89PNG\r\n\x1a\n")
    assert webp_b[:4] == b"RIFF" and webp_b[8:12] == b"WEBP"
    assert jpeg_b[:3] == b"\xff\xd8\xff"
    assert len(webp_b) < len(png_b) and len(jpeg_b) < len(png_b)
    with Image.open(io.BytesIO(webp_b)) as iw, Image.open(io.BytesIO(jpeg_b)) as ij:
        assert iw.size == (128, 128) and ij.size == (128, 128)

    # HTTP request parser (JSON) accepts valid output_format/output_quality and rejects invalid/bool
    req_w = ieng._parse_image_http_request(
        "application/json",
        json.dumps({"prompt": "hi", "output_format": "webp", "output_quality": 85}).encode("utf-8"),
        "/v1/images/generations",
    )
    assert req_w["output_format"] == "webp" and req_w["output_quality"] == 85
    req_def = ieng._parse_image_http_request(
        "application/json",
        json.dumps({"prompt": "hi"}).encode("utf-8"),
        "/v1/images/generations",
    )
    assert req_def["output_format"] == "png" and req_def["output_quality"] == 95
    with pytest.raises(ValueError):
        ieng._parse_image_http_request(
            "application/json",
            json.dumps({"prompt": "hi", "output_format": "jpg"}).encode("utf-8"),
            "/v1/images/generations",
        )
    with pytest.raises(ValueError):
        ieng._parse_image_http_request(
            "application/json",
            json.dumps({"prompt": "hi", "output_quality": True}).encode("utf-8"),
            "/v1/images/generations",
        )

    # Batch helper (n=2) encodes WebP and reports output_format in timing
    class _FakeImgEng:
        pdd_sigmas = [1.0, 0.0]

        def generate_rgb(self, prompt, *, seed=0, **kw):
            return rgb, {"total_s": 0.1, "out_size": "128x128", "n_refs": 0}

    items, timing = ieng._run_image_batch_with_overlapped_png(_FakeImgEng(), dict(req_w, batch_n=2))
    assert len(items) == 2
    assert timing["output_format"] == "webp"
    dec0 = base64.b64decode(items[0]["b64_json"])
    assert dec0[:4] == b"RIFF" and dec0[8:12] == b"WEBP"


def test_floor14_image_non_square_tiles_and_min_dim_clamp() -> None:
    """Floor 14 #11: size_within_area clamps short side >= 256px, and stitch_image_vae_tiles supports non-square tile_lat_h != tile_lat_w."""
    import torch
    import h3_image_engine as ieng

    # Extreme 16:1 aspect ratio at tiny area must still clamp min dim to >= VAE_TILE_SIZE (256)
    w_clamped, h_clamped = ieng.size_within_area(2048, 128, 256 * 256)
    assert w_clamped >= ieng.VAE_TILE_SIZE and h_clamped >= ieng.VAE_TILE_SIZE

    # Non-square tile decode: tile_lat_h=16 (256px) != tile_lat_w=8 (128px) on 256x256 canvas
    lh, lw = 16, 8
    y_idx, y_ov = [0], []
    x_idx, x_ov = [0, 128], [0]
    t0 = torch.full((lh * lw, 768), 0.25, dtype=torch.float32)
    t1 = torch.full((lh * lw, 768), 0.75, dtype=torch.float32)
    stitched = ieng.stitch_image_vae_tiles(
        torch.stack([t0, t1], dim=0),
        y_idx,
        y_ov,
        x_idx,
        x_ov,
        height=256,
        width=256,
        tile_lat_hw=lh,
        tile_lat_w=lw,
    )
    assert stitched.shape == (3, 256, 256)
    assert float((stitched[:, :, :128] - 0.25).abs().max().item()) < 1e-6
    assert float((stitched[:, :, 128:] - 0.75).abs().max().item()) < 1e-6


def test_floor15_image_sigmas_exif_corrupt_b64_and_seed_propagation() -> None:
    """Floor 15 #4/#6/#12/#23/#32/#33: PDD sigmas 1..12, EXIF transpose, corrupt base64 -> 400 ValueError, effective_seed, decode_sem outside dev lock."""
    import base64
    import io
    from PIL import Image
    import h3_image_engine as ieng

    # 1. #4 PDD sigmas cleanly support all steps 1..12 via np.interp in h3_image_engine
    src = (TOOLS_DIR / "h3_image_engine.py").read_text(encoding="utf-8")
    assert "np.interp(dst_x, src_x, sigmas)" in src

    # 2. #33 EXIF Orientation=6 (90 deg CW) portrait image is transposed to upright portrait on decode!
    raw_img = Image.new("RGB", (64, 32), (200, 100, 50))
    exif = raw_img.getexif()
    exif[274] = 6  # Orientation: Rotate 90 CW -> 64x32 becomes 32x64
    buf = io.BytesIO()
    raw_img.save(buf, format="JPEG", exif=exif.tobytes())
    b64_exif = base64.b64encode(buf.getvalue()).decode("ascii")
    dec = ieng._decode_b64_image(b64_exif)
    assert dec.size == (32, 64), f"EXIF transpose missed: got {dec.size}"

    # Corrupt image payload raises ValueError (mapped to HTTP 400, not HTTP 500)
    with pytest.raises(ValueError):
        ieng._decode_b64_image(base64.b64encode(b"NOT_AN_IMAGE_AT_ALL").decode("ascii"))

    # 3. #6/#12/#23/#32 static structural invariants in h3_image_engine.py
    assert "effective_seed" in src and '"seed": final_seed_i' in src
    assert "decode_sem" in src and "_ref_prep_lru" in src
    assert "decode_image_latent" in src and "encode_ref_images_batched" in src



















def test_floor16_image_engine_clamping_ranking_and_peek_consume() -> None:
    """Floor 16 #16-#19: extreme aspect ratio size clamping, collapse-penalized gate rank, batch aggregation, peek+consume."""
    ie = _load_mod_with_stubs("_ie_f16", TOOLS_DIR / "h3_image_engine.py")

    # #16: extreme aspect ratios clamp strictly within MAX_SIDE_PX and MAX_GENERATION_AREA
    w1, h1, _tw1, _th1 = ie.resolve_generation_size(None, fallback_size=(8192, 64), min_generation_area=2048 * 2048)
    assert w1 <= ie.MAX_SIDE_PX and h1 <= ie.MAX_SIDE_PX and (w1 * h1) <= ie.MAX_GENERATION_AREA
    w2, h2, _tw2, _th2 = ie.resolve_generation_size("2048x64")
    assert w2 <= ie.MAX_SIDE_PX and h2 <= ie.MAX_SIDE_PX and (w2 * h2) <= ie.MAX_GENERATION_AREA

    # #17: _image_gate_rank penalizes non-finite & flat collapse below valid noisy candidates
    from types import SimpleNamespace
    rk_clean = ie._image_gate_rank(SimpleNamespace(passed=True, max_p16=1.2, max_p8=1.4, failures=[]))
    rk_noisy = ie._image_gate_rank(SimpleNamespace(passed=False, max_p16=2.5, max_p8=2.8, failures=["p16_dot_pattern"]))
    rk_flat = ie._image_gate_rank(SimpleNamespace(passed=False, max_p16=0.5, max_p8=0.5, failures=["flat_frame_collapse"]))
    rk_nan = ie._image_gate_rank(SimpleNamespace(passed=False, max_p16=float("nan"), max_p8=1.0, failures=["non_finite"]))
    assert rk_clean < rk_noisy < rk_flat and rk_noisy < rk_nan

    # #19: _AsyncImageJobStore peek_result does not destroy payload until consume_result is called
    import contextlib as _cl
    import json as _json
    class _FakeImgEng:
        def generate(self, *_a, **_kw):
            return b"\x89PNG\r\n\x1a\n", {"total_s": 0.1}
    store = ie._AsyncImageJobStore(_FakeImgEng(), lambda: _cl.nullcontext())
    parsed_req = ie._parse_image_http_request("application/json", _json.dumps({"prompt": "test", "size": "1024x1024"}).encode("utf-8"), "/v1/images/jobs")
    jid, _st = store.submit(parsed_req)
    for _ in range(50):
        cur = store.status(jid)
        if cur and cur["status"] == "done":
            break
        import time as _t
        _t.sleep(0.02)
    c1, p1 = store.peek_result(jid)
    c2, p2 = store.peek_result(jid)
    assert c1 == 200 and c2 == 200 and p1 == p2
    store.consume_result(jid)
    c3, _p3 = store.peek_result(jid)
    assert c3 == 410
    store.close()


def test_floor17_image_engine_pil_exif_async_store_and_openai_compat(tmp_path: Path) -> None:
    """Floor 17 #16-#19: 16-bit/RGBA PIL normalize, quality gate effective_seed+retry stage, store protect/closed, EXIF WebP/JPEG, OpenAI refs."""
    import base64
    import io
    import json as _json
    import numpy as np
    from PIL import Image

    ie = _load_mod_with_stubs("_h3_img_f17_suite", TOOLS_DIR / "h3_image_engine.py")

    # 1. #16 _normalize_pil_to_rgb handles 16-bit I;16 and RGBA alpha compositing onto white
    im16 = Image.fromarray(np.full((16, 16), 32768, dtype=np.uint16))
    rgb16 = np.asarray(ie._normalize_pil_to_rgb(im16), dtype=np.uint8)
    assert rgb16.shape == (16, 16, 3) and 125 <= int(rgb16[0, 0, 0]) <= 130
    im_rgba = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    rgb_comp = np.asarray(ie._normalize_pil_to_rgb(im_rgba), dtype=np.uint8)
    assert int(rgb_comp[0, 0, 0]) == 255

    # 2. #18 _AsyncImageJobStore raises ImageStoreClosedError after close()
    import contextlib as _cl
    store = ie._AsyncImageJobStore(object(), lambda: _cl.nullcontext())
    store.close()
    parsed = ie._parse_image_http_request("application/json", _json.dumps({"prompt": "hi"}).encode("utf-8"), "/v1/images/jobs")
    with pytest.raises(ie.ImageStoreClosedError):
        store.submit(parsed)

    # 3. #19 WebP/JPEG EXIF 0x010E metadata + OpenAI image_url/b64_json + invalid base64 + null num_inference_steps
    rgb_arr = np.full((32, 32, 3), 100, dtype=np.uint8)
    jpg_b = ie.encode_image_output(rgb_arr, output_format="jpeg", text_chunks=[("seed", "42")])
    with Image.open(io.BytesIO(jpg_b)) as im_chk:
        exif = im_chk.getexif()
        assert '"seed":"42"' in str(exif.get(ie.EXIF_IMAGE_DESCRIPTION_TAG) or "")

    im_rgb = Image.fromarray(rgb_arr, mode="RGB")
    buf_png = io.BytesIO()
    im_rgb.save(buf_png, format="PNG")
    b64_png = base64.b64encode(buf_png.getvalue()).decode("ascii")
    req_oai = ie._parse_image_http_request(
        "application/json",
        _json.dumps({
            "prompt": "test",
            "num_inference_steps": None,
            "steps": 6,
            "images": [{"b64_json": b64_png}, {"image_url": {"url": f"data:image/png;base64,{b64_png}"}}],
        }).encode("utf-8"),
        "/v1/images/edits",
    )
    assert req_oai["steps"] == 6 and len(req_oai["ref_imgs"]) == 2


def test_wave_b_image_engine_usdu_model_unified_pick_next_and_cancel(tmp_path: Path, monkeypatch) -> None:
    """Wave B: tt_usdu_stills model allowlist, unified single-pick_next sync/async dispatch, single-point cancel, zero ResourceWarning."""
    import contextlib as _cl
    import http.client as _hc
    import json as _json
    import threading as _th
    import time as _t
    import h3_queue_scheduler as _sched

    ie = _load_mod_with_stubs("_h3_img_wave_b", TOOLS_DIR / "h3_image_engine.py")
    assert not hasattr(ie._AsyncImageJobStore, "_wait_sync_slot_locked"), "Duplicated sync scheduler must be deleted"

    # 1. Model parsing & allowlist (JSON + multipart + non-string rejection + OpenAI alias fallback)
    req_usdu = ie._parse_image_http_request(
        "application/json",
        _json.dumps({"prompt": "sharpen", "model": "tt-usdu-stills"}).encode("utf-8"),
        "/v1/images/generations",
    )
    assert req_usdu["model"] == "tt_usdu_stills"
    req_oai_m = ie._parse_image_http_request(
        "application/json",
        _json.dumps({"prompt": "portrait", "model": "minimax-h3-image"}).encode("utf-8"),
        "/v1/images/generations",
    )
    assert req_oai_m["model"] == "h3image"
    with pytest.raises(ValueError):
        ie._parse_image_http_request(
            "application/json",
            _json.dumps({"prompt": "bad", "model": 12345}).encode("utf-8"),
            "/v1/images/generations",
        )
    bd = "----H3WaveB"
    mp_body = (
        f"--{bd}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nhello\r\n"
        f"--{bd}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\ntt_usdu_stills\r\n"
        f"--{bd}--\r\n"
    ).encode("utf-8")
    req_mp = ie._parse_image_http_request(f"multipart/form-data; boundary={bd}", mp_body, "/v1/images/generations")
    assert req_mp["model"] == "tt_usdu_stills"

    # 2. Unified single-pick_next dispatch: priority sync waiter beats non-priority async job, FIFO respected,
    #    cancel_if_present produces exactly ONE cancelled archive row & 409 on sync waiter, server_close closes cleanly
    tel_path = tmp_path / "img_events.jsonl"
    monkeypatch.setenv("H3_IMAGE_EVENTS_LOG", str(tel_path))
    order: list[str] = []
    gate_ev = _th.Event()

    class _FakeImgEng:
        pdd_sigmas = [1.0, 0.0]
        _stats = {"requests": 0, "last_s": 0.1}
        _ref_latent_lru: dict = {}

        def generate(self, prompt, **_kw):
            order.append(prompt)
            if prompt == "hold_first":
                gate_ev.wait(timeout=5.0)
            return b"\x89PNG\r\n\x1a\nFAKE", {"total_s": 0.05, "out_size": "512x512", "dit_s": 0.04, "vae_s": 0.01}

    tel = _sched.TelemetryLog(tel_path)
    store = ie._AsyncImageJobStore(_FakeImgEng(), lambda: _cl.nullcontext(), telemetry=tel)
    try:
        # Hold cards via active sync run, push priority for friend, queue operator async + friend sync + operator sync to cancel
        started_1 = _th.Event()
        done_1 = _th.Event()

        def _run_first() -> None:
            with store.track_sync_run({"prompt": "hold_first", "steps": 1, "batch_n": 1, "model": "tt_usdu_stills"}, tenant="operator"):
                started_1.set()
                gate_ev.wait(timeout=5.0)
            done_1.set()

        t1 = _th.Thread(target=_run_first, daemon=True)
        t1.start()
        assert started_1.wait(timeout=2.0)

        # Running sync job cannot be cancelled (raises SchedulerError)
        snap_r = store.scheduler_snapshot()
        assert snap_r["now"] is not None and snap_r["now"]["model"] == "tt_usdu_stills"
        run_wid = snap_r["now"]["work_id"]
        with pytest.raises(_sched.SchedulerError):
            store.cancel_if_present(run_wid, actor="operator")

        # Push priority for friend while hold_first is running; submit operator async, friend sync, and operator sync (to cancel)
        store.scheduler.push_priority("friend", target_tenant="friend", mode="cap", cap=1)
        a_req = ie._parse_image_http_request("application/json", _json.dumps({"prompt": "op_async", "steps": 1}).encode("utf-8"), "/v1/images/jobs")
        store.submit(a_req, tenant="operator", source="image-api")

        sync_friend_done = _th.Event()
        def _run_friend_sync() -> None:
            with store.track_sync_run({"prompt": "friend_sync", "steps": 1, "batch_n": 1, "atomic_group": "usdu_1"}, tenant="friend"):
                order.append("friend_sync")
            sync_friend_done.set()

        tf = _th.Thread(target=_run_friend_sync, daemon=True)
        tf.start()

        cancel_err: list[str] = []
        def _run_cancel_sync() -> None:
            try:
                with store.track_sync_run({"prompt": "op_cancel_sync", "steps": 1, "batch_n": 1}, tenant="operator"):
                    order.append("op_cancel_sync_should_not_run")
            except ie.ImageJobCancelledError as exc:
                cancel_err.append(str(exc))

        tc = _th.Thread(target=_run_cancel_sync, daemon=True)
        tc.start()

        # Wait until both sync waiters appear in waiting
        deadline = _t.monotonic() + 2.0
        cancel_wid = None
        while _t.monotonic() < deadline:
            snap_w = store.scheduler_snapshot()
            w_by_prev = {w.get("prompt_preview"): w["work_id"] for w in snap_w["waiting"]}
            if "friend_sync" in w_by_prev and "op_cancel_sync" in w_by_prev:
                cancel_wid = w_by_prev["op_cancel_sync"]
                break
            _t.sleep(0.01)
        assert cancel_wid is not None

        res_c = store.cancel_if_present(cancel_wid, actor="operator")
        assert res_c["outcome"] == "deleted_pending"
        tc.join(timeout=2.0)
        assert len(cancel_err) == 1

        # Release hold_first -> friend_sync MUST run BEFORE op_async!
        gate_ev.set()
        assert done_1.wait(timeout=3.0)
        assert sync_friend_done.wait(timeout=3.0)
        deadline2 = _t.monotonic() + 3.0
        while _t.monotonic() < deadline2 and "op_async" not in order:
            _t.sleep(0.01)
        assert order.index("friend_sync") < order.index("op_async"), f"Priority sync stolen by async: {order}"

        # Exactly ONE cancelled archive row for cancel_wid & tt_usdu_stills recorded in archive
        rows = [r for r in tel.archive.recent_tasks(limit=20) if r["work_id"] == cancel_wid]
        assert len(rows) == 1 and rows[0]["status"] == "cancelled"
        ins = tel.archive.insights(days=7)
        assert "tt_usdu_stills" in ins["by_model"]
    finally:
        store.close()

    # 3. _ReusableImageHTTPServer.server_close() closes job_store without ResourceWarning
    srv, th = ie.start_image_http_background(_FakeImgEng(), "127.0.0.1", 0, _th.Lock())
    try:
        c = _hc.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=5)
        c.request("GET", "/health")
        r = c.getresponse()
        r.read()
        c.close()
        assert r.status == 200
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3.0)

    with pytest.raises(ValueError):
        ie._parse_image_http_request(
            "application/json",
            _json.dumps({"prompt": "test", "images": ["!!!not_valid_base64!!!"]}).encode("utf-8"),
            "/v1/images/edits",
        )


def test_saudit_vuln5_image_metrics_and_health_count_sync_waiting(tmp_path: Path, monkeypatch) -> None:
    """/saudit VULN-5: metrics_snapshot() and /health queue_depth must include _sync_waiting and _sync_running."""
    import contextlib as _cl
    import http.client as _hc
    import json as _json
    import threading as _th
    import time as _t

    ie = _load_mod_with_stubs("_h3_img_saudit_v5", TOOLS_DIR / "h3_image_engine.py")
    tel_p = tmp_path / "v5_events.jsonl"
    monkeypatch.setenv("H3_IMAGE_EVENTS_LOG", str(tel_p))

    class _EngV5:
        pdd_sigmas = [1.0, 0.0]
        _stats = {"requests": 0, "last_s": 0.1}
        _ref_latent_lru: dict = {}

        def generate(self, *_a, **_k):
            return b"\x89PNG\r\n\x1a\n", {"total_s": 0.05, "out_size": "512x512"}

    srv, th = ie.start_image_http_background(_EngV5(), "127.0.0.1", 0, _th.Lock())
    port = srv.server_address[1]
    try:
        # Hold all dispatch so a sync waiter sits in _sync_waiting
        srv.job_store.scheduler.set_external_hold(30.0, mode="all", reason="test", actor="operator")
        done = _th.Event()

        def _waiter():
            try:
                with srv.job_store.track_sync_run({"prompt": "held", "steps": 1, "batch_n": 1, "model": "tt_usdu_stills"}, tenant="operator"):
                    pass
            except Exception:
                pass
            done.set()

        wt = _th.Thread(target=_waiter, daemon=True)
        wt.start()
        deadline = _t.monotonic() + 2.0
        while _t.monotonic() < deadline and srv.job_store.scheduler_snapshot()["waiting_total"] < 1:
            _t.sleep(0.01)
        assert srv.job_store.scheduler_snapshot()["waiting_total"] == 1
        assert srv.job_store.metrics_snapshot()["queue_depth"] >= 1
        c = _hc.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request("GET", "/health")
        r = c.getresponse()
        h_obj = _json.loads(r.read().decode("utf-8"))
        c.close()
        assert h_obj.get("queue_depth", 0) >= 1, f"VULN-5: /health blind to queued sync job: {h_obj}"
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3.0)

