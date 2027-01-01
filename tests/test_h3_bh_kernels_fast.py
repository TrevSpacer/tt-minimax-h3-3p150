# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Card-free Blackhole C++ kernel, sparse SDPA, RLE, and DiT math unit tests."""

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

import h3_3card_nodes as nodes_3c  # noqa: E402

RLE_CORES_X = 4
RLE_CORES_Y = 2
RLE_TOTAL_ROWS = 25
RLE_DOUBLE_BUF = 2


def test_bh_kernels_rle_builder_exact() -> None:
    """Verify H3BlackholeKernels.build_rle_rt produces exact gap-free RLE runs on TP=2 devices."""
    import types

    class _FakeCoord:
        def __init__(self, x: int, y: int):
            self.x = x
            self.y = y

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.CoreCoord = _FakeCoord
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import importlib
        import h3_bh_kernels  # noqa: E402
        importlib.reload(h3_bh_kernels)

        stub = object.__new__(h3_bh_kernels.H3BlackholeKernels)
        stub.nx = RLE_CORES_X
        stub.ny = RLE_CORES_Y
        stub.ncores = RLE_CORES_X * RLE_CORES_Y

        tmap = torch.tensor(
            [
                [0, 0, 0, 1, 1, 2, 2, 2, 2, 0, 0, 3, 3, 3, 4, 4, 4, 4, 4, 5, 5, 1, 1, 1, 1],
                [5, 5, 5, 5, 2, 2, 0, 0, 0, 1, 1, 1, 1, 4, 4, 4, 3, 3, 3, 3, 3, 0, 0, 2, 2],
            ],
            dtype=torch.long,
        )
        assert tmap.shape == (RLE_DOUBLE_BUF, RLE_TOTAL_ROWS)
        per_dev_rle, per_dev_w = stub.build_rle_rt(tmap)
        for dev_i in range(RLE_DOUBLE_BUF):
            reconstructed = [-1] * RLE_TOTAL_ROWS
            for (_coord, rle_args), (_wcoord, w_args) in zip(per_dev_rle[dev_i], per_dev_w[dev_i]):
                r_start, r_end, n_runs = rle_args[0], rle_args[1], rle_args[2]
                assert w_args == [r_start, r_end]
                assert len(rle_args) >= 3 + n_runs * RLE_DOUBLE_BUF
                assert all(v == 0 for v in rle_args[3 + n_runs * RLE_DOUBLE_BUF :])
                cur = r_start
                for k in range(n_runs):
                    seg_id = rle_args[3 + k * RLE_DOUBLE_BUF]
                    run_end = rle_args[4 + k * RLE_DOUBLE_BUF]
                    assert run_end > cur
                    for r in range(cur, run_end):
                        reconstructed[r] = seg_id
                    cur = run_end
                assert cur == r_end
            assert reconstructed == tmap[dev_i].tolist()
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_bh_kernels_rle_fixed_length_across_prompt_shifts() -> None:
    """Regression: two prompts with same S_pad but shifted segment runs must yield equal per-core runtime_args lengths."""
    import importlib
    import types

    class _FakeCoord:
        def __init__(self, x: int, y: int):
            self.x = x
            self.y = y

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.CoreCoord = _FakeCoord
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels  # noqa: E402
        importlib.reload(h3_bh_kernels)

        stub = object.__new__(h3_bh_kernels.H3BlackholeKernels)
        stub.nx = RLE_CORES_X
        stub.ny = RLE_CORES_Y
        stub.ncores = RLE_CORES_X * RLE_CORES_Y

        tmap_a = torch.zeros((RLE_DOUBLE_BUF, RLE_TOTAL_ROWS), dtype=torch.long)
        tmap_b = torch.tensor(
            [
                [0, 1, 2, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3],
                [5, 4, 3, 2, 1, 0, 5, 4, 3, 2, 1, 0, 5, 4, 3, 2, 1, 0, 5, 4, 3, 2, 1, 0, 5],
            ],
            dtype=torch.long,
        )
        rle_a, _ = stub.build_rle_rt(tmap_a)
        rle_b, _ = stub.build_rle_rt(tmap_b)
        lens_a = [len(args) for dev in rle_a for _c, args in dev]
        lens_b = [len(args) for dev in rle_b for _c, args in dev]
        assert len(set(lens_a)) == 1
        assert lens_a == lens_b
        assert lens_a[0] == 3 + h3_bh_kernels.RLE_MIN_PAD_RUNS * RLE_DOUBLE_BUF
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_sparse_profiles_and_layer_adaptive_constants() -> None:
    """Verify bfp8_sparse/bfp8_sparse_hi profile choices and layer-adaptive K constants."""
    import importlib.util

    assert "bfp8_sparse" in nodes_3c.PROFILE_CHOICES
    assert "bfp8_sparse_hi" in nodes_3c.PROFILE_CHOICES
    input_spec = nodes_3c.TTMiniMaxH3ProfileSwitch.INPUT_TYPES()["required"]["profile"][0]
    assert "bfp8_sparse" in input_spec and "bfp8_sparse_hi" in input_spec

    spec = importlib.util.spec_from_file_location("_stack_consts", os.path.join(ENGINE_DIR, "h6_stack_fast.py"))
    with open(spec.origin, encoding="utf-8") as _fh:
        txt = _fh.read()
    assert "SPARSE_SDPA_MID_K = 36" in txt
    assert "SPARSE_SDPA_DEFAULT_K = 48" in txt
    assert "SPARSE_SDPA_HI_K = 56" in txt


def test_parse_sparse_k_bounds() -> None:
    """Verify _parse_sparse_k accepts valid K in [16, 128] and rejects out-of-range values."""
    import ast
    import importlib.util

    spec = importlib.util.spec_from_file_location("_stack_src", os.path.join(ENGINE_DIR, "h6_stack_fast.py"))
    with open(spec.origin, encoding="utf-8") as _fh:
        src_txt = _fh.read()
    tree = ast.parse(src_txt)
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_parse_sparse_k")
    fn_src = ast.get_source_segment(src_txt, fn_node)
    assert fn_src is not None
    ns: dict = {"__name__": "_stack_sparse_k_test"}
    exec(
        "from __future__ import annotations\nimport os\n"
        + "SPARSE_SDPA_MIN_K = 16\nSPARSE_SDPA_MAX_K = 128\n"
        + fn_src,
        ns,
    )
    old_env = os.environ.get("H6_SPARSE_K")
    try:
        os.environ.pop("H6_SPARSE_K", None)
        assert ns["_parse_sparse_k"]() is None
        os.environ["H6_SPARSE_K"] = "56"
        assert ns["_parse_sparse_k"]() == 56
        os.environ["H6_SPARSE_K"] = "8"
        with pytest.raises(ValueError, match="H6_SPARSE_K"):
            ns["_parse_sparse_k"]()
        os.environ["H6_SPARSE_K"] = "200"
        with pytest.raises(ValueError, match="H6_SPARSE_K"):
            ns["_parse_sparse_k"]()
    finally:
        if old_env is None:
            os.environ.pop("H6_SPARSE_K", None)
        else:
            os.environ["H6_SPARSE_K"] = old_env


def test_multiref_route_plan_and_no_truncation() -> None:
    """Red-first gate: verify hierarchical multi-ref sparse routing across fl2va, 4-ref+Blender, and 9img+3vid MAX."""
    import importlib
    import types

    class _FakeCoord:
        def __init__(self, x: int, y: int):
            self.x = x
            self.y = y

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.CoreCoord = _FakeCoord
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels  # noqa: E402
        importlib.reload(h3_bh_kernels)

        assert h3_bh_kernels.SPARSE_MAX_CHUNKS >= 1024

        # 1. fl2va (S=39490 odd, S_pad=39552): all prefix chunks forced, K=48/36, group=4
        fl2va_kinds = [(0, 1180, "text"), (1180, 2060, "cond"), (2060, 2530, "audio"), (2530, 39490, "video")]
        plan_fl = h3_bh_kernels.build_multiref_route_plan(s_logical=39490, s_tensor=39552, kinds=fl2va_kinds)
        assert plan_fl["k_early"] == 48 and plan_fl["k_mid"] == 36
        assert plan_fl["k_early"] % 4 == 0 and plan_fl["k_mid"] % 4 == 0
        assert plan_fl["img_quota"] == 0
        assert plan_fl["n_k"] == 155 and plan_fl["q_num_chunks"] == 155 and plan_fl["q_per_group"] == 1

        # 2. 4-ref + 39f Blender video + 1 audio + 141f target (S=57273)
        ref4_kinds = [
            (0, 5633, "text"),
            (5633, 6513, "ref_img"),
            (6513, 7393, "ref_img"),
            (7393, 8273, "ref_img"),
            (8273, 9153, "ref_img"),
            (9153, 9283, "ref_audio"),
            (9283, 19843, "ref_img"),
            (19843, 20313, "audio"),
            (20313, 57273, "video"),
        ]
        plan_r4 = h3_bh_kernels.build_multiref_route_plan(s_logical=57273, s_tensor=57280, kinds=ref4_kinds)
        assert plan_r4["k_early"] >= 56 and plan_r4["k_mid"] >= 48 and plan_r4["img_quota"] == 3
        assert plan_r4["k_early"] % 4 == 0 and plan_r4["k_mid"] % 4 == 0
        seg_types_r4 = [s[2] for s in plan_r4["segs"]]
        assert seg_types_r4.count(h3_bh_kernels.SEG_REF_IMG) == 4
        assert seg_types_r4.count(h3_bh_kernels.SEG_REF_VID) == 1

        # 3. MAX-LOAD 9 images + 3x73f videos + 3 audios + 243f target (S>150k -> n_k > 512!)
        cur = 0
        max_kinds = []
        max_kinds.append((cur, cur + 18975, "text")); cur += 18975
        for _ in range(9):
            max_kinds.append((cur, cur + 880, "ref_img")); cur += 880
        for _ in range(3):
            max_kinds.append((cur, cur + 235, "ref_audio")); cur += 235
            max_kinds.append((cur, cur + 19360, "ref_img")); cur += 19360
        max_kinds.append((cur, cur + 800, "audio")); cur += 800
        v_start = cur
        cur += 64240
        max_kinds.append((v_start, cur, "video"))
        s_max = cur
        s_max_pad = ((s_max + 63) // 64) * 64
        plan_max = h3_bh_kernels.build_multiref_route_plan(s_logical=s_max, s_tensor=s_max_pad, kinds=max_kinds)
        assert plan_max["n_k"] > 512 and plan_max["n_k"] <= h3_bh_kernels.SPARSE_MAX_CHUNKS
        assert plan_max["k_early"] % 4 == 0 and plan_max["k_mid"] % 4 == 0
        assert plan_max["img_quota"] >= 1

        scores = torch.randn(plan_max["n_k"])
        q_mid_g = ((plan_max["v_c0"] + plan_max["v_c1"]) // 2) // plan_max["q_per_group"]
        q_mid = q_mid_g * plan_max["q_per_group"]
        sel = h3_bh_kernels.simulate_multiref_route_row(scores, q_mid_g, plan_max, k_active=plan_max["k_mid"])
        assert len(sel) == plan_max["k_mid"]
        assert len(set(sel)) == plan_max["k_mid"], "duplicate chunk indices routed!"
        assert sel[-1] == plan_max["n_k"] - 1, "last slot must be partial tail chunk!"
        for c0, c1, stype, _aux in plan_max["segs"]:
            if stype == h3_bh_kernels.SEG_TEXT:
                hits = [k for k in sel if c0 <= k < c1]
                assert len(hits) >= 9, f"multimodal SEG_TEXT [{c0},{c1}) starved: {hits}"
            elif stype == h3_bh_kernels.SEG_REF_IMG:
                hits = [k for k in sel if c0 <= k < c1]
                assert len(hits) >= plan_max["img_quota"], f"ref_img [{c0},{c1}) starved: {hits}"
            elif stype == h3_bh_kernels.SEG_REF_VID:
                r_ctr = c0 + ((q_mid - plan_max["v_c0"]) * (c1 - c0)) // max(1, plan_max["v_c1"] - plan_max["v_c0"])
                assert r_ctr in sel, f"time-aligned ref_vid chunk {r_ctr} missing for [{c0},{c1})!"
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_sparse_sdpa_zero_copy_odd_s_geometry() -> None:
    """Red-first gate: verify zero-copy S_pad geometry for odd S and boundary valid_st % 8 == 0."""
    import importlib
    import types

    fake_ttnn = types.ModuleType("ttnn")
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels  # noqa: E402
        importlib.reload(h3_bh_kernels)

        g1 = h3_bh_kernels.sparse_sdpa_geometry(s_logical=39490, s_tensor=39552, k_active=48)
        assert g1["tensor_st"] == 1236
        assert g1["valid_st_logical"] == 1235
        assert g1["n_k"] == 155
        assert g1["sq_chunk_t"] == 8
        assert g1["q_num_chunks"] == 155
        assert g1["group"] == 1
        assert g1["sk_chunk_t"] == 8
        assert g1["k_num_super"] == 48
        assert g1["last_valid_tiles"] == 3
        assert g1["k_partial_col"] == 2
        assert g1["use_padded_mask"] == 1

        g2 = h3_bh_kernels.sparse_sdpa_geometry(s_logical=39650, s_tensor=39744, k_active=36)
        assert g2["valid_st_logical"] == 1240
        assert g2["tensor_st"] == 1242
        assert g2["n_k"] == 155
        assert g2["q_num_chunks"] == 156
        assert g2["group"] == 1
        assert g2["k_num_super"] == 36
        assert g2["use_padded_mask"] == 1

        # Verify collision-free 64-bit prog_hash across every K in [16..96] (catches old K=48 vs K=52 bit overlap!)
        hashes = {
            h3_bh_kernels._stable_prog_hash(("sparse_sdpa_g", 1234, 1234, 8, 28, 4, ka, 1, 0))
            for ka in range(16, 97, 4)
        }
        assert len(hashes) == len(range(16, 97, 4))

        # Critical boundary: last_valid_tiles == 8 AND k_partial_col > 0 MUST still set use_padded_mask=1!
        g3 = h3_bh_kernels.sparse_sdpa_geometry(s_logical=2022, s_tensor=2048, k_active=8)
        assert g3["last_valid_tiles"] == 8 and g3["k_partial_col"] == 6
        assert g3["use_padded_mask"] == 1 and g3["use_lw_mask"] == 1
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_sparse_qk_subblock_and_fallback():
    """Guard against QK subblock 1x8 regression (3.15M prefix drift) and verify oncard=off prefix preservation."""
    import h3_bh_kernels as bk

    assert bk.SPARSE_QK_SB_H == 2 and bk.SPARSE_QK_SB_W == 4
    # oncard=off fallback (kinds=None) must preserve full <=20-chunk prefix via force-all SEG_AUDIO(aux=1)
    plan_fb = bk.build_multiref_route_plan(
        39488, 39488, kinds=None, mod_segments=[(0, 1178, 1), (1178, 2058, 6), (2058, 2528, 5), (2528, 39488, 0)]
    )
    row = bk.simulate_multiref_route_row(torch.zeros(plan_fb["n_k"], dtype=torch.bfloat16), 50, plan_fb, 48)
    for c in range(10):
        assert c in row, f"missing prefix chunk {c} in oncard=off fallback"


def test_multiref_hero_face_picture1_priority() -> None:
    """Red-first gate: when >=5 ref images compete, <Picture 1> gets dedicated hero quota (>=4 chunks) without starving others."""
    import importlib
    import types

    class _FakeCoord:
        def __init__(self, x: int, y: int):
            self.x = x
            self.y = y

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.CoreCoord = _FakeCoord
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels  # noqa: E402
        importlib.reload(h3_bh_kernels)

        # Build B2-like max-load layout: text + 9 ref images (4 chunks each) + 3 ref vids + audio + target video
        cur = 0
        kinds = [(cur, cur + 10240, "text")]; cur += 10240
        img_ranges = []
        for _ in range(9):
            img_ranges.append((cur // 256, (cur + 880 + 255) // 256))
            kinds.append((cur, cur + 880, "ref_img")); cur += 880
        for _ in range(3):
            kinds.append((cur, cur + 128, "ref_audio")); cur += 128
            kinds.append((cur, cur + 3840, "ref_img")); cur += 3840
        kinds.append((cur, cur + 470, "audio")); cur += 470
        v0 = cur
        cur += 36960
        kinds.append((v0, cur, "video"))
        s_pad = ((cur + 63) // 64) * 64

        plan = h3_bh_kernels.build_multiref_route_plan(s_logical=cur, s_tensor=s_pad, kinds=kinds)
        img_segs = [s for s in plan["segs"] if s[2] == h3_bh_kernels.SEG_REF_IMG]
        assert len(img_segs) == 9
        # Hero image (<Picture 1>) carries elevated per-segment quota in aux (>=4)
        txt_segs = [s for s in plan["segs"] if s[2] == h3_bh_kernels.SEG_TEXT]
        assert txt_segs and txt_segs[0][3] == h3_bh_kernels.TEXT_HEAD_FORCE_HERO
        assert img_segs[0][3] >= 4, f"expected <Picture 1> hero aux >= 4, got {img_segs[0]}"
        assert all(s[3] == 0 for s in img_segs[1:]), f"secondary imgs should keep default img_quota: {img_segs[1:]}"

        # Adversarial scores: give <Picture 2> huge scores and <Picture 1> low scores; hero MUST still get all 4 chunks!
        scores = torch.zeros(plan["n_k"], dtype=torch.bfloat16)
        p1_c0, p1_c1 = img_segs[0][0], img_segs[0][1]
        p2_c0, p2_c1 = img_segs[1][0], img_segs[1][1]
        scores[p1_c0:p1_c1] = -5.0
        scores[p2_c0:p2_c1] = 10.0

        q_mid_g = ((plan["v_c0"] + plan["v_c1"]) // 2) // plan["q_per_group"]
        sel = h3_bh_kernels.simulate_multiref_route_row(scores, q_mid_g, plan, k_active=plan["k_mid"])
        assert len(sel) == plan["k_mid"]
        assert len(set(sel)) == plan["k_mid"]
        assert sel[-1] == plan["n_k"] - 1
        p1_hits = [c for c in sel if p1_c0 <= c < p1_c1]
        assert len(p1_hits) == (p1_c1 - p1_c0), f"<Picture 1> must be 100% locked ({p1_c1 - p1_c0} chunks), got {p1_hits}"
        # Secondary images & videos must remain unstarved
        for seg in img_segs[1:]:
            hits = [c for c in sel if seg[0] <= c < seg[1]]
            assert len(hits) >= plan["img_quota"], f"secondary ref_img {seg} starved: {hits}"
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_adaptive_k_router_preserves_anchors_and_prunes_tail() -> None:
    """Verify adaptive-K router keeps 100% of forced anchors + max_k, prunes low-score tail, and honors k_min floor."""
    import importlib
    import types

    class _FakeCoord:
        def __init__(self, x: int, y: int):
            self.x = x
            self.y = y

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.CoreCoord = _FakeCoord
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels  # noqa: E402
        importlib.reload(h3_bh_kernels)

        fl2va_kinds = [(0, 1180, "text"), (1180, 2060, "cond"), (2060, 2530, "audio"), (2530, 39488, "video")]
        plan = h3_bh_kernels.build_multiref_route_plan(s_logical=39488, s_tensor=39552, kinds=fl2va_kinds)
        n_k = plan["n_k"]
        k_max = 48
        k_min = h3_bh_kernels.adaptive_k_min_for_plan(plan, k_max)
        assert k_min == h3_bh_kernels.SPARSE_ADAPTIVE_K_MIN_FL2VA
        delta_raw = 2.0 * h3_bh_kernels.SPARSE_HDIM_SQRT

        # 1. Sharp local head: peak at q_mid=80 (+120.0), everything else low (0.0) -> prunes cleanly to k_min!
        sc_sharp = torch.zeros(n_k, dtype=torch.bfloat16)
        sc_sharp[80] = 120.0
        sc_sharp[81] = 115.0
        sel_sharp = h3_bh_kernels.simulate_multiref_route_row(
            sc_sharp, 80, plan, k_active=k_max, adaptive_k_min=k_min, adaptive_delta_raw=delta_raw
        )
        assert len(sel_sharp) == k_min, f"expected sharp head to prune to k_min={k_min}, got {len(sel_sharp)}"
        assert len(set(sel_sharp)) == len(sel_sharp)
        assert sel_sharp[-1] == n_k - 1
        # Forced prefix [0..10) & local neighbors {76,77,79,80,81,83,84} MUST all remain present!
        for req in list(range(10)) + [76, 77, 79, 80, 81, 83, 84]:
            assert req in sel_sharp, f"forced anchor {req} dropped by adaptive-K!"

        # 2. Global flat-entropy head: all scores within delta_raw of max -> keeps full k_max!
        sc_flat = torch.full((n_k,), 50.0, dtype=torch.bfloat16)
        sc_flat[40] = 55.0
        sel_flat = h3_bh_kernels.simulate_multiref_route_row(
            sc_flat, 80, plan, k_active=k_max, adaptive_k_min=k_min, adaptive_delta_raw=delta_raw
        )
        assert len(sel_flat) == k_max, f"expected flat head to keep full k_max={k_max}, got {len(sel_flat)}"
        assert sel_flat[-1] == n_k - 1

        # 3. 243f long-sequence T2V / FL2VA (n_k > SPARSE_TIER_MED_NK=180, imgs=0/1) MUST use MED floor (32, ~12.7%),
        #    never dropping to the 141f FL2VA floor (20, only 7.9% of a 252-chunk clip).
        t2v_243_kinds = [(0, 188, "text"), (188, 998, "audio"), (998, 64358, "video")]
        plan_243_t2v = h3_bh_kernels.build_multiref_route_plan(
            s_logical=64358, s_tensor=64384, kinds=t2v_243_kinds
        )
        assert plan_243_t2v["n_k"] == 252
        assert (
            h3_bh_kernels.adaptive_k_min_for_plan(plan_243_t2v, plan_243_t2v["k_mid"])
            == h3_bh_kernels.SPARSE_ADAPTIVE_K_MIN_MED
        )
        fl2va_243_kinds = [(0, 188, "text"), (188, 1068, "cond"), (1068, 1878, "audio"), (1878, 66324, "video")]
        plan_243_fl2va = h3_bh_kernels.build_multiref_route_plan(
            s_logical=66324, s_tensor=66368, kinds=fl2va_243_kinds
        )
        assert plan_243_fl2va["n_k"] > h3_bh_kernels.SPARSE_TIER_MED_NK
        assert (
            h3_bh_kernels.adaptive_k_min_for_plan(plan_243_fl2va, plan_243_fl2va["k_mid"])
            == h3_bh_kernels.SPARSE_ADAPTIVE_K_MIN_MED
        )
        # Clamping when k_active override < floor_k still works
        assert h3_bh_kernels.adaptive_k_min_for_plan(plan_243_t2v, 24) == 24

        # 4. Verify ord <-> f32 roundtrip exactness across negative, zero, and positive BF16 scores
        for val in (-120.0, -3.5, -0.0, 0.0, 1.0, 42.5, 250.0):
            bf = torch.tensor(val, dtype=torch.bfloat16).item()
            o = h3_bh_kernels._f32_to_ord(bf)
            rt = h3_bh_kernels._ord_to_f32(o)
            assert rt == bf, f"BF16 ord roundtrip mismatch for {val}: {rt} != {bf}"
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_partial_pin_db_l1_budget_and_kernel_cta_alignment() -> None:
    """Verify Partial L1-Pinned db (PIN_T=120, IO=8) stays strictly under Blackhole 1,506,816 B L1 ceiling."""
    import importlib
    import types

    class _FakeCoord:
        def __init__(self, x: int, y: int):
            self.x = x
            self.y = y

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.CoreCoord = _FakeCoord
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels as bk  # noqa: E402
        importlib.reload(bk)

        assert bk.FUSED_PIN_DB_TILES == 124
        assert bk.FUSED_PIN_MAX_WT == 168
        assert bk.FUSED_PIN_DB_TILES % bk.FUSED_BATCH == 0
        assert bk.V_SPLIT_CHUNK == 8
        # Verify C++ CTA offsets match reader (PIN_T at CTA 9 -> TensorAccessorArgs<10>) and compute (PIN_T at CTA 17)
        assert "get_compile_time_arg_val(9)" in bk._FUSED_ACMRMS_PIN_READER_CPP
        assert "TensorAccessorArgs<10>()" in bk._FUSED_ACMRMS_PIN_READER_CPP
        assert "get_compile_time_arg_val(17)" in bk._FUSED_ACMRMS_PIN_COMPUTE_CPP
        assert "cb_push_back(cb_b, PIN_T)" in bk._FUSED_ACMRMS_PIN_READER_CPP
        assert "for (uint32_t c = PIN_T; c < W_t; c += BATCH)" in bk._FUSED_ACMRMS_PIN_READER_CPP

        # Exact CB byte footprint at w_t=168 (HID=5376), BFP8 p & out_h, IO=8 double buffering under l1_small_size=16384
        w_t = 168
        pin_t = bk.FUSED_PIN_DB_TILES
        io_p = bk.FUSED_IO_PAGES
        cb_bytes = (
            (w_t * 3 + pin_t + io_p * 2) * bk.BF16_TILE_BYTES
            + (io_p * 2) * bk.BFP8_TILE_BYTES
            + (5 + 2 * bk.FUSED_BATCH) * bk.FP32_TILE_BYTES
        )
        # Blackhole runtime+FABRIC_1D_RING+l1_small_size=16384+PUP ar_buf_8c ceiling (total <= 1,551,360 B)
        assert cb_bytes == 1_389_568, f"unexpected CB footprint: {cb_bytes}"
        assert cb_bytes + 114_688 < 1_551_360
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_long_seq_inner_bookend_constants_and_isolation() -> None:
    """Verify Floor 2 inner bookends activate at S >= 36,000 with K=64 while keeping outer bookends 0 & 49 dense."""
    p_stack = os.path.join(ENGINE_DIR, "h6_stack_fast.py")
    with open(p_stack, "r", encoding="utf-8") as _fh:
        src = _fh.read()
    assert "SPARSE_LONG_SEQ_INNER_MIN_S = 36000" in src
    assert "SPARSE_LONG_SEQ_INNER_K = 64" in src
    assert "is_long_inner_bk = use_long_inner_bk and (i == 1 or i == self.nblocks - 2)" in src
    assert "H6_SPARSE_INNER_ADAPTIVE_BK" not in src


def test_should_use_dense_early_hybrid_schedule() -> None:
    """Verify Hybrid Dense-Early -> Sparse-Late protects 243f/long-seq geometry while leaving 141f untouched."""
    import importlib
    import types

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.CoreCoord = lambda x, y: (x, y)
    fake_ttnn.MathFidelity = types.SimpleNamespace(LoFi=0, HiFi2=1, HiFi4=2)
    fake_ttnn.DataType = types.SimpleNamespace(BFLOAT16=0, BFLOAT8_B=1, FLOAT32=2)
    fake_ttnn.bfloat16 = 0
    fake_ttnn.bfloat8_b = 1
    fake_ttnn.float32 = 2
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
    fake_models.tt_dit = fake_tt_dit
    fake_tt_dit.utils = fake_utils
    fake_tt_dit.models = fake_dit_models
    fake_dit_models.transformers = fake_dit_tf
    fake_dit_tf.minimax_h3 = fake_dit_h3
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
        ("build_multiref_route_plan", lambda *a, **kw: {}),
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
        "h3_bh_kernels": fake_h3k,
    }
    saved = {k: sys.modules.get(k) for k in injected}
    sys.modules.update(injected)
    try:
        import h6_stack_fast as h6s  # noqa: E402
        importlib.reload(h6s)

        # 243f long-seq (S=64,358 >= 56,000): sigma >= 0.80 runs Dense HiFi2 (steps 1-10, t_lin >= 0.25), sigma < 0.80 runs Sparse HiFi2
        assert h6s.should_use_dense_early("bfp8_sparse", 64358, 1.0) is True
        assert h6s.should_use_dense_early("bfp8_sparse", 64358, 0.9468) is True
        assert h6s.should_use_dense_early("bfp8_sparse", 64358, 0.807) is True
        assert h6s.should_use_dense_early("bfp8_sparse", 64358, 0.80) is True
        assert h6s.should_use_dense_early("bfp8_sparse", 64358, 0.709) is False
        assert h6s.should_use_dense_early("bfp8_sparse", 64358, 0.1183) is False
        assert h6s.should_use_dense_early("bfp8_sparse_hi", 66324, 0.872) is True

        # 141f standard (S=39,488) and B1 ref2va (S=50,842) stay 100% sparse by default
        assert h6s.should_use_dense_early("bfp8_sparse", 39488, 1.0) is False
        assert h6s.should_use_dense_early("bfp8_sparse", 50842, 1.0) is False

        # Explicit overrides work cleanly (min_s=0 enables 141f; dense_sigma > 1.0 disables everywhere)
        assert h6s.should_use_dense_early("bfp8_sparse", 39488, 0.98, dense_sigma=0.96, dense_min_s=0) is True
        assert h6s.should_use_dense_early("bfp8_sparse", 64358, 1.0, dense_sigma=1.01) is False

        # Non-sparse profiles and missing sigma_v (legacy clients) never trigger dense-early
        assert h6s.should_use_dense_early("bfp8_fast", 64358, 1.0) is False
        assert h6s.should_use_dense_early("bfp8_sparse", 64358, None) is False
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


def test_dit_rope_hash_prevents_landscape_portrait_collision():
    """Red-first gate (P0 #1 + P2 #11 + P2 #14): landscape vs portrait at identical (S, n_rows, segs)
    must not collide in H3FastStack._ctx_cache, h6_nodes ctx_lru, or _route_cache; _fast_both_fwd fallback clears mode."""
    import importlib
    import inspect
    import types
    from pathlib import Path

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.__path__ = []
    fake_ttnn.float32 = "float32"
    fake_ttnn.bfloat16 = "bfloat16"
    fake_ttnn.bfloat8_b = "bfloat8_b"
    fake_ttnn.int32 = "int32"
    fake_ttnn.uint32 = "uint32"
    fake_ttnn.TILE_LAYOUT = "TILE"
    fake_ttnn.ROW_MAJOR_LAYOUT = "RM"
    fake_ttnn.DRAM_MEMORY_CONFIG = "DRAM"
    fake_ttnn.deallocate = lambda *_a, **_kw: None
    fake_ttnn.from_torch = lambda t, **_kw: t.clone()
    fake_ttnn.ShardTensorToMesh = lambda *_a, **_kw: "shard"
    fake_ttnn.SDPAProgramConfig = lambda **kw: kw
    fake_dev = types.ModuleType("ttnn.device")
    fake_dev.Arch = types.SimpleNamespace(BLACKHOLE="BH", WORMHOLE_B0="WH")
    fake_ttnn.device = fake_dev
    fake_attn = types.ModuleType("models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3")
    fake_attn.prepare_rope_tables = lambda c, s, hdim: (torch.nn.functional.pad(c, (0, hdim - c.shape[-1]), value=1.0), torch.nn.functional.pad(s, (0, hdim - s.shape[-1]), value=0.0))
    fake_attn.rope_channel_permutation = lambda hdim, _rot: torch.arange(hdim)
    fake_adaln = types.ModuleType("models.tt_dit.models.transformers.minimax_h3.adaln_tilerow")
    fake_adaln.tilerow_remap = lambda *a, **kw: (_ for _ in ()).throw(ValueError("skip"))
    fake_tensor = types.ModuleType("models.tt_dit.utils.tensor")
    fake_tensor.prepare_for_fused_swiglu = lambda x: x
    fake_mochi = types.ModuleType("models.tt_dit.utils.mochi")
    fake_mochi.get_rot_transformation_mat = lambda *_a, **_kw: torch.eye(4)
    stubs = {
        "ttnn": fake_ttnn,
        "ttnn.device": fake_dev,
        "models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3": fake_attn,
        "models.tt_dit.models.transformers.minimax_h3.adaln_tilerow": fake_adaln,
        "models.tt_dit.utils.tensor": fake_tensor,
        "models.tt_dit.utils.mochi": fake_mochi,
    }
    saved_mods = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    try:
        import h6_stack_fast as sf  # noqa: E402
        importlib.reload(sf)

        eng = object.__new__(sf.H3FastStack)
        eng.tp = 2
        eng.mesh = "mesh"
        eng.grid = (11, 10)
        eng.verbose = False
        eng.sdpa_q_override = None
        eng.sdpa_k_override = None
        eng.sparse_f_lo = 3
        eng.sparse_f_hi = 4
        eng.profile = "bfp8_sparse"
        eng.use_tilerow = False
        eng.bh_kernels = None
        eng._sig = None
        eng._ctx_cache = {}
        eng._route_cache = {0: "stale_route"}
        eng._route_cache_key = ("old",)
        eng._route_step_idx = 3
        eng.oc_kinds = None
        eng.oc_ref_meta = None
        eng.sparse_plan = None
        eng.S = 0
        eng.S_tile = 0
        eng.S_pad = 0
        eng.S_half = 0
        eng.n_rows = 0
        eng.npad = 0
        eng.exp_onehot_sp = None
        eng.tmap_tt = None
        eng.rle_pair = None
        eng.sel_sp = None
        eng.cos_tt = None
        eng.sin_tt = None
        eng.cos_pad_tt = None
        eng.sin_pad_tt = None
        uploads = []
        eng._rep = lambda t, dt: (uploads.append(t.clone()), t.clone())[1]
        eng._shard_s = lambda t, dt: t.clone()
        eng._free_ctx_entry = lambda entry: None
        eng._rebuild_sparse_plan = lambda: None

        s_len = 64
        segs = [(0, 64, 0)]
        torch.manual_seed(1)
        rope_land = torch.randn(1, s_len, 1, sf.HALF, 2, 2)
        rope_port = torch.randn(1, s_len, 1, sf.HALF, 2, 2)

        eng.set_context(rope_land, segs, 6, s_len)
        sig_land = eng._sig
        n_up_1 = len(uploads)
        assert not eng._route_cache, "set_context must clear stale _route_cache"

        # Same (S, n_rows, segs), DIFFERENT 2D RoPE (portrait): MUST NOT reuse landscape ctx!
        eng.set_context(rope_port, segs, 6, s_len)
        sig_port = eng._sig
        assert sig_port != sig_land, "landscape and portrait RoPE collided on same ctx sig!"
        assert len(uploads) > n_up_1, "portrait RoPE was silently skipped by stale ctx cache!"

        # Explicit rope_hash hit with rope_table=None must restore landscape & clear _route_cache
        h_land = sf.rope_sig_from_tensor("rt", rope_land)
        eng._route_cache[0] = "stale_again"
        eng.set_context(None, segs, 6, s_len, rope_hash=h_land)
        assert eng._sig == sig_land
        assert not eng._route_cache, "set_context cache hit must clear stale _route_cache"

        # Unknown rope_hash with rope_table=None must raise ValueError
        with pytest.raises(ValueError, match="ctx cache miss"):
            eng.set_context(None, segs, 6, s_len, rope_hash="pos:deadbeef00000000")

        # _run_blocks_bh_fast rc_key must include self._sig
        sf_src = Path(inspect.getsourcefile(sf)).read_text(encoding="utf-8")
        assert "self._sig" in sf_src[sf_src.index("rc_key ="):sf_src.index("rc_key =") + 160]

        # h6_nodes.py must hash rope in sig/ctx and clear cap["mode"] on _fast_both_fwd fallback
        import h6_nodes as hn  # noqa: E402
        nodes_src = Path(inspect.getsourcefile(hn)).read_text(encoding="utf-8")
        assert "rope_hash" in nodes_src, "h6_nodes.py must carry rope_hash in ctx sig & RPC"
        fb_call = nodes_src.index("fast_out = _fast_both_fwd(")
        fb_tail = nodes_src[fb_call:fb_call + 320]
        assert 'cap.pop("mode", None)' in fb_tail, "_fast_both_fwd fallback must clear cap['mode']"
    finally:
        for k, v in saved_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_addcmul_rmsnorm_meta_cache_no_id_and_pool256_zero_chunk_and_sparse_hi():
    """Red-first gate (P0 #2 + P1 #5 + P2 #9):
    1) addcmul_rmsnorm_tilerow must not key _meta_cache by id(per_dev_rle) and must pass fresh RLE to Compute.
    2) _POOL256_READER_CPP and _POOL_QK256_READER_CPP must bound zero-reads by MEM_ZEROS_SIZE.
    3) bfp8_sparse_hi must keep k_early >= bfp8_sparse when n_img_segs >= 6."""
    import importlib
    import types

    captured_comps = []

    class _FakeDesc:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class _FakeProg:
        def __init__(self, kernels, semaphores, cbs):
            self.kernels = kernels
            self.semaphores = semaphores
            self.cbs = cbs
            self.custom_program_hash = 0

    class _FakeMPD(dict):
        pass

    class _FakeTensor:
        def __init__(self, shape, dtype):
            self.shape = shape
            self.dtype = dtype

        def buffer_address(self):
            return 0x1000

    class _FakeAccessorArgs:
        def __init__(self, _t):
            pass

        def get_compile_time_args(self):
            return [1]

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.bfloat16 = "bf16"
    fake_ttnn.bfloat8_b = "bfp8"
    fake_ttnn.float32 = "fp32"
    fake_ttnn.TILE_LAYOUT = "TILE"
    fake_ttnn.DRAM_MEMORY_CONFIG = "DRAM"
    fake_ttnn.MathFidelity = types.SimpleNamespace(HiFi4="HiFi4")
    fake_ttnn.CoreCoord = lambda x, y: (x, y)
    fake_ttnn.MeshCoordinate = lambda r, c: (r, c)
    fake_ttnn.MeshCoordinateRange = lambda a, b: (a, b)
    fake_ttnn.MeshProgramDescriptor = _FakeMPD
    fake_ttnn.ProgramDescriptor = _FakeProg
    fake_ttnn.KernelDescriptor = _FakeDesc
    fake_ttnn.KernelDescriptor.SourceType = types.SimpleNamespace(FILE_PATH="FILE_PATH")
    fake_ttnn.ReaderConfigDescriptor = lambda: "R"
    fake_ttnn.WriterConfigDescriptor = lambda: "W"
    fake_ttnn.ComputeConfigDescriptor = lambda **kw: kw
    fake_ttnn.TensorAccessorArgs = _FakeAccessorArgs
    fake_ttnn.empty = lambda shape, dtype, layout, device, memory_config: _FakeTensor(shape, dtype)
    fake_ttnn.get_device_tensors = lambda t: [t, t]

    def _fake_generic_op(_tensors, mpd):
        prog0 = next(iter(mpd.values()))
        captured_comps.append(prog0.kernels[2].runtime_args)
        return _tensors[-1]

    fake_ttnn.generic_op = _fake_generic_op

    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels as bk  # noqa: E402
        importlib.reload(bk)

        # 1. _meta_cache must not key on id(per_dev_rle) & must pass fresh runtime_args to Compute
        kern = object.__new__(bk.H3BlackholeKernels)
        kern.mesh = "mesh"
        kern.mesh_cols = 2
        kern.core_grid = "grid"
        kern._meta_cache = {}
        kern.paths = {
            "h3_acmrms_pin_reader.cpp": "pin_r.cpp",
            "h3_acmrms_pin_compute.cpp": "pin_c.cpp",
            "h3_acmrms_reader.cpp": "r.cpp",
            "h3_acmrms_compute.cpp": "c.cpp",
            "h3_acmrms_writer.cpp": "w.cpp",
        }
        kern.sc_dev = _FakeTensor((1, 1, 32, 32), "fp32")
        kern.eps_dev = _FakeTensor((1, 1, 32, 32), "fp32")
        kern._cb = lambda *a, **kw: a

        x = _FakeTensor((1, 1, 64, 5376), "bf16")
        p = _FakeTensor((1, 1, 64, 5376), "bfp8")
        tbl = _FakeTensor((1, 1, 64, 5376), "bf16")
        # Reuse the EXACT SAME list object (same id!) with mutated contents (simulates heap reuse after ctx eviction)
        rle_dev = [[((0, 0), [0, 2, 1, 0, 2])], [((0, 0), [0, 2, 1, 0, 2])]]
        w_dev = [[((0, 0), [0, 2])], [((0, 0), [0, 2])]]
        kern.addcmul_rmsnorm_tilerow(x, p, tbl, tbl, tbl, (rle_dev, w_dev), "bfp8")
        # Mutate in-place at same id AND also pass a second distinct list object
        rle_dev[0] = [((0, 0), [0, 2, 1, 1, 2])]
        kern.addcmul_rmsnorm_tilerow(x, p, tbl, tbl, tbl, (rle_dev, w_dev), "bfp8")
        rle_dev_2 = [[((0, 0), [0, 2, 1, 2, 2])], [((0, 0), [0, 2, 1, 2, 2])]]
        kern.addcmul_rmsnorm_tilerow(x, p, tbl, tbl, tbl, (rle_dev_2, w_dev), "bfp8")

        assert len(kern._meta_cache) == 1, f"_meta_cache leaked/keyed on id(per_dev_rle): {list(kern._meta_cache)}"
        assert captured_comps[1] == [((0, 0), [0, 2, 1, 1, 2])], f"Compute reused stale RLE on id reuse: {captured_comps[1]}"
        assert captured_comps[2] == [((0, 0), [0, 2, 1, 2, 2])], f"Compute reused stale RLE: {captured_comps[2]}"

        # 2. _POOL256_READER_CPP & _POOL_QK256_READER_CPP must chunk zero reads <= MEM_ZEROS_SIZE (512 B)
        for name, src in (("_POOL256_READER_CPP", bk._POOL256_READER_CPP), ("_POOL_QK256_READER_CPP", bk._POOL_QK256_READER_CPP)):
            assert "noc_async_read(zaddr, l1, tb);" not in src, f"{name} still reads full tb (>512 B) past MEM_ZEROS_BASE!"
            assert "MEM_ZEROS_SIZE" in src, f"{name} must bound zero reads by MEM_ZEROS_SIZE"

        # 3. bfp8_sparse_hi must never get lower k_early than bfp8_sparse for >=6 ref images
        cur = 0
        kinds = [(cur, cur + 4096, "text")]; cur += 4096
        for _ in range(7):
            kinds.append((cur, cur + 880, "ref_img")); cur += 880
        kinds.append((cur, cur + 470, "audio")); cur += 470
        kinds.append((cur, cur + 36960, "video")); cur += 36960
        s_pad = ((cur + 63) // 64) * 64
        p_std = bk.build_multiref_route_plan(cur, s_pad, kinds=kinds, is_hi=False)
        p_hi = bk.build_multiref_route_plan(cur, s_pad, kinds=kinds, is_hi=True)
        assert p_hi["k_early"] >= p_std["k_early"], f"bfp8_sparse_hi k_early {p_hi['k_early']} < bfp8_sparse {p_std['k_early']}"
        assert p_hi["k_mid"] >= p_std["k_mid"], f"bfp8_sparse_hi k_mid {p_hi['k_mid']} < bfp8_sparse {p_std['k_mid']}"
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_vae_decoder_rope_cache_distinguishes_transposed_non_square_tiles():
    """Red-first gate (P1 #4): VAE Decoder _set_context & run_batch must hash full RoPE (not [0]/[-1] which are always (0,0,0))."""
    import importlib
    import types

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.__path__ = []
    fake_ttnn.float32 = "fp32"
    fake_ttnn.bfloat16 = "bf16"
    fake_ttnn.deallocate = lambda *_a, **_kw: None
    fake_ttnn.SDPAProgramConfig = lambda **kw: kw
    fake_dev = types.ModuleType("ttnn.device")
    fake_dev.Arch = types.SimpleNamespace(BLACKHOLE="BH", WORMHOLE_B0="WH")
    fake_ttnn.device = fake_dev
    fake_attn = types.ModuleType("models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3")
    fake_attn.prepare_rope_tables = lambda c, s, hdim: (torch.nn.functional.pad(c, (0, hdim - c.shape[-1]), value=1.0), torch.nn.functional.pad(s, (0, hdim - s.shape[-1]), value=0.0))
    fake_rope = types.ModuleType("models.tt_dit.models.vae.minimax_h3.rope_minimax_h3")
    fake_rope.head_lane_permutation = lambda n: torch.arange(n)
    fake_mochi = types.ModuleType("models.tt_dit.utils.mochi")
    fake_mochi.get_rot_transformation_mat = lambda *_a, **_kw: torch.eye(4)
    fake_tensor = types.ModuleType("models.tt_dit.utils.tensor")
    fake_tensor.prepare_for_fused_swiglu = lambda x: x
    stubs = {
        "ttnn": fake_ttnn,
        "ttnn.device": fake_dev,
        "models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3": fake_attn,
        "models.tt_dit.models.vae.minimax_h3.rope_minimax_h3": fake_rope,
        "models.tt_dit.utils.mochi": fake_mochi,
        "models.tt_dit.utils.tensor": fake_tensor,
    }
    saved = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    try:
        import h7_vae_fast as vf  # noqa: E402
        importlib.reload(vf)

        dec = object.__new__(vf.H3FastVAEDecoder)
        dec.tp = 2
        dec.grid = (11, 10)
        dec._ctx_sig = None
        dec._batch_ctx = {}
        dec.cos_tt = None
        dec.sin_tt = None
        dec.S = 0
        dec.S_pad = 0
        uploads = []
        dec._rep = lambda t, dt: (uploads.append(t.clone()), t.clone())[1]

        # Realistic VAE RoPE: token [0] = (0,0,0) -> cos=1,sin=0; suffix [-5:] = (0,0,0) -> cos=1,sin=0
        s_len = 37
        def _make_tile_rope(seed: int) -> torch.Tensor:
            g = torch.Generator().manual_seed(seed)
            rp = torch.zeros(1, s_len, 1, vf.VAE_ROT_HALF, 2, 2, dtype=torch.float32)
            rp[0, :, 0, :, 0, 0] = 1.0
            rp[0, :, 0, :, 1, 1] = 1.0
            ang = torch.rand(s_len - 6, vf.VAE_ROT_HALF, generator=g) * 2.0
            rp[0, 1 : s_len - 5, 0, :, 0, 0] = torch.cos(ang)
            rp[0, 1 : s_len - 5, 0, :, 1, 1] = torch.cos(ang)
            rp[0, 1 : s_len - 5, 0, :, 1, 0] = torch.sin(ang)
            rp[0, 1 : s_len - 5, 0, :, 0, 1] = -torch.sin(ang)
            return rp

        rp_a = _make_tile_rope(10)
        rp_b = _make_tile_rope(20)

        dec._set_context(rp_a, s_len)
        sig_a = dec._ctx_sig
        n1 = len(uploads)
        dec._set_context(rp_b, s_len)
        assert dec._ctx_sig != sig_a, "VAE _set_context collided on distinct RoPE tables with (0,0,0) endpoints!"
        assert len(uploads) > n1

        # run_batch must place rp_a and rp_b into 2 separate groups (not pair them together under one RoPE!)
        pair_calls = []
        single_calls = []
        dec.run_pair = lambda x0, x1, rp: (pair_calls.append((x0, x1, rp)), (x0, x1))[1]
        dec.run = lambda x0, rp: (single_calls.append((x0, rp)), x0)[1]
        xe = torch.zeros(s_len, 8)
        dec.run_batch([(xe, rp_a), (xe, rp_b)])
        assert len(pair_calls) == 0 and len(single_calls) == 2, (
            f"VAE run_batch wrongly merged mismatched RoPE tiles into one pair: pairs={len(pair_calls)} singles={len(single_calls)}"
        )
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_bh_qkv_nrs_kernel_contract_and_pin_gate():
    """Red-first gate (Blackhole C++ kernels):
    1) h3_bh_kernels.py must export fused h3_qkv_nrs reader/compute/writer kernels using r_start+n_rows (_tile_rt),
       and qkv_nrs_bfp8 host method on H3BlackholeKernels.
    2) addcmul_rmsnorm_tilerow must gate pin_t > 0 on st >= 2 * ncores for TP=4 short-seq efficiency.
    3) add_rmsnorm_bfp8 must support optional out_dtype (BF16 for Qwen3-VL LM)."""
    from pathlib import Path

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    src_text = (eng_dir / "h3_bh_kernels.py").read_text(encoding="utf-8")
    assert "_QKV_NRS_READER_CPP" in src_text and "_QKV_NRS_COMPUTE_CPP" in src_text and "_QKV_NRS_WRITER_CPP" in src_text
    assert "h3_qkv_nrs_compute.cpp" in src_text
    assert "def qkv_nrs_bfp8(" in src_text
    assert (
        "st >= self.ncores" in src_text
        or "st >= 2 * self.ncores" in src_text
        or "st >= DOUBLE_BUF * self.ncores" in src_text
    )
    assert "def add_rmsnorm_bfp8(" in src_text
    ar_start = src_text.index("def add_rmsnorm_bfp8(")
    ar_sig = src_text[ar_start : src_text.index("):", ar_start) + 2]
    assert "out_dtype" in ar_sig, "add_rmsnorm_bfp8 must accept optional out_dtype for BF16 Qwen3-VL fusion"


def test_h3_qkv_nrs_hgrp1_and_qwen_gqa_and_gelu_tanh_sources():
    """Step 6a/6b/6c: HGRP=1 default for qkv_nrs + fused GQA qwen_gqa_qkv_nrs + exact FP32 gelu_tanh_fp32 kernels."""
    import h3_bh_kernels as bhk
    assert bhk.QKV_NRS_HGRP_CANDIDATES[0] == 1, f"expected HGRP=1 default, got {bhk.QKV_NRS_HGRP_CANDIDATES}"
    for fname in (
        "h3_qwen_gqa_reader.cpp",
        "h3_qwen_gqa_compute.cpp",
        "h3_qwen_gqa_writer.cpp",
        "h3_gelu_tanh_reader.cpp",
        "h3_gelu_tanh_compute.cpp",
        "h3_gelu_tanh_writer.cpp",
    ):
        assert fname in bhk._KERNEL_SOURCES, f"missing kernel source {fname}"
    assert "gelu_tanh_tile" in bhk._KERNEL_SOURCES["h3_gelu_tanh_compute.cpp"]
    assert hasattr(bhk.H3BlackholeKernels, "qwen_gqa_qkv_nrs")
    assert hasattr(bhk.H3BlackholeKernels, "gelu_tanh_fp32")
    inst = object.__new__(bhk.H3BlackholeKernels)
    try:
        inst.qwen_gqa_qkv_nrs(None, None, None, None, None, nh_q=0, nh_kv=2)
        assert False, "should reject nh_q <= 0"
    except ValueError:
        pass
    try:
        inst.qwen_gqa_qkv_nrs(None, None, None, None, None, nh_q=16, nh_kv=0)
        assert False, "should reject nh_kv <= 0"
    except ValueError:
        pass


def test_wave1b_sparse_sq512_sk512_and_adaptive_k_group_alignment():
    """Wave 1B/2C red-first: TP=4 Sq=512 Sk=512 grouped sparse SDPA, k_group alignment, and relative-peak norm."""
    import importlib
    import types

    fake_ttnn = types.ModuleType("ttnn")
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels as bhk
        importlib.reload(bhk)

        # Wave 2G: crisp Sq=256 Sk=256 (group=1) + quality-safe K=44/32, k_min=20, delta=2.0 (canonical seed=7919 gate)
        assert bhk.SPARSE_Q_BLK_TILES_TP4 == 8
        assert bhk.SPARSE_GROUP_MAX_TP4 == 1
        assert bhk.SPARSE_K_EARLY_FL2VA_TP4 == 44
        assert bhk.SPARSE_K_MID_FL2VA_TP4 == 32
        assert bhk.SPARSE_ADAPTIVE_K_MIN_FL2VA == 20
        assert bhk.SPARSE_ADAPTIVE_DELTA_LOGIT_FL2VA == 2.0
        assert bhk.SPARSE_ADAPTIVE_DELTA_LOGIT == 2.0

        fl_kinds = [(0, 1180, "text"), (1180, 2060, "cond"), (2060, 2530, "audio"), (2530, 39490, "video")]
        plan_tp4 = bhk.build_multiref_route_plan(
            39490, 39552, kinds=fl_kinds,
            sq_blk_tiles=bhk.SPARSE_Q_BLK_TILES_TP4,
            group_max=bhk.SPARSE_GROUP_MAX_TP4,
            tp4_fast=True,
        )
        assert plan_tp4["sq_chunk_t"] == 8 and plan_tp4["q_per_group"] == 1 and plan_tp4["q_num_chunks"] == 155
        assert plan_tp4["k_early"] == 44 and plan_tp4["k_mid"] == 32
        assert bhk.adaptive_delta_logit_for_plan(plan_tp4) == 2.0

        # ref2va (n_vid_segs > 0 or n_k > 180) MUST keep full K=56/48 and delta=2.0 untouched!
        ref_kinds = [(0, 5633, "text"), (5633, 6513, "ref_img"), (6513, 17073, "ref_img"), (17073, 17543, "audio"), (17543, 54503, "video")]
        plan_ref = bhk.build_multiref_route_plan(54503, 54528, kinds=ref_kinds, tp4_fast=True)
        assert plan_ref["k_early"] >= 56 and plan_ref["k_mid"] >= 48
        assert bhk.adaptive_delta_logit_for_plan(plan_ref) == 2.0

        # Also keep explicit Sq=512 Sk=512 (sq=16, g=2) geometry & relative-peak normalization verified
        g = bhk.sparse_sdpa_geometry(39490, 39552, 48, sq_blk_tiles=16, group_max=2)
        assert g["sq_chunk_t"] == 16 and g["q_per_group"] == 2 and g["q_num_chunks"] == 78
        assert g["group"] == 2 and g["sk_chunk_t"] == 16 and g["k_num_super"] == 24
        assert g["use_padded_mask"] == 1

        plan = bhk.build_multiref_route_plan(
            39490, 39552, kinds=fl_kinds, sq_blk_tiles=16, group_max=2,
        )
        assert plan["sq_chunk_t"] == 16 and plan["q_per_group"] == 2 and plan["q_num_chunks"] == 78
        assert plan["group_max"] == 2

        # Adaptive-K with k_group=2 MUST always emit an even chunk count ending with max_k (no uninit slot!)
        gen = torch.Generator().manual_seed(1234)
        delta_raw = bhk.SPARSE_ADAPTIVE_DELTA_LOGIT * bhk.SPARSE_HDIM_SQRT
        for seed_i in range(40):
            sc = torch.randn((plan["n_k"], plan["n_k"]), generator=gen) * (0.5 + 0.2 * (seed_i % 5))
            qg = (seed_i * 3) % plan["q_num_chunks"]
            sel = bhk.simulate_multiref_route_row(
                sc, qg, plan, k_active=48,
                adaptive_k_min=20, adaptive_delta_raw=delta_raw, k_group=2,
            )
            assert (len(sel) % 2) == 0, f"seed {seed_i}: odd adaptive count {len(sel)} breaks group=2 tail mask!"
            assert len(set(sel)) == len(sel), f"seed {seed_i}: duplicate chunk in {sel}"
            assert sel[-1] == plan["n_k"] - 1, f"seed {seed_i}: last slot must be max_k={plan['n_k'] - 1}"
            assert 20 <= len(sel) <= 48

        # Wave 2C regression: q_per_group==2 relative-peak normalization MUST prevent high-peak q1 from starving q0!
        sc_asym = torch.zeros((plan["n_k"], plan["n_k"]), dtype=torch.bfloat16)
        qg_mid = 30  # q0=60, q1=61
        q0_c, q1_c = qg_mid * 2, qg_mid * 2 + 1
        sc_asym[q0_c, 35] = 25.0   # q0's sharp character-identity peak
        sc_asym[q1_c, 120] = 55.0  # q1's huge uniform-background peak (55 - 22.63 = 32.37 > 25.0!)
        for c_bg in range(110, 116):
            sc_asym[q1_c, c_bg] = 36.0
        sel_asym = bhk.simulate_multiref_route_row(
            sc_asym, qg_mid, plan, k_active=48,
            adaptive_k_min=20, adaptive_delta_raw=delta_raw, k_group=2,
        )
        assert 35 in sel_asym, f"q0 peak chunk 35 was starved by q1 peak 55.0! sel={sel_asym}"
        assert 120 in sel_asym, f"q1 peak chunk 120 missing! sel={sel_asym}"

        assert "k_group" in bhk._TOPK_MULTIREF_ROUTER_CPP
        assert "bf16_to_f32" in bhk._TOPK_MULTIREF_ROUTER_CPP
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_wave1b_qkv_nrs_bfp8_input_and_out_seq_len():
    """Wave 1B red-first: qkv_nrs_bfp8 must support BFP8 QKV inputs (separate tb_in vs tb_w) and out_seq_len."""
    import inspect
    from pathlib import Path

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    src = (eng_dir / "h3_bh_kernels.py").read_text(encoding="utf-8")
    r0 = src.index("_QKV_NRS_READER_CPP = r")
    r1 = src.index("_QKV_NRS_COMPUTE_CPP = r", r0)
    reader_src = src[r0:r1]
    assert "get_tile_size(cb_wq)" in reader_src, "qkv_nrs reader must NOT reuse cb_q tile size for BF16 weights!"
    assert "tb_in" in reader_src and "tb_w" in reader_src

    import h3_bh_kernels as bhk
    sig = inspect.signature(bhk.H3BlackholeKernels.qkv_nrs_bfp8)
    assert "out_seq_len" in sig.parameters


def test_wave1b_acmrms_slot_offsets_mcast_and_2d_topology():
    """Wave 1B red-first: addcmul_rmsnorm_tilerow/addcmul_tilerow support mod slot offsets, empty_like, and mcast plan."""
    import inspect
    import h3_bh_kernels as bhk

    sig_f = inspect.signature(bhk.H3BlackholeKernels.addcmul_rmsnorm_tilerow)
    for arg in ("g_off", "w_off", "b_off"):
        assert arg in sig_f.parameters, f"addcmul_rmsnorm_tilerow missing {arg}"
    sig_a = inspect.signature(bhk.H3BlackholeKernels.addcmul_tilerow)
    assert "g_off" in sig_a.parameters

    # Pure-segment rectangular row multicast planner
    assert callable(getattr(bhk, "plan_rle_row_mcast", None))
    # Simulate Card 0 of 11x10 grid: rows y=0..2 mixed, y=3..9 pure seg=2
    per_core = []
    for y in range(10):
        for x in range(11):
            if y < 3:
                per_core.append((x, y, 2, 0))
            else:
                per_core.append((x, y, 1, 2))
    mc = bhk.plan_rle_row_mcast(per_core, nx=11, ny=10)
    assert mc is not None
    assert mc["y0"] == 3 and mc["y1"] == 9 and mc["seg"] == 2 and mc["num_rx"] == 7 * 11 - 1


def test_wave1b_stack_hbw_ag_bookend_concat_sq512():
    """Wave 1B: H3FastStack wires high_bw_all_gather, ShardTensor2dMesh, Sq=512, and bookend concat/slice-skip (revert-gated QKV BFP8/batched_mod excluded)."""
    from pathlib import Path

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    src = (eng_dir / "h6_stack_fast.py").read_text(encoding="utf-8")
    assert "high_bw_all_gather" in src
    assert "ShardTensor2dMesh" in src
    assert "H6_SPARSE_SQ512" not in src
    assert "ttnn.concat" in src
    assert "out_seq_len=S_tile" in src
    assert "H6_QKV_BFP8" not in src
    assert "H6_BATCHED_MOD" not in src


def test_wave2_addcmul_1pass_and_dim2_fast_rs_wiring():
    """Wave 2 red-first: keep 1-pass addcmul, revert dim=3, wire dim=2 contiguous Ring reduce_scatter_minimal_async."""
    from pathlib import Path
    import h3_bh_kernels as bhk

    assert bhk.ACM_BATCH_CANDIDATES == (8, 7, 6, 4, 2, 1)
    assert next(b for b in bhk.ACM_BATCH_CANDIDATES if (42 % b) == 0) == 7
    assert next(b for b in bhk.ACM_BATCH_CANDIDATES if (168 % b) == 0) == 8
    assert "add_reuse_dest_tiles" in bhk._ACM_COMPUTE_CPP
    assert "noc_async_writes_flushed" in bhk._ACM_WRITER_CPP

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    src = (eng_dir / "h6_stack_fast.py").read_text(encoding="utf-8")
    assert "H6_DIM3_RESIDUAL" not in src
    assert "def _run_blocks_bh_fast_d3(" not in src
    assert "wcat_d3" not in src
    assert "H6_FAST_RS" in src
    assert "reduce_scatter_minimal_async_create_intermediate_buffer" in src
    assert "reduce_scatter_minimal_async" in src
    assert "barrier_semaphore" in src
    assert "RS_CONTIG_NUM_WORKERS = 8" in src
    assert "RS_CONTIG_CHUNKS_PER_SYNC = 160" in src
    assert "H6_SPARSE_LONG_INNER_MIN_S" in src


def test_wave2_vae_sdpa_q160_and_parallel_inplace_d2h():
    """Wave 2 red-first: H3FastVAEDecoder uses qc=160 for S_pad%160==0 and writes D2H directly into out_packed."""
    from pathlib import Path

    eng_dir = Path(ENGINE_DIR) if "ENGINE_DIR" in globals() else Path(TOOLS_DIR)
    src = (eng_dir / "h7_vae_fast.py").read_text(encoding="utf-8")
    assert "VAE_SDPA_Q_TILE_MULT = 160" in src
    assert "VAE_SDPA_Q_LARGE = 128" in src
    assert "pc_sdpa_q160" in src
    assert "out_packed" in src and "def _read_mesh_shards(" in src


def test_floor4_wave3_sparse_sdpa_row_mcast_schedule() -> None:
    """Floor 4 Wave 3.1: verify Zero-Copy W=5 intersection-mcast sparse_sdpa_hifi2 schedule
    partitions every (b, head, q_chunk) exactly once with balanced load across all cores."""
    import importlib
    import types

    fake_ttnn = types.ModuleType("ttnn")
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels as bhk  # noqa: E402
        importlib.reload(bhk)

        assert bhk.SPARSE_MCAST_SUB_W == 2
        assert "h3_sparse_sdpa_mcast_reader.cpp" in bhk._KERNEL_SOURCES
        assert "h3_sparse_sdpa_mcast_writer.cpp" in bhk._KERNEL_SOURCES
        # Verify odd valid_skt_eff (e.g. anime S=39450) is detected so mm_lofi stays safely gated on Blackhole
        g_odd = bhk.sparse_sdpa_geometry(39450, 39552, 44, group_max=2)
        g_ev = bhk.sparse_sdpa_geometry(39488, 39552, 44, group_max=2)
        assert (g_odd["valid_skt_eff"] % bhk.DOUBLE_BUF) == 1
        assert (g_ev["valid_skt_eff"] % bhk.DOUBLE_BUF) == 0

        for b_sz, nqh, q_chunks, nx, ny in [(1, 14, 155, 11, 10), (1, 14, 285, 11, 10), (1, 7, 25, 11, 10)]:
            core_tasks, max_t = bhk.plan_sparse_sdpa_zcmcast_groups(b_sz, nqh, q_chunks, nx, ny)
            seen = set()
            for (cx, cy), ts in core_tasks.items():
                assert 0 <= cx < nx and 0 <= cy < ny
                assert len(ts) <= max_t
                for packed in ts:
                    g_id = packed & bhk.SPARSE_MCAST_TASK_MASK
                    assert g_id not in seen, f"duplicate task {g_id}"
                    seen.add(g_id)
            assert len(seen) == b_sz * nqh * q_chunks
            assert max_t <= (b_sz * nqh * q_chunks + nx * ny - 1) // (nx * ny) + 2
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_floor4_wave3_acmrms_rm_mcast_dest_reuse() -> None:
    """Floor 4/6 + 2026-12-27 L1 clash fix: 1-pass DEST_TO_SRCA L1 PIN_T=160 leaves >=12 KiB L1 headroom (<1,550,336 B)."""
    import importlib
    import types

    fake_ttnn = types.ModuleType("ttnn")
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels as bhk  # noqa: E402
        importlib.reload(bhk)

        assert bhk.FUSED_PIN_DB_TILES_DEST_REUSE == 160
        assert bhk.FUSED_PIN_DB_TILES_DEST_REUSE % bhk.FUSED_BATCH == 0
        # Exact Blackhole L1 CB end check (L1_SMALL_BYTES=16384 -> buffer ceiling 1,554,432 B;
        # a single 4 KiB L1 page lands at 1,550,336 B — CB region must stay >= 8 KiB clear!).
        w_t = bhk.FUSED_PIN_MAX_WT
        pin_t = bhk.FUSED_PIN_DB_TILES_DEST_REUSE
        out_x_pages = bhk.FUSED_BATCH if pin_t >= w_t else bhk.FUSED_IO_PAGES
        cb_bytes = (
            (3 * w_t + pin_t + bhk.FUSED_IO_PAGES + out_x_pages) * bhk.BF16_TILE_BYTES
            + (2 * bhk.FUSED_IO_PAGES) * bhk.BFP8_TILE_BYTES
            + bhk.FUSED_FP32_AUX_CBS * bhk.FP32_TILE_BYTES
        )
        l1_unreserved_base = 111_744
        l1_ceiling = 1_554_432
        cb_end = l1_unreserved_base + cb_bytes
        assert cb_end <= l1_ceiling - 8192, (
            f"acmrms_v7 CB end {cb_end} leaves only {l1_ceiling - cb_end} B below {l1_ceiling} B "
            f"(clashes with 4 KiB L1 buffer at 1,550,336 B!)"
        )
        assert "h3_acmrms_pin_mcast_reader.cpp" in bhk._KERNEL_SOURCES
        assert "mul_reuse_dest_tiles" in bhk._FUSED_ACMRMS_PIN_COMPUTE_CPP
        assert "add_reuse_dest_tiles" in bhk._FUSED_ACMRMS_PIN_COMPUTE_CPP
        assert "h3_acmrms_rm_reader.cpp" not in bhk._KERNEL_SOURCES
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_floor5_wave3_h3_dit_halfsplit_route3_jit_final_and_txtkey() -> None:
    """Floor 5 Wave 3A red-first: Zero-JRot half-split H3 DiT, 3-op tiled routing, shape-invariant H3 prog_hash,
    generalized 4x sharded _run_final_dev (ab_t > S_half), 16B txt_key wire skip, and mcast reader pipelining."""
    import importlib
    from pathlib import Path
    import types

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.bfloat16 = "bf16"
    fake_ttnn.bfloat8_b = "bfp8_b"
    fake_ttnn.float32 = "f32"
    fake_ttnn.TILE_LAYOUT = "tile"
    fake_ttnn.ROW_MAJOR_LAYOUT = "rm"
    saved = sys.modules.get("ttnn")
    sys.modules["ttnn"] = fake_ttnn
    try:
        import h3_bh_kernels as bhk  # noqa: E402
        importlib.reload(bhk)

        eng_dir = Path(ENGINE_DIR)
        nodes_dir = Path(TOOLS_DIR)
        bhk_src = (eng_dir / "h3_bh_kernels.py").read_text(encoding="utf-8")
        h6s_src = (eng_dir / "h6_stack_fast.py").read_text(encoding="utf-8")
        srv_src = (eng_dir / "h6_server_fast.py").read_text(encoding="utf-8")
        nod_src = (nodes_dir / "h6_nodes.py").read_text(encoding="utf-8")

        # 1. Half-split RoPE exact dot-product equivalence for H3 (HDIM=128, ROT=96) and VAE (HDIM=64, ROT=48)
        for hdim, rot in ((128, 96), (64, 48)):
            half_rot = rot // 2
            q_raw = torch.randn(4, hdim, dtype=torch.float64)
            k_raw = torch.randn(4, hdim, dtype=torch.float64)
            ang = torch.randn(4, half_rot, dtype=torch.float64)
            c_r, s_r = torch.cos(ang), torch.sin(ang)
            # Adjacent-pair reference: pairs (2j, 2j+1) for j < half_rot, identity for [rot..hdim)
            cos_adj = torch.cat([c_r.repeat_interleave(2, dim=-1), torch.ones(4, hdim - rot, dtype=torch.float64)], dim=-1)
            sin_adj = torch.cat([s_r.repeat_interleave(2, dim=-1), torch.zeros(4, hdim - rot, dtype=torch.float64)], dim=-1)
            def _rot_adj(x):
                x2 = x.reshape(4, hdim // 2, 2)
                x_rot = torch.stack((-x2[..., 1], x2[..., 0]), dim=-1).reshape(4, hdim)
                return x * cos_adj + x_rot * sin_adj
            dot_adj = (_rot_adj(q_raw) * _rot_adj(k_raw)).sum(dim=-1)

            perm_hs = bhk.halfsplit_head_perm(hdim)
            cos_hs, sin_hs = bhk.to_halfsplit_rope(cos_adj.float(), sin_adj.float())
            def _rot_hs(x):
                xp = x[:, perm_hs]
                xh = torch.cat((xp[:, hdim // 2 :], xp[:, : hdim // 2]), dim=-1)
                return xp * cos_hs.double() + xh * sin_hs.double()
            dot_hs = (_rot_hs(q_raw) * _rot_hs(k_raw)).sum(dim=-1)
            assert float((dot_adj - dot_hs).abs().max()) < 1e-6

        # 2. H3 DiT wires Zero-JRot qkv_nrs_halfsplit_bfp8 (HGRP=7)
        assert "qkv_nrs_halfsplit_bfp8" in h6s_src
        assert "H3_QKV_HS_HGRP" in h6s_src

        # 3. Route 6->3 ops/blk: pool_qk_256_tiled + tiled topk_route_multiref_u32 + zero tilize/untilize in route_sparse_indices
        assert hasattr(bhk.H3BlackholeKernels, "pool_qk_256_tiled")
        rsi_body = bhk_src.split("def route_sparse_indices(")[1].split("def route_and_sparse_sdpa(")[0]
        assert "pool_qk_256_tiled" in rsi_body
        assert "tilize_with_val_padding" not in rsi_body
        assert "ttnn.untilize" not in rsi_body
        assert "h3_topk_multiref_tiled_router.cpp" in bhk_src

        # 4. Shape-invariant prog_hash across H3 kernels (no st / tensor_st / valid_st_logical in key!)
        vs_body = bhk_src.split("def v_split_bfp8(")[1].split("def addcmul_tilerow(")[0]
        assert 'key = ("v", w_t, hd_t)' in vs_body
        acm_body = bhk_src.split("def addcmul_tilerow(")[1].split("def addcmul_rmsnorm_tilerow(")[0]
        assert 'key = ("acm_1p_v2", pad_runs, w_t, p_bit, batch)' in acm_body
        acmrms_body = bhk_src.split("def addcmul_rmsnorm_tilerow(")[1].split("def addcmul_tilerow_rm(")[0]
        assert 'key = ("acmrms", pad_runs, w_t, p_bit, o_bit, pin_t, use_mcast)' in acmrms_body
        ssdpa_body = bhk_src.split("def sparse_sdpa_hifi2(")[1].split("def dense_sdpa_masked(")[0]
        assert "tensor_st," not in ssdpa_body.split("key = (")[1].split(")")[0]
        assert "valid_st_logical," not in ssdpa_body.split("key = (")[1].split(")")[0]

        # 5. Generalized 4x sharded _run_final_dev handles ab_t > S_half without _all_gather_sp!
        final_body = h6s_src.split("def _run_final_dev(")[1].split("def run_io(")[0]
        assert "_all_gather_sp" not in final_body, "_run_final_dev must stay 4x sharded even when ab_t > S_half"

        # 6. 16B txt_key wire skip over h6.sock
        assert '"txt_key": True' in srv_src
        assert "txt_key" in h6s_src
        assert "txt_key_miss" in h6s_src
        assert "txt_key" in nod_src
        assert "TXT_SP_CACHE_MAX = 4" in h6s_src

        # 7. Sparse SDPA mcast reader pipelines V[s]+K[s+1] and odd valid_skt_eff directly unlocks mm_lofi
        assert "H3_SPARSE_ODD_LOFI" in bhk_src
        mcast_body = bhk_src.split("_SPARSE_SDPA_MCAST_READER_CPP = r\"\"\"")[1].split("\"\"\"")[0]
        assert "read_k_super_async" in mcast_body
    finally:
        if saved is None:
            sys.modules.pop("ttnn", None)
        else:
            sys.modules["ttnn"] = saved


def test_floor5_wave3d_optin_stretch_contracts():
    """Floor 5 Wave 3D red-first: opt-in high-K sparse bookends, 2-slot CFG _route_caches, and opt-in MagCache."""
    import importlib
    import types
    from pathlib import Path

    fake_ttnn = types.ModuleType("ttnn")
    fake_ttnn.__path__ = []
    fake_ttnn.float32 = "float32"
    fake_ttnn.bfloat16 = "bfloat16"
    fake_ttnn.bfloat8_b = "bfloat8_b"
    fake_ttnn.int32 = "int32"
    fake_ttnn.uint32 = "uint32"
    fake_ttnn.TILE_LAYOUT = "TILE"
    fake_ttnn.ROW_MAJOR_LAYOUT = "RM"
    fake_ttnn.DRAM_MEMORY_CONFIG = "DRAM"
    fake_ttnn.deallocate = lambda *_a, **_kw: None
    fake_dev = types.ModuleType("ttnn.device")
    fake_dev.Arch = types.SimpleNamespace(BLACKHOLE="BH", WORMHOLE_B0="WH")
    fake_ttnn.device = fake_dev
    fake_attn = types.ModuleType("models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3")
    fake_attn.prepare_rope_tables = lambda c, s, hdim: (c, s)
    fake_attn.rope_channel_permutation = lambda hdim, _rot: torch.arange(hdim)
    fake_adaln = types.ModuleType("models.tt_dit.models.transformers.minimax_h3.adaln_tilerow")
    fake_adaln.tilerow_remap = lambda *a, **kw: None
    fake_tensor = types.ModuleType("models.tt_dit.utils.tensor")
    fake_tensor.prepare_for_fused_swiglu = lambda x: x
    fake_mochi = types.ModuleType("models.tt_dit.utils.mochi")
    fake_mochi.get_rot_transformation_mat = lambda *_a, **_kw: torch.eye(4)
    stubs = {
        "ttnn": fake_ttnn,
        "ttnn.device": fake_dev,
        "models.tt_dit.models.transformers.minimax_h3.attention_minimax_h3": fake_attn,
        "models.tt_dit.models.transformers.minimax_h3.adaln_tilerow": fake_adaln,
        "models.tt_dit.utils.tensor": fake_tensor,
        "models.tt_dit.utils.mochi": fake_mochi,
    }
    saved_mods = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    try:
        import h6_stack_fast as sf
        importlib.reload(sf)

        h6s_src = (Path(ENGINE_DIR) / "h6_stack_fast.py").read_text(encoding="utf-8")

        # 1. Verified dead-end experiment toggles stay pruned (100% dense bookends, no MagCache, fused QKV NRS always on)
        assert "H6_SPARSE_BOOKEND_K" not in h6s_src
        assert "H6_MAGCACHE" not in h6s_src
        assert "H6_FUSED_QKV_NRS" not in h6s_src
        assert not hasattr(sf, "_parse_sparse_bookend_k")
        assert not hasattr(sf, "magcache_should_skip")

        # 2. 2-slot CFG-safe route cache (ROUTE_CACHE_MAX_SLOTS >= 2 so cond & uncond do not evict each other!)
        assert sf.ROUTE_CACHE_MAX_SLOTS == 2
        assert "_route_caches" in h6s_src
    finally:
        for k, v in saved_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_audio_audit_build_multiref_route_plan_recognizes_cond_audio():
    """Track 1 red-first: build_multiref_route_plan maps cond_audio segments to SEG_AUDIO."""
    import h3_bh_kernels as bk

    kinds = [
        (0, 512, "text"),
        (512, 768, "cond_audio"),
        (768, 1024, "audio"),
        (1024, 8192, "video"),
    ]
    plan = bk.build_multiref_route_plan(8192, 8192, kinds=kinds)
    audio_segs = [s for s in plan["segs"] if s[2] == bk.SEG_AUDIO]
    # Both cond_audio (chunk 2..3) and target audio (chunk 3..4) must be present as SEG_AUDIO
    assert any(c0 == 2 and c1 == 3 for c0, c1, _st, _aux in audio_segs), f"cond_audio missing from segs: {plan['segs']}"
    assert any(c0 == 3 and c1 == 4 and aux == 1 for c0, c1, _st, aux in audio_segs)


def test_audio_audit_dense_audio_q_plan_mcast_and_ref_audio_4chunk():
    """Track 1 red-first: plan exposes audio_q_range, mcast excludes dense audio Q chunks, ref_audio <=4 chunks forced."""
    import h3_bh_kernels as bk

    # 1. build_multiref_route_plan exposes target audio_q_range (exclude ref_audio from target range)
    kinds = [
        (0, 768, "text"),           # chunks 0..3
        (768, 1792, "ref_audio"),   # chunks 3..7 (4 chunks!)
        (1792, 2048, "audio"),      # chunk 7..8
        (2048, 33792, "video"),     # chunks 8..132
    ]
    plan = bk.build_multiref_route_plan(33792, 33792, kinds=kinds)
    assert plan.get("audio_q_range") == (7, 8), f"Expected audio_q_range=(7, 8), got {plan.get('audio_q_range')}"

    # 2. ref_audio with 4 chunks (slen <= 4) must force ALL 4 chunks (3, 4, 5, 6), not just endpoints (3, 6)!
    scores = torch.zeros(plan["n_k"], dtype=torch.bfloat16)
    routed = bk.simulate_multiref_route_row(scores, q_group_idx=20, plan=plan, k_active=32)
    for rc in (3, 4, 5, 6):
        assert rc in routed, f"ref_audio middle chunk {rc} was dropped! routed={routed}"

    # 3. plan_sparse_sdpa_zcmcast_groups excludes dense audio Q chunks from multicast groups (marks them unicast, exact cover)
    core_tasks, _max_t = bk.plan_sparse_sdpa_zcmcast_groups(
        1, 10, 132, 11, 10, sub_w=5, exclude_q_range=(7, 8)
    )
    seen = set()
    for tasks in core_tasks.values():
        for packed in tasks:
            is_mc = (packed & bk.SPARSE_MCAST_FLAG_BIT) != 0
            g = packed & bk.SPARSE_MCAST_TASK_MASK
            q_chunk = g % 132
            assert g not in seen, f"Duplicate task g={g}"
            seen.add(g)
            if q_chunk == 7:
                assert not is_mc, "Dense audio Q chunk 7 must NOT be placed in a multicast group!"
    assert len(seen) == 10 * 132


def test_saudit_normalize_ref_audio_1d_empty_and_dense_q_l1_bound():
    """/saudit VULN-3 & VULN-4 red-first: 1D waveform normalized cleanly, empty batch/ch rejected, C++ L1 active_k clamped."""
    from pathlib import Path
    import pytest
    import h3_3card_nodes as nodes

    # VULN-4: 1D waveform [L] must expand to [1, 2, L] (not slice to 1 sample and crash!)
    w1d = torch.linspace(-0.5, 0.5, 1600, dtype=torch.float32)
    out1d = nodes._normalize_ref_audio_stereo(w1d)
    assert tuple(out1d.shape) == (1, 2, 1600)
    assert torch.allclose(out1d[0, 0], w1d) and torch.allclose(out1d[0, 1], w1d)

    # Empty batch or zero channels must raise clean ValueError
    with pytest.raises(ValueError, match="waveform"):
        nodes._normalize_ref_audio_stereo(torch.zeros((0, 2, 100)))
    with pytest.raises(ValueError, match="waveform"):
        nodes._normalize_ref_audio_stereo(torch.zeros((1, 0, 100)))

    # VULN-3: C++ dense_q mcast reader clamps active_k <= 1024 before writing uniq_list in 4096B L1 scratch
    src = (Path(ENGINE_DIR) / "h3_bh_kernels.py").read_text(encoding="utf-8")
    mcast_src = src.split('_SPARSE_SDPA_MCAST_READER_CPP = r"""')[1].split('"""')[0]
    idx = mcast_src.index("if (!is_mc) {")
    snippet = mcast_src[idx : idx + 450]
    assert "1024u" in snippet, "Missing defensive active_k <= 1024u clamp before uniq_list write"
    assert "n_k_total > 0" in snippet, "Missing defensive n_k_total > 0 guard before n_k_total - 1"
