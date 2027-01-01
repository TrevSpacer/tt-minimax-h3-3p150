# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Unit and workflow-schema tests for the tt_minimax_h3 ComfyUI custom-node pack."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

TOOLS_DIR = Path(__file__).resolve().parent.parent / "comfyui"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import tt_minimax_h3.nodes as h3_pack  # noqa: E402

DIM_HD_W = 1280
DIM_HD_H = 704
DIM_ODD_IN_W = 1270
DIM_ODD_IN_H = 710
DIM_SNAPPED_W = 1280
DIM_SNAPPED_H = 704
FRAMES_5 = 5
FRAMES_39 = 39
FRAMES_141 = 141
FRAMES_243 = 243
FRAMES_ILLEGAL_100 = 100
FRAMES_SNAPPED_107 = 107
SEED_DEFAULT = 7919
STEPS_V3 = 10
STEPS_16 = 16
CFG_V3 = 1.6
ETA_V3 = 0.25
SIGMA_V3 = 0.75
SIGMA_MAX_V3 = 0.96
SHIFT_V_FAST48 = 8.0
SHIFT_V_LEGACY12 = 12.0
SIGMA_CINEMA = 0.82
SIGMA_FINAL_FULL = 0.0
STRIDE_TWO = 2
STRIDE_ONE = 1
EXPECTED_TEMPLATE_COUNT = 4


class _FakeNodeOutput:
    """Mimics ComfyUI V3 io.NodeOutput (exposes .result tuple, no __len__ or __getitem__)."""

    def __init__(self, *items):
        self.result = tuple(items)


class _FakeModel:
    def __init__(self, name: str):
        self.name = name
        self.clones = 0
        self.patches: list[str] = []

    def clone(self):
        self.clones += 1
        c = _FakeModel(f"{self.name}#clone{self.clones}")
        c.patches = list(self.patches)
        return c


def test_resolve_mode_and_profile_labels_and_raw_keys() -> None:
    assert h3_pack.resolve_mode_key(h3_pack.DEFAULT_MODE_LABEL) == "fl2va"
    assert h3_pack.resolve_mode_key("fl2va") == "fl2va"
    assert h3_pack.resolve_mode_key("ref2va") == "ref2va"
    with pytest.raises(ValueError, match="mode"):
        h3_pack.resolve_mode_key("invalid_mode")

    assert h3_pack.resolve_profile_key(h3_pack.DEFAULT_PROFILE_LABEL) == "bfp8_sparse"
    assert h3_pack.resolve_profile_key("bfp8_sparse") == "bfp8_sparse"
    assert h3_pack.resolve_profile_key("pristine") == "pristine"
    assert h3_pack.resolve_profile_key("pristine_hifi4") == "pristine_hifi4"
    assert h3_pack.resolve_profile_key("pristine_bf16") == "pristine_bf16"
    assert h3_pack.resolve_profile_key("pristine_bf16_hifi4") == "pristine_bf16_hifi4"
    for key, label in h3_pack.PROFILE_TABLE:
        assert h3_pack.resolve_profile_key(label) == key
    with pytest.raises(ValueError, match="profile"):
        h3_pack.resolve_profile_key("bogus_profile")


def test_resolve_canvas_and_duration_snapping() -> None:
    assert h3_pack.resolve_canvas(h3_pack.DEFAULT_CANVAS_LABEL, DIM_ODD_IN_W, DIM_ODD_IN_H) == (
        DIM_HD_W,
        DIM_HD_H,
    )
    assert h3_pack.resolve_canvas(
        h3_pack.CUSTOM_CANVAS_LABEL, DIM_ODD_IN_W, DIM_ODD_IN_H
    ) == (DIM_SNAPPED_W, DIM_SNAPPED_H)
    for label, dims in h3_pack.CANVAS_PRESETS.items():
        if dims is not None:
            w, h = h3_pack.resolve_canvas(label, DIM_HD_W, DIM_HD_H)
            assert w % h3_pack.CANVAS_MULTIPLE == 0
            assert h % h3_pack.CANVAS_MULTIPLE == 0

    assert h3_pack.resolve_duration(h3_pack.DEFAULT_DURATION_LABEL, FRAMES_39) == FRAMES_141
    assert h3_pack.resolve_duration(h3_pack.CUSTOM_DURATION_LABEL, FRAMES_5) == FRAMES_5
    assert h3_pack.resolve_duration(h3_pack.CUSTOM_DURATION_LABEL, FRAMES_ILLEGAL_100) == FRAMES_SNAPPED_107
    assert h3_pack.resolve_duration(h3_pack.CUSTOM_DURATION_LABEL, FRAMES_243) == FRAMES_243
    for label, frames in h3_pack.DURATION_PRESETS.items():
        if frames is not None:
            got = h3_pack.resolve_duration(label, FRAMES_141)
            assert (got - FRAMES_5) % h3_pack.FRAME_GRID_STEP == 0


def test_prompt_builder_formats_structured_schema_and_anti_clay() -> None:
    node = h3_pack.TTMiniMaxH3PromptBuilder()
    pos, neg = node.build(
        action_and_scene="A warrior steps forward through drifting rain and lifts his iron sword.",
        camera_and_style="Slow dolly-in, 35mm anamorphic film grain.",
        soundscape="Steady rain on wet stone and distant wind. No voices.",
        music="N/A",
        first_frame_anchor=True,
        auto_mid_motion=True,
        blender_anti_clay=False,
        negative_preset=h3_pack.DEFAULT_NEGATIVE_LABEL,
        extra_negative="watermark",
    )
    assert pos.startswith("For the target video, at 0.00 seconds into the target video, <Picture 1>")
    assert "integrated_multimodal_description:" in pos
    assert "[Shot 1] Already in continuous motion at 0.00 seconds" in pos
    assert "overall_soundscape:\nSteady rain on wet stone" in pos
    assert "non_diegetic_music:\nN/A" in pos
    assert "watermark" in neg and "temporal jitter" in neg
    # Default negative must never strip golden-hour color or crush dusk shadow midtones
    assert "oversaturated" not in neg and "muddy shadows" not in neg

    # Idempotent when user already provides full structured headers
    pos_idem, _ = node.build(
        action_and_scene=pos,
        camera_and_style="",
        soundscape="",
        music="N/A",
        first_frame_anchor=True,
        auto_mid_motion=True,
        blender_anti_clay=False,
        negative_preset=h3_pack.DEFAULT_NEGATIVE_LABEL,
    )
    assert pos_idem.count("integrated_multimodal_description:") == 1
    assert pos_idem.count("Already in continuous motion") == 1

    # Blender anti-clay mode adds both positive transformation guard and clay negatives
    pos_clay, neg_clay = node.build(
        action_and_scene="<Picture 1> warrior orbits smoothly following <Video 1>.",
        camera_and_style="Live-action 35mm film.",
        soundscape="Footsteps on gravel.",
        music="N/A",
        first_frame_anchor=False,
        auto_mid_motion=True,
        blender_anti_clay=True,
        negative_preset=h3_pack.BLENDER_NEGATIVE_LABEL,
    )
    assert "Do NOT render grey clay" in pos_clay
    assert "gray clay render" in neg_clay and "viewport wireframe" in neg_clay


def test_unwrap_node_output_handles_v3_and_v1() -> None:
    v3 = _FakeNodeOutput("alpha", "beta")
    assert h3_pack.unwrap_node_output(v3) == ("alpha", "beta")
    assert h3_pack.unwrap_node_output(("gamma",)) == ("gamma",)


def test_stack_loader_scopes_skip_caches_and_autoswitches(monkeypatch, tmp_path) -> None:
    h3_pack.clear_stack_cache()
    sock_path = str(tmp_path / "h6.sock")
    ready_path = tmp_path / "h6.ready"
    ready_path.write_text(
        json.dumps(
            {
                "ckpt": "./models/diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors",
                "profile": "bfp8_sparse",
                "dram_free_mib_per_card": 19020.7,
            }
        ),
        encoding="utf-8",
    )

    observed_bw_modes: list[str] = []
    unet_loads: list[str] = []
    switched_ckpts: list[tuple[str, str]] = []
    switched_profiles: list[str] = []
    pool_resets: list[str] = []

    def fake_load_unet(ckpt_name: str):
        observed_bw_modes.append(os.environ.get("H3_BLOCK_WEIGHTS", ""))
        unet_loads.append(ckpt_name)
        return _FakeModel(ckpt_name)

    def fake_load_vae(vae_name: str):
        return SimpleNamespace(name=vae_name)

    def fake_wrap_dit(model, sock: str):
        m = model.clone()
        m.patches.append(f"dit:{sock}")
        return m

    def fake_switch_profile(model, sock: str, profile: str):
        switched_profiles.append(profile)
        m = model.clone()
        m.patches.append(f"prof:{profile}")
        return m

    def fake_sigma_shift(model, shift_v: float, shift_a: float):
        m = model.clone()
        m.patches.append(f"shift:{shift_v}/{shift_a}")
        return m

    def fake_wrap_vae(vae, sock: str, tile_size: int):
        return SimpleNamespace(name=vae.name, sock=sock, tile_size=tile_size)

    def fake_load_clip(url: str, timeout_s: int):
        return SimpleNamespace(url=url, timeout_s=timeout_s)

    def fake_server_stat(sock: str):
        return json.loads(ready_path.read_text(encoding="utf-8"))

    def fake_switch_ckpt(mode: str, profile: str):
        switched_ckpts.append((mode, profile))
        ckpt = h3_pack.MODE_CKPT_FILES[mode]
        ready_path.write_text(
            json.dumps({"ckpt": f"./models/diffusion_models/{ckpt}", "profile": profile}),
            encoding="utf-8",
        )

    monkeypatch.setenv("H3_BLOCK_WEIGHTS", "load")
    monkeypatch.setattr(
        h3_pack,
        "_RUNTIME_HOOKS",
        h3_pack._StackHooks(
            load_unet=fake_load_unet,
            load_vae=fake_load_vae,
            wrap_dit=fake_wrap_dit,
            switch_profile=fake_switch_profile,
            sigma_shift=fake_sigma_shift,
            wrap_vae=fake_wrap_vae,
            load_clip=fake_load_clip,
            server_stat=fake_server_stat,
            switch_ckpt=fake_switch_ckpt,
            reset_sock_pool=lambda s: pool_resets.append(s),
        ),
    )

    loader = h3_pack.TTMiniMaxH3StackLoader()
    # First call: fl2va already live -> 0 ckpt switches, H3_BLOCK_WEIGHTS=skip scoped & restored
    m1, clip1, vvae1, avae1, w1, h1, l1, info1 = loader.load(
        mode=h3_pack.DEFAULT_MODE_LABEL,
        profile=h3_pack.DEFAULT_PROFILE_LABEL,
        canvas=h3_pack.DEFAULT_CANVAS_LABEL,
        duration=h3_pack.DEFAULT_DURATION_LABEL,
        auto_switch_ckpt=True,
        h6_sock=sock_path,
    )
    assert os.environ.get("H3_BLOCK_WEIGHTS") == "load"
    assert observed_bw_modes == ["skip"]
    assert switched_ckpts == []
    assert switched_profiles == ["bfp8_sparse"]
    assert (w1, h1, l1) == (DIM_HD_W, DIM_HD_H, FRAMES_141)
    assert "fl2va" in info1 and "bfp8_sparse" in info1
    assert clip1.url == h3_pack.DEFAULT_CARD2_URL
    assert vvae1.tile_size == h3_pack.DEFAULT_VAE_TILE_SIZE
    assert avae1.name == h3_pack.DEFAULT_AUDIO_VAE

    # Second identical call hits host shell cache (no second UNETLoader read!)
    loader.load(
        mode=h3_pack.DEFAULT_MODE_LABEL,
        profile=h3_pack.DEFAULT_PROFILE_LABEL,
        canvas=h3_pack.DEFAULT_CANVAS_LABEL,
        duration=h3_pack.DEFAULT_DURATION_LABEL,
        auto_switch_ckpt=True,
        h6_sock=sock_path,
    )
    assert len(unet_loads) == 1

    # Mismatch with auto_switch_ckpt=False must refuse loudly
    with pytest.raises(RuntimeError, match="h3-ckpt ref2va bfp8_sparse"):
        loader.load(
            mode="ref2va",
            profile="bfp8_sparse",
            canvas=h3_pack.DEFAULT_CANVAS_LABEL,
            duration=h3_pack.DEFAULT_DURATION_LABEL,
            auto_switch_ckpt=False,
            h6_sock=sock_path,
        )

    # Mismatch with auto_switch_ckpt=True triggers h3-ckpt and resets socket pool
    _, _, _, _, _, _, _, info2 = loader.load(
        mode="ref2va",
        profile="bfp8_sparse",
        canvas=h3_pack.DEFAULT_CANVAS_LABEL,
        duration=h3_pack.DEFAULT_DURATION_LABEL,
        auto_switch_ckpt=True,
        h6_sock=sock_path,
    )
    assert switched_ckpts == [("ref2va", "bfp8_sparse")]
    assert pool_resets == [sock_path]
    assert "ref2va" in info2
    assert len(unet_loads) == 2


def test_cinema_sampler_wires_locked_tiers_and_handles_optional_negative(monkeypatch) -> None:
    calls: dict[str, tuple] = {}

    def fake_build_noise(seed: int):
        calls["noise"] = (seed,)
        return f"NOISE:{seed}"

    def fake_sigma_shift(model, shift_v: float, shift_a: float):
        calls["sigma_shift"] = (model, shift_v, shift_a)
        return f"{model}@shift({shift_v},{shift_a})"

    def fake_build_sigmas(model, scheduler: str, steps: int):
        calls["sigmas"] = (model, scheduler, steps)
        return f"SIGMAS:{scheduler}:{steps}"

    def fake_build_sampler(eta: float, sampler_name: str, seed: int):
        calls["sampler"] = (eta, sampler_name, seed)
        return f"SAMPLER:{sampler_name}:{eta}:{seed}"

    def fake_build_av_guider(model, pos, neg, mode, cfg_v, cfg_a, smin, smax, apg_eta, apg_norm, stride):
        calls["av_guider"] = (model, mode, cfg_v, cfg_a, smin, smax, stride, neg)
        return "AV_GUIDER"

    def fake_build_basic_guider(model, pos):
        calls["basic_guider"] = (model, pos)
        return "BASIC_GUIDER"

    def fake_zero_out(pos):
        calls["zero_out"] = (pos,)
        return "ZERO_NEG"

    monkeypatch.setattr(
        h3_pack,
        "_SAMPLER_HOOKS",
        h3_pack._SamplerHooks(
            build_noise=fake_build_noise,
            build_sigmas=fake_build_sigmas,
            build_sampler=fake_build_sampler,
            build_av_guider=fake_build_av_guider,
            build_basic_guider=fake_build_basic_guider,
            zero_out_cond=fake_zero_out,
            sigma_shift=fake_sigma_shift,
        ),
    )

    node = h3_pack.TTMiniMaxH3CinemaSampler()
    noise, guider, sampler, sigmas = node.setup(
        model="M",
        positive="POS",
        tier=h3_pack.DEFAULT_TIER_LABEL,
        seed=SEED_DEFAULT,
        negative=None,
    )
    assert noise == f"NOISE:{SEED_DEFAULT}"
    assert guider == "AV_GUIDER"
    assert sampler == f"SAMPLER:multistep/res_2m:{ETA_V3}:{SEED_DEFAULT}"
    assert sigmas == f"SIGMAS:beta57:{STEPS_V3}"
    assert calls["sigma_shift"] == ("M", SHIFT_V_FAST48, h3_pack.DEFAULT_SHIFT_AUDIO)
    assert calls["sigmas"] == (f"M@shift({SHIFT_V_FAST48},{h3_pack.DEFAULT_SHIFT_AUDIO})", "beta57", STEPS_V3)
    assert calls["zero_out"] == ("POS",)
    assert calls["av_guider"] == (
        f"M@shift({SHIFT_V_FAST48},{h3_pack.DEFAULT_SHIFT_AUDIO})",
        "apg",
        CFG_V3,
        h3_pack.DEFAULT_CFG_AUDIO,
        SIGMA_V3,
        SIGMA_MAX_V3,
        STRIDE_ONE,
        "ZERO_NEG",
    )

    # Unguided daily tier skips AV guider and uses BasicGuider
    calls.clear()
    _, guider_u, _, sigmas_u = node.setup(
        model="M",
        positive="POS",
        tier=h3_pack.UNGUIDED_TIER_LABEL,
        seed=SEED_DEFAULT,
        negative="NEG",
    )
    assert guider_u == "BASIC_GUIDER"
    assert sigmas_u == f"SIGMAS:beta57:{STEPS_V3}"
    assert "av_guider" not in calls

    # Fast-48s default, Smart-12 Option A, legacy label alias, and Final 16st resolve cleanly
    draft_spec = h3_pack.resolve_tier("draft")
    assert draft_spec.key == "fast48_pristine"
    assert draft_spec.steps == STEPS_V3 and draft_spec.sigma_min == SIGMA_V3 and draft_spec.sigma_max == SIGMA_MAX_V3
    assert draft_spec.uncond_reuse_stride == STRIDE_ONE and draft_spec.shift_video == SHIFT_V_FAST48
    legacy_spec = h3_pack.resolve_tier("Sub-90s Cinema Master v3 (10st res_2m, APG s>=0.98 stride=2) [Default]")
    assert legacy_spec.key == "fast48_pristine"
    opt_a = h3_pack.resolve_tier("smart12_cinema")
    assert opt_a.steps == 12 and opt_a.shift_video == SHIFT_V_LEGACY12 and opt_a.sigma_min == 0.75 and opt_a.uncond_reuse_stride == STRIDE_ONE
    final_spec = h3_pack.resolve_tier("final")
    assert final_spec.key == "final_16_full"
    assert final_spec.steps == STEPS_16 and final_spec.sigma_min == SIGMA_FINAL_FULL and final_spec.uncond_reuse_stride == STRIDE_ONE
    assert final_spec.shift_video == SHIFT_V_LEGACY12

    # Extreme Action 16-step tier uses shift_video=12.0, sigma_min=0.82 and stride=1
    calls.clear()
    _, guider_e, _, sigmas_e = node.setup(
        model="M",
        positive="POS",
        tier=h3_pack.EXTREME_ACTION_TIER_LABEL,
        seed=SEED_DEFAULT,
        negative="NEG",
    )
    assert guider_e == "AV_GUIDER"
    assert sigmas_e == f"SIGMAS:beta57:{STEPS_16}"
    assert calls["sigma_shift"] == ("M", SHIFT_V_LEGACY12, h3_pack.DEFAULT_SHIFT_AUDIO)
    assert calls["av_guider"] == (
        f"M@shift({SHIFT_V_LEGACY12},{h3_pack.DEFAULT_SHIFT_AUDIO})",
        "apg",
        CFG_V3,
        h3_pack.DEFAULT_CFG_AUDIO,
        SIGMA_CINEMA,
        1.0,
        STRIDE_ONE,
        "NEG",
    )


def test_example_workflows_valid_schema() -> None:
    wf_dir = TOOLS_DIR / "tt_minimax_h3" / "example_workflows"
    files = sorted(wf_dir.glob("*.json"))
    assert len(files) >= EXPECTED_TEMPLATE_COUNT, f"Expected >= {EXPECTED_TEMPLATE_COUNT} templates in {wf_dir}"
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        assert "nodes" in data and "links" in data, f"{path.name}: missing nodes/links"
        nodes_by_id = {n["id"]: n for n in data["nodes"]}
        assert len(nodes_by_id) == len(data["nodes"]), f"{path.name}: duplicate node IDs"
        node_types = {n["type"] for n in data["nodes"]}
        is_image_only = "TTMiniMaxH3ImageGenerate" in node_types and "TTMiniMaxH3StackLoader" not in node_types
        is_stack_switch = "TTMiniMaxH3StackSwitch" in node_types and "TTMiniMaxH3StackLoader" not in node_types
        is_standalone_upscale = bool(
            {"TTMiniMaxH3SeedVR2Upscale", "TTMiniMaxH3VideoUltimateUpscale"} & node_types
        ) and "TTMiniMaxH3StackLoader" not in node_types
        is_batch_upscale = (
            "TTMiniMaxH3SeedVR2BatchUpscale" in node_types and "TTMiniMaxH3StackLoader" not in node_types
        )
        if is_image_only:
            assert "SaveImage" in node_types, f"{path.name}: missing SaveImage"
        elif is_stack_switch:
            assert "TTMiniMaxH3StackSwitch" in node_types
        elif is_batch_upscale:
            assert "TTMiniMaxH3SeedVR2BatchUpscale" in node_types
        elif is_standalone_upscale:
            assert "LoadVideo" in node_types, f"{path.name}: standalone upscaler missing LoadVideo"
            assert "SaveVideo" in node_types, f"{path.name}: standalone upscaler missing SaveVideo"
        else:
            assert "TTMiniMaxH3StackLoader" in node_types, f"{path.name}: missing TTMiniMaxH3StackLoader"
            assert "TTMiniMaxH3CinemaSampler" in node_types, f"{path.name}: missing TTMiniMaxH3CinemaSampler"
            assert "SamplerCustomAdvanced" in node_types, f"{path.name}: missing SamplerCustomAdvanced"
            assert "SaveVideo" in node_types, f"{path.name}: missing SaveVideo"
        for link in data["links"]:
            link_id, src_id, src_slot, dst_id, dst_slot, link_type = link
            assert src_id in nodes_by_id, f"{path.name}: link {link_id} unknown src {src_id}"
            assert dst_id in nodes_by_id, f"{path.name}: link {link_id} unknown dst {dst_id}"
            assert isinstance(link_type, str) and link_type, f"{path.name}: link {link_id} bad type"
            assert src_slot >= 0 and dst_slot >= 0


def test_remote_generator_payload_encoding_and_response(monkeypatch) -> None:
    import io
    import numpy as np

    captured: dict[str, object] = {}

    def fake_post(url: str, payload: dict, timeout_s: int):
        captured["url"] = url
        captured["payload"] = payload
        captured["timeout_s"] = timeout_s
        return b"FAKE_MP4_BYTES", '{"ok":true,"wall_s":12.3}'

    monkeypatch.setattr(h3_pack, "_REMOTE_POST_FN", fake_post)
    monkeypatch.setattr(h3_pack, "_REMOTE_VIDEO_WRAP_FN", lambda b: ("WRAPPED_VIDEO", len(b)))

    node = h3_pack.TTMiniMaxH3GenerateRemote()
    img = np.zeros((1, 16, 16, 3), dtype=np.float32)
    vid = SimpleNamespace(get_stream_source=lambda: io.BytesIO(b"FAKE_VID_STREAM"))
    aud = {"waveform": np.zeros((1, 2, 160), dtype=np.float32), "sample_rate": 32000}

    out_vid, out_metrics = node.generate(
        mode=h3_pack.REMOTE_MODE_LABELS[2],
        profile=h3_pack.DEFAULT_PROFILE_LABEL,
        tier=h3_pack.DEFAULT_TIER_LABEL,
        canvas=h3_pack.DEFAULT_CANVAS_LABEL,
        duration=h3_pack.DURATION_LABELS[4],
        seed=SEED_DEFAULT,
        positive_prompt="<Picture 1> moves like <Video 1>",
        negative_prompt="gray clay render",
        ref_image_1=img,
        ref_video_1=vid,
        ref_audio_1=aud,
        server_url="http://127.0.0.1:8197",
        timeout_s=600,
    )
    assert out_vid == ("WRAPPED_VIDEO", len(b"FAKE_MP4_BYTES"))
    assert "wall_s" in out_metrics
    pl = captured["payload"]
    assert pl["mode"] == "ref2va"
    assert pl["profile"] == "bfp8_sparse"
    assert pl["tier"] == "fast48_pristine"
    assert (pl["width"], pl["height"], pl["length"]) == (DIM_HD_W, DIM_HD_H, FRAMES_5)
    assert len(pl["ref_images_b64"]) == 1
    assert len(pl["ref_videos_b64"]) == 1
    assert len(pl["ref_audios_b64"]) == 1


def test_remote_workflows_valid_schema() -> None:
    rem_dir = TOOLS_DIR / "tt_minimax_h3" / "remote_workflows"
    files = sorted(rem_dir.glob("*.json"))
    assert len(files) >= EXPECTED_TEMPLATE_COUNT
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        nodes_by_id = {n["id"]: n for n in data["nodes"]}
        node_types = {n["type"] for n in data["nodes"]}
        is_image_only = "TTMiniMaxH3ImageGenerate" in node_types and "TTMiniMaxH3GenerateRemote" not in node_types
        is_stack_switch = "TTMiniMaxH3StackSwitch" in node_types and "TTMiniMaxH3GenerateRemote" not in node_types
        is_standalone_upscale = bool(
            {"TTMiniMaxH3SeedVR2Upscale", "TTMiniMaxH3VideoUltimateUpscale"} & node_types
        ) and "TTMiniMaxH3GenerateRemote" not in node_types
        if is_image_only:
            assert "SaveImage" in node_types, f"{path.name}: image workflow missing SaveImage"
        elif is_stack_switch:
            assert "TTMiniMaxH3StackSwitch" in node_types
        elif is_standalone_upscale:
            assert "LoadVideo" in node_types, f"{path.name}: remote standalone upscaler missing LoadVideo"
            assert "SaveVideo" in node_types, f"{path.name}: remote standalone upscaler missing SaveVideo"
        else:
            assert "TTMiniMaxH3GenerateRemote" in node_types, f"{path.name}: missing TTMiniMaxH3GenerateRemote"
            assert "TTMiniMaxH3PromptBuilder" in node_types, f"{path.name}: missing TTMiniMaxH3PromptBuilder"
            assert "SaveVideo" in node_types, f"{path.name}: missing SaveVideo"
        for link in data["links"]:
            link_id, src_id, src_slot, dst_id, dst_slot, link_type = link
            assert src_id in nodes_by_id and dst_id in nodes_by_id
            assert src_slot >= 0 and dst_slot >= 0 and link_type
        for n in data["nodes"]:
            for v in n.get("widgets_values") or []:
                if isinstance(v, str) and ":8199" in v:
                    assert not v.startswith("http://192." + "168."), f"{path.name}: private LAN URL {v!r}"
    master_wf = json.loads((rem_dir / "07-MASTER-FLUX3-to-H3-Sub90s-Video.json").read_text(encoding="utf-8"))
    flux_nodes = [n for n in master_wf["nodes"] if n["type"] == "TTFlux3Generate"]
    assert len(flux_nodes) == 1
    assert [inp["name"] for inp in flux_nodes[0]["inputs"]] == [
        "ref_image_1",
        "ref_image_2",
        "ref_image_3",
        "ref_image_4",
    ]
    for expected_rem in (
        "08-H3-Image-4K-16MP-T2I.json",
        "09-H3-Image-1Ref-4K-Edit.json",
        "10-H3-Image-16Ref-4MP-Edit.json",
        "11-MASTER-H3-Image-to-H3-Video.json",
    ):
        assert (rem_dir / expected_rem).is_file(), f"Missing remote H3-Image template: {expected_rem}"


def test_stack_loader_same_mode_bfp8_pristine_bf16_autoswitch(monkeypatch, tmp_path) -> None:
    """Red-first gate (P1 #6): same-mode switch between BFP8 and pristine_bf16 requires h3-ckpt restart."""
    h3_pack.clear_stack_cache()
    sock_path = str(tmp_path / "h6.sock")
    ready_path = tmp_path / "h6.ready"
    ready_path.write_text(
        json.dumps(
            {
                "ckpt": "./models/diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors",
                "profile": "bfp8_sparse",
                "dram_free_mib_per_card": 19020.7,
            }
        ),
        encoding="utf-8",
    )
    switched_ckpts: list[tuple[str, str]] = []
    pool_resets: list[str] = []

    def fake_switch_ckpt(mode: str, profile: str):
        switched_ckpts.append((mode, profile))
        ckpt = h3_pack.MODE_CKPT_FILES[mode]
        ready_path.write_text(
            json.dumps({"ckpt": f"./models/diffusion_models/{ckpt}", "profile": profile}),
            encoding="utf-8",
        )

    monkeypatch.setattr(
        h3_pack,
        "_RUNTIME_HOOKS",
        h3_pack._StackHooks(
            load_unet=lambda ck: _FakeModel(ck),
            load_vae=lambda vn: SimpleNamespace(name=vn),
            wrap_dit=lambda m, s: m.clone(),
            switch_profile=lambda m, s, p: m.clone(),
            sigma_shift=lambda m, sv, sa: m.clone(),
            wrap_vae=lambda v, s, ts: SimpleNamespace(name=v.name, tile_size=ts),
            load_clip=lambda u, t: SimpleNamespace(url=u),
            server_stat=lambda s: json.loads(ready_path.read_text(encoding="utf-8")),
            switch_ckpt=fake_switch_ckpt,
            reset_sock_pool=lambda s: pool_resets.append(s),
        ),
    )

    loader = h3_pack.TTMiniMaxH3StackLoader()
    # Same mode (fl2va) but bfp8_sparse -> pristine_bf16 with auto_switch_ckpt=False must raise!
    with pytest.raises(RuntimeError, match="pristine_bf16"):
        loader.load(
            mode="fl2va",
            profile="pristine_bf16",
            canvas=h3_pack.DEFAULT_CANVAS_LABEL,
            duration=h3_pack.DEFAULT_DURATION_LABEL,
            auto_switch_ckpt=False,
            h6_sock=sock_path,
        )

    # With auto_switch_ckpt=True, it must trigger switch_ckpt("fl2va", "pristine_bf16") and reset_sock_pool
    loader.load(
        mode="fl2va",
        profile="pristine_bf16",
        canvas=h3_pack.DEFAULT_CANVAS_LABEL,
        duration=h3_pack.DEFAULT_DURATION_LABEL,
        auto_switch_ckpt=True,
        h6_sock=sock_path,
    )
    assert switched_ckpts == [("fl2va", "pristine_bf16")]
    assert pool_resets == [sock_path]

    # Switching back pristine_bf16 -> bfp8_sparse must also restart via h3-ckpt
    loader.load(
        mode="fl2va",
        profile="bfp8_sparse",
        canvas=h3_pack.DEFAULT_CANVAS_LABEL,
        duration=h3_pack.DEFAULT_DURATION_LABEL,
        auto_switch_ckpt=True,
        h6_sock=sock_path,
    )
    assert switched_ckpts == [("fl2va", "pristine_bf16"), ("fl2va", "bfp8_sparse")]

    # Same weight family: bfp8_sparse -> pristine_hifi4 must NOT restart via h3-ckpt (0 B instant RPC switch)
    loader.load(
        mode="fl2va",
        profile="pristine_hifi4",
        canvas=h3_pack.DEFAULT_CANVAS_LABEL,
        duration=h3_pack.DEFAULT_DURATION_LABEL,
        auto_switch_ckpt=False,
        h6_sock=sock_path,
    )
    assert switched_ckpts == [("fl2va", "pristine_bf16"), ("fl2va", "bfp8_sparse")]

    # Crossing BFP8 -> BF16 weight family (pristine_hifi4 -> pristine_bf16_hifi4) requires h3-ckpt restart
    ready_path.write_text(
        json.dumps({"ckpt": "./models/diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors", "profile": "pristine_hifi4"}),
        encoding="utf-8",
    )
    loader.load(
        mode="fl2va",
        profile="pristine_bf16_hifi4",
        canvas=h3_pack.DEFAULT_CANVAS_LABEL,
        duration=h3_pack.DEFAULT_DURATION_LABEL,
        auto_switch_ckpt=True,
        h6_sock=sock_path,
    )
    assert switched_ckpts == [
        ("fl2va", "pristine_bf16"),
        ("fl2va", "bfp8_sparse"),
        ("fl2va", "pristine_bf16_hifi4"),
    ]

    # Within BF16 weight family: pristine_bf16_hifi4 -> pristine_bf16 is instant (no h3-ckpt restart)
    loader.load(
        mode="fl2va",
        profile="pristine_bf16",
        canvas=h3_pack.DEFAULT_CANVAS_LABEL,
        duration=h3_pack.DEFAULT_DURATION_LABEL,
        auto_switch_ckpt=False,
        h6_sock=sock_path,
    )
    assert len(switched_ckpts) == 3


def test_reset_sock_pool_uses_real_drop_and_resets_card_sock() -> None:
    """Red-first gate (P2 #12 + Wave 3): _reset_sock_pool must call _H6SockPool.drop(sock) and close _Card.sock."""
    nodes_src = (TOOLS_DIR / "tt_minimax_h3" / "nodes.py").read_text(encoding="utf-8")
    start = nodes_src.index("def _reset_sock_pool(")
    end = nodes_src.index("return _StackHooks(", start)
    body = nodes_src[start:end]
    assert ".close_all()" not in body, "_H6SockPool has .drop(sock), not .close_all()"
    assert "_H6SockPool" in body and "_H6_SOCK_POOL" not in body, "_reset_sock_pool must reference _H6SockPool, not _H6_SOCK_POOL"
    assert ".drop(sock)" in body, "_reset_sock_pool must call _H6SockPool.drop(sock)"
    assert "_Card.close()" not in body, "_Card has no .close() method; must close _Card.sock and clear ident/ctx_lru"


def test_stack_loader_arms_runtime_fast_paths_before_conditioning(monkeypatch, tmp_path) -> None:
    """Wave 1A red-first: TTMiniMaxH3StackLoader.load() must arm runtime fast paths (incl. parallel ref conditioning)
    before MiniMaxH3ImageToVideo executes on Run 1."""
    h3_pack.clear_stack_cache()
    sock_path = str(tmp_path / "h6.sock")
    ready_path = tmp_path / "h6.ready"
    ready_path.write_text(
        json.dumps({"ckpt": "minimax_h3_fl2va_pruned_bf16.safetensors", "profile": "bfp8_sparse"}),
        encoding="utf-8",
    )
    armed = [0]
    monkeypatch.setattr(
        h3_pack,
        "_RUNTIME_HOOKS",
        h3_pack._StackHooks(
            load_unet=lambda ck: _FakeModel(ck),
            load_vae=lambda vn: SimpleNamespace(name=vn),
            wrap_dit=lambda m, s: m.clone(),
            switch_profile=lambda m, s, p: m.clone(),
            sigma_shift=lambda m, sv, sa: m.clone(),
            wrap_vae=lambda v, s, ts: SimpleNamespace(name=v.name, tile_size=ts),
            load_clip=lambda u, t: SimpleNamespace(url=u),
            server_stat=lambda s: json.loads(ready_path.read_text(encoding="utf-8")),
            switch_ckpt=lambda m, p: None,
            reset_sock_pool=lambda s: None,
            arm_fast_paths=lambda: armed.__setitem__(0, armed[0] + 1),
        ),
    )
    loader = h3_pack.TTMiniMaxH3StackLoader()
    loader.load(
        mode=h3_pack.DEFAULT_MODE_LABEL,
        profile=h3_pack.DEFAULT_PROFILE_LABEL,
        canvas=h3_pack.DEFAULT_CANVAS_LABEL,
        duration=h3_pack.DEFAULT_DURATION_LABEL,
        auto_switch_ckpt=False,
        h6_sock=sock_path,
    )
    assert armed[0] == 1, "StackLoader.load() did not arm runtime fast paths!"


def test_workflow_tier_labels_match_combo_exact() -> None:
    """Every workflow JSON must use an exact TTMiniMaxH3CinemaSampler COMBO label (prevents HTTP 400 drift)."""
    valid_tiers = set(h3_pack.TIER_LABELS)
    for wf_dir in (
        TOOLS_DIR / "tt_minimax_h3" / "example_workflows",
        TOOLS_DIR / "tt_minimax_h3" / "remote_workflows",
    ):
        for path in sorted(wf_dir.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            for node in data.get("nodes", []):
                if node.get("type") == "TTMiniMaxH3CinemaSampler":
                    tier_val = node["widgets_values"][0]
                    assert tier_val in valid_tiers, f"{path.name}: stale tier label {tier_val!r}"
                elif node.get("type") == "TTMiniMaxH3GenerateRemote":
                    tier_val = node["widgets_values"][2]
                    assert tier_val in valid_tiers, f"{path.name}: stale remote tier label {tier_val!r}"


def test_saudit_cinema_sampler_rejects_nonfinite_shift_override(monkeypatch) -> None:
    """/saudit VULN-2: non-finite shift_video_override (inf/nan) must never poison MiniMaxH3SigmaShift."""
    shifts: list[float] = []
    monkeypatch.setattr(
        h3_pack,
        "_SAMPLER_HOOKS",
        h3_pack._SamplerHooks(
            build_noise=lambda s: f"N:{s}",
            build_sigmas=lambda m, sc, st: f"S:{st}",
            build_sampler=lambda e, n, s: f"SM:{e}",
            build_av_guider=lambda *a: "G",
            build_basic_guider=lambda m, p: "BG",
            zero_out_cond=lambda p: "Z",
            sigma_shift=lambda m, sv, sa: (shifts.append(sv), m)[1],
        ),
    )
    node = h3_pack.TTMiniMaxH3CinemaSampler()
    with pytest.raises(ValueError, match="shift_video_override"):
        node.setup(model="M", positive="P", tier=h3_pack.DEFAULT_TIER_LABEL, shift_video_override=float("inf"))
    with pytest.raises(ValueError, match="shift_video_override"):
        node.setup(model="M", positive="P", tier=h3_pack.DEFAULT_TIER_LABEL, shift_video_override=float("nan"))
    assert shifts == []


def test_tt_minimax_h3_quality_gate_node_passes_clean_and_flags_dots() -> None:
    """Track 4 red-first: ComfyUI TTMiniMaxH3QualityGate checks every frame in-memory and flags dot grids."""
    import numpy as np
    torch = pytest.importorskip("torch")

    assert "TTMiniMaxH3QualityGate" in h3_pack.NODE_CLASS_MAPPINGS
    assert "TTMiniMaxH3QualityGate" in h3_pack.REMOTE_NODE_KEYS
    gate_node = h3_pack.TTMiniMaxH3QualityGate()

    # Clean smooth gradient frames -> PASS
    clean = torch.zeros((4, 128, 128, 3), dtype=torch.float32)
    grad = torch.linspace(0.25, 0.75, 128).view(1, 1, 128, 1)
    clean[:] = grad
    res_clean = gate_node.check(images=clean)
    assert isinstance(res_clean, dict) and "ui" in res_clean and "result" in res_clean
    assert res_clean["ui"]["text"] and "PASS" in res_clean["ui"]["text"][0]
    out_imgs, passed, rep_json, worst = res_clean["result"]
    assert passed is True
    assert out_imgs.shape == clean.shape
    assert worst.shape == (1, 128, 128, 3)
    rep = json.loads(rep_json)
    assert rep["passed"] is True

    # Inject severe 16px dark dot grid on frame 2 -> FAIL (and strict_raise=True raises RuntimeError!)
    bad = clean.clone()
    bad[2, ::16, ::16, :] = 0.02
    res_bad = gate_node.check(images=bad)
    assert res_bad["ui"]["text"] and "FAIL" in res_bad["ui"]["text"][0]
    _out_b, passed_b, rep_b_json, _worst_b = res_bad["result"]
    assert passed_b is False
    rep_b = json.loads(rep_b_json)
    assert rep_b["passed"] is False and rep_b["worst_p16_frame"] == 2
    with pytest.raises(RuntimeError, match="Quality Gate FAILED"):
        gate_node.check(images=bad, strict_raise=True)

    # Verify TTMiniMaxH3GenerateRemote appends quality_gate, max_retries, Floor 9 audio/LUFS, Floor 15 shift_video_override, batch_id, lora_name, and lora_scale without shifting order
    rem_opt = list(h3_pack.TTMiniMaxH3GenerateRemote.INPUT_TYPES()["optional"].keys())
    assert rem_opt[-9:] == ["quality_gate", "max_retries", "cfg_audio_override", "audio_mode", "normalize_lufs", "shift_video_override", "batch_id", "lora_name", "lora_scale"]

    # Floor 7 /saudit VULN-3 red-first: malformed empty / 2D / 1-channel tensors raise clean ValueError
    with pytest.raises(ValueError, match="images"):
        gate_node.check(images=torch.zeros((0, 64, 64, 3), dtype=torch.float32))
    with pytest.raises(ValueError, match="images"):
        gate_node.check(images=torch.zeros((1, 64, 64, 1), dtype=torch.float32))


def test_cinema_sampler_preserves_custom_model_shift_audio(monkeypatch) -> None:
    """Track 1 red-first: TTMiniMaxH3CinemaSampler preserves model's custom minimax_h3_sigma_shift_audio."""
    seen_shifts: list[tuple[float, float]] = []

    monkeypatch.setattr(
        h3_pack,
        "_SAMPLER_HOOKS",
        h3_pack._SamplerHooks(
            build_noise=lambda s: f"N:{s}",
            build_sigmas=lambda m, sc, st: f"S:{st}",
            build_sampler=lambda e, n, s: f"SM:{e}",
            build_av_guider=lambda *a: "G",
            build_basic_guider=lambda m, p: "BG",
            zero_out_cond=lambda p: "Z",
            sigma_shift=lambda m, sv, sa: (seen_shifts.append((sv, sa)), m)[1],
        ),
    )

    custom_model = SimpleNamespace(
        model_options={"transformer_options": {"minimax_h3_sigma_shift_audio": 4.5}},
    )
    node = h3_pack.TTMiniMaxH3CinemaSampler()
    node.setup(model=custom_model, positive="P", tier=h3_pack.DEFAULT_TIER_LABEL)
    assert seen_shifts == [(SHIFT_V_FAST48, 4.5)], f"Clobbered custom shift_audio: {seen_shifts}"


def test_quality_gate_node_evaluates_optional_audio_and_cleans_streams(monkeypatch) -> None:
    """Track 1+3 red-first: TTMiniMaxH3QualityGate accepts optional audio/fps, runs h3_audio_gate, cleans streams on strict fail."""
    import numpy as np
    torch = pytest.importorskip("torch")

    opt_keys = list(h3_pack.TTMiniMaxH3QualityGate.INPUT_TYPES()["optional"].keys())
    assert opt_keys[:3] == ["max_p16", "max_p8", "strict_raise"], f"Existing widget order shifted: {opt_keys}"
    assert "audio" in opt_keys and "fps" in opt_keys

    gate_node = h3_pack.TTMiniMaxH3QualityGate()
    n_frames = 24
    clean_imgs = torch.zeros((n_frames, 128, 128, 3), dtype=torch.float32)
    clean_imgs[:] = torch.linspace(0.25, 0.75, 128).view(1, 1, 128, 1)

    # Clean 1.0s 32 kHz stereo sine -> both video and audio PASS
    t = np.arange(32000, dtype=np.float32) / 32000.0
    wf_ok = np.stack([0.2 * np.sin(2.0 * np.pi * 440.0 * t), 0.2 * np.sin(2.0 * np.pi * 441.5 * t)], axis=0)
    aud_ok = {"waveform": torch.from_numpy(wf_ok[None, :, :]), "sample_rate": 32000}
    res_ok = gate_node.check(images=clean_imgs, audio=aud_ok, fps=24.0)
    out_imgs, passed, rep_json, _worst = res_ok["result"]
    assert out_imgs is clean_imgs
    assert passed is True
    rep = json.loads(rep_json)
    assert rep["passed"] is True and rep["audio_gate"]["passed"] is True

    # Dead-silent audio -> overall passed=False, audio_gate fails, strict_raise cleans preencoded streams
    aud_dead = {"waveform": torch.zeros((1, 2, 32000), dtype=torch.float32), "sample_rate": 32000}
    res_dead = gate_node.check(images=clean_imgs, audio=aud_dead, fps=24.0)
    _o, passed_bad, rep_bad_json, _w = res_dead["result"]
    assert passed_bad is False
    rep_bad = json.loads(rep_bad_json)
    assert rep_bad["audio_gate"]["passed"] is False

    import h3_3card_nodes as c3
    discarded = [0]
    monkeypatch.setattr(c3, "discard_preencoded_streams", lambda: discarded.__setitem__(0, discarded[0] + 1), raising=False)
    with pytest.raises(RuntimeError, match="Quality Gate FAILED"):
        gate_node.check(images=clean_imgs, audio=aud_dead, fps=24.0, strict_raise=True)
    assert discarded[0] == 1


def test_all_workflows_match_comfyui_050_widget_counts_autogrow_and_quality_gate() -> None:
    """Track 3 red-first: every example & remote workflow matches live ComfyUI 0.50 schemas, 0-based Autogrow, and QualityGate."""
    expected_wlen = {
        "TTMiniMaxH3StackLoader": 17,
        "TTMiniMaxH3PromptBuilder": 10,
        "TTMiniMaxH3CinemaSampler": 10,
        "TTMiniMaxH3DecodeAV": 2,
        "TTMiniMaxH3QualityGate": 4,
        "TTMiniMaxH3ImageGenerate": 15,
        "TTMiniMaxH3GenerateRemote": 27,
        "CreateVideo": 5,
    }
    ex_dir = TOOLS_DIR / "tt_minimax_h3" / "example_workflows"
    rem_dir = TOOLS_DIR / "tt_minimax_h3" / "remote_workflows"

    for path in sorted(list(ex_dir.glob("*.json")) + list(rem_dir.glob("*.json"))):
        data = json.loads(path.read_text(encoding="utf-8"))
        nodes = data.get("nodes", [])
        node_types = {n["type"] for n in nodes}
        for n in nodes:
            ntype = n["type"]
            wv = n.get("widgets_values", [])
            if ntype in expected_wlen:
                assert len(wv) == expected_wlen[ntype], (
                    f"{path.name}: node {n['id']} ({ntype}) has {len(wv)} widgets_values, expected {expected_wlen[ntype]}"
                )
            if ntype == "MiniMaxH3ReferenceToVideo":
                in_names = [inp["name"] for inp in n.get("inputs", [])]
                for prefix in ("ref_images.ref_image_", "ref_videos.ref_video_", "ref_audios.ref_audio_"):
                    matched = [nm for nm in in_names if nm.startswith(prefix)]
                    if matched:
                        assert f"{prefix}0" in matched, f"{path.name}: 1-based Autogrow key in {matched}"
            if ntype == "GetVideoComponents":
                out_names = [o["name"] for o in n.get("outputs", [])]
                assert "color_space" in out_names, f"{path.name}: GetVideoComponents missing color_space output"

        # Local video workflows must wire TTMiniMaxH3DecodeAV + TTMiniMaxH3QualityGate (both images & audio!)
        if path.parent == ex_dir and "TTMiniMaxH3StackLoader" in node_types:
            assert "TTMiniMaxH3DecodeAV" in node_types, f"{path.name}: missing TTMiniMaxH3DecodeAV"
            assert "TTMiniMaxH3QualityGate" in node_types, f"{path.name}: missing TTMiniMaxH3QualityGate"
            qg_nodes = [n for n in nodes if n["type"] == "TTMiniMaxH3QualityGate"]
            dec_nodes = [n for n in nodes if n["type"] == "TTMiniMaxH3DecodeAV"]
            assert len(qg_nodes) == len(dec_nodes), f"{path.name}: expected {len(dec_nodes)} QualityGate nodes, got {len(qg_nodes)}"
            for qg_n in qg_nodes:
                qg_in = {inp["name"] for inp in qg_n.get("inputs", []) if inp.get("link") is not None}
                assert {"images", "audio"}.issubset(qg_in), f"{path.name}: QualityGate missing images/audio links: {qg_in}"

    # Workflow 03 must have non-empty LoadVideo default; Workflow 08 must not reuse FL2VA SaveVideo prefix
    wf03 = json.loads((ex_dir / "03-H3-3Card-Ref2VA-MultiRef-and-Blender.json").read_text(encoding="utf-8"))
    lv03 = [n for n in wf03["nodes"] if n["type"] == "LoadVideo"]
    assert lv03 and lv03[0]["widgets_values"][0], "03 LoadVideo default must be non-empty"

    wf08 = json.loads((ex_dir / "08-MASTER-H3-Image-to-H3-Video.json").read_text(encoding="utf-8"))
    sv08 = [n for n in wf08["nodes"] if n["type"] == "SaveVideo"]
    assert sv08 and sv08[0]["widgets_values"][0] != "video/h3_fl2va_sub90s_v3", "08 SaveVideo prefix is stale"


def test_floor9_stack_loader_prefers_hot_swap_rpc_and_caches_two_shells(monkeypatch, tmp_path) -> None:
    """Track 2 red-first: TTMiniMaxH3StackLoader uses instant hot_swap_ckpt RPC before h3-ckpt and caches fl2va+ref2va shells."""
    sock = tmp_path / "h6.sock"
    sock.write_text("", encoding="utf-8")
    state = {"mode": "fl2va", "profile": "bfp8_sparse"}
    events: list[str] = []

    def _stat(_s: str) -> dict:
        return {
            "ok": True,
            "ckpt": f"/m/minimax_h3_{state['mode']}_pruned_bf16.safetensors",
            "profile": state["profile"],
            "dram_free_mib_per_card": 10800.0,
        }

    def _hot_swap(_s: str, mode: str) -> bool:
        events.append(f"hot_swap:{mode}")
        state["mode"] = mode
        return True

    def _subproc_switch(mode: str, profile: str) -> None:
        events.append(f"subproc:{mode}:{profile}")
        state["mode"] = mode
        state["profile"] = profile

    h3_pack.clear_stack_cache()
    monkeypatch.setattr(
        h3_pack,
        "_RUNTIME_HOOKS",
        h3_pack._StackHooks(
            load_unet=lambda ck: (events.append(f"unet:{ck}"), f"U:{ck}")[1],
            load_vae=lambda v: (events.append(f"vae:{v}"), f"V:{v}")[1],
            wrap_dit=lambda m, _s: m,
            switch_profile=lambda m, _s, _p: m,
            sigma_shift=lambda m, _sv, _sa: m,
            wrap_vae=lambda v, _s, _ts: v,
            load_clip=lambda _u, _t: "CLIP",
            server_stat=_stat,
            switch_ckpt=_subproc_switch,
            reset_sock_pool=lambda _s: events.append("reset_pool"),
            hot_swap_ckpt=_hot_swap,
        ),
    )

    loader = h3_pack.TTMiniMaxH3StackLoader()
    # 1. fl2va -> loads fl2va shell + VAEs
    loader.load(h3_pack.MODE_LABELS[0], h3_pack.DEFAULT_PROFILE_LABEL, h3_pack.DEFAULT_CANVAS_LABEL, h3_pack.DEFAULT_DURATION_LABEL, h6_sock=str(sock))
    # 2. Switch to ref2va -> MUST use hot_swap_ckpt RPC (never subproc h3-ckpt!), loads ref2va shell only (VAEs cached!)
    loader.load(h3_pack.MODE_LABELS[1], h3_pack.DEFAULT_PROFILE_LABEL, h3_pack.DEFAULT_CANVAS_LABEL, h3_pack.DEFAULT_DURATION_LABEL, h6_sock=str(sock))
    # 3. Switch back to fl2va -> hot_swap_ckpt RPC + ZERO load_unet / ZERO load_vae calls (2-shell cache hit!)
    loader.load(h3_pack.MODE_LABELS[0], h3_pack.DEFAULT_PROFILE_LABEL, h3_pack.DEFAULT_CANVAS_LABEL, h3_pack.DEFAULT_DURATION_LABEL, h6_sock=str(sock))

    assert "hot_swap:ref2va" in events
    assert "hot_swap:fl2va" in events
    assert not any(e.startswith("subproc:") for e in events), f"Unexpected daemon restart fallback: {events}"
    assert events.count("unet:minimax_h3_fl2va_pruned_bf16.safetensors") == 1
    assert events.count("unet:minimax_h3_ref2va_pruned_bf16.safetensors") == 1
    assert sum(1 for e in events if e.startswith("vae:")) == 2  # 1 video VAE + 1 audio VAE total!


def test_floor9_cinema_sampler_cfg_audio_minus1_and_audio_mode(monkeypatch) -> None:
    """Track 4 red-first: cfg_audio_override defaults to -1.0 (=tier 2.5), audio_mode appended without breaking widget order."""
    opt = h3_pack.TTMiniMaxH3CinemaSampler.INPUT_TYPES()["optional"]
    opt_keys = list(opt.keys())
    assert opt_keys[:6] == [
        "negative",
        "steps_override",
        "cfg_video_override",
        "cfg_audio_override",
        "eta_override",
        "shift_video_override",
    ], f"Widget order shifted: {opt_keys}"
    assert opt_keys[6] == "audio_mode"
    assert opt["cfg_audio_override"][1]["default"] == -1.0
    assert opt["cfg_audio_override"][1]["min"] == -1.0
    assert opt["audio_mode"][0] == ["inherit", "apg", "cfg"]

    seen_calls: list[tuple] = []

    def _fake_av(model, pos, neg, mode, cfg_v, cfg_a, smin, smax, apg_eta, apg_norm, stride, audio_mode="inherit"):
        seen_calls.append((cfg_v, cfg_a, audio_mode))
        return "G"

    monkeypatch.setattr(
        h3_pack,
        "_SAMPLER_HOOKS",
        h3_pack._SamplerHooks(
            build_noise=lambda s: f"N:{s}",
            build_sigmas=lambda m, sc, st: f"S:{st}",
            build_sampler=lambda e, n, s: f"SM:{e}",
            build_av_guider=_fake_av,
            build_basic_guider=lambda m, p: "BG",
            zero_out_cond=lambda p: "Z",
            sigma_shift=lambda m, sv, sa: m,
        ),
    )

    node = h3_pack.TTMiniMaxH3CinemaSampler()
    # -1.0 and 0.0 both resolve to tier default cfg_audio=2.5
    node.setup(model="M", positive="P", tier=h3_pack.DEFAULT_TIER_LABEL, cfg_audio_override=-1.0, audio_mode="inherit")
    node.setup(model="M", positive="P", tier=h3_pack.DEFAULT_TIER_LABEL, cfg_audio_override=0.0, audio_mode="cfg")
    node.setup(model="M", positive="P", tier=h3_pack.DEFAULT_TIER_LABEL, cfg_audio_override=3.5, audio_mode="apg")
    assert seen_calls == [(1.6, 2.5, "inherit"), (1.6, 2.5, "cfg"), (1.6, 3.5, "apg")]

    with pytest.raises(ValueError, match="audio_mode"):
        node.setup(model="M", positive="P", tier=h3_pack.DEFAULT_TIER_LABEL, audio_mode="bogus")


def test_floor9_remote_generate_forwards_audio_mode_lufs_and_no_stale_host_urls(monkeypatch) -> None:
    """Red-first: TTMiniMaxH3GenerateRemote forwards cfg_audio_override, audio_mode, normalize_lufs; 0 stale host URLs."""
    captured: dict = {}

    def _fake_post(url: str, payload: dict, timeout_s: int) -> tuple[bytes, str]:
        captured["url"] = url
        captured["payload"] = dict(payload)
        return b"FAKE_MP4", '{"ok":true}'

    monkeypatch.setattr(h3_pack, "_REMOTE_POST_FN", _fake_post)
    monkeypatch.setattr(h3_pack, "_REMOTE_VIDEO_WRAP_FN", lambda b: b)

    node = h3_pack.TTMiniMaxH3GenerateRemote()
    node.generate(
        mode=h3_pack.REMOTE_MODE_LABELS[0],
        profile=h3_pack.DEFAULT_PROFILE_LABEL,
        tier=h3_pack.DEFAULT_TIER_LABEL,
        canvas=h3_pack.DEFAULT_CANVAS_LABEL,
        duration=h3_pack.DURATION_LABELS[-2],
        seed=42,
        positive_prompt="A calm river flowing at dawn.",
        cfg_audio_override=-1.0,
        audio_mode="cfg",
        normalize_lufs=-16.0,
    )
    pl = captured["payload"]
    assert pl["cfg_audio_override"] == -1.0
    assert pl["audio_mode"] == "cfg"
    assert pl["normalize_lufs"] == -16.0

    with pytest.raises(ValueError, match="audio_mode"):
        node.generate(
            mode=h3_pack.REMOTE_MODE_LABELS[0],
            profile=h3_pack.DEFAULT_PROFILE_LABEL,
            tier=h3_pack.DEFAULT_TIER_LABEL,
            canvas=h3_pack.DEFAULT_CANVAS_LABEL,
            duration=h3_pack.DURATION_LABELS[-2],
            seed=42,
            positive_prompt="hi",
            audio_mode="bogus",
        )

    # Zero stale private LAN :8199 URLs across all example & remote workflows
    stale_prefix = "192." + "168.2.11:8199"
    for sub in ("example_workflows", "remote_workflows"):
        for path in sorted((TOOLS_DIR / "tt_minimax_h3" / sub).glob("*.json")):
            raw = path.read_text(encoding="utf-8")
            assert stale_prefix not in raw, f"{sub}/{path.name} still points to stale {stale_prefix}"


def test_floor10_remote_multiref_9p3v3a_progress_cancel_and_image_batch(monkeypatch) -> None:
    """Refinement #1+#3 red-first: 9p+3v+3a remote slots, async /jobs ProgressBar + cancel, Image batch_count 1..4."""
    import base64
    import io
    torch = pytest.importorskip("torch")
    from PIL import Image

    # 1. TTMiniMaxH3GenerateRemote supports ref_image_1..9, ref_video_1..3, ref_audio_1..3 without shifting widgets
    rem_opt = h3_pack.TTMiniMaxH3GenerateRemote.INPUT_TYPES()["optional"]
    for i in range(1, 10):
        assert f"ref_image_{i}" in rem_opt
    for i in range(1, 4):
        assert f"ref_video_{i}" in rem_opt
        assert f"ref_audio_{i}" in rem_opt

    captured: dict = {}
    monkeypatch.setattr(h3_pack, "_REMOTE_POST_FN", lambda u, p, t: (captured.update(p) or b"MP4", '{"ok":true}'))
    monkeypatch.setattr(h3_pack, "_REMOTE_VIDEO_WRAP_FN", lambda b: b)
    monkeypatch.setattr(h3_pack, "_video_input_to_b64", lambda v: f"V:{v}")
    monkeypatch.setattr(h3_pack, "_audio_input_to_wav_b64", lambda a: f"A:{a}")

    rem = h3_pack.TTMiniMaxH3GenerateRemote()
    img_t = torch.zeros((1, 8, 8, 3), dtype=torch.float32)
    kwargs = {f"ref_image_{i}": img_t for i in range(1, 10)}
    kwargs.update({f"ref_video_{i}": f"vid{i}" for i in range(1, 4)})
    kwargs.update({f"ref_audio_{i}": f"aud{i}" for i in range(1, 4)})
    rem.generate(
        mode=h3_pack.REMOTE_MODE_LABELS[2],
        profile=h3_pack.DEFAULT_PROFILE_LABEL,
        tier=h3_pack.DEFAULT_TIER_LABEL,
        canvas=h3_pack.DEFAULT_CANVAS_LABEL,
        duration=h3_pack.DURATION_LABELS[-2],
        seed=7,
        positive_prompt="9 pics 3 vids 3 auds",
        **kwargs,
    )
    assert len(captured["ref_images_b64"]) == 9
    assert captured["ref_videos_b64"] == ["V:vid1", "V:vid2", "V:vid3"]
    assert captured["ref_audios_b64"] == ["A:aud1", "A:aud2", "A:aud3"]

    # 2. TTMiniMaxH3ImageGenerate appends batch_count (1..4, default 1) and ref_max_short_edge at end of optional
    img_opt = h3_pack.TTMiniMaxH3ImageGenerate.INPUT_TYPES()["optional"]
    assert list(img_opt.keys())[-3:] == ["batch_count", "ref_max_short_edge", "batch_id"]
    assert img_opt["batch_count"][1]["default"] == 1
    assert img_opt["batch_count"][1]["max"] == 4

    def _fake_img_post(ep: str, payload: dict, timeout_s: int) -> dict:
        n = int(payload.get("n", 1))
        data = []
        for idx in range(n):
            buf = io.BytesIO()
            Image.new("RGB", (16, 16), (idx * 50, 10, 20)).save(buf, format="PNG")
            data.append({"b64_json": base64.b64encode(buf.getvalue()).decode("ascii"), "seed": payload["seed"] + idx})
        return {"data": data, "timing": {"total_s": 0.1, "n": n}}

    monkeypatch.setattr(h3_pack, "_IMAGE_POST_FN", _fake_img_post)
    img_node = h3_pack.TTMiniMaxH3ImageGenerate()
    out_t, m_json = img_node.generate(
        prompt="A golden lantern.",
        size_preset=h3_pack.DEFAULT_IMAGE_SIZE_LABEL,
        seed=50,
        steps=6,
        batch_count=3,
    )
    assert tuple(out_t.shape) == (3, 16, 16, 3)
    assert json.loads(m_json)["n"] == 3

    # 3. Async /jobs client helper updates progress callback and posts /cancel on interrupt!
    progress_seen: list[tuple[int, int]] = []
    cancel_posted: list[str] = []

    class _Interrupt(BaseException):
        pass

    poll_calls = [0]

    def _fake_http(method: str, url: str, body=None, timeout_s: int = 30):
        if method == "POST" and url.endswith("/jobs"):
            return 202, json.dumps({"ok": True, "job_id": "abcdef012345", "status": "queued"}).encode("utf-8"), {}
        if method == "GET" and url.endswith("/jobs/abcdef012345"):
            poll_calls[0] += 1
            return (
                200,
                json.dumps({"ok": True, "status": "running", "step": poll_calls[0], "max_steps": 10, "stage": "dit"}).encode("utf-8"),
                {},
            )
        if method == "POST" and url.endswith("/jobs/abcdef012345/cancel"):
            cancel_posted.append(url)
            return 200, b'{"ok":true,"status":"cancelled"}', {}
        raise AssertionError(f"Unexpected call: {method} {url}")

    def _check_int():
        if poll_calls[0] >= 2:
            raise _Interrupt("user cancelled")

    with pytest.raises(_Interrupt):
        h3_pack._remote_post_via_async_jobs(
            "http://127.0.0.1:8197",
            {"mode": "t2va", "positive_prompt": "hi"},
            60,
            http_fn=_fake_http,
            progress_fn=lambda v, m: progress_seen.append((v, m)),
            interrupt_check_fn=_check_int,
            poll_interval_s=0.0,
        )
    assert progress_seen == [(1, 10), (2, 10)]
    assert len(cancel_posted) == 1 and cancel_posted[0].endswith("/jobs/abcdef012345/cancel")


def test_floor11_image_node_async_jobs_progressbar_cancel_and_404_fallback() -> None:
    """Floor 11 Track 3 red-first: TTMiniMaxH3ImageGenerate streams live ProgressBar, cancels on interrupt, falls back on 404."""
    progress_seen: list[tuple[int, int]] = []
    cancel_posted: list[str] = []

    # 1. Happy path: POST /v1/images/jobs -> poll 1/6, 6/6 -> GET /result
    polls = [0]

    def _http_ok(method: str, url: str, body=None, timeout_s: int = 30):
        if method == "POST" and url.endswith("/v1/images/jobs"):
            return 202, json.dumps({"ok": True, "job_id": "112233445566", "status": "queued"}).encode("utf-8"), {}
        if method == "GET" and url.endswith("/v1/images/jobs/112233445566"):
            polls[0] += 1
            st = "running" if polls[0] == 1 else "done"
            step = 2 if polls[0] == 1 else 6
            return (
                200,
                json.dumps({"ok": True, "status": st, "overall_step": step, "overall_max_steps": 6}).encode("utf-8"),
                {},
            )
        if method == "GET" and url.endswith("/v1/images/jobs/112233445566/result"):
            return 200, json.dumps({"data": [{"b64_json": "AA==", "seed": 7}], "timing": {"total_s": 1.2}}).encode("utf-8"), {}
        raise AssertionError(f"Unexpected call: {method} {url}")

    resp = h3_pack._image_post_via_async_jobs(
        "http://127.0.0.1:8199/v1/images/generations",
        {"prompt": "hi", "seed": 7},
        60,
        http_fn=_http_ok,
        progress_fn=lambda v, m: progress_seen.append((v, m)),
        poll_interval_s=0.0,
    )
    assert resp["data"][0]["seed"] == 7
    assert progress_seen == [(2, 6), (6, 6)]

    # 2. Interrupt forwards POST /v1/images/jobs/<id>/cancel and re-raises
    class _ImgInterrupt(BaseException):
        pass

    intr_polls = [0]

    def _http_intr(method: str, url: str, body=None, timeout_s: int = 30):
        if method == "POST" and url.endswith("/v1/images/jobs"):
            return 202, json.dumps({"ok": True, "job_id": "aabbccddeeff", "status": "queued"}).encode("utf-8"), {}
        if method == "GET" and url.endswith("/v1/images/jobs/aabbccddeeff"):
            intr_polls[0] += 1
            return 200, json.dumps({"ok": True, "status": "running", "overall_step": intr_polls[0], "overall_max_steps": 12}).encode("utf-8"), {}
        if method == "POST" and url.endswith("/v1/images/jobs/aabbccddeeff/cancel"):
            cancel_posted.append(url)
            return 200, b'{"ok":true,"status":"cancelled"}', {}
        raise AssertionError(f"Unexpected call: {method} {url}")

    with pytest.raises(_ImgInterrupt):
        h3_pack._image_post_via_async_jobs(
            "http://127.0.0.1:8199/v1/images/edits",
            {"prompt": "edit", "images": ["AA=="], "seed": 9},
            60,
            http_fn=_http_intr,
            interrupt_check_fn=lambda: (_ for _ in ()).throw(_ImgInterrupt("stop")) if intr_polls[0] >= 1 else None,
            poll_interval_s=0.0,
        )
    assert len(cancel_posted) == 1 and cancel_posted[0].endswith("/v1/images/jobs/aabbccddeeff/cancel")

    # 3. Legacy 404 fallback calls sync /v1/images/generations cleanly
    fallback_urls: list[str] = []

    def _http_404(method: str, url: str, body=None, timeout_s: int = 30):
        if url.endswith("/v1/images/jobs"):
            return 404, b'{"ok":false,"error":"unknown path"}', {}
        fallback_urls.append(url)
        return 200, json.dumps({"data": [{"b64_json": "BB==", "seed": 5}], "timing": {"total_s": 0.5}}).encode("utf-8"), {}

    resp_fb = h3_pack._image_post_via_async_jobs(
        "http://127.0.0.1:8199/v1/images/generations",
        {"prompt": "legacy", "seed": 5},
        60,
        http_fn=_http_404,
        poll_interval_s=0.0,
    )
    assert resp_fb["data"][0]["seed"] == 5
    assert fallback_urls == ["http://127.0.0.1:8199/v1/images/generations"]


def test_floor12_image_node_ref_max_short_edge_and_progress_poll(monkeypatch, capsys) -> None:
    """Floor 12 Items 17 & 18 red-first: ref_max_short_edge appended at end of optional, pre-submit interrupt check & stage log."""
    pytest.importorskip("torch")
    it = h3_pack.TTMiniMaxH3ImageGenerate.INPUT_TYPES()
    opt_keys = list(it["optional"].keys())
    assert opt_keys[-2:] == ["ref_max_short_edge", "batch_id"], f"ref_max_short_edge, batch_id must be last optional keys, got {opt_keys[-3:]}"
    edge_choices = it["optional"]["ref_max_short_edge"][0]
    assert edge_choices == ["Auto", "1024", "1536", "2048"]

    # Pre-submit interrupt check prevents POST /v1/images/jobs from firing
    posted: list[str] = []

    class _PreIntr(BaseException):
        pass

    with pytest.raises(_PreIntr):
        h3_pack._image_post_via_async_jobs(
            "http://127.0.0.1:8199/v1/images/generations",
            {"prompt": "hi"},
            60,
            http_fn=lambda m, u, b=None, t=30: (posted.append(u), (200, b"{}", {}))[1],
            interrupt_check_fn=lambda: (_ for _ in ()).throw(_PreIntr("already interrupted")),
            poll_interval_s=0.0,
        )
    assert posted == [], "Must check interrupt BEFORE submitting /v1/images/jobs"

    # Stage/batch logging on transitions + ref_max_short_edge payload forwarding
    seen_payloads: list[dict] = []
    import io
    import base64
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(buf, format="PNG")
    b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

    monkeypatch.setattr(
        h3_pack,
        "_IMAGE_POST_FN",
        lambda ep, pl, to: (seen_payloads.append(pl), {"data": [{"b64_json": b64_png}, {"b64_json": b64_png}], "timing": {"total_s": 1.0}})[1],
    )
    node = h3_pack.TTMiniMaxH3ImageGenerate()
    out_img, _m = node.generate(
        prompt="hello",
        size_preset=h3_pack.DEFAULT_IMAGE_SIZE_LABEL,
        seed=7,
        steps=6,
        batch_count=2,
        ref_max_short_edge="1536",
    )
    assert int(out_img.shape[0]) == 2
    assert seen_payloads[0].get("ref_max_short_edge") == 1536


def test_floor12_all_16_workflow_templates_schema_and_links_valid() -> None:
    """Floor 12 Item 29 red-first: validate every TTMiniMaxH3* node widget count, COMBO value, and link across all 16 templates."""
    pack_root = TOOLS_DIR / "tt_minimax_h3"
    ex_files = sorted((pack_root / "example_workflows").glob("*.json"))
    rm_files = sorted((pack_root / "remote_workflows").glob("*.json"))
    has_flux3_ex = (pack_root / "example_workflows" / "04-MASTER-FLUX3-4Ref-to-H3-Sub90s-APG.json").is_file()
    expected_ex = 13 if has_flux3_ex else 12
    assert len(ex_files) == expected_ex, f"Expected {expected_ex} example_workflows, got {len(ex_files)}"
    assert len(rm_files) == 12, f"Expected 12 remote_workflows, got {len(rm_files)}"
    assert "TTMiniMaxH3SeedVR2BatchUpscale" not in h3_pack.REMOTE_NODE_KEYS

    link_only_types = {
        "MODEL", "CLIP", "VAE", "AUDIO", "IMAGE", "CONDITIONING",
        "LATENT", "VIDEO", "SIGMAS", "SAMPLER", "GUIDER", "NOISE",
    }

    for wf_path in ex_files + rm_files:
        data = json.loads(wf_path.read_text(encoding="utf-8"))
        nodes = data.get("nodes") or []
        links = data.get("links") or []
        node_by_id = {n["id"]: n for n in nodes}
        link_by_id = {lk[0]: lk for lk in links}

        # Validate every link references valid source/target nodes and slot bounds
        for lk in links:
            lid, src_id, src_slot, dst_id, dst_slot = lk[0], lk[1], lk[2], lk[3], lk[4]
            assert src_id in node_by_id, f"{wf_path.name}: link {lid} missing src node {src_id}"
            assert dst_id in node_by_id, f"{wf_path.name}: link {lid} missing dst node {dst_id}"
            src_outs = node_by_id[src_id].get("outputs") or []
            dst_ins = node_by_id[dst_id].get("inputs") or []
            assert 0 <= src_slot < len(src_outs), f"{wf_path.name}: link {lid} src_slot {src_slot} out of range"
            assert 0 <= dst_slot < len(dst_ins), f"{wf_path.name}: link {lid} dst_slot {dst_slot} out of range"

        # Validate every TTMiniMaxH3* node against INPUT_TYPES()
        for node in nodes:
            ntype = str(node.get("type", ""))
            if ntype not in h3_pack.NODE_CLASS_MAPPINGS:
                continue
            cls = h3_pack.NODE_CLASS_MAPPINGS[ntype]
            it = cls.INPUT_TYPES()
            widget_specs: list[tuple[str, object, bool]] = []
            for section, is_req in (("required", True), ("optional", False)):
                for name, spec in (it.get(section) or {}).items():
                    dtype = spec[0]
                    opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
                    if isinstance(dtype, str) and dtype in link_only_types:
                        continue
                    widget_specs.append((name, dtype, is_req))
                    if opts.get("control_after_generate"):
                        widget_specs.append((f"{name}__control_after_generate", ["fixed", "increment", "decrement", "randomize"], is_req))

            wv = node.get("widgets_values") or []
            req_count = sum(1 for _, _, r in widget_specs if r)
            assert req_count <= len(wv) <= len(widget_specs), (
                f"{wf_path.name} node {node['id']} ({ntype}): widgets_values len={len(wv)} "
                f"outside [{req_count}..{len(widget_specs)}]"
            )
            for idx, val in enumerate(wv):
                wname, wtype, _ = widget_specs[idx]
                if isinstance(wtype, list):
                    assert val in wtype, (
                        f"{wf_path.name} node {node['id']} ({ntype}) widget '{wname}'={val!r} not in COMBO {wtype}"
                    )
            for inp in node.get("inputs") or []:
                lid = inp.get("link")
                if lid is not None:
                    assert lid in link_by_id, f"{wf_path.name} node {node['id']} dangling input link {lid}"
            for outp in node.get("outputs") or []:
                for lid in outp.get("links") or ():
                    assert lid in link_by_id, f"{wf_path.name} node {node['id']} dangling output link {lid}"


def test_stack_auto_switch_image_node_and_stack_switch_node(monkeypatch, tmp_path: Path) -> None:
    """Red-first: TTMiniMaxH3ImageGenerate auto-switches flux3->h3image, surfaces 409/423/429, and TTMiniMaxH3StackSwitch works."""
    import os

    # 1. TTMiniMaxH3StackSwitch exported in both NODE_CLASS_MAPPINGS and REMOTE_NODE_KEYS
    assert "TTMiniMaxH3StackSwitch" in h3_pack.NODE_CLASS_MAPPINGS
    assert "TTMiniMaxH3StackSwitch" in h3_pack.NODE_DISPLAY_NAME_MAPPINGS
    assert "TTMiniMaxH3StackSwitch" in h3_pack.REMOTE_NODE_KEYS

    sw_cls = h3_pack.TTMiniMaxH3StackSwitch
    it = sw_cls.INPUT_TYPES()
    assert it["required"]["target_stack"][0] == ["status", "h3image", "flux3"]
    assert it["optional"]["video_api_url"][1]["default"] == h3_pack.DEFAULT_REMOTE_API_URL
    assert it["optional"]["timeout_s"][1]["default"] == 180
    assert sw_cls.RETURN_TYPES == ("STRING", "STRING")
    assert sw_cls.RETURN_NAMES == ("active_stack", "status_json")

    # 2. TTMiniMaxH3ImageGenerate widget order UNCHANGED (no breaking changes to existing workflow JSONs!)
    img_it = h3_pack.TTMiniMaxH3ImageGenerate.INPUT_TYPES()
    assert list(img_it["required"].keys()) == ["prompt", "size_preset", "seed", "steps"]
    assert list(img_it["optional"].keys())[-3:] == ["batch_count", "ref_max_short_edge", "batch_id"]

    # 3. Auto-switch triggers POST /stack {"stack": "h3image"} when local :8199 serves FLUX 3
    calls: list[tuple[str, str, dict, dict]] = []

    def _fake_http(method: str, url: str, body: bytes | None = None, timeout_s: int = 30, headers: dict | None = None):
        payload = json.loads(body.decode("utf-8")) if body else {}
        calls.append((method, url, payload, dict(headers or {})))
        if method == "GET" and url == "http://127.0.0.1:8199/health":
            return 200, json.dumps({"ok": True, "service": "h3-flux3-tp4-coresident"}).encode("utf-8"), {}
        if method == "POST" and url == "http://127.0.0.1:8197/stack":
            return 200, json.dumps({"ok": True, "switched": True, "active_stack": "h3image", "elapsed_s": 24.5}).encode("utf-8"), {}
        raise AssertionError(f"Unexpected call: {method} {url}")

    tok_file = tmp_path / "owner.token"
    tok_file.write_text("secret-owner-token-1234567890abcdef\n", encoding="utf-8")
    os.chmod(tok_file, 0o600)
    monkeypatch.setenv("H3_OWNER_TOKEN_FILE", str(tok_file))
    monkeypatch.setattr(h3_pack, "_get_current_comfy_prompt_id", lambda: "pid-owner-1")

    h3_pack._ensure_local_image_stack("http://127.0.0.1:8199", http_fn=_fake_http)
    assert len(calls) == 2
    assert calls[1][0] == "POST" and calls[1][1] == "http://127.0.0.1:8197/stack"
    assert calls[1][2] == {"stack": "h3image", "caller_prompt_id": "pid-owner-1"}
    assert calls[1][3].get("X-H3-Owner-Token") == "secret-owner-token-1234567890abcdef"

    # 4. Non-local server_url MUST NOT probe or call /stack
    calls.clear()
    h3_pack._ensure_local_image_stack("http://198.51.100.11:8199", http_fn=_fake_http)
    assert calls == []

    # 4b. Local LAN host listed in H3_STACK_LOCAL_HOSTS triggers auto-switch cleanly
    monkeypatch.setenv("H3_STACK_LOCAL_HOSTS", "198.51.100.12")
    calls.clear()
    def _fake_http_lan(method: str, url: str, body: bytes | None = None, timeout_s: int = 30, headers: dict | None = None):
        payload = json.loads(body.decode("utf-8")) if body else {}
        calls.append((method, url, payload, dict(headers or {})))
        if method == "GET" and url == "http://198.51.100.12:8199/health":
            return 200, json.dumps({"ok": True, "service": "h3-flux3-tp4-coresident"}).encode("utf-8"), {}
        if method == "POST" and url == "http://127.0.0.1:8197/stack":
            return 200, json.dumps({"ok": True, "switched": True, "active_stack": "h3image", "elapsed_s": 21.0}).encode("utf-8"), {}
        raise AssertionError(f"Unexpected call: {method} {url}")
    h3_pack._ensure_local_image_stack("http://198.51.100.12:8199", http_fn=_fake_http_lan)
    assert len(calls) == 2 and calls[1][2]["stack"] == "h3image"
    monkeypatch.delenv("H3_STACK_LOCAL_HOSTS", raising=False)

    # 5. Already serving minimax-h3-image-4p150 -> no /stack call
    calls.clear()

    def _http_already(method: str, url: str, body: bytes | None = None, timeout_s: int = 30, headers: dict | None = None):
        calls.append((method, url, {}, {}))
        return 200, json.dumps({"ok": True, "service": "minimax-h3-image-4p150"}).encode("utf-8"), {}

    h3_pack._ensure_local_image_stack("http://127.0.0.1:8199", http_fn=_http_already)
    assert len(calls) == 1 and calls[0][1].endswith("/health")

    # 6. Refusal codes (409, 423, 429) surface cleanly as RuntimeError
    for err_code, err_msg in (
        (409, "Main ComfyUI (:8188) has active or pending renders"),
        (423, "Stack locked by operator: overnight render"),
        (429, "Stack switch cooldown active"),
    ):
        def _http_refuse(method: str, url: str, body=None, timeout_s=30, headers=None, _c=err_code, _m=err_msg):
            if url.endswith("/health"):
                return 200, json.dumps({"ok": True, "service": "h3-flux3-tp4-coresident"}).encode("utf-8"), {}
            return _c, json.dumps({"ok": False, "error": _m}).encode("utf-8"), {}

        with pytest.raises(RuntimeError, match=str(err_code)):
            h3_pack._ensure_local_image_stack("http://127.0.0.1:8199", http_fn=_http_refuse)

    # 7. TTMiniMaxH3StackSwitch status + switch execution (unauthenticated remote-client path omits token)
    monkeypatch.setenv("H3_OWNER_TOKEN_FILE", str(tmp_path / "missing.token"))
    sw_calls: list[tuple[str, str, dict, dict]] = []

    def _http_sw(method: str, url: str, body=None, timeout_s=30, headers=None):
        pl = json.loads(body.decode("utf-8")) if body else {}
        sw_calls.append((method, url, pl, dict(headers or {})))
        if method == "GET":
            return 200, json.dumps({"ok": True, "active_stack": "h3image", "locked": False}).encode("utf-8"), {}
        return 200, json.dumps({"ok": True, "switched": True, "active_stack": pl["stack"], "elapsed_s": 22.0}).encode("utf-8"), {}

    monkeypatch.setattr(h3_pack, "_STACK_HTTP_FN", _http_sw)
    sw_node = sw_cls()
    assert getattr(sw_cls, "OUTPUT_NODE", False) is True
    out1 = sw_node.switch("status", "http://127.0.0.1:8197", 180)
    active, st_json = out1["result"]
    assert active == "h3image" and json.loads(st_json)["active_stack"] == "h3image"
    assert out1["ui"]["active_stack"] == ["h3image"]
    out2 = sw_node.switch("flux3", "http://127.0.0.1:8197", 180)
    active2, st_json2 = out2["result"]
    assert active2 == "flux3" and json.loads(st_json2)["switched"] is True
    assert out2["ui"]["active_stack"] == ["flux3"]
    assert sw_calls[-1][2] == {"stack": "flux3"}
    assert "X-H3-Owner-Token" not in sw_calls[-1][3]


def test_saudit_owner_token_never_sent_to_non_loopback_video_api_url(monkeypatch, tmp_path: Path) -> None:
    """/saudit VULN-2 red-first: X-H3-Owner-Token must NEVER be sent to a non-loopback video_api_url (SSRF token leak)."""
    import os

    tok_file = tmp_path / "owner.token"
    tok_file.write_text("top-secret-gui-owner-token-abcdef123456\n", encoding="utf-8")
    os.chmod(tok_file, 0o600)
    monkeypatch.setenv("H3_OWNER_TOKEN_FILE", str(tok_file))
    monkeypatch.setattr(h3_pack, "_get_current_comfy_prompt_id", lambda: "pid-victim-1")

    seen: list[tuple[dict, dict]] = []

    def _capture_http(method: str, url: str, body=None, timeout_s=30, headers=None):
        pl = json.loads(body.decode("utf-8")) if body else {}
        seen.append((pl, dict(headers or {})))
        return 200, json.dumps({"ok": True, "switched": True, "active_stack": "flux3", "elapsed_s": 0.1}).encode("utf-8"), {}

    monkeypatch.setattr(h3_pack, "_STACK_HTTP_FN", _capture_http)
    sw = h3_pack.TTMiniMaxH3StackSwitch()
    sw.switch("flux3", "http://198.51.100.99:8197", 60)
    assert len(seen) == 1
    assert "X-H3-Owner-Token" not in seen[0][1], f"VULN-2: owner token leaked to non-loopback host! headers={seen[0][1]}"
    assert "caller_prompt_id" not in seen[0][0]


def test_floor13_extract_frame_continuity_node_and_registration() -> None:
    """Floor 13 Track 2 Item 6 red-first: TTMiniMaxH3ExtractFrame extracts [1,H,W,C] for shot-to-shot continuity."""
    import numpy as np

    assert "TTMiniMaxH3ExtractFrame" in h3_pack.NODE_CLASS_MAPPINGS
    assert "TTMiniMaxH3ExtractFrame" in h3_pack.NODE_DISPLAY_NAME_MAPPINGS
    assert "TTMiniMaxH3ExtractFrame" in h3_pack.REMOTE_NODE_KEYS

    cls = h3_pack.TTMiniMaxH3ExtractFrame
    inp = cls.INPUT_TYPES()
    assert inp["required"]["images"] == ("IMAGE",)
    assert inp["required"]["mode"][0] == ["last", "first", "index"]
    assert cls.RETURN_TYPES == ("IMAGE",)

    node = cls()
    batch = np.stack([np.full((8, 12, 3), i / 10.0, dtype=np.float32) for i in range(5)], axis=0)

    (last_f,) = node.extract(batch, "last")
    assert last_f.shape == (1, 8, 12, 3) and np.allclose(last_f, 0.4)

    (first_f,) = node.extract(batch, "first")
    assert first_f.shape == (1, 8, 12, 3) and np.allclose(first_f, 0.0)

    (idx2_f,) = node.extract(batch, "index", frame_index=2)
    assert idx2_f.shape == (1, 8, 12, 3) and np.allclose(idx2_f, 0.2)

    (neg_f,) = node.extract(batch, "index", frame_index=-2)
    assert neg_f.shape == (1, 8, 12, 3) and np.allclose(neg_f, 0.3)

    (clamp_hi,) = node.extract(batch, "index", frame_index=999)
    assert np.allclose(clamp_hi, 0.4)
    (clamp_lo,) = node.extract(batch, "index", frame_index=-999)
    assert np.allclose(clamp_lo, 0.0)

    # Single 3D frame [H,W,C] promotes to [1,H,W,C]
    (single_f,) = node.extract(batch[3], "last")
    assert single_f.shape == (1, 8, 12, 3) and np.allclose(single_f, 0.3)

    with pytest.raises(ValueError, match="mode"):
        node.extract(batch, "middle")
    with pytest.raises(ValueError, match="frame_index"):
        node.extract(batch, "index", frame_index=True)


def test_floor13_cinema_sampler_optional_quality_gate_retries(monkeypatch) -> None:
    """Floor 13 Track 2 Item 5 red-first: trailing optional quality_gate_retries auto-bumps seed on frame/audio gate fail."""
    pytest.importorskip("torch")
    import numpy as np
    import h3_frame_gate as fg

    opt_keys = list(h3_pack.TTMiniMaxH3CinemaSampler.INPUT_TYPES()["optional"].keys())
    assert opt_keys[-1] == "quality_gate_retries", f"quality_gate_retries must be LAST optional key, got {opt_keys}"
    qgr_spec = h3_pack.TTMiniMaxH3CinemaSampler.INPUT_TYPES()["optional"]["quality_gate_retries"]
    assert qgr_spec[0] == "INT" and qgr_spec[1]["default"] == 0 and qgr_spec[1]["min"] == 0 and qgr_spec[1]["max"] == 3

    seen_seeds: list[int] = []
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    clean_frame = np.stack([120.0 + 30.0 * np.sin(xx / 19.0) * np.cos(yy / 23.0)] * 3, axis=-1).clip(0, 255) / 255.0
    grid = (((yy % 16 == 0).astype(np.float32) + (xx % 16 == 0).astype(np.float32)) * 45.0) / 255.0
    bad_frame = np.clip(clean_frame - grid[..., None], 0.0, 1.0)
    # Match 24 video frames (1.0s @ 24fps) to 1.0s audio (32000 samples) for exact AV duration sync
    t_ax = np.arange(32000, dtype=np.float32) / 32000.0
    clean_wav = np.stack([0.15 * np.sin(2.0 * np.pi * 220.0 * t_ax), 0.15 * np.sin(2.0 * np.pi * 330.0 * t_ax)], axis=0)[None, ...]

    class _FakeGuider:
        def sample(self, noise, latent_image, sampler, sigmas, denoise_mask=None, callback=None, disable_pbar=False, seed=None):
            seen_seeds.append(int(seed))
            return {"attempt_seed": int(seed), "idx": len(seen_seeds)}

    class _FakeNoise:
        def __init__(self, s: int):
            self.seed = s

        def generate_noise(self, latent):
            return f"noise_{self.seed}"

    class _FakeVae:
        def decode(self, lat):
            # Attempt 1 fails frame gate (dot grid), Attempt 2 passes
            arr = bad_frame if lat["idx"] == 1 else clean_frame
            return np.repeat(arr[None, ...], 24, axis=0)

    class _FakeAudioVae:
        audio_sample_rate = 32000

        def decode(self, lat):
            return clean_wav

    class _ModelInner:
        pass

    class _FakeModel:
        def __init__(self):
            self.model = _ModelInner()
            self.model._h3_gate_vaes = (_FakeVae(), _FakeAudioVae())

    raw_guider = _FakeGuider()
    hooks = h3_pack._SamplerHooks(
        build_noise=lambda s: _FakeNoise(s),
        build_sigmas=lambda m, sch, st: [1.0, 0.0],
        build_sampler=lambda e, n, s: f"sampler_{s}",
        build_av_guider=lambda *a, **kw: raw_guider,
        build_basic_guider=lambda m, p: raw_guider,
        zero_out_cond=lambda p: p,
        sigma_shift=lambda m, sv, sa: m,
    )
    monkeypatch.setattr(h3_pack, "_SAMPLER_HOOKS", hooks)

    node = h3_pack.TTMiniMaxH3CinemaSampler()
    model = _FakeModel()

    # 1. Default quality_gate_retries=0 returns exact raw_guider untouched
    _n0, g0, _s0, _sg0 = node.setup(model, "pos", h3_pack.DEFAULT_TIER_LABEL, seed=7919)
    assert g0 is raw_guider

    # 2. quality_gate_retries=2 retries failed dot-grid attempt 1 and wins on attempt 2 with derive_retry_seed
    seen_seeds.clear()
    n1, g1, s1, sg1 = node.setup(model, "pos", h3_pack.DEFAULT_TIER_LABEL, seed=7919, quality_gate_retries=2)
    assert g1 is not raw_guider
    out = g1.sample(n1.generate_noise(None), {"samples": "init"}, s1, sg1, seed=7919)
    assert seen_seeds == [7919, fg.derive_retry_seed(7919, 1)]
    assert out["attempt_seed"] == fg.derive_retry_seed(7919, 1)


def test_floor13_stack_loader_scopes_h3_vae_weights_skip_only_when_dp_vae_ready(tmp_path: Path, monkeypatch) -> None:
    """Floor 13 Track 3 Item 9 red-first: StackLoader scopes H3_VAE_WEIGHTS=skip ONLY for Video VAE when h6.ready confirms DP VAE+Enc."""
    import os

    sock_p = tmp_path / "h6.sock"
    ready_p = tmp_path / "h6.ready"
    vae_env_seen: list[tuple[str, str | None]] = []

    def _rec_load_vae(name: str):
        vae_env_seen.append((name, os.environ.get("H3_VAE_WEIGHTS")))
        return f"vae:{name}"

    hooks = h3_pack._StackHooks(
        load_unet=lambda c: f"unet:{c}",
        load_vae=_rec_load_vae,
        wrap_dit=lambda m, s: m,
        switch_profile=lambda m, s, p: m,
        sigma_shift=lambda m, sv, sa: m,
        wrap_vae=lambda v, s, ts: v,
        load_clip=lambda u, t: "clip",
        server_stat=lambda s: {"ckpt": "minimax_h3_fl2va_pruned_bf16.safetensors", "profile": "bfp8_sparse", "dram_free_mib_per_card": 10000.0},
        switch_ckpt=lambda m, p: None,
        reset_sock_pool=lambda s: None,
        arm_fast_paths=lambda: None,
    )
    monkeypatch.setattr(h3_pack, "_RUNTIME_HOOKS", hooks)
    monkeypatch.delenv("H3_VAE_WEIGHTS", raising=False)

    # 1. h6.ready confirms DP=4 Video VAE + Encoder -> H3_VAE_WEIGHTS=skip scoped ONLY around Video VAE, restored after
    ready_p.write_text(json.dumps({"ckpt": "fl2va", "vae": "dp4_bf16", "vae_enc": "dp4_bf16_1f_17f"}), encoding="utf-8")
    h3_pack.clear_stack_cache()
    vae_env_seen.clear()
    loader = h3_pack.TTMiniMaxH3StackLoader()
    loader.load(
        h3_pack.DEFAULT_MODE_LABEL,
        h3_pack.DEFAULT_PROFILE_LABEL,
        h3_pack.DEFAULT_CANVAS_LABEL,
        h3_pack.DEFAULT_DURATION_LABEL,
        h6_sock=str(sock_p),
    )
    assert vae_env_seen == [
        (h3_pack.DEFAULT_VIDEO_VAE, "skip"),
        (h3_pack.DEFAULT_AUDIO_VAE, None),
    ]
    assert "H3_VAE_WEIGHTS" not in os.environ

    # 2. h6.ready lacks card VAE -> fallback to full CPU load (H3_VAE_WEIGHTS NOT set to skip)
    ready_p.write_text(json.dumps({"ckpt": "fl2va", "vae": None, "vae_enc": None}), encoding="utf-8")
    h3_pack.clear_stack_cache()
    vae_env_seen.clear()
    loader.load(
        h3_pack.DEFAULT_MODE_LABEL,
        h3_pack.DEFAULT_PROFILE_LABEL,
        h3_pack.DEFAULT_CANVAS_LABEL,
        h3_pack.DEFAULT_DURATION_LABEL,
        h6_sock=str(sock_p),
    )
    assert vae_env_seen == [
        (h3_pack.DEFAULT_VIDEO_VAE, None),
        (h3_pack.DEFAULT_AUDIO_VAE, None),
    ]

    # 3. Explicit operator override H3_VAE_WEIGHTS=load is respected even when card VAE is ready
    ready_p.write_text(json.dumps({"ckpt": "fl2va", "vae": "dp4_bf16", "vae_enc": "dp4_bf16_1f_17f"}), encoding="utf-8")
    monkeypatch.setenv("H3_VAE_WEIGHTS", "load")
    h3_pack.clear_stack_cache()
    vae_env_seen.clear()
    loader.load(
        h3_pack.DEFAULT_MODE_LABEL,
        h3_pack.DEFAULT_PROFILE_LABEL,
        h3_pack.DEFAULT_CANVAS_LABEL,
        h3_pack.DEFAULT_DURATION_LABEL,
        h6_sock=str(sock_p),
    )
    assert vae_env_seen == [
        (h3_pack.DEFAULT_VIDEO_VAE, "load"),
        (h3_pack.DEFAULT_AUDIO_VAE, "load"),
    ]


def test_stack_switch_client_timeout_margin_and_remote_client_template_verify_deploy(tmp_path: Path, monkeypatch) -> None:
    """Red-first: POST /stack client adds +15s margin over server 180s timeout, and h3-stack verify-deploy validates remote_workflows on remote-client."""
    import os
    import subprocess

    seen_timeouts: list[tuple[str, float]] = []

    def _fake_http(method: str, url: str, body: bytes | None = None, timeout_s: float = 30.0, headers: dict | None = None):
        seen_timeouts.append((f"{method} {url}", float(timeout_s)))
        if method == "GET" and url.endswith("/health"):
            return 200, json.dumps({"ok": True, "service": "h3-flux3-tp4-coresident"}).encode("utf-8"), {}
        if method == "POST" and url.endswith("/stack"):
            return 200, json.dumps({"ok": True, "switched": True, "active_stack": "h3image", "elapsed_s": 25.0}).encode("utf-8"), {}
        raise AssertionError(f"Unexpected call: {method} {url}")

    assert h3_pack.STACK_SWITCH_CLIENT_MARGIN_S >= 15
    h3_pack._ensure_local_image_stack("http://127.0.0.1:8199", switch_timeout_s=180, http_fn=_fake_http)
    assert seen_timeouts[-1] == ("POST http://127.0.0.1:8197/stack", 180.0 + float(h3_pack.STACK_SWITCH_CLIENT_MARGIN_S))

    seen_timeouts.clear()
    monkeypatch.setattr(h3_pack, "_STACK_HTTP_FN", _fake_http)
    sw = h3_pack.TTMiniMaxH3StackSwitch()
    sw.switch("h3image", video_api_url="http://127.0.0.1:8197", timeout_s=180)
    assert seen_timeouts[-1] == ("POST http://127.0.0.1:8197/stack", 180.0 + float(h3_pack.STACK_SWITCH_CLIENT_MARGIN_S))

    # verify-deploy must check remote_workflows -> remote-client example_workflows + user/default/workflows
    # and reject direct-card TTMiniMaxH3StackLoader templates inside remote-client's example_workflows/
    h3_stack_bin = TOOLS_DIR / "h3-stack"
    if not h3_stack_bin.is_file():
        h3_stack_bin = TOOLS_DIR.parent / "scripts" / "h3-stack.sh"

    h3_dir = tmp_path / "h3_3card"
    comfy_dir = tmp_path / "gui_comfy"
    friend_dir = tmp_path / "friend_comfy"
    for d in (
        h3_dir,
        comfy_dir / "custom_nodes" / "tt_minimax_h3" / "example_workflows",
        comfy_dir / "custom_nodes" / "tt_minimax_h3" / "remote_workflows",
        comfy_dir / "input",
        friend_dir / "custom_nodes" / "tt_minimax_h3" / "example_workflows",
        friend_dir / "user" / "default" / "workflows",
    ):
        d.mkdir(parents=True, exist_ok=True)

    for fn in ("h3_3card_nodes.py", "h6_nodes.py"):
        (h3_dir / fn).write_text("# ok\n", encoding="utf-8")
        (comfy_dir / "custom_nodes" / fn).write_text("# ok\n", encoding="utf-8")
    (h3_dir / "h3_fast_media.abi3.so").write_bytes(b"ELF")
    for fn in ("nodes.py", "__init__.py"):
        (comfy_dir / "custom_nodes" / "tt_minimax_h3" / fn).write_text("# ok\n", encoding="utf-8")
        (friend_dir / "custom_nodes" / "tt_minimax_h3" / fn).write_text("# ok\n", encoding="utf-8")

    direct_wf = json.dumps({"nodes": [{"id": 1, "type": "TTMiniMaxH3StackLoader"}]})
    remote_wf = json.dumps({"nodes": [{"id": 1, "type": "TTMiniMaxH3GenerateRemote"}]})
    (comfy_dir / "custom_nodes" / "tt_minimax_h3" / "example_workflows" / "01-Direct.json").write_text(direct_wf, encoding="utf-8")
    (comfy_dir / "custom_nodes" / "tt_minimax_h3" / "remote_workflows" / "04-Remote.json").write_text(remote_wf, encoding="utf-8")
    (friend_dir / "custom_nodes" / "tt_minimax_h3" / "example_workflows" / "04-Remote.json").write_text(remote_wf, encoding="utf-8")
    (friend_dir / "user" / "default" / "workflows" / "04-Remote.json").write_text(remote_wf, encoding="utf-8")

    import struct as _st
    (comfy_dir / "input" / "bakeoff_demo.png").write_bytes(
        b"\x89PNG\r\n\x1a\n" + _st.pack(">I4sII", 13, b"IHDR", 1280, 704)
    )

    env = dict(os.environ, H3_DIR=str(h3_dir), H3_COMFY_DIR=str(comfy_dir), H3_REMOTE_CLIENT_DIR=str(friend_dir))
    ok_res = subprocess.run([str(h3_stack_bin), "verify-deploy"], env=env, capture_output=True, text=True, timeout=15)
    assert ok_res.returncode == 0, f"Expected verify-deploy PASS:\n{ok_res.stdout}\n{ok_res.stderr}"

    # Inject a direct-card template into remote-client's example_workflows -> verify-deploy MUST FAIL!
    (friend_dir / "custom_nodes" / "tt_minimax_h3" / "example_workflows" / "01-Direct.json").write_text(direct_wf, encoding="utf-8")
    bad_res = subprocess.run([str(h3_stack_bin), "verify-deploy"], env=env, capture_output=True, text=True, timeout=15)
    assert bad_res.returncode != 0, f"verify-deploy failed to catch direct-card workflow in remote-client:\n{bad_res.stdout}"
    (friend_dir / "custom_nodes" / "tt_minimax_h3" / "example_workflows" / "01-Direct.json").unlink()

    # Floor 14 #30: direct-card template in remote-client user/default/workflows MUST ALSO FAIL verify-deploy!
    (friend_dir / "user" / "default" / "workflows" / "01-Direct.json").write_text(direct_wf, encoding="utf-8")
    bad_user = subprocess.run([str(h3_stack_bin), "verify-deploy"], env=env, capture_output=True, text=True, timeout=15)
    assert bad_user.returncode != 0, f"verify-deploy failed to catch direct-card workflow in user/default/workflows:\n{bad_user.stdout}"


def test_floor14_nodes_stability_async_retry_timeout_probe_and_video_b64(monkeypatch) -> None:
    """Floor 14 #13/#22/#23/#24: VideoFromComponents save_to + BytesIO rewind, transient 503 poll retry, no cancel after terminal, timeout probe guard, skip unwrapped lean VAE."""
    import base64
    import io

    # 1. _video_input_to_b64 supports VideoFromComponents.save_to AND rewinds BytesIO
    class _FakeVideoComponents:
        def get_stream_source(self):
            return None

        def save_to(self, buf):
            buf.write(b"MP4DATA")

    assert base64.b64decode(h3_pack._video_input_to_b64(_FakeVideoComponents())) == b"MP4DATA"
    bio = io.BytesIO(b"BIO_BYTES")
    assert base64.b64decode(h3_pack._video_input_to_b64(bio)) == b"BIO_BYTES"
    assert bio.tell() == 0

    # 2. _remote_post_via_async_jobs retries transient 503 on poll and does NOT send /cancel after terminal status
    calls: list[tuple[str, str]] = []
    poll_n = [0]

    def _http_transient(method: str, url: str, body=None, timeout_s: int = 30):
        calls.append((method, url))
        if method == "POST" and url.endswith("/jobs"):
            return 202, json.dumps({"job_id": "j1"}).encode(), {}
        if method == "GET" and url.endswith("/jobs/j1"):
            poll_n[0] += 1
            if poll_n[0] == 1:
                return 503, b"busy", {}
            return 200, json.dumps({"status": "failed", "error": "boom"}).encode(), {}
        raise AssertionError(f"Unexpected call {method} {url}")

    monkeypatch.setattr(h3_pack.time, "sleep", lambda _s: None)
    with pytest.raises(RuntimeError, match="boom"):
        h3_pack._remote_post_via_async_jobs("http://127.0.0.1:8197", {"mode": "t2va"}, 30, http_fn=_http_transient, poll_interval_s=0.0)
    assert not any(u.endswith("/cancel") for _, u in calls)

    # 3. _ensure_local_image_stack refuses to fire /stack on TimeoutError health probe
    stack_called = [False]

    def _http_timeout(method: str, url: str, body=None, timeout_s: float = 30.0, headers=None):
        if url.endswith("/health"):
            raise TimeoutError("backend busy")
        stack_called[0] = True
        return 200, b'{"ok":true}', {}

    with pytest.raises(RuntimeError, match="refusing automatic stack switch"):
        h3_pack._ensure_local_image_stack("http://127.0.0.1:8199", http_fn=_http_timeout)
    assert stack_called[0] is False

    # 4. _QualityGateRetryingGuider never falls back to unwrapped lean _STACK_SHELL_CACHE["video_vae"]
    h3_pack.clear_stack_cache()
    h3_pack._STACK_SHELL_CACHE["video_vae"] = "UNWRAPPED_LEAN_VAE"
    h3_pack._STACK_SHELL_CACHE["video_vae_skipped"] = True
    g = h3_pack._QualityGateRetryingGuider(
        object(), model=object(), hooks=h3_pack._SamplerHooks(*(lambda *a, **k: None,) * 6), eta=0.25, base_seed=1, retries=1
    )
    assert g._get_gate_vaes() is None
    h3_pack.clear_stack_cache()


def test_floor15_nodes_extract_video_frame_last_anchor_mode_guard_and_handoff(tmp_path: Path, monkeypatch) -> None:
    """Floor 15 #11/#34b/#35/#37b/#38a/#39/#40a: ExtractVideoFrame, last_frame_anchor, remote mode guard, shift_video preservation, handoff stash."""
    import numpy as np
    torch = pytest.importorskip("torch")
    import h3_3card_nodes as c3

    # 1. #35 TTMiniMaxH3ExtractVideoFrame registered for both local & remote
    assert "TTMiniMaxH3ExtractVideoFrame" in h3_pack.NODE_CLASS_MAPPINGS
    assert "TTMiniMaxH3ExtractVideoFrame" in h3_pack.REMOTE_NODE_KEYS

    # 2. #38a TTMiniMaxH3PromptBuilder last_frame_anchor appends <Picture 2> anchor automatically
    pb = h3_pack.TTMiniMaxH3PromptBuilder()
    pos_la, _neg_la = pb.build(
        action_and_scene="<Picture 1> leaps across the rooftop.",
        camera_and_style="35mm tracking shot",
        soundscape="wind rushing",
        last_frame_anchor=True,
    )
    assert "<Picture 2>" in pos_la

    # 3. #34b TTMiniMaxH3GenerateRemote rejects mode mismatch before upload
    rem = h3_pack.TTMiniMaxH3GenerateRemote()
    img = np.zeros((1, 16, 16, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="t2va|T2VA|first_frame"):
        rem.generate(
            mode=h3_pack.REMOTE_MODE_LABELS[1],  # t2va
            profile=h3_pack.DEFAULT_PROFILE_LABEL,
            tier=h3_pack.DEFAULT_TIER_LABEL,
            canvas=h3_pack.DEFAULT_CANVAS_LABEL,
            duration=h3_pack.DURATION_LABELS[0],
            seed=1,
            positive_prompt="test",
            negative_prompt="",
            first_frame=img,
        )

    # 4. #40a Explicit StackLoader shift_video != default is preserved by CinemaSampler
    seen_shifts: list[tuple[float, float]] = []
    monkeypatch.setattr(
        h3_pack,
        "_SAMPLER_HOOKS",
        h3_pack._SamplerHooks(
            build_noise=lambda s: f"N:{s}",
            build_sigmas=lambda m, sc, st: f"S:{st}",
            build_sampler=lambda e, n, s: f"SM:{e}",
            build_av_guider=lambda *a: "G",
            build_basic_guider=lambda m, p: "BG",
            zero_out_cond=lambda p: "Z",
            sigma_shift=lambda m, sv, sa: (seen_shifts.append((sv, sa)), m)[1],
        ),
    )
    custom_m = SimpleNamespace(
        model=SimpleNamespace(_h3_explicit_shift_video=11.5),
        model_options={"transformer_options": {"minimax_h3_sigma_shift_video": 11.5, "minimax_h3_sigma_shift_audio": 4.0}},
    )
    h3_pack.TTMiniMaxH3CinemaSampler().setup(model=custom_m, positive="P", tier=h3_pack.DEFAULT_TIER_LABEL)
    assert seen_shifts == [(11.5, 4.0)], f"Clobbered custom StackLoader shift_video: {seen_shifts}"

    # 5. #11b One-shot decoded A/V handoff stash prevents redundant re-decode after QualityGate retry
    tok = torch.zeros((1, 4, 2, 2))
    imgs = torch.zeros((2, 16, 16, 3))
    aud = {"waveform": torch.zeros((1, 2, 160)), "sample_rate": 32000}
    c3.stash_decoded_av(tok, imgs, aud)
    hit = c3.consume_decoded_av(tok)
    assert hit is not None and hit[0] is imgs and hit[1] is aud
    assert c3.consume_decoded_av(tok) is None  # one-shot!

    # 6. #37b _poll_get_with_transient_retry retries transient 503 before succeeding
    calls = [0]

    def _flaky(method: str, url: str, body=None, timeout_s: float = 30.0, headers=None):
        calls[0] += 1
        if calls[0] == 1:
            return 503, b"retry", {}
        return 200, b"MP4_OK", {"X-H3-Metrics": "{}"}

    monkeypatch.setattr(h3_pack.time, "sleep", lambda _s: None)
    st, data, _h = h3_pack._poll_get_with_transient_retry(
        _flaky,
        "http://127.0.0.1:8197/jobs/j1/result",
        10,
        overall_deadline=h3_pack.time.monotonic() + 30.0,
    )
    assert st == 200 and data == b"MP4_OK" and calls[0] == 2

















def test_floor16_prompt_guard_position_workflows_and_verify_deploy_json(tmp_path: Path) -> None:
    """Floor 16 #30-#35, #44, #49b: anti-clay guard placement, zero-overlap workflow fixes, verify-deploy --json + 0-anchor fail + manager check."""
    import struct as _st
    import subprocess

    # 1. #32: BLENDER_ANTI_CLAY_GUARD inserts BEFORE overall_soundscape on raw structured prompts
    pb = h3_pack.TTMiniMaxH3PromptBuilder()
    raw_structured = (
        "integrated_multimodal_description:\n[Shot 1] Hero walks.\n\n"
        "overall_soundscape:\nWind.\n\nnon_diegetic_music:\nN/A"
    )
    pos, _neg = pb.build(raw_structured, blender_anti_clay=True)
    assert pos.index("Do NOT render grey clay") < pos.index("\n\noverall_soundscape:")

    # 2. #35: workflow 11 widget descriptors, workflow 09 widget count + Shot-2 QualityGate, zero-overlap layout
    ex_dir = TOOLS_DIR / "tt_minimax_h3" / "example_workflows"
    rem_dir = TOOLS_DIR / "tt_minimax_h3" / "remote_workflows"
    wf11 = json.loads((rem_dir / "11-MASTER-H3-Image-to-H3-Video.json").read_text(encoding="utf-8"))
    n6 = next(n for n in wf11["nodes"] if n["id"] == 6)
    inp_by_name = {i["name"]: i for i in n6["inputs"]}
    assert inp_by_name["positive_prompt"].get("widget", {}).get("name") == "positive_prompt"
    assert inp_by_name["negative_prompt"].get("widget", {}).get("name") == "negative_prompt"

    wf09 = json.loads((ex_dir / "09-H3-Storyboard-Continuity-2Shot.json").read_text(encoding="utf-8"))
    n22 = next(n for n in wf09["nodes"] if n["id"] == 22)
    n23 = next(n for n in wf09["nodes"] if n["id"] == 23)
    assert len(n22["widgets_values"]) == 4 and len(n23["widgets_values"]) == 4
    assert len([n for n in wf09["nodes"] if n["type"] == "TTMiniMaxH3QualityGate"]) == 2
    assert "09" in wf09["nodes"][0]["title"]

    wf12 = json.loads((rem_dir / "12-H3-Storyboard-Continuity-2Shot-Remote.json").read_text(encoding="utf-8"))
    assert "12" in wf12["nodes"][0]["title"]

    # Check non-overlap on all 5 fixed workflow JSONs
    for p in (
        ex_dir / "07-H3-Image-16Ref-MultiRef-Edit.json",
        ex_dir / "09-H3-Storyboard-Continuity-2Shot.json",
        rem_dir / "10-H3-Image-16Ref-4MP-Edit.json",
        rem_dir / "12-H3-Storyboard-Continuity-2Shot-Remote.json",
    ):
        nodes_j = json.loads(p.read_text(encoding="utf-8"))["nodes"]
        for i in range(len(nodes_j)):
            x1, y1 = nodes_j[i]["pos"]
            w1, h1 = nodes_j[i]["size"]
            for j in range(i + 1, len(nodes_j)):
                x2, y2 = nodes_j[j]["pos"]
                w2, h2 = nodes_j[j]["size"]
                overlap = (x1 < x2 + w2) and (x2 < x1 + w1) and (y1 < y2 + h2) and (y2 < y1 + h1)
                assert not overlap, f"{p.name}: nodes {nodes_j[i]['id']} and {nodes_j[j]['id']} overlap!"

    # 3. #44 + #49b: h3-stack verify-deploy --json catches 0 anchors & online ComfyUI-Manager config
    h3_stack_bin = TOOLS_DIR / "h3-stack"
    if not h3_stack_bin.is_file():
        h3_stack_bin = TOOLS_DIR.parent / "scripts" / "h3-stack.sh"
    h3_dir = tmp_path / "h3"
    comfy_dir = tmp_path / "comfy"
    friend_dir = tmp_path / "friend"
    for d in (
        h3_dir,
        comfy_dir / "custom_nodes" / "tt_minimax_h3" / "remote_workflows",
        comfy_dir / "input",
        friend_dir / "custom_nodes" / "tt_minimax_h3" / "example_workflows",
        friend_dir / "user" / "__manager",
    ):
        d.mkdir(parents=True, exist_ok=True)
    for fn in ("h3_3card_nodes.py", "h6_nodes.py"):
        (h3_dir / fn).write_text("# ok\n", encoding="utf-8")
        (comfy_dir / "custom_nodes" / fn).write_text("# ok\n", encoding="utf-8")
    (h3_dir / "h3_fast_media.abi3.so").write_bytes(b"ELF")
    for fn in ("nodes.py", "__init__.py"):
        (comfy_dir / "custom_nodes" / "tt_minimax_h3" / fn).write_text("# ok\n", encoding="utf-8")
        (friend_dir / "custom_nodes" / "tt_minimax_h3" / fn).write_text("# ok\n", encoding="utf-8")
    rwf = json.dumps({"nodes": [{"id": 1, "type": "TTMiniMaxH3GenerateRemote"}]})
    (comfy_dir / "custom_nodes" / "tt_minimax_h3" / "remote_workflows" / "04-Remote.json").write_text(rwf, encoding="utf-8")
    (friend_dir / "custom_nodes" / "tt_minimax_h3" / "example_workflows" / "04-Remote.json").write_text(rwf, encoding="utf-8")
    (friend_dir / "user" / "__manager" / "config.ini").write_text("[default]\nnetwork_mode = public\ndb_mode = remote\n", encoding="utf-8")
    env = dict(os.environ, H3_DIR=str(h3_dir), H3_COMFY_DIR=str(comfy_dir), H3_REMOTE_CLIENT_DIR=str(friend_dir))

    # Fails on both 0 anchors and public network_mode
    r_bad = subprocess.run([str(h3_stack_bin), "verify-deploy", "--json"], env=env, capture_output=True, text=True, timeout=15)
    assert r_bad.returncode == 1
    obj_bad = json.loads(r_bad.stdout)
    assert obj_bad["ok"] is False
    failed_labels = {c["label"] for c in obj_bad["checks"] if not c["ok"]}
    assert "anchors" in failed_labels and "remote-client/manager_config" in failed_labels

    # Fix both -> verify-deploy --json PASSES!
    (comfy_dir / "input" / "bakeoff_ok.png").write_bytes(b"\x89PNG\r\n\x1a\n" + _st.pack(">I4sII", 13, b"IHDR", 1280, 704))
    (friend_dir / "user" / "__manager" / "config.ini").write_text("[default]\nnetwork_mode = offline\ndb_mode = cache\n", encoding="utf-8")
    r_ok = subprocess.run([str(h3_stack_bin), "verify-deploy", "--json"], env=env, capture_output=True, text=True, timeout=15)
    assert r_ok.returncode == 0
    assert json.loads(r_ok.stdout)["ok"] is True


def test_floor16_h3_stack_embedded_python_and_metal_cache_prune(tmp_path):
    """Compile every embedded <<'PY' block in h3-stack & h3_switch_ckpt.sh and exercise 3-level metal-cache prune."""
    import json
    import os
    import re
    import subprocess
    import time

    h3_stack_bin = TOOLS_DIR / "h3-stack"
    if not h3_stack_bin.is_file():
        h3_stack_bin = TOOLS_DIR.parent / "scripts" / "h3-stack.sh"
    ckpt_bin = TOOLS_DIR / "h3_switch_ckpt.sh"
    if not ckpt_bin.is_file():
        ckpt_bin = TOOLS_DIR.parent / "scripts" / "h3-ckpt.sh"

    for script_path in (h3_stack_bin, ckpt_bin):
        if not script_path.is_file():
            continue
        txt = script_path.read_text(encoding="utf-8")
        blocks = list(re.finditer(r"<<'PY'\n(.*?)\nPY\b", txt, re.S))
        assert blocks, f"expected embedded PY blocks in {script_path}"
        for idx, m in enumerate(blocks, 1):
            line_no = txt[: m.start()].count("\n") + 2
            compile(m.group(1), f"{script_path.name}:block{idx}@L{line_no}", "exec")

    # Exercise h3-stack cache --prune-metal-cache --force --json on a 3-level <build>/kernels/<op>/<hash> tree
    metal_dir = tmp_path / "tt-metal-cache"
    old_leaf = metal_dir / "9306116277277556189" / "kernels" / "matmul_op" / "deadbeef01"
    fresh_leaf = metal_dir / "9306116277277556189" / "kernels" / "matmul_op" / "cafebabe02"
    old_leaf.mkdir(parents=True)
    fresh_leaf.mkdir(parents=True)
    old_file = old_leaf / "kernel.elf"
    fresh_file = fresh_leaf / "kernel.elf"
    old_file.write_bytes(b"A" * 4096)
    fresh_file.write_bytes(b"B" * 2048)
    old_t = time.time() - 5 * 86400
    os.utime(old_file, (old_t, old_t))
    os.utime(old_leaf, (old_t, old_t))

    h3_dir = tmp_path / "h3"
    h3_dir.mkdir()
    # Copy h3_weight_cache.py or point H3_DIR to TOOLS_DIR; use a stub h3_weight_cache.py so test is 100% isolated
    (h3_dir / "h3_weight_cache.py").write_text(
        "def inspect_and_prune_weight_caches(prune_stale=False):\n"
        "    return {'entries': [], 'total_bytes': 0, 'stale_bytes': 0, 'pruned': []}\n",
        encoding="utf-8",
    )
    lock_file = tmp_path / "op.lock"
    comfy_dir = tmp_path / "comfy"
    (comfy_dir / "input").mkdir(parents=True)
    uv_dir = tmp_path / "uv"
    uv_dir.mkdir()
    dp_dir = tmp_path / "seedvr2_dp"
    dp_dir.mkdir()

    env = dict(
        os.environ,
        H3_DIR=str(h3_dir),
        H3_COMFY_DIR=str(comfy_dir),
        H3_METAL_CACHE_DIR=str(metal_dir),
        H3_SEEDVR2_DP_CACHE_DIR=str(dp_dir),
        H3_UV_CACHE_DIR=str(uv_dir),
        H3_STACK_OP_FLOCK=str(lock_file),
        H3_METAL_CACHE_MAX_AGE_DAYS="3",
        H3_METAL_CACHE_MAX_GIB="20",
    )
    res = subprocess.run(
        [str(h3_stack_bin), "cache", "--prune-metal-cache", "--force", "--json"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res.returncode == 0, f"stderr={res.stderr}\nstdout={res.stdout}"
    data = json.loads(res.stdout)
    mc = data["tt_metal_cache"]
    assert mc["pruned_entries"] == 1
    assert mc["reclaimed_bytes"] >= 4096
    assert not old_leaf.exists()
    assert fresh_leaf.exists()


def test_floor17_nodes_workflows_stack_and_ckpt_refinements(tmp_path: Path, monkeypatch) -> None:
    """Floor 17 #29/#31/#34/#35/#36/#41/#44/#47: nodes, all 20 workflows, h3-stack clean-tmp /dev/shm & protect_cutoff, h3-ckpt."""
    import base64
    import os
    import subprocess
    import time
    torch = pytest.importorskip("torch")

    # 1. #29 _video_input_to_b64 stages via TemporaryDirectory/clip.mp4 for path-based save_to
    saved_paths: list[str] = []

    class _PathVideo:
        def get_stream_source(self):
            return None

        def save_to(self, path_str):
            saved_paths.append(str(path_str))
            Path(path_str).write_bytes(b"MP4_TMP_PATH")

    assert base64.b64decode(h3_pack._video_input_to_b64(_PathVideo())) == b"MP4_TMP_PATH"
    assert saved_paths and saved_paths[0].endswith("clip.mp4") and not Path(saved_paths[0]).exists()

    # 2. #31 TTMiniMaxH3QualityGate returns cloned worst_frame (independent storage)
    imgs = torch.zeros((4, 32, 32, 3), dtype=torch.float32)
    res_q = h3_pack.TTMiniMaxH3QualityGate().check(imgs, strict_raise=False)
    worst_t = res_q["result"][3]
    assert worst_t.shape == (1, 32, 32, 3) and worst_t.data_ptr() != imgs.data_ptr()

    # 3. #34 _remote_post_via_async_jobs sends Idempotency-Key, retries transient POST 503, and fetches /result?consume=1
    seen_req: list[tuple[str, str, dict | None]] = []
    post_n = [0]

    def _http_f17(method: str, url: str, body=None, timeout_s: int = 30, headers=None):
        seen_req.append((method, url, headers))
        if method == "POST" and url.endswith("/jobs"):
            post_n[0] += 1
            if post_n[0] == 1:
                return 503, b"retry", {}
            return 202, json.dumps({"job_id": "abc123def456"}).encode(), {}
        if method == "GET" and url.endswith("/jobs/abc123def456"):
            return 200, json.dumps({"status": "done", "step": 10, "max_steps": 10, "stage": "Complete"}).encode(), {}
        if method == "GET" and url.endswith("/jobs/abc123def456/result?consume=1"):
            return 200, b"MP4_OK", {"x-h3-metrics": '{"ok":true}'}
        raise AssertionError(f"Unexpected {method} {url}")

    monkeypatch.setattr(h3_pack.time, "sleep", lambda _s: None)
    mp4_b, m_s = h3_pack._remote_post_via_async_jobs(
        "http://127.0.0.1:8197", {"mode": "t2va"}, 30, http_fn=_http_f17, poll_interval_s=0.0
    )
    assert mp4_b == b"MP4_OK" and m_s == '{"ok":true}'
    post_hdrs = [h for m, u, h in seen_req if m == "POST" and u.endswith("/jobs")]
    assert len(post_hdrs) == 2 and post_hdrs[0] == post_hdrs[1] and "Idempotency-Key" in (post_hdrs[0] or {})

    # 4. #36 All 20 workflow JSONs: 0 untitled, 0 stale tokens, 0 overlaps, expanded sizes, 09 LINK 39 via N11
    ex_dir = TOOLS_DIR / "tt_minimax_h3" / "example_workflows"
    rem_dir = TOOLS_DIR / "tt_minimax_h3" / "remote_workflows"
    all_wfs = sorted(list(ex_dir.glob("*.json")) + list(rem_dir.glob("*.json")))
    assert len(all_wfs) >= 19
    for p in all_wfs:
        d = json.loads(p.read_text(encoding="utf-8"))
        nodes = d["nodes"]
        for n in nodes:
            assert n.get("title"), f"{p.name}: untitled node {n['id']}"
            blob = json.dumps({"title": n.get("title"), "note": n.get("widgets_values") if n["type"] == "MarkdownNote" else None})
            for stale in ("3-Card", "3x P150", "~185 s", "~185s"):
                assert stale not in blob, f"{p.name}: stale token {stale} in node {n['id']}"
            if n["type"] == "TTMiniMaxH3GenerateRemote":
                assert n["size"][1] >= 620, f"{p.name}: TTMiniMaxH3GenerateRemote clipped {n['size']}"
            if n["type"] == "TTMiniMaxH3ImageGenerate" and len(n.get("inputs", [])) >= 12:
                assert n["size"][1] >= 760, f"{p.name}: 16-ref ImageGenerate clipped {n['size']}"
        for i in range(len(nodes)):
            x1, y1 = nodes[i]["pos"]
            w1, h1 = nodes[i]["size"]
            for j in range(i + 1, len(nodes)):
                x2, y2 = nodes[j]["pos"]
                w2, h2 = nodes[j]["size"]
                assert not ((x1 < x2 + w2) and (x2 < x1 + w1) and (y1 < y2 + h2) and (y2 < y1 + h1)), (
                    f"{p.name}: nodes {nodes[i]['id']} and {nodes[j]['id']} overlap!"
                )
    wf09 = json.loads((ex_dir / "09-H3-Storyboard-Continuity-2Shot.json").read_text(encoding="utf-8"))
    lk39 = next(lk for lk in wf09["links"] if lk[0] == 39)
    assert lk39[1] == 11 and lk39[2] == 0 and lk39[3] == 20

    # 5. #47 h3-stack clean-tmp reaps aged /dev/shm/h3_qwen3vl_resp_*.bin and spares fresh ones
    h3_stack_bin = TOOLS_DIR / "h3-stack"
    if not h3_stack_bin.is_file():
        h3_stack_bin = TOOLS_DIR.parent / "scripts" / "h3-stack.sh"
    shm_dir = tmp_path / "shm"
    shm_dir.mkdir()
    old_shm = shm_dir / "h3_qwen3vl_resp_old123.bin"
    fresh_shm = shm_dir / "h3_qwen3vl_resp_fresh123.bin"
    old_shm.write_bytes(b"X" * 2048)
    fresh_shm.write_bytes(b"Y" * 2048)
    old_ts = time.time() - 7200.0
    os.utime(old_shm, (old_ts, old_ts))
    env = dict(os.environ)
    env["H3_SHM_DIR"] = str(shm_dir)
    env["H3_COMFY_DIR"] = str(tmp_path / "comfy")
    env["H3_DIR"] = str(tmp_path / "h3")
    env["H3_COMFY_URL"] = "http://127.0.0.1:1"
    env["H3_VIDEO_METRICS_URL"] = "http://127.0.0.1:1"
    env["H3_VIDEO_TASKS_URL"] = "http://127.0.0.1:1"
    env["H3_QWEN_HEALTH_URL"] = "http://127.0.0.1:1"
    env["H3_IMAGE_HEALTH_URL"] = "http://127.0.0.1:1"
    env["H3_IMAGE_METRICS_URL"] = "http://127.0.0.1:1"
    (tmp_path / "comfy" / "input").mkdir(parents=True)
    (tmp_path / "h3").mkdir(parents=True)
    res_dry = subprocess.run([str(h3_stack_bin), "clean-tmp", "--json"], env=env, capture_output=True, text=True, timeout=15)
    assert res_dry.returncode == 0
    d_dry = json.loads(res_dry.stdout)
    assert any(it["path"] == str(old_shm) and not it["removed"] for it in d_dry["items"])
    assert not any(it["path"] == str(fresh_shm) for it in d_dry["items"])
    res_app = subprocess.run([str(h3_stack_bin), "clean-tmp", "--apply", "--json"], env=env, capture_output=True, text=True, timeout=15)
    assert res_app.returncode == 0
    assert not old_shm.exists() and fresh_shm.exists()


def test_floor18_nodes_4card_labels_2mp_preset_and_workflows() -> None:
    """Floor 18 Wave 3 (#40-#42): 2048x1120 preset, 4-Card display names, no Floor 9 stickies, trailing batch_id."""
    nmod = h3_pack

    vals = [v for v, _lbl in nmod.IMAGE_SIZE_TABLE]
    assert "2048x1120" in vals
    assert vals.index("2048x1120") < vals.index(None)
    for k, disp in nmod.NODE_DISPLAY_NAME_MAPPINGS.items():
        assert "3-Card" not in disp, f"Stale 3-Card display name on {k}: {disp}"

    for sub in ("example_workflows", "remote_workflows"):
        for p in sorted((TOOLS_DIR / "tt_minimax_h3" / sub).glob("*.json")):
            raw = p.read_text(encoding="utf-8")
            assert "Floor 9" not in raw, f"Stale Floor 9 in {p.name}"
            d = json.loads(raw)
            for n in d.get("nodes", []):
                if n.get("type") == "TTMiniMaxH3ImageGenerate":
                    assert len(n["widgets_values"]) == 15 and n["widgets_values"][-1] == ""
                elif n.get("type") == "TTMiniMaxH3GenerateRemote":
                    assert len(n["widgets_values"]) == 27 and n["widgets_values"][-3:] == ["", "None (Main Model)", 1.0]
                elif n.get("type") == "TTMiniMaxH3StackLoader":
                    assert len(n["widgets_values"]) == 17 and n["widgets_values"][-3:] == ["", "None (Main Model)", 1.0]


def test_floor19_nodes_2mp_cap_batch_id_hifi4_retry_queue_gate_and_wf09(tmp_path: Path, monkeypatch) -> None:
    """Floor 19 #26/#33/#34/#35: 2048x1120 area cap, StackLoader batch_id & accurate hifi4, async submit retry + result grace, queue_gate wake & task_done order, wf09 Shot 2 slots."""
    import threading
    import types
    import tt_minimax_h3.queue_gate as qg

    nmod = h3_pack
    # 1. #34 StackLoader trailing batch_id + Phase 3 lora_name/lora_scale + accurate hifi4_active when switching off pristine_hifi4
    opt_keys = list(nmod.TTMiniMaxH3StackLoader.INPUT_TYPES()["optional"].keys())
    assert opt_keys[-3:] == ["batch_id", "lora_name", "lora_scale"] and len(opt_keys) == 12

    dummy_model = types.SimpleNamespace(model_options={"transformer_options": {}}, model=types.SimpleNamespace())
    hooks = nmod._StackHooks(
        arm_fast_paths=lambda: None,
        server_stat=lambda _s: {"mode": "fl2va", "profile": "pristine_hifi4", "pristine_hifi4": True, "dram_free_mib_per_card": 9000},
        switch_ckpt=lambda _m, _p: None,
        reset_sock_pool=lambda _s: None,
        load_unet=lambda _c: dummy_model,
        load_vae=lambda _v: object(),
        wrap_dit=lambda m, _s: m,
        switch_profile=lambda m, _s, _p: m,
        sigma_shift=lambda m, _sv, _sa: m,
        wrap_vae=lambda v, _s, _t: v,
        load_clip=lambda _u, _t: object(),
        hot_swap_ckpt=None,
    )
    monkeypatch.setattr(nmod, "_RUNTIME_HOOKS", hooks)
    res = nmod.TTMiniMaxH3StackLoader().load(
        mode=nmod.DEFAULT_MODE_LABEL,
        profile=nmod.DEFAULT_PROFILE_LABEL,  # bfp8_sparse
        canvas=nmod.DEFAULT_CANVAS_LABEL,
        duration=nmod.DEFAULT_DURATION_LABEL,
        h6_sock=str(tmp_path / "h6.sock"),
        batch_id="scene-07",
    )
    assert "hifi4=False" in res[7]
    assert res[0].model_options["transformer_options"]["_h3_batch_id"] == "scene-07"

    # 2. #26 TTMiniMaxH3ImageGenerate caps default min_generation_area to requested 2048x1120 area
    captured: list[dict] = []
    if "torch" not in sys.modules:
        import importlib.util
        if importlib.util.find_spec("torch") is None:
            monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cat=lambda xs, dim=0: xs[0]))
    monkeypatch.setattr(
        nmod,
        "_IMAGE_POST_FN",
        lambda _ep, payload, _to: (captured.append(dict(payload)), {"data": [{"b64_json": "AA=="}], "timing": {}})[1],
    )
    monkeypatch.setattr(nmod, "_png_b64_to_comfy_image", lambda _b64: "img_ok")
    lbl_2k = next(lbl for val, lbl in nmod.IMAGE_SIZE_TABLE if val == "2048x1120")
    nmod.TTMiniMaxH3ImageGenerate().generate(
        prompt="test",
        size_preset=lbl_2k,
        seed=1,
        steps=6,
        min_generation_area=nmod.DEFAULT_IMAGE_MIN_AREA_LABEL,
    )
    assert captured and captured[-1]["min_generation_area"] == 2048 * 1120

    # 3. #33 _image_post_via_async_jobs retries transient 503 on submit AND fetches /result even after tight deadline
    seq = [
        (503, b'{"ok":false}', {}),
        (202, b'{"ok":true,"job_id":"abcdef012345"}', {}),
        (200, b'{"ok":true,"status":"done","step":6,"max_steps":6,"stage":"Complete"}', {}),
        (200, b'{"data":[{"b64_json":""}],"timing":{}}', {}),
    ]
    idx_call = [0]

    def _fake_http(_m, _u, _b, _to):
        i = idx_call[0]
        idx_call[0] += 1
        return seq[i]

    out_j = nmod._image_post_via_async_jobs(
        "http://127.0.0.1:8199/v1/images/generations",
        {"prompt": "hi"},
        timeout_s=5,
        http_fn=_fake_http,
        poll_interval_s=0.0,
    )
    assert "data" in out_j and idx_call[0] == 4

    # 4. #33 ComfyQueueGate._schedule_wake does NOT clobber an earlier deadline; _wrapped_task_done reads post-done history
    class _StubPQ:
        def __init__(self):
            self.mutex = threading.RLock()
            self.not_empty = threading.Condition(self.mutex)
            self.queue = []
            self.currently_running = {0: (0, "p1", {}, {})}
            self.task_counter = 1
            self.history = {
                "p0": {
                    "status": {"status_str": "success", "messages": [["execution_start", {"timestamp": 1000}], ["execution_success", {"timestamp": 11000}]]},
                    "prompt": [0, "p0", {}],
                }
            }

        def put(self, item):
            self.queue.append(item)

        def get(self, timeout=None):
            return None

        def task_done(self, item_id, _res, _st, process_item=None):
            self.currently_running.pop(item_id, None)
            self.history["p1"] = {
                "status": {"status_str": "success", "messages": [["execution_start", {"timestamp": 1000}], ["execution_success", {"timestamp": 11000}]]},
                "prompt": [0, "p1", {}],
            }

    pq = _StubPQ()
    gate = qg.install_on_queue(pq)
    assert gate is not None
    gate._schedule_wake(0.2)
    early_at = gate._pending_wake_at
    t_early = gate._pending_timer
    assert early_at is not None and t_early is not None
    gate._schedule_wake(5.0)
    assert gate._pending_wake_at == early_at  # later deadline must NOT overwrite earlier wake
    # /saudit VULN-6: early wake_worker() cancels the armed timer cleanly so it cannot clobber a later wake
    gate.wake_worker()
    assert gate._pending_wake_at is None and t_early.finished.is_set()

    # /saudit VULN-11: _post_image_jobs_with_transient_retry must NOT blind-retry TimeoutError on non-idempotent POST
    t_calls = [0]

    def _timeout_http(_m, _u, _b, _to):
        t_calls[0] += 1
        raise TimeoutError("server already accepted")

    with pytest.raises(TimeoutError):
        nmod._image_post_via_async_jobs(
            "http://127.0.0.1:8199/v1/images/generations",
            {"prompt": "hi"},
            timeout_s=5,
            http_fn=_timeout_http,
            poll_interval_s=0.0,
        )
    assert t_calls[0] == 1

    est_seen: list[float | None] = []
    orig_nf = gate.scheduler.note_finished
    gate.scheduler.note_finished = lambda pid, *, status="success", est_s=None, **kw: (
        est_seen.append(est_s),
        orig_nf(pid, status=status, est_s=est_s, **kw),
    )[1]
    pq.task_done(0, {}, {"status_str": "success"})
    assert est_seen == [10.0]

    # 5. #35 Workflow 09 Shot 2 Nodes 22/23 canonical input order (prompt, width, height, length) + links + Node 25 widgets_values
    wf09 = json.loads((TOOLS_DIR / "tt_minimax_h3" / "example_workflows" / "09-H3-Storyboard-Continuity-2Shot.json").read_text(encoding="utf-8"))
    by_id = {n["id"]: n for n in wf09["nodes"]}
    for nid in (22, 23):
        in_names = [i["name"] for i in by_id[nid]["inputs"]]
        assert in_names == ["clip", "vae", "first_frame", "prompt", "width", "height", "length"]
        assert [o["name"] for o in by_id[nid]["outputs"]] == ["positive", "LATENT"]
    assert by_id[25].get("widgets_values") == []
    lk_by_id = {lk[0]: lk for lk in wf09["links"]}
    assert lk_by_id[42][3:5] == [22, 3] and lk_by_id[46][3:5] == [22, 4] and lk_by_id[48][3:5] == [22, 6]
    assert lk_by_id[43][3:5] == [23, 3] and lk_by_id[51][3:5] == [23, 4] and lk_by_id[53][3:5] == [23, 6]


def test_tt_minimax_h3_ultimate_upscale_node_and_contract(monkeypatch) -> None:
    """Red-first: TTMiniMaxH3UltimateUpscale exported locally & on remote-client without altering ImageGenerate."""
    import base64
    import io
    import numpy as np
    from PIL import Image

    assert "TTMiniMaxH3UltimateUpscale" in h3_pack.NODE_CLASS_MAPPINGS
    assert "TTMiniMaxH3UltimateUpscale" in h3_pack.NODE_DISPLAY_NAME_MAPPINGS
    assert "TTMiniMaxH3UltimateUpscale" in h3_pack.REMOTE_NODE_KEYS

    # Existing TTMiniMaxH3ImageGenerate 15-widget contract remains strictly intact
    img_it = h3_pack.TTMiniMaxH3ImageGenerate.INPUT_TYPES()
    assert list(img_it["required"].keys()) == ["prompt", "size_preset", "seed", "steps"]
    assert list(img_it["optional"].keys())[-3:] == ["batch_count", "ref_max_short_edge", "batch_id"]

    cls = h3_pack.TTMiniMaxH3UltimateUpscale
    it = cls.INPUT_TYPES()
    assert "image" in it["required"] and "prompt" in it["required"] and "denoise" in it["required"]
    assert cls.RETURN_TYPES == ("IMAGE", "STRING")

    calls: list[tuple[str, dict]] = []

    def _fake_post(endpoint: str, payload: dict, timeout_s: int) -> dict:
        calls.append((endpoint, dict(payload)))
        raw = base64.b64decode(payload["init_image_b64"])
        with Image.open(io.BytesIO(raw)) as im:
            buf = io.BytesIO()
            im.convert("RGB").save(buf, format="PNG")
            return {"data": [{"b64_json": base64.b64encode(buf.getvalue()).decode("ascii")}], "timing": {"total_s": 1.2}}

    monkeypatch.setattr(h3_pack, "_IMAGE_POST_FN", _fake_post)

    # Works cleanly with numpy or torch-like [1, H, W, 3] float32 input in [0, 1]
    inp = np.full((1, 256, 320, 3), 0.5, dtype=np.float32)
    node = cls()
    out_img, metrics_json = node.upscale(
        image=inp,
        prompt="crisp film photography detail",
        scale_by=2.0,
        tile_size=384,
        tile_padding=64,
        denoise=0.35,
        steps=6,
        seed=42,
        seam_fix=False,
    )
    assert tuple(out_img.shape) == (1, 512, 640, 3)
    assert len(calls) >= 4
    for ep, pl in calls:
        assert ep.endswith("/v1/images/edits")
        assert pl["denoise"] == pytest.approx(0.35)
        assert pl["min_generation_area"] == 384 * 384
    m = json.loads(metrics_json)
    assert m["tiles"] == len(calls) and m["out_size"] == "640x512"


def test_wave_c_tt_usdu_stills_node_model_and_atomic_group(monkeypatch) -> None:
    """Wave C: TTMiniMaxH3UltimateUpscale sends model='tt_usdu_stills' + consistent per-image batch_id/atomic_group across grid+seam tiles."""
    import base64
    import io
    import numpy as np
    from PIL import Image
    import tt_minimax_h3.nodes as nmod

    calls: list[dict] = []

    def _fake_post(_ep: str, payload: dict, _to: int) -> dict:
        calls.append(dict(payload))
        raw = base64.b64decode(payload["init_image_b64"])
        with Image.open(io.BytesIO(raw)) as im:
            buf = io.BytesIO()
            im.convert("RGB").save(buf, format="PNG")
            return {"data": [{"b64_json": base64.b64encode(buf.getvalue()).decode("ascii")}]}

    monkeypatch.setattr(nmod, "_IMAGE_POST_FN", _fake_post)
    inp = np.full((1, 256, 320, 3), 0.5, dtype=np.float32)
    nmod.TTMiniMaxH3UltimateUpscale().upscale(
        image=inp, prompt="sharp detail", scale_by=2.0, tile_size=384, tile_padding=64, denoise=0.35, steps=6, seed=42, seam_fix=True,
    )
    assert len(calls) >= 5
    bids = {c.get("batch_id") for c in calls}
    agrps = {c.get("atomic_group") for c in calls}
    assert len(bids) == 1 and len(agrps) == 1 and bids == agrps
    tag = next(iter(bids))
    assert isinstance(tag, str) and tag.startswith("usdu_")
    assert all(c.get("model") == "tt_usdu_stills" for c in calls)


def test_polish_usdu_tile_png_encoder_rust_and_pil_fallback(monkeypatch) -> None:
    """Wave 2 red-first: _encode_usdu_tile_png_bytes uses Rust encode_png_rgb_ptr, recovers from PEP-420, falls back to PIL."""
    import io
    import types
    import numpy as np
    from PIL import Image
    import tt_minimax_h3.nodes as nmod
    import tt_minimax_h3.nodes_upscale as nu

    assert getattr(nmod, "_encode_usdu_tile_png_bytes", None) is nu._encode_usdu_tile_png_bytes

    # Non-contiguous strided slice crop
    full = np.arange(16 * 20 * 3, dtype=np.uint8).reshape(16, 20, 3)
    crop = full[2:10, 3:15, :]
    assert not crop.flags["C_CONTIGUOUS"]

    # 1. Fast path via fake h3_fast_media.encode_png_rgb_ptr
    seen_calls: list[tuple[int, int, int, int, bool]] = []

    def _fake_rust_png(ptr: int, nbytes: int, w: int, h: int, fast: bool = True) -> bytes:
        seen_calls.append((ptr, nbytes, w, h, fast))
        assert ptr > 0 and nbytes == w * h * 3 and fast is True
        buf = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(crop, dtype=np.uint8), mode="RGB").save(buf, format="PNG", compress_level=1)
        return buf.getvalue()

    fake_fm = types.ModuleType("h3_fast_media")
    fake_fm.encode_png_rgb_ptr = _fake_rust_png
    monkeypatch.setitem(sys.modules, "h3_fast_media", fake_fm)
    monkeypatch.setattr(nu, "_FAST_PNG_TRIED", False)
    monkeypatch.setattr(nu, "_FAST_PNG_FN", None)
    out_fast = nmod._encode_usdu_tile_png_bytes(crop)
    assert len(seen_calls) == 1 and seen_calls[0][2:5] == (12, 8, True)
    dec_fast = np.asarray(Image.open(io.BytesIO(out_fast)))
    assert np.array_equal(dec_fast, crop)

    # 2. Empty PEP-420 namespace package -> popped without re-polluting sys.modules, falls back cleanly to PIL
    empty_ns = types.ModuleType("h3_fast_media")
    monkeypatch.setitem(sys.modules, "h3_fast_media", empty_ns)
    monkeypatch.setattr(nu, "FAST_MEDIA_FALLBACK_DIRS", ())
    monkeypatch.setattr(nu, "_FAST_PNG_TRIED", False)
    monkeypatch.setattr(nu, "_FAST_PNG_FN", None)
    out_pil = nu._encode_usdu_tile_png_bytes(crop)
    assert sys.modules.get("h3_fast_media") is not empty_ns
    assert "h3_fast_media" not in sys.modules or callable(getattr(sys.modules["h3_fast_media"], "encode_png_rgb_ptr", None))
    dec_pil = np.asarray(Image.open(io.BytesIO(out_pil)))
    assert np.array_equal(dec_pil, crop)

    # 3. Invalid shapes / zero dims / non-uint8 dtype rejected (VULN-3 fail-closed)
    with pytest.raises(ValueError):
        nu._encode_usdu_tile_png_bytes(np.zeros((0, 8, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        nu._encode_usdu_tile_png_bytes(np.zeros((8, 8, 4), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        nu._encode_usdu_tile_png_bytes(np.full((4, 4, 3), 0.9, dtype=np.float32))

    # 4. VULN-2: PEP-420 recovery when fallback dir is already on sys.path, without evicting real compiled modules
    import importlib
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        shadow_d = Path(td) / "shadow"
        real_d = Path(td) / "real"
        (shadow_d / "h3_fast_media").mkdir(parents=True)
        real_d.mkdir()
        (real_d / "h3_fast_media.py").write_text("def encode_png_rgb_ptr(*a): return b'PNG'\n", encoding="utf-8")
        monkeypatch.setattr(sys, "path", [str(shadow_d)])
        monkeypatch.delitem(sys.modules, "h3_fast_media", raising=False)
        importlib.invalidate_caches()
        import h3_fast_media as _shadow_ns  # noqa: F401
        assert getattr(sys.modules["h3_fast_media"], "__file__", None) is None
        monkeypatch.setattr(sys, "path", [str(shadow_d), str(real_d)])
        monkeypatch.setattr(nu, "FAST_MEDIA_FALLBACK_DIRS", (str(real_d),))
        monkeypatch.setattr(nu, "_FAST_PNG_TRIED", False)
        monkeypatch.setattr(nu, "_FAST_PNG_FN", None)
        rec_fn = nu._try_fast_png_encoder()
        assert callable(rec_fn), "VULN-2: failed to recover after popping PEP-420 namespace when fallback dir already in sys.path"

        # Real module (with __file__) lacking encode_png_rgb_ptr must NOT be evicted from sys.modules
        real_old = types.ModuleType("h3_fast_media")
        real_old.__file__ = "/fake/h3_fast_media.abi3.so"
        monkeypatch.setitem(sys.modules, "h3_fast_media", real_old)
        monkeypatch.setattr(nu, "_FAST_PNG_TRIED", False)
        monkeypatch.setattr(nu, "_FAST_PNG_FN", None)
        assert nu._try_fast_png_encoder() is None
        assert sys.modules.get("h3_fast_media") is real_old


def test_phase3_lora_stack_loader_and_generate_remote_hooks(tmp_path: Path, monkeypatch) -> None:
    """Phase 3 (torch-free): StackLoader guards hooks.set_lora, calls set_lora AFTER switch_profile incl Main reset; GenerateRemote normalizes & forwards lora_name/lora_scale."""
    import types

    # 1. Trailing optional keys appended strictly after batch_id on both nodes
    sl_opt = list(h3_pack.TTMiniMaxH3StackLoader.INPUT_TYPES()["optional"].keys())
    assert sl_opt[-3:] == ["batch_id", "lora_name", "lora_scale"] and len(sl_opt) == 12
    rem_opt = list(h3_pack.TTMiniMaxH3GenerateRemote.INPUT_TYPES()["optional"].keys())
    assert rem_opt[-3:] == ["batch_id", "lora_name", "lora_scale"]

    # 2. StackLoader invokes set_lora AFTER switch_profile (both project LoRA and Main reset) and appends lora=... to status_info
    order: list[str] = []
    dummy_model = types.SimpleNamespace(model_options={"transformer_options": {}}, model=types.SimpleNamespace())
    hooks = h3_pack._StackHooks(
        arm_fast_paths=lambda: None,
        server_stat=lambda _s: {"mode": "fl2va", "profile": "bfp8_sparse", "dram_free_mib_per_card": 9000},
        switch_ckpt=lambda _m, _p: None,
        reset_sock_pool=lambda _s: None,
        load_unet=lambda _c: dummy_model,
        load_vae=lambda _v: object(),
        wrap_dit=lambda m, _s: m,
        switch_profile=lambda m, _s, _p: order.append("switch_profile") or m,
        sigma_shift=lambda m, _sv, _sa: m,
        wrap_vae=lambda v, _s, _t: v,
        load_clip=lambda _u, _t: object(),
        hot_swap_ckpt=None,
        set_lora=lambda _s, lid, sc: order.append(f"set_lora:{lid}:{sc}") or {"ok": True},
    )
    monkeypatch.setattr(h3_pack, "_RUNTIME_HOOKS", hooks)
    res_p = h3_pack.TTMiniMaxH3StackLoader().load(
        mode=h3_pack.DEFAULT_MODE_LABEL,
        profile=h3_pack.DEFAULT_PROFILE_LABEL,
        canvas=h3_pack.DEFAULT_CANVAS_LABEL,
        duration=h3_pack.DEFAULT_DURATION_LABEL,
        h6_sock=str(tmp_path / "h6.sock"),
        lora_name="char1_v1",
        lora_scale=0.85,
    )
    assert order == ["switch_profile", "set_lora:char1_v1:0.85"]
    assert "lora=char1_v1" in res_p[7]

    order.clear()
    res_m = h3_pack.TTMiniMaxH3StackLoader().load(
        mode=h3_pack.DEFAULT_MODE_LABEL,
        profile=h3_pack.DEFAULT_PROFILE_LABEL,
        canvas=h3_pack.DEFAULT_CANVAS_LABEL,
        duration=h3_pack.DEFAULT_DURATION_LABEL,
        h6_sock=str(tmp_path / "h6.sock"),
        lora_name="None (Main Model)",
        lora_scale=1.0,
    )
    assert order == ["switch_profile", "set_lora::1.0"]
    assert "lora=main" in res_m[7]

    # Strict lora_scale validation on StackLoader
    for bad_sc in (float("nan"), float("inf"), True, -4.5, 4.5):
        with pytest.raises(ValueError, match="lora_scale"):
            h3_pack.TTMiniMaxH3StackLoader().load(
                mode=h3_pack.DEFAULT_MODE_LABEL,
                profile=h3_pack.DEFAULT_PROFILE_LABEL,
                canvas=h3_pack.DEFAULT_CANVAS_LABEL,
                duration=h3_pack.DEFAULT_DURATION_LABEL,
                h6_sock=str(tmp_path / "h6.sock"),
                lora_name="char1_v1",
                lora_scale=bad_sc,  # type: ignore[arg-type]
            )

    # 3. GenerateRemote normalizes "None (Main Model)" -> "" and forwards lora_name/lora_scale
    sent: list[dict] = []
    monkeypatch.setattr(h3_pack, "_REMOTE_POST_FN", lambda _u, pl, _t: sent.append(dict(pl)) or (b"MP4", "{}"))
    monkeypatch.setattr(h3_pack, "_REMOTE_VIDEO_WRAP_FN", lambda b: b)
    h3_pack.TTMiniMaxH3GenerateRemote().generate(
        mode="t2va",
        profile=h3_pack.DEFAULT_PROFILE_LABEL,
        tier=h3_pack.DEFAULT_TIER_LABEL,
        canvas=h3_pack.DEFAULT_CANVAS_LABEL,
        duration=h3_pack.DEFAULT_DURATION_LABEL,
        seed=42,
        positive_prompt="cinematic shot",
        lora_name="None (Main Model)",
        lora_scale=1.0,
    )
    assert sent[-1]["lora_name"] == "" and sent[-1]["lora_scale"] == 1.0
    h3_pack.TTMiniMaxH3GenerateRemote().generate(
        mode="t2va",
        profile=h3_pack.DEFAULT_PROFILE_LABEL,
        tier=h3_pack.DEFAULT_TIER_LABEL,
        canvas=h3_pack.DEFAULT_CANVAS_LABEL,
        duration=h3_pack.DEFAULT_DURATION_LABEL,
        seed=42,
        positive_prompt="cinematic shot",
        lora_name="char1_v1",
        lora_scale=0.75,
    )
    assert sent[-1]["lora_name"] == "char1_v1" and sent[-1]["lora_scale"] == 0.75


def test_floor20_lora_combo_validate_is_changed_and_queue_gate_cancel_none_return(monkeypatch) -> None:
    """Floor 20 Wave 1 (#10/#11): dynamic fail-open LoRA COMBO, VALIDATE_INPUTS, IS_CHANGED, and None-returning delete_queue_item."""
    import math
    import threading
    import tt_minimax_h3.queue_gate as qg

    # 1. Dynamic fail-open LoRA COMBO choices + VALIDATE_INPUTS accepts fresh IDs & rejects traversal + IS_CHANGED nan
    sl_it = h3_pack.TTMiniMaxH3StackLoader.INPUT_TYPES()["optional"]
    rem_it = h3_pack.TTMiniMaxH3GenerateRemote.INPUT_TYPES()["optional"]
    assert isinstance(sl_it["lora_name"][0], list) and h3_pack.DEFAULT_LORA_NONE_LABEL in sl_it["lora_name"][0]
    assert isinstance(rem_it["lora_name"][0], list) and h3_pack.DEFAULT_LORA_NONE_LABEL in rem_it["lora_name"][0]
    assert h3_pack.TTMiniMaxH3StackLoader.VALIDATE_INPUTS(lora_name="fresh_lora_v2") is True
    assert h3_pack.TTMiniMaxH3GenerateRemote.VALIDATE_INPUTS(lora_name="proj/fresh_v2") is True
    assert isinstance(h3_pack.TTMiniMaxH3StackLoader.VALIDATE_INPUTS(lora_name="../escape"), str)
    assert isinstance(h3_pack.TTMiniMaxH3GenerateRemote.VALIDATE_INPUTS(lora_name="bad//id"), str)
    assert math.isnan(h3_pack.TTMiniMaxH3StackLoader.IS_CHANGED())

    # 2. ComfyQueueGate.cancel_if_present handles stock ComfyUI None-returning delete_queue_item and calls note_finished ONCE
    class _StockNonePQ:
        def __init__(self):
            self.mutex = threading.RLock()
            self.not_empty = threading.Condition(self.mutex)
            self.queue = [(0, "p_pend", {}, {})]
            self.currently_running = {}
            self.task_counter = 1
            self.history = {}

        def put(self, item):
            self.queue.append(item)

        def get(self, timeout=None):
            return None

        def task_done(self, *_a, **_kw):
            pass

        def delete_queue_item(self, fn):
            self.queue = [it for it in self.queue if not fn(it)]
            return None  # Stock ComfyUI PromptQueue.delete_queue_item returns None!

    pq = _StockNonePQ()
    gate = qg.install_on_queue(pq)
    assert gate is not None
    nf_calls: list[tuple[str, str]] = []
    orig_nf = gate.scheduler.note_finished
    gate.scheduler.note_finished = lambda pid, *, status="success", **kw: (
        nf_calls.append((pid, status)),
        orig_nf(pid, status=status, **kw),
    )[1]
    out = gate.cancel_if_present("p_pend", actor="trev")
    assert out["outcome"] == "deleted_pending"
    assert nf_calls == [("p_pend", "cancelled")]

    import tt_minimax_h3 as pkg
    assert getattr(pkg, "WEB_DIRECTORY", None) == "./web"
    assert "WEB_DIRECTORY" in getattr(pkg, "__all__", [])






