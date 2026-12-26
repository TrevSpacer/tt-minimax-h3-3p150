# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Unit and HTTP integration tests for h3_video_api.py (guarded loopback MiniMax H3 v3 gateway)."""

from __future__ import annotations

import base64
import http.server
import json
from pathlib import Path
import sys
import threading
import urllib.error
import urllib.request

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import h3_video_api as api  # noqa: E402

PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isomFAKE_VIDEO_PAYLOAD"
FAKE_WAV = b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x00}\x00\x00\x00\xfa\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"
DIM_W = 1280
DIM_H = 704
FRAMES_5 = 5
FRAMES_141 = 141
SEED_DEFAULT = 7919
HTTP_OK = 200
HTTP_BAD_REQ = 400
MAX_REFS_EXCEEDED = 10


def test_validate_request_sanitizes_and_rejects_bad_inputs() -> None:
    req = api.validate_generate_payload(
        {
            "mode": "fl2va",
            "profile": "bfp8_sparse",
            "tier": "sub90_cinema_v3",
            "width": 1270,
            "height": 710,
            "length": 100,
            "seed": SEED_DEFAULT,
            "positive_prompt": "A warrior walks forward.",
            "negative_prompt": "blurry",
            "first_frame_b64": base64.b64encode(PNG_1X1).decode("ascii"),
        }
    )
    assert req.mode == "fl2va"
    assert req.stack_mode == "fl2va"
    assert (req.width, req.height, req.length) == (DIM_W, DIM_H, 107)
    assert req.first_frame == PNG_1X1

    # Default tier is fast48_pristine and every API COMBO label matches tt_minimax_h3.nodes byte-for-byte
    req_def = api.validate_generate_payload({"mode": "t2va", "positive_prompt": "hi"})
    assert req_def.tier == "fast48_pristine"
    import importlib.util
    _spec = importlib.util.spec_from_file_location(
        "tt_minimax_h3_comfy_nodes_vapi", Path(__file__).resolve().parent.parent / "comfyui" / "tt_minimax_h3" / "nodes.py"
    )
    assert _spec is not None and _spec.loader is not None
    h3_pack = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = h3_pack
    _spec.loader.exec_module(h3_pack)
    assert set(api.TIER_KEY_TO_LABEL.values()).issubset(set(h3_pack.TIER_LABELS))
    assert set(api.PROFILE_KEY_TO_LABEL.values()).issubset(set(h3_pack.PROFILE_LABELS))
    assert set(api.MODE_KEY_TO_LABEL.values()).issubset(set(h3_pack.MODE_LABELS))
    assert "fast48_pristine" in api.VALID_TIERS and "smart12_cinema" in api.VALID_TIERS and "final_16_full" in api.VALID_TIERS
    assert "pristine" in api.VALID_PROFILES

    # Invalid mode / profile / tier / empty prompt / bad image magic / too many refs
    with pytest.raises(api.BadRequestError, match="mode"):
        api.validate_generate_payload({"mode": "exec_shell", "positive_prompt": "hi"})
    with pytest.raises(api.BadRequestError, match="profile"):
        api.validate_generate_payload({"mode": "t2va", "profile": "evil", "positive_prompt": "hi"})
    with pytest.raises(api.BadRequestError, match="positive_prompt"):
        api.validate_generate_payload({"mode": "t2va", "positive_prompt": "   "})
    with pytest.raises(api.BadRequestError, match="image"):
        api.validate_generate_payload(
            {
                "mode": "fl2va",
                "positive_prompt": "hi",
                "first_frame_b64": base64.b64encode(b"NOT_AN_IMAGE_PAYLOAD").decode("ascii"),
            }
        )
    with pytest.raises(api.BadRequestError, match="ref_images_b64"):
        api.validate_generate_payload(
            {
                "mode": "ref2va",
                "positive_prompt": "hi",
                "ref_images_b64": [base64.b64encode(PNG_1X1).decode("ascii")] * MAX_REFS_EXCEEDED,
            }
        )


def test_build_comfy_graph_covers_t2va_fl2va_and_ref2va() -> None:
    req_fl = api.validate_generate_payload(
        {
            "mode": "fl2va",
            "width": DIM_W,
            "height": DIM_H,
            "length": FRAMES_141,
            "positive_prompt": "pos",
            "negative_prompt": "neg",
            "first_frame_b64": base64.b64encode(PNG_1X1).decode("ascii"),
            "last_frame_b64": base64.b64encode(PNG_1X1).decode("ascii"),
        }
    )
    g_fl = api.build_comfy_graph(
        req_fl,
        staged={"first_frame": "_h3api_f1.png", "last_frame": "_h3api_f2.png", "ref_images": [], "ref_videos": [], "ref_audios": []},
        output_prefix="video/_h3api_test1",
        allow_ckpt_switch=True,
    )
    assert g_fl["1"]["class_type"] == "TTMiniMaxH3StackLoader"
    assert g_fl["1"]["inputs"]["mode"] == api.MODE_KEY_TO_LABEL["fl2va"]
    assert g_fl["4"]["class_type"] == "MiniMaxH3ImageToVideo"
    assert "first_frame" in g_fl["4"]["inputs"] and "last_frame" in g_fl["4"]["inputs"]
    assert "first_frame" in g_fl["5"]["inputs"] and "last_frame" in g_fl["5"]["inputs"]
    assert g_fl["6"]["class_type"] == "TTMiniMaxH3CinemaSampler"
    assert g_fl["11"]["class_type"] == "SaveVideo"

    req_ref = api.validate_generate_payload(
        {
            "mode": "ref2va",
            "width": DIM_W,
            "height": DIM_H,
            "length": FRAMES_5,
            "positive_prompt": "<Picture 1> moves like <Video 1> with <Audio 1>",
            "negative_prompt": "gray clay render",
            "ref_images_b64": [base64.b64encode(PNG_1X1).decode("ascii")],
            "ref_videos_b64": [base64.b64encode(FAKE_MP4).decode("ascii")],
            "ref_audios_b64": [base64.b64encode(FAKE_WAV).decode("ascii")],
        }
    )
    g_ref = api.build_comfy_graph(
        req_ref,
        staged={"first_frame": None, "last_frame": None, "ref_images": ["_h3api_r1.png"], "ref_videos": ["_h3api_v1.mp4"], "ref_audios": ["_h3api_a1.wav"]},
        output_prefix="video/_h3api_test2",
        allow_ckpt_switch=True,
    )
    assert g_ref["1"]["inputs"]["mode"] == api.MODE_KEY_TO_LABEL["ref2va"]
    assert g_ref["4"]["class_type"] == "MiniMaxH3ReferenceToVideo"
    # ComfyUI Autogrow.TemplatePrefix generates 0-based keys: ref_image_0..8, ref_video_0..2, ref_audio_0..2
    assert g_ref["4"]["inputs"]["ref_images.ref_image_0"][0] in g_ref
    assert g_ref["4"]["inputs"]["ref_videos.ref_video_0"][0] in g_ref
    assert g_ref["4"]["inputs"]["ref_audios.ref_audio_0"][0] in g_ref
    assert g_ref["5"]["inputs"]["ref_images.ref_image_0"][0] in g_ref

    # Max-load 9 images + 3 videos + 3 audios must stay within 0..8 / 0..2 (never emit _9 or _3)
    g_max = api.build_comfy_graph(
        req_ref,
        staged={
            "first_frame": None,
            "last_frame": None,
            "ref_images": [f"_h3api_r{i}.png" for i in range(api.MAX_REF_IMAGES)],
            "ref_videos": [f"_h3api_v{i}.mp4" for i in range(api.MAX_REF_VIDEOS)],
            "ref_audios": [f"_h3api_a{i}.wav" for i in range(api.MAX_REF_AUDIOS)],
        },
        output_prefix="video/_h3api_max",
        allow_ckpt_switch=True,
    )
    in4 = g_max["4"]["inputs"]
    for i in range(api.MAX_REF_IMAGES):
        assert in4[f"ref_images.ref_image_{i}"][0] in g_max
    for i in range(api.MAX_REF_VIDEOS):
        assert in4[f"ref_videos.ref_video_{i}"][0] in g_max
    for i in range(api.MAX_REF_AUDIOS):
        assert in4[f"ref_audios.ref_audio_{i}"][0] in g_max
    assert f"ref_images.ref_image_{api.MAX_REF_IMAGES}" not in in4
    assert f"ref_videos.ref_video_{api.MAX_REF_VIDEOS}" not in in4
    assert f"ref_audios.ref_audio_{api.MAX_REF_AUDIOS}" not in in4


def test_http_gateway_end_to_end_and_cleanup(tmp_path) -> None:
    in_dir = tmp_path / "input"
    out_dir = tmp_path / "output"
    (out_dir / "video").mkdir(parents=True)
    in_dir.mkdir(parents=True)
    ready_file = tmp_path / "h6.ready"
    ready_file.write_text(
        json.dumps({"ckpt": "minimax_h3_fl2va_pruned_bf16.safetensors", "profile": "bfp8_sparse", "dram_free_mib_per_card": 19000.0}),
        encoding="utf-8",
    )

    seen_prompts: list[dict] = []
    history_map: dict[str, dict] = {}

    class _FakeComfy(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path == "/system_stats":
                self._send_json({"system": {"comfyui_version": "0.33.1"}})
            elif self.path == "/queue":
                self._send_json({"queue_running": [], "queue_pending": []})
            elif self.path.startswith("/history/"):
                pid = self.path.split("/history/", 1)[1]
                self._send_json({pid: history_map[pid]} if pid in history_map else {})
            elif self.path.startswith("/view?"):
                self.send_response(HTTP_OK)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(len(FAKE_MP4)))
                self.end_headers()
                self.wfile.write(FAKE_MP4)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            assert self.path == "/prompt"
            n = int(self.headers["Content-Length"])
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            seen_prompts.append(body["prompt"])
            # Confirm staged first_frame exists during render
            staged_files = list(in_dir.glob("_h3api_*"))
            assert len(staged_files) == 1
            prefix = body["prompt"]["11"]["inputs"]["filename_prefix"]
            fname = Path(prefix).name + "_00001_.mp4"
            (out_dir / "video" / fname).write_bytes(FAKE_MP4)
            pid = "pid-1234"
            history_map[pid] = {
                "status": {"status_str": "success", "completed": True},
                "outputs": {"11": {"images": [{"filename": fname, "subfolder": "video", "type": "output"}]}},
            }
            self._send_json({"prompt_id": pid})

        def _send_json(self, obj: dict):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(HTTP_OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    comfy_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeComfy)
    comfy_port = comfy_srv.server_address[1]
    t_comfy = threading.Thread(target=comfy_srv.serve_forever, daemon=True)
    t_comfy.start()

    cfg = api.GatewayConfig(
        host="127.0.0.1",
        port=0,
        comfy_url=f"http://127.0.0.1:{comfy_port}",
        comfy_input_dir=in_dir,
        comfy_output_dir=out_dir,
        ready_file=ready_file,
        poll_interval_s=0.05,
        job_timeout_s=30.0,
        allow_ckpt_switch=True,
    )
    gw = api.create_gateway_server(cfg)
    gw_port = gw.server_address[1]
    t_gw = threading.Thread(target=gw.serve_forever, daemon=True)
    t_gw.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{gw_port}/health", timeout=5) as r:
            health = json.loads(r.read().decode("utf-8"))
        assert health["ok"] is True
        assert health["active_profile"] == "bfp8_sparse"

        payload = {
            "mode": "fl2va",
            "width": DIM_W,
            "height": DIM_H,
            "length": FRAMES_5,
            "seed": SEED_DEFAULT,
            "positive_prompt": "Test prompt",
            "negative_prompt": "blurry",
            "first_frame_b64": base64.b64encode(PNG_1X1).decode("ascii"),
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{gw_port}/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            assert r.status == HTTP_OK
            assert r.headers.get("Content-Type") == "video/mp4"
            metrics = json.loads(r.headers["X-H3-Metrics"])
            video_bytes = r.read()
        assert video_bytes == FAKE_MP4
        assert metrics["mode"] == "fl2va"
        assert metrics["length"] == FRAMES_5
        # Both staged input and temp output video must be cleaned up!
        assert list(in_dir.glob("_h3api_*")) == []
        assert list((out_dir / "video").glob("_h3api_*")) == []

        # Invalid request gets HTTP 400 JSON error
        bad = urllib.request.Request(
            f"http://127.0.0.1:{gw_port}/generate",
            data=json.dumps({"mode": "bad", "positive_prompt": "x"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad, timeout=5)
        assert exc_info.value.code == HTTP_BAD_REQ
    finally:
        gw.shutdown()
        gw.server_close()
        comfy_srv.shutdown()
        comfy_srv.server_close()


def test_execute_generate_reports_comfy_error_and_cancels_on_timeout(tmp_path) -> None:
    """Red-first gate (P1 #3 + P2 #13):
    1) ComfyUI status_str != 'success' must raise RuntimeError with status messages (not NameError).
    2) Timeout must POST /queue delete + /interrupt before unlinking staged inputs."""
    in_dir = tmp_path / "input"
    out_dir = tmp_path / "output"
    in_dir.mkdir(parents=True)
    (out_dir / "video").mkdir(parents=True)
    ready_file = tmp_path / "h6.ready"
    ready_file.write_text(json.dumps({"ckpt": "fl2va", "profile": "bfp8_sparse"}), encoding="utf-8")

    mode_flag = ["error"]
    cancel_calls: list[tuple[str, dict | None]] = []

    class _MockComfy(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path.startswith("/history/"):
                pid = self.path.split("/history/", 1)[1]
                if mode_flag[0] == "error":
                    self._send_json(
                        {pid: {"status": {"status_str": "error", "messages": [["execution_error", {"exception_message": "Simulated OOM"}]]}}}
                    )
                else:
                    self._send_json({})
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else None
            if self.path == "/prompt":
                self._send_json({"prompt_id": "pid-err-1"})
            elif self.path in ("/queue", "/interrupt"):
                cancel_calls.append((self.path, body))
                self._send_json({"ok": True})
            else:
                self.send_response(404)
                self.end_headers()

        def _send_json(self, obj: dict):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(HTTP_OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockComfy)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        req = api.validate_generate_payload(
            {
                "mode": "fl2va",
                "width": DIM_W,
                "height": DIM_H,
                "length": FRAMES_5,
                "positive_prompt": "Test error path",
                "first_frame_b64": base64.b64encode(PNG_1X1).decode("ascii"),
            }
        )
        cfg = api.GatewayConfig(
            host="127.0.0.1",
            port=0,
            comfy_url=f"http://127.0.0.1:{port}",
            comfy_input_dir=in_dir,
            comfy_output_dir=out_dir,
            ready_file=ready_file,
            poll_interval_s=0.02,
            job_timeout_s=0.15,
            allow_ckpt_switch=False,
        )
        # 1. Must raise RuntimeError containing 'Simulated OOM', NEVER NameError!
        with pytest.raises(RuntimeError, match="Simulated OOM"):
            api.execute_generate(cfg, req)

        # 2. Timeout must issue /queue delete + /interrupt and still clean up staged files
        mode_flag[0] = "hang"
        cancel_calls.clear()
        with pytest.raises(TimeoutError, match="timed out"):
            api.execute_generate(cfg, req)
        paths_called = [p for p, _ in cancel_calls]
        assert "/queue" in paths_called and "/interrupt" in paths_called, f"Timeout did not cancel ComfyUI job: {cancel_calls}"
        assert list(in_dir.glob("_h3api_*")) == []
    finally:
        srv.shutdown()
        srv.server_close()


def test_poll_interval_fast_and_graph_uses_parallel_decode_av() -> None:
    """Wave 1A red-first: gateway polls at <= 0.15s and uses concurrent TTMiniMaxH3DecodeAV."""
    assert api.POLL_INTERVAL_S <= 0.15, f"POLL_INTERVAL_S={api.POLL_INTERVAL_S} wastes ~0.5s/job"
    req = api.validate_generate_payload(
        {
            "mode": "fl2va",
            "width": DIM_W,
            "height": DIM_H,
            "length": FRAMES_141,
            "positive_prompt": "pos",
            "negative_prompt": "neg",
            "first_frame_b64": base64.b64encode(PNG_1X1).decode("ascii"),
        }
    )
    g = api.build_comfy_graph(
        req,
        staged={"first_frame": "_h3api_f1.png", "last_frame": None, "ref_images": [], "ref_videos": [], "ref_audios": []},
        output_prefix="video/_h3api_wave1a",
        allow_ckpt_switch=True,
    )
    assert g["8"]["class_type"] == "TTMiniMaxH3DecodeAV"
    assert g["8"]["inputs"]["samples"] == ["7", 0]
    assert g["8"]["inputs"]["video_vae"] == ["1", 2]
    assert g["8"]["inputs"]["audio_vae"] == ["1", 3]
    assert g["11"]["inputs"]["video"] == ["8", 0]
    assert "9" not in g and "10" not in g


def test_saudit_safe_read_under_rejects_fifo_symlink_subdir_and_oversize(tmp_path) -> None:
    """/saudit VULN-2 red-first repro: _safe_read_under must reject FIFOs, symlink subdirs, and oversize files."""
    import os

    root = tmp_path / "out"
    root.mkdir()
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    secret = real_dir / (api.TEMP_PREFIX + "secret.mp4")
    secret.write_bytes(b"ftypsecret")

    # 1. Symlink subfolder pointing INSIDE root must still be rejected (no symlink path traversal/TOCTOU)
    in_sub = root / "real_sub"
    in_sub.mkdir()
    in_file = in_sub / (api.TEMP_PREFIX + "ok.mp4")
    in_file.write_bytes(b"ftypok")
    sym_sub = root / "sym_sub"
    sym_sub.symlink_to(in_sub)
    assert api._safe_read_under(root, "sym_sub", in_file.name) is None, "Accepted symlink subfolder!"

    # 2. FIFO (named pipe) with TEMP_PREFIX must be rejected cleanly without blocking!
    fifo_name = api.TEMP_PREFIX + "pipe.mp4"
    os.mkfifo(root / fifo_name)
    assert api._safe_read_under(root, "", fifo_name) is None, "Did not reject FIFO special file!"

    # 3. Oversize guard constant exists and rejects oversized files
    assert hasattr(api, "MAX_RESPONSE_MP4_BYTES")
    orig_cap = api.MAX_RESPONSE_MP4_BYTES
    try:
        api.MAX_RESPONSE_MP4_BYTES = 4
        assert api._safe_read_under(root, "real_sub", in_file.name) is None
    finally:
        api.MAX_RESPONSE_MP4_BYTES = orig_cap
    assert api._safe_read_under(root, "real_sub", in_file.name) == b"ftypok"
