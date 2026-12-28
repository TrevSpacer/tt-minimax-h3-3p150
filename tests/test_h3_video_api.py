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

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tt_minimax_h3"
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
    import tt_minimax_h3.nodes as h3_pack
    assert set(api.TIER_KEY_TO_LABEL.values()).issubset(set(h3_pack.TIER_LABELS))
    assert set(api.PROFILE_KEY_TO_LABEL.values()).issubset(set(h3_pack.PROFILE_LABELS))
    assert set(api.MODE_KEY_TO_LABEL.values()).issubset(set(h3_pack.MODE_LABELS))
    assert "fast48_pristine" in api.VALID_TIERS and "smart12_cinema" in api.VALID_TIERS and "final_16_full" in api.VALID_TIERS
    assert "pristine" in api.VALID_PROFILES
    assert "pristine_hifi4" in api.VALID_PROFILES
    assert "pristine_bf16_hifi4" in api.VALID_PROFILES
    assert "pristine_hifi4" in api.PROFILE_KEY_TO_LABEL
    assert "pristine_bf16_hifi4" in api.PROFILE_KEY_TO_LABEL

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
            if self.path == "/api/system_stats":
                self._send_json({"system": {"comfyui_version": "0.50.0"}})
            elif self.path == "/api/queue":
                self._send_json({"queue_running": [], "queue_pending": []})
            elif self.path.startswith("/api/history/"):
                pid = self.path.split("/api/history/", 1)[1]
                self._send_json({pid: history_map[pid]} if pid in history_map else {})
            elif self.path.startswith("/api/view?"):
                self.send_response(HTTP_OK)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(len(FAKE_MP4)))
                self.end_headers()
                self.wfile.write(FAKE_MP4)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            assert self.path == "/api/prompt"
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
            if self.path.startswith("/api/history/"):
                pid = self.path.split("/api/history/", 1)[1]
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
            if self.path == "/api/prompt":
                self._send_json({"prompt_id": "pid-err-1"})
            elif self.path in ("/api/queue", "/api/interrupt"):
                cancel_calls.append((self.path, body))
                self.send_response(HTTP_OK)
                self.send_header("Content-Length", "0")
                self.end_headers()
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
        assert "/api/queue" in paths_called and "/api/interrupt" in paths_called, f"Timeout did not cancel ComfyUI job: {cancel_calls}"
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


def test_video_api_live_quality_gate_auto_retry_and_honest_failure(tmp_path) -> None:
    """Track 4 red-first: /generate defaults quality_gate on for >=39f, retries up to 3 seeds on FAIL, and never lies on exhaustion."""
    # 1. Payload validation: auto-enables quality_gate for >=39f, auto-skips for 5f, validates max_retries [0..3]
    req_5 = api.validate_generate_payload({"mode": "t2va", "length": FRAMES_5, "positive_prompt": "hi"})
    assert req_5.quality_gate is False
    req_141 = api.validate_generate_payload({"mode": "t2va", "length": FRAMES_141, "positive_prompt": "hi"})
    assert req_141.quality_gate is True
    assert req_141.max_retries == api.DEFAULT_QUALITY_GATE_RETRIES
    req_off = api.validate_generate_payload({"mode": "t2va", "length": FRAMES_141, "positive_prompt": "hi", "quality_gate": False})
    assert req_off.quality_gate is False
    with pytest.raises(api.BadRequestError, match="max_retries"):
        api.validate_generate_payload({"mode": "t2va", "positive_prompt": "hi", "max_retries": 9})

    # 2. Mock ComfyUI + injectable gate_eval_fn: fail attempts 1 & 2, pass attempt 3 with deterministic new seed!
    in_dir = tmp_path / "input"
    out_dir = tmp_path / "output"
    (out_dir / "video").mkdir(parents=True)
    in_dir.mkdir(parents=True)
    ready_file = tmp_path / "h6.ready"
    ready_file.write_text(json.dumps({"ckpt": "fl2va.safetensors", "profile": "bfp8_sparse"}), encoding="utf-8")

    seen_seeds: list[int] = []
    history_map: dict[str, dict] = {}

    class _MockComfy(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path.startswith("/api/history/"):
                pid = self.path.split("/api/history/", 1)[1]
                raw = json.dumps({pid: history_map[pid]} if pid in history_map else {}).encode()
                self.send_response(HTTP_OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            n = int(self.headers["Content-Length"])
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            pr = body["prompt"]
            seed_used = int(pr["6"]["inputs"]["seed"])
            seen_seeds.append(seed_used)
            prefix = pr["11"]["inputs"]["filename_prefix"]
            fname = Path(prefix).name + "_00001_.mp4"
            payload_mp4 = f"MP4_SEED_{seed_used}".encode("ascii")
            (out_dir / "video" / fname).write_bytes(payload_mp4)
            pid = f"pid-{len(seen_seeds)}"
            history_map[pid] = {
                "status": {"status_str": "success", "completed": True},
                "outputs": {"11": {"images": [{"filename": fname, "subfolder": "video", "type": "output"}]}},
            }
            raw = json.dumps({"prompt_id": pid}).encode()
            self.send_response(HTTP_OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockComfy)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        eval_calls = [0]

        def _pass_on_3rd(mp4_bytes: bytes) -> dict:
            eval_calls[0] += 1
            ok = eval_calls[0] >= 3
            return {
                "passed": ok,
                "max_p16": 1.35 if ok else 3.80,
                "max_p8": 1.40 if ok else 2.90,
                "min_detail_3f": 0.90,
                "max_luma_flicker": 2.0,
                "failures": [] if ok else ["p16=3.80>2.20"],
            }

        cfg = api.GatewayConfig(
            host="127.0.0.1",
            port=0,
            comfy_url=f"http://127.0.0.1:{port}",
            comfy_input_dir=in_dir,
            comfy_output_dir=out_dir,
            ready_file=ready_file,
            poll_interval_s=0.02,
            job_timeout_s=15.0,
            allow_ckpt_switch=False,
            gate_eval_fn=_pass_on_3rd,
        )
        req_ok = api.validate_generate_payload({
            "mode": "fl2va",
            "length": FRAMES_141,
            "seed": SEED_DEFAULT,
            "positive_prompt": "Test retry",
            "first_frame_b64": base64.b64encode(PNG_1X1).decode("ascii"),
            "quality_gate": True,
            "max_retries": 3,
        })
        mp4, metrics = api.execute_generate(cfg, req_ok)
        assert len(seen_seeds) == 3 and len(set(seen_seeds)) == 3 and seen_seeds[0] == SEED_DEFAULT
        assert mp4 == f"MP4_SEED_{seen_seeds[2]}".encode("ascii")
        assert metrics["ok"] is True
        assert metrics["seed"] == seen_seeds[2]
        assert metrics["quality_gate"]["passed"] is True
        assert metrics["quality_gate"]["attempts"] == 3
        assert list(in_dir.glob("_h3api_*")) == []
        assert list((out_dir / "video").glob("_h3api_*")) == []

        # 3. Exhausting all retries must NEVER report passed=True (and fail_metrics must match best_mp4!)
        p16_seq = iter([2.35, 4.10, 3.80])
        cfg_fail = api.GatewayConfig(
            host="127.0.0.1",
            port=0,
            comfy_url=f"http://127.0.0.1:{port}",
            comfy_input_dir=in_dir,
            comfy_output_dir=out_dir,
            ready_file=ready_file,
            poll_interval_s=0.02,
            job_timeout_s=15.0,
            allow_ckpt_switch=False,
            gate_eval_fn=lambda _b: (
                (lambda v: {"passed": False, "max_p16": v, "max_p8": round(v - 0.5, 2), "failures": [f"p16={v:.2f}>2.20"]})(
                    next(p16_seq, 4.2)
                )
            ),
        )
        seen_seeds.clear()
        req_fail = api.validate_generate_payload({
            "mode": "t2va",
            "length": FRAMES_141,
            "seed": SEED_DEFAULT,
            "positive_prompt": "Always bad",
            "quality_gate": True,
            "max_retries": 2,
        })
        _mp4_f, met_f = api.execute_generate(cfg_fail, req_fail)
        assert len(seen_seeds) == 3  # initial + 2 retries
        assert met_f["ok"] is False
        assert met_f["quality_gate"]["passed"] is False
        assert met_f["quality_gate"]["chosen_seed"] is None
        assert met_f["seed"] == SEED_DEFAULT
        assert met_f["quality_gate"]["max_p16"] == 2.35, "fail_metrics must match returned best_mp4, not last attempt"
        assert met_f["quality_gate"]["failures"] == ["p16=2.35>2.20"]

        req_strict = api.validate_generate_payload({
            "mode": "t2va",
            "length": FRAMES_141,
            "seed": SEED_DEFAULT,
            "positive_prompt": "Strict bad",
            "quality_gate": True,
            "max_retries": 1,
            "reject_on_gate_fail": True,
        })
        with pytest.raises(api.QualityGateFailedError):
            api.execute_generate(cfg_fail, req_strict)
    finally:
        srv.shutdown()
        srv.server_close()


def test_saudit_floor7_bool_flag_parsing_rejects_string_false_and_bool_int() -> None:
    """Floor 7 /saudit VULN-1 red-first: string 'false'/'0' must NOT coerce to True via bool(); bool max_retries rejected."""
    req_str_false = api.validate_generate_payload({
        "mode": "t2va",
        "length": FRAMES_141,
        "positive_prompt": "hi",
        "quality_gate": "false",
        "reject_on_gate_fail": "0",
    })
    assert req_str_false.quality_gate is False
    assert req_str_false.reject_on_gate_fail is False
    with pytest.raises(api.BadRequestError, match="max_retries"):
        api.validate_generate_payload({"mode": "t2va", "positive_prompt": "hi", "max_retries": True})


def test_default_gate_eval_mp4_falls_back_to_venv_subprocess_when_numpy_absent(monkeypatch, tmp_path) -> None:
    """Floor 7 live bugfix red-first: stdlib /usr/bin/python3 h3-video-api must run h3_frame_gate.py via venv subprocess."""
    import builtins
    import subprocess
    import types

    real_import = builtins.__import__

    def _no_gate(name, *args, **kwargs):
        if name == "h3_frame_gate":
            raise ModuleNotFoundError("No module named 'numpy'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_gate)
    fake_py = tmp_path / "venv_python"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("H3_GATE_PYTHON", str(fake_py))

    calls: list[list[str]] = []

    def _fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        # Exit code 1 from h3_frame_gate.py --json means gate FAIL with valid JSON summary on stdout
        return types.SimpleNamespace(
            returncode=1,
            stdout=json.dumps([{"passed": False, "max_p16": 2.95, "max_p8": 1.40, "failures": ["p16=2.95>2.20"]}]),
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", _fake_run)
    rep = api._default_gate_eval_mp4(b"FAKE_MP4")
    assert rep["passed"] is False and rep["max_p16"] == 2.95
    assert calls and calls[0][0] == str(fake_py) and "--json" in calls[0]


def test_format_h3_positive_prompt_wraps_plain_fl2va_and_preserves_structured() -> None:
    """Floor 7 live bugfix red-first: plain fl2va prompts must get H3 <Picture 1> + integrated_multimodal_description schema."""
    req_plain = api.validate_generate_payload({
        "mode": "fl2va",
        "positive_prompt": "A warrior swings a glowing blade in the rain.",
        "first_frame_b64": base64.b64encode(PNG_1X1).decode("ascii"),
    })
    g = api.build_comfy_graph(
        req_plain,
        staged={"first_frame": "_h3api_f1.png", "last_frame": None, "ref_images": [], "ref_videos": [], "ref_audios": []},
        output_prefix="video/_h3api_fmt",
        allow_ckpt_switch=False,
    )
    pos_out = g["4"]["inputs"]["prompt"]
    assert "<Picture 1> (from [Shot 1]) is fully referenced." in pos_out
    assert "integrated_multimodal_description:\n[Shot 1] A warrior swings a glowing blade in the rain." in pos_out
    assert "overall_soundscape:" in pos_out and "non_diegetic_music:\nN/A" in pos_out

    # Already-structured prompts pass through verbatim without double-wrapping
    structured = "integrated_multimodal_description:\n[Shot 1] Custom structured prompt."
    req_struct = api.validate_generate_payload({
        "mode": "fl2va",
        "positive_prompt": structured,
        "first_frame_b64": base64.b64encode(PNG_1X1).decode("ascii"),
    })
    g2 = api.build_comfy_graph(
        req_struct,
        staged={"first_frame": "_h3api_f1.png", "last_frame": None, "ref_images": [], "ref_videos": [], "ref_audios": []},
        output_prefix="video/_h3api_fmt2",
        allow_ckpt_switch=False,
    )
    assert g2["4"]["inputs"]["prompt"] == structured


def test_format_h3_positive_prompt_respects_dialogue_and_music_cues() -> None:
    """Track 1 red-first: plain prompts asking for speech or music must not get contradicted by 'No voices' / 'N/A'."""
    p_dlg = api.format_h3_positive_prompt(
        'An old sailor turns to the camera and says "The storm is coming tonight."',
        mode="fl2va",
        has_first_frame=True,
        has_last_frame=False,
    )
    assert "No voices, no speech" not in p_dlg
    assert "overall_soundscape:" in p_dlg

    p_mus = api.format_h3_positive_prompt(
        "Mist rolls over a gothic cathedral as a dramatic orchestral cello and violin score swells.",
        mode="t2va",
        has_first_frame=False,
        has_last_frame=False,
    )
    assert "non_diegetic_music:\nN/A" not in p_mus
    assert "non_diegetic_music:" in p_mus


def test_video_api_cfg_audio_override_and_audio_gate_combined(monkeypatch, tmp_path) -> None:
    """Track 1 red-first: cfg_audio_override forwarded to CinemaSampler; _default_gate_eval_mp4 runs audio gate too."""
    req = api.validate_generate_payload({
        "mode": "fl2va",
        "positive_prompt": "A sailor speaks clearly.",
        "cfg_audio_override": 2.5,
        "first_frame_b64": base64.b64encode(PNG_1X1).decode("ascii"),
    })
    assert req.cfg_audio_override == 2.5
    g = api.build_comfy_graph(
        req,
        staged={"first_frame": "_h3api_f1.png", "last_frame": None, "ref_images": [], "ref_videos": [], "ref_audios": []},
        output_prefix="video/_h3api_cfga",
        allow_ckpt_switch=False,
    )
    assert g["6"]["inputs"]["cfg_audio_override"] == 2.5

    # Mock both h3_frame_gate (PASS) and h3_audio_gate (FAIL) -> combined report must FAIL!
    import types
    fake_fg = types.ModuleType("h3_frame_gate")
    fake_fg.evaluate_media_file = lambda _p: (
        types.SimpleNamespace(to_summary_dict=lambda: {"passed": True, "max_p16": 1.2, "max_p8": 1.3, "failures": []}),
        None,
    )
    fake_ag = types.ModuleType("h3_audio_gate")
    fake_ag.evaluate_media_file = lambda _p: (
        types.SimpleNamespace(
            to_summary_dict=lambda: {"passed": False, "rms_db": -90.0, "failures": ["dead_audio_silence"]}
        ),
        None,
    )
    monkeypatch.setitem(sys.modules, "h3_frame_gate", fake_fg)
    monkeypatch.setitem(sys.modules, "h3_audio_gate", fake_ag)
    rep = api._default_gate_eval_mp4(b"FAKE_MP4")
    assert rep["passed"] is False
    assert rep["audio_gate"]["passed"] is False
    assert any("dead_audio_silence" in f for f in rep["failures"])


def test_saudit_audio_audit_rejects_nan_inf_and_bool_numeric_overrides() -> None:
    """/saudit VULN-1 red-first: NaN/Inf/bool overrides must raise BadRequestError instead of silently clamping."""
    for field, bad_val in (
        ("cfg_audio_override", float("nan")),
        ("cfg_audio_override", float("inf")),
        ("cfg_video_override", float("nan")),
        ("eta_override", float("inf")),
        ("cfg_audio_override", True),
        ("seed", False),
    ):
        with pytest.raises(api.BadRequestError, match="Invalid numeric"):
            api.validate_generate_payload({
                "mode": "t2va",
                "positive_prompt": "hi",
                field: bad_val,
            })


def test_floor9_video_api_audio_mode_lufs_and_health_hot_swap(tmp_path) -> None:
    """Track 2+4 red-first: audio_mode, cfg_audio_override=-1.0, normalize_lufs, and hot_swap_ckpt health."""
    req = api.validate_generate_payload({
        "mode": "fl2va",
        "positive_prompt": "A calm river at sunrise.",
        "cfg_audio_override": -1.0,
        "audio_mode": "cfg",
        "normalize_lufs": -16.0,
    })
    assert req.cfg_audio_override == -1.0
    assert req.audio_mode == "cfg"
    assert req.normalize_lufs == -16.0

    g = api.build_comfy_graph(req, {}, "video/_h3api_t", True)
    assert g["6"]["inputs"]["cfg_audio_override"] == -1.0
    assert g["6"]["inputs"]["audio_mode"] == "cfg"
    assert g["8"]["inputs"]["normalize_lufs"] == -16.0

    # Validation rejects invalid audio_mode and out-of-range / NaN normalize_lufs
    with pytest.raises(api.BadRequestError, match="audio_mode"):
        api.validate_generate_payload({"mode": "t2va", "positive_prompt": "hi", "audio_mode": "invalid"})
    for bad_lufs in (1.0, -45.0, float("nan"), True):
        with pytest.raises(api.BadRequestError):
            api.validate_generate_payload({"mode": "t2va", "positive_prompt": "hi", "normalize_lufs": bad_lufs})

    ready_p = tmp_path / "h6.ready"
    ready_p.write_text(
        json.dumps({"ckpt": "/m/minimax_h3_fl2va_pruned_bf16.safetensors", "profile": "bfp8_sparse", "hot_swap_ckpt": True}),
        encoding="utf-8",
    )
    cfg = api.GatewayConfig(
        host="127.0.0.1",
        port=8197,
        comfy_url="http://127.0.0.1:1",
        comfy_input_dir=tmp_path,
        comfy_output_dir=tmp_path,
        ready_file=ready_p,
    )
    h = api.get_health_info(cfg)
    assert h["hot_swap_ckpt"] is True


def test_floor10_async_jobs_progress_result_and_safe_cancel(tmp_path) -> None:
    """Refinement #1 red-first: async /jobs submit, live progress poll, /result delivery, targeted /cancel, CWE-22 id guard."""
    import http.server
    import threading
    import time
    import urllib.error
    import urllib.request

    # 1. Pure RFC 6455 text frame parser unit test (single unmasked server frame)
    payload_bytes = json.dumps({"type": "progress", "data": {"value": 5, "max": 17, "prompt_id": "p1"}}).encode("utf-8")
    frame = bytes([0x81, len(payload_bytes)]) + payload_bytes
    op, msg = api._decode_ws_frame_from_bytes(frame)
    assert op == 0x1 and json.loads(msg.decode("utf-8"))["data"]["value"] == 5

    # 2. Fake ComfyUI server tracking prompts, queue, and interrupt calls
    fake_state = {
        "prompt_counter": 0,
        "running_pid": None,
        "interrupted": [],
        "deleted": [],
        "hold_event": threading.Event(),
    }
    mp4_dummy = b"\x00\x00\x00\x18ftypmp42FAKE_FLOOR10_MP4_DATA"

    class _FakeComfy(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def _json(self, code: int, obj: dict):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/api/system_stats":
                self._json(200, {"ok": True})
            elif self.path == "/api/queue":
                run_q = [[0, fake_state["running_pid"]]] if fake_state["running_pid"] else []
                self._json(200, {"queue_running": run_q, "queue_pending": []})
            elif self.path.startswith("/api/history/"):
                pid = self.path.split("/api/history/", 1)[1]
                if fake_state["hold_event"].is_set():
                    out_dir = tmp_path / "out" / "video"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    fn = f"_h3api_test_{pid}.mp4"
                    (out_dir / fn).write_bytes(mp4_dummy)
                    self._json(
                        200,
                        {
                            pid: {
                                "status": {"status_str": "success"},
                                "outputs": {"11": {"images": [{"filename": fn, "subfolder": "video", "type": "output"}]}},
                            }
                        },
                    )
                else:
                    self._json(200, {})
            else:
                self._json(404, {})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
            if self.path == "/api/prompt":
                fake_state["prompt_counter"] += 1
                pid = f"pid-{fake_state['prompt_counter']}"
                fake_state["running_pid"] = pid
                self._json(200, {"prompt_id": pid})
            elif self.path == "/api/interrupt":
                fake_state["interrupted"].append(fake_state["running_pid"])
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif self.path == "/api/queue":
                fake_state["deleted"].extend(body.get("delete") or [])
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self._json(404, {})

    comfy_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeComfy)
    comfy_port = comfy_srv.server_address[1]
    threading.Thread(target=comfy_srv.serve_forever, daemon=True).start()

    ready_p = tmp_path / "h6.ready"
    ready_p.write_text(json.dumps({"ckpt": "/m/minimax_h3_fl2va_pruned_bf16.safetensors", "profile": "bfp8_sparse"}), encoding="utf-8")
    cfg = api.GatewayConfig(
        host="127.0.0.1",
        port=0,
        comfy_url=f"http://127.0.0.1:{comfy_port}",
        comfy_input_dir=tmp_path / "in",
        comfy_output_dir=tmp_path / "out",
        ready_file=ready_p,
        poll_interval_s=0.02,
    )
    gw = api.create_gateway_server(cfg)
    gw_port = gw.server_address[1]
    threading.Thread(target=gw.serve_forever, daemon=True).start()

    try:
        base = f"http://127.0.0.1:{gw_port}"

        # Invalid job_id rejected (CWE-22 / format check)
        with pytest.raises(urllib.error.HTTPError) as exc_bad:
            urllib.request.urlopen(f"{base}/jobs/..%2Fetc", timeout=5)
        assert exc_bad.value.code in (400, 404)

        # Submit async job (success path)
        fake_state["hold_event"].set()
        req = urllib.request.Request(
            f"{base}/jobs",
            data=json.dumps({"mode": "t2va", "positive_prompt": "Sunrise waves.", "length": 5, "quality_gate": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            assert r.status == 202
            j1 = json.loads(r.read().decode("utf-8"))
        jid1 = j1["job_id"]
        st1 = {}
        for _ in range(100):
            with urllib.request.urlopen(f"{base}/jobs/{jid1}", timeout=5) as r:
                st1 = json.loads(r.read().decode("utf-8"))
            if st1["status"] == "done":
                break
            time.sleep(0.02)
        assert st1["status"] == "done" and "step" in st1 and "max_steps" in st1 and "stage" in st1
        with urllib.request.urlopen(f"{base}/jobs/{jid1}/result", timeout=5) as r:
            assert r.status == 200
            assert r.read() == mp4_dummy
            m1 = json.loads(r.headers["X-H3-Metrics"])
            assert m1["ok"] is True

        # Submit second async job (held) -> cancel it mid-flight -> verify targeted /interrupt
        fake_state["hold_event"].clear()
        req2 = urllib.request.Request(
            f"{base}/jobs",
            data=json.dumps({"mode": "t2va", "positive_prompt": "Cancel me.", "length": 5, "quality_gate": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req2, timeout=5) as r:
            jid2 = json.loads(r.read().decode("utf-8"))["job_id"]
        time.sleep(0.1)
        creq = urllib.request.Request(f"{base}/jobs/{jid2}/cancel", data=b"{}", headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(creq, timeout=5) as r:
            cres = json.loads(r.read().decode("utf-8"))
        assert cres["ok"] is True and cres["status"] in ("cancelling", "cancelled")
        for _ in range(100):
            with urllib.request.urlopen(f"{base}/jobs/{jid2}", timeout=5) as r:
                st2 = json.loads(r.read().decode("utf-8"))
            if st2["status"] == "cancelled":
                break
            time.sleep(0.02)
        assert st2["status"] == "cancelled"
        assert "pid-2" in fake_state["interrupted"] or "pid-2" in fake_state["deleted"]
    finally:
        gw.shutdown()
        gw.server_close()
        comfy_srv.shutdown()
        comfy_srv.server_close()


def test_saudit_floor10_ws_monitor_preserves_coalesced_first_frame_after_101() -> None:
    """/saudit VULN-1 red-first: WS frame coalesced in the same TCP packet as HTTP 101 upgrade must NOT be dropped."""
    import base64
    import hashlib
    import socket
    import threading
    import time

    srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv_sock.bind(("127.0.0.1", 0))
    srv_sock.listen(1)
    port = srv_sock.getsockname()[1]

    ev_msg = json.dumps({"type": "progress", "data": {"value": 7, "max": 17, "prompt_id": "p-coal"}}).encode("utf-8")
    ws_frame = bytes([0x81, len(ev_msg)]) + ev_msg

    def _fake_ws_server() -> None:
        conn, _ = srv_sock.accept()
        try:
            req = conn.recv(4096).decode("ascii", errors="ignore")
            ws_key = ""
            for line in req.split("\r\n"):
                if line.lower().startswith("sec-websocket-key:"):
                    ws_key = line.split(":", 1)[1].strip()
            acc = base64.b64encode(hashlib.sha1((ws_key + api.WS_MAGIC_GUID).encode("ascii")).digest()).decode("ascii")
            hdr = (
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {acc}\r\n\r\n"
            ).encode("ascii")
            # Send 101 header AND first WS progress frame in ONE single TCP write!
            conn.sendall(hdr + ws_frame)
            time.sleep(0.3)
        finally:
            conn.close()
            srv_sock.close()

    t = threading.Thread(target=_fake_ws_server, daemon=True)
    t.start()

    seen: list[tuple] = []
    mon = api._ComfyWsProgressMonitor(f"http://127.0.0.1:{port}", "cid-test", lambda v, m, s, i: seen.append((v, m, s, i)))
    mon.set_prompt_id("p-coal")
    mon.start()
    try:
        for _ in range(40):
            if seen:
                break
            time.sleep(0.02)
    finally:
        mon.stop()
        t.join(timeout=2.0)

    assert seen == [(7, 17, None, False)], f"VULN-1: coalesced WS frame after 101 was lost: {seen}"


def test_floor11_video_api_metrics_endpoint(tmp_path: Path) -> None:
    """Floor 11 Track 4 red-first: GET /metrics on :8197 returns active_ckpt, warmed_shapes, DRAM, passive temp/EDAC, queue & job counts."""
    import http.server
    import threading
    import urllib.request

    class _FakeComfy(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def do_GET(self):
            body = b'{"queue_running": [], "queue_pending": []}' if self.path == "/api/queue" else b'{"ok": true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    comfy_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeComfy)
    comfy_port = comfy_srv.server_address[1]
    threading.Thread(target=comfy_srv.serve_forever, daemon=True).start()

    ready_p = tmp_path / "h6.ready"
    ready_p.write_text(
        json.dumps(
            {
                "ckpt": "/m/minimax_h3_fl2va_pruned_bf16.safetensors",
                "profile": "bfp8_sparse",
                "dram_free_mib_per_card": 10333.5,
                "warmed_shapes": ["img_2048_4mp", "vid_fl2va_141f"],
            }
        ),
        encoding="utf-8",
    )
    cfg = api.GatewayConfig(
        host="127.0.0.1",
        port=0,
        comfy_url=f"http://127.0.0.1:{comfy_port}",
        comfy_input_dir=tmp_path / "in",
        comfy_output_dir=tmp_path / "out",
        ready_file=ready_p,
    )
    gw = api.create_gateway_server(cfg)
    gw_port = gw.server_address[1]
    threading.Thread(target=gw.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{gw_port}/metrics", timeout=5) as r:
            assert r.status == 200
            m = json.loads(r.read().decode("utf-8"))
        assert m["ok"] is True
        assert m["active_ckpt"] == "minimax_h3_fl2va_pruned_bf16.safetensors"
        assert m["warmed_shapes"] == ["img_2048_4mp", "vid_fl2va_141f"]
        assert m["dram_free_mib_per_card"] == 10333.5
        assert "max_temp_c" in m and "edac_ue" in m
        assert m["queue_running"] == 0 and m["queue_pending"] == 0
        assert "active_job_stage" in m and "errors_total" in m
    finally:
        gw.shutdown()
        gw.server_close()
        comfy_srv.shutdown()
        comfy_srv.server_close()


def test_floor12_async_job_cancel_terminal_state_preserves_result_and_no_comfy_cancel(
    tmp_path: Path, monkeypatch
) -> None:
    """Floor 12 Item 11 red-first: cancel() on done/failed/cancelled job must NOT wipe mp4_bytes or cancel ComfyUI."""
    import time

    cancel_calls: list[str] = []
    monkeypatch.setattr(api, "_cancel_comfy_prompt", lambda url, pid: cancel_calls.append(pid))

    def _fake_exec(_cfg, _req, *, job_id=None, cancel_event=None, on_prompt_id=None, on_progress=None):
        if on_prompt_id:
            on_prompt_id("pid-done-1")
        if on_progress:
            on_progress(1, 1, "Complete", 1)
        return b"FAKE_MP4_PAYLOAD_1234", {"ok": True, "job_id": job_id}

    monkeypatch.setattr(api, "execute_generate", _fake_exec)
    cfg = api.GatewayConfig(
        host="127.0.0.1",
        port=0,
        comfy_url="http://127.0.0.1:8188",
        comfy_input_dir=tmp_path / "in",
        comfy_output_dir=tmp_path / "out",
        ready_file=tmp_path / "h6.ready",
    )
    store = api._AsyncJobStore(cfg)
    req = api.validate_generate_payload(
        {"mode": "t2va", "positive_prompt": "Calm sunrise over ocean", "length": 5}
    )
    jid, _ = store.submit(req)
    for _ in range(100):
        st = store.status(jid)
        if st and st["status"] == "done":
            break
        time.sleep(0.01)
    assert store.status(jid)["status"] == "done"

    # Calling cancel() on an already-done job MUST leave mp4_bytes intact and NOT call _cancel_comfy_prompt
    cst = store.cancel(jid)
    assert cst is not None and cst["status"] == "done"
    assert cancel_calls == [], f"Unexpected ComfyUI cancel on terminal job: {cancel_calls}"
    code, mp4_b, _meta = store.pop_result(jid)
    assert code == 200 and mp4_b == b"FAKE_MP4_PAYLOAD_1234"


def test_floor12_sweep_orphan_h3api_temps_nofollow_and_age(tmp_path: Path) -> None:
    """Floor 12 Item 12 red-first: startup sweep removes only old regular _h3api_* files, preserving fresh/normal/symlink files."""
    import os
    import time

    in_dir = tmp_path / "comfy_in"
    in_dir.mkdir()
    old_api = in_dir / "_h3api_deadbeef_0.png"
    old_api.write_bytes(b"old")
    fresh_api = in_dir / "_h3api_fresh123_0.png"
    fresh_api.write_bytes(b"fresh")
    normal_anchor = in_dir / "bakeoff_bible_face_closeup.png"
    normal_anchor.write_bytes(b"anchor")
    outside = tmp_path / "outside_secret.txt"
    outside.write_bytes(b"keep")
    sym_api = in_dir / "_h3api_symlink_0.png"
    sym_api.symlink_to(outside)

    old_ts = time.time() - 1200.0
    os.utime(old_api, (old_ts, old_ts))
    os.utime(normal_anchor, (old_ts, old_ts))

    removed = api.sweep_orphan_api_temps(in_dir, min_age_s=600.0)
    assert removed == ["_h3api_deadbeef_0.png"]
    assert not old_api.exists()
    assert fresh_api.exists()
    assert normal_anchor.exists()
    assert sym_api.is_symlink()
    assert outside.exists()


def test_floor12_video_api_capabilities_query_string_and_pcie_metrics(tmp_path: Path) -> None:
    """Floor 12 Items 3/13/15/19 red-first: GET /capabilities, query-string routing, allow_reuse_address & PCIe metrics."""
    import http.server
    import threading
    import urllib.request

    class _FakeComfy(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def do_GET(self):
            body = b'{"queue_running": [], "queue_pending": []}' if self.path == "/api/queue" else b'{"ok": true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    comfy_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeComfy)
    comfy_port = comfy_srv.server_address[1]
    threading.Thread(target=comfy_srv.serve_forever, daemon=True).start()

    ready_p = tmp_path / "h6.ready"
    ready_p.write_text(
        json.dumps({"ckpt": "/m/minimax_h3_fl2va_pruned_bf16.safetensors", "profile": "bfp8_sparse"}),
        encoding="utf-8",
    )
    cfg = api.GatewayConfig(
        host="127.0.0.1",
        port=0,
        comfy_url=f"http://127.0.0.1:{comfy_port}",
        comfy_input_dir=tmp_path / "in",
        comfy_output_dir=tmp_path / "out",
        ready_file=ready_p,
    )
    gw = api.create_gateway_server(cfg)
    assert gw.allow_reuse_address is True
    gw_port = gw.server_address[1]
    threading.Thread(target=gw.serve_forever, daemon=True).start()
    try:
        # Query-string normalization on /health and /metrics
        with urllib.request.urlopen(f"http://127.0.0.1:{gw_port}/health?_=12345", timeout=5) as r:
            assert r.status == 200 and json.loads(r.read())["ok"] is True
        with urllib.request.urlopen(f"http://127.0.0.1:{gw_port}/metrics?fmt=json", timeout=5) as r:
            m = json.loads(r.read())
            for k in ("pcie_links", "degraded_links", "aer_cor_total", "aer_nonfatal_total", "fan_rpms"):
                assert k in m, f"Missing PCIe telemetry key {k} in /metrics"
        with urllib.request.urlopen(f"http://127.0.0.1:{gw_port}/capabilities?v=1", timeout=5) as r:
            assert r.status == 200
            cap = json.loads(r.read())
            assert cap["ok"] is True
            assert "fast48_pristine" in cap["tiers"]
            assert cap["canvas"]["multiple"] == 32
            assert cap["limits"]["max_ref_images"] == 9
    finally:
        gw.shutdown()
        gw.server_close()
        comfy_srv.shutdown()
        comfy_srv.server_close()


def test_stack_switch_api_guards_auth_cooldown_and_cli_lock(tmp_path: Path) -> None:
    """Red-first: GET/POST /stack guards (400/403/409/423/429), owner self-exemption, concurrency, and h3-stack lock CLI."""
    import os
    import subprocess
    import time

    state: dict[str, object] = {
        "comfy_running": [],
        "comfy_pending": [],
        "img_service": "minimax-h3-image-4p150",
        "img_busy": False,
        "img_queue_depth": 0,
        "img_down": False,
    }

    class _FakeComfy(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def do_GET(self):
            if self.path == "/api/queue":
                body = json.dumps(
                    {"queue_running": state["comfy_running"], "queue_pending": state["comfy_pending"]}
                ).encode("utf-8")
            else:
                body = b'{"ok": true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class _FakePort8199(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def do_GET(self):
            if state["img_down"]:
                self.send_response(503)
                self.end_headers()
                return
            if self.path == "/health":
                obj = {
                    "ok": True,
                    "service": state["img_service"],
                    "busy": state["img_busy"],
                }
                if state["img_queue_depth"]:
                    obj["queue_depth"] = state["img_queue_depth"]
            elif self.path == "/metrics" and state["img_service"] == "minimax-h3-image-4p150":
                obj = {
                    "ok": True,
                    "service": state["img_service"],
                    "busy": state["img_busy"],
                    "queue_depth": state["img_queue_depth"],
                }
            else:
                self.send_response(404)
                self.end_headers()
                return
            body = json.dumps(obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    comfy_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeComfy)
    img_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakePort8199)
    threading.Thread(target=comfy_srv.serve_forever, daemon=True).start()
    threading.Thread(target=img_srv.serve_forever, daemon=True).start()

    ready_p = tmp_path / "h6.ready"
    ready_p.write_text(
        json.dumps({"ckpt": "/m/minimax_h3_fl2va_pruned_bf16.safetensors", "profile": "bfp8_sparse", "image_port": 8199}),
        encoding="utf-8",
    )
    lock_p = tmp_path / "h3_stack.lock"
    tok_p = tmp_path / "owner.token"
    owner_secret = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90"
    tok_p.write_text(owner_secret + "\n", encoding="utf-8")
    os.chmod(tok_p, 0o600)

    switch_calls: list[tuple[str, bool]] = []
    switch_gate = threading.Event()
    switch_gate.set()
    switch_entered = threading.Event()

    def _fake_switch(target: str, force: bool, _timeout: float) -> tuple[bool, str]:
        switch_calls.append((target, force))
        switch_entered.set()
        switch_gate.wait(timeout=5.0)
        state["img_service"] = "h3-flux3-tp4-coresident" if target == "flux3" else "minimax-h3-image-4p150"
        ready_p.write_text(
            json.dumps(
                {
                    "ckpt": "/m/minimax_h3_fl2va_pruned_bf16.safetensors",
                    "profile": "bfp8_sparse",
                    "flux3_port": 8199 if target == "flux3" else None,
                    "image_port": 8199 if target == "h3image" else None,
                }
            ),
            encoding="utf-8",
        )
        return True, f"switched to {target}"

    cfg = api.GatewayConfig(
        host="127.0.0.1",
        port=0,
        comfy_url=f"http://127.0.0.1:{comfy_srv.server_address[1]}",
        comfy_input_dir=tmp_path / "in",
        comfy_output_dir=tmp_path / "out",
        ready_file=ready_p,
        image_backend_url=f"http://127.0.0.1:{img_srv.server_address[1]}",
        stack_lock_file=lock_p,
        owner_token_file=tok_p,
        allow_stack_switch=True,
        stack_switch_cooldown_s=60.0,
        stack_switch_fn=_fake_switch,
    )
    (tmp_path / "in").mkdir()
    (tmp_path / "out").mkdir()
    gw = api.create_gateway_server(cfg)
    base = f"http://127.0.0.1:{gw.server_address[1]}"
    threading.Thread(target=gw.serve_forever, daemon=True).start()

    def _post(path: str, payload: dict, headers: dict | None = None) -> tuple[int, dict]:
        hdrs = {"Content-Type": "application/json"}
        if headers:
            hdrs.update(headers)
        req = urllib.request.Request(f"{base}{path}", data=json.dumps(payload).encode("utf-8"), headers=hdrs, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    try:
        # 1. GET /stack & GET /metrics reflect active stack and busy flags
        with urllib.request.urlopen(f"{base}/stack", timeout=5) as r:
            assert r.status == 200
            st = json.loads(r.read().decode("utf-8"))
        assert st["ok"] is True
        assert st["active_stack"] == "h3image"
        assert st["image_backend"] == "minimax-h3-image"
        assert st["locked"] is False and st["lock_reason"] is None
        assert st["switching"] is False
        assert st["busy"] == {"comfy_main": False, "video_api": False, "port_8199": False}
        with urllib.request.urlopen(f"{base}/metrics", timeout=5) as r:
            met = json.loads(r.read().decode("utf-8"))
        assert met["active_stack"] == "h3image"
        assert met["image_backend"] == "minimax-h3-image"
        assert met["stack"]["locked"] is False

        # 2. Invalid stack target rejected with 400
        code, body = _post("/stack", {"stack": "rm -rf /"})
        assert code == 400 and body["ok"] is False

        # 3. No-op when already on target stack & healthy -> 200, switched=False
        code, body = _post("/stack", {"stack": "h3image"})
        assert code == 200 and body["ok"] is True and body["switched"] is False and body["elapsed_s"] == 0.0
        assert switch_calls == []

        # 4. Busy Main :8188 -> 409; spoofed caller_prompt_id without owner token -> 409!
        state["comfy_running"] = [[0, "prompt-abc", {}, {}, []]]
        code, body = _post("/stack", {"stack": "flux3"})
        assert code == 409
        code, body = _post("/stack", {"stack": "flux3", "caller_prompt_id": "prompt-abc"})
        assert code == 409
        code, body = _post("/stack", {"stack": "flux3", "caller_prompt_id": "prompt-abc"}, {"X-H3-Owner-Token": "wrong-token"})
        assert code == 409

        # 5. Valid owner token + sole running prompt BUT pending queue non-empty -> 409
        state["comfy_pending"] = [[1, "prompt-next", {}, {}, []]]
        code, body = _post("/stack", {"stack": "flux3", "caller_prompt_id": "prompt-abc"}, {"X-H3-Owner-Token": owner_secret})
        assert code == 409
        state["comfy_pending"] = []

        # 6. Busy :8199 -> 409 even for owner
        state["img_busy"] = True
        code, body = _post("/stack", {"stack": "flux3", "caller_prompt_id": "prompt-abc"}, {"X-H3-Owner-Token": owner_secret})
        assert code == 409
        state["img_busy"] = False
        state["img_queue_depth"] = 2
        code, body = _post("/stack", {"stack": "flux3", "caller_prompt_id": "prompt-abc"}, {"X-H3-Owner-Token": owner_secret})
        assert code == 409
        state["img_queue_depth"] = 0

        # 7. Valid owner token + sole self-prompt on :8188 -> ALLOWED with force=True!
        code, body = _post("/stack", {"stack": "flux3", "caller_prompt_id": "prompt-abc"}, {"X-H3-Owner-Token": owner_secret})
        assert code == 200 and body["ok"] is True and body["switched"] is True and body["active_stack"] == "flux3"
        assert switch_calls[-1] == ("flux3", True)
        state["comfy_running"] = []

        # 8. Unauthenticated caller within 60s cooldown -> 429 Too Many Requests with retry_after_s
        code, body = _post("/stack", {"stack": "h3image"})
        assert code == 429 and float(body.get("retry_after_s", 0.0)) > 0.0

        # 9. Operator lock file -> 423 Locked for unauthenticated caller (even after cooldown cleared)
        gw.stack_manager._last_switch_mono = None  # type: ignore[attr-defined]
        lock_p.write_text(json.dumps({"locked": True, "reason": "overnight render", "locked_at": "2026-12-26T23:30:00Z"}), encoding="utf-8")
        code, body = _post("/stack", {"stack": "h3image"})
        assert code == 423 and "overnight render" in body["error"]
        # Symlinked lock file fails closed with 423
        lock_p.unlink()
        target_other = tmp_path / "other.json"
        target_other.write_text('{"locked": false}', encoding="utf-8")
        lock_p.symlink_to(target_other)
        code, body = _post("/stack", {"stack": "h3image"})
        assert code == 423
        lock_p.unlink()

        # 10. Busy :8197 (active video job) -> 409
        gw.job_store._jobs["aabbccddeeff"] = {  # type: ignore[attr-defined]
            "job_id": "aabbccddeeff", "status": "running", "step": 1, "max_steps": 10, "stage": "Denoising DiT",
            "attempt": 1, "max_attempts": 1, "prompt_id": None, "created_at": time.monotonic(), "finished_at": None,
            "error": None, "error_code": None, "metrics": None, "mp4_bytes": None, "cancel_event": threading.Event(),
        }
        code, body = _post("/stack", {"stack": "h3image"})
        assert code == 409
        gw.job_store._jobs.clear()  # type: ignore[attr-defined]

        # 11. Concurrent switch -> second POST /stack AND POST /jobs return 409!
        switch_gate.clear()
        switch_entered.clear()
        res_box: list[tuple[int, dict]] = []
        t_sw = threading.Thread(target=lambda: res_box.append(_post("/stack", {"stack": "h3image"})))
        t_sw.start()
        assert switch_entered.wait(timeout=3.0)
        code_dup, _ = _post("/stack", {"stack": "h3image"})
        assert code_dup == 409
        code_job, _ = _post("/jobs", {"mode": "t2va", "positive_prompt": "waves", "length": 5})
        assert code_job == 409
        switch_gate.set()
        t_sw.join(timeout=5.0)
        assert res_box and res_box[0][0] == 200 and res_box[0][1]["switched"] is True
        assert switch_calls[-1] == ("h3image", False)  # remote-client NEVER gets --force!

        # 12. h3-stack lock/unlock CLI atomic 0o644 + symlink refusal
        h3_stack_bin = TOOLS_DIR / "h3-stack"
        if not h3_stack_bin.is_file():
            h3_stack_bin = TOOLS_DIR.parent / "scripts" / "h3-stack.sh"
        cli_lock = tmp_path / "cli_stack.lock"
        env = dict(os.environ, H3_DIR=str(tmp_path), H3_STACK_LOCK_FILE=str(cli_lock), H3_READY_FILE=str(ready_p))
        p_lock = subprocess.run([str(h3_stack_bin), "lock", "benchmark", "pin"], env=env, capture_output=True, text=True, timeout=10)
        assert p_lock.returncode == 0, p_lock.stderr
        assert cli_lock.is_file() and (os.stat(cli_lock).st_mode & 0o777) == 0o644
        lj = json.loads(cli_lock.read_text(encoding="utf-8"))
        assert lj["locked"] is True and lj["reason"] == "benchmark pin" and lj["locked_at"]
        p_unlock = subprocess.run([str(h3_stack_bin), "unlock"], env=env, capture_output=True, text=True, timeout=10)
        assert p_unlock.returncode == 0 and not cli_lock.exists()
    finally:
        gw.shutdown()
        gw.server_close()
        comfy_srv.shutdown()
        comfy_srv.server_close()
        img_srv.shutdown()
        img_srv.server_close()


def test_saudit_stack_switch_8199_timeout_fails_closed_and_0644_token_rejected(tmp_path: Path, monkeypatch) -> None:
    """/saudit VULN-1 red-first: :8199/health timeout must fail closed (409), and world-readable 0o644 owner.token must be rejected."""
    import os

    class _FakeComfy(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def do_GET(self):
            body = b'{"queue_running": [[0, "p-owner", {}, {}, []]], "queue_pending": []}' if self.path == "/api/queue" else b'{"ok": true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    comfy_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeComfy)
    threading.Thread(target=comfy_srv.serve_forever, daemon=True).start()

    ready_p = tmp_path / "h6.ready"
    ready_p.write_text(json.dumps({"ckpt": "fl2va", "image_port": 8199}), encoding="utf-8")
    tok_p = tmp_path / "owner.token"
    secret = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
    tok_p.write_text(secret + "\n", encoding="utf-8")
    os.chmod(tok_p, 0o644)  # insecure world-readable!

    # 1. World-readable 0o644 owner token MUST be rejected
    assert api.verify_owner_token(tok_p, secret) is False

    # 2. Simulate :8199/health hanging (TimeoutError) — MUST NOT treat as down/idle!
    os.chmod(tok_p, 0o600)
    assert api.verify_owner_token(tok_p, secret) is True

    orig_get = api._http_get_json

    def _timeout_8199(url: str, timeout_s: float):
        if ":8199/" in url:
            raise TimeoutError("timed out reading :8199/health")
        return orig_get(url, timeout_s)

    monkeypatch.setattr(api, "_http_get_json", _timeout_8199)
    switch_called: list[str] = []
    cfg = api.GatewayConfig(
        host="127.0.0.1",
        port=0,
        comfy_url=f"http://127.0.0.1:{comfy_srv.server_address[1]}",
        comfy_input_dir=tmp_path / "in",
        comfy_output_dir=tmp_path / "out",
        ready_file=ready_p,
        image_backend_url="http://127.0.0.1:8199",
        stack_lock_file=tmp_path / "h3_stack.lock",
        owner_token_file=tok_p,
        stack_switch_timeout_s=1.0,
        stack_switch_fn=lambda t, f, to: (switch_called.append(t), (True, "ok"))[1],
    )
    gw = api.create_gateway_server(cfg)
    try:
        code, body = gw.stack_manager.request_switch("flux3", owner_token=secret, caller_prompt_id="p-owner")  # type: ignore[attr-defined]
        assert code == 409, f"VULN-1: :8199/health timeout failed open with HTTP {code}: {body}"
        assert switch_called == []
    finally:
        gw.server_close()
        comfy_srv.shutdown()
        comfy_srv.server_close()


def test_floor13_empty_200_cancel_and_api_prefix_routes(tmp_path: Path, capsys) -> None:
    """Floor 13 Track 1 Items 2 & 3 red-first: empty 200 OK on /api/queue & /api/interrupt emits 0 WARN; all routes use /api/*."""
    seen: list[tuple[str, str]] = []

    class _StrictApiComfy(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def do_GET(self):
            seen.append(("GET", self.path))
            if self.path == "/api/system_stats":
                body = b'{"system": {"os": "posix"}}'
            elif self.path == "/api/queue":
                body = b'{"queue_running": [[0, "pid-123", {}, {}, []]], "queue_pending": []}'
            else:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            if n > 0:
                self.rfile.read(n)
            seen.append(("POST", self.path))
            if self.path in ("/api/queue", "/api/interrupt"):
                # Real ComfyUI 0.50 behavior: HTTP 200 with empty body!
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StrictApiComfy)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        api._cancel_comfy_prompt(base, "pid-123")
        captured = capsys.readouterr()
        assert "WARN:" not in captured.out, f"False cancel WARN emitted: {captured.out}"
        assert ("POST", "/api/queue") in seen
        assert ("GET", "/api/queue") in seen
        assert ("POST", "/api/interrupt") in seen

        ready_p = tmp_path / "h6.ready"
        ready_p.write_text(json.dumps({"ckpt": "fl2va"}), encoding="utf-8")
        cfg = api.GatewayConfig(
            host="127.0.0.1",
            port=0,
            comfy_url=base,
            comfy_input_dir=tmp_path / "in",
            comfy_output_dir=tmp_path / "out",
            ready_file=ready_p,
        )
        h = api.get_health_info(cfg)
        assert h["comfy_ok"] is True and h["queue_running"] == 1
        assert ("GET", "/api/system_stats") in seen
    finally:
        srv.shutdown()
        srv.server_close()

    # h3-stack must also use /api/queue
    h3_stack_bin = TOOLS_DIR / "h3-stack"
    if not h3_stack_bin.is_file():
        h3_stack_bin = TOOLS_DIR.parent / "scripts" / "h3-stack.sh"
    h3_stack_src = h3_stack_bin.read_text(encoding="utf-8")
    assert "{comfy_url}/api/queue" in h3_stack_src
    assert "{comfy_url}/queue" not in h3_stack_src


def test_h3_stack_check_cards_passive_cli(tmp_path: Path) -> None:
    """Red-first: h3-stack check-cards detects therm_trip red-light faults passively (rc=3) and passes healthy cards (rc=0)."""
    import os
    import subprocess

    h3_stack_bin = TOOLS_DIR / "h3-stack"
    if not h3_stack_bin.is_file():
        h3_stack_bin = TOOLS_DIR.parent / "scripts" / "h3-stack.sh"

    sysfs = tmp_path / "sysfs_tt"
    node = sysfs / "tenstorrent!0"
    dev = node / "device"
    hw = dev / "hwmon" / "hwmon1"
    hw.mkdir(parents=True)
    (node / "tt_card_type").write_text("p150a\n", encoding="utf-8")
    (node / "tt_therm_trip_count").write_text("0\n", encoding="utf-8")
    (node / "tt_heartbeat").write_text("1234\n", encoding="utf-8")
    (node / "tt_fw_bundle_ver").write_text("19.15.0.0\n", encoding="utf-8")
    (dev / "current_link_speed").write_text("16.0 GT/s PCIe\n", encoding="utf-8")
    (dev / "current_link_width").write_text("16\n", encoding="utf-8")
    (dev / "max_link_speed").write_text("32.0 GT/s PCIe\n", encoding="utf-8")
    (dev / "aer_dev_correctable").write_text("TOTAL_ERR_COR 0\n", encoding="utf-8")
    (dev / "aer_dev_nonfatal").write_text("TOTAL_ERR_NONFATAL 0\n", encoding="utf-8")
    (dev / "aer_dev_fatal").write_text("TOTAL_ERR_FATAL 0\n", encoding="utf-8")
    (hw / "temp1_input").write_text("41000\n", encoding="utf-8")
    (hw / "fan1_input").write_text("4067\n", encoding="utf-8")

    env = dict(os.environ)
    env["H3_DIR"] = str(TOOLS_DIR)
    env["H3_SYSFS_TT_DIR"] = str(sysfs)
    env["H3_HEARTBEAT_SAMPLE_S"] = "0"
    env["H3_EDAC_GLOB"] = str(tmp_path / "no_edac")

    ok_proc = subprocess.run(
        ["bash", str(h3_stack_bin), "check-cards"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert ok_proc.returncode == 0, f"stdout={ok_proc.stdout} stderr={ok_proc.stderr}"
    assert "CARD HEALTH: OK" in ok_proc.stdout

    # Now trip therm_trip_count=2 on card 0 -> must exit 3 with DMC reset recommendation
    (node / "tt_therm_trip_count").write_text("2\n", encoding="utf-8")
    bad_proc = subprocess.run(
        ["bash", str(h3_stack_bin), "check-cards"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert bad_proc.returncode == 3, f"expected rc=3, got {bad_proc.returncode}: {bad_proc.stdout} {bad_proc.stderr}"
    assert "CARD HEALTH: FAULT" in bad_proc.stdout
    assert "therm_trip_count=2" in bad_proc.stdout

    # Active cooldown must block --auto-reset from looping every timer tick (returns rc=3 without invoking tt-reset-all)
    import time

    cd_file = tmp_path / "auto_reset.ts"
    cd_file.write_text(f"{int(time.time())}\n", encoding="utf-8")
    env["H3_AUTO_RESET_STATE_FILE"] = str(cd_file)
    env["H3_AUTO_RESET_COOLDOWN_S"] = "3600"
    env["TT_RESET_BIN"] = "/nonexistent/should_not_run"
    cd_proc = subprocess.run(
        ["bash", str(h3_stack_bin), "check-cards", "--auto-reset"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert cd_proc.returncode == 3, f"expected rc=3 under cooldown, got {cd_proc.returncode}: {cd_proc.stdout} {cd_proc.stderr}"
    assert "cooldown" in (cd_proc.stdout + cd_proc.stderr).lower()

    # Floor 14 #27: corrupt cooldown state file MUST fail closed (rc=3), never bypass cooldown
    cd_file.write_text("corrupt-not-a-timestamp\n", encoding="utf-8")
    corrupt_proc = subprocess.run(
        ["bash", str(h3_stack_bin), "check-cards", "--auto-reset"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert corrupt_proc.returncode == 3, f"corrupt cooldown must fail closed rc=3, got {corrupt_proc.returncode}"


def test_floor14_video_api_peek_result_cap_ws_frames_error_trunc_and_reconcile(tmp_path: Path, monkeypatch) -> None:
    """Floor 14 #13/#18/#19/#20/#23/#24: peek_result/mark_result_consumed, 1GiB result cap, fragmented WS + skip binary, error truncation, orphan reconcile, compact metrics."""
    import os
    import struct
    import threading
    import time

    # 1. _AsyncJobStore peek_result preserves bytes until mark_result_consumed; global result RAM cap evicts oldest
    cfg = api.GatewayConfig(
        host="127.0.0.1",
        port=18197,
        comfy_url="http://127.0.0.1:8188",
        comfy_input_dir=tmp_path / "in",
        comfy_output_dir=tmp_path / "out",
        ready_file=tmp_path / "h6.ready",
    )
    cfg.comfy_input_dir.mkdir(parents=True)
    cfg.comfy_output_dir.mkdir(parents=True)
    monkeypatch.setattr(api, "JOB_STORE_MAX_RESULT_BYTES", 12)
    store = api._AsyncJobStore(cfg)
    try:
        now = time.monotonic()
        with store._lock:
            store._jobs["aaaaaaaaaaaa"] = {
                "job_id": "aaaaaaaaaaaa", "status": "done", "created_at": now - 2.0,
                "finished_at": now - 2.0, "metrics": {"wall_s": 1.0}, "mp4_bytes": b"12345678",
            }
        peeked = store.peek_result("aaaaaaaaaaaa")
        assert peeked[0] == 200 and peeked[1] == b"12345678"
        assert store.peek_result("aaaaaaaaaaaa")[0] == 200
        with store._lock:
            store._jobs["bbbbbbbbbbbb"] = {
                "job_id": "bbbbbbbbbbbb", "status": "done", "created_at": now - 1.0,
                "finished_at": now - 1.0, "metrics": {"wall_s": 2.0}, "mp4_bytes": b"ABCDEFGH",
            }
            store._prune_locked(now)
        # Total would be 16 > 12 -> oldest payload evicted to stay within cap
        assert store.peek_result("aaaaaaaaaaaa")[0] != 200 and store.peek_result("bbbbbbbbbbbb")[0] == 200
        store.mark_result_consumed("bbbbbbbbbbbb")
        assert store.peek_result("bbbbbbbbbbbb")[0] != 200
    finally:
        store.close()

    # 2. _ws_read_frame_ex skips oversized binary frame and reads following text frame cleanly
    class _FakeSock:
        def __init__(self, payload: bytes):
            self._buf = bytearray(payload)

        def recv(self, n: int) -> bytes:
            out = bytes(self._buf[:n])
            del self._buf[:n]
            return out

    monkeypatch.setattr(api, "WS_MAX_FRAME_BYTES", 8)
    bin_hdr = bytes([0x82, 126]) + struct.pack("!H", 16) + (b"\x00" * 16)
    frag1 = bytes([0x01, 4]) + b'{"ty'
    frag2 = bytes([0x80, 7]) + b'pe": 1}'
    fs = _FakeSock(bin_hdr + frag1 + frag2)
    stop_ev = threading.Event()
    fin1, op1, pl1 = api._ws_read_frame_ex(fs, stop_ev)
    assert op1 == 0x2 and fin1 is True and pl1 is None
    fin2, op2, pl2 = api._ws_read_frame_ex(fs, stop_ev)
    fin3, op3, pl3 = api._ws_read_frame_ex(fs, stop_ev)
    assert op2 == 0x1 and fin2 is False and op3 == 0x0 and fin3 is True
    assert pl2 + pl3 == b'{"type": 1}'

    # 3. _format_comfy_execution_error truncates giant traceback / tensor dumps to <= 1024 chars
    giant_msgs = [
        ["execution_error", {"node_id": "9", "node_type": "Sampler", "exception_type": "RuntimeError", "exception_message": "X" * 5000}],
    ]
    msg = api._format_comfy_execution_error(giant_msgs)
    assert len(msg) <= api.COMFY_ERROR_MAX_CHARS and "Sampler | RuntimeError:" in msg

    # 4. _compact_metrics_header stays <= 4096 bytes even with huge nested failure lists
    huge_metrics = {"mode": "fl2va", "wall_s": 50.0, "failures": ["err_" + ("y" * 200) for _ in range(50)]}
    hdr_s = api._compact_metrics_header(huge_metrics)
    assert len(hdr_s.encode("utf-8")) <= api.METRICS_HEADER_MAX_BYTES

    # 5. reconcile_orphan_prompts_on_startup cancels persisted active prompt IDs and clears file (in owner dir, not /tmp)
    st_file = api._active_jobs_state_path(cfg)
    assert st_file.parent == cfg.ready_file.parent
    api._persist_active_prompts(st_file, ["orphan-pid-1"])
    cancelled: list[str] = []
    monkeypatch.setattr(api, "_cancel_comfy_prompt", lambda _url, pid: cancelled.append(str(pid)))
    found = api.reconcile_orphan_prompts_on_startup(cfg)
    assert found == ["orphan-pid-1"] and cancelled == ["orphan-pid-1"]
    assert not st_file.exists()

    # 6. /saudit VULN-5 & VULN-6: sweep_orphan_api_temps skips active job prefixes; metrics_snapshot counts active sync jobs
    old_ts = time.time() - 3600.0
    live_in = cfg.comfy_input_dir / "_h3api_live123_first.png"
    stale_in = cfg.comfy_input_dir / "_h3api_dead999_first.png"
    live_in.write_bytes(b"live")
    stale_in.write_bytes(b"stale")
    os.utime(live_in, (old_ts, old_ts))
    os.utime(stale_in, (old_ts, old_ts))
    swept = api.sweep_orphan_api_temps(cfg.comfy_input_dir, min_age_s=600.0, skip_prefixes=("_h3api_live123_",))
    assert live_in.exists() and not stale_in.exists() and any("dead999" in s for s in swept)

    store2 = api._AsyncJobStore(cfg)
    try:
        sid, _ev, _on_pid = store2.register_sync_job()
        assert store2.has_active_jobs() is True
        snap = store2.metrics_snapshot()
        assert snap["active_jobs"] == 1 and snap["active_job_stage"] == "Sync Generate"
        store2.unregister_sync_job(sid)
        assert store2.has_active_jobs() is False and store2.metrics_snapshot()["active_jobs"] == 0
    finally:
        store2.close()


def test_floor15_video_api_magic_modes_unguided_shift_idempotency_range_and_sse(tmp_path: Path, monkeypatch) -> None:
    """Floor 15 #20a/#21/#34a/#36/#37a/#38b/#40b: magic checks, mode-mismatch 400, unguided omits node 5, negation regex, shift_video_override, Idempotency-Key, Range/HEAD/DELETE/SSE."""
    import base64
    import http.client

    # 1. #34a Mode-mismatch and magic validation -> HTTP 400 ValueError
    png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32).decode("ascii")
    with pytest.raises(ValueError, match="t2va|first_frame"):
        api.validate_generate_payload({"mode": "t2va", "positive_prompt": "hello", "first_frame_b64": png_b64})
    with pytest.raises(ValueError, match="fl2va|ref_images"):
        api.validate_generate_payload({"mode": "fl2va", "positive_prompt": "hello", "first_frame_b64": png_b64, "ref_images_b64": [png_b64]})
    bad_vid_b64 = base64.b64encode(b"NOT_A_VIDEO_CONTAINER_AT_ALL").decode("ascii")
    with pytest.raises(ValueError, match="magic|container|video"):
        api.validate_generate_payload({"mode": "ref2va", "positive_prompt": "hello", "ref_videos_b64": [bad_vid_b64]})
    bad_aud_b64 = base64.b64encode(b"NOT_AN_AUDIO_CONTAINER_AT_ALL").decode("ascii")
    with pytest.raises(ValueError, match="magic|container|audio"):
        api.validate_generate_payload({"mode": "ref2va", "positive_prompt": "hello", "ref_audios_b64": [bad_aud_b64]})

    # 2. #38b Negation-guarded speech/music regex + last-frame-only fl2va + soundscape/music
    req_neg = api.validate_generate_payload({
        "mode": "fl2va",
        "positive_prompt": "A quiet castle with no speech, no music, silence over stone.",
        "last_frame_b64": png_b64,
        "soundscape": "distant wind",
    })
    assert req_neg.last_frame is not None and req_neg.first_frame is None
    assert req_neg.soundscape == "distant wind"
    wf_neg = api.build_comfy_graph(req_neg, {"last_frame": "last.png"}, "pneg", False)
    pos_built = wf_neg["4"]["inputs"]["prompt"]
    assert "at the end of the target video" in pos_built
    assert "overall_soundscape:\ndistant wind" in pos_built
    assert "non_diegetic_music:\nN/A" in pos_built

    # 3. #20a/#40b fast_daily_unguided omits node "5" & shift_video_override propagates cleanly
    req_ung = api.validate_generate_payload({
        "mode": "t2va",
        "tier": "fast_daily_unguided",
        "positive_prompt": "Ocean waves at dusk.",
        "shift_video_override": 10.5,
        "length": 5,
    })
    wf_ung = api.build_comfy_graph(req_ung, {}, "p1", False)
    assert "5" not in wf_ung, "fast_daily_unguided must omit unused negative node 5!"
    assert wf_ung["6"]["inputs"]["shift_video_override"] == pytest.approx(10.5)

    # 4. #21/#36/#37a Disk-spooled result, Idempotency-Key dedup, GET /jobs, HEAD, Range, retained GET, DELETE, SSE /events
    mp4_blob = b"\x00\x00\x00\x18ftypisom" + b"0123456789ABCDEF" * 64
    monkeypatch.setattr(
        api,
        "execute_generate",
        lambda _cfg, _req, *, job_id=None, cancel_event=None, on_prompt_id=None, on_progress=None, **_kw: (
            on_progress(1, 1, "Complete", 1) if on_progress else None,
            (mp4_blob, {"ok": True, "job_id": job_id}),
        )[1],
    )
    cfg = api.GatewayConfig(
        host="127.0.0.1",
        port=0,
        comfy_url="http://127.0.0.1:8188",
        comfy_input_dir=tmp_path / "in",
        comfy_output_dir=tmp_path / "out",
        ready_file=tmp_path / "h6.ready",
    )
    cfg.comfy_input_dir.mkdir(parents=True, exist_ok=True)
    cfg.comfy_output_dir.mkdir(parents=True, exist_ok=True)
    srv = api.create_gateway_server(cfg)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        def _req(method: str, path: str, body: bytes | None = None, headers: dict[str, str] | None = None):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            data = resp.read()
            hdrs = dict(resp.getheaders())
            conn.close()
            return resp.status, hdrs, data

        payload = json.dumps({"mode": "t2va", "positive_prompt": "Golden sunset.", "length": 5, "quality_gate": False}).encode()
        st1, _, b1 = _req("POST", "/jobs", payload, {"Content-Type": "application/json", "Idempotency-Key": "idem-f15-1"})
        st2, _, b2 = _req("POST", "/jobs", payload, {"Content-Type": "application/json", "Idempotency-Key": "idem-f15-1"})
        assert st1 == 202 and st2 == 202
        jid = json.loads(b1)["job_id"]
        assert json.loads(b2)["job_id"] == jid

        for _ in range(100):
            _, _, sb = _req("GET", f"/jobs/{jid}")
            if json.loads(sb)["status"] == "done":
                break
            time.sleep(0.02)

        # GET /jobs list includes job_id
        st_l, _, bl = _req("GET", "/jobs")
        assert st_l == 200 and any(row["job_id"] == jid for row in json.loads(bl)["jobs"])

        # HEAD /jobs/<id>/result returns Accept-Ranges & exact Content-Length
        st_h, hh, bh = _req("HEAD", f"/jobs/{jid}/result")
        assert st_h == 200 and bh == b"" and int(hh["Content-Length"]) == len(mp4_blob)
        assert hh.get("Accept-Ranges") == "bytes"

        # Range request returns 206 Partial Content
        st_r, hr, br = _req("GET", f"/jobs/{jid}/result", headers={"Range": "bytes=0-15"})
        assert st_r == 206 and br == mp4_blob[:16] and "bytes 0-15/" in hr.get("Content-Range", "")

        # Retained full GET succeeds twice without ?consume=1
        st_g1, _, bg1 = _req("GET", f"/jobs/{jid}/result")
        st_g2, _, bg2 = _req("GET", f"/jobs/{jid}/result")
        assert st_g1 == 200 and st_g2 == 200 and bg1 == mp4_blob and bg2 == mp4_blob

        # SSE /events on completed job emits status done event and closes cleanly
        st_ev, hev, bev = _req("GET", f"/jobs/{jid}/events")
        assert st_ev == 200 and "text/event-stream" in hev.get("Content-Type", "")
        assert b"event: status" in bev and b'"status":"done"' in bev

        # DELETE /jobs/<id> deletes job and unlinks spooled MP4
        st_del, _, _ = _req("DELETE", f"/jobs/{jid}")
        assert st_del == 200
        st_gone, _, _ = _req("GET", f"/jobs/{jid}")
        assert st_gone == 404
    finally:
        srv.shutdown()
        srv.server_close()




















def test_floor16_api_idempotency_digest_head_sse_version_and_range_consume(tmp_path: Path, monkeypatch) -> None:
    """Floor 16 #25-#29: Idempotency-Key payload digest 409, HEAD read routes, atomic SSE version, Range+consume=1 safety, denoise ETA."""
    import http.client
    import threading
    import time

    cfg = api.GatewayConfig(
        host="127.0.0.1",
        port=0,
        comfy_url="http://127.0.0.1:1",
        comfy_input_dir=tmp_path / "in",
        comfy_output_dir=tmp_path / "out",
        ready_file=tmp_path / "h6.ready",
        image_backend_url="http://127.0.0.1:1",
        stack_lock_file=tmp_path / "stack.lock",
        owner_token_file=tmp_path / "owner.tok",
    )
    cfg.comfy_input_dir.mkdir(parents=True, exist_ok=True)
    cfg.comfy_output_dir.mkdir(parents=True, exist_ok=True)
    cfg.ready_file.write_text(json.dumps({"ckpt": "fl2va"}), encoding="utf-8")

    fake_mp4 = b"\x00\x00\x00\x18ftypmp42" + (b"Z" * 1024)
    monkeypatch.setattr(
        api,
        "execute_generate",
        lambda _cfg, _req, **kw: (fake_mp4, {"ok": True, "wall_s": 12.0}),
    )

    srv = api.create_gateway_server(cfg)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    th.start()
    try:
        # 1. HEAD /capabilities
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("HEAD", "/capabilities")
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 200
        assert int(resp.getheader("Content-Length") or "0") > 0

        # 2. Idempotency-Key with same payload returns same job_id; different payload -> 409
        body_a = json.dumps({"mode": "t2va", "positive_prompt": "Prompt A", "seed": 1}).encode("utf-8")
        body_b = json.dumps({"mode": "t2va", "positive_prompt": "Prompt B", "seed": 2}).encode("utf-8")
        conn.request("POST", "/jobs", body=body_a, headers={"Content-Type": "application/json", "Idempotency-Key": "idem-f16-1"})
        r1 = conn.getresponse()
        j1 = json.loads(r1.read().decode("utf-8"))
        assert r1.status == 202
        jid = j1["job_id"]

        conn.request("POST", "/jobs", body=body_a, headers={"Content-Type": "application/json", "Idempotency-Key": "idem-f16-1"})
        r2 = conn.getresponse()
        j2 = json.loads(r2.read().decode("utf-8"))
        assert r2.status == 202 and j2["job_id"] == jid

        conn.request("POST", "/jobs", body=body_b, headers={"Content-Type": "application/json", "Idempotency-Key": "idem-f16-1"})
        r3 = conn.getresponse()
        r3.read()
        assert r3.status == 409

        # Wait for job completion via GET /jobs/{jid}
        for _ in range(100):
            conn.request("GET", f"/jobs/{jid}")
            rs = conn.getresponse()
            st = json.loads(rs.read().decode("utf-8"))
            if st.get("status") == "done":
                break
            time.sleep(0.02)

        # 3. Partial Range request with ?consume=1 must NOT consume the result!
        conn.request("GET", f"/jobs/{jid}/result?consume=1", headers={"Range": "bytes=0-15"})
        r_rng = conn.getresponse()
        part = r_rng.read()
        assert r_rng.status == 206 and len(part) == 16

        # Full body GET with ?consume=1 succeeds and THEN consumes it
        conn.request("GET", f"/jobs/{jid}/result?consume=1")
        r_full = conn.getresponse()
        full_b = r_full.read()
        assert r_full.status == 200 and full_b == fake_mp4

        conn.request("GET", f"/jobs/{jid}/result")
        r_gone = conn.getresponse()
        r_gone.read()
        assert r_gone.status == 410
        conn.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_floor17_video_api_unlink_terminating_ws_eta_sse_and_ref2va(tmp_path: Path, monkeypatch) -> None:
    """Floor 17 #26/#27/#30/#33/#35: dir_fd unlink, terminating jobs accounting, WS early buffer, denoise-only ETA, SSE deleted, ref2va audio."""
    import http.client
    import threading
    import time

    # 1. #26 _safe_unlink_under refuses symlink subdir & symlink target file
    root = tmp_path / "out"
    root.mkdir()
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"KEEP")
    sym_file = root / f"{api.TEMP_PREFIX}sym.mp4"
    sym_file.symlink_to(outside)
    api._safe_unlink_under(root, "", sym_file.name)
    assert outside.exists() and sym_file.is_symlink()

    # 2. #30 _ComfyWsProgressMonitor buffers early events before set_prompt_id and replays on set_prompt_id
    seen_ev: list[tuple[int | None, int | None, str | None, bool]] = []
    mon = api._ComfyWsProgressMonitor("http://127.0.0.1:1", "cid1", lambda v, m, s, i: seen_ev.append((v, m, s, i)))
    mon._early_events.append(("executing", {"prompt_id": "p99", "node": "7"}))
    mon._early_events.append(("progress", {"prompt_id": "p99", "value": 3, "max": 10}))
    mon.set_prompt_id("p99")
    assert seen_ev == [(None, None, "Denoising DiT", False), (3, 10, None, False)]

    # VULN-3: WS reconnect retries past 1st failed attempt (doesn't abort after 1st None)
    conn_attempts = [0]

    class _CloseSock:
        def close(self):
            pass

    def _fake_conn():
        conn_attempts[0] += 1
        if conn_attempts[0] < 3:
            return None
        mon._stop.set()
        return _CloseSock(), bytearray()

    mon._sock = _CloseSock()
    mon._rx_buf = bytearray()
    monkeypatch.setattr(api, "_ws_read_frame_ex", lambda *a, **k: None)
    monkeypatch.setattr(mon, "_connect_once", _fake_conn)
    monkeypatch.setattr(mon._stop, "wait", lambda _t: mon._stop.is_set())
    mon._loop()
    assert conn_attempts[0] == 3

    # VULN-6: Strict RFC Content-Length rejects +10, 1_0, and empty comma token
    assert not api.SAFE_CONTENT_LENGTH_TOKEN_RE.fullmatch("+10")
    assert not api.SAFE_CONTENT_LENGTH_TOKEN_RE.fullmatch("1_0")
    assert not api.SAFE_CONTENT_LENGTH_TOKEN_RE.fullmatch("")
    assert api.SAFE_CONTENT_LENGTH_TOKEN_RE.fullmatch("128")

    # 3. #35 ref2va preserves explicit soundscape/music when STRUCTURED_PROMPT_MARKER absent
    req_ref = api.validate_generate_payload({
        "mode": "ref2va",
        "positive_prompt": "<Picture 1> walks across courtyard.",
        "soundscape": "Soft rain on cobblestones.",
        "music": "Solo cello.",
    })
    g_ref = api.build_comfy_graph(req_ref, {"ref_images": ["r1.png"]}, "video/_h3api_t", False)
    assert "overall_soundscape:\nSoft rain on cobblestones." in g_ref["4"]["inputs"]["prompt"]
    assert "non_diegetic_music:\nSolo cello." in g_ref["4"]["inputs"]["prompt"]
    req_ref_def = api.validate_generate_payload({"mode": "ref2va", "positive_prompt": "<Picture 1> walks."})
    g_ref_def = api.build_comfy_graph(req_ref_def, {"ref_images": ["r1.png"]}, "video/_h3api_t2", False)
    assert g_ref_def["4"]["inputs"]["prompt"] == "<Picture 1> walks."

    # 4. #33 denoise-only ETA scoping (no 280s spike in Decoding Video & Audio)
    r_vae = {
        "stage": "Decoding Video & Audio",
        "step": 1,
        "max_steps": 4,
        "created_at": 0.0,
        "started_at": 10.0,
        "denoise_started_at": 10.0,
        "denoise_base_step": 0,
    }
    eta_vae = api._AsyncJobStore._running_eta_locked(r_vae, now=50.0, avg_wall=60.0)
    assert eta_vae <= 25.0, f"Expected fallback ETA <= 25s during VAE, got {eta_vae}"

    # 5. #27 deleting an active job keeps it tracked in _terminating_jobs until worker finishes, & #33 SSE emits event: deleted
    cfg = api.GatewayConfig(
        host="127.0.0.1",
        port=0,
        comfy_url="http://127.0.0.1:1",
        comfy_input_dir=tmp_path / "in",
        comfy_output_dir=root,
        ready_file=tmp_path / "h6.ready",
        image_backend_url="http://127.0.0.1:1",
        stack_lock_file=tmp_path / "stack.lock",
        owner_token_file=tmp_path / "owner.tok",
    )
    cfg.comfy_input_dir.mkdir(parents=True, exist_ok=True)
    cfg.ready_file.write_text(json.dumps({"ckpt": "fl2va"}), encoding="utf-8")

    started_ev = threading.Event()
    release_ev = threading.Event()

    def _blocking_exec(_cfg, _req, **kw):
        on_prog = kw.get("on_progress")
        if callable(on_prog):
            on_prog(1, 10, "Denoising DiT", 1)
        started_ev.set()
        release_ev.wait(timeout=5.0)
        raise api._JobCancelledError("cancelled")

    monkeypatch.setattr(api, "execute_generate", _blocking_exec)
    monkeypatch.setattr(api, "_cancel_comfy_prompt", lambda *a, **k: None)
    srv = api.create_gateway_server(cfg)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    th.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        body = json.dumps({"mode": "t2va", "positive_prompt": "Test delete active"}).encode("utf-8")
        conn.request("POST", "/jobs", body=body, headers={"Content-Type": "application/json"})
        r_sub = conn.getresponse()
        jid = json.loads(r_sub.read().decode("utf-8"))["job_id"]
        assert started_ev.wait(timeout=3.0)

        # Open SSE stream in background before DELETE
        sse_buf: list[bytes] = []

        def _read_sse():
            c2 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            c2.request("GET", f"/jobs/{jid}/events")
            rs = c2.getresponse()
            sse_buf.append(rs.read())
            c2.close()

        sse_th = threading.Thread(target=_read_sse, daemon=True)
        sse_th.start()
        time.sleep(0.15)

        conn.request("DELETE", f"/jobs/{jid}")
        r_del = conn.getresponse()
        r_del.read()
        assert r_del.status == 200

        # Worker is still blocked -> metrics must still report active_jobs >= 1!
        conn.request("GET", "/metrics")
        r_m = conn.getresponse()
        m_obj = json.loads(r_m.read().decode("utf-8"))
        assert int(m_obj["active_jobs"]) >= 1

        release_ev.set()
        sse_th.join(timeout=3.0)
        assert sse_buf and b"event: deleted" in sse_buf[0]
        conn.close()
    finally:
        release_ev.set()
        srv.shutdown()
        srv.server_close()



def test_rush_safe_timeout_survives_long_queue_wait_then_running_and_qg_retry(tmp_path, monkeypatch):
    """A job held in queue_pending past job_timeout_s must NOT die once dispatched to queue_running or on QG retry."""
    out_dir = tmp_path / "comfy_out"
    (out_dir / "video").mkdir(parents=True)
    in_dir = tmp_path / "comfy_in"
    in_dir.mkdir(parents=True)

    # Fake clock: advances 40s per poll; job stays pending for 8 polls (320s > job_timeout_s=100s),
    # then moves to queue_running for 2 polls (80s < 100s), then completes!
    fake_t = [1000.0]
    attempt_polls = [0]
    attempt_num = [0]

    def fake_pc():
        return fake_t[0]

    monkeypatch.setattr(api.time, "perf_counter", fake_pc)
    monkeypatch.setattr(api.time, "sleep", lambda _s: None)

    def fake_post(url, payload, timeout_s):
        attempt_num[0] += 1
        attempt_polls[0] = 0
        return {"prompt_id": f"pid-{attempt_num[0]}"}

    def fake_get(url, timeout_s):
        pid = f"pid-{attempt_num[0]}"
        if "/api/history/" in url:
            attempt_polls[0] += 1
            fake_t[0] += 40.0
            if attempt_polls[0] >= 10:
                return {
                    pid: {
                        "status": {"status_str": "success", "messages": []},
                        "outputs": {"11": {"videos": [{"subfolder": "video", "filename": f"out_{pid}.mp4"}]}},
                    }
                }
            return {}
        if "/api/queue" in url:
            if attempt_polls[0] <= 8:
                return {"queue_running": [], "queue_pending": [[1, pid, {}, {}]]}
            return {"queue_running": [[1, pid, {}, {}]], "queue_pending": []}
        return {}

    class _FakeResp:
        def __init__(self):
            self._done = False
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def read(self, _n=-1):
            if self._done:
                return b""
            self._done = True
            return b"FAKE_MP4_DATA"

    monkeypatch.setattr(api, "_http_post_json", fake_post)
    monkeypatch.setattr(api, "_http_get_json", fake_get)
    monkeypatch.setattr(api.urllib.request, "urlopen", lambda req, timeout=30: _FakeResp())
    monkeypatch.setattr(api, "_cancel_comfy_prompt", lambda *a, **kw: None)

    qg_calls = [0]
    def fake_gate(mp4_bytes):
        qg_calls[0] += 1
        if qg_calls[0] == 1:
            return {"passed": False, "p16_luma": 10.0, "failures": ["dark"]}
        return {"passed": True, "p16_luma": 80.0, "failures": []}

    cfg = api.GatewayConfig(
        host="127.0.0.1",
        port=0,
        comfy_url="http://127.0.0.1:8188",
        comfy_input_dir=in_dir,
        comfy_output_dir=out_dir,
        ready_file=tmp_path / "h6.ready",
        job_timeout_s=100.0,
        queue_wait_timeout_s=3600.0,
        poll_interval_s=0.0,
        gate_eval_fn=fake_gate,
    )
    req = api.validate_generate_payload({
        "mode": "t2va",
        "positive_prompt": "Test sunrise",
        "width": 1280,
        "height": 704,
        "length": 61,
        "quality_gate": True,
        "max_retries": 1,
    })
    mp4, metrics = api.execute_generate(cfg, req)
    assert mp4 == b"FAKE_MP4_DATA"
    assert qg_calls[0] == 2
    assert metrics["quality_gate"]["passed"] is True


def test_rush_turns_and_insights_http_endpoints(tmp_path):
    cfg = api.GatewayConfig(
        host="127.0.0.1",
        port=0,
        comfy_url="http://127.0.0.1:9",
        image_backend_url="http://127.0.0.1:9",
        comfy_input_dir=tmp_path / "in",
        comfy_output_dir=tmp_path / "out",
        ready_file=tmp_path / "h6.ready",
        scheduler_log_path=tmp_path / "sched" / "events.jsonl",
    )
    cfg.comfy_input_dir.mkdir(parents=True)
    cfg.comfy_output_dir.mkdir(parents=True)
    srv = api.create_gateway_server(cfg)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/queue/insights?days=14")
        r = conn.getresponse()
        body = json.loads(r.read().decode("utf-8"))
        assert r.status == 200, body
        assert body["ok"] is True
        assert body["window_days"] == 14
        assert "utilization_pct" in body
        assert "thermal" in body
        conn.close()
    finally:
        srv.shutdown()
        srv.server_close()
