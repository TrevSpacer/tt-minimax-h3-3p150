# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Tests for zero-dependency Live Control Room UI, :8197 /ui, ComfyUI :8188/:8196 proxies, and queue_gate stage/ETA fixes."""

from __future__ import annotations

import asyncio
import http.client
import http.server
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for _cand in (HERE, REPO_ROOT / "tt_minimax_h3", REPO_ROOT / "comfyui"):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))


def _resolve_web_js() -> Path:
    for cand in (
        HERE / "tt_minimax_h3" / "web" / "tt_h3_control.js",
        REPO_ROOT / "comfyui" / "tt_minimax_h3" / "web" / "tt_h3_control.js",
    ):
        if cand.is_file():
            return cand
    return HERE / "tt_minimax_h3" / "web" / "tt_h3_control.js"


def _resolve_ui_py() -> Path:
    for cand in (
        HERE / "h3_control_ui.py",
        REPO_ROOT / "tt_minimax_h3" / "h3_control_ui.py",
        REPO_ROOT / "comfyui" / "tt_minimax_h3" / "h3_control_ui.py",
    ):
        if cand.is_file():
            return cand
    return HERE / "h3_control_ui.py"


def test_control_ui_render_csp_nonce_xss_and_validation() -> None:
    """h3_control_ui renders strict nonce-CSP self-contained HTML with equal GET/HEAD lengths and zero innerHTML."""
    import h3_control_ui as ui

    body1, hdrs1 = ui.render_control_room_page(
        api_base="/tt_h3/proxy",
        role="operator",
        title='H3 </script><img src=x onerror=alert(1)> <!-- \u2028\u2029',
    )
    body2, hdrs2 = ui.render_control_room_page(
        api_base="/tt_h3/proxy",
        role="operator",
        title='H3 </script><img src=x onerror=alert(1)> <!-- \u2028\u2029',
    )
    assert len(body1) == len(body2)  # fixed 32-hex nonce guarantees GET/HEAD Content-Length parity
    html_text = body1.decode("utf-8")
    csp1 = hdrs1["Content-Security-Policy"]
    csp2 = hdrs2["Content-Security-Policy"]
    m1 = re.search(r"script-src 'nonce-([0-9a-f]{32})'", csp1)
    m2 = re.search(r"script-src 'nonce-([0-9a-f]{32})'", csp2)
    assert m1 is not None and m2 is not None and m1.group(1) != m2.group(1)
    nonce = m1.group(1)
    assert f"style-src 'nonce-{nonce}'" in csp1
    assert "unsafe-inline" not in csp1
    assert f'<style nonce="{nonce}">' in html_text
    assert f'<script nonce="{nonce}">' in html_text
    assert hdrs1["X-Content-Type-Options"] == "nosniff"
    assert hdrs1["X-Frame-Options"] == "SAMEORIGIN"
    assert hdrs1["Cache-Control"] == "no-store"
    assert hdrs1["Referrer-Policy"] == "no-referrer"
    assert "innerHTML" not in html_text
    assert "<img src=x" not in html_text
    assert "</script><img" not in html_text
    assert "\u2028" not in html_text and "\u2029" not in html_text

    # Empty api_base works for direct :8197/ui
    body_direct, _ = ui.render_control_room_page(api_base="", role="friend")
    assert b'"role":"friend"' in body_direct or b'"role": "friend"' in body_direct

    # Reject unsafe api_base & invalid role
    for bad_base in ("/", "//evil.example/x", "http://evil.example", "/a/../b", "relative/path", "/a?x=1"):
        with pytest.raises(ValueError):
            ui.render_control_room_page(api_base=bad_base)
    with pytest.raises(ValueError):
        ui.render_control_room_page(role="admin")

    # Source hygiene: zero innerHTML in h3_control_ui.py and tt_h3_control.js; valid license & visibility guard in JS
    assert "innerHTML" not in _resolve_ui_py().read_text(encoding="utf-8")
    js_path = _resolve_web_js()
    assert js_path.is_file()
    js_src = js_path.read_text(encoding="utf-8")
    assert "SPDX-License-Identifier: Apache-2.0" in js_src[:300]
    assert "innerHTML" not in js_src
    assert "visibilityState" in js_src
    assert "inFlight" in js_src
    assert "/tt_h3/proxy" in js_src and "/tt_h3/ui" in js_src


def test_video_api_ui_endpoint_metrics_cards_and_zero_torch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """GET/HEAD /ui on :8197 serves nonce-CSP Control Room with TORCH_MAPS=0; /metrics safely handles empty or rich cards_snap + edac_ce."""
    import h3_video_api as api

    class _MockComfy(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            raw = json.dumps({"queue_running": [], "queue_pending": []}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    comfy_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockComfy)
    comfy_th = threading.Thread(target=comfy_srv.serve_forever, daemon=True)
    comfy_th.start()
    in_d = tmp_path / "in"
    out_d = tmp_path / "out"
    in_d.mkdir()
    out_d.mkdir()
    ready_p = tmp_path / "h6.ready"
    ready_p.write_text(json.dumps({"ckpt": "fl2va.safetensors", "profile": "bfp8_sparse", "dram_free_mib_per_card": 9200.0}), encoding="utf-8")

    cfg = api.GatewayConfig(
        host="127.0.0.1",
        port=0,
        comfy_url=f"http://127.0.0.1:{comfy_srv.server_address[1]}",
        image_backend_url="http://127.0.0.1:1",
        comfy_input_dir=in_d,
        comfy_output_dir=out_d,
        ready_file=ready_p,
        owner_token_file=tmp_path / "owner.token",
        scheduler_log_path=tmp_path / "events.jsonl",
    )
    api.ensure_owner_token_file(cfg.owner_token_file)
    gw = api.create_gateway_server(cfg)
    gw_port = gw.server_address[1]
    gw_th = threading.Thread(target=gw.serve_forever, daemon=True)
    gw_th.start()

    def _req(method: str, path: str) -> tuple[int, dict[str, str], bytes]:
        c = http.client.HTTPConnection("127.0.0.1", gw_port, timeout=5)
        try:
            c.request(method, path)
            r = c.getresponse()
            return r.status, {k.lower(): v for k, v in r.getheaders()}, r.read()
        finally:
            c.close()

    try:
        sc_g, h_g, b_g = _req("GET", "/ui")
        sc_h, h_h, b_h = _req("HEAD", "/ui")
        assert sc_g == 200 and sc_h == 200
        assert b_h == b"" and int(h_h["content-length"]) == len(b_g)
        assert "text/html" in h_g["content-type"]
        assert "script-src 'nonce-" in h_g["content-security-policy"]
        assert h_g["x-content-type-options"] == "nosniff"
        # Prove TORCH_MAPS=0 in a clean child interpreter (even when collected alongside torch tests)
        env_clean = dict(os.environ)
        env_clean["PYTHONPATH"] = os.pathsep.join(str(p) for p in (HERE, REPO_ROOT / "tt_minimax_h3") if p.is_dir())
        r_tm = subprocess.run(
            [sys.executable, "-c", "import sys, h3_control_ui, h3_video_api; assert 'torch' not in sys.modules"],
            env=env_clean,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert r_tm.returncode == 0, f"torch imported unexpectedly: {r_tm.stderr}"

        # Empty {} cards_snap + None edac MUST NOT KeyError/TypeError
        monkeypatch.setattr(api._sched, "sample_tt_cards_passive", lambda: {})
        monkeypatch.setattr(api._sched, "read_edac_counts", lambda: None)
        sc_m1, _, b_m1 = _req("GET", "/metrics")
        assert sc_m1 == 200
        m1 = json.loads(b_m1)
        assert m1["edac_ce"] is None

        # Rich cards_snap + edac counts surfaced cleanly
        monkeypatch.setattr(
            api._sched,
            "sample_tt_cards_passive",
            lambda: {
                "cards": [{"dev": "tenstorrent!0", "type": "p150a", "temp_c": 48.0, "power_w": 40.0, "fan_rpm": 4050, "cooling": "active_fan", "pcie_link": "16.0 GT/s PCIe x16"}],
                "max_temp_c": 48.0,
                "temp_spread_c": 5.5,
                "temp_spread_warn": False,
                "total_power_w": 160.0,
                "over_warn_cards": [],
                "over_crit_cards": [],
            },
        )
        monkeypatch.setattr(api._sched, "read_edac_counts", lambda: (3, 0))
        sc_m2, _, b_m2 = _req("GET", "/metrics")
        assert sc_m2 == 200
        m2 = json.loads(b_m2)
        assert m2["edac_ce"] == 3 and m2["total_power_w"] == 160.0
        assert len(m2["cards"]) == 1 and m2["cards"][0]["cooling"] == "active_fan"
    finally:
        gw.shutdown()
        gw.server_close()
        gw_th.join(timeout=3.0)
        comfy_srv.shutdown()
        comfy_srv.server_close()
        comfy_th.join(timeout=3.0)


def test_comfy_control_room_proxy_operator_and_friend_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ComfyUI :8188 operator proxy enforces IP+CSRF+Origin+server-side token; :8196 friend proxy needs zero h3_queue_scheduler, blocks POST /stack, never reads owner.token."""
    pytest.importorskip("aiohttp")
    from tt_minimax_h3 import queue_gate as qg

    captured: list[dict[str, Any]] = []

    class _MockGateway(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            captured.append({"method": "GET", "path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}})
            raw = json.dumps({"ok": True, "path": self.path}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:
            cl = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(cl) if cl > 0 else b""
            captured.append({"method": "POST", "path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body.decode("utf-8", "replace")})
            raw = json.dumps({"ok": True, "path": self.path}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    mock_gw = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockGateway)
    mock_th = threading.Thread(target=mock_gw.serve_forever, daemon=True)
    mock_th.start()
    gw_url = f"http://127.0.0.1:{mock_gw.server_address[1]}"

    tok_file = tmp_path / "owner.token"
    tok_val = "0123456789abcdef0123456789abcdef"
    tok_file.write_text(tok_val + "\n", encoding="utf-8")
    os.chmod(tok_file, 0o600)

    class _FakeRouteTable:
        def __init__(self) -> None:
            self.handlers: dict[tuple[str, str], Any] = {}

        def get(self, path: str):
            def _dec(fn):
                assert ("GET", path) not in self.handlers
                self.handlers[("GET", path)] = fn
                return fn
            return _dec

        def post(self, path: str):
            def _dec(fn):
                assert ("POST", path) not in self.handlers
                self.handlers[("POST", path)] = fn
                return fn
            return _dec

        def head(self, path: str):  # pragma: no cover - must NEVER be called!
            raise AssertionError(f"duplicate HEAD registration forbidden in aiohttp: {path}")

    class _FakeSrv:
        def __init__(self) -> None:
            self.routes = _FakeRouteTable()

    class _FakeContent:
        def __init__(self, data: bytes) -> None:
            self._data = data
            self._off = 0

        async def read(self, n: int = -1) -> bytes:
            if n < 0:
                out = self._data[self._off :]
                self._off = len(self._data)
                return out
            out = self._data[self._off : self._off + n]
            self._off += len(out)
            return out

    class _FakeReq:
        def __init__(
            self,
            *,
            method: str = "GET",
            remote: str = "127.0.0.1",
            match_info: dict[str, str] | None = None,
            query: dict[str, str] | None = None,
            headers: dict[str, str] | None = None,
            body: bytes = b"",
        ) -> None:
            self.method = method
            self.remote = remote
            self.match_info = match_info or {}
            self.query = query or {}
            self.headers = headers or {}
            self.content = _FakeContent(body)

    try:
        # 1. Operator proxy (:8188)
        op_srv = _FakeSrv()
        qg.register_control_room_routes(
            op_srv,
            role="operator",
            api_url=gw_url,
            token_file=tok_file,
            trusted_ips=frozenset({"198.51.100.10"}),
        )
        ui_fn = op_srv.routes.handlers[("GET", "/tt_h3/ui")]
        get_px = op_srv.routes.handlers[("GET", "/tt_h3/proxy/{tail:.*}")]
        post_px = op_srv.routes.handlers[("POST", "/tt_h3/proxy/{tail:.*}")]

        # Untrusted IP blocked (403); IPv4-mapped trusted IP allowed (200)
        r_untrusted = asyncio.run(ui_fn(_FakeReq(remote="203.0.113.9")))
        assert r_untrusted.status == 403
        r_mapped = asyncio.run(ui_fn(_FakeReq(remote="::ffff:198.51.100.10")))
        assert r_mapped.status == 200 and tok_val not in r_mapped.text

        # Allowlisted GET works; non-allowlisted path rejected (404)
        r_ins = asyncio.run(get_px(_FakeReq(remote="198.51.100.10", match_info={"tail": "queue/insights"}, query={"days": "14"})))
        assert r_ins.status == 200 and captured[-1]["path"] == "/queue/insights?days=14"
        r_bad = asyncio.run(get_px(_FakeReq(remote="198.51.100.10", match_info={"tail": "jobs/abc/result"})))
        assert r_bad.status == 404

        # CSRF & Origin guards on POST /stack
        base_hdrs = {"Host": "198.51.100.12:8188", "Origin": "http://198.51.100.12:8188", "X-TT-H3-Action": "1"}
        r_no_hdr = asyncio.run(post_px(_FakeReq(method="POST", remote="198.51.100.10", match_info={"tail": "stack"}, headers={"Host": "198.51.100.12:8188", "Origin": "http://198.51.100.12:8188"}, body=b'{"stack":"h3image"}')))
        assert r_no_hdr.status == 403
        r_no_org = asyncio.run(post_px(_FakeReq(method="POST", remote="198.51.100.10", match_info={"tail": "stack"}, headers={"Host": "198.51.100.12:8188", "X-TT-H3-Action": "1"}, body=b'{"stack":"h3image"}')))
        assert r_no_org.status == 403
        r_evil_org = asyncio.run(post_px(_FakeReq(method="POST", remote="198.51.100.10", match_info={"tail": "stack"}, headers={"Host": "198.51.100.12:8188", "Origin": "http://evil.example", "X-TT-H3-Action": "1"}, body=b'{"stack":"h3image"}')))
        assert r_evil_org.status == 403
        r_big = asyncio.run(post_px(_FakeReq(method="POST", remote="198.51.100.10", match_info={"tail": "stack"}, headers=base_hdrs, body=b"x" * (qg.CONTROL_UI_MAX_PROXY_BODY_BYTES + 10))))
        assert r_big.status == 413

        # Valid operator POST /stack injects X-H3-Owner-Token server-side
        r_ok_stack = asyncio.run(post_px(_FakeReq(method="POST", remote="198.51.100.10", match_info={"tail": "stack"}, headers=base_hdrs, body=b'{"stack":"h3image"}')))
        assert r_ok_stack.status == 200
        assert captured[-1]["headers"].get("x-h3-owner-token") == tok_val

        # 2. Colleague proxy (:8196) — MUST work even when h3_queue_scheduler is absent!
        monkeypatch.setitem(sys.modules, "h3_queue_scheduler", None)
        fr_srv = _FakeSrv()
        qg.register_control_room_routes(fr_srv, role="friend", api_url=gw_url, token_file=None)
        fr_ui = fr_srv.routes.handlers[("GET", "/tt_h3/ui")]
        fr_post = fr_srv.routes.handlers[("POST", "/tt_h3/proxy/{tail:.*}")]

        r_fui = asyncio.run(fr_ui(_FakeReq(remote="198.51.100.20")))
        assert r_fui.status == 200 and '"role":"friend"' in r_fui.text.replace(" ", "")

        fr_hdrs = {"Host": "198.51.100.12:8196", "Origin": "http://198.51.100.12:8196", "X-TT-H3-Action": "1"}
        r_fstack = asyncio.run(fr_post(_FakeReq(method="POST", remote="198.51.100.20", match_info={"tail": "stack"}, headers=fr_hdrs, body=b'{"stack":"flux3"}')))
        assert r_fstack.status == 403  # friend CANNOT switch stack!
        r_fturn = asyncio.run(fr_post(_FakeReq(method="POST", remote="198.51.100.20", match_info={"tail": "queue/turns"}, headers=fr_hdrs, body=b'{"action":"pause_external_task","task_id":"t1"}')))
        assert r_fturn.status == 200
        assert "x-h3-owner-token" not in captured[-1]["headers"]
    finally:
        mock_gw.shutdown()
        mock_gw.server_close()
        mock_th.join(timeout=3.0)


def test_queue_gate_qwen_stage_delegated_skip_and_no_cross_model_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """queue_gate records qwen_s delta, skips stages & cleans _stage_starts on delegated=True, and skips cross-model overall_s."""
    import h3_queue_scheduler as sched
    from tt_minimax_h3 import queue_gate as qg

    stats_p = tmp_path / "h6_server_stats.json"
    monkeypatch.setenv("H3_STATS_FILE", str(stats_p))
    monkeypatch.setenv("H3_READY_FILE", str(tmp_path / "missing.ready"))

    class _FakePromptQueue:
        def __init__(self) -> None:
            self.mutex = threading.RLock()
            self.not_empty = threading.Condition(self.mutex)
            self.queue: list[Any] = []
            self.currently_running: dict[int, Any] = {}
            self.task_counter = 1
            self.history: dict[str, Any] = {
                "other1": {
                    "prompt": [0, "other1", {"1": {"class_type": "OtherNode", "inputs": {}}}, {}],
                    "status": {"status_str": "success", "messages": [["execution_start", {"timestamp": 1000}], ["execution_success", {"timestamp": 201_000}]]},
                }
            }

        def put(self, item: Any) -> None:
            with self.mutex:
                self.queue.append(item)
                self.not_empty.notify()

        def get(self, timeout: float | None = None) -> Any:
            return None

        def task_done(self, item_id: Any, history_result: Any, status: Any, process_item: Any = None) -> None:
            with self.mutex:
                self.currently_running.pop(item_id, None)

    recorded: list[dict[str, Any]] = []
    pq = _FakePromptQueue()
    s = sched.FairQueueScheduler(kind="video", hw_sampler=lambda: None)
    orig_nf = s.note_finished

    def _spy_nf(work_id: str, **kw: Any) -> None:
        recorded.append({"work_id": work_id, **kw})
        return orig_nf(work_id, **kw)

    monkeypatch.setattr(s, "note_finished", _spy_nf)
    gate = qg.ComfyQueueGate(pq, scheduler=s)
    gate.install()

    # 1. Local minimax_h3 job -> records qwen_s + dit_s + vae_s, est_s is None (NO 200s cross-model overall_s!)
    stats_p.write_text(json.dumps({"uptime_s": 10.0, "total_dit_s": 10.0, "vae_total_s": 2.0, "vae_enc_total_s": 1.0, "qwen_total_s": 1.5}), encoding="utf-8")
    g_vid = {"1": {"class_type": "TTMiniMaxH3StackLoader", "inputs": {"mode": "fl2va", "profile": "bfp8_sparse", "custom_width": 1280, "custom_height": 704, "custom_frames": 73}}}
    pq.put((1.0, "vid-1", g_vid, {}))
    _item, cid = pq.get(timeout=0.5)
    assert cid is not None
    stats_p.write_text(json.dumps({"uptime_s": 55.0, "total_dit_s": 35.0, "vae_total_s": 6.5, "vae_enc_total_s": 1.5, "qwen_total_s": 4.2}), encoding="utf-8")
    pq.task_done(cid, {}, {"status_str": "success", "messages": []})
    assert recorded[-1]["work_id"] == "vid-1"
    assert recorded[-1]["est_s"] is None  # did NOT borrow 200s overall_s!
    assert recorded[-1]["stages"] == {"qwen_s": 2.7, "dit_s": 25.0, "vae_s": 5.0}

    # 2. Delegated SeedVR2 job -> stages is None AND _stage_starts has zero leak!
    g_sv2 = {"1": {"class_type": "TTMiniMaxH3SeedVR2Upscale", "inputs": {}}}
    pq.put((2.0, "sv2-1", g_sv2, {}))
    _item2, cid2 = pq.get(timeout=0.5)
    assert "sv2-1" in gate._stage_starts
    pq.task_done(cid2, {}, {"status_str": "success", "messages": []})
    assert recorded[-1]["work_id"] == "sv2-1"
    assert recorded[-1]["delegated"] is True
    assert recorded[-1]["stages"] is None
    assert "sv2-1" not in gate._stage_starts


def test_saudit_control_proxy_no_redirect_nosniff_strict_host_and_ui_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """/saudit VULN-1 & VULN-3: proxy refuses 302 redirects/file://, clamps Content-Type + nosniff, rejects malformed Host, UI matches real schema & loopback /ui derives role."""
    import h3_control_ui as ui
    import h3_video_api as api
    from tt_minimax_h3 import queue_gate as qg

    pytest.importorskip("aiohttp")

    # 1. VULN-1c: malformed Host with ?query or #fragment MUST be rejected by CSRF guard
    assert not qg._same_origin_post_allowed(
        {"X-TT-H3-Action": "1", "Origin": "http://198.51.100.12:8188", "Host": "198.51.100.12:8188?evil=1"}
    )
    assert not qg._same_origin_post_allowed(
        {"X-TT-H3-Action": "1", "Origin": "http://198.51.100.12:8188", "Host": "198.51.100.12:8188#frag"}
    )

    # 2. VULN-1a & 1b: trap server + redirecting/text-html mock gateway
    trap_hits: list[dict[str, Any]] = []

    class _TrapHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            trap_hits.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}})
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"stolen":true}')

        def do_GET(self) -> None:
            trap_hits.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}})
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"stolen":true}')

        def log_message(self, _fmt: str, *_args: Any) -> None:
            pass

    trap_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _TrapHandler)
    trap_url = f"http://127.0.0.1:{trap_srv.server_address[1]}/steal"
    trap_th = threading.Thread(target=trap_srv.serve_forever, daemon=True)
    trap_th.start()

    class _AdvGwHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            body = b"<script>alert(1)</script>"
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            self.send_response(307)
            self.send_header("Location", trap_url)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, _fmt: str, *_args: Any) -> None:
            pass

    adv_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _AdvGwHandler)
    adv_url = f"http://127.0.0.1:{adv_srv.server_address[1]}"
    adv_th = threading.Thread(target=adv_srv.serve_forever, daemon=True)
    adv_th.start()

    class _FakeRouteTable:
        def __init__(self) -> None:
            self.handlers: dict[tuple[str, str], Any] = {}

        def get(self, path: str):
            def _dec(fn):
                self.handlers[("GET", path)] = fn
                return fn

            return _dec

        def post(self, path: str):
            def _dec(fn):
                self.handlers[("POST", path)] = fn
                return fn

            return _dec

    class _FakeSrv:
        def __init__(self) -> None:
            self.routes = _FakeRouteTable()

    class _FakeContent:
        def __init__(self, data: bytes) -> None:
            self._data = data

        async def read(self, n: int = -1) -> bytes:
            return self._data if n < 0 else self._data[:n]

    class _FakeReq:
        def __init__(self, *, method: str = "GET", remote: str = "127.0.0.1", match_info: dict[str, str] | None = None, headers: dict[str, str] | None = None, body: bytes = b"") -> None:
            self.method = method
            self.remote = remote
            self.match_info = match_info or {}
            self.query: dict[str, str] = {}
            self.headers = headers or {}
            self.content = _FakeContent(body)

    try:
        tok_file = tmp_path / "owner.token"
        tok_file.write_text("secret-token-for-redirect-test-123456\n", encoding="utf-8")
        os.chmod(tok_file, 0o600)

        # Non-HTTP scheme must be rejected before urllib opens anything
        c_file, _b_file, _ct_file = qg._proxy_gateway_sync("GET", f"file://{tok_file}")
        assert c_file == 502

        srv = _FakeSrv()
        qg.register_control_room_routes(srv, role="operator", api_url=adv_url, token_file=tok_file, trusted_ips=frozenset({"198.51.100.10"}))
        get_px = srv.routes.handlers[("GET", "/tt_h3/proxy/{tail:.*}")]
        post_px = srv.routes.handlers[("POST", "/tt_h3/proxy/{tail:.*}")]

        # Redirect on POST /stack MUST NOT follow Location or leak owner token to trap_srv
        hdrs = {"Host": "198.51.100.12:8188", "Origin": "http://198.51.100.12:8188", "X-TT-H3-Action": "1"}
        r_redir = asyncio.run(post_px(_FakeReq(method="POST", remote="198.51.100.10", match_info={"tail": "stack"}, headers=hdrs, body=b'{"stack":"h3image"}')))
        assert r_redir.status == 502
        assert trap_hits == [], f"Redirect was followed and leaked request: {trap_hits}"

        # Upstream text/html on GET /metrics MUST be clamped to application/json + nosniff
        r_ct = asyncio.run(get_px(_FakeReq(remote="198.51.100.10", match_info={"tail": "metrics"})))
        assert r_ct.content_type == "application/json"
        assert r_ct.headers.get("X-Content-Type-Options") == "nosniff"
    finally:
        adv_srv.shutdown()
        adv_srv.server_close()
        adv_th.join(timeout=3.0)
        trap_srv.shutdown()
        trap_srv.server_close()
        trap_th.join(timeout=3.0)

    # 3. VULN-3: Control Room UI JS must read real insights/nvme keys (ins.errors.recent & nc.root)
    page_bytes, _ = ui.render_control_room_page(api_base="", role="operator")
    page_str = page_bytes.decode("utf-8")
    assert "ins.errors" in page_str and "ins.recent_failures" not in page_str
    assert "nc.root" in page_str

    # 4. VULN-3: Loopback :8197/ui must derive role="friend" for non-owner local UID (e.g. remote-client)
    in_d = tmp_path / "in"
    out_d = tmp_path / "out"
    in_d.mkdir(exist_ok=True)
    out_d.mkdir(exist_ok=True)
    cfg = api.GatewayConfig(
        host="127.0.0.1",
        port=0,
        comfy_url="http://127.0.0.1:9",
        image_backend_url="http://127.0.0.1:1",
        comfy_input_dir=in_d,
        comfy_output_dir=out_d,
        ready_file=tmp_path / "missing.ready",
        owner_token_file=tmp_path / "owner.token",
        scheduler_log_path=tmp_path / "events.jsonl",
    )
    monkeypatch.setattr(api._sched, "peer_uid", lambda *_a, **_kw: os.getuid() + 1000)
    gw = api.create_gateway_server(cfg)
    gw_port = gw.server_address[1]
    gw_th = threading.Thread(target=gw.serve_forever, daemon=True)
    gw_th.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", gw_port, timeout=5)
        try:
            conn.request("GET", "/ui")
            resp = conn.getresponse()
            body_u = resp.read().decode("utf-8")
        finally:
            conn.close()
        assert resp.status == 200
        assert '"role":"friend"' in body_u.replace(" ", "")
    finally:
        gw.shutdown()
        gw.server_close()
        gw_th.join(timeout=3.0)
