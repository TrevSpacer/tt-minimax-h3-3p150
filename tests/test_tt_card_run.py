# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Tests for generic P150 card task wrapper tt_card_run.py (A1)."""
from __future__ import annotations

import http.server
import json
from pathlib import Path
import sys
import threading

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tt_minimax_h3"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))


def test_tt_card_run_lifecycle_lock_refcnt_scheduler_and_restore(tmp_path: Path) -> None:
    import tt_card_run as cr  # noqa: E402

    events: list[tuple[str, dict]] = []
    hb_count = 0

    class _FakeGw(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            nonlocal hb_count
            n = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            events.append((self.path, body))
            reply = {"ok": True}
            if self.path.endswith("/heartbeat"):
                hb_count += 1
                reply["action"] = "continue"
            raw = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeGw)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    lock_p = tmp_path / "h3_stack.lock"
    cmds: list[list[str]] = []

    def _fake_cmd(argv: list[str]) -> tuple[int, str]:
        cmds.append(list(argv))
        if argv[:3] == ["systemctl", "--user", "is-active"]:
            return (0, "active") if argv[-1] == "h6-card-h3family.service" else (3, "inactive")
        return (0, "")

    try:
        rc = cr.run_card_task(
            [sys.executable, "-c", "print('hello-card-task')"],
            name="Custom Train",
            task_id="custom-1",
            tenant="operator",
            scheduler_url=f"http://127.0.0.1:{port}",
            lock_file=lock_p,
            refcnt_fn=lambda: 0,
            idle_check_fn=lambda: (True, ""),
            sys_cmd_fn=_fake_cmd,
            heartbeat_interval_s=0.1,
            sleep_fn=lambda _s: None,
        )
        assert rc == 0
        # Lock must be cleaned up on exit
        assert not lock_p.exists()
        # Stopped active h6-card-h3family before running and restored it on exit
        assert ["systemctl", "--user", "stop", "h6-card-h3family.service"] in cmds
        assert ["systemctl", "--user", "start", "h6-card-h3family.service"] in cmds
        assert any(path == "/scheduler/tasks/register" and b["name"] == "Custom Train" for path, b in events)
        assert any(path == "/scheduler/tasks/custom-1/state" and b["state"] == "done" for path, b in events)

        # Busy cards abort cleanly before locking or running child (unless force=True)
        cmds.clear()
        events.clear()
        rc_busy = cr.run_card_task(
            [sys.executable, "-c", "print('should-not-run')"],
            name="Blocked",
            task_id="blocked-1",
            scheduler_url=f"http://127.0.0.1:{port}",
            lock_file=lock_p,
            refcnt_fn=lambda: 0,
            idle_check_fn=lambda: (False, "video running"),
            sys_cmd_fn=_fake_cmd,
            sleep_fn=lambda _s: None,
        )
        assert rc_busy != 0
        assert not lock_p.exists()
        assert events == []

        # Non-zero child exit marks task failed and still restores stack & removes lock
        rc_fail = cr.run_card_task(
            [sys.executable, "-c", "import sys; sys.exit(7)"],
            name="Fail Job",
            task_id="fail-1",
            scheduler_url=f"http://127.0.0.1:{port}",
            lock_file=lock_p,
            refcnt_fn=lambda: 0,
            idle_check_fn=lambda: (True, ""),
            sys_cmd_fn=_fake_cmd,
            sleep_fn=lambda _s: None,
        )
        assert rc_fail == 7
        assert not lock_p.exists()
        assert any(path == "/scheduler/tasks/fail-1/state" and b["state"] == "failed" for path, b in events)
    finally:
        srv.shutdown()
        srv.server_close()


def test_wave_c_tt_card_run_source_model_early_validation_and_gateway_idle(tmp_path: Path) -> None:
    """Wave C: --source/--model forwarding, invalid tags exit 2 BEFORE lock/service handoff, gateway /queue waiting_images list idle check."""
    import tt_card_run as cr

    events: list[tuple[str, dict]] = []
    queue_resp: dict = {"now": None, "now_image": None, "waiting": [], "waiting_images": [{"work_id": "img1"}], "external_tasks": []}

    class _FakeGw(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = json.dumps(queue_resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n).decode("utf-8") if n else "{}"
            events.append((self.path, json.loads(raw)))
            body = json.dumps({"ok": True, "action": "continue"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeGw)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # 1. _default_idle_check probes gateway /queue and handles waiting_images as non-empty list without TypeError
        idle1, why1 = cr._default_idle_check(
            comfy_queue_url="http://127.0.0.1:1/api/queue",
            image_health_url="http://127.0.0.1:1/health",
            gateway_queue_url=f"http://127.0.0.1:{port}/queue",
        )
        assert idle1 is False and "image" in why1.lower() or "queue" in why1.lower()

        queue_resp["waiting_images"] = []
        queue_resp["external_tasks"] = [{"task_id": "t1", "state": "running"}]
        idle2, _ = cr._default_idle_check(
            comfy_queue_url="http://127.0.0.1:1/api/queue",
            image_health_url="http://127.0.0.1:1/health",
            gateway_queue_url=f"http://127.0.0.1:{port}/queue",
        )
        assert idle2 is False

        queue_resp["external_tasks"] = []
        idle3, _ = cr._default_idle_check(
            comfy_queue_url="http://127.0.0.1:1/api/queue",
            image_health_url="http://127.0.0.1:1/health",
            gateway_queue_url=f"http://127.0.0.1:{port}/queue",
        )
        assert idle3 is True

        # 2. Invalid --model exits 2 via main() BEFORE touching lock or services
        rc_bad = cr.main(["--name", "Bad", "--model", "bad model!", "--", sys.executable, "-c", "pass"])
        assert rc_bad == 2

        sys_called: list[list[str]] = []
        idle_called = [0]
        lock_p = tmp_path / "never.lock"
        try:
            cr.run_card_task(
                [sys.executable, "-c", "pass"],
                name="Bad",
                source="bad source!",
                lock_file=lock_p,
                idle_check_fn=lambda: (idle_called.__setitem__(0, idle_called[0] + 1) or (True, "")),
                sys_cmd_fn=lambda argv: (sys_called.append(list(argv)) or (0, "active")),
            )
            raise AssertionError("expected BadSchedulerInputError")
        except cr.sched.BadSchedulerInputError:
            pass
        assert idle_called[0] == 0 and sys_called == [] and not lock_p.exists()

        # 3. Valid --source & --model forwarded on register
        rc_ok = cr.run_card_task(
            [sys.executable, "-c", "pass"],
            name="Custom Train",
            task_id="custom-1",
            source="my-trainer",
            model="custom_model_v2",
            scheduler_url=f"http://127.0.0.1:{port}",
            lock_file=tmp_path / "ok.lock",
            refcnt_fn=lambda: 0,
            idle_check_fn=lambda: (True, ""),
            sys_cmd_fn=lambda _a: (0, "inactive"),
            sleep_fn=lambda _s: None,
        )
        assert rc_ok == 0
        reg = [b for p, b in events if p == "/scheduler/tasks/register"]
        assert len(reg) == 1 and reg[0]["source"] == "my-trainer" and reg[0]["model"] == "custom_model_v2"
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3.0)


def test_saudit_vuln4_tt_card_run_idle_check_fails_closed_on_timeout() -> None:
    """/saudit VULN-4: tt_card_run._default_idle_check must fail closed on stalled/5xx probe (only ConnectionRefusedError fails open)."""
    import socket
    import tt_card_run as cr

    srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_sock.bind(("127.0.0.1", 0))
    srv_sock.listen(1)
    stall_port = srv_sock.getsockname()[1]
    orig_to = cr.IDLE_PROBE_TIMEOUT_S
    cr.IDLE_PROBE_TIMEOUT_S = 0.2
    try:
        idle, why = cr._default_idle_check(
            comfy_queue_url="http://127.0.0.1:1/api/queue",
            image_health_url="http://127.0.0.1:1/health",
            gateway_queue_url=f"http://127.0.0.1:{stall_port}/queue",
        )
        assert idle is False and why, f"VULN-4: stalled probe returned idle: {(idle, why)}"
    finally:
        cr.IDLE_PROBE_TIMEOUT_S = orig_to
        srv_sock.close()

