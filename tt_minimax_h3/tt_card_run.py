#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Generic Tenstorrent P150 card task wrapper backed by h3_queue_scheduler.

Usage:
    tt-card-run --name "My AI Training" [--resumable] [--force] [--no-restore-stack] -- <command ...>

Handles idle guard, h3_stack.lock, clean inference service stop + refcnt==0 drain,
live registration/heartbeat in the shared Card Queue UI & Insights archive, clean signal
forwarding (never SIGKILL), and automatic lock cleanup + inference stack restore on exit.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
from typing import Callable, Sequence
import urllib.error
import urllib.request

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import h3_queue_scheduler as sched  # noqa: E402

DEFAULT_SCHEDULER_URL = "http://127.0.0.1:8197"
DEFAULT_COMFY_QUEUE_URL = "http://127.0.0.1:8188/api/queue"
DEFAULT_IMAGE_HEALTH_URL = "http://127.0.0.1:8199/health"
DEFAULT_SOURCE = "external-ai"
DEFAULT_HEARTBEAT_S = 15.0
IDLE_PROBE_TIMEOUT_S = 3.0
SYSTEMCTL_TIMEOUT_S = 120.0
REFCNT_DRAIN_TIMEOUT_S = 60.0
SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
LOCK_FILE_MODE = 0o644


def _default_sys_cmd(argv: Sequence[str]) -> tuple[int, str]:
    try:
        done = subprocess.run(list(argv), capture_output=True, text=True, timeout=SYSTEMCTL_TIMEOUT_S, check=False)
        return int(done.returncode), (done.stdout or "").strip()
    except (OSError, subprocess.TimeoutExpired):
        return 1, ""


def _is_conn_refused(exc: BaseException) -> bool:
    cur: BaseException | None = exc
    seen: set[int] = set()
    while isinstance(cur, BaseException) and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, ConnectionRefusedError):
            return True
        rsn = getattr(cur, "reason", None)
        if isinstance(rsn, BaseException):
            cur = rsn
        else:
            cur = cur.__cause__ or cur.__context__
    return False


def _default_idle_check(
    comfy_queue_url: str = DEFAULT_COMFY_QUEUE_URL,
    image_health_url: str = DEFAULT_IMAGE_HEALTH_URL,
    gateway_queue_url: str | None = None,
) -> tuple[bool, str]:
    probes: list[tuple[str, str]] = [(comfy_queue_url, "comfy"), (image_health_url, "image")]
    if gateway_queue_url:
        probes.append((gateway_queue_url, "gateway"))
    for url, kind in probes:
        try:
            with urllib.request.urlopen(url, timeout=IDLE_PROBE_TIMEOUT_S) as r:
                obj = json.loads(r.read().decode("utf-8"))
        except Exception as exc:
            if _is_conn_refused(exc):
                continue
            return False, f"Idle probe failed ({kind}): {exc}"
        if not isinstance(obj, dict):
            return False, f"Idle probe returned non-object ({kind})"
        if kind == "comfy":
            if obj.get("queue_running") or obj.get("queue_pending"):
                return False, "ComfyUI queue is busy"
        elif kind == "image":
            if obj.get("busy") or int(obj.get("queue_depth") or 0) > 0:
                return False, "Image backend is busy"
        elif kind == "gateway":
            wi = obj.get("waiting_images")
            wi_busy = (
                bool(wi)
                if isinstance(wi, (list, tuple))
                else (isinstance(wi, (int, float)) and not isinstance(wi, bool) and int(wi) > 0)
            )
            wi_tot = obj.get("waiting_images_total")
            wi_tot_busy = isinstance(wi_tot, (int, float)) and not isinstance(wi_tot, bool) and int(wi_tot) > 0
            if (
                obj.get("now")
                or obj.get("now_image")
                or obj.get("waiting")
                or wi_busy
                or wi_tot_busy
                or obj.get("external_tasks")
            ):
                return False, "Card queue gateway reports active/queued work"
    return True, ""


def _fmt_elapsed(secs: float) -> str:
    n = max(0, int(secs))
    if n < 60:
        return f"{n}s"
    m, s = divmod(n, 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m"


def _make_task_id(name: str) -> str:
    slug = SAFE_ID_RE.sub("-", name.strip().lower()).strip("-")[:28] or "card-task"
    return f"task-{slug}-{os.getpid()}"


def _write_lock_atomic(lock_file: Path, reason: str) -> None:
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {
            "locked": True,
            "reason": reason,
            "locked_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "pid": os.getpid(),
        },
        indent=2,
    ) + "\n"
    tmp = lock_file.parent / f".{lock_file.name}.tmp_{os.getpid()}"
    tmp.write_text(payload, encoding="utf-8")
    os.chmod(tmp, LOCK_FILE_MODE)
    os.replace(tmp, lock_file)


def run_card_task(
    command: Sequence[str],
    *,
    name: str,
    task_id: str | None = None,
    tenant: str = sched.OPERATOR,
    source: str = DEFAULT_SOURCE,
    model: str | None = None,
    resumable: bool = False,
    force: bool = False,
    no_handoff: bool = False,
    restore_stack: bool = True,
    scheduler_url: str = DEFAULT_SCHEDULER_URL,
    lock_file: Path = sched.DEFAULT_STACK_LOCK_PATH,
    refcnt_fn: Callable[[], int | None] = sched.read_tt_refcnt,
    idle_check_fn: Callable[[], tuple[bool, str]] | None = None,
    sys_cmd_fn: Callable[[Sequence[str]], tuple[int, str]] | None = None,
    heartbeat_interval_s: float = DEFAULT_HEARTBEAT_S,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    if not command:
        print("tt-card-run: missing command after --", file=sys.stderr)
        return 2
    tid = task_id or _make_task_id(name)
    # Construct SchedulerTaskClient (pure tag validation) BEFORE idle/lock/service handoff
    cli = sched.SchedulerTaskClient(
        scheduler_url,
        task_id=tid,
        name=name,
        tenant=tenant,
        source=source,
        model=model,
        resumable=resumable,
    )
    gw_q_url = f"{scheduler_url.rstrip('/')}/queue"
    idle_fn = idle_check_fn or (lambda: _default_idle_check(gateway_queue_url=gw_q_url))
    sys_fn = sys_cmd_fn or _default_sys_cmd

    if not force:
        is_idle, why = idle_fn()
        if not is_idle:
            print(f"tt-card-run: refusing to start — {why} (pass --force to override)", file=sys.stderr)
            return 1

    lock_reason = SAFE_ID_RE.sub("-", name.strip().lower()).strip("-")[:60] or tid
    lock_owned = False
    stopped_units: list[str] = []

    if not no_handoff:
        for unit in sched.STACK_SERVICE_UNITS.values():
            rc_act, out_act = sys_fn(["systemctl", "--user", "is-active", unit])
            if rc_act == 0 and out_act == "active":
                stopped_units.append(unit)
        _write_lock_atomic(lock_file, lock_reason)
        lock_owned = True
        for unit in stopped_units:
            sys_fn(["systemctl", "--user", "stop", unit])
        if stopped_units and not sched.wait_tt_refcnt_zero(
            timeout_s=REFCNT_DRAIN_TIMEOUT_S,
            refcnt_fn=refcnt_fn,
            sleep_fn=sleep_fn,
        ):
            print("tt-card-run: timed out waiting for tenstorrent refcnt == 0", file=sys.stderr)
            lock_file.unlink(missing_ok=True)
            for unit in stopped_units:
                sys_fn(["systemctl", "--user", "start", unit])
            return 1

    cli.register(progress="starting")
    stop_hb = threading.Event()
    t0 = time.monotonic()
    proc: subprocess.Popen[bytes] | None = None
    rc = 1

    def _hb_loop() -> None:
        while not stop_hb.wait(max(0.05, float(heartbeat_interval_s))):
            hb = cli.heartbeat(progress=f"running ({_fmt_elapsed(time.monotonic() - t0)})")
            if resumable and hb.get("action") == "pause" and proc is not None and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGUSR1)
                except OSError:
                    pass

    hb_th = threading.Thread(target=_hb_loop, name="tt-card-run-hb", daemon=True)
    hb_th.start()

    prev_handlers: dict[int, object] = {}
    if threading.current_thread() is threading.main_thread():
        def _fwd(signum: int, _frame: object) -> None:
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signum)
                except OSError:
                    pass

        for sig in (signal.SIGINT, signal.SIGTERM):
            prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _fwd)

    try:
        proc = subprocess.Popen(list(command), start_new_session=True)
        rc = int(proc.wait())
    except OSError as exc:
        print(f"tt-card-run: failed to launch command: {exc}", file=sys.stderr)
        rc = 127
    finally:
        stop_hb.set()
        hb_th.join(timeout=2.0)
        for sig, old_h in prev_handlers.items():
            signal.signal(sig, old_h)  # type: ignore[arg-type]
        elapsed = _fmt_elapsed(time.monotonic() - t0)
        cli.set_state("done" if rc == 0 else "failed", progress=f"rc={rc} ({elapsed})")
        if lock_owned:
            lock_file.unlink(missing_ok=True)
        if restore_stack and stopped_units:
            sched.wait_tt_refcnt_zero(timeout_s=REFCNT_DRAIN_TIMEOUT_S, refcnt_fn=refcnt_fn, sleep_fn=sleep_fn)
            for unit in stopped_units:
                sys_fn(["systemctl", "--user", "start", unit])
    return rc


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run any P150 card workload registered with the Card Queue scheduler.")
    parser.add_argument("--name", required=True, help="Human-readable task name shown in Card Queue UI & Insights")
    parser.add_argument("--task-id", default=None, help="Optional stable task identifier")
    parser.add_argument("--tenant", default=sched.OPERATOR, help="Owner tenant tag (default: operator)")
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="Source tag recorded in scheduler/archive")
    parser.add_argument("--model", default=None, help="Canonical model name recorded in scheduler/archive")
    parser.add_argument("--resumable", action="store_true", help="Mark task resumable and forward SIGUSR1 on pause")
    parser.add_argument("--force", action="store_true", help="Skip idle check on ComfyUI & image backend")
    parser.add_argument("--no-handoff", action="store_true", help="Do not touch h3_stack.lock or inference services")
    parser.add_argument("--no-restore-stack", action="store_true", help="Do not restart inference service on exit")
    parser.add_argument("--scheduler-url", default=DEFAULT_SCHEDULER_URL, help="Scheduler gateway base URL")
    parser.add_argument("--heartbeat-s", type=float, default=DEFAULT_HEARTBEAT_S, help="Heartbeat interval in seconds")
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to execute (prefix with --)")
    args = parser.parse_args(list(argv) if argv is not None else None)
    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    try:
        return run_card_task(
            cmd,
            name=args.name,
            task_id=args.task_id,
            tenant=args.tenant,
            source=args.source,
            model=args.model,
            resumable=args.resumable,
            force=args.force,
            no_handoff=args.no_handoff,
            restore_stack=not args.no_restore_stack,
            scheduler_url=args.scheduler_url,
            heartbeat_interval_s=args.heartbeat_s,
        )
    except sched.BadSchedulerInputError as exc:
        print(f"tt-card-run: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
