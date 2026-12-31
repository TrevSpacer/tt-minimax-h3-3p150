# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Fail-open ComfyUI PromptQueue fair-scheduler & priority-hold gate for tt_minimax_h3."""

from __future__ import annotations

import asyncio
import atexit
import copy
import heapq
import ipaddress
import json
import os
from pathlib import Path
import stat
import sys
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request

OWNER_TOKEN_HEADER = "X-H3-Owner-Token"
DEFAULT_OWNER_TOKEN_FILE = Path.home() / ".config" / "h3-video-api" / "owner.token"
MAX_OWNER_TOKEN_BYTES = 256
MIN_OWNER_TOKEN_CHARS = 16
OWNER_FORBIDDEN_MODE_MASK = 0o077
HISTORY_LIMIT_DEFAULT = 60
WAKE_MIN_S = 0.02
MAX_BODY_BYTES = 16384
COMFY_ITEM_GRAPH_IDX = 2
COMFY_ITEM_MIN_GRAPH_LEN = 3

CONTROL_UI_ACTION_HEADER = "X-TT-H3-Action"
CONTROL_UI_MAX_PROXY_BODY_BYTES = 16384
CONTROL_UI_MAX_PROXY_RESP_BYTES = 2 * 1024 * 1024
CONTROL_UI_PROXY_TIMEOUT_S = 10.0
CONTROL_UI_STACK_TIMEOUT_S = 120.0
DEFAULT_GATEWAY_URL = "http://127.0.0.1:8197"
CONTROL_UI_PROXY_GET_ROUTES = frozenset({"health", "metrics", "queue", "queue/insights", "stack", "v1/loras", "scheduler/tasks"})
CONTROL_UI_PROXY_POST_OPERATOR_ROUTES = frozenset({"queue/turns", "stack"})
CONTROL_UI_PROXY_POST_FRIEND_ROUTES = frozenset({"queue/turns"})
CONTROL_UI_ALLOWED_PROXY_CTYPES = frozenset({"application/json", "text/plain"})
CONTROL_UI_MIN_INSIGHTS_DAYS = 1
CONTROL_UI_MAX_INSIGHTS_DAYS = 90
HTTP_PORT_DEFAULT = 80
HTTPS_PORT_DEFAULT = 443
HTTP_OK = 200
HTTP_REDIRECT_MIN = 300
HTTP_REDIRECT_MAX = 399
HTTP_BAD_REQUEST = 400
HTTP_FORBIDDEN = 403
HTTP_NOT_FOUND = 404
HTTP_PAYLOAD_TOO_LARGE = 413
HTTP_BAD_GATEWAY = 502
HTTP_SERVICE_UNAVAILABLE = 503


def _import_scheduler():
    here = Path(__file__).resolve().parent
    for cand in (here, here.parent, here.parent.parent / "tt_minimax_h3"):
        c_str = str(cand)
        if cand.is_dir() and c_str not in sys.path:
            sys.path.insert(0, c_str)
    import h3_queue_scheduler as sched  # type: ignore[import-not-found]

    return sched


def verify_owner_token(token_file: Path, presented: str | None) -> bool:
    """Constant-time verification of X-H3-Owner-Token against a strict 0o600 regular file."""
    return bool(_import_scheduler().verify_owner_token(token_file, presented))


class ComfyQueueGate:
    """Wraps ComfyUI PromptQueue.{put,get,task_done} with FairQueueScheduler without modifying ComfyUI."""

    def __init__(
        self,
        prompt_queue: Any,
        *,
        scheduler: Any,
        loop: Any = None,
    ) -> None:
        self._q = prompt_queue
        self._sched = scheduler
        self._loop = loop
        self._sched_mod = _import_scheduler()
        self._timer_lock = threading.Lock()
        self._pending_handle: Any = None
        self._pending_timer: threading.Timer | None = None
        self._pending_wake_at: float | None = None
        self._orig_put = prompt_queue.put
        self._orig_get = prompt_queue.get
        self._orig_task_done = prompt_queue.task_done
        self._installed = False
        self._stage_starts: dict[str, dict[str, float]] = {}

    @property
    def scheduler(self) -> Any:
        return self._sched

    def _item_to_work(self, item: Any) -> Any:
        s = self._sched_mod
        num = float(item[0]) if len(item) >= 1 else 0.0
        pid = str(item[1]) if len(item) >= 2 else ""
        graph = item[2] if len(item) >= 3 and isinstance(item[2], dict) else {}
        extra = item[3] if len(item) >= 4 and isinstance(item[3], dict) else {}
        raw_t = extra.get(s.H3_TENANT_KEY)
        tenant = str(raw_t).strip() if isinstance(raw_t, str) and s.SAFE_TAG_RE.match(raw_t.strip()) else s.OPERATOR
        raw_b = extra.get(s.H3_BATCH_KEY)
        batch_id = str(raw_b).strip() if isinstance(raw_b, str) and s.SAFE_TAG_RE.match(raw_b.strip()) else s.extract_graph_batch_id(graph)
        raw_g = extra.get(s.H3_ATOMIC_GROUP_KEY)
        atomic_group = str(raw_g).strip() if isinstance(raw_g, str) and s.SAFE_TAG_RE.match(raw_g.strip()) else None
        resumable = bool(extra.get(s.H3_RESUMABLE_KEY, False))
        ct = extra.get("create_time")
        created_ms = int(ct) if isinstance(ct, (int, float)) and not isinstance(ct, bool) else None
        raw_src = extra.get(s.H3_SOURCE_KEY)
        source = str(raw_src).strip() if isinstance(raw_src, str) and s.SAFE_TAG_RE.match(raw_src.strip()) else "comfy-ui"
        raw_sum = extra.get(s.H3_SUMMARY_KEY)
        raw_prev = extra.get(s.H3_PROMPT_PREVIEW_KEY)
        g_sum, g_prev = s.extract_graph_task_info(graph)
        summary = s.clean_text(raw_sum, s.MAX_SUMMARY_CHARS) or g_sum
        prompt_preview = s.clean_text(raw_prev, s.MAX_PROMPT_PREVIEW_CHARS) or g_prev
        return s.QueuedWork(
            work_id=pid,
            kind="video",
            tenant=tenant,
            batch_id=batch_id,
            seq=self._sched.seq_for(pid),
            priority_num=num,
            atomic_group=atomic_group,
            resumable=resumable,
            created_ms=created_ms,
            source=source,
            summary=summary,
            prompt_preview=prompt_preview,
        )

    def wake_worker(self) -> None:
        with self._timer_lock:
            old_t = self._pending_timer
            old_h = self._pending_handle
            self._pending_wake_at = None
            self._pending_timer = None
            self._pending_handle = None
        if old_t is not None:
            try:
                old_t.cancel()
            except Exception:
                pass
        if old_h is not None:
            try:
                if self._loop is not None:
                    self._loop.call_soon_threadsafe(old_h.cancel)
                else:
                    old_h.cancel()
            except Exception:
                pass
        with self._q.not_empty:
            self._q.not_empty.notify_all()
        cb = getattr(self._q, "on_change", None)
        if callable(cb):
            try:
                cb()
            except Exception:
                pass

    def _schedule_wake(self, delay_s: float) -> None:
        d = max(WAKE_MIN_S, float(delay_s))
        target_at = time.monotonic() + d
        with self._timer_lock:
            if self._pending_wake_at is not None and self._pending_wake_at <= target_at:
                return
            if self._pending_timer is not None:
                self._pending_timer.cancel()
                self._pending_timer = None
            self._pending_wake_at = target_at
            if self._loop is not None:
                try:
                    def _arm() -> None:
                        with self._timer_lock:
                            if self._pending_wake_at is None or target_at > self._pending_wake_at:
                                return
                            if self._pending_handle is not None:
                                try:
                                    self._pending_handle.cancel()
                                except Exception:
                                    pass
                            rem_d = max(WAKE_MIN_S, target_at - time.monotonic())
                            self._pending_handle = self._loop.call_later(rem_d, self.wake_worker)

                    self._loop.call_soon_threadsafe(_arm)
                    return
                except Exception:
                    pass
            elif self._pending_handle is not None:
                try:
                    self._pending_handle.cancel()
                except Exception:
                    pass
                self._pending_handle = None
            t = threading.Timer(d, self.wake_worker)
            t.daemon = True
            self._pending_timer = t
            t.start()

    def install(self) -> None:
        if self._installed:
            return
        q = self._q

        def _wrapped_put(item: Any) -> Any:
            try:
                w = self._item_to_work(item)
                graph = item[2] if len(item) >= 3 and isinstance(item[2], dict) else {}
                self._sched.note_enqueued(
                    w.work_id,
                    tenant=w.tenant,
                    batch_id=w.batch_id,
                    priority_num=w.priority_num,
                    atomic_group=w.atomic_group,
                    resumable=w.resumable,
                    queue_depth=len(q.queue) + 1,
                    source=w.source,
                    summary=w.summary,
                    prompt_preview=w.prompt_preview,
                    created_ms=w.created_ms,
                    recipe=self._sched_mod.extract_graph_recipe(graph),
                )
            except Exception as exc:
                print(f"[tt-queue-gate] WARN note_enqueued failed ({exc}); continuing", flush=True)
            return self._orig_put(item)

        def _wrapped_get(timeout: float | None = None) -> Any:
            deadline = None if timeout is None else (time.monotonic() + float(timeout))
            fail_open = False
            with q.not_empty:
                while True:
                    try:
                        pending_items = list(q.queue)
                        running_items = list(q.currently_running.values())
                        pending_w = [self._item_to_work(it) for it in pending_items]
                        running_w = [self._item_to_work(it) for it in running_items]
                        chosen, wake_s = self._sched.pick_next(pending_w, running_w)
                    except Exception as exc:
                        print(f"[tt-queue-gate] WARN pick_next failed open ({exc}); using native get", flush=True)
                        fail_open = True
                        break
                    if chosen is not None:
                        idx = next((k for k, it in enumerate(q.queue) if len(it) >= 2 and str(it[1]) == chosen.work_id), None)
                        if idx is not None:
                            item = q.queue.pop(idx)
                            heapq.heapify(q.queue)
                            i = q.task_counter
                            q.currently_running[i] = copy.deepcopy(item)
                            q.task_counter += 1
                            try:
                                st0 = self._sched_mod.read_h6_stage_counters()
                                if st0 is not None:
                                    self._stage_starts[chosen.work_id] = st0
                            except Exception:
                                pass
                            srv = getattr(q, "server", None)
                            if srv is not None and hasattr(srv, "queue_updated"):
                                srv.queue_updated()
                            return (item, i)
                    if timeout is not None:
                        if float(timeout) <= 0.0:
                            return None
                        rem = (deadline - time.monotonic()) if deadline is not None else 0.0
                        if rem <= 0.0:
                            return None
                        if wake_s is not None:
                            self._schedule_wake(wake_s)
                        wait_for = min(rem, wake_s) if wake_s is not None else rem
                        q.not_empty.wait(timeout=wait_for)
                    else:
                        if wake_s is not None:
                            self._schedule_wake(wake_s)
                        q.not_empty.wait(timeout=wake_s)
            if fail_open:
                rem_t = None if deadline is None else max(0.0, deadline - time.monotonic())
                return self._orig_get(timeout=rem_t)
            return None

        def _wrapped_task_done(item_id: Any, history_result: Any, status: Any, process_item: Any = None) -> Any:
            pid: str | None = None
            graph: dict[str, Any] | None = None
            hist_snap: Any = None
            with q.mutex:
                cur = q.currently_running.get(item_id)
                if cur is not None and len(cur) >= COMFY_ITEM_GRAPH_IDX:
                    pid = str(cur[1])
                    if len(cur) >= COMFY_ITEM_MIN_GRAPH_LEN and isinstance(cur[COMFY_ITEM_GRAPH_IDX], dict):
                        graph = cur[COMFY_ITEM_GRAPH_IDX]
            est_s: float | None = None
            recipe_done = self._sched_mod.extract_graph_recipe(graph) if graph is not None else {}
            if pid:
                with q.mutex:
                    if hasattr(q, "get_history"):
                        hist_snap = q.get_history(max_items=HISTORY_LIMIT_DEFAULT)
                    else:
                        hist_snap = dict(getattr(q, "history", {}))
                try:
                    if isinstance(hist_snap, dict) and pid in hist_snap:
                        hist_snap = {k: v for k, v in hist_snap.items() if k != pid}
                    if hist_snap:
                        by_key, overall_s, _ = self._sched_mod.run_seconds(hist_snap)
                        if graph is not None:
                            est_s = by_key.get(self._sched_mod.settings_key(graph))
                        if est_s is None and recipe_done:
                            est_s = self._sched.estimate_for_recipe(recipe_done)
                        if est_s is None and not recipe_done.get("model"):
                            est_s = overall_s
                    elif recipe_done:
                        est_s = self._sched.estimate_for_recipe(recipe_done)
                except Exception:
                    est_s = None
            res = self._orig_task_done(item_id, history_result, status, process_item=process_item)
            if pid:
                st_str = getattr(status, "status_str", None) or (status.get("status_str") if isinstance(status, dict) else "success")
                err_msg: str | None = None
                st_msgs = getattr(status, "messages", None)
                if st_msgs is None and isinstance(status, dict):
                    st_msgs = status.get("messages")
                if isinstance(st_msgs, (list, tuple)):
                    for m in st_msgs:
                        if isinstance(m, (list, tuple)) and len(m) >= 2 and str(m[0]) == "execution_error" and isinstance(m[1], dict):
                            md = m[1]
                            nt = str(md.get("node_type") or "").strip()
                            et = str(md.get("exception_type") or "").strip()
                            em = str(md.get("exception_message") or "").strip()
                            parts = [x for x in (nt, et, em) if x]
                            if parts:
                                err_msg = ": ".join(parts)
                                break
                deleg = bool(self._sched_mod.classify_graph(graph).get("delegated")) if graph is not None else False
                st_start = self._stage_starts.pop(pid, None)
                stages_d: dict[str, float] | None = None
                if not deleg and st_start is not None:
                    try:
                        st_end = self._sched_mod.read_h6_stage_counters()
                        if st_end is not None and st_end.get("uptime_s", 0.0) >= st_start.get("uptime_s", 0.0):
                            qwen_d = max(0.0, float(st_end.get("qwen_total_s", 0.0)) - float(st_start.get("qwen_total_s", 0.0)))
                            dit_d = max(0.0, float(st_end.get("total_dit_s", 0.0)) - float(st_start.get("total_dit_s", 0.0)))
                            vae_d = max(
                                0.0,
                                (float(st_end.get("vae_total_s", 0.0)) + float(st_end.get("vae_enc_total_s", 0.0)))
                                - (float(st_start.get("vae_total_s", 0.0)) + float(st_start.get("vae_enc_total_s", 0.0))),
                            )
                            if qwen_d > 0.0 or dit_d > 0.0 or vae_d > 0.0:
                                stages_d = {}
                                if qwen_d > 0.0:
                                    stages_d["qwen_s"] = round(qwen_d, 1)
                                if dit_d > 0.0:
                                    stages_d["dit_s"] = round(dit_d, 1)
                                if vae_d > 0.0:
                                    stages_d["vae_s"] = round(vae_d, 1)
                    except Exception:
                        stages_d = None
                dram_mib: float | None = None
                try:
                    dram_mib = self._sched_mod.read_ready_dram_free_mib()
                except Exception:
                    dram_mib = None
                try:
                    self._sched.note_finished(
                        pid,
                        status=str(st_str or "success"),
                        est_s=est_s,
                        error=err_msg,
                        stages=stages_d,
                        dram_free_mib=dram_mib,
                        delegated=deleg,
                    )
                except Exception as exc:
                    print(f"[h3-queue-gate] WARN: note_finished({pid}) failed: {exc}", flush=True)
            return res

        orig_del = getattr(q, "delete_queue_item", None)
        self._orig_delete_queue_item = orig_del if callable(orig_del) else None
        if callable(orig_del):
            def _wrapped_delete_queue_item(function: Any) -> Any:
                removed_ids: list[str] = []
                with q.mutex:
                    for it in list(q.queue):
                        try:
                            if len(it) >= 2 and function(it):
                                removed_ids.append(str(it[1]))
                        except Exception:
                            pass
                res = orig_del(function)
                for pid_r in removed_ids:
                    try:
                        self._sched.note_finished(pid_r, status="cancelled")
                    except Exception:
                        pass
                return res
            q.delete_queue_item = _wrapped_delete_queue_item

        orig_wipe = getattr(q, "wipe_queue", None)
        if callable(orig_wipe):
            def _wrapped_wipe_queue() -> Any:
                with q.mutex:
                    wiped_ids = [str(it[1]) for it in list(q.queue) if len(it) >= 2]
                res = orig_wipe()
                for pid_w in wiped_ids:
                    try:
                        self._sched.note_finished(pid_w, status="cancelled")
                    except Exception:
                        pass
                return res
            q.wipe_queue = _wrapped_wipe_queue

        q.put = _wrapped_put
        q.get = _wrapped_get
        q.task_done = _wrapped_task_done
        self._installed = True

    def snapshot(self, *, history_limit: int = HISTORY_LIMIT_DEFAULT) -> dict[str, Any]:
        q = self._q
        with q.mutex:
            running_items = list(q.currently_running.values())
            pending_items = list(q.queue)
            if hasattr(q, "get_history"):
                hist = q.get_history(max_items=history_limit)
            else:
                hist = dict(getattr(q, "history", {}))
        running_w = [self._item_to_work(it) for it in running_items]
        pending_w = [self._item_to_work(it) for it in pending_items]
        graphs = {str(it[1]): it[2] for it in running_items + pending_items if len(it) >= 3}
        ctimes = {
            str(it[1]): int(it[3]["create_time"])
            for it in running_items + pending_items
            if len(it) >= 4 and isinstance(it[3], dict) and isinstance(it[3].get("create_time"), (int, float))
        }
        now_ms = int(self._sched._wall_ms())
        view = self._sched.view(
            pending_w,
            running_w,
            hist,
            now_ms,
            graphs_by_id=graphs,
            create_times_by_id=ctimes,
        )
        view["ok"] = True
        view["gate_active"] = bool(self._installed)
        return view

    def cancel_if_present(self, prompt_id: str, *, actor: str, allowed_tenant: str | None = None) -> dict[str, Any]:
        """Check live presence before cancelling: delete if pending, targeted interrupt if running, never blind."""
        s = self._sched_mod
        pid = s.validate_tag(prompt_id, "work_id", required=True)
        act = s.validate_tag(actor, "actor", required=True)
        assert pid is not None and act is not None
        q = self._q
        outcome = "already_absent"
        with q.mutex:
            for it in list(q.queue):
                if len(it) >= 2 and str(it[1]) == pid:
                    w = self._item_to_work(it)
                    if allowed_tenant is not None and w.tenant != allowed_tenant:
                        raise s.SchedulerError("Cannot cancel another user's job")
                    del_fn = getattr(self, "_orig_delete_queue_item", None) or q.delete_queue_item
                    del_res = del_fn(lambda a: len(a) >= 2 and str(a[1]) == pid)
                    still_present = any(len(x) >= 2 and str(x[1]) == pid for x in list(q.queue))
                    if del_res is True or not still_present:
                        outcome = "deleted_pending"
                    break
            else:
                for it in list(q.currently_running.values()):
                    if len(it) >= 2 and str(it[1]) == pid:
                        w = self._item_to_work(it)
                        if allowed_tenant is not None and w.tenant != allowed_tenant:
                            raise s.SchedulerError("Cannot cancel another user's job")
                        if not w.resumable:
                            raise s.SchedulerError("Cannot stop a non-resumable render in progress; waiting for it to finish")
                        if hasattr(q, "interrupt_if_running"):
                            if q.interrupt_if_running(pid):
                                outcome = "interrupted_running"
                        else:
                            interrupted = False
                            for mod_name, fn_name in (
                                ("comfy.model_management", "interrupt_current_processing"),
                                ("nodes", "interrupt_processing"),
                            ):
                                try:
                                    mod = __import__(mod_name, fromlist=[fn_name])
                                    fn = getattr(mod, fn_name, None)
                                    if callable(fn):
                                        fn(True)
                                        interrupted = True
                                        break
                                except Exception:
                                    continue
                            if interrupted:
                                outcome = "interrupted_running"
                        break
        if outcome == "deleted_pending":
            try:
                self._sched.note_finished(pid, status="cancelled")
            except Exception:
                pass
        self._sched.telemetry.record(
            "cancel_job",
            actor=act,
            target={"kind": "video", "work_id": pid},
            detail=outcome,
        )
        return {"ok": True, "work_id": pid, "outcome": outcome}


def install_on_queue(
    prompt_queue: Any,
    *,
    clock: Callable[[], float] = time.monotonic,
    wall_ms_fn: Callable[[], int] | None = None,
    telemetry: Any = None,
    loop: Any = None,
) -> ComfyQueueGate | None:
    """Install FairQueueScheduler onto a ComfyUI PromptQueue; fail open returning None on mismatch."""
    required = ("mutex", "not_empty", "queue", "currently_running", "task_counter", "put", "get", "task_done")
    if not all(hasattr(prompt_queue, attr) for attr in required):
        print("[tt-queue-gate] WARN PromptQueue layout unexpected; failing open to native FIFO", flush=True)
        return None
    try:
        s = _import_scheduler()
        arm_g = float(os.environ.get("H3_PRIORITY_ARM_GRACE_S", str(s.DEFAULT_ARM_GRACE_S)))
        hand_g = float(os.environ.get("H3_PRIORITY_HANDOFF_GRACE_S", str(s.DEFAULT_HANDOFF_GRACE_S)))
        state_p = (
            s.DEFAULT_SCHEDULER_STATE_DIR / "video_priority.json"
            if telemetry is not None and getattr(telemetry, "_path", None) is not None
            else None
        )
        sched_obj = s.FairQueueScheduler(
            kind="video",
            clock=clock,
            wall_ms_fn=wall_ms_fn,
            telemetry=telemetry,
            arm_grace_s=arm_g,
            handoff_grace_s=hand_g,
            state_path=state_p,
        )
        gate = ComfyQueueGate(prompt_queue, scheduler=sched_obj, loop=loop)
        gate.install()
        return gate
    except Exception as exc:
        print(f"[tt-queue-gate] WARN failed to install ({exc}); failing open to native FIFO", flush=True)
        return None


_INSTALLED_GATE: ComfyQueueGate | None = None


def install_if_available(token_file: Path | None = None) -> ComfyQueueGate | None:
    """Hook live ComfyUI PromptServer.instance once and register authenticated /tt_h3/scheduler routes."""
    global _INSTALLED_GATE
    if _INSTALLED_GATE is not None:
        return _INSTALLED_GATE
    try:
        from aiohttp import web  # type: ignore[import-not-found]
        from server import PromptServer  # type: ignore[import-not-found]
    except Exception:
        return None
    srv = getattr(PromptServer, "instance", None)
    pq = getattr(srv, "prompt_queue", None)
    if srv is None or pq is None:
        return None
    s = _import_scheduler()
    log_path = Path(os.environ.get("H3_VIDEO_EVENTS_LOG", str(s.DEFAULT_SCHEDULER_STATE_DIR / "video_events.jsonl")))
    v_tel = s.TelemetryLog(log_path)
    gate = install_on_queue(pq, loop=getattr(srv, "loop", None), telemetry=v_tel)
    if gate is None:
        v_tel.close()
        return None
    atexit.register(v_tel.close)
    tok_path = token_file if token_file is not None else Path(os.environ.get("H3_OWNER_TOKEN_FILE", str(DEFAULT_OWNER_TOKEN_FILE)))

    def _authed(request: Any) -> bool:
        return verify_owner_token(tok_path, request.headers.get(OWNER_TOKEN_HEADER))

    @srv.routes.get("/api/tt_h3/scheduler")
    @srv.routes.get("/tt_h3/scheduler")
    async def _get_scheduler(request: Any):
        if not _authed(request):
            return web.json_response({"ok": False, "error": "forbidden"}, status=403)
        return web.json_response(gate.snapshot())

    @srv.routes.post("/api/tt_h3/scheduler")
    @srv.routes.post("/tt_h3/scheduler")
    async def _post_scheduler(request: Any):
        if not _authed(request):
            return web.json_response({"ok": False, "error": "forbidden"}, status=403)
        raw = await request.read()
        if len(raw) > MAX_BODY_BYTES:
            return web.json_response({"ok": False, "error": "payload too large"}, status=413)
        try:
            body = json.loads(raw.decode("utf-8")) if raw else {}
        except Exception as exc:
            return web.json_response({"ok": False, "error": f"invalid json: {exc}"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"ok": False, "error": "body must be object"}, status=400)
        action = str(body.get("action") or "").strip().lower()
        actor = str(body.get("actor") or s.OPERATOR)
        try:
            if action == "priority":
                prio_kw: dict[str, Any] = {
                    "target_tenant": body.get("target_tenant"),
                    "target_batch": body.get("target_batch"),
                    "mode": str(body.get("mode") or "cap"),
                    "ratio": body.get("ratio"),
                    "arm_grace_s": body.get("arm_grace_s"),
                    "handoff_grace_s": body.get("handoff_grace_s"),
                    "order_id": body.get("order_id"),
                }
                if "cap" in body:
                    prio_kw["cap"] = body["cap"]
                gate.scheduler.push_priority(actor, **prio_kw)
                gate.wake_worker()
            elif action == "clear":
                gate.scheduler.clear_priority(actor, order_id=body.get("order_id"))
                gate.wake_worker()
            elif action == "hold":
                eff = gate.scheduler.set_external_hold(
                    body.get("hold_s", 0.0),
                    mode=str(body.get("mode") or "non_priority"),
                    reason=str(body.get("reason") or ""),
                    actor=actor,
                )
                if eff <= 0.0:
                    gate.wake_worker()
                else:
                    gate._schedule_wake(eff)
            elif action == "cancel_if_present":
                res = gate.cancel_if_present(
                    str(body.get("work_id") or ""),
                    actor=actor,
                    allowed_tenant=body.get("allowed_tenant"),
                )
                snap = gate.snapshot()
                snap["cancel"] = res
                return web.json_response(snap)
            else:
                return web.json_response({"ok": False, "error": f"unknown action {action!r}"}, status=400)
        except s.BadSchedulerInputError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        except s.SchedulerError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=409)
        return web.json_response(gate.snapshot())

    register_control_room_routes(srv, role="operator", token_file=tok_path)
    _INSTALLED_GATE = gate
    print("[tt-queue-gate] Installed N-tenant FairQueueScheduler on ComfyUI PromptQueue", flush=True)
    return gate


def _load_control_ui_module() -> Any:
    """Import h3_control_ui without touching h3_queue_scheduler (safe on remote-client :8196)."""
    here = Path(__file__).resolve().parent
    h3_env = os.environ.get("H3_DIR", "").strip()
    cands = [here, here.parent, here.parent.parent / "tt_minimax_h3"]
    if h3_env:
        cands.append(Path(h3_env))
    for cand in cands:
        c_str = str(cand)
        if cand.is_dir() and c_str not in sys.path:
            sys.path.insert(0, c_str)
    import h3_control_ui as ui_mod  # type: ignore[import-not-found]

    return ui_mod


def _normalize_peer_ip(raw: Any) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    s = raw.strip()
    if "%" in s:
        s = s.split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(s)
    except ValueError:
        return None
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return str(addr.ipv4_mapped)
    return str(addr)


def _parse_trusted_ips_standalone(raw_csv: str | None) -> frozenset[str]:
    out: set[str] = set()
    if not isinstance(raw_csv, str) or not raw_csv.strip():
        return frozenset()
    for part in raw_csv.split(","):
        norm = _normalize_peer_ip(part)
        if norm is not None:
            out.add(norm)
    return frozenset(out)


def _client_ip_allowed(remote: Any, *, role: str, trusted_ips: frozenset[str]) -> bool:
    if role == "friend":
        return True
    norm = _normalize_peer_ip(remote)
    if norm is None:
        return False
    return norm in ("127.0.0.1", "::1") or norm in trusted_ips


def _parse_host_port(raw_host: str, default_port: int) -> tuple[str, int] | None:
    s = raw_host.strip()
    if not s or any(c.isspace() for c in s) or any(ch in s for ch in ("/", "@", "?", "#")):
        return None
    try:
        p = urllib.parse.urlsplit(f"http://{s}")
        if p.path or p.query or p.fragment or p.username is not None or p.password is not None:
            return None
        host = (p.hostname or "").strip().lower()
        port = p.port if p.port is not None else default_port
        return (host, int(port)) if host else None
    except ValueError:
        return None


def _same_origin_post_allowed(headers: Any) -> bool:
    """Strict CSRF check: requires X-TT-H3-Action: 1 and mandatory same-origin Origin matching Host."""
    if headers is None:
        return False
    hdr_get = headers.get if hasattr(headers, "get") else lambda _k, _d=None: _d
    # Case-insensitive lookup for plain dicts in unit tests as well as CIMultiDictProxy
    def _h(name: str) -> str:
        val = hdr_get(name)
        if val is not None:
            return str(val).strip()
        low = name.lower()
        if hasattr(headers, "items"):
            for k, v in headers.items():
                if str(k).lower() == low:
                    return str(v).strip()
        return ""

    if _h(CONTROL_UI_ACTION_HEADER) != "1":
        return False
    origin_raw = _h("Origin")
    host_raw = _h("Host")
    if not origin_raw or not host_raw:
        return False
    try:
        op = urllib.parse.urlsplit(origin_raw)
    except ValueError:
        return False
    if op.scheme not in ("http", "https") or op.username is not None or op.password is not None:
        return False
    if op.path not in ("", "/") or op.query or op.fragment:
        return False
    o_host = (op.hostname or "").strip().lower()
    if not o_host:
        return False
    def_port = HTTPS_PORT_DEFAULT if op.scheme == "https" else HTTP_PORT_DEFAULT
    try:
        o_port = int(op.port) if op.port is not None else def_port
    except ValueError:
        return False
    hp = _parse_host_port(host_raw, def_port)
    return hp is not None and hp == (o_host, o_port)


def _read_owner_token_strict(token_file: Path | None) -> str | None:
    """Read 0o600 same-UID regular owner.token without symlinks or FIFO blocking (server-side ONLY for operator)."""
    if token_file is None:
        return None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = -1
    try:
        fd = os.open(str(token_file), flags)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid():
            return None
        if (stat.S_IMODE(st.st_mode) & OWNER_FORBIDDEN_MODE_MASK) != 0:
            return None
        if st.st_size <= 0 or st.st_size > MAX_OWNER_TOKEN_BYTES:
            return None
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            fd = -1
            tok = fh.read(MAX_OWNER_TOKEN_BYTES).strip()
        return tok if len(tok) >= MIN_OWNER_TOKEN_CHARS else None
    except OSError:
        return None
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler)


def _proxy_gateway_sync(
    method: str,
    target_url: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout_s: float = CONTROL_UI_PROXY_TIMEOUT_S,
) -> tuple[int, bytes, str]:
    parsed = urllib.parse.urlsplit(target_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return HTTP_BAD_GATEWAY, b'{"ok":false,"error":"invalid gateway url"}', "application/json"
    req = urllib.request.Request(target_url, data=body, headers=headers or {}, method=method)
    try:
        with _NO_REDIRECT_OPENER.open(req, timeout=timeout_s) as resp:
            status = int(resp.status)
            if HTTP_REDIRECT_MIN <= status <= HTTP_REDIRECT_MAX:
                return HTTP_BAD_GATEWAY, b'{"ok":false,"error":"gateway redirect refused"}', "application/json"
            ctype = str(resp.headers.get("Content-Type") or "application/json")
            data = resp.read(CONTROL_UI_MAX_PROXY_RESP_BYTES + 1)
            if len(data) > CONTROL_UI_MAX_PROXY_RESP_BYTES:
                return HTTP_BAD_GATEWAY, b'{"ok":false,"error":"gateway response too large"}', "application/json"
            return status, data, ctype
    except urllib.error.HTTPError as exc:
        try:
            code_i = int(exc.code)
            if HTTP_REDIRECT_MIN <= code_i <= HTTP_REDIRECT_MAX:
                return HTTP_BAD_GATEWAY, b'{"ok":false,"error":"gateway redirect refused"}', "application/json"
            err_body = exc.read(CONTROL_UI_MAX_PROXY_RESP_BYTES)
            ctype = str(exc.headers.get("Content-Type") or "application/json") if exc.headers else "application/json"
            return code_i, err_body or b'{"ok":false,"error":"gateway error"}', ctype
        finally:
            try:
                exc.close()
            except Exception:
                pass
    except Exception as exc:
        err_payload = json.dumps({"ok": False, "error": f"gateway unreachable: {exc}"}).encode("utf-8")
        return HTTP_BAD_GATEWAY, err_payload, "application/json"


def register_control_room_routes(
    srv: Any,
    *,
    role: str = "operator",
    api_url: str | None = None,
    token_file: Path | None = None,
    trusted_ips: frozenset[str] | None = None,
) -> bool:
    """Register /tt_h3/ui and allowlisted /tt_h3/proxy/* routes on ComfyUI PromptServer (zero scheduler dependency)."""
    if role not in ("operator", "friend"):
        raise ValueError(f"Unsupported control room role: {role!r}")
    base_url = (api_url or os.environ.get("H3_VIDEO_API_URL") or DEFAULT_GATEWAY_URL).strip().rstrip("/")
    eff_trusted = (
        trusted_ips
        if trusted_ips is not None
        else _parse_trusted_ips_standalone(os.environ.get("H3_OPERATOR_IPS"))
    )
    allowed_post = CONTROL_UI_PROXY_POST_OPERATOR_ROUTES if role == "operator" else CONTROL_UI_PROXY_POST_FRIEND_ROUTES
    try:
        from aiohttp import web  # type: ignore[import-not-found]
    except Exception:
        return False

    # Single @srv.routes.get registers both GET and HEAD in aiohttp (allow_head=True default).
    @srv.routes.get("/tt_h3/ui")
    async def _get_control_ui(request: Any):
        if not _client_ip_allowed(getattr(request, "remote", None), role=role, trusted_ips=eff_trusted):
            return web.json_response({"ok": False, "error": "forbidden"}, status=HTTP_FORBIDDEN)
        try:
            ui_mod = _load_control_ui_module()
            body, hdrs = ui_mod.render_control_room_page(api_base="/tt_h3/proxy", role=role)
        except Exception as exc:
            return web.json_response({"ok": False, "error": f"control room unavailable: {exc}"}, status=HTTP_SERVICE_UNAVAILABLE)
        resp_hdrs = {k: v for k, v in hdrs.items() if k.lower() != "content-type"}
        return web.Response(body=body, status=HTTP_OK, content_type="text/html", charset="utf-8", headers=resp_hdrs)

    @srv.routes.get("/tt_h3/proxy/{tail:.*}")
    async def _proxy_get(request: Any):
        if not _client_ip_allowed(getattr(request, "remote", None), role=role, trusted_ips=eff_trusted):
            return web.json_response({"ok": False, "error": "forbidden"}, status=HTTP_FORBIDDEN)
        tail = str(request.match_info.get("tail") or "").strip("/")
        if tail not in CONTROL_UI_PROXY_GET_ROUTES:
            return web.json_response({"ok": False, "error": "not found"}, status=HTTP_NOT_FOUND)
        qs_parts: list[str] = []
        qmap = getattr(request, "query", None) or {}
        if tail == "queue/insights" and "days" in qmap:
            raw_d = str(qmap.get("days") or "").strip()
            if not raw_d.isdigit() or not (CONTROL_UI_MIN_INSIGHTS_DAYS <= int(raw_d) <= CONTROL_UI_MAX_INSIGHTS_DAYS):
                return web.json_response({"ok": False, "error": "invalid days parameter"}, status=HTTP_BAD_REQUEST)
            qs_parts.append(f"days={int(raw_d)}")
        elif tail == "queue" and "slim" in qmap:
            raw_s = str(qmap.get("slim") or "").strip()
            if raw_s in ("0", "1"):
                qs_parts.append(f"slim={raw_s}")
        target = f"{base_url}/{tail}" + (f"?{'&'.join(qs_parts)}" if qs_parts else "")
        code, data, ctype = await asyncio.to_thread(_proxy_gateway_sync, "GET", target, timeout_s=CONTROL_UI_PROXY_TIMEOUT_S)
        raw_ct = ctype.split(";", 1)[0].strip().lower()
        main_ct = raw_ct if raw_ct in CONTROL_UI_ALLOWED_PROXY_CTYPES else "application/json"
        return web.Response(
            body=data,
            status=code,
            content_type=main_ct,
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )

    @srv.routes.post("/tt_h3/proxy/{tail:.*}")
    async def _proxy_post(request: Any):
        if not _client_ip_allowed(getattr(request, "remote", None), role=role, trusted_ips=eff_trusted):
            return web.json_response({"ok": False, "error": "forbidden"}, status=HTTP_FORBIDDEN)
        tail = str(request.match_info.get("tail") or "").strip("/")
        if tail not in allowed_post:
            status_c = HTTP_FORBIDDEN if tail in CONTROL_UI_PROXY_POST_OPERATOR_ROUTES else HTTP_NOT_FOUND
            return web.json_response({"ok": False, "error": "forbidden" if status_c == HTTP_FORBIDDEN else "not found"}, status=status_c)
        if not _same_origin_post_allowed(getattr(request, "headers", None)):
            return web.json_response({"ok": False, "error": "csrf check failed"}, status=HTTP_FORBIDDEN)
        raw = await request.content.read(CONTROL_UI_MAX_PROXY_BODY_BYTES + 1)
        if len(raw) > CONTROL_UI_MAX_PROXY_BODY_BYTES:
            return web.json_response({"ok": False, "error": "payload too large"}, status=HTTP_PAYLOAD_TOO_LARGE)
        fwd_hdrs = {"Content-Type": "application/json"}
        timeout_s = CONTROL_UI_PROXY_TIMEOUT_S
        if role == "operator" and tail == "stack":
            tok = _read_owner_token_strict(token_file)
            if tok:
                fwd_hdrs[OWNER_TOKEN_HEADER] = tok
            timeout_s = CONTROL_UI_STACK_TIMEOUT_S
        target = f"{base_url}/{tail}"
        code, data, ctype = await asyncio.to_thread(
            _proxy_gateway_sync, "POST", target, body=raw, headers=fwd_hdrs, timeout_s=timeout_s
        )
        raw_ct = ctype.split(";", 1)[0].strip().lower()
        main_ct = raw_ct if raw_ct in CONTROL_UI_ALLOWED_PROXY_CTYPES else "application/json"
        return web.Response(
            body=data,
            status=code,
            content_type=main_ct,
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )

    return True


_COLLEAGUE_UI_INSTALLED = False


def install_colleague_ui_if_available() -> bool:
    """Install colleague-safe Control Room routes on remote ComfyUI (:8196) with zero scheduler/token access."""
    global _COLLEAGUE_UI_INSTALLED
    if _COLLEAGUE_UI_INSTALLED:
        return True
    try:
        from server import PromptServer  # type: ignore[import-not-found]
    except Exception:
        return False
    srv = getattr(PromptServer, "instance", None)
    if srv is None:
        return False
    if register_control_room_routes(srv, role="friend", token_file=None):
        _COLLEAGUE_UI_INSTALLED = True
        print("[tt-queue-gate] Installed colleague Control Room routes (/tt_h3/ui)", flush=True)
        return True
    return False
