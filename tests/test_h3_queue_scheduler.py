# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Tests for scalable N-tenant fair round-robin & batch-priority card task scheduler."""

from __future__ import annotations

import heapq
import json
import os
from pathlib import Path
import random
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tt_minimax_h3"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import h3_queue_scheduler as sched  # noqa: E402


class _FakeClock:
    def __init__(self, start_mono: float = 1000.0, start_ms: int = 1_700_000_000_000) -> None:
        self.mono = start_mono
        self.ms = start_ms

    def __call__(self) -> float:
        return self.mono

    def wall_ms(self) -> int:
        return self.ms

    def advance(self, seconds: float) -> None:
        self.mono += seconds
        self.ms += int(round(seconds * 1000.0))


def _work(
    wid: str,
    tenant: str,
    seq: int,
    *,
    kind: str = "video",
    batch_id: str | None = None,
    priority_num: float | None = None,
    atomic_group: str | None = None,
    resumable: bool = False,
) -> sched.QueuedWork:
    return sched.QueuedWork(
        work_id=wid,
        kind=kind,
        tenant=tenant,
        batch_id=batch_id,
        seq=seq,
        priority_num=float(seq if priority_num is None else priority_num),
        atomic_group=atomic_group,
        resumable=resumable,
    )


def _drain(s: sched.FairQueueScheduler, items: list[sched.QueuedWork]) -> list[str]:
    pending = list(items)
    order: list[str] = []
    while pending:
        chosen, _wake = s.pick_next(pending, ())
        assert chosen is not None
        order.append(chosen.work_id)
        pending = [w for w in pending if w.work_id != chosen.work_id]
        s.note_finished(chosen.work_id)
    return order


def test_fair_turns_two_and_five_tenants_and_1000_seeded_interleavings() -> None:
    clk = _FakeClock()
    s1 = sched.FairQueueScheduler(clock=clk, wall_ms_fn=clk.wall_ms)
    items1 = [_work(f"O{i}", "operator", i) for i in range(1, 5)] + [_work(f"F{i}", "friend", 10 + i) for i in range(1, 3)]
    assert _drain(s1, items1) == ["O1", "F1", "O2", "F2", "O3", "O4"]

    s2 = sched.FairQueueScheduler(clock=clk, wall_ms_fn=clk.wall_ms)
    items2 = [_work(f"F{i}", "friend", i) for i in range(1, 4)] + [_work("O1", "operator", 10)]
    assert _drain(s2, items2) == ["F1", "O1", "F2", "F3"]

    # 5 tenants scale cleanly without 2-party hardcoding
    s5 = sched.FairQueueScheduler(clock=clk, wall_ms_fn=clk.wall_ms)
    tenants = ["t0", "t1", "t2", "t3", "t4"]
    items5 = [_work(f"{t}_{k}", t, idx * 10 + k) for idx, t in enumerate(tenants) for k in range(2)]
    got5 = _drain(s5, items5)
    assert got5[:5] == ["t0_0", "t1_0", "t2_0", "t3_0", "t4_0"]
    assert got5[5:] == ["t0_1", "t1_1", "t2_1", "t3_1", "t4_1"]

    # 1000 seeded random arrival interleavings preserve per-tenant strict FIFO & bounded starvation
    rng = random.Random(20261227)
    for seed_i in range(1000):
        sf = sched.FairQueueScheduler(clock=clk, wall_ms_fn=clk.wall_ms)
        pending: list[sched.QueuedWork] = []
        sent_by_tenant: dict[str, list[str]] = {}
        got_by_tenant: dict[str, list[str]] = {}
        seq = 0
        for step in range(18):
            if step < 12:
                for _ in range(rng.randint(1, 3)):
                    seq += 1
                    t = rng.choice(["operator", "friend", "guest3"])
                    wid = f"{t}_{seq}"
                    pending.append(_work(wid, t, seq))
                    sent_by_tenant.setdefault(t, []).append(wid)
            if pending:
                chosen, _ = sf.pick_next(pending, ())
                assert chosen is not None
                got_by_tenant.setdefault(chosen.tenant, []).append(chosen.work_id)
                pending = [w for w in pending if w.work_id != chosen.work_id]
                sf.note_finished(chosen.work_id)
        while pending:
            chosen, _ = sf.pick_next(pending, ())
            assert chosen is not None
            got_by_tenant.setdefault(chosen.tenant, []).append(chosen.work_id)
            pending = [w for w in pending if w.work_id != chosen.work_id]
            sf.note_finished(chosen.work_id)
        assert got_by_tenant == sent_by_tenant, f"FIFO violated on run {seed_i}"


def test_priority_stack_cap_full_latest_press_wins_and_auto_resume() -> None:
    clk = _FakeClock()
    s = sched.FairQueueScheduler(clock=clk, wall_ms_fn=clk.wall_ms)
    pending = (
        [_work(f"O{i}", "operator", i, batch_id="op-batch") for i in range(1, 6)]
        + [_work(f"F{i}", "friend", 10 + i, batch_id="fr-batch") for i in range(1, 5)]
    )
    # Operator pushes Full on op-batch, then Friend pushes Cap 2 on fr-batch -> latest press wins
    s.push_priority("operator", target_batch="op-batch", mode="full")
    s.push_priority("friend", target_batch="fr-batch", mode="cap", cap=2)

    ran: list[str] = []
    # First 2 must be Friend (Cap 2), then auto-pop back to Operator's Full op-batch, then remaining Friend!
    for _ in range(9):
        chosen, wake = s.pick_next(pending, ())
        if chosen is None:
            assert wake is not None and wake > 0
            clk.advance(wake + 0.1)
            chosen, _ = s.pick_next(pending, ())
        assert chosen is not None
        ran.append(chosen.work_id)
        pending = [w for w in pending if w.work_id != chosen.work_id]
        s.note_finished(chosen.work_id)
    assert ran == ["F1", "F2", "O1", "O2", "O3", "O4", "O5", "F3", "F4"]


def test_priority_single_flight_handoff_grace_and_arm_grace_auto_resume() -> None:
    clk = _FakeClock()
    s = sched.FairQueueScheduler(clock=clk, wall_ms_fn=clk.wall_ms)
    op_jobs = [_work("O2", "operator", 2), _work("O3", "operator", 3)]
    # Friend clicks Priority Full BEFORE submitting Clip 1 (arm_grace_s=30, handoff_grace_s=20)
    s.push_priority("friend", target_tenant="friend", mode="full", arm_grace_s=30.0, handoff_grace_s=20.0)
    chosen, wake = s.pick_next(op_jobs, ())
    assert chosen is None and wake is not None and 29.0 <= wake <= 30.0

    # Clip 1 arrives after 5s -> runs immediately ahead of O2
    clk.advance(5.0)
    f1 = _work("F1", "friend", 4)
    chosen, _ = s.pick_next(op_jobs + [f1], ())
    assert chosen is not None and chosen.work_id == "F1"

    # While F1 is running, do not start O2
    chosen_while_run, _ = s.pick_next(op_jobs, (f1,))
    assert chosen_while_run is None

    # F1 finishes -> handoff grace holds O2 for 20s while remote-client saves F1 and sends F2
    clk.advance(60.0)
    s.note_finished("F1")
    chosen_gap, wake_gap = s.pick_next(op_jobs, ())
    assert chosen_gap is None and wake_gap is not None and 19.0 <= wake_gap <= 20.0

    # F2 arrives 8s later -> runs immediately without O2 sneaking in
    clk.advance(8.0)
    f2 = _work("F2", "friend", 5)
    chosen2, _ = s.pick_next(op_jobs + [f2], ())
    assert chosen2 is not None and chosen2.work_id == "F2"
    clk.advance(60.0)
    s.note_finished("F2")

    # No F3 arrives within 20s -> Priority auto-pops and O2 resumes with zero approval!
    clk.advance(20.1)
    chosen3, _ = s.pick_next(op_jobs, ())
    assert chosen3 is not None and chosen3.work_id == "O2"


def test_atomic_group_finishes_before_priority_switches() -> None:
    clk = _FakeClock()
    s = sched.FairQueueScheduler(clock=clk, wall_ms_fn=clk.wall_ms)
    a1 = _work("A1", "operator", 1, atomic_group="pass-chain-1")
    a2 = _work("A2", "operator", 2, atomic_group="pass-chain-1")
    o3 = _work("O3", "operator", 3)
    f1 = _work("F1", "friend", 4)

    # A1 starts running; Friend presses Priority while A1 is running
    first, _ = s.pick_next([a1, a2, o3, f1], ())
    assert first is not None and first.work_id == "A1"
    s.push_priority("friend", target_tenant="friend", mode="cap", cap=1)
    s.note_finished("A1")

    # A2 belongs to the same atomic_group as A1 -> MUST finish before F1 takes priority!
    second, _ = s.pick_next([a2, o3, f1], ())
    assert second is not None and second.work_id == "A2"
    s.note_finished("A2")

    # Now atomic group is complete -> F1 takes priority ahead of O3
    third, _ = s.pick_next([o3, f1], ())
    assert third is not None and third.work_id == "F1"


def test_external_ai_task_cooperative_pause_resumable_and_auto_resume(tmp_path: Path) -> None:
    clk = _FakeClock()
    log = sched.TelemetryLog(tmp_path / "events.jsonl", wall_ms_fn=clk.wall_ms, retention_s=2 * 86400.0)
    reg = sched.ExternalTaskRegistry(clock=clk, wall_ms_fn=clk.wall_ms, telemetry=log)

    reg.register("lora-1", name="LoRA train", tenant="operator", resumable=True, heartbeat_ttl_s=120.0)
    reg.register("bench-1", name="Non-resumable bench", tenant="operator", resumable=False, heartbeat_ttl_s=120.0)

    # Non-resumable refuses forced pause
    with pytest.raises(sched.SchedulerError, match="not resumable"):
        reg.request_pause("bench-1", actor="friend", reason="priority")

    # Friend presses Priority -> resumable task gets action="pause", non-resumable keeps "continue"
    reg.on_priority_pushed(actor="friend", reason="priority:friend")
    hb_lora = reg.heartbeat("lora-1", progress="step 100/500", priority_active=True, cards_idle_for_resume=False)
    hb_bench = reg.heartbeat("bench-1", progress="pass 1/1", priority_active=True, cards_idle_for_resume=False)
    assert hb_lora["action"] == "pause"
    assert hb_bench["action"] == "continue"
    assert reg.has_running_card_holder() is True

    # Bench finishes, LoRA saves checkpoint & pauses -> cards now free
    reg.set_state("bench-1", "done")
    reg.set_state("lora-1", "paused", progress="saved ckpt step 100/500")
    assert reg.has_running_card_holder() is False

    # While friend priority still active, paused task stays paused
    hb_wait = reg.heartbeat("lora-1", priority_active=True, cards_idle_for_resume=False)
    assert hb_wait["action"] == "wait"

    # Friend priority finishes & cards ready -> task receives action="resume" automatically!
    hb_res = reg.heartbeat("lora-1", priority_active=False, cards_idle_for_resume=True)
    assert hb_res["action"] == "resume"
    reg.set_state("lora-1", "running", progress="resumed step 101/500")
    assert reg.has_running_card_holder() is True


def test_wait_estimates_preset_vs_custom_ref2va_file_and_empty_history() -> None:
    g_custom = {
        "1": {
            "class_type": "TTMiniMaxH3StackLoader",
            "inputs": {
                "mode": "fl2va",
                "profile": "bfp8_sparse",
                "canvas": "Custom (use custom_width & custom_height — snapped /32)",
                "duration": "Custom (use custom_frames — snapped to 17k+5)",
                "custom_width": 1280,
                "custom_height": 704,
                "custom_frames": 141,
                "auto_switch_ckpt": True,
            },
        },
        "6": {"class_type": "TTMiniMaxH3CinemaSampler", "inputs": {"tier": "fast48", "seed": 111}},
        "11": {"class_type": "SaveVideo", "inputs": {"filename_prefix": "video/_h3api_aaa", "codec": "auto", "format": "auto"}},
        "20": {"class_type": "LoadVideo", "inputs": {"file": "_h3api_aaa_vid1.mp4"}},
    }
    g_preset = {
        "1": {
            "class_type": "TTMiniMaxH3StackLoader",
            "inputs": {
                "mode": "fl2va",
                "profile": "bfp8_sparse",
                "canvas": "HD Widescreen 16:9 (1280x704) [Default]",
                "duration": "5.9s Standard Cinema (141 frames, ~90s) [Default]",
                "custom_width": 1280,
                "custom_height": 704,
                "custom_frames": 141,
                "auto_switch_ckpt": False,
            },
        },
        "6": {"class_type": "TTMiniMaxH3CinemaSampler", "inputs": {"tier": "fast48", "seed": 999}},
        "11": {"class_type": "SaveVideo", "inputs": {"filename_prefix": "video/ui_clip", "codec": "h264", "format": "mp4"}},
        "20": {"class_type": "LoadVideo", "inputs": {"file": "_h3api_bbb_vid1.mp4"}},
    }
    assert sched.settings_key(g_custom) == sched.settings_key(g_preset)

    # History with 2 successes + 1 later error -> latest terminal end includes the error!
    hist = {
        "p1": {
            "prompt": [1, "p1", g_custom, {"create_time": 1000}],
            "status": {"status_str": "success", "messages": [["execution_start", {"timestamp": 1000}], ["execution_success", {"timestamp": 101000}]]},
        },
        "p2": {
            "prompt": [2, "p2", g_preset, {"create_time": 102000}],
            "status": {"status_str": "success", "messages": [["execution_start", {"timestamp": 102000}], ["execution_success", {"timestamp": 222000}]]},
        },
        "p3": {
            "prompt": [3, "p3", g_preset, {"create_time": 223000}],
            "status": {"status_str": "error", "messages": [["execution_start", {"timestamp": 223000}], ["execution_error", {"timestamp": 250000}]]},
        },
    }
    by_key, overall, last_end_ms = sched.run_seconds(hist)
    assert by_key[sched.settings_key(g_custom)] == pytest.approx(110.0)
    assert overall == pytest.approx(110.0)
    assert last_end_ms == 250000

    # Empty queue + empty history -> if_sent_now == 0; busy unknown -> None (never 0)
    clk = _FakeClock(start_ms=300000)
    s = sched.FairQueueScheduler(clock=clk, wall_ms_fn=clk.wall_ms)
    v_idle = s.view(pending=[], running=[], history={}, now_ms=300000)
    assert v_idle["if_sent_now"]["operator"] == 0.0
    assert v_idle["if_sent_now"]["friend"] == 0.0

    r_unk = _work("R1", "operator", 1)
    w_unk = _work("W1", "friend", 2)
    v_unk = s.view(pending=[w_unk], running=[r_unk], history={}, now_ms=300000, graphs_by_id={"R1": g_custom, "W1": g_custom})
    assert v_unk["now"]["left_s"] is None
    assert v_unk["waiting"][0]["starts_in_s"] is None
    assert v_unk["if_sent_now"]["friend"] is None


def test_peer_uid_exact_match_and_uid1001_host_safety(tmp_path: Path) -> None:
    # 127.0.0.1 = 0100007F; client port 50000 = C350; server port 8197 = 2005
    tcp = tmp_path / "tcp"
    tcp.write_text(
        "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"
        "   0: 0100007F:2005 0100007F:C350 01 00000000:00000000 00:00000000 00000000  1000        0 111\n"
        "   1: 0100007F:C350 0100007F:2005 01 00000000:00000000 00:00000000 00000000  1001        0 222\n"
        "   2: 0100007F:C351 0100007F:9999 01 00000000:00000000 00:00000000 00000000  1001        0 333\n",
        encoding="utf-8",
    )
    assert sched.peer_uid(("127.0.0.1", 50000), ("127.0.0.1", 8197), table=tcp) == 1001
    # Wrong remote port must NOT match!
    assert sched.peer_uid(("127.0.0.1", 50001), ("127.0.0.1", 8197), table=tcp) is None
    assert sched.peer_uid(("127.0.0.1", 55555), ("127.0.0.1", 8197), table=tcp) is None

    # Gateway running as uid 1001 itself -> my_uid MUST win as operator, never friend!
    assert sched.resolve_tenant(1001, my_uid=1001, tenant_uids={1001: "friend"}) == "operator"
    assert sched.resolve_tenant(1001, my_uid=1000, tenant_uids={1001: "friend"}) == "friend"
    assert sched.resolve_tenant(1002, my_uid=1000, tenant_uids={1001: "friend", 1002: "collab2"}) == "collab2"
    assert sched.resolve_tenant(9999, my_uid=1000, tenant_uids={1001: "friend"}) is None


def test_telemetry_2day_retention_press_audit_and_symlink_safety(tmp_path: Path) -> None:
    clk = _FakeClock(start_ms=1_700_000_000_000)
    log_path = tmp_path / "events.jsonl"
    tl = sched.TelemetryLog(log_path, wall_ms_fn=clk.wall_ms, retention_s=2 * 86400.0)

    # Record an old press (>2 days ago) and a fresh press
    tl.record("priority_push", actor="friend", target={"batch_id": "old-b", "mode": "full"}, detail="old press")
    clk.advance(2 * 86400.0 + 120.0)
    tl.record("priority_push", actor="operator", target={"batch_id": "scene-4", "mode": "cap", "cap": 3}, detail="new press")
    # Append a corrupt line to prove prune skips it safely
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write("{not-json\n")
    removed = tl.prune()
    assert removed >= 1
    rec = tl.recent(limit=10)
    assert len(rec) == 1
    assert rec[0]["actor"] == "operator"
    assert rec[0]["target"]["batch_id"] == "scene-4"
    assert rec[0]["ts_ms"] == clk.wall_ms()

    # Symlink refusal (O_NOFOLLOW)
    victim = tmp_path / "victim.txt"
    victim.write_text("KEEP", encoding="utf-8")
    sym = tmp_path / "sym.jsonl"
    sym.symlink_to(victim)
    tl_sym = sched.TelemetryLog(sym, wall_ms_fn=clk.wall_ms, retention_s=2 * 86400.0)
    tl_sym.record("priority_push", actor="friend", target={"tenant": "friend"}, detail="test")
    assert victim.read_text(encoding="utf-8") == "KEEP"


def test_comfy_queue_gate_hook_fail_open_and_check_before_cancel() -> None:
    from tt_minimax_h3 import queue_gate  # noqa: E402

    class _FakePromptQueue:
        def __init__(self) -> None:
            self.mutex = threading.RLock()
            self.not_empty = threading.Condition(self.mutex)
            self.task_counter = 0
            self.queue: list = []
            self.currently_running: dict = {}
            self.history: dict = {}
            self.on_change = lambda: None
            self.interrupted: list[str] = []

        def put(self, item):
            with self.mutex:
                heapq.heappush(self.queue, item)
                self.not_empty.notify()
                self.on_change()

        def get(self, timeout=None):
            with self.not_empty:
                if not self.queue:
                    return None
                item = heapq.heappop(self.queue)
                i = self.task_counter
                self.currently_running[i] = item
                self.task_counter += 1
                return (item, i)

        def task_done(self, item_id, history_result, status, process_item=None):
            with self.mutex:
                p = self.currently_running.pop(item_id)
                self.history[p[1]] = {"prompt": p, "outputs": {}, "status": {"status_str": "success", "messages": []}}
                self.on_change()

        def delete_queue_item(self, fn):
            with self.mutex:
                for idx, it in enumerate(self.queue):
                    if fn(it):
                        self.queue.pop(idx)
                        heapq.heapify(self.queue)
                        return True
            return False

        def interrupt_if_running(self, pid):
            with self.mutex:
                for it in self.currently_running.values():
                    if it[1] == pid:
                        self.interrupted.append(pid)
                        return True
            return False

    clk = _FakeClock()
    q = _FakePromptQueue()
    woke = [0]
    q.on_change = lambda: woke.__setitem__(0, woke[0] + 1)
    gate = queue_gate.install_on_queue(q, clock=clk, wall_ms_fn=clk.wall_ms)

    # Enqueue 3 operator jobs then 2 friend jobs (batch "b1")
    for idx in range(1, 4):
        q.put((float(idx), f"o{idx}", {"1": {"class_type": "SaveVideo", "inputs": {}}}, {"create_time": 1000 + idx}, [], {}))
    for idx in range(1, 3):
        q.put((float(10 + idx), f"f{idx}", {"1": {"class_type": "SaveVideo", "inputs": {"batch_id": "b1"}}}, {"h3_tenant": "friend", "create_time": 2000 + idx}, [], {}))

    # First pop is o1 (operator); then Friend clicks Priority Full on batch "b1" while o1 is running!
    it1, id1 = q.get(timeout=0)
    assert it1[1] == "o1"
    gate.scheduler.push_priority("friend", target_batch="b1", mode="full")
    q.task_done(id1, {}, None)

    # Next two pops MUST be f1, f2 (with o2, o3 still untouched in q.queue!)
    it2, id2 = q.get(timeout=0)
    assert it2[1] == "f1"
    assert [x[1] for x in q.queue] == ["o2", "o3", "f2"] or set(x[1] for x in q.queue) == {"o2", "o3", "f2"}
    q.task_done(id2, {}, None)
    it3, id3 = q.get(timeout=0)
    assert it3[1] == "f2"
    q.task_done(id3, {}, None)

    # During handoff grace, q.get(timeout=0) holds o2 safely in place
    assert q.get(timeout=0) is None
    assert {x[1] for x in q.queue} == {"o2", "o3"}

    # After handoff grace expires -> o2 resumes automatically without approval!
    clk.advance(21.0)
    it4, id4 = q.get(timeout=0)
    assert it4[1] == "o2"

    # Check-before-cancel: absent id returns already_absent, pending deletes cleanly without interrupting running o2
    assert gate.cancel_if_present("does-not-exist", actor="operator")["outcome"] == "already_absent"
    assert gate.cancel_if_present("o3", actor="operator")["outcome"] == "deleted_pending"
    assert q.interrupted == []


def test_public_sync_audit_covers_scheduler_and_zero_private_hits() -> None:
    audit_path = TOOLS_DIR / "h3_public_sync_audit.py"
    if not audit_path.is_file():
        pytest.skip("internal h3_public_sync_audit.py absent in public repo")
    import h3_public_sync_audit as audit  # noqa: E402

    mapped_srcs = {src for src, _dst in audit.CORE_SYNC_MAP}
    for req_src in ("h3_queue_scheduler.py", "tt_minimax_h3/queue_gate.py", "test_h3_queue_scheduler.py"):
        assert req_src in mapped_srcs, f"Missing from CORE_SYNC_MAP: {req_src}"

    dst_by_src = dict(audit.CORE_SYNC_MAP)
    for src_rel in ("h3_queue_scheduler.py", "tt_minimax_h3/queue_gate.py", "test_h3_queue_scheduler.py", "h3_video_api.py", "h3_image_engine.py"):
        src_p = TOOLS_DIR / src_rel
        clean = audit.sanitize_public_text(src_p.read_text(encoding="utf-8"), dst_by_src[src_rel])
        assert audit.SPDX_LINE in "\n".join(clean.splitlines()[: audit.HEADER_CHECK_LINES])
        compile(clean, dst_by_src[src_rel], "exec")
        for tag, pat in audit.PRIVATE_PATTERNS:
            for lineno, line in enumerate(clean.splitlines(), 1):
                assert not pat.search(line), f"{src_rel}:{lineno} hit private rule {tag}: {line[:100]}"


def test_video_api_unified_queue_priority_telemetry_and_external_tasks(tmp_path: Path, monkeypatch) -> None:
    import http.server
    import h3_video_api as api  # noqa: E402

    # Fake ComfyUI + Fake :8199 image scheduler servers
    video_calls: list[dict] = []
    image_calls: list[dict] = []
    image_hold_calls: list[dict] = []
    seen_prompts: list[dict] = []
    tok_file = tmp_path / "owner.token"
    api.ensure_owner_token_file(tok_file)

    class _FakeComfy(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, code: int, obj: dict):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/tt_h3/scheduler":
                self._json(200, {
                    "ok": True,
                    "gate_active": True,
                    "now": {"work_id": "o1", "kind": "video", "owner": "operator", "batch_id": "scene-1", "left_s": 30.0, "late": False},
                    "waiting": [{"work_id": "f1", "kind": "video", "owner": "friend", "batch_id": "scene-4", "starts_in_s": 30.0, "lasts_s": 60.0}],
                    "batches": [{"batch_id": "scene-4", "owner": "friend", "videos": 1, "images": 0, "running": 0, "waiting": 1}],
                    "if_sent_now": {"operator": 90.0, "friend": 30.0},
                    "priority_stack": [{"order_id": "p1", "requested_by": "friend", "target_batch": "scene-4", "target_tenant": None, "mode": "full", "cap": None, "started": 0, "left": None}] if video_calls else [],
                    "paused_count": 1 if video_calls else 0,
                    "hold": None,
                    "recent_events": [],
                    "telemetry": {"dispatched_by_kind_tenant": {"video:operator": 1}},
                })
                return
            if self.path == "/api/queue":
                self._json(200, {"queue_running": [], "queue_pending": []})
                return
            self._json(404, {"ok": False})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            if self.path == "/tt_h3/scheduler":
                if body.get("action") == "priority":
                    video_calls.append(body)
                self._json(200, {"ok": True})
                return
            if self.path == "/api/prompt":
                seen_prompts.append(body)
                self._json(200, {"prompt_id": "pid-1"})
                return
            self._json(200, {"ok": True})

    class _FakeImg(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, code: int, obj: dict):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/v1/images/scheduler":
                self._json(200, {
                    "ok": True,
                    "now": None,
                    "waiting": [{"work_id": "img1", "kind": "image", "owner": "friend", "batch_id": "scene-4", "starts_in_s": 0.0, "lasts_s": 4.0}],
                    "batches": [{"batch_id": "scene-4", "owner": "friend", "videos": 0, "images": 2, "running": 0, "waiting": 2}],
                    "priority_stack": [],
                    "oldest_waiting_age_s": 1.0,
                    "has_priority_waiting": False,
                    "recent_events": [],
                })
                return
            self._json(404, {"ok": False})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            if self.path == "/v1/images/scheduler":
                if body.get("action") == "priority":
                    image_calls.append(body)
                elif body.get("action") == "hold":
                    image_hold_calls.append(body)
                self._json(200, {"ok": True})
                return
            self._json(404, {"ok": False})

    comfy_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeComfy)
    img_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeImg)
    threading.Thread(target=comfy_srv.serve_forever, daemon=True).start()
    threading.Thread(target=img_srv.serve_forever, daemon=True).start()

    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()
    ready = tmp_path / "h6.ready"
    ready.write_text("{}", encoding="utf-8")
    cfg = api.GatewayConfig(
        host="127.0.0.1",
        port=0,
        comfy_url=f"http://127.0.0.1:{comfy_srv.server_address[1]}",
        comfy_input_dir=in_dir,
        comfy_output_dir=out_dir,
        ready_file=ready,
        image_backend_url=f"http://127.0.0.1:{img_srv.server_address[1]}",
        owner_token_file=tok_file,
        scheduler_log_path=tmp_path / "events.jsonl",
    )
    gw = api.create_gateway_server(cfg)
    gw_port = gw.server_address[1]
    threading.Thread(target=gw.serve_forever, daemon=True).start()

    def _req(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            f"http://127.0.0.1:{gw_port}{path}",
            data=data,
            headers={"Content-Type": "application/json"} if data is not None else {},
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read().decode("utf-8"))
            finally:
                e.close()

    try:
        # 1. Unified GET /queue merges video + image batch counts (1 video + 2 images for scene-4)
        sc, q = _req("GET", "/queue")
        assert sc == 200 and q["ok"] is True
        b4 = next(b for b in q["batches"] if b["batch_id"] == "scene-4")
        assert b4["videos"] == 1 and b4["images"] == 2
        assert q["telemetry"]["comfy_gate_active"] is True
        assert q["telemetry"]["image_scheduler_ok"] is True

        # 2. Register resumable external AI task, then Friend presses Priority Full on batch scene-4 -> forwarded to BOTH video & image + pauses external task!
        sc_r, _ = _req("POST", "/scheduler/tasks/register", {"task_id": "ai-1", "name": "Training", "tenant": "operator", "resumable": True})
        assert sc_r == 200
        sc_p, q2 = _req("POST", "/queue/turns", {"action": "priority", "as": "friend", "target_batch": "scene-4", "mode": "full"})
        assert sc_p == 200
        assert len(video_calls) == 1 and video_calls[0]["target_batch"] == "scene-4"
        assert len(image_calls) == 1 and image_calls[0]["target_batch"] == "scene-4"
        assert video_calls[0].get("order_id") and video_calls[0]["order_id"] == image_calls[0].get("order_id")
        assert any(h.get("mode") == "all" and h.get("hold_s", 0) > 0 for h in image_hold_calls)
        # Press log records who pressed it, when, and for what!
        assert any(ev["type"] == "priority_push" and ev["actor"] == "friend" and ev["target"].get("target_batch") == "scene-4" for ev in q2["recent_events"])

        # External AI task heartbeat gets action="pause"
        sc_hb, hb = _req("POST", "/scheduler/tasks/ai-1/heartbeat", {"progress": "step 50"})
        assert sc_hb == 200 and hb["action"] == "pause"

        # 3. Unknown UID gets 403 on POST /queue/turns (never falls back to operator!)
        monkeypatch.setattr(sched, "peer_uid", lambda *a, **kw: None)
        sc_403, _ = _req("POST", "/queue/turns", {"action": "clear"})
        assert sc_403 == 403
        monkeypatch.undo()

        # 4. Telemetry endpoint returns summary & events
        sc_t, tel = _req("GET", "/queue/telemetry?since_s=3600&limit=50")
        assert sc_t == 200 and tel["ok"] is True
        assert tel["summary"]["retention_days"] == pytest.approx(2.0)
        assert len(tel["events"]) >= 2
    finally:
        gw.shutdown()
        gw.job_store.close()
        gw.server_close()
        comfy_srv.shutdown()
        comfy_srv.server_close()
        img_srv.shutdown()
        img_srv.server_close()


def test_nodes_batch_id_and_queue_wait_timeout_extension() -> None:
    import tt_minimax_h3.nodes as nodes  # noqa: E402

    assert "batch_id" in nodes.TTMiniMaxH3GenerateRemote.INPUT_TYPES()["optional"]
    assert "batch_id" in nodes.TTMiniMaxH3ImageGenerate.INPUT_TYPES()["optional"]

    # Remote async poller must NOT time out while status == "queued" even past short timeout_s
    polls = [0]

    def _fake_http(method: str, url: str, body: bytes | None, timeout_s: int, hdrs=None):
        if method == "POST" and url.endswith("/jobs"):
            return 202, json.dumps({"job_id": "abcdef012345"}).encode(), {}
        if method == "GET" and url.endswith("/jobs/abcdef012345"):
            polls[0] += 1
            st = "queued" if polls[0] <= 4 else "done"
            return 200, json.dumps({"status": st, "step": 0, "max_steps": 1, "stage": "Queued"}).encode(), {}
        if method == "GET" and "/result" in url:
            return 200, b"MP4OK", {"x-h3-metrics": "{}"}
        return 404, b"{}", {}

    mp4, _meta = nodes._remote_post_via_async_jobs(
        "http://127.0.0.1:8197",
        {"mode": "t2va", "positive_prompt": "hi", "batch_id": "scene-4"},
        timeout_s=1,
        http_fn=_fake_http,
        poll_interval_s=0.35,
    )
    assert mp4 == b"MP4OK" and polls[0] == 5


def test_image_engine_async_store_fair_turns_batch_priority_and_safe_cancel() -> None:
    try:
        import h3_image_engine as img_eng  # noqa: E402
    except ImportError as exc:
        pytest.skip(f"h3_image_engine deps unavailable on this host: {exc}")

    gate_ev = threading.Event()
    order: list[str] = []

    class _FakeImgEngine:
        pdd_sigmas = [1.0, 0.0]
        _stats = {"requests": 0, "last_s": 3.5}

        def generate(self, prompt, **kw):
            if prompt == "O1":
                gate_ev.wait(timeout=3.0)
            order.append(prompt)
            return b"\x89PNG\r\n\x1a\nFAKE", {"total_s": 0.1, "out_size": "512x512"}

    store = img_eng._AsyncImageJobStore(_FakeImgEngine(), lambda: threading.Lock())
    try:
        def _req(label: str, batch_id: str | None = None) -> dict:
            return {
                "prompt": label,
                "size": "512x512",
                "ref_imgs": [],
                "raw_ref_bytes": [],
                "seed": 1,
                "steps": 1,
                "min_area": 0,
                "ref_max_short": 0,
                "q_gate": False,
                "q_retries": 0,
                "batch_n": 1,
                "embed_metadata": False,
                "output_format": "png",
                "output_quality": 95,
                "batch_id": batch_id,
                "atomic_group": None,
            }

        # O1 starts and blocks on gate_ev; O2, O3 queued for operator; F1, F2 queued in batch "scene-4"
        j_o1, _ = store.submit(_req("O1"), tenant="operator")
        time.sleep(0.05)
        j_o2, _ = store.submit(_req("O2"), tenant="operator")
        j_o3, _ = store.submit(_req("O3"), tenant="operator")
        j_f1, _ = store.submit(_req("F1", batch_id="scene-4"), tenant="friend")
        j_f2, _ = store.submit(_req("F2", batch_id="scene-4"), tenant="friend")

        # Friend prioritizes batch "scene-4" (Full) while O1 is still running!
        store.scheduler.push_priority("friend", target_batch="scene-4", mode="full", handoff_grace_s=0.05)
        store.wake_dispatcher()
        # Safe cancel O3 while pending -> deleted cleanly, never stops running O1
        assert store.cancel_if_present(j_o3, actor="operator")["outcome"] == "deleted_pending"
        with pytest.raises(sched.SchedulerError, match="non-resumable"):
            store.cancel_if_present(j_o1, actor="operator")

        gate_ev.set()
        for jid in (j_o1, j_o2, j_f1, j_f2):
            for _ in range(200):
                st = store.status(jid)
                if st and st["status"] in ("done", "failed", "cancelled"):
                    break
                time.sleep(0.02)
            assert store.status(jid)["status"] == "done"

        # O1 finishes first, then prioritized batch scene-4 (F1, F2), then O2 auto-resumes!
        assert order == ["O1", "F1", "F2", "O2"]
    finally:
        gate_ev.set()
        store.close()


def test_saudit_nonfinite_floats_rejected_and_deleted_work_pruned() -> None:
    clk = _FakeClock()
    s = sched.FairQueueScheduler(clock=clk, wall_ms_fn=clk.wall_ms)
    for bad in (float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(sched.BadSchedulerInputError):
            s.set_external_hold(bad)
        with pytest.raises(sched.BadSchedulerInputError):
            s.push_priority("friend", target_tenant="friend", mode="full", arm_grace_s=bad)

    reg = sched.ExternalTaskRegistry(clock=clk, wall_ms_fn=clk.wall_ms)
    for bad in (float("nan"), float("inf"), True):
        with pytest.raises(sched.BadSchedulerInputError):
            reg.register("t1", name="x", heartbeat_ttl_s=bad)

    # Simulate 200 externally deleted jobs (note_enqueued without note_finished) -> metadata must stay bounded!
    for i in range(200):
        s.note_enqueued(f"ghost-{i}", tenant="operator")
    live = _work("live-1", "operator", 999)
    chosen, _ = s.pick_next([live], ())
    assert chosen is not None and chosen.work_id == "live-1"
    assert len(s._work_meta) <= 2 and len(s._work_seq) <= 2 and len(s._work_enqueued_at) <= 2


def test_idle_start_strict_alternation_and_anti_starvation_fuzz() -> None:
    """Bug #1 regression: tenant arriving while another runs from idle MUST get next turn, never starved."""
    clk = _FakeClock()
    s = sched.FairQueueScheduler(clock=clk, wall_ms_fn=clk.wall_ms)

    # 1. Idle start: O1 starts alone; while O1 runs, O2 arrives first then F1 arrives -> F1 MUST run next!
    o1 = _work("o1", "operator", 1)
    s.note_enqueued("o1", tenant="operator")
    c1, _ = s.pick_next([o1], ())
    assert c1 is not None and c1.work_id == "o1"

    o2 = _work("o2", "operator", 2)
    o3 = _work("o3", "operator", 3)
    f1 = _work("f1", "friend", 4)
    f2 = _work("f2", "friend", 5)
    for w in (o2, o3, f1, f2):
        s.note_enqueued(w.work_id, tenant=w.tenant)

    # predict_order and view(if_sent_now) must agree with pick_next: [f1, o2, f2, o3]
    pred = [w.work_id for w in s.predict_order([o2, o3, f1, f2], [o1])]
    assert pred == ["f1", "o2", "f2", "o3"], f"Expected ['f1', 'o2', 'f2', 'o3'], got {pred}"

    pending = [o2, o3, f1, f2]
    picked: list[str] = []
    while pending:
        nxt, _ = s.pick_next(pending, ())
        assert nxt is not None
        picked.append(nxt.work_id)
        pending = [w for w in pending if w.work_id != nxt.work_id]
    assert picked == ["f1", "o2", "f2", "o3"], f"Actual dispatch order wrong: {picked}"

    # 2. Adversarial infinite newcomers: O1 runs, O2 waits, 40 new tenants arrive one per tick -> O2 runs by turn 2!
    s2 = sched.FairQueueScheduler(clock=clk, wall_ms_fn=clk.wall_ms)
    a1 = _work("a1", "operator", 1)
    a2 = _work("a2", "operator", 2)
    c, _ = s2.pick_next([a1], ())
    assert c and c.work_id == "a1"
    pend = [a2, _work("new0", "t0", 3)]
    c, _ = s2.pick_next(pend, ())
    assert c and c.work_id == "new0"  # t0 gets first turn ahead of operator who just ran
    pend = [a2, _work("new1", "t1", 4), _work("new2", "t2", 5)]
    c, _ = s2.pick_next(pend, ())
    assert c and c.work_id == "a2", f"operator starved by newcomers: got {c.work_id if c else None}"

    # 3. Priority-then-RR fair handoff: F runs F1 (RR) + F2 (priority cap=1) while O waits -> O MUST go next!
    s3 = sched.FairQueueScheduler(clock=clk, wall_ms_fn=clk.wall_ms)
    w_o1, w_o2 = _work("o1", "operator", 1), _work("o2", "operator", 2)
    w_f1, w_f2, w_f3 = _work("f1", "friend", 3), _work("f2", "friend", 4, batch_id="bp"), _work("f3", "friend", 5)
    assert s3.pick_next([w_o1], ())[0].work_id == "o1"
    assert s3.pick_next([w_o2, w_f1], ())[0].work_id == "f1"
    s3.push_priority("friend", target_batch="bp", mode="cap", cap=1)
    assert s3.pick_next([w_o2, w_f2, w_f3], ())[0].work_id == "f2"
    # After F2 (priority) pops, O2 MUST run ahead of F3!
    pred3 = [w.work_id for w in s3.predict_order([w_o2, w_f3], ())]
    assert pred3 == ["o2", "f3"], f"Expected ['o2', 'f3'] after priority pop, got {pred3}"
    assert s3.pick_next([w_o2, w_f3], ())[0].work_id == "o2"


def test_deep_queue_staggered_n_tenant_fuzz_and_concurrency() -> None:
    """Deep queue torture: 500 staggered multi-tenant seeds + 8-thread concurrent stress."""
    import random

    for seed in range(500):
        rng = random.Random(seed)
        clk = _FakeClock()
        s = sched.FairQueueScheduler(clock=clk, wall_ms_fn=clk.wall_ms)
        n_tenants = rng.randint(2, 6)
        tenants = [f"u{i}" for i in range(n_tenants)]
        seq = 0
        pending: list[sched.QueuedWork] = []
        dispatched: list[sched.QueuedWork] = []
        # Staggered arrivals across 12 ticks
        for _step in range(12):
            for _ in range(rng.randint(1, 3)):
                seq += 1
                tn = rng.choice(tenants)
                w = _work(f"{tn}_{seq}", tn, seq)
                s.note_enqueued(w.work_id, tenant=tn)
                pending.append(w)
            # predict_order must match next pick_next!
            pred = s.predict_order(pending, ())
            nxt, _ = s.pick_next(pending, ())
            assert nxt is not None and pred and pred[0].work_id == nxt.work_id
            dispatched.append(nxt)
            pending = [w for w in pending if w.work_id != nxt.work_id]
        while pending:
            pred = s.predict_order(pending, ())
            nxt, _ = s.pick_next(pending, ())
            assert nxt is not None and pred and pred[0].work_id == nxt.work_id
            dispatched.append(nxt)
            pending = [w for w in pending if w.work_id != nxt.work_id]
        # Strict per-tenant FIFO across all staggered arrivals
        by_t: dict[str, list[int]] = {}
        for w in dispatched:
            by_t.setdefault(w.tenant, []).append(w.seq)
        for tn, seqs in by_t.items():
            assert seqs == sorted(seqs), f"seed={seed} tenant={tn} out-of-order FIFO: {seqs}"

    # 8-thread concurrent torture on scheduler + telemetry + external registry
    s = sched.FairQueueScheduler()
    reg = sched.ExternalTaskRegistry(telemetry=s.telemetry)
    errs: list[Exception] = []

    def _hammer(tid: int) -> None:
        try:
            for k in range(30):
                wid = f"th{tid}_{k}"
                s.note_enqueued(wid, tenant=f"t{tid % 3}", source="stress", summary=f"vid {k}", prompt_preview=f"p {k}")
                w = sched.QueuedWork(work_id=wid, kind="video", tenant=f"t{tid % 3}", seq=s.seq_for(wid), source="stress", summary=f"vid {k}", prompt_preview=f"p {k}")
                s.pick_next([w], ())
                if k % 10 == 0:
                    s.push_priority(f"t{tid % 3}", target_tenant=f"t{tid % 3}", mode="cap", cap=1)
                    s.clear_priority(f"t{tid % 3}")
                s.view([w], (), {}, int(time.time() * 1000))
                s.note_finished(wid, status="success", render_s=1.2)
            ext_id = f"ext-{tid}"
            reg.register(ext_id, name=f"AI {tid}", tenant="operator", resumable=True, source="trainer")
            reg.heartbeat(ext_id, progress="ok")
            reg.set_state(ext_id, "done")
        except Exception as exc:
            errs.append(exc)

    threads = [threading.Thread(target=_hammer, args=(i,)) for i in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=15.0)
    assert not errs, f"Concurrency errors: {errs}"


def test_task_attribution_recent_tasks_persisted_reload_and_merged_telemetry(tmp_path: Path) -> None:
    """Bug #2 + full attribution: source/summary/prompt_preview/recent_tasks persist and merge across processes."""
    log_p = tmp_path / "video_events.jsonl"
    clk = _FakeClock()
    tlog = sched.TelemetryLog(log_p, wall_ms_fn=clk.wall_ms)
    s = sched.FairQueueScheduler(kind="video", clock=clk, wall_ms_fn=clk.wall_ms, telemetry=tlog)

    s.note_enqueued("p1", tenant="friend", batch_id="b9", source="friend-ui", summary="t2va 5f 1280x704", prompt_preview="red sphere")
    clk.advance(4.0)
    w1 = sched.QueuedWork(work_id="p1", kind="video", tenant="friend", batch_id="b9", seq=s.seq_for("p1"), source="friend-ui", summary="t2va 5f 1280x704", prompt_preview="red sphere", created_ms=clk.wall_ms() - 4000)
    c, _ = s.pick_next([w1], ())
    assert c is not None
    v_run = s.view([], [w1], {}, clk.wall_ms())
    assert v_run["now"]["source"] == "friend-ui"
    assert v_run["now"]["summary"] == "t2va 5f 1280x704"
    assert v_run["now"]["prompt_preview"] == "red sphere"
    assert v_run["now"]["created_ms"] == w1.created_ms
    clk.advance(6.0)
    s.note_finished("p1", status="success", est_s=5.0)

    # Reload from disk into a fresh TelemetryLog -> counts, waits, and recent_tasks MUST survive restart!
    tlog2 = sched.TelemetryLog(log_p, wall_ms_fn=clk.wall_ms)
    summ = tlog2.summary(now_ms=clk.wall_ms())
    assert summ["dispatched_by_kind_tenant"].get("video:friend") == 1
    assert summ["avg_queue_wait_s"] == 4.0 and summ["max_queue_wait_s"] == 4.0
    tasks = tlog2.recent_tasks(now_ms=clk.wall_ms())
    assert len(tasks) == 1
    assert tasks[0]["owner"] == "friend" and tasks[0]["source"] == "friend-ui"
    assert tasks[0]["summary"] == "t2va 5f 1280x704" and tasks[0]["prompt_preview"] == "red sphere"
    assert tasks[0]["wait_s"] == 4.0 and tasks[0]["render_s"] == 6.0 and tasks[0]["status"] == "success"

    # Merge telemetry summaries across gateway + video + image
    merged = sched.merge_telemetry_summaries(
        {"dispatched_by_kind_tenant": {}, "priority_presses_24h": 2, "avg_queue_wait_s": None, "max_queue_wait_s": None, "wait_sample_count": 0, "est_median_abs_err_s": None, "log_entries": 4, "log_bytes": 400, "retention_days": 2.0},
        {"dispatched_by_kind_tenant": {"video:operator": 2, "video:friend": 1}, "priority_presses_24h": 2, "avg_queue_wait_s": 6.0, "max_queue_wait_s": 10.0, "wait_sample_count": 3, "est_median_abs_err_s": 1.5, "log_entries": 10, "log_bytes": 1000, "retention_days": 2.0},
        {"dispatched_by_kind_tenant": {"image:friend": 1}, "priority_presses_24h": 0, "avg_queue_wait_s": 2.0, "max_queue_wait_s": 2.0, "wait_sample_count": 1, "est_median_abs_err_s": None, "log_entries": 3, "log_bytes": 300, "retention_days": 2.0},
    )
    assert merged["dispatched_by_kind_tenant"] == {"video:operator": 2, "video:friend": 1, "image:friend": 1}
    assert merged["avg_queue_wait_s"] == 5.0  # (6*3 + 2*1) / 4
    assert merged["max_queue_wait_s"] == 10.0
    assert merged["est_median_abs_err_s"] == 1.5
    assert merged["log_entries"] == 17


def test_sync_image_tracking_and_header_anti_spoof() -> None:
    try:
        import h3_image_engine as img_eng  # noqa: E402
    except ImportError as exc:
        pytest.skip(f"h3_image_engine deps unavailable on this host: {exc}")

    class _FakeImgEngine:
        pdd_sigmas = [1.0, 0.0]
        _stats = {"requests": 0, "last_s": 1.0}

        def generate(self, prompt, **kw):
            return b"\x89PNG\r\n\x1a\nFAKE", {"total_s": 0.2, "out_size": "512x512"}

    store = img_eng._AsyncImageJobStore(_FakeImgEngine(), lambda: threading.Lock())
    try:
        req = {"prompt": "sync test prompt", "size": "512x512", "steps": 6, "batch_n": 1, "batch_id": "sync-b"}
        with store.track_sync_run(req, tenant="friend", source="friend-ui"):
            snap = store.scheduler_snapshot()
            assert snap["now"] is not None
            assert snap["now"]["owner"] == "friend" and snap["now"]["source"] == "friend-ui"
            assert snap["now"]["prompt_preview"] == "sync test prompt"
        snap_after = store.scheduler_snapshot()
        assert snap_after["now"] is None
        assert snap_after["telemetry"]["dispatched_by_kind_tenant"].get("image:friend") == 1
        assert snap_after["recent_tasks"] and snap_after["recent_tasks"][0]["source"] == "friend-ui"
    finally:
        store.close()

    # Anti-spoofing helper: untrusted friend caller cannot spoof operator via X-H3-Tenant
    t_untrusted, src_untrusted = sched.resolve_caller_attribution(
        uid=1001, my_uid=1000, tenant_uids={1001: "friend"},
        owner_token_valid=False, hdr_tenant="operator", hdr_source="ugp-studio", default_local_source="video-api",
    )
    assert t_untrusted == "friend" and src_untrusted == "ugp-studio"

    # Trusted owner-token caller (e.g. Studio proxy on Main) CAN attribute a task to friend
    t_trusted, src_trusted = sched.resolve_caller_attribution(
        uid=None, my_uid=1000, tenant_uids={1001: "friend"},
        owner_token_valid=True, hdr_tenant="friend", hdr_source="ugp-studio", default_local_source="image-api",
    )
    assert t_trusted == "friend" and src_trusted == "ugp-studio"


def test_peer_uid_wildcard_server_and_image_zero_empty_arm_stall(tmp_path: Path) -> None:
    # Bug #3 regression: wildcard-bound server (0.0.0.0:8199) MUST still resolve loopback peer UID!
    tcp = tmp_path / "tcp"
    tcp.write_text(
        "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"
        "   0: 0100007F:D431 0100007F:2007 01 00000000:00000000 00:00000000 00000000  1001        0 12345\n",
        encoding="utf-8",
    )
    assert sched.peer_uid(("127.0.0.1", 54321), ("0.0.0.0", 8199), table=tcp) == 1001
    assert sched.peer_uid(("127.0.0.1", 54321), ("", 8199), table=tcp) == 1001
    assert sched.peer_uid(("127.0.0.1", 54321), ("0.0.0.0", 8197), table=tcp) is None

    # Bug #4 regression: image scheduler must NOT stall 60s on a video-only batch priority with 0 matching images
    clk = _FakeClock()
    img_sched = sched.FairQueueScheduler(
        kind="image",
        clock=clk,
        wall_ms_fn=clk.wall_ms,
        arm_grace_s=sched.DEFAULT_IMAGE_ARM_GRACE_S,
        handoff_grace_s=sched.DEFAULT_IMAGE_HANDOFF_GRACE_S,
    )
    img_sched.push_priority("friend", target_batch="video-only-batch", mode="cap", cap=1)
    other = sched.QueuedWork(work_id="img-other", kind="image", tenant="operator", batch_id="other", seq=1)
    chosen, wake = img_sched.pick_next([other], ())
    assert chosen is not None and chosen.work_id == "img-other" and wake is None


def test_500_item_windows_and_dedicated_press_task_rings(tmp_path: Path) -> None:
    """Next 500 queued + last 500 tasks + last 500 presses preserved even under high-volume task traffic."""
    assert sched.RECENT_EVENTS_LIMIT == 500
    assert sched.RECENT_TASKS_LIMIT == 500
    assert sched.WAITING_DISPLAY_LIMIT == 500

    log_p = tmp_path / "ring500.jsonl"
    clk = _FakeClock()
    tlog = sched.TelemetryLog(log_p, wall_ms_fn=clk.wall_ms)

    # Record 500 button presses first
    for i in range(500):
        clk.advance(0.1)
        tlog.record("priority_push", actor="friend", target={"target_batch": f"b{i}"}, detail=f"press {i}")

    # Now flood 600 completed tasks (1800 events: enqueue + dispatch + finish) -> MUST NOT evict the 500 presses!
    s = sched.FairQueueScheduler(kind="video", clock=clk, wall_ms_fn=clk.wall_ms, telemetry=tlog)
    for i in range(600):
        clk.advance(0.1)
        wid = f"t{i}"
        s.note_enqueued(wid, tenant="operator", source="video-api", summary=f"vid {i}")
        w = _work(wid, "operator", i + 1)
        s.pick_next([w], ())
        s.note_finished(wid, status="success", render_s=1.0)

    presses = tlog.recent(limit=sched.RECENT_EVENTS_LIMIT, event_types=sched.PRESS_EVENT_TYPES, now_ms=clk.wall_ms())
    tasks = tlog.recent_tasks(limit=sched.RECENT_TASKS_LIMIT, now_ms=clk.wall_ms())
    assert len(presses) == 500, f"Expected all 500 presses preserved, got {len(presses)}"
    assert presses[0]["detail"] == "press 499" and presses[-1]["detail"] == "press 0"
    assert len(tasks) == 500, f"Expected last 500 tasks, got {len(tasks)}"
    assert tasks[0]["work_id"] == "t599" and tasks[-1]["work_id"] == "t100"

    # Reload from disk into a fresh TelemetryLog -> all 500 presses and last 500 tasks survive restart!
    tlog2 = sched.TelemetryLog(log_p, wall_ms_fn=clk.wall_ms)
    presses2 = tlog2.recent(limit=500, event_types=sched.PRESS_EVENT_TYPES, now_ms=clk.wall_ms())
    tasks2 = tlog2.recent_tasks(limit=500, now_ms=clk.wall_ms())
    assert len(presses2) == 500 and len(tasks2) == 500

    # View caps waiting list to next 500 while exposing exact waiting_total=620
    pend = [_work(f"q{i}", "operator" if i % 2 == 0 else "friend", i + 1) for i in range(620)]
    v = s.view(pend, (), {}, clk.wall_ms())
    assert len(v["waiting"]) == 500
    assert v["waiting_total"] == 620
    assert len(v["recent_events"]) == 500
    assert len(v["recent_tasks"]) == 500


def test_rush_ratio_3_to_1_interleave_and_prediction():
    clk = _FakeClock()
    s = sched.FairQueueScheduler(clock=clk, wall_ms_fn=clk.wall_ms, hw_sampler=lambda: None)
    order = s.push_priority("operator", target_tenant="operator", mode="rush", ratio=3)
    assert order.mode == "rush"
    assert order.ratio == 3
    assert order.to_dict()["ratio"] == 3

    pend = [
        _work("o1", "operator", 1),
        _work("o2", "operator", 2),
        _work("o3", "operator", 3),
        _work("o4", "operator", 4),
        _work("o5", "operator", 5),
        _work("f1", "friend", 6),
        _work("f2", "friend", 7),
    ]
    predicted = [w.work_id for w in s.predict_order(pend, ())]
    assert predicted == ["o1", "o2", "o3", "f1", "o4", "o5", "f2"]

    dispatched = []
    rem = list(pend)
    while rem:
        chosen, wake = s.pick_next(rem, ())
        assert chosen is not None, f"Unexpected hold wake={wake}"
        dispatched.append(chosen.work_id)
        rem = [w for w in rem if w.work_id != chosen.work_id]
        clk.advance(1.0)
        s.note_finished(chosen.work_id, status="success", render_s=1.0)
        if not any(w.tenant == "operator" for w in rem):
            clk.advance(sched.DEFAULT_HANDOFF_GRACE_S + 1.0)
    assert dispatched == ["o1", "o2", "o3", "f1", "o4", "o5", "f2"]


def test_rush_mode_solo_runs_without_idle_and_rejects_bad_ratio():
    clk = _FakeClock()
    s = sched.FairQueueScheduler(clock=clk, wall_ms_fn=clk.wall_ms, hw_sampler=lambda: None)
    for bad in (0, -1, 21, True, "bad"):
        with pytest.raises(sched.BadSchedulerInputError):
            s.push_priority("operator", target_tenant="operator", mode="rush", ratio=bad)
    s.push_priority("operator", target_tenant="operator", mode="rush", ratio=2)
    pend = [_work("o1", "operator", 1), _work("o2", "operator", 2), _work("o3", "operator", 3)]
    got = []
    rem = list(pend)
    while rem:
        chosen, _ = s.pick_next(rem, ())
        assert chosen is not None
        got.append(chosen.work_id)
        rem = [w for w in rem if w.work_id != chosen.work_id]
    assert got == ["o1", "o2", "o3"]


def test_passive_sysfs_sampler_parses_cards_and_filters_offbus(tmp_path):
    # Card 0: normal 72.5 C, 140 W; Card 1: hot warn 87.5 C, 165 W; Card 2: off-bus sentinel
    for name, ctype, aiclk, temp_mc, power_uw in (
        ("tenstorrent!0", "p150a", "1200", "72500", "140000000"),
        ("tenstorrent!1", "p150b", "1100", "87500", "165000000"),
        ("tenstorrent!2", "p150b", "4294967295", "65535999", "0"),
    ):
        d = tmp_path / name
        hw = d / "device" / "hwmon" / "hwmon0"
        hw.mkdir(parents=True)
        (d / "tt_card_type").write_text(ctype + "\n")
        (d / "tt_aiclk").write_text(aiclk + "\n")
        (hw / "temp1_input").write_text(temp_mc + "\n")
        (hw / "power1_input").write_text(power_uw + "\n")

    snap = sched.sample_tt_cards_passive(sysfs_root=tmp_path)
    assert snap is not None
    assert len(snap["cards"]) == 2
    assert snap["max_temp_c"] == 87.5
    assert snap["total_power_w"] == 305.0
    assert snap["over_warn_cards"] == ["tenstorrent!1"]
    assert snap["over_crit_cards"] == []
    assert snap["hottest_card"] == "tenstorrent!1"


def test_recipe_extraction_and_durable_sqlite_archive_insights(tmp_path):
    graph = {
        "1": {
            "class_type": "TTMiniMaxH3GenerateRemote",
            "inputs": {
                "mode": "text_to_video",
                "duration": "5.9s (121 frames)",
                "canvas": "1280x704",
                "steps": 24,
                "positive_prompt": "Dawn desert dunes",
            },
        }
    }
    rec = sched.extract_graph_recipe(graph)
    assert rec["model"] == "TTMiniMaxH3GenerateRemote"
    assert rec["width"] == 1280 and rec["height"] == 704
    assert rec["frames"] == 121 and rec["steps"] == 24

    clk = _FakeClock()
    log_p = tmp_path / "video_events.jsonl"
    arch_p = tmp_path / "archive.sqlite"
    tlog = sched.TelemetryLog(log_p, wall_ms_fn=clk.wall_ms, archive_path=arch_p)
    hw_reads = iter([
        {"max_temp_c": 74.0, "total_power_w": 520.0, "hottest_card": "tenstorrent!2", "over_warn_cards": [], "over_crit_cards": []},
        {"max_temp_c": 87.2, "total_power_w": 610.0, "hottest_card": "tenstorrent!3", "over_warn_cards": ["tenstorrent!3"], "over_crit_cards": []},
        {"max_temp_c": 70.0, "total_power_w": 480.0, "hottest_card": "tenstorrent!0", "over_warn_cards": [], "over_crit_cards": []},
        {"max_temp_c": 75.0, "total_power_w": 500.0, "hottest_card": "tenstorrent!0", "over_warn_cards": [], "over_crit_cards": []},
    ])
    s = sched.FairQueueScheduler(clock=clk, wall_ms_fn=clk.wall_ms, telemetry=tlog, hw_sampler=lambda: next(hw_reads))

    # Job 1: operator video (hot warn 87.2 C)
    s.note_enqueued("j1", tenant="operator", source="studio", summary="t2v 121f", recipe=rec)
    clk.advance(10.0)
    w1 = _work("j1", "operator", 1)
    s.pick_next([w1], ())
    clk.advance(110.0)
    s.note_finished("j1", status="success", est_s=100.0, render_s=110.0)

    # Stack switch event (30s)
    tlog.record("stack_switch", actor="system", target={"from_stack": "h3image", "to_stack": "flux3"}, detail="switch", metrics={"switch_s": 30.0})

    # Job 2: friend video after 20s idle gap
    clk.advance(20.0)
    s.note_enqueued("j2", tenant="friend", source="friend-ui", summary="i2v 61f", recipe={"model": "TTMiniMaxH3GenerateRemote", "width": 1280, "height": 704, "frames": 61, "steps": 20})
    clk.advance(5.0)
    w2 = _work("j2", "friend", 2)
    s.pick_next([w2], ())
    clk.advance(60.0)
    s.note_finished("j2", status="success", est_s=58.0, render_s=60.0)

    # Advance 5 days and prune the 2-day JSONL log -> JSONL drops old items, SQLite archive KEEPS them!
    clk.advance(5 * 86400.0)
    tlog.prune(now_ms=clk.wall_ms())
    assert tlog.recent_tasks(now_ms=clk.wall_ms()) == []

    arch = sched.OptimizationArchive(arch_p, wall_ms_fn=clk.wall_ms)
    ins = arch.insights(days=30, now_ms=clk.wall_ms())
    assert ins["ok"] is True
    assert ins["total_jobs"] == 2
    assert ins["success_rate_pct"] == 100.0
    assert ins["busy_s"] == 170.0
    assert ins["switch_s"] == 30.0
    assert ins["stack_switches"]["count"] == 1
    assert ins["thermal"]["max_temp_c"] == 87.2
    assert ins["thermal"]["jobs_over_86c"] == 1
    assert ins["thermal"]["jobs_over_90c"] == 0
    assert ins["thermal"]["hottest_card"] == "tenstorrent!3"
    assert ins["by_tenant"]["operator"]["jobs"] == 1
    assert ins["by_tenant"]["friend"]["jobs"] == 1
    assert ins["by_model"]["TTMiniMaxH3GenerateRemote"]["jobs"] == 2
    assert len(ins["daily"]) >= 1


def test_floor18_scheduler_hardening_and_archive_bounds(tmp_path: Path) -> None:
    """Floor 18 Wave 2 (#13-#31): rush cap=3, burst saturation, pause_origin, tenant atomic_group, archive merged-idle, off-bus power, token perms."""
    clk = _FakeClock()

    # #13: mode='rush', cap=3 must actually honor cap=3 (previously silently dropped because cap == DEFAULT_PRIORITY_CAP!)
    s = sched.FairQueueScheduler(clock=clk, wall_ms_fn=clk.wall_ms, hw_sampler=lambda: None)
    ord_r = s.push_priority("operator", target_tenant="operator", mode="rush", cap=3, ratio=2)
    assert ord_r.cap == 3
    ord_c = s.push_priority("friend", target_tenant="friend", mode="cap")
    assert ord_c.cap == sched.DEFAULT_PRIORITY_CAP

    # #14: solo rush saturates burst_used at ratio -> yields immediately when non-matching item arrives (even when no rush items remain!)
    s_rush = sched.FairQueueScheduler(clock=clk, wall_ms_fn=clk.wall_ms, hw_sampler=lambda: None)
    s_rush.push_priority("operator", target_tenant="operator", mode="rush", ratio=2)
    for wid, seq in (("o1", 1), ("o2", 2), ("o3", 3)):
        ch, wk = s_rush.pick_next([_work(wid, "operator", seq)], ())
        assert ch is not None and ch.work_id == wid and wk is None
        s_rush.note_finished(wid, status="success", render_s=1.0)
    # Now only a friend item is pending after a full solo burst -> immediate rush_yield_rr, ZERO 20s handoff grace stall!
    ch_f, wk_f = s_rush.pick_next([_work("f1", "friend", 4)], ())
    assert ch_f is not None and ch_f.work_id == "f1" and wk_f is None

    # #16: ExternalTask pause_origin distinguishes priority vs manual pause
    ext = sched.ExternalTaskRegistry(clock=clk, wall_ms_fn=clk.wall_ms)
    ext.register("t-prio", name="PrioJob", tenant="operator", resumable=True)
    ext.register("t-man", name="ManualJob", tenant="operator", resumable=True)
    ext.on_priority_pushed(actor="friend", reason="priority:b1")
    ext.request_pause("t-man", actor="operator", reason="manual")
    assert ext.on_priority_cleared(actor="friend") == ["t-prio"]
    ext.set_state("t-man", "paused")
    hb_m = ext.heartbeat("t-man", priority_active=False, cards_idle_for_resume=True)
    assert hb_m["action"] == "wait" and hb_m["reason"] == "manual_pause"
    ext.resume_task("t-man", actor="operator")
    hb_m2 = ext.heartbeat("t-man", priority_active=False, cards_idle_for_resume=True)
    assert hb_m2["action"] == "resume"

    # #18: hold_mode='all' overrides atomic_group AND atomic_group is tenant-scoped
    s_ag = sched.FairQueueScheduler(clock=clk, wall_ms_fn=clk.wall_ms, hw_sampler=lambda: None)
    w_o1 = sched.QueuedWork(work_id="o1", kind="video", tenant="operator", seq=1, atomic_group="shared")
    w_o2 = sched.QueuedWork(work_id="o2", kind="video", tenant="operator", seq=2, atomic_group="shared")
    w_f1 = sched.QueuedWork(work_id="f1", kind="video", tenant="friend", seq=3, atomic_group="shared")
    c1, _ = s_ag.pick_next([w_o1, w_o2, w_f1], ())
    assert c1 is not None and c1.work_id == "o1"
    s_ag.set_external_hold(10.0, mode="all", reason="ext", actor="system")
    c_held, w_held = s_ag.pick_next([w_o2, w_f1], ())
    assert c_held is None and w_held is not None and w_held > 0.0
    s_ag.set_external_hold(0.0, mode="all", reason="done", actor="system")
    # Operator's atomic_group='shared' completes o2, then does NOT hijack f1 across tenant boundary
    c2, _ = s_ag.pick_next([w_o2, w_f1], ())
    assert c2 is not None and c2.work_id == "o2"

    # #19: untrusted unknown UID never inherits OPERATOR
    t_rem, _ = sched.resolve_caller_attribution(uid=None, my_uid=1000, tenant_uids={1001: "friend"}, owner_token_valid=False)
    t_uid, _ = sched.resolve_caller_attribution(uid=2000, my_uid=1000, tenant_uids={1001: "friend"}, owner_token_valid=False)
    assert t_rem == "remote" and t_uid == "uid-2000"

    # #22/#23/#30: OptimizationArchive merged-interval idle_s across overlapping processes + write_errors + WAL bytes
    arch = sched.OptimizationArchive(tmp_path / "merged.sqlite", wall_ms_fn=clk.wall_ms)
    try:
        # Video job [100, 160] (60s) and overlapping Image job [120, 180] (60s), then Video job [200, 240] (40s) -> merged gap is 20s!
        arch.record_event({"type": "finish", "ts_ms": 160_000, "actor": "operator", "target": {"kind": "video", "work_id": "v1"}, "metrics": {"status": "success", "render_s": 60.0}})
        arch.record_event({"type": "finish", "ts_ms": 180_000, "actor": "friend", "target": {"kind": "image", "work_id": "i1"}, "metrics": {"status": "success", "render_s": 60.0}})
        arch.record_event({"type": "finish", "ts_ms": 240_000, "actor": "operator", "target": {"kind": "video", "work_id": "v2"}, "metrics": {"status": "success", "render_s": 40.0}})
        ins = arch.insights(days=7, now_ms=250_000)
        assert ins["idle_s"] == 20.0
        assert ins["write_errors"] == 0
        assert ins["archive_bytes"] > 0
    finally:
        arch.close()

    # #24: hold_start dedup on lease refresh
    s_h = sched.FairQueueScheduler(clock=clk, wall_ms_fn=clk.wall_ms, hw_sampler=lambda: None)
    s_h.set_external_hold(10.0, mode="all", reason="ext", actor="system")
    s_h.set_external_hold(10.0, mode="all", reason="ext", actor="system")
    h_evs = [e for e in s_h.telemetry.recent(limit=50, now_ms=clk.wall_ms()) if e["type"] == "hold_start"]
    assert len(h_evs) == 1

    # #25: Custom canvas/duration + TTMiniMaxH3CinemaSampler steps/tier extraction
    g_custom = {
        "1": {"class_type": "TTMiniMaxH3StackLoader", "inputs": {"mode": "fl2va", "canvas": "Custom", "custom_width": 960, "custom_height": 544, "duration": "Custom", "custom_frames": 73}},
        "2": {"class_type": "TTMiniMaxH3CinemaSampler", "inputs": {"steps_override": 16, "tier": "cinema16"}},
    }
    rec_c = sched.extract_graph_recipe(g_custom)
    assert rec_c["width"] == 960 and rec_c["height"] == 544 and rec_c["frames"] == 73 and rec_c["steps"] == 16 and rec_c["tier"] == "cinema16"
    sum_c, _ = sched.extract_graph_task_info(g_custom)
    assert sum_c is not None and "960x544" in sum_c and "73f" in sum_c

    # #27: off-bus 0xFFFFFFFF power1_input card is skipped
    sysfs = tmp_path / "sysfs"
    hw_bad = sysfs / "tenstorrent!0" / "device" / "hwmon" / "hwmon0"
    hw_bad.mkdir(parents=True)
    (sysfs / "tenstorrent!0" / "tt_aiclk").write_text("1200\n")
    (hw_bad / "temp1_input").write_text("55000\n")
    (hw_bad / "power1_input").write_text("4294967295\n")
    assert sched.sample_tt_cards_passive(sysfs_root=sysfs) is None

    # #28: parse_int_range strictness
    assert sched.parse_int_range("5", 1, 10, "x") == 5
    for bad_v in (True, False, None, 1.5, float("nan"), 0, 11, "abc"):
        with pytest.raises(sched.BadSchedulerInputError):
            sched.parse_int_range(bad_v, 1, 10, "x")

    # #29: view() uses _work_started_at so long queue wait doesn't mark active render false late=True
    s_v = sched.FairQueueScheduler(clock=clk, wall_ms_fn=clk.wall_ms, hw_sampler=lambda: None)
    s_v.note_enqueued("w1", tenant="operator", created_ms=clk.wall_ms())
    clk.advance(500.0)
    w1 = _work("w1", "operator", 1)
    s_v.pick_next([w1], ())
    clk.advance(10.0)
    hist_one = {
        "old": {
            "status": {"status_str": "success", "messages": [["execution_start", {"timestamp": 1000}], ["execution_success", {"timestamp": 61000}]]},
            "prompt": [0, "old", {}],
        }
    }
    vw = s_v.view([], [w1], hist_one, clk.wall_ms())
    assert vw["now"] is not None and vw["now"]["late"] is False and vw["now"]["elapsed_s"] == 10.0

    # #31: read_owner_token/verify_owner_token reject world-readable file; peer_uid accepts TCP state 04/05
    tok = tmp_path / "owner.tok"
    tok.write_text("a" * 32 + "\n", encoding="utf-8")
    os.chmod(tok, 0o644)
    assert sched.read_owner_token(tok) is None
    assert sched.verify_owner_token(tok, "a" * 32) is False
    os.chmod(tok, 0o600)
    assert sched.verify_owner_token(tok, "a" * 32) is True
    tcp_f = tmp_path / "tcp_fin"
    tcp_f.write_text(
        "  sl local rem st tx rx tr tm retrnsmt uid timeout inode\n"
        "   0: 0100007F:D432 0100007F:2005 04 0:0 0:0 0 1001 0 99\n",
        encoding="utf-8",
    )
    assert sched.peer_uid(("127.0.0.1", 54322), ("127.0.0.1", 8197), table=tcp_f) == 1001

    # /saudit VULN-4: non-UTF8 0600 token file must not double-close FD
    bad_tok = tmp_path / "bad_utf8.tok"
    bad_tok.write_bytes(b"\xff\xfe" * 16)
    os.chmod(bad_tok, 0o600)
    assert sched.read_owner_token(bad_tok) is None

    # /saudit VULN-6: pre-existing root-owned /tmp parent dir must work for TelemetryLog + OptimizationArchive
    tmp_log = Path("/tmp") / f".h3_test_saudit_{os.getpid()}.jsonl"
    tmp_db = Path("/tmp") / f".h3_test_saudit_{os.getpid()}.sqlite"
    t_tmp = sched.TelemetryLog(tmp_log, wall_ms_fn=clk.wall_ms, archive_path=tmp_db)
    try:
        t_tmp.record("finish", actor="operator", target={"kind": "video", "work_id": "vtmp"}, metrics={"status": "success", "render_s": 5.0})
        assert t_tmp.archive is not None
        ins_tmp = t_tmp.archive.insights(days=7, now_ms=clk.wall_ms())
        assert ins_tmp["total_jobs"] == 1 and ins_tmp["write_errors"] == 0
    finally:
        t_tmp.close()
        for suf in ("", "-wal", "-shm"):
            for base_p in (tmp_log, tmp_db):
                try:
                    Path(f"{base_p}{suf}").unlink()
                except FileNotFoundError:
                    pass

    # /saudit VULN-9: non-operator cannot resume operator-owned or operator-paused external task
    ext2 = sched.ExternalTaskRegistry(clock=clk, wall_ms_fn=clk.wall_ms)
    ext2.register("t-op", name="OpTask", tenant="operator", resumable=True)
    ext2.request_pause("t-op", actor="operator", reason="manual")
    with pytest.raises(sched.SchedulerError, match="Only the operator"):
        ext2.resume_task("t-op", actor="friend")


def test_floor19_scheduler_rush_hold_grace_eta_heartbeat_and_sqlite_gc(tmp_path: Path) -> None:
    """Floor 19 #29/#30: rush_yield_rr obeys non_priority hold, view() includes arm/handoff grace, heartbeat clears stale priority pause, GC closes SQLite cleanly."""
    import gc

    clk = _FakeClock()

    # 1. OptimizationArchive GC finalizer & context manager leave zero ResourceWarning
    db_p = tmp_path / "gc_test.sqlite"
    with sched.OptimizationArchive(db_p, wall_ms_fn=clk.wall_ms) as arch:
        arch.record_event({
            "ts_ms": clk.wall_ms(),
            "type": "finish",
            "actor": "operator",
            "target": {"kind": "video", "work_id": "v1"},
            "metrics": {"status": "success", "render_s": 12.0},
        })
    # Also create an archive without explicit close() and force GC -> finalizer must close cleanly
    arch2 = sched.OptimizationArchive(tmp_path / "gc_auto.sqlite", wall_ms_fn=clk.wall_ms)
    arch2.insights(days=1, now_ms=clk.wall_ms())
    del arch2
    gc.collect()

    # 2. rush_yield_rr MUST NOT dispatch non-priority work while hold_mode='non_priority' is active (both branches)
    with sched.FairQueueScheduler(kind="video", clock=clk, wall_ms_fn=clk.wall_ms, arm_grace_s=30.0, handoff_grace_s=15.0) as s:
        s.push_priority("operator", target_tenant="operator", mode="rush", ratio=1)
        w_op1 = sched.QueuedWork(work_id="op1", kind="video", tenant="operator", seq=1)
        w_op2 = sched.QueuedWork(work_id="op2", kind="video", tenant="operator", seq=2)
        w_fr1 = sched.QueuedWork(work_id="fr1", kind="video", tenant="friend", seq=3)
        c1, _ = s.pick_next([w_op1, w_op2, w_fr1], ())
        assert c1 is not None and c1.work_id == "op1"  # burst_used == 1 == ratio
        s.set_external_hold(10.0, mode="non_priority", reason="image_yield", actor="system")
        # Branch 1 (matches exist): must dispatch op2 instead of yielding to fr1 under non_priority hold
        c2, _ = s.pick_next([w_op2, w_fr1], ())
        assert c2 is not None and c2.work_id == "op2"
        # Branch 2 (no matches, handoff grace elapsed): must hold fr1 instead of rush_yield_rr
        clk.advance(2.0)  # hold still has 8s left; handoff grace still has 13s left
        c3, wake3 = s.pick_next([w_fr1], ())
        assert c3 is None and wake3 is not None and wake3 > 0.0

        # 3. view().if_sent_now includes active arm/handoff grace for non-matching tenant
        vw = s.view([], [], {}, clk.wall_ms(), known_tenants=("operator", "friend"))
        assert vw["if_sent_now"]["friend"] is not None and vw["if_sent_now"]["friend"] >= 12.0

    # 4. ExternalTaskRegistry.heartbeat clears stale pause_origin='priority' when priority clears, preserves 'manual'
    ext = sched.ExternalTaskRegistry(clock=clk, wall_ms_fn=clk.wall_ms)
    ext.register("t-prio", name="TrainA", tenant="operator", resumable=True)
    ext.on_priority_pushed(actor="operator", reason="priority_active")
    hb_clr = ext.heartbeat("t-prio", priority_active=False)
    assert hb_clr["action"] == "continue" and hb_clr["task"]["pause_requested"] is False

    ext.register("t-man", name="TrainB", tenant="operator", resumable=True)
    ext.request_pause("t-man", actor="operator", reason="user_click")
    hb_man = ext.heartbeat("t-man", priority_active=False)
    assert hb_man["action"] == "pause" and hb_man["task"]["pause_origin"] == "manual"

