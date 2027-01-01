# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Tests for scalable N-tenant fair round-robin & batch-priority card task scheduler."""

from __future__ import annotations

import contextlib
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
    try:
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
    finally:
        log.close()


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
    try:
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
    finally:
        tl.close()

    # Symlink refusal (O_NOFOLLOW)
    victim = tmp_path / "victim.txt"
    victim.write_text("KEEP", encoding="utf-8")
    sym = tmp_path / "sym.jsonl"
    sym.symlink_to(victim)
    tl_sym = sched.TelemetryLog(sym, wall_ms_fn=clk.wall_ms, retention_s=2 * 86400.0)
    try:
        tl_sym.record("priority_push", actor="friend", target={"tenant": "friend"}, detail="test")
        assert victim.read_text(encoding="utf-8") == "KEEP"
    finally:
        tl_sym.close()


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
    for src_rel in (
        "h3_queue_scheduler.py",
        "tt_minimax_h3/queue_gate.py",
        "test_h3_queue_scheduler.py",
        "h3_video_api.py",
        "h3_image_engine.py",
        "h3_image_codec.py",
        "h3_image_http.py",
        "h3_upscale.py",
        "h3_upscale_fusion.py",
        "h3_upscale_seedvr2_scripts.py",
        "h3_upscale_usdu.py",
    ):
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
            self._json(404, {"ok": False})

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
    try:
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
    finally:
        tlog.close()

    # Reload from disk into a fresh TelemetryLog -> counts, waits, and recent_tasks MUST survive restart!
    tlog2 = sched.TelemetryLog(log_p, wall_ms_fn=clk.wall_ms)
    try:
        summ = tlog2.summary(now_ms=clk.wall_ms())
        assert summ["dispatched_by_kind_tenant"].get("video:friend") == 1
        assert summ["avg_queue_wait_s"] == 4.0 and summ["max_queue_wait_s"] == 4.0
        tasks = tlog2.recent_tasks(now_ms=clk.wall_ms())
        assert len(tasks) == 1
        assert tasks[0]["owner"] == "friend" and tasks[0]["source"] == "friend-ui"
        assert tasks[0]["summary"] == "t2va 5f 1280x704" and tasks[0]["prompt_preview"] == "red sphere"
        assert tasks[0]["wait_s"] == 4.0 and tasks[0]["render_s"] == 6.0 and tasks[0]["status"] == "success"
    finally:
        tlog2.close()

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
    try:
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
        try:
            presses2 = tlog2.recent(limit=500, event_types=sched.PRESS_EVENT_TYPES, now_ms=clk.wall_ms())
            tasks2 = tlog2.recent_tasks(limit=500, now_ms=clk.wall_ms())
            assert len(presses2) == 500 and len(tasks2) == 500
        finally:
            tlog2.close()

        # View caps waiting list to next 500 while exposing exact waiting_total=620
        pend = [_work(f"q{i}", "operator" if i % 2 == 0 else "friend", i + 1) for i in range(620)]
        v = s.view(pend, (), {}, clk.wall_ms())
        assert len(v["waiting"]) == 500
        assert v["waiting_total"] == 620
        assert len(v["recent_events"]) == 500
        assert len(v["recent_tasks"]) == 500
    finally:
        tlog.close()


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
    assert rec["model"] == "minimax_h3"
    assert rec["width"] == 1280 and rec["height"] == 704
    assert rec["frames"] == 121 and rec["steps"] == 24

    clk = _FakeClock()
    log_p = tmp_path / "video_events.jsonl"
    arch_p = tmp_path / "archive.sqlite"
    tlog = sched.TelemetryLog(log_p, wall_ms_fn=clk.wall_ms, archive_path=arch_p)
    try:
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
    finally:
        tlog.close()

    with sched.OptimizationArchive(arch_p, wall_ms_fn=clk.wall_ms) as arch:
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
        assert ins["by_model"]["minimax_h3"]["jobs"] == 2
        assert len(ins["daily"]) >= 1


def test_floor18_scheduler_hardening_and_archive_bounds(tmp_path: Path, monkeypatch) -> None:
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

    # /saudit VULN-6: pre-existing root-owned parent dir must work for TelemetryLog + OptimizationArchive
    root_parent = tmp_path / "sim_root_parent"
    root_parent.mkdir(mode=0o777)
    real_lstat = Path.lstat
    foreign_uid = 0 if os.getuid() != 0 else 65534

    def _fake_lstat(self_p: Path, *args, **kwargs):
        st = real_lstat(self_p, *args, **kwargs)
        if self_p == root_parent:
            return os.stat_result((st.st_mode, st.st_ino, st.st_dev, st.st_nlink, foreign_uid, st.st_gid, st.st_size, st.st_atime, st.st_mtime, st.st_ctime))
        return st

    monkeypatch.setattr(Path, "lstat", _fake_lstat)
    tmp_log = root_parent / "saudit.jsonl"
    tmp_db = root_parent / "saudit.sqlite"
    t_tmp = sched.TelemetryLog(tmp_log, wall_ms_fn=clk.wall_ms, archive_path=tmp_db)
    try:
        t_tmp.record("finish", actor="operator", target={"kind": "video", "work_id": "vtmp"}, metrics={"status": "success", "render_s": 5.0})
        assert t_tmp.archive is not None
        ins_tmp = t_tmp.archive.insights(days=7, now_ms=clk.wall_ms())
        assert ins_tmp["total_jobs"] == 1 and ins_tmp["write_errors"] == 0
    finally:
        t_tmp.close()
        monkeypatch.undo()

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

        # 3. Rush yields zero-idle (only active non_priority hold=8s delays friend); full mode includes arm/handoff grace
        vw = s.view([], [], {}, clk.wall_ms(), known_tenants=("operator", "friend"))
        assert vw["if_sent_now"]["friend"] == pytest.approx(8.0)
        s.push_priority("operator", target_tenant="operator", mode="full")
        vw_full = s.view([], [], {}, clk.wall_ms(), known_tenants=("operator", "friend"))
        assert vw_full["if_sent_now"]["friend"] is not None and vw_full["if_sent_now"]["friend"] >= 29.0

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



def test_model_name_normalization_tier_steps_and_image_recipe_eta(tmp_path: Path) -> None:
    """A1 polish: clean model labels, tier-default steps, and recipe-keyed image ETAs without cross-contamination."""
    # 1. Canonical model labels + tier steps extraction when steps_override == 0
    g_vid = {
        "1": {
            "class_type": "TTMiniMaxH3StackLoader",
            "inputs": {
                "mode": "fl2va — Image / Text",
                "canvas": "Custom",
                "custom_width": 1280,
                "custom_height": 704,
                "duration": "Custom",
                "custom_frames": 73,
            },
        },
        "2": {
            "class_type": "TTMiniMaxH3CinemaSampler",
            "inputs": {"steps_override": 0, "tier": "Fast-48s Pristine (10st res_2m, sh=8.0)"},
        },
    }
    rec_v = sched.extract_graph_recipe(g_vid)
    assert rec_v["model"] == "minimax_h3"
    assert rec_v["mode"] == "fl2va"
    assert rec_v["width"] == 1280 and rec_v["height"] == 704 and rec_v["frames"] == 73
    assert rec_v["steps"] == 10

    assert sched.normalize_model_name("TTMiniMaxH3StackLoader") == "minimax_h3"
    assert sched.normalize_model_name("TTMiniMaxH3GenerateRemote") == "minimax_h3"
    assert sched.normalize_model_name("TTMiniMaxH3ImageGenerate") == "h3image"
    assert sched.normalize_model_name("TTFlux3Generate") == "flux3"
    assert sched.normalize_model_name("h3image") == "h3image"

    # Legacy raw node-name rows normalize inside OptimizationArchive.insights()
    clk = _FakeClock()
    with sched.OptimizationArchive(tmp_path / "norm.sqlite", wall_ms_fn=clk.wall_ms) as arch:
        arch.record_event({
            "ts_ms": clk.wall_ms(),
            "type": "finish",
            "actor": "operator",
            "target": {"kind": "video", "work_id": "v_old", "recipe": {"model": "TTMiniMaxH3StackLoader"}},
            "metrics": {"status": "success", "render_s": 66.0},
        })
        ins = arch.insights(days=7, now_ms=clk.wall_ms())
        assert "minimax_h3" in ins["by_model"]
        assert "TTMiniMaxH3StackLoader" not in ins["by_model"]
        assert ins["by_model"]["minimax_h3"]["jobs"] == 1

    # 2. Image ETAs keyed by (model, width, height, steps, refs, batch_n) with refs-tier fallback
    s = sched.FairQueueScheduler(kind="image", clock=clk, wall_ms_fn=clk.wall_ms, hw_sampler=lambda: None)
    r_0ref = {"model": "h3image", "width": 2048, "height": 1120, "steps": 6, "refs": 0, "batch_n": 1}
    r_16ref = {"model": "h3image", "width": 2048, "height": 2048, "steps": 6, "refs": 16, "batch_n": 1}
    r_2ref = {"model": "h3image", "width": 2560, "height": 1408, "steps": 6, "refs": 2, "batch_n": 1}
    r_3ref = {"model": "h3image", "width": 2560, "height": 1408, "steps": 6, "refs": 3, "batch_n": 1}
    r_4k = {"model": "h3image", "width": 4096, "height": 4096, "steps": 12, "refs": 0, "batch_n": 1}

    # Record 2048x1120 0ref (~3.0s) and 2048x2048 16ref (~30.0s) and 2560x1408 2ref (~32.0s)
    for wid, rec, dur in (("i1", r_0ref, 3.0), ("i2", r_16ref, 30.0), ("i3", r_2ref, 32.0)):
        s.note_enqueued(wid, tenant="operator", recipe=rec)
        w = sched.QueuedWork(work_id=wid, kind="image", tenant="operator", seq=s.seq_for(wid))
        s.pick_next([w], ())
        clk.advance(dur)
        s.note_finished(wid, status="success", render_s=dur)

    # Exact matches stay isolated (no cross-contamination from last_s!)
    assert s.estimate_for_recipe(r_0ref) == 3.0
    assert s.estimate_for_recipe(r_16ref) == 30.0
    assert s.estimate_for_recipe(r_2ref) == 32.0
    # Unseen 4K 12st 0ref must NOT inherit 30s/32s from a different resolution/ref bucket
    assert s.estimate_for_recipe(r_4k) is None
    # Same resolution/steps small-ref tier (3ref) falls back to 2ref (~32.0s), NOT 0ref (3.0s)
    assert s.estimate_for_recipe(r_3ref) == 32.0

    # Once 3ref finishes at 22.8s, exact key takes over for future 3ref runs while 2ref stays 32.0s
    s.note_enqueued("i4", tenant="friend", recipe=r_3ref)
    w4 = sched.QueuedWork(work_id="i4", kind="image", tenant="friend", seq=s.seq_for("i4"))
    s.pick_next([w4], ())
    clk.advance(22.8)
    s.note_finished("i4", status="success", render_s=22.8)
    assert s.estimate_for_recipe(r_3ref) == 22.8
    assert s.estimate_for_recipe(r_2ref) == 32.0

    # FairQueueScheduler.view() uses recipe ETAs for queued/running image jobs even when history={}
    s.note_enqueued("q_run", tenant="operator", recipe=r_16ref, created_ms=clk.wall_ms())
    w_run = sched.QueuedWork(work_id="q_run", kind="image", tenant="operator", seq=s.seq_for("q_run"))
    s.pick_next([w_run], ())
    clk.advance(5.0)
    s.note_enqueued("q_wait", tenant="friend", recipe=r_0ref, created_ms=clk.wall_ms())
    w_wait = sched.QueuedWork(work_id="q_wait", kind="image", tenant="friend", seq=s.seq_for("q_wait"))
    vw = s.view([w_wait], [w_run], {}, clk.wall_ms())
    assert vw["now"] is not None and vw["now"]["est_s"] == 30.0 and vw["now"]["left_s"] == 25.0
    assert vw["waiting"][0]["lasts_s"] == 3.0 and vw["waiting"][0]["starts_in_s"] == 25.0


def test_refinements_1_2_3_4_archive_warmstart_switch_dedup_client_and_hardware(tmp_path: Path) -> None:
    """Refinements 1-4: archive refs/batch_n migration + warm-start ETAs, CLI switch dedup, SchedulerTaskClient, passive hardware strip."""
    import http.server
    import json as _json
    import sqlite3
    import threading
    import h3_video_api as vapi

    clk = _FakeClock()

    # --- Ref 4: migrate legacy DB (without refs/batch_n), backfill from summary, warm-start new scheduler ---
    db_p = tmp_path / "warm.sqlite"
    con = sqlite3.connect(db_p)
    con.execute(
        """CREATE TABLE job_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts_ms INTEGER NOT NULL, created_ms INTEGER,
            work_id TEXT, kind TEXT NOT NULL, tenant TEXT NOT NULL, source TEXT, batch_id TEXT,
            status TEXT NOT NULL, wait_s REAL, render_s REAL, est_s REAL, est_err_s REAL,
            idle_gap_s REAL, model TEXT, mode TEXT, width INTEGER, height INTEGER, frames INTEGER,
            steps INTEGER, peak_temp_c REAL, peak_power_w REAL, hot_warn INTEGER DEFAULT 0,
            hot_crit INTEGER DEFAULT 0, hottest_card TEXT, summary TEXT
        )"""
    )
    con.execute(
        "INSERT INTO job_runs (ts_ms, work_id, kind, tenant, status, render_s, model, width, height, steps, summary) "
        "VALUES (?, 'leg1', 'image', 'friend', 'success', 29.5, 'h3image', 2560, 1408, 6, 'image 2560x1408 6st 2ref')",
        (clk.wall_ms(),),
    )
    con.commit()
    con.close()

    tlog1 = sched.TelemetryLog(tmp_path / "image_events.jsonl", wall_ms_fn=clk.wall_ms, archive_path=db_p)
    try:
        # New write populates refs + batch_n columns cleanly after auto-migration
        s1 = sched.FairQueueScheduler(kind="image", clock=clk, wall_ms_fn=clk.wall_ms, telemetry=tlog1, hw_sampler=lambda: None)
        # Immediately warm-seeded from legacy row's summary ('2ref')!
        assert s1.estimate_for_recipe({"model": "h3image", "width": 2560, "height": 1408, "steps": 6, "refs": 2, "batch_n": 1}) == 29.5
        assert s1.estimate_for_recipe({"model": "h3image", "width": 2560, "height": 1408, "steps": 6, "refs": 3, "batch_n": 1}) == 29.5
        # Write a fresh 0-ref run and restart a brand-new scheduler instance
        rec0 = {"model": "h3image", "width": 2048, "height": 1120, "steps": 6, "refs": 0, "batch_n": 1}
        s1.note_enqueued("new0", tenant="operator", recipe=rec0)
        w0 = sched.QueuedWork(work_id="new0", kind="image", tenant="operator", seq=s1.seq_for("new0"))
        s1.pick_next([w0], ())
        clk.advance(3.2)
        s1.note_finished("new0", status="success", render_s=3.2)
    finally:
        tlog1.close()

    tlog2 = sched.TelemetryLog(tmp_path / "image_events2.jsonl", wall_ms_fn=clk.wall_ms, archive_path=db_p)
    try:
        s2 = sched.FairQueueScheduler(kind="image", clock=clk, wall_ms_fn=clk.wall_ms, telemetry=tlog2, hw_sampler=lambda: None)
        assert s2.estimate_for_recipe({"model": "h3image", "width": 2048, "height": 1120, "steps": 6, "refs": 0, "batch_n": 1}) == 3.2
        assert s2.estimate_for_recipe({"model": "h3image", "width": 2560, "height": 1408, "steps": 6, "refs": 2, "batch_n": 1}) == 29.5
    finally:
        tlog2.close()

    # --- Ref 1: record_stack_switch_to_archive + ready_file cold-restart dedup ---
    sw_db = tmp_path / "sw.sqlite"
    assert sched.record_stack_switch_to_archive(
        "flux3", "h3image", 42.5, actor="operator", archive_path=sw_db, wall_ms_fn=clk.wall_ms
    ) is True
    with sched.OptimizationArchive(sw_db, wall_ms_fn=clk.wall_ms) as arch_sw:
        assert arch_sw.has_recent_switch(within_s=30.0, now_ms=clk.wall_ms()) is True
        ins_sw = arch_sw.insights(days=7, now_ms=clk.wall_ms())
        assert ins_sw["stack_switches"]["count"] == 1
        assert ins_sw["stack_switches"]["total_switch_s"] == 42.5

    # Ready-file watcher records out-of-band restart once, and deduplicates against recent switches
    ready_p = tmp_path / "h6.ready"
    ready_p.write_text(_json.dumps({"ckpt": "/models/minimax_h3_fl2va_pruned_bf16.safetensors", "profile": "bfp8_sparse", "dram_free_mib_per_card": 9100.0, "warmup_elapsed_s": 21.4}), encoding="utf-8")
    cfg = vapi.GatewayConfig(
        host="127.0.0.1",
        port=0,
        comfy_url="http://127.0.0.1:9",
        comfy_input_dir=tmp_path,
        comfy_output_dir=tmp_path,
        ready_file=ready_p,
        image_backend_url="http://127.0.0.1:9",
        scheduler_log_path=tmp_path / "gw_events.jsonl",
    )
    coord = vapi._SchedulerCoordinator(cfg)
    try:
        # First poll establishes baseline ready_file mtime; second poll after rewrite logs 1 restart
        coord._observe_ready_file_restart(now_ms=clk.wall_ms())
        time.sleep(0.02)
        ready_p.write_text(_json.dumps({"ckpt": "/models/minimax_h3_ref2va_pruned_bf16.safetensors", "profile": "bfp8_sparse", "dram_free_mib_per_card": 9250.0, "warmup_elapsed_s": 19.8}), encoding="utf-8")
        clk.advance(40.0)
        assert coord._observe_ready_file_restart(now_ms=clk.wall_ms()) is True
        # Second change within 15s of recorded switch is deduplicated
        time.sleep(0.02)
        ready_p.write_text(_json.dumps({"ckpt": "/models/minimax_h3_ref2va_pruned_bf16.safetensors", "profile": "bfp8_sparse", "warmup_elapsed_s": 19.8}), encoding="utf-8")
        clk.advance(5.0)
        assert coord._observe_ready_file_restart(now_ms=clk.wall_ms()) is False
        ins_gw = coord.telemetry.archive.insights(days=7, now_ms=clk.wall_ms())
        assert ins_gw["stack_switches"]["count"] == 1
        assert ins_gw["stack_switches"]["total_switch_s"] == 19.8

        # --- Ref 3 (backend): passive hardware snapshot ---
        hw_warn = coord.hardware_snapshot(
            hw_sample={"max_temp_c": 87.2, "hottest_card": "tenstorrent!3", "total_power_w": 540.0, "cards": [{} for _ in range(4)]},
            stack_status={"active_stack": "h3image", "locked": False},
        )
        assert hw_warn["active_stack"] == "h3image"
        assert hw_warn["active_ckpt"] == "ref2va"
        assert hw_warn["active_profile"] == "bfp8_sparse"
        assert hw_warn["max_temp_c"] == 87.2
        assert hw_warn["temp_status"] == "warn"
        assert hw_warn["card_count"] == 4
        hw_crit = coord.hardware_snapshot(
            hw_sample={"max_temp_c": 91.0, "hottest_card": "tenstorrent!1", "total_power_w": 600.0, "cards": [{} for _ in range(4)]},
            stack_status={"active_stack": "flux3", "locked": True},
        )
        assert hw_crit["temp_status"] == "crit" and hw_crit["locked"] is True
    finally:
        coord.close()

    # --- Ref 2: SchedulerTaskClient HTTP contract + fail-open ---
    seen_reqs: list[tuple[str, dict]] = []
    hb_actions = iter(["continue", "pause", "wait", "resume"])

    class _StubHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = _json.loads(self.rfile.read(ln).decode() or "{}")
            seen_reqs.append((self.path, body))
            resp = {"ok": True}
            if self.path.endswith("/heartbeat"):
                resp["action"] = next(hb_actions, "continue")
            raw = _json.dumps(resp).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        cli = sched.SchedulerTaskClient(
            f"http://127.0.0.1:{srv.server_address[1]}",
            task_id="lora-test-1",
            name="LoRA R4 test",
            source="h3_lora_train",
            resumable=True,
        )
        assert cli.register(progress="init") is True
        assert cli.heartbeat("step 1/4")["action"] == "continue"
        assert cli.heartbeat("step 2/4")["action"] == "pause"
        assert cli.set_state("paused", progress="ckpt step 2") is True
        assert cli.heartbeat("paused")["action"] == "wait"
        assert cli.heartbeat("paused")["action"] == "resume"
        assert cli.set_state("running", progress="resumed step 2") is True
        assert cli.set_state("done", progress="4/4") is True
        assert seen_reqs[0][0] == "/scheduler/tasks/register"
        assert seen_reqs[0][1]["task_id"] == "lora-test-1"
    finally:
        srv.shutdown()
        srv.server_close()

    # Fail-open on unreachable port
    dead_cli = sched.SchedulerTaskClient("http://127.0.0.1:9", task_id="dead-1", name="Dead", timeout_s=0.3)
    assert dead_cli.register() is False
    assert dead_cli.heartbeat("step 1")["action"] == "continue"


def test_packs_abc_handoff_persistence_rush_eta_recipes_and_restart_fix(tmp_path: Path) -> None:
    """Packs A/B/C: CardServiceHandoff + refcnt guard, pause-time exclusion, priority persistence, waiting ETA hold/grace, rush zero-idle, ready_file load_s fix, lock_reason, by_recipe."""
    import json as _json
    import h3_video_api as vapi

    clk = _FakeClock()

    # 1. CardServiceHandoff: pause -> wait refcnt=0 -> suspend lock -> start inference; resume -> stop -> wait refcnt=0 -> restore lock
    lock_p = tmp_path / "h3_stack.lock"
    lock_p.write_text(_json.dumps({"locked": True, "reason": "lora-run-1"}), encoding="utf-8")
    cmds: list[list[str]] = []
    refcnt_vals = iter([0, 0])
    handoff = sched.CardServiceHandoff(
        stack="h3image",
        lock_file=lock_p,
        refcnt_fn=lambda: next(refcnt_vals, 0),
        run_cmd=lambda argv: (cmds.append(list(argv)), 0)[1],
        sleep_fn=lambda _s: None,
    )
    assert handoff.on_pause_hand_to_inference() is True
    assert not lock_p.exists()
    assert any("h6-card-h3family.service" in c and "start" in c for c in cmds)
    assert handoff.on_resume_reclaim_cards() is True
    assert lock_p.exists() and _json.loads(lock_p.read_text())["reason"] == "lora-run-1"
    assert any("stop" in c for c in cmds)

    # Refuse resume if refcnt stays > 0 (silicon protection)
    handoff_busy = sched.CardServiceHandoff(
        stack="h3image",
        lock_file=lock_p,
        refcnt_fn=lambda: 12,
        run_cmd=lambda argv: 0,
        sleep_fn=lambda _s: None,
        refcnt_timeout_s=0.05,
        refcnt_poll_s=0.01,
    )
    assert handoff_busy.on_resume_reclaim_cards() is False

    # 2. ExternalTaskRegistry excludes paused time from logged render_s
    tlog_ext = sched.TelemetryLog(tmp_path / "ext_events.jsonl", wall_ms_fn=clk.wall_ms, archive_path=tmp_path / "ext.sqlite")
    try:
        ext = sched.ExternalTaskRegistry(clock=clk, wall_ms_fn=clk.wall_ms, telemetry=tlog_ext)
        ext.register("job-a", name="AI Train", tenant="operator", resumable=True)
        clk.advance(30.0)
        ext.set_state("job-a", "paused", progress="ckpt")
        clk.advance(100.0)  # paused 100s — must NOT count as active card time
        ext.set_state("job-a", "running", progress="resumed")
        clk.advance(20.0)
        ext.set_state("job-a", "done", progress="finished")
        ins_ext = tlog_ext.archive.insights(days=7, now_ms=clk.wall_ms())
        assert ins_ext["busy_s"] == 50.0
    finally:
        tlog_ext.close()

    # 3. Rush mode yields immediately with 0 pending rush jobs + view() includes hold_rem in waiting[].starts_in_s + paused_count accuracy
    s_rush = sched.FairQueueScheduler(kind="video", clock=clk, wall_ms_fn=clk.wall_ms, arm_grace_s=60.0, handoff_grace_s=20.0, hw_sampler=lambda: None)
    s_rush.push_priority("operator", target_tenant="operator", mode="rush", ratio=3)
    w_fr = sched.QueuedWork(work_id="f1", kind="video", tenant="friend", seq=1)
    ch, wk = s_rush.pick_next([w_fr], ())
    assert ch is not None and ch.work_id == "f1" and wk is None
    vw_r = s_rush.view([w_fr], [], {}, clk.wall_ms())
    assert vw_r["paused_count"] == 0

    s_hold = sched.FairQueueScheduler(kind="video", clock=clk, wall_ms_fn=clk.wall_ms, hw_sampler=lambda: None)
    s_hold.set_external_hold(15.0, mode="all", reason="ext_running", actor="system")
    vw_h = s_hold.view([w_fr], [], {}, clk.wall_ms())
    assert vw_h["paused_count"] == 1
    assert vw_h["waiting"][0]["starts_in_s"] is not None and vw_h["waiting"][0]["starts_in_s"] >= 14.5

    # 4. Priority stack persists across FairQueueScheduler restart
    st_file = tmp_path / "video_priority.json"
    s_p1 = sched.FairQueueScheduler(kind="video", clock=clk, wall_ms_fn=clk.wall_ms, state_path=st_file, hw_sampler=lambda: None)
    s_p1.push_priority("friend", target_tenant="friend", mode="cap", cap=4)
    s_p2 = sched.FairQueueScheduler(kind="video", clock=clk, wall_ms_fn=clk.wall_ms, state_path=st_file, hw_sampler=lambda: None)
    assert s_p2.has_active_priority() is True
    assert s_p2.view([], [], {}, clk.wall_ms())["priority_stack"][0]["cap"] == 4

    # 5. OptimizationArchive.insights(): by_recipe breakdown + utilization_pct capped cleanly via merged intervals
    with sched.OptimizationArchive(tmp_path / "rec.sqlite", wall_ms_fn=clk.wall_ms) as arch:
        arch.record_event({
            "type": "finish", "ts_ms": 160_000, "actor": "operator",
            "target": {"kind": "video", "work_id": "v1", "recipe": {"model": "minimax_h3", "mode": "fl2va", "width": 1280, "height": 704, "frames": 73, "steps": 10}},
            "metrics": {"status": "success", "render_s": 60.0, "est_err_s": 1.0, "peak_temp_c": 74.0},
        })
        arch.record_event({
            "type": "finish", "ts_ms": 160_000, "actor": "friend",
            "target": {"kind": "image", "work_id": "i1", "recipe": {"model": "h3image", "width": 2048, "height": 2048, "steps": 6, "refs": 16, "batch_n": 1}},
            "metrics": {"status": "success", "render_s": 30.0, "est_err_s": -2.0, "peak_temp_c": 78.0},
        })
        ins = arch.insights(days=7, now_ms=170_000)
        assert ins["utilization_pct"] is not None and ins["utilization_pct"] <= 100.0
        assert isinstance(ins.get("by_recipe"), list) and len(ins["by_recipe"]) == 2
        assert any("fl2va" in r["recipe"] and "73f" in r["recipe"] for r in ins["by_recipe"])
        assert any("16ref" in r["recipe"] for r in ins["by_recipe"])

    # 6. _observe_ready_file_restart() handles real h6_server_fast load_s (no warmup_elapsed_s) + skips while switching + hardware lock_reason/switching
    ready_p = tmp_path / "h6.ready"
    ready_p.write_text(_json.dumps({"ckpt": "/m/minimax_h3_fl2va.safetensors", "load_s": 14.2}), encoding="utf-8")
    cfg = vapi.GatewayConfig(
        host="127.0.0.1", port=0, comfy_url="http://127.0.0.1:9",
        comfy_input_dir=tmp_path, comfy_output_dir=tmp_path, ready_file=ready_p,
        image_backend_url="http://127.0.0.1:9", scheduler_log_path=tmp_path / "gw2.jsonl",
    )
    coord = vapi._SchedulerCoordinator(cfg)
    try:
        coord._observe_ready_file_restart(now_ms=clk.wall_ms())
        time.sleep(0.02)
        ready_p.write_text(_json.dumps({"ckpt": "/m/minimax_h3_fl2va.safetensors", "load_s": 16.5}), encoding="utf-8")
        clk.advance(45.0)
        assert coord._observe_ready_file_restart(now_ms=clk.wall_ms()) is True
        ins_r = coord.telemetry.archive.insights(days=7, now_ms=clk.wall_ms())
        assert ins_r["stack_switches"]["count"] == 1 and ins_r["stack_switches"]["total_switch_s"] == 16.5

        hw = coord.hardware_snapshot(
            hw_sample={"max_temp_c": 65.0, "hottest_card": "tenstorrent!0", "total_power_w": 220.0, "cards": [{} for _ in range(4)]},
            stack_status={"active_stack": "unknown", "locked": True, "lock_reason": "h3-lora-r4-char1", "switching": True},
        )
        assert hw["lock_reason"] == "h3-lora-r4-char1"
        assert hw["switching"] is True
    finally:
        coord.close()


def test_queue_slim_and_etag_304_not_modified(tmp_path: Path) -> None:
    """A1: GET /queue supports ?slim=1 (omits recent_tasks/recent_events) and ETag/If-None-Match 304 Not Modified."""
    import http.server
    import h3_video_api as api  # noqa: E402
    from tt_minimax_h3 import queue_gate as qg  # noqa: E402

    # queue_gate._import_scheduler searches its own directory first (lets host avoid top-level custom_nodes warning)
    import inspect
    assert "for cand in (here," in inspect.getsource(qg._import_scheduler)

    tok_file = tmp_path / "owner.token"
    api.ensure_owner_token_file(tok_file)

    class _FakeComfy(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path == "/api/tt_h3/scheduler":
                body = json.dumps({
                    "ok": True,
                    "gate_active": True,
                    "now": None,
                    "waiting": [],
                    "batches": [],
                    "if_sent_now": {"operator": 0.0},
                    "priority_stack": [],
                    "paused_count": 0,
                    "hold": None,
                    "recent_events": [{"ts_ms": 1700000000000, "type": "priority_push", "actor": "operator", "target": {}, "detail": "x"}],
                    "recent_tasks": [{"ts_ms": 1700000000000, "kind": "video", "work_id": "v1", "owner": "operator", "status": "success"}],
                    "telemetry": {"dispatched_by_kind_tenant": {"video:operator": 1}},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    comfy_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeComfy)
    threading.Thread(target=comfy_srv.serve_forever, daemon=True).start()
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    in_dir.mkdir(); out_dir.mkdir()
    ready = tmp_path / "h6.ready"
    ready.write_text("{}", encoding="utf-8")
    cfg = api.GatewayConfig(
        host="127.0.0.1",
        port=0,
        comfy_url=f"http://127.0.0.1:{comfy_srv.server_address[1]}",
        comfy_input_dir=in_dir,
        comfy_output_dir=out_dir,
        ready_file=ready,
        image_backend_url="http://127.0.0.1:9",
        owner_token_file=tok_file,
        scheduler_log_path=tmp_path / "events.jsonl",
    )
    gw = api.create_gateway_server(cfg)
    gw_port = gw.server_address[1]
    threading.Thread(target=gw.serve_forever, daemon=True).start()

    def _raw_get(path: str, inm: str | None = None) -> tuple[int, dict[str, str], bytes]:
        hdrs = {"If-None-Match": inm} if inm else {}
        req = urllib.request.Request(f"http://127.0.0.1:{gw_port}{path}", headers=hdrs, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read()
        except urllib.error.HTTPError as e:
            try:
                return e.code, {k.lower(): v for k, v in e.headers.items()}, e.read()
            finally:
                e.close()

    try:
        sc1, h1, b1 = _raw_get("/queue")
        assert sc1 == 200
        etag1 = h1.get("etag", "")
        assert etag1.startswith('"') and etag1.endswith('"')
        d1 = json.loads(b1.decode("utf-8"))
        assert len(d1["recent_events"]) == 1 and len(d1["recent_tasks"]) == 1

        sc_304, h_304, b_304 = _raw_get("/queue", inm=etag1)
        assert sc_304 == 304 and b_304 == b"" and h_304.get("etag") == etag1

        sc_s, h_s, b_s = _raw_get("/queue?slim=1")
        assert sc_s == 200
        etag_s = h_s.get("etag", "")
        assert etag_s and etag_s != etag1
        ds = json.loads(b_s.decode("utf-8"))
        assert ds["recent_events"] == [] and ds["recent_tasks"] == []
        assert len(b_s) < len(b1)

        sc_s304, _, b_s304 = _raw_get("/queue?slim=1", inm=f"W/{etag_s}")
        assert sc_s304 == 304 and b_s304 == b""
    finally:
        gw.shutdown()
        gw.server_close()
        comfy_srv.shutdown()
        comfy_srv.server_close()


def test_split_video_image_eta_err_and_frame_scaled_cold_video_eta(tmp_path: Path) -> None:
    """A3: insights splits est_median_abs_err by video vs image; cold video frame count scales linearly from cached length."""
    clk = _FakeClock()

    # 1. Split video vs image ETA accuracy (many 0.0s images must NOT mask video error)
    with sched.OptimizationArchive(tmp_path / "split_eta.sqlite", wall_ms_fn=clk.wall_ms) as arch:
        for i in range(6):
            arch.record_event({
                "type": "finish", "ts_ms": 100_000 + i * 2000, "actor": "operator",
                "target": {"kind": "image", "work_id": f"i{i}", "recipe": {"model": "h3image", "width": 1152, "height": 1152, "steps": 6}},
                "metrics": {"status": "success", "render_s": 0.9, "est_err_s": 0.0},
            })
        for i, err in enumerate((8.0, 12.0, 16.0)):
            arch.record_event({
                "type": "finish", "ts_ms": 150_000 + i * 10000, "actor": "operator",
                "target": {"kind": "video", "work_id": f"v{i}", "recipe": {"model": "minimax_h3", "mode": "fl2va", "width": 1280, "height": 704, "frames": 73, "steps": 10}},
                "metrics": {"status": "success", "render_s": 80.0, "est_err_s": err},
            })
        ins = arch.insights(days=7, now_ms=200_000)
        assert ins["est_median_abs_err_image_s"] == 0.0
        assert ins["est_median_abs_err_video_s"] == 12.0

    # 2. Frame-scaled cold-start video ETA when 73f is cached and 243f has no exact match yet
    s = sched.FairQueueScheduler(kind="video", clock=clk, wall_ms_fn=clk.wall_ms, hw_sampler=lambda: None)
    r73 = {"model": "minimax_h3", "mode": "fl2va", "width": 1280, "height": 704, "frames": 73, "steps": 10}
    r243 = {"model": "minimax_h3", "mode": "fl2va", "width": 1280, "height": 704, "frames": 243, "steps": 10}
    s._record_recipe_duration_locked(r73, 76.5)
    est_cold = s.estimate_for_recipe(r243)
    assert est_cold is not None and 200.0 <= est_cold <= 250.0, f"expected ~226.7s, got {est_cold}"

    # Once exact 243f is observed, exact match wins over scaling
    s._record_recipe_duration_locked(r243, 192.0)
    assert s.estimate_for_recipe(r243) == 192.0


def test_full_card_capture_autolock_archive_last_trusted_ip_sync_wait_and_est_s(tmp_path: Path) -> None:
    """Full card capture: auto lock/refcnt tracking, durable archive Last, trusted LAN IP attribution, sync waiting visibility, pre-done est_s, friend backlog."""
    import http.server
    import inspect
    import h3_video_api as vapi  # noqa: E402
    from tt_minimax_h3 import queue_gate as qg  # noqa: E402

    # 1. Trusted LAN IP attribution (zero hardcoded private IPs; configured via env/arg)
    trusted = sched.parse_trusted_ips("198.51.100.10, 198.51.100.11")
    assert sched.resolve_caller_attribution(
        uid=None, my_uid=1000, tenant_uids={}, client_ip="198.51.100.10", trusted_ips=trusted
    ) == ("operator", "studio-lan")
    assert sched.resolve_caller_attribution(
        uid=None, my_uid=1000, tenant_uids={}, client_ip="198.51.100.10", trusted_ips=trusted,
        hdr_tenant="friend", hdr_source="studio",
    ) == ("friend", "studio")
    # Untrusted IP cannot spoof tenant
    assert sched.resolve_caller_attribution(
        uid=None, my_uid=1000, tenant_uids={}, client_ip="203.0.113.9", trusted_ips=trusted,
        hdr_tenant="operator",
    ) == ("remote", "lan-client")

    # 2. Durable OptimizationArchive.recent_tasks() survives when :8199 is down
    clk = _FakeClock()
    arch_p = tmp_path / "archive.sqlite"
    with sched.OptimizationArchive(arch_p, wall_ms_fn=clk.wall_ms) as arch:
        arch.record_event({
            "type": "finish", "ts_ms": 1700000100000, "actor": "operator",
            "target": {"kind": "image", "work_id": "img-arch-1", "source": "studio", "summary": "image 2048x2048 6st", "recipe": {"model": "h3image", "width": 2048, "height": 2048, "steps": 6}},
            "metrics": {"status": "success", "render_s": 2.9, "queue_wait_s": 0.1},
        })
        rows = arch.recent_tasks(limit=10)
        assert len(rows) == 1 and rows[0]["work_id"] == "img-arch-1" and rows[0]["owner"] == "operator" and rows[0]["kind"] == "image"

    # 3. Auto card-activity tracking: detects unregistered h3_stack.lock -> visible in external_tasks -> logs finish on unlock
    lock_p = tmp_path / "h3_stack.lock"
    cfg = vapi.GatewayConfig(
        host="127.0.0.1", port=0, comfy_url="http://127.0.0.1:9",
        comfy_input_dir=tmp_path, comfy_output_dir=tmp_path,
        ready_file=tmp_path / "h6.ready", image_backend_url="http://127.0.0.1:9",
        stack_lock_file=lock_p, scheduler_log_path=tmp_path / "gw.jsonl",
    )
    coord = vapi._SchedulerCoordinator(cfg)
    try:
        # Seed archive with an image job while :8199 is unreachable -> get_unified_queue must STILL return it in recent_tasks!
        coord.telemetry.archive.record_event({
            "type": "finish", "ts_ms": int(time.time() * 1000) - 5000, "actor": "operator",
            "target": {"kind": "image", "work_id": "img-offline-1", "source": "studio", "summary": "image 2048x2048 6st"},
            "metrics": {"status": "success", "render_s": 3.1},
        })
        lock_p.write_text(json.dumps({"locked": True, "reason": "h3-seedvr2-tp4-profile"}), encoding="utf-8")
        coord._observe_unregistered_card_activity(refcnt=6, active_stack="unknown")
        snap = coord.external_tasks.snapshot()
        assert any(t["name"] == "h3-seedvr2-tp4-profile" and t["state"] == "running" and t["source"] == "card-lock" for t in snap)

        # Explicit registration while lock is held dismisses auto-card-* without writing a duplicate finish
        coord.external_tasks.register("explicit-lora-1", name="Explicit LoRA", tenant="operator", resumable=True)
        coord._observe_unregistered_card_activity(refcnt=6, active_stack="unknown")
        snap_exp = coord.external_tasks.snapshot()
        assert not any(t["task_id"].startswith("auto-card-") for t in snap_exp)
        coord.external_tasks.set_state("explicit-lora-1", "done", progress="done")

        # Re-detect lock after explicit finishes, then unlock + refcnt=0 -> auto-completes and appears in archive!
        coord._observe_unregistered_card_activity(refcnt=6, active_stack="unknown")
        assert any(t["name"] == "h3-seedvr2-tp4-profile" and t["state"] == "running" for t in coord.external_tasks.snapshot())
        lock_p.unlink()
        coord._observe_unregistered_card_activity(refcnt=0, active_stack="h3image")
        tasks_now = coord.telemetry.archive.recent_tasks(limit=20)
        assert any(r["summary"] == "h3-seedvr2-tp4-profile" and r["kind"] == "external" for r in tasks_now)
        assert any(r["work_id"] == "img-offline-1" for r in tasks_now)
        assert "h6_server_fast.py" in vapi.KNOWN_INFERENCE_PROC_NAMES
    finally:
        coord.close()

    # 4. queue_gate._wrapped_task_done computes est_s BEFORE _orig_task_done (never self-contaminates est_s == render_s)
    qg_src = inspect.getsource(qg.ComfyQueueGate.install)
    assert qg_src.index("self._sched_mod.run_seconds") < qg_src.index("self._orig_task_done(")

    # 5. _AsyncImageJobStore tracks waiting sync requests in scheduler_snapshot()["waiting"]
    img_src = (
        (TOOLS_DIR / "h3_image_engine.py").read_text(encoding="utf-8")
        + (TOOLS_DIR / "h3_image_http.py").read_text(encoding="utf-8")
    )
    assert "self._sync_waiting: dict[str, Any] = {}" in img_src
    assert "self._sync_waiting[sync_id] = w" in img_src
    assert "list(self._sync_waiting.values())" in img_src

    # 6. Friend ComfyUI pending backlog (:8196) surfaces in get_unified_queue()["waiting"]
    class _FakeFriendComfy(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path == "/api/queue":
                body = json.dumps({
                    "queue_running": [],
                    "queue_pending": [[1, "fp-1", {"1": {"class_type": "TTMiniMaxH3GenerateRemote", "inputs": {"prompt": "red car driving", "mode": "fl2va"}}}, {"create_time": 1700000000000}]],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    fsrv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeFriendComfy)
    threading.Thread(target=fsrv.serve_forever, daemon=True).start()
    cfg_f = vapi.GatewayConfig(
        host="127.0.0.1", port=0, comfy_url="http://127.0.0.1:9",
        comfy_input_dir=tmp_path, comfy_output_dir=tmp_path,
        ready_file=tmp_path / "h6.ready", image_backend_url="http://127.0.0.1:9",
        friend_comfy_url=f"http://127.0.0.1:{fsrv.server_address[1]}",
        scheduler_log_path=tmp_path / "gwf.jsonl",
    )
    coord_f = vapi._SchedulerCoordinator(cfg_f)
    try:
        fp = coord_f._friend_comfy_pending()
        assert len(fp) == 1 and fp[0]["owner"] == "friend" and fp[0]["source"] == "friend-queue" and fp[0]["work_id"] == "fp-1"
    finally:
        coord_f.close()
        fsrv.shutdown()
        fsrv.server_close()


def test_deep_telemetry_errors_stages_external_recipes_and_hw_spread(tmp_path: Path) -> None:
    """Upgrade A1: failure error capture, stage timings, per-tool external recipes + clean ETA, per-card spread/DRAM/EDAC."""
    import sqlite3

    # 1. Error classifier covers common fleet failure modes
    assert sched.classify_error("failed", "CUDA/TT-Metal out of memory allocating tensor") == "oom"
    assert sched.classify_error("error", "Request timed out after 900s") == "timeout"
    assert sched.classify_error("expired", "Heartbeat expired (SeedVR2)") == "heartbeat_expired"
    assert sched.classify_error("failed", "failed to acquire h3-stack lock") == "stack_locked"
    assert sched.classify_error("failed", "PCIe ARC message failed on device 3") == "hardware"
    assert sched.classify_error("error", "ValueError: invalid width 123") == "invalid_input"
    assert sched.classify_error("cancelled", "user cancelled") == "cancelled"
    assert sched.classify_error("failed", "unexpected exit code 1") == "runtime_error"

    # 2. Passive card spread + fake EDAC reader
    fake_tt = tmp_path / "tt_sysfs"
    for idx, (tc_mc, pw_uw) in enumerate(((62100, 58_000_000), (86400, 74_000_000))):
        hw = fake_tt / f"tenstorrent!{idx}" / "device" / "hwmon" / "hwmon0"
        hw.mkdir(parents=True)
        (fake_tt / f"tenstorrent!{idx}" / "tt_aiclk").write_text("1000\n", encoding="utf-8")
        (hw / "temp1_input").write_text(f"{tc_mc}\n", encoding="utf-8")
        (hw / "power1_input").write_text(f"{pw_uw}\n", encoding="utf-8")
    snap = sched.sample_tt_cards_passive(fake_tt)
    assert snap is not None
    assert snap["max_temp_c"] == 86.4
    assert snap["min_temp_c"] == 62.1
    assert snap["temp_spread_c"] == 24.3
    assert snap["card_temps"] == {"tenstorrent!0": 62.1, "tenstorrent!1": 86.4}

    fake_edac = tmp_path / "edac"
    (fake_edac / "mc0").mkdir(parents=True)
    (fake_edac / "mc0" / "ce_count").write_text("100\n", encoding="utf-8")
    (fake_edac / "mc0" / "ue_count").write_text("0\n", encoding="utf-8")
    assert sched.read_edac_counts(fake_edac) == (100, 0)

    # 3. Additive SQLite migration on a legacy pre-upgrade archive.sqlite
    arch_p = tmp_path / "archive.sqlite"
    legacy = sqlite3.connect(arch_p)
    legacy.execute(
        "CREATE TABLE job_runs (id INTEGER PRIMARY KEY AUTOINCREMENT, ts_ms INTEGER NOT NULL, kind TEXT NOT NULL, tenant TEXT NOT NULL, status TEXT NOT NULL, render_s REAL)"
    )
    legacy.execute("INSERT INTO job_runs (ts_ms, kind, tenant, status, render_s) VALUES (1700000000000, 'video', 'operator', 'success', 75.0)")
    legacy.commit()
    legacy.close()

    clk = _FakeClock()
    edac_seq = iter([(100, 0), (102, 0), (102, 0), (102, 1)])
    hw_seq = iter([
        {"max_temp_c": 65.0, "min_temp_c": 60.0, "temp_spread_c": 5.0, "hottest_card": "tenstorrent!1", "total_power_w": 180.0, "card_temps": {"tenstorrent!0": 60.0, "tenstorrent!1": 65.0}},
        {"max_temp_c": 86.4, "min_temp_c": 62.1, "temp_spread_c": 24.3, "hottest_card": "tenstorrent!1", "total_power_w": 260.0, "card_temps": {"tenstorrent!0": 62.1, "tenstorrent!1": 86.4}},
        {"max_temp_c": 70.0, "min_temp_c": 64.0, "temp_spread_c": 6.0, "hottest_card": "tenstorrent!1", "total_power_w": 210.0, "card_temps": {"tenstorrent!0": 64.0, "tenstorrent!1": 70.0}},
        {"max_temp_c": 72.0, "min_temp_c": 65.0, "temp_spread_c": 7.0, "hottest_card": "tenstorrent!1", "total_power_w": 220.0, "card_temps": {"tenstorrent!0": 65.0, "tenstorrent!1": 72.0}},
    ])
    tel = sched.TelemetryLog(tmp_path / "events.jsonl", wall_ms_fn=clk.wall_ms, archive_path=arch_p)
    try:
        s = sched.FairQueueScheduler(
            kind="video",
            clock=clk,
            wall_ms_fn=clk.wall_ms,
            telemetry=tel,
            hw_sampler=lambda: next(hw_seq, None),
            edac_sampler=lambda: next(edac_seq, None),
        )
        # Clean successful video with stage breakdown + DRAM + EDAC CE delta=2 + spread=24.3C
        rec_v = {"model": "minimax_h3", "mode": "ref2va", "width": 1280, "height": 704, "frames": 243, "steps": 10}
        s.note_enqueued("v-ok", tenant="operator", source="comfy-ui", summary="ref2va 243f 1280x704", recipe=rec_v)
        s.note_direct_dispatch(sched.QueuedWork(work_id="v-ok", kind="video", tenant="operator", seq=1))
        clk.advance(200.0)
        s.note_finished(
            "v-ok",
            status="success",
            est_s=195.0,
            stages={"qwen_s": 8.0, "dit_s": 160.0, "vae_s": 24.0, "io_s": 8.0},
            dram_free_mib=9120.5,
        )

        # Failed 5s video with OOM error must NOT pollute est_median_abs_err_video_s or avg_render_s!
        s.note_enqueued("v-fail", tenant="friend", source="friend-ui", summary="ref2va 243f 1280x704", recipe=rec_v)
        s.note_direct_dispatch(sched.QueuedWork(work_id="v-fail", kind="video", tenant="friend", seq=2))
        clk.advance(5.0)
        s.note_finished(
            "v-fail",
            status="error",
            est_s=200.0,
            error="RuntimeError: out of memory in VAE decode",
            dram_free_mib=1024.0,
        )

        # External SeedVR2 failure + card-lock success + expired heartbeat preserve source & error
        ext = sched.ExternalTaskRegistry(clock=clk, wall_ms_fn=clk.wall_ms, telemetry=tel)
        ext.register("sv-1", name="SeedVR2 seedvr2-7b tp4-resident (4 clips)", tenant="operator", source="seedvr2")
        clk.advance(90.0)
        ext.set_state("sv-1", "failed", progress="TP4 resident DiT failed (rc=137)", error="SeedVR2JobError: TP4 resident DiT failed (rc=137)", stages={"dit_s": 70.0, "vae_s": 15.0})

        ext.register("auto-card-1", name="lora-train", tenant="operator", source="card-lock", resumable=False)
        clk.advance(120.0)
        ext.set_state("auto-card-1", "done", progress="Finished")

        ext.register("sv-exp", name="Wave3 Sweep", tenant="operator", source="seedvr2", heartbeat_ttl_s=60.0)
        clk.advance(65.0)
        ext.snapshot()  # triggers expiration

        # Check Last (recent_tasks) includes error_category, error_summary, stages, peak_temp_c, temp_spread_c, edac deltas
        last_rows = tel.archive.recent_tasks(limit=20)
        by_id = {r["work_id"]: r for r in last_rows}
        assert by_id["v-ok"]["stages"] == {"qwen_s": 8.0, "dit_s": 160.0, "vae_s": 24.0, "io_s": 8.0}
        assert by_id["v-ok"]["peak_temp_c"] == 86.4
        assert by_id["v-ok"]["temp_spread_c"] == 24.3
        assert by_id["v-ok"]["dram_free_mib"] == 9120.5
        assert by_id["v-ok"]["edac_ce_delta"] == 2
        assert by_id["v-fail"]["error_category"] == "oom"
        assert "out of memory" in (by_id["v-fail"]["error_summary"] or "")
        assert by_id["v-fail"]["edac_ue_delta"] == 1
        assert by_id["sv-1"]["error_category"] == "runtime_error"
        assert "rc=137" in (by_id["sv-1"]["error_summary"] or "")
        assert by_id["sv-exp"]["source"] == "seedvr2"
        assert by_id["sv-exp"]["error_category"] == "heartbeat_expired"

        # Check Insights
        ins = tel.archive.insights(days=7, now_ms=clk.wall_ms())
        # Clean ETA: only v-ok (|200 - 195| = 5.0s), NOT v-fail (|5 - 200| = 195.0s)!
        assert ins["est_median_abs_err_video_s"] == 5.0
        # Per-tool external models separated
        assert "external:seedvr2" in ins["by_model"]
        assert "external:card-lock" in ins["by_model"]
        # Stage breakdown + bottleneck present
        assert ins["stage_breakdown"]["video"]["bottleneck"] == "dit"
        assert ins["by_model"]["minimax_h3"]["stages"]["bottleneck"] == "dit"
        # Error breakdown present
        assert ins["errors"]["by_category"]["oom"] == 1
        assert ins["errors"]["by_category"]["heartbeat_expired"] == 1
        assert len(ins["errors"]["recent"]) >= 3
        # Per-card thermal spread + DRAM + EDAC present
        th = ins["thermal"]
        assert th["max_spread_c"] == 24.3
        assert th["per_card_max_temp_c"]["tenstorrent!1"] == 86.4
        assert th["per_card_max_temp_c"]["tenstorrent!0"] == 65.0
        assert th["min_dram_free_mib"] == 1024.0
        assert th["edac_ce_delta_total"] == 2
        assert th["edac_ue_delta_total"] == 1
    finally:
        tel.close()

    # 4. Emitters wired across queue_gate, h3_image_engine, h3_flux3_tp4, h3_seedvr2_job
    qg_path = TOOLS_DIR / "tt_minimax_h3" / "queue_gate.py"
    if not qg_path.is_file():
        qg_path = TOOLS_DIR.parent / "comfyui" / "tt_minimax_h3" / "queue_gate.py"
    qg_txt = qg_path.read_text(encoding="utf-8")
    assert "read_h6_stage_counters" in qg_txt
    assert "execution_error" in qg_txt
    img_all_src = (
        (TOOLS_DIR / "h3_image_engine.py").read_text(encoding="utf-8")
        + (TOOLS_DIR / "h3_image_http.py").read_text(encoding="utf-8")
    )
    assert "set_timing(" in img_all_src
    if (TOOLS_DIR / "h3_flux3_tp4.py").is_file():
        assert "f_stages" in (TOOLS_DIR / "h3_flux3_tp4.py").read_text(encoding="utf-8")
    if (TOOLS_DIR / "h3_seedvr2_job.py").is_file():
        assert "final_err" in (TOOLS_DIR / "h3_seedvr2_job.py").read_text(encoding="utf-8")



def test_paufine_keepalive_ext_peaks_243f_eta_and_quiet_disconnect(tmp_path: Path, capsys) -> None:
    """24h paufine: passive card-lock keepalive/auto-complete, continuous ext peaks+EDAC, 243f ETA fallback, quiet HTTP disconnect, h3-stack scheduler path."""
    import h3_video_api as vapi

    clk = _FakeClock()
    tel = sched.TelemetryLog(tmp_path / "events.jsonl", wall_ms_fn=clk.wall_ms, archive_path=tmp_path / "archive.sqlite")
    hw_state: dict[str, Any] = {
        "hw": {
            "max_temp_c": 48.0, "min_temp_c": 44.0, "temp_spread_c": 4.0,
            "hottest_card": "tenstorrent!3", "total_power_w": 120.0,
            "card_temps": {"tenstorrent!0": 44.0, "tenstorrent!3": 48.0},
        },
        "edac": (1000, 0),
    }
    try:
        ext = sched.ExternalTaskRegistry(
            clock=clk,
            wall_ms_fn=clk.wall_ms,
            telemetry=tel,
            hw_sampler=lambda: dict(hw_state["hw"]),
            edac_sampler=lambda: hw_state["edac"],
        )
        # 1. Continuous peak thermal + EDAC delta on explicit task (register cool -> mid-run hot -> finish cool)
        ext.register("sv-peak-1", name="SeedVR2 4 clips", tenant="operator", source="seedvr2", heartbeat_ttl_s=120.0)
        clk.advance(60.0)
        hw_state["hw"] = {
            "max_temp_c": 76.4, "min_temp_c": 58.2, "temp_spread_c": 18.2,
            "hottest_card": "tenstorrent!3", "total_power_w": 210.0,
            "card_temps": {"tenstorrent!0": 58.2, "tenstorrent!3": 76.4},
        }
        ext.heartbeat("sv-peak-1", progress="clip 2/4")
        clk.advance(60.0)
        hw_state["hw"] = {
            "max_temp_c": 54.0, "min_temp_c": 49.0, "temp_spread_c": 5.0,
            "hottest_card": "tenstorrent!2", "total_power_w": 130.0,
            "card_temps": {"tenstorrent!0": 49.0, "tenstorrent!2": 54.0, "tenstorrent!3": 53.0},
        }
        hw_state["edac"] = (1003, 1)
        ext.set_state("sv-peak-1", "done", progress="4/4 done")

        # 2. Passive keepalive past 120s TTL while h3_stack.lock is held, then clean auto-complete after release grace
        hw_state["hw"] = {
            "max_temp_c": 66.5, "min_temp_c": 51.0, "temp_spread_c": 15.5,
            "hottest_card": "tenstorrent!3", "total_power_w": 188.0,
            "card_temps": {"tenstorrent!0": 51.0, "tenstorrent!3": 66.5},
        }
        hw_state["edac"] = (1010, 1)
        ext.register("w5-prof-101", name="w5-prof-101", tenant="operator", source="seedvr2", heartbeat_ttl_s=120.0)
        for _ in range(3):
            clk.advance(60.0)  # 180s total > 120s TTL!
            ext.observe_card_activity(cards_held=True, lock_reason="w5-prof", hw_sample=dict(hw_state["hw"]))
        # Must still be running (zero false heartbeat_expired!)
        assert any(t["task_id"] == "w5-prof-101" and t["state"] == "running" for t in ext.snapshot())
        # Cards release -> within grace period still running so clean set_state can arrive
        ext.observe_card_activity(cards_held=False, lock_reason=None, hw_sample=dict(hw_state["hw"]))
        clk.advance(5.0)
        ext.observe_card_activity(cards_held=False, lock_reason=None, hw_sample=dict(hw_state["hw"]))
        assert any(t["task_id"] == "w5-prof-101" and t["state"] == "running" for t in ext.snapshot())
        # Past release grace (15s) -> auto-completes cleanly with active render_s=180.0 (not 197s!)
        hw_state["edac"] = (1012, 1)
        clk.advance(12.0)
        ext.observe_card_activity(cards_held=False, lock_reason=None, hw_sample=dict(hw_state["hw"]))
        assert not any(t["task_id"] == "w5-prof-101" for t in ext.snapshot())

        # 3. Sequential scripts where A omits set_state and B takes a new lock -> A completes cleanly, B stays alive
        ext.register("w5-profA-1", name="w5-profA-1", tenant="operator", source="seedvr2", heartbeat_ttl_s=120.0)
        clk.advance(40.0)
        ext.observe_card_activity(cards_held=True, lock_reason="w5-profA", hw_sample=dict(hw_state["hw"]))
        clk.advance(40.0)
        ext.register("w5-profB-2", name="w5-profB-2", tenant="operator", source="seedvr2", heartbeat_ttl_s=120.0)
        ext.observe_card_activity(cards_held=True, lock_reason="w5-profB", hw_sample=dict(hw_state["hw"]))
        clk.advance(16.0)
        ext.observe_card_activity(cards_held=True, lock_reason="w5-profB", hw_sample=dict(hw_state["hw"]))
        snap_ab = ext.snapshot()
        assert not any(t["task_id"] == "w5-profA-1" for t in snap_ab)
        assert any(t["task_id"] == "w5-profB-2" and t["state"] == "running" for t in snap_ab)
        ext.set_state("w5-profB-2", "done", progress="ok")

        # 4. True crash (never held cards) still expires with heartbeat_expired
        ext.register("crash-no-lock", name="Crash Before Lock", tenant="operator", source="seedvr2", heartbeat_ttl_s=60.0)
        clk.advance(65.0)
        ext.observe_card_activity(cards_held=False, lock_reason=None, hw_sample=None)

        import sqlite3
        by_id = {r["work_id"]: r for r in tel.archive.recent_tasks(limit=20)}
        assert by_id["sv-peak-1"]["status"] == "done"
        assert by_id["sv-peak-1"]["peak_temp_c"] == 76.4
        assert by_id["sv-peak-1"]["temp_spread_c"] == 18.2
        assert by_id["sv-peak-1"]["edac_ce_delta"] == 3
        assert by_id["sv-peak-1"]["edac_ue_delta"] == 1
        with contextlib.closing(sqlite3.connect(tmp_path / "archive.sqlite")) as _sc:
            hc, pw = _sc.execute("SELECT hottest_card, peak_power_w FROM job_runs WHERE work_id = 'sv-peak-1'").fetchone()
        assert hc == "tenstorrent!3" and pw == 210.0

        assert by_id["w5-prof-101"]["status"] == "done"
        assert by_id["w5-prof-101"].get("error_category") is None
        assert by_id["w5-prof-101"]["render_s"] == 180.0
        assert by_id["w5-prof-101"]["peak_temp_c"] == 66.5
        assert by_id["w5-prof-101"]["edac_ce_delta"] == 2

        assert by_id["w5-profA-1"]["status"] == "done"
        assert by_id["w5-profA-1"].get("error_category") is None
        assert by_id["crash-no-lock"]["status"] == "expired"
        assert by_id["crash-no-lock"]["error_category"] == "heartbeat_expired"

        # 5. Cold-start 243f video ETA: steps=10 matches archived steps=None 243f (~310s) before cross-frame scaling
        fq = sched.FairQueueScheduler(kind="video", clock=clk, wall_ms_fn=clk.wall_ms, telemetry=tel)
        for dur in (310.3, 308.7, 334.0):
            fq._record_recipe_duration_locked(
                {"model": "minimax_h3", "mode": "ref2va", "width": 1280, "height": 704, "frames": 243},
                dur,
            )
        fq._record_recipe_duration_locked(
            {"model": "minimax_h3", "mode": "fl2va", "width": 1280, "height": 704, "frames": 141, "steps": 10},
            59.4,
        )
        est_243 = fq.estimate_for_recipe(
            {"model": "minimax_h3", "mode": "ref2va", "width": 1280, "height": 704, "frames": 243, "steps": 10}
        )
        assert est_243 == 310.3, f"Expected 310.3s from archived 243f steps=None bucket, got {est_243}"

        # Step scaling when both cached and target steps are explicit on same frames
        fq_st = sched.FairQueueScheduler(kind="video", clock=clk, wall_ms_fn=clk.wall_ms, telemetry=tel)
        fq_st._record_recipe_duration_locked(
            {"model": "minimax_h3", "mode": "ref2va", "width": 1280, "height": 704, "frames": 73, "steps": 10},
            65.0,
        )
        est_16st = fq_st.estimate_for_recipe(
            {"model": "minimax_h3", "mode": "ref2va", "width": 1280, "height": 704, "frames": 73, "steps": 16}
        )
        assert est_16st is not None and 85.0 <= est_16st <= 110.0, f"Expected scaled 16st ETA, got {est_16st}"
        est_cold_243 = fq_st.estimate_for_recipe(
            {"model": "minimax_h3", "mode": "ref2va", "width": 1280, "height": 704, "frames": 243, "steps": 10}
        )
        assert est_cold_243 is not None and est_cold_243 >= 160.0, f"Expected frame-scaled 243f ETA, got {est_cold_243}"
    finally:
        tel.close()

    # 6. Coordinator end-to-end keepalive: explicit task holding h3_stack.lock stays alive past TTL with zero auto-card duplicate
    lock_p = tmp_path / "coord_lock.json"
    cfg_c = vapi.GatewayConfig(
        host="127.0.0.1", port=0, comfy_url="http://127.0.0.1:9",
        comfy_input_dir=tmp_path, comfy_output_dir=tmp_path,
        ready_file=tmp_path / "h6.ready", image_backend_url="http://127.0.0.1:9",
        stack_lock_file=lock_p, scheduler_log_path=tmp_path / "coord_events.jsonl",
    )
    coord = vapi._SchedulerCoordinator(cfg_c)
    try:
        clk_c = _FakeClock()
        coord._external._clock = clk_c
        coord._external._wall_ms = clk_c.wall_ms
        coord.external_tasks.register("w5-live-1", name="w5-live-1", tenant="operator", source="seedvr2", heartbeat_ttl_s=60.0)
        lock_p.write_text(json.dumps({"locked": True, "reason": "w5-live"}), encoding="utf-8")
        for _ in range(3):
            clk_c.advance(30.0)  # 90s > 60s TTL
            coord._observe_unregistered_card_activity(refcnt=6, active_stack="unknown")
        snap_live = coord.external_tasks.snapshot()
        assert len(snap_live) == 1 and snap_live[0]["task_id"] == "w5-live-1"
        lock_p.unlink()
        coord._observe_unregistered_card_activity(refcnt=0, active_stack="h3image")
        clk_c.advance(20.0)
        coord._observe_unregistered_card_activity(refcnt=0, active_stack="h3image")
        assert coord.external_tasks.snapshot() == []
        arch_c = {r["work_id"]: r for r in coord.telemetry.archive.recent_tasks(limit=10)}
        assert arch_c["w5-live-1"]["status"] == "done"
        assert not any(k.startswith("auto-card-") for k in arch_c)
    finally:
        coord.close()

    # 7. _ReusableThreadingHTTPServer.handle_error silences benign disconnects, keeps real exceptions
    srv = vapi._ReusableThreadingHTTPServer(("127.0.0.1", 0), vapi.http.server.BaseHTTPRequestHandler)
    try:
        capsys.readouterr()
        for benign in (BrokenPipeError("pipe"), ConnectionResetError(104, "reset")):
            try:
                raise benign
            except OSError:
                srv.handle_error(None, ("127.0.0.1", 12345))
        err_quiet = capsys.readouterr().err
        assert err_quiet == "", f"Benign disconnect leaked stderr: {err_quiet!r}"

        try:
            raise ValueError("real handler bug")
        except ValueError:
            srv.handle_error(None, ("127.0.0.1", 12345))
        err_real = capsys.readouterr().err
        assert "ValueError: real handler bug" in err_real
    finally:
        srv.server_close()

    # 8. h3-stack verify-deploy compares tt_minimax_h3/h3_queue_scheduler.py and rejects stale top-level custom_nodes/h3_queue_scheduler.py
    import struct as _st
    import subprocess
    h3_stack_bin = TOOLS_DIR / "h3-stack"
    if not h3_stack_bin.is_file():
        h3_stack_bin = TOOLS_DIR.parent / "scripts" / "h3-stack.sh"
    h3_dir = tmp_path / "h3_d"
    comfy_dir = tmp_path / "comfy_d"
    friend_dir = tmp_path / "friend_d"
    for d in (
        h3_dir,
        comfy_dir / "custom_nodes" / "tt_minimax_h3" / "remote_workflows",
        comfy_dir / "input",
        friend_dir / "custom_nodes" / "tt_minimax_h3" / "example_workflows",
    ):
        d.mkdir(parents=True, exist_ok=True)
    for fn in ("h3_3card_nodes.py", "h6_nodes.py"):
        (h3_dir / fn).write_text("# ok\n", encoding="utf-8")
        (comfy_dir / "custom_nodes" / fn).write_text("# ok\n", encoding="utf-8")
    (h3_dir / "h3_fast_media.abi3.so").write_bytes(b"ELF")
    for fn in ("nodes.py", "__init__.py"):
        (comfy_dir / "custom_nodes" / "tt_minimax_h3" / fn).write_text("# ok\n", encoding="utf-8")
        (friend_dir / "custom_nodes" / "tt_minimax_h3" / fn).write_text("# ok\n", encoding="utf-8")
    (h3_dir / "h3_queue_scheduler.py").write_text("# sched\n", encoding="utf-8")
    (comfy_dir / "custom_nodes" / "tt_minimax_h3" / "h3_queue_scheduler.py").write_text("# sched\n", encoding="utf-8")
    rwf = json.dumps({"nodes": [{"id": 1, "type": "TTMiniMaxH3GenerateRemote"}]})
    (comfy_dir / "custom_nodes" / "tt_minimax_h3" / "remote_workflows" / "04-Remote.json").write_text(rwf, encoding="utf-8")
    (friend_dir / "custom_nodes" / "tt_minimax_h3" / "example_workflows" / "04-Remote.json").write_text(rwf, encoding="utf-8")
    (comfy_dir / "input" / "bakeoff_ok.png").write_bytes(b"\x89PNG\r\n\x1a\n" + _st.pack(">I4sII", 13, b"IHDR", 1280, 704))
    env = dict(os.environ, H3_DIR=str(h3_dir), H3_COMFY_DIR=str(comfy_dir), H3_REMOTE_CLIENT_DIR=str(friend_dir))
    r_clean = subprocess.run([str(h3_stack_bin), "verify-deploy", "--json"], env=env, capture_output=True, text=True, timeout=15)
    assert r_clean.returncode == 0, f"Expected verify-deploy PASS with tt_minimax_h3/h3_queue_scheduler.py:\n{r_clean.stdout}"
    # Inject stale top-level custom_nodes/h3_queue_scheduler.py -> must FAIL!
    (comfy_dir / "custom_nodes" / "h3_queue_scheduler.py").write_text("# sched\n", encoding="utf-8")
    r_stale = subprocess.run([str(h3_stack_bin), "verify-deploy", "--json"], env=env, capture_output=True, text=True, timeout=15)
    assert r_stale.returncode != 0, f"Expected verify-deploy FAIL on stale top-level h3_queue_scheduler.py:\n{r_stale.stdout}"


def test_all_model_classify_graph_delegation_and_model_exposure(tmp_path: Path) -> None:
    """Wave A: 14-node GRAPH_NODE_SPECS, COMBO labels, auto/size_preset dims, delegation dedup, and model exposure."""
    # 1. TT-USDU-Video paired with StackLoader (as built by h3_video_api) classifies as tt_usdu_video, inherits frames, non-delegated
    g_vusdu = {
        "1": {
            "class_type": "TTMiniMaxH3StackLoader",
            "inputs": {
                "mode": "fl2va — Image / Text",
                "canvas": "Custom",
                "custom_width": 1024,
                "custom_height": 576,
                "duration": "Custom",
                "custom_frames": 73,
            },
        },
        "2": {"class_type": "LoadVideo", "inputs": {"file": "clip.mp4"}},
        "3": {
            "class_type": "TTMiniMaxH3VideoUltimateUpscale",
            "inputs": {
                "resolution_preset": "2K Widescreen 16:9 (1920x1056)",
                "width": 1920,
                "height": 1056,
                "steps": 5,
                "prompt": "crisp cinema detail",
            },
        },
    }
    c_vusdu = sched.classify_graph(g_vusdu)
    assert c_vusdu["model"] == "tt_usdu_video"
    assert c_vusdu["delegated"] is False
    rec_vusdu = sched.extract_graph_recipe(g_vusdu)
    assert rec_vusdu["model"] == "tt_usdu_video"
    assert rec_vusdu["mode"] == "video_usdu"
    assert rec_vusdu["width"] == 1920 and rec_vusdu["height"] == 1056
    assert rec_vusdu["frames"] == 73 and rec_vusdu["steps"] == 5

    # auto_1_5x preset must NOT fall through to widget default 1920x1056
    g_vusdu_auto = {
        "2": {"class_type": "LoadVideo", "inputs": {"file": "clip.mp4"}},
        "3": {
            "class_type": "TTMiniMaxH3VideoUltimateUpscale",
            "inputs": {
                "resolution_preset": "Auto 1.5x Match Aspect (Zero Crop · Recommended)",
                "width": 1920,
                "height": 1056,
                "steps": 5,
            },
        },
    }
    rec_auto = sched.extract_graph_recipe(g_vusdu_auto)
    assert rec_auto["model"] == "tt_usdu_video"
    assert "width" not in rec_auto and "height" not in rec_auto
    sum_auto, _ = sched.extract_graph_task_info(g_vusdu_auto)
    assert sum_auto is not None and "LoadVideo" not in sum_auto

    # 2. SeedVR2 single & batch: seedvr2_7b delegates; real COMBO label tt_usdu_video does NOT delegate; blank backend safe
    g_sv2 = {
        "1": {"class_type": "LoadVideo", "inputs": {"file": "shot.mp4"}},
        "2": {"class_type": "TTMiniMaxH3SeedVR2Upscale", "inputs": {"resolution_preset": "2K Widescreen 16:9 (1920x1056)"}},
    }
    c_sv2 = sched.classify_graph(g_sv2)
    assert c_sv2["model"] == "seedvr2_7b" and c_sv2["delegated"] is True
    s_sv2, _ = sched.extract_graph_task_info(g_sv2)
    assert s_sv2 is not None and "LoadVideo" not in s_sv2

    g_batch_vusdu = {
        "1": {
            "class_type": "TTMiniMaxH3SeedVR2BatchUpscale",
            "inputs": {"backend": "tt_usdu_video — TT-USDU Fast 2K (Zero Service Stop)"},
        }
    }
    c_bv = sched.classify_graph(g_batch_vusdu)
    assert c_bv["model"] == "tt_usdu_video" and c_bv["delegated"] is False

    g_batch_sv2 = {
        "1": {
            "class_type": "TTMiniMaxH3SeedVR2BatchUpscale",
            "inputs": {"backend": "seedvr2_7b — SeedVR2-7B Hero 2K (Best Quality)"},
        }
    }
    c_bs = sched.classify_graph(g_batch_sv2)
    assert c_bs["model"] == "seedvr2_7b" and c_bs["delegated"] is True

    g_batch_blank = {"1": {"class_type": "TTMiniMaxH3SeedVR2BatchUpscale", "inputs": {"backend": "   "}}}
    assert sched.classify_graph(g_batch_blank)["model"] == "seedvr2_7b"

    # 3. H3-Image size_preset parsing (leading 2048x2048 and Auto), USDU stills, FLUX3/PUP local vs remote, MASTER non-delegated
    g_img = {
        "1": {
            "class_type": "TTMiniMaxH3ImageGenerate",
            "inputs": {"size_preset": "2048x2048 · 4 MP Square (1:1 · ~2s) [Default]", "width": 1024, "height": 1024},
        }
    }
    c_img = sched.classify_graph(g_img)
    assert c_img["model"] == "h3image" and c_img["delegated"] is True
    rec_img = sched.extract_graph_recipe(g_img)
    assert rec_img["width"] == 2048 and rec_img["height"] == 2048

    g_img_auto = {
        "1": {
            "class_type": "TTMiniMaxH3ImageGenerate",
            "inputs": {"size_preset": "Auto (Match Ref 1 Aspect)", "width": 2048, "height": 2048},
        }
    }
    rec_ia = sched.extract_graph_recipe(g_img_auto)
    assert "width" not in rec_ia and "height" not in rec_ia

    g_usdu_stills = {"1": {"class_type": "LoadImage", "inputs": {}}, "2": {"class_type": "TTMiniMaxH3UltimateUpscale", "inputs": {}}}
    c_us = sched.classify_graph(g_usdu_stills)
    assert c_us["model"] == "tt_usdu_stills" and c_us["delegated"] is True

    g_flux_local = {"1": {"class_type": "TTFlux3Generate", "inputs": {"server_url": "http://127.0.0.1:8199"}}}
    assert sched.classify_graph(g_flux_local)["model"] == "flux3"
    assert sched.classify_graph(g_flux_local)["delegated"] is True

    g_flux_rem = {"1": {"class_type": "TTFlux3Generate", "inputs": {"server_url": "http://203.0.113.11:8199"}}}
    assert sched.classify_graph(g_flux_rem)["model"] == "flux3_remote"
    assert sched.classify_graph(g_flux_rem)["delegated"] is False

    g_pup_local = {"1": {"class_type": "TTFlux3UpsamplePrompt", "inputs": {"server_url": "http://127.0.0.1:8199"}}}
    assert sched.classify_graph(g_pup_local)["model"] == "flux3_pup"
    assert sched.classify_graph(g_pup_local)["delegated"] is True

    g_pup_rem = {"1": {"class_type": "TTFlux3UpsamplePrompt", "inputs": {"server_url": "http://203.0.113.11:8199"}}}
    assert sched.classify_graph(g_pup_rem)["model"] == "flux3_pup_remote"
    assert sched.classify_graph(g_pup_rem)["delegated"] is False

    g_master = {
        "1": {"class_type": "TTMiniMaxH3ImageGenerate", "inputs": {"size_preset": "2048x2048 · 4 MP"}},
        "2": {"class_type": "TTMiniMaxH3StackLoader", "inputs": {"mode": "fl2va — Image / Text", "custom_frames": 73}},
    }
    c_m = sched.classify_graph(g_master)
    assert c_m["model"] == "minimax_h3" and c_m["delegated"] is False

    g_sw = {"1": {"class_type": "TTMiniMaxH3StackSwitch", "inputs": {"target_stack": "flux3"}}}
    assert sched.classify_graph(g_sw)["model"] == "stack_switch"
    assert sched.classify_graph(g_sw)["delegated"] is True

    # 4. Delegated proxy ok finishes skip archive & recent_tasks, while errors are kept; model exposed in view/recent_tasks/ExternalTask/insights
    clk = _FakeClock()
    tel = sched.TelemetryLog(tmp_path / "events.jsonl", wall_ms_fn=clk.wall_ms)
    try:
        s = sched.FairQueueScheduler(kind="video", clock=clk, wall_ms_fn=clk.wall_ms, telemetry=tel, hw_sampler=lambda: None)
        s.note_enqueued("p_ok", tenant="operator", source="comfy-ui", summary="seedvr2_7b", recipe={"model": "seedvr2_7b"})
        w_ok = sched.QueuedWork(work_id="p_ok", kind="video", tenant="operator", seq=s.seq_for("p_ok"))
        # view() exposes model on waiting & now (and falls back to classify_graph when recipe absent)
        v_wait = s.view([w_ok], [], {}, clk.wall_ms())
        assert v_wait["waiting"][0]["model"] == "seedvr2_7b"
        v_fb = s.view([sched.QueuedWork(work_id="fb1", kind="video", tenant="operator", seq=99)], [], {}, clk.wall_ms(), graphs_by_id={"fb1": g_vusdu})
        assert v_fb["waiting"][0]["model"] == "tt_usdu_video"

        s.pick_next([w_ok], [])
        v_now = s.view([], [w_ok], {}, clk.wall_ms())
        assert v_now["now"]["model"] == "seedvr2_7b"
        clk.advance(120.0)
        s.note_finished("p_ok", status="success", delegated=True)

        # Delegated proxy error MUST still be recorded
        s.note_enqueued("p_err", tenant="operator", source="comfy-ui", summary="seedvr2_7b", recipe={"model": "seedvr2_7b"})
        w_err = sched.QueuedWork(work_id="p_err", kind="video", tenant="operator", seq=s.seq_for("p_err"))
        s.pick_next([w_err], [])
        clk.advance(3.0)
        s.note_finished("p_err", status="error", error="boom", delegated=True)

        # ExternalTask with explicit model across set_state, _expire_locked, observe_card_activity
        ext = sched.ExternalTaskRegistry(clock=clk, wall_ms_fn=clk.wall_ms, telemetry=tel, hw_sampler=lambda: None, edac_sampler=lambda: None, release_grace_s=5.0)
        reg = ext.register("sv2-1", name="SeedVR2 7B", tenant="friend", source="seedvr2", model="seedvr2_7b")
        assert reg["model"] == "seedvr2_7b"
        clk.advance(60.0)
        ext.set_state("sv2-1", "done", progress="ok")

        ext.register("lora-1", name="LoRA R4", tenant="operator", source="h3_lora_train", model="h3_lora_train", heartbeat_ttl_s=30.0)
        ext.observe_card_activity(cards_held=True, lock_reason="lora")
        clk.advance(10.0)
        ext.observe_card_activity(cards_held=False)
        clk.advance(6.0)
        ext.observe_card_activity(cards_held=False)  # auto-completes via observe_card_activity

        ext.register("sv3-exp", name="SeedVR2 3B", tenant="operator", source="seedvr2", model="seedvr2_3b", heartbeat_ttl_s=15.0)
        clk.advance(20.0)
        ext.snapshot()  # expires via _expire_locked

        # Invalid model tag rejected
        with pytest.raises(sched.BadSchedulerInputError):
            ext.register("bad-m", name="Bad", tenant="operator", model="bad model with spaces!")

        arch_rows = {r["work_id"]: r for r in tel.archive.recent_tasks(limit=20)}
        tel_rows = {r["work_id"]: r for r in tel.recent_tasks(limit=20, now_ms=clk.wall_ms())}
        assert "p_ok" not in arch_rows and "p_ok" not in tel_rows
        assert "p_err" in arch_rows and arch_rows["p_err"]["model"] == "seedvr2_7b"
        assert arch_rows["sv2-1"]["model"] == "seedvr2_7b"
        assert tel_rows["sv2-1"]["model"] == "seedvr2_7b"
        assert arch_rows["lora-1"]["model"] == "h3_lora_train"
        assert arch_rows["sv3-exp"]["model"] == "seedvr2_3b"

        ins = tel.archive.insights(days=7, now_ms=clk.wall_ms())
        assert "seedvr2_7b" in ins["by_model"]
        assert "h3_lora_train" in ins["by_model"]
        assert "seedvr2_3b" in ins["by_model"]
        assert "external:seedvr2" not in ins["by_model"]

        # Queue gate passes delegated=True for proxy graphs on finish
        class _FakePQ:
            def __init__(self) -> None:
                self.mutex = threading.Lock()
                self.not_empty = threading.Condition(self.mutex)
                self.queue: list[Any] = []
                self.currently_running: dict[int, Any] = {}
                self.task_counter = 1
                self.history: dict[str, Any] = {}
            def put(self, it: Any) -> None:
                with self.not_empty:
                    self.queue.append(it)
                    self.not_empty.notify_all()
            def get(self, timeout: float | None = None) -> Any:
                return None
            def task_done(self, item_id: Any, hist: Any, st: Any, process_item: Any = None) -> None:
                with self.mutex:
                    self.currently_running.pop(item_id, None)

        import tt_minimax_h3.queue_gate as qg
        pq = _FakePQ()
        gate = qg.install_on_queue(pq, clock=clk, wall_ms_fn=clk.wall_ms, telemetry=tel)
        assert gate is not None
        pq.put((1.0, "gate_proxy_1", g_sv2, {}))
        got = pq.get(timeout=0.1)
        assert got is not None
        clk.advance(50.0)
        pq.task_done(got[1], {}, {"status_str": "success"})
        assert "gate_proxy_1" not in {r["work_id"] for r in tel.archive.recent_tasks(limit=30)}
    finally:
        tel.close()


def test_saudit_vuln2_vuln6_malformed_port_and_post_close_archive(tmp_path: Path) -> None:
    """/saudit VULN-2 + VULN-6: malformed server_url port never crashes classify_graph; TelemetryLog/Archive.close() never reopens SQLite."""
    # VULN-2: out-of-range and non-numeric port must NOT raise ValueError
    for bad_u in ("http://127.0.0.1:99999", "http://localhost:abc", "http://[::1]:bad"):
        g = {"1": {"class_type": "TTFlux3Generate", "inputs": {"server_url": bad_u}}}
        c = sched.classify_graph(g)
        assert c["model"] == "flux3"

    # VULN-6: after tel.close(), subsequent record()/record_event() must NOT re-open archive._conn
    tel = sched.TelemetryLog(tmp_path / "closed_events.jsonl")
    arch = tel.archive
    assert arch is not None
    tel.close()
    assert arch._conn is None
    tel.record("finish", actor="operator", target={"work_id": "late1", "kind": "image", "model": "h3image"}, metrics={"status": "done", "render_s": 1.0})
    assert arch._conn is None, "VULN-6: TelemetryLog.record() re-opened archive.sqlite after close()!"
    arch.record_event({"type": "finish", "actor": "operator", "target": {"work_id": "late2", "kind": "image", "model": "h3image"}, "metrics": {"status": "done", "render_s": 1.0}})
    assert arch._conn is None, "VULN-6: OptimizationArchive.record_event() re-opened archive.sqlite after close()!"


def test_wave3_scheduler_client_close_handoff_atomic_and_lora_graph(tmp_path: Path, monkeypatch) -> None:
    """Wave 3 #45/#46/#47: SchedulerTaskClient HTTPError close, CardServiceHandoff atomic 0o644/symlink/rollback, LoRA settings_key & summary/recipe."""
    import io
    import stat
    import urllib.error

    # 1. #45: SchedulerTaskClient._post closes HTTPError socket and returns None
    closed: list[bool] = []

    class _TrackedFP(io.BytesIO):
        def close(self) -> None:
            closed.append(True)
            super().close()

    held_err = urllib.error.HTTPError("http://127.0.0.1:8197/scheduler/tasks/register", 400, "Bad", {}, _TrackedFP(b"bad"))
    monkeypatch.setattr(
        sched.urllib.request,
        "urlopen",
        lambda _req, timeout=5: (_ for _ in ()).throw(held_err),
    )
    cli = sched.SchedulerTaskClient("http://127.0.0.1:8197", task_id="t-w3", name="W3", owner_token_file=tmp_path / "no.tok")
    assert cli.register() is False
    assert closed == [True] and (held_err.fp is None or held_err.fp.closed)
    monkeypatch.undo()

    # 2. #46: CardServiceHandoff restores lock with 0o644 even under strict umask, refuses symlink target, and rolls back lock on systemctl start failure
    lock_p = tmp_path / "h3_stack.lock"
    orig_bytes = json.dumps({"locked": True, "reason": "lora-w3"}).encode("utf-8")
    lock_p.write_bytes(orig_bytes)

    # 2a. systemctl start fails (rc=1) -> lock MUST be restored immediately with 0o644!
    old_umask = os.umask(0o077)
    try:
        h_fail = sched.CardServiceHandoff(
            stack="h3image",
            lock_file=lock_p,
            refcnt_fn=lambda: 0,
            run_cmd=lambda _argv: 1,
            sleep_fn=lambda _s: None,
        )
        assert h_fail.on_pause_hand_to_inference() is False
        assert lock_p.is_file() and lock_p.read_bytes() == orig_bytes
        assert stat.S_IMODE(lock_p.lstat().st_mode) == 0o644

        # 2b. Successful pause -> resume restores 0o644 under umask 0o077
        h_ok = sched.CardServiceHandoff(
            stack="h3image",
            lock_file=lock_p,
            refcnt_fn=lambda: 0,
            run_cmd=lambda _argv: 0,
            sleep_fn=lambda _s: None,
        )
        assert h_ok.on_pause_hand_to_inference() is True
        assert not lock_p.exists()
        assert h_ok.on_resume_reclaim_cards() is True
        assert lock_p.is_file() and lock_p.read_bytes() == orig_bytes
        assert stat.S_IMODE(lock_p.lstat().st_mode) == 0o644

        # 2c. Symlink planted at lock_p before resume -> refused, target untouched, zero leftover tmp files
        victim = tmp_path / "victim.txt"
        victim.write_text("KEEP", encoding="utf-8")
        h_sym = sched.CardServiceHandoff(
            stack="h3image",
            lock_file=lock_p,
            refcnt_fn=lambda: 0,
            run_cmd=lambda _argv: 0,
            sleep_fn=lambda _s: None,
        )
        assert h_sym.on_pause_hand_to_inference() is True
        lock_p.symlink_to(victim)
        assert h_sym.on_resume_reclaim_cards() is True
        assert victim.read_text(encoding="utf-8") == "KEEP"
        assert lock_p.is_symlink()
        assert not list(tmp_path.glob(".h3_stack.lock.tmp_*"))
    finally:
        os.umask(old_umask)

    # 3. #47: LoRA settings_key parity (legacy == "" == "none" == "None (Main Model)") and summary/recipe surfacing for real LoRA
    base_loader = {"mode": "fl2va", "profile": "bfp8_sparse", "custom_width": 1280, "custom_height": 704, "custom_frames": 73}
    g_legacy = {"1": {"class_type": "TTMiniMaxH3StackLoader", "inputs": dict(base_loader)}}
    g_empty = {"1": {"class_type": "TTMiniMaxH3StackLoader", "inputs": {**base_loader, "lora_name": "", "lora_scale": 1.0}}}
    g_none = {"1": {"class_type": "TTMiniMaxH3StackLoader", "inputs": {**base_loader, "lora_name": "none", "lora_scale": 0.5}}}
    g_main = {"1": {"class_type": "TTMiniMaxH3StackLoader", "inputs": {**base_loader, "lora_name": "None (Main Model)", "lora_scale": 1.0}}}
    g_lora = {"1": {"class_type": "TTMiniMaxH3StackLoader", "inputs": {**base_loader, "lora_name": "char1", "lora_scale": 0.8}}}

    k_leg = sched.settings_key(g_legacy)
    assert sched.settings_key(g_empty) == k_leg
    assert sched.settings_key(g_none) == k_leg
    assert sched.settings_key(g_main) == k_leg
    assert sched.settings_key(g_lora) != k_leg

    for g_nolora in (g_legacy, g_empty, g_none, g_main):
        summ_n, _ = sched.extract_graph_task_info(g_nolora)
        rec_n = sched.extract_graph_recipe(g_nolora)
        assert summ_n is not None and "lora:" not in summ_n
        assert "lora" not in rec_n

    summ_l, _ = sched.extract_graph_task_info(g_lora)
    rec_l = sched.extract_graph_recipe(g_lora)
    assert summ_l is not None and "lora:char1" in summ_l
    assert rec_l.get("lora") == "char1"


def test_track2_recipe_profile_refs_tiers_eta_and_legacy_insights(tmp_path: Path) -> None:
    """Track 2: profile/refs/tier-steps extraction, profile SQLite migration, short-frame deprioritization, no cross-model overall_s, legacy insights backfill, passive fan/pcie/cooling."""
    # 1. TTMiniMaxH3GenerateRemote mode -> model routing (video_usdu & seedvr2_7b) + refs excluding ref_image_size
    g_vusdu = {
        "1": {
            "class_type": "TTMiniMaxH3GenerateRemote",
            "inputs": {"mode": "video_usdu", "profile": "bfp8_sparse", "width": 1024, "height": 576, "length": 141, "ref_image_size": "match"},
        }
    }
    assert sched.classify_graph(g_vusdu)["model"] == "tt_usdu_video"
    r_vusdu = sched.extract_graph_recipe(g_vusdu)
    assert r_vusdu["model"] == "tt_usdu_video" and r_vusdu["mode"] == "video_usdu"
    assert r_vusdu.get("profile") == "bfp8_sparse"
    assert "refs" not in r_vusdu  # ref_image_size MUST NOT be counted as a ref!

    g_sv2_rem = {"1": {"class_type": "TTMiniMaxH3GenerateRemote", "inputs": {"mode": "seedvr2_7b"}}}
    c_sv2 = sched.classify_graph(g_sv2_rem)
    assert c_sv2["model"] == "seedvr2_7b" and c_sv2["delegated"] is True

    # 2. MiniMaxH3ReferenceToVideo Pos+Neg max dedup (no double count!) + named tier steps + profile extraction
    g_ref2va = {
        "1": {"class_type": "TTMiniMaxH3StackLoader", "inputs": {"mode": "ref2va — Multi-Ref", "profile": "pristine_hifi4 — HiFi4", "custom_width": 1280, "custom_height": 704, "custom_frames": 141}},
        "2": {"class_type": "TTMiniMaxH3CinemaSampler", "inputs": {"tier": "fast48_pristine"}},
        "3": {
            "class_type": "MiniMaxH3ReferenceToVideo",
            "inputs": {
                "ref_image_size": "match",
                "ref_images.ref_image_0": ["10", 0],
                "ref_images.ref_image_1": ["11", 0],
                "ref_videos.ref_video_0": ["12", 0],
                "ref_audios.ref_audio_0": ["13", 0],
            },
        },
        "4": {
            "class_type": "MiniMaxH3ReferenceToVideo",
            "inputs": {
                "ref_image_size": "match",
                "ref_images.ref_image_0": ["10", 0],
                "ref_images.ref_image_1": ["11", 0],
                "ref_videos.ref_video_0": ["12", 0],
                "ref_audios.ref_audio_0": ["13", 0],
            },
        },
    }
    rec_r2v = sched.extract_graph_recipe(g_ref2va)
    assert rec_r2v["profile"] == "pristine_hifi4"
    assert rec_r2v["steps"] == 10
    assert rec_r2v["refs"] == 4  # max(4, 4), NOT 8 and NOT 5!

    # Named tier alias steps (cinema_16_extreme -> 16, smart12_cinema -> 12, final -> 16)
    for tier_lbl, exp_st in (("cinema_16_extreme", 16), ("smart12_cinema", 12), ("final", 16), ("option_a", 12)):
        g_t = {
            "1": {"class_type": "TTMiniMaxH3StackLoader", "inputs": {"mode": "fl2va", "profile": "bfp8_sparse_hi"}},
            "2": {"class_type": "TTMiniMaxH3CinemaSampler", "inputs": {"tier": tier_lbl}},
        }
        rt = sched.extract_graph_recipe(g_t)
        assert rt["steps"] == exp_st and rt["profile"] == "bfp8_sparse_hi"

    # 3. Profile separation in SQLite archive + warm-seed + short-frame deprioritization + no cross-model overall_s
    clk = _FakeClock(1000.0)
    db_p = tmp_path / "profile_eta.sqlite"
    with sched.OptimizationArchive(db_p, wall_ms_fn=clk.wall_ms) as arch:
        arch.record_event({
            "type": "finish", "ts_ms": 100_000, "actor": "operator",
            "target": {"kind": "video", "work_id": "w_bfp8", "recipe": {"model": "minimax_h3", "mode": "fl2va", "profile": "bfp8_sparse", "width": 1280, "height": 704, "frames": 73, "steps": 10}},
            "metrics": {"status": "success", "render_s": 40.8},
        })
        arch.record_event({
            "type": "finish", "ts_ms": 105_000, "actor": "operator",
            "target": {"kind": "video", "work_id": "w_hifi4", "recipe": {"model": "minimax_h3", "mode": "fl2va", "profile": "pristine_hifi4", "width": 1280, "height": 704, "frames": 73, "steps": 10}},
            "metrics": {"status": "success", "render_s": 62.8},
        })
        arch.record_event({
            "type": "finish", "ts_ms": 110_000, "actor": "operator",
            "target": {"kind": "video", "work_id": "w_tiny", "recipe": {"model": "minimax_h3", "mode": "fl2va", "profile": "pristine_hifi4", "width": 1280, "height": 704, "frames": 5, "steps": 10}},
            "metrics": {"status": "success", "render_s": 6.7},
        })
        # Pre-PR #150 legacy rows (model IS NULL, plus misattributed video_usdu, plus external:seedvr2 untouched)
        arch.record_event({
            "type": "finish", "ts_ms": 115_000, "actor": "operator",
            "target": {"kind": "video", "work_id": "leg_vusdu", "source": "friend-ui", "summary": "video_usdu 141f 0x0", "recipe": {"model": "minimax_h3", "mode": "fl2va"}},
            "metrics": {"status": "success", "render_s": 43.2},
        })
        arch.record_event({
            "type": "finish", "ts_ms": 116_000, "actor": "operator",
            "target": {"kind": "video", "work_id": "leg_sv2", "source": "comfy-ui", "summary": "ComfyUI (TTMiniMaxH3SeedVR2BatchUpscale)"},
            "metrics": {"status": "success", "render_s": 135.0},
        })
        arch.record_event({
            "type": "finish", "ts_ms": 117_000, "actor": "operator",
            "target": {"kind": "video", "work_id": "leg_load", "source": "comfy-ui", "summary": "ComfyUI (LoadVideo)"},
            "metrics": {"status": "success", "render_s": 120.0},
        })
        arch.record_event({
            "type": "external_task_done", "ts_ms": 118_000, "actor": "operator",
            "target": {"kind": "external", "task_id": "sv2-ext", "source": "seedvr2"},
            "metrics": {"status": "done", "render_s": 90.0},
        })

        seeded = arch.recent_recipe_durations("video")
        assert any(r.get("profile") == "pristine_hifi4" for r, _ in seeded)
        ins = arch.insights(days=7, now_ms=200_000)
        assert "tt_usdu_video" in ins["by_model"]
        assert "seedvr2_7b" in ins["by_model"]
        assert "comfy_other" in ins["by_model"]
        assert "external:seedvr2" in ins["by_model"]  # external rows NEVER rewritten!
        assert "video" not in ins["by_model"]

    s = sched.FairQueueScheduler(kind="video", clock=clk, wall_ms_fn=clk.wall_ms, hw_sampler=lambda: None)
    for rec_item, r_s in seeded:
        s._record_recipe_duration_locked(rec_item, r_s)
    assert s.estimate_for_recipe({"model": "minimax_h3", "mode": "fl2va", "profile": "bfp8_sparse", "width": 1280, "height": 704, "frames": 73, "steps": 10}) == 40.8
    assert s.estimate_for_recipe({"model": "minimax_h3", "mode": "fl2va", "profile": "pristine_hifi4", "width": 1280, "height": 704, "frames": 73, "steps": 10}) == 62.8
    # Short-frame 5f clip (matching profile pristine_hifi4) MUST NOT outrank 73f when scaling to 243f!
    est_243 = s.estimate_for_recipe({"model": "minimax_h3", "mode": "fl2va", "profile": "pristine_hifi4", "width": 1280, "height": 704, "frames": 243, "steps": 10})
    assert est_243 is not None and 150.0 <= est_243 <= 220.0, f"short-frame poisoned 243f est: {est_243}"

    # FairQueueScheduler.view() must NOT fall back to cross-model overall_s when model is known (e.g. tt_usdu_video)
    s.note_enqueued("w_u", tenant="operator", recipe={"model": "tt_usdu_video", "mode": "video_usdu", "frames": 73})
    w_u = sched.QueuedWork(work_id="w_u", kind="video", tenant="operator", batch_id=None, seq=1)
    hist_other = {
        "old1": {
            "prompt": [0, "old1", {"1": {"class_type": "OtherNode", "inputs": {}}}, {}],
            "status": {
                "status_str": "success",
                "messages": [["execution_start", {"timestamp": 1000}], ["execution_success", {"timestamp": 186_000}]],
            },
        }
    }
    v = s.view(pending=[], running=[w_u], history=hist_other, now_ms=1_000_000)
    assert v["now"]["est_s"] is None

    # 4. read_h6_stage_counters qwen_total_s + passive fan_rpm / pcie_link / cooling / temp_spread_warn
    st_f = tmp_path / "h6_server_stats.json"
    st_f.write_text(json.dumps({"uptime_s": 50.0, "total_dit_s": 20.0, "vae_total_s": 5.0, "vae_enc_total_s": 1.0, "qwen_total_s": 3.4}), encoding="utf-8")
    cnt = sched.read_h6_stage_counters(st_f)
    assert cnt is not None and cnt["qwen_total_s"] == 3.4

    sys_root = tmp_path / "sys_tt"
    c0_hw = sys_root / "tenstorrent!0" / "device" / "hwmon" / "hwmon1"
    c1_hw = sys_root / "tenstorrent!1" / "device" / "hwmon" / "hwmon2"
    c0_hw.mkdir(parents=True)
    c1_hw.mkdir(parents=True)
    (sys_root / "tenstorrent!0" / "tt_card_type").write_text("p150a\n", encoding="utf-8")
    (sys_root / "tenstorrent!0" / "device" / "current_link_speed").write_text("16.0 GT/s PCIe\n", encoding="utf-8")
    (sys_root / "tenstorrent!0" / "device" / "current_link_width").write_text("16\n", encoding="utf-8")
    (c0_hw / "temp1_input").write_text("46000\n", encoding="utf-8")
    (c0_hw / "power1_input").write_text("40000000\n", encoding="utf-8")
    (c0_hw / "fan1_input").write_text("4067\n", encoding="utf-8")

    (sys_root / "tenstorrent!1" / "tt_card_type").write_text("p150b\n", encoding="utf-8")
    (sys_root / "tenstorrent!1" / "device" / "current_link_speed").write_text("16.0 GT/s PCIe\n", encoding="utf-8")
    (sys_root / "tenstorrent!1" / "device" / "current_link_width").write_text("16\n", encoding="utf-8")
    (c1_hw / "temp1_input").write_text("58000\n", encoding="utf-8")
    (c1_hw / "power1_input").write_text("45000000\n", encoding="utf-8")

    snap = sched.sample_tt_cards_passive(sys_root)
    assert snap is not None and snap["temp_spread_warn"] is True
    by_dev = {c["dev"]: c for c in snap["cards"]}
    assert by_dev["tenstorrent!0"]["fan_rpm"] == 4067
    assert by_dev["tenstorrent!0"]["cooling"] == "active_fan"
    assert by_dev["tenstorrent!0"]["pcie_link"] == "16.0 GT/s PCIe x16"
    assert by_dev["tenstorrent!1"]["fan_rpm"] is None
    assert by_dev["tenstorrent!1"]["cooling"] == "passive_chassis"



