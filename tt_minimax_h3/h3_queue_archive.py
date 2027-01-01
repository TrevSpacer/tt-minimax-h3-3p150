# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Durable SQLite OptimizationArchive, JSONL TelemetryLog, and passive sysfs telemetry (stdlib only)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
import statistics
import sys
import threading
import time
from typing import Any, Callable, Sequence
import weakref

try:
    from . import h3_core_io as _core_io  # type: ignore[import-not-found]
except ImportError:
    _ARCH_TOOLS_DIR = str(Path(__file__).resolve().parent)
    if _ARCH_TOOLS_DIR not in sys.path:
        sys.path.insert(0, _ARCH_TOOLS_DIR)
    import h3_core_io as _core_io  # type: ignore[import-not-found]  # noqa: E402

OPERATOR = "operator"
CARD_TEMP_WARN_C = 86.0
CARD_TEMP_CRIT_C = 90.0
CARD_TEMP_SPREAD_WARN_C = 10.0
OFFBUS_TEMP_MC_THRESHOLD = 60_000_000
MIN_VALID_TEMP_MC = -40_000
OFFBUS_AICLK_THRESHOLD = 4_000_000_000
OFFBUS_POWER_UW_THRESHOLD = 600_000_000
MILLICELSIUS_PER_C = 1000.0
MICROWATTS_PER_W = 1_000_000.0
SYSFS_READ_MAX_BYTES = 64
SESSION_IDLE_CAP_S = 1800.0
DEFAULT_INSIGHTS_DAYS = 7
MAX_INSIGHTS_DAYS = 90
ARCHIVE_SQLITE_BUSY_MS = 5000
ARCHIVE_DB_FILENAME = "archive.sqlite"
ARCHIVE_MAX_RETENTION_DAYS = 365
ARCHIVE_MAX_ROWS = 250_000
ARCHIVE_PRUNE_EVERY_WRITES = 256
ARCHIVE_WAL_SUFFIXES = ("", "-wal", "-shm")
DEFAULT_TT_SYSFS_ROOT = Path("/sys/class/tenstorrent")
DEFAULT_EDAC_ROOT = Path("/sys/devices/system/edac/mc")
DEFAULT_READY_FILE_PATH = Path.home() / "h3_3card" / "h6.ready"
DEFAULT_H6_STATS_FILE_PATH = Path.home() / "h3_3card" / "h6_server_stats.json"
MAX_ERROR_SUMMARY_CHARS = 240
INSIGHTS_MAX_RECENT_FAILS = 15
STAGE_KEYS = ("qwen_s", "dit_s", "vae_s", "io_s")
STAGE_SHORT_NAMES = {"qwen_s": "qwen", "dit_s": "dit", "vae_s": "vae", "io_s": "io"}
ERROR_CLASS_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("oom", ("out of memory", "oom", "bad_alloc", "memoryerror", "allocat", "dram full", "enomem")),
    ("timeout", ("timed out", "timeout", "deadline exceeded")),
    ("heartbeat_expired", ("heartbeat expired", "expired")),
    ("stack_locked", ("stack lock", "h3-stack lock", "h3_stack.lock", "locked by", "card busy")),
    ("hardware", ("edac", "pcie", "arc message", "tenstorrent", "eth link", "device hang", "noc ", "silicon")),
    ("invalid_input", ("valueerror", "keyerror", "typeerror", "invalid ", "missing required", "bad request", "shape mismatch", "corrupt", "truncated")),
    ("cancelled", ("cancel", "interrupt", "abort")),
)
JOB_RUNS_MIGRATION_COLS: tuple[tuple[str, str], ...] = (
    ("created_ms", "INTEGER"),
    ("work_id", "TEXT"),
    ("source", "TEXT"),
    ("batch_id", "TEXT"),
    ("wait_s", "REAL"),
    ("est_s", "REAL"),
    ("est_err_s", "REAL"),
    ("idle_gap_s", "REAL"),
    ("model", "TEXT"),
    ("mode", "TEXT"),
    ("profile", "TEXT"),
    ("width", "INTEGER"),
    ("height", "INTEGER"),
    ("frames", "INTEGER"),
    ("steps", "INTEGER"),
    ("refs", "INTEGER"),
    ("batch_n", "INTEGER"),
    ("peak_temp_c", "REAL"),
    ("peak_power_w", "REAL"),
    ("hot_warn", "INTEGER NOT NULL DEFAULT 0"),
    ("hot_crit", "INTEGER NOT NULL DEFAULT 0"),
    ("hottest_card", "TEXT"),
    ("summary", "TEXT"),
    ("error_category", "TEXT"),
    ("error_summary", "TEXT"),
    ("stage_qwen_s", "REAL"),
    ("stage_dit_s", "REAL"),
    ("stage_vae_s", "REAL"),
    ("stage_io_s", "REAL"),
    ("temp_spread_c", "REAL"),
    ("card_temps_json", "TEXT"),
    ("dram_free_mib", "REAL"),
    ("edac_ce_delta", "INTEGER"),
    ("edac_ue_delta", "INTEGER"),
)
SECONDS_PER_DAY = 86400.0
DEFAULT_TELEMETRY_RETENTION_DAYS = 2.0
DEFAULT_TELEMETRY_RETENTION_S = DEFAULT_TELEMETRY_RETENTION_DAYS * SECONDS_PER_DAY
TELEMETRY_PRUNE_INTERVAL_S = 3600.0
EVENT_LOG_MAX_BYTES = 16 * 1024 * 1024
EVENT_LOG_TRIM_TARGET_RATIO = 0.75
RECENT_EVENTS_LIMIT = 500
MAX_INMEM_EVENTS = 2500
MAX_WAIT_SAMPLES = 256
MAX_TASK_NAME_CHARS = 120
MAX_DETAIL_CHARS = 240
MAX_SUMMARY_CHARS = 120
MAX_RECIPE_TAG_CHARS = 48
RECENT_TASKS_LIMIT = 500
DEFAULT_SCHEDULER_STATE_DIR = Path.home() / ".local" / "state" / "h3-scheduler"
LOG_FILE_MODE = 0o600
LOG_DIR_MODE = 0o700
MS_PER_SEC = 1000.0
ROUND_S_DIGITS = 1
TASK_EVENT_TYPES = frozenset({"finish", "external_task_done", "external_task_expired"})
PROFILE_VALID_KEYS = frozenset(
    {
        "bfp8_sparse",
        "bfp8_sparse_hi",
        "bfp8_fast",
        "bfp8_turbo",
        "pristine",
        "pristine_hifi4",
        "pristine_bf16",
        "pristine_bf16_hifi4",
    }
)
ARCHIVE_RECIPE_SEED_LIMIT = 200
SWITCH_DEDUP_WINDOW_S = 30.0
INSIGHTS_MAX_RECIPES = 15
SUMMARY_REFS_RE = re.compile(r"\b(\d+)ref\b")
SUMMARY_BATCH_RE = re.compile(r"\bx(\d+)\b")


@dataclass(frozen=True)
class GraphNodeSpec:
    model: str
    priority: int
    delegates_to: str | None = None
    mode_default: str | None = None
GRAPH_NODE_SPECS: dict[str, GraphNodeSpec] = {
    "TTMiniMaxH3VideoUltimateUpscale": GraphNodeSpec(model="tt_usdu_video", priority=90, delegates_to=None, mode_default="video_usdu"),
    "TTMiniMaxH3SeedVR2Upscale": GraphNodeSpec(model="seedvr2_7b", priority=90, delegates_to="external:seedvr2", mode_default="seedvr2_7b"),
    "TTMiniMaxH3SeedVR2BatchUpscale": GraphNodeSpec(model="seedvr2_7b", priority=90, delegates_to="dynamic:batch_backend"),
    "TTMiniMaxH3UltimateUpscale": GraphNodeSpec(model="tt_usdu_stills", priority=85, delegates_to="image:8199", mode_default="tt_usdu_stills"),
    "TTMiniMaxH3StackLoader": GraphNodeSpec(model="minimax_h3", priority=60, delegates_to=None),
    "TTMiniMaxH3GenerateRemote": GraphNodeSpec(model="minimax_h3", priority=60, delegates_to=None),
    "TTMiniMaxH3ImageGenerate": GraphNodeSpec(model="h3image", priority=50, delegates_to="image:8199"),
    "TTFlux3Generate": GraphNodeSpec(model="flux3", priority=50, delegates_to="dynamic:flux3_url"),
    "TTFlux3UpsamplePrompt": GraphNodeSpec(model="flux3_pup", priority=45, delegates_to="dynamic:flux3_url"),
    "TTMiniMaxH3Qwen3VLCard2": GraphNodeSpec(model="minimax_h3", priority=30, delegates_to=None),
    "TTMiniMaxH3FastVAE": GraphNodeSpec(model="minimax_h3", priority=30, delegates_to=None),
    "MiniMaxH3TTCard": GraphNodeSpec(model="minimax_h3", priority=30, delegates_to=None),
    "MiniMaxH3VAETTCard": GraphNodeSpec(model="minimax_h3", priority=30, delegates_to=None),
    "TTMiniMaxH3StackSwitch": GraphNodeSpec(model="stack_switch", priority=10, delegates_to="switch_events"),
}
GRAPH_NODE_MODEL_NAMES: dict[str, str] = {k: v.model for k, v in GRAPH_NODE_SPECS.items()}
PRESS_EVENT_TYPES = frozenset(
    {
        "priority_push",
        "priority_clear",
        "stack_switch",
        "priority_pop",
        "cancel_job",
        "external_task_pause_req",
        "external_task_registered",
        "external_task_paused",
        "external_task_resumed",
        "external_task_done",
        "external_task_expired",
    }
)


def clean_text(raw: Any, max_chars: int = MAX_SUMMARY_CHARS) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = re.sub(r"\s+", " ", "".join(ch if ord(ch) >= 32 else " " for ch in raw)).strip()
    if not cleaned:
        return None
    lim = max(8, int(max_chars))
    if len(cleaned) > lim:
        return cleaned[: lim - 1].rstrip() + "..."
    return cleaned


def detect_tt_device_holder(
    *,
    my_uid: int | None = None,
    proc_root: Path = Path("/proc"),
) -> tuple[int, str, int] | None:
    """Passively identify a same-user process holding /dev/tenstorrent* via /proc/<pid>/fd (zero card probe)."""
    uid_target = os.getuid() if my_uid is None else int(my_uid)
    my_pid = os.getpid()
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return None
    for pdir in entries:
        if not pdir.name.isdigit():
            continue
        pid = int(pdir.name)
        if pid == my_pid:
            continue
        try:
            st = pdir.stat()
            if st.st_uid != uid_target:
                continue
            fd_dir = pdir / "fd"
            holds_tt = False
            for fd_entry in fd_dir.iterdir():
                try:
                    target = os.readlink(str(fd_entry))
                except OSError:
                    continue
                if target.startswith("/dev/tenstorrent"):
                    holds_tt = True
                    break
            if not holds_tt:
                continue
            raw_cmd = (pdir / "cmdline").read_bytes()
            parts = [tok.decode("utf-8", errors="replace") for tok in raw_cmd.split(b"\x00") if tok]
            label = ""
            for tok in parts:
                base = Path(tok).name
                if base.startswith("python") or tok.startswith("-"):
                    continue
                label = base
                break
            if not label and parts:
                label = Path(parts[0]).name
            return pid, clean_text(label or f"pid-{pid}", MAX_TASK_NAME_CHARS) or f"pid-{pid}", int(st.st_uid)
        except OSError:
            continue
    return None


def normalize_model_name(raw: Any) -> str | None:
    """Normalize raw ComfyUI node class names into clean model labels for Insights & ETA keys."""
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    return GRAPH_NODE_MODEL_NAMES.get(s, s)
TIER_KEY_V2_PARTS = 9
TIER_KEY_LEGACY_MIN_PARTS = 6
LEGACY_SUMMARY_MODEL_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("tt_usdu_video", ("video_usdu", "ttminimaxh3videoultimateupscale")),
    ("seedvr2_7b", ("seedvr2_7b", "ttminimaxh3seedvr2")),
    ("tt_usdu_stills", ("tt_usdu_stills", "ttminimaxh3ultimateupscale")),
    ("minimax_h3", ("fl2va", "ref2va", "t2va", "ttminimaxh3stackloader", "ttminimaxh3generateremote")),
    ("h3image", ("h3image", "ttminimaxh3imagegenerate")),
)


def _infer_legacy_model(
    kind_low: str,
    model: Any,
    source: Any,
    mode: Any,
    summary: Any,
) -> str:
    """Resolve canonical non-external model name, backfilling pre-PR #150 NULL/misattributed rows on read."""
    norm_m = normalize_model_name(model)
    sum_low = str(summary or "").strip().lower()
    mode_low = str(mode or "").strip().lower()
    src_low = str(source or "").strip().lower()
    if norm_m == "minimax_h3":
        if sum_low.startswith("video_usdu") or mode_low == "video_usdu":
            return "tt_usdu_video"
        if sum_low.startswith("seedvr2_7b") or mode_low == "seedvr2_7b":
            return "seedvr2_7b"
        return norm_m
    if norm_m:
        return norm_m
    for canon_m, needles in LEGACY_SUMMARY_MODEL_RULES:
        if any(nd in sum_low or nd == mode_low for nd in needles):
            return canon_m
    if src_low == "image-api" or kind_low == "image":
        return "h3image"
    if src_low == "seedvr2":
        return "seedvr2_7b"
    if sum_low.startswith("comfyui ("):
        return "comfy_other"
    return str(kind_low or "unknown")


def _normalize_profile_tag(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    tokens = raw.strip().split()
    if not tokens:
        return None
    tok0 = tokens[0].lower()
    if tok0 in PROFILE_VALID_KEYS:
        return tok0
    return None


def _read_sysfs_str(p: Path, max_bytes: int = SYSFS_READ_MAX_BYTES) -> str | None:
    try:
        with p.open("rb") as fh:
            raw = fh.read(max_bytes)
        return raw.decode("utf-8", errors="replace").strip()
    except OSError:
        return None


def _read_sysfs_int(p: Path, max_bytes: int = SYSFS_READ_MAX_BYTES) -> int | None:
    s = _read_sysfs_str(p, max_bytes=max_bytes)
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        return None


def sample_tt_cards_passive(sysfs_root: Path = DEFAULT_TT_SYSFS_ROOT) -> dict[str, Any] | None:
    """Strictly passive sysfs card thermal/power/clock snapshot (never invokes active probes; safe at refcnt > 0)."""
    root = Path(sysfs_root)
    if not root.is_dir():
        return None
    cards: list[dict[str, Any]] = []
    try:
        entries = sorted(root.iterdir(), key=lambda x: x.name)
    except OSError:
        return None
    for d in entries:
        if not d.name.startswith("tenstorrent"):
            continue
        temp_c: float | None = None
        power_w: float | None = None
        fan_rpm: int | None = None
        aiclk_mhz: int | None = None
        card_type = _read_sysfs_str(d / "tt_card_type") or ""
        raw_speed = _read_sysfs_str(d / "device" / "current_link_speed")
        raw_width = _read_sysfs_str(d / "device" / "current_link_width")
        if raw_speed and raw_width:
            pcie_link: str | None = f"{raw_speed} x{raw_width}"
        elif raw_speed:
            pcie_link = raw_speed
        elif raw_width:
            pcie_link = f"x{raw_width}"
        else:
            pcie_link = None
        raw_clk = _read_sysfs_int(d / "tt_aiclk")
        if raw_clk is not None:
            if raw_clk >= OFFBUS_AICLK_THRESHOLD or raw_clk < 0:
                continue
            aiclk_mhz = raw_clk
        off_bus = False
        hw_dir = d / "device" / "hwmon"
        try:
            hw_list = sorted(hw_dir.glob("hwmon*")) if hw_dir.is_dir() else []
        except OSError:
            hw_list = []
        for hw in hw_list:
            raw_t = _read_sysfs_int(hw / "temp1_input")
            if raw_t is not None:
                if raw_t >= OFFBUS_TEMP_MC_THRESHOLD:
                    off_bus = True
                    break
                if raw_t >= MIN_VALID_TEMP_MC:
                    temp_c = round(raw_t / MILLICELSIUS_PER_C, 1)
            raw_p = _read_sysfs_int(hw / "power1_input")
            if raw_p is not None:
                if raw_p >= OFFBUS_POWER_UW_THRESHOLD:
                    off_bus = True
                    break
                if raw_p >= 0:
                    power_w = round(raw_p / MICROWATTS_PER_W, 1)
            raw_f = _read_sysfs_int(hw / "fan1_input")
            if raw_f is not None and raw_f >= 0:
                fan_rpm = raw_f
            break
        if off_bus:
            continue
        if temp_c is None and power_w is None and aiclk_mhz is None:
            continue
        cooling = (
            "active_fan"
            if fan_rpm is not None
            else ("passive_chassis" if card_type.lower().startswith("p150b") else "unknown")
        )
        cards.append({
            "dev": d.name,
            "type": card_type,
            "temp_c": temp_c,
            "power_w": power_w,
            "fan_rpm": fan_rpm,
            "cooling": cooling,
            "pcie_link": pcie_link,
            "aiclk_mhz": aiclk_mhz,
        })
    if not cards:
        return None
    temps = [(c["temp_c"], c["dev"]) for c in cards if c["temp_c"] is not None]
    powers = [c["power_w"] for c in cards if c["power_w"] is not None]
    max_temp_c, hottest_card = max(temps, key=lambda x: x[0]) if temps else (None, None)
    min_temp_c = min((t for t, _ in temps), default=None)
    temp_spread_c = round(max_temp_c - min_temp_c, 1) if (max_temp_c is not None and min_temp_c is not None) else None
    temp_spread_warn = bool(temp_spread_c is not None and temp_spread_c >= CARD_TEMP_SPREAD_WARN_C)
    card_temps = {c["dev"]: c["temp_c"] for c in cards if c["temp_c"] is not None}
    return {
        "cards": cards,
        "max_temp_c": max_temp_c,
        "min_temp_c": min_temp_c,
        "temp_spread_c": temp_spread_c,
        "temp_spread_warn": temp_spread_warn,
        "card_temps": card_temps,
        "hottest_card": hottest_card,
        "total_power_w": round(sum(powers), 1) if powers else None,
        "over_warn_cards": [c["dev"] for c in cards if c["temp_c"] is not None and c["temp_c"] >= CARD_TEMP_WARN_C],
        "over_crit_cards": [c["dev"] for c in cards if c["temp_c"] is not None and c["temp_c"] >= CARD_TEMP_CRIT_C],
    }


def classify_error(status: str | None, detail: str | None = None) -> str:
    """Classify a non-success job status + error detail into a compact operational failure category."""
    st = str(status or "").strip().lower()
    txt = f"{st} {str(detail or '').strip().lower()}"
    if st == "expired":
        return "heartbeat_expired"
    if "cancel" in st or "interrupt" in st:
        return "cancelled"
    for cat, needles in ERROR_CLASS_RULES:
        if any(nd in txt for nd in needles):
            return cat
    return "runtime_error"


def sanitize_stages(raw: Any) -> dict[str, float] | None:
    """Extract finite non-negative stage timings (qwen_s, dit_s, vae_s, io_s) rounded to 0.1s."""
    if not isinstance(raw, dict):
        return None
    out: dict[str, float] = {}
    for k in STAGE_KEYS:
        v = raw.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and float(v) >= 0.0:
            out[k] = round(float(v), ROUND_S_DIGITS)
    return out or None


def read_edac_counts(edac_root: Path = DEFAULT_EDAC_ROOT) -> tuple[int, int] | None:
    """Passively sum Linux EDAC corrected/uncorrected counts across memory controllers."""
    root = Path(edac_root)
    if not root.is_dir():
        return None
    ce_sum = 0
    ue_sum = 0
    found = False
    try:
        mcs = sorted(root.glob("mc*"))
    except OSError:
        return None
    for mc in mcs:
        ce = _read_sysfs_int(mc / "ce_count")
        ue = _read_sysfs_int(mc / "ue_count")
        if ce is not None:
            ce_sum += max(0, ce)
            found = True
        if ue is not None:
            ue_sum += max(0, ue)
            found = True
    return (ce_sum, ue_sum) if found else None


def read_ready_dram_free_mib(ready_file: Path | None = None) -> float | None:
    """Passively read per-card free DRAM MiB from h6.ready JSON without touching silicon."""
    rp = ready_file if ready_file is not None else Path(os.environ.get("H3_READY_FILE", str(DEFAULT_READY_FILE_PATH)))
    try:
        obj = json.loads(Path(rp).read_text(encoding="utf-8"))
        val = obj.get("dram_free_mib_per_card") if isinstance(obj, dict) else None
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)) and float(val) >= 0.0:
            return round(float(val), 1)
    except (OSError, json.JSONDecodeError):
        pass
    return None


def read_h6_stage_counters(stats_file: Path | None = None) -> dict[str, float] | None:
    """Passively read cumulative DiT/VAE/Qwen stage counters from h6_server_stats.json."""
    sp = stats_file if stats_file is not None else Path(os.environ.get("H3_STATS_FILE", str(DEFAULT_H6_STATS_FILE_PATH)))
    try:
        obj = json.loads(Path(sp).read_text(encoding="utf-8"))
        if not isinstance(obj, dict):
            return None
        out: dict[str, float] = {}
        for k in ("uptime_s", "total_dit_s", "vae_total_s", "vae_enc_total_s", "qwen_total_s"):
            v = obj.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and float(v) >= 0.0:
                out[k] = float(v)
        return out if ("total_dit_s" in out or "qwen_total_s" in out) else None
    except (OSError, json.JSONDecodeError):
        return None


def _summarize_stage_buckets(sums: dict[str, float], counts: dict[str, int]) -> dict[str, Any] | None:
    """Build average stage seconds + % share + bottleneck label from accumulated sums/counts."""
    avgs: dict[str, float] = {}
    max_n = 0
    for k in STAGE_KEYS:
        n = counts.get(k, 0)
        if n > 0:
            avgs[k] = round(sums.get(k, 0.0) / n, ROUND_S_DIGITS)
            max_n = max(max_n, n)
    if not avgs:
        return None
    tot = sum(avgs.values())
    out: dict[str, Any] = dict(avgs)
    if tot > 0.0:
        for k, v in avgs.items():
            out[f"{STAGE_SHORT_NAMES[k]}_pct"] = round((v / tot) * 100.0, 1)
    top_k = max(avgs.items(), key=lambda kv: kv[1])[0]
    out["bottleneck"] = STAGE_SHORT_NAMES[top_k]
    out["samples"] = max_n
    return out


def merge_telemetry_summaries(base: dict[str, Any], *others: dict[str, Any] | None) -> dict[str, Any]:
    """Merge TelemetryLog.summary() dicts across gateway, video gate, and image scheduler."""
    merged_disp: dict[str, int] = {}
    presses_24h = int(base.get("priority_presses_24h") or 0)
    wait_sum = 0.0
    wait_n = 0
    max_wait: float | None = None
    est_err: float | None = None
    log_entries = 0
    log_bytes = 0
    retention_days = float(base.get("retention_days") or DEFAULT_TELEMETRY_RETENTION_DAYS)
    for src in (base, *others):
        if not isinstance(src, dict):
            continue
        disp = src.get("dispatched_by_kind_tenant")
        if isinstance(disp, dict):
            for k, v in disp.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    merged_disp[str(k)] = merged_disp.get(str(k), 0) + int(v)
        p24 = src.get("priority_presses_24h")
        if isinstance(p24, (int, float)) and not isinstance(p24, bool):
            presses_24h = max(presses_24h, int(p24))
        aw = src.get("avg_queue_wait_s")
        wn = src.get("wait_sample_count")
        if isinstance(aw, (int, float)) and not isinstance(aw, bool):
            cnt = int(wn) if isinstance(wn, (int, float)) and not isinstance(wn, bool) and int(wn) > 0 else 1
            wait_sum += float(aw) * cnt
            wait_n += cnt
        mw = src.get("max_queue_wait_s")
        if isinstance(mw, (int, float)) and not isinstance(mw, bool):
            max_wait = float(mw) if max_wait is None else max(max_wait, float(mw))
        ee = src.get("est_median_abs_err_s")
        if est_err is None and isinstance(ee, (int, float)) and not isinstance(ee, bool):
            est_err = float(ee)
        le = src.get("log_entries")
        if isinstance(le, (int, float)) and not isinstance(le, bool):
            log_entries += int(le)
        lb = src.get("log_bytes")
        if isinstance(lb, (int, float)) and not isinstance(lb, bool):
            log_bytes += int(lb)
    return {
        "dispatched_by_kind_tenant": merged_disp,
        "priority_presses_24h": int(presses_24h),
        "avg_queue_wait_s": round(wait_sum / wait_n, ROUND_S_DIGITS) if wait_n > 0 else None,
        "max_queue_wait_s": round(max_wait, ROUND_S_DIGITS) if max_wait is not None else None,
        "wait_sample_count": int(wait_n),
        "est_median_abs_err_s": round(est_err, ROUND_S_DIGITS) if est_err is not None else None,
        "log_entries": int(log_entries),
        "log_bytes": int(log_bytes),
        "retention_days": round(retention_days, ROUND_S_DIGITS),
    }


def _percentile(sorted_vals: Sequence[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(float(sorted_vals[0]), ROUND_S_DIGITS)
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = k - lo
    val = float(sorted_vals[lo]) + frac * (float(sorted_vals[hi]) - float(sorted_vals[lo]))
    return round(val, ROUND_S_DIGITS)


def _close_sqlite_conn_ref(conn_box: list[sqlite3.Connection | None]) -> None:
    conn = conn_box[0]
    conn_box[0] = None
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass


class OptimizationArchive:
    """Durable WAL SQLite archive (never pruned by 2-day JSONL retention) for card utilization & thermal insights."""

    def __init__(
        self,
        db_path: Path,
        *,
        wall_ms_fn: Callable[[], int] | None = None,
    ) -> None:
        self._path = Path(db_path)
        self._wall_ms = wall_ms_fn if wall_ms_fn is not None else (lambda: int(time.time() * MS_PER_SEC))
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        self._conn_box: list[sqlite3.Connection | None] = [None]
        self._finalizer = weakref.finalize(self, _close_sqlite_conn_ref, self._conn_box)
        self._schema_ready = False
        self._closed = False
        self._write_count = 0
        self._write_errors = 0
        self._init_schema()

    def __enter__(self) -> "OptimizationArchive":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    @staticmethod
    def _is_safe_file(p: Path) -> bool:
        try:
            st = p.lstat()
        except FileNotFoundError:
            return True
        except OSError:
            return False
        return stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid()

    @classmethod
    def _is_safe_path(cls, p: Path) -> bool:
        try:
            if p.parent.exists():
                pst = p.parent.lstat()
                if stat.S_ISLNK(pst.st_mode) or not stat.S_ISDIR(pst.st_mode):
                    return False
        except OSError:
            return False
        return all(cls._is_safe_file(Path(f"{p}{suf}")) for suf in ARCHIVE_WAL_SUFFIXES)

    def _close_conn_locked(self) -> None:
        conn = self._conn
        self._conn = None
        self._conn_box[0] = None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    @property
    def write_errors(self) -> int:
        with self._lock:
            return int(self._write_errors)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._close_conn_locked()

    def _ensure_conn_locked(self, *, init: bool = False) -> sqlite3.Connection | None:
        if self._closed:
            return None
        if not self._is_safe_path(self._path):
            self._close_conn_locked()
            return None
        if self._conn is not None and (self._schema_ready or not init):
            return self._conn
        self._close_conn_locked()
        try:
            parent_new = not self._path.parent.exists()
            self._path.parent.mkdir(parents=True, exist_ok=True)
            if parent_new:
                try:
                    os.chmod(self._path.parent, LOG_DIR_MODE)
                except OSError:
                    pass
            flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(str(self._path), flags, LOG_FILE_MODE)
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid():
                    return None
                os.fchmod(fd, LOG_FILE_MODE)
            finally:
                os.close(fd)
            conn = sqlite3.connect(
                str(self._path),
                timeout=ARCHIVE_SQLITE_BUSY_MS / MS_PER_SEC,
                check_same_thread=False,
            )
            self._conn = conn
            self._conn_box[0] = conn
            conn.execute(f"PRAGMA busy_timeout={ARCHIVE_SQLITE_BUSY_MS}")
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA temp_store=MEMORY")
            if init or not self._schema_ready:
                self._apply_schema_locked(conn)
            return conn
        except (OSError, sqlite3.Error):
            self._close_conn_locked()
            return None

    def _apply_schema_locked(self, conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS job_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_ms INTEGER NOT NULL,
                created_ms INTEGER,
                work_id TEXT,
                kind TEXT NOT NULL,
                tenant TEXT NOT NULL,
                source TEXT,
                batch_id TEXT,
                status TEXT NOT NULL,
                wait_s REAL,
                render_s REAL,
                est_s REAL,
                est_err_s REAL,
                idle_gap_s REAL,
                model TEXT,
                mode TEXT,
                width INTEGER,
                height INTEGER,
                frames INTEGER,
                steps INTEGER,
                refs INTEGER,
                batch_n INTEGER,
                peak_temp_c REAL,
                peak_power_w REAL,
                hot_warn INTEGER NOT NULL DEFAULT 0,
                hot_crit INTEGER NOT NULL DEFAULT 0,
                hottest_card TEXT,
                summary TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_job_runs_ts ON job_runs(ts_ms);
            CREATE TABLE IF NOT EXISTS switch_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_ms INTEGER NOT NULL,
                actor TEXT NOT NULL,
                from_stack TEXT,
                to_stack TEXT,
                switch_s REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_switch_events_ts ON switch_events(ts_ms);
            """
        )
        existing_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(job_runs)").fetchall()}
        for col_name, col_type in JOB_RUNS_MIGRATION_COLS:
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE job_runs ADD COLUMN {col_name} {col_type}")
        conn.commit()
        self._schema_ready = True

    def _init_schema(self) -> None:
        with self._lock:
            self._ensure_conn_locked(init=True)

    @staticmethod
    def _finite_float(raw: Any, *, nonneg: bool = False) -> float | None:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return None
        val = float(raw)
        if not math.isfinite(val):
            return None
        if nonneg and val < 0.0:
            return None
        return val

    def _maybe_prune_locked(self, conn: sqlite3.Connection, now_ms: int) -> None:
        self._write_count += 1
        if (self._write_count % ARCHIVE_PRUNE_EVERY_WRITES) != 0:
            return
        cutoff_ms = int(now_ms) - int(ARCHIVE_MAX_RETENTION_DAYS * SECONDS_PER_DAY * MS_PER_SEC)
        conn.execute("DELETE FROM job_runs WHERE ts_ms < ?", (cutoff_ms,))
        conn.execute("DELETE FROM switch_events WHERE ts_ms < ?", (cutoff_ms,))
        row = conn.execute("SELECT COUNT(*) FROM job_runs").fetchone()
        cnt = int(row[0]) if row else 0
        if cnt > ARCHIVE_MAX_ROWS:
            excess = cnt - ARCHIVE_MAX_ROWS
            conn.execute(
                "DELETE FROM job_runs WHERE id IN (SELECT id FROM job_runs ORDER BY ts_ms ASC, id ASC LIMIT ?)",
                (excess,),
            )
        conn.commit()
        try:
            conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
        except sqlite3.Error:
            pass

    def record_event(self, ev: dict[str, Any]) -> None:
        ev_type = str(ev.get("type") or "")
        if ev_type not in TASK_EVENT_TYPES and ev_type != "stack_switch":
            return
        ts_ms = int(ev.get("ts_ms") or self._wall_ms())
        tgt = ev.get("target") if isinstance(ev.get("target"), dict) else {}
        met = ev.get("metrics") if isinstance(ev.get("metrics"), dict) else {}
        with self._lock:
            conn = self._ensure_conn_locked(init=not self._schema_ready)
            if conn is None:
                self._write_errors += 1
                return
            try:
                if ev_type == "stack_switch":
                    sw_s = self._finite_float(met.get("switch_s"), nonneg=True) or 0.0
                    conn.execute(
                        "INSERT INTO switch_events (ts_ms, actor, from_stack, to_stack, switch_s) VALUES (?, ?, ?, ?, ?)",
                        (ts_ms, str(ev.get("actor") or "system"), tgt.get("from_stack"), tgt.get("to_stack"), sw_s),
                    )
                else:
                    rec = tgt.get("recipe") if isinstance(tgt.get("recipe"), dict) else {}
                    status = str(met.get("status") or tgt.get("status") or ("expired" if ev_type == "external_task_expired" else "done"))
                    kind = str(tgt.get("kind") or ("external" if ev_type.startswith("external_") else "video"))
                    tenant = str(tgt.get("tenant") or ev.get("actor") or OPERATOR)
                    work_id = str(tgt.get("work_id") or tgt.get("task_id") or "")
                    st_low = status.lower()
                    is_ok_st = st_low in ("success", "done")
                    if bool(tgt.get("delegated")) and is_ok_st:
                        return
                    err_sum = clean_text(met.get("error_summary") or tgt.get("error_summary") or (ev.get("detail") if not is_ok_st else None), MAX_ERROR_SUMMARY_CHARS)
                    err_cat = None if is_ok_st else (clean_text(met.get("error_category") or tgt.get("error_category"), 40) or classify_error(status, err_sum))
                    stages_d = sanitize_stages(met.get("stages")) or {}
                    ct_raw = met.get("card_temps")
                    ct_json = json.dumps(ct_raw, separators=(",", ":"), sort_keys=True) if isinstance(ct_raw, dict) and ct_raw else None
                    ce_raw = met.get("edac_ce_delta")
                    ue_raw = met.get("edac_ue_delta")
                    ce_d = int(ce_raw) if isinstance(ce_raw, int) and not isinstance(ce_raw, bool) and ce_raw >= 0 else None
                    ue_d = int(ue_raw) if isinstance(ue_raw, int) and not isinstance(ue_raw, bool) and ue_raw >= 0 else None
                    eff_model = rec.get("model") or tgt.get("model")
                    if not eff_model and kind == "external" and tgt.get("source"):
                        eff_model = f"external:{str(tgt.get('source')).strip()}"
                    conn.execute(
                        """
                        INSERT INTO job_runs (
                            ts_ms, created_ms, work_id, kind, tenant, source, batch_id, status,
                            wait_s, render_s, est_s, est_err_s, idle_gap_s,
                            model, mode, profile, width, height, frames, steps, refs, batch_n,
                            peak_temp_c, peak_power_w, hot_warn, hot_crit, hottest_card, summary,
                            error_category, error_summary,
                            stage_qwen_s, stage_dit_s, stage_vae_s, stage_io_s,
                            temp_spread_c, card_temps_json, dram_free_mib, edac_ce_delta, edac_ue_delta
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            ts_ms,
                            tgt.get("created_ms"),
                            work_id,
                            kind,
                            tenant,
                            tgt.get("source"),
                            tgt.get("batch_id"),
                            status,
                            self._finite_float(met.get("queue_wait_s"), nonneg=True),
                            self._finite_float(met.get("render_s"), nonneg=True),
                            self._finite_float(met.get("est_s"), nonneg=True),
                            self._finite_float(met.get("est_err_s")),
                            self._finite_float(met.get("idle_gap_s"), nonneg=True),
                            eff_model,
                            clean_text(rec.get("mode"), MAX_RECIPE_TAG_CHARS),
                            _normalize_profile_tag(rec.get("profile")),
                            rec.get("width"),
                            rec.get("height"),
                            rec.get("frames"),
                            rec.get("steps"),
                            rec.get("refs"),
                            rec.get("batch_n"),
                            self._finite_float(met.get("peak_temp_c")),
                            self._finite_float(met.get("peak_power_w"), nonneg=True),
                            1 if met.get("hot_warn") else 0,
                            1 if met.get("hot_crit") else 0,
                            met.get("hottest_card"),
                            tgt.get("summary") or (ev.get("detail") if kind == "external" else None),
                            err_cat,
                            err_sum,
                            self._finite_float(stages_d.get("qwen_s"), nonneg=True),
                            self._finite_float(stages_d.get("dit_s"), nonneg=True),
                            self._finite_float(stages_d.get("vae_s"), nonneg=True),
                            self._finite_float(stages_d.get("io_s"), nonneg=True),
                            self._finite_float(met.get("temp_spread_c"), nonneg=True),
                            ct_json,
                            self._finite_float(met.get("dram_free_mib"), nonneg=True),
                            ce_d,
                            ue_d,
                        ),
                    )
                conn.commit()
                self._maybe_prune_locked(conn, ts_ms)
            except sqlite3.Error:
                self._write_errors += 1
                self._close_conn_locked()

    def recent_recipe_durations(
        self,
        kind: str,
        *,
        limit_rows: int = ARCHIVE_RECIPE_SEED_LIMIT,
    ) -> list[tuple[dict[str, Any], float]]:
        """Return recent successful (recipe, render_s) pairs oldest-first for warm-starting ETA buckets."""
        lim = max(1, int(limit_rows))
        rows: list[tuple[Any, ...]] = []
        with self._lock:
            conn = self._ensure_conn_locked(init=not self._schema_ready)
            if conn is None:
                return []
            try:
                rows = conn.execute(
                    """
                    SELECT model, mode, profile, width, height, frames, steps, refs, batch_n, summary, render_s
                    FROM job_runs
                    WHERE kind = ? AND lower(status) IN ('success', 'done') AND render_s > 0 AND model IS NOT NULL
                    ORDER BY ts_ms DESC, id DESC
                    LIMIT ?
                    """,
                    (str(kind), lim),
                ).fetchall()
            except sqlite3.Error:
                self._close_conn_locked()
                return []
        out: list[tuple[dict[str, Any], float]] = []
        for model, mode, prof, w, h, fr, st, refs, bn, summ, r_s in reversed(rows):
            rf = self._finite_float(r_s, nonneg=True)
            if rf is None or rf <= 0.0:
                continue
            rec: dict[str, Any] = {"model": normalize_model_name(model) or str(model)}
            if isinstance(mode, str) and mode.strip():
                rec["mode"] = mode.strip()
            norm_p = _normalize_profile_tag(prof)
            if norm_p is not None:
                rec["profile"] = norm_p
            if isinstance(w, int) and w > 0 and isinstance(h, int) and h > 0:
                rec["width"], rec["height"] = w, h
            if isinstance(fr, int) and fr > 0:
                rec["frames"] = fr
            if isinstance(st, int) and st > 0:
                rec["steps"] = st
            if isinstance(refs, int) and refs >= 0:
                rec["refs"] = refs
            elif isinstance(summ, str):
                m_r = SUMMARY_REFS_RE.search(summ)
                if m_r:
                    rec["refs"] = int(m_r.group(1))
            if isinstance(bn, int) and bn > 0:
                rec["batch_n"] = bn
            elif isinstance(summ, str):
                m_b = SUMMARY_BATCH_RE.search(summ)
                if m_b:
                    rec["batch_n"] = int(m_b.group(1))
            out.append((rec, rf))
        return out

    def has_recent_switch(
        self,
        *,
        within_s: float = SWITCH_DEDUP_WINDOW_S,
        now_ms: int | None = None,
    ) -> bool:
        """Return True if a stack_switch row was recorded within the last within_s seconds."""
        cur_ms = int(self._wall_ms() if now_ms is None else now_ms)
        cutoff_ms = cur_ms - int(max(0.0, float(within_s)) * MS_PER_SEC)
        with self._lock:
            conn = self._ensure_conn_locked(init=not self._schema_ready)
            if conn is None:
                return False
            try:
                row = conn.execute(
                    "SELECT 1 FROM switch_events WHERE ts_ms >= ? LIMIT 1",
                    (cutoff_ms,),
                ).fetchone()
                return row is not None
            except sqlite3.Error:
                self._close_conn_locked()
                return False

    def insights(self, *, days: int = DEFAULT_INSIGHTS_DAYS, now_ms: int | None = None) -> dict[str, Any]:
        win_days = max(1, min(MAX_INSIGHTS_DAYS, int(days)))
        cur_ms = int(self._wall_ms() if now_ms is None else now_ms)
        cutoff_ms = cur_ms - int(win_days * SECONDS_PER_DAY * MS_PER_SEC)
        total_jobs = 0
        success_jobs = 0
        failed_jobs = 0
        cancelled_jobs = 0
        busy_s = 0.0
        waits: list[float] = []
        est_abs: list[float] = []
        est_abs_video: list[float] = []
        est_abs_image: list[float] = []
        intervals: list[tuple[float, float]] = []
        by_tenant_raw: dict[str, dict[str, Any]] = {}
        by_model_raw: dict[str, dict[str, Any]] = {}
        by_recipe_raw: dict[str, dict[str, Any]] = {}
        stage_by_kind_sums: dict[str, dict[str, float]] = {}
        stage_by_kind_cnts: dict[str, dict[str, int]] = {}
        error_by_cat: dict[str, int] = {}
        recent_fails: list[dict[str, Any]] = []
        daily_raw: dict[str, dict[str, Any]] = {}
        max_temp_c: float | None = None
        hottest_card: str | None = None
        per_card_max_temp: dict[str, float] = {}
        spreads: list[float] = []
        min_dram_free_mib: float | None = None
        edac_ce_delta_total = 0
        edac_ue_delta_total = 0
        powers: list[float] = []
        jobs_over_86 = 0
        jobs_over_90 = 0
        sw_count = 0
        switch_s = 0.0
        total_archive_rows = 0
        write_errors = 0

        with self._lock:
            write_errors = int(self._write_errors)
            conn = self._ensure_conn_locked(init=not self._schema_ready)
            if conn is not None:
                try:
                    cur = conn.execute(
                        """
                        SELECT ts_ms, kind, tenant, source, status, wait_s, render_s, est_err_s, idle_gap_s,
                               model, mode, width, height, frames, steps, refs, batch_n, summary,
                               peak_temp_c, peak_power_w, hot_warn, hot_crit, hottest_card,
                               error_category, error_summary,
                               stage_qwen_s, stage_dit_s, stage_vae_s, stage_io_s,
                               temp_spread_c, card_temps_json, dram_free_mib, edac_ce_delta, edac_ue_delta
                        FROM job_runs
                        WHERE ts_ms >= ?
                        ORDER BY ts_ms ASC
                        """,
                        (cutoff_ms,),
                    )
                    for (
                        ts_ms,
                        kind,
                        tenant,
                        source,
                        status,
                        wait_s,
                        render_s,
                        est_err_s,
                        _idle_gap_s,
                        model,
                        mode,
                        width,
                        height,
                        frames,
                        steps,
                        refs,
                        batch_n,
                        summary,
                        temp_c,
                        power_w,
                        hw_warn,
                        hw_crit,
                        hcard,
                        err_cat,
                        err_sum,
                        st_qwen,
                        st_dit,
                        st_vae,
                        st_io,
                        t_spread,
                        ct_json,
                        dram_mib,
                        ce_d,
                        ue_d,
                    ) in cur:
                        total_jobs += 1
                        k_low = str(kind or "video").lower()
                        st_low = str(status or "").lower()
                        is_ok = st_low in ("success", "done")
                        is_cancel = "cancel" in st_low or "interrupt" in st_low
                        if is_ok:
                            success_jobs += 1
                        elif is_cancel:
                            cancelled_jobs += 1
                        else:
                            failed_jobs += 1
                            cat_key = str(err_cat or classify_error(status, err_sum or summary))
                            error_by_cat[cat_key] = error_by_cat.get(cat_key, 0) + 1
                            recent_fails.append({
                                "ts_ms": int(ts_ms or 0),
                                "kind": k_low,
                                "owner": str(tenant or OPERATOR),
                                "source": source,
                                "status": str(status or "failed"),
                                "error_category": cat_key,
                                "error_summary": err_sum or summary or status,
                                "summary": summary,
                                "render_s": round(float(render_s), ROUND_S_DIGITS) if isinstance(render_s, (int, float)) else None,
                            })

                        r_s = self._finite_float(render_s, nonneg=True) or 0.0
                        busy_s += r_s
                        if r_s > 0.0 and isinstance(ts_ms, (int, float)) and not isinstance(ts_ms, bool):
                            end_s = float(ts_ms) / MS_PER_SEC
                            intervals.append((end_s - r_s, end_s))
                        w_f = self._finite_float(wait_s, nonneg=True)
                        if w_f is not None:
                            waits.append(w_f)
                        ee_f = self._finite_float(est_err_s)
                        if is_ok and ee_f is not None:
                            abs_ee = abs(ee_f)
                            est_abs.append(abs_ee)
                            if k_low == "image":
                                est_abs_image.append(abs_ee)
                            elif k_low == "video":
                                est_abs_video.append(abs_ee)

                        tn = str(tenant or OPERATOR)
                        tb = by_tenant_raw.setdefault(tn, {"jobs": 0, "busy_s": 0.0, "waits": [], "fails": 0})
                        tb["jobs"] += 1
                        tb["busy_s"] += r_s
                        if w_f is not None:
                            tb["waits"].append(w_f)
                        if not is_ok and not is_cancel:
                            tb["fails"] += 1

                        if k_low == "external":
                            norm_m = normalize_model_name(model)
                            if norm_m and not norm_m.startswith("external:"):
                                m_key = norm_m
                            else:
                                src_clean = str(source).strip() if isinstance(source, str) and source.strip() else ""
                                m_key = f"external:{src_clean}" if src_clean else (norm_m or "external")
                        else:
                            m_key = _infer_legacy_model(k_low, model, source, mode, summary)
                        mb = by_model_raw.setdefault(
                            m_key,
                            {"jobs": 0, "ok_jobs": 0, "ok_busy_s": 0.0, "busy_s": 0.0, "max_temp_c": None, "st_sums": {}, "st_cnts": {}},
                        )
                        mb["jobs"] += 1
                        mb["busy_s"] += r_s
                        if is_ok and r_s > 0.0:
                            mb["ok_jobs"] += 1
                            mb["ok_busy_s"] += r_s

                        if k_low == "external":
                            sum_head = ""
                            if isinstance(summary, str) and summary.strip():
                                head = summary.split("(", 1)[0].strip()
                                if head and not head.lower().startswith("heartbeat expired"):
                                    sum_head = head[:36]
                            rec_lbl = f"{m_key} {sum_head}".strip() if sum_head else m_key
                        else:
                            r_parts = [m_key]
                            if isinstance(mode, str) and mode.strip():
                                r_parts.append(mode.strip())
                            if isinstance(width, int) and width > 0 and isinstance(height, int) and height > 0:
                                r_parts.append(f"{width}x{height}")
                            if isinstance(frames, int) and frames > 0:
                                r_parts.append(f"{frames}f")
                            if isinstance(steps, int) and steps > 0:
                                r_parts.append(f"{steps}st")
                            eff_refs = refs if isinstance(refs, int) and refs >= 0 else None
                            if eff_refs is None and isinstance(summary, str):
                                m_rf = SUMMARY_REFS_RE.search(summary)
                                if m_rf:
                                    eff_refs = int(m_rf.group(1))
                            if eff_refs is not None and eff_refs > 0:
                                r_parts.append(f"{eff_refs}ref")
                            eff_bn = batch_n if isinstance(batch_n, int) and batch_n > 1 else None
                            if eff_bn is None and isinstance(summary, str):
                                m_bn = SUMMARY_BATCH_RE.search(summary)
                                if m_bn and int(m_bn.group(1)) > 1:
                                    eff_bn = int(m_bn.group(1))
                            if eff_bn is not None:
                                r_parts.append(f"x{eff_bn}")
                            rec_lbl = " ".join(r_parts)
                        rb = by_recipe_raw.setdefault(
                            rec_lbl,
                            {"jobs": 0, "ok_jobs": 0, "ok_busy_s": 0.0, "busy_s": 0.0, "est_abs": [], "max_temp_c": None, "st_sums": {}, "st_cnts": {}},
                        )
                        rb["jobs"] += 1
                        rb["busy_s"] += r_s
                        if is_ok and r_s > 0.0:
                            rb["ok_jobs"] += 1
                            rb["ok_busy_s"] += r_s
                        if is_ok and ee_f is not None:
                            rb["est_abs"].append(abs(ee_f))

                        if is_ok:
                            ks = stage_by_kind_sums.setdefault(k_low, {})
                            kc = stage_by_kind_cnts.setdefault(k_low, {})
                            for sk, sv in zip(STAGE_KEYS, (st_qwen, st_dit, st_vae, st_io)):
                                sf = self._finite_float(sv, nonneg=True)
                                if sf is not None:
                                    ks[sk] = ks.get(sk, 0.0) + sf
                                    kc[sk] = kc.get(sk, 0) + 1
                                    mb["st_sums"][sk] = mb["st_sums"].get(sk, 0.0) + sf
                                    mb["st_cnts"][sk] = mb["st_cnts"].get(sk, 0) + 1
                                    rb["st_sums"][sk] = rb["st_sums"].get(sk, 0.0) + sf
                                    rb["st_cnts"][sk] = rb["st_cnts"].get(sk, 0) + 1

                        tc = self._finite_float(temp_c)
                        if tc is not None:
                            if max_temp_c is None or tc > max_temp_c:
                                max_temp_c = round(tc, 1)
                                hottest_card = str(hcard) if hcard else hottest_card
                            if mb["max_temp_c"] is None or tc > mb["max_temp_c"]:
                                mb["max_temp_c"] = round(tc, 1)
                            if rb["max_temp_c"] is None or tc > rb["max_temp_c"]:
                                rb["max_temp_c"] = round(tc, 1)
                        sp_f = self._finite_float(t_spread, nonneg=True)
                        if sp_f is not None:
                            spreads.append(sp_f)
                        if isinstance(ct_json, str) and ct_json:
                            try:
                                ct_map = json.loads(ct_json)
                                if isinstance(ct_map, dict):
                                    for cdev, ct_v in ct_map.items():
                                        ctf = self._finite_float(ct_v)
                                        if ctf is not None:
                                            prev_c = per_card_max_temp.get(str(cdev))
                                            if prev_c is None or ctf > prev_c:
                                                per_card_max_temp[str(cdev)] = round(ctf, 1)
                            except json.JSONDecodeError:
                                pass
                        dr_f = self._finite_float(dram_mib, nonneg=True)
                        if dr_f is not None and (min_dram_free_mib is None or dr_f < min_dram_free_mib):
                            min_dram_free_mib = round(dr_f, 1)
                        if isinstance(ce_d, int) and ce_d > 0:
                            edac_ce_delta_total += ce_d
                        if isinstance(ue_d, int) and ue_d > 0:
                            edac_ue_delta_total += ue_d
                        pw = self._finite_float(power_w, nonneg=True)
                        if pw is not None:
                            powers.append(pw)
                        if hw_warn:
                            jobs_over_86 += 1
                        if hw_crit:
                            jobs_over_90 += 1

                        day_key = datetime.fromtimestamp(int(ts_ms) / MS_PER_SEC, tz=timezone.utc).strftime("%Y-%m-%d")
                        db = daily_raw.setdefault(day_key, {"jobs": 0, "busy_s": 0.0, "waits": [], "max_temp_c": None})
                        db["jobs"] += 1
                        db["busy_s"] += r_s
                        if w_f is not None:
                            db["waits"].append(w_f)
                        if tc is not None and (db["max_temp_c"] is None or tc > db["max_temp_c"]):
                            db["max_temp_c"] = round(tc, 1)

                    for _sw_ts, sw_val in conn.execute(
                        "SELECT ts_ms, switch_s FROM switch_events WHERE ts_ms >= ?",
                        (cutoff_ms,),
                    ):
                        sw_count += 1
                        sw_f = self._finite_float(sw_val, nonneg=True)
                        if sw_f is not None:
                            switch_s += sw_f
                    cnt_row = conn.execute("SELECT COUNT(*) FROM job_runs").fetchone()
                    total_archive_rows = int(cnt_row[0]) if cnt_row else 0
                except sqlite3.Error:
                    self._close_conn_locked()

        archive_bytes = 0
        for suf in ARCHIVE_WAL_SUFFIXES:
            fp = Path(f"{self._path}{suf}")
            try:
                if fp.is_file():
                    archive_bytes += int(fp.stat().st_size)
            except OSError:
                pass

        # Cross-process merged busy intervals prevent double-counting idle gaps & >100% util across video + image daemons
        idle_s = 0.0
        merged_busy_s = 0.0
        if intervals:
            intervals.sort(key=lambda iv: iv[0])
            merged: list[tuple[float, float]] = [intervals[0]]
            for st_s, en_s in intervals[1:]:
                p_st, p_en = merged[-1]
                if st_s <= p_en:
                    merged[-1] = (p_st, max(p_en, en_s))
                else:
                    merged.append((st_s, en_s))
            merged_busy_s = sum(max(0.0, en_s - st_s) for st_s, en_s in merged)
            for (_, prev_end), (cur_start, _) in zip(merged, merged[1:]):
                gap = cur_start - prev_end
                if gap > 0.0:
                    idle_s += min(gap, SESSION_IDLE_CAP_S)

        util_busy = merged_busy_s if merged_busy_s > 0.0 else busy_s
        denom_util = util_busy + switch_s + idle_s
        denom_sw = util_busy + switch_s
        waits_sorted = sorted(waits)
        est_sorted = sorted(est_abs)

        by_tenant: dict[str, dict[str, Any]] = {}
        for tn, tb in sorted(by_tenant_raw.items(), key=lambda kv: (-kv[1]["busy_s"], kv[0])):
            tw = sorted(tb["waits"])
            by_tenant[tn] = {
                "jobs": int(tb["jobs"]),
                "card_hours": round(tb["busy_s"] / 3600.0, 2),
                "share_pct": round((tb["busy_s"] / busy_s) * 100.0, 1) if busy_s > 0 else 0.0,
                "wait_p95_s": _percentile(tw, 95.0),
                "fails": int(tb["fails"]),
            }

        by_model: dict[str, dict[str, Any]] = {}
        for mk, mb in sorted(by_model_raw.items(), key=lambda kv: (-kv[1]["busy_s"], kv[0])):
            m_avg = (mb["ok_busy_s"] / mb["ok_jobs"]) if mb["ok_jobs"] > 0 else (mb["busy_s"] / mb["jobs"] if mb["jobs"] > 0 else 0.0)
            m_entry: dict[str, Any] = {
                "jobs": int(mb["jobs"]),
                "card_hours": round(mb["busy_s"] / 3600.0, 2),
                "avg_render_s": round(m_avg, ROUND_S_DIGITS),
                "max_temp_c": mb["max_temp_c"],
            }
            m_st = _summarize_stage_buckets(mb["st_sums"], mb["st_cnts"])
            if m_st is not None:
                m_entry["stages"] = m_st
            by_model[mk] = m_entry

        stage_breakdown: dict[str, dict[str, Any]] = {}
        for kk in sorted(stage_by_kind_sums.keys()):
            sb = _summarize_stage_buckets(stage_by_kind_sums[kk], stage_by_kind_cnts[kk])
            if sb is not None:
                stage_breakdown[kk] = sb

        recent_fails.sort(key=lambda r: int(r.get("ts_ms") or 0), reverse=True)
        by_error_cat = dict(sorted(error_by_cat.items(), key=lambda kv: (-kv[1], kv[0])))

        daily = []
        for dk in sorted(daily_raw.keys(), reverse=True):
            db = daily_raw[dk]
            dw = db["waits"]
            daily.append({
                "date": dk,
                "jobs": int(db["jobs"]),
                "card_hours": round(db["busy_s"] / 3600.0, 2),
                "avg_wait_s": round(sum(dw) / len(dw), ROUND_S_DIGITS) if dw else None,
                "max_temp_c": db["max_temp_c"],
            })

        by_recipe_list: list[dict[str, Any]] = []
        for rk, rb in sorted(by_recipe_raw.items(), key=lambda kv: (-kv[1]["busy_s"], kv[0]))[:INSIGHTS_MAX_RECIPES]:
            r_avg = (rb["ok_busy_s"] / rb["ok_jobs"]) if rb["ok_jobs"] > 0 else (rb["busy_s"] / rb["jobs"] if rb["jobs"] > 0 else 0.0)
            r_item: dict[str, Any] = {
                "recipe": rk,
                "jobs": int(rb["jobs"]),
                "card_hours": round(rb["busy_s"] / 3600.0, 2),
                "avg_render_s": round(r_avg, ROUND_S_DIGITS),
                "est_err_s": _percentile(sorted(rb["est_abs"]), 50.0),
                "max_temp_c": rb["max_temp_c"],
            }
            r_st = _summarize_stage_buckets(rb["st_sums"], rb["st_cnts"])
            if r_st is not None:
                r_item["stages"] = r_st
            by_recipe_list.append(r_item)

        return {
            "ok": True,
            "window_days": win_days,
            "total_jobs": total_jobs,
            "success_jobs": success_jobs,
            "failed_jobs": failed_jobs,
            "cancelled_jobs": cancelled_jobs,
            "success_rate_pct": round((success_jobs / total_jobs) * 100.0, 1) if total_jobs > 0 else None,
            "busy_s": round(busy_s, ROUND_S_DIGITS),
            "idle_s": round(idle_s, ROUND_S_DIGITS),
            "switch_s": round(switch_s, ROUND_S_DIGITS),
            "card_hours": round(busy_s / 3600.0, 2),
            "utilization_pct": round((util_busy / denom_util) * 100.0, 1) if denom_util > 0 else None,
            "switch_overhead_pct": round((switch_s / denom_sw) * 100.0, 1) if denom_sw > 0 else 0.0,
            "wait_p50_s": _percentile(waits_sorted, 50.0),
            "wait_p95_s": _percentile(waits_sorted, 95.0),
            "wait_max_s": round(waits_sorted[-1], ROUND_S_DIGITS) if waits_sorted else None,
            "est_median_abs_err_s": _percentile(est_sorted, 50.0),
            "est_median_abs_err_video_s": _percentile(sorted(est_abs_video), 50.0),
            "est_median_abs_err_image_s": _percentile(sorted(est_abs_image), 50.0),
            "by_tenant": by_tenant,
            "by_model": by_model,
            "by_recipe": by_recipe_list,
            "stage_breakdown": stage_breakdown,
            "errors": {
                "by_category": by_error_cat,
                "recent": recent_fails[:INSIGHTS_MAX_RECENT_FAILS],
            },
            "thermal": {
                "max_temp_c": max_temp_c,
                "avg_peak_power_w": round(sum(powers) / len(powers), 1) if powers else None,
                "jobs_over_86c": jobs_over_86,
                "jobs_over_90c": jobs_over_90,
                "hottest_card": hottest_card,
                "max_spread_c": round(max(spreads), 1) if spreads else None,
                "avg_spread_c": round(sum(spreads) / len(spreads), 1) if spreads else None,
                "per_card_max_temp_c": dict(sorted(per_card_max_temp.items())),
                "min_dram_free_mib": min_dram_free_mib,
                "edac_ce_delta_total": edac_ce_delta_total,
                "edac_ue_delta_total": edac_ue_delta_total,
            },
            "stack_switches": {
                "count": sw_count,
                "total_switch_s": round(switch_s, ROUND_S_DIGITS),
            },
            "daily": daily,
            "archive_rows_total": total_archive_rows,
            "archive_bytes": archive_bytes,
            "write_errors": write_errors,
        }

    def recent_tasks(
        self,
        limit: int = RECENT_TASKS_LIMIT,
        *,
        since_ms: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return recent completed video, image & external card jobs from durable archive.sqlite."""
        cap = max(1, min(RECENT_TASKS_LIMIT, int(limit)))
        rows_out: list[dict[str, Any]] = []
        with self._lock:
            conn = self._ensure_conn_locked(init=not self._schema_ready)
            if conn is None:
                return []
            try:
                cols_sql = (
                    "SELECT ts_ms, created_ms, work_id, kind, tenant, source, batch_id, status, wait_s, render_s, summary, model, "
                    "error_category, error_summary, stage_qwen_s, stage_dit_s, stage_vae_s, stage_io_s, "
                    "peak_temp_c, temp_spread_c, dram_free_mib, edac_ce_delta, edac_ue_delta FROM job_runs"
                )
                if since_ms is not None:
                    cur = conn.execute(f"{cols_sql} WHERE ts_ms >= ? ORDER BY ts_ms DESC LIMIT ?", (int(since_ms), cap))
                else:
                    cur = conn.execute(f"{cols_sql} ORDER BY ts_ms DESC LIMIT ?", (cap,))
                for (
                    ts_ms, created_ms, work_id, kind, tenant, source, batch_id, status, wait_s, render_s, summary, model,
                    err_cat, err_sum, st_qwen, st_dit, st_vae, st_io, peak_t, t_spread, dram_mib, ce_d, ue_d,
                ) in cur:
                    stages_d = sanitize_stages({"qwen_s": st_qwen, "dit_s": st_dit, "vae_s": st_vae, "io_s": st_io})
                    row_d: dict[str, Any] = {
                        "ts_ms": int(ts_ms or 0),
                        "created_ms": int(created_ms) if created_ms is not None else None,
                        "work_id": work_id,
                        "kind": str(kind or "video"),
                        "owner": str(tenant or OPERATOR),
                        "source": source,
                        "model": normalize_model_name(model),
                        "summary": summary,
                        "prompt_preview": None,
                        "batch_id": batch_id,
                        "wait_s": round(float(wait_s), ROUND_S_DIGITS) if wait_s is not None else None,
                        "render_s": round(float(render_s), ROUND_S_DIGITS) if render_s is not None else None,
                        "status": str(status or "done"),
                    }
                    if err_cat:
                        row_d["error_category"] = err_cat
                    if err_sum:
                        row_d["error_summary"] = err_sum
                    if stages_d:
                        row_d["stages"] = stages_d
                    if peak_t is not None:
                        row_d["peak_temp_c"] = round(float(peak_t), 1)
                    if t_spread is not None:
                        row_d["temp_spread_c"] = round(float(t_spread), 1)
                    if dram_mib is not None:
                        row_d["dram_free_mib"] = round(float(dram_mib), 1)
                    if ce_d is not None:
                        row_d["edac_ce_delta"] = int(ce_d)
                    if ue_d is not None:
                        row_d["edac_ue_delta"] = int(ue_d)
                    rows_out.append(row_d)
            except sqlite3.Error:
                self._close_conn_locked()
        return rows_out


class TelemetryLog:
    """Thread-safe 2-day-retention O_NOFOLLOW 0o600 JSONL audit & debug telemetry log."""

    def __init__(
        self,
        path: Path | None = None,
        *,
        retention_s: float = DEFAULT_TELEMETRY_RETENTION_S,
        max_bytes: int = EVENT_LOG_MAX_BYTES,
        wall_ms_fn: Callable[[], int] | None = None,
        archive_path: Path | None = None,
    ) -> None:
        self._path = Path(path) if path is not None else None
        eff_arch = Path(archive_path) if archive_path is not None else (self._path.parent / ARCHIVE_DB_FILENAME if self._path is not None else None)
        self._archive: OptimizationArchive | None = (
            OptimizationArchive(eff_arch, wall_ms_fn=wall_ms_fn) if eff_arch is not None else None
        )
        self._retention_s = max(60.0, float(retention_s))
        self._max_bytes = max(4096, int(max_bytes))
        self._closed = False
        self._wall_ms = wall_ms_fn if wall_ms_fn is not None else (lambda: int(time.time() * MS_PER_SEC))
        self._lock = threading.Lock()
        self._events: deque[dict[str, Any]] = deque(maxlen=MAX_INMEM_EVENTS)
        self._press_events: deque[dict[str, Any]] = deque(maxlen=RECENT_EVENTS_LIMIT)
        self._task_events: deque[dict[str, Any]] = deque(maxlen=RECENT_TASKS_LIMIT)
        self._dispatched_counts: dict[str, int] = {}
        self._wait_samples: deque[float] = deque(maxlen=MAX_WAIT_SAMPLES)
        self._est_abs_errs: deque[float] = deque(maxlen=MAX_WAIT_SAMPLES)
        self._last_prune_ms = 0
        if self._path is not None:
            self._load_and_prune_locked(self._wall_ms())

    @staticmethod
    def _is_safe_target(p: Path) -> bool:
        try:
            st = p.lstat()
        except FileNotFoundError:
            return True
        except OSError:
            return False
        return stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid()

    def _load_and_prune_locked(self, now_ms: int) -> None:
        if self._path is None or not self._is_safe_target(self._path):
            return
        cutoff_ms = now_ms - int(self._retention_s * MS_PER_SEC)
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = -1
        kept: list[dict[str, Any]] = []
        dropped = 0
        try:
            fd = os.open(str(self._path), flags)
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid():
                return
            with os.fdopen(fd, "r", encoding="utf-8", errors="replace") as fh:
                fd = -1
                for raw in fh:
                    raw_s = raw.strip()
                    if not raw_s:
                        continue
                    try:
                        obj = json.loads(raw_s)
                    except json.JSONDecodeError:
                        dropped += 1
                        continue
                    if not isinstance(obj, dict):
                        dropped += 1
                        continue
                    ts_v = obj.get("ts_ms")
                    if not isinstance(ts_v, (int, float)) or isinstance(ts_v, bool) or int(ts_v) < cutoff_ms:
                        dropped += 1
                        continue
                    kept.append(obj)
        except OSError:
            return
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self._events.clear()
        self._press_events.clear()
        self._task_events.clear()
        for ev in kept:
            et = ev.get("type")
            if et in PRESS_EVENT_TYPES:
                self._press_events.append(ev)
            if et in TASK_EVENT_TYPES:
                self._task_events.append(ev)
        for ev in kept[-MAX_INMEM_EVENTS:]:
            self._events.append(ev)
            self._ingest_metrics_locked(ev)
        if dropped > 0:
            self._rewrite_atomic_locked(kept)
        self._last_prune_ms = now_ms

    def _ingest_metrics_locked(self, ev: dict[str, Any]) -> None:
        etype = str(ev.get("type") or "")
        metrics = ev.get("metrics") if isinstance(ev.get("metrics"), dict) else {}
        target = ev.get("target") if isinstance(ev.get("target"), dict) else {}
        if etype == "dispatch":
            kind = str(target.get("kind") or "video")
            tenant = str(target.get("tenant") or OPERATOR)
            key = f"{kind}:{tenant}"
            self._dispatched_counts[key] = self._dispatched_counts.get(key, 0) + 1
            qw = metrics.get("queue_wait_s")
            if isinstance(qw, (int, float)) and not isinstance(qw, bool) and qw >= 0.0:
                self._wait_samples.append(float(qw))
        elif etype == "finish":
            ee = metrics.get("est_err_s")
            if isinstance(ee, (int, float)) and not isinstance(ee, bool):
                self._est_abs_errs.append(abs(float(ee)))

    def _rewrite_atomic_locked(self, entries: list[dict[str, Any]]) -> None:
        if self._path is None or not self._is_safe_target(self._path):
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            os.chmod(self._path.parent, LOG_DIR_MODE)
        except OSError:
            return
        encoded = [(json.dumps(e, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8") for e in entries]
        total_b = sum(len(b) for b in encoded)
        start_idx = 0
        if total_b > self._max_bytes:
            target_b = max(1, int(self._max_bytes * EVENT_LOG_TRIM_TARGET_RATIO))
            while total_b > target_b and start_idx < len(encoded):
                total_b -= len(encoded[start_idx])
                start_idx += 1
        try:
            _core_io.write_bytes_atomic(
                self._path,
                b"".join(encoded[start_idx:]),
                mode=LOG_FILE_MODE,
                fsync=True,
            )
        except OSError:
            pass

    def record(
        self,
        event_type: str,
        *,
        actor: str,
        target: dict[str, Any] | None = None,
        detail: str = "",
        metrics: dict[str, Any] | None = None,
        ts_ms: int | None = None,
    ) -> dict[str, Any]:
        now_ms = int(self._wall_ms() if ts_ms is None else ts_ms)
        ev: dict[str, Any] = {
            "ts_ms": now_ms,
            "type": str(event_type)[:48],
            "actor": str(actor)[:64],
            "target": dict(target) if isinstance(target, dict) else {},
            "detail": str(detail)[:MAX_DETAIL_CHARS],
        }
        if isinstance(metrics, dict) and metrics:
            ev["metrics"] = dict(metrics)
        line_b = (json.dumps(ev, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")
        with self._lock:
            if self._closed:
                return ev
            self._events.append(ev)
            if ev["type"] in PRESS_EVENT_TYPES:
                self._press_events.append(ev)
            if ev["type"] in TASK_EVENT_TYPES:
                self._task_events.append(ev)
            self._ingest_metrics_locked(ev)
            if self._path is not None and self._is_safe_target(self._path):
                try:
                    parent_new = not self._path.parent.exists()
                    self._path.parent.mkdir(parents=True, exist_ok=True)
                    if parent_new:
                        try:
                            os.chmod(self._path.parent, LOG_DIR_MODE)
                        except OSError:
                            pass
                    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
                    fd = os.open(str(self._path), flags, LOG_FILE_MODE)
                    try:
                        st = os.fstat(fd)
                        if stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid():
                            mv = memoryview(line_b)
                            written = 0
                            while written < len(mv):
                                n = os.write(fd, mv[written:])
                                if n <= 0:
                                    break
                                written += n
                            cur_size = st.st_size + written
                        else:
                            cur_size = 0
                    finally:
                        os.close(fd)
                    if cur_size > self._max_bytes or (now_ms - self._last_prune_ms) >= int(TELEMETRY_PRUNE_INTERVAL_S * MS_PER_SEC):
                        self._prune_locked(now_ms)
                except OSError:
                    pass
        if self._archive is not None:
            self._archive.record_event(ev)
        return ev

    def close(self) -> None:
        with self._lock:
            self._closed = True
        if self._archive is not None:
            self._archive.close()

    def __enter__(self) -> "TelemetryLog":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    @property
    def archive(self) -> OptimizationArchive | None:
        return self._archive

    def _prune_locked(self, now_ms: int) -> int:
        cutoff_ms = now_ms - int(self._retention_s * MS_PER_SEC)
        removed = 0
        kept_mem = deque(maxlen=MAX_INMEM_EVENTS)
        for ev in self._events:
            if int(ev.get("ts_ms", 0)) >= cutoff_ms:
                kept_mem.append(ev)
            else:
                removed += 1
        self._events = kept_mem
        self._press_events = deque((e for e in self._press_events if int(e.get("ts_ms", 0)) >= cutoff_ms), maxlen=RECENT_EVENTS_LIMIT)
        self._task_events = deque((e for e in self._task_events if int(e.get("ts_ms", 0)) >= cutoff_ms), maxlen=RECENT_TASKS_LIMIT)
        self._last_prune_ms = now_ms
        if self._path is None or not self._is_safe_target(self._path):
            return removed
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = -1
        file_kept: list[dict[str, Any]] = []
        file_removed = 0
        try:
            fd = os.open(str(self._path), flags)
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid():
                return removed
            with os.fdopen(fd, "r", encoding="utf-8", errors="replace") as fh:
                fd = -1
                for raw in fh:
                    raw_s = raw.strip()
                    if not raw_s:
                        continue
                    try:
                        obj = json.loads(raw_s)
                    except json.JSONDecodeError:
                        file_removed += 1
                        continue
                    if not isinstance(obj, dict):
                        file_removed += 1
                        continue
                    ts_v = obj.get("ts_ms")
                    if not isinstance(ts_v, (int, float)) or isinstance(ts_v, bool) or int(ts_v) < cutoff_ms:
                        file_removed += 1
                        continue
                    file_kept.append(obj)
        except OSError:
            return removed
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self._rewrite_atomic_locked(file_kept)
        return max(removed, file_removed)

    def prune(self, now_ms: int | None = None) -> int:
        with self._lock:
            return self._prune_locked(int(self._wall_ms() if now_ms is None else now_ms))

    def recent(
        self,
        limit: int = RECENT_EVENTS_LIMIT,
        *,
        since_ms: int | None = None,
        event_types: frozenset[str] | set[str] | None = None,
        now_ms: int | None = None,
    ) -> list[dict[str, Any]]:
        cur_ms = int(self._wall_ms() if now_ms is None else now_ms)
        cutoff_ms = cur_ms - int(self._retention_s * MS_PER_SEC)
        eff_since = cutoff_ms if since_ms is None else max(cutoff_ms, int(since_ms))
        cap = max(1, min(MAX_INMEM_EVENTS, int(limit)))
        with self._lock:
            if event_types == PRESS_EVENT_TYPES:
                src = self._press_events
            elif event_types == TASK_EVENT_TYPES:
                src = self._task_events
            else:
                src = self._events
            out: list[dict[str, Any]] = []
            for ev in reversed(src):
                if int(ev.get("ts_ms", 0)) < eff_since:
                    continue
                if event_types is not None and ev.get("type") not in event_types:
                    continue
                out.append(dict(ev))
                if len(out) >= cap:
                    break
            return out

    def recent_tasks(
        self,
        limit: int = RECENT_TASKS_LIMIT,
        *,
        since_ms: int | None = None,
        now_ms: int | None = None,
    ) -> list[dict[str, Any]]:
        evs = self.recent(limit=max(1, int(limit)), since_ms=since_ms, event_types=TASK_EVENT_TYPES, now_ms=now_ms)
        out: list[dict[str, Any]] = []
        for ev in evs:
            t = ev.get("target") if isinstance(ev.get("target"), dict) else {}
            m = ev.get("metrics") if isinstance(ev.get("metrics"), dict) else {}
            st_val = str(m.get("status") or t.get("status") or ("expired" if ev.get("type") == "external_task_expired" else "done"))
            if bool(t.get("delegated")) and st_val.lower() in ("success", "done"):
                continue
            rec_t = t.get("recipe") if isinstance(t.get("recipe"), dict) else {}
            row_model = normalize_model_name(rec_t.get("model") or t.get("model"))
            row_tl: dict[str, Any] = {
                "ts_ms": int(ev.get("ts_ms") or 0),
                "created_ms": t.get("created_ms"),
                "work_id": t.get("work_id") or t.get("task_id"),
                "kind": str(t.get("kind") or ("external" if str(ev.get("type", "")).startswith("external_") else "video")),
                "owner": str(t.get("tenant") or ev.get("actor") or OPERATOR),
                "source": t.get("source"),
                "model": row_model,
                "summary": t.get("summary") or ev.get("detail") or None,
                "prompt_preview": t.get("prompt_preview"),
                "batch_id": t.get("batch_id"),
                "wait_s": m.get("queue_wait_s"),
                "render_s": m.get("render_s"),
                "status": st_val,
            }
            if m.get("error_category") or t.get("error_category"):
                row_tl["error_category"] = m.get("error_category") or t.get("error_category")
            if m.get("error_summary") or t.get("error_summary"):
                row_tl["error_summary"] = m.get("error_summary") or t.get("error_summary")
            st_d = sanitize_stages(m.get("stages"))
            if st_d:
                row_tl["stages"] = st_d
            for fk in ("peak_temp_c", "temp_spread_c", "dram_free_mib", "edac_ce_delta", "edac_ue_delta"):
                if m.get(fk) is not None:
                    row_tl[fk] = m.get(fk)
            out.append(row_tl)
        return out

    def summary(self, now_ms: int | None = None) -> dict[str, Any]:
        cur_ms = int(self._wall_ms() if now_ms is None else now_ms)
        day_cutoff = cur_ms - int(SECONDS_PER_DAY * MS_PER_SEC)
        ret_cutoff = cur_ms - int(self._retention_s * MS_PER_SEC)
        with self._lock:
            presses_24h = sum(
                1
                for ev in self._press_events
                if ev.get("type") == "priority_push" and int(ev.get("ts_ms", 0)) >= day_cutoff
            )
            valid_entries = sum(1 for ev in self._events if int(ev.get("ts_ms", 0)) >= ret_cutoff)
            avg_wait = round(sum(self._wait_samples) / len(self._wait_samples), ROUND_S_DIGITS) if self._wait_samples else None
            max_wait = round(max(self._wait_samples), ROUND_S_DIGITS) if self._wait_samples else None
            med_err = round(float(statistics.median(self._est_abs_errs)), ROUND_S_DIGITS) if self._est_abs_errs else None
            log_bytes = 0
            if self._path is not None and self._is_safe_target(self._path):
                try:
                    log_bytes = int(self._path.stat().st_size)
                except OSError:
                    log_bytes = 0
            return {
                "dispatched_by_kind_tenant": dict(self._dispatched_counts),
                "priority_presses_24h": int(presses_24h),
                "avg_queue_wait_s": avg_wait,
                "max_queue_wait_s": max_wait,
                "wait_sample_count": len(self._wait_samples),
                "est_median_abs_err_s": med_err,
                "log_entries": int(valid_entries),
                "log_bytes": log_bytes,
                "retention_days": round(self._retention_s / SECONDS_PER_DAY, ROUND_S_DIGITS),
            }


def record_stack_switch_to_archive(
    from_stack: str | None,
    to_stack: str | None,
    switch_s: float,
    *,
    actor: str = OPERATOR,
    archive_path: Path | None = None,
    wall_ms_fn: Callable[[], int] | None = None,
) -> bool:
    """Record one CLI or out-of-band stack switch directly into the durable SQLite archive."""
    if not isinstance(switch_s, (int, float)) or isinstance(switch_s, bool) or not math.isfinite(float(switch_s)) or float(switch_s) < 0.0:
        return False
    db_p = Path(archive_path) if archive_path is not None else (DEFAULT_SCHEDULER_STATE_DIR / ARCHIVE_DB_FILENAME)
    wfn = wall_ms_fn if wall_ms_fn is not None else (lambda: int(time.time() * MS_PER_SEC))
    with OptimizationArchive(db_p, wall_ms_fn=wfn) as arch:
        arch.record_event(
            {
                "type": "stack_switch",
                "ts_ms": int(wfn()),
                "actor": str(actor or OPERATOR),
                "target": {"from_stack": from_stack, "to_stack": to_stack},
                "metrics": {"switch_s": round(float(switch_s), ROUND_S_DIGITS)},
            }
        )
        return arch.write_errors == 0
