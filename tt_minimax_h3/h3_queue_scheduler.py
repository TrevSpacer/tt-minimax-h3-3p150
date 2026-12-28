# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: Apache-2.0
"""Scalable N-tenant fair round-robin & batch-priority card task scheduler (stdlib only)."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import hmac
import sqlite3
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import socket
import stat
import statistics
import struct
import tempfile
import threading
import time
from typing import Any, Callable, Sequence
import uuid
import weakref

OPERATOR = "operator"
DEFAULT_FRIEND = "friend"
ANY_TENANT = "*"
DEFAULT_FRIEND_UID = 1001
DEFAULT_ARM_GRACE_S = 60.0
DEFAULT_HANDOFF_GRACE_S = 20.0
DEFAULT_IMAGE_ARM_GRACE_S = 0.0
DEFAULT_IMAGE_HANDOFF_GRACE_S = 5.0
MAX_EXTERNAL_HOLD_S = 30.0
IMAGE_YIELD_WAIT_S = 90.0
DEFAULT_QUEUE_WAIT_TIMEOUT_S = 21600.0
DEFAULT_MAX_ACTIVE_JOBS = 64
DEFAULT_PRIORITY_CAP = 3
MAX_PRIORITY_CAP = 1000
DEFAULT_RUSH_RATIO = 3
MIN_RUSH_RATIO = 1
MAX_RUSH_RATIO = 20
CARD_TEMP_WARN_C = 86.0
CARD_TEMP_CRIT_C = 90.0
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
SAME_SETTINGS_RUNS = 5
SECONDS_PER_DAY = 86400.0
DEFAULT_TELEMETRY_RETENTION_DAYS = 2.0
DEFAULT_TELEMETRY_RETENTION_S = DEFAULT_TELEMETRY_RETENTION_DAYS * SECONDS_PER_DAY
TELEMETRY_PRUNE_INTERVAL_S = 3600.0
EVENT_LOG_MAX_BYTES = 16 * 1024 * 1024
EVENT_LOG_TRIM_TARGET_RATIO = 0.75
RECENT_EVENTS_LIMIT = 500
MAX_INMEM_EVENTS = 2500
WAITING_DISPLAY_LIMIT = 500
MAX_WAIT_SAMPLES = 256
MAX_PROGRESS_CHARS = 160
MAX_TASK_NAME_CHARS = 120
MAX_DETAIL_CHARS = 240
MAX_SUMMARY_CHARS = 120
MAX_RECIPE_TAG_CHARS = 48
MAX_PROMPT_PREVIEW_CHARS = 120
RECENT_TASKS_LIMIT = 500
DEFAULT_SCHEDULER_STATE_DIR = Path.home() / ".local" / "state" / "h3-scheduler"
DEFAULT_TASK_HEARTBEAT_TTL_S = 120.0
MIN_TASK_HEARTBEAT_TTL_S = 10.0
MAX_TASK_HEARTBEAT_TTL_S = 3600.0
LOG_FILE_MODE = 0o600
LOG_DIR_MODE = 0o700
MS_PER_SEC = 1000.0
ROUND_S_DIGITS = 1
TCP_STATE_ESTABLISHED = "01"
TCP_VALID_PEER_STATES = frozenset({"01", "04", "05"})
TCP_STATE_FIELD_IDX = 3
TCP_MIN_FIELDS = 10
OWNER_TOKEN_HEADER = "X-H3-Owner-Token"
DEFAULT_OWNER_TOKEN_FILE = Path.home() / ".config" / "h3-video-api" / "owner.token"
MIN_OWNER_TOKEN_CHARS = 16
MAX_OWNER_TOKEN_BYTES = 256
OWNER_FORBIDDEN_MODE_MASK = 0o077
_UNSET: Any = object()

H3_TENANT_KEY = "h3_tenant"
H3_BATCH_KEY = "h3_batch"
H3_ATOMIC_GROUP_KEY = "h3_atomic_group"
H3_RESUMABLE_KEY = "h3_resumable"
H3_SOURCE_KEY = "h3_source"
H3_SUMMARY_KEY = "h3_summary"
H3_PROMPT_PREVIEW_KEY = "h3_prompt_preview"
H3_TENANT_HEADER = "X-H3-Tenant"
H3_SOURCE_HEADER = "X-H3-Source"
TASK_EVENT_TYPES = frozenset({"finish", "external_task_done", "external_task_expired"})

SAFE_TAG_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")
CANVAS_DIM_RE = re.compile(r"\((\d+)x(\d+)\)")
DURATION_FRAMES_RE = re.compile(r"\((\d+)\s+frames")

IGNORED_INPUTS = frozenset(
    {
        "seed",
        "noise_seed",
        "text",
        "prompt",
        "positive_prompt",
        "negative_prompt",
        "filename_prefix",
        "image",
        "video",
        "audio",
        "file",
        "auto_switch_ckpt",
        "codec",
        "format",
        "batch_id",
    }
)
TERMINAL_MSG_TYPES = frozenset({"execution_success", "execution_error", "execution_interrupted"})
VALID_PRIORITY_MODES = frozenset({"cap", "full", "rush"})
VALID_HOLD_MODES = frozenset({"all", "non_priority"})
VALID_TASK_STATES = frozenset({"running", "paused", "done", "failed"})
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


class SchedulerError(ValueError):
    """Refused scheduler state action (maps to HTTP 409)."""


STALE_WORK_PRUNE_THRESHOLD = 64


class BadSchedulerInputError(ValueError):
    """Invalid client input for scheduler endpoints (maps to HTTP 400)."""


def _require_finite_float(raw: Any, label: str) -> float:
    if isinstance(raw, bool):
        raise BadSchedulerInputError(f"Invalid {label}: {raw!r}")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise BadSchedulerInputError(f"Invalid {label}: {raw!r}") from exc
    if not math.isfinite(val):
        raise BadSchedulerInputError(f"Invalid {label}: must be finite")
    return val


def parse_int_range(raw: Any, lo: int, hi: int, label: str) -> int:
    """Strictly parse a non-bool integer within [lo, hi], raising BadSchedulerInputError (HTTP 400)."""
    if isinstance(raw, bool) or raw is None:
        raise BadSchedulerInputError(f"{label} must be an integer between {lo} and {hi}")
    if isinstance(raw, float):
        if not math.isfinite(raw) or not raw.is_integer():
            raise BadSchedulerInputError(f"{label} must be an integer between {lo} and {hi}")
        val = int(raw)
    elif isinstance(raw, int):
        val = raw
    elif isinstance(raw, str):
        s = raw.strip()
        if not s:
            raise BadSchedulerInputError(f"{label} must be an integer between {lo} and {hi}")
        try:
            val = int(s)
        except ValueError as exc:
            raise BadSchedulerInputError(f"Invalid {label}: {raw!r}") from exc
    else:
        raise BadSchedulerInputError(f"Invalid {label}: {raw!r}")
    if not (lo <= val <= hi):
        raise BadSchedulerInputError(f"{label} must be between {lo} and {hi}")
    return val


def read_owner_token(token_file: Path) -> str | None:
    """Read local owner token from a strict 0o600 regular file owned by current UID (O_NOFOLLOW)."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(token_file), flags)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if (
            not stat.S_ISREG(st.st_mode)
            or st.st_uid != os.getuid()
            or (st.st_mode & OWNER_FORBIDDEN_MODE_MASK) != 0
            or st.st_size > MAX_OWNER_TOKEN_BYTES
        ):
            return None
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            fd = -1
            tok = fh.read(MAX_OWNER_TOKEN_BYTES + 1).strip()
        return tok if len(tok) >= MIN_OWNER_TOKEN_CHARS else None
    except Exception:
        return None
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def verify_owner_token(token_file: Path, presented: str | None) -> bool:
    """Constant-time verification of X-H3-Owner-Token against a strict 0o600 regular file."""
    if not isinstance(presented, str):
        return False
    cand = presented.strip()
    if not (MIN_OWNER_TOKEN_CHARS <= len(cand) <= MAX_OWNER_TOKEN_BYTES):
        return False
    expected = read_owner_token(token_file)
    if expected is None:
        return False
    return hmac.compare_digest(cand.encode("utf-8"), expected.encode("utf-8"))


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


def resolve_caller_attribution(
    *,
    uid: int | None,
    my_uid: int,
    tenant_uids: dict[int, str],
    owner_token_valid: bool = False,
    hdr_tenant: str | None = None,
    hdr_source: str | None = None,
    default_local_source: str = "video-api",
    default_remote_source: str = "lan-client",
) -> tuple[str, str]:
    """Resolve (tenant, source) safely; untrusted callers cannot spoof another tenant or inherit OPERATOR."""
    base_tenant = resolve_tenant(uid, my_uid=my_uid, tenant_uids=tenant_uids)
    trusted = (uid is not None and uid == my_uid) or bool(owner_token_valid)
    if base_tenant is not None:
        tenant = base_tenant
    elif trusted:
        tenant = OPERATOR
    elif uid is None:
        tenant = "remote"
    else:
        tenant = f"uid-{int(uid)}"
    if trusted and isinstance(hdr_tenant, str) and hdr_tenant.strip():
        cand = hdr_tenant.strip()
        if SAFE_TAG_RE.match(cand):
            tenant = cand
    source: str | None = None
    if isinstance(hdr_source, str) and hdr_source.strip():
        cand_s = hdr_source.strip()
        if SAFE_TAG_RE.match(cand_s):
            source = cand_s
    if source is None:
        if uid is None:
            source = default_remote_source
        elif uid != my_uid and base_tenant is not None:
            source = f"{base_tenant}-ui"
        else:
            source = default_local_source
    return tenant, source


def _pos_int(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool) and val > 0:
        return int(val)
    return None


def _extract_graph_dims_frames(inputs: dict[str, Any]) -> tuple[int | None, int | None, int | None]:
    """Extract (width, height, frames) from a ComfyUI node input dict, honoring Custom canvas/duration."""
    frames: int | None = None
    dur = inputs.get("duration")
    if isinstance(dur, str) and dur.strip().lower().startswith("custom"):
        frames = _pos_int(inputs.get("custom_frames"))
    if frames is None:
        frames = _pos_int(dur) or _pos_int(inputs.get("length"))
    if frames is None and isinstance(dur, str):
        m_f = DURATION_FRAMES_RE.search(dur)
        if m_f:
            frames = int(m_f.group(1))
    if frames is None:
        frames = _pos_int(inputs.get("custom_frames"))

    w: int | None = None
    h: int | None = None
    canv = inputs.get("canvas") or inputs.get("size")
    if isinstance(canv, str) and canv.strip().lower().startswith("custom"):
        cw, ch = _pos_int(inputs.get("custom_width")), _pos_int(inputs.get("custom_height"))
        if cw is not None and ch is not None:
            w, h = cw, ch
    if w is None and isinstance(canv, str):
        m_d = CANVAS_DIM_RE.search(canv)
        if m_d:
            w, h = int(m_d.group(1)), int(m_d.group(2))
        elif re.match(r"^\d+x\d+$", canv.strip()):
            w_s, h_s = canv.strip().split("x", 1)
            w, h = int(w_s), int(h_s)
    if w is None:
        iw, ih = _pos_int(inputs.get("width")), _pos_int(inputs.get("height"))
        if iw is not None and ih is not None:
            w, h = iw, ih
    return w, h, frames


def extract_graph_task_info(graph: Any) -> tuple[str | None, str | None]:
    """Extract (safe_summary, prompt_preview) from a ComfyUI prompt graph."""
    if not isinstance(graph, dict):
        return None, None
    primary_cls: str | None = None
    summary_parts: list[str] = []
    prompt_preview: str | None = None
    for node in graph.values():
        if not isinstance(node, dict):
            continue
        cls = str(node.get("class_type") or "")
        inputs = node.get("inputs") if isinstance(node.get("inputs"), dict) else {}
        if cls in ("TTMiniMaxH3StackLoader", "TTMiniMaxH3GenerateRemote", "TTMiniMaxH3ImageGenerate", "TTFlux3Generate"):
            primary_cls = cls
            mode = inputs.get("mode")
            if isinstance(mode, str) and mode.strip():
                summary_parts.append(mode.split()[0].strip())
            w, h, frames = _extract_graph_dims_frames(inputs)
            if frames is not None:
                summary_parts.append(f"{frames}f")
            if w is not None and h is not None:
                summary_parts.append(f"{w}x{h}")
        if prompt_preview is None and "negative" not in cls.lower():
            for pkey in ("positive_prompt", "prompt", "text"):
                val = inputs.get(pkey)
                if isinstance(val, str) and val.strip():
                    prompt_preview = clean_text(val, MAX_PROMPT_PREVIEW_CHARS)
                    break
    if summary_parts:
        summary = clean_text(" ".join(dict.fromkeys(summary_parts)), MAX_SUMMARY_CHARS)
    elif primary_cls:
        summary = clean_text(primary_cls, MAX_SUMMARY_CHARS)
    else:
        classes = [str(n.get("class_type") or "") for n in graph.values() if isinstance(n, dict) and n.get("class_type")]
        summary = clean_text(f"ComfyUI ({classes[0]})" if classes else "ComfyUI workflow", MAX_SUMMARY_CHARS)
    return summary, prompt_preview


def extract_graph_recipe(graph: Any) -> dict[str, Any]:
    """Extract compact workload recipe (model, mode, width, height, frames, steps) from a ComfyUI graph."""
    if not isinstance(graph, dict):
        return {}
    recipe: dict[str, Any] = {}
    for node in graph.values():
        if not isinstance(node, dict):
            continue
        cls = str(node.get("class_type") or "")
        inputs = node.get("inputs") if isinstance(node.get("inputs"), dict) else {}
        if cls in ("TTMiniMaxH3StackLoader", "TTMiniMaxH3GenerateRemote", "TTMiniMaxH3ImageGenerate", "TTFlux3Generate"):
            recipe["model"] = cls
            mode = inputs.get("mode")
            if isinstance(mode, str) and mode.strip():
                recipe["mode"] = clean_text(mode.split()[0], 48)
            w, h, frames = _extract_graph_dims_frames(inputs)
            if frames is not None:
                recipe["frames"] = frames
            if w is not None and h is not None:
                recipe["width"] = w
                recipe["height"] = h
            for sk in ("steps", "steps_override", "num_inference_steps"):
                sv = _pos_int(inputs.get(sk))
                if sv is not None:
                    recipe["steps"] = sv
                    break
        elif cls == "TTMiniMaxH3CinemaSampler":
            if "steps" not in recipe:
                for sk in ("steps_override", "steps"):
                    sv = _pos_int(inputs.get(sk))
                    if sv is not None:
                        recipe["steps"] = sv
                        break
            tier = inputs.get("tier")
            if isinstance(tier, str) and tier.strip() and "tier" not in recipe:
                recipe["tier"] = clean_text(tier.split()[0], MAX_RECIPE_TAG_CHARS)
    return recipe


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
        aiclk_mhz: int | None = None
        card_type = _read_sysfs_str(d / "tt_card_type") or ""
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
            break
        if off_bus:
            continue
        if temp_c is None and power_w is None and aiclk_mhz is None:
            continue
        cards.append({
            "dev": d.name,
            "type": card_type,
            "temp_c": temp_c,
            "power_w": power_w,
            "aiclk_mhz": aiclk_mhz,
        })
    if not cards:
        return None
    temps = [(c["temp_c"], c["dev"]) for c in cards if c["temp_c"] is not None]
    powers = [c["power_w"] for c in cards if c["power_w"] is not None]
    max_temp_c, hottest_card = max(temps, key=lambda x: x[0]) if temps else (None, None)
    return {
        "cards": cards,
        "max_temp_c": max_temp_c,
        "hottest_card": hottest_card,
        "total_power_w": round(sum(powers), 1) if powers else None,
        "over_warn_cards": [c["dev"] for c in cards if c["temp_c"] is not None and c["temp_c"] >= CARD_TEMP_WARN_C],
        "over_crit_cards": [c["dev"] for c in cards if c["temp_c"] is not None and c["temp_c"] >= CARD_TEMP_CRIT_C],
    }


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


def validate_tag(raw: Any, label: str, *, required: bool = False) -> str | None:
    if raw is None:
        if required:
            raise BadSchedulerInputError(f"Missing required {label}")
        return None
    if not isinstance(raw, str):
        raise BadSchedulerInputError(f"Invalid {label}: must be a string")
    val = raw.strip()
    if not val:
        if required:
            raise BadSchedulerInputError(f"Missing required {label}")
        return None
    if not SAFE_TAG_RE.match(val):
        raise BadSchedulerInputError(f"Invalid {label}: must match {SAFE_TAG_RE.pattern}")
    return val


def parse_tenant_uids(raw: str | None, *, default_friend_uid: int | None = DEFAULT_FRIEND_UID) -> dict[int, str]:
    out: dict[int, str] = {}
    if raw is not None and str(raw).strip():
        try:
            obj = json.loads(str(raw))
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            for k, v in obj.items():
                try:
                    uid = int(str(k).strip())
                except ValueError:
                    continue
                t = validate_tag(v, "tenant") if isinstance(v, str) and SAFE_TAG_RE.match(v.strip()) else None
                if uid >= 0 and t:
                    out[uid] = t
            if out:
                return out
    if default_friend_uid is not None and default_friend_uid >= 0:
        out[int(default_friend_uid)] = DEFAULT_FRIEND
    return out


def _ipv4_port_hex(addr: tuple[str, int]) -> str | None:
    host, port = addr
    try:
        packed = socket.inet_aton(str(host))
        ip_u32 = struct.unpack("<I", packed)[0]
        port_i = int(port)
    except (OSError, ValueError, TypeError):
        return None
    if not (0 <= port_i <= 0xFFFF):
        return None
    return f"{ip_u32:08X}:{port_i:04X}"


def peer_uid(
    client_addr: tuple[str, int],
    server_addr: tuple[str, int],
    table: Path = Path("/proc/net/tcp"),
) -> int | None:
    """Return kernel UID owning client's established IPv4 socket to server_addr, else None."""
    want_local = _ipv4_port_hex(client_addr)
    if want_local is None:
        return None
    srv_host, srv_port = server_addr
    wildcard_srv = str(srv_host or "").strip() in ("", "0.0.0.0")
    want_remote: str | None = None
    want_port_suffix: str | None = None
    if wildcard_srv:
        try:
            port_i = int(srv_port)
        except (TypeError, ValueError):
            return None
        if not (0 <= port_i <= 0xFFFF):
            return None
        want_port_suffix = f":{port_i:04X}"
    else:
        want_remote = _ipv4_port_hex(server_addr)
        if want_remote is None:
            return None
    try:
        lines = table.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return None
    for line in lines[1:]:
        parts = line.split()
        if len(parts) < TCP_MIN_FIELDS:
            continue
        if parts[TCP_STATE_FIELD_IDX].upper() not in TCP_VALID_PEER_STATES:
            continue
        if parts[1].upper() != want_local:
            continue
        rem_u = parts[2].upper()
        if (want_port_suffix is not None and rem_u.endswith(want_port_suffix)) or (
            want_remote is not None and rem_u == want_remote
        ):
            try:
                return int(parts[7])
            except ValueError:
                return None
    return None


def resolve_tenant(uid: int | None, *, my_uid: int, tenant_uids: dict[int, str]) -> str | None:
    """Resolve kernel UID to tenant string; my_uid always wins as OPERATOR before tenant_uids."""
    if uid is None:
        return None
    if int(uid) == int(my_uid):
        return OPERATOR
    return tenant_uids.get(int(uid))


def extract_graph_batch_id(graph: Any) -> str | None:
    if not isinstance(graph, dict):
        return None
    for node in graph.values():
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs")
        if isinstance(inputs, dict):
            raw = inputs.get("batch_id")
            if isinstance(raw, str):
                cand = raw.strip()
                if cand and SAFE_TAG_RE.match(cand):
                    return cand
    return None


def _normalize_stack_loader_inputs(inputs: dict[str, Any]) -> list[tuple[str, Any]]:
    width = inputs.get("custom_width")
    height = inputs.get("custom_height")
    frames = inputs.get("custom_frames")
    canvas = str(inputs.get("canvas") or "")
    duration = str(inputs.get("duration") or "")
    m_dim = CANVAS_DIM_RE.search(canvas)
    if m_dim and not canvas.startswith("Custom"):
        width, height = int(m_dim.group(1)), int(m_dim.group(2))
    m_fr = DURATION_FRAMES_RE.search(duration)
    if m_fr and not duration.startswith("Custom"):
        frames = int(m_fr.group(1))
    items: list[tuple[str, Any]] = []
    skip = IGNORED_INPUTS | {"canvas", "duration", "custom_width", "custom_height", "custom_frames"}
    for k, v in inputs.items():
        if k in skip or isinstance(v, list):
            continue
        items.append((k, v))
    if width is not None:
        items.append(("width", width))
    if height is not None:
        items.append(("height", height))
    if frames is not None:
        items.append(("frames", frames))
    items.sort(key=lambda kv: kv[0])
    return items


def settings_key(graph: Any) -> str:
    """Canonical settings fingerprint for run-duration grouping (ignores prompts, seeds, filenames)."""
    if not isinstance(graph, dict):
        return "[]"
    sig: list[tuple[str, list[tuple[str, Any]]]] = []
    for node in graph.values():
        if not isinstance(node, dict):
            continue
        cls = str(node.get("class_type") or "")
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            sig.append((cls, []))
            continue
        if cls == "TTMiniMaxH3StackLoader":
            norm = _normalize_stack_loader_inputs(inputs)
        else:
            norm = sorted(
                (str(k), v)
                for k, v in inputs.items()
                if str(k) not in IGNORED_INPUTS and not isinstance(v, list)
            )
        sig.append((cls, norm))
    sig.sort(key=lambda item: (item[0], json.dumps(item[1], sort_keys=True, default=str)))
    return json.dumps(sig, separators=(",", ":"), default=str)


def run_seconds(history: Any) -> tuple[dict[str, float], float | None, int | None]:
    """Return (per_key_median_s, overall_median_s, latest_terminal_end_ms) from ComfyUI history."""
    if not isinstance(history, dict):
        return {}, None, None
    by_key_samples: dict[str, list[tuple[int, float]]] = {}
    all_samples: list[tuple[int, float]] = []
    latest_end_ms: int | None = None
    for entry in history.values():
        if not isinstance(entry, dict):
            continue
        status = entry.get("status")
        if not isinstance(status, dict):
            continue
        msgs = status.get("messages")
        if not isinstance(msgs, list):
            continue
        start_ms: int | None = None
        end_ms: int | None = None
        success_end_ms: int | None = None
        for m in msgs:
            if not isinstance(m, (list, tuple)) or len(m) < 2 or not isinstance(m[1], dict):
                continue
            mtype = str(m[0])
            ts = m[1].get("timestamp")
            if isinstance(ts, bool) or not isinstance(ts, (int, float)):
                continue
            ts_i = int(ts)
            if mtype == "execution_start":
                start_ms = ts_i
            elif mtype in TERMINAL_MSG_TYPES:
                end_ms = ts_i if end_ms is None else max(end_ms, ts_i)
                if mtype == "execution_success":
                    success_end_ms = ts_i
        if end_ms is not None:
            latest_end_ms = end_ms if latest_end_ms is None else max(latest_end_ms, end_ms)
        if status.get("status_str") != "success" or start_ms is None or success_end_ms is None or success_end_ms < start_ms:
            continue
        prompt_tuple = entry.get("prompt")
        graph = prompt_tuple[2] if isinstance(prompt_tuple, (list, tuple)) and len(prompt_tuple) >= 3 else None
        dur_s = (success_end_ms - start_ms) / MS_PER_SEC
        if dur_s <= 0.0 or not math.isfinite(dur_s):
            continue
        key = settings_key(graph)
        by_key_samples.setdefault(key, []).append((success_end_ms, dur_s))
        all_samples.append((success_end_ms, dur_s))
    by_key: dict[str, float] = {}
    for k, pairs in by_key_samples.items():
        pairs.sort(key=lambda p: p[0])
        recent_vals = [d for _, d in pairs[-SAME_SETTINGS_RUNS:]]
        by_key[k] = round(float(statistics.median(recent_vals)), ROUND_S_DIGITS)
    overall: float | None = None
    if all_samples:
        all_samples.sort(key=lambda p: p[0])
        overall = round(float(statistics.median(d for _, d in all_samples)), ROUND_S_DIGITS)
    return by_key, overall, latest_end_ms


@dataclass(frozen=True)
class QueuedWork:
    work_id: str
    kind: str
    tenant: str
    batch_id: str | None = None
    seq: int = 0
    priority_num: float = 0.0
    atomic_group: str | None = None
    resumable: bool = False
    created_ms: int | None = None
    source: str | None = None
    summary: str | None = None
    prompt_preview: str | None = None


@dataclass
class PriorityOrder:
    order_id: str
    requested_by: str
    target_tenant: str | None
    target_batch: str | None
    mode: str
    cap: int | None
    started_count: int = 0
    created_at: float = 0.0
    last_activity_at: float = 0.0
    arm_grace_s: float = DEFAULT_ARM_GRACE_S
    handoff_grace_s: float = DEFAULT_HANDOFF_GRACE_S
    created_ms: int = 0
    ratio: int = DEFAULT_RUSH_RATIO
    burst_used: int = 0

    def matches(self, item: QueuedWork) -> bool:
        if self.target_batch is not None and item.batch_id != self.target_batch:
            return False
        if self.target_tenant is not None and item.tenant != self.target_tenant:
            return False
        return self.target_batch is not None or self.target_tenant is not None

    def to_dict(self) -> dict[str, Any]:
        left = None if self.mode == "full" or self.cap is None else max(0, int(self.cap) - int(self.started_count))
        out: dict[str, Any] = {
            "order_id": self.order_id,
            "requested_by": self.requested_by,
            "target_tenant": self.target_tenant,
            "target_batch": self.target_batch,
            "mode": self.mode,
            "cap": self.cap,
            "started": int(self.started_count),
            "left": left,
            "created_ms": int(self.created_ms),
        }
        if self.mode == "rush":
            out["ratio"] = int(self.ratio)
        return out


@dataclass
class ExternalTask:
    task_id: str
    name: str
    tenant: str
    resumable: bool
    batch_id: str | None = None
    source: str | None = None
    state: str = "running"
    progress: str = ""
    pause_requested: bool = False
    pause_requested_by: str | None = None
    pause_reason: str = ""
    pause_origin: str = ""
    heartbeat_ttl_s: float = DEFAULT_TASK_HEARTBEAT_TTL_S
    registered_ms: int = 0
    last_heartbeat_mono: float = 0.0
    last_heartbeat_ms: int = 0

    def to_dict(self, now_mono: float) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "name": self.name,
            "tenant": self.tenant,
            "batch_id": self.batch_id,
            "source": self.source or "external-ai",
            "resumable": bool(self.resumable),
            "state": self.state,
            "progress": self.progress,
            "pause_requested": bool(self.pause_requested),
            "pause_requested_by": self.pause_requested_by,
            "pause_reason": self.pause_reason,
            "pause_origin": self.pause_origin,
            "heartbeat_age_s": round(max(0.0, now_mono - self.last_heartbeat_mono), ROUND_S_DIGITS),
            "heartbeat_ttl_s": round(float(self.heartbeat_ttl_s), ROUND_S_DIGITS),
            "registered_ms": int(self.registered_ms),
            "last_heartbeat_ms": int(self.last_heartbeat_ms),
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

    def close(self) -> None:
        with self._lock:
            self._close_conn_locked()

    def _ensure_conn_locked(self, *, init: bool = False) -> sqlite3.Connection | None:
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
                    conn.execute(
                        """
                        INSERT INTO job_runs (
                            ts_ms, created_ms, work_id, kind, tenant, source, batch_id, status,
                            wait_s, render_s, est_s, est_err_s, idle_gap_s,
                            model, mode, width, height, frames, steps,
                            peak_temp_c, peak_power_w, hot_warn, hot_crit, hottest_card, summary
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                            rec.get("model"),
                            rec.get("mode"),
                            rec.get("width"),
                            rec.get("height"),
                            rec.get("frames"),
                            rec.get("steps"),
                            self._finite_float(met.get("peak_temp_c")),
                            self._finite_float(met.get("peak_power_w"), nonneg=True),
                            1 if met.get("hot_warn") else 0,
                            1 if met.get("hot_crit") else 0,
                            met.get("hottest_card"),
                            tgt.get("summary"),
                        ),
                    )
                conn.commit()
                self._maybe_prune_locked(conn, ts_ms)
            except sqlite3.Error:
                self._write_errors += 1
                self._close_conn_locked()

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
        intervals: list[tuple[float, float]] = []
        by_tenant_raw: dict[str, dict[str, Any]] = {}
        by_model_raw: dict[str, dict[str, Any]] = {}
        daily_raw: dict[str, dict[str, Any]] = {}
        max_temp_c: float | None = None
        hottest_card: str | None = None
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
                        SELECT ts_ms, kind, tenant, status, wait_s, render_s, est_err_s, idle_gap_s,
                               model, peak_temp_c, peak_power_w, hot_warn, hot_crit, hottest_card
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
                        status,
                        wait_s,
                        render_s,
                        est_err_s,
                        _idle_gap_s,
                        model,
                        temp_c,
                        power_w,
                        hw_warn,
                        hw_crit,
                        hcard,
                    ) in cur:
                        total_jobs += 1
                        st_low = str(status or "").lower()
                        is_ok = st_low in ("success", "done")
                        is_cancel = "cancel" in st_low or "interrupt" in st_low
                        if is_ok:
                            success_jobs += 1
                        elif is_cancel:
                            cancelled_jobs += 1
                        else:
                            failed_jobs += 1

                        r_s = self._finite_float(render_s, nonneg=True) or 0.0
                        busy_s += r_s
                        if r_s > 0.0 and isinstance(ts_ms, (int, float)) and not isinstance(ts_ms, bool):
                            end_s = float(ts_ms) / MS_PER_SEC
                            intervals.append((end_s - r_s, end_s))
                        w_f = self._finite_float(wait_s, nonneg=True)
                        if w_f is not None:
                            waits.append(w_f)
                        ee_f = self._finite_float(est_err_s)
                        if ee_f is not None:
                            est_abs.append(abs(ee_f))

                        tn = str(tenant or OPERATOR)
                        tb = by_tenant_raw.setdefault(tn, {"jobs": 0, "busy_s": 0.0, "waits": [], "fails": 0})
                        tb["jobs"] += 1
                        tb["busy_s"] += r_s
                        if w_f is not None:
                            tb["waits"].append(w_f)
                        if not is_ok and not is_cancel:
                            tb["fails"] += 1

                        m_key = str(model or kind or "unknown")
                        mb = by_model_raw.setdefault(m_key, {"jobs": 0, "busy_s": 0.0, "max_temp_c": None})
                        mb["jobs"] += 1
                        mb["busy_s"] += r_s

                        tc = self._finite_float(temp_c)
                        if tc is not None:
                            if max_temp_c is None or tc > max_temp_c:
                                max_temp_c = round(tc, 1)
                                hottest_card = str(hcard) if hcard else hottest_card
                            if mb["max_temp_c"] is None or tc > mb["max_temp_c"]:
                                mb["max_temp_c"] = round(tc, 1)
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

        # Cross-process merged busy intervals prevent double-counting idle gaps across video + image daemons
        idle_s = 0.0
        if intervals:
            intervals.sort(key=lambda iv: iv[0])
            merged: list[tuple[float, float]] = [intervals[0]]
            for st_s, en_s in intervals[1:]:
                p_st, p_en = merged[-1]
                if st_s <= p_en:
                    merged[-1] = (p_st, max(p_en, en_s))
                else:
                    merged.append((st_s, en_s))
            for (_, prev_end), (cur_start, _) in zip(merged, merged[1:]):
                gap = cur_start - prev_end
                if gap > 0.0:
                    idle_s += min(gap, SESSION_IDLE_CAP_S)

        denom_util = busy_s + switch_s + idle_s
        denom_sw = busy_s + switch_s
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
            by_model[mk] = {
                "jobs": int(mb["jobs"]),
                "card_hours": round(mb["busy_s"] / 3600.0, 2),
                "avg_render_s": round(mb["busy_s"] / mb["jobs"], ROUND_S_DIGITS) if mb["jobs"] > 0 else 0.0,
                "max_temp_c": mb["max_temp_c"],
            }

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
            "utilization_pct": round((busy_s / denom_util) * 100.0, 1) if denom_util > 0 else None,
            "switch_overhead_pct": round((switch_s / denom_sw) * 100.0, 1) if denom_sw > 0 else 0.0,
            "wait_p50_s": _percentile(waits_sorted, 50.0),
            "wait_p95_s": _percentile(waits_sorted, 95.0),
            "wait_max_s": round(waits_sorted[-1], ROUND_S_DIGITS) if waits_sorted else None,
            "est_median_abs_err_s": _percentile(est_sorted, 50.0),
            "by_tenant": by_tenant,
            "by_model": by_model,
            "thermal": {
                "max_temp_c": max_temp_c,
                "avg_peak_power_w": round(sum(powers) / len(powers), 1) if powers else None,
                "jobs_over_86c": jobs_over_86,
                "jobs_over_90c": jobs_over_90,
                "hottest_card": hottest_card,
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
        fd, tmp_name = tempfile.mkstemp(prefix=f".{self._path.name}.", suffix=".tmp", dir=str(self._path.parent))
        try:
            os.fchmod(fd, LOG_FILE_MODE)
            with os.fdopen(fd, "wb") as fh:
                fd = -1
                for line_b in encoded[start_idx:]:
                    fh.write(line_b)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, str(self._path))
        except OSError:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                os.unlink(tmp_name)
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
            out.append(
                {
                    "ts_ms": int(ev.get("ts_ms") or 0),
                    "created_ms": t.get("created_ms"),
                    "work_id": t.get("work_id") or t.get("task_id"),
                    "kind": str(t.get("kind") or ("external" if str(ev.get("type", "")).startswith("external_") else "video")),
                    "owner": str(t.get("tenant") or ev.get("actor") or OPERATOR),
                    "source": t.get("source"),
                    "summary": t.get("summary") or ev.get("detail") or None,
                    "prompt_preview": t.get("prompt_preview"),
                    "batch_id": t.get("batch_id"),
                    "wait_s": m.get("queue_wait_s"),
                    "render_s": m.get("render_s"),
                    "status": str(m.get("status") or t.get("status") or ("expired" if ev.get("type") == "external_task_expired" else "done")),
                }
            )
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


class FairQueueScheduler:
    """N-tenant round-robin + latest-press-wins batch/tenant priority stack + atomic-group guard."""

    def __init__(
        self,
        *,
        kind: str = "video",
        clock: Callable[[], float] = time.monotonic,
        wall_ms_fn: Callable[[], int] | None = None,
        telemetry: TelemetryLog | None = None,
        arm_grace_s: float = DEFAULT_ARM_GRACE_S,
        handoff_grace_s: float = DEFAULT_HANDOFF_GRACE_S,
        hw_sampler: Callable[[], dict[str, Any] | None] | None = sample_tt_cards_passive,
    ) -> None:
        self._kind = str(kind)
        self._clock = clock
        self._wall_ms = wall_ms_fn if wall_ms_fn is not None else (lambda: int(time.time() * MS_PER_SEC))
        self._telemetry = telemetry if telemetry is not None else TelemetryLog(None, wall_ms_fn=self._wall_ms)
        self._default_arm_grace_s = max(0.0, float(arm_grace_s))
        self._default_handoff_grace_s = max(0.0, float(handoff_grace_s))
        self._hw_sampler = hw_sampler
        self._lock = threading.RLock()
        self._seq_counter = 0
        self._work_seq: dict[str, int] = {}
        self._work_enqueued_at: dict[str, float] = {}
        self._work_started_at: dict[str, float] = {}
        self._work_meta: dict[str, QueuedWork] = {}
        self._work_recipe: dict[str, dict[str, Any]] = {}
        self._work_start_hw: dict[str, dict[str, Any]] = {}
        self._last_finished_mono: float | None = None
        self._rr_order: deque[str] = deque()
        self._last_dispatched_tenant: str | None = None
        self._priority_stack: list[PriorityOrder] = []
        self._active_atomic_group: tuple[str, str] | None = None
        self._hold_until: float = 0.0
        self._hold_mode: str = "non_priority"
        self._hold_reason: str = ""

    @property
    def telemetry(self) -> TelemetryLog:
        return self._telemetry

    def close(self) -> None:
        self._telemetry.close()

    def __enter__(self) -> "FairQueueScheduler":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def _emit_events(self, events: Sequence[dict[str, Any]]) -> None:
        for ev in events:
            self._telemetry.record(**ev)

    def prune_stale_ids(self, live_ids: set[str]) -> None:
        """Drop tracking maps for work IDs no longer live (keeps fallback scheduler bounded)."""
        with self._lock:
            for d in (
                self._work_meta,
                self._work_seq,
                self._work_enqueued_at,
                self._work_started_at,
                self._work_recipe,
                self._work_start_hw,
            ):
                for wid in list(d.keys()):
                    if wid not in live_ids:
                        d.pop(wid, None)

    def seq_for(self, work_id: str) -> int:
        with self._lock:
            seq = self._work_seq.get(work_id)
            if seq is None:
                self._seq_counter += 1
                seq = self._seq_counter
                self._work_seq[work_id] = seq
                self._work_enqueued_at[work_id] = self._clock()
            return seq

    def note_enqueued(
        self,
        work_id: str,
        *,
        tenant: str = OPERATOR,
        batch_id: str | None = None,
        priority_num: float = 0.0,
        atomic_group: str | None = None,
        resumable: bool = False,
        queue_depth: int = 0,
        source: str | None = None,
        summary: str | None = None,
        prompt_preview: str | None = None,
        created_ms: int | None = None,
        recipe: dict[str, Any] | None = None,
    ) -> int:
        with self._lock:
            now = self._clock()
            seq = self._work_seq.get(work_id)
            if seq is None:
                self._seq_counter += 1
                seq = self._seq_counter
                self._work_seq[work_id] = seq
                self._work_enqueued_at[work_id] = now
            c_ms = int(created_ms) if isinstance(created_ms, (int, float)) and not isinstance(created_ms, bool) else self._wall_ms()
            src_c = validate_tag(source, "source") if isinstance(source, str) and SAFE_TAG_RE.match(source.strip()) else None
            sum_c = clean_text(summary, MAX_SUMMARY_CHARS)
            prev_c = clean_text(prompt_preview, MAX_PROMPT_PREVIEW_CHARS)
            meta = QueuedWork(
                work_id=work_id,
                kind=self._kind,
                tenant=tenant,
                batch_id=batch_id,
                seq=seq,
                priority_num=float(priority_num),
                atomic_group=atomic_group,
                resumable=bool(resumable),
                created_ms=c_ms,
                source=src_c,
                summary=sum_c,
                prompt_preview=prev_c,
            )
            self._work_meta[work_id] = meta
            if isinstance(recipe, dict) and recipe:
                self._work_recipe[work_id] = dict(recipe)
            ev_kw = {
                "event_type": "enqueue",
                "actor": tenant,
                "target": {
                    "work_id": work_id,
                    "kind": self._kind,
                    "tenant": tenant,
                    "batch_id": batch_id,
                    "source": src_c,
                    "summary": sum_c,
                    "prompt_preview": prev_c,
                    "created_ms": c_ms,
                },
                "metrics": {"queue_depth": int(queue_depth), "priority_depth": len(self._priority_stack)},
            }
        self._telemetry.record(**ev_kw)
        return seq

    def _sample_hw_safe(self) -> dict[str, Any] | None:
        if self._hw_sampler is None:
            return None
        try:
            snap = self._hw_sampler()
            return snap if isinstance(snap, dict) else None
        except Exception:
            return None

    def note_finished(
        self,
        work_id: str,
        *,
        status: str = "success",
        est_s: float | None = None,
        render_s: float | None = None,
        recipe: dict[str, Any] | None = None,
    ) -> None:
        end_hw = self._sample_hw_safe()
        with self._lock:
            now = self._clock()
            meta = self._work_meta.pop(work_id, None)
            enq_at = self._work_enqueued_at.pop(work_id, None)
            st_at = self._work_started_at.pop(work_id, None)
            rec = self._work_recipe.pop(work_id, None) or {}
            if isinstance(recipe, dict) and recipe:
                rec = {**rec, **recipe}
            start_hw = self._work_start_hw.pop(work_id, None)
            self._work_seq.pop(work_id, None)
            if meta is not None:
                for order in self._priority_stack:
                    if order.matches(meta):
                        order.last_activity_at = now
            actual_render_s = render_s if render_s is not None else ((now - st_at) if st_at is not None else None)
            queue_wait_s = (st_at - enq_at) if (st_at is not None and enq_at is not None and st_at >= enq_at) else None
            idle_gap_s: float | None = None
            if self._last_finished_mono is not None and st_at is not None and st_at >= self._last_finished_mono:
                idle_gap_s = st_at - self._last_finished_mono
            if st_at is not None:
                self._last_finished_mono = now
            metrics: dict[str, Any] = {"status": str(status)}
            if actual_render_s is not None:
                metrics["render_s"] = round(max(0.0, float(actual_render_s)), ROUND_S_DIGITS)
            if queue_wait_s is not None:
                metrics["queue_wait_s"] = round(max(0.0, float(queue_wait_s)), ROUND_S_DIGITS)
            if est_s is not None:
                metrics["est_s"] = round(float(est_s), ROUND_S_DIGITS)
                if actual_render_s is not None:
                    metrics["est_err_s"] = round(float(actual_render_s) - float(est_s), ROUND_S_DIGITS)
            if idle_gap_s is not None:
                metrics["idle_gap_s"] = round(max(0.0, float(idle_gap_s)), ROUND_S_DIGITS)
            hw_samples = [h for h in (start_hw, end_hw) if isinstance(h, dict)]
            if hw_samples:
                t_cands = [(float(h["max_temp_c"]), h.get("hottest_card")) for h in hw_samples if isinstance(h.get("max_temp_c"), (int, float))]
                p_cands = [float(h["total_power_w"]) for h in hw_samples if isinstance(h.get("total_power_w"), (int, float))]
                if t_cands:
                    peak_t, hot_c = max(t_cands, key=lambda x: x[0])
                    metrics["peak_temp_c"] = round(peak_t, 1)
                    if hot_c:
                        metrics["hottest_card"] = str(hot_c)
                    metrics["hot_warn"] = peak_t >= CARD_TEMP_WARN_C
                    metrics["hot_crit"] = peak_t >= CARD_TEMP_CRIT_C
                if p_cands:
                    metrics["peak_power_w"] = round(max(p_cands), 1)
            tgt: dict[str, Any] = {
                "work_id": work_id,
                "kind": self._kind,
                "tenant": meta.tenant if meta is not None else OPERATOR,
                "batch_id": meta.batch_id if meta is not None else None,
                "source": meta.source if meta is not None else None,
                "summary": meta.summary if meta is not None else None,
                "prompt_preview": meta.prompt_preview if meta is not None else None,
                "created_ms": meta.created_ms if meta is not None else None,
            }
            if rec:
                tgt["recipe"] = rec
            fin_ev = {
                "event_type": "finish",
                "actor": meta.tenant if meta is not None else OPERATOR,
                "target": tgt,
                "metrics": metrics,
            }
        self._telemetry.record(**fin_ev)

    def set_external_hold(
        self,
        hold_s: float,
        *,
        mode: str = "non_priority",
        reason: str = "",
        actor: str = "system",
    ) -> float:
        if mode not in VALID_HOLD_MODES:
            raise BadSchedulerInputError(f"Invalid hold mode {mode!r}")
        dur = max(0.0, min(MAX_EXTERNAL_HOLD_S, _require_finite_float(hold_s, "hold_s")))
        clean_reason = str(reason)[:MAX_DETAIL_CHARS]
        pending_ev: dict[str, Any] | None = None
        with self._lock:
            now = self._clock()
            was_active = self._hold_until > now
            if dur <= 0.0:
                self._hold_until = 0.0
                self._hold_reason = ""
                if was_active:
                    pending_ev = {
                        "event_type": "hold_release",
                        "actor": actor,
                        "target": {"kind": self._kind},
                        "detail": clean_reason or "released",
                    }
                ret_dur = 0.0
            else:
                changed = (not was_active) or (self._hold_mode != mode) or (self._hold_reason != clean_reason)
                self._hold_until = now + dur
                self._hold_mode = mode
                self._hold_reason = clean_reason
                if changed:
                    pending_ev = {
                        "event_type": "hold_start",
                        "actor": actor,
                        "target": {"kind": self._kind, "mode": mode},
                        "detail": self._hold_reason,
                        "metrics": {"hold_s": round(dur, ROUND_S_DIGITS)},
                    }
                ret_dur = dur
        if pending_ev is not None:
            self._telemetry.record(**pending_ev)
        return ret_dur

    def push_priority(
        self,
        requested_by: str,
        *,
        target_tenant: str | None = None,
        target_batch: str | None = None,
        mode: str = "cap",
        cap: Any = _UNSET,
        ratio: int | None = None,
        arm_grace_s: float | None = None,
        handoff_grace_s: float | None = None,
        order_id: str | None = None,
    ) -> PriorityOrder:
        actor = validate_tag(requested_by, "requested_by", required=True)
        assert actor is not None
        t_tenant = validate_tag(target_tenant, "target_tenant")
        t_batch = validate_tag(target_batch, "target_batch")
        oid_in = validate_tag(order_id, "order_id") if order_id is not None else None
        if t_tenant is None and t_batch is None:
            t_tenant = actor
        mode_s = str(mode or "cap").strip().lower()
        if mode_s not in VALID_PRIORITY_MODES:
            raise BadSchedulerInputError(f"Invalid priority mode {mode!r}; expected 'cap', 'full', or 'rush'")
        cap_val: int | None = None
        if mode_s == "cap":
            eff_cap = DEFAULT_PRIORITY_CAP if cap is _UNSET else cap
            cap_val = parse_int_range(eff_cap, 1, MAX_PRIORITY_CAP, "cap")
        elif mode_s == "rush" and cap is not _UNSET and cap is not None:
            cap_val = parse_int_range(cap, 1, MAX_PRIORITY_CAP, "cap")
        ratio_val = DEFAULT_RUSH_RATIO
        if mode_s == "rush" and ratio is not None:
            ratio_val = parse_int_range(ratio, MIN_RUSH_RATIO, MAX_RUSH_RATIO, "ratio")
        arm_g = self._default_arm_grace_s if arm_grace_s is None else max(0.0, _require_finite_float(arm_grace_s, "arm_grace_s"))
        hand_g = self._default_handoff_grace_s if handoff_grace_s is None else max(0.0, _require_finite_float(handoff_grace_s, "handoff_grace_s"))
        with self._lock:
            now = self._clock()
            now_ms = self._wall_ms()
            # Latest press wins: deduplicate matching target and push to top of stack
            self._priority_stack = [
                o
                for o in self._priority_stack
                if not (o.target_tenant == t_tenant and o.target_batch == t_batch)
            ]
            order = PriorityOrder(
                order_id=oid_in or uuid.uuid4().hex[:10],
                requested_by=actor,
                target_tenant=t_tenant,
                target_batch=t_batch,
                mode=mode_s,
                cap=cap_val,
                started_count=0,
                created_at=now,
                last_activity_at=now,
                arm_grace_s=arm_g,
                handoff_grace_s=hand_g,
                created_ms=now_ms,
                ratio=ratio_val,
                burst_used=0,
            )
            self._priority_stack.append(order)
            target_desc = f"batch={t_batch}" if t_batch else f"tenant={t_tenant}"
            mode_desc = "full" if mode_s == "full" else (f"rush {ratio_val}:1" if mode_s == "rush" else f"cap={cap_val}")
            ev_kw = {
                "event_type": "priority_push",
                "actor": actor,
                "target": {
                    "kind": self._kind,
                    "order_id": order.order_id,
                    "target_tenant": t_tenant,
                    "target_batch": t_batch,
                    "mode": mode_s,
                    "cap": cap_val,
                    "ratio": ratio_val if mode_s == "rush" else None,
                },
                "detail": f"Priority ({mode_desc}) for {target_desc}",
                "ts_ms": now_ms,
            }
        self._telemetry.record(**ev_kw)
        return order

    def clear_priority(self, requested_by: str, *, order_id: str | None = None) -> int:
        actor = validate_tag(requested_by, "requested_by", required=True)
        assert actor is not None
        oid = validate_tag(order_id, "order_id") if order_id is not None else None
        with self._lock:
            before = len(self._priority_stack)
            if oid is None:
                self._priority_stack.clear()
            else:
                self._priority_stack = [o for o in self._priority_stack if o.order_id != oid]
            removed = before - len(self._priority_stack)
            ev_kw = {
                "event_type": "priority_clear",
                "actor": actor,
                "target": {"kind": self._kind, "order_id": oid},
                "detail": f"Cleared {removed} priority order(s)" if removed else "No active priority to clear",
            }
        self._telemetry.record(**ev_kw)
        return removed

    def has_active_priority(self) -> bool:
        with self._lock:
            return bool(self._priority_stack)

    def has_matching_priority(self, pending: Sequence[QueuedWork]) -> bool:
        with self._lock:
            return bool(self._priority_stack) and any(self._priority_stack[-1].matches(w) for w in pending)

    @staticmethod
    def _sort_key(item: QueuedWork) -> tuple[float, int, str]:
        return (float(item.priority_num), int(item.seq), str(item.work_id))

    @classmethod
    def _rotate_rr_order(
        cls,
        rr: deque[str],
        by_tenant: dict[str, list[QueuedWork]],
        earliest: dict[str, QueuedWork],
        last_tenant: str | None,
    ) -> tuple[deque[str], str]:
        active = [t for t in rr if t in by_tenant]
        new_tenants = sorted(
            (t for t in by_tenant if t not in active),
            key=lambda tn: cls._sort_key(earliest[tn]),
        )
        if new_tenants:
            if active and active[-1] == last_tenant:
                active = active[:-1] + new_tenants + [active[-1]]
            else:
                active.extend(new_tenants)
        chosen_t = active.pop(0)
        active.append(chosen_t)
        return deque(active), chosen_t

    def _prune_expired_priorities_locked(
        self,
        now: float,
        pending: Sequence[QueuedWork],
        running: Sequence[QueuedWork],
        pending_events: list[dict[str, Any]],
    ) -> float | None:
        """Inspect priority stack top-down; pop completed/expired orders; return hold wakeup_s if top holds."""
        while self._priority_stack:
            top = self._priority_stack[-1]
            if top.mode in ("cap", "rush") and top.cap is not None and top.started_count >= top.cap:
                self._priority_stack.pop()
                pending_events.append({
                    "event_type": "priority_pop",
                    "actor": "system",
                    "target": top.to_dict(),
                    "detail": f"Completed cap={top.cap}",
                })
                continue
            has_pending = any(top.matches(w) for w in pending)
            if has_pending:
                return None
            has_running = any(top.matches(w) for w in running)
            if has_running:
                top.last_activity_at = now
                return 0.0  # wait for running priority item to finish (task_done wakes)
            if top.mode == "rush" and top.burst_used >= top.ratio and any(not top.matches(w) for w in pending):
                return None
            if top.started_count == 0:
                rem = top.arm_grace_s - (now - top.created_at)
                if rem > 0.0:
                    return rem
                self._priority_stack.pop()
                pending_events.append({
                    "event_type": "priority_pop",
                    "actor": "system",
                    "target": top.to_dict(),
                    "detail": "Arm grace expired with no matching work",
                })
                continue
            # started_count > 0 and still eligible (full or under cap): handoff grace
            rem = top.handoff_grace_s - (now - top.last_activity_at)
            if rem > 0.0:
                return rem
            self._priority_stack.pop()
            pending_events.append({
                "event_type": "priority_pop",
                "actor": "system",
                "target": top.to_dict(),
                "detail": f"Auto-resumed after {top.started_count} priority job(s)",
            })
        return None

    def pick_next(
        self,
        pending: Sequence[QueuedWork],
        running: Sequence[QueuedWork],
    ) -> tuple[QueuedWork | None, float | None]:
        """Select the next item to start, or (None, wakeup_in_s) if holding."""
        pending_events: list[dict[str, Any]] = []
        chosen: QueuedWork | None = None
        wake_out: float | None = None
        with self._lock:
            now = self._clock()
            live_cap = len(pending) + len(running) + STALE_WORK_PRUNE_THRESHOLD
            if (
                len(self._work_meta) > live_cap
                or len(self._work_seq) > live_cap
                or len(self._work_recipe) > live_cap
                or len(self._work_start_hw) > live_cap
            ):
                live_ids = {w.work_id for w in pending} | {r.work_id for r in running}
                for d in (
                    self._work_meta,
                    self._work_seq,
                    self._work_enqueued_at,
                    self._work_started_at,
                    self._work_recipe,
                    self._work_start_hw,
                ):
                    for wid in list(d.keys()):
                        if wid not in live_ids:
                            d.pop(wid, None)

            hold_rem = self._hold_until - now
            if self._hold_until > 0.0 and hold_rem <= 0.0:
                self._hold_until = 0.0
                self._hold_reason = ""
                pending_events.append({
                    "event_type": "hold_expire",
                    "actor": "system",
                    "target": {"kind": self._kind},
                    "detail": "Hold lease expired",
                })
            if hold_rem > 0.0 and self._hold_mode == "all":
                wake_out = hold_rem
            else:
                for r in running:
                    if r.atomic_group:
                        self._active_atomic_group = (r.tenant, r.atomic_group)
                if self._active_atomic_group is not None:
                    group_items = [
                        w for w in pending if w.atomic_group and (w.tenant, w.atomic_group) == self._active_atomic_group
                    ]
                    if group_items:
                        chosen = min(group_items, key=self._sort_key)
                        pending_events.append(
                            self._record_dispatch_locked(chosen, now, "atomic_group", len(pending))
                        )
                    elif not any(
                        r.atomic_group and (r.tenant, r.atomic_group) == self._active_atomic_group for r in running
                    ):
                        self._active_atomic_group = None

                if chosen is None:
                    grace_wake = self._prune_expired_priorities_locked(now, pending, running, pending_events)
                    if grace_wake is not None:
                        wake_out = None if grace_wake == 0.0 else grace_wake
                    else:
                        hold_blocks_non_priority = hold_rem > 0.0 and self._hold_mode == "non_priority"
                        if self._priority_stack:
                            top = self._priority_stack[-1]
                            matches = [w for w in pending if top.matches(w)]
                            if matches:
                                if top.mode == "rush" and top.burst_used >= top.ratio and not hold_blocks_non_priority:
                                    non_matches = [w for w in pending if not top.matches(w)]
                                    if non_matches:
                                        top.burst_used = 0
                                        top.last_activity_at = now
                                        by_t: dict[str, list[QueuedWork]] = {}
                                        for w in non_matches:
                                            by_t.setdefault(w.tenant, []).append(w)
                                        earliest_nm = {t: min(ws, key=self._sort_key) for t, ws in by_t.items()}
                                        self._rr_order, chosen_t = self._rotate_rr_order(
                                            self._rr_order, by_t, earliest_nm, self._last_dispatched_tenant
                                        )
                                        chosen = earliest_nm[chosen_t]
                                        pending_events.append(
                                            self._record_dispatch_locked(chosen, now, "rush_yield_rr", len(pending))
                                        )
                                if chosen is None:
                                    chosen = min(matches, key=self._sort_key)
                                    top.started_count += 1
                                    if top.mode == "rush":
                                        top.burst_used = min(top.ratio, top.burst_used + 1)
                                    top.last_activity_at = now
                                    if top.mode == "rush":
                                        reason = "priority_rush_batch" if top.target_batch else "priority_rush_tenant"
                                    else:
                                        reason = "priority_batch" if top.target_batch else "priority_tenant"
                                    if top.mode in ("cap", "rush") and top.cap is not None and top.started_count >= top.cap:
                                        self._priority_stack.pop()
                                        pending_events.append({
                                            "event_type": "priority_pop",
                                            "actor": "system",
                                            "target": top.to_dict(),
                                            "detail": f"Reached cap={top.cap}",
                                        })
                                    pending_events.append(
                                        self._record_dispatch_locked(chosen, now, reason, len(pending))
                                    )
                            elif top.mode == "rush" and top.burst_used >= top.ratio and not hold_blocks_non_priority:
                                non_matches = [w for w in pending if not top.matches(w)]
                                if non_matches:
                                    top.burst_used = 0
                                    top.last_activity_at = now
                                    by_t = {}
                                    for w in non_matches:
                                        by_t.setdefault(w.tenant, []).append(w)
                                    earliest_nm = {t: min(ws, key=self._sort_key) for t, ws in by_t.items()}
                                    self._rr_order, chosen_t = self._rotate_rr_order(
                                        self._rr_order, by_t, earliest_nm, self._last_dispatched_tenant
                                    )
                                    chosen = earliest_nm[chosen_t]
                                    pending_events.append(
                                        self._record_dispatch_locked(chosen, now, "rush_yield_rr", len(pending))
                                    )

                        if chosen is None:
                            if hold_rem > 0.0 and self._hold_mode == "non_priority":
                                wake_out = hold_rem
                            elif pending:
                                by_tenant: dict[str, list[QueuedWork]] = {}
                                for w in pending:
                                    by_tenant.setdefault(w.tenant, []).append(w)
                                earliest_by_tenant = {t: min(ws, key=self._sort_key) for t, ws in by_tenant.items()}
                                self._rr_order, chosen_tenant = self._rotate_rr_order(
                                    self._rr_order, by_tenant, earliest_by_tenant, self._last_dispatched_tenant
                                )
                                chosen = earliest_by_tenant[chosen_tenant]
                                pending_events.append(
                                    self._record_dispatch_locked(chosen, now, "round_robin", len(pending))
                                )

        if chosen is not None:
            start_hw = self._sample_hw_safe()
            if start_hw is not None:
                with self._lock:
                    if chosen.work_id in self._work_started_at:
                        self._work_start_hw[chosen.work_id] = start_hw
        self._emit_events(pending_events)
        return chosen, wake_out

    def note_direct_dispatch(self, item: QueuedWork, *, reason: str = "sync") -> None:
        with self._lock:
            now = self._clock()
            if item.work_id not in self._work_enqueued_at:
                self._work_enqueued_at[item.work_id] = now
            ev = self._record_dispatch_locked(item, now, reason, 1)
        start_hw = self._sample_hw_safe()
        if start_hw is not None:
            with self._lock:
                if item.work_id in self._work_started_at:
                    self._work_start_hw[item.work_id] = start_hw
        self._telemetry.record(**ev)

    def _record_dispatch_locked(
        self,
        chosen: QueuedWork,
        now: float,
        reason: str,
        queue_depth: int,
    ) -> dict[str, Any]:
        if chosen.atomic_group:
            self._active_atomic_group = (chosen.tenant, chosen.atomic_group)
        self._last_dispatched_tenant = chosen.tenant
        self._rr_order = deque([t for t in self._rr_order if t != chosen.tenant] + [chosen.tenant])
        prev_meta = self._work_meta.get(chosen.work_id)
        merged = QueuedWork(
            work_id=chosen.work_id,
            kind=chosen.kind,
            tenant=chosen.tenant,
            batch_id=chosen.batch_id or (prev_meta.batch_id if prev_meta else None),
            seq=chosen.seq,
            priority_num=chosen.priority_num,
            atomic_group=chosen.atomic_group or (prev_meta.atomic_group if prev_meta else None),
            resumable=chosen.resumable,
            created_ms=chosen.created_ms or (prev_meta.created_ms if prev_meta else None),
            source=chosen.source or (prev_meta.source if prev_meta else None),
            summary=chosen.summary or (prev_meta.summary if prev_meta else None),
            prompt_preview=chosen.prompt_preview or (prev_meta.prompt_preview if prev_meta else None),
        )
        self._work_meta[chosen.work_id] = merged
        self._work_started_at[chosen.work_id] = now
        enq_at = self._work_enqueued_at.get(chosen.work_id)
        qw = round(max(0.0, now - enq_at), ROUND_S_DIGITS) if enq_at is not None else 0.0
        return {
            "event_type": "dispatch",
            "actor": merged.tenant,
            "target": {
                "work_id": merged.work_id,
                "kind": merged.kind,
                "tenant": merged.tenant,
                "batch_id": merged.batch_id,
                "source": merged.source,
                "summary": merged.summary,
                "prompt_preview": merged.prompt_preview,
                "created_ms": merged.created_ms,
            },
            "detail": reason,
            "metrics": {"queue_wait_s": qw, "queue_depth": int(queue_depth), "priority_depth": len(self._priority_stack)},
        }

    @classmethod
    def _predict_order_from_state(
        cls,
        pending: Sequence[QueuedWork],
        running: Sequence[QueuedWork],
        *,
        rr_init: Sequence[str],
        last_tenant_init: str | None,
        stack_init: Sequence[PriorityOrder],
        active_group_init: tuple[str, str] | None,
    ) -> list[QueuedWork]:
        rem = list(pending)
        rr = deque(rr_init)
        last_t = last_tenant_init
        stack = [
            PriorityOrder(
                order_id=o.order_id,
                requested_by=o.requested_by,
                target_tenant=o.target_tenant,
                target_batch=o.target_batch,
                mode=o.mode,
                cap=o.cap,
                started_count=o.started_count,
                ratio=o.ratio,
                burst_used=o.burst_used,
            )
            for o in stack_init
        ]
        active_grp = active_group_init
        for r in running:
            if r.atomic_group:
                active_grp = (r.tenant, r.atomic_group)
        ordered: list[QueuedWork] = []
        while rem:
            chosen: QueuedWork | None = None
            if active_grp is not None:
                grp_items = [w for w in rem if w.atomic_group and (w.tenant, w.atomic_group) == active_grp]
                if grp_items:
                    chosen = min(grp_items, key=cls._sort_key)
                else:
                    active_grp = None
            if chosen is None:
                while stack:
                    top = stack[-1]
                    if top.mode in ("cap", "rush") and top.cap is not None and top.started_count >= top.cap:
                        stack.pop()
                        continue
                    matches = [w for w in rem if top.matches(w)]
                    if matches:
                        if top.mode == "rush" and top.burst_used >= top.ratio:
                            non_matches = [w for w in rem if not top.matches(w)]
                            if non_matches:
                                top.burst_used = 0
                                by_nm: dict[str, list[QueuedWork]] = {}
                                for w in non_matches:
                                    by_nm.setdefault(w.tenant, []).append(w)
                                earliest_nm = {t: min(ws, key=cls._sort_key) for t, ws in by_nm.items()}
                                rr, t_nm = cls._rotate_rr_order(rr, by_nm, earliest_nm, last_t)
                                chosen = earliest_nm[t_nm]
                                break
                        chosen = min(matches, key=cls._sort_key)
                        top.started_count += 1
                        if top.mode == "rush":
                            top.burst_used = min(top.ratio, top.burst_used + 1)
                        if top.mode in ("cap", "rush") and top.cap is not None and top.started_count >= top.cap:
                            stack.pop()
                        break
                    stack.pop()
            if chosen is None:
                by_t: dict[str, list[QueuedWork]] = {}
                for w in rem:
                    by_t.setdefault(w.tenant, []).append(w)
                earliest = {t: min(ws, key=cls._sort_key) for t, ws in by_t.items()}
                rr, t_pick = cls._rotate_rr_order(rr, by_t, earliest, last_t)
                chosen = earliest[t_pick]
            else:
                rr = deque([t for t in rr if t != chosen.tenant] + [chosen.tenant])
            last_t = chosen.tenant
            if chosen.atomic_group:
                active_grp = (chosen.tenant, chosen.atomic_group)
            ordered.append(chosen)
            rem = [w for w in rem if w.work_id != chosen.work_id]
        return ordered

    def predict_order(
        self,
        pending: Sequence[QueuedWork],
        running: Sequence[QueuedWork],
    ) -> list[QueuedWork]:
        """Pure non-mutating prediction of execution order for all currently pending items."""
        with self._lock:
            return self._predict_order_from_state(
                pending,
                running,
                rr_init=self._rr_order,
                last_tenant_init=self._last_dispatched_tenant,
                stack_init=self._priority_stack,
                active_group_init=self._active_atomic_group,
            )

    def view(
        self,
        pending: Sequence[QueuedWork],
        running: Sequence[QueuedWork],
        history: Any,
        now_ms: int,
        *,
        graphs_by_id: dict[str, Any] | None = None,
        create_times_by_id: dict[str, int] | None = None,
        known_tenants: Sequence[str] = (OPERATOR, DEFAULT_FRIEND),
    ) -> dict[str, Any]:
        by_key, overall_s, last_end_ms = run_seconds(history)
        graphs = graphs_by_id or {}
        ctimes = create_times_by_id or {}

        with self._lock:
            now_mono = self._clock()
            hold_rem = max(0.0, self._hold_until - now_mono)
            hold_mode = self._hold_mode
            hold_reason = self._hold_reason
            rr_snap = list(self._rr_order)
            last_t_snap = self._last_dispatched_tenant
            active_grp_snap = self._active_atomic_group
            stack_snap = [
                PriorityOrder(
                    order_id=o.order_id,
                    requested_by=o.requested_by,
                    target_tenant=o.target_tenant,
                    target_batch=o.target_batch,
                    mode=o.mode,
                    cap=o.cap,
                    started_count=o.started_count,
                    created_at=o.created_at,
                    last_activity_at=o.last_activity_at,
                    arm_grace_s=o.arm_grace_s,
                    handoff_grace_s=o.handoff_grace_s,
                    created_ms=o.created_ms,
                    ratio=o.ratio,
                    burst_used=o.burst_used,
                )
                for o in self._priority_stack
            ]
            r0_started_mono = self._work_started_at.get(running[0].work_id) if running else None

        def _est(wid: str) -> float | None:
            g = graphs.get(wid)
            if g is not None:
                k = settings_key(g)
                if k in by_key:
                    return by_key[k]
            return overall_s

        now_info: dict[str, Any] | None = None
        acc_s: float | None = 0.0
        if running:
            r0 = running[0]
            est0 = _est(r0.work_id)
            if r0_started_mono is not None:
                elapsed_s = max(0.0, now_mono - r0_started_mono)
            else:
                ct = ctimes.get(r0.work_id, r0.created_ms)
                start_ms = int(ct) if isinstance(ct, (int, float)) else int(now_ms)
                if last_end_ms is not None and last_end_ms > start_ms:
                    start_ms = int(last_end_ms)
                elapsed_s = max(0.0, (int(now_ms) - start_ms) / MS_PER_SEC)
            if est0 is None:
                left_s: float | None = None
                late = False
                acc_s = None
            else:
                raw_left = est0 - elapsed_s
                late = raw_left < 0.0
                left_s = round(max(0.0, raw_left), ROUND_S_DIGITS)
                acc_s = left_s
            now_info = {
                "work_id": r0.work_id,
                "kind": r0.kind,
                "owner": r0.tenant,
                "source": r0.source,
                "summary": r0.summary,
                "prompt_preview": r0.prompt_preview,
                "batch_id": r0.batch_id,
                "created_ms": r0.created_ms,
                "left_s": left_s,
                "est_s": est0,
                "elapsed_s": round(elapsed_s, ROUND_S_DIGITS),
                "late": late,
            }

        ordered = self._predict_order_from_state(
            pending,
            running,
            rr_init=rr_snap,
            last_tenant_init=last_t_snap,
            stack_init=stack_snap,
            active_group_init=active_grp_snap,
        )
        waiting_rows: list[dict[str, Any]] = []
        batches_map: dict[str, dict[str, Any]] = {}
        running_ids = {r.work_id for r in running}
        for item in list(running) + ordered:
            if item.batch_id:
                b = batches_map.setdefault(
                    item.batch_id,
                    {"batch_id": item.batch_id, "owner": item.tenant, "videos": 0, "images": 0, "running": 0, "waiting": 0},
                )
                if item.kind == "image":
                    b["images"] += 1
                else:
                    b["videos"] += 1
                if item.work_id in running_ids:
                    b["running"] += 1
                else:
                    b["waiting"] += 1

        for item in ordered[:WAITING_DISPLAY_LIMIT]:
            dur = _est(item.work_id)
            starts_in = round(acc_s, ROUND_S_DIGITS) if acc_s is not None else None
            waiting_rows.append(
                {
                    "work_id": item.work_id,
                    "kind": item.kind,
                    "owner": item.tenant,
                    "source": item.source,
                    "summary": item.summary,
                    "prompt_preview": item.prompt_preview,
                    "batch_id": item.batch_id,
                    "created_ms": item.created_ms,
                    "starts_in_s": starts_in,
                    "lasts_s": dur,
                }
            )
            if acc_s is None or dur is None:
                acc_s = None
            else:
                acc_s += dur

        # Compute if_sent_now per tenant using atomic snapshot + active hold/grace delay
        tenants_set = list(dict.fromkeys(list(known_tenants) + [w.tenant for w in running] + [w.tenant for w in pending]))
        next_seq = max((w.seq for w in pending), default=0) + 1
        next_prio = max((float(w.priority_num) for w in pending), default=0.0) + 1.0
        top_order = stack_snap[-1] if stack_snap else None
        top_has_matches = (
            top_order is not None
            and (any(top_order.matches(w) for w in pending) or any(top_order.matches(r) for r in running))
        )
        top_grace_rem = 0.0
        if top_order is not None and not top_has_matches:
            if top_order.started_count == 0:
                top_grace_rem = max(0.0, top_order.arm_grace_s - (now_mono - top_order.created_at))
            elif top_order.cap is None or top_order.started_count < top_order.cap:
                top_grace_rem = max(0.0, top_order.handoff_grace_s - (now_mono - top_order.last_activity_at))
        if_sent_now: dict[str, float | None] = {}
        for tn in tenants_set:
            synth = QueuedWork(
                work_id="__synth__",
                kind=self._kind,
                tenant=tn,
                seq=next_seq,
                priority_num=next_prio,
            )
            extra_hold = 0.0
            if hold_rem > 0.0:
                if hold_mode == "all" or (hold_mode == "non_priority" and (top_order is None or not top_order.matches(synth))):
                    extra_hold = hold_rem
            if top_grace_rem > 0.0 and top_order is not None and not top_order.matches(synth):
                extra_hold = max(extra_hold, top_grace_rem)
            if not running and not pending:
                if_sent_now[tn] = round(extra_hold, ROUND_S_DIGITS)
                continue
            sim = self._predict_order_from_state(
                list(pending) + [synth],
                running,
                rr_init=rr_snap,
                last_tenant_init=last_t_snap,
                stack_init=stack_snap,
                active_group_init=active_grp_snap,
            )
            sim_acc: float | None = now_info["left_s"] if now_info is not None else 0.0
            for item in sim:
                if item.work_id == "__synth__":
                    break
                d = _est(item.work_id)
                if sim_acc is None or d is None:
                    sim_acc = None
                    break
                sim_acc += d
            if sim_acc is not None:
                sim_acc += extra_hold
            if_sent_now[tn] = round(sim_acc, ROUND_S_DIGITS) if sim_acc is not None else None

        p_stack = [o.to_dict() for o in reversed(stack_snap)]
        paused_count = sum(1 for w in pending if not top_order.matches(w)) if top_order is not None else 0
        hold_info = (
            {"mode": hold_mode, "left_s": round(hold_rem, ROUND_S_DIGITS), "reason": hold_reason}
            if hold_rem > 0.0
            else None
        )
        return {
            "now": now_info,
            "waiting": waiting_rows,
            "waiting_total": len(ordered),
            "batches": list(batches_map.values()),
            "if_sent_now": if_sent_now,
            "priority_stack": p_stack,
            "paused_count": paused_count,
            "hold": hold_info,
            "recent_events": self._telemetry.recent(limit=RECENT_EVENTS_LIMIT, event_types=PRESS_EVENT_TYPES, now_ms=now_ms),
            "recent_tasks": self._telemetry.recent_tasks(limit=RECENT_TASKS_LIMIT, now_ms=now_ms),
            "telemetry": self._telemetry.summary(now_ms=now_ms),
        }


class ExternalTaskRegistry:
    """Registry for logged non-ComfyUI AI tasks with safe cooperative checkpoint pause & auto-resume."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        wall_ms_fn: Callable[[], int] | None = None,
        telemetry: TelemetryLog | None = None,
    ) -> None:
        self._clock = clock
        self._wall_ms = wall_ms_fn if wall_ms_fn is not None else (lambda: int(time.time() * MS_PER_SEC))
        self._telemetry = telemetry if telemetry is not None else TelemetryLog(None, wall_ms_fn=self._wall_ms)
        self._lock = threading.RLock()
        self._tasks: dict[str, ExternalTask] = {}

    def _expire_locked(self, now: float) -> None:
        dead: list[str] = []
        for tid, t in self._tasks.items():
            if t.state in ("done", "failed"):
                if (now - t.last_heartbeat_mono) > DEFAULT_TASK_HEARTBEAT_TTL_S:
                    dead.append(tid)
            elif (now - t.last_heartbeat_mono) > t.heartbeat_ttl_s:
                dead.append(tid)
                self._telemetry.record(
                    "external_task_expired",
                    actor="system",
                    target={"task_id": tid, "tenant": t.tenant, "batch_id": t.batch_id},
                    detail=f"Heartbeat expired ({t.name})",
                )
        for tid in dead:
            self._tasks.pop(tid, None)

    def register(
        self,
        task_id: str,
        *,
        name: str,
        tenant: str = OPERATOR,
        resumable: bool = True,
        batch_id: str | None = None,
        source: str | None = None,
        heartbeat_ttl_s: float = DEFAULT_TASK_HEARTBEAT_TTL_S,
        progress: str = "",
    ) -> dict[str, Any]:
        tid = validate_tag(task_id, "task_id", required=True)
        assert tid is not None
        tn = validate_tag(tenant, "tenant", required=True)
        assert tn is not None
        bid = validate_tag(batch_id, "batch_id")
        clean_name = str(name or tid).strip()[:MAX_TASK_NAME_CHARS] or tid
        ttl = max(MIN_TASK_HEARTBEAT_TTL_S, min(MAX_TASK_HEARTBEAT_TTL_S, _require_finite_float(heartbeat_ttl_s, "heartbeat_ttl_s")))
        with self._lock:
            now = self._clock()
            now_ms = self._wall_ms()
            self._expire_locked(now)
            task = ExternalTask(
                task_id=tid,
                name=clean_name,
                tenant=tn,
                resumable=bool(resumable),
                batch_id=bid,
                source=(validate_tag(source, "source") if isinstance(source, str) and SAFE_TAG_RE.match(source.strip()) else "external-ai"),
                state="running",
                progress=str(progress or "")[:MAX_PROGRESS_CHARS],
                heartbeat_ttl_s=ttl,
                registered_ms=now_ms,
                last_heartbeat_mono=now,
                last_heartbeat_ms=now_ms,
            )
            self._tasks[tid] = task
            self._telemetry.record(
                "external_task_registered",
                actor=tn,
                target={"task_id": tid, "kind": "external", "tenant": tn, "batch_id": bid, "source": task.source, "summary": clean_name, "resumable": bool(resumable), "created_ms": now_ms},
                detail=clean_name,
                ts_ms=now_ms,
            )
            return task.to_dict(now)

    def request_pause(self, task_id: str, *, actor: str, reason: str = "") -> dict[str, Any]:
        tid = validate_tag(task_id, "task_id", required=True)
        assert tid is not None
        act = validate_tag(actor, "actor", required=True)
        assert act is not None
        with self._lock:
            now = self._clock()
            self._expire_locked(now)
            t = self._tasks.get(tid)
            if t is None:
                raise SchedulerError(f"Task {tid} is not active")
            if t.state in ("done", "failed"):
                raise SchedulerError(f"Task {tid} already finished")
            if not t.resumable:
                raise SchedulerError(f"Task {tid} is not resumable; waiting for it to finish cleanly")
            t.pause_requested = True
            t.pause_requested_by = act
            t.pause_reason = str(reason or f"pause:{act}")[:MAX_DETAIL_CHARS]
            t.pause_origin = "manual"
            self._telemetry.record(
                "external_task_pause_req",
                actor=act,
                target={"task_id": tid, "tenant": t.tenant, "batch_id": t.batch_id},
                detail=t.pause_reason,
            )
            return t.to_dict(now)

    def resume_task(self, task_id: str, *, actor: str) -> dict[str, Any]:
        """Lift a manual or priority pause request so the external task resumes on its next heartbeat."""
        tid = validate_tag(task_id, "task_id", required=True)
        assert tid is not None
        act = validate_tag(actor, "actor", required=True)
        assert act is not None
        with self._lock:
            now = self._clock()
            self._expire_locked(now)
            t = self._tasks.get(tid)
            if t is None:
                raise SchedulerError(f"Task {tid} is not active")
            if t.state in ("done", "failed"):
                raise SchedulerError(f"Task {tid} already finished")
            if act != OPERATOR and (t.tenant != act or t.pause_requested_by == OPERATOR):
                raise SchedulerError("Only the operator or task owner can resume this paused task")
            t.pause_requested = False
            t.pause_requested_by = None
            t.pause_reason = ""
            t.pause_origin = ""
            self._telemetry.record(
                "external_task_resumed",
                actor=act,
                target={"task_id": tid, "tenant": t.tenant, "batch_id": t.batch_id},
                detail=f"Manual resume requested by {act}",
            )
            return t.to_dict(now)

    def on_priority_pushed(self, *, actor: str, reason: str = "") -> list[str]:
        paused_ids: list[str] = []
        with self._lock:
            now = self._clock()
            self._expire_locked(now)
            for tid, t in self._tasks.items():
                if t.state == "running" and t.resumable and not t.pause_requested:
                    t.pause_requested = True
                    t.pause_requested_by = actor
                    t.pause_reason = str(reason or f"priority:{actor}")[:MAX_DETAIL_CHARS]
                    t.pause_origin = "priority"
                    paused_ids.append(tid)
                    self._telemetry.record(
                        "external_task_pause_req",
                        actor=actor,
                        target={"task_id": tid, "tenant": t.tenant, "batch_id": t.batch_id},
                        detail=t.pause_reason,
                    )
        return paused_ids

    def on_priority_cleared(self, *, actor: str = "system") -> list[str]:
        """Clear pending priority-origin pause requests when priority is cancelled (leaves manual pauses intact)."""
        cleared_ids: list[str] = []
        with self._lock:
            now = self._clock()
            self._expire_locked(now)
            for tid, t in self._tasks.items():
                if t.pause_requested and t.pause_origin == "priority":
                    t.pause_requested = False
                    t.pause_requested_by = None
                    t.pause_reason = ""
                    t.pause_origin = ""
                    cleared_ids.append(tid)
        return cleared_ids

    def set_state(self, task_id: str, state: str, *, progress: str | None = None) -> dict[str, Any]:
        tid = validate_tag(task_id, "task_id", required=True)
        assert tid is not None
        st = str(state or "").strip().lower()
        if st not in VALID_TASK_STATES:
            raise BadSchedulerInputError(f"Invalid task state {state!r}")
        with self._lock:
            now = self._clock()
            now_ms = self._wall_ms()
            self._expire_locked(now)
            t = self._tasks.get(tid)
            if t is None:
                raise SchedulerError(f"Task {tid} is not registered")
            prev = t.state
            t.state = st
            t.last_heartbeat_mono = now
            t.last_heartbeat_ms = now_ms
            if progress is not None:
                t.progress = str(progress)[:MAX_PROGRESS_CHARS]
            if st == "running" and prev == "paused":
                t.pause_requested = False
                t.pause_requested_by = None
                t.pause_reason = ""
                t.pause_origin = ""
                self._telemetry.record(
                    "external_task_resumed",
                    actor=t.tenant,
                    target={"task_id": tid, "tenant": t.tenant, "batch_id": t.batch_id},
                    detail=t.progress or "Resumed",
                    ts_ms=now_ms,
                )
            elif st == "paused":
                self._telemetry.record(
                    "external_task_paused",
                    actor=t.tenant,
                    target={"task_id": tid, "tenant": t.tenant, "batch_id": t.batch_id},
                    detail=t.progress or "Paused cleanly",
                    ts_ms=now_ms,
                )
            elif st in ("done", "failed"):
                dur_s = round(max(0.0, (now_ms - t.registered_ms) / MS_PER_SEC), ROUND_S_DIGITS) if t.registered_ms else None
                self._telemetry.record(
                    "external_task_done",
                    actor=t.tenant,
                    target={"task_id": tid, "kind": "external", "tenant": t.tenant, "batch_id": t.batch_id, "source": t.source, "summary": t.name, "status": st, "created_ms": t.registered_ms},
                    detail=t.progress or st,
                    metrics={"status": st, **({"render_s": dur_s} if dur_s is not None else {})},
                    ts_ms=now_ms,
                )
            return t.to_dict(now)

    def heartbeat(
        self,
        task_id: str,
        *,
        progress: str | None = None,
        priority_active: bool = False,
        cards_idle_for_resume: bool = True,
    ) -> dict[str, Any]:
        tid = validate_tag(task_id, "task_id", required=True)
        assert tid is not None
        with self._lock:
            now = self._clock()
            now_ms = self._wall_ms()
            self._expire_locked(now)
            t = self._tasks.get(tid)
            if t is None:
                raise SchedulerError(f"Task {tid} is not registered")
            t.last_heartbeat_mono = now
            t.last_heartbeat_ms = now_ms
            if progress is not None:
                t.progress = str(progress)[:MAX_PROGRESS_CHARS]
            action = "continue"
            reason = ""
            if t.state == "running":
                if t.pause_requested and t.pause_origin == "priority" and not priority_active:
                    t.pause_requested = False
                    t.pause_requested_by = None
                    t.pause_reason = ""
                    t.pause_origin = ""
                if t.resumable and (t.pause_requested or priority_active):
                    action = "pause"
                    reason = t.pause_reason or "priority_active"
            elif t.state == "paused":
                if t.pause_origin == "manual":
                    action = "wait"
                    reason = "manual_pause"
                elif not priority_active and cards_idle_for_resume:
                    action = "resume"
                    reason = "cards_ready"
                else:
                    action = "wait"
                    reason = "priority_active" if priority_active else "cards_busy"
            elif t.state in ("done", "failed"):
                action = "done"
            return {"ok": True, "action": action, "reason": reason, "task": t.to_dict(now)}

    def has_running_card_holder(self) -> bool:
        with self._lock:
            now = self._clock()
            self._expire_locked(now)
            return any(t.state == "running" for t in self._tasks.values())

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            now = self._clock()
            self._expire_locked(now)
            return [t.to_dict(now) for t in self._tasks.values() if t.state in ("running", "paused")]
